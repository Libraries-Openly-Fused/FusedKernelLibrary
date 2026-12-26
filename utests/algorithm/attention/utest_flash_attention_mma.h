/* Copyright 2026 the Fused Kernel Library authors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#define __ONLY_CU__ // This file is only generated and compiled with nvcc, not with the host compiler
#include <tests/main.h>

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace fk;

/* FlashAttentionMmaDPP (mma.sync on bf16 or FP8 tensor cores) receives every operation on the data as an IOp: the reads
 * of Q, K and V and their stages, the two products, the steps of the online softmax and the output. The tests give it the
 * IOps of the usual attention (attention_operations.h) and others, and check it against
 *   1. a double-precision CPU oracle, evaluated on the values the kernel's tensor cores read (bf16-rounded inputs, and
 *      for int8 / fp8 K and V the dequantised values rounded to bf16), and
 *   2. for the usual attention, the SIMT FlashAttention DPP on the same values.
 * The MMA kernel converts the probabilities to bf16 before the second matrix product and accumulates in fp32, so its error
 * against the oracle is that of a bf16 product (up to about 1.2e-3 in these cases), not the 1e-7 of the fp32 SIMT kernel;
 * the tolerance is a bound that a real indexing, masking or softmax bug exceeds by a wide margin (those give errors of
 * order 1e-1 to 1). The kernels need sm_80 or newer (ldmatrix, cp.async, bf16 mma): on an older device the test prints a
 * message and succeeds. The FP8 products (mma.sync m16n8k32 on e4m3) need sm_89 or newer: their tests are compiled only if
 * every architecture of the build has them, and otherwise the test prints that they were left out. The integer products
 * (mma.sync m16n8k32 on int8 and u8) need sm_80, as the bf16 one. */

constexpr float LOG2E = 1.4426950408889634f;

// The oracle: o_i = sum_j w(s_ij) v_j / sum_j w(s_ij) (softmax: w = exp(s - max)) or o_i = sum_j sigmoid(s_ij) v_j
// (sigmoid), with s_ij = mod(scale * q_i . k_j, i, j) for the keys j < seqK (causal: j <= i) that mod keeps (a mod that
// gives -infinity masks the key)
using ScoreMod = std::function<double(double, int, int)>;
static void cpuAttention(const std::vector<double>& q, const std::vector<double>& k, const std::vector<double>& v,
                         std::vector<double>& o, const int bh, const int seqQ, const int seqK, const int d,
                         const double scale, const bool causal, const ScoreMod& mod = nullptr,
                         const bool sigmoid = false) {
    o.assign((size_t)bh * seqQ * d, 0.0);
    std::vector<double> s(seqK);
    for (int b = 0; b < bh; ++b) {
        const double* Q = q.data() + (size_t)b * seqQ * d;
        const double* K = k.data() + (size_t)b * seqK * d;
        const double* V = v.data() + (size_t)b * seqK * d;
        double* O = o.data() + (size_t)b * seqQ * d;
        for (int i = 0; i < seqQ; ++i) {
            const int kEnd = causal ? std::min(seqK, i + 1) : seqK;
            double m = -INFINITY;
            for (int j = 0; j < kEnd; ++j) {
                double dot = 0.0;
                for (int c = 0; c < d; ++c) dot += Q[(size_t)i * d + c] * K[(size_t)j * d + c];
                s[j] = mod ? mod(dot * scale, i, j) : dot * scale;
                m = std::max(m, s[j]);
            }
            double l = 0.0;
            for (int j = 0; j < kEnd; ++j) {
                s[j] = sigmoid ? (std::isinf(s[j]) ? 0.0 : 1.0 / (1.0 + std::exp(-s[j])))
                               : (std::isinf(s[j]) ? 0.0 : std::exp(s[j] - m));
                l += s[j];
            }
            if (!sigmoid && l == 0.0) continue;
            for (int j = 0; j < kEnd; ++j) {
                const double pj = sigmoid ? s[j] : s[j] / l;
                for (int c = 0; c < d; ++c) O[(size_t)i * d + c] += pj * V[(size_t)j * d + c];
            }
        }
    }
}

static int failures = 0;

static void report(const std::string& name, const double maxErr, const double tol) {
    if (!(maxErr <= tol)) {   // also fails on NaN
        std::cout << "FAIL " << name << ": maxErr=" << maxErr << " tol=" << tol << std::endl;
        ++failures;
    } else {
        std::cout << "Running test " << name << ": Success!! (maxErr=" << maxErr << ")" << std::endl;
    }
}

static double maxError(const std::vector<float>& got, const std::vector<double>& ref, const double a = 1.0,
                       const double b = 0.0) {
    double e = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        e = std::max(e, std::isnan(got[i]) ? 1e300 : std::abs((double)got[i] - (a * ref[i] + b)));
    return e;
}

// A device buffer of n elements, filled with the bytes 0xff (NaN for floats: an element the kernel does not write fails
// the comparison) or with host values
template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DeviceBuffer(const size_t count) : n(count) {
        gpuErrchk(cudaMalloc(&ptr, n * sizeof(T)));
        gpuErrchk(cudaMemset(ptr, 0xff, n * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        gpuErrchk(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(n);
        gpuErrchk(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
    ~DeviceBuffer() { cudaFree(ptr); }
};

// Random bf16-rounded inputs: the bits for the kernel, and the value as a double for the oracle
struct Bf16Data {
    std::vector<__nv_bfloat16> bits;
    std::vector<float> f;
    std::vector<double> d;
    Bf16Data(const size_t n, std::mt19937& rng) : bits(n), f(n), d(n) {
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (size_t i = 0; i < n; ++i) {
            bits[i] = __float2bfloat16(dist(rng));
            f[i] = __bfloat162float(bits[i]);
            d[i] = f[i];
        }
    }
};

// ---- The IOps of the usual attention on the tensor cores (attention_operations.h), and the tests' own ----------------

// The IOps of the online softmax in the scaled base-2 domain, the logit scale of the scores times log2(e) held by the
// IOps that use it, with the given score IOps and final IOp
template <typename Score, typename ScoreEdge, typename Final>
static auto log2Softmax(const float scale, const Score& score, const ScoreEdge& scoreEdge, const Final& finalOp) {
    const float s2 = scale * LOG2E;
    return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), ScaledRowMax::build(s2),
                      Exp2Difference::build(), MaxChanged::build(), Exp2ScaledProbability::build(s2),
                      Exp2ScaledEdgeProbability::build(s2), Add<float, float, float, UnaryType>::build(),
                      Mul<float, float, float, UnaryType>::build(), PackBf16x2::build(), InvSum::build(), finalOp);
}
template <typename Final>
static auto usualSoftmax(const float scale, const Final& finalOp) {
    return log2Softmax(scale, KeepScore::build(), MaskOutsideScore::build(), finalOp);
}
static auto usualSoftmax(const float scale) { return usualSoftmax(scale, Mul<float, float, float, UnaryType>::build()); }
static auto mmaProducts() { return make_tuple(MmaM16N8K16Bf16::build(), MmaM16N8K16Bf16::build()); }
static auto noStages() { return make_tuple(NoStage{}, NoStage{}, NoStage{}); }

// A float output of (bh, seq, HEAD_DIM), written as pairs: PerThreadWrite<ND::_3D, float2>
template <int HEAD_DIM>
static auto floatPairWrite(float* o, const int bh, const int seq) {
    return PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(o), PtrDims<ND::_3D>(HEAD_DIM / 2, seq, bh, 1, HEAD_DIM * sizeof(float))});
}

// Runs the FlashAttentionMmaDPP of these IOps, tiles and stagings
template <int HEAD_DIM, AttentionStaging QS, AttentionStaging KVS, int BQ, int BKV, int NW, typename QR, typename KR,
          typename VR, typename Stages, typename Products, typename Softmax, typename Output>
static void mma(Stream& stream, const FlashAttentionMmaDetails& details, const QR& q, const KR& k, const VR& v,
                const Stages& stages, const Products& products, const Softmax& softmax, const Output& output) {
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QS, KVS, QR, KR, VR, Stages, Products, Softmax, Output,
                                     BQ, BKV, NW>;
    executeOperations<DPP>(stream, details, q, k, v, stages, products, softmax, output);
}

// Runs the short FlashAttentionMmaDPP, which chooses its tiles, with the same arguments, and compares its output bitwise
// with full, the output of the full type of the tiles BQ x BKV x NW: they must be the ones of the automatic choice
template <int HEAD_DIM, AttentionStaging QS, AttentionStaging KVS, int BQ, int BKV, int NW, typename QR, typename KR,
          typename VR, typename Stages, typename Products, typename Softmax>
static void checkShortType(const std::string& name, Stream& stream, const FlashAttentionMmaDetails& details, const QR& q,
                           const KR& k, const VR& v, const Stages& stages, const Products& products, const Softmax& softmax,
                           const std::vector<float>& full) {
    using ShortDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QS, KVS>;
    constexpr int DEPTH = attention_mma_detail::DepthOfProducts<Products>::value;
    const FlashAttentionMmaTiles tiles = ShortDPP::template build_details<DEPTH>(details).tiles;
    if (tiles.blockQ != BQ || tiles.blockKV != BKV || tiles.numWarps != NW) {
        std::cout << "FAIL " << name << ": the short type chose " << tiles.blockQ << "x" << tiles.blockKV << "x"
                  << tiles.numWarps << ", expected " << BQ << "x" << BKV << "x" << NW << std::endl;
        ++failures;
        return;
    }
    DeviceBuffer<float> o(full.size());
    executeOperations<ShortDPP>(stream, details, q, k, v, stages, products, softmax,
                                floatPairWrite<HEAD_DIM>(o.ptr, details.batchHeads, details.seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    size_t unwritten = 0;
    for (const float x : got) unwritten += std::isnan(x) ? 1 : 0;
    const bool same = std::memcmp(got.data(), full.data(), full.size() * sizeof(float)) == 0;
    std::cout << ((same && unwritten == 0) ? "ok   " : "FAIL ") << name << ": short type, tiles " << BQ << "x" << BKV << "x"
              << NW << ", " << (same ? "bitwise equal to" : "DIFFERENT from") << " the full type, " << unwritten
              << " elements not written" << std::endl;
    failures += (same && unwritten == 0) ? 0 : 1;
}

// ALiBi in the scaled base-2 domain, column only: s * scale * log2(e) + slope * log2(e) * k. The bias -slope * (q - k)
// = -slope * q + slope * k, and the row term -slope * q is the same for every key of a row, so softmax does not see it
struct ALiBiParams {
    float scale2;   // the logit scale * log2(e)
    float slope2;   // the slope * log2(e)
};
struct ALiBiScore {
private:
    using SelfType = ALiBiScore;
public:
    FK_STATIC_STRUCT(ALiBiScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, ALiBiParams, float, ALiBiScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<0>(input) * params.scale2 + params.slope2 * static_cast<float>(get<2>(input));
    }
};
struct ALiBiEdgeScore {
private:
    using SelfType = ALiBiEdgeScore;
public:
    FK_STATIC_STRUCT(ALiBiEdgeScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, ALiBiParams, float, ALiBiEdgeScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<3>(input) ? -FLT_MAX : get<0>(input) * params.scale2 + params.slope2 * static_cast<float>(get<2>(input));
    }
};

// Gemma-2 soft capping in the natural base: cap * tanh(s * scale / cap); and the natural-base steps that go with it
// (__expf, and 0 for a masked score on every tile)
struct SoftCapParams {
    float scale;
    float cap;
};
struct SoftCapScore {
private:
    using SelfType = SoftCapScore;
public:
    FK_STATIC_STRUCT(SoftCapScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, SoftCapParams, float, SoftCapScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return params.cap * tanhf((get<0>(input) * params.scale) / params.cap);
    }
};
struct SoftCapEdgeScore {
private:
    using SelfType = SoftCapEdgeScore;
public:
    FK_STATIC_STRUCT(SoftCapEdgeScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, SoftCapParams, float, SoftCapEdgeScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<3>(input) ? -FLT_MAX : params.cap * tanhf((get<0>(input) * params.scale) / params.cap);
    }
};
struct FastExpDifference {
private:
    using SelfType = FastExpDifference;
public:
    FK_STATIC_STRUCT(FastExpDifference, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, FastExpDifference>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        return __expf(get<0>(input) - get<1>(input));
#else
        return std::exp(get<0>(input) - get<1>(input));
#endif
    }
};
struct FastExpEdgeDifference {
private:
    using SelfType = FastExpEdgeDifference;
public:
    FK_STATIC_STRUCT(FastExpEdgeDifference, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, FastExpEdgeDifference>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        if (get<0>(input) == -FLT_MAX) {
            return 0.f;
        }
#if defined(__CUDA_ARCH__)
        return __expf(get<0>(input) - get<1>(input));
#else
        return std::exp(get<0>(input) - get<1>(input));
#endif
    }
};
// The natural-base softmax of a score IOp that is not a shape (soft cap, a window): unscaled maxima, __expf, and the
// masked scores, which can be on any tile, give 0
template <typename Score, typename ScoreEdge>
static auto naturalSoftmax(const Score& score, const ScoreEdge& scoreEdge) {
    return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), FMax::build(), FastExpDifference::build(),
                      MaxChanged::build(), FastExpEdgeDifference::build(), FastExpEdgeDifference::build(),
                      Add<float, float, float, UnaryType>::build(), Mul<float, float, float, UnaryType>::build(),
                      PackBf16x2::build(), InvSum::build(), Mul<float, float, float, UnaryType>::build());
}

// A sliding window: the keys k with q - k >= window are masked (-FLT_MAX); the scores are scaled, natural base
struct WindowParams {
    float scale;
    int window;
};
struct WindowScore {
private:
    using SelfType = WindowScore;
public:
    FK_STATIC_STRUCT(WindowScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, WindowParams, float, WindowScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<1>(input) - get<2>(input) >= params.window ? -FLT_MAX : get<0>(input) * params.scale;
    }
};
struct WindowEdgeScore {
private:
    using SelfType = WindowEdgeScore;
public:
    FK_STATIC_STRUCT(WindowEdgeScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, WindowParams, float, WindowEdgeScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<3>(input) || get<1>(input) - get<2>(input) >= params.window ? -FLT_MAX : get<0>(input) * params.scale;
    }
};

// Sigmoid attention, o = sum_j sigmoid(s_ij) v_j: the probability of a score is its sigmoid (0 for a masked one), there is
// no correction (1, never rescaled) and no normalisation (the factor of a row is 1)
struct SigmoidProbability {
private:
    using SelfType = SigmoidProbability;
public:
    FK_STATIC_STRUCT(SigmoidProbability, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, float, float, SigmoidProbability>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        return get<0>(input) == -FLT_MAX ? 0.f : 1.f / (1.f + expf(-get<0>(input) * scale));
    }
};
struct NoCorrection {
private:
    using SelfType = NoCorrection;
public:
    FK_STATIC_STRUCT(NoCorrection, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, NoCorrection>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType) { return 1.f; }
};
struct NeverRescale {
private:
    using SelfType = NeverRescale;
public:
    FK_STATIC_STRUCT(NeverRescale, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, bool, NeverRescale>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType) { return false; }
};
struct UnitFactor {
private:
    using SelfType = UnitFactor;
public:
    FK_STATIC_STRUCT(UnitFactor, SelfType)
    using Parent = UnaryOperation<float, float, UnitFactor>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType) { return 1.f; }
};

// A product that scales its result: C + 2 (A B), the mma of A and B from a zero accumulator, doubled and added to C
struct TwiceMma {
private:
    using SelfType = TwiceMma;
public:
    FK_STATIC_STRUCT(TwiceMma, SelfType)
    static constexpr int DEPTH = MmaM16N8K16Bf16::DEPTH;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, TwiceMma>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        const float4 ab = MmaM16N8K16Bf16::exec(make_tuple(get<0>(input), get<1>(input), make_float4(0.f, 0.f, 0.f, 0.f)));
        const float4 c = get<2>(input);
        return make_float4(c.x + 2.f * ab.x, c.y + 2.f * ab.y, c.z + 2.f * ab.z, c.w + 2.f * ab.w);
    }
};

// A write of the output pairs in (batch, sequence, heads, HEAD_DIM) order (BSHD), from the DPP's (batch * heads, sequence,
// HEAD_DIM / 2) points: pair x of row y of plane z = b * heads + h
struct BshdPairWriteParams {
    float* data;
    int heads;
    int seq;
    int headDim;
    int planes;
};
struct BshdPairWrite {
private:
    using SelfType = BshdPairWrite;
public:
    FK_STATIC_STRUCT(BshdPairWrite, SelfType)
    using Parent = WriteOperation<float2, BshdPairWriteParams, float2, TF::DISABLED, BshdPairWrite>;
    DECLARE_WRITE_PARENT
    FK_HOST_DEVICE_FUSE void exec(const Point thread, const InputType input, const ParamsType& params) {
        const int b = thread.z / params.heads, h = thread.z % params.heads;
        float* const pair = params.data + (((long)b * params.seq + thread.y) * params.heads + h) * params.headDim + 2 * thread.x;
        pair[0] = input.x;
        pair[1] = input.y;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_x(const Point, const OperationDataType& opData) {
        return static_cast<uint>(opData.params.headDim / 2);
    }
    FK_HOST_DEVICE_FUSE uint num_elems_y(const Point, const OperationDataType& opData) {
        return static_cast<uint>(opData.params.seq);
    }
    FK_HOST_DEVICE_FUSE uint num_elems_z(const Point, const OperationDataType& opData) {
        return static_cast<uint>(opData.params.planes);
    }
};

// ---- The tests --------------------------------------------------------------------------------------------------------

// The usual attention, K and V copied (COPY), against the oracle and against the SIMT DPP, and the automatic choice of
// the tiles and of the split for these shapes: BQ64 / BKV64 with 4 warps, no split (fewer than 8 KV tiles per q-block)
template <int HEAD_DIM>
static void testMma(const char* name, const int bh, const int seqQ, const int seqK, const bool causal, const double tolOracle,
                    const double tolSimt, const unsigned seed) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const DeviceBuffer<float> fq(hq.f), fk(hk.f), fv(hv.f);
    DeviceBuffer<float> oMma(nQ), oSimt(nQ);

    Stream stream;
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const auto qRaw = makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRaw = makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto vRaw = makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seqK, HEAD_DIM);
    const auto stages = noStages();
    const auto products = mmaProducts();
    const auto softmax = usualSoftmax(scale);
    const auto output = floatPairWrite<HEAD_DIM>(oMma.ptr, bh, seqQ);
    using Raw = std::decay_t<decltype(kRaw)>;
    using MmaDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY,
                                        Raw, Raw, Raw, std::decay_t<decltype(stages)>, std::decay_t<decltype(products)>,
                                        std::decay_t<decltype(softmax)>, std::decay_t<decltype(output)>, 64, 64, 4>;
    const FlashAttentionMmaTiles tiles = flashAttentionMmaTiles<HEAD_DIM, AttentionStaging::COPY>(bh, seqQ, causal);
    const int splits = flashAttentionMmaSplits<MmaDPP>(bh, seqQ, seqK, causal);
    if (tiles.blockQ != 64 || tiles.blockKV != 64 || tiles.numWarps != 4 || splits != 1) {
        std::cout << "FAIL " << name << ": automatic choice " << tiles.blockQ << "x" << tiles.blockKV << "x" << tiles.numWarps
                  << ", " << splits << " splits, expected 64x64x4 and 1" << std::endl;
        ++failures;
    }
    executeOperations<MmaDPP>(stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kRaw, vRaw, stages, products,
                              softmax, output);

    // the SIMT DPP on the same values, as floats
    const auto qRead = makeAttentionRead(fq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRead = makeAttentionRead(fk.ptr, bh, seqK, HEAD_DIM);
    const auto vRead = makeAttentionRead(fv.ptr, bh, seqK, HEAD_DIM);
    const auto simtProducts = make_tuple(MulAccumulate::build(), MulAccumulate::build());
    const auto simtSoftmax = make_tuple(AttentionInit::build(), ScaleScore::build(scale), AttnMax::build(),
                                        ExpDifference::build(), ExpDifference::build(),
                                        Add<float, float, float, UnaryType>::build(),
                                        Mul<float, float, float, UnaryType>::build(), InvSum::build(),
                                        Mul<float, float, float, UnaryType>::build());
    const auto simtOutput = PerThreadWrite<ND::_3D, float>::build(
        RawPtr<ND::_3D, float>{oSimt.ptr, PtrDims<ND::_3D>(HEAD_DIM, seqQ, bh, 1, HEAD_DIM * sizeof(float))});
    using R = std::decay_t<decltype(qRead)>;
    executeOperations<FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, R, R, R, std::decay_t<decltype(simtProducts)>,
                                        std::decay_t<decltype(simtSoftmax)>, std::decay_t<decltype(simtOutput)>>>(
        stream, FlashAttentionDetails{bh, seqQ, seqK, causal}, qRead, kRead, vRead, simtProducts, simtSoftmax, simtOutput);
    stream.sync();
    gpuErrchk(cudaGetLastError());

    const std::vector<float> gotMma = oMma.download(), gotSimt = oSimt.download();
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
        name, stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kRaw, vRaw, stages, products, softmax, gotMma);
    double errMmaSimt = 0.0;
    for (size_t i = 0; i < nQ; ++i)
        errMmaSimt = std::max(errMmaSimt, (std::isnan(gotMma[i]) || std::isnan(gotSimt[i])) ? 1e300
                                                                                             : std::abs(gotMma[i] - gotSimt[i]));
    const std::string base = name;
    report(base + " MMA vs double oracle", maxError(gotMma, dref), tolOracle);
    report(base + " SIMT vs double oracle", maxError(gotSimt, dref), 5e-6);
    report(base + " MMA vs SIMT", errMmaSimt, tolSimt);
}

/* The split-KV pair: FlashAttentionMmaSplitKVDPP writes the unnormalized partials of `splits` KV chunks and its CombineDPP
 * merges them and applies the epilogue, as the unsplit FlashAttentionMmaDPP does with its final IOp. On the bf16-rounded
 * inputs, against the double oracle, with the bound of the unsplit kernel (tol): the split only changes the maximum each
 * probability is computed against before its bf16 rounding, so its error is of the same order. With the epilogue o * 2 +
 * 0.5 the output must be within 2 * tol of 2 * oracle + 0.5 (the unsplit DPP's too): an epilogue the combine dropped
 * would miss it by about |o + 0.5|, far more. The shapes are under-filled (bh * numQ is a few blocks and every q-block has
 * at least 8 KV tiles), so flashAttentionMmaSplits must split them. */
template <int HEAD_DIM>
static void testMmaSplit(const char* name, const int bh, const int seqQ, const int seqK, const bool causal, const double tol,
                         const unsigned seed) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    DeviceBuffer<float> oRef(nQ), oSplit(nQ), oSplitId(nQ);

    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const auto qRaw = makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRaw = makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto vRaw = makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seqK, HEAD_DIM);
    using Raw = std::decay_t<decltype(kRaw)>;
    const auto stages = noStages();
    const auto products = mmaProducts();
    const auto epilogue = Mul<float>::build(2.f).then(Add<float>::build(0.5f));
    const auto softmax = usualSoftmax(scale, Mul<float, float, float, UnaryType>::build().then(epilogue));
    const auto output = floatPairWrite<HEAD_DIM>(oRef.ptr, bh, seqQ);
    using Stages = std::decay_t<decltype(stages)>;
    using Products = std::decay_t<decltype(products)>;
    using Softmax = std::decay_t<decltype(softmax)>;
    using Epi = std::decay_t<decltype(epilogue)>;
    using MmaDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY,
                                        Raw, Raw, Raw, Stages, Products, Softmax, std::decay_t<decltype(output)>, 64, 64, 4>;
    // the softmax IOps keep the row maxima in base 2 (ScaledRowMax, Exp2Difference): the split's LOG2D is true
    using SplitDPP = FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, true, AttentionStaging::COPY,
                                                 AttentionStaging::COPY, Raw, Raw, Raw, Stages, Products, Softmax, 64, 64, 4>;
    static_assert(std::is_same_v<typename SplitDPP::template CombineDPP<float, Epi>,
                                 FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, float, HEAD_DIM, true, Epi>>,
                  "the combine of a split DPP has its log domain, and the output type and epilogue it is given");
    const int splits = flashAttentionMmaSplits<MmaDPP>(bh, seqQ, seqK, causal);
    if (splits < 2) {
        std::cout << "FAIL " << name << ": flashAttentionMmaSplits gave " << splits << " for an under-filled grid" << std::endl;
        ++failures;
    }
    const int s = splits < 2 ? 2 : splits;
    DeviceBuffer<float> partial(flashAttentionMmaPartialFloats(bh, seqQ, s, HEAD_DIM));

    Stream stream;
    executeOperations<MmaDPP>(stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kRaw, vRaw, stages, products,
                              softmax, output);
    const FlashAttentionMmaDetails splitDetails{bh, seqQ, seqK, causal, BlockSparsity{}, partial.ptr, s};
    executeOperations<SplitDPP>(stream, splitDetails, qRaw, kRaw, vRaw, stages, products, softmax);
    executeOperations<typename SplitDPP::template CombineDPP<float, Epi>>(stream, partial.ptr, oSplit.ptr, bh, seqQ, s,
                                                                          epilogue);
    executeOperations<SplitDPP>(stream, splitDetails, qRaw, kRaw, vRaw, stages, products, softmax);
    executeOperations<typename SplitDPP::template CombineDPP<float>>(stream, partial.ptr, oSplitId.ptr, bh, seqQ, s);
    stream.sync();
    gpuErrchk(cudaGetLastError());

    const std::string base = name;
    report(base + " split + combine vs double oracle", maxError(oSplitId.download(), dref), tol);
    report(base + " split + combine, epilogue o*2+0.5, vs 2*oracle+0.5", maxError(oSplit.download(), dref, 2.0, 0.5), 2 * tol);
    report(base + " unsplit, epilogue o*2+0.5, vs 2*oracle+0.5", maxError(oRef.download(), dref, 2.0, 0.5), 2 * tol);
}

// K and V quantised with one fp32 scale per token (int8, or fp8 e4m3), copied as bytes and staged with
// TokenDequantStage<T> (COPY_THEN_STAGE), on the tiles of the automatic choice; the oracle reads the dequantised values
// rounded to bf16, as the stage gives them to the tensor cores
template <int HEAD_DIM, int BQ, typename T>
static void testMmaQuant(const char* name, const int bh, const int seqQ, const int seqK, const bool causal, const double tol,
                         const unsigned seed) {
    constexpr bool FP8 = !std::is_same_v<T, int8_t>;
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM, nTok = (size_t)bh * seqK;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<int8_t> k8(nK), v8(nK);
    std::vector<float> kSc(nTok), vSc(nTok);
    if constexpr (FP8) {
        quantizeKVCacheFp8Host(hk.f.data(), k8.data(), kSc.data(), (int)nTok, HEAD_DIM);
        quantizeKVCacheFp8Host(hv.f.data(), v8.data(), vSc.data(), (int)nTok, HEAD_DIM);
    } else {
        quantizeKVCacheHost(hk.f.data(), k8.data(), kSc.data(), (int)nTok, HEAD_DIM);
        quantizeKVCacheHost(hv.f.data(), v8.data(), vSc.data(), (int)nTok, HEAD_DIM);
    }
    const auto dequant = [&](const std::vector<int8_t>& b, const std::vector<float>& sc) {
        std::vector<double> r(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            float x;
            if constexpr (FP8) {
                __nv_fp8_e4m3 f8;
                f8.__x = static_cast<__nv_fp8_storage_t>(b[i]);
                x = static_cast<float>(f8);
            } else {
                x = static_cast<float>(b[i]);
            }
            r[i] = __bfloat162float(__float2bfloat16(x * sc[i / HEAD_DIM]));
        }
        return r;
    };
    std::vector<double> dref;
    cpuAttention(hq.d, dequant(k8, kSc), dequant(v8, vSc), dref, bh, seqQ, seqK, HEAD_DIM,
                 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits);
    const DeviceBuffer<int8_t> bk8(k8), bv8(v8);
    const DeviceBuffer<float> bkS(kSc), bvS(vSc);
    DeviceBuffer<float> o(nQ);

    const FlashAttentionMmaTiles tiles = flashAttentionMmaTiles<HEAD_DIM, AttentionStaging::COPY_THEN_STAGE>(bh, seqQ, causal);
    if (tiles.blockQ != BQ || tiles.blockKV != 32 || tiles.numWarps != 4) {
        std::cout << "FAIL " << name << ": automatic choice " << tiles.blockQ << "x" << tiles.blockKV << "x" << tiles.numWarps
                  << ", expected " << BQ << "x32x4" << std::endl;
        ++failures;
    }
    Stream stream;
    const auto qRaw = makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kBytes = makeAttentionRead<int8_t>(bk8.ptr, bh, seqK, HEAD_DIM);
    const auto vBytes = makeAttentionRead<int8_t>(bv8.ptr, bh, seqK, HEAD_DIM);
    const auto stages = make_tuple(NoStage{}, TokenDequantStage<T>::build({bkS.ptr, seqK}),
                                   TokenDequantStage<T>::build({bvS.ptr, seqK}));
    const auto softmax = usualSoftmax(rsqrtf(static_cast<float>(HEAD_DIM)));
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY_THEN_STAGE, BQ, 32, 4>(
        stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kBytes, vBytes, stages, mmaProducts(), softmax,
        floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    report(name, maxError(got, dref), tol);
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY_THEN_STAGE, BQ, 32, 4>(
        name, stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kBytes, vBytes, stages, mmaProducts(),
        softmax, got);
}

// The register schedule (REGISTERS): float reads through their exec, Q fused with Mul(0.5) (read.then(Mul)), packed to
// bf16 pairs by the PackBf16x2 stage; the oracle on 0.5 * q (exact in bf16: the inputs are bf16 values)
template <int HEAD_DIM>
static void testMmaRegisters(const char* name, const int bh, const int seqQ, const int seqK, const bool causal,
                             const double tol, const unsigned seed) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<double> halfQ(nQ), dref;
    for (size_t i = 0; i < nQ; ++i) halfQ[i] = 0.5 * hq.d[i];
    cpuAttention(halfQ, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<float> fq(hq.f), fk(hk.f), fv(hv.f);
    DeviceBuffer<float> o(nQ);

    Stream stream;
    const auto qRead = makeAttentionRead(fq.ptr, bh, seqQ, HEAD_DIM).then(Mul<float>::build(0.5f));
    const auto kRead = makeAttentionRead(fk.ptr, bh, seqK, HEAD_DIM);
    const auto vRead = makeAttentionRead(fv.ptr, bh, seqK, HEAD_DIM);
    const auto stages = make_tuple(PackBf16x2::build(), PackBf16x2::build(), PackBf16x2::build());
    constexpr int BQ = HEAD_DIM <= 64 ? 128 : 64;
    const auto softmax = usualSoftmax(rsqrtf(static_cast<float>(HEAD_DIM)));
    mma<HEAD_DIM, AttentionStaging::REGISTERS, AttentionStaging::REGISTERS, BQ, 32, 4>(
        stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRead, kRead, vRead, stages, mmaProducts(), softmax,
        floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    report(name, maxError(got, dref), tol);
    checkShortType<HEAD_DIM, AttentionStaging::REGISTERS, AttentionStaging::REGISTERS, BQ, 32, 4>(
        name, stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRead, kRead, vRead, stages, mmaProducts(), softmax,
        got);
}

// ALiBi and soft capping as score IOps (COPY, D64, BQ64 / BKV64)
static void testMmaScoreMods(const double tol) {
    constexpr int HEAD_DIM = 64;
    const int bh = 2, seqQ = 200, seqK = 200;
    std::mt19937 rng(31);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const auto qRaw = makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRaw = makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto vRaw = makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seqK, HEAD_DIM);
    Stream stream;
    for (const bool causal : {false, true}) {
        // ALiBi, slope 0.25: the scores in base 2 already scaled, so the row maximum and the probability use the scale 1
        const float slope = 0.25f;
        std::vector<double> dref;
        cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal,
                     [&](const double s, const int i, const int j) { return s - slope * (i - j); });
        DeviceBuffer<float> o(nQ);
        const ALiBiParams alibi{scale * LOG2E, slope * LOG2E};
        const auto softmax = make_tuple(AttentionInit::build(), ALiBiScore::build(alibi), ALiBiEdgeScore::build(alibi),
                                        FMax::build(), FMax::build(), Exp2Difference::build(), MaxChanged::build(),
                                        Exp2ScaledProbability::build(1.f), Exp2ScaledEdgeProbability::build(1.f),
                                        Add<float, float, float, UnaryType>::build(),
                                        Mul<float, float, float, UnaryType>::build(), PackBf16x2::build(), InvSum::build(),
                                        Mul<float, float, float, UnaryType>::build());
        mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
            stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kRaw, vRaw, noStages(), mmaProducts(), softmax,
            floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
        stream.sync();
        report(std::string("FA-MMA ALiBi score IOps d64 s200") + (causal ? " causal" : " dense"), maxError(o.download(), dref),
               tol);
    }
    for (const bool causal : {false, true}) {
        // soft capping at 2: in the natural base
        const float cap = 2.f;
        std::vector<double> dref;
        cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal,
                     [&](const double s, const int, const int) { return cap * std::tanh(s / cap); });
        DeviceBuffer<float> o(nQ);
        const SoftCapParams softCap{scale, cap};
        mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
            stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, qRaw, kRaw, vRaw, noStages(), mmaProducts(),
            naturalSoftmax(SoftCapScore::build(softCap), SoftCapEdgeScore::build(softCap)),
            floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
        stream.sync();
        report(std::string("FA-MMA soft-cap score IOps d64 s200") + (causal ? " causal" : " dense"),
               maxError(o.download(), dref), tol);
    }
    gpuErrchk(cudaGetLastError());
}

// Block sparsity with a sliding window: the block mask skips the KV tiles outside the window (makeSlidingWindowBlockMask
// at the tiles' granularity, 64 x 64), the window score IOps mask the keys inside the tiles that it keeps; causal
static void testMmaSlidingWindow(const double tol) {
    constexpr int HEAD_DIM = 64;
    const int bh = 2, seq = 512, window = 100;
    std::mt19937 rng(41);
    const size_t n = (size_t)bh * seq * HEAD_DIM;
    const Bf16Data hq(n, rng), hk(n, rng), hv(n, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seq, seq, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), true,
                 [&](const double s, const int i, const int j) { return i - j >= window ? -INFINITY : s; });
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const std::vector<unsigned char> mask = makeSlidingWindowBlockMask(bh, seq, seq, window, 64, 64);
    const DeviceBuffer<unsigned char> dmask(mask);
    DeviceBuffer<float> o(n);
    BlockSparsity sparse;
    sparse.mask = dmask.ptr;
    sparse.nQBlocks = (seq + 63) / 64;
    sparse.nKVBlocks = (seq + 63) / 64;
    sparse.maskBQ = 64;
    sparse.maskBKV = 64;
    const WindowParams win{rsqrtf(static_cast<float>(HEAD_DIM)), window};
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
        stream, FlashAttentionMmaDetails{bh, seq, seq, true, sparse}, makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seq, HEAD_DIM),
        makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seq, HEAD_DIM), makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seq, HEAD_DIM),
        noStages(), mmaProducts(), naturalSoftmax(WindowScore::build(win), WindowEdgeScore::build(win)),
        floatPairWrite<HEAD_DIM>(o.ptr, bh, seq));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    report("FA-MMA block sparsity + sliding window 100, d64 s512 causal", maxError(o.download(), dref), tol);
}

// The short type on the tiles that the other tests do not reach (128x64, 64x128, 128x128 with 8 warps): the full type of
// the tiles against the oracle, and the short type bitwise equal to it. With maskBlock > 0, a sliding window of that
// block granularity: the choice must take it into account (causal D64 s1024 is 64x128 without a mask, and 64x64 with a
// mask of 64 x 64 blocks, which 64x128 does not divide)
template <int HEAD_DIM, int BQ, int BKV, int NW>
static void testMmaShortTiles(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                              const double tol, const unsigned seed, const int maskBlock = 0, const int window = 0) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<double> dref;
    const int limit = maskBlock > 0 ? window : seqQ + seqK;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal,
                 [&](const double s, const int i, const int j) { return i - j >= limit ? -INFINITY : s; });
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const std::vector<unsigned char> mask = maskBlock > 0
        ? makeSlidingWindowBlockMask(bh, seqQ, seqK, window, maskBlock, maskBlock) : std::vector<unsigned char>(1, 1);
    const DeviceBuffer<unsigned char> dmask(mask);
    FlashAttentionMmaDetails details{bh, seqQ, seqK, causal};
    if (maskBlock > 0) {
        details.sparse.mask = dmask.ptr;
        details.sparse.nQBlocks = (seqQ + maskBlock - 1) / maskBlock;
        details.sparse.nKVBlocks = (seqK + maskBlock - 1) / maskBlock;
        details.sparse.maskBQ = maskBlock;
        details.sparse.maskBKV = maskBlock;
    }
    const auto qRaw = makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRaw = makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto vRaw = makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seqK, HEAD_DIM);
    const WindowParams win{rsqrtf(static_cast<float>(HEAD_DIM)), limit};
    const auto softmax = naturalSoftmax(WindowScore::build(win), WindowEdgeScore::build(win));
    DeviceBuffer<float> o(nQ);
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, NW>(
        stream, details, qRaw, kRaw, vRaw, noStages(), mmaProducts(), softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    report(name, maxError(got, dref), tol);
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, NW>(
        name, stream, details, qRaw, kRaw, vRaw, noStages(), mmaProducts(), softmax, got);
}

// attention_mma_detail::AutomaticTiles is exactly the set of the tiles that flashAttentionMmaTiles returns, over the
// shapes and the mask granularities on both sides of every threshold of the choice (host only)
template <typename... Tiles>
static std::vector<FlashAttentionMmaTiles> tilesOf(const TypeList<Tiles...>&) {
    return { FlashAttentionMmaTiles{Tiles::BLOCK_Q, Tiles::BLOCK_KV, Tiles::NUM_WARPS}... };
}
template <int HEAD_DIM, AttentionStaging KVS, int DEPTH = 16>
static void testAutomaticTiles(const std::string& staging) {
    const std::vector<FlashAttentionMmaTiles> listed = tilesOf(attention_mma_detail::AutomaticTiles<HEAD_DIM, KVS, DEPTH>{});
    std::vector<size_t> reached(listed.size(), 0);
    size_t outside = 0;
    const unsigned char anyMask = 1;
    for (const int bh : {1, 8, 63, 64, 128, 512}) {
        for (const int seqQ : {1, 512, 1023, 1024, 4095, 4096, 8191, 8192, 16383, 16384, 65536}) {
            for (const bool causal : {false, true}) {
                for (const int maskBlock : {0, 32, 64, 128, 256}) {
                    BlockSparsity sparse;
                    if (maskBlock > 0) {
                        sparse.mask = &anyMask;
                        sparse.maskBQ = maskBlock;
                        sparse.maskBKV = maskBlock;
                    }
                    const FlashAttentionMmaTiles t = flashAttentionMmaTiles<HEAD_DIM, KVS, DEPTH>(bh, seqQ, causal, sparse);
                    bool found = false;
                    for (size_t i = 0; i < listed.size(); ++i) {
                        if (t.blockQ == listed[i].blockQ && t.blockKV == listed[i].blockKV && t.numWarps == listed[i].numWarps) {
                            ++reached[i];
                            found = true;
                        }
                    }
                    outside += found ? 0 : 1;
                }
            }
        }
    }
    const size_t never = static_cast<size_t>(std::count(reached.begin(), reached.end(), size_t{0}));
    const bool ok = outside == 0 && never == 0;
    std::cout << (ok ? "ok   " : "FAIL ") << "AutomaticTiles d" << HEAD_DIM << " " << staging << ": " << listed.size()
              << " tiles, " << never << " never chosen, " << outside << " choices outside the list" << std::endl;
    failures += ok ? 0 : 1;
}
template <int HEAD_DIM>
static void testAutomaticTilesOfHeadDim() {
    testAutomaticTiles<HEAD_DIM, AttentionStaging::COPY>("COPY");
    testAutomaticTiles<HEAD_DIM, AttentionStaging::COPY_THEN_STAGE>("COPY_THEN_STAGE");
    testAutomaticTiles<HEAD_DIM, AttentionStaging::REGISTERS>("REGISTERS");
    if constexpr (HEAD_DIM % 64 == 0) {
        testAutomaticTiles<HEAD_DIM, AttentionStaging::COPY, 32>("COPY, products of DEPTH 32");
    }
}

// What must throw, before any launch: tiles outside AutomaticTiles (std::logic_error), and through the short type the
// checks of the full one: a mask granularity that no tile divides, and a split workspace (std::invalid_argument)
template <typename Exception, typename Call>
static void expectThrow(const std::string& name, const Call& call) {
    bool thrown = false;
    try {
        call();
    } catch (const Exception&) {
        thrown = true;
    }
    std::cout << (thrown ? "ok   " : "FAIL ") << name << (thrown ? " throws" : " does not throw") << std::endl;
    failures += thrown ? 0 : 1;
}
static void testMmaShortThrows() {
    constexpr int HEAD_DIM = 64;
    constexpr AttentionStaging COPY = AttentionStaging::COPY;
    const int bh = 1, seq = 64;
    const DeviceBuffer<__nv_bfloat16> b((size_t)bh * seq * HEAD_DIM);
    DeviceBuffer<float> o((size_t)bh * seq * HEAD_DIM);
    const DeviceBuffer<unsigned char> mask(std::vector<unsigned char>(4, 1));
    const auto raw = makeAttentionRead<__nv_bfloat16>(b.ptr, bh, seq, HEAD_DIM);
    const auto softmax = usualSoftmax(rsqrtf(static_cast<float>(HEAD_DIM)));
    const auto output = floatPairWrite<HEAD_DIM>(o.ptr, bh, seq);
    Stream stream;
    const auto runShort = [&](const FlashAttentionMmaDetails& details) {
        executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM>>(stream, details, raw, raw, raw, noStages(),
                                                                               mmaProducts(), softmax, output);
    };
    const FlashAttentionMmaDetails dense{bh, seq, seq, false};
    FlashAttentionMmaDetails fineMask = dense, split = dense;
    fineMask.sparse = BlockSparsity{mask.ptr, 2, 2, 32, 32};
    split.splits = 2;
    // a std::invalid_argument is a std::logic_error too: the first one must not be the full type's
    expectThrow<std::logic_error>("FA-MMA tiles outside AutomaticTiles (32x32x4)", [&] {
        try {
            attention_mma_detail::executeChosen<HEAD_DIM, COPY, COPY>(attention_mma_detail::AutomaticTiles<HEAD_DIM, COPY>{},
                stream, dense, FlashAttentionMmaTiles{32, 32, 4}, raw, raw, raw, noStages(), mmaProducts(), softmax, output);
        } catch (const std::invalid_argument&) {
        }
    });
    expectThrow<std::invalid_argument>("FA-MMA short type, mask of 32 x 32 blocks", [&] { runShort(fineMask); });
    expectThrow<std::invalid_argument>("FA-MMA short type, splits in the details", [&] { runShort(split); });
    stream.sync();
    gpuErrchk(cudaGetLastError());
}

// The output in (batch, sequence, heads, HEAD_DIM) order through another write (BshdPairWrite), 2 batches of 3 heads
static void testMmaTransposedOutput(const double tol) {
    constexpr int HEAD_DIM = 64, B = 2, H = 3, BH = B * H, S = 96;
    std::mt19937 rng(51);
    const size_t n = (size_t)BH * S * HEAD_DIM;
    const Bf16Data hq(n, rng), hk(n, rng), hv(n, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, BH, S, S, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), false);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    DeviceBuffer<float> o(n);
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
        stream, FlashAttentionMmaDetails{BH, S, S, false}, makeAttentionRead<__nv_bfloat16>(bq.ptr, BH, S, HEAD_DIM),
        makeAttentionRead<__nv_bfloat16>(bk.ptr, BH, S, HEAD_DIM), makeAttentionRead<__nv_bfloat16>(bv.ptr, BH, S, HEAD_DIM),
        noStages(), mmaProducts(), usualSoftmax(rsqrtf(static_cast<float>(HEAD_DIM))),
        BshdPairWrite::build(BshdPairWriteParams{o.ptr, H, S, HEAD_DIM, BH}));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    double maxErr = 0.0;
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h)
            for (int s = 0; s < S; ++s)
                for (int d = 0; d < HEAD_DIM; ++d) {
                    const float g = got[(((size_t)b * S + s) * H + h) * HEAD_DIM + d];
                    const double ref = dref[(((size_t)(b * H + h)) * S + s) * HEAD_DIM + d];
                    maxErr = std::max(maxErr, std::isnan(g) ? 1e300 : std::abs((double)g - ref));
                }
    report("FA-MMA transposed (BSHD) output through another write, d64 s96", maxErr, tol);
}

// Sigmoid attention: the softmax steps replaced (SigmoidProbability, NoCorrection, NeverRescale, UnitFactor); the
// error is relative to the largest output, which is a sum of up to seqK terms
static void testMmaSigmoid(const double relTol) {
    constexpr int HEAD_DIM = 64;
    const int bh = 2, seqQ = 80, seqK = 136;
    std::mt19937 rng(61);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Bf16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    Stream stream;
    for (const bool causal : {false, true}) {
        const int sk = causal ? seqQ : seqK;   // causal with seqQ == seqK
        std::vector<double> dref;
        cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, sk, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal, nullptr, true);
        DeviceBuffer<float> o(nQ);
        const auto softmax = make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                                        FMax::build(), NoCorrection::build(), NeverRescale::build(),
                                        SigmoidProbability::build(scale), SigmoidProbability::build(scale),
                                        Add<float, float, float, UnaryType>::build(),
                                        Mul<float, float, float, UnaryType>::build(), PackBf16x2::build(),
                                        UnitFactor::build(), Mul<float, float, float, UnaryType>::build());
        mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
            stream, FlashAttentionMmaDetails{bh, seqQ, sk, causal}, makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seqQ, HEAD_DIM),
            makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, sk, HEAD_DIM), makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, sk, HEAD_DIM),
            noStages(), mmaProducts(), softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
        stream.sync();
        double largest = 0.0;
        for (const double r : dref) largest = std::max(largest, std::abs(r));
        report(std::string("FA-MMA sigmoid attention d64") + (causal ? " causal s80" : " s80->s136") +
                   " (error relative to the largest output)",
               maxError(o.download(), dref) / largest, relTol);
    }
    gpuErrchk(cudaGetLastError());
}

// A product that scales its result (TwiceMma as the P V product): the output is 2 * oracle
static void testMmaScaledProduct(const double tol) {
    constexpr int HEAD_DIM = 128;
    const int bh = 2, seq = 130;
    std::mt19937 rng(71);
    const size_t n = (size_t)bh * seq * HEAD_DIM;
    const Bf16Data hq(n, rng), hk(n, rng), hv(n, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seq, seq, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), true);
    const DeviceBuffer<__nv_bfloat16> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    DeviceBuffer<float> o(n);
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 64, 4>(
        stream, FlashAttentionMmaDetails{bh, seq, seq, true}, makeAttentionRead<__nv_bfloat16>(bq.ptr, bh, seq, HEAD_DIM),
        makeAttentionRead<__nv_bfloat16>(bk.ptr, bh, seq, HEAD_DIM), makeAttentionRead<__nv_bfloat16>(bv.ptr, bh, seq, HEAD_DIM),
        noStages(), make_tuple(MmaM16N8K16Bf16::build(), TwiceMma::build()),
        usualSoftmax(rsqrtf(static_cast<float>(HEAD_DIM))), floatPairWrite<HEAD_DIM>(o.ptr, bh, seq));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    report("FA-MMA P V product that doubles its result, d128 s130 causal, vs 2*oracle", maxError(o.download(), dref, 2.0),
           2 * tol);
}

// ---- FP8: both products on e4m3 tensor cores (MmaM16N8K32E4m3) ----------------------------------------------------------

// Whether every architecture that this file is compiled for has the FP8 product (__CUDA_ARCH_LIST__: 890 for sm_89)
constexpr bool fp8ProductCompiles() {
#if defined(__CUDA_ARCH_LIST__)
    for (const int arch : { __CUDA_ARCH_LIST__ }) {
        if (arch < 890) return false;
    }
    return true;
#else
    return false;
#endif
}

// Values in e4m3 with one scale for all of them, so that the largest |x| becomes largestFp8 (e4m3 ends at 448): the bytes
// for the kernel, and their exact values as doubles for the oracle
struct Fp8Data {
    std::vector<__nv_fp8_e4m3> bits;
    std::vector<double> d;
    float scale = 1.f;
    explicit Fp8Data(const std::vector<float>& x, const float largestFp8 = 448.f) : bits(x.size()), d(x.size()) {
        float largest = 0.f;
        for (const float e : x) largest = std::max(largest, std::abs(e));
        scale = largest / largestFp8;
        for (size_t i = 0; i < x.size(); ++i) {
            bits[i].__x = __nv_cvt_float_to_fp8(x[i] / scale, __NV_SATFINITE, __NV_E4M3);
            d[i] = static_cast<double>(static_cast<float>(bits[i])) * scale;
        }
    }
};

/* The usual attention with both products in FP8, Q, K and V in e4m3 with one scale each: the full type of the tiles
 * against the oracle of the dequantised values, and the short type, which must choose these tiles, bitwise equal to it.
 * With window > 0, a causal sliding window: the block mask of 64 x 64 blocks skips the tiles outside it, and the score IOps
 * mask the keys inside the others. The output is a * o + b, the epilogue fused with the final IOp. */
template <int HEAD_DIM, int BQ, int BKV>
static void checkMmaFp8(const std::string& name, const Fp8Data& hq, const Fp8Data& hk, const Fp8Data& hv, const int bh,
                        const int seqQ, const int seqK, const bool causal, const int window, const float a, const float b,
                        const double tol, const double meanTol) {
    std::vector<double> dref;
    const int limit = window > 0 ? window : seqQ + seqK;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal,
                 [&](const double s, const int i, const int j) { return i - j >= limit ? -INFINITY : s; });
    const DeviceBuffer<__nv_fp8_e4m3> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const std::vector<unsigned char> mask = window > 0 ? makeSlidingWindowBlockMask(bh, seqQ, seqK, window, 64, 64)
                                                       : std::vector<unsigned char>(1, 1);
    const DeviceBuffer<unsigned char> dmask(mask);
    FlashAttentionMmaDetails details{bh, seqQ, seqK, causal};
    if (window > 0) details.sparse = BlockSparsity{dmask.ptr, (seqQ + 63) / 64, (seqK + 63) / 64, 64, 64};

    const auto q = makeAttentionRead<__nv_fp8_e4m3>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto k = makeAttentionRead<__nv_fp8_e4m3>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto v = makeAttentionRead<__nv_fp8_e4m3>(bv.ptr, bh, seqK, HEAD_DIM);
    const auto products = make_tuple(MmaM16N8K32E4m3::build(), MmaM16N8K32E4m3::build());
    // the scales of Q and K are in the scale of the softmax, the one of V in the factor of a row
    const float scale2 = rsqrtf(static_cast<float>(HEAD_DIM)) * LOG2E * hq.scale * hk.scale;
    const WindowParams win{1.f, limit};
    const auto add = Add<float, float, float, UnaryType>::build();
    const auto mul = Mul<float, float, float, UnaryType>::build();
    const auto probability = Exp2ScaledEdgeProbability::build(scale2);   // on every tile: the window masks inside them
    const auto softmax = make_tuple(AttentionInit::build(), WindowScore::build(win), WindowEdgeScore::build(win),
                                    FMax::build(), ScaledShiftedRowMax::build({scale2, 8.f}), Exp2Difference::build(),
                                    MaxChanged::build(), probability, probability, add, mul, PackE4m3x4::build(),
                                    InvSum::build().then(Mul<float>::build(hv.scale)),
                                    mul.then(Mul<float>::build(a)).then(Add<float>::build(b)));
    DeviceBuffer<float> o(dref.size());
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        stream, details, q, k, v, noStages(), products, softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    double sum = 0.0;
    for (size_t i = 0; i < got.size(); ++i) sum += std::abs((double)got[i] - ((double)a * dref[i] + b));
    report(name, maxError(got, dref, a, b), tol * a);
    report(name + ", mean error", sum / static_cast<double>(got.size()), meanTol * a);
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        name, stream, details, q, k, v, noStages(), products, softmax, got);
}

/* Random inputs. The bound of the largest error: rounding to e4m3 changes a probability by at most 1/17 of it, and
 * |v| <= 1, so an output is off by less than 0.0625. The mean error is far smaller, because the errors of many keys cancel
 * (between 3.8e-4 and 1.8e-3 in these cases, on an RTX 5050 and an RTX 4090): its bound finds what the first one hides. */
template <int HEAD_DIM, int BQ, int BKV>
static void testMmaFp8(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                       const unsigned seed, const int window = 0, const float a = 1.f, const float b = 0.f) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Fp8Data hq(Bf16Data(nQ, rng).f), hk(Bf16Data(nK, rng).f), hv(Bf16Data(nK, rng).f);
    checkMmaFp8<HEAD_DIM, BQ, BKV>(name, hq, hk, hv, bh, seqQ, seqK, causal, window, a, b, 0.0625, 4e-3);
}

/* One key far above all the others: its score is 8, the ones of the other keys are 0. Each of these has a probability of
 * 2^-11.5 relative to the maximum, which e4m3 rounds to 0, but together they have much of the weight: 26 % for 1023 others,
 * 58 % for 4095. Its v is 0 and theirs is 1, so the output is that weight. It needs the shift of ScaledShiftedRowMax:
 * without it the output is 0.
 * All the products of the P V sum are equal: 0.0859375, the shifted probability in e4m3, times largestV, the e4m3 value of
 * v = 1. The error is small only if the sum keeps all their bits: 14 for 1023 products of 22 (largestV = 256), 19 for 4095
 * of 38.5 (largestV = 448). */
template <int HEAD_DIM, int BQ, int BKV>
static void testMmaFp8PeakedRow(const std::string& name, const int seqK, const float largestV) {
    static_assert(HEAD_DIM == 64, "the score of ones and ones is sqrt(HEAD_DIM) = 8");
    const int seqQ = 64;
    std::vector<float> q((size_t)seqQ * HEAD_DIM, 1.f), k((size_t)seqK * HEAD_DIM, 0.f), v((size_t)seqK * HEAD_DIM, 1.f);
    std::fill(k.begin(), k.begin() + HEAD_DIM, 1.f);
    std::fill(v.begin(), v.begin() + HEAD_DIM, 0.f);
    checkMmaFp8<HEAD_DIM, BQ, BKV>(name, Fp8Data(q), Fp8Data(k), Fp8Data(v, largestV), 1, seqQ, seqK, false, 0, 1.f, 0.f,
                                   4e-3, 4e-3);
}

// A B + C of one FP8 product, minus C, where every element of A and of B is 1: 32, if the sum loses nothing
template <typename Product>
__global__ void keptOfOnesKernel(const float c, float* const kept) {
    constexpr uint32_t ONES = 0x38383838u;   // four times 1 in e4m3
    const float4 d = Product::exec(make_tuple(make_uint4(ONES, ONES, ONES, ONES), make_uint2(ONES, ONES),
                                              make_float4(c, c, c, c)));
    kept[threadIdx.x] = d.x - c;
}

// The significant bits that the sum of the FP8 product has on this GPU, measured: it loses a product of 1 when it is
// 2^bits. The comment of MmaM16N8K32E4m3 has the results of two GPUs
template <typename Product>
static int significantBitsOfSum() {
    const DeviceBuffer<float> kept(32);
    int bits = 0;
    for (; bits < 32; ++bits) {
        keptOfOnesKernel<Product><<<1, 32>>>(std::ldexp(1.f, bits), kept.ptr);
        gpuErrchk(cudaGetLastError());
        if (kept.download() != std::vector<float>(32, 32.f)) break;
    }
    return bits;
}

// The pack of P on known values: 256 and 448 are e4m3 values, 1000 saturates, 2^-9 is the smallest one, half of it and
// 1.0625 are ties, rounded to the even neighbour
static void testPackE4m3x4() {
    const uint32_t large = PackE4m3x4::exec(make_tuple(256.f, 448.f, 1000.f, 0.001953125f));
    const uint32_t small = PackE4m3x4::exec(make_tuple(-1.f, 0.f, 0.0009765625f, 1.0625f));
    const bool ok = large == 0x017e7e78u && small == 0x380000b8u;
    std::cout << (ok ? "ok   " : "FAIL ") << "PackE4m3x4: 0x" << std::hex << large << " 0x" << small << std::dec << std::endl;
    failures += ok ? 0 : 1;
}

// ---- fp16: the same DPP with the product, the pack and the output of fp16 ------------------------------------------------

// Random fp16-rounded inputs: the bits for the kernel, and the value as a double for the oracle
struct F16Data {
    std::vector<__half> bits;
    std::vector<double> d;
    F16Data(const size_t n, std::mt19937& rng) : bits(n), d(n) {
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (size_t i = 0; i < n; ++i) {
            bits[i] = __float2half_rn(dist(rng));
            d[i] = __half2float(bits[i]);
        }
    }
};

// The usual attention with both products in fp16, against the oracle: a float output with the tiles BQ x BKV, which must be
// the ones that the short type chooses, and an fp16 output, which must have the bits of the float one rounded to fp16
template <int HEAD_DIM, int BQ, int BKV>
static void testMmaF16(const char* name, const int bh, const int seqQ, const int seqK, const bool causal, const double tol,
                       const unsigned seed) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const F16Data hq(nQ, rng), hk(nK, rng), hv(nK, rng);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<__half> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    DeviceBuffer<float> o(nQ);
    DeviceBuffer<__half> o16(nQ);
    Stream stream;
    const FlashAttentionMmaDetails details{bh, seqQ, seqK, causal};
    const auto qRaw = makeAttentionRead<__half>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto kRaw = makeAttentionRead<__half>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto vRaw = makeAttentionRead<__half>(bv.ptr, bh, seqK, HEAD_DIM);
    const auto products = make_tuple(MmaM16N8K16F16::build(), MmaM16N8K16F16::build());
    const float s2 = rsqrtf(static_cast<float>(HEAD_DIM)) * LOG2E;
    const auto softmax = make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                                    ScaledRowMax::build(s2), Exp2Difference::build(), MaxChanged::build(),
                                    Exp2ScaledProbability::build(s2), Exp2ScaledEdgeProbability::build(s2),
                                    Add<float, float, float, UnaryType>::build(), Mul<float, float, float, UnaryType>::build(),
                                    PackF16x2::build(), InvSum::build(), Mul<float, float, float, UnaryType>::build());
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        stream, details, qRaw, kRaw, vRaw, noStages(), products, softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM>>(
        stream, details, qRaw, kRaw, vRaw, noStages(), products, softmax,
        Float2ToF16x2::build().then(PerThreadWrite<ND::_3D, uint>::build(RawPtr<ND::_3D, uint>{
            reinterpret_cast<uint*>(o16.ptr), PtrDims<ND::_3D>(HEAD_DIM / 2, seqQ, bh, 1, HEAD_DIM * sizeof(__half))})));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    report(std::string(name) + " vs double oracle", maxError(got, dref), tol);
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        name, stream, details, qRaw, kRaw, vRaw, noStages(), products, softmax, got);
    const std::vector<__half> got16 = o16.download();
    size_t different = 0;
    for (size_t i = 0; i < nQ; ++i) {
        const __half rounded = __float2half_rn(got[i]);
        different += std::memcmp(&rounded, &got16[i], sizeof(__half)) != 0 ? 1 : 0;
    }
    std::cout << (different == 0 ? "ok   " : "FAIL ") << name << ": fp16 output, " << different << " of " << nQ
              << " elements are not the float output rounded" << std::endl;
    failures += different == 0 ? 0 : 1;
}

// The packs on the host: 1 and 0.5; a tie to even and the smallest subnormal; an overflow to infinity
static void testPackF16x2() {
    const uint32_t a = PackF16x2::exec(make_tuple(1.f, 0.5f)), b = PackF16x2::exec(make_tuple(1.00048828125f, 5.9604645e-8f));
    const uint32_t c = Float2ToF16x2::exec(make_float2(-2.f, 65520.f));
    const bool ok = a == 0x38003c00u && b == 0x00013c00u && c == 0x7c00c000u;
    std::cout << (ok ? "ok   " : "FAIL ") << "PackF16x2, Float2ToF16x2: 0x" << std::hex << a << " 0x" << b << " 0x" << c
              << std::dec << std::endl;
    failures += ok ? 0 : 1;
}

// The tests above are templates and this one too, so that no FP8 kernel is instantiated when COMPILES is false
template <bool COMPILES>
static void testFp8Products() {
    if constexpr (COMPILES) {
        testMmaFp8<64, 64, 128>("FA-MMA FP8 dense d64 b2 s512", 2, 512, 512, false, 81);
        testMmaFp8<64, 64, 128>("FA-MMA FP8 dense d64 ragged s67/s333", 2, 67, 333, false, 82);
        testMmaFp8<64, 64, 64>("FA-MMA FP8 causal d64 ragged s301", 2, 301, 301, true, 83);
        testMmaFp8<64, 64, 128>("FA-MMA FP8 causal d64 b1 s4096", 1, 4096, 4096, true, 84);
        testMmaFp8<128, 64, 64>("FA-MMA FP8 dense d128 ragged s70/s300", 2, 70, 300, false, 85);
        testMmaFp8<128, 64, 64>("FA-MMA FP8 causal d128 b2 s200", 2, 200, 200, true, 86);
        testMmaFp8<128, 64, 128>("FA-MMA FP8 dense d128 b1 s2048->s260", 1, 2048, 260, false, 87);
        testMmaFp8<256, 64, 64>("FA-MMA FP8 causal d256 b1 s130", 1, 130, 130, true, 88);
        testMmaFp8<64, 64, 64>("FA-MMA FP8 block mask 64x64, window 100, causal d64 b2 s512", 2, 512, 512, true, 89, 100);
        testMmaFp8<128, 64, 64>("FA-MMA FP8 epilogue o*2+0.5, dense d128 b2 s96", 2, 96, 96, false, 90, 0, 2.f, 0.5f);
        testMmaFp8PeakedRow<64, 64, 128>("FA-MMA FP8 one key 8 above 1023 others, d64", 1024, 256.f);
        const int bits = significantBitsOfSum<MmaM16N8K32E4m3>();
        std::cout << "FA-MMA FP8: the sum of the FP8 product has " << bits << " significant bits on this GPU" << std::endl;
        if (bits >= 24) {   // as many as fp32
            testMmaFp8PeakedRow<64, 64, 128>("FA-MMA FP8 one key 8 above 4095 others, d64", 4096, 448.f);
        } else {
            std::cout << "FA-MMA FP8 one key 8 above 4095 others, d64: LEFT OUT on this GPU, its sum needs 19 bits"
                      << std::endl;
        }
    } else {
        std::cout << "FA-MMA FP8: LEFT OUT at compile time, this test is compiled for a GPU older than sm_89, which has no FP8 "
                     "tensor cores" << std::endl;
    }
}

// ---- int8: both products on integer tensor cores (MmaM16N8K32S8S32, MmaM16N8K32U8S8F32) ----------------------------------

// Values in int8 with one scale for all of them, the largest |x| at 127: the bytes for the kernel, and as doubles for the
// oracle
struct Int8Data {
    std::vector<int8_t> bits;
    std::vector<double> d;
    float scale = 1.f;
    explicit Int8Data(const std::vector<float>& x) : bits(x.size()), d(x.size()) {
        float largest = 0.f;
        for (const float e : x) largest = std::max(largest, std::abs(e));
        scale = largest / 127.f;
        for (size_t i = 0; i < x.size(); ++i) {
            bits[i] = static_cast<int8_t>(std::nearbyint(x[i] / scale));
            d[i] = static_cast<double>(bits[i]) * scale;
        }
    }
};
static auto int8Products() { return make_tuple(MmaM16N8K32S8S32::build(), MmaM16N8K32U8S8F32::build()); }

// The same maximum for every row, whatever the scores are
struct FixedRowMax {
private:
    using SelfType = FixedRowMax;
public:
    FK_STATIC_STRUCT(FixedRowMax, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, float, float, FixedRowMax>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType, const ParamsType& maximum) { return maximum; }
};

/* The integers of both products, bit by bit. With a fixed maximum for all rows and no normaliser, every output is the
 * integer sum_j round(255 p_ij) v_j with p_ij = 2^(s_ij * scale - maximum), and s_ij the integer q_i . k_j: the oracle
 * computes it in integers. The bytes are random over the whole range, -128 too. gain is the standard deviation of the scaled
 * scores: 1 gives many probabilities that are 0 in u8, 0.25 many above 127, which are negative if a product takes P for s8.
 * ex2.approx has a relative error, so a 255 p closer than 1e-4 to a tie may be rounded either way: a row with n such keys
 * may differ by n * 128. The test counts the other rows, which must be equal. */
template <int HEAD_DIM, int BQ, int BKV>
static void testMmaInt8Integers(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                                const double gain, const unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(-128, 127);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    std::vector<int8_t> hq(nQ), hk(nK), hv(nK);
    for (std::vector<int8_t>* x : { &hq, &hk, &hv }) {
        for (int8_t& e : *x) e = static_cast<int8_t>(byte(rng));
    }
    const auto keys = [&](const int row) { return causal ? std::min(row + 1, seqK) : seqK; };
    std::vector<int> scores((size_t)bh * seqQ * seqK, 0);
    int largest = -(1 << 30);
    for (int b = 0; b < bh; ++b) {
        for (int i = 0; i < seqQ; ++i) {
            for (int j = 0; j < keys(i); ++j) {
                int s = 0;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    s += hq[((size_t)b * seqQ + i) * HEAD_DIM + d] * hk[((size_t)b * seqK + j) * HEAD_DIM + d];
                }
                scores[((size_t)b * seqQ + i) * seqK + j] = s;
                largest = std::max(largest, s);
            }
        }
    }
    // the standard deviation of a random byte is 73.9
    const float scale = static_cast<float>(gain * LOG2E / (73.9 * 73.9 * std::sqrt((double)HEAD_DIM)));
    const float maximum = static_cast<float>(largest) * scale;

    const DeviceBuffer<int8_t> bq(hq), bk(hk), bv(hv);
    DeviceBuffer<float> o(nQ);
    const auto softmax = make_tuple(AttentionInit::build(), S32Score::build(), S32MaskOutsideScore::build(), FMax::build(),
                                    FixedRowMax::build(maximum), NoCorrection::build(), NeverRescale::build(),
                                    Exp2ScaledProbability::build(scale), Exp2ScaledEdgeProbability::build(scale),
                                    Add<float, float, float, UnaryType>::build(), Mul<float, float, float, UnaryType>::build(),
                                    PackU8x4::build(), UnitFactor::build(), Mul<float, float, float, UnaryType>::build());
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        stream, FlashAttentionMmaDetails{bh, seqQ, seqK, causal}, makeAttentionRead<int8_t>(bq.ptr, bh, seqQ, HEAD_DIM),
        makeAttentionRead<int8_t>(bk.ptr, bh, seqK, HEAD_DIM), makeAttentionRead<int8_t>(bv.ptr, bh, seqK, HEAD_DIM),
        noStages(), int8Products(), softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();

    size_t wrong = 0, equalRows = 0;
    std::vector<int64_t> want(HEAD_DIM), size(HEAD_DIM);
    for (size_t row = 0; row < (size_t)bh * seqQ; ++row) {
        std::fill(want.begin(), want.end(), 0);
        std::fill(size.begin(), size.end(), 0);
        int ties = 0;
        for (int j = 0; j < keys(static_cast<int>(row % seqQ)); ++j) {
            const float x = std::fma(static_cast<float>(scores[row * seqK + j]), scale, -maximum);
            const double p = 255.0 * std::exp2((double)x);
            ties += std::abs(p - std::floor(p) - 0.5) < 1e-4 ? 1 : 0;
            const int64_t u8 = static_cast<int64_t>(std::nearbyint(p));
            const int8_t* v = hv.data() + ((row / seqQ) * seqK + j) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) {
                want[d] += u8 * v[d];
                size[d] += std::abs(u8 * v[d]);
            }
        }
        for (int d = 0; d < HEAD_DIM; ++d) {
            const float expected = static_cast<float>(want[d]), output = got[row * HEAD_DIM + d];
            // the fp32 sums are exact as long as no partial sum can pass 2^24
            wrong += (size[d] < (1 << 24) && std::abs(output - expected) <= 128.f * ties) ? 0 : 1;
        }
        equalRows += ties == 0 ? 1 : 0;
    }
    const bool ok = wrong == 0 && equalRows * 2 > (size_t)bh * seqQ;
    std::cout << (ok ? "ok   " : "FAIL ") << name << ": " << wrong << " wrong integers of " << got.size() << ", " << equalRows
              << " of " << (size_t)bh * seqQ << " rows compared bitwise" << std::endl;
    failures += ok ? 0 : 1;
}

// The IOps of the usual attention in int8, for inputs with these scales
static auto int8Softmax(const int headDim, const float scaleQ, const float scaleK, const float scaleV) {
    // the scales of Q and K are in the scale of the softmax, the one of V and the 255 of PackU8x4 in the factor of a row
    const float scale2 = rsqrtf(static_cast<float>(headDim)) * LOG2E * scaleQ * scaleK;
    return make_tuple(AttentionInit::build(), S32Score::build(), S32MaskOutsideScore::build(), FMax::build(),
                      ScaledRowMax::build(scale2), Exp2Difference::build(), MaxChanged::build(),
                      Exp2ScaledProbability::build(scale2), Exp2ScaledEdgeProbability::build(scale2),
                      Add<float, float, float, UnaryType>::build(), Mul<float, float, float, UnaryType>::build(),
                      PackU8x4::build(), InvSum::build().then(Mul<float>::build(scaleV / 255.f)),
                      Mul<float, float, float, UnaryType>::build());
}

/* The usual attention with both products in int8, Q, K and V in int8 with one scale each: random inputs, the full type of
 * the tiles against the oracle of the dequantised values, and the short type, which must choose these tiles, bitwise equal
 * to it. Rounding to u8 moves a probability by at most 1/510 of the largest one of its row, and most of these errors cancel.
 * Computed on the CPU with the same IOps, the largest error of these cases is 1.5e-3 and the mean error is between 4.0e-5
 * and 1.3e-4. */
template <int HEAD_DIM, int BQ, int BKV>
static void testMmaInt8(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                        const unsigned seed) {
    std::mt19937 rng(seed);
    const size_t nQ = (size_t)bh * seqQ * HEAD_DIM, nK = (size_t)bh * seqK * HEAD_DIM;
    const Int8Data hq(Bf16Data(nQ, rng).f), hk(Bf16Data(nK, rng).f), hv(Bf16Data(nK, rng).f);
    std::vector<double> dref;
    cpuAttention(hq.d, hk.d, hv.d, dref, bh, seqQ, seqK, HEAD_DIM, 1.0 / std::sqrt((double)HEAD_DIM), causal);
    const DeviceBuffer<int8_t> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    const FlashAttentionMmaDetails details{bh, seqQ, seqK, causal};
    const auto q = makeAttentionRead<int8_t>(bq.ptr, bh, seqQ, HEAD_DIM);
    const auto k = makeAttentionRead<int8_t>(bk.ptr, bh, seqK, HEAD_DIM);
    const auto v = makeAttentionRead<int8_t>(bv.ptr, bh, seqK, HEAD_DIM);
    const auto softmax = int8Softmax(HEAD_DIM, hq.scale, hk.scale, hv.scale);
    DeviceBuffer<float> o(dref.size());
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        stream, details, q, k, v, noStages(), int8Products(), softmax, floatPairWrite<HEAD_DIM>(o.ptr, bh, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const std::vector<float> got = o.download();
    double sum = 0.0;
    for (size_t i = 0; i < got.size(); ++i) sum += std::abs((double)got[i] - dref[i]);
    report(name, maxError(got, dref), 4e-3);
    report(name + ", mean error", sum / static_cast<double>(got.size()), 3e-4);
    checkShortType<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, BQ, BKV, 4>(
        name, stream, details, q, k, v, noStages(), int8Products(), softmax, got);
}

/* The limit of the format, as the comment of PackU8x4 gives it: one key with a high score, the others with score 0. Its v is
 * 0 and theirs is 1, so the exact output is the weight of the others. In u8 each of them is round(255 e^-score). */
static void testMmaInt8OneHighScore(const std::string& name, const int seqK, const float score) {
    constexpr int HEAD_DIM = 64;
    const int seqQ = 64;
    std::vector<float> q((size_t)seqQ * HEAD_DIM, score / 8.f), k((size_t)seqK * HEAD_DIM, 0.f), v((size_t)seqK * HEAD_DIM, 1.f);
    std::fill(k.begin(), k.begin() + HEAD_DIM, 1.f);
    std::fill(v.begin(), v.begin() + HEAD_DIM, 0.f);
    const Int8Data hq(q), hk(k), hv(v);
    const DeviceBuffer<int8_t> bq(hq.bits), bk(hk.bits), bv(hv.bits);
    DeviceBuffer<float> o(q.size());
    Stream stream;
    mma<HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, 64, 128, 4>(
        stream, FlashAttentionMmaDetails{1, seqQ, seqK, false}, makeAttentionRead<int8_t>(bq.ptr, 1, seqQ, HEAD_DIM),
        makeAttentionRead<int8_t>(bk.ptr, 1, seqK, HEAD_DIM), makeAttentionRead<int8_t>(bv.ptr, 1, seqK, HEAD_DIM), noStages(),
        int8Products(), int8Softmax(HEAD_DIM, hq.scale, hk.scale, hv.scale), floatPairWrite<HEAD_DIM>(o.ptr, 1, seqQ));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    const double others = seqK - 1, p = std::exp(-(double)score), sum = 1.0 + others * p;
    const std::vector<double> inU8(q.size(), others * std::nearbyint(255.0 * p) / 255.0 / sum);
    std::ostringstream text;
    text << name << ": the output in u8 is " << inU8[0] << ", the exact one " << others * p / sum;
    report(text.str(), maxError(o.download(), inU8), 1e-5);
}

// The pack of P on known values: the largest one, 0, 0.5 (127.5 is the only tie, 128 its even neighbour) and 0.25; then the
// two sides of 0.5 / 255, the limit of the format, and of 1.5 / 255
static void testPackU8x4() {
    const uint32_t large = PackU8x4::exec(make_tuple(1.f, 0.f, 0.5f, 0.25f));
    const uint32_t small = PackU8x4::exec(make_tuple(0.00195f, 0.00197f, 0.00588f, 0.0059f));
    const bool ok = large == 0x408000ffu && small == 0x02010100u;
    std::cout << (ok ? "ok   " : "FAIL ") << "PackU8x4: 0x" << std::hex << large << " 0x" << small << std::dec << std::endl;
    failures += ok ? 0 : 1;
}

static void testInt8Products() {
    testMmaInt8Integers<64, 64, 128>("FA-MMA int8 integers dense d64 b2 s512", 2, 512, 512, false, 1.0, 101);
    testMmaInt8Integers<64, 64, 128>("FA-MMA int8 integers dense d64 ragged s67/s333", 2, 67, 333, false, 0.25, 102);
    testMmaInt8Integers<64, 64, 64>("FA-MMA int8 integers causal d64 ragged s301", 2, 301, 301, true, 0.25, 103);
    testMmaInt8Integers<128, 64, 64>("FA-MMA int8 integers dense d128 ragged s70/s300", 2, 70, 300, false, 0.25, 104);
    testMmaInt8Integers<128, 64, 64>("FA-MMA int8 integers causal d128 b2 s200", 2, 200, 200, true, 1.0, 105);
    testMmaInt8Integers<128, 64, 128>("FA-MMA int8 integers dense d128 b1 s2048->s260", 1, 2048, 260, false, 0.25, 106);
    testMmaInt8Integers<256, 64, 64>("FA-MMA int8 integers causal d256 b1 s130", 1, 130, 130, true, 0.25, 107);
    testMmaInt8<64, 64, 128>("FA-MMA int8 dense d64 b2 s512", 2, 512, 512, false, 111);
    testMmaInt8<64, 64, 128>("FA-MMA int8 dense d64 ragged s67/s333", 2, 67, 333, false, 112);
    testMmaInt8<64, 64, 64>("FA-MMA int8 causal d64 ragged s301", 2, 301, 301, true, 113);
    testMmaInt8<64, 64, 128>("FA-MMA int8 causal d64 b1 s4096", 1, 4096, 4096, true, 114);
    testMmaInt8<128, 64, 64>("FA-MMA int8 dense d128 ragged s70/s300", 2, 70, 300, false, 115);
    testMmaInt8<128, 64, 64>("FA-MMA int8 causal d128 b2 s200", 2, 200, 200, true, 116);
    testMmaInt8<128, 64, 128>("FA-MMA int8 dense d128 b1 s2048->s260", 1, 2048, 260, false, 117);
    testMmaInt8OneHighScore("FA-MMA int8 one key 8 above 1023 others", 1024, 8.f);
    testMmaInt8OneHighScore("FA-MMA int8 one key 6 above 4095 others", 4096, 6.f);
}

int launch() {
    int device = 0, major = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 8) {
        std::cout << "FlashAttentionMmaDPP needs sm_80 or newer (ldmatrix, cp.async, bf16 mma): skipped on this device" << std::endl;
        return 0;
    }
    // Measured on an RTX 4090 (sm_89) and an RTX 5050 (sm_120): the largest error of the MMA kernel against the double oracle over these seven cases is 1.21e-3 (causal, d128)
    // and its largest difference to the SIMT kernel 1.21e-3; the bound keeps a margin of 2.5x.
    constexpr double TOL = 3e-3;
    testMma<64>("FA-MMA dense d64 b2 s64", 2, 64, 64, false, TOL, TOL, 11);
    testMma<64>("FA-MMA causal d64 b2 s256", 2, 256, 256, true, TOL, TOL, 12);
    testMma<64>("FA-MMA dense d64 ragged s67/s131", 2, 67, 131, false, TOL, TOL, 13);
    testMma<64>("FA-MMA dense d64 cross s32->s96", 2, 32, 96, false, TOL, TOL, 14);
    testMma<128>("FA-MMA dense d128 b1 s128", 1, 128, 128, false, TOL, TOL, 15);
    testMma<128>("FA-MMA causal d128 b2 s200", 2, 200, 200, true, TOL, TOL, 16);
    testMma<128>("FA-MMA dense d128 ragged s70/s300", 2, 70, 300, false, TOL, TOL, 17);
    testMmaSplit<64>("FA-MMA split-KV d64 b2 s64->s1024", 2, 64, 1024, false, TOL, 21);
    testMmaSplit<64>("FA-MMA split-KV causal d64 b1 s1024", 1, 1024, 1024, true, TOL, 22);
    testMmaSplit<128>("FA-MMA split-KV d128 ragged b2 s70->s1500", 2, 70, 1500, false, TOL, 23);
    testMmaQuant<64, 128, int8_t>("FA-MMA int8 K/V staged d64 causal s256", 2, 256, 256, true, TOL, 31);
    testMmaQuant<128, 128, int8_t>("FA-MMA int8 K/V staged d128 ragged s70/s300", 2, 70, 300, false, TOL, 32);
    testMmaQuant<64, 128, __nv_fp8_e4m3>("FA-MMA fp8 e4m3 K/V staged d64 dense s128", 2, 128, 128, false, TOL, 33);
    testMmaQuant<128, 64, __nv_fp8_e4m3>("FA-MMA fp8 e4m3 K/V staged d128 causal s200", 2, 200, 200, true, TOL, 34);
    testMmaRegisters<64>("FA-MMA register schedule, Q read.then(Mul(0.5)), d64 causal s200", 2, 200, 200, true, TOL, 35);
    testMmaRegisters<128>("FA-MMA register schedule, Q read.then(Mul(0.5)), d128 ragged s70/s300", 2, 70, 300, false, TOL, 36);
    testMmaScoreMods(TOL);
    testMmaSlidingWindow(TOL);
    testMmaTransposedOutput(TOL);
    testMmaSigmoid(1e-2);
    testMmaScaledProduct(TOL);
    // the short type: the rest of the tiles of the automatic choice, a block-sparse mask, the list of the tiles, the throws
    testMmaShortTiles<64, 128, 64, 4>("FA-MMA tiles 128x64 dense d64 b64 s1024->s96", 64, 1024, 96, false, TOL, 51);
    testMmaShortTiles<64, 64, 128, 4>("FA-MMA tiles 64x128 causal d64 b2 s1024", 2, 1024, 1024, true, TOL, 52);
    testMmaShortTiles<128, 128, 128, 8>("FA-MMA tiles 128x128x8 dense d128 b1 s16384->s200", 1, 16384, 200, false, TOL, 53);
    testMmaShortTiles<64, 64, 64, 4>("FA-MMA block mask 64x64, window 100, causal d64 b2 s1024", 2, 1024, 1024, true, TOL, 54,
                                     64, 100);
    testAutomaticTilesOfHeadDim<32>();
    testAutomaticTilesOfHeadDim<64>();
    testAutomaticTilesOfHeadDim<96>();
    testAutomaticTilesOfHeadDim<128>();
    testAutomaticTilesOfHeadDim<160>();
    testAutomaticTilesOfHeadDim<192>();
    testMmaShortThrows();
    // fp16, by the operations alone. Measured on an RTX 4090 (sm_89) and an RTX 5050 (sm_120): the largest error over these six
    // cases is 1.34e-4 (causal, d128). The bound keeps a margin of 3x, and the bf16 kernel would not pass it (1.21e-3 above)
    constexpr double TOL_F16 = 4e-4;
    testMmaF16<64, 64, 64>("FA-MMA fp16 dense d64 b2 s256", 2, 256, 256, false, TOL_F16, 61);
    testMmaF16<64, 64, 64>("FA-MMA fp16 causal d64 b2 s512", 2, 512, 512, true, TOL_F16, 62);
    testMmaF16<64, 64, 64>("FA-MMA fp16 dense d64 ragged s67/s333", 2, 67, 333, false, TOL_F16, 63);
    testMmaF16<128, 64, 64>("FA-MMA fp16 dense d128 b2 s256", 2, 256, 256, false, TOL_F16, 64);
    testMmaF16<128, 64, 64>("FA-MMA fp16 causal d128 b2 s200", 2, 200, 200, true, TOL_F16, 65);
    testMmaF16<128, 64, 64>("FA-MMA fp16 dense d128 ragged s70/s301", 2, 70, 301, false, TOL_F16, 66);
    testPackF16x2();
    testPackE4m3x4();
    testFp8Products<fp8ProductCompiles()>();
    testPackU8x4();
    testInt8Products();
    if (failures == 0) { return 0; }
    std::cout << failures << " FlashAttentionMmaDPP check(s) FAILED" << std::endl;
    return -1;
}
