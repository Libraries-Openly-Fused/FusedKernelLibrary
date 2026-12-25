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

#ifndef FK_UTEST_FLASH_ATTENTION_TMEM_COMMON_H
#define FK_UTEST_FLASH_ATTENTION_TMEM_COMMON_H

/* What the tests of FlashAttentionTmemDPP have in common: how the emulated products find the elements of their matrices,
 * the data, the oracle, the IOps of the calls and the device buffers. */

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_tmem.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace fk;

constexpr float LOG2E = 1.4426950408889634f;
constexpr int WARP = 32, LANES = 128, TENSOR_COLUMNS = 512;

static int failures = 0;
static void report(const std::string& name, const bool ok, const std::string& what) {
    std::cout << (ok ? "Running test " : "FAIL ") << name << (ok ? ": Success!! " : ": ") << what << std::endl;
    failures += ok ? 0 : 1;
}

// The end of the name of a check of FlashAttentionTmemDPP: what is not the default
template <int SCORE_COLUMNS, int TILE_KEYS>
static std::string nameOfTiles() {
    return (TILE_KEYS == 128 ? "" : ", tiles of " + std::to_string(TILE_KEYS) + " keys") +
           (SCORE_COLUMNS == TILE_KEYS ? "" : ", S in parts of " + std::to_string(SCORE_COLUMNS));
}

// ---- The matrices in shared memory -------------------------------------------------------------------------------------

// How a product reads a matrix in shared memory: as the PTX ISA says, or with one of the mistakes that the tests look for
struct Reading {
    bool swizzle = true;   // false: the pieces of 16 bytes where they would be without swizzle
    bool strides = true;   // false: the leading stride and the stride exchanged
    bool order = true;     // false: a transposed matrix read as one that is not, and the other way round
};

/* The address of an element of a matrix in shared memory, from the descriptor of the matrix (PTX ISA, "Shared memory
 * descriptor" and "Major-ness supported by Strides"): the element k of the row i, or, if the matrix is transposed, the
 * element i of the row k. The stride is the distance of 8 rows, and the leading stride the one of two parts of a row, a line
 * (64 or 128 bytes) each. The swizzle exchanges the 16-byte pieces of a line. */
static __host__ __device__ uint32_t elementAddress(const uint64_t descriptor, const bool transposed, const int i,
                                                   const int k, const int bytes, const Reading reading = Reading{}) {
    const uint32_t start = static_cast<uint32_t>(descriptor & 0x7fff) << 4;
    const uint32_t bits16 = static_cast<uint32_t>((descriptor >> 16) & 0x7fff) << 4;
    const uint32_t bits32 = static_cast<uint32_t>((descriptor >> 32) & 0x3fff) << 4;
    const uint32_t leading = reading.strides ? bits16 : bits32, stride = reading.strides ? bits32 : bits16;
    const uint32_t line = (descriptor >> 61) == 2 ? 128 : 64;
    const bool rows = transposed == reading.order;
    const uint32_t row = static_cast<uint32_t>(rows ? k : i);
    const uint32_t byte = static_cast<uint32_t>((rows ? i : k) * bytes);
    const uint32_t address = start + row / 8 * stride + row % 8 * line + byte / line * leading + byte % line;
    return reading.swizzle ? address ^ (((address >> 7) & (line / 16 - 1)) << 4) : address;
}

static __host__ __device__ float valueOf(const __nv_fp8_e4m3 x) { return static_cast<float>(x); }
static __host__ __device__ float valueOf(const __nv_bfloat16 x) { return __bfloat162float(x); }

// ---- The data and the oracle ---------------------------------------------------------------------------------------------

// Random values, or given ones, in bf16 or in e4m3 with one scale (the largest |x| becomes 448, or largestFp8): the
// elements for the DPP, and their exact values for the oracle
template <typename T>
struct Operand {
    std::vector<T> bits;
    std::vector<double> exact;
    float scale = 1.f;
    explicit Operand(const std::vector<float>& x, const float largestFp8 = 448.f) : bits(x.size()), exact(x.size()) {
        if constexpr (sizeof(T) == 1) {
            float largest = 0.f;
            for (const float e : x) largest = std::max(largest, std::abs(e));
            scale = largest / largestFp8;
        }
        for (size_t i = 0; i < x.size(); ++i) {
            if constexpr (sizeof(T) == 1) bits[i].__x = __nv_cvt_float_to_fp8(x[i] / scale, __NV_SATFINITE, __NV_E4M3);
            else bits[i] = __float2bfloat16(x[i]);
            exact[i] = static_cast<double>(valueOf(bits[i])) * scale;
        }
    }
};
static std::vector<float> randomValues(const int bh, const int seq, const int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> values(-1.f, 1.f);
    std::vector<float> x(static_cast<size_t>(bh) * seq * d);
    for (float& e : x) e = values(rng);
    return x;
}

// The change of a score of the oracle, with the row and the key
using ScoreChange = std::function<double(double, int, int)>;

// softmax(Q K^T / sqrt(D)) V in double precision; zeros for a row without keys (all its scores -INFINITY)
template <int D>
static std::vector<double> oracle(const FlashAttentionMmaDetails& details, const std::vector<double>& q,
                                  const std::vector<double>& k, const std::vector<double>& v, const ScoreChange& change) {
    std::vector<double> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D, 0.0);
    std::vector<double> s(details.seqK);
    for (int h = 0; h < details.batchHeads; ++h) {
        const double* const kh = k.data() + static_cast<size_t>(h) * details.seqK * D;
        const double* const vh = v.data() + static_cast<size_t>(h) * details.seqK * D;
        for (int row = 0; row < details.seqQ; ++row) {
            const size_t firstOfRow = (static_cast<size_t>(h) * details.seqQ + row) * D;
            const int end = details.causal ? std::min(details.seqK, row + 1) : details.seqK;
            double largest = -INFINITY, sum = 0.0;
            for (int key = 0; key < end; ++key) {
                double dot = 0.0;
                for (int e = 0; e < D; ++e) dot += q[firstOfRow + e] * kh[static_cast<size_t>(key) * D + e];
                s[key] = change ? change(dot / std::sqrt(static_cast<double>(D)), row, key) : dot / std::sqrt(static_cast<double>(D));
                largest = std::max(largest, s[key]);
            }
            if (largest == -INFINITY) continue;
            for (int key = 0; key < end; ++key) {
                const double p = std::exp(s[key] - largest);
                sum += p;
                for (int e = 0; e < D; ++e) out[firstOfRow + e] += p * vh[static_cast<size_t>(key) * D + e];
            }
            for (int e = 0; e < D; ++e) out[firstOfRow + e] /= sum;
        }
    }
    return out;
}

// ---- The IOps of the calls ------------------------------------------------------------------------------------------------

// Scores that depend on their position, to check the row and the key that the DPP gives to the score IOps: bias times the
// distance from the diagonal is added to them, and the keys at a distance of window or more are masked
//
// Their scale is a power of two. Then the score of a masked key, -FLT_MAX, times the scale is exactly the maximum of a row
// that has no key, and 2^(score * scale - maximum) would be 1: only the edge probability gives the 0 of a masked key
static float nearPowerOfTwo(const float x) { return std::exp2(std::round(std::log2(x))); }
struct BandParams {
    float bias;
    int window;
};
struct BandScore {
private:
    using SelfType = BandScore;
public:
    FK_STATIC_STRUCT(BandScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, BandParams, float, BandScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        const int distance = get<1>(input) > get<2>(input) ? get<1>(input) - get<2>(input) : get<2>(input) - get<1>(input);
        return distance >= params.window ? -FLT_MAX : get<0>(input) + params.bias * static_cast<float>(distance);
    }
};
struct BandEdgeScore {
private:
    using SelfType = BandEdgeScore;
public:
    FK_STATIC_STRUCT(BandEdgeScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, BandParams, float, BandEdgeScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<3>(input) ? -FLT_MAX : BandScore::exec(make_tuple(get<0>(input), get<1>(input), get<2>(input)), params);
    }
};

// The softmax of the usual attention for Q, K and V of type T. The FP8 one shifts the maximum by 8 (ScaledShiftedRowMax)
template <typename T, typename Score, typename ScoreEdge, typename Probability>
static auto softmaxOf(const float scale2, const float scaleV, const Score& score, const ScoreEdge& scoreEdge,
                      const Probability& probability) {
    const auto add = Add<float, float, float, UnaryType>::build();
    const auto mul = Mul<float, float, float, UnaryType>::build();
    const auto edgeProbability = Exp2ScaledEdgeProbability::build(scale2);
    if constexpr (sizeof(T) == 1) {
        return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), ScaledShiftedRowMax::build({ scale2, 8.f }),
                          Exp2Difference::build(), MaxChanged::build(), probability, edgeProbability, add, mul,
                          PackE4m3x4::build(), InvSum::build().then(Mul<float>::build(scaleV)), mul);
    } else {
        return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), ScaledRowMax::build(scale2),
                          Exp2Difference::build(), MaxChanged::build(), probability, edgeProbability, add, mul,
                          PackBf16x2::build(), InvSum::build(), mul);
    }
}

// The same with the pair forms of the IOps that work on the values of a row; probability is a pair form too
template <typename T, typename Score, typename ScoreEdge, typename Probability>
static auto softmaxOfPairs(const float scale2, const float scaleV, const Score& score, const ScoreEdge& scoreEdge,
                           const Probability& probability) {
    const auto edgeProbability = Exp2ScaledEdgeProbabilityPair::build(scale2);
    if constexpr (sizeof(T) == 1) {
        return make_tuple(AttentionInitPair::build(), score, scoreEdge, FMax::build(),
                          ScaledShiftedRowMax::build({ scale2, 8.f }), Exp2Difference::build(), MaxChanged::build(),
                          probability, edgeProbability, AddPair::build(), MulPair::build(), PackE4m3x4::build(),
                          InvSumPair::build().then(Mul<float>::build(scaleV)), MulPair::build());
    } else {
        return make_tuple(AttentionInitPair::build(), score, scoreEdge, FMax::build(), ScaledRowMax::build(scale2),
                          Exp2Difference::build(), MaxChanged::build(), probability, edgeProbability, AddPair::build(),
                          MulPair::build(), PackBf16x2::build(), InvSumPair::build(), MulPair::build());
    }
}

// ---- The errors -----------------------------------------------------------------------------------------------------------

struct Bounds {
    double largest, mean;
};
// The bounds of the errors to the oracle, the ones of utest_flash_attention_mma.h
template <typename T>
constexpr Bounds BOUNDS = sizeof(T) == 1 ? Bounds{ 0.0625, 4e-3 } : Bounds{ 3e-3, 3e-3 };

// The largest and the mean difference of an output to a reference; infinite if there is a NaN
template <typename Reference>
static Bounds differences(const std::vector<float>& got, const std::vector<Reference>& reference) {
    Bounds result{ 0.0, 0.0 };
    for (size_t i = 0; i < got.size(); ++i) {
        const double difference = std::abs(static_cast<double>(got[i]) - reference[i]);
        const double error = std::isnan(difference) ? INFINITY : difference;
        result.largest = std::max(result.largest, error);
        result.mean += error / static_cast<double>(got.size());
    }
    return result;
}

// ---- The memory of the GPU ----------------------------------------------------------------------------------------------

// A device buffer with the bytes 0xff (NaN: an element that the kernel does not write is found) or with host values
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
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(ptr); }
    std::vector<T> download() const {
        std::vector<T> host(n);
        gpuErrchk(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

#endif // FK_UTEST_FLASH_ATTENTION_TMEM_COMMON_H
