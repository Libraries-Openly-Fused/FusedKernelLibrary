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

// Quantised K and V (KV_STAGING COPY_THEN_STAGE with TokenDequantStage<T>, T int8_t or __nv_fp8_e4m3): the bits of the
// conversion, the fused conversion against the separate one, the tiles, and the registers of the kernels.
//   1. TokenDequantStage converts pairs of e4m3 values: the same bits as the conversion of each value, for the 256 codes in
//      the 8 places of its input, on the host and on the device; and the same with the scale given as its TokenValue.
//   2. The attention that converts K and V itself writes the bits of the attention on K and V converted before by a kernel
//      of their own (TransformDPP, makeTokenBytesRead, the same stage): 40 configurations of 262,144 tokens, lengths that are
//      not a multiple of the tiles, block-sparse masks with empty rows and gaps, the split of the KV range, stages without a
//      value per token and with values of 8 and 16 bytes, and the HEAD_DIMs 32, 96 and 256. The values and the bytes are
//      copied two tiles ahead while other threads still convert: an error in that order gives other bits here, and no error
//      message.
//   3. The short type chooses 128 x 32 with HEAD_DIM 128 for dense calls whose rows fill whole blocks of 128, 64 x 32 for
//      the others (a decode step), for causal ones and with a mask.
//   4. With HEAD_DIM 64 the kernel keeps to 168 registers, so three blocks of 128 threads fit on an SM (3 x 128 x 168 <=
//      65,536 registers). With one register more the hardware gives each thread 176, two blocks fit, and the call is slower
//      than with the schedule before this one (RTX 4090, a form with 173 registers: 9 to 17 %). The compiler decides it:
//      a change of these headers, or a new compiler, can lose it without any other sign. With nvcc 12.9 on sm_90 and newer
//      it depends on the rest of the translation unit (168 or 191), so there the number is printed and not checked. The
//      kernels of point 4 are also read with cuobjdump, without a GPU (CMakeLists.txt of this folder).
#define __ONLY_CU__ // This file is only generated and compiled with nvcc, not with the host compiler
#include <tests/main.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace fk;

constexpr int BLOCK_KV_OF = 32;
constexpr int NUM_WARPS_OF = 4;
constexpr int MAX_REGISTERS_FOR_3_BLOCKS = 168;

static auto quantSoftmax(const float scale) {
    const float s2 = scale * 1.4426950408889634f;
    return make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                      ScaledRowMax::build(s2), Exp2Difference::build(), MaxChanged::build(), Exp2ScaledProbability::build(s2),
                      Exp2ScaledEdgeProbability::build(s2), Add<float, float, float, UnaryType>::build(),
                      Mul<float, float, float, UnaryType>::build(), PackBf16x2::build(), InvSum::build(),
                      Mul<float, float, float, UnaryType>::build());
}
static auto quantProducts() { return make_tuple(MmaM16N8K16Bf16::build(), MmaM16N8K16Bf16::build()); }

template <typename T>
static auto quantStages(const float* kScales, const float* vScales, const int seqK) {
    return make_tuple(NoStage{}, TokenDequantStage<T>::build({kScales, seqK}), TokenDequantStage<T>::build({vScales, seqK}));
}
template <int HEAD_DIM>
static auto quantOutput(float* o, const int bh, const int seq) {
    return PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(o), PtrDims<ND::_3D>(HEAD_DIM / 2, seq, bh, 1, HEAD_DIM * sizeof(float))});
}

using BytesRead = std::decay_t<decltype(makeAttentionRead<int8_t>(std::declval<const int8_t*>(), 1, 1, 64))>;
using Bf16Read = std::decay_t<decltype(makeAttentionRead<__nv_bfloat16>(std::declval<const __nv_bfloat16*>(), 1, 1, 64))>;
template <int HEAD_DIM, int BQ, typename Stages>
using FusedDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY_THEN_STAGE,
                                      Bf16Read, BytesRead, BytesRead, Stages, std::decay_t<decltype(quantProducts())>,
                                      std::decay_t<decltype(quantSoftmax(1.f))>,
                                      std::decay_t<decltype(quantOutput<HEAD_DIM>(nullptr, 1, 1))>, BQ, BLOCK_KV_OF,
                                      NUM_WARPS_OF>;
template <typename T>
using QuantStages = std::decay_t<decltype(quantStages<T>(nullptr, nullptr, 1))>;

#if defined(FKL_QUANT_KV_REGISTERS_ONLY)
// Only the kernels whose registers CMakeLists.txt reads: the ones that a call with HEAD_DIM 64 launches
int launch() {
    using E4m3DPP = FusedDPP<64, 128, QuantStages<__nv_fp8_e4m3>>;
    using Int8DPP = FusedDPP<64, 128, QuantStages<int8_t>>;
    const void* const kernels[] = {
        reinterpret_cast<const void*>(attention_mma_detail::kernelOf<E4m3DPP>(typename E4m3DPP::KernelArguments{})),
        reinterpret_cast<const void*>(attention_mma_detail::kernelOf<Int8DPP>(typename Int8DPP::KernelArguments{})) };
    return kernels[0] != nullptr && kernels[1] != nullptr ? 0 : -1;
}
#else

static int failures = 0;

static void check(const std::string& name, const bool ok, const std::string& what) {
    std::cout << (ok ? "ok   " : "FAIL ") << name << ": " << what << std::endl;
    failures += ok ? 0 : 1;
}

template <typename T>
struct QuantBuffer {
    T* ptr = nullptr;
    size_t n = 0;
    QuantBuffer(const size_t count, const int fill) : n(count) {
        gpuErrchk(cudaMalloc(&ptr, n * sizeof(T)));
        gpuErrchk(cudaMemset(ptr, fill, n * sizeof(T)));
    }
    explicit QuantBuffer(const std::vector<T>& host) : QuantBuffer(host.size(), 0) {
        gpuErrchk(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    QuantBuffer(const QuantBuffer&) = delete;
    QuantBuffer& operator=(const QuantBuffer&) = delete;
    void upload(const std::vector<T>& host) {
        gpuErrchk(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(n);
        gpuErrchk(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
    ~QuantBuffer() { cudaFree(ptr); }
};

// Bitwise. The two buffers were filled with different bytes before the kernels ran: an element that both leave out differs
template <typename T>
static void checkSameBits(const std::string& name, const std::vector<T>& got, const std::vector<T>& expected) {
    size_t different = 0;
    for (size_t i = 0; i < got.size(); ++i) different += std::memcmp(&got[i], &expected[i], sizeof(T)) != 0 ? 1 : 0;
    check(name, different == 0 && got.size() == expected.size() && !got.empty(),
          std::to_string(different) + " of " + std::to_string(got.size()) + " elements differ");
}

// ---- 1. the bits of the conversion ------------------------------------------------------------------------------------

// The conversion of each value alone, the reference. T is __nv_fp8_e4m3
template <typename T>
struct EachValueDequant {
private:
    using SelfType = EachValueDequant<T>;
public:
    FK_STATIC_STRUCT(EachValueDequant, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, EachValueDequant<T>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const Point token = get<1>(input);
        const float sc = get<2>(input) ? params.scales[(long)token.z * params.seq + token.y] : 0.f;
        uint32_t words[4];
        for (int h = 0; h < 4; ++h) {
            T f0, f1;
            f0.__x = static_cast<__nv_fp8_storage_t>((get<0>(input) >> (16 * h)) & 0xFF);
            f1.__x = static_cast<__nv_fp8_storage_t>((get<0>(input) >> (16 * h + 8)) & 0xFF);
            const __nv_bfloat162 pair =
                __float22bfloat162_rn(make_float2(static_cast<float>(f0) * sc, static_cast<float>(f1) * sc));
            memcpy(&words[h], &pair, sizeof(uint32_t));
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }
};

template <int HEAD_DIM, typename Stage>
static void convertSeparately(Stream& stream, const int8_t* bytes, const float* scales, uint4* out, const int bh,
                              const int seq) {
    const uint width = static_cast<uint>(seq) * HEAD_DIM / 8;
    executeOperations<TransformDPP<>>(
        stream, makeTokenBytesRead<HEAD_DIM>(bytes, bh, seq), Stage::build({scales, seq}),
        PerThreadWrite<ND::_2D, uint4>::build(RawPtr<ND::_2D, uint4>{
            out, PtrDims<ND::_2D>(width, static_cast<uint>(bh), width * static_cast<uint>(sizeof(uint4)))}));
}

static std::vector<uint32_t> asWords(const std::vector<uint4>& v) {
    std::vector<uint32_t> words(v.size() * 4);
    std::memcpy(words.data(), v.data(), words.size() * sizeof(uint32_t));
    return words;
}

static void testStageBits() {
    // 256 tokens of 64 values: the value c of the token t has the code t + c, so every code is in each of the 8 places; and
    // one scale per head
    constexpr int D = 64, SEQ = 256;
    const std::vector<float> headScales{ 1.f, 0.0022321429f, 0.3333333f, 1.7e-5f, 3.1e4f, 1e-38f, 2.9e36f, 0.f };
    const int bh = static_cast<int>(headScales.size());
    std::vector<int8_t> bytes((size_t)bh * SEQ * D);
    std::vector<float> scales((size_t)bh * SEQ);
    for (int b = 0; b < bh; ++b) {
        for (int t = 0; t < SEQ; ++t) {
            scales[(size_t)b * SEQ + t] = headScales[b];
            for (int c = 0; c < D; ++c) bytes[((size_t)b * SEQ + t) * D + c] = static_cast<int8_t>((t + c) & 0xFF);
        }
    }
    const size_t groups = bytes.size() / 8;
    const QuantBuffer<int8_t> dBytes(bytes);
    const QuantBuffer<float> dScales(scales);
    QuantBuffer<uint4> dPairs(groups, 0x00), dEach(groups, 0xff);
    Stream stream;
    convertSeparately<D, TokenDequantStage<__nv_fp8_e4m3>>(stream, dBytes.ptr, dScales.ptr, dPairs.ptr, bh, SEQ);
    convertSeparately<D, EachValueDequant<__nv_fp8_e4m3>>(stream, dBytes.ptr, dScales.ptr, dEach.ptr, bh, SEQ);
    stream.sync();
    gpuErrchk(cudaGetLastError());
    checkSameBits("e4m3 stage, 256 codes in 8 places, 8 scales, device", asWords(dPairs.download()), asWords(dEach.download()));

    std::vector<uint4> hPairs(groups), hEach(groups), hValues(groups);
    for (size_t g = 0; g < groups; ++g) {
        uint64_t packed;
        std::memcpy(&packed, &bytes[g * 8], sizeof(packed));
        const int column = static_cast<int>(g % (D / 8)) * 8, token = static_cast<int>(g / (D / 8));
        const Tuple<uint64_t, Point, bool> input{ packed, Point{ column, token % SEQ, token / SEQ }, true };
        hPairs[g] = TokenDequantStage<__nv_fp8_e4m3>::exec(input, TokenDequantStageParams{ scales.data(), SEQ });
        hValues[g] = TokenDequantStage<__nv_fp8_e4m3>::exec(input, scales[token]);
        hEach[g] = EachValueDequant<__nv_fp8_e4m3>::exec(input, TokenDequantStageParams{ scales.data(), SEQ });
    }
    checkSameBits("e4m3 stage, 256 codes in 8 places, 8 scales, host", asWords(hPairs), asWords(hEach));
    checkSameBits("e4m3 stage, the scale as its TokenValue, host", asWords(hValues), asWords(hEach));
}

// ---- 2. the fused conversion against the separate one -------------------------------------------------------------------

enum class Mask { NONE, RANDOM, WINDOW };

// (bh, blocks of queries, blocks of keys), 1 = active. RANDOM: half of the blocks, one row of every head without any, one
// with only its last block, and one with only its first and its last
static std::vector<unsigned char> randomMask(const int bh, const int nQ, const int nK, std::mt19937& rng) {
    std::vector<unsigned char> mask((size_t)bh * nQ * nK);
    for (int b = 0; b < bh; ++b) {
        for (int q = 0; q < nQ; ++q) {
            for (int k = 0; k < nK; ++k) {
                unsigned char& m = mask[((size_t)b * nQ + q) * nK + k];
                m = static_cast<unsigned char>(rng() & 1u);
                if (q % 4 == 1) m = 0;
                if (q % 4 == 2) m = k == nK - 1 ? 1 : 0;
                if (q % 4 == 3) m = k == nK - 1 || k == 0 ? 1 : 0;
            }
        }
    }
    return mask;
}

// The host and device data of tokensQ queries and tokensK keys: every batch and length with that product reads the same data
template <int HEAD_DIM, typename T>
struct QuantInputs {
    std::vector<__nv_bfloat16> hostQ;
    std::vector<int8_t> hostK, hostV;
    std::vector<float> hostKScales, hostVScales;
    QuantBuffer<__nv_bfloat16> q;
    QuantBuffer<int8_t> k, v;
    QuantBuffer<float> kScales, vScales;
    QuantInputs(const size_t tokensQ, const size_t tokensK, const unsigned seed)
        : hostQ(tokensQ * HEAD_DIM), hostK(tokensK * HEAD_DIM), hostV(hostK.size()), hostKScales(tokensK), hostVScales(tokensK),
          q(hostQ.size(), 0), k(hostK.size(), 0), v(hostV.size(), 0), kScales(tokensK, 0), vScales(tokensK, 0) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& x : hostQ) x = __float2bfloat16(dist(rng));
        quantise(hostK, hostKScales, rng);
        quantise(hostV, hostVScales, rng);
        q.upload(hostQ);
        k.upload(hostK);
        v.upload(hostV);
        kScales.upload(hostKScales);
        vScales.upload(hostVScales);
    }
private:
    static void quantise(std::vector<int8_t>& bytes, std::vector<float>& scales, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<float> values(bytes.size());
        for (auto& x : values) x = dist(rng);
        const int tokens = static_cast<int>(scales.size());
        if constexpr (std::is_same_v<T, int8_t>) {
            quantizeKVCacheHost(values.data(), bytes.data(), scales.data(), tokens, HEAD_DIM);
        } else {
            quantizeKVCacheFp8Host(values.data(), bytes.data(), scales.data(), tokens, HEAD_DIM);
        }
    }
};

template <typename T>
static std::string typeName() { return std::is_same_v<T, int8_t> ? "int8" : "e4m3"; }

// The attention on K and V converted by a kernel of their own, with the tiles BQ x 32
template <int HEAD_DIM, int BQ, typename T>
static std::vector<float> separateAttention(Stream& stream, const QuantInputs<HEAD_DIM, T>& in,
                                            const FlashAttentionMmaDetails& details) {
    const int bh = details.batchHeads, seqQ = details.seqQ, seqK = details.seqK;
    QuantBuffer<uint4> k(in.hostK.size() / 8, 0xff), v(in.hostV.size() / 8, 0xff);
    convertSeparately<HEAD_DIM, TokenDequantStage<T>>(stream, in.k.ptr, in.kScales.ptr, k.ptr, bh, seqK);
    convertSeparately<HEAD_DIM, TokenDequantStage<T>>(stream, in.v.ptr, in.vScales.ptr, v.ptr, bh, seqK);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    const auto softmax = quantSoftmax(1.f / std::sqrt(static_cast<float>(HEAD_DIM)));
    const auto qRead = makeAttentionRead<__nv_bfloat16>(in.q.ptr, bh, seqQ, HEAD_DIM);
    const auto kRead = makeAttentionRead<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(k.ptr), bh, seqK, HEAD_DIM);
    const auto vRead = makeAttentionRead<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(v.ptr), bh, seqK, HEAD_DIM);
    using Stages = std::decay_t<decltype(stages)>;
    using Products = std::decay_t<decltype(quantProducts())>;
    using Softmax = std::decay_t<decltype(softmax)>;
    if (details.splits > 1) {
        using SplitDPP = FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, true, AttentionStaging::COPY,
                                                     AttentionStaging::COPY, Bf16Read, Bf16Read, Bf16Read, Stages, Products,
                                                     Softmax, BQ, BLOCK_KV_OF, NUM_WARPS_OF>;
        QuantBuffer<float> partial(flashAttentionMmaPartialFloats(bh, seqQ, details.splits, HEAD_DIM), 0xff);
        FlashAttentionMmaDetails splitDetails = details;
        splitDetails.partial = partial.ptr;
        executeOperations<SplitDPP>(stream, splitDetails, qRead, kRead, vRead, stages, quantProducts(), softmax);
        stream.sync();
        gpuErrchk(cudaGetLastError());
        return partial.download();
    }
    QuantBuffer<float> o(in.hostQ.size(), 0xff);
    const auto output = quantOutput<HEAD_DIM>(o.ptr, bh, seqQ);
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY, AttentionStaging::COPY, Bf16Read,
                                     Bf16Read, Bf16Read, Stages, Products, Softmax, std::decay_t<decltype(output)>, BQ,
                                     BLOCK_KV_OF, NUM_WARPS_OF>;
    executeOperations<DPP>(stream, details, qRead, kRead, vRead, stages, quantProducts(), softmax, output);
    stream.sync();
    gpuErrchk(cudaGetLastError());
    return o.download();
}

// The attention that converts K and V itself: BQ > 0 the full type with the tiles BQ x 32, 0 the short type
template <int HEAD_DIM, int BQ, typename T, typename Stages>
static std::vector<float> fusedAttention(Stream& stream, const QuantInputs<HEAD_DIM, T>& in,
                                         const FlashAttentionMmaDetails& details, const Stages& stages) {
    const int bh = details.batchHeads, seqQ = details.seqQ, seqK = details.seqK;
    const auto softmax = quantSoftmax(1.f / std::sqrt(static_cast<float>(HEAD_DIM)));
    const auto qRead = makeAttentionRead<__nv_bfloat16>(in.q.ptr, bh, seqQ, HEAD_DIM);
    const auto kRead = makeAttentionRead<int8_t>(in.k.ptr, bh, seqK, HEAD_DIM);
    const auto vRead = makeAttentionRead<int8_t>(in.v.ptr, bh, seqK, HEAD_DIM);
    QuantBuffer<float> o(in.hostQ.size(), 0x00);
    const auto output = quantOutput<HEAD_DIM>(o.ptr, bh, seqQ);
    if constexpr (BQ > 0) {
        executeOperations<FusedDPP<HEAD_DIM, BQ, Stages>>(stream, details, qRead, kRead, vRead, stages, quantProducts(),
                                                          softmax, output);
    } else {
        executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY,
                                               AttentionStaging::COPY_THEN_STAGE>>(
            stream, details, qRead, kRead, vRead, stages, quantProducts(), softmax, output);
    }
    stream.sync();
    gpuErrchk(cudaGetLastError());
    return o.download();
}

// The configurations of the attention benchmark: 262,144 tokens, S 512 to 8192, dense and causal, the short type
template <int HEAD_DIM, typename T>
static void testLargeConfigurations(const unsigned seed) {
    constexpr int TOKENS = 262144;
    const QuantInputs<HEAD_DIM, T> in(TOKENS, TOKENS, seed);
    const auto name = typeName<T>() + " K/V d" + std::to_string(HEAD_DIM);
    Stream stream;
    for (const bool causal : { false, true }) {
        for (const int seq : { 512, 1024, 2048, 4096, 8192 }) {
            const FlashAttentionMmaDetails details{ TOKENS / seq, seq, seq, causal };
            const std::string shape = " b" + std::to_string(TOKENS / seq) + " s" + std::to_string(seq);
            checkSameBits(name + (causal ? " causal" : " dense") + shape,
                          fusedAttention<HEAD_DIM, 0>(stream, in, details,
                                                      quantStages<T>(in.kScales.ptr, in.vScales.ptr, seq)),
                          separateAttention<HEAD_DIM, 64>(stream, in, details));
        }
    }
}

// One shape, with the tiles of BQ rows; and the short type, when the mask fits its tiles
template <int HEAD_DIM, int BQ, typename T>
static void testShape(const std::string& shape, const int bh, const int seqQ, const int seqK, const bool causal,
                      const unsigned seed, const Mask kind = Mask::NONE, const int splits = 1) {
    const std::string name =
        typeName<T>() + " K/V d" + std::to_string(HEAD_DIM) + " tiles " + std::to_string(BQ) + "x32 " + shape;
    const QuantInputs<HEAD_DIM, T> in((size_t)bh * seqQ, (size_t)bh * seqK, seed);
    std::mt19937 rng(seed);
    FlashAttentionMmaDetails details{ bh, seqQ, seqK, causal };
    std::vector<unsigned char> mask(1, 1);
    if (kind != Mask::NONE) {
        details.sparse.maskBQ = BQ;
        details.sparse.maskBKV = BLOCK_KV_OF;
        details.sparse.nQBlocks = (seqQ + BQ - 1) / BQ;
        details.sparse.nKVBlocks = (seqK + BLOCK_KV_OF - 1) / BLOCK_KV_OF;
        mask = kind == Mask::RANDOM ? randomMask(bh, details.sparse.nQBlocks, details.sparse.nKVBlocks, rng)
                                    : makeSlidingWindowBlockMask(bh, seqQ, seqK, 100, BQ, BLOCK_KV_OF);
    }
    const QuantBuffer<unsigned char> dMask(mask);
    if (kind != Mask::NONE) details.sparse.mask = dMask.ptr;
    const auto stages = quantStages<T>(in.kScales.ptr, in.vScales.ptr, seqK);
    Stream stream;
    if (splits > 1) {
        details.splits = splits;
        using Products = std::decay_t<decltype(quantProducts())>;
        using Softmax = std::decay_t<decltype(quantSoftmax(1.f))>;
        using SplitDPP = FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, true, AttentionStaging::COPY,
                                                     AttentionStaging::COPY_THEN_STAGE, Bf16Read, BytesRead, BytesRead,
                                                     QuantStages<T>, Products, Softmax, BQ, BLOCK_KV_OF, NUM_WARPS_OF>;
        QuantBuffer<float> partial(flashAttentionMmaPartialFloats(bh, seqQ, splits, HEAD_DIM), 0x00);
        FlashAttentionMmaDetails splitDetails = details;
        splitDetails.partial = partial.ptr;
        executeOperations<SplitDPP>(stream, splitDetails, makeAttentionRead<__nv_bfloat16>(in.q.ptr, bh, seqQ, HEAD_DIM),
                                    makeAttentionRead<int8_t>(in.k.ptr, bh, seqK, HEAD_DIM),
                                    makeAttentionRead<int8_t>(in.v.ptr, bh, seqK, HEAD_DIM), stages, quantProducts(),
                                    quantSoftmax(1.f / std::sqrt(static_cast<float>(HEAD_DIM))));
        stream.sync();
        gpuErrchk(cudaGetLastError());
        checkSameBits(name + ", " + std::to_string(splits) + " splits, the partial results", partial.download(),
                      separateAttention<HEAD_DIM, BQ>(stream, in, details));
        return;
    }
    const std::vector<float> expected = separateAttention<HEAD_DIM, BQ>(stream, in, details);
    checkSameBits(name + ", full type", fusedAttention<HEAD_DIM, BQ>(stream, in, details, stages), expected);
    if (kind == Mask::NONE || BQ == 64 || HEAD_DIM == 64) {
        checkSameBits(name + ", short type", fusedAttention<HEAD_DIM, 0>(stream, in, details, stages), expected);
    }
}

template <int HEAD_DIM, int BQ, typename T>
static void testShapes(const unsigned seed) {
    testShape<HEAD_DIM, BQ, T>("dense b2 s70->s301", 2, 70, 301, false, seed);
    testShape<HEAD_DIM, BQ, T>("causal b3 s333", 3, 333, 333, true, seed + 1);
    testShape<HEAD_DIM, BQ, T>("dense b1 s130->s5, less than a tile", 1, 130, 5, false, seed + 2);
    testShape<HEAD_DIM, BQ, T>("dense b4 s1->s4096, a decode step", 4, 1, 4096, false, seed + 9);
    testShape<HEAD_DIM, BQ, T>("dense b2 s65->s1000", 2, 65, 1000, false, seed + 10);
    testShape<HEAD_DIM, BQ, T>("dense b1 s64->s33, one row in the second tile", 1, 64, 33, false, seed + 3);
    testShape<HEAD_DIM, BQ, T>("random block mask b2 s1024->s500", 2, 1024, 500, false, seed + 4, Mask::RANDOM);
    testShape<HEAD_DIM, BQ, T>("random block mask, causal b2 s777", 2, 777, 777, true, seed + 5, Mask::RANDOM);
    testShape<HEAD_DIM, BQ, T>("window mask, causal b2 s1000", 2, 1000, 1000, true, seed + 6, Mask::WINDOW);
    testShape<HEAD_DIM, BQ, T>("dense b2 s70->s1500", 2, 70, 1500, false, seed + 7, Mask::NONE, 3);
    testShape<HEAD_DIM, BQ, T>("causal b1 s700", 1, 700, 700, true, seed + 8, Mask::NONE, 4);
}

// Stages of a user: without a value per token (it reads the scale itself), and with a value of 8 or 16 bytes that holds the
// scale in its last float
template <typename T>
struct OwnStage {
private:
    using SelfType = OwnStage<T>;
public:
    FK_STATIC_STRUCT(OwnStage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, OwnStage<T>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        return TokenDequantStage<T>::exec(input, params);
    }
};
template <typename Value>
struct ValueStageParams {
    const Value* values;
    int seq;
};
template <typename T, typename Value>
struct ValueStage {
private:
    using SelfType = ValueStage<T, Value>;
    FK_HOST_DEVICE_STATIC float scaleOf(const Value& value) {
        if constexpr (sizeof(Value) == 8) { return value.y; } else { return value.w; }
    }
public:
    FK_STATIC_STRUCT(ValueStage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, ValueStageParams<Value>, uint4, ValueStage<T, Value>>;
    DECLARE_BINARY_PARENT
    using TokenValue = Value;
    FK_HOST_DEVICE_STATIC const TokenValue* tokenValueAt(const Point token, const ParamsType& params) {
        return params.values + (long)token.z * params.seq + token.y;
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        return exec(input, *tokenValueAt(get<1>(input), params));
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const TokenValue& value) {
        return TokenDequantStage<T>::exec(input, scaleOf(value));
    }
};

template <int HEAD_DIM, int BQ, typename T>
static void testOwnStages(const unsigned seed) {
    constexpr int BH = 2, SEQ_Q = 140, SEQ_K = 301;
    const QuantInputs<HEAD_DIM, T> in((size_t)BH * SEQ_Q, (size_t)BH * SEQ_K, seed);
    std::vector<float2> two(in.hostKScales.size());
    std::vector<float4> four(in.hostVScales.size());
    for (size_t i = 0; i < two.size(); ++i) {
        two[i] = make_float2(-1.f, in.hostKScales[i]);
        four[i] = make_float4(-1.f, -2.f, -3.f, in.hostVScales[i]);
    }
    const QuantBuffer<float2> dTwo(two);
    const QuantBuffer<float4> dFour(four);
    const FlashAttentionMmaDetails details{ BH, SEQ_Q, SEQ_K, false };
    Stream stream;
    const std::vector<float> expected = separateAttention<HEAD_DIM, BQ>(stream, in, details);
    const std::string name = typeName<T>() + " K/V d" + std::to_string(HEAD_DIM) + " tiles " + std::to_string(BQ) + "x32, ";
    checkSameBits(name + "stages without a value per token",
                  fusedAttention<HEAD_DIM, BQ>(stream, in, details,
                                               make_tuple(NoStage{}, OwnStage<T>::build({ in.kScales.ptr, SEQ_K }),
                                                          OwnStage<T>::build({ in.vScales.ptr, SEQ_K }))), expected);
    checkSameBits(name + "a value of 8 bytes for K, of 16 for V",
                  fusedAttention<HEAD_DIM, BQ>(stream, in, details,
                                               make_tuple(NoStage{}, ValueStage<T, float2>::build({ dTwo.ptr, SEQ_K }),
                                                          ValueStage<T, float4>::build({ dFour.ptr, SEQ_K }))), expected);
    checkSameBits(name + "no value for K, 16 bytes for V",
                  fusedAttention<HEAD_DIM, BQ>(stream, in, details,
                                               make_tuple(NoStage{}, OwnStage<T>::build({ in.kScales.ptr, SEQ_K }),
                                                          ValueStage<T, float4>::build({ dFour.ptr, SEQ_K }))), expected);
}

// ---- 3. the tiles -------------------------------------------------------------------------------------------------------

template <int HEAD_DIM>
static void testTiles(const int dense, const int oddDense, const int causal, const int masked) {
    using ShortDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY,
                                          AttentionStaging::COPY_THEN_STAGE>;
    const unsigned char active = 1;
    const BlockSparsity sparse{ &active, 1, 1, 256, 256 };
    const auto rows = [](const FlashAttentionMmaDetails& details) {
        const FlashAttentionMmaTiles tiles = ShortDPP::template build_details<>(details).tiles;
        return tiles.blockKV == BLOCK_KV_OF && tiles.numWarps == NUM_WARPS_OF ? tiles.blockQ : -1;
    };
    const int got[] = { rows({ 1, 256, 256, true }), rows({ 1, 256, 256, false, sparse }),
                        rows({ 1, 256, 256, true, sparse }) };
    bool ok = got[0] == causal && got[1] == masked && got[2] == masked;
    std::string what = "rows: causal " + std::to_string(got[0]) + ", with a mask " + std::to_string(got[1]) + " and " +
                       std::to_string(got[2]) + "; dense";
    for (const int seqQ : { 1, 64, 65, 128, 129, 192, 193, 256, 8192, 8193 }) {
        const int tile = rows({ 1, seqQ, 4096, false });
        ok = ok && tile == ((seqQ + 63) / 64 % 2 == 0 ? dense : oddDense);
        what += " s" + std::to_string(seqQ) + ": " + std::to_string(tile);
    }
    check("the tiles of the short type, d" + std::to_string(HEAD_DIM), ok, what);
}

// ---- 4. the registers -----------------------------------------------------------------------------------------------------

template <int HEAD_DIM, int BQ, typename T>
static void testRegisters(const int blocks) {
    using DPP = FusedDPP<HEAD_DIM, BQ, QuantStages<T>>;
    const typename DPP::KernelArguments arguments{};
    cudaFuncAttributes attributes{};
    const void* const kernel = reinterpret_cast<const void*>(attention_mma_detail::kernelOf<DPP>(arguments));
    gpuErrchk(cudaFuncGetAttributes(&attributes, kernel));
    attention_mma_detail::setDynamicSharedMemory<DPP>(arguments);
    const int fit = attention_mma_detail::blocksPerMultiprocessor<DPP>(arguments);
    const bool promised = blocks < 3 || attributes.binaryVersion < 90 || __CUDACC_VER_MAJOR__ >= 13;
    check(typeName<T>() + " K/V d" + std::to_string(HEAD_DIM) + " tiles " + std::to_string(BQ) + "x32" +
              (promised ? "" : " (not checked with this compiler)"),
          !promised || (fit >= blocks && (blocks < 3 || attributes.numRegs <= MAX_REGISTERS_FOR_3_BLOCKS)),
          std::to_string(attributes.numRegs) + " registers, " + std::to_string(attributes.localSizeBytes) +
              " bytes of local memory per thread, " + std::to_string(fit) + " blocks per SM, expected " +
              std::to_string(blocks) + " (sm_" + std::to_string(attributes.binaryVersion) + ", nvcc " +
              std::to_string(__CUDACC_VER_MAJOR__) + "." +
              std::to_string(__CUDACC_VER_MINOR__) + ")");
}

int launch() {
    int device = 0, major = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 8) {
        std::cout << "FlashAttentionMmaDPP needs sm_80 or newer (ldmatrix, cp.async, bf16 mma): skipped on this device"
                  << std::endl;
        return 0;
    }
    testStageBits();
    testLargeConfigurations<64, __nv_fp8_e4m3>(10);
    testLargeConfigurations<128, __nv_fp8_e4m3>(20);
    testLargeConfigurations<64, int8_t>(30);
    testLargeConfigurations<128, int8_t>(40);
    testShapes<64, 128, __nv_fp8_e4m3>(100);
    testShapes<128, 128, __nv_fp8_e4m3>(200);
    testShapes<128, 64, __nv_fp8_e4m3>(300);
    testShapes<64, 128, int8_t>(400);
    testShapes<128, 128, int8_t>(500);
    testShapes<128, 64, int8_t>(600);
    // the other HEAD_DIMs, whose tiles were not measured
    testShape<32, 128, __nv_fp8_e4m3>("dense b2 s140->s301", 2, 140, 301, false, 610);
    testShape<32, 128, __nv_fp8_e4m3>("causal b2 s333", 2, 333, 333, true, 611);
    testShape<96, 64, __nv_fp8_e4m3>("dense b2 s140->s301", 2, 140, 301, false, 620);
    testShape<96, 64, __nv_fp8_e4m3>("causal b2 s333", 2, 333, 333, true, 621);
    testShape<256, 64, __nv_fp8_e4m3>("dense b2 s140->s301", 2, 140, 301, false, 630);
    testShape<256, 64, __nv_fp8_e4m3>("causal b2 s333", 2, 333, 333, true, 631);
    testOwnStages<64, 128, __nv_fp8_e4m3>(700);
    testOwnStages<128, 128, int8_t>(710);
    testOwnStages<128, 64, __nv_fp8_e4m3>(720);
    testTiles<64>(128, 128, 128, 128);
    testTiles<128>(128, 64, 64, 64);
    testTiles<192>(64, 64, 64, 64);
    testRegisters<64, 128, __nv_fp8_e4m3>(3);
    testRegisters<64, 128, int8_t>(3);
    testRegisters<128, 128, __nv_fp8_e4m3>(2);
    testRegisters<128, 128, int8_t>(2);
    testRegisters<128, 64, __nv_fp8_e4m3>(2);
    testRegisters<128, 64, int8_t>(2);
    if (failures == 0) { return 0; }
    std::cout << failures << " check(s) of quantised K and V FAILED" << std::endl;
    return -1;
}
#endif
