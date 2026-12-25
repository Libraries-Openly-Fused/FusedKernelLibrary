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

#include "utest_flash_attention_tmem_common.h"

#include <fused_kernel/core/execution_model/executors.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

/* The kernel of FlashAttentionTmemDPP on a GPU, with or without tensor memory.
 *
 * On any GPU from sm_89 on, the products are emulated: the tensor memory of a block is in global memory, and every thread
 * computes its own row of D. All the rest is what a GPU with tensor memory executes: the executor and its launch, the
 * copies to shared memory with their swizzle, the softmax, the output.
 *
 * With FKL_TEST_TCGEN05 defined, in a build for sm_100a, sm_103a or sm_110a, the same calls are also made with the real
 * products, MmaTmemE4m3 and MmaTmemBf16.
 *
 * References: the oracle in double precision, and FlashAttentionMmaDPP with the same tiles of keys. The second one uses the
 * same maximum for the probabilities of a tile, so its output is almost the same: it adds in another order, and now and then
 * a probability at the limit between two values of its type is rounded to the other one. */

// The oldest architecture that this file is compiled for (890 for sm_89), 0 if it is not known
constexpr int oldestArchitecture() {
    int oldest = 0;
#if defined(__CUDA_ARCH_LIST__)
    for (const int arch : { __CUDA_ARCH_LIST__ }) oldest = oldest == 0 || arch < oldest ? arch : oldest;
#endif
    return oldest;
}

// ---- The emulated products -------------------------------------------------------------------------------------------

/* The memories of the emulated blocks. shared is nullptr when the tiles are in the shared memory of the block; when they do
 * not fit there (bf16 with HEAD_DIM 128 needs 160 KB) it is global memory, sharedBytes for every block. */
struct GpuMemories {
    uint32_t* tensor;      // 128 lanes x 512 columns for every block
    char* shared;
    uint32_t sharedBytes;
    Reading readingB;      // how the products read B

    __device__ size_t block() const { return static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x; }
    __device__ uint32_t* lane(const uint32_t i) const { return tensor + (block() * LANES + i) * TENSOR_COLUMNS; }
    __device__ char* at(const uint32_t address) const {
        return shared ? shared + block() * sharedBytes + address : static_cast<char*>(__cvta_shared_to_generic(address));
    }
};

// The machine of the emulated products. What it does not hide is TmemMachine's: the ids, the shared memory, the barrier, the
// vote and the copies
struct GpuMachine : TmemMachine {
    GpuMemories memories;
    __device__ explicit GpuMachine(const GpuMemories& ofTheBlocks) : memories(ofTheBlocks) {}

    // Every thread executes the products, at once: each one computes the row of D of its own lane
    __device__ bool issues() const { return true; }
    __device__ void startPhases(const uint32_t) const {}
    __device__ void commit(const uint32_t) const {}
    __device__ void waitProducts(const uint32_t, const int) const { __syncthreads(); }

    __device__ uint32_t sharedMemory() const { return memories.shared ? 0u : TmemMachine::sharedMemory(); }
    __device__ void copy(const uint32_t to, const void* from, const bool inside) const {
        if (memories.shared) {
            *reinterpret_cast<uint4*>(memories.at(to)) = inside ? *static_cast<const uint4*>(from) : make_uint4(0, 0, 0, 0);
        } else {
            TmemMachine::copy(to, from, inside);
        }
    }
    __device__ void fenceProxies() const {}

    // Not column 0, when the block does not need all of them
    __device__ void allocate(const uint32_t at, const int columns) const {
        if (threadIdx.x == 0) *reinterpret_cast<uint32_t*>(memories.at(at)) = static_cast<uint32_t>(TENSOR_COLUMNS - columns);
    }
    __device__ uint32_t tensorMemory(const uint32_t at) const {
        return *reinterpret_cast<const uint32_t*>(memories.at(at));
    }
    __device__ void release(const uint32_t, const int) const {}

    __device__ uint32_t* cells(const uint32_t address) const {
        return memories.lane((address >> 16) + threadIdx.x % WARP) + (address & 0xffff);
    }
    template <int N>
    __device__ void load(float (&r)[N], const uint32_t from) const {
        const uint32_t* const x = cells(from);
        for (int c = 0; c < N; ++c) r[c] = __uint_as_float(x[c]);
    }
    template <int N>
    __device__ void store(const uint32_t to, const uint32_t (&r)[N]) const {
        uint32_t* const x = cells(to);
        for (int c = 0; c < N; ++c) x[c] = r[c];
    }
    template <int N>
    __device__ void store(const uint32_t to, const float (&r)[N]) const {
        uint32_t* const x = cells(to);
        for (int c = 0; c < N; ++c) x[c] = __float_as_uint(r[c]);
    }
    __device__ void waitLoads() const {}
    __device__ void waitStores() const {}
    __device__ void fenceBeforeBarrier() const {}
    __device__ void fenceAfterBarrier() const {}
};

// The emulated MmaTmem<T>. Its parameter is the memories of the blocks
template <typename T>
struct GpuProduct {
private:
    using SelfType = GpuProduct<T>;
public:
    FK_STATIC_STRUCT(GpuProduct, SelfType)
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Parent = BinaryOperation<TmemOperands, GpuMemories, uint32_t, GpuProduct<T>>;
    DECLARE_BINARY_PARENT
    FK_DEVICE_STATIC GpuMachine machine(const InstantiableType& iop) { return GpuMachine(iop.params); }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, [[maybe_unused]] const ParamsType& memories) {
#if defined(__CUDA_ARCH__)
        const auto element = [&](const uint64_t descriptor, const bool transposed, const int i, const int k,
                                 const Reading reading) {
            const uint32_t address = elementAddress(descriptor, transposed, i, k, sizeof(T), reading);
            return valueOf(*reinterpret_cast<const T*>(memories.at(address)));
        };
        uint32_t* const lane = memories.lane(threadIdx.x);
        const T* const packed = reinterpret_cast<const T*>(lane + (input.a & 0xffff));   // A in tensor memory
        float a[DEPTH];
        for (int k = 0; k < DEPTH; ++k) {
            a[k] = input.aInTensorMemory ? valueOf(packed[k]) : element(input.a, false, threadIdx.x, k, Reading{});
        }
        float* const d = reinterpret_cast<float*>(lane + (input.d & 0xffff));
        for (int j = 0; j < input.n; ++j) {
            float sum = input.accumulate ? d[j] : 0.f;
            for (int k = 0; k < DEPTH; ++k) sum += a[k] * element(input.b, input.transposeB, j, k, memories.readingB);
            d[j] = sum;
        }
#endif
        return input.d;
    }
};

// ---- The calls ----------------------------------------------------------------------------------------------------------

template <typename T>
struct DeviceInputs {
    DeviceBuffer<T> q, k, v;
    DeviceInputs(const Operand<T>& hostQ, const Operand<T>& hostK, const Operand<T>& hostV)
        : q(hostQ.bits), k(hostK.bits), v(hostV.bits) {}
};

template <int D>
static auto pairsOfFloats(float* o, const FlashAttentionMmaDetails& details) {
    return PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(o), PtrDims<ND::_3D>(D / 2, details.seqQ, details.batchHeads, 1, D * sizeof(float)) });
}
static size_t elementsOfOutput(const FlashAttentionMmaDetails& details, const int d) {
    return static_cast<size_t>(details.batchHeads) * details.seqQ * d;
}

// FlashAttentionTmemDPP with these products. Without shared memory the kernel is launched here, because its executor asks
// for the shared memory of the tiles
template <int D, int SCORE_COLUMNS, int TILE_KEYS, typename T, typename Products, typename Softmax, typename OutputIOp>
static void tmemAttention(const FlashAttentionMmaDetails& details, const DeviceInputs<T>& in, const Products& products,
                          const Softmax& softmax, const OutputIOp& output, const bool withSharedMemory) {
    const auto q = makeAttentionRead<T>(in.q.ptr, details.batchHeads, details.seqQ, D);
    const auto k = makeAttentionRead<T>(in.k.ptr, details.batchHeads, details.seqK, D);
    const auto v = makeAttentionRead<T>(in.v.ptr, details.batchHeads, details.seqK, D);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    Stream stream;
    if (withSharedMemory) {
        using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, SCORE_COLUMNS,
                                          TILE_KEYS>;
        executeOperations<DPP>(stream, details, q, k, v, stages, products, softmax, output);
    } else {
        using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, D, std::decay_t<decltype(q)>, std::decay_t<decltype(k)>,
                                          std::decay_t<decltype(v)>, std::decay_t<decltype(stages)>, Products, Softmax,
                                          OutputIOp, SCORE_COLUMNS, TILE_KEYS>;
        const dim3 grid((details.seqQ + DPP::TILE_Q - 1) / DPP::TILE_Q, details.batchHeads);
        launchDPP_Kernel<DPP><<<grid, DPP::THREADS, 0, stream.getCUDAStream()>>>(details, q, k, v, stages, products, softmax,
                                                                                output);
    }
    stream.sync();
    gpuErrchk(cudaGetLastError());
}

// The same call with the emulated products. sum: nothing, or the third product
template <int D, int SCORE_COLUMNS, int TILE_KEYS, typename T, typename Softmax, typename OutputIOp, typename... Sum>
static void emulatedAttention(const FlashAttentionMmaDetails& details, const DeviceInputs<T>& in, const Softmax& softmax,
                              const OutputIOp& output, const Reading readingB, const Sum&... sum) {
    constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    constexpr uint32_t SHARED_B = attention_tmem_detail::SharedTile<D, DEPTH>::BYTES +
                                  4 * attention_tmem_detail::SharedTile<D, DEPTH, TILE_KEYS>::BYTES + 16;
    int device = 0, largestShared = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&largestShared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const bool fits = static_cast<int>(SHARED_B) + 1024 <= largestShared;   // the tiles begin at a multiple of 1024 bytes
    const size_t blocks = static_cast<size_t>((details.seqQ + 127) / 128) * details.batchHeads;
    const DeviceBuffer<uint32_t> tensor(blocks * LANES * TENSOR_COLUMNS);
    const DeviceBuffer<char> shared(fits ? 1 : blocks * SHARED_B);
    const GpuMemories memories{ tensor.ptr, fits ? nullptr : shared.ptr, SHARED_B, readingB };
    const auto product = GpuProduct<T>::build(memories);
    tmemAttention<D, SCORE_COLUMNS, TILE_KEYS>(details, in, make_tuple(product, product, sum...), softmax, output, fits);
}

// FlashAttentionMmaDPP with tiles of TILE_KEYS keys
template <int D, int TILE_KEYS, typename T, typename Softmax>
static std::vector<float> mmaAttention(const FlashAttentionMmaDetails& details, const DeviceInputs<T>& in,
                                       const Softmax& softmax) {
    constexpr bool FP8 = sizeof(T) == 1;
    constexpr int BLOCK_Q = FP8 || D == 64 ? 64 : 128, NUM_WARPS = BLOCK_Q == 64 ? 4 : 8;
    const auto q = makeAttentionRead<T>(in.q.ptr, details.batchHeads, details.seqQ, D);
    const auto k = makeAttentionRead<T>(in.k.ptr, details.batchHeads, details.seqK, D);
    const auto v = makeAttentionRead<T>(in.v.ptr, details.batchHeads, details.seqK, D);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    const auto product = std::conditional_t<FP8, MmaM16N8K32E4m3, MmaM16N8K16Bf16>::build();
    const auto products = make_tuple(product, product);
    const DeviceBuffer<float> o(elementsOfOutput(details, D));
    const auto output = pairsOfFloats<D>(o.ptr, details);
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, D, AttentionStaging::COPY, AttentionStaging::COPY,
                                     std::decay_t<decltype(q)>, std::decay_t<decltype(k)>, std::decay_t<decltype(v)>,
                                     std::decay_t<decltype(stages)>, std::decay_t<decltype(products)>, Softmax,
                                     std::decay_t<decltype(output)>, BLOCK_Q, TILE_KEYS, NUM_WARPS>;
    Stream stream;
    executeOperations<DPP>(stream, details, q, k, v, stages, products, softmax, output);
    stream.sync();
    gpuErrchk(cudaGetLastError());
    return o.download();
}

// The output of the call with every kind of products that this build has, and the name of the kind
static const std::string EMULATED = "emulated", REAL = "tcgen05";
using Outputs = std::vector<std::pair<std::string, std::vector<float>>>;
template <int D, int SCORE_COLUMNS, int TILE_KEYS, typename T, typename Softmax, typename... Sum>
static Outputs outputsOf(const FlashAttentionMmaDetails& details, const DeviceInputs<T>& in, const Softmax& softmax,
                         const Sum&... sum) {
    Outputs outputs;
    const DeviceBuffer<float> o(elementsOfOutput(details, D));
    emulatedAttention<D, SCORE_COLUMNS, TILE_KEYS>(details, in, softmax, pairsOfFloats<D>(o.ptr, details), Reading{},
                                                   sum...);
    outputs.emplace_back(EMULATED, o.download());
#if defined(FKL_TEST_TCGEN05)
    const DeviceBuffer<float> real(elementsOfOutput(details, D));
    const auto product = MmaTmem<T>::build();
    tmemAttention<D, SCORE_COLUMNS, TILE_KEYS>(details, in, make_tuple(product, product, sum...), softmax,
                                               pairsOfFloats<D>(real.ptr, details), true);
    outputs.emplace_back(REAL, real.download());
#endif
    return outputs;
}

// ---- The checks ---------------------------------------------------------------------------------------------------------

/* The bounds of the difference to FlashAttentionMmaDPP. A probability that is rounded to the other neighbour changes one row
 * by a part of one v: the mean over the output hides it, and shows everything else. The FP8 sum of an sm_89 GPU keeps only
 * 14 bits (MmaM16N8K32E4m3), and for the one of tcgen05 it is not known: there the bounds are the ones of the oracle. */
static bool isSm89 = false;
template <typename T>
static Bounds boundsToMma(const std::string& kind) {
    return { BOUNDS<T>.largest, sizeof(T) == 1 && (isSm89 || kind == REAL) ? BOUNDS<T>.mean : 1e-5 };
}

static void checkOutput(const std::string& name, const std::vector<float>& got, const std::vector<double>& exact,
                        const std::vector<float>& mma, const Bounds bounds, const Bounds toMma) {
    const Bounds error = differences(got, exact), difference = differences(got, mma);
    report(name,
           error.largest <= bounds.largest && error.mean <= bounds.mean && difference.largest <= toMma.largest &&
               difference.mean <= toMma.mean,
           "largest error " + std::to_string(error.largest) + ", mean " + std::to_string(error.mean) +
               "; difference to FlashAttentionMmaDPP: largest " + std::to_string(difference.largest) + ", mean " +
               std::to_string(difference.mean * 1e6) + "e-6");
}
template <typename T>
static void checkOutputs(const std::string& name, const Outputs& outputs, const std::vector<double>& exact,
                         const std::vector<float>& mma) {
    for (const auto& [kind, got] : outputs) {
        checkOutput(name + ", " + kind, got, exact, mma, BOUNDS<T>, boundsToMma<T>(kind));
    }
}

// The usual attention on random values: S read once and in parts of 32 columns, and with tiles of 64 keys; and all of it
// again with the pair forms of the IOps
template <int D, typename T>
static void testAttention(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                          const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(bh, seqQ, D, rng)), k(randomValues(bh, seqK, D, rng)), v(randomValues(bh, seqK, D, rng));
    const FlashAttentionMmaDetails details{ bh, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const DeviceInputs<T> in(q, k, v);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const std::vector<float> mma = mmaAttention<D, 128>(details, in, softmax);
    checkOutputs<T>(name, outputsOf<D, 128, 128>(details, in, softmax), exact, mma);
    checkOutputs<T>(name + nameOfTiles<32, 128>(), outputsOf<D, 32, 128>(details, in, softmax), exact, mma);
    const std::vector<float> mma64 = mmaAttention<D, 64>(details, in, softmax);
    checkOutputs<T>(name + nameOfTiles<64, 64>(), outputsOf<D, 64, 64>(details, in, softmax), exact, mma64);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                         Exp2ScaledProbabilityPair::build(scale2));
    checkOutputs<T>(name + ", pairs", outputsOf<D, 128, 128>(details, in, pairs), exact, mma);
    checkOutputs<T>(name + ", pairs" + nameOfTiles<32, 128>(), outputsOf<D, 32, 128>(details, in, pairs), exact, mma);
    checkOutputs<T>(name + ", pairs" + nameOfTiles<64, 64>(), outputsOf<D, 64, 64>(details, in, pairs), exact, mma64);
}

// Scores that depend on the row and the key, with 64 columns of S in registers: a half of a tile of 128 keys, and all the
// ones of a tile of 64
template <int D, typename T>
static void testBand(const std::string& name, const int seqQ, const int seqK, const bool causal, const int window,
                     const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(1, seqQ, D, rng)), k(randomValues(1, seqK, D, rng)), v(randomValues(1, seqK, D, rng));
    const FlashAttentionMmaDetails details{ 1, seqQ, seqK, causal };
    const float usual = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale, scale2 = nearPowerOfTwo(usual);
    const float bias = 0.02f;   // of a score in the natural base, for each key of distance
    const BandParams band{ bias * LOG2E / scale2, window };
    const auto softmax = softmaxOf<T>(scale2, v.scale, BandScore::build(band), BandEdgeScore::build(band),
                                      Exp2ScaledEdgeProbability::build(scale2));
    const DeviceInputs<T> in(q, k, v);
    const auto change = [&](const double s, const int row, const int key) {
        return std::abs(row - key) >= window ? -INFINITY : s * scale2 / usual + bias * std::abs(row - key);
    };
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, change);
    const std::vector<float> mma = mmaAttention<D, 128>(details, in, softmax);
    const std::vector<float> mma64 = mmaAttention<D, 64>(details, in, softmax);
    checkOutputs<T>(name + nameOfTiles<64, 128>(), outputsOf<D, 64, 128>(details, in, softmax), exact, mma);
    checkOutputs<T>(name + nameOfTiles<64, 64>(), outputsOf<D, 64, 64>(details, in, softmax), exact, mma64);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, BandScore::build(band), BandEdgeScore::build(band),
                                         Exp2ScaledEdgeProbabilityPair::build(scale2));
    checkOutputs<T>(name + ", pairs" + nameOfTiles<64, 128>(), outputsOf<D, 64, 128>(details, in, pairs), exact, mma);
    checkOutputs<T>(name + ", pairs" + nameOfTiles<64, 64>(), outputsOf<D, 64, 64>(details, in, pairs), exact, mma64);
}

/* One key whose score is 8 above the ones of 4095 others, which have the same v = 1 (testPeakedRow of
 * utest_flash_attention_tmem.h): the sum needs 19 bits. The emulated products have them. With the real ones this shows
 * whether the tensor cores keep them: if not, the first check fails, and the second one, with a third product that adds the
 * tiles in fp32, does not. */
template <typename T>
static void testPeakedRow() {
    constexpr int D = 64, S = 4096;
    const FlashAttentionMmaDetails details{ 1, 130, S, false };
    std::vector<float> kValues(static_cast<size_t>(S) * D, 0.f), vValues(static_cast<size_t>(S) * D, 1.f);
    std::fill(kValues.begin(), kValues.begin() + D, 1.f);
    std::fill(vValues.begin(), vValues.begin() + D, 0.f);
    const Operand<T> q(std::vector<float>(static_cast<size_t>(details.seqQ) * D, 1.f)), k(kValues), v(vValues);
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const DeviceInputs<T> in(q, k, v);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const std::vector<float> mma = mmaAttention<D, 128>(details, in, softmax);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                         Exp2ScaledProbabilityPair::build(scale2));
    const Bounds bounds{ 4e-3, 4e-3 }, toMma = isSm89 ? Bounds{ 1.0, 1.0 } : Bounds{ 8e-3, 8e-3 };
    const std::string name = "FA-TMEM GPU FP8 one key 8 above 4095 others, d64, ";
    for (const auto& [kind, got] : outputsOf<D, 128, 128>(details, in, pairs)) {
        checkOutput(name + kind, got, exact, mma, bounds, toMma);
    }
    for (const auto& [kind, got] : outputsOf<D, 128, 128>(details, in, pairs, AddPair::build())) {
        checkOutput(name + "the tiles added by an IOp, " + kind, got, exact, mma, bounds, toMma);
    }
}

/* The output of the usual call, pairs of bf16: it has to be the fp32 output, rounded. And a test of the test: products that
 * read K and V as if their tiles had no swizzle have to be found. */
template <typename T>
static void testOutputAndSwizzle() {
    constexpr int D = 64;
    std::mt19937 rng(231);
    const FlashAttentionMmaDetails details{ 2, 200, 300, false };
    const Operand<T> q(randomValues(2, details.seqQ, D, rng)), k(randomValues(2, details.seqK, D, rng)),
                     v(randomValues(2, details.seqK, D, rng));
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                           Exp2ScaledProbabilityPair::build(scale2));
    const DeviceInputs<T> in(q, k, v);
    const size_t n = elementsOfOutput(details, D);
    const DeviceBuffer<float> floats(n), mistake(n);
    const DeviceBuffer<__nv_bfloat16> halves(n);
    emulatedAttention<D, 128, 128>(details, in, softmax, pairsOfFloats<D>(floats.ptr, details), Reading{});
    emulatedAttention<D, 128, 128>(details, in, softmax, Float2ToBf16x2::build().then(PerThreadWrite<ND::_3D, uint>::build(
        RawPtr<ND::_3D, uint>{ reinterpret_cast<uint*>(halves.ptr),
                               PtrDims<ND::_3D>(D / 2, details.seqQ, details.batchHeads, 1, D * sizeof(__nv_bfloat16)) })),
                                   Reading{});
    const std::vector<float> expected = floats.download();
    const std::vector<__nv_bfloat16> got = halves.download();
    size_t different = 0;   // a NaN is not equal to anything
    for (size_t i = 0; i < n; ++i) different += valueOf(__float2bfloat16(expected[i])) == valueOf(got[i]) ? 0 : 1;
    report("FA-TMEM GPU FP8 dense d64 b2 s200->s300, output in bf16", different == 0,
           std::to_string(different) + " elements are not the fp32 ones, rounded");

    emulatedAttention<D, 128, 128>(details, in, softmax, pairsOfFloats<D>(mistake.ptr, details), Reading{ false });
    const Bounds error = differences(mistake.download(), oracle<D>(details, q.exact, k.exact, v.exact, nullptr));
    report("FA-TMEM GPU a product that reads K and V without the swizzle", error.mean > BOUNDS<T>.mean,
           "the mean error is " + std::to_string(error.mean) + ", it has to be seen");
}

// A template, as testFp8Products of utest_flash_attention_mma.h: no kernel is instantiated when COMPILES is false
template <bool COMPILES>
static void runTests() {
    if constexpr (COMPILES) {
        using Fp8 = __nv_fp8_e4m3;
        using Bf16 = __nv_bfloat16;
        testAttention<64, Fp8>("FA-TMEM GPU FP8 dense d64 b2 s512", 2, 512, 512, false, 201);
        testAttention<64, Fp8>("FA-TMEM GPU FP8 dense d64 ragged s67->s333", 2, 67, 333, false, 202);
        testAttention<64, Fp8>("FA-TMEM GPU FP8 causal d64 ragged s301", 2, 301, 301, true, 203);
        testAttention<64, Fp8>("FA-TMEM GPU FP8 causal d64 b1 s4096", 1, 4096, 4096, true, 204);
        testAttention<128, Fp8>("FA-TMEM GPU FP8 dense d128 ragged s70->s300", 2, 70, 300, false, 205);
        testAttention<128, Fp8>("FA-TMEM GPU FP8 causal d128 b2 s200", 2, 200, 200, true, 206);
        testAttention<128, Fp8>("FA-TMEM GPU FP8 dense d128 b1 s2048->s260", 1, 2048, 260, false, 207);
        testAttention<64, Bf16>("FA-TMEM GPU bf16 dense d64 b2 s64", 2, 64, 64, false, 211);
        testAttention<64, Bf16>("FA-TMEM GPU bf16 causal d64 b2 s256", 2, 256, 256, true, 212);
        testAttention<64, Bf16>("FA-TMEM GPU bf16 dense d64 ragged s67->s131", 2, 67, 131, false, 213);
        testAttention<128, Bf16>("FA-TMEM GPU bf16 dense d128 b1 s128", 1, 128, 128, false, 215);
        testAttention<128, Bf16>("FA-TMEM GPU bf16 causal d128 b2 s200", 2, 200, 200, true, 216);
        testAttention<128, Bf16>("FA-TMEM GPU bf16 dense d128 ragged s70->s300", 2, 70, 300, false, 217);
        // causal, with more queries than keys and with fewer: the keys end before the diagonal of the last rows, or after it
        testAttention<64, Fp8>("FA-TMEM GPU FP8 causal d64 ragged s300->s160", 2, 300, 160, true, 208);
        testAttention<128, Fp8>("FA-TMEM GPU FP8 causal d128 ragged s130->s333", 2, 130, 333, true, 209);
        testAttention<128, Bf16>("FA-TMEM GPU bf16 causal d128 ragged s200->s20", 2, 200, 20, true, 218);
        testBand<64, Fp8>("FA-TMEM GPU FP8 bias and window 100, dense d64 s300->s400", 300, 400, false, 100, 221);
        testBand<128, Bf16>("FA-TMEM GPU bf16 bias and window 200, causal d128 s500", 500, 500, true, 200, 222);
        // 90 of these rows have no key
        testBand<64, Fp8>("FA-TMEM GPU FP8 bias and window 60, dense d64 s300->s150", 300, 150, false, 60, 223);
        testPeakedRow<Fp8>();
        testOutputAndSwizzle<Fp8>();
    } else {
        std::cout << "FA-TMEM GPU: LEFT OUT at compile time, this test is compiled for a GPU older than sm_89, which has no "
                     "FP8 tensor cores for the reference" << std::endl;
    }
}

int launch() {
    int device = 0, major = 0, minor = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    gpuErrchk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major * 10 + minor < 89) {
        std::cout << "FA-TMEM GPU: the reference needs sm_89 or newer, skipped on this device" << std::endl;
        return 0;
    }
    isSm89 = major == 8;
    runTests<oldestArchitecture() >= 890>();
    if (failures == 0) { return 0; }
    std::cout << failures << " FlashAttentionTmemDPP check(s) on the GPU FAILED" << std::endl;
    return -1;
}
