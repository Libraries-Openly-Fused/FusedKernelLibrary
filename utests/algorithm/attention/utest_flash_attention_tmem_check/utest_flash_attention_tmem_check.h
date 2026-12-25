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

// The checks that the executor of FlashAttentionTmemDPP makes (attention_tmem_detail::iopsAreValid and reportIOps in
// flash_attention_tmem.h, and the arguments), made as the ones of utest_flash_attention_check. The products of this test
// do nothing and compile for every GPU, and no kernel is launched: it needs no GPU. The mistakes, one per static_assert,
// each in an execution that is otherwise correct:
//    1. HEAD_DIM 96
//    2. SCORE_COLUMNS 16
//    3. the stages are a Tuple of two
//    4. the products are a Tuple of one
//    5. the softmax is a Tuple of 13 (the NORMALIZER left out)
//    6. a product that takes the fragments of mma.sync (MmaM16N8K16Bf16)
//    7. a product operation without DEPTH
//    8. a product operation that names no machine
//    9-14. a machine that lacks a function: gridX, anyOfWarp, fenceProxies, release, the store of floats, fenceBeforeBarrier
//   15. products of different machines
//   16. a third product that does not add two floats
//   17. products of DEPTH 32 on bf16 reads
//   18. a stage for K
//   19. an INIT IOp that does not take NullType
//   20. a SCORE IOp that takes the Tuple of a tile that crosses the shape
//   21. products of DEPTH 32 with a pack of two probabilities
//   22. an output that writes float, not float2
//   23. the products of tcgen05 compiled for sm_89, which does not have it
//   24. TILE_KEYS 32
//   25. tiles of 64 keys with 128 columns of S in registers
//   26. the pair forms with a SUM for one value
//   27. the IOps for one value with the pair form of the NORMALIZER
// Without a macro this file is the test of the correct types and of the arguments that must throw. With
// FKL_ATTENTION_TMEM_CHECK_WRONG=1 to 27 it holds only the WRONG execution, which must not compile (CMakeLists.txt of this
// folder).
#define __ONLY_CU__ // This file is only generated and compiled with nvcc, not with the host compiler
#include <tests/main.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_tmem.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef FKL_ATTENTION_TMEM_CHECK_WRONG
#define FKL_ATTENTION_TMEM_CHECK_WRONG 0
#endif

constexpr int CHECK_D = 64;
constexpr int CHECK_BH = 2;
constexpr int CHECK_S = 64;

struct NullMachine {
    __device__ int thread() const { return 0; }
    __device__ int blockX() const { return 0; }
    __device__ int blockY() const { return 0; }
    __device__ int gridX() const { return 1; }
    __device__ bool issues() const { return true; }
    __device__ uint32_t sharedMemory() const { return 0; }
    __device__ void barrier() const {}
    __device__ bool anyOfWarp(const bool x) const { return x; }
    __device__ void copy(uint32_t, const void*, bool) const {}
    __device__ void waitCopies() const {}
    __device__ void fenceProxies() const {}
    __device__ void allocate(uint32_t, int) const {}
    __device__ uint32_t tensorMemory(uint32_t) const { return 0; }
    __device__ void release(uint32_t, int) const {}
    template <int N>
    __device__ void load(float (&r)[N], uint32_t) const { for (float& x : r) x = 0.f; }
    __device__ void waitLoads() const {}
    template <typename T, int N>
    __device__ void store(uint32_t, const T (&)[N]) const {}
    __device__ void waitStores() const {}
    __device__ void startPhases(uint32_t) const {}
    __device__ void commit(uint32_t) const {}
    __device__ void waitProducts(uint32_t, int) const {}
    __device__ void fenceBeforeBarrier() const {}
    __device__ void fenceAfterBarrier() const {}
};
struct NoGridX : NullMachine { int gridX() const = delete; };
struct NoAnyOfWarp : NullMachine { bool anyOfWarp(bool) const = delete; };
struct NoFenceProxies : NullMachine { void fenceProxies() const = delete; };
struct NoRelease : NullMachine { void release(uint32_t, int) const = delete; };
struct NoStoreOfFloats : NullMachine {
    template <int N>
    __device__ void store(uint32_t, const uint32_t (&)[N]) const {}
};
struct NoFenceBeforeBarrier : NullMachine { void fenceBeforeBarrier() const = delete; };

template <typename Machine>
struct NullProduct {
private:
    using SelfType = NullProduct<Machine>;
public:
    FK_STATIC_STRUCT(NullProduct, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = fk::UnaryOperation<fk::TmemOperands, uint32_t, NullProduct<Machine>>;
    DECLARE_UNARY_PARENT
    FK_DEVICE_STATIC Machine machine(const InstantiableType&) { return {}; }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return input.d; }
};
struct NoDepth {
private:
    using SelfType = NoDepth;
public:
    FK_STATIC_STRUCT(NoDepth, SelfType)
    using Parent = fk::UnaryOperation<fk::TmemOperands, uint32_t, NoDepth>;
    DECLARE_UNARY_PARENT
    FK_DEVICE_STATIC NullMachine machine(const InstantiableType&) { return {}; }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return input.d; }
};
struct NoMachine {
private:
    using SelfType = NoMachine;
public:
    FK_STATIC_STRUCT(NoMachine, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = fk::UnaryOperation<fk::TmemOperands, uint32_t, NoMachine>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return input.d; }
};

#if FKL_ATTENTION_TMEM_CHECK_WRONG == 0
// As in utest_flash_attention_check: "IOps" that are not IOps, with a report that says nothing, compile only if the
// executors instantiate nothing else with them
struct TmemCheckNotAnIOp {};
namespace fk {
    namespace attention_tmem_detail {
        template <>
        struct IOpsReport<TmemCheckNotAnIOp, TmemCheckNotAnIOp, TmemCheckNotAnIOp, TmemCheckNotAnIOp, TmemCheckNotAnIOp,
                          TmemCheckNotAnIOp, TmemCheckNotAnIOp, false> {
            static constexpr bool reported = true;
        };
    } // namespace attention_tmem_detail
} // namespace fk

// How many of the IOps of a softmax can be the ones of the other kind (for one value, for pairs) in a call that is right:
// none, because the seven IOps that have a pair form are all of one kind
template <typename Softmax, typename Other, size_t I, size_t... Is>
constexpr auto withOneOf(std::index_sequence<Is...>)
    -> fk::Tuple<fk::attention_tmem_detail::ElementOf<Is, std::conditional_t<Is == I, Other, Softmax>>...>;
template <typename Raw, typename Stages, typename Products, typename Output, typename Softmax, typename Other, size_t... Is>
constexpr int rightWithOneOf(std::index_sequence<Is...>) {
    using All = std::make_index_sequence<fk::FlashAttentionMmaSoftmax::SIZE>;
    return ((fk::attention_tmem_detail::iopsAreValid<Raw, Raw, Raw, Stages, Products,
                                                     decltype(withOneOf<Softmax, Other, Is>(All{})), Output> ? 1 : 0) + ...);
}

static int failures = 0;
template <typename Call>
static void expectThrow(const std::string& what, const Call& call) {
    std::string message;
    try {
        call();
    } catch (const std::invalid_argument& e) {
        message = e.what();
    }
    const bool ok = message.find("FlashAttentionTmemDPP") != std::string::npos;
    std::cout << (ok ? "ok   " : "FAIL ") << what << ": " << (ok ? message : "no std::invalid_argument of the DPP") << std::endl;
    failures += ok ? 0 : 1;
}
#endif

template <typename DPP, typename Q, typename K, typename V, typename Stages, typename Products, typename Softmax,
          typename Output>
static void run(const fk::FlashAttentionMmaDetails& details, const Q& q, const K& k, const V& v, const Stages& stages,
                const Products& products, const Softmax& softmax, const Output& output) {
    fk::Stream stream(static_cast<cudaStream_t>(nullptr));   // no call to the CUDA runtime
    fk::executeOperations<DPP>(stream, details, q, k, v, stages, products, softmax, output);
}

int launch() {
    using Short = fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, CHECK_D>;
    const std::vector<__nv_fp8_e4m3> elements(static_cast<size_t>(CHECK_BH) * CHECK_S * CHECK_D);
    std::vector<float> o(elements.size());
    const auto rows = [&](const int seq) { return fk::makeAttentionRead<__nv_fp8_e4m3>(elements.data(), CHECK_BH, seq, CHECK_D); };
    const auto writes = [&](const int seq) {
        return fk::PerThreadWrite<fk::ND::_3D, float2>::build(fk::RawPtr<fk::ND::_3D, float2>{
            reinterpret_cast<float2*>(o.data()),
            fk::PtrDims<fk::ND::_3D>(CHECK_D / 2, seq, CHECK_BH, 1, CHECK_D * sizeof(float))});
    };

    // The IOps of a correct execution; each wrong one changes one of them
    const fk::FlashAttentionMmaDetails details{CHECK_BH, CHECK_S, CHECK_S, false};
    const auto raw = rows(CHECK_S);
    const auto output = writes(CHECK_S);
    const auto stages = fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{});
    const auto product = NullProduct<NullMachine>::build();
    const auto products = fk::make_tuple(product, product);
    const auto init = fk::AttentionInit::build();
    const auto score = fk::KeepScore::build();
    const auto scoreEdge = fk::MaskOutsideScore::build();
    const auto maxOp = fk::FMax::build();
    const auto rowMax = fk::ScaledShiftedRowMax::build({1.f, 8.f});
    const auto correction = fk::Exp2Difference::build();
    const auto changed = fk::MaxChanged::build();
    const auto probability = fk::Exp2ScaledProbability::build(1.f);
    const auto probabilityEdge = fk::Exp2ScaledEdgeProbability::build(1.f);
    const auto sum = fk::Add<float, float, float, fk::UnaryType>::build();
    const auto mul = fk::Mul<float, float, float, fk::UnaryType>::build();
    const auto pack = fk::PackE4m3x4::build();
    const auto normalizer = fk::InvSum::build();
    const auto softmax = fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability,
                                        probabilityEdge, sum, mul, pack, normalizer, mul);
    // the same with the pair forms
    const auto pairs = fk::make_tuple(fk::AttentionInitPair::build(), score, scoreEdge, maxOp, rowMax, correction, changed,
                                      fk::Exp2ScaledProbabilityPair::build(1.f),
                                      fk::Exp2ScaledEdgeProbabilityPair::build(1.f), fk::AddPair::build(),
                                      fk::MulPair::build(), pack, fk::InvSumPair::build(), fk::MulPair::build());
    (void)softmax; (void)products; (void)pairs;

#if FKL_ATTENTION_TMEM_CHECK_WRONG == 0
    using Raw = std::decay_t<decltype(raw)>;
    using Full = fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, Raw, Raw, Raw, std::decay_t<decltype(stages)>,
                                           std::decay_t<decltype(products)>, std::decay_t<decltype(softmax)>,
                                           std::decay_t<decltype(output)>, 32>;
    using SM = fk::FlashAttentionMmaSoftmax;
    using Stages = std::decay_t<decltype(stages)>;
    using Two = std::decay_t<decltype(products)>;
    using Output = std::decay_t<decltype(output)>;
    using Single = std::decay_t<decltype(softmax)>;
    using Pairs = std::decay_t<decltype(pairs)>;
    using WithPairForm = std::index_sequence<SM::INIT, SM::PROBABILITY, SM::PROBABILITY_EDGE, SM::SUM, SM::RESCALE,
                                             SM::NORMALIZER, SM::FINAL>;
    static_assert(fk::attention_tmem_detail::iopsAreValid<Raw, Raw, Raw, Stages, Two, Single, Output> &&
                  fk::attention_tmem_detail::iopsAreValid<Raw, Raw, Raw, Stages, Two, Pairs, Output>);
    static_assert(rightWithOneOf<Raw, Stages, Two, Output, Single, Pairs>(WithPairForm{}) == 0 &&
                  rightWithOneOf<Raw, Stages, Two, Output, Pairs, Single>(WithPairForm{}) == 0,
                  "IOps of both kinds in one softmax");
    static_assert(rightWithOneOf<Raw, Stages, Two, Output, Pairs, Single>(std::index_sequence<SM::SCORE, SM::MAX>{}) == 2,
                  "the other IOps are the same in both kinds");
    // the tiles that the library chooses, from the DEPTH of the products (32 for 1 byte, 16 for 2) and HEAD_DIM
    static_assert(fk::flashAttentionTmemTileKeys(32, 64) == 128 && fk::flashAttentionTmemTileKeys(32, 128) == 128 &&
                  fk::flashAttentionTmemTileKeys(16, 64) == 128 && fk::flashAttentionTmemTileKeys(16, 128) == 64);

    const TmemCheckNotAnIOp no{};
    run<Short>(details, no, no, no, no, no, no, no);

    // What throws, before any launch
    std::vector<unsigned char> mask(4, 1);
    fk::FlashAttentionMmaDetails masked = details, split = details, noKeys = details, noQueries = details, more = details;
    masked.sparse = fk::BlockSparsity{mask.data(), 1, 1, 64, 64};
    split.splits = 2;
    noKeys.seqK = 0;
    noQueries.seqQ = 0;
    more.seqQ = CHECK_S + 1;
    auto pitched = raw;
    pitched.params.dims.pitch *= 2;
    const auto shorter = rows(CHECK_S - 1);
    const auto shorterOutput = writes(CHECK_S - 1);
    expectThrow("a block-sparse mask", [&] { run<Short>(masked, raw, raw, raw, stages, products, softmax, output); });
    expectThrow("splits", [&] { run<Full>(split, raw, raw, raw, stages, products, softmax, output); });
    expectThrow("no keys", [&] { run<Full>(noKeys, raw, raw, raw, stages, products, softmax, output); });
    expectThrow("no queries", [&] { run<Full>(noQueries, raw, raw, raw, stages, products, softmax, output); });
    expectThrow("more queries than Q has", [&] { run<Full>(more, raw, raw, raw, stages, products, softmax, output); });
    expectThrow("a K with fewer rows", [&] { run<Full>(details, raw, shorter, raw, stages, products, softmax, output); });
    expectThrow("a V with a pitch", [&] { run<Full>(details, raw, raw, pitched, stages, products, softmax, output); });
    expectThrow("an output with fewer rows", [&] { run<Full>(details, raw, raw, raw, stages, products, softmax, shorterOutput); });
    // the third product
    const auto three = fk::make_tuple(product, product, sum);
    expectThrow("a block-sparse mask, three products", [&] { run<Short>(masked, raw, raw, raw, stages, three, softmax, output); });
    // the pair forms, also as the third product, which does not depend on the softmax
    const auto threePairs = fk::make_tuple(product, product, fk::AddPair::build());
    expectThrow("a block-sparse mask, pair forms",
                [&] { run<Short>(masked, raw, raw, raw, stages, products, pairs, output); });
    expectThrow("splits, three products and pair forms",
                [&] { run<Short>(split, raw, raw, raw, stages, threePairs, pairs, output); });
    expectThrow("no keys, a pair form only as the third product",
                [&] { run<Short>(noKeys, raw, raw, raw, stages, threePairs, softmax, output); });
    return failures == 0 ? 0 : -1;
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 1
    run<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, 96>>(details, raw, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 2
    run<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, void, void, void, void, void, void, void, 16>>(
        details, raw, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 3
    run<Short>(details, raw, raw, raw, fk::make_tuple(fk::NoStage{}, fk::NoStage{}), products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 4
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(product), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 5
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                              mul, pack, mul), output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 6
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(product, fk::MmaM16N8K16Bf16::build()), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 7
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(NoDepth::build(), product), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 8
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(product, NoMachine::build()), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG >= 9 && FKL_ATTENTION_TMEM_CHECK_WRONG <= 14
#if FKL_ATTENTION_TMEM_CHECK_WRONG == 9
    using Lacking = NoGridX;
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 10
    using Lacking = NoAnyOfWarp;
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 11
    using Lacking = NoFenceProxies;
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 12
    using Lacking = NoRelease;
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 13
    using Lacking = NoStoreOfFloats;
#else
    using Lacking = NoFenceBeforeBarrier;
#endif
    const auto lacking = NullProduct<Lacking>::build();
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(lacking, lacking), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 15
    struct OtherMachine : NullMachine {};
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(product, NullProduct<OtherMachine>::build()), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 16
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(product, product, changed), softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 17
    const auto raw2 = fk::makeAttentionRead<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(elements.data()), CHECK_BH,
                                                           CHECK_S, CHECK_D);
    run<Short>(details, raw, raw2, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 18
    run<Short>(details, raw, raw, raw, fk::make_tuple(fk::NoStage{}, fk::PackBf16x2::build(), fk::NoStage{}), products, softmax,
               output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 19
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(score, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                              mul, pack, normalizer, mul), output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 20
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(init, scoreEdge, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                              mul, pack, normalizer, mul), output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 21
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                              mul, fk::PackBf16x2::build(), normalizer, mul), output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 22
    run<Short>(details, raw, raw, raw, stages, products, softmax,
               fk::PerThreadWrite<fk::ND::_3D, float>::build(fk::RawPtr<fk::ND::_3D, float>{
                   o.data(), fk::PtrDims<fk::ND::_3D>(CHECK_D, CHECK_S, CHECK_BH, 1, CHECK_D * sizeof(float))}));
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 23
    run<Short>(details, raw, raw, raw, stages, fk::make_tuple(fk::MmaTmemE4m3::build(), fk::MmaTmemE4m3::build()), softmax,
               output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 24
    run<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, void, void, void, void, void, void, void, 32, 32>>(
        details, raw, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 25
    run<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, void, void, void, void, void, void, void, 128, 64>>(
        details, raw, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 26
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(fk::AttentionInitPair::build(), score, scoreEdge, maxOp, rowMax, correction, changed,
                              fk::Exp2ScaledProbabilityPair::build(1.f), fk::Exp2ScaledEdgeProbabilityPair::build(1.f), sum,
                              fk::MulPair::build(), pack, fk::InvSumPair::build(), fk::MulPair::build()), output);
#elif FKL_ATTENTION_TMEM_CHECK_WRONG == 27
    run<Short>(details, raw, raw, raw, stages, products,
               fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                              mul, pack, fk::InvSumPair::build(), mul), output);
#endif
    return 0;
}
