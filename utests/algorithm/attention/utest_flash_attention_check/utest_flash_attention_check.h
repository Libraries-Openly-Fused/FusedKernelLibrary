/* Copyright 2026 Oscar Amoros Huguet

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

// The check of the IOps that the executors of FlashAttentionMmaDPP and FlashAttentionDPP make
// (attention_mma_detail::iopsAreValid and reportIOps in flash_attention_mma.h; attention_detail::iopsAreValid and
// reportIOps in flash_attention.h), made as the one of StencilDPP (utest_stencil_dpp_check). The mistakes of this test,
// one per static_assert, each in an execution that is otherwise correct:
//   FlashAttentionMmaDPP
//    1. Q_STAGING COPY_THEN_STAGE (it is for K and V)
//    2. the stages are a Tuple of two (Q, K, V need three)
//    3. the products are a Tuple of one
//    4. the softmax is a Tuple of 13 (the NORMALIZER left out)
//    5. a Write as the read of Q
//    6. a COPY staging of a read that is not a PerThreadRead<ND::_3D, T> (Bf16AttentionRead, which gives float)
//    7. a stage where COPY has none (PackBf16x2 for Q)
//    8. a product that does not take the fragments (Mul of floats)
//    9. an INIT IOp that does not take NullType (KeepScore)
//   10. a SCORE IOp that takes the Tuple of a tile that crosses the shape (MaskOutsideScore)
//   11. a step that gives another type (PackBf16x2 as the MAX)
//   12. an output that writes float, not float2
//   FlashAttentionDPP
//   13. the products are a Tuple of one
//   14. the softmax is a Tuple of 8 (the NORMALIZER left out)
//   15. a read of Q that gives bf16, not float
//   16. a product that takes the fragments of mma.sync (MmaM16N8K16Bf16)
//   17. an INIT IOp that takes float (InvSum)
//   18. a SCORE IOp that takes Tuple<float, float> (FMax)
//   19. a step that gives bool (MaxChanged as the ROW_MAX)
//   20. an output that writes float2, not float
//   The short FlashAttentionMmaDPP, which chooses its tiles
//   21. the SCORE IOp of 10: the full type reports it, once, although the short one compiles several of them
//   22. tiles in a type without IOp types
//   FlashAttentionMmaDPP, the DEPTH of the products (32: FP8)
//   23. a product operation without DEPTH
//   24. products of different DEPTH (bf16 for Q K^T, FP8 for P V)
//   25. FP8 products on bf16 reads
//   26. bf16 products on e4m3 reads, copied without a stage
//   27. FP8 products with Q_STAGING REGISTERS (the stages give bf16)
//   28. FP8 products with a pack of two probabilities (PackBf16x2)
//   29. FP8 products with HEAD_DIM 96, not a multiple of 64
//   30. FP8 products on the split-KV path
//   31. FP8 products compiled for sm_87, which has no FP8 tensor cores
//   FlashAttentionMmaDPP, the value per token of a stage
//   32. a TokenValue of 12 bytes, which cp.async cannot copy
//   33. a TokenValue of 8 bytes aligned to 4
//   34. a tokenValueAt that gives the address of another type (the copy would take it, and copy other bytes)
//   35. a TokenValue without exec(input, value)
// Without a macro this file is the test of the correct executions. With FKL_ATTENTION_CHECK_WRONG=1 to 35 it holds only
// the WRONG execution, which must not compile: CMakeLists.txt of this folder builds each one as a target that is not part
// of "all", with a ctest test that passes only if the build fails with the message of the check and with no other error.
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
#include <vector>

#ifndef FKL_ATTENTION_CHECK_WRONG
#define FKL_ATTENTION_CHECK_WRONG 0
#endif

constexpr int CHECK_D = 64;
constexpr int CHECK_BH = 1;
constexpr int CHECK_S = 64;

// A stage of quantised K and V with a value per token whose type cp.async cannot copy
struct TwoFloats {
    float x;
    float y;
};
template <typename Value>
struct OwnValueParams {
    const Value* values;
    int seq;
};
template <typename Value>
struct OwnValueStage {
private:
    using SelfType = OwnValueStage<Value>;
public:
    FK_STATIC_STRUCT(OwnValueStage, SelfType)
    using Parent = fk::BinaryOperation<fk::Tuple<uint64_t, fk::Point, bool>, OwnValueParams<Value>, uint4,
                                       OwnValueStage<Value>>;
    DECLARE_BINARY_PARENT
    using TokenValue = Value;
    FK_HOST_DEVICE_STATIC const TokenValue* tokenValueAt(const fk::Point token, const ParamsType& params) {
        return params.values + (long)token.z * params.seq + token.y;
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        return exec(input, *tokenValueAt(fk::get<1>(input), params));
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const TokenValue& value) {
        return fk::TokenDequantStage<int8_t>::exec(input, value.x);
    }
};

#if FKL_ATTENTION_CHECK_WRONG == 34 || FKL_ATTENTION_CHECK_WRONG == 35
// A stage with a right TokenValue whose functions do not fit it
struct WrongCallsStage {
private:
    using SelfType = WrongCallsStage;
public:
    FK_STATIC_STRUCT(WrongCallsStage, SelfType)
    using Parent = fk::BinaryOperation<fk::Tuple<uint64_t, fk::Point, bool>, OwnValueParams<float>, uint4, WrongCallsStage>;
    DECLARE_BINARY_PARENT
    using TokenValue = float;
#if FKL_ATTENTION_CHECK_WRONG == 34
    FK_HOST_DEVICE_STATIC const double* tokenValueAt(const fk::Point token, const ParamsType& params) {
        return reinterpret_cast<const double*>(params.values) + (long)token.z * params.seq + token.y;
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const TokenValue& value) {
        return fk::TokenDequantStage<int8_t>::exec(input, value);
    }
#else
    FK_HOST_DEVICE_STATIC const TokenValue* tokenValueAt(const fk::Point token, const ParamsType& params) {
        return params.values + (long)token.z * params.seq + token.y;
    }
#endif
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const fk::Point token = fk::get<1>(input);
        return fk::TokenDequantStage<int8_t>::exec(input, params.values[(long)token.z * params.seq + token.y]);
    }
};
#endif

template <fk::AttentionStaging QS, typename Q, typename K, typename V, typename Stages, typename Products, typename Softmax,
          typename Output>
static void runMma(fk::Stream& stream, const Q& q, const K& k, const V& v, const Stages& stages, const Products& products,
                   const Softmax& softmax, const Output& output) {
    using DPP = fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, QS, fk::AttentionStaging::COPY, Q, K, V, Stages,
                                         Products, Softmax, Output, 64, 64, 4>;
    fk::executeOperations<DPP>(stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, q, k, v, stages,
                               products, softmax, output);
}

// The same call with the short type
template <typename Q, typename K, typename V, typename Stages, typename Products, typename Softmax, typename Output>
static void runMmaShort(fk::Stream& stream, const Q& q, const K& k, const V& v, const Stages& stages,
                        const Products& products, const Softmax& softmax, const Output& output) {
    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, CHECK_D>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, q, k, v, stages, products, softmax, output);
}

template <typename Q, typename K, typename V, typename Products, typename Softmax, typename Output>
static void runSimt(fk::Stream& stream, const Q& q, const K& k, const V& v, const Products& products, const Softmax& softmax,
                    const Output& output) {
    using DPP = fk::FlashAttentionDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, Q, K, V, Products, Softmax, Output>;
    fk::executeOperations<DPP>(stream, fk::FlashAttentionDetails{CHECK_BH, CHECK_S, CHECK_S, false}, q, k, v, products,
                               softmax, output);
}

// A product operation with the right fragments that does not say their k
struct NoDepthMma {
private:
    using SelfType = NoDepthMma;
public:
    FK_STATIC_STRUCT(NoDepthMma, SelfType)
    using Parent = fk::UnaryOperation<fk::Tuple<uint4, uint2, float4>, float4, NoDepthMma>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return fk::MmaM16N8K16Bf16::exec(input); }
};

#if FKL_ATTENTION_CHECK_WRONG == 0
// As in utest_stencil_dpp_check: g++ does not instantiate the function templates that an instantiation uses after its
// first error, so here the reports of "IOps" that are not IOps are specialized to say nothing: executing them compiles
// only if the executors discard the execution, with every compiler.
struct AttentionCheckNotAnIOp {};
namespace fk {
    namespace attention_mma_detail {
        template <>
        struct IOpsReport<AttentionStaging::COPY, AttentionStaging::COPY, AttentionCheckNotAnIOp, AttentionCheckNotAnIOp,
                          AttentionCheckNotAnIOp, AttentionCheckNotAnIOp, AttentionCheckNotAnIOp, AttentionCheckNotAnIOp,
                          AttentionCheckNotAnIOp, false> {
            static constexpr bool reported = true;
        };
    } // namespace attention_mma_detail
    namespace attention_detail {
        template <>
        struct IOpsReport<AttentionCheckNotAnIOp, AttentionCheckNotAnIOp, AttentionCheckNotAnIOp, AttentionCheckNotAnIOp,
                          AttentionCheckNotAnIOp, AttentionCheckNotAnIOp, false> {
            static constexpr bool reported = true;
        };
    } // namespace attention_detail
} // namespace fk
#endif

int launch() {
    fk::Stream stream;
    __nv_bfloat16* bq = nullptr;
    float* fq = nullptr;
    float* o = nullptr;
    const size_t n = static_cast<size_t>(CHECK_BH) * CHECK_S * CHECK_D;
    gpuErrchk(cudaMalloc(&bq, n * sizeof(__nv_bfloat16)));
    gpuErrchk(cudaMalloc(&fq, n * sizeof(float)));
    gpuErrchk(cudaMalloc(&o, n * sizeof(float)));
    const float scale = rsqrtf(static_cast<float>(CHECK_D));
    const float scale2 = scale * 1.4426950408889634f;

    // The IOps of a correct execution of each DPP; each wrong one changes one of them
    const auto raw = fk::makeAttentionRead<__nv_bfloat16>(bq, CHECK_BH, CHECK_S, CHECK_D);
    const auto stages = fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{});
    const auto products = fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K16Bf16::build());
    const auto init = fk::AttentionInit::build();
    const auto score = fk::KeepScore::build();
    const auto scoreEdge = fk::MaskOutsideScore::build();
    const auto maxOp = fk::FMax::build();
    const auto rowMax = fk::ScaledRowMax::build(scale2);
    const auto correction = fk::Exp2Difference::build();
    const auto changed = fk::MaxChanged::build();
    const auto probability = fk::Exp2ScaledProbability::build(scale2);
    const auto probabilityEdge = fk::Exp2ScaledEdgeProbability::build(scale2);
    const auto sum = fk::Add<float, float, float, fk::UnaryType>::build();
    const auto rescale = fk::Mul<float, float, float, fk::UnaryType>::build();
    const auto pack = fk::PackBf16x2::build();
    const auto normalizer = fk::InvSum::build();
    const auto finalOp = fk::Mul<float, float, float, fk::UnaryType>::build();
    const auto output = fk::PerThreadWrite<fk::ND::_3D, float2>::build(fk::RawPtr<fk::ND::_3D, float2>{
        reinterpret_cast<float2*>(o), fk::PtrDims<fk::ND::_3D>(CHECK_D / 2, CHECK_S, CHECK_BH, 1, CHECK_D * sizeof(float))});

    const auto read = fk::makeAttentionRead(fq, CHECK_BH, CHECK_S, CHECK_D);
    const auto simtProducts = fk::make_tuple(fk::MulAccumulate::build(), fk::MulAccumulate::build());
    const auto simtScore = fk::ScaleScore::build(scale);
    const auto simtMax = fk::AttnMax::build();
    const auto simtExp = fk::ExpDifference::build();
    const auto simtOutput = fk::PerThreadWrite<fk::ND::_3D, float>::build(fk::RawPtr<fk::ND::_3D, float>{
        o, fk::PtrDims<fk::ND::_3D>(CHECK_D, CHECK_S, CHECK_BH, 1, CHECK_D * sizeof(float))});

#if FKL_ATTENTION_CHECK_WRONG == 0
    // Wrong IOps with a silent report: nothing else is instantiated with them (see AttentionCheckNotAnIOp)
    const AttentionCheckNotAnIOp no{};
    runMma<fk::AttentionStaging::COPY>(stream, no, no, no, no, no, no, no);
    runMmaShort(stream, no, no, no, no, no, no, no);
    runSimt(stream, no, no, no, no, no, no);
    // The correct executions on the GPU (sm_80 or newer for the tensor cores): Q = K = V, all ones, so every output is 1
    int device = 0, major = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    bool ok = true;
    std::vector<__nv_bfloat16> ones(n, __float2bfloat16(1.f));
    std::vector<float> onesF(n, 1.f), got(n);
    gpuErrchk(cudaMemcpy(bq, ones.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(fq, onesF.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    if (major >= 8) {
        runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products,
            fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                           rescale, pack, normalizer, finalOp),
            output);
        stream.sync();
        gpuErrchk(cudaMemcpy(got.data(), o, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (const float x : got) ok = ok && std::abs(x - 1.f) < 1e-3f;
        gpuErrchk(cudaMemset(o, 0xff, n * sizeof(float)));
        runMmaShort(stream, raw, raw, raw, stages, products,
            fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                           rescale, pack, normalizer, finalOp),
            output);
        stream.sync();
        std::vector<float> gotShort(n);
        gpuErrchk(cudaMemcpy(gotShort.data(), o, n * sizeof(float), cudaMemcpyDeviceToHost));
        ok = ok && gotShort == got;
    }
    runSimt(stream, read, read, read, simtProducts,
            fk::make_tuple(init, simtScore, simtMax, simtExp, simtExp, sum, rescale, normalizer, finalOp), simtOutput);
    stream.sync();
    gpuErrchk(cudaMemcpy(got.data(), o, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (const float x : got) ok = ok && std::abs(x - 1.f) < 1e-5f;
    cudaFree(bq); cudaFree(fq); cudaFree(o);
    return ok ? 0 : -1;
#else
    const auto softmax = fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability,
                                        probabilityEdge, sum, rescale, pack, normalizer, finalOp);
    const auto simtSoftmax = fk::make_tuple(init, simtScore, simtMax, simtExp, simtExp, sum, rescale, normalizer, finalOp);
    // The IOps of a correct execution with FP8 products
    const auto raw8 = fk::makeAttentionRead<__nv_fp8_e4m3>(reinterpret_cast<const __nv_fp8_e4m3*>(bq), CHECK_BH, CHECK_S, CHECK_D);
    const auto products8 = fk::make_tuple(fk::MmaM16N8K32E4m3::build(), fk::MmaM16N8K32E4m3::build());
    const auto softmax8 = fk::make_tuple(init, score, scoreEdge, maxOp, fk::ScaledShiftedRowMax::build({scale2, 8.f}), correction,
                                         changed, probability, probabilityEdge, sum, rescale, fk::PackE4m3x4::build(),
                                         normalizer, finalOp);
    (void)read; (void)simtProducts; (void)simtOutput; (void)softmax; (void)simtSoftmax;
    (void)raw8; (void)products8; (void)softmax8;
#if FKL_ATTENTION_CHECK_WRONG == 1
    runMma<fk::AttentionStaging::COPY_THEN_STAGE>(stream, raw, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 2
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, fk::make_tuple(fk::NoStage{}, fk::NoStage{}), products,
                                       softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 3
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, fk::make_tuple(fk::MmaM16N8K16Bf16::build()), softmax,
                                       output);
#elif FKL_ATTENTION_CHECK_WRONG == 4
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products,
        fk::make_tuple(init, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                       rescale, pack, finalOp),
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 5
    runMma<fk::AttentionStaging::COPY>(stream, output, raw, raw, stages, products, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 6
    runMma<fk::AttentionStaging::COPY>(stream, fk::makeAttentionRead(bq, CHECK_BH, CHECK_S, CHECK_D), raw, raw, stages,
                                       products, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 7
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, fk::make_tuple(pack, fk::NoStage{}, fk::NoStage{}), products,
                                       softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 8
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages,
                                       fk::make_tuple(fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                      fk::MmaM16N8K16Bf16::build()),
                                       softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 9
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products,
        fk::make_tuple(score, score, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                       rescale, pack, normalizer, finalOp),
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 10
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products,
        fk::make_tuple(init, scoreEdge, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                       rescale, pack, normalizer, finalOp),
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 11
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products,
        fk::make_tuple(init, score, scoreEdge, pack, rowMax, correction, changed, probability, probabilityEdge, sum,
                       rescale, pack, normalizer, finalOp),
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 12
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages, products, softmax, simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 13
    runSimt(stream, read, read, read, fk::make_tuple(fk::MulAccumulate::build()), simtSoftmax, simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 14
    runSimt(stream, read, read, read, simtProducts,
            fk::make_tuple(init, simtScore, simtMax, simtExp, simtExp, sum, rescale, finalOp), simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 15
    runSimt(stream, raw, read, read, simtProducts, simtSoftmax, simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 16
    runSimt(stream, read, read, read, fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MulAccumulate::build()),
            simtSoftmax, simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 17
    runSimt(stream, read, read, read, simtProducts,
            fk::make_tuple(normalizer, simtScore, simtMax, simtExp, simtExp, sum, rescale, normalizer, finalOp),
            simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 18
    runSimt(stream, read, read, read, simtProducts,
            fk::make_tuple(init, maxOp, simtMax, simtExp, simtExp, sum, rescale, normalizer, finalOp), simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 19
    runSimt(stream, read, read, read, simtProducts,
            fk::make_tuple(init, simtScore, changed, simtExp, simtExp, sum, rescale, normalizer, finalOp), simtOutput);
#elif FKL_ATTENTION_CHECK_WRONG == 20
    runSimt(stream, read, read, read, simtProducts, simtSoftmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 21
    runMmaShort(stream, raw, raw, raw, stages, products,
        fk::make_tuple(init, scoreEdge, scoreEdge, maxOp, rowMax, correction, changed, probability, probabilityEdge, sum,
                       rescale, pack, normalizer, finalOp),
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 22
    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, fk::AttentionStaging::COPY,
                                                   fk::AttentionStaging::COPY, void, void, void, void, void, void, void,
                                                   64, 64, 4>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, raw, raw, raw, stages, products, softmax,
        output);
#elif FKL_ATTENTION_CHECK_WRONG == 23
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages,
                                       fk::make_tuple(fk::MmaM16N8K16Bf16::build(), NoDepthMma::build()), softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 24
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw, raw, stages,
                                       fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K32E4m3::build()), softmax,
                                       output);
#elif FKL_ATTENTION_CHECK_WRONG == 25
    runMma<fk::AttentionStaging::COPY>(stream, raw8, raw, raw, stages, products8, softmax8, output);
#elif FKL_ATTENTION_CHECK_WRONG == 26
    runMma<fk::AttentionStaging::COPY>(stream, raw, raw8, raw8, stages, products, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 27
    runMma<fk::AttentionStaging::REGISTERS>(stream, raw8, raw8, raw8, stages, products8, softmax8, output);
#elif FKL_ATTENTION_CHECK_WRONG == 28
    runMma<fk::AttentionStaging::COPY>(stream, raw8, raw8, raw8, stages, products8, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 29
    using Raw8 = std::decay_t<decltype(raw8)>;
    fk::executeOperations<fk::FlashAttentionMmaDPP<
        fk::ParArch::GPU_NVIDIA, 96, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY, Raw8, Raw8, Raw8,
        std::decay_t<decltype(stages)>, std::decay_t<decltype(products8)>, std::decay_t<decltype(softmax8)>,
        std::decay_t<decltype(output)>, 64, 64, 4>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, raw8, raw8, raw8, stages, products8,
        softmax8, output);
#elif FKL_ATTENTION_CHECK_WRONG == 30
    using Raw8 = std::decay_t<decltype(raw8)>;
    fk::executeOperations<fk::FlashAttentionMmaSplitKVDPP<
        fk::ParArch::GPU_NVIDIA, CHECK_D, true, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY, Raw8, Raw8, Raw8,
        std::decay_t<decltype(stages)>, std::decay_t<decltype(products8)>, std::decay_t<decltype(softmax8)>, 64, 64, 4>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false, fk::BlockSparsity{}, o, 2}, raw8, raw8, raw8,
        stages, products8, softmax8);
#elif FKL_ATTENTION_CHECK_WRONG == 31
    runMma<fk::AttentionStaging::COPY>(stream, raw8, raw8, raw8, stages, products8, softmax8, output);
#elif FKL_ATTENTION_CHECK_WRONG == 32 || FKL_ATTENTION_CHECK_WRONG == 33
    using WrongValue = std::conditional_t<FKL_ATTENTION_CHECK_WRONG == 32, float3, TwoFloats>;
    const auto stage = OwnValueStage<WrongValue>::build({ nullptr, CHECK_S });
    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, fk::AttentionStaging::COPY,
                                                   fk::AttentionStaging::COPY_THEN_STAGE>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, raw, raw8, raw8,
        fk::make_tuple(fk::NoStage{}, stage, stage), products, softmax, output);
#elif FKL_ATTENTION_CHECK_WRONG == 34 || FKL_ATTENTION_CHECK_WRONG == 35
    const auto stage = WrongCallsStage::build({ nullptr, CHECK_S });
    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, CHECK_D, fk::AttentionStaging::COPY,
                                                   fk::AttentionStaging::COPY_THEN_STAGE>>(
        stream, fk::FlashAttentionMmaDetails{CHECK_BH, CHECK_S, CHECK_S, false}, raw, raw8, raw8,
        fk::make_tuple(fk::NoStage{}, stage, stage), products, softmax, output);
#endif
    return 0;
#endif
}
