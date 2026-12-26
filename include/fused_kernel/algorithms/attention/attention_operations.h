/* Copyright 2026 Oscar Amoros Huguet, Johnny Nunez

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#ifndef FK_ATTENTION_OPERATIONS_H
#define FK_ATTENTION_OPERATIONS_H

// The operations on the data of FlashAttentionDPP, FlashAttentionMmaDPP and FlashAttentionTmemDPP. The DPPs receive every
// operation that computes or converts a value as an IOp (Oscar's decision of 2026-12-05: a DPP does not contain code that
// modifies the data; ReduceDPP is the model); the DPPs keep the thread organisation. These are the IOps a caller passes for
// the usual attention, softmax(scale * Q K^T) V; any other FKL compute IOp with the same InputType and OutputType can take
// the place of one of them (a score mod, another probability, another product, an epilogue fused after the final IOp).
//
// The IOps of FlashAttentionMmaDPP (the forward of FlashAttention-2 on mma.sync m16n8k16 bf16 tensor cores). The scores
// stay raw in the score tile; the row maximum is scaled once, and every probability is 2^(s * scale * log2(e) - max),
// one FFMA and one ex2.approx per score. The IOps that use the scale hold it already multiplied by log2(e):
//   init             AttentionInit                      NullType -> Tuple<float, float, float, float>: the start of
//                                                       the products' accumulators, the output's, the sums and the maxima
//   products         MmaM16N8K16Bf16                    Tuple<uint4, uint2, float4> -> float4: one mma.sync (QK^T, P V).
//                                                       Its DEPTH, the k of its fragments, gives the DPP the layout
//   score            KeepScore, MaskOutsideScore        Tuple<float, int, int> -> float (interior tiles), and
//                                                       Tuple<float, int, int, bool> -> float (tiles that cross the shape:
//                                                       the bool says the position is outside it)
//   max, row max     FMax, ScaledRowMax                 fmaxf, and fmaxf(tile maximum * scale, running maximum)
//   correction       Exp2Difference                     2^(old maximum - new maximum)
//   rescale needed   MaxChanged                         old maximum != new maximum
//   probability      Exp2ScaledProbability,             2^(s * scale - maximum); the edge one gives 0 for a score
//                    Exp2ScaledEdgeProbability          that MaskOutsideScore set to -FLT_MAX
//   sum, rescale     Add<float, float, float, UnaryType>, Mul<float, float, float, UnaryType>
//   pack P           PackBf16x2                         two probabilities as one bf16x2 word (the A operand of P V)
//   normalizer       InvSum                             the factor of a row's outputs: sum > 0 ? 1 / sum : 0, once per row
//   final            Mul<float, float, float, UnaryType>    output * factor, the epilogue fused after it
//   output           Float2ToBf16x2.then(PerThreadWrite<ND::_3D, uint>)   a pair of adjacent outputs as one bf16x2
//                                                       word, written (a bf16 output seen as (batch * heads, seq, D / 2)
//                                                       words); PerThreadWrite<ND::_3D, float2> for a float output
//   stages           TokenDequantStage<int8_t>,         8 staged bytes of K or V with one fp32 scale per token -> 8
//                    TokenDequantStage<__nv_fp8_e4m3>   bf16 (uint4); PackBf16x2 for the register schedule
//
// The same attention in FP8: both products on e4m3 tensor cores (sm_89 or newer), Q, K and V in e4m3 with one scale per
// tensor (value = e4m3 * scale) and never converted to bf16, the softmax in fp32. Four of the IOps change:
//   products         MmaM16N8K32E4m3                    one mma.sync m16n8k32 on e4m3 operands, DEPTH 32
//   row max          ScaledShiftedRowMax                fmaxf(tile maximum * scale - shift, running maximum); scale =
//                                                       logit scale * log2(e) * scale of Q * scale of K (the scale of
//                                                       the probabilities too), shift = 8 (see the operation)
//   pack P           PackE4m3x4                         four probabilities as one word of 4 e4m3 (the A operand of P V)
//   normalizer       InvSum.then(Mul<float>::build(scale of V))
//
// FlashAttentionTmemDPP takes the IOps of the softmax of FlashAttentionMmaDPP, or the pair forms of the ones that work on
// the values of a row. XPair is the pair form of X: it does for two neighbouring values at once what X does for one.
//   init             AttentionInitPair                  NullType -> Tuple<float, float, float2, float>: the sums are pairs
//   probability      Exp2ScaledProbabilityPair,         Tuple<float2, float> -> float2: two scores and the maximum of
//                    Exp2ScaledEdgeProbabilityPair      their row
//   sum              AddPair                            Tuple<float2, float2> -> float2
//   rescale, final   MulPair                            Tuple<float2, float> -> float2: two values and their one factor
//   normalizer       InvSumPair                         float2 -> float, for the sum of the two
//
// The IOps of FlashAttentionDPP (SIMT, one warp per query row, natural base): AttentionInit; MulAccumulate (acc + a * b)
// as both products; ScaleScore; AttnMax (attnMaxF); ExpDifference (attnExpF(a - b)) as the correction and the
// probability; Add and Mul as the sum and the rescale; InvSum and Mul as the normalizer and the final; any write of
// float, PerThreadWrite<ND::_3D, float> or, for a bf16 output seen as ushort, FloatToBf16.then(PerThreadWrite<ND::_3D,
// ushort>).
//
// Every exec is __host__ __device__: FKL's operator| of an instantiable operation is a __host__ __device__ function that
// calls it, and it does not compile with a __device__ exec. The ones that hold a device instruction emit it in the device
// pass only: ex2.approx through a private __device__ member of the operation (ex2), mma.sync in the exec; their host
// pass is an equivalent value (exp2) or, for the warp-wide mma.sync, never called.

#include <fused_kernel/algorithms/attention/softmax.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/core/data/point.h>
#include <fused_kernel/core/data/tuple.h>
#include <fused_kernel/core/execution_model/operation_model/operation_model.h>
#include <fused_kernel/core/utils/utils.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__NVCC__) || CLANG_HOST_DEVICE
#include <cuda_bf16.h>
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#endif
#endif

namespace fk {

// ---- Shared by both DPPs --------------------------------------------------------------------------------------------

// The start of every accumulation of the DPPs (they define no neutral element): get<0> the products' accumulators (the
// score tile of QK^T, the dot product of SIMT), get<1> the output accumulator, get<2> the sums (of a tile and of a row),
// get<3> the maxima (of a tile and of a row)
struct AttentionInit {
private:
    using SelfType = AttentionInit;
public:
    FK_STATIC_STRUCT(AttentionInit, SelfType)
    using Parent = UnaryOperation<NullType, Tuple<float, float, float, float>, AttentionInit>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType) {
        return make_tuple(0.f, 0.f, 0.f, -FLT_MAX);
    }
};

// The factor of the outputs of a row, from the row's sum: sum -> 1 / sum, 0 for an empty row (sum 0). The final IOp
// multiplies every output of the row by it (Mul<float, float, float, UnaryType>), with an epilogue fused after it:
// Mul<float, float, float, UnaryType>::build().then(Mul<float>::build(a)).then(Add<float>::build(b))
struct InvSum {
private:
    using SelfType = InvSum;
public:
    FK_STATIC_STRUCT(InvSum, SelfType)
    using Parent = UnaryOperation<float, float, InvSum>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return input > 0.f ? 1.f / input : 0.f;
    }
};

// ---- FlashAttentionDPP (SIMT) ---------------------------------------------------------------------------------------

// A product step: Tuple<a, b, acc> -> acc + a * b (the multiply that -fmad contracts with the add)
struct MulAccumulate {
private:
    using SelfType = MulAccumulate;
public:
    FK_STATIC_STRUCT(MulAccumulate, SelfType)
    using Parent = UnaryOperation<Tuple<float, float, float>, float, MulAccumulate>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return get<2>(input) + get<0>(input) * get<1>(input);
    }
};

// The score of SIMT: Tuple<q . k, query row, key column> -> (q . k) * scale (the logit scale, usually 1/sqrt(HEAD_DIM))
struct ScaleScore {
private:
    using SelfType = ScaleScore;
public:
    FK_STATIC_STRUCT(ScaleScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, float, float, ScaleScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        return get<0>(input) * scale;
    }
};

// The running maximum of SIMT: Tuple<running, score> -> attnMaxF(running, score)
struct AttnMax {
private:
    using SelfType = AttnMax;
public:
    FK_STATIC_STRUCT(AttnMax, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, AttnMax>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return attnMaxF(get<0>(input), get<1>(input));
    }
};

// The correction and the probability of SIMT (natural base): Tuple<a, b> -> attnExpF(a - b)
struct ExpDifference {
private:
    using SelfType = ExpDifference;
public:
    FK_STATIC_STRUCT(ExpDifference, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, ExpDifference>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        return attnExpF(get<0>(input) - get<1>(input));
    }
};

#if defined(__NVCC__) || CLANG_HOST_DEVICE

// ---- FlashAttentionMmaDPP (tensor cores) ----------------------------------------------------------------------------

// The product of both matrix products: Tuple<A, B, C> -> A B + C, one mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// on the registers of one thread: A the 4 registers of a 16 x 16 bf16 fragment, B the 2 of a 16 x 8 one, C and the result
// the 4 floats of a 16 x 8 fp32 one, in the layout of the PTX ISA. mma.sync is a warp instruction: only the device pass
// emits it, and the host pass, which FKL's __host__ __device__ operator| needs, returns C and is never called.
// Every product operation declares DEPTH, the k of its fragments (16 or 32). FlashAttentionMmaDPP lays out the operands
// for it: the k of a fragment is 32 bytes, so the elements have 2 bytes with DEPTH 16 and 1 byte with DEPTH 32.
struct MmaM16N8K16Bf16 {
private:
    using SelfType = MmaM16N8K16Bf16;
public:
    FK_STATIC_STRUCT(MmaM16N8K16Bf16, SelfType)
    static constexpr int DEPTH = 16;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K16Bf16>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        float4 d;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                     : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
        return d;
#else
        return get<2>(input);
#endif
    }
};

#if __has_include(<cuda_fp8.h>)
// The same product on FP8 operands: Tuple<A, B, C> -> A B + C, one mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
// on the registers of one thread: A the 4 registers of a 16 x 32 e4m3 fragment, B the 2 of a 32 x 8 one, C and the result
// as in MmaM16N8K16Bf16. Use it as MmaM16N8K32E4m3; T is the element type, __nv_fp8_e4m3.
// It needs sm_89 or newer. Using it for an older GPU fails with the static_assert of exec, and that is why the operation
// is a template: a program that only includes this header compiles for every GPU.
// On sm_89 and sm_12x it is one FP8 product (QMMA.16832). For the data-center GPUs from sm_90 to sm_110 the compiler
// emulates it, without a warning: it converts the operands to fp16 and makes two half-precision products (HMMA.16816).
// The result is right there, but it is not computed in FP8.
// How much of the sum A B + C is kept depends on the GPU. The PTX manual (version 9.5, section 9.7.16.5.14) says "at least
// single precision". Measured here, with products of known values:
//   RTX 5050 (sm_120): nothing is lost that fp32 would keep.
//   RTX 4090 (sm_89): the sum has 14 significant bits. What a product has below them is cut off, also among the 32
//     products of one mma. Products of 1, added to 0 one mma after the other, reach 16384 and stay there.
// Published, not measured here: FP8 products on an H800 (Hopper) keep "around 14 bits" (DeepSeek-V3 report, arXiv
// 2412.19437, section 3.3.2). This operation is emulated on Hopper, see above.
// Sums of thousands of products of one sign can need more. For them the caller can pass another product operation, for
// example one that adds the result of every mma in fp32.
template <typename T>
struct MmaM16N8K32Fp8 {
private:
    using SelfType = MmaM16N8K32Fp8<T>;
public:
    FK_STATIC_STRUCT(MmaM16N8K32Fp8, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K32Fp8<T>>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        static_assert(std::is_same_v<T, __nv_fp8_e4m3>, "MmaM16N8K32Fp8<T>: T is __nv_fp8_e4m3");
#if defined(__CUDA_ARCH__)
        static_assert(sizeof(T) == 1 && __CUDA_ARCH__ >= 890,
                      "MmaM16N8K32E4m3 needs sm_89 or newer: older GPUs have no FP8 tensor cores");
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        float4 d;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                     : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
        return d;
#else
        return get<2>(input);
#endif
    }
};
using MmaM16N8K32E4m3 = MmaM16N8K32Fp8<__nv_fp8_e4m3>;
#endif

// The score of an interior tile: Tuple<score, query row, key column> -> the score as it is (the scale is applied by the
// row maximum and the probability)
struct KeepScore {
private:
    using SelfType = KeepScore;
public:
    FK_STATIC_STRUCT(KeepScore, SelfType)
    using Parent = UnaryOperation<Tuple<float, int, int>, float, KeepScore>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return get<0>(input);
    }
};

// The score of a tile that crosses the shape (the sequence end, the causal diagonal): Tuple<score, query row, key column,
// outside> -> -FLT_MAX for a position outside the shape, the score otherwise
struct MaskOutsideScore {
private:
    using SelfType = MaskOutsideScore;
public:
    FK_STATIC_STRUCT(MaskOutsideScore, SelfType)
    using Parent = UnaryOperation<Tuple<float, int, int, bool>, float, MaskOutsideScore>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return get<3>(input) ? -FLT_MAX : get<0>(input);
    }
};

// The maximum of two values: Tuple<a, b> -> fmaxf(a, b)
struct FMax {
private:
    using SelfType = FMax;
public:
    FK_STATIC_STRUCT(FMax, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, FMax>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        return fmaxf(get<0>(input), get<1>(input));
    }
};

// The new maximum of a row: Tuple<maximum of the raw scores of the tile, running maximum> -> fmaxf(tile * scale, running),
// with scale = logit scale * log2(e) (the running maximum is in the scaled base-2 domain)
struct ScaledRowMax {
private:
    using SelfType = ScaledRowMax;
public:
    FK_STATIC_STRUCT(ScaledRowMax, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, float, float, ScaledRowMax>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        return fmaxf(get<0>(input) * scale, get<1>(input));
    }
};

// The new maximum of a row, lowered by shift: Tuple<maximum of the raw scores of the tile, running maximum> ->
// fmaxf(tile * scale - shift, running). The probabilities 2^(score * scale - maximum) are then 2^shift times the ones
// relative to the maximum of the row, with no operation per score. The sum of the row has the same factor, so it cancels
// in output / sum.
// An FP8 product needs it, because P becomes e4m3 (PackE4m3x4): its largest value is 448 and its smallest is 2^-9. A
// probability relative to the maximum of its row is at most 1, so shift = 8 gives the largest power of two that cannot
// saturate, and keeps the probabilities down to 2^-18. Normalised ones would be lost: over 8192 keys they are 2^-13 on
// average.
struct ScaledShiftedRowMaxParams {
    float scale;
    float shift;
};
struct ScaledShiftedRowMax {
private:
    using SelfType = ScaledShiftedRowMax;
public:
    FK_STATIC_STRUCT(ScaledShiftedRowMax, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, ScaledShiftedRowMaxParams, float, ScaledShiftedRowMax>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return fmaxf(fmaf(get<0>(input), params.scale, -params.shift), get<1>(input));
    }
};

// The correction of a row: Tuple<old maximum, new maximum> -> 2^(old - new), ex2.approx.ftz.f32
struct Exp2Difference {
private:
    using SelfType = Exp2Difference;
#if defined(__CUDA_ARCH__)
    // 2^x, ex2.approx.ftz.f32 (the device pass only)
    FK_DEVICE_STATIC float ex2(const float x) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
public:
    FK_STATIC_STRUCT(Exp2Difference, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, Exp2Difference>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        return ex2(get<0>(input) - get<1>(input));
#else
        return std::exp2(get<0>(input) - get<1>(input));
#endif
    }
};

// Whether the output and the sum of a row are rescaled: Tuple<old maximum, new maximum> -> old != new (the correction
// is 1 when the maximum did not change)
struct MaxChanged {
private:
    using SelfType = MaxChanged;
public:
    FK_STATIC_STRUCT(MaxChanged, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, bool, MaxChanged>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return get<0>(input) != get<1>(input);
    }
};

// The probability of a raw score of an interior tile: Tuple<score, row maximum> -> 2^(score * scale - maximum), one FFMA
// and ex2.approx.ftz.f32, with scale = logit scale * log2(e)
struct Exp2ScaledProbability {
private:
    using SelfType = Exp2ScaledProbability;
#if defined(__CUDA_ARCH__)
    // 2^x, ex2.approx.ftz.f32 (the device pass only)
    FK_DEVICE_STATIC float ex2(const float x) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
public:
    FK_STATIC_STRUCT(Exp2ScaledProbability, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, float, float, Exp2ScaledProbability>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        const float x = fmaf(get<0>(input), scale, -get<1>(input));
#if defined(__CUDA_ARCH__)
        return ex2(x);
#else
        return std::exp2(x);
#endif
    }
};

// The probability of a score of a tile that crosses the shape: 0 for a score that MaskOutsideScore set to -FLT_MAX (a
// row with no score in range yet keeps the maximum -FLT_MAX, and the FFMA would give 2^0 = 1), Exp2ScaledProbability
// otherwise
struct Exp2ScaledEdgeProbability {
private:
    using SelfType = Exp2ScaledEdgeProbability;
#if defined(__CUDA_ARCH__)
    // 2^x, ex2.approx.ftz.f32 (the device pass only)
    FK_DEVICE_STATIC float ex2(const float x) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
public:
    FK_STATIC_STRUCT(Exp2ScaledEdgeProbability, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, float, float, Exp2ScaledEdgeProbability>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        if (get<0>(input) == -FLT_MAX) {
            return 0.f;
        }
        const float x = fmaf(get<0>(input), scale, -get<1>(input));
#if defined(__CUDA_ARCH__)
        return ex2(x);
#else
        return std::exp2(x);
#endif
    }
};

// ---- The pair forms: two neighbouring values at once -----------------------------------------------------------------
//
// XPair gives, for each of its two values, the bits that X gives. sm_100 and sm_103 have fp32 instructions for two values
// (FFMA2, FADD2, FMUL2), and CUDA has functions for them from compute capability 10.0 on, __ffma2_rn, __fadd2_rn and
// __fmul2_rn. The compiler (nvcc 13.4) does not find them by itself in code with one value, or with float2. On the other
// GPUs a pair form is two operations.

#if defined(__NVCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define FK_HAS_FFMA2
#endif

// AttentionInit with the sums as pairs: the sum of a row is x + y (InvSumPair)
struct AttentionInitPair {
private:
    using SelfType = AttentionInitPair;
public:
    FK_STATIC_STRUCT(AttentionInitPair, SelfType)
    using Parent = UnaryOperation<NullType, Tuple<float, float, float2, float>, AttentionInitPair>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType) {
        return make_tuple(0.f, 0.f, float2{ 0.f, 0.f }, -FLT_MAX);
    }
};

// Exp2ScaledProbability of two scores of a row: Tuple<scores, row maximum> -> their probabilities
struct Exp2ScaledProbabilityPair {
private:
    using SelfType = Exp2ScaledProbabilityPair;
#if defined(FK_HAS_FFMA2)
    // 2^x, ex2.approx.ftz.f32 (the device pass only)
    FK_DEVICE_STATIC float ex2(const float x) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
public:
    FK_STATIC_STRUCT(Exp2ScaledProbabilityPair, SelfType)
    using Parent = BinaryOperation<Tuple<float2, float>, float, float2, Exp2ScaledProbabilityPair>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        const float2 s = get<0>(input);
        const float rowMax = get<1>(input);
#if defined(FK_HAS_FFMA2)
        const float2 x = __ffma2_rn(s, float2{ scale, scale }, float2{ -rowMax, -rowMax });
        return float2{ ex2(x.x), ex2(x.y) };
#else
        return float2{ Exp2ScaledProbability::exec(make_tuple(s.x, rowMax), scale),
                       Exp2ScaledProbability::exec(make_tuple(s.y, rowMax), scale) };
#endif
    }
};

// Exp2ScaledEdgeProbability of two scores of a row: 0 for the ones that MaskOutsideScore set to -FLT_MAX
struct Exp2ScaledEdgeProbabilityPair {
private:
    using SelfType = Exp2ScaledEdgeProbabilityPair;
public:
    FK_STATIC_STRUCT(Exp2ScaledEdgeProbabilityPair, SelfType)
    using Parent = BinaryOperation<Tuple<float2, float>, float, float2, Exp2ScaledEdgeProbabilityPair>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& scale) {
        const float2 s = get<0>(input);
        const float2 p = Exp2ScaledProbabilityPair::exec(input, scale);
        return float2{ s.x == -FLT_MAX ? 0.f : p.x, s.y == -FLT_MAX ? 0.f : p.y };
    }
};

// Add<float, float, float, UnaryType> of two pairs: Tuple<a, b> -> (a.x + b.x, a.y + b.y)
struct AddPair {
private:
    using SelfType = AddPair;
public:
    FK_STATIC_STRUCT(AddPair, SelfType)
    using Parent = UnaryOperation<Tuple<float2, float2>, float2, AddPair>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        const float2 a = get<0>(input), b = get<1>(input);
#if defined(FK_HAS_FFMA2)
        return __fadd2_rn(a, b);
#else
        return float2{ a.x + b.x, a.y + b.y };
#endif
    }
};

// Mul<float, float, float, UnaryType> of a pair and one factor: Tuple<a, factor> -> (a.x * factor, a.y * factor)
struct MulPair {
private:
    using SelfType = MulPair;
public:
    FK_STATIC_STRUCT(MulPair, SelfType)
    using Parent = UnaryOperation<Tuple<float2, float>, float2, MulPair>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        const float2 a = get<0>(input);
        const float factor = get<1>(input);
#if defined(FK_HAS_FFMA2)
        return __fmul2_rn(a, float2{ factor, factor });
#else
        return float2{ a.x * factor, a.y * factor };
#endif
    }
};

// InvSum of a sum in two parts: float2 -> 1 / (x + y), 0 for an empty row
struct InvSumPair {
private:
    using SelfType = InvSumPair;
public:
    FK_STATIC_STRUCT(InvSumPair, SelfType)
    using Parent = UnaryOperation<float2, float, InvSumPair>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return InvSum::exec(input.x + input.y);
    }
};

// Two floats as one bf16x2 word, rounded to nearest: Tuple<lo, hi> -> uint32_t (the probabilities as the A operand of
// P V; and the stage of the register schedule, which packs the read values pairwise)
struct PackBf16x2 {
private:
    using SelfType = PackBf16x2;
public:
    FK_STATIC_STRUCT(PackBf16x2, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, uint32_t, PackBf16x2>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(get<0>(input), get<1>(input)));
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
    }
};

#if __has_include(<cuda_fp8.h>)
// Four floats as one word of 4 e4m3, the first in the low byte, rounded to nearest and saturated to the finite values:
// Tuple<float, float, float, float> -> uint32_t (the probabilities as the A operand of an FP8 P V)
struct PackE4m3x4 {
private:
    using SelfType = PackE4m3x4;
public:
    FK_STATIC_STRUCT(PackE4m3x4, SelfType)
    using Parent = UnaryOperation<Tuple<float, float, float, float>, uint32_t, PackE4m3x4>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        // Two casts of two values. The constructor of __nv_fp8x4_e4m3 from a float4 gives the same bits with one instruction
        // less, but the attention kernel of HEAD_DIM 128 is 1 % slower with it (RTX 5050, BKV 128).
        const uint32_t low = __nv_cvt_float2_to_fp8x2(make_float2(get<0>(input), get<1>(input)),
                                                      __NV_SATFINITE, __NV_E4M3);
        const uint32_t high = __nv_cvt_float2_to_fp8x2(make_float2(get<2>(input), get<3>(input)),
                                                       __NV_SATFINITE, __NV_E4M3);
        return low | (high << 16);
    }
};
// The same word from the constructor of __nv_fp8x4_e4m3, with one instruction less. It is here to be measured on the GPUs
// with tensor memory (FlashAttentionTmemDPP)
struct PackE4m3x4AtOnce {
private:
    using SelfType = PackE4m3x4AtOnce;
public:
    FK_STATIC_STRUCT(PackE4m3x4AtOnce, SelfType)
    using Parent = UnaryOperation<Tuple<float, float, float, float>, uint32_t, PackE4m3x4AtOnce>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        return __nv_fp8x4_e4m3(make_float4(get<0>(input), get<1>(input), get<2>(input), get<3>(input))).__x;
    }
};
#endif

// A pair of adjacent outputs as one bf16x2 word, rounded to nearest: float2 -> uint32_t (fused before a write of the
// words of a bf16 output)
struct Float2ToBf16x2 {
private:
    using SelfType = Float2ToBf16x2;
public:
    FK_STATIC_STRUCT(Float2ToBf16x2, SelfType)
    using Parent = UnaryOperation<float2, uint32_t, Float2ToBf16x2>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        const __nv_bfloat162 h = __float22bfloat162_rn(input);
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
    }
};

// An output to bf16, rounded to nearest: float -> ushort, the bits of the bf16 (fused before a write of the elements of a
// bf16 output seen as ushort)
struct FloatToBf16 {
private:
    using SelfType = FloatToBf16;
public:
    FK_STATIC_STRUCT(FloatToBf16, SelfType)
    using Parent = UnaryOperation<float, ushort, FloatToBf16>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        return __bfloat16_as_ushort(__float2bfloat16(input));
    }
};

// The parameters of TokenDequantStage: one fp32 scale per token, laid out (batch * heads, seq)
struct TokenDequantStageParams {
    const float* scales;
    int seq;
};

// The stage of a K or V tile staged as bytes (KV_STAGING COPY_THEN_STAGE): Tuple<the 8 bytes of 8 consecutive elements of
// a token, the Point of the first one (x the column, y the token, z the plane), whether the token is inside the sequence>
// -> the 8 values as bf16, in 4 bf16x2 words (uint4): float(byte as T) * the token's scale, rounded to nearest. A token
// outside the sequence has the scale 0 (its bytes are the zero fill of the copy). T is int8_t or __nv_fp8_e4m3.
template <typename T>
struct TokenDequantStage {
private:
    using SelfType = TokenDequantStage<T>;
public:
    FK_STATIC_STRUCT(TokenDequantStage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, TokenDequantStage<T>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const Point token = get<1>(input);
        const float sc = get<2>(input) ? params.scales[(long)token.z * params.seq + token.y] : 0.f;
        const uint64_t packed = get<0>(input);
        uint32_t words[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int8_t b0 = static_cast<int8_t>((packed >> (16 * h)) & 0xFF);
            const int8_t b1 = static_cast<int8_t>((packed >> (16 * h + 8)) & 0xFF);
            float lo, hi;
            if constexpr (std::is_same_v<T, int8_t>) {
                lo = static_cast<float>(b0) * sc;
                hi = static_cast<float>(b1) * sc;
            } else {
#if __has_include(<cuda_fp8.h>)
                static_assert(std::is_same_v<T, __nv_fp8_e4m3>, "TokenDequantStage<T>: T is int8_t or __nv_fp8_e4m3");
                __nv_fp8_e4m3 f0, f1;
                f0.__x = static_cast<__nv_fp8_storage_t>(b0);
                f1.__x = static_cast<__nv_fp8_storage_t>(b1);
                lo = static_cast<float>(f0) * sc;
                hi = static_cast<float>(f1) * sc;
#else
                static_assert(std::is_same_v<T, int8_t>, "TokenDequantStage<T>: T is int8_t (no <cuda_fp8.h>)");
#endif
            }
            const __nv_bfloat162 pair = __float22bfloat162_rn(make_float2(lo, hi));
            memcpy(&words[h], &pair, sizeof(uint32_t));
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }
};

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE

} // namespace fk

#endif // FK_ATTENTION_OPERATIONS_H
