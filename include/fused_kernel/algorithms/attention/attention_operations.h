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

// The operations on the data of FlashAttentionDPP and FlashAttentionMmaDPP. The two DPPs receive every operation that
// computes or converts a value as an IOp (Oscar's decision of 2026-12-05: a DPP does not contain code that modifies the
// data; ReduceDPP is the model); the DPPs keep the thread organisation. These are the IOps a caller passes for the usual
// attention, softmax(scale * Q K^T) V; any other FKL compute IOp with the same InputType and OutputType can take the
// place of one of them (a score mod, another probability, another product, an epilogue fused after the final IOp).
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
// The same attention in fp16, on Q, K and V in fp16 (makeAttentionRead<__half>) and with an fp16 output. Three of the IOps
// change, each for the one with the same types in bf16:
//   products         MmaM16N8K16F16                     one mma.sync m16n8k16 on fp16 operands, DEPTH 16
//   pack P           PackF16x2                          two probabilities as one fp16x2 word (the A operand of P V)
//   output           Float2ToF16x2.then(PerThreadWrite<ND::_3D, uint>)
//
// The same attention in int8: both products on integer tensor cores (sm_80 or newer), Q, K and V in int8 with one scale per
// tensor (value = int8 * scale) and never converted to bf16, the softmax in fp32. These IOps change:
//   products         MmaM16N8K32S8S32 (QK^T),           one mma.sync m16n8k32 on integer operands, DEPTH 32. The first
//                    MmaM16N8K32U8S8F32 (P V)           keeps the scores as s32, in the bits of the floats
//   score            S32Score, S32MaskOutsideScore      the s32 score as a float. They have to replace KeepScore and
//                                                       MaskOutsideScore, which would take the bits for a float
//   row max          ScaledRowMax                       as in bf16, with scale = logit scale * log2(e) * scale of Q * scale
//                                                       of K (the scale of the probabilities too)
//   pack P           PackU8x4                           four probabilities as one word of 4 u8, 255 for the maximum of the
//                                                       row (the A operand of P V)
//   normalizer       InvSum.then(Mul<float>::build(scale of V / 255))
// The scores and the products of P V are exact integers; only the inputs and P are rounded. The format has no small
// probabilities: a row with one high score and thousands of low ones loses the low ones. PackU8x4 has the limit, with numbers.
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
#include <cuda_fp16.h>
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#endif
#elif defined(FK_HIP_BACKEND)
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_fp16.h>
#include <fused_kernel/core/data/array.h>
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

#if defined(__NVCC__) || CLANG_HOST_DEVICE || defined(FK_HIP_BACKEND)

// ---- FlashAttentionMmaDPP (tensor cores) ----------------------------------------------------------------------------

#if !defined(FK_HIP_BACKEND)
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

// The same product on fp16 operands, mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32: Tuple<A, B, C> -> A B + C, with the
// fragments and the fp32 accumulation of MmaM16N8K16Bf16
struct MmaM16N8K16F16 {
private:
    using SelfType = MmaM16N8K16F16;
public:
    FK_STATIC_STRUCT(MmaM16N8K16F16, SelfType)
    static constexpr int DEPTH = 16;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K16F16>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        float4 d;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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

// The QK^T product on int8 operands: Tuple<A, B, C> -> A B + C, one mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 on the
// registers of one thread, laid out as in MmaM16N8K32E4m3. C and the result are s32 numbers IN THE BITS of the floats, so
// that the products of a score add up as integers, with no conversion between them. AttentionInit starts the sum with 0.f,
// whose bits are the integer 0. The score IOps S32Score and S32MaskOutsideScore make the sum a float, once per score.
// It needs sm_80 or newer, as FlashAttentionMmaDPP does. The sum is exact: HEAD_DIM products of at most 2^14 are far from
// the limits of s32.
struct MmaM16N8K32S8S32 {
private:
    using SelfType = MmaM16N8K32S8S32;
public:
    FK_STATIC_STRUCT(MmaM16N8K32S8S32, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K32S8S32>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        int4 d;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                     : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "r"(__float_as_int(c.x)), "r"(__float_as_int(c.y)), "r"(__float_as_int(c.z)),
                       "r"(__float_as_int(c.w)));
        return make_float4(__int_as_float(d.x), __int_as_float(d.y), __int_as_float(d.z), __int_as_float(d.w));
#else
        return get<2>(input);
#endif
    }
};

// The P V product on u8 probabilities (PackU8x4) and int8 values: Tuple<A, B, C> -> A B + C, C and the result in fp32
// (the DPP rescales the sums of the outputs as floats). A B is one mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32, exact:
// 32 products of at most 255 * 128 stay below 2^20. So its conversion to a float, one per value, is exact too.
struct MmaM16N8K32U8S8F32 {
private:
    using SelfType = MmaM16N8K32U8S8F32;
public:
    FK_STATIC_STRUCT(MmaM16N8K32U8S8F32, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K32U8S8F32>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        int4 d;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                     : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
        return make_float4(c.x + static_cast<float>(d.x), c.y + static_cast<float>(d.y), c.z + static_cast<float>(d.z),
                           c.w + static_cast<float>(d.w));
#else
        return get<2>(input);
#endif
    }
};

// The names of the products that a call can use on both back-ends (the ones of the HIP back-end are below)
using MmaBf16 = MmaM16N8K16Bf16;
using MmaF16 = MmaM16N8K16F16;
using bf16 = __nv_bfloat16;
using fp16 = __half;
#if __has_include(<cuda_fp8.h>)
using MmaE4m3 = MmaM16N8K32E4m3;
using e4m3 = __nv_fp8_e4m3;
#endif
#else
namespace attention_detail {
// Two floats as the two halves of a word, the first in the low one, rounded to nearest. bf16: gfx12 has no conversion
// instruction, so half a unit of the last place is added to the bits and the upper halves are taken (ties away from zero).
// The addition would carry a NaN with the bits 0x7fff8000 or above (0x7fffffff is the NaN of CUDA) into the sign, and it
// would become -0. toBf16x2 keeps every quiet NaN, with one more instruction for each value.
FK_HOST_DEVICE_STATIC uint32_t toBf16x2(const float lo, const float hi) {
    int l, h;
    memcpy(&l, &lo, sizeof(l));
    memcpy(&h, &hi, sizeof(h));
    const uint32_t low = static_cast<uint32_t>(l < 0x7fff7fff ? l : 0x7fff7fff);
    const uint32_t high = static_cast<uint32_t>(h < 0x7fff7fff ? h : 0x7fff7fff);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__builtin_elementwise_add_sat(high, 0x8000u),
                                 __builtin_elementwise_add_sat(low, 0x8000u), 0x07060302u);
#else
    const uint32_t a = low + 0x8000u < low ? 0xffffffffu : low + 0x8000u;
    const uint32_t b = high + 0x8000u < high ? 0xffffffffu : high + 0x8000u;
    return a >> 16 | (b & 0xffff0000u);
#endif
}
// The same without that instruction, for the loop over the keys: a NaN has to be the one of the arithmetic (0x7fc00000)
FK_HOST_DEVICE_STATIC uint32_t toBf16x2Fast(const float lo, const float hi) {
    uint32_t l, h;
    memcpy(&l, &lo, sizeof(l));
    memcpy(&h, &hi, sizeof(h));
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(h + 0x8000u, l + 0x8000u, 0x07060302u);   // the upper halves of both, one instruction
#else
    return ((l + 0x8000u) >> 16) | ((h + 0x8000u) & 0xffff0000u);
#endif
}
FK_HOST_DEVICE_STATIC uint32_t toF16x2(const float lo, const float hi) {
    const _Float16 halves[2] = { static_cast<_Float16>(lo), static_cast<_Float16>(hi) };
    uint32_t r;
    memcpy(&r, halves, sizeof(r));
    return r;
}
}  // namespace attention_detail
// The product of both matrix products on the HIP back-end: Tuple<A, B, C> -> A B + C, one v_wmma_f32_16x16x16 of gfx12 on
// the registers of one lane of a wave of 32 lanes. A and B are 16 x 16 fragments, C and the result 16 x 16 fp32 ones, and
// lane l holds, as the RDNA4 ISA document (7.12.2) has it:
//   A       the 8 elements k = 8 (l / 16) .. + 7 of row l % 16
//   B       the 8 elements k = 8 (l / 16) .. + 7 of column l % 16
//   C       the 8 accumulators of column l % 16, rows 8 (l / 16) .. + 7
// Format is the type of the elements of A and B: bf16, fp16 or e4m3. With e4m3 the sum of the 16 products of an element is
// exact before it is added to C, like the others.
// Only the device pass emits it: the host pass, which FKL's __host__ __device__ operator| needs, returns C and is never
// called. For a GPU without the instruction the device pass is a trap; the executor of the DPP refuses to launch there.
template <typename Format>
struct MmaM16N16K16 {
private:
    using SelfType = MmaM16N16K16<Format>;
public:
    FK_STATIC_STRUCT(MmaM16N16K16, SelfType)
    using Operand = std::conditional_t<sizeof(Format) == 2, uint4, uint2>;
    using Accumulators = Array<float, 8>;
    using Parent = UnaryOperation<Tuple<Operand, Operand, Accumulators>, Accumulators, MmaM16N16K16<Format>>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
        using V8f = float __attribute__((ext_vector_type(8)));
        const V8f c = __builtin_bit_cast(V8f, get<2>(input));
        if constexpr (std::is_same_v<Format, __hip_bfloat16>) {
            using V8s = short __attribute__((ext_vector_type(8)));
            return __builtin_bit_cast(Accumulators, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                __builtin_bit_cast(V8s, get<0>(input)), __builtin_bit_cast(V8s, get<1>(input)), c));
        } else if constexpr (std::is_same_v<Format, __hip_fp8_e4m3>) {
            using V2i = int __attribute__((ext_vector_type(2)));
            return __builtin_bit_cast(Accumulators, __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                __builtin_bit_cast(V2i, get<0>(input)), __builtin_bit_cast(V2i, get<1>(input)), c));
        } else {
            static_assert(std::is_same_v<Format, __half>, "MmaM16N16K16: the formats are bf16, fp16 and e4m3");
            using V8h = _Float16 __attribute__((ext_vector_type(8)));
            return __builtin_bit_cast(Accumulators, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(V8h, get<0>(input)), __builtin_bit_cast(V8h, get<1>(input)), c));
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_trap();
        return get<2>(input);
#else
        return get<2>(input);
#endif
    }
};
using MmaBf16 = MmaM16N16K16<__hip_bfloat16>;
using MmaF16 = MmaM16N16K16<__half>;
using MmaE4m3 = MmaM16N16K16<__hip_fp8_e4m3>;
using bf16 = __hip_bfloat16;
using fp16 = __half;
using e4m3 = __hip_fp8_e4m3;
#endif // !defined(FK_HIP_BACKEND)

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

// KeepScore and MaskOutsideScore for a product that gives its sums as s32 in the bits of the floats (MmaM16N8K32S8S32):
// the same Tuples -> the integer score as a float, one conversion per score. It is exact up to 2^24, that is for a HEAD_DIM
// up to 1024, and rounded to nearest above. A score mod for such a product starts with the same conversion.
struct S32Score {
private:
    using SelfType = S32Score;
public:
    FK_STATIC_STRUCT(S32Score, SelfType)
    using Parent = UnaryOperation<Tuple<float, int, int>, float, S32Score>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        const float bits = get<0>(input);
        int32_t score;
        memcpy(&score, &bits, sizeof(score));
        return static_cast<float>(score);
    }
};
struct S32MaskOutsideScore {
private:
    using SelfType = S32MaskOutsideScore;
public:
    FK_STATIC_STRUCT(S32MaskOutsideScore, SelfType)
    using Parent = UnaryOperation<Tuple<float, int, int, bool>, float, S32MaskOutsideScore>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        return get<3>(input) ? -FLT_MAX : S32Score::exec(make_tuple(get<0>(input), get<1>(input), get<2>(input)));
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
#if defined(FK_HIP_BACKEND)
    FK_HOST_DEVICE_STATIC   // not constexpr: clang has no exp2 that is a constant expression
#else
    FK_HOST_DEVICE_FUSE
#endif
    OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        return ex2(get<0>(input) - get<1>(input));
#elif defined(FK_HIP_BACKEND) && defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_exp2f(get<0>(input) - get<1>(input));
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
#if defined(FK_HIP_BACKEND)
    FK_HOST_DEVICE_STATIC   // not constexpr: clang has no exp2 that is a constant expression
#else
    FK_HOST_DEVICE_FUSE
#endif
    OutputType exec(const InputType input, const ParamsType& scale) {
        const float x = fmaf(get<0>(input), scale, -get<1>(input));
#if defined(__CUDA_ARCH__)
        return ex2(x);
#elif defined(FK_HIP_BACKEND) && defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_exp2f(x);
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
#elif defined(FK_HIP_BACKEND) && defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_exp2f(x);
#else
        return std::exp2(x);
#endif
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
#if defined(FK_HIP_BACKEND)
        // a NaN is also in the sum of its row, which makes the whole row of the output NaN
        return attention_detail::toBf16x2Fast(get<0>(input), get<1>(input));
#else
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(get<0>(input), get<1>(input)));
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
#endif
    }
};

// Two floats as one fp16x2 word, rounded to nearest: Tuple<lo, hi> -> uint32_t (the probabilities as the A operand of an
// fp16 P V)
struct PackF16x2 {
private:
    using SelfType = PackF16x2;
public:
    FK_STATIC_STRUCT(PackF16x2, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, uint32_t, PackF16x2>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(FK_HIP_BACKEND)
        return attention_detail::toF16x2(get<0>(input), get<1>(input));
#else
        const __half2 h = __float22half2_rn(make_float2(get<0>(input), get<1>(input)));
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
#endif
    }
};

#if defined(FK_HIP_BACKEND) || __has_include(<cuda_fp8.h>)
// Four floats as one word of 4 e4m3, the first in the low byte, rounded to nearest and saturated to the finite values:
// Tuple<float, float, float, float> -> uint32_t (the probabilities as the P operand of an FP8 P V)
// In the device pass of the HIP back-end a value whose rounding is above 448, the largest e4m3 value, becomes NaN and is
// not saturated: v_cvt_pk_fp8_f32 saturates only in a mode that also changes fp16 results. The probabilities are at most
// 2^shift (ScaledShiftedRowMax), 256 with the shift of 8.
struct PackE4m3x4 {
private:
    using SelfType = PackE4m3x4;
public:
    FK_STATIC_STRUCT(PackE4m3x4, SelfType)
    using Parent = UnaryOperation<Tuple<float, float, float, float>, uint32_t, PackE4m3x4>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(FK_HIP_BACKEND)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
        const int low = __builtin_amdgcn_cvt_pk_fp8_f32(get<0>(input), get<1>(input), 0, false);
        return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(get<2>(input), get<3>(input), low, true));
#else
        const uint32_t low = __hip_cvt_float2_to_fp8x2(::make_float2(get<0>(input), get<1>(input)),
                                                       __HIP_SATFINITE, __HIP_E4M3);
        const uint32_t high = __hip_cvt_float2_to_fp8x2(::make_float2(get<2>(input), get<3>(input)),
                                                        __HIP_SATFINITE, __HIP_E4M3);
        return low | (high << 16);
#endif
#else
        // Two casts of two values. The constructor of __nv_fp8x4_e4m3 from a float4 gives the same bits with one instruction
        // less, but the attention kernel of HEAD_DIM 128 is 1 % slower with it (RTX 5050, BKV 128).
        const uint32_t low = __nv_cvt_float2_to_fp8x2(make_float2(get<0>(input), get<1>(input)),
                                                      __NV_SATFINITE, __NV_E4M3);
        const uint32_t high = __nv_cvt_float2_to_fp8x2(make_float2(get<2>(input), get<3>(input)),
                                                       __NV_SATFINITE, __NV_E4M3);
        return low | (high << 16);
#endif
    }
};
#endif

// Four probabilities as one word of 4 u8, the first in the low byte: Tuple<float, float, float, float> -> uint32_t, each one
// round(255 p), ties to even (the probabilities as the A operand of MmaM16N8K32U8S8F32). The factor 255 belongs in the
// normalizer. The values must be in [0, 1], a larger one is not saturated but wraps. Exp2ScaledProbability after ScaledRowMax,
// without a shift, keeps to that: it can round above 1, but not to 256 / 255 while the scaled maximum is below 2^16.
//
// The limit of the format: a probability below 1/510 of the largest one of its row becomes 0, that is a scaled score more
// than ln(510) = 6.2 below the maximum (12.5 for PackE4m3x4 with the shift of 8; PackBf16x2 has no such limit in practice).
// One lost key is nothing, thousands of them can be most of a row. Mean error of the output against the exact attention of
// the inputs before their quantisation, HEAD_DIM 64, computed on the CPU with these operations:
//                                                              bf16      FP8       int8
//   random inputs, normal(0, 1), 512 keys                      8.3e-5    3.0e-3    1.1e-3
//   the same, 4096 keys                                        3.2e-5    1.1e-3    5.1e-4
//   the same, the scores 4 times as large                      1.6e-4    3.2e-2    1.4e-2
//   one key with score 8, 4095 with score 0, output 0.579      4.0e-4    4.0e-4    0.58: the output is 0
//   one key with score 6, 4095 with score 0, output 0.910      2.5e-3    1.4e-2    0.53: the output is 1.44
// So int8 is good for rows whose weight is in the scores near the maximum, and wrong for a row whose weight is in thousands
// of keys near or below the limit: they are lost, or, just above it, all rounded up to 1/255. The sum of the row holds the
// probabilities before this rounding, as with the other packs, so an output can be larger than every value of V.
struct PackU8x4 {
private:
    using SelfType = PackU8x4;
public:
    FK_STATIC_STRUCT(PackU8x4, SelfType)
    using Parent = UnaryOperation<Tuple<float, float, float, float>, uint32_t, PackU8x4>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        // The low byte of 255 p + 1.5 * 2^23 in fp32 is round(255 p): one FFMA rounds and converts
        const uint32_t p[4] = { rounded(get<0>(input)), rounded(get<1>(input)), rounded(get<2>(input)), rounded(get<3>(input)) };
#if defined(__CUDA_ARCH__)
        return __byte_perm(__byte_perm(p[0], p[1], 0x0040), __byte_perm(p[2], p[3], 0x0040), 0x5410);
#else
        return (p[0] & 255u) | ((p[1] & 255u) << 8) | ((p[2] & 255u) << 16) | ((p[3] & 255u) << 24);
#endif
    }
private:
    FK_HOST_DEVICE_STATIC uint32_t rounded(const float p) {
        const float sum = fmaf(p, 255.f, 12582912.f);
        uint32_t bits;
        memcpy(&bits, &sum, sizeof(bits));
        return bits;
    }
};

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
#if defined(FK_HIP_BACKEND)
        return attention_detail::toBf16x2(input.x, input.y);
#else
        const __nv_bfloat162 h = __float22bfloat162_rn(input);
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
#endif
    }
};

// A pair of adjacent outputs as one fp16x2 word, rounded to nearest: float2 -> uint32_t (fused before a write of the words
// of an fp16 output)
struct Float2ToF16x2 {
private:
    using SelfType = Float2ToF16x2;
public:
    FK_STATIC_STRUCT(Float2ToF16x2, SelfType)
    using Parent = UnaryOperation<float2, uint32_t, Float2ToF16x2>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(FK_HIP_BACKEND)
        return attention_detail::toF16x2(input.x, input.y);
#else
        const __half2 h = __float22half2_rn(input);
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
#endif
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
#if defined(FK_HIP_BACKEND)
        return static_cast<ushort>(attention_detail::toBf16x2(input, 0.f));
#else
        return __bfloat16_as_ushort(__float2bfloat16(input));
#endif
    }
};

#if defined(FK_HIP_BACKEND)
namespace attention_detail {
// The bytes 0 and 1 (UPPER false) or 2 and 3 of a word, two e4m3 values, as floats
template <bool UPPER>
FK_HOST_DEVICE_STATIC float2 e4m3PairAsFloat(const uint32_t word) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return make_<float2>(__builtin_amdgcn_cvt_f32_fp8(static_cast<int>(word), UPPER ? 2 : 0),
                         __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(word), UPPER ? 3 : 1));
#else
    __hip_fp8_e4m3 first, second;
    first.__x = static_cast<__hip_fp8_storage_t>(word >> (UPPER ? 16 : 0));
    second.__x = static_cast<__hip_fp8_storage_t>(word >> (UPPER ? 24 : 8));
    return make_<float2>(static_cast<float>(first), static_cast<float>(second));
#endif
}
}  // namespace attention_detail
#elif __has_include(<cuda_fp8.h>)
namespace attention_detail {
// The bytes 0 and 1 (UPPER false) or 2 and 3 of a word, two e4m3 values, as f16x2: one conversion instruction for the pair,
// exact (every e4m3 value is an f16). A cast of each value emits the same instruction and uses one of its two results. The
// upper pair is named as the upper half of the register of the word, so it needs no shift. The instruction exists from
// sm_89 on: for older GPUs, and on the host, <cuda_fp8.h> converts the pair without it.
template <bool UPPER>
FK_HOST_DEVICE_STATIC __half2 e4m3PairAsF16(const uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    if constexpr (UPPER) {
        asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(word));
    } else {
        asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(r) : "r"(word));
    }
    __half2 pair;
    memcpy(&pair, &r, sizeof(pair));
    return pair;
#else
    __nv_fp8x2_e4m3 bytes;
    bytes.__x = static_cast<__nv_fp8x2_storage_t>(UPPER ? word >> 16 : word);
    return static_cast<__half2>(bytes);
#endif
}
}  // namespace attention_detail
#endif

// The parameters of TokenDequantStage: one fp32 scale per token, laid out (batch * heads, seq)
struct TokenDequantStageParams {
    const float* scales;
    int seq;
};

// The stage of a K or V tile staged as bytes (KV_STAGING COPY_THEN_STAGE): Tuple<the 8 bytes of 8 consecutive elements of
// a token, the Point of the first one (x the column, y the token, z the plane), whether the token is inside the sequence>
// -> the 8 values as bf16, in 4 bf16x2 words (uint4): float(byte as T) * the token's scale, rounded to nearest. A token
// outside the sequence has the scale 0 (its bytes are the zero fill of the copy). T is int8_t or e4m3 (__nv_fp8_e4m3, or
// __hip_fp8_e4m3 on the HIP back-end).
//
// A stage with a VALUE PER TOKEN, here the scale. Read from GPU memory at the moment of the conversion, it makes every tile
// wait for the memory. A stage can let FlashAttentionMmaDPP copy it ahead, together with the bytes, by declaring:
//   TokenValue                   its type, trivially copyable, of 4, 8 or 16 bytes and aligned to its size
//   tokenValueAt(token, params)  the address of the value of a token inside the sequence (y the token, z the plane), in GPU
//                                memory. The DPP does not read it, it only copies the bytes to shared memory
//   exec(input, value)           the stage with the value in place of the parameters, the same result as exec(input, params).
//                                The value is a const TokenValue& to shared memory. A token outside the sequence gets a
//                                value of zero bytes
// A stage without TokenValue reads what it needs in exec(input, params), as TransformDPP uses this one. A stage fused with
// .then(...) has no TokenValue: its result is right, but it reads the value at the moment of the conversion.
template <typename T>
struct TokenDequantStage {
private:
    using SelfType = TokenDequantStage<T>;
public:
    FK_STATIC_STRUCT(TokenDequantStage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, TokenDequantStage<T>>;
    DECLARE_BINARY_PARENT
    using TokenValue = float;
    FK_HOST_DEVICE_STATIC const TokenValue* tokenValueAt(const Point token, const ParamsType& params) {
        return params.scales + (long)token.z * params.seq + token.y;
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        return convert(get<0>(input), get<2>(input) ? *tokenValueAt(get<1>(input), params) : 0.f);
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const TokenValue& scale) {
        return convert(get<0>(input), get<2>(input) ? scale : 0.f);
    }
private:
    FK_HOST_DEVICE_STATIC OutputType convert(const uint64_t packed, const float scale) {
#if defined(FK_HIP_BACKEND)
        const float sc = scale == scale ? scale : __builtin_nanf("");   // the NaN that toBf16x2Fast keeps
#else
        const float sc = scale;
#endif
        uint32_t words[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float lo, hi;
            if constexpr (std::is_same_v<T, int8_t>) {
                const int8_t b0 = static_cast<int8_t>((packed >> (16 * h)) & 0xFF);
                const int8_t b1 = static_cast<int8_t>((packed >> (16 * h + 8)) & 0xFF);
                lo = static_cast<float>(b0) * sc;
                hi = static_cast<float>(b1) * sc;
            } else {
#if defined(FK_HIP_BACKEND)
                static_assert(std::is_same_v<T, e4m3>, "TokenDequantStage<T>: T is int8_t or e4m3");
                const uint32_t word = static_cast<uint32_t>(h < 2 ? packed : packed >> 32);
                const float2 values = h % 2 == 0 ? attention_detail::e4m3PairAsFloat<false>(word)
                                                 : attention_detail::e4m3PairAsFloat<true>(word);
                lo = values.x * sc;
                hi = values.y * sc;
#elif __has_include(<cuda_fp8.h>)
                static_assert(std::is_same_v<T, __nv_fp8_e4m3>, "TokenDequantStage<T>: T is int8_t or __nv_fp8_e4m3");
                const uint32_t word = static_cast<uint32_t>(h < 2 ? packed : packed >> 32);
                const float2 values = __half22float2(h % 2 == 0 ? attention_detail::e4m3PairAsF16<false>(word)
                                                                : attention_detail::e4m3PairAsF16<true>(word));
                lo = values.x * sc;
                hi = values.y * sc;
#else
                static_assert(std::is_same_v<T, int8_t>, "TokenDequantStage<T>: T is int8_t (no <cuda_fp8.h>)");
#endif
            }
#if defined(FK_HIP_BACKEND)
            words[h] = attention_detail::toBf16x2Fast(lo, hi);
#else
            const __nv_bfloat162 pair = __float22bfloat162_rn(make_float2(lo, hi));
            memcpy(&words[h], &pair, sizeof(uint32_t));
#endif
        }
        return make_<uint4>(words[0], words[1], words[2], words[3]);
    }
};

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE || defined(FK_HIP_BACKEND)

} // namespace fk

#endif // FK_ATTENTION_OPERATIONS_H
