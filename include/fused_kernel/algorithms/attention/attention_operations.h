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
//   products         MmaM16N8K16Bf16                    Tuple<uint4, uint2, float4> -> float4: one mma.sync (QK^T, P V)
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
struct MmaM16N8K16Bf16 {
private:
    using SelfType = MmaM16N8K16Bf16;
public:
    FK_STATIC_STRUCT(MmaM16N8K16Bf16, SelfType)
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
