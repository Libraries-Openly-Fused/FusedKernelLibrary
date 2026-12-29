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

#ifndef FK_ATTENTION_FLASH_ATTENTION_MMA_H
#define FK_ATTENTION_FLASH_ATTENTION_MMA_H

/* FlashAttentionMmaDPP: FA-2 forward on mma.sync m16n8k16 tensor cores
 * for consumer Blackwell and Ada (sm_80 and newer: ldmatrix, cp.async, bf16 mma; no WGMMA/tcgen05/TMEM, the same
 * constraint set as Dao-AILab/flash-attention PR #2634 and CUTLASS PR #3030).
 *
 *   executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM[, Q_STAGING, KV_STAGING]>>(
 *       stream, details, qRead, kRead, vRead, stages, products, softmax, output)
 *   executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp,
 *                                          Stages, Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>>(
 *       stream, details, qRead, kRead, vRead, stages, products, softmax, output)
 *
 * The short type (the first call; both stagings are COPY if it does not name them) chooses its tiles: its executor takes
 * the IOp types from the arguments and the tiles from flashAttentionMmaTiles at run time, and launches the kernel of the
 * full type (the second call) with them, one launch per call, as the executor of TransformDPP chooses between its
 * variants. It compiles the kernels of all the tiles that the choice can return for its HEAD_DIM and KV_STAGING. The full
 * type names its tiles, and compiles one kernel. Neither splits the KV range: that is FlashAttentionMmaSplitKVDPP.
 *
 * The DPP does not operate on the data (Oscar's decision of 2026-12-05: a DPP does not contain code that modifies the
 * data; ReduceDPP is the model). Every value it computes or converts, and every constant it puts into the data, comes
 * from an IOp it receives; it keeps the thread organisation: the grid and the mapping of threads to rows, tiles and
 * fragments; the shared-memory layout and its swizzle; the byte copies (cp.async with its zero fill of the rows past the
 * sequence), ldmatrix, the lane exchanges, the barriers and the loops; the tile skipping (the sequence ends, the causal
 * triangle, block sparsity), the causal raster order, the split chunks and their workspace; and which positions of a
 * tile are outside the shape of the work. It recognises no IOp by its type.
 *
 * - details (FlashAttentionMmaDetails): the batch * heads, the query and key lengths, causal, the block sparsity, and
 *   the split workspace of FlashAttentionMmaSplitKVDPP.
 * - qRead, kRead, vRead: the reads of Q (batch * heads, seqQ, HEAD_DIM), K and V (batch * heads, seqK, HEAD_DIM), at
 *   Point{column, token, plane}.
 * - Q_STAGING and KV_STAGING (AttentionStaging): how Q, and K and V, reach shared memory as the operands of the products:
 *     COPY             cp.async of the bytes of a plain read, PerThreadRead<ND::_3D, T>, with a T as wide as the
 *                      elements of the products (2 bytes with DEPTH 16, 1 byte with DEPTH 32); no stage
 *     COPY_THEN_STAGE  K and V only: cp.async of the bytes of a PerThreadRead<ND::_3D, T> with a 1-byte T (quantised
 *                      K and V), then the stage IOp from shared memory to shared memory, 8 values at a time
 *     REGISTERS        any complete read, through its exec, one tile ahead in registers; the stage IOp packs every pair
 *                      of read values to one bf16x2 word
 *   The stages give bf16: products of DEPTH 32 take COPY for Q, K and V.
 * - stages: Tuple<Q stage, K stage, V stage>, NoStage for COPY (attention_operations.h: TokenDequantStage<int8_t> or
 *   <__nv_fp8_e4m3> for COPY_THEN_STAGE, PackBf16x2 for REGISTERS on float reads).
 * - products: Tuple<QK^T product, P V product>, each Tuple<A, B, C> -> A B + C on the m16n8 fragments of one thread
 *   (uint4, uint2, float4). Each operation declares DEPTH, the k of its fragments, and the DPP lays out the operands
 *   for it: 16 for 2-byte elements (MmaM16N8K16Bf16), 32 for 1-byte elements (MmaM16N8K32E4m3: both products in FP8).
 *   Both products have the same DEPTH. With DEPTH 32, HEAD_DIM is a multiple of 64.
 * - softmax: the online softmax, one IOp per step, in the order of FlashAttentionMmaSoftmax (init, score, score of a
 *   tile that crosses the shape, max, row max, correction, rescale needed, probability, probability of a tile that
 *   crosses the shape, sum, rescale, pack P, normalizer, final). An epilogue is fused after the final IOp. The pack
 *   takes DEPTH / 8 probabilities and gives one register of the A operand of P V.
 * - output: a write (or a conversion fused with a write) of float2, the pair of adjacent outputs (2 * x, 2 * x + 1) of
 *   row y of plane z at Point{x, y, z}, x < HEAD_DIM / 2: PerThreadWrite<ND::_3D, float2> of a float output, or
 *   Float2ToBf16x2.then(PerThreadWrite<ND::_3D, uint>) of a (batch * heads, seqQ, HEAD_DIM) bf16 output seen as
 *   (batch * heads, seqQ, HEAD_DIM / 2) bf16x2 words.
 *
 * The executors check the IOps at compile time (one static_assert names what does not connect) and the arguments at run
 * time (std::invalid_argument: a copied read that is not (batch * heads, seq, HEAD_DIM) and contiguous, an output with
 * fewer pairs, rows or planes, a block-sparse mask whose granularity is not a multiple of the tiles, a split workspace
 * on the unsplit DPP, or a split without one).
 *
 * Schedules: COPY K and V stream with cp.async (16-byte cg copies, commit/wait groups, K double-buffered and V
 * single-buffered, the fa-5090 v5 schedule); COPY_THEN_STAGE copies the quantised bytes (half the global traffic) two
 * tiles ahead, with the values per token of the stages, and converts them one tile ahead, with one block barrier per
 * tile; REGISTERS prefetches the next tile through the read into registers (2 stages) and packs
 * it to swizzled shared memory. Ladder: v1 mma.sync + FA-2 warp split + online softmax on fp32 registers; v2
 * XOR-swizzled shared memory (bank-conflict-free stores + ldmatrix); v3/v5 pipelining (cp.async groups or register
 * prefetch); v4 ldmatrix.x4 for K and V. */

#include <fused_kernel/algorithms/attention/flash_attention.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>

#if (defined(__NVCC__) || CLANG_HOST_DEVICE || defined(FK_HIP_BACKEND))

#if !defined(FK_HIP_BACKEND)
#include <cuda_bf16.h>
#endif
#include <string>
#include <vector>

namespace fk {

#if !defined(FK_HIP_BACKEND)
// ---- bf16 identity Read IOp, and the traits of the attention reads ---------
// FlashDecodeDPP reads K and V with these (flash_decode.h); FlashAttentionMmaDPP does not use them.
struct Bf16AttentionRead {
private:
    using Parent = ReadOperation<__nv_bfloat16, RawPtr<ND::_3D, __nv_bfloat16>,
                                 float, TF::DISABLED, Bf16AttentionRead>;
    using SelfType = Bf16AttentionRead;
public:
    FK_STATIC_STRUCT(Bf16AttentionRead, SelfType)
    DECLARE_READ_PARENT

    FK_HOST_DEVICE_FUSE float exec(const Point thread, const ParamsType& params) {
#if defined(__CUDA_ARCH__)
        // The hint keeps the loads global: nvcc 13.4 loses the address space of a __grid_constant__ pointer in kernels with
        // inline assembly (__bfloat162float has it) on sm_100 and later, and generic loads stop the unrolling of the loop.
        const __nv_bfloat16* const element = PtrAccessor<ND::_3D>::cr_point(thread, params);
        __builtin_assume(__isGlobal(element));
        return __bfloat162float(*element);
#else
        return 0.f;  // host never executes this
#endif
    }
    FK_HOST_DEVICE_FUSE uint num_elems_x(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.width;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_y(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.height;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_z(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.planes;
    }
    FK_HOST_DEVICE_FUSE uint pitch(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.pitch;
    }
    FK_HOST_DEVICE_FUSE ActiveThreads getActiveThreads(const OperationDataType& opData) {
        return { num_elems_x(Point{0,0,0}, opData),
                 num_elems_y(Point{0,0,0}, opData),
                 num_elems_z(Point{0,0,0}, opData) };
    }
};

// bf16 overload of the canonical prologue builder (a read that gives float; makeAttentionRead<__nv_bfloat16> gives the
// plain PerThreadRead<ND::_3D, __nv_bfloat16> that the COPY staging of FlashAttentionMmaDPP copies).
inline auto makeAttentionRead(const __nv_bfloat16* data, const int batchHeads,
                              const int seq, const int headDim) {
    const RawPtr<ND::_3D, __nv_bfloat16> ptr{
        const_cast<__nv_bfloat16*>(data),
        PtrDims<ND::_3D>(static_cast<uint>(headDim), static_cast<uint>(seq),
                         static_cast<uint>(batchHeads), 1,
                         static_cast<uint>(headDim * sizeof(__nv_bfloat16))) };
    return Bf16AttentionRead::build(ptr);
}

template <typename IOp>
constexpr bool isRawBf16Read = std::is_same_v<typename IOp::Operation, Bf16AttentionRead>;

#ifdef FK_HAS_FP8
template <typename IOp>
constexpr bool isFp8KVRead = std::is_same_v<typename IOp::Operation, Fp8TokenDequantRead>;
#else
template <typename IOp>
constexpr bool isFp8KVRead = false;
#endif
template <typename IOp>
constexpr bool isInt8KVRead = std::is_same_v<typename IOp::Operation, Int8TokenDequantRead>;

#endif // !defined(FK_HIP_BACKEND)

/* BLOCK-SPARSE ATTENTION: a (bh, nQBlocks, nKVBlocks) uint8 mask at
 * (maskBQ x maskBKV) granularity. Inactive KV tiles are SKIPPED ENTIRELY —
 * no global reads, no mma, no softmax (both bandwidth and compute scale
 * with the sparsity). nullptr = dense. Requirements (checked at launch):
 * maskBQ % BLOCK_Q == 0 and maskBKV % BLOCK_KV == 0. */
struct BlockSparsity {
    const unsigned char* mask = nullptr;   // nullptr = dense
    int nQBlocks = 0, nKVBlocks = 0;
    int maskBQ = 128, maskBKV = 128;
};

/* Host helper: build a sliding-window block mask at (blockQ x blockKV)
 * granularity. Tile (qb, kb) is active iff ANY (q, k) pair inside it
 * satisfies causal q >= k AND q - k < window. Finer blocks (e.g. 64 to
 * match the raw-path kernel tiles) skip more tiles -> faster. The exact
 * per-element window edge is a score IOp (q - k >= window -> -FLT_MAX,
 * with a probability IOp that gives 0 for it); compose both: mask for the
 * skip, score IOp for the edge. */
inline std::vector<unsigned char>
makeSlidingWindowBlockMask(const int batchHeads, const int seqQ, const int seqK,
                           const int window, const int blockQ, const int blockKV) {
    const int nQB = (seqQ + blockQ - 1) / blockQ;
    const int nKB = (seqK + blockKV - 1) / blockKV;
    std::vector<unsigned char> m((size_t)batchHeads * nQB * nKB, 0);
    for (int qb = 0; qb < nQB; ++qb) {
        const int qLo = qb * blockQ;
        const int qHi = ::min(seqQ - 1, qLo + blockQ - 1);
        for (int kb = 0; kb < nKB; ++kb) {
            const int kLo = kb * blockKV;
            // active iff intervals [kLo, kHi] and [qHi-window+1, qHi] overlap
            // under causality (k <= qHi) — widest query row decides.
            const bool active = (kLo <= qHi) && (kLo + blockKV - 1 >= qLo - window + 1);
            if (active)
                for (int b = 0; b < batchHeads; ++b)
                    m[((size_t)b * nQB + qb) * nKB + kb] = 1;
        }
    }
    return m;
}

// How FlashAttentionMmaDPP brings Q (COPY or REGISTERS) and K and V (any) to shared memory as the operands of the products
enum class AttentionStaging {
    COPY,             // cp.async of the bytes of a PerThreadRead<ND::_3D, T>, T of 32 / DEPTH bytes; the stage is
                      // NoStage
    COPY_THEN_STAGE,  // cp.async of the bytes of a PerThreadRead<ND::_3D, T>, 1-byte T; then the stage IOp,
                      // Tuple<uint64_t, Point, bool> -> uint4, from shared memory to shared memory
    REGISTERS         // the read's exec into registers one tile ahead; then the stage IOp, Tuple<R, R> -> uint32_t
};

// The stage of a COPY staging: none
using NoStage = NullType;

// The run-time thread organisation of FlashAttentionMmaDPP and FlashAttentionMmaSplitKVDPP. partial and splits are the
// workspace of FlashAttentionMmaSplitKVDPP, sized flashAttentionMmaPartialFloats(batchHeads, seqQ, splits, HEAD_DIM)
// floats: nullptr and 1 for FlashAttentionMmaDPP.
struct FlashAttentionMmaDetails {
    int batchHeads;
    int seqQ;
    int seqK;
    bool causal;
    BlockSparsity sparse{};
    float* partial{nullptr};
    int splits{1};
};

// The positions of the IOps in the Tuples that FlashAttentionMmaDPP receives
struct FlashAttentionMmaStages {
    enum : size_t { Q, K, V, SIZE };
};
struct FlashAttentionMmaProducts {
    enum : size_t { QK, PV, SIZE };
};
struct FlashAttentionMmaSoftmax {
    enum : size_t {
        INIT,              // NullType -> Tuple<float x 4>: the start of the products, the output, the sums, the maxima
        SCORE,             // Tuple<score, query row, key column> -> float: the scores of a tile inside the shape
        SCORE_EDGE,        // Tuple<score, query row, key column, outside> -> float: a tile that crosses the shape
        MAX,               // Tuple<float, float> -> float: the maximum of the scores of a tile (with the lane exchanges)
        ROW_MAX,           // Tuple<tile maximum, running maximum> -> float: the new running maximum
        CORRECTION,        // Tuple<old maximum, new maximum> -> float: the factor of the output and the sum
        RESCALE_NEEDED,    // Tuple<old maximum, new maximum> -> bool: whether the output is rescaled
        PROBABILITY,       // Tuple<score, maximum> -> float: a probability of a tile inside the shape
        PROBABILITY_EDGE,  // Tuple<score, maximum> -> float: a probability of a tile that crosses the shape
        SUM,               // Tuple<float, float> -> float: the sums of the probabilities (with the lane exchanges)
        RESCALE,           // Tuple<value, correction> -> float: the output and the sum rescaled
        PACK,              // Tuple<float x DEPTH / 8> -> uint32_t: two or four probabilities as the A operand of P V
        NORMALIZER,        // float -> float: the factor of the outputs of a row, from its sum (once per row)
        FINAL,             // Tuple<output, factor> -> float: the normalised output (the epilogue fused after it)
        SIZE
    };
};

namespace attention_mma_detail {
#if !defined(FK_HIP_BACKEND)
__device__ __forceinline__ void ldmatrix_x4(uint32_t regs[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t regs[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(addr));
}

// Four bytes of two registers: one hexadecimal digit of SELECTOR per byte, the lowest first (0-3 from a, 4-7 from b)
template <uint32_t SELECTOR>
__device__ __forceinline__ uint32_t selectBytes(const uint32_t a, const uint32_t b) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SELECTOR));
    return r;
}

// 16-byte async copy; srcSize=0 zero-fills (tail/ragged guard).
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src,
                                            const int srcSize) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(src), "r"(srcSize));
}
// 8-byte async copy (ca path; cg only supports 16B).
__device__ __forceinline__ void cp_async_8(uint32_t dst, const void* src,
                                           const int srcSize) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(dst), "l"(src), "r"(srcSize));
}
// A value of BYTES bytes, 4, 8 or 16, through the L1 cache
template <int BYTES>
__device__ __forceinline__ void cp_async_value(uint32_t dst, const void* src, uint32_t srcBytes) {
    static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16, "cp.async copies 4, 8 or 16 bytes");
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" : : "r"(dst), "l"(src), "n"(BYTES), "r"(srcBytes));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

// ---- The check of the IOps that the executors make: iopsAreValid is a plain bool without errors inside, and the
// reports have the static_asserts (one fails, and nothing else is instantiated after it)

#endif // !defined(FK_HIP_BACKEND)

// A compute IOp (Unary, Binary or Ternary, or a fusion of them) that takes exactly In and gives exactly Out
template <typename IOp, typename In, typename Out, bool = isComputeType<IOp>>
struct ComputeTakes : std::false_type {};
template <typename IOp, typename In, typename Out>
struct ComputeTakes<IOp, In, Out, true>
    : std::bool_constant<std::is_same_v<GetInputType_t<IOp>, In> && std::is_same_v<GetOutputType_t<IOp>, Out>> {};
template <typename IOp, typename In, typename Out>
inline constexpr bool computeTakes = ComputeTakes<IOp, In, Out>::value;

template <typename T, size_t N>
struct IsTupleOf : std::false_type {};
template <typename... Ts, size_t N>
struct IsTupleOf<Tuple<Ts...>, N> : std::bool_constant<sizeof...(Ts) == N> {};

template <size_t I, typename T>
using ElementOf = std::decay_t<decltype(get<I>(std::declval<T>()))>;

// The bytes of an element of a read whose bytes a COPY staging copies: a PerThreadRead<ND::_3D, T>, 0 otherwise
template <typename IOp, typename = void>
struct CopiedBytes : std::integral_constant<size_t, 0> {};
template <typename IOp>
struct CopiedBytes<IOp, std::enable_if_t<opIs<ReadType, IOp> &&
                                         std::is_same_v<typename IOp::Operation,
                                                        PerThreadRead<ND::_3D, typename IOp::Operation::ReadDataType>>>>
    : std::integral_constant<size_t, sizeof(typename IOp::Operation::ReadDataType)> {};

// The OutputType of a complete read, NullType for anything else
template <typename IOp, typename = void>
struct ReadOutput {
    using type = NullType;
};
template <typename IOp>
struct ReadOutput<IOp, std::enable_if_t<chainIsCompleteRead<IOp>>> {
    using type = GetOutputType_t<IOp>;
};

// The DEPTH that a product operation declares, the k of its fragments; 0 if it declares none
template <typename IOp, typename = void>
struct ProductDepth : std::integral_constant<int, 0> {};
template <typename IOp>
struct ProductDepth<IOp, std::void_t<decltype(IOp::Operation::DEPTH)>>
    : std::integral_constant<int, IOp::Operation::DEPTH> {};

#if defined(FK_HIP_BACKEND)
// A product IOp of the HIP back-end: the 16 x 16 x 16 fragments of gfx12 (MmaM16N16K16), 8 elements of k per lane. DEPTH is
// here the one of the NVIDIA product with elements of the same size, because the checks and the pack IOp use it for that
// size: 16 for 2-byte elements (operands of 16 bytes), 32 for 1-byte ones (8 bytes)
template <typename ProductIOp>
struct ProductCheck {
    using Accumulators = Array<float, 8>;
    template <typename Operand>
    static constexpr bool takes = computeTakes<ProductIOp, Tuple<Operand, Operand, Accumulators>, Accumulators>;
    static constexpr int DEPTH = takes<uint2> ? 32 : 16;
    static constexpr bool fragments = takes<uint4> || takes<uint2>;
    static constexpr bool valid = fragments;
};
#else
// One product: the fragments that it takes and gives, and its DEPTH
template <typename ProductIOp>
struct ProductCheck {
    static constexpr int DEPTH = ProductDepth<ProductIOp>::value;
    static constexpr bool fragments = computeTakes<ProductIOp, Tuple<uint4, uint2, float4>, float4>;
    static constexpr bool valid = fragments && (DEPTH == 16 || DEPTH == 32);
};
#endif // defined(FK_HIP_BACKEND)

// Both products (Products a Tuple of two). DEPTH is 16 when they are not valid, for what is checked after them
template <typename Products>
struct ProductsCheck {
    using QK = ProductCheck<ElementOf<FlashAttentionMmaProducts::QK, Products>>;
    using PV = ProductCheck<ElementOf<FlashAttentionMmaProducts::PV, Products>>;
    static constexpr bool valid = QK::valid && PV::valid && QK::DEPTH == PV::DEPTH;
    static constexpr int DEPTH = valid ? QK::DEPTH : 16;
};
// The DEPTH of any type given as the products: the short FlashAttentionMmaDPP chooses its tiles before the check
template <typename Products, bool = IsTupleOf<Products, FlashAttentionMmaProducts::SIZE>::value>
struct DepthOfProducts : std::integral_constant<int, 16> {};
template <typename Products>
struct DepthOfProducts<Products, true> : std::integral_constant<int, ProductsCheck<Products>::DEPTH> {};

// The value per token of a stage (TokenValue, see TokenDequantStage), BYTES 0 for a stage without one
template <typename StageIOp, typename = void>
struct TokenValueOf {
    using type = void;
    static constexpr int BYTES = 0;
    static constexpr bool valid = true;
};
template <typename StageIOp>
struct TokenValueOf<StageIOp, std::void_t<typename StageIOp::Operation::TokenValue>> {
    using type = typename StageIOp::Operation::TokenValue;
    static constexpr int BYTES = sizeof(type);
    static constexpr bool valid = std::is_trivially_copyable_v<type> && (BYTES == 4 || BYTES == 8 || BYTES == 16) &&
                                  alignof(type) >= sizeof(type);   // cp.async needs aligned addresses
};

// Whether a stage with a TokenValue has the two functions that go with it. The value must not convert to the parameters: a
// missing exec(input, value) would call exec(input, params) with it
template <typename StageIOp, typename = void>
struct TokenValueCalls : std::bool_constant<TokenValueOf<StageIOp>::BYTES == 0> {};
template <typename StageIOp>
struct TokenValueCalls<StageIOp, std::void_t<
    decltype(StageIOp::Operation::tokenValueAt(std::declval<const Point>(),
                                               std::declval<const typename StageIOp::Operation::ParamsType&>())),
    decltype(StageIOp::Operation::exec(std::declval<const typename StageIOp::Operation::InputType>(),
                                       std::declval<const typename StageIOp::Operation::TokenValue&>()))>>
    : std::bool_constant<
          std::is_same_v<decltype(StageIOp::Operation::tokenValueAt(
                             std::declval<const Point>(), std::declval<const typename StageIOp::Operation::ParamsType&>())),
                         const typename StageIOp::Operation::TokenValue*> &&
          std::is_same_v<decltype(StageIOp::Operation::exec(
                             std::declval<const typename StageIOp::Operation::InputType>(),
                             std::declval<const typename StageIOp::Operation::TokenValue&>())), uint4> &&
          !std::is_convertible_v<typename StageIOp::Operation::TokenValue, typename StageIOp::Operation::ParamsType>> {};

// The read and the stage of one operand, for its staging and the DEPTH of the products
template <AttentionStaging STAGING, int DEPTH, typename ReadIOp, typename StageIOp>
struct OperandCheck {
    static constexpr bool read = chainIsCompleteRead<ReadIOp>;
    static constexpr bool staging = STAGING == AttentionStaging::COPY || DEPTH == 16;
    static constexpr bool copied = STAGING == AttentionStaging::REGISTERS ||
        CopiedBytes<ReadIOp>::value == (STAGING == AttentionStaging::COPY && DEPTH == 16 ? 2 : 1);
    static constexpr bool stage =
        STAGING == AttentionStaging::COPY ? std::is_same_v<StageIOp, NoStage> :
        STAGING == AttentionStaging::COPY_THEN_STAGE ? computeTakes<StageIOp, Tuple<uint64_t, Point, bool>, uint4> :
        computeTakes<StageIOp, Tuple<typename ReadOutput<ReadIOp>::type, typename ReadOutput<ReadIOp>::type>, uint32_t>;
    static constexpr bool tokenValue = STAGING != AttentionStaging::COPY_THEN_STAGE || TokenValueOf<StageIOp>::valid;
    static constexpr bool tokenCalls = STAGING != AttentionStaging::COPY_THEN_STAGE || TokenValueCalls<StageIOp>::value;
    static constexpr bool valid = read && staging && copied && stage && tokenValue && tokenCalls;
};

// The shape of the execution: Tuples of the right sizes, Q_STAGING COPY or REGISTERS
template <AttentionStaging Q_STAGING, typename Stages, typename Products, typename Softmax>
inline constexpr bool shapeIsValid = Q_STAGING != AttentionStaging::COPY_THEN_STAGE &&
                                     IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value &&
                                     IsTupleOf<Products, FlashAttentionMmaProducts::SIZE>::value &&
                                     IsTupleOf<Softmax, FlashAttentionMmaSoftmax::SIZE>::value;

// The output: a Write IOp of float2 (NullType for the split-KV producer, which has none)
template <typename OutputIOp, bool = opIs<WriteType, OutputIOp>>
struct OutputTakes : std::bool_constant<std::is_same_v<OutputIOp, NullType>> {};
template <typename OutputIOp>
struct OutputTakes<OutputIOp, true>
    : std::bool_constant<std::is_same_v<typename OutputIOp::Operation::InputType, float2>> {};

template <int DEPTH, typename Softmax, typename OutputIOp>
struct ComputeCheck {
    using S = FlashAttentionMmaSoftmax;
    using F2 = Tuple<float, float>;
    using Packed = std::conditional_t<DEPTH == 32, Tuple<float, float, float, float>, F2>;
    template <size_t I>
    using Sm = ElementOf<I, Softmax>;
    static constexpr bool init = computeTakes<Sm<S::INIT>, NullType, Tuple<float, float, float, float>>;
    static constexpr bool scores = computeTakes<Sm<S::SCORE>, Tuple<float, int, int>, float> &&
                                   computeTakes<Sm<S::SCORE_EDGE>, Tuple<float, int, int, bool>, float>;
    static constexpr bool steps = computeTakes<Sm<S::MAX>, F2, float> && computeTakes<Sm<S::ROW_MAX>, F2, float> &&
                                  computeTakes<Sm<S::CORRECTION>, F2, float> &&
                                  computeTakes<Sm<S::RESCALE_NEEDED>, F2, bool> &&
                                  computeTakes<Sm<S::PROBABILITY>, F2, float> &&
                                  computeTakes<Sm<S::PROBABILITY_EDGE>, F2, float> &&
                                  computeTakes<Sm<S::SUM>, F2, float> && computeTakes<Sm<S::RESCALE>, F2, float> &&
                                  computeTakes<Sm<S::PACK>, Packed, uint32_t> &&
                                  computeTakes<Sm<S::NORMALIZER>, float, float> && computeTakes<Sm<S::FINAL>, F2, float>;
    static constexpr bool output = OutputTakes<OutputIOp>::value;
    static constexpr bool valid = init && scores && steps && output;
};

template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp,
          bool Shape = shapeIsValid<Q_STAGING, Stages, Products, Softmax>>
struct IOpsCheck {
    static constexpr bool valid = false;
};
template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp>
struct IOpsCheck<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp, true> {
    using Both = ProductsCheck<Products>;
    static constexpr int DEPTH = Both::DEPTH;
    using Q = OperandCheck<Q_STAGING, DEPTH, QIOp, ElementOf<FlashAttentionMmaStages::Q, Stages>>;
    using K = OperandCheck<KV_STAGING, DEPTH, KIOp, ElementOf<FlashAttentionMmaStages::K, Stages>>;
    using V = OperandCheck<KV_STAGING, DEPTH, VIOp, ElementOf<FlashAttentionMmaStages::V, Stages>>;
    using Compute = ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static constexpr bool valid = Both::valid && Q::valid && K::valid && V::valid && Compute::valid;
};

template <AttentionStaging Q_STAGING, typename Stages, typename Products, typename Softmax,
          bool Shape = shapeIsValid<Q_STAGING, Stages, Products, Softmax>>
struct ShapeReport {
    static_assert(Q_STAGING != AttentionStaging::COPY_THEN_STAGE,
                  "FlashAttentionMmaDPP: Q_STAGING is COPY or REGISTERS (COPY_THEN_STAGE is for K and V)");
    static_assert(IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value,
                  "FlashAttentionMmaDPP needs its stages as a Tuple<Q stage, K stage, V stage> (NoStage for COPY)");
    static_assert(IsTupleOf<Products, FlashAttentionMmaProducts::SIZE>::value,
                  "FlashAttentionMmaDPP needs its products as a Tuple<QK^T product, P V product>");
    static_assert(IsTupleOf<Softmax, FlashAttentionMmaSoftmax::SIZE>::value,
                  "FlashAttentionMmaDPP needs its softmax as a Tuple of 14 IOps, in the order of FlashAttentionMmaSoftmax");
    static constexpr bool reported = true;
};
template <AttentionStaging Q_STAGING, typename Stages, typename Products, typename Softmax>
struct ShapeReport<Q_STAGING, Stages, Products, Softmax, true> {
    static constexpr bool reported = true;
};

// One instance per product: the compiler names it when a static_assert fails
template <typename ProductIOp>
struct ProductReport {
    using Check = ProductCheck<ProductIOp>;
    static_assert(Check::fragments,
                  "FlashAttentionMmaDPP: a product IOp must take Tuple<uint4, uint2, float4> (the A, B and C fragments "
                  "of mma.m16n8k16 or mma.m16n8k32) and give float4");
    static_assert(!Check::fragments || Check::valid,
                  "FlashAttentionMmaDPP: a product operation must declare the k of its fragments, as "
                  "static constexpr int DEPTH = 16 or 32");
    static constexpr bool reported = true;
};
template <typename QKProductIOp, typename PVProductIOp>
struct ProductsReport {
    static_assert(!ProductCheck<QKProductIOp>::valid || !ProductCheck<PVProductIOp>::valid ||
                  ProductCheck<QKProductIOp>::DEPTH == ProductCheck<PVProductIOp>::DEPTH,
                  "FlashAttentionMmaDPP: the QK^T product and the P V product must have the same DEPTH");
    static constexpr bool reported = true;
};

// One instance per operand: the compiler names its read and its stage when a static_assert fails
template <AttentionStaging STAGING, int DEPTH, typename ReadIOp, typename StageIOp>
struct OperandReport {
    using Check = OperandCheck<STAGING, DEPTH, ReadIOp, StageIOp>;
    static_assert(Check::read, "FlashAttentionMmaDPP needs a complete Read or ReadBack IOp for Q, K and V");
    static_assert(!Check::read || Check::staging,
                  "FlashAttentionMmaDPP: with products of DEPTH 32, Q_STAGING and KV_STAGING are COPY (the stages give "
                  "bf16)");
    static_assert(!Check::read || !Check::staging || Check::copied,
                  "FlashAttentionMmaDPP: a COPY staging copies the bytes of a PerThreadRead<ND::_3D, T> with a 2-byte T "
                  "for products of DEPTH 16 and a 1-byte T for DEPTH 32, and COPY_THEN_STAGE of one with a 1-byte T");
    static_assert(!Check::read || !Check::staging || !Check::copied || Check::stage,
                  "FlashAttentionMmaDPP: the stage of an operand does not fit its staging: NoStage for COPY, "
                  "Tuple<uint64_t, Point, bool> -> uint4 for COPY_THEN_STAGE, Tuple<R, R> -> uint32_t for REGISTERS (R "
                  "the OutputType of the read)");
    static_assert(!Check::read || !Check::staging || !Check::copied || !Check::stage || Check::tokenValue,
                  "FlashAttentionMmaDPP: the TokenValue of a stage must be trivially copyable, have 4, 8 or 16 bytes and be "
                  "aligned to its size");
    static_assert(!Check::read || !Check::staging || !Check::copied || !Check::stage || !Check::tokenValue ||
                  Check::tokenCalls,
                  "FlashAttentionMmaDPP: a stage with a TokenValue must have tokenValueAt(Point, params) -> const "
                  "TokenValue* and exec(input, const TokenValue&) -> uint4, and the TokenValue must not convert to the "
                  "parameters of the stage");
    static constexpr bool reported = true;
};

template <int DEPTH, typename Softmax, typename OutputIOp>
struct ComputeReport {
    using Check = ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static_assert(Check::init,
                  "FlashAttentionMmaDPP: the INIT IOp must take NullType and give Tuple<float, float, float, float>");
    static_assert(Check::scores,
                  "FlashAttentionMmaDPP: the SCORE IOp must take Tuple<float, int, int> and SCORE_EDGE Tuple<float, int, "
                  "int, bool>, and both give float");
    static_assert(Check::steps,
                  "FlashAttentionMmaDPP: a softmax step IOp must take Tuple<float, float> and give float (bool for "
                  "RESCALE_NEEDED; uint32_t for PACK, which takes four floats with products of DEPTH 32; NORMALIZER "
                  "takes float)");
    static_assert(Check::output, "FlashAttentionMmaDPP needs a Write IOp of float2 (a pair of outputs) for the output");
    static constexpr bool reported = true;
};

template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp,
          bool Shape = shapeIsValid<Q_STAGING, Stages, Products, Softmax>>
struct IOpsReport {
    static constexpr bool reported = ShapeReport<Q_STAGING, Stages, Products, Softmax>::reported;
};
template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp>
struct IOpsReport<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp, true> {
    using Check = IOpsCheck<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;
    using QK = ElementOf<FlashAttentionMmaProducts::QK, Products>;
    using PV = ElementOf<FlashAttentionMmaProducts::PV, Products>;
    using QStage = ElementOf<FlashAttentionMmaStages::Q, Stages>;
    using KStage = ElementOf<FlashAttentionMmaStages::K, Stages>;
    using VStage = ElementOf<FlashAttentionMmaStages::V, Stages>;
    // the products first: their DEPTH decides what the operands must be
    static constexpr bool reported =
        !Check::Both::QK::valid ? ProductReport<QK>::reported :
        !Check::Both::PV::valid ? ProductReport<PV>::reported :
        !Check::Both::valid ? ProductsReport<QK, PV>::reported :
        !Check::Q::valid ? OperandReport<Q_STAGING, Check::DEPTH, QIOp, QStage>::reported :
        !Check::K::valid ? OperandReport<KV_STAGING, Check::DEPTH, KIOp, KStage>::reported :
        !Check::V::valid ? OperandReport<KV_STAGING, Check::DEPTH, VIOp, VStage>::reported :
        ComputeReport<Check::DEPTH, Softmax, OutputIOp>::reported;
};

// The IOps can be references (the arguments of the executors) or plain types
template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp>
inline constexpr bool iopsAreValid =
    IOpsCheck<Q_STAGING, KV_STAGING, std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Stages>,
              std::decay_t<Products>, std::decay_t<Softmax>, std::decay_t<OutputIOp>>::valid;

template <AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp, typename VIOp,
          typename Stages, typename Products, typename Softmax, typename OutputIOp>
inline constexpr bool reportIOps =
    IOpsReport<Q_STAGING, KV_STAGING, std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Stages>,
               std::decay_t<Products>, std::decay_t<Softmax>, std::decay_t<OutputIOp>>::reported;
} // namespace attention_mma_detail

// Without the IOp types (void) this is the short type, which chooses its tiles (defined after flashAttentionMmaTiles)
template <ParArch PA, int HEAD_DIM, AttentionStaging Q_STAGING = AttentionStaging::COPY,
          AttentionStaging KV_STAGING = AttentionStaging::COPY, typename QIOp = void, typename KIOp = void,
          typename VIOp = void, typename Stages = void, typename Products = void, typename Softmax = void,
          typename OutputIOp = void, int BLOCK_Q = (HEAD_DIM <= 64 ? 128 : 64), int BLOCK_KV = 32, int NUM_WARPS = 4>
struct FlashAttentionMmaDPP;

#if defined(FK_HIP_BACKEND)
} // namespace fk
#include <fused_kernel/algorithms/attention/flash_attention_mma_amd.h>
#else
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp,
          typename VIOp, typename Stages, typename Products, typename Softmax, typename OutputIOp, int BLOCK_Q,
          int BLOCK_KV, int NUM_WARPS>
struct FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products,
                            Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS> {
private:
    using SelfType = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp,
                                          Stages, Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SM = FlashAttentionMmaSoftmax;
public:
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    // The tiles and the warps of the type, for the executor and flashAttentionMmaSplits
    static constexpr int TILE_Q = BLOCK_Q;
    static constexpr int TILE_KV = BLOCK_KV;
    static constexpr int WARPS = NUM_WARPS;
    static constexpr AttentionStaging STAGING_Q = Q_STAGING;
    static constexpr AttentionStaging STAGING_KV = KV_STAGING;
    FK_STATIC_STRUCT(FlashAttentionMmaDPP, SelfType)

    static_assert(HEAD_DIM % 32 == 0, "HEAD_DIM must be a multiple of 32");

    static constexpr int THREADS = NUM_WARPS * 32;
    static constexpr int WARP_Q = BLOCK_Q / NUM_WARPS;
    static_assert(WARP_Q % 16 == 0, "BLOCK_Q/NUM_WARPS must be a multiple of 16");
    // The k of a fragment, the DEPTH of the products, is always 32 bytes: 16 elements of 2 bytes or 32 of 1 byte. So in
    // bytes the copies, the swizzle and the ldmatrix addresses of Q and K are the same for both. P and V are not: see
    // "DEPTH 32" at evenAndOddColumns.
    static constexpr int MMA_M = 16, MMA_N = 8, MMA_K = attention_mma_detail::DepthOfProducts<Products>::value;
    static constexpr size_t ELEMENT_B = 32 / MMA_K;
    static constexpr int COPY_E = 16 / (int)ELEMENT_B;   // the elements of a 16-byte copy
    static_assert(MMA_K == 16 || HEAD_DIM % 64 == 0, "HEAD_DIM must be a multiple of 64 with products of DEPTH 32");
    static_assert(BLOCK_KV % MMA_K == 0, "BLOCK_KV must be a multiple of the DEPTH of the products");

    static constexpr bool COPY_KV = KV_STAGING == AttentionStaging::COPY;
    static constexpr bool STAGE_KV = KV_STAGING == AttentionStaging::COPY_THEN_STAGE;

    static constexpr int STRIDE_B = HEAD_DIM * (int)ELEMENT_B;
    static constexpr int Q_GROUPS = BLOCK_Q * HEAD_DIM / (THREADS * COPY_E);
    static constexpr int KV_GROUPS = BLOCK_KV * HEAD_DIM / (THREADS * COPY_E);
    static_assert(Q_GROUPS >= 1 && BLOCK_Q * HEAD_DIM % (THREADS * COPY_E) == 0,
                  "BLOCK_Q*HEAD_DIM must be a multiple of THREADS*8 (THREADS*16 with products of DEPTH 32)");
    static_assert(KV_GROUPS >= 1 && BLOCK_KV * HEAD_DIM % (THREADS * COPY_E) == 0,
                  "BLOCK_KV*HEAD_DIM must be a multiple of THREADS*8 (THREADS*16 with products of DEPTH 32)");

    static constexpr int KV_BUF_B = BLOCK_KV * STRIDE_B;
    // COPY schedule uses K double + V single (3 buffers) — keeping smem
    // at 3 bufs is REQUIRED for 4 blocks/SM (ncu: smem limited occupancy to
    // 3 blocks at 4 bufs). COPY_THEN_STAGE/REGISTERS use 4 (K and V double-
    // buffered), and COPY_THEN_STAGE one more for the bytes of a K and a V tile.
    static constexpr int KV_BUFS = COPY_KV ? 3 : 4;
    static constexpr int Q_STAGE_B = STAGE_KV ? KV_BUF_B : 0;
    // The values per token of the K and V stages (TokenValue, see TokenDequantStage): two buffers with those of a tile
    template <size_t OPERAND>
    static constexpr int VALUE_B =
        attention_mma_detail::TokenValueOf<attention_mma_detail::ElementOf<OPERAND, Stages>>::BYTES;
    static constexpr int K_VALUE_B = STAGE_KV ? VALUE_B<FlashAttentionMmaStages::K> : 0;
    static constexpr int V_VALUE_B = STAGE_KV ? VALUE_B<FlashAttentionMmaStages::V> : 0;
    static constexpr int TOKEN_VALUES_B = BLOCK_KV * (K_VALUE_B + V_VALUE_B);
    // COPY_THEN_STAGE: whether the next tile is prepared before the QK^T products of a tile, with the K fragments row by row
    // (sMmaStream BY_ROWS), or after them. The bits of the output are the same. Measured with e4m3 and int8 K and V, S 512
    // to 8192, dense and causal, time after / time before:
    //   HEAD_DIM 64, 128 rows: RTX 4090 1.00 to 1.02, RTX 5050 0.96 to 0.99. Before, and the V fragments row by row too: so
    //     the kernel stays at 168 registers, with nvcc 13.4 on sm_87, sm_89, sm_103 and sm_120 (after them: 186 on sm_87)
    //     and with nvcc 12.9 on sm_87 and sm_89. With nvcc 12.9 on sm_103 and sm_120 the number depends on the rest of the
    //     translation unit: 167 or 168 in one, 191 in another (186 before this schedule). 168 is the most with which
    //     three blocks of 128 threads fit on an SM: 3 x 128 x 168 <= 65,536. With one more a thread gets 176 and two blocks
    //     fit: a form with 173 registers took 9 to 17 % longer on an RTX 4090 than the schedule before this one.
    //     utest_flash_attention_quant_kv checks the number.
    //   HEAD_DIM 128, 128 rows, dense: RTX 4090 0.99 to 1.01, RTX 5050 1.06 to 1.10. The registers of Q, the output and the
    //     scores of a tile are 224 of the 255 of a thread, and the kernel spills some words (nvcc 13.4: 32 bytes per thread
    //     on sm_89, 24 on sm_120).
    //   HEAD_DIM 128, 64 rows, causal: RTX 4090 0.91 to 0.97, RTX 5050 0.95 to 1.01. After. Two blocks fit, by the shared
    //     memory.
    static constexpr bool CONVERT_FIRST = BLOCK_Q >= 128;
    // DEEP_Q_SMEM: BUILT AND MEASURED OFF. Streaming Q from resident smem
    // with the mkv-outer loop does eliminate qReg, but replays each Q
    // fragment for every K fragment (0.255 ms vs BQ64's 0.216 on d128
    // bh32 s2048 dense). Kept as scaffolding; superseded by DUAL_Q_SMEM.
    static constexpr bool DEEP_Q_SMEM = false;
    // DUAL_Q_SMEM — the bucket-C schedule derived from FA's SASS
    // (HMMA/LDSM 3.20 vs our 1.78; benchmarks/sass/ in fkl_attention).
    // Q resident in smem like DEEP_Q_SMEM, but the QK^T loop is TRANSPOSED:
    // md-pair OUTER, mkv INNER. Per md-pair the mq Q fragment pairs are
    // loaded ONCE and reused across ALL BLOCK_KV columns, while each K
    // fragment feeds mq row-blocks (dual reuse of BOTH operands). ldmatrix
    // count per d128/BQ128/BKV64 tile: Q 16 + K 32 + V 32 = 80 x4 for 256
    // HMMA -> ratio 3.2, exactly FA's. qReg (64 hot regs at mq=2) never
    // exists; live operands inside the loop are 16 Q regs + 4 K regs, so
    // any ptxas spill lands on softmax bookkeeping (cold, inter-phase) —
    // the spill discipline FA's own 60-97 LDL/STL demonstrates is viable.
    // Gated to the deep-tile d128 regime. BUILT AND MEASURED (2026-06-12,
    // spikes/spike_dual_q.cu + abab_dual_q.cu, ABAB interleaved, real data):
    // it reproduces FA's SASS signature EXACTLY — HMMA/LDSM 3.20 (FA 3.20,
    // plain 1.78), spills confined to cold inter-phase state (LDL/STL
    // 40/24, ZERO in the QK^T loop — vs the old BQ128 deep's hot-operand
    // spills) — and accuracy passes vs the fp64 oracle. It still LOSES to
    // plain BQ128/BKV64/NW8 by 3-7% dense / 9-20% causal: at 81920B smem
    // it is hard-capped at 1 CTA/SM (8.3% occupancy), and the recovered
    // issue slots don't cover the lost warp-level parallelism; ncu shows
    // dual IPC 0.71 ~= FA's 0.69, i.e. the ILP discipline WORKS, but FA
    // pairs it with ~5.6 total-instr/HMMA vs our ~10 (softmax bookkeeping
    // dominates our non-mma mix). Lesson: the instruction-ratio gap was
    // necessary but NOT sufficient; the remaining lever is shrinking
    // softmax/mask arithmetic per score, not operand staging. OFF by
    // default; -DFK_FA_DUAL_Q=1 re-enables for experiments.
#ifndef FK_FA_DUAL_Q
#define FK_FA_DUAL_Q 0
#endif
    static constexpr bool DUAL_Q_SMEM =
        FK_FA_DUAL_Q != 0 && MMA_K == 16 && COPY_KV && HEAD_DIM == 128 &&
        BLOCK_Q >= 128 && WARP_Q >= 32;
    static constexpr int Q_RES_B =
        (DEEP_Q_SMEM || DUAL_Q_SMEM) ? BLOCK_Q * STRIDE_B : 0;
    static constexpr int Q_PHASE_B = BLOCK_Q * STRIDE_B;
    static constexpr int SMEM_BYTES =
        (Q_PHASE_B > Q_RES_B + KV_BUFS * KV_BUF_B + Q_STAGE_B + 2 * TOKEN_VALUES_B
             ? Q_PHASE_B
             : Q_RES_B + KV_BUFS * KV_BUF_B + Q_STAGE_B + 2 * TOKEN_VALUES_B);

    // The arguments of the kernel of this DPP, launchDPP_Kernel<DPP, KernelArguments...> (for the shared-memory
    // attribute and the occupancy query)
    using KernelArguments = TypeList<FlashAttentionMmaDetails, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;

    // The XOR swizzle, one to one within every 8 rows: the offsets added after it are multiples of 8 rows. (With rows of 64
    // bytes, HEAD_DIM 64 and DEPTH 32, it reaches bit 6, the lowest bit of the row.)
    FK_DEVICE_FUSE uint32_t swz(const uint32_t byteOff) {
        const uint32_t row = (byteOff / STRIDE_B) % 8;
        constexpr uint32_t div = (64 / STRIDE_B > 1 ? 64 / STRIDE_B : 1);
        return byteOff ^ ((row / div) << 4);
    }

    // ---- register staging (the read's exec per element, the stage IOp per pair, 16B stores) ------
    template <int GROUPS, typename IOp, typename Value>
    FK_DEVICE_FUSE void prefetchTile(const IOp& iop, const int rowBase,
                                     const int seqLen, const int bh,
                                     Value (&regs)[GROUPS][8]) {
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const int idx = (g * THREADS + (int)threadIdx.x) * 8;
            const int r = idx / HEAD_DIM;
            const int c = idx % HEAD_DIM;
            const int row = rowBase + r;
            if (row < seqLen) {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    regs[g][e] = IOp::Operation::exec(Point{ c + e, row, bh }, iop);
            } else {
                // the rows past the sequence are zero, as the zero fill of a copy
                #pragma unroll
                for (int e = 0; e < 8; ++e) regs[g][e] = Value{};
            }
        }
    }

    template <int GROUPS, typename Value, typename StageIOp>
    FK_DEVICE_FUSE void storeTile(char* smemBytes, const uint32_t bufOff,
                                  const Value (&regs)[GROUPS][8], const StageIOp& stage) {
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const uint32_t idx = (g * THREADS + threadIdx.x) * 8;
            uint32_t words[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                words[h] = make_tuple(regs[g][2 * h], regs[g][2 * h + 1]) | stage;
            *reinterpret_cast<uint4*>(
                smemBytes + bufOff + swz(idx * (uint32_t)sizeof(__nv_bfloat16))) =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
    }

    // ---- raw staging: real cp.async, zero-fill on ragged tails -------------
    template <int GROUPS, typename T>
    FK_DEVICE_FUSE void cpasyncTile(const uint32_t dstBase /* smem addr + buf */,
                                    const T* srcPlane, const int rowBase,
                                    const int seqLen) {
        using namespace attention_mma_detail;
        constexpr int ROWS = GROUPS * THREADS * COPY_E / HEAD_DIM;
#ifndef FK_CPASYNC_FAST
#define FK_CPASYNC_FAST 1
#endif
        if (FK_CPASYNC_FAST && rowBase + ROWS <= seqLen) {
            // FULL-TILE FAST PATH (the common case on interior tiles): no
            // per-group bounds predicate, no safeRow select — and the src
            // address becomes base + compile-time stride (idx = g*THREADS*COPY_E
            // + tid*COPY_E), which ptxas folds into the LDGSTS immediate. The
            // ragged path below costs ISETP+SEL+IMAD per group per tile in
            // the hot loop (SASS: ISETP was 1.3/HMMA vs FA's 0.19).
            const T* base = srcPlane + (long)rowBase * HEAD_DIM;
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                const int idx = (g * THREADS + (int)threadIdx.x) * COPY_E;
                cp_async_16(dstBase + swz(idx * (uint32_t)ELEMENT_B),
                            base + idx, 16);
            }
        } else {
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                const int idx = (g * THREADS + (int)threadIdx.x) * COPY_E;
                const int r = idx / HEAD_DIM;
                const int c = idx % HEAD_DIM;
                const int row = rowBase + r;
                const bool ok = row < seqLen;
                const int safeRow = ok ? row : (seqLen > 0 ? seqLen - 1 : 0);
                cp_async_16(dstBase + swz(idx * (uint32_t)ELEMENT_B),
                            srcPlane + (long)safeRow * HEAD_DIM + c, ok ? 16 : 0);
            }
        }
    }

    // ---- quantized staging: cp.async the RAW BYTES (half the traffic) ------
    template <int GROUPS, typename T>
    FK_DEVICE_FUSE void cpasyncQuantTile(const uint32_t dstBase,
                                         const T* srcPlane, const int rowBase,
                                         const int seqLen) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const int idx = (g * THREADS + (int)threadIdx.x) * 8;
            // a row past the sequence copies 0 bytes (the zero fill), from the start of the plane, which is always a valid
            // address: one address per copy and no second row (with it the kernel of HEAD_DIM 64 needs 190 registers on
            // sm_89 instead of 168, see CONVERT_FIRST)
            const bool inside = rowBase + idx / HEAD_DIM < seqLen;
            // unswizzled byte staging: 8B per thread-group
            cp_async_8(dstBase + (uint32_t)idx, srcPlane + (inside ? (long)rowBase * HEAD_DIM + idx : 0L), inside ? 8 : 0);
        }
    }

    /* The values per token of the K and V stages of a tile, to shared memory,
       from the addresses that the stages give: one thread per value, the first
       BLOCK_KV threads those of K, the next ones those of V. A token past the
       sequence copies 0 bytes (the zero fill), from the address of the first
       token of the plane. */
    template <typename KStageIOp, typename VStageIOp>
    FK_DEVICE_FUSE void cpasyncTokenValues(const uint32_t kDst, const KStageIOp& kStage, const uint32_t vDst,
                                           const VStageIOp& vStage, const int rowBase, const int seqLen, const int bh) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int t0 = 0; t0 < 2 * BLOCK_KV; t0 += THREADS) {
            const int t = t0 + (int)threadIdx.x;
            if (t < 2 * BLOCK_KV) {
                const int r = t % BLOCK_KV;
                const bool inside = rowBase + r < seqLen;
                const Point token{ 0, inside ? rowBase + r : 0, bh };
                if (t < BLOCK_KV) {
                    if constexpr (K_VALUE_B > 0) {
                        cp_async_value<K_VALUE_B>(kDst + r * K_VALUE_B,
                                                  KStageIOp::Operation::tokenValueAt(token, kStage.params),
                                                  inside ? K_VALUE_B : 0);
                    }
                } else {
                    if constexpr (V_VALUE_B > 0) {
                        cp_async_value<V_VALUE_B>(vDst + r * V_VALUE_B,
                                                  VStageIOp::Operation::tokenValueAt(token, vStage.params),
                                                  inside ? V_VALUE_B : 0);
                    }
                }
            }
        }
    }

    /* smem bytes -> swizzled bf16 smem through the stage IOp: 8 staged bytes,
       the Point of their first element and whether their token is inside the
       sequence -> 8 bf16 (16 bytes). A stage with a value per token gets it from
       shared memory (valuesOff, one per row of the tile). */
    template <int GROUPS, typename StageIOp>
    FK_DEVICE_FUSE void stageTile(char* smemBytes, const uint32_t stageOff, const uint32_t valuesOff,
                                  const uint32_t bf16Off, const StageIOp& stage,
                                  const int rowBase, const int seqLen, const int bh) {
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const int idx = (g * THREADS + (int)threadIdx.x) * 8;
            const int r = idx / HEAD_DIM;
            const int c = idx % HEAD_DIM;
            const int row = rowBase + r;
            const uint64_t packed =
                *reinterpret_cast<const uint64_t*>(smemBytes + stageOff + idx);
            const auto input = make_tuple(packed, Point{ c, row, bh }, row < seqLen);
            uint4& output = *reinterpret_cast<uint4*>(smemBytes + bf16Off + swz(idx * (uint32_t)sizeof(__nv_bfloat16)));
            using Value = attention_mma_detail::TokenValueOf<StageIOp>;
            if constexpr (Value::BYTES > 0) {
                output = StageIOp::Operation::exec(
                    input, reinterpret_cast<const typename Value::type*>(smemBytes + valuesOff)[r]);
            } else {
                output = input | stage;
            }
        }
    }

    /* Fused S/P register tile. The fp32 scores (s) and the packed bf16x2
     * probabilities (p) used to live in SEPARATE arrays (32 + 16 regs at
     * BKV=64), but their live ranges only overlap inside softmaxTile, and
     * the pack is strictly in-place-safe: iteration mkv writes p bytes
     * [8*mkv, 8*mkv+8) while s reads touch [16*mkv, 16*mkv+16) — the write
     * head never catches the read head (only mkv==0 overlaps, and there the
     * statement order consumes s[0..1] before overwriting them). Overlaying
     * p on the first half of s saves BLOCK_KV/4 regs/thread (16 at BKV=64).
     * With DEPTH 32, p is half as large (e4m3x4 words), and iterations mkv
     * and mkv + 1 (mkv even) write p bytes [4*mkv, 4*mkv+8) after both reads. */
    template <int SPAN>
    union SPTileT {
        float    s[SPAN / MMA_N][4];   // QK^T scores / exp(s - m), fp32
        uint32_t p[SPAN / MMA_K][4];   // packed P, bf16x2 or e4m3x4 (over the start of s)
    };
    using SPTile = SPTileT<BLOCK_KV>;
    // SPLIT-S: measured ineffective everywhere it was tried (d64: allocator
    // already overlaps; d128 deep: replaced by the Q-resident DEEP schedule
    // below, which removes the pressure at the source). Machinery kept.
    static constexpr bool SPLIT_S = false;
    static constexpr int KV_SPAN = SPLIT_S ? BLOCK_KV / 2 : BLOCK_KV;
    using SPSpan = SPTileT<KV_SPAN>;

    // DEEP SCHEDULE (d128 dense bucket — the last FA-wins bucket): FA's
    // d128 kernel spends 255 regs/thread to run BQ128 with mq=2 K-fragment
    // reuse, executing 1.69x FEWER instructions than our BQ64 (ncu: 61.5M
    // vs 104M same shape). Our BQ128/NW4 spills (qReg 64 + oAcc 64 + sp 64
    // > 255). FIX AT THE SOURCE: keep Q RESIDENT in smem for the whole
    // kernel (32KB + 48KB KV bufs = 80KB/block -> 1 CTA/SM, the same
    // low-occupancy/high-ILP design point FA runs at) and STREAM Q
    // fragments per md-pair inside sMmaStream — qReg's 64 regs vanish,
    // the deep tile fits, and each K fragment still serves mq=2 mmas.
    // (DEEP_Q_SMEM and Q_RES_B are declared above with the smem sizing.)

    // The start of a score tile: every score is the start of the products' accumulators (the INIT IOp)
    template <int SPAN, typename Start>
    FK_DEVICE_FUSE void startTile(SPTileT<SPAN> (&sp)[WARP_Q / MMA_M], const Start& start) {
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq)
            #pragma unroll
            for (int i = 0; i < SPAN / MMA_N; ++i)
                #pragma unroll
                for (int e = 0; e < 4; ++e) sp[mq].s[i][e] = get<0>(start);
    }

    // One product on the registers of this thread: c = A B + c, through the product IOp
    template <typename Product>
    FK_DEVICE_FUSE void product(const Product& op, const uint32_t (&a)[4], const uint32_t* b, float (&c)[4]) {
        const float4 d = make_tuple(make_uint4(a[0], a[1], a[2], a[3]), make_uint2(b[0], b[1]),
                                    make_float4(c[0], c[1], c[2], c[3])) | op;
        c[0] = d.x;
        c[1] = d.y;
        c[2] = d.z;
        c[3] = d.w;
    }

    // ---- shared fragment loaders / mma helpers ------------------------------
    FK_DEVICE_FUSE void loadKFrags(const uint32_t base, const uint32_t kThread,
                                   uint32_t (&kReg)[BLOCK_KV / MMA_N][HEAD_DIM / MMA_K][2]) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < BLOCK_KV / MMA_N; ++mkv) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_K; md += 2) {
                uint32_t addr = base + kThread;
                addr += mkv * MMA_N * STRIDE_B;
                addr ^= md * MMA_K * ELEMENT_B;
                ldmatrix_x4(&kReg[mkv][md][0], addr);
            }
        }
    }

    FK_DEVICE_FUSE void loadVFrags(const uint32_t base, const uint32_t vThread,
                                   uint32_t (&vReg)[BLOCK_KV / MMA_K][HEAD_DIM / MMA_N][2]) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < BLOCK_KV / MMA_K; ++mkv) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_N; md += 2) {
                uint32_t addr = base + vThread;
                addr += mkv * MMA_K * STRIDE_B;
                addr ^= md * MMA_N * sizeof(__nv_bfloat16);
                ldmatrix_x4_trans(&vReg[mkv][md][0], addr);
            }
        }
    }

    /* scores + online softmax + P pack for one KV tile, through the softmax
       IOps. NO_MASK: the tile is inside the shape (the interior IOps); else
       it crosses it, and the DPP says which positions are outside: a key past
       seq_k or, causal, past the query row. */
    template <bool NO_MASK, int SPAN = BLOCK_KV>
    FK_DEVICE_FUSE void softmaxTile(SPTileT<SPAN> (&sp)[WARP_Q / MMA_M],
                                    float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                    float (&rowMax)[WARP_Q / MMA_M][2],
                                    float (&rowSum)[WARP_Q / MMA_M][2],
                                    const FlashAttentionMmaDetails& details, const Softmax& softmax,
                                    const int offKV, const int qBlockBase, const int warpId,
                                    const int laneId) {
        const auto start = NullType{} | get<SM::INIT>(softmax);
        const auto& maxOp = get<SM::MAX>(softmax);
        const auto& sumOp = get<SM::SUM>(softmax);
        const auto& rescale = get<SM::RESCALE>(softmax);
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
            const int rowA = qBlockBase + warpId * WARP_Q + mq * MMA_M + laneId / 4;
            const int rowB = rowA + 8;
            // FUSED MASK LIMIT (arithmetic-density round 3): the two outside
            // conditions (col >= seq_k, causal && col > row) collapse into
            // ONE per-row column limit hoisted out of the mkv loop:
            //   lim = causal ? min(seq_k, row+1) : seq_k;  outside = col >= lim
            // 1 ISETP per element instead of 2 ISETP + logic ops. Used only on
            // tiles that cross the shape (the NO_MASK path never reads it).
            const int limA = details.causal ? ::min(details.seqK, rowA + 1) : details.seqK;
            const int limB = details.causal ? ::min(details.seqK, rowB + 1) : details.seqK;

            #pragma unroll
            for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
                float* r = sp[mq].s[mkv];
                const int colBase = offKV + mkv * MMA_N + (laneId % 4) * 2;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col = colBase + (e & 1);
                    const int row = (e < 2) ? rowA : rowB;
                    if constexpr (NO_MASK) {
                        r[e] = make_tuple(r[e], row, col) | get<SM::SCORE>(softmax);
                    } else {
                        r[e] = make_tuple(r[e], row, col, col >= ((e < 2) ? limA : limB)) |
                               get<SM::SCORE_EDGE>(softmax);
                    }
                }
            }

            float mNew[2] = { get<3>(start), get<3>(start) };
            #pragma unroll
            for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
                const float* r = sp[mq].s[mkv];
                mNew[0] = make_tuple(mNew[0], make_tuple(r[0], r[1]) | maxOp) | maxOp;
                mNew[1] = make_tuple(mNew[1], make_tuple(r[2], r[3]) | maxOp) | maxOp;
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                mNew[half] = make_tuple(mNew[half], __shfl_xor_sync(0xFFFFFFFFu, mNew[half], 1)) | maxOp;
                mNew[half] = make_tuple(mNew[half], __shfl_xor_sync(0xFFFFFFFFu, mNew[half], 2)) | maxOp;
                mNew[half] = make_tuple(mNew[half], rowMax[mq][half]) | get<SM::ROW_MAX>(softmax);
            }

            float corr[2];
            corr[0] = make_tuple(rowMax[mq][0], mNew[0]) | get<SM::CORRECTION>(softmax);
            corr[1] = make_tuple(rowMax[mq][1], mNew[1]) | get<SM::CORRECTION>(softmax);
            // FA4-style rescale skip: at long seq most KV tiles do NOT move
            // the running max (rowMax == mNew -> corr == 1), so the
            // HEAD_DIM/MMA_N*4 rescales of oAcc are identity work. The
            // condition is uniform within each lane quad (rows are shared
            // across laneId%4 after the shfl reduction), so divergence cost
            // is one predicated branch.
            if ((make_tuple(rowMax[mq][0], mNew[0]) | get<SM::RESCALE_NEEDED>(softmax)) ||
                (make_tuple(rowMax[mq][1], mNew[1]) | get<SM::RESCALE_NEEDED>(softmax))) {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_N; ++md) {
                    oAcc[mq][md][0] = make_tuple(oAcc[mq][md][0], corr[0]) | rescale;
                    oAcc[mq][md][1] = make_tuple(oAcc[mq][md][1], corr[0]) | rescale;
                    oAcc[mq][md][2] = make_tuple(oAcc[mq][md][2], corr[1]) | rescale;
                    oAcc[mq][md][3] = make_tuple(oAcc[mq][md][3], corr[1]) | rescale;
                }
            }
            rowMax[mq][0] = mNew[0];
            rowMax[mq][1] = mNew[1];

            float lNew[2] = { get<2>(start), get<2>(start) };
            [[maybe_unused]] float previous[4];   // DEPTH 32: the probabilities of the score fragment before this one
            #pragma unroll
            for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
                // Read scores BEFORE packing: iteration mkv packs into union
                // bytes [8*mkv, 8*mkv+8) while reading s bytes
                // [16*mkv, 16*mkv+16) — the pack write head never reaches
                // unread scores (s[mkv'] for mkv' > mkv starts at byte
                // 16*mkv+16 > 8*mkv+8). Probabilities live only in `e` locals;
                // s is dead after this loop, so nothing is written back.
                const float* r = sp[mq].s[mkv];
                float e[4];
                if constexpr (NO_MASK) {
                    e[0] = make_tuple(r[0], mNew[0]) | get<SM::PROBABILITY>(softmax);
                    e[1] = make_tuple(r[1], mNew[0]) | get<SM::PROBABILITY>(softmax);
                    e[2] = make_tuple(r[2], mNew[1]) | get<SM::PROBABILITY>(softmax);
                    e[3] = make_tuple(r[3], mNew[1]) | get<SM::PROBABILITY>(softmax);
                } else {
                    e[0] = make_tuple(r[0], mNew[0]) | get<SM::PROBABILITY_EDGE>(softmax);
                    e[1] = make_tuple(r[1], mNew[0]) | get<SM::PROBABILITY_EDGE>(softmax);
                    e[2] = make_tuple(r[2], mNew[1]) | get<SM::PROBABILITY_EDGE>(softmax);
                    e[3] = make_tuple(r[3], mNew[1]) | get<SM::PROBABILITY_EDGE>(softmax);
                }
                lNew[0] = make_tuple(lNew[0], make_tuple(e[0], e[1]) | sumOp) | sumOp;
                lNew[1] = make_tuple(lNew[1], make_tuple(e[2], e[3]) | sumOp) | sumOp;

                // Store through the union member (NOT a reinterpret_cast'ed
                // pointer): reads (.s) and writes (.p) share the same union
                // lvalue base, so the compiler cannot reorder the pack store
                // ahead of the score loads via type-based alias analysis.
                if constexpr (MMA_K == 16) {
                    sp[mq].p[mkv / 2][(mkv % 2) * 2]     = make_tuple(e[0], e[1]) | get<SM::PACK>(softmax);
                    sp[mq].p[mkv / 2][(mkv % 2) * 2 + 1] = make_tuple(e[2], e[3]) | get<SM::PACK>(softmax);
                } else if (mkv % 2 == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) previous[i] = e[i];
                } else {
                    // DEPTH 32: one register has two keys of this score fragment and two of the previous one (see
                    // evenAndOddColumns), all of this lane
                    sp[mq].p[mkv / 4][(mkv / 2 % 2) * 2] =
                        make_tuple(previous[0], previous[1], e[0], e[1]) | get<SM::PACK>(softmax);
                    sp[mq].p[mkv / 4][(mkv / 2 % 2) * 2 + 1] =
                        make_tuple(previous[2], previous[3], e[2], e[3]) | get<SM::PACK>(softmax);
                }
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                lNew[half] = make_tuple(lNew[half], __shfl_xor_sync(0xFFFFFFFFu, lNew[half], 1)) | sumOp;
                lNew[half] = make_tuple(lNew[half], __shfl_xor_sync(0xFFFFFFFFu, lNew[half], 2)) | sumOp;
                rowSum[mq][half] = make_tuple(make_tuple(rowSum[mq][half], corr[half]) | rescale, lNew[half]) | sumOp;
            }
        }
    }

    template <typename Product>
    FK_DEVICE_FUSE void sMma(const uint32_t (&qReg)[WARP_Q / MMA_M][HEAD_DIM / MMA_K][4],
                             const uint32_t (&kReg)[BLOCK_KV / MMA_N][HEAD_DIM / MMA_K][2],
                             SPTile (&sp)[WARP_Q / MMA_M], const Product& qk) {
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq)
            #pragma unroll
            for (int mkv = 0; mkv < BLOCK_KV / MMA_N; ++mkv)
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_K; ++md)
                    product(qk, qReg[mq][md], kReg[mkv][md], sp[mq].s[mkv]);
    }

    /* REGISTER-PRESSURE-FUSED QK^T: stream K fragments from smem with
     * ldmatrix.x4 immediately before their mma instead of staging the whole
     * tile (kReg was 64 regs/thread live across the loop -> now 4). ncu
     * showed 154 regs/thread capped occupancy at 3 blocks/SM; this fusion
     * (+V below, +3 smem bufs) unlocks the 4th block.
     * SPAN/tokOff: split-S processes the smem tile in KV_SPAN-token spans.
     * BY_ROWS: a warp barrier before every row of fragments. The compiler moves
     * the ldmatrix of the whole tile before its first product wherever it can,
     * and then the fragments are live together again; it moves none across the
     * barrier. */
    template <int SPAN = BLOCK_KV, bool BY_ROWS = false, typename Product>
    FK_DEVICE_FUSE void sMmaStream(const uint32_t (&qReg)[WARP_Q / MMA_M][HEAD_DIM / MMA_K][4],
                                   const uint32_t base, const uint32_t kThread,
                                   SPTileT<SPAN> (&sp)[WARP_Q / MMA_M], const Product& qk,
                                   const int tokOff = 0) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
            if constexpr (BY_ROWS) __syncwarp();
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_K; md += 2) {
                // identical x4 pattern to loadKFrags: one mkv row, fragments
                // for md (regs 0-1) and md+1 (regs 2-3).
                uint32_t frag[4];
                uint32_t addr = base + kThread;
                addr += (tokOff + mkv * MMA_N) * STRIDE_B;
                addr ^= md * MMA_K * sizeof(__nv_bfloat16);
                ldmatrix_x4(frag, addr);
                #pragma unroll
                for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                    product(qk, qReg[mq][md],     frag + 0, sp[mq].s[mkv]);
                    product(qk, qReg[mq][md + 1], frag + 2, sp[mq].s[mkv]);
                }
            }
        }
    }

    /* HOISTED-ADDRESS variant (arithmetic-density round): kmd[md] =
       (smemBase + kThread) ^ (md*MMA_K*2) precomputed ONCE before the kv
       loop. Valid because the XOR bits (< STRIDE_B) never overlap the
       additive offsets (bufOff / token offsets are STRIDE_B multiples, no
       carries into the XOR field). Every address is then reg + constant,
       folded into the LDSM immediate — the per-fragment LOP3+IADD chains
       disappear from the hot loop (SASS: LOP3 was 2.1/HMMA vs FA 0.086). */
    template <int SPAN = BLOCK_KV, typename Product>
    FK_DEVICE_FUSE void sMmaStreamH(const uint32_t (&qReg)[WARP_Q / MMA_M][HEAD_DIM / MMA_K][4],
                                    const uint32_t bufOff,
                                    const uint32_t (&kmd)[HEAD_DIM / MMA_K],
                                    SPTileT<SPAN> (&sp)[WARP_Q / MMA_M], const Product& qk,
                                    const int tokOff = 0) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_K; md += 2) {
                uint32_t frag[4];
                ldmatrix_x4(frag, kmd[md] + bufOff
                                  + (tokOff + mkv * MMA_N) * STRIDE_B);
                #pragma unroll
                for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                    product(qk, qReg[mq][md],     frag + 0, sp[mq].s[mkv]);
                    product(qk, qReg[mq][md + 1], frag + 2, sp[mq].s[mkv]);
                }
            }
        }
    }

    /* DEEP-Q QK^T: BOTH operands streamed from smem (Q resident at smem[0],
       K in the cp.async buffer). Loop order keeps the K fragment in regs
       across all WARP_Q/MMA_M row-blocks (mq=2 at BQ128/NW4 — each ldmatrix
       feeds 2 mmas, FA's instruction-efficiency trick) while Q fragments
       stream per (mq, md-pair) — qReg's 64 regs/thread never exist. */
    template <typename Product>
    FK_DEVICE_FUSE void sMmaStreamDeepQ(const uint32_t qBase, const uint32_t qThread,
                                        const uint32_t kBase, const uint32_t kThread,
                                        SPTile (&sp)[WARP_Q / MMA_M], const Product& qk) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < BLOCK_KV / MMA_N; ++mkv) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_K; md += 2) {
                uint32_t kFrag[4];
                uint32_t kAddr = kBase + kThread;
                kAddr += mkv * MMA_N * STRIDE_B;
                kAddr ^= md * MMA_K * sizeof(__nv_bfloat16);
                ldmatrix_x4(kFrag, kAddr);
                #pragma unroll
                for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                    uint32_t qFrag[4], qFrag2[4];
                    uint32_t qAddr = qBase + qThread;
                    qAddr += mq * MMA_M * STRIDE_B;
                    ldmatrix_x4(qFrag,  qAddr ^ (md       * MMA_K * (int)sizeof(__nv_bfloat16)));
                    ldmatrix_x4(qFrag2, qAddr ^ ((md + 1) * MMA_K * (int)sizeof(__nv_bfloat16)));
                    product(qk, qFrag,  kFrag + 0, sp[mq].s[mkv]);
                    product(qk, qFrag2, kFrag + 2, sp[mq].s[mkv]);
                }
            }
        }
    }

    /* DUAL-REUSE QK^T (bucket-C, SASS-derived — see DUAL_Q_SMEM above):
       Q resident in smem, loop TRANSPOSED vs sMmaStreamDeepQ: md-pair OUTER,
       mkv INNER. Each Q fragment pair is loaded once per md-pair and serves
       all SPAN/MMA_N columns; each K fragment serves mq row-blocks.
       ADDRESSING: the swizzle XOR (^ md*32, bits 5-7) commutes with the
       additive tile offsets that follow it (mq*MMA_M*STRIDE_B, kBuf
       multiples of KV_BUF_B, token offsets multiples of STRIDE_B — all
       multiples of 256, no carries into bits 5-7). Callers precompute
       qmd[md] = (qBase + qThread) ^ (md*32) and kmd[md] = (smemBase +
       kThread) ^ (md*32) ONCE outside the kv loop; every address below is
       then reg + compile-time constant, which ptxas folds into the LDSM
       offset field — zero LOP3/IADD in the hot loop (the SASS histogram
       showed LOP3 at 1.06/HMMA vs FA's 0.086 before this). */
    template <int SPAN = BLOCK_KV, typename Product>
    FK_DEVICE_FUSE void sMmaStreamDualQ(const uint32_t kBufOff,
                                        const uint32_t (&qmd)[HEAD_DIM / MMA_K],
                                        const uint32_t (&kmd)[HEAD_DIM / MMA_K],
                                        SPTileT<SPAN> (&sp)[WARP_Q / MMA_M], const Product& qk,
                                        const int tokOff = 0) {
        using namespace attention_mma_detail;
        // K-fragment register double-buffer: at 1 CTA/SM (this schedule's
        // occupancy point, same as FA's) there is no second warp to hide
        // LDSM->HMMA latency, so the NEXT fragment's ldmatrix must issue
        // BEFORE the current mmas (CUTLASS mainloop discipline).
        #pragma unroll
        for (int md = 0; md < HEAD_DIM / MMA_K; md += 2) {
            uint32_t qFrag[WARP_Q / MMA_M][2][4];
            #pragma unroll
            for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                const uint32_t rowOff = mq * MMA_M * STRIDE_B;
                ldmatrix_x4(qFrag[mq][0], qmd[md]     + rowOff);
                ldmatrix_x4(qFrag[mq][1], qmd[md + 1] + rowOff);
            }
            uint32_t kFrag[2][4];
            ldmatrix_x4(kFrag[0], kmd[md] + kBufOff + tokOff * STRIDE_B);
            #pragma unroll
            for (int mkv = 0; mkv < SPAN / MMA_N; ++mkv) {
                if (mkv + 1 < SPAN / MMA_N) {
                    ldmatrix_x4(kFrag[(mkv + 1) & 1],
                                kmd[md] + kBufOff
                                + (tokOff + (mkv + 1) * MMA_N) * STRIDE_B);
                }
                const uint32_t (&kf)[4] = kFrag[mkv & 1];
                #pragma unroll
                for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                    product(qk, qFrag[mq][0], kf + 0, sp[mq].s[mkv]);
                    product(qk, qFrag[mq][1], kf + 2, sp[mq].s[mkv]);
                }
            }
        }
    }

    /* P·V with the same fragment double-buffer discipline (dual schedule
       runs at 1 CTA/SM: V fragment ldmatrix must lead its mmas). */
    template <int SPAN = BLOCK_KV, typename Product>
    FK_DEVICE_FUSE void pvMmaStreamDual(const SPTileT<SPAN> (&sp)[WARP_Q / MMA_M],
                                        const uint32_t base, const uint32_t vThread,
                                        float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                        const Product& pv, const int tokOff = 0) {
        using namespace attention_mma_detail;
        constexpr int MD_IT = HEAD_DIM / MMA_N / 2;
        #pragma unroll
        for (int mkv = 0; mkv < SPAN / MMA_K; ++mkv) {
            const uint32_t rowAddr = base + vThread + (tokOff + mkv * MMA_K) * STRIDE_B;
            uint32_t frag[2][4];
            ldmatrix_x4_trans(frag[0], rowAddr ^ 0u);
            #pragma unroll
            for (int mdp = 0; mdp < MD_IT; ++mdp) {
                if (mdp + 1 < MD_IT) {
                    ldmatrix_x4_trans(frag[(mdp + 1) & 1],
                                      rowAddr ^ ((mdp + 1) * 2 * MMA_N
                                                 * (uint32_t)sizeof(__nv_bfloat16)));
                }
                const uint32_t (&vf)[4] = frag[mdp & 1];
                #pragma unroll
                for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                    product(pv, sp[mq].p[mkv], vf + 0, oAcc[mq][mdp * 2]);
                    product(pv, sp[mq].p[mkv], vf + 2, oAcc[mq][mdp * 2 + 1]);
                }
            }
        }
    }

    template <typename Product>
    FK_DEVICE_FUSE void pvMma(const SPTile (&sp)[WARP_Q / MMA_M],
                              const uint32_t (&vReg)[BLOCK_KV / MMA_K][HEAD_DIM / MMA_N][2],
                              float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4], const Product& pv) {
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq)
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_N; ++md)
                #pragma unroll
                for (int mkv = 0; mkv < BLOCK_KV / MMA_K; ++mkv)
                    product(pv, sp[mq].p[mkv], vReg[mkv][md], oAcc[mq][md]);
    }

    /* DEPTH 32: the order of the keys in P·V. The 32 keys of an A and a B
       fragment can come in any order, if it is the same in both. Position
       4t + r (t = laneId % 4, r = 0..3) takes the key 2t + r % 2 + 8 (r / 2),
       and position 16 + 4t + r the key 16 further, because lane t already has
       the scores of these keys: the columns 2t and 2t + 1 of two neighbouring
       score fragments. So P needs no exchange between lanes. For V, an
       ldmatrix.x4.trans on 16-bit elements gives register i of the lane the
       keys 8i + 2t and 8i + 2t + 1, each with the columns 2g and 2g + 1
       (g = laneId / 4) of a block of 16 columns. This function puts the four
       values of the column 2g (even) and of the column 2g + 1 (odd) into the
       registers of a B fragment each. It moves bytes and changes no value.
       The column c of the output fragments md and md + 1 (md even) is then the
       column 8 md + 2c and 8 md + 2c + 1 of the output, so a lane has both
       values of its output pairs (writeOut). */
    FK_DEVICE_FUSE void evenAndOddColumns(const uint32_t (&block)[4], uint32_t (&even)[2], uint32_t (&odd)[2]) {
        using namespace attention_mma_detail;
        even[0] = selectBytes<0x6420>(block[0], block[1]);
        even[1] = selectBytes<0x6420>(block[2], block[3]);
        odd[0] = selectBytes<0x7531>(block[0], block[1]);
        odd[1] = selectBytes<0x7531>(block[2], block[3]);
    }

    // The products of one ldmatrix.x4.trans of V (frag), the output fragments md and md + 1 of every row block
    template <int SPAN, typename Product>
    FK_DEVICE_FUSE void pvProducts(const SPTileT<SPAN> (&sp)[WARP_Q / MMA_M], const uint32_t (&frag)[4],
                                   float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4], const Product& pv,
                                   const int mkv, const int md) {
        if constexpr (MMA_K == 16) {
            #pragma unroll
            for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                product(pv, sp[mq].p[mkv], frag + 0, oAcc[mq][md]);
                product(pv, sp[mq].p[mkv], frag + 2, oAcc[mq][md + 1]);
            }
        } else {
            uint32_t even[2], odd[2];
            evenAndOddColumns(frag, even, odd);
            #pragma unroll
            for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                product(pv, sp[mq].p[mkv], even, oAcc[mq][md]);
                product(pv, sp[mq].p[mkv], odd, oAcc[mq][md + 1]);
            }
        }
    }

    /* Same fusion for P·V: stream V fragments (trans ldmatrix.x4) right
     * before use. vReg was another 32-64 live regs. BY_ROWS as in sMmaStream. */
    template <int SPAN = BLOCK_KV, bool BY_ROWS = false, typename Product>
    FK_DEVICE_FUSE void pvMmaStream(const SPTileT<SPAN> (&sp)[WARP_Q / MMA_M],
                                    const uint32_t base, const uint32_t vThread,
                                    float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                    const Product& pv, const int tokOff = 0) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < SPAN / MMA_K; ++mkv) {
            if constexpr (BY_ROWS) __syncwarp();
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_N; md += 2) {
                uint32_t frag[4];
                uint32_t addr = base + vThread;
                addr += (tokOff + mkv * MMA_K) * STRIDE_B;
                addr ^= md * MMA_N * ELEMENT_B;
                ldmatrix_x4_trans(frag, addr);
                pvProducts<SPAN>(sp, frag, oAcc, pv, mkv, md);
            }
        }
    }

    /* Hoisted-address P·V (same trick as sMmaStreamH): vmd[md] =
       (smemBase + vBufOff + vThread) ^ (md*MMA_N*ELEMENT_B), precomputed once. */
    template <int SPAN = BLOCK_KV, typename Product>
    FK_DEVICE_FUSE void pvMmaStreamH(const SPTileT<SPAN> (&sp)[WARP_Q / MMA_M],
                                     const uint32_t (&vmd)[HEAD_DIM / MMA_N],
                                     float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                     const Product& pv, const int tokOff = 0) {
        using namespace attention_mma_detail;
        #pragma unroll
        for (int mkv = 0; mkv < SPAN / MMA_K; ++mkv) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_N; md += 2) {
                uint32_t frag[4];
                ldmatrix_x4_trans(frag, vmd[md]
                                        + (tokOff + mkv * MMA_K) * STRIDE_B);
                pvProducts<SPAN>(sp, frag, oAcc, pv, mkv, md);
            }
        }
    }

    /* The output: the factor of each row from its sum (the NORMALIZER IOp,
       once per row), every value with it through the FINAL IOp (the epilogue
       fused after it), then each pair of adjacent columns (2x, 2x + 1) of a
       row through the output IOp at Point{x, row, bh}. Lane (laneId%4) owns
       columns {2t, 2t+1} of each MMA_N block; rows past seq_q are not written.
       With DEPTH 32 it owns the columns {4t .. 4t+3} of each block of 16, the
       even ones in fragment md and the odd ones in md + 1 (evenAndOddColumns). */
    template <typename OutputT>
    FK_DEVICE_FUSE void writeOut(const float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                 const float (&rowSum)[WARP_Q / MMA_M][2],
                                 const FlashAttentionMmaDetails& details, const Softmax& softmax,
                                 const OutputT& output, const int qBlockBase,
                                 const int warpId, const int laneId, const int bh) {
        const auto& finalOp = get<SM::FINAL>(softmax);
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
            const int rowA = qBlockBase + warpId * WARP_Q + mq * MMA_M + laneId / 4;
            const int rowB = rowA + 8;
            const float factorA = rowSum[mq][0] | get<SM::NORMALIZER>(softmax);
            const float factorB = rowSum[mq][1] | get<SM::NORMALIZER>(softmax);
            if constexpr (MMA_K == 16) {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_N; ++md) {
                    const int pair = md * (MMA_N / 2) + laneId % 4;
                    const float* r = oAcc[mq][md];
                    if (rowA < details.seqQ) {
                        OutputT::Operation::exec(Point{ pair, rowA, bh },
                                                 make_float2(make_tuple(r[0], factorA) | finalOp,
                                                             make_tuple(r[1], factorA) | finalOp),
                                                 output);
                    }
                    if (rowB < details.seqQ) {
                        OutputT::Operation::exec(Point{ pair, rowB, bh },
                                                 make_float2(make_tuple(r[2], factorB) | finalOp,
                                                             make_tuple(r[3], factorB) | finalOp),
                                                 output);
                    }
                }
            } else {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_N; md += 2) {
                    const float* even = oAcc[mq][md];
                    const float* odd = oAcc[mq][md + 1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int pair = md * (MMA_N / 2) + (laneId % 4) * 2 + e % 2;
                        const int row = e < 2 ? rowA : rowB;
                        const float factor = e < 2 ? factorA : factorB;
                        if (row < details.seqQ) {
                            OutputT::Operation::exec(Point{ pair, row, bh },
                                                     make_float2(make_tuple(even[e], factor) | finalOp,
                                                                 make_tuple(odd[e], factor) | finalOp),
                                                     output);
                        }
                    }
                }
            }
        }
    }

    /* split-KV partial writeout: UNNORMALIZED oAcc plus per-row (m, l).
       Layout [bh, seq_q, splits, HEAD_DIM+2] — fp32. Lane (laneId%4) owns
       cols {2t, 2t+1} of each MMA_N block, rows rowA/rowB as in writeOut. */
    FK_DEVICE_FUSE void writePartial(const float (&oAcc)[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4],
                                     const float (&rowMax)[WARP_Q / MMA_M][2],
                                     const float (&rowSum)[WARP_Q / MMA_M][2],
                                     const FlashAttentionMmaDetails& details, const int qBlockBase,
                                     const int warpId, const int laneId, const int bh) {
        const int split = blockIdx.z;
        const long strideRow = (long)details.splits * (HEAD_DIM + 2);
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
            const int rowA = qBlockBase + warpId * WARP_Q + mq * MMA_M + laneId / 4;
            const int rowB = rowA + 8;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = half == 0 ? rowA : rowB;
                if (row >= details.seqQ) continue;
                float* dst = details.partial
                    + ((long)bh * details.seqQ + row) * strideRow
                    + (long)split * (HEAD_DIM + 2);
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_N; ++md) {
                    const int col = md * MMA_N + (laneId % 4) * 2;
                    dst[col]     = oAcc[mq][md][half * 2];
                    dst[col + 1] = oAcc[mq][md][half * 2 + 1];
                }
                if (laneId % 4 == 0) {
                    dst[HEAD_DIM]     = rowMax[mq][half];
                    dst[HEAD_DIM + 1] = rowSum[mq][half];
                }
            }
        }
    }

    // The execution of one q-block: the kernel of FlashAttentionMmaDPP (SPLIT_KV false, the output IOp) and of
    // FlashAttentionMmaSplitKVDPP (SPLIT_KV true, the workspace of the details; output is NullType)
    template <bool SPLIT_KV = false, typename OutputT = OutputIOp>
    static __device__ void exec(const FlashAttentionMmaDetails& details, const QIOp& qRead, const KIOp& kRead,
                                const VIOp& vRead, const Stages& stages, const Products& products,
                                const Softmax& softmax, const OutputT& output) {
        using namespace attention_mma_detail;
        extern __shared__ char smemRaw[];
        char* smemBytes = smemRaw;
        const uint32_t smemBase =
            static_cast<uint32_t>(__cvta_generic_to_shared(smemRaw));
        const auto& qk = get<FlashAttentionMmaProducts::QK>(products);
        const auto& pv = get<FlashAttentionMmaProducts::PV>(products);

        const int tid = threadIdx.x;
        const int warpId = tid / 32;
        const int laneId = tid % 32;
        const int bh = blockIdx.y;
        // CAUSAL LOAD-BALANCE: q-block i does O(i) KV tiles of work, so the
        // natural launch order puts the heaviest blocks LAST and leaves a
        // long single-block tail (ncu: achieved occupancy 10.9% vs 33%
        // theoretical on s2048 causal). GPUs schedule blocks roughly in
        // launch order -> reversing the raster for causal starts the heavy
        // blocks first and the light ones fill the tail. Dense work is
        // uniform; keep natural order (better L2 locality on K/V).
        // (A small-grid guard was tried and REVERTED: disabling the reversal
        // below 1024 blocks made bh8 s2048 WORSE, 0.82->0.76 vs FA — even at
        // ~1.4 waves the tail dominates. Reversal is unconditional.)
        const int qBlockIdx = details.causal ? (int)(gridDim.x - 1 - blockIdx.x)
                                             : (int)blockIdx.x;
        const int qBlockBase = qBlockIdx * BLOCK_Q;

        const uint32_t qThread = swz(((warpId * WARP_Q + laneId % 16) * HEAD_DIM
                                      + (laneId / 16) * COPY_E) * ELEMENT_B);
        const uint32_t kThread = swz(((laneId % 8) * HEAD_DIM
                                      + (laneId / 8) * COPY_E) * ELEMENT_B);
        // an ldmatrix.x4 of V reads 16 keys x 32 bytes with DEPTH 16, and 32 keys x 16 bytes with DEPTH 32
        const uint32_t vThread = MMA_K == 16 ? swz(((laneId % 16) * HEAD_DIM
                                                    + (laneId / 16) * COPY_E) * ELEMENT_B)
                                             : swz(laneId * HEAD_DIM * ELEMENT_B);

        // ---- Q -> smem -> registers (one-time) -----------------------------
        if constexpr (Q_STAGING == AttentionStaging::COPY) {
            const auto* qPlane = qRead.params.data + (long)bh * details.seqQ * HEAD_DIM;
            cpasyncTile<Q_GROUPS>(smemBase, qPlane, qBlockBase, details.seqQ);
            cp_async_commit();
            cp_async_wait<0>();
        } else {
            GetOutputType_t<QIOp> qStage[Q_GROUPS][8];
            prefetchTile<Q_GROUPS>(qRead, qBlockBase, details.seqQ, bh, qStage);
            storeTile<Q_GROUPS>(smemBytes, 0, qStage, get<FlashAttentionMmaStages::Q>(stages));
        }
        __syncthreads();

        uint32_t qReg[(DEEP_Q_SMEM || DUAL_Q_SMEM) ? 1 : WARP_Q / MMA_M]
                     [(DEEP_Q_SMEM || DUAL_Q_SMEM) ? 1 : HEAD_DIM / MMA_K][4];
        if constexpr (!DEEP_Q_SMEM && !DUAL_Q_SMEM) {
            #pragma unroll
            for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_K; ++md) {
                    uint32_t addr = smemBase + qThread;
                    addr += mq * MMA_M * STRIDE_B;
                    addr ^= md * MMA_K * ELEMENT_B;
                    ldmatrix_x4(qReg[mq][md], addr);
                }
            }
        }
        // DEEP_Q_SMEM: Q stays resident at smem[0..Q_RES_B); fragments are
        // streamed inside the QK^T mma loop. No qReg, no extracting sync.
        __syncthreads();

        // the accumulators start at the values of the INIT IOp
        const auto start = NullType{} | get<SM::INIT>(softmax);
        float oAcc[WARP_Q / MMA_M][HEAD_DIM / MMA_N][4];
        float rowMax[WARP_Q / MMA_M][2];
        float rowSum[WARP_Q / MMA_M][2];
        #pragma unroll
        for (int mq = 0; mq < WARP_Q / MMA_M; ++mq) {
            #pragma unroll
            for (int md = 0; md < HEAD_DIM / MMA_N; ++md)
                #pragma unroll
                for (int e = 0; e < 4; ++e) oAcc[mq][md][e] = get<1>(start);
            rowSum[mq][0] = get<2>(start);
            rowSum[mq][1] = get<2>(start);
            rowMax[mq][0] = get<3>(start);
            rowMax[mq][1] = get<3>(start);
        }

        const int kvEnd = details.causal ? ::min(details.seqK, qBlockBase + BLOCK_Q) : details.seqK;
        const int numIter = (kvEnd + BLOCK_KV - 1) / BLOCK_KV;
        // tiles fully inside [0, seq_k) AND fully below the causal diagonal
        // of every row in this block need no masking at all.
        const int firstRowOfBlock = qBlockBase;  // min row over all warps
        const auto tileNeedsMask = [&](const int offKV) {
            if (offKV + BLOCK_KV > details.seqK) return true;               // ragged
            if (details.causal && offKV + BLOCK_KV - 1 > firstRowOfBlock) return true;
            return false;
        };
        // BLOCK SPARSITY: inactive KV tiles skip loads AND math entirely.
        // commit/wait groups still run (possibly empty) to keep counting sane.
        const auto tileActive = [&](const int offKV) -> bool {
            if (offKV >= kvEnd) return false;
            if (details.sparse.mask == nullptr) return true;
            const int qb = qBlockBase / details.sparse.maskBQ;
            const int kb = offKV / details.sparse.maskBKV;
            return details.sparse.mask[((long)bh * details.sparse.nQBlocks + qb)
                                       * details.sparse.nKVBlocks + kb] != 0;
        };
        // ITERATION-RANGE TRIM: with a mask, scan this q-block's row once and
        // iterate only [itBegin, itEnd) — skipped iterations otherwise still
        // pay syncthreads + empty commit overhead (measured: a w=512 sliding
        // window at s4096 wastes ~85% of iterations without this).
        int itBegin = 0, itEnd = numIter;
        if (details.sparse.mask != nullptr) {
            const int qb = qBlockBase / details.sparse.maskBQ;
            const unsigned char* row = details.sparse.mask
                + ((long)bh * details.sparse.nQBlocks + qb) * details.sparse.nKVBlocks;
            const int tilesPerMask = details.sparse.maskBKV / BLOCK_KV;
            int first = -1, last = -1;
            for (int kb = 0; kb < details.sparse.nKVBlocks; ++kb) {
                if (row[kb]) { if (first < 0) first = kb; last = kb; }
            }
            if (first < 0) {
                itBegin = itEnd = 0;     // fully masked row -> the output of an empty row
            } else {
                itBegin = ::min(numIter, first * tilesPerMask);
                itEnd = ::min(numIter, (last + 1) * tilesPerMask);
            }
        }
        // SPLIT-KV: blockIdx.z takes an equal chunk of THIS q-block's
        // iteration range (adapts to causal: each q-block splits its own
        // numIter). Compile-time gated: the runtime-branch version kept
        // rowMax live through the epilogue in EVERY kernel and cost ~20%
        // on splits==1 shapes (d64 bh32 s2048 dense 0.88->0.70 measured).
        if constexpr (SPLIT_KV) {
            const int span = itEnd - itBegin;
            const int chunk = (span + details.splits - 1) / details.splits;
            const int s0 = itBegin + (int)blockIdx.z * chunk;
            itEnd = ::min(itEnd, s0 + chunk);
            itBegin = ::min(s0, itEnd);
        }

        if constexpr (KV_STAGING == AttentionStaging::COPY) {
            // ============= cp.async schedule (fa-5090 v5 staggering) =========
            // K double-buffered, V single-buffered; K[kv+1] is issued right
            // after the QK^T mma so it streams during softmax + PV.
            const auto* kPlane = kRead.params.data + (long)bh * details.seqK * HEAD_DIM;
            const auto* vPlane = vRead.params.data + (long)bh * details.seqK * HEAD_DIM;
            // DEEP_Q_SMEM: KV buffers live after the resident Q tile.
            const auto kBuf = [&](int i) {
                return Q_RES_B + (uint32_t)(i % 2) * KV_BUF_B; };
            const uint32_t vBufOff = Q_RES_B + 2 * KV_BUF_B;  // single V buffer

            // prefetch first in-range tile
            if (itBegin < itEnd && tileActive(itBegin * BLOCK_KV)) {
                cpasyncTile<KV_GROUPS>(smemBase + kBuf(itBegin), kPlane,
                                       itBegin * BLOCK_KV, details.seqK);
            }
            cp_async_commit();

            // Hoisted per-md swizzled base addresses (see sMmaStreamH /
            // sMmaStreamDualQ addressing notes): computed ONCE before the kv
            // loop; the hot loop then addresses with reg + constant only.
            // GATED to d128 (measured, 4-binary ABAB): d128 +1-6% (causal
            // s2048 257->272 TF); d64 BQ128 (250 regs) has no headroom for
            // the kmd/vmd arrays -> s8192 dense 369->348 TF. d64 keeps the
            // in-loop addressing.
            static constexpr bool HOIST_ADDR = HEAD_DIM == 128;
            uint32_t qmd[DUAL_Q_SMEM ? HEAD_DIM / MMA_K : 1];
            uint32_t kmd[HOIST_ADDR ? HEAD_DIM / MMA_K : 1];
            uint32_t vmd[HOIST_ADDR ? HEAD_DIM / MMA_N : 1];
            if constexpr (HOIST_ADDR) {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_K; ++md) {
                    const uint32_t x = md * MMA_K * (uint32_t)ELEMENT_B;
                    kmd[md] = (smemBase + kThread) ^ x;
                    if constexpr (DUAL_Q_SMEM) qmd[md] = (smemBase + qThread) ^ x;
                }
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_N; ++md) {
                    vmd[md] = (smemBase + vBufOff + vThread)
                              ^ (md * MMA_N * (uint32_t)ELEMENT_B);
                }
            } else if constexpr (DUAL_Q_SMEM) {
                #pragma unroll
                for (int md = 0; md < HEAD_DIM / MMA_K; ++md) {
                    qmd[md] = (smemBase + qThread)
                              ^ (md * MMA_K * (uint32_t)sizeof(__nv_bfloat16));
                }
            }

            // NOTE (round 9bis, rejected): #pragma unroll 2 on this loop was
            // measured at -9..-14% on most shapes (+2..6% on two) — the
            // bigger body blows the I-cache/sched window; reverted.
            for (int kv = itBegin; kv < itEnd; ++kv) {
                const int offKV = kv * BLOCK_KV;
                const bool act = tileActive(offKV);

                // V uses a single buffer: previous PV must be done.
                __syncthreads();
                if (act) {
                    cpasyncTile<KV_GROUPS>(smemBase + vBufOff, vPlane, offKV, details.seqK);
                }
                cp_async_commit();

                // wait K[kv] (1 group outstanding: V[kv])
                cp_async_wait<1>();
                __syncthreads();

                if constexpr (SPLIT_S) {
                    // ============== split-S: two SEQUENTIAL KV_SPAN passes ==
                    // Only ONE SPSpan (16 fp32 regs at BKV64) is live at a
                    // time: span0 runs QK^T->softmax->PV to completion before
                    // span1 starts. Safe because K[kv] is double-buffered
                    // (K[kv+1] streams into the OTHER buffer) and V[kv] is
                    // single-buffered but only overwritten after the next
                    // iteration's __syncthreads. The K[kv+1] prefetch is
                    // issued between span0's QK^T and softmax (v5 stagger);
                    // V wait happens before span0's PV, so span1 runs with
                    // both tiles resident — zero extra syncs vs the fused
                    // tile.
                    // span 0 ---------------------------------------------
                    SPSpan sp[WARP_Q / MMA_M];
                    startTile<KV_SPAN>(sp, start);
                    if (act) {
                        if constexpr (HOIST_ADDR) {
                            sMmaStreamH<KV_SPAN>(qReg, kBuf(kv), kmd, sp, qk, 0);
                        } else {
                            sMmaStream<KV_SPAN>(qReg, smemBase + kBuf(kv),
                                                kThread, sp, qk, 0);
                        }
                    }

                    // prefetch K[kv+1] (overlaps softmax + PV, v5 staggering)
                    if (kv + 1 < itEnd && tileActive(offKV + BLOCK_KV)) {
                        cpasyncTile<KV_GROUPS>(smemBase + kBuf(kv + 1), kPlane,
                                               offKV + BLOCK_KV, details.seqK);
                    }
                    cp_async_commit();

                    const bool needsMask = tileNeedsMask(offKV);
                    if (act) {
                        if (needsMask) {
                            softmaxTile<false, KV_SPAN>(sp, oAcc, rowMax, rowSum,
                                                        details, softmax, offKV, qBlockBase,
                                                        warpId, laneId);
                        } else {
                            softmaxTile<true, KV_SPAN>(sp, oAcc, rowMax, rowSum,
                                                       details, softmax, offKV, qBlockBase,
                                                       warpId, laneId);
                        }
                    }

                    // wait V[kv] (1 group outstanding: K[kv+1])
                    cp_async_wait<1>();
                    __syncthreads();

                    if (act) {
                        if constexpr (HOIST_ADDR) {
                            pvMmaStreamH<KV_SPAN>(sp, vmd, oAcc, pv, 0);
                        } else {
                            pvMmaStream<KV_SPAN>(sp, smemBase + vBufOff,
                                                 vThread, oAcc, pv, 0);
                        }
                        // span 1 ------------------------------------------
                        // reuses the same sp storage; K[kv]/V[kv] still
                        // resident (see buffer-lifetime note above).
                        startTile<KV_SPAN>(sp, start);
                        if constexpr (HOIST_ADDR) {
                            sMmaStreamH<KV_SPAN>(qReg, kBuf(kv), kmd, sp, qk, KV_SPAN);
                        } else {
                            sMmaStream<KV_SPAN>(qReg, smemBase + kBuf(kv),
                                                kThread, sp, qk, KV_SPAN);
                        }
                        if (needsMask) {
                            softmaxTile<false, KV_SPAN>(sp, oAcc, rowMax, rowSum,
                                                        details, softmax, offKV + KV_SPAN,
                                                        qBlockBase, warpId, laneId);
                        } else {
                            softmaxTile<true, KV_SPAN>(sp, oAcc, rowMax, rowSum,
                                                       details, softmax, offKV + KV_SPAN,
                                                       qBlockBase, warpId, laneId);
                        }
                        pvMmaStream<KV_SPAN>(sp, smemBase + vBufOff, vThread,
                                             oAcc, pv, KV_SPAN);
                    }
                } else {
                    SPTile sp[WARP_Q / MMA_M];
                    startTile<BLOCK_KV>(sp, start);
                    if (act) {
                        if constexpr (DUAL_Q_SMEM) {
                            // dual-reuse schedule: Q resident at smem[0],
                            // md-pair outer / mkv inner (see sMmaStreamDualQ)
                            sMmaStreamDualQ(kBuf(kv), qmd, kmd, sp, qk);
                        } else if constexpr (DEEP_Q_SMEM) {
                            // deep schedule: Q AND K streamed from smem
                            sMmaStreamDeepQ(smemBase, qThread,
                                            smemBase + kBuf(kv), kThread, sp, qk);
                        } else {
                            uint32_t kReg[BLOCK_KV / MMA_N][HEAD_DIM / MMA_K][2];
                            loadKFrags(smemBase + kBuf(kv), kThread, kReg);
                            sMma(qReg, kReg, sp, qk);
                        }
                    }

                    // prefetch K[kv+1] (overlaps softmax + PV, v5 staggering)
                    if (kv + 1 < itEnd && tileActive(offKV + BLOCK_KV)) {
                        cpasyncTile<KV_GROUPS>(smemBase + kBuf(kv + 1), kPlane,
                                               offKV + BLOCK_KV, details.seqK);
                    }
                    cp_async_commit();

                    if (act) {
                        if (tileNeedsMask(offKV)) {
                            softmaxTile<false>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                               qBlockBase, warpId, laneId);
                        } else {
                            softmaxTile<true>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                              qBlockBase, warpId, laneId);
                        }
                    }

                    // wait V[kv] (1 group outstanding: K[kv+1])
                    cp_async_wait<1>();
                    __syncthreads();

                    if (act) {
                        if constexpr (DUAL_Q_SMEM) {
                            pvMmaStreamDual(sp, smemBase + vBufOff, vThread, oAcc, pv);
                        } else if constexpr (HOIST_ADDR) {
                            // stream V frags ldmatrix->mma (no vReg staging)
                            pvMmaStreamH(sp, vmd, oAcc, pv);
                        } else {
                            pvMmaStream(sp, smemBase + vBufOff, vThread, oAcc, pv);
                        }
                    }
                }
            }
        } else if constexpr (KV_STAGING == AttentionStaging::COPY_THEN_STAGE) {
            // ====== quantised K and V: the bytes are copied two tiles ahead and converted one tile ahead ======
            // (half the global traffic of bf16). A thread converts exactly the bytes that it copied itself, so it only waits
            // for its own copies: one block barrier per tile, at its end, for the converted tile and for the buffers that the
            // products have read. Converted K and V have two buffers each, their bytes one. The values per token of the
            // stages (TokenValue) are copied with the bytes, one copy per value, so other threads read them: they have two
            // buffers, and their copies are waited for before that barrier.
            const auto* kPlane = kRead.params.data + (long)bh * details.seqK * HEAD_DIM;
            const auto* vPlane = vRead.params.data + (long)bh * details.seqK * HEAD_DIM;
            const auto& kStageOp = get<FlashAttentionMmaStages::K>(stages);
            const auto& vStageOp = get<FlashAttentionMmaStages::V>(stages);

            const auto kBuf = [](const int i) { return (uint32_t)(i % 2) * KV_BUF_B; };
            const auto vBuf = [](const int i) { return (uint32_t)(2 + i % 2) * KV_BUF_B; };
            const uint32_t kBytes = 4 * KV_BUF_B, vBytes = kBytes + KV_BUF_B / 2;

            const auto kValues = [](const int i) { return 5 * KV_BUF_B + (uint32_t)(i % 2) * TOKEN_VALUES_B; };
            const auto vValues = [&](const int i) { return kValues(i) + BLOCK_KV * K_VALUE_B; };

            const auto copyBytes = [&](const int kv, const int i) {
                cpasyncQuantTile<KV_GROUPS>(smemBase + kBytes, kPlane, kv * BLOCK_KV, details.seqK);
                cpasyncQuantTile<KV_GROUPS>(smemBase + vBytes, vPlane, kv * BLOCK_KV, details.seqK);
                if constexpr (TOKEN_VALUES_B > 0) {
                    cpasyncTokenValues(smemBase + kValues(i), kStageOp, smemBase + vValues(i), vStageOp, kv * BLOCK_KV,
                                       details.seqK, bh);
                }
                cp_async_commit();
            };
            const auto convert = [&](const int kv, const int i) {
                cp_async_wait<0>();
                stageTile<KV_GROUPS>(smemBytes, kBytes, kValues(i), kBuf(i), kStageOp, kv * BLOCK_KV,
                                     details.seqK, bh);
                stageTile<KV_GROUPS>(smemBytes, vBytes, vValues(i), vBuf(i), vStageOp, kv * BLOCK_KV,
                                     details.seqK, bh);
            };

            const auto tileBarrier = [&]() {
                if constexpr (TOKEN_VALUES_B > 0) cp_async_wait<0>();
                __syncthreads();
            };

            // The loop visits only the active tiles. i counts them: the buffers alternate with it.
            const auto activeFrom = [&](int kv) {
                while (kv < itEnd && !tileActive(kv * BLOCK_KV)) ++kv;
                return kv;
            };
            int kv = activeFrom(itBegin), next = activeFrom(kv + 1);
            if (kv < itEnd) {
                copyBytes(kv, 0);
                if constexpr (TOKEN_VALUES_B > 0) tileBarrier();
                convert(kv, 0);
            }
            if (next < itEnd) copyBytes(next, 1);
            tileBarrier();

            for (int i = 0; kv < itEnd; ++i) {
                const int offKV = kv * BLOCK_KV;
                const int afterNext = activeFrom(next + 1);
                // the next tile into the buffers of the tile before this one, and the bytes of the one after it
                const auto prepare = [&]() {
                    if (next < itEnd) convert(next, i + 1);
                    if (afterNext < itEnd) copyBytes(afterNext, i + 2);
                };
                if constexpr (CONVERT_FIRST) prepare();
                SPTile sp[WARP_Q / MMA_M];
                startTile<BLOCK_KV>(sp, start);
                sMmaStream<BLOCK_KV, CONVERT_FIRST>(qReg, smemBase + kBuf(i), kThread, sp, qk);
                if constexpr (!CONVERT_FIRST) prepare();

                if (tileNeedsMask(offKV)) {
                    softmaxTile<false>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                       qBlockBase, warpId, laneId);
                } else {
                    softmaxTile<true>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                      qBlockBase, warpId, laneId);
                }
                pvMmaStream<BLOCK_KV, CONVERT_FIRST && HEAD_DIM <= 64>(sp, smemBase + vBuf(i), vThread, oAcc, pv);
                kv = next;
                next = afterNext;
                tileBarrier();
            }
        } else {
            // ============== register-prefetch schedule (any read) ============
            const auto kBuf = [](int i) -> uint32_t { return (i % 2) * KV_BUF_B; };
            const auto vBuf = [](int i) -> uint32_t { return (2 + (i % 2)) * KV_BUF_B; };
            const auto& kStageOp = get<FlashAttentionMmaStages::K>(stages);
            const auto& vStageOp = get<FlashAttentionMmaStages::V>(stages);

            GetOutputType_t<KIOp> kPre[KV_GROUPS][8];
            GetOutputType_t<VIOp> vPre[KV_GROUPS][8];
            if (itBegin < itEnd) {
                prefetchTile<KV_GROUPS>(kRead, itBegin * BLOCK_KV, details.seqK, bh, kPre);
                prefetchTile<KV_GROUPS>(vRead, itBegin * BLOCK_KV, details.seqK, bh, vPre);
                storeTile<KV_GROUPS>(smemBytes, kBuf(itBegin), kPre, kStageOp);
                storeTile<KV_GROUPS>(smemBytes, vBuf(itBegin), vPre, vStageOp);
            }
            __syncthreads();

            for (int kv = itBegin; kv < itEnd; ++kv) {
                const int offKV = kv * BLOCK_KV;
                const bool act = tileActive(offKV);
                const bool nextAct = (kv + 1) < itEnd && tileActive(offKV + BLOCK_KV);
                if (nextAct) {
                    prefetchTile<KV_GROUPS>(kRead, offKV + BLOCK_KV, details.seqK, bh, kPre);
                    prefetchTile<KV_GROUPS>(vRead, offKV + BLOCK_KV, details.seqK, bh, vPre);
                }

                if (act) {
                    uint32_t kReg[BLOCK_KV / MMA_N][HEAD_DIM / MMA_K][2];
                    loadKFrags(smemBase + kBuf(kv), kThread, kReg);

                    SPTile sp[WARP_Q / MMA_M];
                    startTile<BLOCK_KV>(sp, start);
                    sMma(qReg, kReg, sp, qk);

                    if (tileNeedsMask(offKV)) {
                        softmaxTile<false>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                           qBlockBase, warpId, laneId);
                    } else {
                        softmaxTile<true>(sp, oAcc, rowMax, rowSum, details, softmax, offKV,
                                          qBlockBase, warpId, laneId);
                    }

                    uint32_t vReg[BLOCK_KV / MMA_K][HEAD_DIM / MMA_N][2];
                    loadVFrags(smemBase + vBuf(kv), vThread, vReg);
                    pvMma(sp, vReg, oAcc, pv);
                }

                if (nextAct) {
                    storeTile<KV_GROUPS>(smemBytes, kBuf(kv + 1), kPre, kStageOp);
                    storeTile<KV_GROUPS>(smemBytes, vBuf(kv + 1), vPre, vStageOp);
                }
                __syncthreads();
            }
        }

        if constexpr (SPLIT_KV) {
            writePartial(oAcc, rowMax, rowSum, details, qBlockBase, warpId, laneId, bh);
        } else {
            writeOut(oAcc, rowSum, details, softmax, output, qBlockBase, warpId, laneId, bh);
        }
    }
};

/* FlashAttentionSplitCombineDPP: the split-KV combine. One block of 32 x 4
   threads per (bh, 4 rows); exact online-softmax merge of `splits`
   unnormalized partials, then the epilogue, as on the unsplit path.
   LOG2D: the partials' row maxima are in the log2 domain (2^x) when the
   producer ran log2-domain softmax, e^x otherwise; the split DPP's
   CombineDPP pairs them. */
template <ParArch PA, typename OT, int HEAD_DIM, bool LOG2D,
          typename EpilogueIOp = AttentionIdentityEpilogue>
struct FlashAttentionSplitCombineDPP;

template <typename OT, int HEAD_DIM, bool LOG2D, typename EpilogueIOp>
struct FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp> {
private:
    using SelfType = FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp>;
public:
    FK_STATIC_STRUCT(FlashAttentionSplitCombineDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    static_assert(HEAD_DIM % 32 == 0, "HEAD_DIM must be a multiple of 32");

    struct Params {
        const float* partial;    // [bh, seq_q, splits, HEAD_DIM+2], fp32
        OT* o;                   // (batch*heads, seq_q, HEAD_DIM) output
        int seq_q;
        int splits;
        EpilogueIOp epilogue;    // fused IOp chain on the output (pre-write)
    };

    static __device__ __forceinline__ void exec(const Params& p) {
        // the parameters of the combine kernel this DPP replaces, which were
        // __restrict__: the partials and the output do not alias
        const float* __restrict__ partial = p.partial;
        OT* __restrict__ o = p.o;
        const int seqQ = p.seq_q;
        const int splits = p.splits;
        const int bh = blockIdx.y;
        const int row = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= seqQ) return;
        const float* base = partial
            + ((long)bh * seqQ + row) * (long)splits * (HEAD_DIM + 2);
        // global max over splits (uniform across the row's threads)
        float gm = -FLT_MAX;
        for (int s = 0; s < splits; ++s)
            gm = fmaxf(gm, base[s * (HEAD_DIM + 2) + HEAD_DIM]);
        // each thread owns HEAD_DIM/32 columns
        float acc[HEAD_DIM / 32] = {};
        float l = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float* ps = base + s * (HEAD_DIM + 2);
            const float m = ps[HEAD_DIM];
            if (m == -FLT_MAX) continue;            // empty chunk
            const float w = LOG2D ? exp2f(m - gm) : __expf(m - gm);
            l += ps[HEAD_DIM + 1] * w;
            #pragma unroll
            for (int c = 0; c < HEAD_DIM / 32; ++c)
                acc[c] += ps[threadIdx.x + c * 32] * w;
        }
        const float inv = l > 0.f ? 1.f / l : 0.f;
        OT* dst = o + ((long)bh * seqQ + row) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < HEAD_DIM / 32; ++c) {
            // the epilogue on the merged value, as writeOut applies it on the
            // unsplit path (QA2); the identity epilogue returns the value itself
            const float r = (acc[c] * inv) | p.epilogue;
            if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
                dst[threadIdx.x + c * 32] = __float2bfloat16(r);
            } else {
                dst[threadIdx.x + c * 32] = static_cast<OT>(r);
            }
        }
    }
};

/* FlashAttentionMmaSplitKVDPP: the split-KV producer of FlashAttentionMmaDPP with the same template arguments, the
   output IOp excepted (its exec<true>). blockIdx.z takes an equal chunk of each q-block's KV range and the kernel writes
   the UNNORMALIZED partials (oAcc, m, l) to the workspace of the details, sized
   flashAttentionMmaPartialFloats(batchHeads, seqQ, splits, HEAD_DIM): the NORMALIZER and FINAL IOps of the softmax are
   not used. Products of DEPTH 32 (FP8) are not supported here: their partials would need another column order. LOG2D is
   the base of the partials' row maxima, which the softmax IOps decide (true for ScaledRowMax and Exp2Difference): the
   combine that merges the partials into the output is FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM,
   LOG2D, EpilogueIOp> (CombineDPP<OT, EpilogueIOp>). For under-filled grids (bh * numQ well under one resident wave),
   as flashAttentionMmaSplits decides. */
template <ParArch PA, int HEAD_DIM, bool LOG2D, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING,
          typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          int BLOCK_Q = (HEAD_DIM <= 64 ? 128 : 64), int BLOCK_KV = 32, int NUM_WARPS = 4>
struct FlashAttentionMmaSplitKVDPP;

template <int HEAD_DIM, bool LOG2D, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp,
          typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax, int BLOCK_Q, int BLOCK_KV,
          int NUM_WARPS>
struct FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, LOG2D, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp,
                                   Stages, Products, Softmax, BLOCK_Q, BLOCK_KV, NUM_WARPS> {
private:
    using SelfType = FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, LOG2D, Q_STAGING, KV_STAGING, QIOp,
                                                 KIOp, VIOp, Stages, Products, Softmax, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
public:
    FK_STATIC_STRUCT(FlashAttentionMmaSplitKVDPP, SelfType)
    using MmaDPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                        Products, Softmax, NullType, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    static_assert(MmaDPP::MMA_K == 16,
                  "FlashAttentionMmaSplitKVDPP has no products of DEPTH 32 (FP8): only FlashAttentionMmaDPP has them");
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    static constexpr int THREADS = MmaDPP::THREADS;
    static constexpr int SMEM_BYTES = MmaDPP::SMEM_BYTES;
    static constexpr int TILE_Q = MmaDPP::TILE_Q;
    static constexpr bool LOG2_DOMAIN = LOG2D;
    // The arguments of the kernel of this DPP, launchDPP_Kernel<DPP, KernelArguments...> (for the shared-memory
    // attribute)
    using KernelArguments = TypeList<FlashAttentionMmaDetails, QIOp, KIOp, VIOp, Stages, Products, Softmax>;
    // the combine that merges this producer's partials into an OT output, with the epilogue EpilogueIOp
    template <typename OT, typename EpilogueIOp = AttentionIdentityEpilogue>
    using CombineDPP = FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp>;

    static __device__ __forceinline__ void exec(const FlashAttentionMmaDetails& details, const QIOp& qRead,
                                                const KIOp& kRead, const VIOp& vRead, const Stages& stages,
                                                const Products& products, const Softmax& softmax) {
        MmaDPP::template exec<true>(details, qRead, kRead, vRead, stages, products, softmax, NullType{});
    }
};

namespace attention_mma_detail {
// The kernel of DPP, launchDPP_Kernel<DPP, Args...>. The cast is a C style one, to the parameter types with their const,
// as ReduceDPP takes the address of its kernel: g++ does not find the kernel through any other conversion
template <typename DPP, typename... Args>
inline auto kernelOf(const TypeList<Args...>&) {
    return (void (*)(const Args...))launchDPP_Kernel<DPP, Args...>;
}

template <typename DPP, typename... Args>
inline void setDynamicSharedMemory(const TypeList<Args...>& arguments) {
    // the kernel of DPP needs more than the default 48 KB of dynamic shared
    // memory: allow it (this launches nothing)
    if constexpr (DPP::SMEM_BYTES > 48000) {
        gpuErrchk(cudaFuncSetAttribute(kernelOf<DPP>(arguments),
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       DPP::SMEM_BYTES));
    }
}

// The blocks of the kernel of DPP that one multiprocessor of the current device holds
template <typename DPP, typename... Args>
inline int blocksPerMultiprocessor(const TypeList<Args...>& arguments) {
    int bpm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, kernelOf<DPP>(arguments), DPP::THREADS, DPP::SMEM_BYTES);
    return bpm;
}

// What the executors check of a read whose bytes a COPY staging copies: (batchHeads, seq, HEAD_DIM), contiguous
template <int HEAD_DIM, typename ReadIOp>
inline void checkCopiedRead(const ReadIOp& read, const int batchHeads, const int seq, const char* dpp) {
    using T = typename ReadIOp::Operation::ReadDataType;
    const auto& dims = read.params.dims;
    executor_detail::requireArguments(dims.width == static_cast<uint>(HEAD_DIM) &&
                                      dims.pitch == static_cast<uint>(HEAD_DIM * sizeof(T)) &&
                                      dims.height == static_cast<uint>(seq) &&
                                      dims.planes >= static_cast<uint>(batchHeads) && dims.color_planes == 1,
                                      dpp, "a read whose bytes are copied is not (batchHeads, seq, HEAD_DIM) and "
                                           "contiguous");
}

template <AttentionStaging STAGING, int HEAD_DIM, typename ReadIOp>
inline void checkRead(const ReadIOp& read, const int batchHeads, const int seq, const char* dpp) {
    if constexpr (STAGING != AttentionStaging::REGISTERS) {
        checkCopiedRead<HEAD_DIM>(read, batchHeads, seq, dpp);
    }
}
} // namespace attention_mma_detail

/* The tiles of the automatic choice: the executor of the short FlashAttentionMmaDPP takes them from here at run time, and
 * a caller can name the full type with them (its executor, and the one of the split, take the tiles from the type).
 * attention_mma_detail::AutomaticTiles lists, as types, all the tiles that this function can return with 4 warps: change
 * both together. K and V copied without a stage (KV_STAGING COPY, cp.async streaming)
 * prefer BQ64/BKV64
 * (deep cp.async overlap; with the S/P union d128 fits at 174 regs and BKV64
 * beats BKV32 by ~13%), the staged and register schedules BQ128/BKV32 at HEAD_DIM <= 64
 * and BQ64/BKV32 above (register headroom). The COPY choice is
 * REGIME-DEPENDENT. Swept exhaustively with REAL data (benchmarks/
 * sweep_tiles.cu, bh in {8,32,64} x s in {2048,4096,8192} x {causal,dense},
 * RTX PRO 6000):
 *  d64 dense:  BQ128 (WARP_Q=32 -> mq=2, two independent mma chains; kernel is
 *              ILP-limited) once the grid stays saturated: bh*seqQ >= 64K.
 *              Below that BQ64's extra blocks win.
 *  d64 causal: effective work is halved -> BQ128 only at seqQ>=8192, or
 *              seqQ>=4096 when bh>=64 (reversed raster keeps balance).
 *              ROUND-8 RESWEEP (spikes/resweep_r8.cu + guard_r8.cu, post
 *              density rounds): mid-range CAUSAL prefers a WIDER KV tile —
 *              BQ64/BKV128 amortizes the per-tile softmax bookkeeping over 2x
 *              the columns (bh8 s4096 +33%, bh8 s1024 +29%, bh32 s4096 +7%;
 *              only bh32 s512 regresses -3.5%). Dense keeps BQ64/BKV64 (BKV128
 *              measured slower on every dense shape).
 *  d128:       ROUND-8 RESWEEP: the old NW8 rule (bh*seqQ>=256K -> BQ128/
 *              BKV64/NW8) went STALE after the density rounds — BQ64/BKV64 now
 *              beats it on every swept shape below s16384 (bh64 s4096: 341 vs
 *              321 TF; bh32 s8192 causal: 326 vs 300). The deep-wide tile
 *              BQ128/BKV128/NW8 (96KB smem, 1 CTA/SM) wins only at s>=16384
 *              where per-CTA work is huge (bh32 dense 337 vs 311; bh32 causal
 *              322 vs 300); s8192 is parity (+-1%). Rule: seqQ >= 16384 ->
 *              BQ128/BKV128/NW8; else plain BQ64/BKV64.
 * Block-sparse masks fix their own tile granularity: a tile is chosen only
 * when the mask granularity divides it (sliding-window masks at s8192 DO want
 * the BQ128 pick: 1.11x vs 1.01x). numWarps is returned as given, except for
 * the BQ128/BKV128 pick (8 warps).
 * DEPTH is the one of the products. DEPTH 32 (FP8; COPY only) was swept on an
 * RTX 5050 with e4m3 inputs, D 64 and 128, bh * S = 262144, dense and causal:
 * BQ64 with 4 warps beat BQ128 at every length tried (512, 2048, 8192). Between
 * BKV64 and BKV128, over S 512 to 8192, BKV128 wins dense at D 64, dense at
 * S >= 2048 for D 128, and causal at S >= 4096; BKV64 wins elsewhere. HEAD_DIM
 * above 128 was not swept and takes BKV64.
 * COPY_THEN_STAGE (quantised K and V) has BKV32: K and V in two buffers each and their bytes leave room for two blocks per
 * SM with HEAD_DIM 128, and BKV64 for one. BQ128 with HEAD_DIM 64. HEAD_DIM 128, measured with e4m3 and int8, S 512 to
 * 8192: BQ128 converts each KV tile for twice the rows; dense calls with BQ64 take 1.10 to 1.13 of its time on an RTX 5050
 * and 0.97 to 1.04 on an RTX 4090. Causal calls have half the blocks with BQ128, each with twice the work: 1.05 to 1.09 of
 * the time of BQ64 on the RTX 4090, 0.90 to 1.02 on the RTX 5050. A dense call whose rows fill an odd number of blocks of
 * 64 computes half a block of nothing with BQ128: 1 to 64 rows (a decode step) take 1.6 to 1.8 of the time of BQ64 on both
 * GPUs, 129 to 192 rows 1.31 to 1.36 and 1.18, 2,112 rows 1.03 on the RTX 4090. So BQ128 for dense calls with an even
 * number of blocks of 64 rows, and BQ64 for the others, for causal calls and with a block-sparse mask. Other HEAD_DIMs were
 * not measured and keep BQ64. */
struct FlashAttentionMmaTiles {
    int blockQ;
    int blockKV;
    int numWarps;
};

template <int HEAD_DIM, AttentionStaging KV_STAGING, int DEPTH = 16>
inline FlashAttentionMmaTiles flashAttentionMmaTiles(const int batchHeads, const int seqQ, const bool causal,
                                                     const BlockSparsity& sparse = {}, const int numWarps = 4) {
    if constexpr (KV_STAGING == AttentionStaging::COPY) {
        const auto maskFits = [&](const int bq, const int bkv) {
            return sparse.mask == nullptr ||
                   (sparse.maskBQ % bq == 0 && sparse.maskBKV % bkv == 0);
        };
        if constexpr (DEPTH == 32) {
            const bool wantBKV128 = HEAD_DIM <= 128 && (causal ? seqQ >= 4096 : HEAD_DIM <= 64 || seqQ >= 2048);
            return { 64, wantBKV128 && maskFits(64, 128) ? 128 : 64, numWarps };
        } else if constexpr (HEAD_DIM <= 64) {
            const bool wantBQ128 =
                causal ? (seqQ >= 8192 || (seqQ >= 4096 && batchHeads >= 64))
                       : ((long)batchHeads * seqQ >= 65536);
            if (wantBQ128 && maskFits(128, 64)) {
                return { 128, 64, numWarps };
            }
            if (causal && seqQ >= 1024 && maskFits(64, 128)) {
                return { 64, 128, numWarps };
            }
        } else if constexpr (HEAD_DIM == 128) {
            if (seqQ >= 16384 && maskFits(128, 128)) {
                return { 128, 128, 8 };
            }
        }
        return { 64, 64, numWarps };
    } else {
        (void)batchHeads;
        const bool dense = !causal && sparse.mask == nullptr;
        const bool full = (seqQ + 63) / 64 % 2 == 0;   // BQ128 has no more rows than BQ64
        const bool wide = KV_STAGING == AttentionStaging::COPY_THEN_STAGE && HEAD_DIM == 128 && dense && full;
        return { HEAD_DIM <= 64 || wide ? 128 : 64, 32, numWarps };
    }
}

namespace attention_mma_detail {
template <int BQ, int BKV, int NW>
struct TilesType {
    static constexpr int BLOCK_Q = BQ;
    static constexpr int BLOCK_KV = BKV;
    static constexpr int NUM_WARPS = NW;
};

// All the tiles that flashAttentionMmaTiles<HEAD_DIM, KV_STAGING, DEPTH> can return (with 4 warps given), as types
template <int HEAD_DIM, AttentionStaging KV_STAGING, int DEPTH>
constexpr auto automaticTiles() {
    if constexpr (KV_STAGING != AttentionStaging::COPY) {
        if constexpr (KV_STAGING == AttentionStaging::COPY_THEN_STAGE && HEAD_DIM == 128) {
            return TypeList<TilesType<128, 32, 4>, TilesType<64, 32, 4>>{};
        } else {
            return TypeList<TilesType<(HEAD_DIM <= 64 ? 128 : 64), 32, 4>>{};
        }
    } else if constexpr (DEPTH == 32 && HEAD_DIM <= 128) {
        return TypeList<TilesType<64, 128, 4>, TilesType<64, 64, 4>>{};
    } else if constexpr (DEPTH == 32) {
        return TypeList<TilesType<64, 64, 4>>{};
    } else if constexpr (HEAD_DIM <= 64) {
        return TypeList<TilesType<128, 64, 4>, TilesType<64, 128, 4>, TilesType<64, 64, 4>>{};
    } else if constexpr (HEAD_DIM == 128) {
        return TypeList<TilesType<128, 128, 8>, TilesType<64, 64, 4>>{};
    } else {
        return TypeList<TilesType<64, 64, 4>>{};
    }
}
template <int HEAD_DIM, AttentionStaging KV_STAGING, int DEPTH = 16>
using AutomaticTiles = decltype(automaticTiles<HEAD_DIM, KV_STAGING, DEPTH>());
} // namespace attention_mma_detail

/* The short FlashAttentionMmaDPP, without IOp types: its executor chooses the tiles at run time. build_details makes the
 * choice, from the details, their block sparsity and the DEPTH of the products; the executor calls it, not the user. The
 * tiles stay on the host: they are not in FlashAttentionMmaDetails, which is a parameter of the kernel. */
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, int BLOCK_Q, int BLOCK_KV, int NUM_WARPS>
struct FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void, void,
                            void, BLOCK_Q, BLOCK_KV, NUM_WARPS> {
private:
    using SelfType = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void,
                                          void, void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    static_assert(BLOCK_Q == (HEAD_DIM <= 64 ? 128 : 64) && BLOCK_KV == 32 && NUM_WARPS == 4,
                  "FlashAttentionMmaDPP without IOp types chooses its tiles: name the IOp types to name the tiles");
public:
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    static constexpr AttentionStaging STAGING_Q = Q_STAGING;
    static constexpr AttentionStaging STAGING_KV = KV_STAGING;
    FK_STATIC_STRUCT(FlashAttentionMmaDPP, SelfType)

    // Host only: the details of the kernel, and the tiles that name the full type
    struct Details {
        FlashAttentionMmaDetails kernelDetails;
        FlashAttentionMmaTiles tiles;
    };
    template <int DEPTH = 16>
    FK_HOST_STATIC Details build_details(const FlashAttentionMmaDetails& details) {
        return { details, flashAttentionMmaTiles<HEAD_DIM, KV_STAGING, DEPTH>(details.batchHeads, details.seqQ,
                                                                              details.causal, details.sparse) };
    }
};

/* The split-KV decision for the MmaDPP the caller has chosen, a full type (the short one does not split):
 * 1 = no split (executeOperations<MmaDPP>),
 * more = executeOperations<FlashAttentionMmaSplitKVDPP<same arguments>> with
 * that many splits, then its CombineDPP. Always 1 with a block-sparse mask
 * (the sparse iteration trim already reshapes the range per q-block) and with
 * products of DEPTH 32, which the split does not have.
 * SPLIT-KV FORWARD for under-saturated grids (ncu, d128 bh8 s2048: FA launches
 * 5.45 waves via splits while we ran 0.68 — SMs idle): when numQ*bh covers
 * < ~70% of one resident wave, split the KV range. THRESHOLD (measured per
 * regime): causal benefits up to ~0.7 wave (the triangular tail leaves SMs
 * idle even at 0.68 wave: d128 bh8 s2048 causal 0.76->0.94 with splits); dense
 * only below ~0.45 wave (at 0.68 wave the fp32 partial traffic costs more than
 * the idle SMs: d64 bh32 s2048 dense 0.88->0.71 when split at 0.68 wave). The
 * resident wave (blocks per SM of MmaDPP's kernel x SMs of the current
 * device) is measured once per MmaDPP type. */
template <typename MmaDPP>
inline int flashAttentionMmaSplits(const int batchHeads, const int seqQ, const int seqK, const bool causal,
                                   const BlockSparsity& sparse = {}) {
    if (sparse.mask != nullptr || MmaDPP::MMA_K == 32) {
        return 1;
    }
    static const int wave = [] {
        // once per MmaDPP type, before the occupancy query: the executor sets the attribute again before each launch
        attention_mma_detail::setDynamicSharedMemory<MmaDPP>(typename MmaDPP::KernelArguments{});
        const int bpm = attention_mma_detail::blocksPerMultiprocessor<MmaDPP>(typename MmaDPP::KernelArguments{});
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return (bpm > 0 ? bpm : 1) * sms;
    }();
    const int numQ = (seqQ + MmaDPP::TILE_Q - 1) / MmaDPP::TILE_Q;
    const long gridBlocks = (long)numQ * batchHeads;
    // average KV iterations per q-block (causal averages ~half the row)
    const int avgIter = ::max(1, (int)(((long)(causal ? seqK / 2 : seqK)) / MmaDPP::TILE_KV));
    const long num = gridBlocks * 10;
    const bool under = causal ? (num < (long)wave * 7)
                              : (num < (long)wave * 9 / 2);
    int splits = 1;
    if (under && avgIter >= 8) {
        const int bySat  = (int)((wave + gridBlocks - 1) / gridBlocks);
        const int byWork = avgIter / 4;   // keep >=4 KV tiles per chunk
        splits = ::min(::min(bySat, byWork), 16);
        splits = ::max(splits, 1);
    }
    return splits;
}

// The floats of the partial buffer of FlashAttentionMmaSplitKVDPP: [bh, seq_q, splits, HEAD_DIM+2]
inline size_t flashAttentionMmaPartialFloats(const int batchHeads, const int seqQ, const int splits,
                                             const int headDim) {
    return (size_t)batchHeads * seqQ * splits * (headDim + 2);
}

/* The executor of the full FlashAttentionMmaDPP, one kernel and no split (the tiles and the warps come from the type;
 * flashAttentionMmaTiles and flashAttentionMmaSplits give the automatic choice; the executor of the short type, below,
 * makes the choice of the tiles and calls this one):
 *   executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp,
 *                                          Stages, Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>>(
 *       stream, details, q, k, v, stages, products, softmax, output)
 * The IOps are checked at compile time (attention_mma_detail::iopsAreValid, reportIOps). A copied read that is not
 * (batchHeads, seq, HEAD_DIM) and contiguous, an output with fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows
 * and planes, a block-sparse mask whose granularity is not a multiple of the tiles, or a split workspace in the details
 * throw std::invalid_argument. */
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp,
          typename VIOp, typename Stages, typename Products, typename Softmax, typename OutputIOp, int BLOCK_Q,
          int BLOCK_KV, int NUM_WARPS>
struct Executor<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                     Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>> {
private:
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                     Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        if constexpr (attention_mma_detail::iopsAreValid<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products,
                                                         Softmax, OutputIOp>) {
            constexpr const char* NAME = "FlashAttentionMmaDPP";
            if (details.sparse.mask != nullptr) {
                // block-sparse mask granularity must contain whole kernel tiles
                if (details.sparse.maskBQ % BLOCK_Q != 0 || details.sparse.maskBKV % BLOCK_KV != 0) {
                    throw std::invalid_argument(
                        "BlockSparsity: maskBQ/maskBKV must be multiples of the kernel "
                        "tiles (BQ=" + std::to_string(BLOCK_Q) + ", BKV=" + std::to_string(BLOCK_KV) + ")");
                }
            }
            executor_detail::requireArguments(details.partial == nullptr && details.splits == 1, NAME,
                "the details have a split workspace: it is FlashAttentionMmaSplitKVDPP's");
            attention_mma_detail::checkRead<Q_STAGING, HEAD_DIM>(q, details.batchHeads, details.seqQ, NAME);
            attention_mma_detail::checkRead<KV_STAGING, HEAD_DIM>(k, details.batchHeads, details.seqK, NAME);
            attention_mma_detail::checkRead<KV_STAGING, HEAD_DIM>(v, details.batchHeads, details.seqK, NAME);
            const Point origin{ 0, 0, 0 };
            executor_detail::requireArguments(
                OutputIOp::Operation::num_elems_x(origin, output) >= static_cast<uint>(HEAD_DIM / 2) &&
                OutputIOp::Operation::num_elems_y(origin, output) >= static_cast<uint>(details.seqQ) &&
                OutputIOp::Operation::num_elems_z(origin, output) >= static_cast<uint>(details.batchHeads),
                NAME, "the output has fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows and planes");
            const int numQ = (details.seqQ + BLOCK_Q - 1) / BLOCK_Q;
            const dim3 grid(numQ, details.batchHeads, 1);
            const dim3 block(DPP::THREADS, 1, 1);
            attention_mma_detail::setDynamicSharedMemory<DPP>(typename DPP::KernelArguments{});
            launchDPP_Kernel<DPP><<<grid, block, DPP::SMEM_BYTES, stream.getCUDAStream()>>>(
                details, q, k, v, stages, products, softmax, output);
            gpuErrchk(cudaGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_mma_detail::reportIOps<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                                 OutputIOp>;
        }
    }
};

namespace attention_mma_detail {
// Executes the full type of the IOps with Tiles, if they are the chosen ones
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename Tiles, typename... IOps>
inline bool executeIfChosen(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                            const FlashAttentionMmaTiles& chosen, const IOps&... iOps) {
    if (chosen.blockQ != Tiles::BLOCK_Q || chosen.blockKV != Tiles::BLOCK_KV || chosen.numWarps != Tiles::NUM_WARPS) {
        return false;
    }
    Executor<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, IOps..., Tiles::BLOCK_Q,
                                  Tiles::BLOCK_KV, Tiles::NUM_WARPS>>::executeOperations(stream, details, iOps...);
    return true;
}

// Executes the full type of the IOps with the chosen tiles, which must be one of Tiles
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename... Tiles, typename... IOps>
inline void executeChosen(const TypeList<Tiles...>&, Stream_<ParArch::GPU_NVIDIA>& stream,
                          const FlashAttentionMmaDetails& details, const FlashAttentionMmaTiles& chosen,
                          const IOps&... iOps) {
    const bool executed =
        (executeIfChosen<HEAD_DIM, Q_STAGING, KV_STAGING, Tiles>(stream, details, chosen, iOps...) || ...);
    if (!executed) {
        throw std::logic_error("FlashAttentionMmaDPP: the chosen tiles (BQ=" + std::to_string(chosen.blockQ) + ", BKV=" +
                               std::to_string(chosen.blockKV) + ", " + std::to_string(chosen.numWarps) +
                               " warps) are not in AutomaticTiles");
    }
}
} // namespace attention_mma_detail

/* The executor of the short FlashAttentionMmaDPP, one kernel and no split:
 *   executeOperations<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM[, Q_STAGING, KV_STAGING]>>(
 *       stream, details, q, k, v, stages, products, softmax, output)
 * It chooses the tiles (build_details) and calls the executor of the full type of these IOps with them, which makes all
 * the checks and the launch. If the granularity of a block-sparse mask fits none of the tiles, the choice is 64 x 64 and
 * that executor throws std::invalid_argument. */
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, int BLOCK_Q, int BLOCK_KV, int NUM_WARPS>
struct Executor<FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void,
                                     void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>> {
private:
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void,
                                     void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
              typename OutputIOp>
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        constexpr int DEPTH = attention_mma_detail::DepthOfProducts<Products>::value;
        const typename DPP::Details chosen = DPP::template build_details<DEPTH>(details);
        attention_mma_detail::executeChosen<HEAD_DIM, Q_STAGING, KV_STAGING>(
            attention_mma_detail::AutomaticTiles<HEAD_DIM, KV_STAGING, DEPTH>{}, stream, chosen.kernelDetails, chosen.tiles,
            q, k, v, stages, products, softmax, output);
    }
};

/* The executor of FlashAttentionMmaSplitKVDPP, one kernel:
 *   executeOperations<FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, LOG2D, ...the MmaDPP's arguments
 *       without the output...>>(stream, details, q, k, v, stages, products, softmax)
 * details.partial: the caller's buffer of flashAttentionMmaPartialFloats(batchHeads, seqQ, splits, HEAD_DIM) floats;
 * then executeOperations<typename SplitDPP::template CombineDPP<OT, EpilogueIOp>>(stream, partial, o, batchHeads,
 * seqQ, splits, epilogue) writes o. No block sparsity on this path. A null partial buffer, splits < 1, a block-sparse
 * mask or a copied read that is not (batchHeads, seq, HEAD_DIM) and contiguous throw std::invalid_argument. */
template <int HEAD_DIM, bool LOG2D, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp,
          typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax, int BLOCK_Q, int BLOCK_KV,
          int NUM_WARPS>
struct Executor<FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, LOG2D, Q_STAGING, KV_STAGING, QIOp, KIOp,
                                            VIOp, Stages, Products, Softmax, BLOCK_Q, BLOCK_KV, NUM_WARPS>> {
private:
    using DPP = FlashAttentionMmaSplitKVDPP<ParArch::GPU_NVIDIA, HEAD_DIM, LOG2D, Q_STAGING, KV_STAGING, QIOp, KIOp,
                                            VIOp, Stages, Products, Softmax, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax) {
        if constexpr (attention_mma_detail::iopsAreValid<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products,
                                                         Softmax, NullType>) {
            constexpr const char* NAME = "FlashAttentionMmaSplitKVDPP";
            executor_detail::requireArguments(details.partial != nullptr && details.splits >= 1, NAME,
                "the partial buffer is null, or splits < 1");
            executor_detail::requireArguments(details.sparse.mask == nullptr, NAME,
                "the split-KV path has no block sparsity");
            attention_mma_detail::checkRead<Q_STAGING, HEAD_DIM>(q, details.batchHeads, details.seqQ, NAME);
            attention_mma_detail::checkRead<KV_STAGING, HEAD_DIM>(k, details.batchHeads, details.seqK, NAME);
            attention_mma_detail::checkRead<KV_STAGING, HEAD_DIM>(v, details.batchHeads, details.seqK, NAME);
            const int numQ = (details.seqQ + BLOCK_Q - 1) / BLOCK_Q;
            const dim3 grid(numQ, details.batchHeads, details.splits);
            const dim3 block(DPP::THREADS, 1, 1);
            attention_mma_detail::setDynamicSharedMemory<DPP>(typename DPP::KernelArguments{});
            launchDPP_Kernel<DPP><<<grid, block, DPP::SMEM_BYTES, stream.getCUDAStream()>>>(
                details, q, k, v, stages, products, softmax);
            gpuErrchk(cudaGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_mma_detail::reportIOps<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                                 NullType>;
        }
    }
};

/* The executor of FlashAttentionSplitCombineDPP, one kernel:
 *   executeOperations<FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp>>(stream,
 *       partial, o, batchHeads, seqQ, splits [, epilogue = {}])
 * (the split DPP's CombineDPP<OT, EpilogueIOp> has its LOG2D). 32 threads per row (HEAD_DIM/32 columns each),
 * 4 rows per block. A null partial buffer or splits < 1 throw std::invalid_argument. */
template <typename OT, int HEAD_DIM, bool LOG2D, typename EpilogueIOp>
struct Executor<FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp>> {
private:
    using DPP = FlashAttentionSplitCombineDPP<ParArch::GPU_NVIDIA, OT, HEAD_DIM, LOG2D, EpilogueIOp>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const float* partial, OT* o,
                                          const int batchHeads, const int seqQ, const int splits,
                                          const EpilogueIOp& epilogue = {}) {
        executor_detail::requireArguments(partial != nullptr && splits >= 1, "FlashAttentionSplitCombineDPP",
            "the partial buffer is null, or splits < 1");
        const typename DPP::Params params{ partial, o, seqQ, splits, epilogue };
        const dim3 block(32, 4, 1);
        const dim3 grid((seqQ + 3) / 4, batchHeads, 1);
        launchDPP_Kernel<DPP><<<grid, block, 0, stream.getCUDAStream()>>>(params);
        gpuErrchk(cudaGetLastError());
    }
};

} // namespace fk

#endif // defined(FK_HIP_BACKEND)

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE || defined(FK_HIP_BACKEND)

#endif // FK_ATTENTION_FLASH_ATTENTION_MMA_H
