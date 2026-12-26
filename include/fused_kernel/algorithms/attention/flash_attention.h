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

#ifndef FK_ATTENTION_FLASH_ATTENTION_H
#define FK_ATTENTION_FLASH_ATTENTION_H

/* FlashAttentionDPP: FlashAttention-2 forward as ONE cooperative DPP (one kernel), SIMT:
 *
 *   executeOperations<FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp,
 *                                       BLOCK_N, WARPS_PER_BLOCK>>(stream, details, qRead, kRead, vRead, products,
 *                                                                  softmax, output)
 *
 * The DPP does not operate on the data (Oscar's decision of 2026-12-05: a DPP does not contain code that modifies the
 * data; ReduceDPP is the model): every value it computes comes from an IOp it receives, and it keeps the thread
 * organisation (the grid, a warp per query row, the K and V tiles staged in shared memory, the lane exchanges, the
 * barriers, the loops and the causal end of a row). It recognises no IOp by its type.
 *
 * - details (FlashAttentionDetails): the batch * heads, the query and key lengths, and causal.
 * - qRead, kRead, vRead: complete reads that give float, of Q (batch * heads, seqQ, HEAD_DIM), K and V (batch * heads,
 *   seqK, HEAD_DIM) at Point{column, token, plane}. Q, K and V are read EXCLUSIVELY through them: a read fused with
 *   compute IOps (read.then(...)) or a dequantising read (Int8TokenDequantRead, Fp8TokenDequantRead) runs in-register at
 *   load time, one global read, no preprocessing kernel (the prologue).
 * - products: Tuple<QK^T product, P V product>, each Tuple<a, b, acc> -> float (MulAccumulate: acc + a * b). The P V
 *   product receives Tuple<p, v, the rescaled output>.
 * - softmax: the online softmax, one IOp per step, in the order of FlashAttentionSoftmax (init, score, row max,
 *   correction, probability, sum, rescale, normalizer, final). The sum also reduces the dot product over the lanes. An
 *   epilogue is fused after the final IOp (the epilogue fusion).
 * - output: a write (or a conversion fused with a write) of float, element x of row y of plane z at Point{x, y, z}.
 *
 * The executor checks the IOps at compile time (one static_assert names what does not connect) and the output at run
 * time (fewer than (HEAD_DIM, seqQ, batchHeads) elements, rows and planes throw std::invalid_argument).
 *
 * COMPRESSED KV CACHE (Int8TokenDequantRead / KVLayout::INT8_PER_TOKEN): K and V live in global memory as int8 with one
 * fp32 scale per token, k_int8[t][d] = round(k[t][d]/kScale[t]), kScale[t] = max|k[t]|/127, 4x smaller than fp32 (2x
 * vs fp16) + 2 floats/token; the read dequantises in-register, the cache is NEVER inflated in global memory.
 *
 * Algorithm (Dao, FlashAttention-2): never materialize S = QK^T. Each query row keeps a running (m, l, o); every KV
 * position updates them with the online-softmax rescaling. One pass over KV, O(seq) memory, fp32 accumulation.
 *
 * Mapping (SM 12x friendly - no TMEM/tcgen05, per the fa-5090 analysis, correctness-first SIMT baseline before mma.sync
 * tiling):
 *   grid.y = batch*heads; grid.x = ceil(seq_q / WARPS_PER_BLOCK)
 *   1 warp per query row; q and o live in registers spread across lanes (HEAD_DIM/32 each); dot products reduce over
 *   the lanes via __shfl_xor_sync; K/V tiles staged cooperatively in shared memory THROUGH the reads (the tiles hold the
 *   values the reads give, so a read runs exactly once per element).
 */

#include <fused_kernel/algorithms/attention/softmax.h>
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>

namespace fk {

enum class KVLayout { DENSE, INT8_PER_TOKEN };

// Identity IOp: applied when no epilogue chain is given.
struct AttentionIdentityEpilogue {
    FK_HOST_DEVICE_CNST friend float operator|(const float v,
                                               const AttentionIdentityEpilogue&) {
        return v;
    }
};

/* Int8TokenDequantRead: Read IOp for the compressed KV cache.
 * data  : (batch*heads, seq, head_dim) int8, C-contiguous
 * scales: one float per token, laid out (batch*heads * seq)
 * exec(thread) returns float(data[z][y][x]) * scales[z*seq + y].
 * Usable standalone in any FKL pipeline, and as the K/V prologue of
 * FlashAttentionDPP. Compose further preprocessing with .then(...). */
struct Int8TokenDequantReadParams {
    RawPtr<ND::_3D, int8_t> data;
    const float* scales;
};

struct Int8TokenDequantRead {
private:
    using Parent = ReadOperation<int8_t, Int8TokenDequantReadParams, float,
                                 TF::DISABLED, Int8TokenDequantRead>;
    using SelfType = Int8TokenDequantRead;
public:
    FK_STATIC_STRUCT(Int8TokenDequantRead, SelfType)
    DECLARE_READ_PARENT

    FK_HOST_DEVICE_FUSE float exec(const Point thread, const ParamsType& params) {
        const int8_t q = *PtrAccessor<ND::_3D>::cr_point(thread, params.data);
        const int seq = static_cast<int>(params.data.dims.height);
        const float sc = params.scales[(long)thread.z * seq + thread.y];
        return static_cast<float>(q) * sc;
    }

    FK_HOST_DEVICE_FUSE uint num_elems_x(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.width;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_y(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.height;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_z(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.planes;
    }
    FK_HOST_DEVICE_FUSE uint pitch(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.pitch;
    }
    FK_HOST_DEVICE_FUSE ActiveThreads getActiveThreads(const OperationDataType& opData) {
        return { num_elems_x(Point{0,0,0}, opData),
                 num_elems_y(Point{0,0,0}, opData),
                 num_elems_z(Point{0,0,0}, opData) };
    }
};

// The read of a separate conversion of a quantised K or V cache, for TransformDPP: it gives the input of the stages of
// FlashAttentionMmaDPP (TokenDequantStage), so the conversion before the attention and the one fused into it are the same
// operation. One thread reads 8 values. A row of the read is one head, its tokens one after the other, because a token
// alone has fewer threads than the narrowest block of TransformDPP:
//   executeOperations<TransformDPP<>>(stream, makeTokenBytesRead<HEAD_DIM>(kBytes, batchHeads, seq),
//                                     TokenDequantStage<T>::build({kScales, seq}), PerThreadWrite<ND::_2D, uint4>::build(
//                                     {kBf16 as uint4, {seq * HEAD_DIM / 8, batchHeads}}));
template <int HEAD_DIM>
struct TokenBytesRead {
    static_assert(HEAD_DIM % 8 == 0, "TokenBytesRead<HEAD_DIM>: HEAD_DIM must be a multiple of 8, the values of a thread");
    static_assert(sizeof(ulonglong) == 8, "TokenBytesRead: a thread reads 8 bytes");
private:
    using SelfType = TokenBytesRead<HEAD_DIM>;
    using Parent = ReadOperation<ulonglong, RawPtr<ND::_2D, ulonglong>, Tuple<uint64_t, Point, bool>, TF::DISABLED,
                                 TokenBytesRead<HEAD_DIM>>;
public:
    FK_STATIC_STRUCT(TokenBytesRead, SelfType)
    DECLARE_READ_PARENT

    // the 8 bytes, the Point of their first value (x the column, y the token, z the head), inside the sequence
    FK_HOST_DEVICE_STATIC OutputType exec(const Point thread, const ParamsType& data) {
        constexpr int THREADS_PER_TOKEN = HEAD_DIM / 8;
        return { static_cast<uint64_t>(*PtrAccessor<ND::_2D>::cr_point(thread, data)),
                 Point{ (thread.x % THREADS_PER_TOKEN) * 8, thread.x / THREADS_PER_TOKEN, thread.y }, true };
    }

    FK_HOST_DEVICE_FUSE uint num_elems_x(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.width;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_y(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.height;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_z(const Point thread, const OperationDataType& opData) {
        return 1;
    }
    FK_HOST_DEVICE_FUSE uint pitch(const Point thread, const OperationDataType& opData) {
        return opData.params.dims.pitch;
    }
    FK_HOST_DEVICE_FUSE ActiveThreads getActiveThreads(const OperationDataType& opData) {
        return { num_elems_x(Point{0,0,0}, opData), num_elems_y(Point{0,0,0}, opData), num_elems_z(Point{0,0,0}, opData) };
    }
};

// data: (batchHeads, seq, HEAD_DIM) values of one byte, contiguous and aligned to 8 bytes
template <int HEAD_DIM, typename T>
inline auto makeTokenBytesRead(const T* data, const int batchHeads, const int seq) {
    static_assert(sizeof(T) == 1, "makeTokenBytesRead: K and V have one byte per value");
    const uint width = static_cast<uint>(seq) * (HEAD_DIM / 8);
    return TokenBytesRead<HEAD_DIM>::build(RawPtr<ND::_2D, ulonglong>{
        reinterpret_cast<ulonglong*>(const_cast<T*>(data)),
        PtrDims<ND::_2D>(width, static_cast<uint>(batchHeads), width * static_cast<uint>(sizeof(ulonglong))) });
}

// ---- prologue builders ----------------------------------------------------
// Wrap a raw (batch*heads, seq, head_dim) C-contiguous pointer as the
// canonical attention Read IOp. Fuse extra preprocessing with .then(...).
template <typename T>
inline auto makeAttentionRead(const T* data, const int batchHeads,
                              const int seq, const int headDim) {
    const RawPtr<ND::_3D, T> ptr{
        const_cast<T*>(data),
        PtrDims<ND::_3D>(static_cast<uint>(headDim), static_cast<uint>(seq),
                         static_cast<uint>(batchHeads), 1,
                         static_cast<uint>(headDim * sizeof(T))) };
    return PerThreadRead<ND::_3D, T>::build(ptr);
}

// int8-per-token compressed K or V cache as a dequantizing Read IOp.
inline auto makeInt8KVRead(const int8_t* data, const float* scales,
                           const int batchHeads, const int seq,
                           const int headDim) {
    const RawPtr<ND::_3D, int8_t> ptr{
        const_cast<int8_t*>(data),
        PtrDims<ND::_3D>(static_cast<uint>(headDim), static_cast<uint>(seq),
                         static_cast<uint>(batchHeads), 1,
                         static_cast<uint>(headDim)) };
    return Int8TokenDequantRead::build(Int8TokenDequantReadParams{ ptr, scales });
}

#if defined(__NVCC__) || CLANG_HOST_DEVICE

// The run-time thread organisation of FlashAttentionDPP
struct FlashAttentionDetails {
    int batchHeads;
    int seqQ;
    int seqK;
    bool causal;
};

// The positions of the IOps in the Tuples that FlashAttentionDPP receives
struct FlashAttentionProducts {
    enum : size_t { QK, PV, SIZE };
};
struct FlashAttentionSoftmax {
    enum : size_t {
        INIT,          // NullType -> Tuple<float x 4>: the start of the products, the output, the sum, the maximum
        SCORE,         // Tuple<q . k, query row, key column> -> float: the score
        ROW_MAX,       // Tuple<running maximum, score> -> float: the new running maximum
        CORRECTION,    // Tuple<old maximum, new maximum> -> float: the factor of the output and the sum
        PROBABILITY,   // Tuple<score, maximum> -> float: the probability
        SUM,           // Tuple<float, float> -> float: the sum of the probabilities, and of the lanes' dot products
        RESCALE,       // Tuple<value, correction> -> float: the output and the sum rescaled
        NORMALIZER,    // float -> float: the factor of the outputs of the row, from its sum (once per row)
        FINAL,         // Tuple<output, factor> -> float: the normalised output (the epilogue fused after it)
        SIZE
    };
};

namespace attention_detail {
// A compute IOp (Unary, Binary or Ternary, or a fusion of them) that takes exactly In and gives exactly Out
template <typename IOp, typename In, typename Out, bool = isComputeType<IOp>>
struct ComputeTakes : std::false_type {};
template <typename IOp, typename In, typename Out>
struct ComputeTakes<IOp, In, Out, true>
    : std::bool_constant<std::is_same_v<GetInputType_t<IOp>, In> && std::is_same_v<GetOutputType_t<IOp>, Out>> {};
template <typename IOp, typename In, typename Out>
inline constexpr bool computeTakes = ComputeTakes<IOp, In, Out>::value;

template <typename IOp, bool = chainIsCompleteRead<IOp>>
struct GivesFloat : std::false_type {};
template <typename IOp>
struct GivesFloat<IOp, true> : std::bool_constant<std::is_same_v<GetOutputType_t<IOp>, float>> {};

template <typename T, size_t N>
struct IsTupleOf : std::false_type {};
template <typename... Ts, size_t N>
struct IsTupleOf<Tuple<Ts...>, N> : std::bool_constant<sizeof...(Ts) == N> {};

template <size_t I, typename T>
using ElementOf = std::decay_t<decltype(get<I>(std::declval<T>()))>;

template <typename Products, typename Softmax>
inline constexpr bool shapeIsValid = IsTupleOf<Products, FlashAttentionProducts::SIZE>::value &&
                                     IsTupleOf<Softmax, FlashAttentionSoftmax::SIZE>::value;

// The check of the IOps that the executor makes: valid is a plain bool, and the report has the static_asserts
template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp,
          bool Shape = shapeIsValid<Products, Softmax>>
struct IOpsCheck {
    static constexpr bool valid = false;
};
template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp>
struct IOpsCheck<QIOp, KIOp, VIOp, Products, Softmax, OutputIOp, true> {
    using S = FlashAttentionSoftmax;
    using F2 = Tuple<float, float>;
    template <size_t I>
    using Sm = ElementOf<I, Softmax>;
    static constexpr bool reads = GivesFloat<QIOp>::value && GivesFloat<KIOp>::value && GivesFloat<VIOp>::value;
    static constexpr bool products =
        computeTakes<ElementOf<FlashAttentionProducts::QK, Products>, Tuple<float, float, float>, float> &&
        computeTakes<ElementOf<FlashAttentionProducts::PV, Products>, Tuple<float, float, float>, float>;
    static constexpr bool init = computeTakes<Sm<S::INIT>, NullType, Tuple<float, float, float, float>>;
    static constexpr bool score = computeTakes<Sm<S::SCORE>, Tuple<float, int, int>, float>;
    static constexpr bool steps = computeTakes<Sm<S::ROW_MAX>, F2, float> && computeTakes<Sm<S::CORRECTION>, F2, float> &&
                                  computeTakes<Sm<S::PROBABILITY>, F2, float> && computeTakes<Sm<S::SUM>, F2, float> &&
                                  computeTakes<Sm<S::RESCALE>, F2, float> &&
                                  computeTakes<Sm<S::NORMALIZER>, float, float> && computeTakes<Sm<S::FINAL>, F2, float>;
    static constexpr bool output = opIs<WriteType, OutputIOp> &&
                                   std::is_same_v<typename OutputIOp::Operation::InputType, float>;
    static constexpr bool valid = reads && products && init && score && steps && output;
};

template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp,
          bool Shape = shapeIsValid<Products, Softmax>>
struct IOpsReport {
    static_assert(IsTupleOf<Products, FlashAttentionProducts::SIZE>::value,
                  "FlashAttentionDPP needs its products as a Tuple<QK^T product, P V product>");
    static_assert(IsTupleOf<Softmax, FlashAttentionSoftmax::SIZE>::value,
                  "FlashAttentionDPP needs its softmax as a Tuple of 9 IOps, in the order of FlashAttentionSoftmax");
    static constexpr bool reported = true;
};
template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp>
struct IOpsReport<QIOp, KIOp, VIOp, Products, Softmax, OutputIOp, true> {
    using Check = IOpsCheck<QIOp, KIOp, VIOp, Products, Softmax, OutputIOp>;
    static_assert(Check::reads, "FlashAttentionDPP needs complete Read or ReadBack IOps that give float for Q, K and V");
    static_assert(!Check::reads || Check::products,
                  "FlashAttentionDPP: a product IOp must take Tuple<float, float, float> (a, b, acc) and give float");
    static_assert(!Check::reads || !Check::products || Check::init,
                  "FlashAttentionDPP: the INIT IOp must take NullType and give Tuple<float, float, float, float>");
    static_assert(!Check::reads || !Check::products || !Check::init || Check::score,
                  "FlashAttentionDPP: the SCORE IOp must take Tuple<float, int, int> and give float");
    static_assert(!Check::reads || !Check::products || !Check::init || !Check::score || Check::steps,
                  "FlashAttentionDPP: a softmax step IOp must take Tuple<float, float> and give float (NORMALIZER takes "
                  "float)");
    static_assert(!Check::reads || !Check::products || !Check::init || !Check::score || !Check::steps ||
                  Check::output, "FlashAttentionDPP needs a Write IOp of float for the output");
    static constexpr bool reported = true;
};

template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp>
inline constexpr bool iopsAreValid =
    IOpsCheck<std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Products>,
              std::decay_t<Softmax>, std::decay_t<OutputIOp>>::valid;
template <typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax, typename OutputIOp>
inline constexpr bool reportIOps =
    IOpsReport<std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Products>,
               std::decay_t<Softmax>, std::decay_t<OutputIOp>>::reported;
} // namespace attention_detail

template <ParArch PA, int HEAD_DIM, typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax,
          typename OutputIOp, int BLOCK_N = 32, int WARPS_PER_BLOCK = 4>
struct FlashAttentionDPP;

template <int HEAD_DIM, typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax,
          typename OutputIOp, int BLOCK_N, int WARPS_PER_BLOCK>
struct FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp, BLOCK_N,
                         WARPS_PER_BLOCK> {
private:
    using SelfType = FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp,
                                       BLOCK_N, WARPS_PER_BLOCK>;
    using SM = FlashAttentionSoftmax;
public:
    FK_STATIC_STRUCT(FlashAttentionDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;

    static_assert(HEAD_DIM % 32 == 0, "HEAD_DIM must be a multiple of 32");
    static constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;
    static constexpr int THREADS = WARPS_PER_BLOCK * 32;

    FK_COOP_DEVICE_FUSE exec(const FlashAttentionDetails& details, const QIOp& qRead, const KIOp& kRead,
                             const VIOp& vRead, const Products& products, const Softmax& softmax,
                             const OutputIOp& output) {
        // Tiles hold the values of the reads: a read runs once per element.
        __shared__ float kTile[BLOCK_N][HEAD_DIM];
        __shared__ float vTile[BLOCK_N][HEAD_DIM];
        const auto& qk = get<FlashAttentionProducts::QK>(products);
        const auto& pv = get<FlashAttentionProducts::PV>(products);
        const auto& sumOp = get<SM::SUM>(softmax);
        const auto& rescale = get<SM::RESCALE>(softmax);

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int qIdx = blockIdx.x * WARPS_PER_BLOCK + warp;
        const int bh = blockIdx.y;
        const bool active = qIdx < details.seqQ;

        // the accumulators start at the values of the INIT IOp
        const auto start = NullType{} | get<SM::INIT>(softmax);
        float qReg[ELEMS_PER_LANE];
        float oAcc[ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            // Q PROLOGUE: read through the IOp, in-register, at load time (a warp past seq_q has no row and reads nothing)
            if (active) {
                qReg[e] = QIOp::Operation::exec(Point{ lane + 32 * e, qIdx, bh }, qRead);
            }
            oAcc[e] = get<1>(start);
        }
        float m = get<3>(start);
        float l = get<2>(start);

        const int blockMaxQ = blockIdx.x * WARPS_PER_BLOCK + WARPS_PER_BLOCK - 1;
        const int kvEnd = details.causal ? ::min(details.seqK, blockMaxQ + 1) : details.seqK;

        for (int tile = 0; tile < kvEnd; tile += BLOCK_N) {
            const int tileLen = ::min(BLOCK_N, kvEnd - tile);

            __syncthreads();
            // K/V PROLOGUES: cooperative staging reads every element of the
            // tile through the K and V IOps (dequant & friends fuse here).
            for (int idx = threadIdx.x; idx < tileLen * HEAD_DIM; idx += THREADS) {
                const int r = idx / HEAD_DIM;
                const int c = idx % HEAD_DIM;
                kTile[r][c] = KIOp::Operation::exec(Point{ c, tile + r, bh }, kRead);
                vTile[r][c] = VIOp::Operation::exec(Point{ c, tile + r, bh }, vRead);
            }
            __syncthreads();

            if (!active) { continue; }

            for (int j = 0; j < tileLen; ++j) {
                const int kvIdx = tile + j;
                if (details.causal && kvIdx > qIdx) { break; }

                // s = q . k_j: the products of the lane, then the sum over the lanes
                float partial = get<0>(start);
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    partial = make_tuple(qReg[e], kTile[j][lane + 32 * e], partial) | qk;
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    partial = make_tuple(partial, __shfl_xor_sync(0xffffffffu, partial, offset)) | sumOp;
                }
                const float s = make_tuple(partial, qIdx, kvIdx) | get<SM::SCORE>(softmax);

                const float mNew = make_tuple(m, s) | get<SM::ROW_MAX>(softmax);
                const float corr = make_tuple(m, mNew) | get<SM::CORRECTION>(softmax);
                const float pj = make_tuple(s, mNew) | get<SM::PROBABILITY>(softmax);
                l = make_tuple(make_tuple(l, corr) | rescale, pj) | sumOp;
                #pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    oAcc[e] = make_tuple(pj, vTile[j][lane + 32 * e], make_tuple(oAcc[e], corr) | rescale) | pv;
                }
                m = mNew;
            }
        }

        if (active) {
            const float factor = l | get<SM::NORMALIZER>(softmax);
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                // EPILOGUE FUSION: the final IOp (with the epilogue fused after it) runs in-register on the output,
                // then ONE global write through the output IOp.
                OutputIOp::Operation::exec(Point{ lane + 32 * e, qIdx, bh },
                                           make_tuple(oAcc[e], factor) | get<SM::FINAL>(softmax), output);
            }
        }
    }
};

// The executor of FlashAttentionDPP:
//   executeOperations<FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp,
//                                       BLOCK_N, WARPS_PER_BLOCK>>(stream, details, q, k, v, products, softmax, output)
// q, k and v are the prologue Read or ReadBack IOps (makeAttentionRead, makeInt8KVRead, ... optionally fused with
// .then(...)) that give float. One warp per query row, WARPS_PER_BLOCK rows per block. The IOps are checked at compile
// time (attention_detail::iopsAreValid, reportIOps); an output with fewer than (HEAD_DIM, seqQ, batchHeads) elements,
// rows and planes throws std::invalid_argument.
template <int HEAD_DIM, typename QIOp, typename KIOp, typename VIOp, typename Products, typename Softmax,
          typename OutputIOp, int BLOCK_N, int WARPS_PER_BLOCK>
struct Executor<FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp,
                                  BLOCK_N, WARPS_PER_BLOCK>> {
private:
    using DPP = FlashAttentionDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Products, Softmax, OutputIOp,
                                  BLOCK_N, WARPS_PER_BLOCK>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Products& products,
                                          const Softmax& softmax, const OutputIOp& output) {
        if constexpr (attention_detail::iopsAreValid<QIOp, KIOp, VIOp, Products, Softmax, OutputIOp>) {
            const Point origin{ 0, 0, 0 };
            executor_detail::requireArguments(
                OutputIOp::Operation::num_elems_x(origin, output) >= static_cast<uint>(HEAD_DIM) &&
                OutputIOp::Operation::num_elems_y(origin, output) >= static_cast<uint>(details.seqQ) &&
                OutputIOp::Operation::num_elems_z(origin, output) >= static_cast<uint>(details.batchHeads),
                "FlashAttentionDPP", "the output has fewer than (HEAD_DIM, seqQ, batchHeads) elements, rows and planes");
            const dim3 grid((details.seqQ + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, details.batchHeads, 1);
            const dim3 block(DPP::THREADS, 1, 1);
            launchDPP_Kernel<DPP><<<grid, block, 0, stream.getCUDAStream()>>>(details, q, k, v, products, softmax,
                                                                              output);
            gpuErrchk(cudaGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_detail::reportIOps<QIOp, KIOp, VIOp, Products, Softmax, OutputIOp>;
        }
    }
};

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE

// ---- host-side KV cache compression helper (reference packing) -----------
// Per-token symmetric int8: scale[t] = max|row|/127; q(x) = round(x/scale).
// Usable from tests and from frameworks that own the cache; the kernel
// dequantizes in-register (the cache is never inflated in global memory).
template <typename T>
inline void quantizeKVCacheHost(const T* dense, int8_t* q8, float* scales,
                                const int tokens, const int headDim) {
    for (int t = 0; t < tokens; ++t) {
        float mx = 0.f;
        for (int d = 0; d < headDim; ++d) {
            mx = std::max(mx, std::abs(attnToF32(dense[(long)t * headDim + d])));
        }
        const float sc = mx > 0.f ? mx / 127.f : 1.f;
        scales[t] = sc;
        for (int d = 0; d < headDim; ++d) {
            const float x = attnToF32(dense[(long)t * headDim + d]) / sc;
            q8[(long)t * headDim + d] = static_cast<int8_t>(std::nearbyint(x));
        }
    }
}

} // namespace fk

// ============================ FP8 KV CACHE ==================================
// fp8 e4m3 per-token-scaled KV cache (the FA4-sm12x / PR #2634 recipe,
// expressed as a prologue Read IOp). Same 2x-vs-bf16 memory saving as int8
// but the e4m3 grid is non-uniform (more precision near 0), which suits
// attention tails. Storage: data fp8 e4m3, one fp32 scale per token
// (scale = max|row| / 448, e4m3 max normal = 448).
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define FK_HAS_FP8 1

namespace fk {

struct Fp8TokenDequantReadParams {
    RawPtr<ND::_3D, int8_t> data;   // raw e4m3 bytes (int8_t storage)
    const float* scales;            // one fp32 scale per token
};

struct Fp8TokenDequantRead {
private:
    using Parent = ReadOperation<int8_t, Fp8TokenDequantReadParams, float,
                                 TF::DISABLED, Fp8TokenDequantRead>;
    using SelfType = Fp8TokenDequantRead;
public:
    FK_STATIC_STRUCT(Fp8TokenDequantRead, SelfType)
    DECLARE_READ_PARENT

    // NOTE: plain static (not FK_HOST_DEVICE_FUSE): fp8 conversion ops are
    // not constexpr (same trap as __shared__ in cooperative DPP exec).
    static __host__ __device__ __forceinline__
    float exec(const Point thread, const ParamsType& params) {
        const int8_t raw = *PtrAccessor<ND::_3D>::cr_point(thread, params.data);
        const int seq = static_cast<int>(params.data.dims.height);
        const float sc = params.scales[(long)thread.z * seq + thread.y];
#if defined(__CUDA_ARCH__)
        const __nv_fp8_e4m3* f8 = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        return static_cast<float>(*f8) * sc;
#else
        __nv_fp8_e4m3 f8;
        f8.__x = static_cast<__nv_fp8_storage_t>(raw);
        return static_cast<float>(f8) * sc;
#endif
    }

    FK_HOST_DEVICE_FUSE uint num_elems_x(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.width;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_y(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.height;
    }
    FK_HOST_DEVICE_FUSE uint num_elems_z(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.planes;
    }
    FK_HOST_DEVICE_FUSE uint pitch(const Point thread, const OperationDataType& opData) {
        return opData.params.data.dims.pitch;
    }
    FK_HOST_DEVICE_FUSE ActiveThreads getActiveThreads(const OperationDataType& opData) {
        return { num_elems_x(Point{0,0,0}, opData),
                 num_elems_y(Point{0,0,0}, opData),
                 num_elems_z(Point{0,0,0}, opData) };
    }
};

// fp8-per-token compressed K or V cache as a dequantizing Read IOp.
inline auto makeFp8KVRead(const void* data, const float* scales,
                          const int batchHeads, const int seq,
                          const int headDim) {
    const RawPtr<ND::_3D, int8_t> ptr{
        const_cast<int8_t*>(static_cast<const int8_t*>(data)),
        PtrDims<ND::_3D>(static_cast<uint>(headDim), static_cast<uint>(seq),
                         static_cast<uint>(batchHeads), 1,
                         static_cast<uint>(headDim)) };
    return Fp8TokenDequantRead::build(Fp8TokenDequantReadParams{ ptr, scales });
}

// host-side reference packing: scale[t] = max|row|/448 (e4m3 max normal).
template <typename T>
inline void quantizeKVCacheFp8Host(const T* dense, void* f8out, float* scales,
                                   const int tokens, const int headDim) {
    int8_t* out = static_cast<int8_t*>(f8out);
    for (int t = 0; t < tokens; ++t) {
        float mx = 0.f;
        for (int d = 0; d < headDim; ++d) {
            mx = std::max(mx, std::abs(attnToF32(dense[(long)t * headDim + d])));
        }
        const float sc = mx > 0.f ? mx / 448.f : 1.f;
        scales[t] = sc;
        for (int d = 0; d < headDim; ++d) {
            const float x = attnToF32(dense[(long)t * headDim + d]) / sc;
            const __nv_fp8_e4m3 f8(x);
            out[(long)t * headDim + d] = static_cast<int8_t>(f8.__x);
        }
    }
}

} // namespace fk

#endif // __has_include(<cuda_fp8.h>)

#endif // FK_ATTENTION_FLASH_ATTENTION_H
