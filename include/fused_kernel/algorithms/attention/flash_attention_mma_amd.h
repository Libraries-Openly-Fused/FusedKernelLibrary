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

#ifndef FK_ATTENTION_FLASH_ATTENTION_MMA_AMD_H
#define FK_ATTENTION_FLASH_ATTENTION_MMA_AMD_H

/* FlashAttentionMmaDPP<ParArch::GPU_AMD>: the forward of flash attention on the matrix instructions of RDNA4 (gfx12,
 * v_wmma 16 x 16 x 16, waves of 32 lanes). The call, its details and its IOps are those of the GPU_NVIDIA one; include
 * flash_attention_mma.h, which has their documentation. Only the thread organisation is different, and it does not operate
 * on the data either: every value comes from an IOp.
 *
 * THE PRODUCTS ARE COMPUTED TRANSPOSED: S^T = K Q^T and O^T = V^T P^T. The result of a v_wmma has 8 consecutive ROWS of one
 * column in a lane. So a lane of S^T has 8 keys of ONE query row: the maximum and the sum of a row are made inside the
 * lane, with one exchange between two lanes at the end, and the 8 probabilities of a lane, packed, are already the operand
 * of the second product. P never leaves the registers.
 *
 * - A block has BLOCK_Q query rows and NUM_WARPS waves; a wave has STRIPS strips of 16 rows, whose Q stays in registers.
 * - K and V go tile by tile (BLOCK_KV keys) through the shared memory of the block, as operands: lane l of any wave loads
 *   its 16 bytes (8 with 1-byte elements) of a fragment from address fragment * 32 + l. K is a plain load. V has to be
 *   transposed: global_load_tr transposes 8 x 8 elements between 8 lanes.
 * - Each tile has two barriers, split in signal and wait, and the work between the two does not touch the buffer that the
 *   others may still read: K is stored while the previous V is free, V while K is. The next K and V are read ahead into
 *   registers.
 * - With KV_STAGING COPY_THEN_STAGE the lanes load 8 quantised bytes of ONE token and its value (TokenValue, see
 *   TokenDequantStage), and the stage converts them once, before they go to shared memory. K is then the operand as it is; V
 *   is transposed on the way: two neighbour tokens are paired in registers, and the pairs are stored where the lanes of the
 *   second product find them.
 * - The fences are for the shared memory only: a fence on all the memory would wait for the K that is being read ahead. */

#if defined(FK_HIP_BACKEND)

namespace fk {
namespace attention_mma_detail {
// The bytes of one operand fragment of a lane, from GPU memory
template <typename Fragment>
FK_DEVICE_STATIC Fragment loadFragment(const uchar* address) {
    return *reinterpret_cast<const Fragment*>(address);
}
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define FK_ATTENTION_GFX12 1
// The same, transposed: lane l gets column l % 16 of the 8 rows of its half of the wave. For it each lane loads 8 elements,
// of the row and from the column that transposedRow and transposedColumn say: which lanes exchange elements depends on
// their size (lanes 0 to 7 with 2 bytes; 0 to 3 and 8 to 11 with 1 byte)
template <typename Fragment>
FK_DEVICE_STATIC int transposedRow(const int lane) {
    return sizeof(Fragment) == 16 ? lane & 7 : (lane & 3) + ((lane & 8) >> 1);
}
template <typename Fragment>
FK_DEVICE_STATIC int transposedColumn(const int lane) {
    return sizeof(Fragment) == 16 ? lane & 8 : (lane & 4) << 1;
}
template <typename Fragment>
FK_DEVICE_STATIC Fragment loadFragmentTransposed(const uchar* address) {
    if constexpr (sizeof(Fragment) == 16) {
        using V8s = short __attribute__((ext_vector_type(8)));
        return __builtin_bit_cast(Fragment, __builtin_amdgcn_global_load_tr_b128_v8i16(
            (__attribute__((address_space(1))) V8s*)(address)));
    } else {
        using V2i = int __attribute__((ext_vector_type(2)));
        return __builtin_bit_cast(Fragment, __builtin_amdgcn_global_load_tr_b64_v2i32(
            (__attribute__((address_space(1))) V2i*)(address)));
    }
}
// The two halves of a barrier, for what the waves of the block wrote to shared memory
FK_DEVICE_STATIC void signalBarrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier_signal(-1);
}
FK_DEVICE_STATIC void waitBarrier() {
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
// The value of the neighbour lane (0 and 1, 2 and 3, ...)
FK_DEVICE_STATIC uint32_t neighbour(const uint32_t value) {
    constexpr uint32_t LANES = 1u | 0u << 3 | 3u << 6 | 2u << 9 | 5u << 12 | 4u << 15 | 7u << 18 | 6u << 21;
    return __builtin_amdgcn_mov_dpp8(value, LANES);
}
// Stores 16 tokens of 16 elements as an operand of the second product, whose lane l has element l % 16 of the 8 tokens of
// its half. Each lane has 8 elements of one token (row: the token in the fragment; half: 0 or 8, its first element). Two
// neighbour lanes exchange 4 elements, so that each has a pair of tokens in every word
FK_DEVICE_STATIC void storeTransposed(uint4* fragment, const uint4& elements, const int row, const int half) {
    const bool odd = row & 1;
    const uint32_t own[2] = { odd ? elements.z : elements.x, odd ? elements.w : elements.y };
    const uint32_t other[2] = { neighbour(odd ? elements.x : elements.z), neighbour(odd ? elements.y : elements.w) };
    // the bytes 0 to 3 of a selector are those of the own word, 4 to 7 those of the other; the even token is the low half
    const uint32_t low = odd ? 0x01000504u : 0x05040100u, high = odd ? 0x03020706u : 0x07060302u;
    uint32_t* const to = reinterpret_cast<uint32_t*>(fragment + half + (odd ? 4 : 0) + (row & 8) * 2) + ((row & 7) >> 1);
    to[0] = __builtin_amdgcn_perm(other[0], own[0], low);
    to[4] = __builtin_amdgcn_perm(other[0], own[0], high);
    to[8] = __builtin_amdgcn_perm(other[1], own[1], low);
    to[12] = __builtin_amdgcn_perm(other[1], own[1], high);
}
// The value of the lane 16 lanes away
FK_DEVICE_STATIC float otherHalf(const float value) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, true, false));
}
#endif
} // namespace attention_mma_detail

template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp,
          typename VIOp, typename Stages, typename Products, typename Softmax, typename OutputIOp, int BLOCK_Q,
          int BLOCK_KV, int NUM_WARPS>
struct FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products,
                            Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS> {
private:
    using SelfType = FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                          Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SM = FlashAttentionMmaSoftmax;
public:
    static constexpr ParArch PAR_ARCH = ParArch::GPU_AMD;
    static constexpr int TILE_Q = BLOCK_Q;
    static constexpr int TILE_KV = BLOCK_KV;
    static constexpr int WARPS = NUM_WARPS;
    static constexpr AttentionStaging STAGING_Q = Q_STAGING;
    static constexpr AttentionStaging STAGING_KV = KV_STAGING;
    FK_STATIC_STRUCT(FlashAttentionMmaDPP, SelfType)

    static constexpr int WAVE = 32, MMA = 16, LANE_K = 8;   // the lanes, the side of a fragment, the k of a lane
    static constexpr int THREADS = NUM_WARPS * WAVE;
    static constexpr int ELEMENT_B = 32 / attention_mma_detail::DepthOfProducts<Products>::value;
    using Fragment = std::conditional_t<ELEMENT_B == 2, uint4, uint2>;   // the 8 elements of a lane
    using Accumulators = Array<float, LANE_K>;
    static constexpr int STRIPS = BLOCK_Q / (NUM_WARPS * MMA);
    static constexpr int FRAGMENTS_D = HEAD_DIM / MMA, FRAGMENTS_KV = BLOCK_KV / MMA;
    static constexpr int WAVE_FRAGMENTS = FRAGMENTS_D * FRAGMENTS_KV / NUM_WARPS;   // the fragments of a tile a wave loads
    static_assert(HEAD_DIM % 32 == 0, "HEAD_DIM must be a multiple of 32");
    static_assert(STRIPS >= 1 && BLOCK_Q % (NUM_WARPS * MMA) == 0, "BLOCK_Q must be a multiple of 16 rows per wave");
    static_assert(BLOCK_KV % MMA == 0, "BLOCK_KV must be a multiple of 16");
    static_assert(WAVE_FRAGMENTS >= 1 && FRAGMENTS_D * FRAGMENTS_KV % NUM_WARPS == 0,
                  "the waves must share the fragments of a K or V tile equally");
    static_assert(Q_STAGING == AttentionStaging::COPY && KV_STAGING != AttentionStaging::REGISTERS,
                  "FlashAttentionMmaDPP<GPU_AMD>: Q_STAGING is COPY, and KV_STAGING COPY or COPY_THEN_STAGE");
    // What the lanes load of K and V: the 8 elements of a fragment, or the 8 bytes that the stage takes and the value of
    // their token, if the stage has one
    static constexpr bool STAGE_KV = KV_STAGING == AttentionStaging::COPY_THEN_STAGE;
    static constexpr int ELEMENT_KV_B = STAGE_KV ? 1 : ELEMENT_B;
    using Loaded = std::conditional_t<STAGE_KV, uint2, Fragment>;
    template <typename StageIOp>
    struct Ahead {
        using TokenValue = attention_mma_detail::TokenValueOf<StageIOp>;
        static constexpr bool HAS_VALUE = STAGE_KV && TokenValue::BYTES != 0;
        std::conditional_t<HAS_VALUE, typename TokenValue::type, NullType> values[WAVE_FRAGMENTS];
        Loaded loaded[WAVE_FRAGMENTS];
    };

#if defined(FK_ATTENTION_GFX12)
private:
    template <typename Product>
    FK_DEVICE_STATIC void product(const Product& op, const Fragment& a, const Fragment& b, Accumulators& c) {
        c = make_tuple(a, b, c) | op;
    }

    // The stage of 8 bytes of a token: its values as an operand fragment. INSIDE: the token is known to be in the sequence;
    // one that is not has zero bytes and a value of zero bytes
    template <bool INSIDE, typename StageIOp>
    FK_DEVICE_STATIC Fragment staged(const StageIOp& stage, const Ahead<StageIOp>& ahead, const int i, const Point& at,
                                     const int seqK) {
        const bool inside = INSIDE || at.y < seqK;
        const uint2 bytes = inside ? ahead.loaded[i] : make_<uint2>(0u, 0u);
        const auto input = make_tuple(static_cast<uint64_t>(bytes.y) << 32 | bytes.x, at, inside);
        if constexpr (Ahead<StageIOp>::HAS_VALUE) {
            using Value = typename Ahead<StageIOp>::TokenValue::type;
            const Value value = inside ? ahead.values[i] : Value{};
            return StageIOp::Operation::exec(input, value);
        } else {
            return input | stage;
        }
    }

    // The scores, the online softmax and the packed P of one strip and one KV tile, through the softmax IOps. EDGE: the tile
    // crosses the shape for a row of the strip, and the DPP says which positions are outside: a key from limit on. The keys
    // of a lane are key + 16 f + e, all for its row.
    template <bool EDGE>
    FK_DEVICE_STATIC void softmaxTile(Accumulators (&scores)[FRAGMENTS_KV], Fragment (&p)[FRAGMENTS_KV],
                                      Accumulators (&out)[FRAGMENTS_D], float& rowMax, float& rowSum,
                                      const Softmax& softmax, const int row, const int key, const int limit) {
        const auto start = NullType{} | get<SM::INIT>(softmax);
        const auto& maxOp = get<SM::MAX>(softmax);
        const auto& sumOp = get<SM::SUM>(softmax);
        const auto& rescale = get<SM::RESCALE>(softmax);
        #pragma unroll
        for (int f = 0; f < FRAGMENTS_KV; ++f) {
            #pragma unroll
            for (int e = 0; e < LANE_K; ++e) {
                const int col = key + f * MMA + e;
                if constexpr (EDGE) {
                    scores[f][e] = make_tuple(scores[f][e], row, col, col >= limit) | get<SM::SCORE_EDGE>(softmax);
                } else {
                    scores[f][e] = make_tuple(scores[f][e], row, col) | get<SM::SCORE>(softmax);
                }
            }
        }
        float tileMax = get<3>(start);
        #pragma unroll
        for (int f = 0; f < FRAGMENTS_KV; ++f)
            #pragma unroll
            for (int e = 0; e < LANE_K; ++e) tileMax = make_tuple(tileMax, scores[f][e]) | maxOp;
        tileMax = make_tuple(tileMax, attention_mma_detail::otherHalf(tileMax)) | maxOp;
        const float newMax = make_tuple(tileMax, rowMax) | get<SM::ROW_MAX>(softmax);
        const float correction = make_tuple(rowMax, newMax) | get<SM::CORRECTION>(softmax);
        const bool needed = make_tuple(rowMax, newMax) | get<SM::RESCALE_NEEDED>(softmax);
        rowMax = newMax;

        float tileSum = get<2>(start);
        #pragma unroll
        for (int f = 0; f < FRAGMENTS_KV; ++f) {
            float e[LANE_K];
            #pragma unroll
            for (int i = 0; i < LANE_K; ++i) {
                if constexpr (EDGE) {
                    e[i] = make_tuple(scores[f][i], newMax) | get<SM::PROBABILITY_EDGE>(softmax);
                } else {
                    e[i] = make_tuple(scores[f][i], newMax) | get<SM::PROBABILITY>(softmax);
                }
                tileSum = make_tuple(tileSum, e[i]) | sumOp;
            }
            if constexpr (ELEMENT_B == 2) {
                p[f] = make_<uint4>(make_tuple(e[0], e[1]) | get<SM::PACK>(softmax),
                                  make_tuple(e[2], e[3]) | get<SM::PACK>(softmax),
                                  make_tuple(e[4], e[5]) | get<SM::PACK>(softmax),
                                  make_tuple(e[6], e[7]) | get<SM::PACK>(softmax));
            } else {
                p[f] = make_<uint2>(make_tuple(e[0], e[1], e[2], e[3]) | get<SM::PACK>(softmax),
                                  make_tuple(e[4], e[5], e[6], e[7]) | get<SM::PACK>(softmax));
            }
        }
        tileSum = make_tuple(tileSum, attention_mma_detail::otherHalf(tileSum)) | sumOp;
        rowSum = make_tuple(make_tuple(rowSum, correction) | rescale, tileSum) | sumOp;
        // the output is rescaled if a row of the wave needs it (the correction of the other rows is 1)
        if (__builtin_amdgcn_ballot_w32(needed) != 0) {
            #pragma unroll
            for (int d = 0; d < FRAGMENTS_D; ++d)
                #pragma unroll
                for (int e = 0; e < LANE_K; ++e) out[d][e] = make_tuple(out[d][e], correction) | rescale;
        }
    }
public:
#endif
    FK_DEVICE_STATIC void exec(const FlashAttentionMmaDetails& details, const QIOp& qRead, const KIOp& kRead,
                               const VIOp& vRead, const Stages& stages, const Products& products, const Softmax& softmax,
                               const OutputIOp& output) {
#if defined(FK_ATTENTION_GFX12)
        using namespace attention_mma_detail;
        __shared__ Fragment kTile[FRAGMENTS_D * FRAGMENTS_KV * WAVE];
        __shared__ Fragment vTile[FRAGMENTS_D * FRAGMENTS_KV * WAVE];
        const auto& qk = get<FlashAttentionMmaProducts::QK>(products);
        const auto& pv = get<FlashAttentionMmaProducts::PV>(products);

        const int lane = threadIdx.x % WAVE;
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
        const int laneRow = lane % MMA, laneHalf = lane / MMA * LANE_K;
        const int bh = blockIdx.y;
        // causal: the blocks with the most tiles first (as on NVIDIA)
        const int blockRow = (details.causal ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * BLOCK_Q;
        const int waveRow = blockRow + wave * STRIPS * MMA;
        constexpr int TOKEN_B = HEAD_DIM * ELEMENT_B, TOKEN_KV_B = HEAD_DIM * ELEMENT_KV_B;
        const uchar* qPlane = reinterpret_cast<const uchar*>(qRead.params.data) + (size_t)bh * details.seqQ * TOKEN_B;
        const uchar* kPlane = reinterpret_cast<const uchar*>(kRead.params.data) + (size_t)bh * details.seqK * TOKEN_KV_B;
        const uchar* vPlane = reinterpret_cast<const uchar*>(vRead.params.data) + (size_t)bh * details.seqK * TOKEN_KV_B;

        const auto start = NullType{} | get<SM::INIT>(softmax);
        Fragment q[STRIPS][FRAGMENTS_D];
        Accumulators out[STRIPS][FRAGMENTS_D];
        float rowMax[STRIPS], rowSum[STRIPS];
        #pragma unroll
        for (int s = 0; s < STRIPS; ++s) {
            // a row past the sequence reads the last one, and is not written
            const uint32_t row = ::min(waveRow + s * MMA + laneRow, details.seqQ - 1);
            #pragma unroll
            for (int d = 0; d < FRAGMENTS_D; ++d) {
                q[s][d] = loadFragment<Fragment>(qPlane + (row * TOKEN_B + (d * MMA + laneHalf) * ELEMENT_B));
                #pragma unroll
                for (int e = 0; e < LANE_K; ++e) out[s][d][e] = get<1>(start);
            }
            rowSum[s] = get<2>(start);
            rowMax[s] = get<3>(start);
        }

        // The fragments of a tile that this wave brings to shared memory: number i of the wave is fragment i * waves + wave
        const auto fragmentAt = [&](const int i) { return i * NUM_WARPS + wave; };
        const auto& kStage = get<FlashAttentionMmaStages::K>(stages);
        const auto& vStage = get<FlashAttentionMmaStages::V>(stages);
        Ahead<std::decay_t<decltype(kStage)>> kNext;
        Ahead<std::decay_t<decltype(vStage)>> vNext;
        // The 8 elements of row of fragment f that a lane loads or stages: the column of the first one, the key, the plane.
        const auto pointOf = [&](const int tile, const int f) {
            return Point{ f % FRAGMENTS_D * MMA + laneHalf, tile + f / FRAGMENTS_D * MMA + laneRow, bh };
        };
        // A key past the sequence reads the last one: its score is outside the shape, its probability 0
        const auto readRows = [&](auto& next, const uchar* plane, const auto& stage, const int tile) {
            using Next = std::decay_t<decltype(next)>;
            #pragma unroll
            for (int i = 0; i < WAVE_FRAGMENTS; ++i) {
                Point at = pointOf(tile, fragmentAt(i));
                at.y = ::min(at.y, details.seqK - 1);
                next.loaded[i] = loadFragment<Loaded>(plane + ((uint32_t)at.y * TOKEN_KV_B + at.x * ELEMENT_KV_B));
                if constexpr (Next::HAS_VALUE) {
                    next.values[i] = *std::decay_t<decltype(stage)>::Operation::tokenValueAt(at, stage.params);
                }
            }
        };
        const auto readK = [&](const int tile) { readRows(kNext, kPlane, kStage, tile); };
        const auto readV = [&](const int tile) {
            if constexpr (STAGE_KV) {
                readRows(vNext, vPlane, vStage, tile);
            } else {
                #pragma unroll
                for (int i = 0; i < WAVE_FRAGMENTS; ++i) {
                    const int f = fragmentAt(i);
                    const uint32_t key = ::min(tile + f / FRAGMENTS_D * MMA + laneHalf + transposedRow<Fragment>(lane),
                                               details.seqK - 1);
                    vNext.loaded[i] = loadFragmentTransposed<Fragment>(
                        vPlane + (key * TOKEN_B + (f % FRAGMENTS_D * MMA + transposedColumn<Fragment>(lane)) * ELEMENT_B));
                }
            }
        };
        const auto storeK = [&](const auto edge, const int tile) {
            #pragma unroll
            for (int i = 0; i < WAVE_FRAGMENTS; ++i) {
                const int f = fragmentAt(i);
                if constexpr (STAGE_KV) {
                    kTile[f * WAVE + lane] =
                        staged<!decltype(edge)::value>(kStage, kNext, i, pointOf(tile, f), details.seqK);
                } else {
                    kTile[f * WAVE + lane] = kNext.loaded[i];
                }
            }
        };
        const auto storeV = [&](const auto edge, const int tile) {
            #pragma unroll
            for (int i = 0; i < WAVE_FRAGMENTS; ++i) {
                const int f = fragmentAt(i);
                if constexpr (STAGE_KV) {
                    storeTransposed(vTile + f * WAVE,
                                    staged<!decltype(edge)::value>(vStage, vNext, i, pointOf(tile, f), details.seqK),
                                    laneRow, laneHalf);
                } else {
                    vTile[f * WAVE + lane] = vNext.loaded[i];
                }
            }
        };

        const int end = details.causal ? ::min(details.seqK, blockRow + BLOCK_Q) : details.seqK;
        // One tile. The tiles that are inside the shape for all the rows of the block have a loop of their own, without any
        // choice in it. The last tiles of a block are not (the causal diagonal, the end of the keys): there each strip uses
        // the edge IOps only if the tile crosses the shape for one of its rows, and a wave whose rows have no key in the
        // tile only brings its part of K and V.
        // computeTile has to stay a function of its own. With its body written in the loop, clang 24 (ROCm 10.1) spills 48
        // (HEAD_DIM 64) and 88 (128) registers to memory, and the kernel takes 1.2 and 1.4 times as long (S 2048).
        const int waveEnd = details.causal ? ::min(details.seqK, waveRow + STRIPS * MMA) : details.seqK;
        const auto computeTile = [&](const auto edge, const int tile) {
            constexpr bool EDGE = decltype(edge)::value;
            const bool compute = !EDGE || tile < waveEnd;
            storeK(edge, tile);
            signalBarrier();
            readV(tile);
            waitBarrier();
            Accumulators scores[STRIPS][FRAGMENTS_KV];
            if (compute) {
                #pragma unroll
                for (int f = 0; f < FRAGMENTS_KV; ++f) {
                    #pragma unroll
                    for (int s = 0; s < STRIPS; ++s)
                        #pragma unroll
                        for (int e = 0; e < LANE_K; ++e) scores[s][f][e] = get<0>(start);
                    #pragma unroll
                    for (int d = 0; d < FRAGMENTS_D; ++d) {
                        const Fragment k = kTile[(f * FRAGMENTS_D + d) * WAVE + lane];
                        #pragma unroll
                        for (int s = 0; s < STRIPS; ++s) product(qk, k, q[s][d], scores[s][f]);
                    }
                }
            }
            // the next K (after the last tile the first one again, and nobody uses it: without a branch the registers of
            // the read are free until here)
            readK(tile + BLOCK_KV < end ? tile + BLOCK_KV : 0);
            storeV(edge, tile);
            signalBarrier();
            Fragment p[STRIPS][FRAGMENTS_KV];
            if (compute) {
                #pragma unroll
                for (int s = 0; s < STRIPS; ++s) {
                    const int stripRow = waveRow + s * MMA, row = stripRow + laneRow;
                    if (EDGE && tile + BLOCK_KV > (details.causal ? ::min(details.seqK, stripRow + 1) : details.seqK)) {
                        const int limit = details.causal ? ::min(details.seqK, row + 1) : details.seqK;
                        softmaxTile<true>(scores[s], p[s], out[s], rowMax[s], rowSum[s], softmax, row, tile + laneHalf,
                                          limit);
                    } else {
                        softmaxTile<false>(scores[s], p[s], out[s], rowMax[s], rowSum[s], softmax, row, tile + laneHalf, 0);
                    }
                }
            }
            waitBarrier();
            if (compute) {
                #pragma unroll
                for (int f = 0; f < FRAGMENTS_KV; ++f)
                    #pragma unroll
                    for (int d = 0; d < FRAGMENTS_D; ++d) {
                        const Fragment v = vTile[(f * FRAGMENTS_D + d) * WAVE + lane];
                        #pragma unroll
                        for (int s = 0; s < STRIPS; ++s) product(pv, v, p[s][f], out[s][d]);
                    }
            }
        };
        // the keys that are inside the shape for every row of the block
        const int inside = details.causal ? ::min(details.seqK, blockRow + 1) : details.seqK;
        readK(0);
        int tile = 0;
        for (; tile + BLOCK_KV <= inside; tile += BLOCK_KV) computeTile(std::false_type{}, tile);
        for (; tile < end; tile += BLOCK_KV) computeTile(std::true_type{}, tile);

        const auto& finalOp = get<SM::FINAL>(softmax);
        #pragma unroll
        for (int s = 0; s < STRIPS; ++s) {
            const int row = waveRow + s * MMA + laneRow;
            const float factor = rowSum[s] | get<SM::NORMALIZER>(softmax);
            if (row < details.seqQ) {
                #pragma unroll
                for (int d = 0; d < FRAGMENTS_D; ++d)
                    #pragma unroll
                    for (int e = 0; e < LANE_K; e += 2) {
                        OutputIOp::Operation::exec(Point{ (d * MMA + laneHalf + e) / 2, row, bh },
                                                   make_<float2>(make_tuple(out[s][d][e], factor) | finalOp,
                                                               make_tuple(out[s][d][e + 1], factor) | finalOp),
                                                   output);
                    }
            }
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_trap();
#endif
    }
};

namespace attention_mma_detail {
// The tiles that the short type takes: rows of a block, keys of a tile, waves. One choice per HEAD_DIM and staging of K and
// V, measured on an RX 9060 (gfx1200) dense and causal with S 512 and 4096. A wave has two strips of 16 rows with HEAD_DIM
// 64 and one with 128: with more, the registers of a wave do not hold Q and the output. A block converts the K and V of
// COPY_THEN_STAGE for its own rows only, so there larger tiles, and with HEAD_DIM 128 more rows, are faster.
template <int HEAD_DIM, AttentionStaging KV_STAGING>
struct AmdTiles {
    static constexpr bool STAGE_KV = KV_STAGING == AttentionStaging::COPY_THEN_STAGE;
    static constexpr int BLOCK_Q = HEAD_DIM <= 64 || STAGE_KV ? 256 : 128;
    static constexpr int BLOCK_KV = HEAD_DIM <= 64 && !STAGE_KV ? 32 : 64;
    static constexpr int NUM_WARPS = HEAD_DIM > 64 && STAGE_KV ? 16 : 8;
};

// Whether the current device has the matrix instructions of gfx12 (asked once)
inline bool deviceHasGfx12Products() {
    static const bool has = [] {
        int device = 0;
        hipDeviceProp_t properties;
        gpuErrchk(hipGetDevice(&device));
        gpuErrchk(hipGetDeviceProperties(&properties, device));
        const std::string name(properties.gcnArchName);
        return name.rfind("gfx1200", 0) == 0 || name.rfind("gfx1201", 0) == 0;
    }();
    return has;
}

// What the executor checks of a read whose bytes are copied: (batchHeads, seq, HEAD_DIM), contiguous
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
} // namespace attention_mma_detail

/* The executor of the full type, one kernel:
 *   executeOperations<FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
 *                                          Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>>(
 *       stream, details, q, k, v, stages, products, softmax, output)
 * The IOps are checked at compile time. Reads that are not (batchHeads, seq, HEAD_DIM) and contiguous, an output that is
 * too small, a block-sparse mask, a split workspace, or a device without the instructions throw std::invalid_argument. */
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, typename QIOp, typename KIOp,
          typename VIOp, typename Stages, typename Products, typename Softmax, typename OutputIOp, int BLOCK_Q,
          int BLOCK_KV, int NUM_WARPS>
struct Executor<FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                     Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>> {
private:
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                     Products, Softmax, OutputIOp, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_AMD; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_AMD>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        if constexpr (attention_mma_detail::iopsAreValid<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products,
                                                         Softmax, OutputIOp>) {
            constexpr const char* NAME = "FlashAttentionMmaDPP";
            executor_detail::requireArguments(attention_mma_detail::deviceHasGfx12Products(), NAME,
                "the device has no v_wmma 16 x 16 x 16 of gfx1200 or gfx1201");
            executor_detail::requireArguments(details.sparse.mask == nullptr, NAME,
                "the GPU_AMD pattern has no block sparsity");
            executor_detail::requireArguments(details.partial == nullptr && details.splits == 1, NAME,
                "the details have a split workspace, and the GPU_AMD pattern has no split");
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(q, details.batchHeads, details.seqQ, NAME);
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(k, details.batchHeads, details.seqK, NAME);
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(v, details.batchHeads, details.seqK, NAME);
            const Point origin{ 0, 0, 0 };
            executor_detail::requireArguments(
                OutputIOp::Operation::num_elems_x(origin, output) >= static_cast<uint>(HEAD_DIM / 2) &&
                OutputIOp::Operation::num_elems_y(origin, output) >= static_cast<uint>(details.seqQ) &&
                OutputIOp::Operation::num_elems_z(origin, output) >= static_cast<uint>(details.batchHeads),
                NAME, "the output has fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows and planes");
            const dim3 grid((details.seqQ + BLOCK_Q - 1) / BLOCK_Q, details.batchHeads, 1);
            const dim3 block(DPP::THREADS, 1, 1);
            launchDPP_Kernel<DPP><<<grid, block, 0, stream.getHIPStream()>>>(
                details, q, k, v, stages, products, softmax, output);
            gpuErrchk(hipGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_mma_detail::reportIOps<Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                                 OutputIOp>;
        }
    }
};

// The short type, without IOp types: its executor takes the tiles of its HEAD_DIM and calls the one of the full type
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, int BLOCK_Q, int BLOCK_KV, int NUM_WARPS>
struct FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void, void, void,
                            BLOCK_Q, BLOCK_KV, NUM_WARPS> {
private:
    using SelfType = FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void,
                                          void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    static_assert(BLOCK_Q == (HEAD_DIM <= 64 ? 128 : 64) && BLOCK_KV == 32 && NUM_WARPS == 4,
                  "FlashAttentionMmaDPP without IOp types chooses its tiles: name the IOp types to name the tiles");
public:
    static constexpr ParArch PAR_ARCH = ParArch::GPU_AMD;
    static constexpr AttentionStaging STAGING_Q = Q_STAGING;
    static constexpr AttentionStaging STAGING_KV = KV_STAGING;
    FK_STATIC_STRUCT(FlashAttentionMmaDPP, SelfType)
};
template <int HEAD_DIM, AttentionStaging Q_STAGING, AttentionStaging KV_STAGING, int BLOCK_Q, int BLOCK_KV, int NUM_WARPS>
struct Executor<FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void,
                                     void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>> {
private:
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, void, void, void, void, void,
                                     void, void, BLOCK_Q, BLOCK_KV, NUM_WARPS>;
    using SelfType = Executor<DPP>;
    using Tiles = attention_mma_detail::AmdTiles<HEAD_DIM, KV_STAGING>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_AMD; }
    template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
              typename OutputIOp>
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_AMD>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        Executor<FlashAttentionMmaDPP<ParArch::GPU_AMD, HEAD_DIM, Q_STAGING, KV_STAGING, QIOp, KIOp, VIOp, Stages,
                                      Products, Softmax, OutputIOp, Tiles::BLOCK_Q, Tiles::BLOCK_KV,
                                      Tiles::NUM_WARPS>>::executeOperations(stream, details, q, k, v, stages, products,
                                                                            softmax, output);
    }
};
} // namespace fk

#endif // defined(FK_HIP_BACKEND)

#endif // FK_ATTENTION_FLASH_ATTENTION_MMA_AMD_H
