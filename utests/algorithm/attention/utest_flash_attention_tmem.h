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

#include "utest_flash_attention_tmem_cpu_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

/* The kernel of FlashAttentionTmemDPP needs a GPU with tensor memory (sm_100a, sm_103a, ...). This test needs no GPU: it
 * runs FlashAttentionTmemDPP::exec, the code of the kernel, on the CPU, with the products and the machine of
 * utest_flash_attention_tmem_cpu_common.h.
 *
 * What is checked:
 *   1. The output against plainAttention, a loop over the rows with the same IOps. It does the same operations on the same
 *      values in the same order, so the difference is 0, or a few last bits: a key too many, or the maximum of another tile,
 *      is found.
 *   2. The output against an oracle in double precision, with the bounds of the tests of FlashAttentionMmaDPP.
 *   3. The rules of the memories.
 *   4. The number of products, and of the columns of S that are read: a causal call must not execute the tiles above the
 *      diagonal, nor read the scores that no row of a warp needs, and that can not be seen in the output.
 *   5. The bits of the descriptors and of the instruction words of the real products.
 *   6. The rules themselves: a machine that leaves one of its functions out must be found.
 *   7. The tiles of a call that does not say them.
 * All of it with tiles of 128 keys and with tiles of 64, and 1 to 4 with the IOps for one value and with their pair forms.
 * With pairs the sum of a row has another order, and that is the only difference to the plain loops. */

// ---- The reference with the same operations ---------------------------------------------------------------------------

// The attention of every row as plain loops, with the IOps of the DPP: the same tiles of keys, the same maximum for the
// probabilities of a tile, the same order of the sums. The score of a key outside the shape is the one of zeros
template <int D, int TILE_KEYS, typename T, typename Softmax>
static std::vector<float> plainAttention(const FlashAttentionMmaDetails& details, const std::vector<T>& q,
                                         const std::vector<T>& k, const std::vector<T>& v, const Softmax& softmax) {
    using SM = FlashAttentionMmaSoftmax;
    constexpr int PACKED = 4 / sizeof(T);
    const auto start = NullType{} | get<SM::INIT>(softmax);
    std::vector<float> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D);
    for (int h = 0; h < details.batchHeads; ++h) {
        const T* const kh = k.data() + static_cast<size_t>(h) * details.seqK * D;
        const T* const vh = v.data() + static_cast<size_t>(h) * details.seqK * D;
        for (int row = 0; row < details.seqQ; ++row) {
            const size_t firstOfRow = (static_cast<size_t>(h) * details.seqQ + row) * D;
            const int end = details.causal ? std::min(details.seqK, row + 1) : details.seqK;
            float rowSum = get<2>(start), rowMax = get<3>(start), o[D] = {};
            for (int first = 0; first < end; first += TILE_KEYS) {
                float s[TILE_KEYS], tileMax = get<3>(start), tileSum = get<2>(start);
                for (int j = 0; j < TILE_KEYS; ++j) {
                    float sum = 0.f;
                    for (int e = 0; e < D && first + j < details.seqK; ++e) {
                        sum += valueOf(q[firstOfRow + e]) * valueOf(kh[static_cast<size_t>(first + j) * D + e]);
                    }
                    s[j] = make_tuple(sum, row, first + j, first + j >= end) | get<SM::SCORE_EDGE>(softmax);
                    tileMax = make_tuple(tileMax, s[j]) | get<SM::MAX>(softmax);
                }
                const float newMax = make_tuple(tileMax, rowMax) | get<SM::ROW_MAX>(softmax);
                const float correction = make_tuple(rowMax, newMax) | get<SM::CORRECTION>(softmax);
                for (int e = 0; e < D && first > 0; ++e) o[e] = make_tuple(o[e], correction) | get<SM::RESCALE>(softmax);
                for (int j = 0; j < TILE_KEYS; j += PACKED) {
                    float p[PACKED];
                    for (int n = 0; n < PACKED; ++n) {
                        p[n] = make_tuple(s[j + n], newMax) | get<SM::PROBABILITY_EDGE>(softmax);
                        tileSum = make_tuple(tileSum, p[n]) | get<SM::SUM>(softmax);
                    }
                    uint32_t word;
                    if constexpr (PACKED == 4) word = make_tuple(p[0], p[1], p[2], p[3]) | get<SM::PACK>(softmax);
                    else word = make_tuple(p[0], p[1]) | get<SM::PACK>(softmax);
                    T packed[PACKED];
                    std::memcpy(static_cast<void*>(packed), &word, sizeof(word));
                    for (int n = 0; n < PACKED && first + j + n < details.seqK; ++n) {
                        const T* const value = vh + static_cast<size_t>(first + j + n) * D;
                        for (int e = 0; e < D; ++e) o[e] += valueOf(packed[n]) * valueOf(value[e]);
                    }
                }
                rowSum = make_tuple(make_tuple(rowSum, correction) | get<SM::RESCALE>(softmax), tileSum) | get<SM::SUM>(softmax);
                rowMax = newMax;
            }
            const float factor = rowSum | get<SM::NORMALIZER>(softmax);
            for (int e = 0; e < D; ++e) out[firstOfRow + e] = make_tuple(o[e], factor) | get<SM::FINAL>(softmax);
        }
    }
    return out;
}

// ---- The call ----------------------------------------------------------------------------------------------------------

// The call of the DPP, block after block, on the threads of the CPU. sum: nothing, or the third product
template <int D, int SCORE_COLUMNS, int TILE_KEYS, typename T, typename Softmax, typename... Sum>
static std::vector<float> runOnCpu(CpuBlock& block, const FlashAttentionMmaDetails& details, const std::vector<T>& q,
                                   const std::vector<T>& k, const std::vector<T>& v, const Softmax& softmax,
                                   const Sum&... sum) {
    std::vector<float> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D, NAN);
    const auto qRead = makeAttentionRead<T>(q.data(), details.batchHeads, details.seqQ, D);
    const auto kRead = makeAttentionRead<T>(k.data(), details.batchHeads, details.seqK, D);
    const auto vRead = makeAttentionRead<T>(v.data(), details.batchHeads, details.seqK, D);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    const auto product = CpuProduct<T>::build(&block);
    const auto products = make_tuple(product, product, sum...);
    const auto output = PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(out.data()),
        PtrDims<ND::_3D>(D / 2, details.seqQ, details.batchHeads, 1, D * sizeof(float)) });
    using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, D, std::decay_t<decltype(qRead)>, std::decay_t<decltype(kRead)>,
                                      std::decay_t<decltype(vRead)>, std::decay_t<decltype(stages)>,
                                      std::decay_t<decltype(products)>, Softmax, std::decay_t<decltype(output)>,
                                      SCORE_COLUMNS, TILE_KEYS>;
    static_assert(attention_tmem_detail::iopsAreValid<decltype(qRead), decltype(kRead), decltype(vRead), decltype(stages),
                                                      decltype(products), Softmax, decltype(output)>,
                  "The executor of the DPP takes these IOps");
    const int blocksX = (details.seqQ + DPP::TILE_Q - 1) / DPP::TILE_Q;
    const auto planeOf = [](const std::vector<T>& x, const int seq, const int plane) {
        const T* const first = x.data() + static_cast<size_t>(plane) * seq * D;
        return std::make_pair(reinterpret_cast<const char*>(first), reinterpret_cast<const char*>(first + static_cast<size_t>(seq) * D));
    };
    onThreadsOfBlock([&](const int t) {
        for (int y = 0; y < details.batchHeads; ++y) {
            for (int x = 0; x < blocksX; ++x) {
                if (t == 0) {
                    block.start(x, y, blocksX, DPP::SMEM_BYTES);
                    block.operands = { planeOf(q, details.seqQ, y), planeOf(k, details.seqK, y), planeOf(v, details.seqK, y) };
                }
                block.all.meet(THREADS);
                DPP::exec(details, qRead, kRead, vRead, stages, products, softmax, output);
                block.all.meet(THREADS);
                if (t == 0) block.end();
                block.all.meet(THREADS);
            }
        }
    });
    return out;
}

// The products of a call: a tile of keys has work for a block if one of the keys counts for one of its queries
template <int D, int TILE_KEYS, typename T>
static long productsOfCall(const FlashAttentionMmaDetails& details) {
    constexpr int DEPTH = 32 / sizeof(T);
    long tiles = 0;
    for (int firstRow = 0; firstRow < details.seqQ; firstRow += 128) {
        for (int firstKey = 0; firstKey < details.seqK; firstKey += TILE_KEYS) {
            const int lastRow = std::min(firstRow + 128, details.seqQ) - 1;
            tiles += !details.causal || firstKey <= lastRow ? 1 : 0;
        }
    }
    return tiles * details.batchHeads * (D / DEPTH + TILE_KEYS / DEPTH);
}

// The columns of S that the warps of a call read. In a tile that all the rows of a warp have completely: all of them, once,
// or twice if a thread does not have registers for them. In the other tiles once, and only the parts of 32 keys with a key
// for a row of the warp, but at least one part
template <int SCORE_COLUMNS, int TILE_KEYS>
static long loadsOfScoresOfCall(const FlashAttentionMmaDetails& details) {
    const auto has = [&](const int row, const int key) { return key < details.seqK && (!details.causal || key <= row); };
    long loads = 0;
    for (int firstRow = 0; firstRow < details.seqQ; firstRow += 128) {
        const int lastRow = std::min(firstRow + 128, details.seqQ) - 1;
        for (int firstKey = 0; has(lastRow, firstKey); firstKey += TILE_KEYS) {
            for (int warpRow = firstRow; warpRow < firstRow + 128; warpRow += WARP) {
                const bool complete = has(warpRow, firstKey + TILE_KEYS - 1);    // its first row has the fewest keys
                int keys = 32;
                while (keys < TILE_KEYS && has(warpRow + WARP - 1, firstKey + keys)) keys += 32;
                loads += complete && SCORE_COLUMNS < TILE_KEYS ? 2 * keys : keys;
            }
        }
    }
    return loads * details.batchHeads;
}

// One call with SCORE_COLUMNS and TILE_KEYS, early and late, and everything that is checked about it. plain is the output of
// plainAttention with these TILE_KEYS. sumBits: the bits that the tensor cores keep of D (with fewer than 24 the plain loops,
// in fp32, are not a reference)
template <int D, int SCORE_COLUMNS, int TILE_KEYS, typename T, typename Softmax, typename... Sum>
static void check(const std::string& name, const FlashAttentionMmaDetails& details, const Operand<T>& q, const Operand<T>& k,
                  const Operand<T>& v, const Softmax& softmax, const std::vector<float>& plain, const std::vector<double>& exact,
                  const Bounds bounds, const int sumBits, const Sum&... sum) {
    for (const bool late : { false, true }) {
        CpuBlock block;
        block.late = late;
        block.sumBits = sumBits;
        const std::vector<float> got = runOnCpu<D, SCORE_COLUMNS, TILE_KEYS>(block, details, q.bits, k.bits, v.bits, softmax, sum...);
        const double difference = sumBits < 24 ? 0.0 : differences(got, plain).largest;
        const Bounds error = differences(got, exact);
        const long expected = productsOfCall<D, TILE_KEYS, T>(details);
        const long loads = block.loadsOfScores(TILE_KEYS);
        const long expectedLoads = loadsOfScoresOfCall<SCORE_COLUMNS, TILE_KEYS>(details);
        std::string what = "largest error " + std::to_string(error.largest) + ", mean " + std::to_string(error.mean) + ", difference to " +
                           "the plain loops " + std::to_string(difference * 1e6) + "e-6, " + std::to_string(block.products) + " products";
        if (block.products != expected) what += " instead of " + std::to_string(expected);
        what += ", " + std::to_string(loads) + " columns of S read";
        if (loads != expectedLoads) what += " instead of " + std::to_string(expectedLoads);
        for (const std::string& rule : block.broken) what += "\n     broken rule: " + rule;
        report(name + nameOfTiles<SCORE_COLUMNS, TILE_KEYS>() + (late ? ", late" : ", early"),
               error.largest <= bounds.largest && error.mean <= bounds.mean && difference <= 1e-5 && block.products == expected &&
                   loads == expectedLoads && block.broken.empty(), what);
    }
}

// The usual attention on random values: S read once and in parts of 32 columns, with both sizes of the tiles, and with IOps
// for one value and for pairs
template <int D, typename T>
static void testAttention(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                          const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(bh, seqQ, D, rng)), k(randomValues(bh, seqK, D, rng)), v(randomValues(bh, seqK, D, rng));
    const FlashAttentionMmaDetails details{ bh, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const std::vector<float> plain = plainAttention<D, 128>(details, q.bits, k.bits, v.bits, softmax);
    check<D, 128, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
    check<D, 32, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
    const std::vector<float> plain64 = plainAttention<D, 64>(details, q.bits, k.bits, v.bits, softmax);
    check<D, 64, 64>(name, details, q, k, v, softmax, plain64, exact, BOUNDS<T>, 24);
    check<D, 32, 64>(name, details, q, k, v, softmax, plain64, exact, BOUNDS<T>, 24);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                         Exp2ScaledProbabilityPair::build(scale2));
    check<D, 128, 128>(name + ", pairs", details, q, k, v, pairs, plain, exact, BOUNDS<T>, 24);
    check<D, 32, 128>(name + ", pairs", details, q, k, v, pairs, plain, exact, BOUNDS<T>, 24);
    check<D, 64, 64>(name + ", pairs", details, q, k, v, pairs, plain64, exact, BOUNDS<T>, 24);
    check<D, 32, 64>(name + ", pairs", details, q, k, v, pairs, plain64, exact, BOUNDS<T>, 24);
}

// Scores that depend on the row and the key, with 64 columns of S in registers, a half of a tile of 128 keys and all the
// ones of a tile of 64, and with 32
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
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, [&](const double s, const int row, const int key) {
        return std::abs(row - key) >= window ? -INFINITY : s * scale2 / usual + bias * std::abs(row - key);
    });
    const std::vector<float> plain = plainAttention<D, 128>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<float> plain64 = plainAttention<D, 64>(details, q.bits, k.bits, v.bits, softmax);
    check<D, 64, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
    check<D, 64, 64>(name, details, q, k, v, softmax, plain64, exact, BOUNDS<T>, 24);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, BandScore::build(band), BandEdgeScore::build(band),
                                         Exp2ScaledEdgeProbabilityPair::build(scale2));
    check<D, 64, 128>(name + ", pairs", details, q, k, v, pairs, plain, exact, BOUNDS<T>, 24);
    check<D, 64, 64>(name + ", pairs", details, q, k, v, pairs, plain64, exact, BOUNDS<T>, 24);
    check<D, 32, 64>(name + ", pairs", details, q, k, v, pairs, plain64, exact, BOUNDS<T>, 24);
}

/* One key whose score is 8 above the ones of all the others, which have the same v = 1: every output is the weight of the
 * others, 0.5787 of 4095. All the products of the sum are equal, 38.5 in e4m3, and the sum needs 19 bits. With tensor cores
 * that keep 14 bits it is wrong; with the third product, which adds the tiles in fp32, it is right again. */
template <int TILE_KEYS>
static void testPeakedRow() {
    using T = __nv_fp8_e4m3;
    constexpr int D = 64, S = 4096;
    const FlashAttentionMmaDetails details{ 1, 5, S, false };
    std::vector<float> kValues(static_cast<size_t>(S) * D, 0.f), vValues(static_cast<size_t>(S) * D, 1.f);
    std::fill(kValues.begin(), kValues.begin() + D, 1.f);
    std::fill(vValues.begin(), vValues.begin() + D, 0.f);
    const Operand<T> q(std::vector<float>(static_cast<size_t>(details.seqQ) * D, 1.f)), k(kValues), v(vValues);
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<float> plain = plainAttention<D, TILE_KEYS>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const Bounds bounds{ 4e-3, 4e-3 };
    const auto sum = Add<float, float, float, UnaryType>::build();
    const std::string name = "FA-TMEM FP8 one key 8 above 4095 others, d64";
    check<D, TILE_KEYS, TILE_KEYS>(name, details, q, k, v, softmax, plain, exact, bounds, 24);
    check<D, TILE_KEYS, TILE_KEYS>(name + ", 14 bits of D, the tiles added by an IOp", details, q, k, v, softmax, plain, exact,
                                   bounds, 14, sum);
    CpuBlock block;
    block.sumBits = 14;
    const std::vector<float> got = runOnCpu<D, TILE_KEYS, TILE_KEYS>(block, details, q.bits, k.bits, v.bits, softmax);
    const double error = differences(got, plain).largest;
    report(name + ", 14 bits of D, the tiles added by the tensor cores" + nameOfTiles<TILE_KEYS, TILE_KEYS>(), error > 0.02,
           "the error is " + std::to_string(error) + ", it has to be seen");
}

// The third product with tensor cores that lose nothing: the same output as without it, up to the order of the sum. It is
// for one value or for pairs whatever the IOps of the softmax are for
template <int D, typename T>
static void testSeparateSum(const std::string& name, const int seqQ, const int seqK, const bool causal, const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(1, seqQ, D, rng)), k(randomValues(1, seqK, D, rng)), v(randomValues(1, seqK, D, rng));
    const FlashAttentionMmaDetails details{ 1, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const auto sum = Add<float, float, float, UnaryType>::build();
    const std::vector<float> plain = plainAttention<D, 128>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<float> plain64 = plainAttention<D, 64>(details, q.bits, k.bits, v.bits, softmax);
    check<D, 128, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24, sum);
    check<D, 64, 64>(name, details, q, k, v, softmax, plain64, exact, BOUNDS<T>, 24, sum);
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                         Exp2ScaledProbabilityPair::build(scale2));
    check<D, 128, 128>(name + ", pairs", details, q, k, v, pairs, plain, exact, BOUNDS<T>, 24, AddPair::build());
    check<D, 64, 64>(name + ", pairs", details, q, k, v, pairs, plain64, exact, BOUNDS<T>, 24, AddPair::build());
    check<D, 64, 64>(name + ", one value in the softmax and pairs in the sum", details, q, k, v, softmax, plain64, exact,
                     BOUNDS<T>, 24, AddPair::build());
    check<D, 64, 64>(name + ", pairs in the softmax and one value in the sum", details, q, k, v, pairs, plain64, exact,
                     BOUNDS<T>, 24, sum);
}

// The IOps of the edge give the keys outside the shape a mark below all the scores, and only PROBABILITY_EDGE knows it: a
// probability that PROBABILITY makes from a mark is seen in the output
struct MarkOutsideScore {
private:
    using SelfType = MarkOutsideScore;
public:
    FK_STATIC_STRUCT(MarkOutsideScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, float, float, MarkOutsideScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& mark) {
        return get<3>(input) ? mark : get<0>(input);
    }
};
struct ProbabilityWithoutMarks {
private:
    using SelfType = ProbabilityWithoutMarks;
public:
    struct Params {
        float scale, mark;
    };
    FK_STATIC_STRUCT(ProbabilityWithoutMarks, SelfType)
    using Parent = BinaryOperation<Tuple<float, float>, Params, float, ProbabilityWithoutMarks>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<0>(input) == params.mark ? 0.f : Exp2ScaledProbability::exec(input, params.scale);
    }
};
static void testMarks(const std::string& name, const int seqQ, const int seqK, const bool causal, const unsigned seed) {
    using T = __nv_bfloat16;
    constexpr int D = 64;
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(1, seqQ, D, rng)), k(randomValues(1, seqK, D, rng)), v(randomValues(1, seqK, D, rng));
    const FlashAttentionMmaDetails details{ 1, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)), mark = -100.f;   // the scores are inside -64 ... 64
    const auto add = Add<float, float, float, UnaryType>::build();
    const auto mul = Mul<float, float, float, UnaryType>::build();
    const auto softmax = make_tuple(AttentionInit::build(), KeepScore::build(), MarkOutsideScore::build(mark), FMax::build(),
                                    ScaledRowMax::build(scale2), Exp2Difference::build(), MaxChanged::build(),
                                    Exp2ScaledProbability::build(scale2), ProbabilityWithoutMarks::build({ scale2, mark }),
                                    add, mul, PackBf16x2::build(), InvSum::build(), mul);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const std::vector<float> plain = plainAttention<D, 128>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<float> plain64 = plainAttention<D, 64>(details, q.bits, k.bits, v.bits, softmax);
    check<D, 128, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
    check<D, 64, 64>(name, details, q, k, v, softmax, plain64, exact, BOUNDS<T>, 24);
}

// A call that does not say its tiles: it has the ones of the call that says TILE_KEYS, with the same output, products and
// loads
template <int D, int TILE_KEYS, typename T>
static void testPlainCall(const std::string& name, const unsigned seed) {
    std::mt19937 rng(seed);
    const FlashAttentionMmaDetails details{ 1, 130, 300, false };
    const Operand<T> q(randomValues(1, details.seqQ, D, rng)), k(randomValues(1, details.seqK, D, rng)),
                     v(randomValues(1, details.seqK, D, rng));
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto pairs = softmaxOfPairs<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                         Exp2ScaledProbabilityPair::build(scale2));
    const auto same = [&](const std::string& what, const auto& run, const auto& expectedRun) {
        CpuBlock block, expectedBlock;
        const std::vector<float> got = run(block), expected = expectedRun(expectedBlock);
        report(name + what, got == expected && block.products == expectedBlock.products &&
                                block.loads == expectedBlock.loads &&
                                block.products == productsOfCall<D, TILE_KEYS, T>(details) && block.broken.empty(),
               std::to_string(block.products) + " products, " + std::to_string(expectedBlock.products) + " with tiles of " +
                   std::to_string(TILE_KEYS) + " keys" + (got == expected ? "" : ", and another output"));
    };
    same(": the tiles of a call that does not say them",
         [&](CpuBlock& block) { return runOnCpu<D, 0, 0>(block, details, q.bits, k.bits, v.bits, pairs); },
         [&](CpuBlock& block) { return runOnCpu<D, TILE_KEYS, TILE_KEYS>(block, details, q.bits, k.bits, v.bits, pairs); });
    same(": the tiles of a call that says only SCORE_COLUMNS",
         [&](CpuBlock& block) { return runOnCpu<D, 32, 0>(block, details, q.bits, k.bits, v.bits, pairs); },
         [&](CpuBlock& block) { return runOnCpu<D, 32, TILE_KEYS>(block, details, q.bits, k.bits, v.bits, pairs); });
}

// The rules find every function that a machine leaves out
template <int TILE_KEYS>
static void testRules() {
    using T = __nv_fp8_e4m3;
    constexpr int D = 64;
    std::mt19937 rng(7);
    const FlashAttentionMmaDetails details{ 1, 128, 500, false };
    const Operand<T> q(randomValues(1, details.seqQ, D, rng)), k(randomValues(1, details.seqK, D, rng)),
                     v(randomValues(1, details.seqK, D, rng));
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::pair<LeftOut, const char*> machines[] = {
        { LeftOut::WAIT_COPIES, "waitCopies" }, { LeftOut::FENCE_PROXIES, "fenceProxies" },
        { LeftOut::WAIT_PRODUCTS, "waitProducts" }, { LeftOut::WAIT_LOADS, "waitLoads" },
        { LeftOut::WAIT_STORES, "waitStores" }, { LeftOut::FENCE_BEFORE_BARRIER, "fenceBeforeBarrier" },
        { LeftOut::FENCE_AFTER_BARRIER, "fenceAfterBarrier" }, { LeftOut::RELEASE, "release" }
    };
    for (const auto& [leftOut, function] : machines) {
        for (const bool late : { false, true }) {
            CpuBlock block;
            block.late = late;
            block.leftOut = leftOut;
            runOnCpu<D, TILE_KEYS, TILE_KEYS>(block, details, q.bits, k.bits, v.bits, softmax);
            report(std::string("FA-TMEM a machine whose ") + function + " does nothing is found" +
                       nameOfTiles<TILE_KEYS, TILE_KEYS>() + (late ? ", late" : ", early"),
                   !block.broken.empty(), block.broken.empty() ? "no rule is broken" : "(" + *block.broken.begin() + ")");
        }
    }
}

// PackE4m3x4AtOnce gives the words of PackE4m3x4, and a call with it the same output
static void testPackedAtOnce() {
    // The values of e4m3, the middles between two of them, the floats next to a middle, and any other float
    std::mt19937 rng(132);
    std::vector<float> x;
    for (int bits = 0; bits < 256; ++bits) {
        __nv_fp8_e4m3 value, next;
        value.__x = static_cast<unsigned char>(bits);
        next.__x = static_cast<unsigned char>(bits + 1);
        const float middle = 0.5f * (valueOf(value) + valueOf(next));
        x.insert(x.end(), { valueOf(value), middle, nextafterf(middle, -FLT_MAX), nextafterf(middle, FLT_MAX) });
    }
    while (x.size() < (1u << 20)) {
        const uint32_t bits = static_cast<uint32_t>(rng());
        x.emplace_back();
        std::memcpy(&x.back(), &bits, sizeof(float));
    }
    long different = 0;
    for (size_t i = 0; i + 4 <= x.size(); ++i) {   // every value in each of the four places
        const auto four = make_tuple(x[i], x[i + 1], x[i + 2], x[i + 3]);
        different += PackE4m3x4AtOnce::exec(four) != PackE4m3x4::exec(four) ? 1 : 0;
    }
    report("FA-TMEM FP8 four values packed at once", different == 0,
           std::to_string(different) + " of " + std::to_string(x.size() - 3) + " words differ from PackE4m3x4");

    constexpr int D = 64;
    const FlashAttentionMmaDetails details{ 1, 200, 200, true };
    const Operand<__nv_fp8_e4m3> q(randomValues(1, 200, D, rng)), k(randomValues(1, 200, D, rng)),
                                 v(randomValues(1, 200, D, rng));
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOfPairs<__nv_fp8_e4m3>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                                       Exp2ScaledProbabilityPair::build(scale2));
    const auto atOnce = make_tuple(get<0>(softmax), get<1>(softmax), get<2>(softmax), get<3>(softmax), get<4>(softmax),
                                   get<5>(softmax), get<6>(softmax), get<7>(softmax), get<8>(softmax), get<9>(softmax),
                                   get<10>(softmax), PackE4m3x4AtOnce::build(), get<12>(softmax), get<13>(softmax));
    CpuBlock block, expectedBlock;
    const bool same = runOnCpu<D, 0, 0>(block, details, q.bits, k.bits, v.bits, atOnce) ==
                      runOnCpu<D, 0, 0>(expectedBlock, details, q.bits, k.bits, v.bits, softmax);
    report("FA-TMEM FP8 causal d64 s200 with the values packed at once", same && block.broken.empty(),
           same ? "the output of PackE4m3x4" : "another output than with PackE4m3x4");
}

// The descriptors and the instruction words, against values made by hand from the tables 49 and 51 of the PTX ISA
static void testBits() {
    using attention_tmem_detail::SharedTile;
    using Fp8Rows64 = SharedTile<64, 32>;      // lines of 64 bytes
    using Fp8Rows128 = SharedTile<128, 32>;    // lines of 128 bytes
    using Bf16Rows256 = SharedTile<128, 16>;   // two parts, with lines of 128 bytes
    using Bf16Keys64 = SharedTile<128, 16, 64>;   // the same with 64 rows
    const bool descriptors =
        // start (3072 + 32) / 16, leading stride 1, stride 8 * 64 / 16, the constant 1, swizzle 4
        Fp8Rows64::columns(3072, 32) == 0x80004020000100c2ull &&
        // start (3072 + 32 * 64) / 16, leading stride 128 * 64 / 16
        Fp8Rows64::rows(3072, 32) == 0x8000402002000140ull &&
        // start (3072 + 96) / 16, stride 8 * 128 / 16, swizzle 2
        Fp8Rows128::columns(3072, 96) == 0x40004040000100c6ull &&
        // the byte 160 of a row: 32 in the second part, at 3072 + 128 * 128
        Bf16Rows256::columns(3072, 160) == 0x40004040000104c2ull &&
        // start (3072 + 16 * 128) / 16, leading stride 128 * 128 / 16
        Bf16Rows256::rows(3072, 16) == 0x4000404004000140ull &&
        // with 64 rows the second part begins at 3072 + 64 * 128, and the leading stride is 64 * 128 / 16
        Bf16Keys64::columns(3072, 160) == 0x40004040000102c2ull &&
        Bf16Keys64::rows(3072, 16) == 0x4000404002000140ull && Bf16Keys64::BYTES == 64 * 256;
    report("FA-TMEM descriptors of the tiles", descriptors, "");
    // F32 (0x10), BF16 for A and B (0x480), B transposed (0x10000), n / 8 (<< 17), m / 16 (<< 24)
    const bool instructions = MmaTmemE4m3::instruction(128, 128, false) == 0x08200010u &&
                              MmaTmemE4m3::instruction(128, 64, true) == 0x08110010u &&
                              MmaTmemBf16::instruction(128, 128, false) == 0x08200490u &&
                              MmaTmemBf16::instruction(128, 64, false) == 0x08100490u &&
                              MmaTmemBf16::instruction(128, 128, true) == 0x08210490u;
    report("FA-TMEM instruction words of the products", instructions, "");
}

int launch() {
    using Fp8 = __nv_fp8_e4m3;
    using Bf16 = __nv_bfloat16;
    testBits();
    testPackedAtOnce();
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 b2 s256", 2, 256, 256, false, 101);
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 ragged s67->s333", 2, 67, 333, false, 102);
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 ragged s300->s1", 1, 300, 1, false, 103);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 b2 s512", 2, 512, 512, true, 104);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s301", 2, 301, 301, true, 105);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s150->s400", 1, 150, 400, true, 106);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s400->s150", 1, 400, 150, true, 107);
    testAttention<128, Fp8>("FA-TMEM FP8 dense d128 ragged s70->s300", 2, 70, 300, false, 108);
    testAttention<128, Fp8>("FA-TMEM FP8 causal d128 ragged s385", 1, 385, 385, true, 109);
    testAttention<64, Bf16>("FA-TMEM bf16 dense d64 ragged s67->s333", 2, 67, 333, false, 110);
    testAttention<64, Bf16>("FA-TMEM bf16 causal d64 ragged s301", 1, 301, 301, true, 111);
    testAttention<64, Bf16>("FA-TMEM bf16 causal d64 b2 s256", 2, 256, 256, true, 112);
    testAttention<128, Bf16>("FA-TMEM bf16 dense d128 ragged s130->s300", 1, 130, 300, false, 113);
    testAttention<128, Bf16>("FA-TMEM bf16 causal d128 ragged s300->s200", 2, 300, 200, true, 114);
    // the keys end after a complete part of 32, in the first part of a tile, and one key after a tile
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s300->s160", 1, 300, 160, true, 126);
    testAttention<64, Bf16>("FA-TMEM bf16 dense d64 ragged s67->s224", 1, 67, 224, false, 127);
    testAttention<128, Bf16>("FA-TMEM bf16 causal d128 ragged s200->s20", 1, 200, 20, true, 128);
    testAttention<128, Fp8>("FA-TMEM FP8 causal d128 ragged s260->s129", 1, 260, 129, true, 129);
    testBand<64, Fp8>("FA-TMEM FP8 bias and window 100, dense d64 s300->s400", 300, 400, false, 100, 115);
    testBand<128, Bf16>("FA-TMEM bf16 bias and window 200, causal d128 s500", 500, 500, true, 200, 116);
    // 90 of these rows have no key
    testBand<64, Fp8>("FA-TMEM FP8 bias and window 60, dense d64 s300->s150", 300, 150, false, 60, 124);
    testBand<64, Bf16>("FA-TMEM bf16 bias and window 60, causal d64 s300->s150", 300, 150, true, 60, 125);
    testMarks("FA-TMEM bf16 marks for the keys outside, dense d64 s67->s333", 67, 333, false, 130);
    testMarks("FA-TMEM bf16 marks for the keys outside, causal d64 s300->s200", 300, 200, true, 131);
    testSeparateSum<64, Fp8>("FA-TMEM FP8 the tiles added by an IOp, dense d64 s67->s500", 67, 500, false, 117);
    testSeparateSum<128, Fp8>("FA-TMEM FP8 the tiles added by an IOp, causal d128 s300", 300, 300, true, 118);
    testSeparateSum<128, Bf16>("FA-TMEM bf16 the tiles added by an IOp, causal d128 s200", 200, 200, true, 119);
    testPlainCall<64, 128, Fp8>("FA-TMEM FP8 d64", 120);
    testPlainCall<128, 128, Fp8>("FA-TMEM FP8 d128", 121);
    testPlainCall<64, 128, Bf16>("FA-TMEM bf16 d64", 122);
    testPlainCall<128, 64, Bf16>("FA-TMEM bf16 d128", 123);
    testPeakedRow<128>();
    testPeakedRow<64>();
    testRules<128>();
    testRules<64>();
    if (failures == 0) { return 0; }
    std::cout << failures << " FlashAttentionTmemDPP check(s) FAILED" << std::endl;
    return -1;
}
