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

#ifndef FK_UTEST_FLASH_ATTENTION_WGMMA_TRACE_COMMON_H
#define FK_UTEST_FLASH_ATTENTION_WGMMA_TRACE_COMMON_H

/* Where a kernel of FlashAttentionWgmmaDPP goes wrong.
 *
 * The DPP asks the machine of its products for registers(r) whenever products have written the registers r, or are going to
 * read them. A product around another one (Product, below) has a machine that notes them there, for every thread, in memory
 * of the host, which can be read after an error of the GPU too. The kernel is the same otherwise. On the host every step has an exact value: the scores S = Q K^T of a tile of
 * keys, the probabilities P, the output O before and after the P V of a tile. explain() goes through the steps in the order
 * of the kernel, says which ones are right, and for the first wrong one which thread and which element are wrong first, how
 * the wrong ones are spread, and what the value would be if one part of the product were missing or taken from elsewhere.
 *
 * SERIAL: every group of products is waited for at once. If the kernel is right with it and wrong without, the products are
 * right and their order is not. */

#include <fused_kernel/algorithms/attention/flash_attention_wgmma.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace wgmma_trace {
using namespace fk;

constexpr uint32_t NOT_NOTED = 0xffffffffu;   // the words before the call
constexpr int WORDS = 64;     // the registers of a note: S and O have HEAD_DIM / 2 or keys / 2 of them, P a quarter of the keys

struct Trace {
    uint32_t* words;          // [block][thread][event][WORDS], nullptr: nothing is noted
    int events;               // of a thread
};

template <typename BaseMachine, bool SERIAL>
struct Machine {
    BaseMachine base;
    Trace trace;
    int event;

    __device__ __forceinline__ void fence() { base.fence(); }
    __device__ __forceinline__ void commit() {
        base.commit();
        if constexpr (SERIAL) base.template wait<0>();
    }
    template <int N>
    __device__ __forceinline__ void wait() { base.template wait<N>(); }
    __device__ __forceinline__ uint32_t* next() {
        const size_t thread = (static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        uint32_t* const words = trace.words + (thread * trace.events + event) * WORDS;
        ++event;
        return event <= trace.events ? words : nullptr;
    }
    template <int N>
    __device__ __forceinline__ void registers(float (&r)[N]) {
        base.registers(r);
        if (!trace.words) return;
        if (uint32_t* const words = next()) {
            #pragma unroll
            for (int i = 0; i < N; ++i) words[i] = __float_as_uint(r[i]);
        }
    }
    template <int N>
    __device__ __forceinline__ void registers(uint32_t (&r)[N][4]) {
        base.registers(r);
        if (!trace.words) return;
        if (uint32_t* const words = next()) {
            #pragma unroll
            for (int i = 0; i < 4 * N; ++i) words[i] = r[i / 4][i % 4];
        }
    }
};

template <typename BaseIOp>
struct Params {
    BaseIOp base;
    Trace trace;
};

template <typename BaseIOp, bool SERIAL>
struct Product {
private:
    using SelfType = Product<BaseIOp, SERIAL>;
public:
    FK_STATIC_STRUCT(Product, SelfType)
    static constexpr int DEPTH = BaseIOp::Operation::DEPTH;
    using Parent = BinaryOperation<WgmmaOperands, Params<BaseIOp>, float*, Product<BaseIOp, SERIAL>>;
    DECLARE_BINARY_PARENT
    // The type is written out: the host pass of nvcc does not see the body of a device function
    using MachineType = Machine<std::decay_t<decltype(BaseIOp::Operation::machine(std::declval<const BaseIOp&>()))>, SERIAL>;
    FK_DEVICE_STATIC MachineType machine(const InstantiableType& iop) {
        return { BaseIOp::Operation::machine(iop.params.base), iop.params.trace, 0 };
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) { return input | params.base; }
};

// ---- The host side -------------------------------------------------------------------------------------------------------

// What a call computes, for the exact values. values: Q, K and V
struct Call {
    int headDim, batchHeads, seqQ, seqK;
    bool causal;
    const std::vector<double>* values;
    int rows, keys;       // of a tile
    int cluster;
    bool fp8;             // e4m3: the maxima are lowered by 8 (ScaledShiftedRowMax)

    int blocksWithRows() const { return (seqQ + rows - 1) / rows; }
    int blocks() const { return (blocksWithRows() + cluster - 1) / cluster * cluster; }
    int threads() const { return rows * 2; }
    int firstRow(const int block) const { return (causal ? blocksWithRows() - 1 - block : block) * rows; }
    int tiles(const int block) const {
        if (block >= blocksWithRows()) return 0;
        const int end = std::min(seqQ, firstRow(block) + rows);
        return ((causal ? std::min(seqK, end) : seqK) + keys - 1) / keys;
    }
    int mostTiles() const {
        int most = 0;
        for (int b = 0; b < blocks(); ++b) most = std::max(most, tiles(b));
        return most;
    }
    int events() const { return 6 * mostTiles(); }
};

// The steps of a block, in the order in which the DPP calls registers()
enum class Step { S, P_BEFORE, O_BEFORE, O_AFTER, P_AFTER, S_BEFORE_PACK };
struct Event {
    Step step;
    int tile;
};
inline std::vector<Event> eventsOf(const int tiles) {
    std::vector<Event> events;
    if (tiles == 0) return events;
    events.push_back({ Step::S, 0 });
    for (int i = 0; i < tiles; ++i) {
        events.push_back({ Step::P_BEFORE, i });
        events.push_back({ Step::O_BEFORE, i });
        if (i + 1 < tiles) events.push_back({ Step::S, i + 1 });
        events.push_back({ Step::O_AFTER, i });
        events.push_back({ Step::P_AFTER, i });
        if (i + 1 < tiles) events.push_back({ Step::S_BEFORE_PACK, i + 1 });
    }
    return events;
}

// The exact numbers of one row: the products of its scores, and P and O for every tile
struct ExactRow {
    std::vector<std::vector<double>> s, p, before, after;   // [tile][key or column]
    std::vector<double> sum;                                // of P after a tile, the size of O
};
inline ExactRow exactRow(const Call& c, const int plane, const int row, const int tiles) {
    const int d = c.headDim;
    const double scale = 1.4426950408889634 / std::sqrt(static_cast<double>(d));
    ExactRow r;
    std::vector<double> o(d, 0.0);
    double maximum = -INFINITY, sum = 0.0;
    for (int tile = 0; tile < tiles; ++tile) {
        std::vector<double> s(c.keys, 0.0), p(c.keys, 0.0);
        double tileMax = -INFINITY;
        for (int j = 0; j < c.keys; ++j) {
            const int key = tile * c.keys + j;
            if (key < c.seqK && row < c.seqQ) {
                for (int e = 0; e < d; ++e) {
                    s[j] += c.values[0][(static_cast<size_t>(plane) * c.seqQ + row) * d + e] *
                            c.values[1][(static_cast<size_t>(plane) * c.seqK + key) * d + e];
                }
            }
            if (key < c.seqK && (!c.causal || key <= row)) tileMax = std::max(tileMax, s[j]);
        }
        const double newMaximum = std::max(maximum, tileMax * scale - (c.fp8 ? 8.0 : 0.0));
        const double correction = maximum == -INFINITY ? 0.0 : std::exp2(maximum - newMaximum);
        maximum = newMaximum;
        sum *= correction;
        for (double& x : o) x *= correction;
        r.before.push_back(o);
        for (int j = 0; j < c.keys; ++j) {
            const int key = tile * c.keys + j;
            if (key >= c.seqK || (c.causal && key > row)) continue;
            p[j] = std::exp2(s[j] * scale - maximum);
            sum += p[j];
            for (int e = 0; e < d; ++e) o[e] += p[j] * c.values[2][(static_cast<size_t>(plane) * c.seqK + key) * d + e];
        }
        r.s.push_back(s);
        r.p.push_back(p);
        r.after.push_back(o);
        r.sum.push_back(sum);
    }
    return r;
}

inline float fromE4m3(const uint32_t byte) {
    __nv_fp8_e4m3 x;
    x.__x = static_cast<__nv_fp8_storage_t>(byte);
    return static_cast<float>(x);
}

// One value of a note: the row in the block, the key or the column, and the value. S and O are m16n8 fragments of floats, P
// is the A fragments of P V, two bf16 or four e4m3 in a register
struct Value {
    int row, column;
    double value;
};
inline std::vector<Value> valuesOf(const Call& c, const Step step, const int thread, const uint32_t* words) {
    const int warp = thread / 32, lane = thread % 32, t = lane % 4, first = warp * 16 + lane / 4;
    std::vector<Value> values;
    if (step == Step::S || step == Step::S_BEFORE_PACK || step == Step::O_BEFORE || step == Step::O_AFTER) {
        const int n = step == Step::S || step == Step::S_BEFORE_PACK ? c.keys : c.headDim;
        for (int i = 0; i < n / 2; ++i) {
            float x;
            memcpy(&x, &words[i], sizeof(x));
            values.push_back({ first + 8 * (i / 2 % 2), i / 4 * 8 + 2 * t + i % 2, x });
        }
    } else if (c.fp8) {
        for (int i = 0; i < c.keys / 8; ++i) {
            for (int b = 0; b < 4; ++b) {   // the order of the keys in the fragment, see turnV of the DPP
                const int key = i / 4 * 32 + i / 2 % 2 * 16 + 2 * t + b % 2 + 8 * (b / 2);
                values.push_back({ first + 8 * (i % 2), key, fromE4m3(words[i] >> (8 * b) & 0xff) });
            }
        }
    } else {
        for (int i = 0; i < c.keys / 4; ++i) {
            for (int h = 0; h < 2; ++h) {
                const uint32_t bits = (words[i] >> (16 * h) & 0xffff) << 16;
                float x;
                memcpy(&x, &bits, sizeof(x));
                values.push_back({ first + 8 * (i % 2), i / 4 * 16 + i / 2 % 2 * 8 + 2 * t + h, x });
            }
        }
    }
    return values;
}

inline std::string nameOf(const Event& e, const int keys) {
    const std::string of = " keys " + std::to_string(e.tile * keys) + " to " + std::to_string((e.tile + 1) * keys - 1);
    switch (e.step) {
        case Step::S: return "S = Q K^T of the" + of;
        case Step::P_BEFORE: return "P of the" + of + " (the softmax)";
        case Step::O_BEFORE: return "O before the P V of the" + of + " (rescaled)";
        case Step::O_AFTER: return "O after the P V of the" + of;
        case Step::S_BEFORE_PACK: return "the softmax of the" + of + ", in fp32";
        default: return "P of the" + of + ", after its P V";
    }
}

/* Goes through the steps of a trace and prints one line for each. Returns the number of wrong steps. A step is wrong if a
 * value of it differs from the exact one by more than the precision of the types allows. With e4m3 that is the precision of
 * sums that keep about 14 bits, as the ones of Hopper: the same kernel, with its loads replaced, was executed on an RTX
 * 4090, whose FP8 sums keep 14 bits. Over 8 million scores for each HEAD_DIM S was up to 0.0096 away from the exact numbers,
 * and O up to 0.02 times the sum of its row. Both limits are three times as much. */
constexpr double ALLOWED_S_E4M3 = 0.03, ALLOWED_O_E4M3 = 0.06, ALLOWED_S_BF16 = 1e-3, ALLOWED_O_BF16 = 6e-3;
inline int explain(const std::string& name, const Call& c, const uint32_t* words) {
    std::cout << "steps of " << name << std::endl;
    if (c.fp8) {
        std::cout << "  (e4m3: the allowed differences are the ones of sums that keep 14 bits: S " << ALLOWED_S_E4M3 << ", O "
                  << ALLOWED_O_E4M3 << " times the sum of the row)" << std::endl;
    }
    const int events = c.events();
    int wrongSteps = 0;
    std::map<std::pair<int, int>, ExactRow> rows;
    const auto exact = [&](const int plane, const int row, const int tiles) -> const ExactRow& {
        auto& r = rows[{ plane, row }];
        if (r.s.empty()) r = exactRow(c, plane, row, tiles);
        return r;
    };
    const std::vector<Event> all = eventsOf(c.mostTiles());
    // the steps in the order of the block with the most tiles; the others have fewer of them, in the same order
    for (const Event& step : all) {
        size_t compared = 0, wrong = 0, notReached = 0;
        double largest = 0.0;
        std::string firstWrong;
        std::map<int, size_t> byWarp, byFragment, byColumn;
        for (int plane = 0; plane < c.batchHeads; ++plane) {
            for (int block = 0; block < c.blocks(); ++block) {
                const int tiles = c.tiles(block);
                const std::vector<Event> mine = eventsOf(tiles);
                const auto at = std::find_if(mine.begin(), mine.end(),
                                             [&](const Event& e) { return e.step == step.step && e.tile == step.tile; });
                if (at == mine.end()) continue;
                const size_t event = at - mine.begin();
                for (int thread = 0; thread < c.threads(); ++thread) {
                    const uint32_t* const note =
                        &words[(((static_cast<size_t>(plane) * c.blocks() + block) * c.threads() + thread) * events + event) *
                               WORDS];
                    if (std::all_of(note, note + 8, [](const uint32_t word) { return word == NOT_NOTED; })) {
                        ++notReached;
                        continue;
                    }
                    int reg = 0;
                    for (const Value& v : valuesOf(c, step.step, thread, note)) {
                        const int row = c.firstRow(block) + v.row;
                        const ExactRow& r = exact(plane, row, tiles);
                        double right = 0.0, tolerance = 0.0;
                        if (step.step == Step::S) {
                            right = r.s[step.tile][v.column];
                            tolerance = c.fp8 ? ALLOWED_S_E4M3 : ALLOWED_S_BF16;
                        } else if (step.step == Step::O_BEFORE || step.step == Step::O_AFTER) {
                            right = (step.step == Step::O_BEFORE ? r.before : r.after)[step.tile][v.column];
                            tolerance = (c.fp8 ? ALLOWED_O_E4M3 : ALLOWED_O_BF16) * r.sum[step.tile] + 1e-6;
                        } else {
                            right = r.p[step.tile][v.column];
                            tolerance = c.fp8 ? 0.08 * right + 2e-3 : 0.01 * right + 1e-6;
                        }
                        ++compared;
                        const double difference = std::abs(v.value - right);
                        if (!(difference <= tolerance)) {
                            ++wrong;
                            ++byWarp[thread / 32];
                            ++byFragment[v.column / 8];
                            ++byColumn[v.column % 8];
                            if (firstWrong.empty()) {
                                std::ostringstream text;
                                text << "head " << plane << ", block " << block << ", thread " << thread << " (warp " << thread / 32
                                     << ", lane " << thread % 32 << "), value " << reg << ": query " << row
                                     << (step.step == Step::O_BEFORE || step.step == Step::O_AFTER ? ", column " : ", key ")
                                     << (step.step == Step::O_BEFORE || step.step == Step::O_AFTER ? 0 : step.tile * c.keys) + v.column
                                     << ": got " << v.value << ", exact " << right;
                                if (step.step == Step::S) {
                                    // other values that the products could have given: another key or row of this tile, or
                                    // a sum without some of the elements
                                    const int depth = c.fp8 ? 32 : 16, d = c.headDim;
                                    for (int other = 0; other < c.keys; ++other) {
                                        if (std::abs(r.s[step.tile][other] - v.value) < 1e-5) text << "; it is the value of key " << step.tile * c.keys + other;
                                    }
                                    for (int other = 0; other < c.rows; ++other) {
                                        const ExactRow& o = exact(plane, c.firstRow(block) + other, tiles);
                                        if (std::abs(o.s[step.tile][v.column] - v.value) < 1e-5) text << "; it is the value of query " << c.firstRow(block) + other;
                                    }
                                    const int key = step.tile * c.keys + v.column;
                                    double before = 0.0;
                                    for (int first = 0; first < d && key < c.seqK && row < c.seqQ; first += depth) {
                                        double part = 0.0;
                                        for (int e = first; e < first + depth; ++e) {
                                            part += c.values[0][(static_cast<size_t>(plane) * c.seqQ + row) * d + e] *
                                                    c.values[1][(static_cast<size_t>(plane) * c.seqK + key) * d + e];
                                        }
                                        if (std::abs(right - part - v.value) < 1e-4) text << "; it is right without the elements " << first << " to " << first + depth - 1;
                                        if (std::abs(part - v.value) < 1e-4) text << "; it is the sum of the elements " << first << " to " << first + depth - 1 << " alone";
                                        before += part;
                                        if (first + depth < d && std::abs(before - v.value) < 1e-4) text << "; it is the sum of the elements 0 to " << first + depth - 1;
                                    }
                                }
                                firstWrong = text.str();
                            }
                        } else {
                            largest = std::max(largest, difference / tolerance);
                        }
                        ++reg;
                    }
                }
            }
        }
        if (notReached != 0) {
            std::cout << "  " << notReached << " threads did not get to " << nameOf(step, c.keys) << std::endl;
            if (compared == 0) return wrongSteps + 1;
        }
        if (wrong == 0) {
            std::cout << "  right  " << nameOf(step, c.keys) << ": " << compared << " values, the largest difference is "
                      << std::lround(100 * largest) << " % of the allowed one" << std::endl;
            continue;
        }
        ++wrongSteps;
        std::cout << "  WRONG  " << nameOf(step, c.keys) << ": " << wrong << " of " << compared << " values. First: " << firstWrong << std::endl;
        if (wrongSteps == 1) {
            const auto list = [&](const char* what, const std::map<int, size_t>& counts) {
                std::cout << "         wrong values by " << what << ":";
                for (const auto& [index, count] : counts) std::cout << " " << index << ":" << count;
                std::cout << std::endl;
            };
            list("warp", byWarp);
            list("fragment of 8 keys or columns", byFragment);
            list("place in the fragment", byColumn);
        }
    }
    return wrongSteps;
}
}  // namespace wgmma_trace

#endif // FK_UTEST_FLASH_ATTENTION_WGMMA_TRACE_COMMON_H
