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

// A wait of a thread that takes longer gives up: the kernel ends, and the test says it. 2 seconds on an H200; more for the GPUs
// on which a load to another block takes 60 ms
#if defined(FKL_TEST_WGMMA)
#define FK_WGMMA_WAIT_CYCLES 4000000000ll
#else
#define FK_WGMMA_WAIT_CYCLES 60000000000ll
#endif
#include <fused_kernel/core/execution_model/executors.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/attention/flash_attention_wgmma.h>

#include "utest_flash_attention_wgmma_common.h"
#include "utest_flash_attention_wgmma_trace_common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

/* The kernels of FlashAttentionWgmmaDPP on a GPU of compute capability 9.0 or later, as the RTX 5050 (sm_120).
 *
 * The products are the stand-in of utest_flash_attention_wgmma_common.h, on the tensor cores of the GPU with mma.sync. All the
 * rest is what a GPU with wgmma executes: the executor with its tensor maps and its launch, the clusters, the loads and their
 * barriers, the descriptors, the softmax, the turn of V, the output. Every call is made with the products complete at once,
 * and late (only at the wait).
 *
 * With FKL_TEST_WGMMA defined, in a build for sm_90a, the same calls are also made with the real products, WgmmaBf16 and
 * WgmmaE4m3.
 *
 * The first part of the test (testSteps) says where a kernel goes wrong, for the first run on a new GPU. It executes four
 * forms of the same call, each with one thing more than the one before:
 *   1. the stand-in, complete at once           the loads, the barriers, the tiles in shared memory, the softmax, the output
 *   2. the stand-in, late                       the order of the work
 *   3. the real products, each group awaited    the instruction: descriptors, fragments
 *   4. the real products as in a user's call    several groups of products at the same time
 * and compares every step of every thread with exact numbers (utest_flash_attention_wgmma_trace_common.h). A wait that never
 * ends gives up after a while, and the test says which one. After an error of the GPU the process cannot go on: the parts of
 * the test can be executed one by one with FKL_TEST_ONLY in the environment, for example "steps", "shapes, e4m3" or
 * "steps, bf16, HEAD_DIM 64".
 *
 * References: the attention in double precision, and FlashAttentionMmaDPP with the same tiles of keys. The second one makes the
 * same operations in the same order, so the stand-in has to give the same bits. The real products may add in another order.
 * With e4m3 they also keep fewer bits of a sum (about 14 on Hopper) than the products of the second one, which the compiler
 * makes of half-precision products for compute capability 9.0.
 *
 * A GPU that is not of compute capability 9.0 can take 60 ms for a load to another block (measured on an RTX 5050). There the
 * longest calls are not made in clusters, unless the environment has FKL_TEST_ALL_CLUSTERS. */

namespace fk {
namespace {

constexpr float LOG2_E = 1.4426950408889634f;
constexpr size_t GUARD = 256;    // elements after the output that nobody may write

int failures = 0;
void check(const std::string& name, const bool ok, const std::string& detail) {
    std::cout << (ok ? "ok   " : "FAIL ") << name << ": " << detail << std::endl;
    failures += ok ? 0 : 1;
}

// Whether FKL_TEST_ONLY, a piece of text, is in the name of a part of the test
bool wanted(const std::string& part) {
    const char* const only = std::getenv("FKL_TEST_ONLY");
    return only == nullptr || part.find(only) != std::string::npos;
}

struct Bf16Format {
    using Element = __nv_bfloat16;
    using Stored = Element;              // of K and V
    using Real = WgmmaBf16;
    static constexpr const char* NAME = "bf16";
    static constexpr double TOLERANCE = 3e-3;                                  // to the exact output
    static constexpr double LARGEST_TO_MMA = 2e-3, MEAN_TO_MMA = 1e-4;         // of the real products
    static Element from(const float x) { return __float2bfloat16(x); }
    static double value(const Element x) { return __bfloat162float(x); }
    static auto mma() { return MmaBf16::build(); }
    static auto pack() { return PackBf16x2::build(); }
    static auto rowMax(const float scale) { return ScaledRowMax::build(scale); }
};
struct E4m3Format {
    using Element = __nv_fp8_e4m3;
    using Stored = Element;
    using Real = WgmmaE4m3;
    static constexpr const char* NAME = "e4m3";
    static constexpr double TOLERANCE = 5e-2;
    // Three times what sums of 14 bits do: the stand-in on an RTX 4090 (14 bits) against the one on an RTX 5050 (24), the same
    // calls: 0.011 in one value and 0.00007 in the mean of a call
    static constexpr double LARGEST_TO_MMA = 3.5e-2, MEAN_TO_MMA = 2.1e-4;
    static Element from(const float x) { return Element(x); }
    static double value(const Element x) { return static_cast<float>(x); }
    static auto mma() { return MmaE4m3::build(); }
    static auto pack() { return PackE4m3x4::build(); }
    static auto rowMax(const float scale) { return ScaledShiftedRowMax::build({ scale, 8.f }); }
};

// Products in bf16, with K and V stored in e4m3 and one scale for each token, which their stages convert to bf16
struct StoredE4m3Format : Bf16Format {
    using Stored = __nv_fp8_e4m3;
    static constexpr const char* NAME = "bf16 with K and V stored in e4m3";
};
// Whether K and V have a stage
template <typename Format>
constexpr bool STAGED = !std::is_same_v<typename Format::Stored, typename Format::Element>;

struct Shape {
    int bh, seqQ, seqK;
    bool causal;
};
std::string nameOf(const Shape& s) {
    return std::to_string(s.bh) + " heads, " + std::to_string(s.seqQ) + " queries, " + std::to_string(s.seqK) + " keys" +
           (s.causal ? ", causal" : "");
}

template <typename T>
struct Buffer {
    T* data = nullptr;
    size_t n;
    explicit Buffer(const std::vector<T>& host) : n(host.size()) {
        gpuErrchk(cudaMalloc(&data, n * sizeof(T)));
        gpuErrchk(cudaMemcpy(data, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const size_t count, const int byte) : n(count) {
        gpuErrchk(cudaMalloc(&data, n * sizeof(T)));
        gpuErrchk(cudaMemset(data, byte, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    std::vector<T> download() const {
        std::vector<T> host(n);
        gpuErrchk(cudaMemcpy(host.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

// Q, K and V of a Shape: random elements in [-1, 1], on the GPU, and their exact values
template <typename Format>
struct Inputs {
    using T = typename Format::Element;
    using S = typename Format::Stored;
    Shape shape;
    int headDim;
    std::vector<double> values[3];
    std::vector<T> q;
    std::vector<S> kv[2];
    std::vector<float> scales[2];        // of the tokens of K and V, with STAGED
    Inputs(const Shape& ofThese, const int d) : shape(ofThese), headDim(d) {
        std::mt19937 generator(1000 * d + shape.seqQ + 7 * shape.seqK);
        std::uniform_real_distribution<float> uniform(-1.f, 1.f);
        for (int t = 0; t < 3; ++t) {
            const size_t n = static_cast<size_t>(shape.bh) * (t == 0 ? shape.seqQ : shape.seqK) * d;
            for (size_t i = 0; i < n; ++i) {
                const float x = uniform(generator);
                if constexpr (STAGED<Format>) {
                    if (t > 0) {
                        // the largest e4m3 value is 448, and the scales of two tokens differ by a factor of up to 8
                        if (i % d == 0) scales[t - 1].push_back((0.5625f + 0.4375f * uniform(generator)) / 448.f);
                        kv[t - 1].push_back(S(448.f * x));
                        const float stored = static_cast<float>(kv[t - 1].back()) * scales[t - 1].back();
                        values[t].push_back(Format::value(Format::from(stored)));
                        continue;
                    }
                }
                if (t == 0) q.push_back(Format::from(x));
                else if constexpr (!STAGED<Format>) kv[t - 1].push_back(Format::from(x));
                values[t].push_back(Format::value(Format::from(x)));
            }
        }
    }
};

// softmax(q k^T / sqrt(d)) v in double; causal: key j <= query i
template <typename Format>
std::vector<double> reference(const Inputs<Format>& in) {
    const Shape s = in.shape;
    const int d = in.headDim;
    std::vector<double> o(static_cast<size_t>(s.bh) * s.seqQ * d, 0.0);
    std::atomic<int> next{ 0 };
    const auto rows = [&] {
        std::vector<double> score(s.seqK);
        for (int r = next++; r < s.bh * s.seqQ; r = next++) {
            const int b = r / s.seqQ, i = r % s.seqQ;
            const double* const query = &in.values[0][static_cast<size_t>(r) * d];
            const double* const k = &in.values[1][static_cast<size_t>(b) * s.seqK * d];
            const double* const v = &in.values[2][static_cast<size_t>(b) * s.seqK * d];
            double* const out = &o[static_cast<size_t>(r) * d];
            const int keys = s.causal ? std::min(s.seqK, i + 1) : s.seqK;
            double maximum = -INFINITY, sum = 0.0;
            for (int j = 0; j < keys; ++j) {
                double dot = 0.0;
                for (int c = 0; c < d; ++c) dot += query[c] * k[static_cast<size_t>(j) * d + c];
                score[j] = dot / std::sqrt(static_cast<double>(d));
                maximum = std::max(maximum, score[j]);
            }
            for (int j = 0; j < keys; ++j) {
                const double p = std::exp(score[j] - maximum);
                sum += p;
                for (int c = 0; c < d; ++c) out[c] += p * v[static_cast<size_t>(j) * d + c];
            }
            for (int c = 0; c < d; ++c) out[c] /= sum;
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) threads.emplace_back(rows);
    for (std::thread& thread : threads) thread.join();
    return o;
}

// The DPPs of the test, as templates of the types of the IOps
template <int HEAD_DIM, int CLUSTER, int TILE_KEYS, int TILE_ROWS = 0>
struct Wgmma_ {
    template <typename... IOps>
    using DPP = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, IOps..., TILE_ROWS, TILE_KEYS>;
};
template <int HEAD_DIM, int CLUSTER>
struct ShortWgmma {
    template <typename...>
    using DPP = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER>;
};
template <int HEAD_DIM, int TILE_KEYS, bool STAGE_KV>
struct Mma {
    template <typename... IOps>
    using DPP = FlashAttentionMmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, AttentionStaging::COPY,
                                     STAGE_KV ? AttentionStaging::COPY_THEN_STAGE : AttentionStaging::COPY, IOps..., 64, TILE_KEYS, 4>;
};

// One call of a DPP on the inputs, with an output of floats
template <typename Dpp, int HEAD_DIM, typename Format, typename Products, typename Epilogue>
std::vector<float> attention(const Inputs<Format>& in, const Products& products, const Epilogue& epilogue) {
    using T = typename Format::Element;
    using S = typename Format::Stored;
    const Shape s = in.shape;
    const Buffer<T> q(in.q);
    const Buffer<S> k(in.kv[0]), v(in.kv[1]);
    const Buffer<float> kScales(STAGED<Format> ? in.scales[0] : std::vector<float>(1)),
                        vScales(STAGED<Format> ? in.scales[1] : std::vector<float>(1));
    const Buffer<float> out(static_cast<size_t>(s.bh) * s.seqQ * HEAD_DIM + GUARD, 0xff);   // NaN
    const float scale = LOG2_E / std::sqrt(static_cast<float>(HEAD_DIM));
    Stream stream;
    const auto execute = [&](const auto&... iOps) {
        executeOperations<typename Dpp::template DPP<std::decay_t<decltype(iOps)>...>>(
            stream, FlashAttentionMmaDetails{ s.bh, s.seqQ, s.seqK, s.causal }, iOps...);
    };
    const auto stage = [&](const Buffer<float>& scales) {
        if constexpr (STAGED<Format>) return TokenDequantStage<S>::build({ scales.data, s.seqK });
        else return NoStage{};
    };
    execute(makeAttentionRead<T>(q.data, s.bh, s.seqQ, HEAD_DIM), makeAttentionRead<S>(k.data, s.bh, s.seqK, HEAD_DIM),
            makeAttentionRead<S>(v.data, s.bh, s.seqK, HEAD_DIM), make_tuple(NoStage{}, stage(kScales), stage(vScales)), products,
            make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                       Format::rowMax(scale), Exp2Difference::build(), MaxChanged::build(), Exp2ScaledProbability::build(scale),
                       Exp2ScaledEdgeProbability::build(scale), Add<float, float, float, UnaryType>::build(),
                       Mul<float, float, float, UnaryType>::build(), Format::pack(), InvSum::build(),
                       Mul<float, float, float, UnaryType>::build().then(epilogue)),
            PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
                reinterpret_cast<float2*>(out.data),
                PtrDims<ND::_3D>(HEAD_DIM / 2, s.seqQ, s.bh, 1, HEAD_DIM * sizeof(float)) }));
    stream.sync();
    gpuErrchk(cudaGetLastError());
    return out.download();
}

struct Difference {
    double largest = 0.0, mean = 0.0;
    size_t notWritten = 0, writtenAfter = 0;
    bool within(const double tolerance) const { return largest <= tolerance && notWritten == 0 && writtenAfter == 0; }
    std::string text() const {
        return "largest difference " + std::to_string(largest) + ", mean " + std::to_string(mean) + ", " + std::to_string(notWritten) +
               " elements not written or NaN, " + std::to_string(writtenAfter) + " written after the end";
    }
};
template <typename Reference>
Difference compare(const std::vector<float>& got, const std::vector<Reference>& expected) {
    Difference d;
    const size_t n = got.size() - GUARD;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(got[i])) {
            ++d.notWritten;
            continue;
        }
        const double difference = std::abs(static_cast<double>(got[i]) - static_cast<double>(expected[i]));
        d.largest = std::max(d.largest, difference);
        d.mean += difference / static_cast<double>(n);
    }
    for (size_t i = n; i < got.size(); ++i) d.writtenAfter += std::isnan(got[i]) ? 0 : 1;
    return d;
}

// The step after the attention: none, or 1.5 o - 0.25, two operations fused in the kernel
auto nothing() { return Mul<float>::build(1.f); }
auto affine() { return Mul<float>::build(1.5f).then(Add<float>::build(-0.25f)); }

// The keys of a tile in this test. In a build for the real products they are the ones of the short type, so that the kernels
// of the test are the ones that a program executes. For the other GPUs, which can have only 99 KB of shared memory for a
// block, they are 64 where 128 do not fit; and with converted K and V and a HEAD_DIM of 128 the tiles of Q have 64 rows there
#if defined(FKL_TEST_WGMMA)
template <int HEAD_DIM, typename Format>
constexpr int KEYS = 128;
template <int HEAD_DIM, typename Format>
constexpr int ROWS = flashAttentionWgmmaRows(HEAD_DIM, STAGED<Format>);
#else
template <int HEAD_DIM, typename Format>
constexpr int KEYS = HEAD_DIM == 128 || STAGED<Format> ? 64 : 128;
template <int HEAD_DIM, typename Format>
constexpr int ROWS = HEAD_DIM == 128 && STAGED<Format> ? 64 : flashAttentionWgmmaRows(HEAD_DIM, STAGED<Format>);
#endif

// A call with the stand-in of the products, complete at once or late. mistakes: what its waits have found
template <int HEAD_DIM, int CLUSTER, int TILE_KEYS, typename Format, typename Epilogue>
std::vector<float> withStandIn(const Inputs<Format>& in, const Epilogue& epilogue, const bool late, uint32_t& mistakes,
                               const wgmma_standin::Mistake mistake = wgmma_standin::Mistake::NONE) {
    constexpr int TILE_ROWS = ROWS<HEAD_DIM, Format>;
    const int rows = TILE_ROWS, blocks = ((in.shape.seqQ + rows - 1) / rows + CLUSTER - 1) / CLUSTER * CLUSTER;
    const Buffer<wgmma_standin::Pending> pending(late ? static_cast<size_t>(blocks) * in.shape.bh * rows * 2 : 1, 0);
    const Buffer<uint32_t> count(1, 0);
    const wgmma_standin::Memory memory{ late ? pending.data : nullptr, count.data, mistake };
    const auto product = wgmma_standin::Product<typename Format::Element>::build(memory);
    const std::vector<float> got =
        attention<Wgmma_<HEAD_DIM, CLUSTER, TILE_KEYS, TILE_ROWS>, HEAD_DIM>(in, make_tuple(product, product), epilogue);
    mistakes = count.download()[0];
    return got;
}

template <int HEAD_DIM, int CLUSTER, typename Format>
void testShape(const Inputs<Format>& in, const std::vector<double>& exact, const std::vector<float>& mma,
               const std::vector<double>& exactAffine, const bool slow = false) {
    constexpr int TILE_KEYS = KEYS<HEAD_DIM, Format>;
    const std::string name = std::string(Format::NAME) + ", HEAD_DIM " + std::to_string(HEAD_DIM) + ", " + nameOf(in.shape) +
                             (CLUSTER == 1 ? "" : ", clusters of " + std::to_string(CLUSTER));
    const auto report = [&](const std::string& how, const std::vector<float>& got, const uint32_t mistakes,
                            const double toleranceToMma, [[maybe_unused]] const double meanToMma = 0.0) {
        const Difference toMma = compare(got, mma);
        const Difference toExact = exact.empty() ? toMma : compare(got, exact);
        check(name + ", " + how,
              toExact.within(Format::TOLERANCE) && toMma.within(toleranceToMma) && toMma.mean <= meanToMma && mistakes == 0,
              toExact.text() + "; to FlashAttentionMmaDPP " + std::to_string(toMma.largest) + ", mean " +
              std::to_string(toMma.mean) + "; " + std::to_string(mistakes) + " mistakes");
    };
    uint32_t mistakes = 0;
    if (!slow) {
        const std::vector<float> atOnce = withStandIn<HEAD_DIM, CLUSTER, TILE_KEYS>(in, nothing(), false, mistakes);
        report("products at once", atOnce, mistakes, 0.0);
    }
    const std::vector<float> late = withStandIn<HEAD_DIM, CLUSTER, TILE_KEYS>(in, nothing(), true, mistakes);
    report("products late", late, mistakes, 0.0);
    if (!exactAffine.empty() && !slow) {
        const Difference d = compare(withStandIn<HEAD_DIM, CLUSTER, TILE_KEYS>(in, affine(), true, mistakes), exactAffine);
        check(name + ", 1.5 o - 0.25 fused", d.within(1.5 * Format::TOLERANCE) && mistakes == 0, d.text());
    }
#if defined(FKL_TEST_WGMMA)
    using Real = typename Format::Real;
    const auto products = make_tuple(Real::build(), Real::build());
    report("real products", attention<ShortWgmma<HEAD_DIM, CLUSTER>, HEAD_DIM>(in, products, nothing()), 0,
           Format::LARGEST_TO_MMA, Format::MEAN_TO_MMA);
#endif
}

template <int HEAD_DIM, typename Format>
void testShapes(const std::vector<Shape>& shapes, const bool nativeClusters) {
    if (!wanted(std::string("shapes, ") + Format::NAME + ", HEAD_DIM " + std::to_string(HEAD_DIM))) return;
    for (const Shape& shape : shapes) {
        const Inputs<Format> in(shape, HEAD_DIM);
        const auto mmaProducts = make_tuple(Format::mma(), Format::mma());
        const std::vector<float> mma =
            attention<Mma<HEAD_DIM, KEYS<HEAD_DIM, Format>, STAGED<Format>>, HEAD_DIM>(in, mmaProducts, nothing());
        std::vector<double> exact, exactAffine;
        if (static_cast<double>(shape.bh) * shape.seqQ * shape.seqK < 2e7) {   // the longest ones have only the other DPP
            exact = reference(in);
            for (const double o : exact) exactAffine.push_back(1.5 * o - 0.25);
        }
        testShape<HEAD_DIM, 1>(in, exact, mma, exactAffine);
        const int rows = ROWS<HEAD_DIM, Format>, clusters = (shape.seqQ + 2 * rows - 1) / (2 * rows);
        const int loads = shape.bh * clusters * (shape.seqK / KEYS<HEAD_DIM, Format> + 1) * (shape.causal ? 1 : 2);
        const bool all = nativeClusters || std::getenv("FKL_TEST_ALL_CLUSTERS") != nullptr;
        if (all || loads <= 250) {
            testShape<HEAD_DIM, 2>(in, exact, mma, exactAffine, !all && loads > 50);
        } else {
            std::cout << "left out: " << Format::NAME << ", HEAD_DIM " << HEAD_DIM << ", " << nameOf(shape)
                      << ", clusters of 2, " << loads << " loads to other blocks" << std::endl;
        }
    }
}

/* The tiles of Q have 192 rows with HEAD_DIM 64 and 128 rows with HEAD_DIM 128, the ones of K and V 128 keys, or 64. Shapes with an even and
 * an odd number of tiles of Q (then a cluster has a block without rows), with rows only for a part of the last tile; more keys
 * than queries, and fewer; one block, one row, one key. 512, 2048 and 8192 queries are 3, 11 and 43 tiles of 192. */
const std::vector<Shape>& shapes() {
    static const std::vector<Shape> all{
        { 3, 384, 384, false }, { 3, 384, 384, true },  { 3, 512, 512, false },   { 3, 512, 512, true },
        { 2, 768, 768, true },  { 2, 640, 640, false }, { 2, 640, 640, true },    { 2, 256, 1024, false },
        { 2, 200, 333, false }, { 2, 333, 200, false }, { 2, 517, 517, true },    { 2, 200, 333, true },
        { 2, 333, 200, true },  { 5, 16, 700, false },  { 3, 1, 1, true },        { 3, 1, 65, false },
        { 2, 129, 31, true },   { 2, 385, 129, false }, { 2, 900, 257, true },    { 2, 577, 1000, true },
        { 2, 2048, 2048, false }, { 2, 2048, 2048, true }, { 1, 8192, 8192, false }, { 1, 8192, 8192, true } };
    return all;
}

// ---- Where a kernel goes wrong

// Memory of the host that the GPU can write. It can be read after an error of the GPU
template <typename T>
struct HostBuffer {
    T* data = nullptr;
    size_t n;
    HostBuffer(const size_t count, const int byte) : n(count) {
        gpuErrchk(cudaHostAlloc(reinterpret_cast<void**>(&data), n * sizeof(T), cudaHostAllocMapped));
        std::memset(data, byte, n * sizeof(T));
    }
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    ~HostBuffer() { cudaFreeHost(data); }
};

// A wait of the last kernel that gave up, or nothing
attention_wgmma_detail::AbandonedWait*& noteOfWaits() {
    static attention_wgmma_detail::AbandonedWait* note = nullptr;
    return note;
}
void watchTheWaits() {
    auto*& note = noteOfWaits();
    gpuErrchk(cudaHostAlloc(reinterpret_cast<void**>(&note), sizeof(*note), cudaHostAllocMapped));
    std::memset(note, 0, sizeof(*note));
    gpuErrchk(cudaMemcpyToSymbol(attention_wgmma_detail::abandonedWait, &note, sizeof(note)));
}
std::string abandoned() {
    if (noteOfWaits() == nullptr || noteOfWaits()->happened == 0) return "";
    const attention_wgmma_detail::AbandonedWait wait = *noteOfWaits();
    std::memset(noteOfWaits(), 0, sizeof(wait));
    const uint32_t none = 0;
    cudaMemcpyToSymbol(attention_wgmma_detail::abandonedWaits, &none, sizeof(none));   // an error of the GPU does not matter here
    static const char* const NAMES[] = { "the load of Q", "the load of K, even tiles", "the load of K, odd tiles",
                                         "the load of V, even tiles", "the load of V, odd tiles", "V turned or converted, even tiles",
                                         "V turned or converted, odd tiles", "the buffer for V turned or converted is free, even tiles",
                                         "the buffer for V turned or converted is free, odd tiles", "", "", "", "",
                                         "K converted, even tiles", "K converted, odd tiles",
                                         "the buffer for K converted is free, even tiles",
                                         "the buffer for K converted is free, odd tiles", "the scales of K, even tiles",
                                         "the scales of K, odd tiles", "the scales of V, even tiles", "the scales of V, odd tiles" };
    const uint32_t index = wait.barrier % 1024 / 8;   // the barriers come after the tiles, at a multiple of 1024 bytes
    return "a wait gave up: block (" + std::to_string(wait.blockX) + ", " + std::to_string(wait.blockY) + "), thread " +
           std::to_string(wait.thread) + ", for the phase " + std::to_string(wait.phase) + " of the barrier of " +
           (index < 21 ? NAMES[index] : "the address " + std::to_string(wait.barrier));
}

// One form of a call: executes it, compares the output, and if it is wrong, or always, goes through the steps
template <int HEAD_DIM, int CLUSTER, int TILE_KEYS, bool SERIAL, typename Format, typename BaseIOp>
bool stepsOf(const std::string& name, const Inputs<Format>& in, const std::vector<double>& exact, const BaseIOp& base,
             const bool always) {
    using Traced = wgmma_trace::Product<BaseIOp, SERIAL>;
    const Shape s = in.shape;
    const wgmma_trace::Call call{ HEAD_DIM, s.bh, s.seqQ, s.seqK, s.causal, in.values, ROWS<HEAD_DIM, Format>,
                                  TILE_KEYS, CLUSTER, sizeof(typename Format::Element) == 1 };
    const HostBuffer<uint32_t> words(static_cast<size_t>(s.bh) * call.blocks() * call.threads() * call.events() * wgmma_trace::WORDS, 0xff);
    const auto product = Traced::build(wgmma_trace::Params<BaseIOp>{ base, { words.data, call.events() } });
    std::vector<float> got;
    try {
        got = attention<Wgmma_<HEAD_DIM, CLUSTER, TILE_KEYS, ROWS<HEAD_DIM, Format>>, HEAD_DIM>(in, make_tuple(product, product),
                                                                                               nothing());
    } catch (const std::exception& e) {
        const std::string waits = abandoned();
        check(name, false, std::string(e.what()) + (waits.empty() ? "" : ". " + waits));
        wgmma_trace::explain(name, call, words.data);
        std::cout << "The GPU cannot be used any more in this process: the rest of the test is left out. FKL_TEST_ONLY chooses parts"
                  << std::endl;
        std::cout.flush();
        std::_Exit(1);
    }
    const Difference d = compare(got, exact);
    const std::string waits = abandoned();
    const bool ok = d.within(Format::TOLERANCE) && waits.empty();
    std::string first;
    for (size_t i = 0; i + GUARD < got.size() && first.empty(); ++i) {
        if (!(std::abs(got[i] - exact[i]) <= Format::TOLERANCE)) {
            const size_t row = i / HEAD_DIM;
            first = ". First wrong value: head " + std::to_string(row / s.seqQ) + ", query " + std::to_string(row % s.seqQ) +
                    ", column " + std::to_string(i % HEAD_DIM) + ": got " + std::to_string(got[i]) + ", exact " + std::to_string(exact[i]);
        }
    }
    check(name, ok, d.text() + first + (waits.empty() ? "" : ". " + waits));
    if (!ok || always) wgmma_trace::explain(name, call, words.data);
    return ok;
}

template <int HEAD_DIM, int CLUSTER, typename Format>
void testStepsOf(const Shape& shape, const bool always) {
    constexpr int TILE_KEYS = KEYS<HEAD_DIM, Format>;
    const Inputs<Format> in(shape, HEAD_DIM);
    const std::vector<double> exact = reference(in);
    const std::string name = std::string(Format::NAME) + ", HEAD_DIM " + std::to_string(HEAD_DIM) + ", " + nameOf(shape) +
                             (CLUSTER == 1 ? "" : ", clusters of 2");
    using StandIn = wgmma_standin::Product<typename Format::Element>;
    const Buffer<uint32_t> count(1, 0);
    const int rows = ROWS<HEAD_DIM, Format>;
    const Buffer<wgmma_standin::Pending> pending(static_cast<size_t>(shape.seqQ / rows + 2) * shape.bh * rows * 2, 0);
    using wgmma_standin::Memory;
    using wgmma_standin::Mistake;
    stepsOf<HEAD_DIM, CLUSTER, TILE_KEYS, false>(name + ", 1. stand-in at once", in, exact,
                                                 StandIn::build(Memory{ nullptr, count.data, Mistake::NONE }), always);
    stepsOf<HEAD_DIM, CLUSTER, TILE_KEYS, false>(name + ", 2. stand-in late", in, exact,
                                                 StandIn::build(Memory{ pending.data, count.data, Mistake::NONE }), false);
#if defined(FKL_TEST_WGMMA)
    stepsOf<HEAD_DIM, CLUSTER, TILE_KEYS, true>(name + ", 3. real products, each group awaited", in, exact, Format::Real::build(), false);
    stepsOf<HEAD_DIM, CLUSTER, TILE_KEYS, false>(name + ", 4. real products", in, exact, Format::Real::build(), always);
#endif
}
template <int HEAD_DIM, typename Format>
void testSteps() {
    if (!wanted(std::string("steps, ") + Format::NAME + ", HEAD_DIM " + std::to_string(HEAD_DIM))) return;
    testStepsOf<HEAD_DIM, 1, Format>({ 1, 200, 300, false }, true);     // two blocks of Q, the last one not full
    testStepsOf<HEAD_DIM, 1, Format>({ 2, 500, 500, true }, false);
    testStepsOf<HEAD_DIM, 2, Format>({ 2, 500, 500, false }, false);
    testStepsOf<HEAD_DIM, 2, Format>({ 2, 500, 500, true }, false);
}

// The stand-in finds a wrong descriptor: with every mistake in the reading the difference is ten times the one without
template <int HEAD_DIM, typename Format>
void testMistake(const std::string& what, const wgmma_standin::Mistake mistake) {
    const Inputs<Format> in({ 2, 300, 300, false }, HEAD_DIM);
    const std::vector<double> exact = reference(in);
    uint32_t mistakes = 0;
    const auto differenceWith = [&](const wgmma_standin::Mistake reading) {
        return compare(withStandIn<HEAD_DIM, 1, KEYS<HEAD_DIM, Format>>(in, nothing(), false, mistakes, reading), exact).largest;
    };
    const double right = differenceWith(wgmma_standin::Mistake::NONE), wrong = differenceWith(mistake);
    check(std::string("the stand-in finds ") + what + " (" + Format::NAME + ", HEAD_DIM " + std::to_string(HEAD_DIM) + ")",
          wrong > 10 * right, "largest difference " + std::to_string(wrong) + " instead of " + std::to_string(right));
}
template <bool COMPILES>
void testMistakes() {
    if (!wanted("mistakes")) return;
    using wgmma_standin::Mistake;
    testMistake<128, Bf16Format>("a matrix without swizzle", Mistake::NO_SWIZZLE);
    testMistake<64, E4m3Format>("a matrix without swizzle", Mistake::NO_SWIZZLE);
    testMistake<128, Bf16Format>("a wrong leading stride", Mistake::LEADING_STRIDE);
    testMistake<64, Bf16Format>("a wrong stride", Mistake::STRIDE);
    testMistake<128, E4m3Format>("a wrong stride", Mistake::STRIDE);
    testMistake<64, Bf16Format>("a matrix read as a transposed one", Mistake::TRANSPOSED);
    testMistake<64, E4m3Format>("a wrong start", Mistake::START);
}

// Whether every architecture of this build has the loads and the barriers that the DPP uses (sm_90 and later)
constexpr bool compiles() {
#if defined(__CUDA_ARCH_LIST__)
    for (const int arch : { __CUDA_ARCH_LIST__ }) {
        if (arch < 900) return false;
    }
#endif
    return true;
}
template <bool COMPILES>
int runTests() {
    int device = 0, major = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if constexpr (COMPILES) {
        if (major >= 9) {
            watchTheWaits();
            testSteps<64, Bf16Format>();
            testSteps<128, Bf16Format>();
            testSteps<64, E4m3Format>();
            testSteps<128, E4m3Format>();
            testSteps<64, StoredE4m3Format>();
            testSteps<128, StoredE4m3Format>();
            testShapes<64, Bf16Format>(shapes(), major == 9);
            testShapes<128, Bf16Format>(shapes(), major == 9);
            testShapes<64, E4m3Format>(shapes(), major == 9);
            testShapes<128, E4m3Format>(shapes(), major == 9);
            testShapes<64, StoredE4m3Format>(shapes(), major == 9);
            testShapes<128, StoredE4m3Format>(shapes(), major == 9);
            testMistakes<COMPILES>();
            if (failures != 0) std::cout << failures << " check(s) of FlashAttentionWgmmaDPP FAILED" << std::endl;
            return failures == 0 ? 0 : -1;
        }
    }
    std::cout << "FlashAttentionWgmmaDPP: skipped, the build or the GPU is older than compute capability 9.0" << std::endl;
    return 0;
}
} // namespace
} // namespace fk

int launch() { return fk::runTests<fk::compiles()>(); }
