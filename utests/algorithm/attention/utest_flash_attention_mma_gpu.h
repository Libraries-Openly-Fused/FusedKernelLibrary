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

#define __ONLY_GPU__ // CUDA and HIP: the same calls on both
#include <tests/main.h>

#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

/* FlashAttentionMmaDPP with the call that a user writes for both GPU back-ends: the short type with defaultParArch, which
 * chooses its tiles, and the products MmaBf16, MmaF16 and MmaE4m3. The COMPLETE output, every head and row, is compared
 * with a double-precision attention on the CPU, evaluated on the values that the kernel reads. The buffer of the output is
 * full of NaN before the call, so an element that is not written fails, and the elements after its end must stay NaN.
 * utest_flash_attention_mma.h has the tests of what only the GPU_NVIDIA pattern has (stagings, splits, tiles, masks). */

#if defined(__NVCC__)
#define GPU(name) cuda##name
#else
#define GPU(name) hip##name
#endif

namespace fk {   // the vector types of FKL, and not those of the HIP headers

constexpr float LOG2E = 1.4426950408889634f;
constexpr size_t GUARD = 4096;   // the elements after the end of the output that must not change

// The formats of the elements of Q, K and V: the value of a float in them, the product, the pack of the probabilities and
// the row maximum. scale = the logit scale times log2(e); an FP8 P needs its probabilities times 2^8
struct Bf16Format {
    using Element = bf16;
    static Element from(const float x) { return __float2bfloat16(x); }
    static double value(const Element x) { return __bfloat162float(x); }
    static auto product() { return MmaBf16::build(); }
    static auto pack() { return PackBf16x2::build(); }
    static auto rowMax(const float scale) { return ScaledRowMax::build(scale); }
};
struct F16Format {
    using Element = fp16;
    static Element from(const float x) { return __float2half(x); }
    static double value(const Element x) { return __half2float(x); }
    static auto product() { return MmaF16::build(); }
    static auto pack() { return PackF16x2::build(); }
    static auto rowMax(const float scale) { return ScaledRowMax::build(scale); }
};
struct E4m3Format {
    using Element = e4m3;
    static Element from(const float x) { return Element(x); }
    static double value(const Element x) { return static_cast<float>(x); }
    static auto product() { return MmaE4m3::build(); }
    static auto pack() { return PackE4m3x4::build(); }
    static auto rowMax(const float scale) { return ScaledShiftedRowMax::build({ scale, 8.f }); }
};

struct Shape {
    int bh, seqQ, seqK;
    bool causal;
};

static int failures = 0;
static void check(const std::string& name, const bool ok, const std::string& detail) {
    std::cout << (ok ? "ok   " : "FAIL ") << name << ": " << detail << std::endl;
    failures += ok ? 0 : 1;
}

// o = softmax(q k^T / sqrt(d)) v in double, all heads; causal: key j <= query i
static std::vector<double> cpuAttention(const std::vector<double>& q, const std::vector<double>& k,
                                        const std::vector<double>& v, const Shape& shape, const int d) {
    std::vector<double> o((size_t)shape.bh * shape.seqQ * d, 0.0);
    const auto head = [&](const int b) {
        std::vector<double> s(shape.seqK);
        for (int i = 0; i < shape.seqQ; ++i) {
            const double* query = &q[((size_t)b * shape.seqQ + i) * d];
            double* out = &o[((size_t)b * shape.seqQ + i) * d];
            const int keys = shape.causal ? std::min(shape.seqK, i + 1) : shape.seqK;
            double maximum = -INFINITY, sum = 0.0;
            for (int j = 0; j < keys; ++j) {
                const double* key = &k[((size_t)b * shape.seqK + j) * d];
                double dot = 0.0;
                for (int c = 0; c < d; ++c) { dot += query[c] * key[c]; }
                s[j] = dot / std::sqrt(static_cast<double>(d));
                maximum = std::max(maximum, s[j]);
            }
            for (int j = 0; j < keys; ++j) {
                const double p = std::exp(s[j] - maximum);
                const double* value = &v[((size_t)b * shape.seqK + j) * d];
                sum += p;
                for (int c = 0; c < d; ++c) { out[c] += p * value[c]; }
            }
            for (int c = 0; c < d; ++c) { out[c] /= sum; }
        }
    };
    std::vector<std::thread> threads;
    for (int b = 0; b < shape.bh; ++b) { threads.emplace_back(head, b); }
    for (std::thread& thread : threads) { thread.join(); }
    return o;
}

template <typename T>
static T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    gpuErrchk(GPU(Malloc)(reinterpret_cast<void**>(&device), host.size() * sizeof(T)));
    gpuErrchk(GPU(Memcpy)(device, host.data(), host.size() * sizeof(T), GPU(MemcpyHostToDevice)));
    return device;
}

// K and V as they are stored: elements of the format of the products, or one byte per element (int8_t or e4m3) and an fp32
// scale per token, which a stage inside the kernel converts to bf16
template <typename T>
struct Plain {
    using Element = T;
    static constexpr AttentionStaging STAGING = AttentionStaging::COPY;
    std::vector<T> elements;
    T* data = nullptr;
    void toDevice() { data = upload(elements); }
    auto stage(const int) const { return NoStage{}; }
    void release() { gpuErrchk(GPU(Free)(data)); }
};
template <typename T>
struct Quantised {
    using Element = T;
    static constexpr AttentionStaging STAGING = AttentionStaging::COPY_THEN_STAGE;
    std::vector<T> elements;
    std::vector<float> scales;
    T* data = nullptr;
    float* deviceScales = nullptr;
    void toDevice() { data = upload(elements); deviceScales = upload(scales); }
    auto stage(const int seq) const { return TokenDequantStage<T>::build({ deviceScales, seq }); }
    void release() { gpuErrchk(GPU(Free)(data)); gpuErrchk(GPU(Free)(deviceScales)); }
};

// The write of the output: pairs of floats, or pairs of bf16 in a word
template <typename Out>
static auto writeOf(Out* out, const Shape& shape, const int headDim) {
    using Pair = std::conditional_t<std::is_same_v<Out, float>, float2, uint>;
    const auto write = PerThreadWrite<ND::_3D, Pair>::build(RawPtr<ND::_3D, Pair>{
        reinterpret_cast<Pair*>(out), PtrDims<ND::_3D>(headDim / 2, shape.seqQ, shape.bh, 1, headDim * sizeof(Out)) });
    if constexpr (std::is_same_v<Out, float>) { return write; } else { return Float2ToBf16x2::build().then(write); }
}
static float asFloat(const float value) { return value; }
static float asFloat(const bf16 value) { return __bfloat162float(value); }
template <typename Out>
static Out fromFloat(const float value) {
    if constexpr (std::is_same_v<Out, float>) { return value; } else { return __float2bfloat16(value); }
}

// The attention of a Shape on q, k and v, with the products of Format and an output in Out (float or bf16), returned as
// float. epilogue: an operation on the result, float -> float, fused into the kernel
template <int HEAD_DIM, typename Format, typename Out = float, typename KV, typename Epilogue>
static std::vector<float> gpuAttention(const std::vector<typename Format::Element>& q, KV k, KV v, const Shape& shape,
                                       const Epilogue& epilogue) {
    using T = typename Format::Element;
    const size_t n = (size_t)shape.bh * shape.seqQ * HEAD_DIM;
    T* const dq = upload(q);
    k.toDevice();
    v.toDevice();
    Out* const out = upload(std::vector<Out>(n + GUARD, fromFloat<Out>(NAN)));

    Stream stream;
    const float scale = LOG2E / std::sqrt(static_cast<float>(HEAD_DIM));
    executeOperations<FlashAttentionMmaDPP<defaultParArch, HEAD_DIM, AttentionStaging::COPY, KV::STAGING>>(
        stream, FlashAttentionMmaDetails{ shape.bh, shape.seqQ, shape.seqK, shape.causal },
        makeAttentionRead<T>(dq, shape.bh, shape.seqQ, HEAD_DIM),
        makeAttentionRead<typename KV::Element>(k.data, shape.bh, shape.seqK, HEAD_DIM),
        makeAttentionRead<typename KV::Element>(v.data, shape.bh, shape.seqK, HEAD_DIM),
        make_tuple(NoStage{}, k.stage(shape.seqK), v.stage(shape.seqK)),
        make_tuple(Format::product(), Format::product()),
        make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                   Format::rowMax(scale), Exp2Difference::build(), MaxChanged::build(), Exp2ScaledProbability::build(scale),
                   Exp2ScaledEdgeProbability::build(scale), Add<float, float, float, UnaryType>::build(),
                   Mul<float, float, float, UnaryType>::build(), Format::pack(), InvSum::build(),
                   Mul<float, float, float, UnaryType>::build().then(epilogue)),
        writeOf(out, shape, HEAD_DIM));
    stream.sync();

    std::vector<Out> written(n + GUARD);
    gpuErrchk(GPU(Memcpy)(written.data(), out, written.size() * sizeof(Out), GPU(MemcpyDeviceToHost)));
    std::vector<float> host;
    for (const Out value : written) { host.push_back(asFloat(value)); }
    k.release();
    v.release();
    gpuErrchk(GPU(Free)(dq));
    gpuErrchk(GPU(Free)(out));
    return host;
}

// The step after the attention: 1.5 o - 0.25, two operations; and none
static auto affine() { return Mul<float>::build(1.5f).then(Add<float>::build(-0.25f)); }
static auto nothing() { return Mul<float>::build(1.f); }

// The largest difference to the reference; an element that was not written, or a write after the end, is a failure
static void compare(const std::string& name, const std::vector<float>& got, const std::vector<double>& reference,
                    const double tolerance) {
    double largest = 0.0;
    size_t notWritten = 0, writtenAfter = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        if (std::isnan(got[i])) { ++notWritten; } else { largest = std::max(largest, std::abs(got[i] - reference[i])); }
    }
    for (size_t i = reference.size(); i < got.size(); ++i) { writtenAfter += std::isnan(got[i]) ? 0 : 1; }
    check(name, largest <= tolerance && notWritten == 0 && writtenAfter == 0,
          "largest error " + std::to_string(largest) + " (at most " + std::to_string(tolerance) + "), " +
              std::to_string(notWritten) + " elements not written or NaN, " + std::to_string(writtenAfter) +
              " written after the end");
}

static std::string nameOf(const std::string& format, const int headDim, const Shape& shape) {
    return format + ", HEAD_DIM " + std::to_string(headDim) + ", " + std::to_string(shape.bh) + " heads, " +
        std::to_string(shape.seqQ) + " queries, " + std::to_string(shape.seqK) + " keys" + (shape.causal ? ", causal" : "");
}

template <int HEAD_DIM, typename Format>
static void testRandom(const std::string& format, const Shape& shape, const double tolerance) {
    std::mt19937 generator(1000 * HEAD_DIM + shape.seqQ + 7 * shape.seqK);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<typename Format::Element> x[3];
    std::vector<double> values[3];
    for (int t = 0; t < 3; ++t) {
        const size_t n = (size_t)shape.bh * (t == 0 ? shape.seqQ : shape.seqK) * HEAD_DIM;
        for (size_t i = 0; i < n; ++i) {
            x[t].push_back(Format::from(uniform(generator)));
            values[t].push_back(Format::value(x[t].back()));
        }
    }
    using KV = Plain<typename Format::Element>;
    std::vector<double> reference = cpuAttention(values[0], values[1], values[2], shape, HEAD_DIM);
    compare(nameOf(format, HEAD_DIM, shape),
            gpuAttention<HEAD_DIM, Format>(x[0], KV{ x[1] }, KV{ x[2] }, shape, nothing()), reference, tolerance);
    for (double& o : reference) { o = 1.5 * o - 0.25; }
    compare(nameOf(format, HEAD_DIM, shape) + ", 1.5 o - 0.25 fused",
            gpuAttention<HEAD_DIM, Format>(x[0], KV{ x[1] }, KV{ x[2] }, shape, affine()), reference, 1.5 * tolerance);
}

// Q in bf16, K and V in one byte (int8_t or e4m3) with a scale per token, which differ by a factor of up to 8. The
// reference uses byte * scale as the kernel does, rounded to bf16
template <int HEAD_DIM, typename T>
static void testQuantised(const std::string& format, const Shape& shape, const double tolerance) {
    std::mt19937 generator(2000 * HEAD_DIM + shape.seqQ + 7 * shape.seqK);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f), factor(0.125f, 1.f);
    const float largest = std::is_same_v<T, int8_t> ? 127.f : 448.f;
    std::vector<bf16> q;
    std::vector<double> qValues, values[2];
    Quantised<T> kv[2];
    for (size_t i = 0; i < (size_t)shape.bh * shape.seqQ * HEAD_DIM; ++i) {
        q.push_back(__float2bfloat16(uniform(generator)));
        qValues.push_back(__bfloat162float(q.back()));
    }
    for (int t = 0; t < 2; ++t) {
        for (size_t token = 0; token < (size_t)shape.bh * shape.seqK; ++token) {
            kv[t].scales.push_back(factor(generator) / largest);
            for (int c = 0; c < HEAD_DIM; ++c) {
                const float x = largest * uniform(generator);
                float stored;
                if constexpr (std::is_same_v<T, int8_t>) {
                    kv[t].elements.push_back(static_cast<int8_t>(std::lrint(x)));
                    stored = kv[t].elements.back();
                } else {
                    kv[t].elements.push_back(T(x));
                    stored = static_cast<float>(kv[t].elements.back());
                }
                values[t].push_back(__bfloat162float(__float2bfloat16(stored * kv[t].scales.back())));
            }
        }
    }
    compare(nameOf(format, HEAD_DIM, shape), gpuAttention<HEAD_DIM, Bf16Format>(q, kv[0], kv[1], shape, nothing()),
            cpuAttention(qValues, values[0], values[1], shape, HEAD_DIM), tolerance);
}

// tiles that divide the sequences, and not; more keys than queries, and fewer; one block, one row, one key
static const std::vector<Shape>& shapes() {
    static const std::vector<Shape> all{ { 3, 512, 512, false }, { 3, 512, 512, true },  { 2, 256, 1024, false },
                                     { 2, 200, 333, false }, { 2, 333, 200, false }, { 2, 517, 517, true },
                                     { 2, 200, 333, true },  { 2, 333, 200, true },  { 5, 16, 700, false },
                                     { 3, 1, 1, true },      { 3, 1, 65, false },    { 2, 129, 31, true } };
    return all;
}
template <typename Format>
static void testShapes(const std::string& format, const double tolerance) {
    for (const Shape& shape : shapes()) {
        testRandom<64, Format>(format, shape, tolerance);
        testRandom<128, Format>(format, shape, tolerance);
    }
}

template <typename T>
static void testQuantisedShapes(const std::string& format, const double tolerance) {
    for (const Shape& shape : shapes()) {
        testQuantised<64, T>(format, shape, tolerance);
        testQuantised<128, T>(format, shape, tolerance);
    }
}

// One key of 4096 has a score 8 above the others, and only the others have a value: the output is 4095 e^-8 / (1 + 4095
// e^-8) everywhere. An FP8 product needs the probabilities scaled (e^-8 is less than the smallest e4m3 value), and has to
// add 4095 small products without loss: they are equal, 0.0859375 times the largest e4m3 value of v, 448, and their sum needs
// 19 bits
template <typename Format>
static void testPeaked(const std::string& format, const float one, const double tolerance) {
    constexpr int D = 64, SEQ = 4096, BH = 4;
    using T = typename Format::Element;
    const size_t perHead = (size_t)SEQ * D;
    std::vector<T> q(BH * perHead, Format::from(1.f)), k(BH * perHead, Format::from(0.f)), v(BH * perHead, Format::from(one));
    for (int b = 0; b < BH; ++b) {
        std::fill_n(k.begin() + b * perHead, D, Format::from(1.f));
        std::fill_n(v.begin() + b * perHead, D, Format::from(0.f));
    }
    const double others = 4095.0 * std::exp(-8.0);
    compare(format + ", one key 8 above 4095 others", gpuAttention<D, Format>(q, Plain<T>{ k }, Plain<T>{ v }, { BH, SEQ, SEQ, false }, nothing()),
            std::vector<double>(BH * perHead, one * others / (1.0 + others)), one * tolerance);
}

// A NaN of the inputs or of the step after the attention is a NaN in a bf16 output. 0x7fffffff, the NaN of CUDA, is the one
// that an addition for rounding would carry into the sign
static void testNan() {
    constexpr int D = 64;
    const Shape shape{ 3, 200, 333, false };
    const uint32_t bits = 0x7fffffffu;
    float nan;
    memcpy(&nan, &bits, sizeof(nan));
    const std::vector<bf16> q((size_t)shape.bh * shape.seqQ * D, __float2bfloat16(0.5f));
    Quantised<int8_t> k, v;
    k.elements.assign((size_t)shape.bh * shape.seqK * D, 64);
    k.scales.assign((size_t)shape.bh * shape.seqK, 1.f / 128.f);
    v = k;
    k.scales[5] = nan;                  // head 0: one key
    v.scales[shape.seqK + 332] = nan;   // head 1: the last value; head 2 has no NaN
    const std::vector<float> got = gpuAttention<D, Bf16Format, bf16>(q, k, v, shape, nothing());
    const size_t head = (size_t)shape.seqQ * D;
    size_t nans[3] = {}, others = 0;
    for (size_t i = 0; i < 3 * head; ++i) { nans[i / head] += std::isnan(got[i]); }
    for (size_t i = 2 * head; i < 3 * head; ++i) { others += got[i] != 0.5f; }
    check("a NaN scale of one key, and of one value", nans[0] == head && nans[1] == head && nans[2] == 0 && others == 0,
          std::to_string(nans[0]) + ", " + std::to_string(nans[1]) + " and " + std::to_string(nans[2]) + " NaNs of " +
              std::to_string(head) + ", " + std::to_string(others) + " wrong values in the head without one");
    v.scales = k.scales = std::vector<float>(k.scales.size(), 1.f / 128.f);
    const std::vector<float> after = gpuAttention<D, Bf16Format, bf16>(q, k, v, shape, Mul<float>::build(nan));
    const size_t kept = std::count_if(after.begin(), after.begin() + 3 * head, [](const float x) { return std::isnan(x); });
    check("a NaN of the step after the attention", kept == 3 * head,
          std::to_string(kept) + " NaNs of " + std::to_string(3 * head));
}

template <typename Call>
static void expectThrow(const std::string& name, const Call& call) {
    try {
        call();
        check(name, false, "no exception");
    } catch (const std::invalid_argument& e) { check(name, true, e.what()); }
}

// Whether the device has the instructions of the products: sm_80 (FP8: sm_89) or newer, gfx1200 or gfx1201
struct Support {
    bool products, fp8;
};
static Support support() {
    int device = 0;
    gpuErrchk(GPU(GetDevice)(&device));
#if defined(__NVCC__)
    cudaDeviceProp properties;
    gpuErrchk(cudaGetDeviceProperties(&properties, device));
    const int sm = 10 * properties.major + properties.minor;
    return { sm >= 80, sm >= 89 };
#else
    const bool gfx12 = attention_mma_detail::deviceHasGfx12Products();
    return { gfx12, gfx12 };
#endif
}

template <typename T, typename Word>
__device__ T filledWith(const Word word) {
    T value;
    for (size_t i = 0; i < sizeof(T) / sizeof(Word); ++i) { reinterpret_cast<Word*>(&value)[i] = word; }
    return value;
}
// A B + C of one FP8 product, minus C, where every element of A and of B is 1: the depth of the product (32 on CUDA, 16 on
// HIP), if the sum loses nothing
template <typename Product, typename A, typename B, typename C>
__global__ void keptOfOnesKernel(const Tuple<A, B, C>*, const float c, float* const kept) {
    constexpr uint ONES = 0x38383838u;   // four times 1 in e4m3
    const auto d = Product::exec(make_tuple(filledWith<A>(ONES), filledWith<B>(ONES), filledWith<C>(c)));
    kept[threadIdx.x] = reinterpret_cast<const float*>(&d)[0] - c;
}
// The significant bits that the sum of the FP8 product has on this GPU, measured: it loses a product of 1 when it is
// 2^bits. An RTX 4090 has 14, see the comment of MmaM16N8K32E4m3
template <typename Product>
static int significantBitsOfSum() {
    constexpr int LANES = 32;
    float* const device = upload(std::vector<float>(LANES));
    const auto keptOf = [&](const float c) {
        std::vector<float> kept(LANES);
        keptOfOnesKernel<Product><<<1, LANES>>>(static_cast<const typename Product::InputType*>(nullptr), c, device);
        gpuErrchk(GPU(GetLastError)());
        gpuErrchk(GPU(Memcpy)(kept.data(), device, LANES * sizeof(float), GPU(MemcpyDeviceToHost)));
        return kept;
    };
    const std::vector<float> all = keptOf(0.f);
    int bits = 0;
    while (bits < 32 && keptOf(std::ldexp(1.f, bits)) == all) { ++bits; }
    gpuErrchk(GPU(Free)(device));
    return bits;
}

// The FP8 product of CUDA does not compile for an architecture older than sm_89
constexpr bool fp8Compiles() {
#if defined(__CUDA_ARCH_LIST__)
    for (const int arch : { __CUDA_ARCH_LIST__ }) {
        if (arch < 890) { return false; }
    }
#endif
    return true;
}
template <bool COMPILES>
static void testFp8(const bool supported) {
    if constexpr (COMPILES) {
        if (supported) {
            testShapes<E4m3Format>("e4m3", 5e-2);
            const int bits = significantBitsOfSum<MmaE4m3>();
            std::cout << "e4m3: the sum of the FP8 product has " << bits << " significant bits on this GPU" << std::endl;
            if (bits >= 19) {
                testPeaked<E4m3Format>("e4m3", 448.f, 1e-3);
            } else {
                std::cout << "e4m3, one key 8 above 4095 others: LEFT OUT on this GPU, its sum needs 19 bits" << std::endl;
            }
            return;
        }
    }
    std::cout << "e4m3 products: left out, the build or the device does not have them" << std::endl;
}

static int runTests() {
    const Support has = support();
    if (!has.products) {
        std::cout << "FlashAttentionMmaDPP: this device does not have the matrix instructions, skipped" << std::endl;
        return 0;
    }
    testShapes<Bf16Format>("bf16", 3e-3);
    testPeaked<Bf16Format>("bf16", 1.f, 3e-3);
    testShapes<F16Format>("fp16", 4e-4);
    testPeaked<F16Format>("fp16", 1.f, 4e-4);
    testQuantisedShapes<int8_t>("bf16 with int8 K and V", 3e-3);
    testQuantisedShapes<e4m3>("bf16 with e4m3 K and V", 3e-3);
    testNan();
    testFp8<fp8Compiles()>(has.fp8);

    // the executor refuses a read that is not (batchHeads, seq, HEAD_DIM)
    expectThrow("fewer keys in the read than in the details", [] {
        const std::vector<bf16> x(2 * 64 * 64, __float2bfloat16(0.f));
        bf16* const data = upload(x);
        float* const out = upload(std::vector<float>(x.size()));
        const auto release = [&] { gpuErrchk(GPU(Free)(data)); gpuErrchk(GPU(Free)(out)); };
        Stream stream;
        try {
            const auto read = makeAttentionRead<bf16>(data, 2, 64, 64);
            executeOperations<FlashAttentionMmaDPP<defaultParArch, 64>>(
                stream, FlashAttentionMmaDetails{ 2, 64, 128, false }, read, read, read,
                make_tuple(NoStage{}, NoStage{}, NoStage{}), make_tuple(MmaBf16::build(), MmaBf16::build()),
                make_tuple(AttentionInit::build(), KeepScore::build(), MaskOutsideScore::build(), FMax::build(),
                           ScaledRowMax::build(1.f), Exp2Difference::build(), MaxChanged::build(),
                           Exp2ScaledProbability::build(1.f), Exp2ScaledEdgeProbability::build(1.f),
                           Add<float, float, float, UnaryType>::build(), Mul<float, float, float, UnaryType>::build(),
                           PackBf16x2::build(), InvSum::build(), Mul<float, float, float, UnaryType>::build()),
                PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
                    reinterpret_cast<float2*>(out), PtrDims<ND::_3D>(32, 64, 2, 1, 64 * sizeof(float)) }));
        } catch (...) { release(); throw; }
        release();
    });
    if (failures == 0) { return 0; }
    std::cout << failures << " check(s) of FlashAttentionMmaDPP FAILED" << std::endl;
    return -1;
}
} // namespace fk

int launch() { return fk::runTests(); }
