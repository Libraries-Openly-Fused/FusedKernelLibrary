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

// StencilDPP with operations that only work when the DPP has no neutral element and the operation with the weight is
// a parameter (Oscar's decision of 2026-12-05: the operations on the data are parameters, as in ReduceDPP):
// - a gray (non flat) dilation, the maximum of value + weight, and erosion, the minimum of value - weight, with signed
//   weights on images whose values are all negative: a zero start would give 0 where the result is negative;
// - block matching against a template: the sum of absolute differences (SAD) and of squared differences (SSD);
// - a hit-or-miss transform: the AND of the comparisons of a binary image with a structuring element whose positions
//   are 1, 0 or "any" (2), an accumulator of type bool;
// - the maximum of windows whose values are all negative, without weights;
// - an uchar image with an int accumulator and an int output, no float anywhere: the types come from the IOps only;
// - 1 to 4 passes that mix operations (erosion, box mean, dilation), the last one giving another type (double) than
//   the image (float) to the write;
// - batches of crops of different sizes, each image at its own size, for the gray dilation and the 4 passes.
// Every case runs on ParArch::CPU, on CPU_MULTITHREAD when it is enabled and on the GPU of the build, and every output
// must be bit for bit the one of a host oracle that applies the same operations in the same order (the values are
// chosen so that every sum is exact, so no contraction or order changes them).

#include <tests/main.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/basic_ops/logical.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/image_processing/stencil.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/execution_model/stream.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace fk {

namespace {

// |a - b|, (a - b)^2, a == b or "any" (2), a && b and 255 or 0: the IOps of the cases that FKL does not have
struct AbsDiff {
private:
    using SelfType = AbsDiff;
public:
    FK_STATIC_STRUCT(AbsDiff, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, AbsDiff>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        const float d = get<0>(input) - get<1>(input);
        return d < 0.f ? -d : d;
    }
};

struct SquaredDiff {
private:
    using SelfType = SquaredDiff;
public:
    FK_STATIC_STRUCT(SquaredDiff, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, float, SquaredDiff>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        const float d = get<0>(input) - get<1>(input);
        return d * d;
    }
};

constexpr uchar ANY = 2;

struct Matches {
private:
    using SelfType = Matches;
public:
    FK_STATIC_STRUCT(Matches, SelfType)
    using Parent = UnaryOperation<Tuple<uchar, uchar>, bool, Matches>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        return get<1>(input) == ANY || get<0>(input) == get<1>(input);
    }
};

struct BothTrue {
private:
    using SelfType = BothTrue;
public:
    FK_STATIC_STRUCT(BothTrue, SelfType)
    using Parent = UnaryOperation<Tuple<bool, bool>, bool, BothTrue>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        return get<0>(input) && get<1>(input);
    }
};

struct BoolToUchar {
private:
    using SelfType = BoolToUchar;
public:
    FK_STATIC_STRUCT(BoolToUchar, SelfType)
    using Parent = UnaryOperation<bool, uchar, BoolToUchar>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return input ? uchar{255} : uchar{0};
    }
};

template <ParArch PA>
constexpr bool IS_GPU = PA == ParArch::GPU_NVIDIA || PA == ParArch::GPU_AMD;

template <ParArch PA>
constexpr MemType MEMORY = IS_GPU<PA> ? MemType::DeviceAndPinned : MemType::Host;

template <ParArch PA>
constexpr const char* NAME = PA == ParArch::CPU ? "CPU" : (PA == ParArch::CPU_MULTITHREAD ? "CPU_MULTITHREAD" : "GPU");

// The window of a case
struct Window {
    int width, height, anchorX, anchorY;
};

// The frame of the images and the images: one image (the whole frame, a 2D read and write) or a batch of crops of
// different sizes (a BatchRead and a batch of writes), two of them on the edges of the frame
constexpr int FRAME_W = 45;
constexpr int FRAME_H = 29;
struct Crop {
    int x, y, w, h;
};
constexpr std::array<Crop, 3> CROPS{{{0, 0, 21, 13}, {22, 17, 23, 12}, {9, 6, 17, 19}}};

// A host image (row major)
template <typename V>
struct Plane {
    int width;
    int height;
    std::vector<V> values;
    const V& at(const int x, const int y) const { return values[static_cast<size_t>(y * width + x)]; }
};

// One pass on the host, as StencilDPP: the value of the first position of the window starts the accumulator, and the
// others are accumulated after it in row major order, with the replicate border
template <typename V, typename W, typename First, typename Accumulate, typename Final>
auto hostPass(const Plane<V>& source, const Window& window, const std::vector<W>& weights, const First& first,
              const Accumulate& accumulate, const Final& final) {
    using Out = decltype(final(accumulate(first(V{}, W{}), first(V{}, W{}))));
    Plane<Out> out{source.width, source.height, std::vector<Out>(source.values.size())};
    for (int y = 0; y < source.height; ++y) {
        for (int x = 0; x < source.width; ++x) {
            bool started = false;
            decltype(first(V{}, W{})) accumulator{};
            for (int ky = 0; ky < window.height; ++ky) {
                for (int kx = 0; kx < window.width; ++kx) {
                    const int sx = std::clamp(x + kx - window.anchorX, 0, source.width - 1);
                    const int sy = std::clamp(y + ky - window.anchorY, 0, source.height - 1);
                    const W weight = weights.empty() ? W{} : weights[static_cast<size_t>(ky * window.width + kx)];
                    const auto value = first(source.at(sx, sy), weight);
                    accumulator = started ? accumulate(accumulator, value) : value;
                    started = true;
                }
            }
            out.values[static_cast<size_t>(y * source.width + x)] = final(accumulator);
        }
    }
    return out;
}

template <typename V>
bool sameBits(const V& a, const V& b) {
    return std::memcmp(&a, &b, sizeof(V)) == 0;
}

// Runs one case on back-end PA: the images (one, or the batch of CROPS) of values value(x, y) of the frame, the
// window, the weights (READ) and the passes, through executeOperations, and compares every output value bit for bit
// with expected(image) (a host Plane<O>) of every image. O is the type that the write receives.
template <ParArch PA, StencilWeights WEIGHTS, typename T, typename O, typename WT, typename Passes, typename Expected>
bool runCase(const char* name, const bool batch, T (*value)(int, int), const Window& window,
             const std::vector<WT>& weights, const Passes& passes, const Expected& expected) {
    using Details = StencilDPPDetails<WEIGHTS>;
    const Details details{window.width, window.height, window.anchorX, window.anchorY};
    Stream_<PA> stream;
    Ptr2D<T> frame(static_cast<uint>(FRAME_W), static_cast<uint>(FRAME_H), 0, MEMORY<PA>);
    for (int y = 0; y < FRAME_H; ++y)
        for (int x = 0; x < FRAME_W; ++x) frame.at(Point{x, y, 0}) = value(x, y);
    Ptr2D<WT> weightImage(static_cast<uint>(window.width), static_cast<uint>(window.height), 0, MEMORY<PA>);
    for (int y = 0; y < window.height && !weights.empty(); ++y)
        for (int x = 0; x < window.width; ++x)
            weightImage.at(Point{x, y, 0}) = weights[static_cast<size_t>(y * window.width + x)];
    const size_t images = batch ? CROPS.size() : 1;
    std::array<Ptr2D<T>, 3> inputs;
    std::array<Ptr2D<O>, 3> outputs;
    for (size_t i = 0; i < images; ++i) {
        const Crop c = batch ? CROPS[i] : Crop{0, 0, FRAME_W, FRAME_H};
        inputs[i] = frame.crop2D(Point{c.x, c.y, 0},
                                 PtrDims<ND::_2D>(static_cast<uint>(c.w), static_cast<uint>(c.h)));
        outputs[i] = Ptr2D<O>(static_cast<uint>(c.w), static_cast<uint>(c.h), 0, MEMORY<PA>);
        // A sentinel in every value (the host buffer of a GPU image has another pitch than the device one)
        O sentinel;
        std::memset(&sentinel, 0xA5, sizeof(O));
        for (int y = 0; y < c.h; ++y)
            for (int x = 0; x < c.w; ++x) outputs[i].at(Point{x, y, 0}) = sentinel;
    }
#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
    if constexpr (IS_GPU<PA>) {
        frame.upload(stream);
        weightImage.upload(stream);
        for (size_t i = 0; i < images; ++i) outputs[i].upload(stream);
    }
#endif
    const auto weightRead = PerThreadRead<ND::_2D, WT>::build(weightImage);
    const auto run = [&](const auto& read, const auto& write) {
        if constexpr (WEIGHTS == StencilWeights::READ) {
            executeOperations<StencilDPP<PA, Details>>(stream, details, read, weightRead, passes, write);
        } else {
            executeOperations<StencilDPP<PA, Details>>(stream, details, read, passes, write);
        }
    };
    if (batch) {
        run(PerThreadRead<ND::_2D, T>::build(inputs), PerThreadWrite<ND::_2D, O>::build(outputs));
    } else {
        run(PerThreadRead<ND::_2D, T>::build(inputs[0]), PerThreadWrite<ND::_2D, O>::build(outputs[0]));
    }
#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
    if constexpr (IS_GPU<PA>) {
        for (size_t i = 0; i < images; ++i) outputs[i].download(stream);
    }
#endif
    if constexpr (PA != ParArch::CPU) stream.sync();
    bool ok = true;
    for (size_t i = 0; i < images && ok; ++i) {
        const Crop c = batch ? CROPS[i] : Crop{0, 0, FRAME_W, FRAME_H};
        Plane<T> plane{c.w, c.h, std::vector<T>(static_cast<size_t>(c.w * c.h))};
        for (int y = 0; y < c.h; ++y)
            for (int x = 0; x < c.w; ++x) plane.values[static_cast<size_t>(y * c.w + x)] = value(c.x + x, c.y + y);
        const Plane<O> want = expected(plane);
        for (int y = 0; y < c.h && ok; ++y) {
            for (int x = 0; x < c.w && ok; ++x) {
                const O got = outputs[i].at(Point{x, y, 0});
                if (!sameBits(got, want.at(x, y))) {
                    std::printf("%s %s image %zu (%d, %d): got %g, expected %g\n", name, NAME<PA>, i, x, y,
                                static_cast<double>(got), static_cast<double>(want.at(x, y)));
                    ok = false;
                }
            }
        }
    }
    return ok;
}

// Runs a case on every back-end of the build
template <StencilWeights WEIGHTS, typename T, typename O, typename WT, typename Passes, typename Expected>
bool runEverywhere(const char* name, const bool batch, T (*value)(int, int), const Window& window,
                   const std::vector<WT>& weights, const Passes& passes, const Expected& expected) {
    bool ok = runCase<ParArch::CPU, WEIGHTS, T, O>(name, batch, value, window, weights, passes, expected);
#ifdef FK_CPU_MULTITHREAD_ENABLED
    ok = runCase<ParArch::CPU_MULTITHREAD, WEIGHTS, T, O>(name, batch, value, window, weights, passes, expected) && ok;
#endif
#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
    ok = runCase<defaultParArch, WEIGHTS, T, O>(name, batch, value, window, weights, passes, expected) && ok;
#endif
    std::printf("%s%s: %s\n", name, batch ? " (batch of crops of different sizes)" : "", ok ? "PASS" : "FAIL");
    return ok;
}

// Values: all negative (multiples of 1 / 4, so every sum is exact), small integers, a binary image and bytes
float negativeValue(const int x, const int y) {
    return -1.f - static_cast<float>((x * 7 + y * 13) % 23) * 0.25f;
}
float smallValue(const int x, const int y) {
    return static_cast<float>((x * 5 + y * 3) % 16);
}
uchar binaryValue(const int x, const int y) {
    return static_cast<uchar>(((x / 2 + y) % 3 != 0) ? 1 : 0);
}
uchar byteValue(const int x, const int y) {
    return static_cast<uchar>((x * 31 + y * 17) % 251);
}

// Signed weights (multiples of 1 / 2) of a window
std::vector<float> signedWeights(const Window& window) {
    std::vector<float> weights;
    for (int y = 0; y < window.height; ++y)
        for (int x = 0; x < window.width; ++x)
            weights.push_back(static_cast<float>((x * 3 + y * 5) % 9 - 4) * 0.5f);
    return weights;
}

const auto identity = [](const auto value) { return value; };
const auto valueOnly = [](const auto value, const auto) { return value; };

} // namespace

int launch_impl() {
    bool ok = true;
    const auto castF = Cast<float, float>::build();

    // Gray dilation: max(value + weight), and erosion: min(value - weight), on negative images
    {
        const Window window{5, 3, 2, 1};
        const auto weights = signedWeights(window);
        const auto passes = make_tuple(
            make_tuple(Add<float, float, float, UnaryType>::build(), Max<float, float, float, UnaryType>::build(), castF));
        const auto expected = [&](const Plane<float>& plane) {
            return hostPass(plane, window, weights, [](float v, float w) { return v + w; },
                            [](float a, float b) { return std::max(a, b); }, identity);
        };
        ok = runEverywhere<StencilWeights::READ, float, float>("gray dilation, max of value + weight", false,
                                                               negativeValue, window, weights, passes, expected) && ok;
        ok = runEverywhere<StencilWeights::READ, float, float>("gray dilation, max of value + weight", true,
                                                               negativeValue, window, weights, passes, expected) && ok;
        const auto erosion = make_tuple(
            make_tuple(Sub<float, float, float, UnaryType>::build(), Min<float, float, float, UnaryType>::build(), castF));
        const auto erosionExpected = [&](const Plane<float>& plane) {
            return hostPass(plane, window, weights, [](float v, float w) { return v - w; },
                            [](float a, float b) { return std::min(a, b); }, identity);
        };
        ok = runEverywhere<StencilWeights::READ, float, float>("gray erosion, min of value - weight", false,
                                                               negativeValue, window, weights, erosion,
                                                               erosionExpected) && ok;
    }

    // Block matching against a 3 x 3 template: SAD and SSD
    {
        const Window window{3, 3, 1, 1};
        const std::vector<float> templ{3.f, 7.f, 1.f, 0.f, 12.f, 5.f, 9.f, 2.f, 15.f};
        const auto sad = make_tuple(make_tuple(AbsDiff::build(), Add<float, float, float, UnaryType>::build(), castF));
        const auto sadExpected = [&](const Plane<float>& plane) {
            return hostPass(plane, window, templ, [](float v, float w) { return v > w ? v - w : w - v; },
                            [](float a, float b) { return a + b; }, identity);
        };
        ok = runEverywhere<StencilWeights::READ, float, float>("SAD, sum of |value - weight|", false, smallValue,
                                                               window, templ, sad, sadExpected) && ok;
        const auto ssd =
            make_tuple(make_tuple(SquaredDiff::build(), Add<float, float, float, UnaryType>::build(), castF));
        const auto ssdExpected = [&](const Plane<float>& plane) {
            return hostPass(plane, window, templ, [](float v, float w) { return (v - w) * (v - w); },
                            [](float a, float b) { return a + b; }, identity);
        };
        ok = runEverywhere<StencilWeights::READ, float, float>("SSD, sum of (value - weight)^2", false, smallValue,
                                                               window, templ, ssd, ssdExpected) && ok;
    }

    // Hit-or-miss: 1 where every position of the window matches the element (1, 0 or any), with a bool accumulator
    {
        const Window window{3, 3, 1, 1};
        const std::vector<uchar> element{ANY, 1, ANY, 0, 1, 1, ANY, 1, ANY};
        const auto passes = make_tuple(make_tuple(Matches::build(), BothTrue::build(), BoolToUchar::build()));
        const auto expected = [&](const Plane<uchar>& plane) {
            return hostPass(plane, window, element, [](uchar v, uchar w) { return w == ANY || v == w; },
                            [](bool a, bool b) { return a && b; },
                            [](bool a) { return a ? uchar{255} : uchar{0}; });
        };
        ok = runEverywhere<StencilWeights::READ, uchar, uchar>("hit-or-miss, AND of the matches", false, binaryValue,
                                                               window, element, passes, expected) && ok;
    }

    // The maximum of windows whose values are all negative, without weights
    {
        const Window window{7, 7, 3, 3};
        const auto passes = make_tuple(make_tuple(castF, Max<float, float, float, UnaryType>::build(), castF));
        const auto expected = [&](const Plane<float>& plane) {
            return hostPass(plane, window, std::vector<float>{}, valueOnly,
                            [](float a, float b) { return std::max(a, b); }, identity);
        };
        ok = runEverywhere<StencilWeights::NONE, float, float>("max of all-negative windows", false, negativeValue,
                                                               window, std::vector<float>{}, passes, expected) && ok;
    }

    // An uchar image, an int accumulator and an int output: the sum of the 5 x 5 window, no float
    {
        const Window window{5, 5, 2, 2};
        const auto passes = make_tuple(make_tuple(Cast<uchar, int>::build(), Add<int, int, int, UnaryType>::build(),
                                                  Cast<int, int>::build()));
        const auto expected = [&](const Plane<uchar>& plane) {
            return hostPass(plane, window, std::vector<uchar>{}, [](uchar v, uchar) { return static_cast<int>(v); },
                            [](int a, int b) { return a + b; }, identity);
        };
        ok = runEverywhere<StencilWeights::NONE, uchar, int>("uchar image, int accumulator and output", false,
                                                             byteValue, window, std::vector<uchar>{}, passes,
                                                             expected) && ok;
    }

    // 1 to 4 passes that mix operations: erosion, box mean, dilation, and a last pass (maximum) that gives a double
    {
        const Window window{3, 5, 1, 2};
        const auto erode = make_tuple(castF, Min<float, float, float, UnaryType>::build(), castF);
        const auto box = make_tuple(castF, Add<float, float, float, UnaryType>::build(),
                                    Mul<float>::build(1.f / 15.f));
        const auto dilate = make_tuple(castF, Max<float, float, float, UnaryType>::build(), castF);
        const auto last = make_tuple(castF, Max<float, float, float, UnaryType>::build(), Cast<float, double>::build());
        const std::vector<float> none;
        const auto minOf = [](float a, float b) { return std::min(a, b); };
        const auto maxOf = [](float a, float b) { return std::max(a, b); };
        const auto sumOf = [](float a, float b) { return a + b; };
        const auto mean = [](float a) { return a * (1.f / 15.f); };
        const auto toDouble = [](float a) { return static_cast<double>(a); };
        const auto erodeHost = [&](const Plane<float>& p) { return hostPass(p, window, none, valueOnly, minOf, identity); };
        const auto boxHost = [&](const Plane<float>& p) { return hostPass(p, window, none, valueOnly, sumOf, mean); };
        const auto dilateHost = [&](const Plane<float>& p) {
            return hostPass(p, window, none, valueOnly, maxOf, identity);
        };
        const auto lastHost = [&](const Plane<float>& p) { return hostPass(p, window, none, valueOnly, maxOf, toDouble); };
        ok = runEverywhere<StencilWeights::NONE, float, double>("1 pass", false, negativeValue, window, none,
            make_tuple(last), [&](const Plane<float>& p) { return lastHost(p); }) && ok;
        ok = runEverywhere<StencilWeights::NONE, float, double>("2 passes", false, negativeValue, window, none,
            make_tuple(erode, last), [&](const Plane<float>& p) { return lastHost(erodeHost(p)); }) && ok;
        ok = runEverywhere<StencilWeights::NONE, float, double>("3 passes", false, negativeValue, window, none,
            make_tuple(erode, box, last), [&](const Plane<float>& p) { return lastHost(boxHost(erodeHost(p))); }) && ok;
        const auto four = [&](const Plane<float>& p) { return lastHost(dilateHost(boxHost(erodeHost(p)))); };
        ok = runEverywhere<StencilWeights::NONE, float, double>("4 passes", false, negativeValue, window, none,
            make_tuple(erode, box, dilate, last), four) && ok;
        ok = runEverywhere<StencilWeights::NONE, float, double>("4 passes", true, negativeValue, window, none,
            make_tuple(erode, box, dilate, last), four) && ok;
    }

    std::printf("StencilDPP operations without a neutral element and with a replaceable weight operation: %s\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : -1;
}

} // namespace fk

int launch() {
    return fk::launch_impl();
}
