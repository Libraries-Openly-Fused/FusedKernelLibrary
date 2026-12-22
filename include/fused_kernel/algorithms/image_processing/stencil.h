/* Copyright 2025-2026 Oscar Amoros Huguet
   Copyright 2026 Johnny Nunez

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#ifndef FK_STENCIL_DPP_H
#define FK_STENCIL_DPP_H

// StencilDPP: for every pixel of every image, the values of a window around it, reduced to one value, in 1 to 4
// passes. It replaces LinearFilterDPP and MorphologyDPP (Oscar's decision of 2026-12-05: a DPP does not contain code
// that modifies the data; the operations on the data are parameters, as in ReduceDPP).
//
//     // a window without weights
//     executeOperations<StencilDPP<PA, StencilDPPDetails<StencilWeights::NONE>>>(stream, details, imageRead,
//                                                                                  passes, writeIOp);
//     // a window with weights
//     executeOperations<StencilDPP<PA, StencilDPPDetails<StencilWeights::READ>>>(stream, details, imageRead,
//                                                                                  weightRead, passes, writeIOp);
//
// - details: the window (windowWidth x windowHeight, from 1 x 1 to MAX_WINDOW_WIDTH x MAX_WINDOW_HEIGHT) and its
//   anchor (anchorX, anchorY), inside it. The value of pixel (x, y) is the reduction of the values at (x + kx -
//   anchorX, y + ky - anchorY) for kx < windowWidth and ky < windowHeight. A position outside the image is the
//   nearest pixel of the image (the replicate border).
// - imageRead is any complete read: a Read, a ReadBack, a batch of them or a read fused with the operations that follow
//   it (read.then(...)). The images are z of its active threads (the batch of a batched read, the planes of a 3D read,
//   1 for a 2D read), and every image z is processed at its own size (what the read reports at Point{0, 0, z}). Image
//   z is read and written at Point{x, y, z}: the write must have as many planes as the read has images.
// - weightRead (StencilWeights::READ only) is any complete read of the weights: weight (kx, ky) is read at Point{kx, ky,
//   0}. One set of weights is used by every image and by every pass. ConstantFilterRead is a read that gives the same
//   weight at every position.
// - passes is a Tuple of 1 to 4 passes, run in order, and every pass is a Tuple<FirstIOp, AccumulationIOp, FinalIOp> of
//   compute IOps (Unary, Binary or Ternary, or a fusion of them), as a reduction of ReduceDPP:
//     - FirstIOp is applied to every value of the window: with StencilWeights::NONE to the value, and with
//       StencilWeights::READ to Tuple<value, weight>. It gives a value of the accumulator type of the pass;
//     - AccumulationIOp takes a Tuple of two accumulated values and gives the accumulated value of both, of the same
//       type: the accumulator type of the pass is its OutputType. There is no neutral element: the accumulator starts
//       as the value that FirstIOp gives for the first position of the window (kx = 0, ky = 0), and the others are
//       accumulated after it in row major order (kx, then ky);
//     - FinalIOp is applied once to the accumulated value of every pixel.
//   The value that a pass gives (its FinalIOp) is the value that the next pass reads, so every pass except the last
//   must give the type of the image read (Oscar's answer of 2026-12-05). The last pass gives what the write receives.
// - The DPP does not operate on the values, and converts none: it passes them from the read to FirstIOp and from one
//   IOp to the next. FirstIOp must give exactly the accumulator type (a Cast is an operation of the FirstIOp), and the
//   other IOps take what the previous one gives as any function takes an argument. The executors check these types at
//   compile time.
// - The details are checked at run time: StencilDPPDetails::valid(details) is false for a window that is too small or
//   too large, or an anchor outside it. A read without pixels, or a write with other planes than the read's images,
//   can not run either. The executors throw std::invalid_argument then, before anything is launched or enqueued
//   (Oscar's decision, 2026-11-26), and the DPP itself computes nothing.
//
// The GPU versions launch one block of TILE_WIDTH x TILE_HEIGHT threads per tile of the largest image, and one grid z
// plane per image; the blocks of a tile that is past image z return at once. A block stages the values of its tile
// and the halo of every pass in shared memory (STAGE_ELEMENTS values of the image read's type), with the weights
// (MAX_WINDOW_WIDTH x MAX_WINDOW_HEIGHT values of the weight read's type), and runs all the passes there. The CPU
// version processes the images one after the other: it loads image z, runs every pass over all its pixels and writes
// the last one, so the output may be the input. The CPU_MULTITHREAD version does the same in phases, one chunk per row
// of every image (the load, then a phase per pass, each one enqueued when the previous one has finished), and gives
// the same results.
//
// Examples (T the type of the values, A an accumulator type):
//   box mean         NONE, one pass (Cast<T, A>, Add<A, A, A, UnaryType>, Mul<A>(1 / (windowWidth * windowHeight)));
//                    boxBlurPasses<T, PASSES>(details) builds PASSES of them for a floating point T
//   linear filter    READ, one pass (Mul<T, W, A, UnaryType>, Add<A, A, A, UnaryType>, Cast<A, A>)
//   erosion          NONE, one pass (Cast<T, T>, Min<T, T, T, UnaryType>, Cast<T, T>); dilation with Max; an opening
//                    is the erosion and then the dilation, two passes
//   gray dilation    READ, one pass (Add<T, W, A, UnaryType>, Max<A, A, A, UnaryType>, Cast<A, A>): the maximum of value +
//                    weight, a non flat structuring element; the erosion is the minimum of value - weight (Sub, Min)
//   block matching   READ, one pass (|value - weight|, Add, Cast): the sum of absolute differences against a template

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/image_processing/neighborhood.h>
#include <fused_kernel/core/data/point.h>
#include <fused_kernel/core/data/tuple.h>
#include <fused_kernel/core/execution_model/operation_model/chain_check.h>
#include <fused_kernel/core/execution_model/operation_model/operation_model.h>
#include <fused_kernel/core/execution_model/parallel_architectures.h>
#include <fused_kernel/core/execution_model/stream.h>
#include <fused_kernel/core/utils/template_operations.h>
#include <fused_kernel/core/utils/utils.h>

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(FK_CPU_MULTITHREAD_ENABLED) && !defined(NVRTC_COMPILER)
#include <fused_kernel/core/execution_model/cpu_thread_pool.h>
#include <array>
#include <exception>
#include <memory>
#endif

namespace fk {

// Whether the window of a StencilDPP has weights: NONE, the FirstIOp of every pass receives the value; READ, it
// receives Tuple<value, weight>, the weights read from a Read IOp at Point{kx, ky, 0}
enum class StencilWeights { NONE, READ };

template <StencilWeights WEIGHTS, int TILE_W = 16, int TILE_H = 8, int MAX_WINDOW_W = 7, int MAX_WINDOW_H = 7>
struct StencilDPPDetails {
    static constexpr StencilWeights WEIGHT_MODE = WEIGHTS;
    static constexpr int TILE_WIDTH = TILE_W;
    static constexpr int TILE_HEIGHT = TILE_H;
    static constexpr int MAX_WINDOW_WIDTH = MAX_WINDOW_W;
    static constexpr int MAX_WINDOW_HEIGHT = MAX_WINDOW_H;
    static constexpr int MAX_PASSES = 4;
    // Values of one shared memory stage of the GPU version running PASSES passes: the tile plus the halo of every
    // pass, for windows of up to MAX_WINDOW_W x MAX_WINDOW_H
    template <int PASSES>
    static constexpr int STAGE_ELEMENTS = (TILE_W + PASSES * (MAX_WINDOW_W - 1)) * (TILE_H + PASSES * (MAX_WINDOW_H - 1));

    static_assert(TILE_W > 0 && TILE_H > 0, "StencilDPPDetails: the tile dimensions must be positive");
    static_assert(MAX_WINDOW_W > 0 && MAX_WINDOW_H > 0, "StencilDPPDetails: the maximum window must be positive");
    static_assert(TILE_W * TILE_H <= 1024, "StencilDPPDetails: a tile is a block of TILE_W x TILE_H threads");

    int windowWidth;
    int windowHeight;
    int anchorX;
    int anchorY;

    FK_HOST_DEVICE_FUSE bool valid(const StencilDPPDetails& details) {
        return details.windowWidth > 0 && details.windowHeight > 0 && details.windowWidth <= MAX_WINDOW_W &&
               details.windowHeight <= MAX_WINDOW_H && details.anchorX >= 0 && details.anchorX < details.windowWidth &&
               details.anchorY >= 0 && details.anchorY < details.windowHeight;
    }
};

// A Read IOp that gives its parameter at every position: the weights of a window whose weights are all the same (for
// instance 1 / (windowWidth * windowHeight), a box filter as a weighted window)
template <typename T>
struct ConstantFilterRead {
private:
    using Parent = ReadOperation<T, T, T, TF::ENABLED, ConstantFilterRead<T>>;
    using SelfType = ConstantFilterRead<T>;

public:
    FK_STATIC_STRUCT(ConstantFilterRead, SelfType)
    DECLARE_READ_PARENT

    template <uint ELEMS_PER_THREAD = 1>
    FK_HOST_DEVICE_FUSE auto exec(const Point, const ParamsType& value) -> ThreadFusionType<T, ELEMS_PER_THREAD, T> {
        static_assert(ELEMS_PER_THREAD == 1, "ConstantFilterRead returns one value");
        return value;
    }
};

namespace stencil_detail {

// The compile time checks of the IOps of an execution, made as the ones of ReduceDPP (reduce_dpp.h): iopsAreValid is
// a plain bool, without errors inside, and reportIOps has the static_asserts. The executors discard the execution
// with if constexpr when the IOps are not valid and use the report instead, so a wrong execution ends with
// static_asserts that have the IOps involved in their instantiation context, and nothing else is instantiated.

// The passes of an execution: a Tuple of 1 to MAX_PASSES Tuple<FirstIOp, AccumulationIOp, FinalIOp>
template <typename Passes>
struct PassesTraits {
    static constexpr bool shape = false;
    static constexpr size_t size = 0;
};

template <typename... FirstIOps, typename... AccumulationIOps, typename... FinalIOps>
struct PassesTraits<Tuple<Tuple<FirstIOps, AccumulationIOps, FinalIOps>...>> {
    static constexpr bool shape = sizeof...(AccumulationIOps) > 0;
    static constexpr size_t size = sizeof...(AccumulationIOps);
};

// What FirstIOp receives: the value, or Tuple<value, weight>. Weight is NullType without weights
template <typename Value, typename Weight>
struct FirstInput {
    using type = Tuple<Value, Weight>;
};
template <typename Value>
struct FirstInput<Value, NullType> {
    using type = Value;
};

// Whether a value of type From can be given to an IOp that takes To: To itself, or convertible to it; a Tuple
// <value, weight> element by element
template <typename From, typename To>
struct Gives {
    static constexpr bool value = std::is_convertible_v<From, To>;
};
template <typename V, typename W, typename V2, typename W2>
struct Gives<Tuple<V, W>, Tuple<V2, W2>> {
    static constexpr bool value = std::is_convertible_v<V, V2> && std::is_convertible_v<W, W2>;
};

// The types that the IOps of one pass have to connect: what the window gives to FirstIOp (Input), FirstIOp to the
// accumulator, two accumulators to AccumulationIOp, the accumulator to FinalIOp, and FinalIOp to the next pass (the
// type of the image read, Next) or, in the last pass, to the write (Last). The types are only looked at when the three
// IOps are compute IOps, which have them.
template <typename Input, typename FirstIOp, typename AccumulationIOp, typename FinalIOp, typename Next, bool Last,
          bool Compute = isComputeType<FirstIOp> && isComputeType<AccumulationIOp> && isComputeType<FinalIOp>>
struct PassTypes {
    static constexpr bool compute = false;
    static constexpr bool valueToFirst = true;
    static constexpr bool accumulation = true;
    static constexpr bool firstToAccumulator = true;
    static constexpr bool accumulatorToFinal = true;
    static constexpr bool finalToNext = true;
    static constexpr bool finalToWrite = true;
    static constexpr bool assignable = true;
    static constexpr bool valid = false;
};

template <typename Input, typename FirstIOp, typename AccumulationIOp, typename FinalIOp, typename Next, bool Last>
struct PassTypes<Input, FirstIOp, AccumulationIOp, FinalIOp, Next, Last, true> {
    using Accumulator = GetOutputType_t<AccumulationIOp>;
    static constexpr bool compute = true;
    static constexpr bool valueToFirst = Gives<Input, GetInputType_t<FirstIOp>>::value;
    static constexpr bool accumulation =
        std::is_same_v<GetInputType_t<AccumulationIOp>, Tuple<Accumulator, Accumulator>>;
    static constexpr bool firstToAccumulator = std::is_same_v<GetOutputType_t<FirstIOp>, Accumulator>;
    static constexpr bool accumulatorToFinal = std::is_convertible_v<Accumulator, GetInputType_t<FinalIOp>>;
    static constexpr bool finalToNext = Last || std::is_same_v<GetOutputType_t<FinalIOp>, Next>;
    static constexpr bool finalToWrite = !Last || std::is_convertible_v<GetOutputType_t<FinalIOp>, Next>;
    static constexpr bool assignable = std::is_copy_constructible_v<Accumulator> &&
                                       std::is_copy_assignable_v<Accumulator>;
    static constexpr bool valid = valueToFirst && accumulation && firstToAccumulator && accumulatorToFinal &&
                                  finalToNext && finalToWrite && assignable;
};

// One instance per pass: the compiler names its IOps when it reports the static_assert that fails
template <typename Input, typename FirstIOp, typename AccumulationIOp, typename FinalIOp, typename Next, bool Last>
struct PassReport {
    using Types = PassTypes<Input, FirstIOp, AccumulationIOp, FinalIOp, Next, Last>;
    static_assert(Types::compute,
                  "StencilDPP needs compute IOps (Unary, Binary or Ternary) as FirstIOp, AccumulationIOp and FinalIOp");
    static_assert(Types::valueToFirst,
                  "StencilDPP: what the window gives (the value, or Tuple<value, weight> with StencilWeights::READ) is "
                  "not convertible to the InputType of a FirstIOp");
    static_assert(Types::accumulation,
                  "StencilDPP: an AccumulationIOp must take a Tuple of two values of its OutputType, the accumulator "
                  "type of the pass (for instance Add<A, A, A, UnaryType>)");
    static_assert(Types::firstToAccumulator,
                  "StencilDPP: the OutputType of a FirstIOp must be the accumulator type, the OutputType of its "
                  "AccumulationIOp: the DPP converts nothing (a Cast is an operation of the FirstIOp)");
    static_assert(Types::accumulatorToFinal,
                  "StencilDPP: the accumulator type, the OutputType of an AccumulationIOp, is not convertible to the "
                  "InputType of its FinalIOp");
    static_assert(Types::finalToNext,
                  "StencilDPP: the OutputType of the FinalIOp of every pass but the last must be the OutputType of the "
                  "image read: it is the value that the next pass reads");
    static_assert(Types::finalToWrite,
                  "StencilDPP: the OutputType of the FinalIOp of the last pass is not convertible to the InputType of "
                  "the write");
    static_assert(Types::assignable,
                  "StencilDPP: the accumulator type, the OutputType of an AccumulationIOp, must be copy constructible "
                  "and copy assignable (so not const, and without const members)");
    static constexpr bool reported = true;
};

// The types of an execution. Weight is NullType without weights
template <typename ImageIOp, typename WeightIOp>
struct ValueTypes {
    using Value = GetOutputType_t<ImageIOp>;
    using Weight = GetOutputType_t<WeightIOp>;
};
template <typename ImageIOp>
struct ValueTypes<ImageIOp, NullType> {
    using Value = GetOutputType_t<ImageIOp>;
    using Weight = NullType;
};

template <typename WeightIOp>
inline constexpr bool weightsAreComplete = chainIsCompleteRead<WeightIOp>;
template <>
inline constexpr bool weightsAreComplete<NullType> = true;

// The shape of an execution: a complete image read, a complete weight read (if any), a write and 1 to MAX_PASSES
// passes
template <int MAX_PASSES, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
inline constexpr bool shapeIsValid = chainIsCompleteRead<ImageIOp> && weightsAreComplete<WeightIOp> &&
                                     isAnyWriteType<WriteIOp> && PassesTraits<Passes>::shape &&
                                     PassesTraits<Passes>::size <= MAX_PASSES;

template <int MAX_PASSES, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp,
          bool Shape = shapeIsValid<MAX_PASSES, ImageIOp, WeightIOp, Passes, WriteIOp>>
struct IOpsCheck {
    static constexpr bool valid = false;
};

template <int MAX_PASSES, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
struct IOpsCheck<MAX_PASSES, ImageIOp, WeightIOp, Passes, WriteIOp, true> {
    using Types = ValueTypes<ImageIOp, WeightIOp>;
    using Input = typename FirstInput<typename Types::Value, typename Types::Weight>::type;
    static constexpr size_t PASSES = PassesTraits<Passes>::size;

    template <size_t... Idx>
    static constexpr bool check(const std::index_sequence<Idx...>&) {
        return and_v<PassTypes<Input,
            std::decay_t<decltype(get<0>(get<Idx>(std::declval<Passes>())))>,
            std::decay_t<decltype(get<1>(get<Idx>(std::declval<Passes>())))>,
            std::decay_t<decltype(get<2>(get<Idx>(std::declval<Passes>())))>,
            std::conditional_t<Idx + 1 == PASSES, GetInputType_t<WriteIOp>, typename Types::Value>,
            Idx + 1 == PASSES>::valid...>;
    }
    static constexpr bool valid = check(std::make_index_sequence<PASSES>{});
};

template <int MAX_PASSES, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp,
          bool Shape = shapeIsValid<MAX_PASSES, ImageIOp, WeightIOp, Passes, WriteIOp>>
struct IOpsReport {
    static_assert(chainIsCompleteRead<ImageIOp>, "StencilDPP needs a complete Read or ReadBack IOp to read the images");
    static_assert(weightsAreComplete<WeightIOp>,
                  "StencilDPP needs a complete Read or ReadBack IOp to read the weights");
    static_assert(isAnyWriteType<WriteIOp>, "StencilDPP needs a Write IOp to write the results with");
    static_assert(PassesTraits<Passes>::shape,
                  "StencilDPP needs its passes as a Tuple of one or more Tuple<FirstIOp, AccumulationIOp, FinalIOp>: "
                  "make_tuple(make_tuple(firstIOp, accumulationIOp, finalIOp), ...)");
    static_assert(PassesTraits<Passes>::size <= MAX_PASSES, "StencilDPP runs 1 to 4 passes");
    static constexpr bool reported = true;
};

// The reports of the passes, as a class template: a static_assert that fails in a PassReport leaves "reported" a
// constant (a constexpr function that instantiated it would not be one, a second error with clang)
template <typename Input, typename Value, typename Passes, typename WriteIOp, typename Sequence>
struct PassReports;
template <typename Input, typename Value, typename Passes, typename WriteIOp, size_t... Idx>
struct PassReports<Input, Value, Passes, WriteIOp, std::index_sequence<Idx...>> {
    static constexpr size_t PASSES = sizeof...(Idx);
    static constexpr bool reported = and_v<PassReport<Input,
        std::decay_t<decltype(get<0>(get<Idx>(std::declval<Passes>())))>,
        std::decay_t<decltype(get<1>(get<Idx>(std::declval<Passes>())))>,
        std::decay_t<decltype(get<2>(get<Idx>(std::declval<Passes>())))>,
        std::conditional_t<Idx + 1 == PASSES, GetInputType_t<WriteIOp>, Value>,
        Idx + 1 == PASSES>::reported...>;
};

template <int MAX_PASSES, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
struct IOpsReport<MAX_PASSES, ImageIOp, WeightIOp, Passes, WriteIOp, true> {
    using Check = IOpsCheck<MAX_PASSES, ImageIOp, WeightIOp, Passes, WriteIOp>;
    static constexpr bool reported = PassReports<typename Check::Input, typename Check::Types::Value, Passes, WriteIOp,
                                                 std::make_index_sequence<Check::PASSES>>::reported;
};

// The IOps can be references (the arguments of the executors) or plain types
template <typename DPPDetails, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
inline constexpr bool iopsAreValid = IOpsCheck<DPPDetails::MAX_PASSES, std::decay_t<ImageIOp>, std::decay_t<WeightIOp>,
                                               std::decay_t<Passes>, std::decay_t<WriteIOp>>::valid;

template <typename DPPDetails, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
inline constexpr bool reportIOps = IOpsReport<DPPDetails::MAX_PASSES, std::decay_t<ImageIOp>, std::decay_t<WeightIOp>,
                                              std::decay_t<Passes>, std::decay_t<WriteIOp>>::reported;

template <typename Passes>
inline constexpr int passesOf = static_cast<int>(std::decay_t<Passes>::size);

FK_HOST_DEVICE_CNST int clamp(const int value, const int low, const int high) {
    return value < low ? low : (value > high ? high : value);
}

// What FirstIOp receives for position (kx, ky) of the window: the value, or Tuple<value, weight (kx, ky)>
template <typename Value, typename Weight>
FK_HOST_DEVICE_CNST auto firstInput(const Value& value, const Weight* const weights, const int index) {
    if constexpr (std::is_same_v<Weight, NullType>) {
        return value;
    } else {
        return make_tuple(value, weights[index]);
    }
}

// The value of pass `pass` at (centerX, centerY) of an image of width x height: the accumulation of the window, with
// FinalIOp applied. The values of the pass's source are source[(y - originY) * stride + (x - originX)] for every
// position (x, y) of the image that the window reaches, clamped to it (the replicate border). weights is
// windowWidth x windowHeight values in row major order, or nullptr without weights.
// CLAMP_TAPS = false (the GPU versions) reads every position of the window without clamping it: the caller's source
// holds, for every position of the window of a clamped center, the value of the clamped position (StencilGPU stages
// the image clamped, and computes every pass at a clamped center), so the values read, and the result, are the same.
template <bool CLAMP_TAPS = true, typename DPPDetails, typename Pass, typename Value, typename Weight>
FK_HOST_DEVICE_CNST auto reduceWindow(const DPPDetails& details, const Pass& pass, const Value* const source,
                                      const int stride, const int originX, const int originY, const int width,
                                      const int height, const int centerX, const int centerY,
                                      const Weight* const weights) {
    const auto& first = get<0>(pass);
    const auto& accumulation = get<1>(pass);
    const int x0 = clamp(centerX, 0, width - 1) - details.anchorX;
    const int y0 = clamp(centerY, 0, height - 1) - details.anchorY;
    const auto element = [&](const int kx, const int ky) {
        int x = x0 + kx;
        int y = y0 + ky;
        if constexpr (CLAMP_TAPS) {
            x = clamp(x, 0, width - 1);
            y = clamp(y, 0, height - 1);
        }
        return firstInput(source[(y - originY) * stride + (x - originX)], weights, ky * details.windowWidth + kx) |
               first;
    };
    // No neutral element: the first position starts the accumulator, and the others follow in row major order
    auto accumulator = element(0, 0);
    int kx = 1;
    int ky = 0;
    for (int k = 1; k < details.windowWidth * details.windowHeight; ++k) {
        if (kx == details.windowWidth) {
            kx = 0;
            ++ky;
        }
        accumulator = make_tuple(accumulator, element(kx, ky)) | accumulation;
        ++kx;
    }
    return accumulator | get<2>(pass);
}

// The checks of the executors: valid details, a non empty image read and a write with as many planes as the read has
// images (neighborhood_detail::canRun)
template <typename DPPDetails, typename ImageIOp, typename WriteIOp>
FK_HOST_FUSE bool canRun(const DPPDetails& details, const ImageIOp& image, const WriteIOp& output) {
    return DPPDetails::valid(details) && neighborhood_detail::canRun(image, output);
}

template <typename DPPDetails, typename ImageIOp, typename WriteIOp>
FK_HOST_FUSE void checkArguments(const DPPDetails& details, const ImageIOp& image, const WriteIOp& output) {
    executor_detail::requireArguments(DPPDetails::valid(details), "StencilDPP",
        "invalid details: the window must be 1 to MAX_WINDOW_WIDTH x MAX_WINDOW_HEIGHT, with the anchor inside it");
    executor_detail::requireArguments(neighborhood_detail::canRun(image, output), "StencilDPP",
        "the image read is empty, or the write's planes differ from the image read's images");
}

template <StencilWeights WEIGHTS>
inline constexpr int weightReads = WEIGHTS == StencilWeights::READ ? 1 : 0;

} // namespace stencil_detail

// The passes of the box mean, for StencilDPP<PA, StencilDPPDetails<StencilWeights::NONE, ...>>: PASSES (1 to 4)
// passes of the mean of the windowWidth x windowHeight window. T must be a floating point type or a vector of them:
// every pass sums its window in T (Add), and its FinalIOp multiplies the sum by 1 / (windowWidth * windowHeight), in
// the precision of T's elements. (A helper that builds IOps, not code of the DPP.)
template <typename T, int PASSES, typename DPPDetails>
FK_HOST_FUSE auto boxBlurPasses(const DPPDetails& details) {
    static_assert(std::is_floating_point_v<VBase<T>>,
                  "The box blur sums in T: T must be a floating point type or a vector of them");
    static_assert(PASSES >= 1 && PASSES <= 4, "StencilDPP runs 1 to 4 passes");
    const VBase<T> scale = static_cast<VBase<T>>(1. / (static_cast<double>(details.windowWidth) * details.windowHeight));
    const auto mean = [&]() {
        if constexpr (std::is_arithmetic_v<T>) {
            return Mul<T>::build(scale);
        } else {
            return Mul<T>::build(make_set<T>(scale));
        }
    }();
    const auto pass = make_tuple(Cast<T, T>::build(), Add<T, T, T, UnaryType>::build(), mean);
    if constexpr (PASSES == 1) {
        return make_tuple(pass);
    } else if constexpr (PASSES == 2) {
        return make_tuple(pass, pass);
    } else if constexpr (PASSES == 3) {
        return make_tuple(pass, pass, pass);
    } else {
        return make_tuple(pass, pass, pass, pass);
    }
}

template <ParArch PA, typename DPPDetails>
struct StencilDPP;

template <typename DPPDetails>
struct StencilDPP<ParArch::CPU, DPPDetails> {
private:
    using SelfType = StencilDPP<ParArch::CPU, DPPDetails>;

public:
    FK_STATIC_STRUCT(StencilDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::CPU;

    // The work runs in phases, each one over every row of an image and each one reading only what the previous phases
    // wrote: load_row (input -> buffer), reduce_row for every pass but the last (buffer -> buffer of the next pass)
    // and reduce_write_row for the last pass (buffer -> output). The buffers hold whole images, so a row of a pass may
    // read any row of the previous one. Used by exec() and by the CPU_MULTITHREAD version.

    // Element (x, y) of an image of width values per row
    FK_HOST_FUSE size_t elementOf(const int x, const int y, const int width) {
        return static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
    }

    // The weights, windowWidth x windowHeight values in row major order, in weights (nothing without weights)
    template <typename WeightIOp, typename Weight>
    FK_HOST_STATIC void load_weights(const DPPDetails& details, const WeightIOp& weightRead, Weight* weights) {
        if constexpr (!std::is_same_v<WeightIOp, NullType>) {
            for (int index = 0; index < details.windowWidth * details.windowHeight; ++index) {
                weights[index] = WeightIOp::Operation::exec(
                    Point{index % details.windowWidth, index / details.windowWidth, 0}, weightRead);
            }
        }
    }

    // Loads row y of image z into row y of image (width values)
    template <typename ImageIOp, typename Value>
    FK_HOST_STATIC void load_row(const int y, const int z, const int width, const ImageIOp& imageRead, Value* image) {
        for (int x = 0; x < width; ++x) {
            image[elementOf(x, y, width)] = ImageIOp::Operation::exec(Point{x, y, z}, imageRead);
        }
    }

    // Computes row y of pass PASS of an image of width x height from source into target
    template <int PASS, typename Passes, typename Value, typename Weight>
    FK_HOST_STATIC void reduce_row(const int y, const int width, const int height, const DPPDetails& details,
                                   const Passes& passes, const Value* source, Value* target, const Weight* weights) {
        for (int x = 0; x < width; ++x) {
            target[elementOf(x, y, width)] = stencil_detail::reduceWindow(
                details, get<PASS>(passes), source, width, 0, 0, width, height, x, y, weights);
        }
    }

    // Computes row y of the last pass of image z (width x height) from source, and writes it with output
    template <typename Passes, typename WriteIOp, typename Value, typename Weight>
    FK_HOST_STATIC void reduce_write_row(const int y, const int z, const int width, const int height,
                                         const DPPDetails& details, const Passes& passes, const Value* source,
                                         const WriteIOp& output, const Weight* weights) {
        constexpr int LAST = stencil_detail::passesOf<Passes> - 1;
        for (int x = 0; x < width; ++x) {
            WriteIOp::Operation::exec(Point{x, y, z},
                                      stencil_detail::reduceWindow(details, get<LAST>(passes), source, width, 0, 0,
                                                                   width, height, x, y, weights),
                                      output);
        }
    }

    // The passes but the last, of an image of width x height from current, swapping current and next after each one
    template <int PASS = 0, typename Passes, typename Value, typename Weight>
    FK_HOST_STATIC void reduce_passes(const int width, const int height, const DPPDetails& details,
                                      const Passes& passes, std::vector<Value>& current, std::vector<Value>& next,
                                      const Weight* weights) {
        if constexpr (PASS < stencil_detail::passesOf<Passes> - 1) {
            for (int y = 0; y < height; ++y) {
                reduce_row<PASS>(y, width, height, details, passes, current.data(), next.data(), weights);
            }
            current.swap(next);
            reduce_passes<PASS + 1>(width, height, details, passes, current, next, weights);
        }
    }

    // The images one after the other: every pass of image z runs before image z + 1 is read, and the whole image is
    // loaded before any of it is written, so the output may be the input. A run that can not run (canRun) computes
    // nothing; the executors throw before.
    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec_weights(const DPPDetails& details, const ImageIOp& imageRead, const WeightIOp& weightRead,
                                     const Passes& passes, const WriteIOp& output) {
        using Types = stencil_detail::ValueTypes<ImageIOp, WeightIOp>;
        using Value = typename Types::Value;
        using Weight = typename Types::Weight;
        if (!stencil_detail::canRun(details, imageRead, output)) return;
        Weight weightValues[DPPDetails::MAX_WINDOW_WIDTH * DPPDetails::MAX_WINDOW_HEIGHT];
        load_weights(details, weightRead, weightValues);
        const int images = static_cast<int>(neighborhood_detail::activeThreadsOf(imageRead).z);
        std::vector<Value> current;
        std::vector<Value> next;
        for (int z = 0; z < images; ++z) {
            const int width = neighborhood_detail::widthOf(imageRead, z);
            const int height = neighborhood_detail::heightOf(imageRead, z);
            if (width <= 0 || height <= 0) continue;
            current.resize(elementOf(0, height, width));
            if constexpr (stencil_detail::passesOf<Passes> > 1) {
                next.resize(current.size());
            }
            for (int y = 0; y < height; ++y) load_row(y, z, width, imageRead, current.data());
            reduce_passes(width, height, details, passes, current, next, weightValues);
            for (int y = 0; y < height; ++y) {
                reduce_write_row(y, z, width, height, details, passes, current.data(), output, weightValues);
            }
        }
    }

    template <typename ImageIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const Passes& passes,
                             const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::NONE,
                      "StencilDPP with StencilWeights::READ needs a weight read: exec(details, image, weights, passes, "
                      "write)");
        exec_weights(details, imageRead, NullType{}, passes, output);
    }

    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const WeightIOp& weightRead,
                             const Passes& passes, const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::READ,
                      "StencilDPP with StencilWeights::NONE has no weight read: exec(details, image, passes, write)");
        exec_weights(details, imageRead, weightRead, passes, output);
    }
};

#if defined(FK_CPU_MULTITHREAD_ENABLED) && !defined(NVRTC_COMPILER)
// Runs the phases of StencilDPP<ParArch::CPU> (the load, then one per pass, the last one writing the output) on
// cpuThreadPool(), each phase as one chunk per row of every image (images x the largest height; a chunk past its
// image's height computes nothing), enqueued when the previous phase has finished. So the results are the same as
// with ParArch::CPU and, as there, the output may be the input. The buffers the IOps use must stay valid until done is
// called. The lambdas capture the passes as `passes = passes`, a copy that is not const (see MorphologyDPP's note in
// the history of morphology.h: a plain capture also compiles since tuple.h constrains Tuple's forwarding constructor).
template <typename DPPDetails>
struct StencilDPP<ParArch::CPU_MULTITHREAD, DPPDetails> {
private:
    using SelfType = StencilDPP<ParArch::CPU_MULTITHREAD, DPPDetails>;
    using CPUDPP = StencilDPP<ParArch::CPU, DPPDetails>;
    static constexpr int MAX_WEIGHTS = DPPDetails::MAX_WINDOW_WIDTH * DPPDetails::MAX_WINDOW_HEIGHT;

    // The buffers of one execution, shared by the chunks of all its phases: the images the load phase writes ([0])
    // and the ones of the next pass ([1]), image after image (offsets[z] is where image z starts); pass p reads
    // [p % 2] and writes [(p + 1) % 2]. And the weights, read once.
    template <typename Value, typename Weight>
    struct State {
        std::array<std::vector<Value>, 2> images;
        std::vector<size_t> offsets;
        std::vector<int> widths;
        std::vector<int> heights;
        int rows;
        Weight weights[MAX_WEIGHTS];
    };

    template <typename Passes, typename WriteIOp, typename Value, typename Weight>
    FK_HOST_STATIC void enqueuePass(const int pass, const cpu_multithread::Completion& done,
                                    const DPPDetails& details, const WriteIOp& output, const Passes& passes,
                                    const std::shared_ptr<State<Value, Weight>>& state) {
        const auto chunks = static_cast<std::size_t>(state->rows) * state->widths.size();
        const auto source = static_cast<std::size_t>(pass % 2);
        if (pass == stencil_detail::passesOf<Passes> - 1) {
            cpu_multithread::enqueueChunks(chunks,
                [source, details, output, passes = passes, state](const std::size_t chunk) {
                    const std::size_t z = chunk / static_cast<std::size_t>(state->rows);
                    const int y = static_cast<int>(chunk % static_cast<std::size_t>(state->rows));
                    if (y >= state->heights[z]) return;
                    CPUDPP::reduce_write_row(y, static_cast<int>(z), state->widths[z], state->heights[z], details,
                                             passes, state->images[source].data() + state->offsets[z], output,
                                             state->weights);
                }, done);
        } else {
            cpu_multithread::enqueueChunks(chunks,
                [pass, source, details, passes = passes, state](const std::size_t chunk) {
                    const std::size_t z = chunk / static_cast<std::size_t>(state->rows);
                    const int y = static_cast<int>(chunk % static_cast<std::size_t>(state->rows));
                    if (y >= state->heights[z]) return;
                    reduceRow(pass, y, state->widths[z], state->heights[z], details, passes,
                              state->images[source].data() + state->offsets[z],
                              state->images[1 - source].data() + state->offsets[z], state->weights);
                },
                [pass, done, details, output, passes = passes, state](const std::exception_ptr error) noexcept {
                    startPass(pass + 1, done, error, details, output, passes, state);
                });
        }
    }

    // Row y of pass `pass` (any but the last), whose index is only known at run time here
    template <int PASS = 0, typename Passes, typename Value, typename Weight>
    FK_HOST_STATIC void reduceRow(const int pass, const int y, const int width, const int height,
                                  const DPPDetails& details, const Passes& passes, const Value* source, Value* target,
                                  const Weight* weights) {
        if constexpr (PASS < stencil_detail::passesOf<Passes> - 1) {
            if (pass == PASS) {
                CPUDPP::template reduce_row<PASS>(y, width, height, details, passes, source, target, weights);
            } else {
                reduceRow<PASS + 1>(pass, y, width, height, details, passes, source, target, weights);
            }
        }
    }

    // Called when the previous phase has finished: enqueues pass `pass`, or ends the execution if that phase, or
    // enqueueing, failed
    template <typename Passes, typename WriteIOp, typename Value, typename Weight>
    FK_HOST_STATIC void startPass(const int pass, const cpu_multithread::Completion& done,
                                  const std::exception_ptr& error, const DPPDetails& details, const WriteIOp& output,
                                  const Passes& passes, const std::shared_ptr<State<Value, Weight>>& state) noexcept {
        if (error) {
            done(error);
            return;
        }
        try {
            enqueuePass(pass, done, details, output, passes, state);
        } catch (...) {
            done(std::current_exception());
        }
    }

    // Allocates the buffers, enqueues the load phase and returns; done is called when the last pass has written the
    // output (right away if the execution can not run, doing nothing). If this throws (allocating, or enqueueing the
    // load phase), nothing was enqueued and done is not called.
    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec_weights(const cpu_multithread::Completion& done, const DPPDetails& details,
                                     const ImageIOp& imageRead, const WeightIOp& weightRead, const Passes& passes,
                                     const WriteIOp& output) {
        using Types = stencil_detail::ValueTypes<ImageIOp, WeightIOp>;
        using Value = typename Types::Value;
        using Weight = typename Types::Weight;
        if (!stencil_detail::canRun(details, imageRead, output)) {
            done();
            return;
        }
        const auto state = std::make_shared<State<Value, Weight>>();
        CPUDPP::load_weights(details, weightRead, state->weights);
        const ActiveThreads active = neighborhood_detail::activeThreadsOf(imageRead);
        const int images = static_cast<int>(active.z);
        state->rows = static_cast<int>(active.y);
        state->offsets.resize(static_cast<size_t>(images));
        state->widths.resize(static_cast<size_t>(images));
        state->heights.resize(static_cast<size_t>(images));
        size_t elements = 0;
        for (std::size_t z = 0; z < static_cast<std::size_t>(images); ++z) {
            const int width = neighborhood_detail::widthOf(imageRead, static_cast<int>(z));
            const int height = neighborhood_detail::heightOf(imageRead, static_cast<int>(z));
            state->offsets[z] = elements;
            state->widths[z] = width > 0 && height > 0 ? width : 0;
            state->heights[z] = width > 0 && height > 0 ? height : 0;
            elements += static_cast<size_t>(state->widths[z]) * static_cast<size_t>(state->heights[z]);
        }
        state->images[0].resize(elements);
        if constexpr (stencil_detail::passesOf<Passes> > 1) {
            state->images[1].resize(elements);
        }
        const auto chunks = static_cast<std::size_t>(state->rows) * static_cast<std::size_t>(images);
        cpu_multithread::enqueueChunks(chunks,
            [imageRead, state](const std::size_t chunk) {
                const std::size_t z = chunk / static_cast<std::size_t>(state->rows);
                const int y = static_cast<int>(chunk % static_cast<std::size_t>(state->rows));
                if (y >= state->heights[z]) return;
                CPUDPP::load_row(y, static_cast<int>(z), state->widths[z], imageRead,
                                 state->images[0].data() + state->offsets[z]);
            },
            [done, details, output, passes = passes, state](const std::exception_ptr error) noexcept {
                startPass(0, done, error, details, output, passes, state);
            });
    }

public:
    FK_STATIC_STRUCT(StencilDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::CPU_MULTITHREAD;

    template <typename ImageIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec(const cpu_multithread::Completion& done, const DPPDetails& details,
                             const ImageIOp& imageRead, const Passes& passes, const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::NONE,
                      "StencilDPP with StencilWeights::READ needs a weight read");
        exec_weights(done, details, imageRead, NullType{}, passes, output);
    }

    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void exec(const cpu_multithread::Completion& done, const DPPDetails& details,
                             const ImageIOp& imageRead, const WeightIOp& weightRead, const Passes& passes,
                             const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::READ,
                      "StencilDPP with StencilWeights::NONE has no weight read");
        exec_weights(done, details, imageRead, weightRead, passes, output);
    }
};
#endif // defined(FK_CPU_MULTITHREAD_ENABLED) && !defined(NVRTC_COMPILER)

#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
namespace stencil_detail {
// The GPU version, the same for GPU_NVIDIA and GPU_AMD. One block per TILE_WIDTH x TILE_HEIGHT tile of image z =
// blockIdx.z, at its own size; the grid covers the largest image. The block stages the tile and the halo of every pass
// in shared memory, sized for the number of passes (DPPDetails::STAGE_ELEMENTS), and the weights, and runs the passes
// there: pass p computes the tile with the halo that the passes after it need, and the last one the tile itself,
// which it writes.
template <typename DPPDetails>
struct StencilGPU {
private:
    using SelfType = StencilGPU<DPPDetails>;

    // Pass PASS (all but the last) from source into target, then the next one
    template <int PASS, int PASSES, typename Passes, typename WriteIOp, typename Value, typename Weight>
    FK_DEVICE_STATIC void runPasses(const DPPDetails& details, const Passes& passes, const WriteIOp& output,
                                    const int z, const int width, const int height, const int tileX, const int tileY,
                                    const int tid, const int threads, Value* source, Value* target,
                                    const Weight* weights) {
        const int remainingSource = PASSES - PASS;
        const int sourceW = DPPDetails::TILE_WIDTH + remainingSource * (details.windowWidth - 1);
        const int sourceX = tileX - remainingSource * details.anchorX;
        const int sourceY = tileY - remainingSource * details.anchorY;
        if constexpr (PASS < PASSES - 1) {
            const int remainingTarget = remainingSource - 1;
            const int targetW = DPPDetails::TILE_WIDTH + remainingTarget * (details.windowWidth - 1);
            const int targetH = DPPDetails::TILE_HEIGHT + remainingTarget * (details.windowHeight - 1);
            const int targetX = tileX - remainingTarget * details.anchorX;
            const int targetY = tileY - remainingTarget * details.anchorY;
            for (int index = tid; index < targetW * targetH; index += threads) {
                target[index] = reduceWindow<false>(details, get<PASS>(passes), source, sourceW, sourceX, sourceY,
                                                    width, height, targetX + index % targetW,
                                                    targetY + index / targetW, weights);
            }
            __syncthreads();
            runPasses<PASS + 1, PASSES>(details, passes, output, z, width, height, tileX, tileY, tid, threads,
                                        target, source, weights);
        } else {
            const int x = tileX + static_cast<int>(threadIdx.x);
            const int y = tileY + static_cast<int>(threadIdx.y);
            if (threadIdx.x < DPPDetails::TILE_WIDTH && threadIdx.y < DPPDetails::TILE_HEIGHT && x < width &&
                y < height) {
                WriteIOp::Operation::exec(Point{x, y, z},
                                          reduceWindow<false>(details, get<PASS>(passes), source, sourceW, sourceX,
                                                              sourceY, width, height, x, y, weights),
                                          output);
            }
        }
    }

public:
    FK_STATIC_STRUCT(StencilGPU, SelfType)

    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_DEVICE_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const WeightIOp& weightRead,
                               const Passes& passes, const WriteIOp& output) {
        using Types = ValueTypes<ImageIOp, WeightIOp>;
        using Value = typename Types::Value;
        using Weight = typename Types::Weight;
        constexpr int PASSES = passesOf<Passes>;
        constexpr int STAGE_ELEMENTS = DPPDetails::template STAGE_ELEMENTS<PASSES>;
        constexpr bool WEIGHTED = !std::is_same_v<Weight, NullType>;
        // A single pass only reads stage0
        __shared__ Value stage0[STAGE_ELEMENTS];
        __shared__ Value stage1[PASSES > 1 ? STAGE_ELEMENTS : 1];
        __shared__ std::conditional_t<WEIGHTED, Weight, char>
            weights[WEIGHTED ? DPPDetails::MAX_WINDOW_WIDTH * DPPDetails::MAX_WINDOW_HEIGHT : 1];

        // Image z = blockIdx.z, at its own size
        const int z = static_cast<int>(blockIdx.z);
        const int width = neighborhood_detail::widthOf(imageRead, z);
        const int height = neighborhood_detail::heightOf(imageRead, z);
        const int tileX = static_cast<int>(blockIdx.x) * DPPDetails::TILE_WIDTH;
        const int tileY = static_cast<int>(blockIdx.y) * DPPDetails::TILE_HEIGHT;
        // The grid covers the largest image, so a tile can start past image z. The condition is the same for every
        // thread of the block, so the block returns before any __syncthreads.
        if (tileX >= width || tileY >= height) return;
        const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
        const int threads = static_cast<int>(blockDim.x * blockDim.y);

        // The tile with the halo of every pass, clamped to image z (the replicate border)
        const int stageW = DPPDetails::TILE_WIDTH + PASSES * (details.windowWidth - 1);
        const int stageH = DPPDetails::TILE_HEIGHT + PASSES * (details.windowHeight - 1);
        const int stageX = tileX - PASSES * details.anchorX;
        const int stageY = tileY - PASSES * details.anchorY;
        for (int index = tid; index < stageW * stageH; index += threads) {
            const int x = clamp(stageX + index % stageW, 0, width - 1);
            const int y = clamp(stageY + index / stageW, 0, height - 1);
            stage0[index] = ImageIOp::Operation::exec(Point{x, y, z}, imageRead);
        }
        if constexpr (WEIGHTED) {
            for (int index = tid; index < details.windowWidth * details.windowHeight; index += threads) {
                weights[index] = WeightIOp::Operation::exec(
                    Point{index % details.windowWidth, index / details.windowWidth, 0}, weightRead);
            }
        }
        __syncthreads();
        const Weight* const windowWeights = [&]() -> const Weight* {
            if constexpr (WEIGHTED) {
                return weights;
            } else {
                return nullptr;
            }
        }();
        runPasses<0, PASSES>(details, passes, output, z, width, height, tileX, tileY, tid, threads, stage0, stage1,
                             windowWeights);
    }
};

// The launch of the GPU versions: x and y cover the largest image, z the images
template <typename DPPDetails, typename ImageIOp>
FK_HOST_FUSE void gridOf(const ImageIOp& imageRead, dim3& grid, dim3& block) {
    const ActiveThreads active = neighborhood_detail::activeThreadsOf(imageRead);
    block = dim3(DPPDetails::TILE_WIDTH, DPPDetails::TILE_HEIGHT, 1);
    grid = dim3(ceilDiv(active.x, DPPDetails::TILE_WIDTH), ceilDiv(active.y, DPPDetails::TILE_HEIGHT), active.z);
}
} // namespace stencil_detail
#endif // defined(__NVCC__) || defined(FK_HIP_BACKEND)

#if defined(__NVCC__)
template <typename DPPDetails>
struct StencilDPP<ParArch::GPU_NVIDIA, DPPDetails> {
private:
    using SelfType = StencilDPP<ParArch::GPU_NVIDIA, DPPDetails>;
    using GPU = stencil_detail::StencilGPU<DPPDetails>;

public:
    FK_STATIC_STRUCT(StencilDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;

    template <typename ImageIOp, typename Passes, typename WriteIOp>
    FK_DEVICE_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const Passes& passes,
                               const WriteIOp& output) {
        GPU::exec(details, imageRead, NullType{}, passes, output);
    }

    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_DEVICE_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const WeightIOp& weightRead,
                               const Passes& passes, const WriteIOp& output) {
        GPU::exec(details, imageRead, weightRead, passes, output);
    }
};
#endif // defined(__NVCC__)

#if defined(FK_HIP_BACKEND)
// The GPU_NVIDIA version above, for HIP (ParArch::GPU_AMD)
template <typename DPPDetails>
struct StencilDPP<ParArch::GPU_AMD, DPPDetails> {
private:
    using SelfType = StencilDPP<ParArch::GPU_AMD, DPPDetails>;
    using GPU = stencil_detail::StencilGPU<DPPDetails>;

public:
    FK_STATIC_STRUCT(StencilDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_AMD;

    template <typename ImageIOp, typename Passes, typename WriteIOp>
    FK_DEVICE_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const Passes& passes,
                               const WriteIOp& output) {
        GPU::exec(details, imageRead, NullType{}, passes, output);
    }

    template <typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_DEVICE_STATIC void exec(const DPPDetails& details, const ImageIOp& imageRead, const WeightIOp& weightRead,
                               const Passes& passes, const WriteIOp& output) {
        GPU::exec(details, imageRead, weightRead, passes, output);
    }
};
#endif // defined(FK_HIP_BACKEND)

// The executors of StencilDPP, one per back-end:
//   executeOperations<StencilDPP<PA, StencilDPPDetails<StencilWeights::NONE>>>(stream, details, image, passes, write)
//   executeOperations<StencilDPP<PA, StencilDPPDetails<StencilWeights::READ>>>(stream, details, image, weights, passes,
//                                                                               write)
// They check the IOps at compile time (stencil_detail::iopsAreValid, reportIOps) and the arguments at run time:
// invalid details, an empty image read, or a write whose planes differ from the read's images throw
// std::invalid_argument before anything is launched or enqueued.
namespace stencil_detail {
template <typename DPP, typename DPPDetails>
struct StencilExecutor {
private:
    using SelfType = StencilExecutor<DPP, DPPDetails>;

    template <typename Stream, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void run(Stream& stream, const DPPDetails& details, const ImageIOp& imageRead,
                            const WeightIOp& weightRead, const Passes& passes, const WriteIOp& output) {
        if constexpr (iopsAreValid<DPPDetails, ImageIOp, WeightIOp, Passes, WriteIOp>) {
            checkArguments(details, imageRead, output);
            if constexpr (DPP::PAR_ARCH == ParArch::CPU) {
                DPP::exec_weights(details, imageRead, weightRead, passes, output);
#if defined(FK_CPU_MULTITHREAD_ENABLED) && !defined(NVRTC_COMPILER)
            } else if constexpr (DPP::PAR_ARCH == ParArch::CPU_MULTITHREAD) {
                stream.enqueue([details, imageRead, weightRead, output, passes = passes](
                                   const cpu_multithread::Completion& done) {
                    if constexpr (std::is_same_v<WeightIOp, NullType>) {
                        DPP::exec(done, details, imageRead, passes, output);
                    } else {
                        DPP::exec(done, details, imageRead, weightRead, passes, output);
                    }
                });
#endif
            } else {
#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
                dim3 grid;
                dim3 block;
                gridOf<DPPDetails>(imageRead, grid, block);
#if defined(__NVCC__)
                if constexpr (DPP::PAR_ARCH == ParArch::GPU_NVIDIA) {
                    if constexpr (std::is_same_v<WeightIOp, NullType>) {
                        launchDPP_Kernel<DPP><<<grid, block, 0, stream.getCUDAStream()>>>(details, imageRead,
                                                                                         passes, output);
                    } else {
                        launchDPP_Kernel<DPP><<<grid, block, 0, stream.getCUDAStream()>>>(details, imageRead,
                                                                                         weightRead, passes, output);
                    }
                    gpuErrchk(cudaGetLastError());
                }
#endif
#if defined(FK_HIP_BACKEND)
                if constexpr (DPP::PAR_ARCH == ParArch::GPU_AMD) {
                    if constexpr (std::is_same_v<WeightIOp, NullType>) {
                        launchDPP_Kernel<DPP><<<grid, block, 0, stream.getHIPStream()>>>(details, imageRead,
                                                                                        passes, output);
                    } else {
                        launchDPP_Kernel<DPP><<<grid, block, 0, stream.getHIPStream()>>>(details, imageRead,
                                                                                        weightRead, passes, output);
                    }
                    gpuErrchk(hipGetLastError());
                }
#endif
#endif
            }
        } else {
            [[maybe_unused]] constexpr bool reported = reportIOps<DPPDetails, ImageIOp, WeightIOp, Passes, WriteIOp>;
        }
    }

public:
    FK_STATIC_STRUCT(StencilExecutor, SelfType)

    template <typename Stream, typename ImageIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void executeOperations(Stream& stream, const DPPDetails& details, const ImageIOp& imageRead,
                                          const Passes& passes, const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::NONE,
                      "StencilDPP with StencilWeights::READ needs a weight read: executeOperations<DPP>(stream, "
                      "details, image, weights, passes, write)");
        // Nothing else is instantiated after the static_assert: one error only
        if constexpr (DPPDetails::WEIGHT_MODE == StencilWeights::NONE) {
            run(stream, details, imageRead, NullType{}, passes, output);
        }
    }

    template <typename Stream, typename ImageIOp, typename WeightIOp, typename Passes, typename WriteIOp>
    FK_HOST_STATIC void executeOperations(Stream& stream, const DPPDetails& details, const ImageIOp& imageRead,
                                          const WeightIOp& weightRead, const Passes& passes, const WriteIOp& output) {
        static_assert(DPPDetails::WEIGHT_MODE == StencilWeights::READ,
                      "StencilDPP with StencilWeights::NONE has no weight read: executeOperations<DPP>(stream, "
                      "details, image, passes, write)");
        if constexpr (DPPDetails::WEIGHT_MODE == StencilWeights::READ) {
            run(stream, details, imageRead, weightRead, passes, output);
        }
    }
};
} // namespace stencil_detail

template <typename DPPDetails>
struct Executor<StencilDPP<ParArch::CPU, DPPDetails>>
    : stencil_detail::StencilExecutor<StencilDPP<ParArch::CPU, DPPDetails>, DPPDetails> {
    FK_HOST_FUSE ParArch parArch() { return ParArch::CPU; }
};

#if defined(FK_CPU_MULTITHREAD_ENABLED) && !defined(NVRTC_COMPILER)
// Enqueues StencilDPP<ParArch::CPU_MULTITHREAD> on the stream and returns; it runs after the previous executions of
// the stream. The execution keeps copies of the IOps; as with a GPU stream, the buffers they read and write must stay
// valid until it has finished (sync()).
template <typename DPPDetails>
struct Executor<StencilDPP<ParArch::CPU_MULTITHREAD, DPPDetails>>
    : stencil_detail::StencilExecutor<StencilDPP<ParArch::CPU_MULTITHREAD, DPPDetails>, DPPDetails> {
    FK_HOST_FUSE ParArch parArch() { return ParArch::CPU_MULTITHREAD; }
};
#endif

#if defined(__NVCC__)
template <typename DPPDetails>
struct Executor<StencilDPP<ParArch::GPU_NVIDIA, DPPDetails>>
    : stencil_detail::StencilExecutor<StencilDPP<ParArch::GPU_NVIDIA, DPPDetails>, DPPDetails> {
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
};
#endif

#if defined(FK_HIP_BACKEND)
template <typename DPPDetails>
struct Executor<StencilDPP<ParArch::GPU_AMD, DPPDetails>>
    : stencil_detail::StencilExecutor<StencilDPP<ParArch::GPU_AMD, DPPDetails>, DPPDetails> {
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_AMD; }
};
#endif

} // namespace fk

#endif // FK_STENCIL_DPP_H
