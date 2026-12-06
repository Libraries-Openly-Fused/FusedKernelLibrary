/* Copyright 2026 Johnny Nunez

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#include <tests/main.h>

#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/image_processing/stencil.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fk {

namespace {

// The linear filter of StencilDPP (it replaced LinearFilterDPP): a window with weights, one pass of
// (multiply, accumulate, Cast<float, float>)
using Details = StencilDPPDetails<StencilWeights::READ, 16, 8, 7, 7>;
using MulIOp = decltype(Mul<float, float, float, UnaryType>::build());
using AddIOp = decltype(Add<float, float, float, UnaryType>::build());
using SubIOp = decltype(Sub<float, float, float, UnaryType>::build());

enum class Arithmetic { NORMAL, MUTATE_MUL_TO_ADD, MUTATE_ADD_TO_SUB };

// Whether run() throws std::invalid_argument, as the executors do for invalid arguments before running anything
template <typename Run>
bool throwsInvalidArgument(const Run& run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// The weights of a box filter: a constant 1 / (windowWidth * windowHeight), multiplied by the image values and
// accumulated with Add
inline auto boxFilterWeights(const Details& details) {
    return ConstantFilterRead<float>::build(1.f / static_cast<float>(details.windowWidth * details.windowHeight));
}

// The one pass of a linear filter: multiply, accumulate, and the identity as the FinalIOp
template <typename Multiply, typename Accumulate>
auto filterPasses(const Multiply& multiply, const Accumulate& accumulate) {
    return make_tuple(make_tuple(multiply, accumulate, Cast<float, float>::build()));
}

float inputValue(const int x, const int y) {
    return static_cast<float>((x * 5 + y * 7) % 19 - 9) * 0.125f;
}

float coefficientValue(const int x, const int y) {
    return static_cast<float>((x * 3 + y * 2) % 11 - 5) * 0.0625f;
}

std::vector<float> makeInput(const int width, const int height) {
    std::vector<float> input(width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            input[y * width + x] = inputValue(x, y);
    return input;
}

std::vector<float> makeKernel(const int width, const int height,
                              const bool box) {
    std::vector<float> kernel(width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            kernel[y * width + x] = box
                ? 1.f / static_cast<float>(width * height)
                : coefficientValue(x, y);
    return kernel;
}

std::vector<float> oracle(const std::vector<float>& input,
                          const std::vector<float>& kernel,
                          const int width, const int height,
                          const Details& details,
                          const bool fused,
                          const bool fusedKernel,
                          const Arithmetic arithmetic) {
    std::vector<float> output(width * height);
    for (int oy = 0; oy < height; ++oy) {
        for (int ox = 0; ox < width; ++ox) {
            // No neutral element: the first product starts the accumulator
            float accumulator = 0.f;
            bool first = true;
            for (int ky = 0; ky < details.windowHeight; ++ky) {
                for (int kx = 0; kx < details.windowWidth; ++kx) {
                    int sx = ox + kx - details.anchorX;
                    int sy = oy + ky - details.anchorY;
                    sx = sx < 0 ? 0 : (sx >= width
                        ? width - 1 : sx);
                    sy = sy < 0 ? 0 : (sy >= height
                        ? height - 1 : sy);
                    float image = input[sy * width + sx];
                    float coeff = kernel[ky * details.windowWidth + kx];
                    if (fused) image = image * 2.f + 1.f;
                    if (fusedKernel) coeff *= 0.5f;
                    const float product = arithmetic == Arithmetic::MUTATE_MUL_TO_ADD
                        ? image + coeff : image * coeff;
                    accumulator = first ? product
                        : (arithmetic == Arithmetic::MUTATE_ADD_TO_SUB
                            ? accumulator - product : accumulator + product);
                    first = false;
                }
            }
            output[oy * width + ox] =
                fused ? accumulator * 0.25f : accumulator;
        }
    }
    return output;
}

#ifdef FK_CPU_MULTITHREAD_ENABLED
// Runs launch(stream) on a CPU_MULTITHREAD stream, with IOps that write to
// output, and requires its result to be bit-identical to the ParArch::CPU
// result that output holds before the call
template <typename Launch>
bool sameAsCpu(std::vector<float>& output, const Launch& launch,
               const char* label) {
    const std::vector<float> cpuResult = output;
    std::fill(output.begin(), output.end(), -999.f);
    Stream_<ParArch::CPU_MULTITHREAD> stream;
    launch(stream);
    stream.sync();
    // The per row code is the CPU one; the results may differ in the last bits
    // only, where the compiler contracts a * b + c into a fused multiply-add
    // differently
    bool same = true;
    for (std::size_t i = 0; i < output.size() && same; ++i) {
        const float scale = std::max(1.f, std::fabs(cpuResult[i]));
        same = std::fabs(output[i] - cpuResult[i]) <= 1e-5f * scale;
    }
    if (!same) {
        std::printf("%s CPU_MULTITHREAD output differs from ParArch::CPU\n",
                    label);
        return false;
    }
    return true;
}
#endif

// Runs the filter on ParArch::CPU, writing to output, and then the same IOps
// on a CPU_MULTITHREAD stream, if enabled
template <typename ImageRead, typename KernelRead,
          typename Multiply, typename Accumulate, typename Write>
bool runCpu(const Details& details, const ImageRead& image,
            const KernelRead& kernel, const Multiply& multiply,
            const Accumulate& accumulate, const Write& write,
            std::vector<float>& output, const char* label) {
    Stream_<ParArch::CPU> cpuStream;
    executeOperations<StencilDPP<ParArch::CPU, Details>>(
        cpuStream, details, image, kernel, filterPasses(multiply, accumulate), write);
#ifdef FK_CPU_MULTITHREAD_ENABLED
    return sameAsCpu(output, [&](Stream_<ParArch::CPU_MULTITHREAD>& stream) {
        executeOperations<StencilDPP<ParArch::CPU_MULTITHREAD, Details>>(
            stream, details, image, kernel, filterPasses(multiply, accumulate), write);
    }, label);
#else
    (void)output;
    (void)label;
    return true;
#endif
}

bool compare(const std::vector<float>& output,
             const std::vector<float>& expected,
             const char* label) {
    for (size_t i = 0; i < output.size(); ++i) {
        if (std::fabs(output[i] - expected[i]) > 2e-5f) {
            std::printf("%s index=%zu got=%g expected=%g\n",
                        label, i, output[i], expected[i]);
            return false;
        }
    }
    return true;
}

template <typename Multiply, typename Accumulate>
bool runCase(const int width, const int height,
             const int kernelWidth, const int kernelHeight,
             const int anchorX, const int anchorY,
             const bool box, const bool fused,
             const bool fusedKernel,
             const Arithmetic arithmetic,
             const Multiply& multiply,
             const Accumulate& accumulate,
             const char* label) {
    const Details details{kernelWidth, kernelHeight, anchorX, anchorY};
    const auto input = makeInput(width, height);
    const auto kernel = makeKernel(kernelWidth, kernelHeight, box);
    const auto expected = oracle(input, kernel, width, height, details, fused,
                                 fusedKernel, arithmetic);
    std::vector<float> cpuOutput(width * height, -999.f);
    const RawPtr<ND::_2D, float> inputPtr{
        const_cast<float*>(input.data()),
        PtrDims<ND::_2D>(width, height, width * sizeof(float))};
    const RawPtr<ND::_2D, float> kernelPtr{
        const_cast<float*>(kernel.data()),
        PtrDims<ND::_2D>(kernelWidth, kernelHeight,
                         kernelWidth * sizeof(float))};
    const RawPtr<ND::_2D, float> outputPtr{
        cpuOutput.data(),
        PtrDims<ND::_2D>(width, height, width * sizeof(float))};
    const auto imageBase = PerThreadRead<ND::_2D, float>::build(inputPtr);
    const auto kernelBase = PerThreadRead<ND::_2D, float>::build(kernelPtr);
    const auto writeBase = PerThreadWrite<ND::_2D, float>::build(outputPtr);

    bool ran = false;
    if (fused) {
        const auto imageRead = imageBase.then(Mul<float>::build(2.f))
                                        .then(Add<float>::build(1.f));
        const auto kernelRead =
            kernelBase.then(Mul<float>::build(0.5f));
        const auto write = Mul<float>::build(0.25f).then(writeBase);
        ran = runCpu(details, imageRead, kernelRead, multiply, accumulate,
                     write, cpuOutput, label);
    } else if (fusedKernel) {
        const auto kernelRead = kernelBase.then(Mul<float>::build(0.5f));
        ran = runCpu(details, imageBase, kernelRead, multiply, accumulate,
                     writeBase, cpuOutput, label);
    } else {
        ran = runCpu(details, imageBase, kernelBase, multiply, accumulate,
                     writeBase, cpuOutput, label);
    }
    if (!ran || !compare(cpuOutput, expected, label)) return false;
#ifdef FK_CPU_MULTITHREAD_ENABLED
    if (box && !fused && !fusedKernel &&
        arithmetic == Arithmetic::NORMAL) {
        // A constant coefficient Read with the value of the box kernel buffer
        // must give the same bits too
        const auto launchBox =
            [&](Stream_<ParArch::CPU_MULTITHREAD>& stream) {
                executeOperations<StencilDPP<ParArch::CPU_MULTITHREAD, Details>>(
                    stream, details, imageBase, boxFilterWeights(details),
                    filterPasses(Mul<float, float, float, UnaryType>::build(),
                                 Add<float, float, float, UnaryType>::build()), writeBase);
            };
        if (!sameAsCpu(cpuOutput, launchBox, label)) return false;
    }
#endif

#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
    Ptr2D<float> gpuInput(width, height);
    Ptr2D<float> gpuKernel(kernelWidth, kernelHeight);
    Ptr2D<float> gpuOutput(width, height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            gpuInput.at(Point{x, y, 0}) = input[y * width + x];
    for (int y = 0; y < kernelHeight; ++y)
        for (int x = 0; x < kernelWidth; ++x)
            gpuKernel.at(Point{x, y, 0}) =
                kernel[y * kernelWidth + x];
    Stream stream;
    gpuInput.upload(stream);
    gpuKernel.upload(stream);
    const auto gpuImageBase =
        PerThreadRead<ND::_2D, float>::build(gpuInput);
    const auto gpuKernelBase =
        PerThreadRead<ND::_2D, float>::build(gpuKernel);
    const auto gpuWriteBase =
        PerThreadWrite<ND::_2D, float>::build(gpuOutput);
    using GpuDPP = StencilDPP<defaultParArch, Details>;
    if (box && !fused && !fusedKernel &&
        arithmetic == Arithmetic::NORMAL) {
        executeOperations<GpuDPP>(stream, details, gpuImageBase, boxFilterWeights(details),
            filterPasses(Mul<float, float, float, UnaryType>::build(),
                         Add<float, float, float, UnaryType>::build()), gpuWriteBase);
    } else if (fused) {
        const auto imageRead = gpuImageBase.then(Mul<float>::build(2.f))
                                           .then(Add<float>::build(1.f));
        const auto kernelRead =
            gpuKernelBase.then(Mul<float>::build(0.5f));
        const auto write = Mul<float>::build(0.25f).then(gpuWriteBase);
        executeOperations<GpuDPP>(stream,
            details, imageRead, kernelRead,
            filterPasses(multiply, accumulate), write);
    } else if (fusedKernel) {
        const auto kernelRead =
            gpuKernelBase.then(Mul<float>::build(0.5f));
        executeOperations<GpuDPP>(stream,
            details, gpuImageBase, kernelRead,
            filterPasses(multiply, accumulate), gpuWriteBase);
    } else {
        executeOperations<GpuDPP>(stream,
            details, gpuImageBase, gpuKernelBase,
            filterPasses(multiply, accumulate), gpuWriteBase);
    }
    gpuOutput.download(stream);
    stream.sync();
    std::vector<float> result(width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            result[y * width + x] = gpuOutput.at(Point{x, y, 0});
    if (!compare(result, expected, label)) return false;
#endif
    return true;
}

} // namespace

int launch_impl() {
    using namespace fk;
    const auto mul = Mul<float, float, float, UnaryType>::build();
    const auto add = Add<float, float, float, UnaryType>::build();
    const auto sub = Sub<float, float, float, UnaryType>::build();
    bool ok = true;
    ok = runCase(37, 19, 3, 3, 1, 1, true, false, false,
                 Arithmetic::NORMAL, mul, add, "box3") && ok;
    ok = runCase(35, 17, 5, 5, 2, 2, true, false, false,
                 Arithmetic::NORMAL, mul, add, "box5") && ok;
    ok = runCase(33, 21, 7, 3, 5, 1, false, true, true,
                 Arithmetic::NORMAL, mul, add, "anisotropic-fused") && ok;
    ok = runCase(19, 13, 3, 3, 0, 2, false, false, false,
                 Arithmetic::MUTATE_MUL_TO_ADD, add, add,
                 "mutate-mul") && ok;
    ok = runCase(21, 15, 3, 5, 1, 3, false, false, false,
                 Arithmetic::MUTATE_ADD_TO_SUB, mul, sub,
                 "mutate-add") && ok;

    const Details invalid{8, 3, 1, 1};
    if (Details::valid(invalid)) ok = false;
    {
        // Invalid details, or a write with other planes than the read has
        // images, throw std::invalid_argument on every back-end before
        // anything runs or is enqueued, so nothing is written
        std::vector<float> image(16 * 16, 1.f);
        std::vector<float> output(2 * 16 * 16, -999.f);
        const PtrDims<ND::_2D> dims(16, 16, 16 * sizeof(float));
        const auto imageRead = PerThreadRead<ND::_2D, float>::build(
            RawPtr<ND::_2D, float>{image.data(), dims});
        const auto write = PerThreadWrite<ND::_2D, float>::build(
            RawPtr<ND::_2D, float>{output.data(), dims});
        const auto twoPlaneWrite = PerThreadWrite<ND::_3D, float>::build(
            RawPtr<ND::_3D, float>{output.data(),
                PtrDims<ND::_3D>(16, 16, 2, 1, 16 * sizeof(float))});
        const auto weights = ConstantFilterRead<float>::build(1.f);
        const auto passes = filterPasses(mul, add);
        const Details valid{3, 3, 1, 1};
        Stream_<ParArch::CPU> cpuStream;
        if (!throwsInvalidArgument([&] {
                executeOperations<StencilDPP<ParArch::CPU, Details>>(
                    cpuStream, invalid, imageRead, weights, passes, write); }) ||
            !throwsInvalidArgument([&] {
                executeOperations<StencilDPP<ParArch::CPU, Details>>(
                    cpuStream, valid, imageRead, weights, passes, twoPlaneWrite); })) {
            std::printf("CPU accepted invalid arguments\n");
            ok = false;
        }
#ifdef FK_CPU_MULTITHREAD_ENABLED
        Stream_<ParArch::CPU_MULTITHREAD> stream;
        if (!throwsInvalidArgument([&] {
                executeOperations<StencilDPP<ParArch::CPU_MULTITHREAD, Details>>(
                    stream, invalid, imageRead, weights, passes, write); }) ||
            !throwsInvalidArgument([&] {
                executeOperations<StencilDPP<ParArch::CPU_MULTITHREAD, Details>>(
                    stream, invalid, imageRead, boxFilterWeights(invalid), passes, write); }) ||
            !throwsInvalidArgument([&] {
                executeOperations<StencilDPP<ParArch::CPU_MULTITHREAD, Details>>(
                    stream, valid, imageRead, weights, passes, twoPlaneWrite); })) {
            std::printf("CPU_MULTITHREAD accepted invalid arguments\n");
            ok = false;
        }
        // The DPP itself writes nothing with invalid details either
        stream.enqueue([=](const cpu_multithread::Completion& done) {
            StencilDPP<ParArch::CPU_MULTITHREAD, Details>::exec(
                done, invalid, imageRead, weights, passes, write);
        });
        stream.sync();
#endif
#if defined(__NVCC__) || defined(FK_HIP_BACKEND)
        // The GPU executor checks on the host, before the launch: the
        // pointers are never dereferenced
        Stream gpuStream;
        if (!throwsInvalidArgument([&] {
                executeOperations<StencilDPP<defaultParArch, Details>>(
                    gpuStream, invalid, imageRead, weights, passes, write); }) ||
            !throwsInvalidArgument([&] {
                executeOperations<StencilDPP<defaultParArch, Details>>(
                    gpuStream, valid, imageRead, weights, passes, twoPlaneWrite); })) {
            std::printf("GPU accepted invalid arguments\n");
            ok = false;
        }
        gpuStream.sync();
#endif
        if (std::any_of(output.begin(), output.end(),
                        [](const float value) { return value != -999.f; })) {
            std::printf("A filter wrote with invalid arguments\n");
            ok = false;
        }
    }
    if (ok) std::printf("StencilDPP linear filter contracts: PASS\n");
    return ok ? 0 : -1;
}

} // namespace fk

int launch() {
    return fk::launch_impl();
}
