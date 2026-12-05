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

// The check of the IOps that the executors of StencilDPP make (stencil_detail::iopsAreValid and
// stencil_detail::reportIOps, in include/fused_kernel/algorithms/image_processing/stencil.h), made as the one of
// ReduceDPP (utest_reduce_dpp_check). The mistakes of this test:
//   1. an IOp of a pass that is not a compute IOp (a Write where the AccumulationIOp goes)
//   2. what the window gives is not convertible to the InputType of a FirstIOp (a float window, a FirstIOp of float3)
//   3. an AccumulationIOp that does not take a Tuple of two accumulated values (a Cast)
//   4. a FirstIOp that does not give the accumulator type (a float, for an accumulator that is a double)
//   5. the accumulator type does not convert to the input type of its FinalIOp (a float, for a float3)
//   6. a pass that is not the last gives another type than the image read's (a double, for a float image)
//   7. the output type of the last FinalIOp does not convert to the input type of the write (a float3, for floats)
//   8. an accumulator that can not be assigned (a struct with a const member)
//   9. an image read that is not complete (a batch of Crops without the read that they crop)
//  10. a weight read that is not complete (the same)
//  11. what writes is not a Write IOp (a Cast)
//  12. the passes are not a Tuple of Tuple<FirstIOp, AccumulationIOp, FinalIOp> (one pass, not in a Tuple)
//  13. five passes
//  14. a weight read given to a StencilDPP without weights
//  15. no weight read given to a StencilDPP with weights
// They are one per static_assert of the checks. Without a macro this file is the test of the correct executions, on the
// architecture of the target. With FKL_STENCIL_CHECK_WRONG=1 to 15 the file holds only the WRONG execution, which must
// not compile: CMakeLists.txt of this folder builds each one as a target that is not part of "all", with a ctest test
// that passes only if the build fails with the message of the check and with no other error.
#include <tests/main.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/image_processing/crop.h>
#include <fused_kernel/algorithms/image_processing/stencil.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/execution_model/stream.h>

#include <array>

#ifndef FKL_STENCIL_CHECK_WRONG
#define FKL_STENCIL_CHECK_WRONG 0
#endif

// The architecture of the executions: that of the target, or ParArch::CPU_MULTITHREAD with FKL_STENCIL_CHECK_CPU_MT
#ifdef FKL_STENCIL_CHECK_CPU_MT
constexpr fk::ParArch STENCIL_CHECK_ARCH = fk::ParArch::CPU_MULTITHREAD;
#else
constexpr fk::ParArch STENCIL_CHECK_ARCH = fk::defaultParArch;
#endif
using StencilCheckStream = fk::Stream_<STENCIL_CHECK_ARCH>;
using StencilCheckNone = fk::StencilDPP<STENCIL_CHECK_ARCH, fk::StencilDPPDetails<fk::StencilWeights::NONE>>;
using StencilCheckRead = fk::StencilDPP<STENCIL_CHECK_ARCH, fk::StencilDPPDetails<fk::StencilWeights::READ>>;
constexpr fk::StencilDPPDetails<fk::StencilWeights::NONE> STENCIL_CHECK_NONE{3, 3, 1, 1};
constexpr fk::StencilDPPDetails<fk::StencilWeights::READ> STENCIL_CHECK_READ{3, 3, 1, 1};

constexpr int STENCIL_CHECK_W = 8;
constexpr int STENCIL_CHECK_H = 4;

#if FKL_STENCIL_CHECK_WRONG == 0
// As in utest_reduce_dpp_check: g++ does not instantiate the function templates that an instantiation uses after its
// first error, so here the report of three "IOps" that are not IOps is specialized to say nothing: executing them
// compiles only if the executor discards the execution, with every compiler.
struct StencilCheckNotAnIOp {};
namespace fk {
    namespace stencil_detail {
        template <>
        struct IOpsReport<4, StencilCheckNotAnIOp, NullType, StencilCheckNotAnIOp, StencilCheckNotAnIOp, false> {
            static constexpr bool reported = true;
        };
    } // namespace stencil_detail
} // namespace fk
#endif

#if FKL_STENCIL_CHECK_WRONG == 8
// An accumulator with a const member, and the IOps of a pass that uses it
struct StencilCheckConst {
    const float value = 0.f;
};
struct StencilCheckToConst {
private:
    using SelfType = StencilCheckToConst;
public:
    FK_STATIC_STRUCT(StencilCheckToConst, SelfType)
    using Parent = fk::UnaryOperation<float, StencilCheckConst, StencilCheckToConst>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return StencilCheckConst{input};
    }
};
struct StencilCheckAddConst {
private:
    using SelfType = StencilCheckAddConst;
public:
    FK_STATIC_STRUCT(StencilCheckAddConst, SelfType)
    using Parent = fk::UnaryOperation<fk::Tuple<StencilCheckConst, StencilCheckConst>, StencilCheckConst,
                                      StencilCheckAddConst>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        return StencilCheckConst{fk::get<0>(input).value + fk::get<1>(input).value};
    }
};
struct StencilCheckFromConst {
private:
    using SelfType = StencilCheckFromConst;
public:
    FK_STATIC_STRUCT(StencilCheckFromConst, SelfType)
    using Parent = fk::UnaryOperation<StencilCheckConst, float, StencilCheckFromConst>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType& input) {
        return input.value;
    }
};
#endif

int launch() {
    StencilCheckStream stream;
    fk::Ptr2D<float> in(STENCIL_CHECK_W, STENCIL_CHECK_H);
    fk::Ptr2D<float> out(STENCIL_CHECK_W, STENCIL_CHECK_H);
    const auto read = fk::PerThreadRead<fk::ND::_2D, float>::build(in);
    const auto write = fk::PerThreadWrite<fk::ND::_2D, float>::build(out);
    const auto weights = fk::ConstantFilterRead<float>::build(1.f);
    const auto same = fk::Cast<float, float>::build();
    const auto add = fk::Add<float, float, float, fk::UnaryType>::build();
    const auto crops = fk::Crop<>::build(std::array<fk::Rect, 2>{fk::Rect(0, 0, 4, 2), fk::Rect(2, 1, 4, 2)});
#if FKL_STENCIL_CHECK_WRONG == 0
    // Wrong IOps with a silent report: nothing else is instantiated with them (see StencilCheckNotAnIOp)
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, StencilCheckNotAnIOp{}, StencilCheckNotAnIOp{},
                                            StencilCheckNotAnIOp{});
    (void)crops;
    // The correct executions: the 3 x 3 sum of a constant image of 1, without weights (accumulated in a double and
    // written as a float), then with the weight 2 (the products), so 9 and then 18 everywhere
    for (int y = 0; y < STENCIL_CHECK_H; ++y) {
        for (int x = 0; x < STENCIL_CHECK_W; ++x) {
            in.at(fk::Point{x, y, 0}) = 1.f;
            out.at(fk::Point{x, y, 0}) = -1.f;
        }
    }
    in.upload(stream);
    out.upload(stream);
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(fk::Cast<float, double>::build(),
                                      fk::Add<double, double, double, fk::UnaryType>::build(),
                                      fk::Cast<double, float>::build())),
        write);
    out.download(stream);
    stream.sync();
    bool ok = true;
    for (int y = 0; y < STENCIL_CHECK_H; ++y)
        for (int x = 0; x < STENCIL_CHECK_W; ++x) ok = ok && out.at(fk::Point{x, y, 0}) == 9.f;
    fk::executeOperations<StencilCheckRead>(stream, STENCIL_CHECK_READ, read, fk::ConstantFilterRead<float>::build(2.f),
        fk::make_tuple(fk::make_tuple(fk::Mul<float, float, float, fk::UnaryType>::build(), add, same)), write);
    out.download(stream);
    stream.sync();
    for (int y = 0; y < STENCIL_CHECK_H; ++y)
        for (int x = 0; x < STENCIL_CHECK_W; ++x) ok = ok && out.at(fk::Point{x, y, 0}) == 18.f;
    (void)weights;
    return ok ? 0 : -1;
#elif FKL_STENCIL_CHECK_WRONG == 1
    // A Write where the AccumulationIOp goes
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, write, same)), write);
#elif FKL_STENCIL_CHECK_WRONG == 2
    // The window gives Tuple<float, float> and the FirstIOp takes Tuple<float3, float>
    fk::executeOperations<StencilCheckRead>(stream, STENCIL_CHECK_READ, read, weights,
        fk::make_tuple(fk::make_tuple(fk::Mul<fk::float3, float, float, fk::UnaryType>::build(), add, same)),
        write);
#elif FKL_STENCIL_CHECK_WRONG == 3
    // An AccumulationIOp that takes one value, not a Tuple of two accumulated values
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, same, same)), write);
#elif FKL_STENCIL_CHECK_WRONG == 4
    // The FirstIOp gives a float and the accumulator is a double: the Cast<float, double> is missing
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, fk::Add<double, double, double, fk::UnaryType>::build(),
                                      fk::Cast<double, float>::build())),
        write);
#elif FKL_STENCIL_CHECK_WRONG == 5
    // The accumulator is a float and the FinalIOp takes a float3
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, add, fk::Cast<fk::float3, float>::build())), write);
#elif FKL_STENCIL_CHECK_WRONG == 6
    // The first of two passes gives a double, and the image read gives floats
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, add, fk::Cast<float, double>::build()), fk::make_tuple(same, add, same)),
        write);
#elif FKL_STENCIL_CHECK_WRONG == 7
    // The last FinalIOp gives a float3 and the write takes a float
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, add, fk::Cast<float, fk::float3>::build())), write);
#elif FKL_STENCIL_CHECK_WRONG == 8
    // An accumulator with a const member: it can not be assigned
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(StencilCheckToConst::build(), StencilCheckAddConst::build(),
                                      StencilCheckFromConst::build())),
        write);
#elif FKL_STENCIL_CHECK_WRONG == 9
    // A batch of Crops without the read that they crop, as the image read
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, crops,
        fk::make_tuple(fk::make_tuple(same, add, same)), write);
#elif FKL_STENCIL_CHECK_WRONG == 10
    // A batch of Crops without the read that they crop, as the weight read
    fk::executeOperations<StencilCheckRead>(stream, STENCIL_CHECK_READ, read, crops,
        fk::make_tuple(fk::make_tuple(fk::Mul<float, float, float, fk::UnaryType>::build(), add, same)), write);
#elif FKL_STENCIL_CHECK_WRONG == 11
    // A compute IOp where the write goes
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(fk::make_tuple(same, add, same)), same);
#elif FKL_STENCIL_CHECK_WRONG == 12
    // One pass that is not inside the Tuple of the passes
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read, fk::make_tuple(same, add, same),
                                            write);
#elif FKL_STENCIL_CHECK_WRONG == 13
    // Five passes
    const auto pass = fk::make_tuple(same, add, same);
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read,
        fk::make_tuple(pass, pass, pass, pass, pass), write);
#elif FKL_STENCIL_CHECK_WRONG == 14
    // A weight read given to a StencilDPP without weights
    fk::executeOperations<StencilCheckNone>(stream, STENCIL_CHECK_NONE, read, weights,
        fk::make_tuple(fk::make_tuple(same, add, same)), write);
#elif FKL_STENCIL_CHECK_WRONG == 15
    // No weight read given to a StencilDPP with weights
    fk::executeOperations<StencilCheckRead>(stream, STENCIL_CHECK_READ, read,
        fk::make_tuple(fk::make_tuple(same, add, same)), write);
#else
#error "FKL_STENCIL_CHECK_WRONG must be from 0 to 15"
#endif
#if FKL_STENCIL_CHECK_WRONG != 0
    stream.sync();
    return 0;
#endif
}
