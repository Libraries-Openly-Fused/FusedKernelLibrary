/* Copyright 2023-2025 Oscar Amoros Huguet

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#ifndef FK_ARITHMETIC
#define FK_ARITHMETIC

#include <fused_kernel/core/execution_model/operation_model/operation_model.h>
#include <fused_kernel/core/utils/vector_utils.h>
#include <fused_kernel/core/data/tuple.h>
#include <fused_kernel/core/constexpr_libs/constexpr_cmath.h>

namespace fk {
    template <typename I1, typename I2 = I1, typename O = I1, typename IT = BinaryType>
    struct Add;

    template <typename I, typename P, typename O>
    struct Add<I, P, O, BinaryType> {
    private:
        using SelfType = Add<I, P, O, BinaryType>;
    public:
        FK_STATIC_STRUCT(Add, SelfType)
        using Parent = BinaryOperation<I, P, O, Add<I, P, O, BinaryType>>;
        DECLARE_BINARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
            return input + params;
        }
    };

    template <typename I1, typename I2, typename O>
    struct Add<I1, I2, O, UnaryType> {
    private:
        using SelfType = Add<I1, I2, O, UnaryType>;
    public:
        FK_STATIC_STRUCT(Add, SelfType)
        using Parent = UnaryOperation<Tuple<I1, I2>, O, Add<I1, I2, O, UnaryType>>;
        DECLARE_UNARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
            return get<0>(input) + get<1>(input);
        }
    };

    template <typename I1, typename I2 = I1, typename O = I1, typename IT = BinaryType>
    struct Sub;

    template <typename I, typename P, typename O>
    struct Sub<I, P, O, BinaryType> {
    private:
        using SelfType = Sub<I, P, O, BinaryType>;
    public:
        FK_STATIC_STRUCT(Sub, SelfType)
        using Parent = BinaryOperation<I, P, O, Sub<I, P, O, BinaryType>>;
        DECLARE_BINARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
            return input - params;
        }
    };

    template <typename I1, typename I2, typename O>
    struct Sub<I1, I2, O, UnaryType> {
    private:
        using SelfType = Sub<I1, I2, O, UnaryType>;
    public:
        FK_STATIC_STRUCT(Sub, SelfType)
        using Parent = UnaryOperation<Tuple<I1, I2>, O, Sub<I1, I2, O, UnaryType>>;
        DECLARE_UNARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
            return get<0>(input) - get<1>(input);
        }
    };

    template <typename I1, typename I2 = I1, typename O = I1, typename IT = BinaryType>
    struct Mul;

    template <typename I, typename P, typename O>
    struct Mul<I, P, O, BinaryType> {
    private:
        using SelfType = Mul<I, P, O, BinaryType>;
    public:
        FK_STATIC_STRUCT(Mul, SelfType)
        using Parent = BinaryOperation<I, P, O, Mul<I, P, O, BinaryType>>;
        DECLARE_BINARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
            return input * params;
        }
    };

    template <typename I1, typename I2, typename O>
    struct Mul<I1, I2, O, UnaryType> {
    private:
        using SelfType = Mul<I1, I2, O, UnaryType>;
    public:
        FK_STATIC_STRUCT(Mul, SelfType)
        using Parent = UnaryOperation<Tuple<I1, I2>, O, Mul<I1, I2, O, UnaryType>>;
        DECLARE_UNARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
            return get<0>(input) * get<1>(input);
        }
    };

    template <typename I1, typename I2 = I1, typename O = I1, typename IT = BinaryType>
    struct Div;

    template <typename I, typename P, typename O>
    struct Div<I, P, O, BinaryType> {
    private:
        using SelfType = Div<I, P, O, BinaryType>;
    public:
        FK_STATIC_STRUCT(Div, SelfType)
        using Parent = BinaryOperation<I, P, O, Div<I, P, O, BinaryType>>;
        DECLARE_BINARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
            return input / params;
        }
    };

    template <typename I1, typename I2, typename O>
    struct Div<I1, I2, O, UnaryType> {
    private:
        using SelfType = Div<I1, I2, O, UnaryType>;
    public:
        FK_STATIC_STRUCT(Div, SelfType)
        using Parent = UnaryOperation<Tuple<I1, I2>, O, Div<I1, I2, O, UnaryType>>;
        DECLARE_UNARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
            return get<0>(input) / get<1>(input);
        }
    };

    // Square<I, O>: the square of the input computed in O, channel by channel (cxp::square): static_cast<O>(x) * static_cast<O>(x).
    // O is a scalar for a scalar I, or a vector with the channels of I. For instance Square<float3, double3> squares each channel in
    // double, for a sum of squares.
    template <typename I, typename O = I>
    struct Square {
    private:
        using SelfType = Square<I, O>;
    public:
        FK_STATIC_STRUCT(Square, SelfType)
        using Parent = UnaryOperation<I, O, Square<I, O>>;
        DECLARE_UNARY_PARENT
        FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
            return cxp::square<OutputType>::f(input);
        }
    };
} // namespace fk

#endif
