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

// fk::IsNonZero (cxp::non_zero): 1 where the input is not 0 and 0 where it is, as the output type, channel by channel.
// fk::Square (cxp::square): the square of the input computed in the output type, channel by channel.
// The test is built for every back end (CPU, CUDA, HIP), and checks:
//   1. constant evaluation (static_asserts): scalars, vectors, -0, NaN, the output types, an integer output narrower than int;
//   2. on the back end, with TestCaseBuilder: scalars and vectors of float, int and uchar, with -0, NaN and the infinities;
//   3. on the back end and on the host, IsNonZero<float3, uint3> and Square<float3, double3> against the expressions they replace in
//      fkl-benchmarks' E20 (input.x != 0 ? 1u : 0u, and static_cast<double>(input.x) * static_cast<double>(input.x), channel by
//      channel), on 1,048,594 floats: every 4,096th bit pattern of the 32-bit range (NaNs, infinities and subnormals among them) and
//      the special values. The squares must have the same bits (two NaNs count as equal), the indicators the same values.
#include <tests/main.h>

#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/logical.h>
#include <fused_kernel/core/execution_model/executors.h>
#include <fused_kernel/core/utils/vector_utils.h>
#include <tests/operation_test_utils.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace isnonzero_square_test {

constexpr float fNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float fInf = std::numeric_limits<float>::infinity();

// 1. Constant evaluation
static_assert(cxp::non_zero<uint>::f(0.f) == 0u && cxp::non_zero<uint>::f(-0.f) == 0u && cxp::non_zero<uint>::f(2.5f) == 1u &&
              cxp::non_zero<uint>::f(-1e-30f) == 1u && cxp::non_zero<uint>::f(fInf) == 1u && cxp::non_zero<uint>::f(fNaN) == 1u,
              "non_zero of float: 0 and -0 give 0; any other value, NaN included, gives 1");
static_assert(cxp::non_zero<uchar>::f(0) == 0 && cxp::non_zero<uchar>::f(-7) == 1 && cxp::non_zero<double>::f(0.0) == 0.0 &&
              cxp::non_zero<double>::f(3) == 1.0, "non_zero of integers, and to other output types");
static_assert(std::is_same_v<decltype(cxp::non_zero<uchar>::f(5)), uchar>, "non_zero returns the output type");
static_assert(cxp::square<double>::f(3.f) == 9.0 && cxp::square<double>::f(-1.5f) == 2.25 &&
              cxp::square<double>::f(0.1f) == static_cast<double>(0.1f) * static_cast<double>(0.1f),
              "square in double: the float converted to double, then one product");
static_assert(cxp::square<double>::f(0.1f) != 0.1 * 0.1, "the input is converted, not the decimal value");
static_assert(cxp::square<float>::f(0.1f) == 0.1f * 0.1f && cxp::square<int>::f(-7) == 49 && cxp::square<int>::f(46340) == 2147395600,
              "square in the input's own type");
static_assert(cxp::square<uchar>::f(uchar{16}) == 0 && cxp::square<uchar>::f(uchar{255}) == 1 && cxp::square<int>::f(uchar{255}) == 65025,
              "an integer output narrower than int: the int product converted back (16 * 16 = 256 -> 0, 255 * 255 = 65025 -> 1)");
static_assert(std::is_same_v<decltype(cxp::square<uchar>::f(uchar{3})), uchar>, "square returns the output type");
static_assert(std::is_same_v<fk::IsNonZero<fk::float3, fk::uint3>::OutputType, fk::uint3> &&
              std::is_same_v<fk::IsNonZero<float>::OutputType, float> &&
              std::is_same_v<fk::Square<fk::float3, fk::double3>::OutputType, fk::double3> &&
              std::is_same_v<fk::Square<int>::OutputType, int>, "the output types, and the default O = I");
constexpr fk::uint3 nonZero3 = fk::IsNonZero<fk::float3, fk::uint3>::exec(fk::float3{0.f, 1.5f, -0.f});
static_assert(nonZero3.x == 0u && nonZero3.y == 1u && nonZero3.z == 0u, "IsNonZero channel by channel");
constexpr fk::double3 square3 = fk::Square<fk::float3, fk::double3>::exec(fk::float3{0.1f, -2.f, 3.f});
static_assert(square3.x == static_cast<double>(0.1f) * static_cast<double>(0.1f) && square3.y == 4.0 && square3.z == 9.0,
              "Square channel by channel");
constexpr fk::uchar4 nonZero4 = fk::IsNonZero<fk::uchar4>::exec(fk::uchar4{0, 1, 255, 0});
static_assert(nonZero4.x == 0 && nonZero4.y == 1 && nonZero4.z == 1 && nonZero4.w == 0, "IsNonZero of a uchar4");

// 2. On the back end
void addBackEndTests() {
    TestCaseBuilder<fk::IsNonZero<float, uint>>::addTest(testCases,
        std::array<float, 9>{0.f, -0.f, 1.f, -2.5f, 1e-30f, std::numeric_limits<float>::max(), fInf, -fInf, fNaN},
        std::array<uint, 9>{0u, 0u, 1u, 1u, 1u, 1u, 1u, 1u, 1u});
    TestCaseBuilder<fk::IsNonZero<int, uchar>>::addTest(testCases,
        std::array<int, 5>{0, 1, -1, std::numeric_limits<int>::max(), std::numeric_limits<int>::min()},
        std::array<uchar, 5>{0, 1, 1, 1, 1});
    TestCaseBuilder<fk::IsNonZero<double>>::addTest(testCases,
        std::array<double, 4>{0.0, -0.0, 1e-300, -3.0},
        std::array<double, 4>{0.0, 0.0, 1.0, 1.0});
    TestCaseBuilder<fk::IsNonZero<fk::float3, fk::uint3>>::addTest(testCases,
        std::array<fk::float3, 3>{fk::float3{0.f, 1.f, 0.f}, fk::float3{-0.f, 2.5f, fNaN}, fk::float3{255.f, -fInf, 0.f}},
        std::array<fk::uint3, 3>{fk::uint3{0u, 1u, 0u}, fk::uint3{0u, 1u, 1u}, fk::uint3{1u, 1u, 0u}});
    TestCaseBuilder<fk::IsNonZero<fk::uchar4>>::addTest(testCases,
        std::array<fk::uchar4, 2>{fk::uchar4{0, 1, 255, 0}, fk::uchar4{7, 0, 0, 128}},
        std::array<fk::uchar4, 2>{fk::uchar4{0, 1, 1, 0}, fk::uchar4{1, 0, 0, 1}});
    TestCaseBuilder<fk::Square<float, double>>::addTest(testCases,
        std::array<float, 5>{3.f, 0.1f, -1.5f, 1e20f, -0.f},
        std::array<double, 5>{9.0, static_cast<double>(0.1f) * static_cast<double>(0.1f), 2.25,
                              static_cast<double>(1e20f) * static_cast<double>(1e20f), 0.0});
    TestCaseBuilder<fk::Square<float>>::addTest(testCases,
        std::array<float, 4>{3.f, 0.1f, -1.5f, 255.f},
        std::array<float, 4>{9.f, 0.1f * 0.1f, 2.25f, 65025.f});
    TestCaseBuilder<fk::Square<int>>::addTest(testCases,
        std::array<int, 4>{-7, 46340, 0, 1},
        std::array<int, 4>{49, 2147395600, 0, 1});
    TestCaseBuilder<fk::Square<uchar>>::addTest(testCases,
        std::array<uchar, 4>{16, 15, 255, 2},
        std::array<uchar, 4>{0, 225, 1, 4});
    TestCaseBuilder<fk::Square<fk::float3, fk::double3>>::addTest(testCases,
        std::array<fk::float3, 2>{fk::float3{0.1f, -2.f, 3.f}, fk::float3{255.f, 1e-20f, -0.5f}},
        std::array<fk::double3, 2>{fk::double3{static_cast<double>(0.1f) * static_cast<double>(0.1f), 4.0, 9.0},
                                   fk::double3{65025.0, static_cast<double>(1e-20f) * static_cast<double>(1e-20f), 0.25}});
    TestCaseBuilder<fk::Square<fk::int2>>::addTest(testCases,
        std::array<fk::int2, 2>{fk::int2{-3, 4}, fk::int2{1000, -46340}},
        std::array<fk::int2, 2>{fk::int2{9, 16}, fk::int2{1000000, 2147395600}});
}

// 3. Against E20's expressions, on 1,048,594 floats
inline float floatFromBits(const uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(float));
    return value;
}

inline uint64_t bitsFromDouble(const double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(double));
    return bits;
}

// every 4,096th bit pattern from 0 to 0xFFFFF000 (1,048,576 values), then the special values (18)
std::vector<float> testValues() {
    std::vector<float> values;
    for (uint64_t bits = 0; bits <= 0xFFFFFFFFull; bits += 4096) {
        values.push_back(floatFromBits(static_cast<uint32_t>(bits)));
    }
    for (const float v : {0.f, -0.f, 1.f, -1.f, 0.5f, 255.f, std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
                          std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min(),
                          -std::numeric_limits<float>::denorm_min(), fInf, -fInf, fNaN, -fNaN, 1e-30f, 3.4e38f}) {
        values.push_back(v);
    }
    return values;
}

// E20's IsNonZero and Square (fkl-benchmarks opencv-cuda/reductions/e20_reductions.cu, namespace e20), one channel
inline uint e20NonZero(const float x) {
    return x != 0 ? 1u : 0u;
}
inline double e20Square(const float x) {
    return static_cast<double>(x) * static_cast<double>(x);
}

inline bool sameSquare(const double got, const double expected) {
    return (std::isnan(got) && std::isnan(expected)) || bitsFromDouble(got) == bitsFromDouble(expected);
}

bool checkOnHost() {
    const std::vector<float> values = testValues();
    uint64_t differ{0};
    for (const float v : values) {
        if (fk::IsNonZero<float, uint>::exec(v) != e20NonZero(v) || !sameSquare(fk::Square<float, double>::exec(v), e20Square(v))) {
            ++differ;
        }
    }
    std::cout << "IsNonZero<float, uint> and Square<float, double> against E20's expressions on the host: " << values.size() << " values, "
              << differ << " differ: " << (differ == 0 ? "\033[32mSuccess!!\033[0m" : "\033[31mFAIL!!\033[0m") << std::endl;
    return values.size() == 1048594 && differ == 0;
}

bool checkOnBackEnd() {
    const std::vector<float> values = testValues();
    const uint32_t pixels = static_cast<uint32_t>((values.size() + 2) / 3);   // three values per float3; the last one padded with 0
    fk::Stream stream;
    fk::Ptr1D<fk::float3> input(pixels);
    fk::Ptr1D<fk::uint3> nonZero(pixels);
    fk::Ptr1D<fk::double3> squares(pixels);
    const auto valueAt = [&](const size_t index) { return index < values.size() ? values[index] : 0.f; };
    for (uint32_t i = 0; i < pixels; ++i) {
        input.at(fk::Point{static_cast<int>(i), 0, 0}) = fk::float3{valueAt(3 * i), valueAt(3 * i + 1), valueAt(3 * i + 2)};
    }
    input.upload(stream);
    fk::Executor<fk::TransformDPP<>>::executeOperations(input, nonZero, stream, fk::IsNonZero<fk::float3, fk::uint3>::build());
    fk::Executor<fk::TransformDPP<>>::executeOperations(input, squares, stream, fk::Square<fk::float3, fk::double3>::build());
    nonZero.download(stream);
    squares.download(stream);
    stream.sync();
    uint64_t checked{0}, differ{0};
    for (uint32_t i = 0; i < pixels; ++i) {
        const fk::float3 in = input.at(fk::Point{static_cast<int>(i), 0, 0});
        const fk::uint3 nz = nonZero.at(fk::Point{static_cast<int>(i), 0, 0});
        const fk::double3 sq = squares.at(fk::Point{static_cast<int>(i), 0, 0});
        const float x[3] = {in.x, in.y, in.z};
        const uint n[3] = {nz.x, nz.y, nz.z};
        const double s[3] = {sq.x, sq.y, sq.z};
        for (int c = 0; c < 3; ++c) {
            ++checked;
            if (n[c] != e20NonZero(x[c]) || !sameSquare(s[c], e20Square(x[c]))) {
                if (++differ <= 5) {
                    std::cout << "back end: channel of " << x[c] << ": IsNonZero " << n[c] << " (E20 " << e20NonZero(x[c]) << "), Square " << s[c]
                              << " (E20 " << e20Square(x[c]) << ")" << std::endl;
                }
            }
        }
    }
    std::cout << "IsNonZero<float3, uint3> and Square<float3, double3> against E20's expressions on the back end: " << checked
              << " channels, " << differ << " differ: " << (differ == 0 ? "\033[32mSuccess!!\033[0m" : "\033[31mFAIL!!\033[0m") << std::endl;
    return checked == 3ull * pixels && differ == 0;
}

} // namespace isnonzero_square_test

START_ADDING_TESTS
isnonzero_square_test::addBackEndTests();
testCases["IsNonZero and Square against E20's expressions, host"] = isnonzero_square_test::checkOnHost;
testCases["IsNonZero and Square against E20's expressions, back end"] = isnonzero_square_test::checkOnBackEnd;
STOP_ADDING_TESTS

int launch() {
    RUN_ALL_TESTS
}
