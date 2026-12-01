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

// fk::RoundCast (cxp::round_cast): round to the nearest integer, ties to even, then convert to an integer type, with no clamping.
// The test is built for every back end (CPU, CUDA, HIP), and checks:
//   1. constant evaluation (static_asserts): the ties, the negative values, the vector types;
//   2. on the back end (the device for CUDA and HIP), with TestCaseBuilder: the ties and the other values for uchar, ushort, short,
//      int, long long and unsigned long long, from float and from double, and the vector types. Every value is in the range
//      where the result is the same on every back end: its rounded value is in the range of the output type;
//   3. every float in [0, 255] (and -0), converted to uchar: on the host at run time, and on the back end, both against
//      static_cast<uchar>(std::nearbyint(value)) with the default rounding mode. On the host the same values are converted to int too.
#include <tests/main.h>

#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/core/execution_model/executors.h>
#include <fused_kernel/core/utils/vector_utils.h>
#include <tests/operation_test_utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace round_cast_test {

// 1. Constant evaluation
static_assert(cxp::round_cast<uchar>::f(0.5f) == 0 && cxp::round_cast<uchar>::f(1.5f) == 2 &&
              cxp::round_cast<uchar>::f(2.5f) == 2 && cxp::round_cast<uchar>::f(254.5f) == 254,
              "the ties go to even (float to uchar)");
static_assert(cxp::round_cast<uchar>::f(-0.5f) == 0 && cxp::round_cast<uchar>::f(255.49998f) == 255 &&
              cxp::round_cast<uchar>::f(127.5f) == 128 && cxp::round_cast<uchar>::f(0.f) == 0,
              "the ends of the range of uchar, and 127.5");
static_assert(cxp::round_cast<int>::f(-2.5f) == -2 && cxp::round_cast<int>::f(-1.5f) == -2 && cxp::round_cast<int>::f(-0.5f) == 0 &&
              cxp::round_cast<int>::f(-1000.5f) == -1000 && cxp::round_cast<int>::f(1000.5f) == 1000,
              "the negative ties go to even (float to int)");
static_assert(cxp::round_cast<int>::f(2.5) == 2 && cxp::round_cast<int>::f(3.5) == 4 && cxp::round_cast<int>::f(-2147483647.5) == -2147483647 - 1,
              "double to int");
static_assert(cxp::round_cast<long long>::f(4294967296.5) == 4294967296LL && cxp::round_cast<unsigned long long>::f(2.5) == 2ULL,
              "double to the 64 bit integers");
static_assert(fk::RoundCast<float, uchar>::exec(2.5f) == 2 && fk::RoundCast<double, short>::exec(-2.5) == -2,
              "fk::RoundCast is cxp::round_cast");
static_assert(std::is_same_v<fk::RoundCast<fk::float3, fk::uchar3>::OutputType, fk::uchar3>, "vector to vector");
constexpr fk::uchar3 vectorResult = fk::RoundCast<fk::float3, fk::uchar3>::exec(fk::float3{0.5f, 1.5f, 254.5f});
static_assert(vectorResult.x == 0 && vectorResult.y == 2 && vectorResult.z == 254, "channel by channel");

// 2. On the back end
void addBackEndTests() {
    TestCaseBuilder<fk::RoundCast<float, uchar>>::addTest(testCases,
        std::array<float, 12>{0.5f, 1.5f, 2.5f, 254.5f, -0.5f, -0.25f, 0.f, 255.f, 127.5f, 128.5f, 255.49998f, 99.49999f},
        std::array<uchar, 12>{0, 2, 2, 254, 0, 0, 0, 255, 128, 128, 255, 99});
    TestCaseBuilder<fk::RoundCast<double, uchar>>::addTest(testCases,
        std::array<double, 6>{0.5, 1.5, 2.5, 254.5, -0.5, 255.4999999},
        std::array<uchar, 6>{0, 2, 2, 254, 0, 255});
    TestCaseBuilder<fk::RoundCast<float, int>>::addTest(testCases,
        std::array<float, 10>{-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, -1000.5f, 1000.5f, 16777215.f, -16777215.f},
        std::array<int, 10>{-2, -2, 0, 0, 2, 2, -1000, 1000, 16777215, -16777215});
    TestCaseBuilder<fk::RoundCast<double, int>>::addTest(testCases,
        std::array<double, 7>{0.5, 1.5, 2.5, 254.5, -2.5, 2147483646.5, -2147483647.5},
        std::array<int, 7>{0, 2, 2, 254, -2, 2147483646, -2147483647 - 1});
    TestCaseBuilder<fk::RoundCast<float, ushort>>::addTest(testCases,
        std::array<float, 5>{0.5f, 1.5f, 65534.5f, 65535.f, 32768.5f},
        std::array<ushort, 5>{0, 2, 65534, 65535, 32768});
    TestCaseBuilder<fk::RoundCast<float, short>>::addTest(testCases,
        std::array<float, 5>{-32768.f, 32767.f, -2.5f, 2.5f, -3.5f},
        std::array<short, 5>{-32768, 32767, -2, 2, -4});
    TestCaseBuilder<fk::RoundCast<float, uint>>::addTest(testCases,
        std::array<float, 4>{0.5f, 2.5f, 4294967040.f, 16777216.f},
        std::array<uint, 4>{0u, 2u, 4294967040u, 16777216u});
    TestCaseBuilder<fk::RoundCast<float, long long>>::addTest(testCases,
        std::array<float, 4>{-2.5f, 1.5f, 4294967296.f, -1099511627776.f},
        std::array<long long, 4>{-2, 2, 4294967296LL, -1099511627776LL});
    TestCaseBuilder<fk::RoundCast<double, unsigned long long>>::addTest(testCases,
        std::array<double, 3>{0.5, 2.5, 4294967296.5},
        std::array<unsigned long long, 3>{0ULL, 2ULL, 4294967296ULL});
    TestCaseBuilder<fk::RoundCast<fk::float3, fk::uchar3>>::addTest(testCases,
        std::array<fk::float3, 2>{fk::float3{0.5f, 1.5f, 2.5f}, fk::float3{254.5f, 255.f, 127.5f}},
        std::array<fk::uchar3, 2>{fk::uchar3{0, 2, 2}, fk::uchar3{254, 255, 128}});
    TestCaseBuilder<fk::RoundCast<fk::float4, fk::int4>>::addTest(testCases,
        std::array<fk::float4, 2>{fk::float4{-2.5f, -1.5f, 0.5f, 1.5f}, fk::float4{-0.5f, 2.5f, 3.5f, -1000.5f}},
        std::array<fk::int4, 2>{fk::int4{-2, -2, 0, 2}, fk::int4{0, 2, 4, -1000}});
    TestCaseBuilder<fk::RoundCast<fk::double2, fk::uint2>>::addTest(testCases,
        std::array<fk::double2, 2>{fk::double2{2.5, 3.5}, fk::double2{0.5, 65535.5}},
        std::array<fk::uint2, 2>{fk::uint2{2u, 4u}, fk::uint2{0u, 65536u}});
}

// 3. Every float in [0, 255], and -0
constexpr uint32_t lastBits = 0x437F0000u;  // 255.f
static_assert(lastBits == 1132396544u, "the bits of 255.f");

inline float floatFromBits(const uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(float));
    return value;
}

inline uchar referenceUchar(const float value) {
    return static_cast<uchar>(std::nearbyint(value));
}

bool exhaustiveOnHost() {
    uint64_t checked{0}, differ{0}, differInt{0};
    const auto checkOne = [&](const float value) {
        ++checked;
        if (cxp::round_cast<uchar>::f(value) != referenceUchar(value)) {
            if (++differ <= 5) {
                std::cout << "host: round_cast<uchar>(" << value << ") = " << static_cast<int>(cxp::round_cast<uchar>::f(value))
                          << ", std::nearbyint gives " << static_cast<int>(referenceUchar(value)) << std::endl;
            }
        }
        if (fk::RoundCast<float, int>::exec(value) != static_cast<int>(std::nearbyint(value))) {
            ++differInt;
        }
    };
    for (uint32_t bits = 0; bits <= lastBits; ++bits) {
        checkOne(floatFromBits(bits));
    }
    checkOne(-0.f);
    std::cout << "Every float in [0, 255] and -0 on the host: " << checked << " values, " << differ << " differ (uchar), "
              << differInt << " differ (int): " << (differ == 0 && differInt == 0 ? "\033[32mSuccess!!\033[0m" : "\033[31mFAIL!!\033[0m")
              << std::endl;
    return checked == uint64_t{lastBits} + 2 && differ == 0 && differInt == 0;
}

bool exhaustiveOnBackEnd() {
    constexpr uint32_t chunk = 1u << 24;
    fk::Stream stream;
    fk::Ptr1D<float> input(chunk);
    fk::Ptr1D<uchar> output(chunk);
    uint64_t checked{0}, differ{0};
    for (uint64_t first = 0; first <= lastBits; first += chunk) {
        const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(chunk, uint64_t{lastBits} + 1 - first));
        const bool last = first + chunk > lastBits;
        for (uint32_t i = 0; i < chunk; ++i) {
            // the last chunk also holds -0; the rest of it is 0
            const float value = i < count ? floatFromBits(static_cast<uint32_t>(first + i)) : (i == count ? -0.f : 0.f);
            input.at(fk::Point{static_cast<int>(i), 0, 0}) = value;
        }
        input.upload(stream);
        fk::Executor<fk::TransformDPP<>>::executeOperations(input, output, stream, fk::RoundCast<float, uchar>::build());
        output.download(stream);
        stream.sync();
        const uint32_t toCheck = last ? count + 1 : count;
        for (uint32_t i = 0; i < toCheck; ++i) {
            const float value = input.at(fk::Point{static_cast<int>(i), 0, 0});
            const uchar got = output.at(fk::Point{static_cast<int>(i), 0, 0});
            ++checked;
            if (got != referenceUchar(value)) {
                if (++differ <= 5) {
                    std::cout << "back end: RoundCast<float, uchar>(" << value << ") = " << static_cast<int>(got)
                              << ", std::nearbyint gives " << static_cast<int>(referenceUchar(value)) << std::endl;
                }
            }
        }
    }
    std::cout << "Every float in [0, 255] and -0 on the back end: " << checked << " values, " << differ << " differ: "
              << (differ == 0 ? "\033[32mSuccess!!\033[0m" : "\033[31mFAIL!!\033[0m") << std::endl;
    return checked == uint64_t{lastBits} + 2 && differ == 0;
}

} // namespace round_cast_test

START_ADDING_TESTS
round_cast_test::addBackEndTests();
testCases["RoundCast every float in [0, 255], host"] = round_cast_test::exhaustiveOnHost;
testCases["RoundCast every float in [0, 255], back end"] = round_cast_test::exhaustiveOnBackEnd;
STOP_ADDING_TESTS

int launch() {
    RUN_ALL_TESTS
}
