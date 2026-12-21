/* Copyright 2025 Oscar Amoros Huguet
   Copyright 2025 Grup Mediapro S.L.U.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

#ifndef FK_CONSTEXPR_CMATH
#define FK_CONSTEXPR_CMATH

#include <fused_kernel/core/utils/utils.h>
#include <fused_kernel/core/utils/type_lists.h>
#include <fused_kernel/core/constexpr_libs/constexpr_vector_exec.h>

#include <type_traits>
#include <limits>

// The functions of this file are constexpr, so that they can be evaluated at compile time, and are the same code on the host and
// on the device. At run time on the host, a few of them (nearbyint) can use the instructions of the CPU instead. That needs to know
// whether the call is being constant evaluated: __builtin_is_constant_evaluated (GCC 9+, Clang, AMD Clang, MSVC 19.25+, and nvcc
// through its host compiler) tells it in C++17, as std::is_constant_evaluated does in C++20. The device passes of nvcc and HIP, NVRTC
// and the compilers without the builtin keep the code that is written in the functions.
#if !defined(FK_HOST_RUNTIME_MATH) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NVRTC_COMPILER)
#if defined(__has_builtin)
#if __has_builtin(__builtin_is_constant_evaluated)
#define FK_HOST_RUNTIME_MATH 1
#endif
#elif defined(_MSC_VER) && _MSC_VER >= 1925
#define FK_HOST_RUNTIME_MATH 1
#endif
#endif
#if defined(FK_HOST_RUNTIME_MATH)
#include <cmath>
#endif
// FK_DEVICE_RUNTIME_MATH: the device passes of nvcc and HIP can tell constant evaluation from run time too
// (__builtin_is_constant_evaluated in device code). Only cxp::round_cast uses it, to call the rounding conversion intrinsics of
// CUDA and HIP at run time; every other function keeps its written code on the device. NVRTC keeps the written code.
#if !defined(FK_DEVICE_RUNTIME_MATH) && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)) && !defined(NVRTC_COMPILER)
#if defined(__has_builtin)
#if __has_builtin(__builtin_is_constant_evaluated)
#define FK_DEVICE_RUNTIME_MATH 1
#endif
#endif
#endif

namespace cxp {
    template <typename T>
    constexpr T minValue = std::numeric_limits<T>::lowest();

    template <typename T>
    constexpr T maxValue = std::numeric_limits<T>::max();

    template <typename T>
    constexpr T smallestPositiveValue = std::is_floating_point_v<T> ? std::numeric_limits<T>::min() : static_cast<T>(1);

#define CXP_F_FUNC                                     \
    template <typename... Types>                       \
    FK_HOST_DEVICE_FUSE auto f(const Types&... vals) { \
        return Exec<BaseFunc>::exec(vals...);          \
    }

    struct isnan {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE bool exec(const ST& s) {
                return s != s;
            }
        };
        CXP_F_FUNC
    };

    struct isinf {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE bool exec(const ST& s) {
                return s == s && s != ST(0) && s + s == s;
            }
        };
        CXP_F_FUNC
    };

    struct is_even {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE bool exec(const ST& s) {
                static_assert(std::is_integral_v<ST>, "is_even only works with integral types");
                return (s & 1) == 0;
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_equal
    struct cmp_equal {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                static_assert(!std::is_same_v<ST1, bool> && std::is_fundamental_v<ST1>,
                    "First parameter must be a fundamental type other than bool");
                static_assert(!std::is_same_v<ST2, bool> && std::is_fundamental_v<ST2>,
                    "Second parameter must be a fundamental type other than bool");
                constexpr bool isAnyFloatingPoint = std::is_floating_point_v<ST1> || std::is_floating_point_v<ST2>;
                constexpr bool areBothSigned = std::is_signed_v<ST1> == std::is_signed_v<ST2>;
                if constexpr (isAnyFloatingPoint || areBothSigned) {
                    // Safe comparison cases
                    return s1 == s2;
                } else if constexpr (std::is_signed_v<ST1>) {
                    // T is signed, U is unsigned, both are integers
                    if (s1 < 0) return false; // Negative cannot equal any unsigned.
                    return static_cast<std::make_unsigned_t<ST1>>(s1) == s2;
                } else {
                    // T is unsigned, U is signed, both are integers
                    if (s2 < 0) return false; // Negative cannot equal any unsigned.
                    return s1 == static_cast<std::make_unsigned_t<ST2>>(s2);
                }
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_not_equal
    struct cmp_not_equal {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                return !cmp_equal::BaseFunc::exec(s1, s2);
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_less
    struct cmp_less {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                static_assert(!std::is_same_v<ST1, bool> && std::is_fundamental_v<ST1>,
                    "First parameter must be a fundamental type other than bool");
                static_assert(!std::is_same_v<ST2, bool> && std::is_fundamental_v<ST2>,
                    "Second parameter must be a fundamental type other than bool");
                constexpr bool isAnyFloatingPoint = std::is_floating_point_v<ST1> || std::is_floating_point_v<ST2>;
                constexpr bool areBothSigned = std::is_signed_v<ST1> == std::is_signed_v<ST2>;
                if constexpr (isAnyFloatingPoint || areBothSigned) {
                    // Safe comparison cases
                    return s1 < s2;
                } else if constexpr (std::is_signed_v<ST1>) {
                    // T is signed, U is unsigned, both are integers
                    if (s1 < 0) return true; // Signed negative is always less than unsigned.
                    return static_cast<std::make_unsigned_t<ST1>>(s1) < s2;
                } else {
                    // T is unsigned, U is signed, both are integers
                    if (s2 < 0) return false; // Unsigned is never less than a signed negative.
                    return s1 < static_cast<std::make_unsigned_t<ST2>>(s2);
                }
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_greater
    struct cmp_greater {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                return cmp_less::BaseFunc::exec(s2, s1);
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_less_equal
    struct cmp_less_equal {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                // Equivalent to "not greater than".
                return !cmp_greater::BaseFunc::exec(s1, s2);
            }
        };
        CXP_F_FUNC
    };

    // safe_cmp_greater_equal
    struct cmp_greater_equal {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template<typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE bool exec(const ST1& s1, const ST2& s2) {
                // Equivalent to "not less than".
                return !cmp_less::BaseFunc::exec(s1, s2);
            }
        };
        CXP_F_FUNC
    };

    struct round {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE ST exec(const ST& s) {
                static_assert(std::is_floating_point_v<ST>, "Input must be a floating-point type");
                if (isnan::BaseFunc::exec(s) || isinf::BaseFunc::exec(s)) {
                    return s;
                }
                // Casted to int instead of long long, because long long is very slow on GPU
                return (s > ST(0))
                    ? static_cast<ST>(static_cast<int>(s + ST(0.5)))
                    : static_cast<ST>(static_cast<int>(s - ST(0.5)));
            }
        };
        CXP_F_FUNC
    };

    struct floor {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE ST exec(const ST& s) {
                static_assert(std::is_floating_point_v<ST>, "Input must be a floating-point type");
                if (isnan::BaseFunc::exec(s) || isinf::BaseFunc::exec(s) || (s == static_cast<ST>(0))) {
                    return s;
                }
                if constexpr (std::is_same_v<ST, double>) {
                    // For double, we can use long long safely
                    const long long intPart = static_cast<long long>(s);
                    if (s < ST(0) && s != static_cast<ST>(intPart)) {
                        return static_cast<ST>(intPart - 1);
                    }
                    return static_cast<ST>(intPart);
                } else {
                    // For float, we use int to avoid performance issues with long long}
                    const ST intPart = static_cast<int>(s);
                    if (s < ST(0) && s != static_cast<ST>(intPart)) {
                        return static_cast<ST>(intPart - 1);
                    }
                    return static_cast<ST>(intPart);
                }
            }
        };
        CXP_F_FUNC
    };

    struct nearbyint {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE ST exec(const ST& s) {
                static_assert(std::is_floating_point_v<ST>, "Input must be a floating-point type");
                if (isnan::BaseFunc::exec(s) || isinf::BaseFunc::exec(s) || (s == static_cast<ST>(0))) {
                    return s;
                }
#if defined(FK_HOST_RUNTIME_MATH)
                if (!__builtin_is_constant_evaluated()) {
                    // At run time on the host: one instruction (roundss, cvtss2si...) instead of the branches below, which cost
                    // tens of cycles when the fractions are not predictable. Ties go to even, with the rounding mode to nearest,
                    // as below. The code below returns +0 for -0.5 <= s < 0 where std::nearbyint returns -0: the same value, but not
                    // the same bits, and the results are the same bits. The condition is on the input, not on the result
                    // (rounded == 0 ? 0 : rounded would be -0 == +0 to a compiler that does not keep the sign of zero).
                    const ST rounded = std::nearbyint(s);
                    return (s < static_cast<ST>(0) && s >= static_cast<ST>(-0.5)) ? static_cast<ST>(0) : rounded;
                }
#endif
                ST fl{0};
                // This is doing the same as floor, but we don't want to execute the previous if again
                if constexpr (std::is_same_v<ST, double>) {
                    // For double, we can use long long safely
                    const long long intPart = static_cast<long long>(s);
                    if (s < ST(0) && s != static_cast<ST>(intPart)) {
                        fl = static_cast<ST>(intPart - 1);
                    } else {
                        fl = static_cast<ST>(intPart);
                    }
                } else {
                    // For float, we use int to avoid performance issues with long long
                    const ST intPart = static_cast<int>(s);
                    if (s < ST(0) && s != static_cast<ST>(intPart)) {
                        fl = static_cast<ST>(intPart - 1);
                    } else {
                        fl = static_cast<ST>(intPart);
                    }
                }
                const ST frac = s - fl;
                if (frac < static_cast<ST>(0.5)) {
                    // Closer to the floor.
                    return fl;
                } else if (frac > static_cast<ST>(0.5)) {
                    // Closer to the ceiling.
                    return fl + static_cast<ST>(1.0);
                } else {
                    // Exactly 0.5, the tie-breaker case.
                    // We must round to the nearest *even* integer.
                    if constexpr (std::is_same_v<ST, double>) {
                        const auto i_f = static_cast<long long>(fl);
                        if (is_even::BaseFunc::exec(i_f)) {
                            // Floor is even, so round to it.
                            return fl;
                        } else {
                            // Floor is odd, so round to the ceiling (which must be even).
                            return fl + static_cast<ST>(1.0);
                        }
                    } else {
                        const auto i_f = static_cast<int>(fl);
                        if (is_even::BaseFunc::exec(i_f)) {
                            // Floor is even, so round to it.
                            return fl;
                        } else {
                            // Floor is odd, so round to the ceiling (which must be even).
                            return fl + static_cast<ST>(1.0);
                        }
                    }
                }
            }
        };
        CXP_F_FUNC
    };

    struct max {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s1, const ST& s2)
                -> std::enable_if_t<std::is_fundamental_v<ST>, ST> {
                return s1 >= s2 ? s1 : s2;
            }
        };
        CXP_F_FUNC
        template <typename ST>
        FK_HOST_DEVICE_FUSE ST f(const ST& s) {
            return s; 
        }
    };

    struct min {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s1, const ST& s2) 
                -> std::enable_if_t<std::is_fundamental_v<ST>, ST> {
                return s1 <= s2 ? s1 : s2;
            }
        };
        CXP_F_FUNC
        template <typename ST>
        FK_HOST_DEVICE_FUSE ST f(const ST& value) {
            return value; 
        }
    };

    struct abs {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s) {
                static_assert(std::is_fundamental_v<ST>, "abs does not support non fundamental types");
                if constexpr (std::is_signed_v<ST>) {
                    // For signed integrals, when x is std::numerical_limits<T>::lowest(),
                    // the result is undefined behavior in C++. So, for the sake of performance,
                    // we will not do any special treatment for those cases.
                    return s < static_cast<ST>(0) ? -s : s;
                } else {
                    return s;
                }
            }
        };
        CXP_F_FUNC
    };

    // NON SDT FUNCTIONS
    struct sum {
        struct BaseFunc {
            using InstanceType = fk::BinaryType;
            template <typename ST1, typename ST2>
            FK_HOST_DEVICE_FUSE auto exec(const ST1& s1, const ST2& s2) {
                return s1 + s2;
            }
        };
        CXP_F_FUNC
    };

    template <typename OT>
    struct cast {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s) {
                return static_cast<fk::VBase<OT>>(s);
            }
        };
        template <typename T>
        FK_HOST_DEVICE_FUSE auto f(const T& val) {
            static_assert(fk::AreSS<OT, T>::value || fk::AreVVEqCN<OT, T>::value,
                "Can only cast from scalar to scalar or from vector to vector of the same number of channels.");
            return Exec<BaseFunc>::exec(val);
        }
    };

    // non_zero<OT>: 1 where a value is not 0 and 0 where it is, as the base type of OT (channel by channel when OT is a vector type):
    // s != 0 ? 1 : 0. A NaN is not 0 (gives 1); -0 is 0 (gives 0).
    template <typename OT>
    struct non_zero {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s) {
                using Out = fk::VBase<OT>;
                static_assert(std::is_fundamental_v<ST>, "non_zero does not support non fundamental types");
                return s != static_cast<ST>(0) ? static_cast<Out>(1) : static_cast<Out>(0);
            }
        };
        template <typename T>
        FK_HOST_DEVICE_FUSE auto f(const T& val) {
            static_assert(fk::AreSS<OT, T>::value || fk::AreVVEqCN<OT, T>::value,
                "The output is a scalar for a scalar, or a vector with the same number of channels for a vector.");
            return Exec<BaseFunc>::exec(val);
        }
    };

    // square<OT>: the square of a value computed in the base type of OT (channel by channel when OT is a vector type):
    // static_cast<OT>(s) * static_cast<OT>(s), one conversion and one product, no other rounding. For an integer OT narrower than int
    // the product (an int, by the integer promotions) is converted back to OT.
    template <typename OT>
    struct square {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s) {
                using Out = fk::VBase<OT>;
                static_assert(std::is_fundamental_v<ST>, "square does not support non fundamental types");
                return static_cast<Out>(static_cast<Out>(s) * static_cast<Out>(s));
            }
        };
        template <typename T>
        FK_HOST_DEVICE_FUSE auto f(const T& val) {
            static_assert(fk::AreSS<OT, T>::value || fk::AreVVEqCN<OT, T>::value,
                "The output is a scalar for a scalar, or a vector with the same number of channels for a vector.");
            return Exec<BaseFunc>::exec(val);
        }
    };

    // round_cast<OT>: rounds a float or a double to the nearest integer, ties to even, and converts it to the integer type OT
    // (to the base type of OT, channel by channel, when OT is a vector type), as CUDA's __float2int_rn and __float2uint_rn do.
    // It does not clamp or saturate (cxp::saturate_cast does). The result is the same on every back end when the rounded value is
    // in the range of the integer type: for uchar, every input in [-0.5, 255.5). Outside that range, and for NaN and the
    // infinities, the result is the target's:
    //   - CUDA: the intrinsics clamp to the range of int, unsigned int, long long or unsigned long long (a negative input gives 0 for
    //     the unsigned types), and the conversion to a narrower type then wraps (300.f gives 44 as a uchar);
    //   - HIP: the intrinsics of the same names round, then convert with a C++ cast, which is not defined there (the conversion
    //     instructions of AMD GPUs clamp);
    //   - the host: std::nearbyint and static_cast, which are not defined there;
    //   - constant evaluation: it does not compile.
    // How it rounds:
    //   - CUDA and HIP device code (FK_DEVICE_RUNTIME_MATH): the intrinsics (__float2int_rn, __float2uint_rn, __float2ll_rn,
    //     __float2ull_rn and the __double2* ones), one rounding conversion (cvt.rni on NVIDIA GPUs; v_rndne and v_cvt on AMD
    //     GPUs), then a static_cast to a narrower type;
    //   - the host at run time (FK_HOST_RUNTIME_MATH): std::nearbyint, with the default rounding mode (to nearest), then static_cast;
    //   - constant evaluation, and the compilers that cannot tell it from run time: cxp::nearbyint, then static_cast.
    template <typename OT>
    struct round_cast {
        struct BaseFunc {
            using InstanceType = fk::UnaryType;
            template <typename ST>
            FK_HOST_DEVICE_FUSE auto exec(const ST& s) {
                using Out = fk::VBase<OT>;
                static_assert(std::is_floating_point_v<ST>, "round_cast rounds a float or a double");
                static_assert(std::is_integral_v<Out> && !std::is_same_v<Out, bool>,
                              "round_cast converts to an integer type other than bool");
#if defined(FK_DEVICE_RUNTIME_MATH)
                if (!__builtin_is_constant_evaluated()) {
                    if constexpr (std::is_same_v<ST, float>) {
                        if constexpr (sizeof(Out) > sizeof(int)) {
                            if constexpr (std::is_signed_v<Out>) {
                                return static_cast<Out>(__float2ll_rn(s));
                            } else {
                                return static_cast<Out>(__float2ull_rn(s));
                            }
                        } else if constexpr (std::is_signed_v<Out>) {
                            return static_cast<Out>(__float2int_rn(s));
                        } else {
                            return static_cast<Out>(__float2uint_rn(s));
                        }
                    } else {
                        static_assert(std::is_same_v<ST, double>, "round_cast rounds a float or a double");
                        if constexpr (sizeof(Out) > sizeof(int)) {
                            if constexpr (std::is_signed_v<Out>) {
                                return static_cast<Out>(__double2ll_rn(s));
                            } else {
                                return static_cast<Out>(__double2ull_rn(s));
                            }
                        } else if constexpr (std::is_signed_v<Out>) {
                            return static_cast<Out>(__double2int_rn(s));
                        } else {
                            return static_cast<Out>(__double2uint_rn(s));
                        }
                    }
                }
#elif defined(FK_HOST_RUNTIME_MATH)
                if (!__builtin_is_constant_evaluated()) {
                    return static_cast<Out>(std::nearbyint(s));
                }
#endif
                return static_cast<Out>(nearbyint::BaseFunc::exec(s));
            }
        };
        template <typename T>
        FK_HOST_DEVICE_FUSE auto f(const T& val) {
            static_assert(fk::AreSS<OT, T>::value || fk::AreVVEqCN<OT, T>::value,
                "Can only round_cast from scalar to scalar or from vector to vector of the same number of channels.");
            return Exec<BaseFunc>::exec(val);
        }
    };

#undef CXP_F_FUNC

} // namespace cxp

#endif
