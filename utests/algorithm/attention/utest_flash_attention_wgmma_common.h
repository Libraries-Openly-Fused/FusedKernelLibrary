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

#ifndef FK_UTEST_FLASH_ATTENTION_WGMMA_COMMON_H
#define FK_UTEST_FLASH_ATTENTION_WGMMA_COMMON_H

/* A stand-in for wgmma.mma_async on a GPU of compute capability 9.0 or later that does not have it, as the RTX 5050 (sm_120).
 *
 * D and A of a product of a warpgroup have in registers the layout of four warps with mma.sync, so every warp computes its 16
 * rows with mma.sync, on real tensor cores. B, and A if it is in shared memory, are read from the address that the descriptor
 * says. This code decodes the descriptor itself, from the text of the PTX ISA 9.5 (9.7.17.5.1.2), and does not use the
 * functions with which the DPP makes it: a wrong descriptor gives a wrong output.
 *
 * It works in two ways:
 * - at once (no memory): a product is complete when it returns, and the machine does nothing;
 * - late (memory): a product only notes its operands. Until the wait that completes it D holds NaN, and A and B are read
 *   there. So a missing wait, or an operand that is written too early, gives a wrong output. The wait also counts mistakes: a
 *   register of D that somebody wrote in between, a product without a fence after the last wait, or one without a commit. */

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_wgmma.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace wgmma_standin {
using namespace fk;

// How the products read a matrix in shared memory: as the PTX ISA says, or with one of the mistakes that the tests look for
enum class Mistake : int { NONE, NO_SWIZZLE, LEADING_STRIDE, STRIDE, TRANSPOSED, START };

/* The address of an element: the element k of the row i of A or of the column i of B. K-major (not transposed): the elements
 * k of a row are side by side, in one line; the stride goes from 8 rows to the next 8. MN-major (transposed): the elements i
 * of a k are side by side, the leading stride goes from a line to the next one of the same k, the stride from 8 k to the
 * next 8. Swizzling exchanges the 16-byte pieces of a line, by the bits 7 and up of the address. */
__device__ __forceinline__ uint32_t elementAddress(const uint64_t descriptor, const bool transposed, const int i, const int k,
                                                   const int bytes, const Mistake mistake) {
    const uint32_t start = (static_cast<uint32_t>(descriptor) & 0x3fff) << 4;
    const uint32_t leading = (static_cast<uint32_t>(descriptor >> 16) & 0x3fff) << 4;
    const uint32_t stride = (static_cast<uint32_t>(descriptor >> 32) & 0x3fff) << 4;
    const uint32_t mode = static_cast<uint32_t>(descriptor >> 62);          // 1: 128 bytes, 2: 64 bytes, 3: 32 bytes
    const uint32_t line = mode == 1 ? 128 : mode == 2 ? 64 : 32;
    const bool mnMajor = transposed || mistake == Mistake::TRANSPOSED;
    const uint32_t row = static_cast<uint32_t>(mnMajor ? k : i);
    const uint32_t byte = static_cast<uint32_t>((mnMajor ? i : k) * bytes);
    uint32_t address = start + (mistake == Mistake::START ? 32 : 0) + row % 8 * line + byte % line;
    address += row / 8 * (mistake == Mistake::STRIDE ? stride / 2 : stride);
    address += byte / line * (mistake == Mistake::LEADING_STRIDE ? leading / 2 : leading);
    return mistake == Mistake::NO_SWIZZLE ? address : address ^ (((address >> 7) & (line / 16 - 1)) << 4);
}

// A value at an address of a descriptor. It has only the lowest 18 bits (matrix-descriptor-encode): in a cluster the address
// of the shared memory of a block has more, and they come from the block that executes the product. The address of a right
// descriptor is a multiple of the size of T; the one of a Mistake may not be
template <typename T>
__device__ __forceinline__ T shared(const uint32_t address) {
    extern __shared__ char ofThisBlock[];
    const uint32_t window = static_cast<uint32_t>(__cvta_generic_to_shared(ofThisBlock)) & ~0x3ffffu;
    return *static_cast<const T*>(__cvta_shared_to_generic(window | (address & ~(static_cast<uint32_t>(sizeof(T)) - 1))));
}

// The product of a warpgroup, 16 rows by this warp
template <typename T>
__device__ __noinline__ void multiply(const WgmmaOperands& x, const Mistake mistake) {
    constexpr int DEPTH = 32 / static_cast<int>(sizeof(T)), WORD = 4 / static_cast<int>(sizeof(T));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32 % 4;
    const int t = lane % 4, g = lane / 4;
    __syncwarp();   // mma.sync needs the 32 threads together; they can come from a wait that they left one after the other
    uint32_t a[4];
    for (int r = 0; r < 4; ++r) {
        const int row = warp * 16 + g + 8 * (r % 2), k = WORD * t + DEPTH / 2 * (r / 2);
        a[r] = x.a ? x.a[r] : shared<uint32_t>(elementAddress(x.aShared, false, row, k, sizeof(T), mistake));
    }
    for (int f = 0; f < x.n / 8; ++f) {
        uint32_t b[2];
        for (int r = 0; r < 2; ++r) {
            const int column = f * 8 + g, k = WORD * t + DEPTH / 2 * r;
            if (x.transposeB) {
                b[r] = 0;
                for (int e = 0; e < WORD; ++e) {
                    const uint32_t at = elementAddress(x.b, true, column, k + e, sizeof(T), mistake);
                    b[r] |= (sizeof(T) == 2 ? static_cast<uint32_t>(shared<uint16_t>(at)) : shared<uint8_t>(at))
                            << (e * 8 * static_cast<int>(sizeof(T)));
                }
            } else {
                b[r] = shared<uint32_t>(elementAddress(x.b, false, column, k, sizeof(T), mistake));
            }
        }
        float* const d = x.d + f * 4;
        const float4 c = x.accumulate ? make_float4(d[0], d[1], d[2], d[3]) : make_float4(0.f, 0.f, 0.f, 0.f);
        const auto operands = make_tuple(make_uint4(a[0], a[1], a[2], a[3]), make_uint2(b[0], b[1]), c);
        const float4 r = std::conditional_t<sizeof(T) == 1, MmaM16N8K32E4m3, MmaM16N8K16Bf16>::exec(operands);
        d[0] = r.x;
        d[1] = r.y;
        d[2] = r.z;
        d[3] = r.w;
    }
}

constexpr uint32_t POISON = 0x7fc5a5a5;   // a NaN that no operation gives
constexpr int MOST_PRODUCTS = 24;

// The products of one thread that are not complete, in global memory. It starts as zeros
struct Pending {
    struct Matrix {
        float* d;
        int n;                  // the registers
        float before[64];
    };
    WgmmaOperands products[MOST_PRODUCTS];
    int group[MOST_PRODUCTS];
    int count;
    int groups;                 // the commits
    int fenced;
    Matrix matrices[2];
};

struct Memory {
    Pending* threads;           // nullptr: the products are complete at once
    uint32_t* mistakes;         // how many mistakes the waits have found
    Mistake mistake;

    __device__ Pending& mine() const {
        return threads[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x];
    }
    __device__ void wrong() const { atomicAdd(mistakes, 1u); }
};

template <typename T>
struct Machine {
    Memory memory;

    __device__ void fence() const {
        if (memory.threads) memory.mine().fenced = 1;
    }
    __device__ void commit() const {
        if (memory.threads) ++memory.mine().groups;
    }
    template <int N, typename R>
    __device__ void keep(R (&r)[N]) const { asm volatile("" :: "l"(&r) : "memory"); }
    template <int N>
    __device__ void registers(float (&r)[N]) const { keep(r); }
    template <int N>
    __device__ void registers(uint32_t (&r)[N][4]) const { keep(r); }

    template <int N>
    __device__ __noinline__ void wait() const {
        if (!memory.threads) return;
        Pending& mine = memory.mine();
        int left = 0;
        for (int i = 0; i < mine.count; ++i) {
            const WgmmaOperands x = mine.products[i];
            if (mine.group[i] >= mine.groups) memory.wrong();             // no commit
            if (mine.group[i] >= mine.groups - N) {
                mine.products[left] = x;
                mine.group[left++] = mine.group[i];
                continue;
            }
            for (Pending::Matrix& m : mine.matrices) {
                if (m.d != x.d) continue;
                // the first product of this D: nobody may have written it since
                for (int e = 0; e < m.n; ++e) {
                    if (__float_as_uint(x.d[e]) != POISON) memory.wrong();
                    x.d[e] = m.before[e];
                }
                m.d = nullptr;
            }
            multiply<T>(x, memory.mistake);
        }
        mine.count = left;
        mine.fenced = 0;
        __syncwarp();
        asm volatile("" ::: "memory");
    }
};

// The stand-in of Wgmma<T>. Its parameter is the memory, the same one for both products
template <typename T>
struct Product {
private:
    using SelfType = Product<T>;
public:
    FK_STATIC_STRUCT(Product, SelfType)
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Parent = BinaryOperation<WgmmaOperands, Memory, float*, Product<T>>;
    DECLARE_BINARY_PARENT
    FK_DEVICE_STATIC Machine<T> machine(const InstantiableType& iop) { return { iop.params }; }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, [[maybe_unused]] const ParamsType& memory) {
#if defined(__CUDA_ARCH__)
        if (!memory.threads) {
            multiply<T>(input, memory.mistake);
        } else {
            note(input, memory);
        }
#endif
        return input.d;
    }
private:
    static __device__ __noinline__ void note(const WgmmaOperands& x, const Memory& memory) {
        Pending& mine = memory.mine();
        if (!mine.fenced || mine.count == MOST_PRODUCTS) memory.wrong();
        if (mine.count == MOST_PRODUCTS) return;
        mine.products[mine.count] = x;
        mine.group[mine.count++] = mine.groups;
        for (const Pending::Matrix& m : mine.matrices) {
            if (m.d == x.d) return;
        }
        for (Pending::Matrix& m : mine.matrices) {
            if (m.d) continue;
            m.d = x.d;
            m.n = x.n / 2;
            for (int e = 0; e < m.n; ++e) {
                m.before[e] = x.d[e];
                x.d[e] = __uint_as_float(POISON);
            }
            return;
        }
        memory.wrong();                                                       // a third D
    }
};
}  // namespace wgmma_standin

#endif // FK_UTEST_FLASH_ATTENTION_WGMMA_COMMON_H
