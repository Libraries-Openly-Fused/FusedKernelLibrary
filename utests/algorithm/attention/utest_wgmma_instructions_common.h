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

#ifndef FK_UTEST_WGMMA_INSTRUCTIONS_COMMON_H
#define FK_UTEST_WGMMA_INSTRUCTIONS_COMMON_H

/* The machines of utest_wgmma_instructions.h: what a thread of a block can do with wgmma.mma_async, with the loads of a tile
 * (cp.async.bulk.tensor) and with the other blocks of its cluster.
 *
 *  GpuMachine  the instructions. Compiled for sm_90a the products are wgmma.mma_async. For any other GPU from sm_80 on, a
 *              loop of mma.sync over the same registers and the same descriptors stands in for them: at once, or (late) only
 *              at the wait, and until then D is NaN. The tile loads and the clusters are the real instructions from sm_90 on;
 *              an older GPU has none.
 *  CpuMachine  an emulated block, or a cluster of them, whose threads are std::threads. The asynchronous work is done at once
 *              or as late as possible, and the rules of the order of the instructions are checked.
 *
 * The section numbers are those of the PTX ISA 9.5. */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Bf16 = __nv_bfloat16;
using Fp16 = __half;
using Fp8 = __nv_fp8_e4m3;

constexpr int WARP = 32, WARPGROUP = 128;
constexpr int ROWS_OF_A = 64;   // the M of every shape

// The k of a product: 16 elements of 2 bytes, or 32 of 1 byte
template <typename T>
constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));

static __host__ __device__ float valueOf(const Fp8 x) { return static_cast<float>(x); }
static __host__ __device__ float valueOf(const Bf16 x) { return __bfloat162float(x); }
static __host__ __device__ float valueOf(const Fp16 x) { return __half2float(x); }

// ---- Which thread has which element (9.7.17.5.1.1) ----------------------------------------------------------------------

struct Position {
    int row, column;
};
// The element of D in the register r of a thread of the warpgroup (Figures 152 and 156)
static __host__ __device__ Position positionInD(const int thread, const int r) {
    const int warp = thread / WARP, lane = thread % WARP;
    return { warp * 16 + (r & 2) * 4 + lane / 4, r / 4 * 8 + lane % 4 * 2 + (r & 1) };
}
// The element number e of A, from 0 to DEPTH / 2 - 1, in the four registers of a thread (Figures 151 and 155): the first
// quarter is in a row of the first eight of the warp, the second one eight rows below, and the others follow in the columns
template <typename T>
static __host__ __device__ Position positionInA(const int thread, const int e) {
    constexpr int IN_WORD = 4 / static_cast<int>(sizeof(T));
    const int warp = thread / WARP, lane = thread % WARP, word = e / IN_WORD;
    return { warp * 16 + (word & 1) * 8 + lane / 4, word / 2 * (DEPTH<T> / 2) + lane % 4 * IN_WORD + e % IN_WORD };
}

// ---- The matrices in shared memory (9.7.17.5.1.2) -----------------------------------------------------------------------

// How a product reads a matrix in shared memory: as the PTX ISA says, or with one of the mistakes that the tests look for
struct Reading {
    bool swizzle = true;   // false: the pieces of 16 bytes where they would be without swizzle
    bool strides = true;   // false: the leading stride and the stride exchanged
    bool order = true;     // false: MN-major read as K-major, and the other way round
};

/* The address of an element of a matrix in shared memory, from its descriptor: the element k of the row i of A, or of the
 * column i of B. K-major: the elements k of a row are side by side; the stride (bits 32 to 45) is the distance of 8 rows, and
 * the leading stride is not used. MN-major (imm-trans = 1): the elements i are side by side; the leading stride (bits 16 to
 * 29) is the distance of two parts of a line of 64 or 128 bytes, and the stride the one of 8 values of k. The swizzle
 * exchanges the 16-byte pieces of a line; its pattern starts at a multiple of 8 lines, or as the base offset says. */
static __host__ __device__ uint32_t elementAddress(const uint64_t descriptor, const bool mnMajor, const int i, const int k,
                                                   const int bytes, const Reading reading = Reading{}) {
    const uint32_t start = static_cast<uint32_t>(descriptor & 0x3fff) << 4;
    const uint32_t bits16 = static_cast<uint32_t>((descriptor >> 16) & 0x3fff) << 4;
    const uint32_t bits32 = static_cast<uint32_t>((descriptor >> 32) & 0x3fff) << 4;
    const uint32_t base = static_cast<uint32_t>((descriptor >> 49) & 7);
    const uint32_t leading = reading.strides ? bits16 : bits32, stride = reading.strides ? bits32 : bits16;
    const uint32_t line = (descriptor >> 62) == 1 ? 128 : 64;
    const bool byK = mnMajor == reading.order;   // the lines are the values of k
    const uint32_t row = static_cast<uint32_t>(byK ? k : i), byte = static_cast<uint32_t>((byK ? i : k) * bytes);
    const uint32_t address = start + row / 8 * stride + row % 8 * line + byte / line * leading + byte % line;
    return reading.swizzle ? address ^ ((((address >> 7) - base) & (line / 16 - 1)) << 4) : address;
}

/* A tile in shared memory: ROWS rows of ROW_BYTES bytes, as they are in global memory, in slabs of LINE bytes (the swizzle
 * mode, 64 or 128). It is aligned to 1024 bytes, so every descriptor has the base offset 0. */
template <int LINE_BYTES, int BYTES_OF_ROW, int ROWS_OF_TILE>
struct SharedTile {
    static constexpr int LINE = LINE_BYTES, ROW_BYTES = BYTES_OF_ROW, ROWS = ROWS_OF_TILE;
    static constexpr int SLABS = ROW_BYTES / LINE, SLAB_BYTES = ROWS * LINE, BYTES = ROWS * ROW_BYTES;
    static_assert((LINE == 64 || LINE == 128) && ROW_BYTES % LINE == 0 && SLAB_BYTES % 1024 == 0,
                  "A tile has lines of 64 or 128 bytes, and its slabs are multiples of 1024 bytes");

    // The place of 16 bytes: the byte (a multiple of 16) of a row
    static __host__ __device__ uint32_t place(const int row, const int byte) {
        const uint32_t line = static_cast<uint32_t>(byte / LINE * SLAB_BYTES + row * LINE);
        return line + (static_cast<uint32_t>(byte % LINE) ^ (((line >> 7) & (LINE / 16 - 1)) << 4));
    }
    // The rows of the tile are the rows of A or the columns of B: the 32 bytes of a product from byte on
    static __host__ __device__ uint64_t kMajor(const uint32_t tile, const int byte) {
        return descriptor(tile + byte / LINE * SLAB_BYTES + byte % LINE, 16);   // 16: the unused leading stride is "assumed 1"
    }
    // The rows of the tile are the rows of B: the ones of a product from row on, a multiple of 16
    static __host__ __device__ uint64_t mnMajor(const uint32_t tile, const int row) {
        return descriptor(tile + row * LINE, SLAB_BYTES);
    }
private:
    static __host__ __device__ uint64_t descriptor(const uint32_t start, const uint32_t leading) {
        return static_cast<uint64_t>((start & 0x3ffff) >> 4) | static_cast<uint64_t>(leading >> 4) << 16 |
               static_cast<uint64_t>(8 * LINE >> 4) << 32 | static_cast<uint64_t>(LINE == 128 ? 1 : 2) << 62;
    }
};

// ---- The tensor map -----------------------------------------------------------------------------------------------------

// What the host makes for the tile loads: a CUtensorMap of the driver, or the description of it for the CPU
struct alignas(128) TileMap {
    char bytes[128];
};

// ---- The threads of a GPU -----------------------------------------------------------------------------------------------

// What the GPU of a build has. A kernel writes it, because the host code can not know it
struct Features {
    int arch;        // __CUDA_ARCH__
    int wgmma;       // the products are wgmma.mma_async
    int fp8;         // there are products of e4m3
    int tileLoads;   // cp.async.bulk.tensor, and clusters
    int multicast;
};

extern __shared__ __align__(1024) char sharedMemoryOfBlock[];

// "%0, %1, ..." and "+f"(d[0]), ... for the 32 or 64 registers of D of a thread
#define FKL_TEXT_32 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
                    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define FKL_TEXT_64 FKL_TEXT_32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, " \
                    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define FKL_D8(n) "+f"(d[n]), "+f"(d[n + 1]), "+f"(d[n + 2]), "+f"(d[n + 3]), "+f"(d[n + 4]), "+f"(d[n + 5]), "+f"(d[n + 6]), "+f"(d[n + 7])
#define FKL_D32 FKL_D8(0), FKL_D8(8), FKL_D8(16), FKL_D8(24)
#define FKL_D64 FKL_D32, FKL_D8(32), FKL_D8(40), FKL_D8(48), FKL_D8(56)
// One product: SHAPE is for example "m64n64k16.f32.bf16.bf16", TRANS the arguments imm-trans (none for e4m3)
#define FKL_WGMMA_REGISTERS(SHAPE, TEXT, D, A0, A1, A2, A3, B, P, TRANS)                                                       \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" P ", 0;\nwgmma.mma_async.sync.aligned." SHAPE " {" TEXT "}, "            \
                 "{%" A0 ", %" A1 ", %" A2 ", %" A3 "}, %" B ", p, 1, 1" TRANS ";\n}\n"                                        \
                 : D : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(accumulate ? 1 : 0))
#define FKL_WGMMA_SHARED(SHAPE, TEXT, D, A, B, P, TRANS)                                                                      \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" P ", 0;\nwgmma.mma_async.sync.aligned." SHAPE " {" TEXT "}, "            \
                 "%" A ", %" B ", p, 1, 1" TRANS ";\n}\n"                                                                      \
                 : D : "l"(a), "l"(b), "r"(accumulate ? 1 : 0))
// The same for the 64 or 128 columns of D, and for the two orders of B
#define FKL_WGMMA_COLUMNS(TYPE, REGISTERS_TRANS, SHARED_TRANS)                                                                 \
    if constexpr (A_IN_REGISTERS) {                                                                                            \
        if constexpr (N == 64) FKL_WGMMA_REGISTERS("m64n64" TYPE, FKL_TEXT_32, FKL_D32, "32", "33", "34", "35", "36", "37", REGISTERS_TRANS);   \
        else FKL_WGMMA_REGISTERS("m64n128" TYPE, FKL_TEXT_64, FKL_D64, "64", "65", "66", "67", "68", "69", REGISTERS_TRANS);    \
    } else {                                                                                                                   \
        if constexpr (N == 64) FKL_WGMMA_SHARED("m64n64" TYPE, FKL_TEXT_32, FKL_D32, "32", "33", "34", SHARED_TRANS);           \
        else FKL_WGMMA_SHARED("m64n128" TYPE, FKL_TEXT_64, FKL_D64, "64", "65", "66", SHARED_TRANS);                            \
    }

class GpuMachine {
    static __device__ char* pointer(const uint32_t address) { return static_cast<char*>(__cvta_shared_to_generic(address)); }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    template <typename T, bool B_MN_MAJOR, int N, bool A_IN_REGISTERS, typename A>
    static __device__ void multiply(float (&d)[N / 2], const A& a, const uint64_t b, const bool accumulate) {
        static_assert(N == 64 || N == 128, "D has 64 or 128 columns");
        static_assert(!(sizeof(T) == 1 && B_MN_MAJOR), "The PTX ISA has no transposed matrix of e4m3");
        if constexpr (std::is_same_v<T, Bf16>) {
            if constexpr (B_MN_MAJOR) { FKL_WGMMA_COLUMNS("k16.f32.bf16.bf16", ", 1", ", 0, 1") }
            else { FKL_WGMMA_COLUMNS("k16.f32.bf16.bf16", ", 0", ", 0, 0") }
        } else if constexpr (std::is_same_v<T, Fp16>) {
            if constexpr (B_MN_MAJOR) { FKL_WGMMA_COLUMNS("k16.f32.f16.f16", ", 1", ", 0, 1") }
            else { FKL_WGMMA_COLUMNS("k16.f32.f16.f16", ", 0", ", 0, 0") }
        } else {
            FKL_WGMMA_COLUMNS("k32.f32.e4m3.e4m3", "", "")
        }
    }
#else
    // An element of a matrix of a product, as bits
    template <typename T>
    static __device__ uint32_t element(const uint64_t descriptor, const bool mnMajor, const int i, const int k) {
        const char* const at = pointer(elementAddress(descriptor, mnMajor, i, k, sizeof(T)));
        if constexpr (sizeof(T) == 1) return *reinterpret_cast<const uint8_t*>(at);
        else return *reinterpret_cast<const uint16_t*>(at);
    }
    template <typename T>
    static __device__ void multiplyWarp(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 890
        if constexpr (std::is_same_v<T, Fp8>) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
#endif
        if constexpr (std::is_same_v<T, Bf16>) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (std::is_same_v<T, Fp16>) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    // One product, with everything that the thread gave to it. The registers of A and D of mma.sync are those of
    // wgmma.mma_async (9.7.16.5, and positionInD and positionInA)
    struct Work {
        float* d;
        const uint32_t* registersOfA;   // nullptr: A is in shared memory
        uint64_t a, b;
        int columns, bytes;
        bool isFp16, mnMajor, accumulate, commit;
    };
    template <typename T>
    __device__ void execute(const Work& w) const {
        constexpr int IN_WORD = 4 / static_cast<int>(sizeof(T)), BITS = 8 * static_cast<int>(sizeof(T));
        const int threadOfGroup = thread() % WARPGROUP, lane = thread() % WARP;
        uint32_t ofA[4] = { 0, 0, 0, 0 };
        for (int e = 0; e < 4 * IN_WORD; ++e) {
            const Position p = positionInA<T>(threadOfGroup, e);
            if (!w.registersOfA) ofA[e / IN_WORD] |= element<T>(w.a, false, p.row, p.column) << (e % IN_WORD * BITS);
            else ofA[e / IN_WORD] = w.registersOfA[e / IN_WORD];
        }
        for (int c8 = 0; c8 < w.columns / 8; ++c8) {
            uint32_t ofB[2] = { 0, 0 };
            for (int e = 0; e < 2 * IN_WORD; ++e) {
                const int k = e / IN_WORD * (DEPTH<T> / 2) + lane % 4 * IN_WORD + e % IN_WORD;
                ofB[e / IN_WORD] |= element<T>(w.b, w.mnMajor, c8 * 8 + lane / 4, k) << (e % IN_WORD * BITS);
            }
            float c[4];
            for (int r = 0; r < 4; ++r) c[r] = w.accumulate ? w.d[c8 * 4 + r] : 0.f;
            multiplyWarp<T>(c, ofA, ofB);
            for (int r = 0; r < 4; ++r) w.d[c8 * 4 + r] = c[r];
        }
    }
    __device__ void execute(const Work& w) const {
        if (w.bytes == 1) execute<Fp8>(w);
        else if (w.isFp16) execute<Fp16>(w);
        else execute<Bf16>(w);
    }
    // Late: the products wait here, and the value of every D that they add to
    static constexpr int MOST_WORK = 40, MOST_RESULTS = 3;
    Work work[MOST_WORK];
    float* results[MOST_RESULTS];
    float before[MOST_RESULTS][64];
    int first = 0, last = 0, groups = 0;

    __device__ void start(const Work& w) {
        if (!late) return execute(w);
        int slot = -1, empty = -1;
        for (int n = 0; n < MOST_RESULTS; ++n) {
            if (results[n] == w.d) slot = n;
            else if (!results[n]) empty = n;
        }
        if (slot < 0) {
            results[empty] = w.d;
            for (int r = 0; r < w.columns / 2; ++r) {
                before[empty][r] = w.d[r];
                w.d[r] = NAN;
            }
        }
        work[last++ % MOST_WORK] = w;
    }
    __device__ void finish(const Work& w) {
        for (int n = 0; n < MOST_RESULTS; ++n) {
            if (results[n] != w.d) continue;
            for (int r = 0; r < w.columns / 2; ++r) w.d[r] = before[n][r];
            execute(w);
            bool more = false;
            for (int i = first; i < last; ++i) more = more || (!work[i % MOST_WORK].commit && work[i % MOST_WORK].d == w.d);
            for (int r = 0; r < w.columns / 2 && more; ++r) {
                before[n][r] = w.d[r];
                w.d[r] = NAN;
            }
            if (!more) results[n] = nullptr;
            return;
        }
    }
#endif

    bool late = false;
public:
    __device__ explicit GpuMachine(const bool lateProducts) : late(lateProducts) {
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        for (int n = 0; n < MOST_RESULTS; ++n) results[n] = nullptr;
#endif
    }
    static __device__ Features features() {
        Features x{};
#if defined(__CUDA_ARCH__)
        x.arch = __CUDA_ARCH__;
        x.fp8 = __CUDA_ARCH__ >= 890;
        x.tileLoads = __CUDA_ARCH__ >= 900;
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        x.wgmma = x.multicast = 1;
#endif
        return x;
    }

    __device__ int thread() const { return threadIdx.x; }
    __device__ int block() const { return blockIdx.x; }
    __device__ uint32_t sharedMemory() const { return static_cast<uint32_t>(__cvta_generic_to_shared(sharedMemoryOfBlock)); }
    __device__ void barrier() { __syncthreads(); }

    // ---- 16 bytes of shared memory, through the generic proxy
    __device__ void store(const uint32_t to, const uint4 x) { *reinterpret_cast<uint4*>(pointer(to)) = x; }
    __device__ uint4 load(const uint32_t from) const { return *reinterpret_cast<const uint4*>(pointer(from)); }
    __device__ void copy(const uint32_t to, const void* from) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from) : "memory");
    }
    __device__ void waitCopies() { asm volatile("cp.async.wait_all;" ::: "memory"); }
    // One thread of every warp says that its warp has finished; true for the last one of them
    __device__ void startCount(const uint32_t at) { *reinterpret_cast<unsigned int*>(pointer(at)) = 0; }
    __device__ bool isLast(const uint32_t at, const int warps) {
        __threadfence_block();
        const unsigned int old = atomicInc(reinterpret_cast<unsigned int*>(pointer(at)), warps - 1);
        __threadfence_block();
        return old == static_cast<unsigned int>(warps - 1);
    }
    // What this thread wrote becomes visible to the async proxy, that is to the products (9.7.17.4)
    __device__ void fenceProxies() {
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
    }

    // ---- The products (9.7.17.5.2) and their order (9.7.17.7)
    template <typename T, bool B_MN_MAJOR, int HALF_N>
    __device__ void product(float (&d)[HALF_N], const uint32_t (&a)[4], const uint64_t b, const bool accumulate) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        multiply<T, B_MN_MAJOR, 2 * HALF_N, true>(d, a, b, accumulate);
#else
        start({ d, a, 0, b, 2 * HALF_N, static_cast<int>(sizeof(T)), std::is_same_v<T, Fp16>, B_MN_MAJOR, accumulate, false });
#endif
    }
    template <typename T, bool B_MN_MAJOR, int HALF_N>
    __device__ void product(float (&d)[HALF_N], const uint64_t a, const uint64_t b, const bool accumulate) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        multiply<T, B_MN_MAJOR, 2 * HALF_N, false>(d, a, b, accumulate);
#else
        start({ d, nullptr, a, b, 2 * HALF_N, static_cast<int>(sizeof(T)), std::is_same_v<T, Fp16>, B_MN_MAJOR, accumulate, false });
#endif
    }
    __device__ void fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
    }
    __device__ void commit() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#else
        if (!late) return;
        work[last++ % MOST_WORK].commit = true;
        ++groups;
#endif
    }
    template <int PENDING>
    __device__ void wait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(PENDING) : "memory");
#else
        while (groups > PENDING) {
            const Work next = work[first++ % MOST_WORK];
            if (next.commit) --groups;
            else finish(next);
        }
#endif
    }

    // ---- The tile loads (9.7.10.28.5.3), whose end is a phase of an mbarrier, and the cluster
#if __CUDA_ARCH__ >= 900
    __device__ int rank() const {
        uint32_t x;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(x));
        return static_cast<int>(x);
    }
    __device__ int clusterSize() const {
        uint32_t x;
        asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(x));
        return static_cast<int>(x);
    }
    __device__ void startPhases(const uint32_t at, const int arrivals) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\nfence.mbarrier_init.release.cluster;" :: "r"(at), "r"(arrivals) : "memory");
    }
    // An arrival with a count at an mbarrier of a block of the cluster, the own one or another one
    __device__ void arrive(const int ofRank, const uint32_t at, const int count) {
        uint32_t there;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(there) : "r"(at), "r"(ofRank));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0], %1;" :: "r"(there), "r"(count) : "memory");
    }
    __device__ void expect(const uint32_t at, const int bytes) {
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(at), "r"(bytes) : "memory");
    }
    __device__ void waitPhase(const uint32_t at, const int phase) {
        uint32_t complete = 0;
        while (!complete) {
            asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                         : "=r"(complete) : "r"(at), "r"(phase & 1) : "memory");
        }
    }
    __device__ void loadTile(const uint32_t to, const TileMap& map, const int element, const int row, const uint32_t phases) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(to), "l"(&map), "r"(element), "r"(row), "r"(phases) : "memory");
    }
    __device__ void loadTileOfAll(const uint32_t to, const TileMap& map, const int element, const int row,
                                  const uint32_t phases, const uint32_t blocks) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
                     "[%0], [%1, {%2, %3}], [%4], %5;"
                     :: "r"(to), "l"(&map), "r"(element), "r"(row), "r"(phases), "h"(static_cast<uint16_t>(blocks)) : "memory");
#endif
    }
    __device__ uint4 loadOf(const int ofRank, const uint32_t from) const {
        uint32_t at;
        uint4 x;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(at) : "r"(from), "r"(ofRank));
        asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(at) : "memory");
        return x;
    }
    __device__ void clusterBarrier() {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        // for the loads after it that arrive at an mbarrier of another block: the example of 9.7.15.4 in the PTX ISA
        asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
    }
#else   // never executed: the checks that need them are left out
    __device__ int rank() const { return 0; }
    __device__ int clusterSize() const { return 1; }
    __device__ void startPhases(uint32_t, int) {}
    __device__ void arrive(int, uint32_t, int) {}
    __device__ void expect(uint32_t, int) {}
    __device__ void waitPhase(uint32_t, int) {}
    __device__ void loadTile(uint32_t, const TileMap&, int, int, uint32_t) {}
    __device__ void loadTileOfAll(uint32_t, const TileMap&, int, int, uint32_t, uint32_t) {}
    __device__ uint4 loadOf(int, const uint32_t from) const { return load(from); }
    __device__ void clusterBarrier() {}
#endif
};

// ---- The emulated cluster ------------------------------------------------------------------------------------------------

constexpr uint32_t SHARED_BASE = 3072;   // not 0: an offset that is used as an address is found

// A function of the machine that does nothing, to see that the rules find it
enum class LeftOut { NOTHING, FENCE, FENCE_PROXIES, WAIT_COPIES, WAIT, BARRIER, WAIT_PHASE, IS_LAST, ARRIVE, CLUSTER_BARRIER };

// What a machine does and the PTX ISA does not say, to see that the checks find it. How the products read their matrices
// (Reading) and the bits of D are other things that can be wrong
enum class Deviation {
    NONE, D_ROWS, A_ROWS, NEVER_ACCUMULATES, ALWAYS_ACCUMULATES, OLD_TILES, WAIT_ONE_IS_EARLY, NO_ZEROS, LOAD_WITHOUT_SWIZZLE,
    MULTICAST_TO_ONE, NEIGHBOUR_IS_SELF, CLUSTER_OF_ONE
};

// Threads that wait for each other
class Meeting {
    std::mutex mutex;
    std::condition_variable changed;
    int arrived = 0, meetings = 0;
public:
    void meet(const int threads) {
        std::unique_lock<std::mutex> lock(mutex);
        if (++arrived == threads) {
            arrived = 0;
            ++meetings;
            changed.notify_all();
            return;
        }
        const int mine = meetings;
        changed.wait(lock, [&] { return meetings != mine; });
    }
};

// What the CPU has in a TileMap: the plane, the box of a load, and its lines in shared memory
struct CpuTileMap {
    const char* plane;
    int rowBytes, rows, elementBytes, boxRows, line;
};

struct CpuBlock {
    enum class State { EMPTY, COPYING, WRITTEN, FENCED, READY };
    struct Piece {                      // 16 bytes of shared memory
        State state = State::EMPTY;
        int readers = 0;                // the warps whose products read them and are not complete
        bool phases = false;            // an mbarrier or a counter
    };
    struct Phases {
        int expected = 1, arrivals = 0, bytes = 0, complete = 0;
    };
    std::vector<char> shared, firstTiles;
    std::vector<Piece> pieces;
    std::map<uint32_t, Phases> phases;
    std::map<uint32_t, int> counts;
    int inside = 0;                              // the threads that have not left the block
    std::vector<const uint32_t*> registersOfA;   // of every thread, while a product is executed
    std::vector<int> products;                   // of every warp
    Meeting all;
    std::vector<std::unique_ptr<Meeting>> warps;

    CpuBlock(const int sharedBytes, const int threads)
        : shared(sharedBytes, static_cast<char>(0xff)), pieces((sharedBytes + 15) / 16), inside(threads), registersOfA(threads),
          products(threads / WARP) {
        for (int w = 0; w < threads / WARP; ++w) warps.push_back(std::make_unique<Meeting>());
    }
};

// The blocks of a cluster, and what can be wrong with the machine. A thread that uses the memories holds the mutex
struct CpuCluster {
    bool late = false;         // the asynchronous work is done when a thread waits for it, not at once
    LeftOut leftOut = LeftOut::NOTHING;
    Deviation deviation = Deviation::NONE;
    int sumBits = 24;          // the bits that the tensor cores keep of D
    Reading readingA, readingB, readingOfMnMajorB;
    std::set<std::string> broken;

    std::mutex mutex;
    std::condition_variable loaded;
    std::vector<std::unique_ptr<CpuBlock>> blocks;
    std::vector<std::function<void()>> loads;    // the tile loads that are not executed yet
    Meeting all;
    int threads = 0;

    void wrong(const std::string& rule) { broken.insert(rule); }
    void executeLoads() {
        for (const std::function<void()>& load : loads) load();
        loads.clear();
        loaded.notify_all();
    }
};

// One thread of a block
class CpuMachine {
    struct Work {
        std::function<void()> execute;       // empty: it is done, or it is a commit
        std::vector<CpuBlock::Piece*> reads;
        const uint32_t* a = nullptr;
        bool commit = false;
    };
    CpuCluster& cluster;
    CpuBlock& own;
    const int blockNumber, rankOfBlock, id;
    std::vector<std::pair<uint32_t, const void*>> copies;
    std::vector<CpuBlock::Piece*> written, fenced;
    std::deque<Work> work;
    int groups = 0;                      // the commits whose products are not complete
    bool registersFenced = false;

    using Lock = std::lock_guard<std::mutex>;
    using State = CpuBlock::State;
    bool leftOut(const LeftOut function) const { return cluster.leftOut == function; }

    static CpuBlock::Piece* pieceOf(CpuCluster& cluster, CpuBlock& block, const uint32_t address) {
        const bool inside = address >= SHARED_BASE && address + 16 <= SHARED_BASE + block.shared.size();
        if (!inside) cluster.wrong("an address outside the shared memory of the block");
        else if (block.pieces[(address - SHARED_BASE) / 16].phases) cluster.wrong("a tile over an mbarrier");
        return inside ? &block.pieces[(address - SHARED_BASE) / 16] : nullptr;
    }
    CpuBlock::Piece* pieceToWrite(const uint32_t address) {
        CpuBlock::Piece* const piece = pieceOf(cluster, own, address);
        if (piece && address % 16 != 0) cluster.wrong("a store or a copy that is not aligned to 16 bytes");
        if (piece && piece->readers > 0) cluster.wrong("a write over a tile that a product still reads");
        return piece;
    }
    void meetWarp() { own.warps[id / WARP]->meet(WARP); }
    // Bytes that are not for tiles
    void reserve(const uint32_t at, const uint32_t bytes) {
        const bool inside = at % bytes == 0 && at >= SHARED_BASE && at + bytes <= SHARED_BASE + own.shared.size();
        if (inside && own.pieces[(at - SHARED_BASE) / 16].state == State::EMPTY) own.pieces[(at - SHARED_BASE) / 16].phases = true;
        else cluster.wrong("an mbarrier or a counter that is not aligned, outside the shared memory or over a tile");
    }

    template <typename T>
    T element(const uint64_t descriptor, const bool mnMajor, const int i, const int k, const Reading reading) const {
        const std::vector<char>& tiles = cluster.deviation == Deviation::OLD_TILES ? own.firstTiles : own.shared;
        const size_t at = elementAddress(descriptor, mnMajor, i, k, sizeof(T), reading) - SHARED_BASE;
        T value;
        std::memset(static_cast<void*>(&value), 0xff, sizeof(T));   // NaN, for a wrong reading that ends outside
        if (at + sizeof(T) <= tiles.size()) std::memcpy(static_cast<void*>(&value), &tiles[at], sizeof(T));
        return value;
    }
    // One of the products added to D = sum. Tensor cores that keep fewer bits than fp32 lose the bits of the product that
    // are below the last one of the sum
    float added(const float sum, const float product) const {
        if (cluster.sumBits >= 24 || sum == 0.f) return sum + product;
        const float last = std::ldexp(1.f, std::ilogb(sum) - cluster.sumBits + 1);
        return sum + std::trunc(product / last) * last;
    }
    // The elements of D of this thread. A comes from the registers of the threads of its warp, or from shared memory
    template <typename T, bool B_MN_MAJOR, int HALF_N>
    void multiply(float* d, const bool inRegisters, const uint64_t a, const uint64_t b, const bool accumulate) const {
        const int lane = id % WARP, firstOfWarp = id - lane, warpOfGroup = id % WARPGROUP / WARP;
        const Reading ofB = B_MN_MAJOR ? cluster.readingOfMnMajorB : cluster.readingB;
        const bool adds = (accumulate && cluster.deviation != Deviation::NEVER_ACCUMULATES) ||
                          cluster.deviation == Deviation::ALWAYS_ACCUMULATES;
        for (int half = 0; half < 2; ++half) {
            float row[DEPTH<T>];
            const int rowOfWarp = positionInD(lane, 2 * half).row;
            if (inRegisters) {
                for (int from = 0; from < WARP; ++from) {
                    for (int e = 0; e < DEPTH<T> / 2; ++e) {
                        const Position p = positionInA<T>(from, e);
                        T value;
                        std::memcpy(static_cast<void*>(&value), reinterpret_cast<const char*>(own.registersOfA[firstOfWarp + from]) + e * sizeof(T), sizeof(T));
                        const int ofRow = cluster.deviation == Deviation::A_ROWS ? p.row ^ 8 : p.row;
                        if (ofRow == rowOfWarp) row[p.column] = valueOf(value);
                    }
                }
            } else {
                for (int k = 0; k < DEPTH<T>; ++k) row[k] = valueOf(element<T>(a, false, warpOfGroup * 16 + rowOfWarp, k, cluster.readingA));
            }
            for (int r = 0; r < HALF_N; ++r) {
                if (((r >> 1) & 1) != half) continue;
                const int column = positionInD(lane, r).column;
                float& to = d[cluster.deviation == Deviation::D_ROWS ? r ^ 2 : r];
                float sum = adds ? to : 0.f;
                for (int k = 0; k < DEPTH<T>; ++k) sum = added(sum, row[k] * valueOf(element<T>(b, B_MN_MAJOR, column, k, ofB)));
                to = sum;
            }
        }
    }
    // The pieces of a matrix in shared memory: what the threads wrote needs a proxy fence and a barrier
    template <typename T>
    void reads(Work& mine, const uint64_t descriptor, const bool mnMajor, const int count) {
        const uint64_t mode = descriptor >> 62;
        if ((mode != 1 && mode != 2) || (descriptor & 0x3ff1c000c000c000ull) != 0) cluster.wrong("a descriptor with wrong constant bits");
        if (id % WARP != 0) return;   // one thread does it for its warp
        std::set<CpuBlock::Piece*> pieces;
        constexpr int IN_PIECE = 16 / static_cast<int>(sizeof(T));
        for (int i = 0; i < count; i += mnMajor ? IN_PIECE : 1) {
            for (int k = 0; k < DEPTH<T>; k += mnMajor ? 1 : IN_PIECE) {
                CpuBlock::Piece* const piece = pieceOf(cluster, own, elementAddress(descriptor, mnMajor, i, k, sizeof(T)) / 16 * 16);
                if (!piece) return;
                pieces.insert(piece);
            }
        }
        for (CpuBlock::Piece* const piece : pieces) {
            if (piece->state != State::READY) {
                cluster.wrong("a product that reads a tile before waitCopies, fenceProxies and a barrier, or before the end of its load");
            }
            ++piece->readers;
            mine.reads.push_back(piece);
        }
    }
    template <typename T, bool B_MN_MAJOR, int HALF_N>
    void start(float* d, const uint32_t* a, const uint64_t descriptorOfA, const uint64_t b, const bool accumulate) {
        Work mine;
        mine.a = a;
        {
            const Lock lock(cluster.mutex);
            if (!registersFenced) cluster.wrong("a product after a use of its registers without fence");
            reads<T>(mine, b, B_MN_MAJOR, 2 * HALF_N);
            if (!a) reads<T>(mine, descriptorOfA, false, ROWS_OF_A);
            if (id % WARP == 0) ++own.products[id / WARP];
            if (own.firstTiles.empty()) own.firstTiles = own.shared;
        }
        mine.execute = [=] { multiply<T, B_MN_MAJOR, HALF_N>(d, a != nullptr, descriptorOfA, b, accumulate); };
        work.push_back(std::move(mine));
        meetWarp();
        if (!cluster.late) execute(work.back());
    }
    void execute(Work& w) {
        if (!w.execute) return;
        own.registersOfA[id] = w.a;
        meetWarp();
        w.execute();
        w.execute = nullptr;
        meetWarp();
        const Lock lock(cluster.mutex);
        for (CpuBlock::Piece* const piece : w.reads) --piece->readers;
    }
    void checkPhase(CpuBlock& block, const uint32_t at) {
        CpuBlock::Phases& x = block.phases.at(at);
        if (x.arrivals != x.expected || x.bytes != 0) return;
        x.arrivals = 0;
        ++x.complete;
    }
    // A tile load into some blocks of the cluster, with the end of it in the mbarrier of each one
    void startLoad(const uint32_t to, const TileMap& map, const int element, const int row, const uint32_t at, const uint32_t blocks) {
        const Lock lock(cluster.mutex);
        CpuTileMap x;
        std::memcpy(&x, map.bytes, sizeof(x));
        const int sender = rankOfBlock;
        for (int r = 0; r < static_cast<int>(cluster.blocks.size()); ++r) {
            if (!((blocks >> r) & 1)) continue;
            CpuBlock& block = *cluster.blocks[r];
            if (block.inside == 0) return cluster.wrong("a tile load into a block that has ended");
            if (block.phases.count(at) == 0) cluster.wrong("a tile load with an mbarrier that does not exist yet");
            for (int n = 0; n < x.boxRows * x.line; n += 16) {
                CpuBlock::Piece* const piece = pieceOf(cluster, block, to + n);
                if (!piece) return;
                if (piece->readers > 0) cluster.wrong("a write over a tile that a product still reads");
                piece->state = State::COPYING;
            }
        }
        cluster.loads.push_back([=, this_ = this, &machine = cluster] {
            const Deviation deviation = machine.deviation;
            for (int r = 0; r < static_cast<int>(machine.blocks.size()); ++r) {
                if (!((blocks >> r) & 1)) continue;
                CpuBlock& block = *machine.blocks[r];
                for (int n = 0; n < x.boxRows * x.line; n += 16) {
                    const int fromRow = row + n / x.line, fromByte = element * x.elementBytes + n % x.line;
                    const uint32_t place = deviation == Deviation::LOAD_WITHOUT_SWIZZLE ? n : n ^ (((n >> 7) & (x.line / 16 - 1)) << 4);
                    char* const target = &block.shared[to - SHARED_BASE + place];
                    const bool inside = fromRow >= 0 && fromRow < x.rows && fromByte < x.rowBytes;
                    if (deviation == Deviation::MULTICAST_TO_ONE && r != sender) {}
                    else if (inside) std::memcpy(target, x.plane + static_cast<size_t>(fromRow) * x.rowBytes + fromByte, 16);
                    else if (deviation != Deviation::NO_ZEROS) std::memset(target, 0, 16);
                    block.pieces[(to - SHARED_BASE + n) / 16].state = State::READY;
                }
                if (block.phases.count(at) == 0) continue;
                block.phases[at].bytes -= x.boxRows * x.line;
                this_->checkPhase(block, at);
            }
        });
        if (!cluster.late) cluster.executeLoads();
    }

public:
    CpuMachine(CpuCluster& machine, const int block, const int rank, const int thread)
        : cluster(machine), own(*machine.blocks[rank]), blockNumber(block), rankOfBlock(rank), id(thread) {}
    CpuMachine(const CpuMachine&) = delete;
    CpuMachine& operator=(const CpuMachine&) = delete;
    ~CpuMachine() {
        const Lock lock(cluster.mutex);
        for (const Work& w : work) if (w.execute) cluster.wrong("the end of the block before its products are complete");
        if (!copies.empty()) cluster.wrong("the end of the block before its copies are complete");
        if (--own.inside > 0) return;
        for (size_t w = 0; w < own.products.size(); ++w) {
            if (own.products[w] != own.products[w / 4 * 4]) cluster.wrong("warps of a warpgroup that execute another number of products");
        }
    }

    int thread() const { return id; }
    int block() const { return blockNumber; }
    int rank() const { return cluster.deviation == Deviation::CLUSTER_OF_ONE ? 0 : rankOfBlock; }
    int clusterSize() const { return cluster.deviation == Deviation::CLUSTER_OF_ONE ? 1 : static_cast<int>(cluster.blocks.size()); }
    uint32_t sharedMemory() const { return SHARED_BASE; }
    void barrier() {
        if (leftOut(LeftOut::BARRIER)) return;
        {
            const Lock lock(cluster.mutex);
            for (CpuBlock::Piece* const piece : fenced) if (piece->state == State::FENCED) piece->state = State::READY;
            fenced.clear();
        }
        own.all.meet(cluster.threads);
    }

    void store(const uint32_t to, const uint4 x) {
        const Lock lock(cluster.mutex);
        CpuBlock::Piece* const piece = pieceToWrite(to);
        if (!piece) return;
        std::memcpy(&own.shared[to - SHARED_BASE], &x, 16);
        piece->state = State::WRITTEN;
        written.push_back(piece);
    }
    uint4 load(const uint32_t from) const {
        const Lock lock(cluster.mutex);
        uint4 x{};
        const CpuBlock::Piece* const piece = pieceOf(cluster, own, from);
        if (piece && piece->state == State::COPYING) cluster.wrong("a load from a tile before the end of its copy or load");
        if (piece) std::memcpy(&x, &own.shared[from - SHARED_BASE], 16);
        return x;
    }
    void copy(const uint32_t to, const void* from) {
        const Lock lock(cluster.mutex);
        CpuBlock::Piece* const piece = pieceToWrite(to);
        if (!piece) return;
        piece->state = State::COPYING;
        copies.push_back({ to, from });
        if (!cluster.late) std::memcpy(&own.shared[to - SHARED_BASE], from, 16);
    }
    void waitCopies() {
        const Lock lock(cluster.mutex);
        if (leftOut(LeftOut::WAIT_COPIES)) return copies.clear();
        for (const auto& copy : copies) {
            if (cluster.late) std::memcpy(&own.shared[copy.first - SHARED_BASE], copy.second, 16);
            written.push_back(&own.pieces[(copy.first - SHARED_BASE) / 16]);
            written.back()->state = State::WRITTEN;
        }
        copies.clear();
    }
    void fenceProxies() {
        const Lock lock(cluster.mutex);
        if (leftOut(LeftOut::FENCE_PROXIES)) return written.clear();
        for (CpuBlock::Piece* const piece : written) piece->state = State::FENCED;
        fenced.insert(fenced.end(), written.begin(), written.end());
        written.clear();
    }

    template <typename T, bool B_MN_MAJOR, int HALF_N>
    void product(float (&d)[HALF_N], const uint32_t (&a)[4], const uint64_t b, const bool accumulate) {
        start<T, B_MN_MAJOR, HALF_N>(d, a, 0, b, accumulate);
    }
    template <typename T, bool B_MN_MAJOR, int HALF_N>
    void product(float (&d)[HALF_N], const uint64_t a, const uint64_t b, const bool accumulate) {
        start<T, B_MN_MAJOR, HALF_N>(d, nullptr, a, b, accumulate);
    }
    void fence() { registersFenced = !leftOut(LeftOut::FENCE); }
    void commit() {
        Work mine;
        mine.commit = true;
        work.push_back(std::move(mine));
        ++groups;
    }
    template <int PENDING>
    void wait() {
        registersFenced = false;
        if (leftOut(LeftOut::WAIT)) return;
        if (PENDING == 1 && cluster.deviation == Deviation::WAIT_ONE_IS_EARLY) return;
        while (groups > PENDING) {
            Work next = std::move(work.front());
            work.pop_front();
            if (next.commit) --groups;
            else execute(next);
        }
    }

    void startCount(const uint32_t at) {
        const Lock lock(cluster.mutex);
        reserve(at, 4);
        own.counts[at] = 0;
    }
    bool isLast(const uint32_t at, const int warps) {
        const Lock lock(cluster.mutex);
        if (leftOut(LeftOut::IS_LAST)) return id == 0;
        if (own.counts.count(at) == 0) cluster.wrong("isLast without startCount");
        own.counts[at] = (own.counts[at] + 1) % warps;
        return own.counts[at] == 0;
    }
    void startPhases(const uint32_t at, const int arrivals) {
        const Lock lock(cluster.mutex);
        reserve(at, 8);
        own.phases[at] = {};
        own.phases[at].expected = arrivals;
    }
    void arrive(const int rank, const uint32_t at, const int count) {
        const Lock lock(cluster.mutex);
        CpuBlock& block = *cluster.blocks[rank];
        if (leftOut(LeftOut::ARRIVE)) return;
        if (block.inside == 0) return cluster.wrong("an arrival in a block that has ended");
        if (block.phases.count(at) == 0) return cluster.wrong("arrive without startPhases");
        block.phases[at].arrivals += count;
        checkPhase(block, at);
        cluster.loaded.notify_all();
    }
    void expect(const uint32_t at, const int bytes) {
        const Lock lock(cluster.mutex);
        if (own.phases.count(at) == 0) return cluster.wrong("expect without startPhases");
        ++own.phases[at].arrivals;
        own.phases[at].bytes += bytes;
        checkPhase(own, at);
        cluster.loaded.notify_all();
    }
    void waitPhase(const uint32_t at, const int phase) {
        std::unique_lock<std::mutex> lock(cluster.mutex);
        if (leftOut(LeftOut::WAIT_PHASE)) return;
        if (own.phases.count(at) == 0) return cluster.wrong("waitPhase without startPhases");
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(cluster.leftOut == LeftOut::NOTHING ? 20 : 1);
        while (((own.phases[at].complete ^ phase) & 1) == 0) {
            if (!cluster.loads.empty()) {
                cluster.executeLoads();
            } else if (cluster.loaded.wait_until(lock, limit) == std::cv_status::timeout) {
                return cluster.wrong("a phase of an mbarrier that does not end");
            }
        }
    }
    void loadTile(const uint32_t to, const TileMap& map, const int element, const int row, const uint32_t phases) {
        startLoad(to, map, element, row, phases, 1u << rankOfBlock);
    }
    void loadTileOfAll(const uint32_t to, const TileMap& map, const int element, const int row, const uint32_t phases,
                       const uint32_t blocks) {
        startLoad(to, map, element, row, phases, blocks);
    }
    uint4 loadOf(const int rank, const uint32_t from) const {
        const Lock lock(cluster.mutex);
        CpuBlock& block = cluster.deviation == Deviation::NEIGHBOUR_IS_SELF ? own : *cluster.blocks[rank];
        const CpuBlock::Piece* const piece = pieceOf(cluster, block, from);
        if (block.inside == 0) cluster.wrong("a load from a block that has ended");
        if (piece && piece->state != State::READY) cluster.wrong("a load from another block before its data and a barrier of the cluster");
        uint4 x{};
        if (piece) std::memcpy(&x, &block.shared[from - SHARED_BASE], 16);
        return x;
    }
    // What the threads of the cluster wrote before it is visible to all of them after it. In the pieces: as after a fence
    // and a barrier
    void clusterBarrier() {
        if (leftOut(LeftOut::CLUSTER_BARRIER)) return;
        {
            const Lock lock(cluster.mutex);
            for (CpuBlock::Piece* const piece : written) piece->state = State::READY;
            written.clear();
        }
        cluster.all.meet(cluster.threads * static_cast<int>(cluster.blocks.size()));
    }
};

#endif // FK_UTEST_WGMMA_INSTRUCTIONS_COMMON_H
