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

#ifndef FK_ATTENTION_FLASH_ATTENTION_WGMMA_H
#define FK_ATTENTION_FLASH_ATTENTION_WGMMA_H

/* FlashAttentionWgmmaDPP: the attention of FlashAttentionMmaDPP on the tensor cores of Hopper (compute capability 9.0: H100,
 * H200), which four warps use together and asynchronously (wgmma.mma_async, sm_90a).
 *
 *   executeOperations<FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM[, CLUSTER]>>(
 *       stream, details, qRead, kRead, vRead, stages, products, softmax, output)
 *
 * The call is the one of the short FlashAttentionMmaDPP, with the same details, reads, softmax and output
 * (flash_attention_mma.h describes them). Only the type and the products are others: make_tuple(WgmmaBf16::build(),
 * WgmmaBf16::build()) for Q, K and V in bf16, WgmmaE4m3 for e4m3. HEAD_DIM is 64 or 128.
 *
 * As the other DPPs, it does not operate on the data (Oscar's decision of 2026-12-05): every value it computes or converts
 * comes from an IOp it receives. It keeps the thread organisation: the grid, the clusters, the tiles, the layout of shared
 * memory, the loads, the descriptors, the order of the asynchronous work, the place of every byte of V, the tiles of the
 * causal triangle, and which positions of a tile are outside the shape.
 *
 * What is different from FlashAttentionMmaDPP:
 * - A product takes the matrices of a warpgroup, four warps (WgmmaOperands): D in registers, A in registers or in shared
 *   memory, B in shared memory. It is asynchronous: D is there, and A and B can change, only after a wait. The instructions
 *   that order this work belong to the product, so the product names them: Operation::machine(iop) gives the object that
 *   the DPP asks for them (WgmmaMachine has the list). With other products, and their machine, the same exec runs on a GPU
 *   without wgmma: the unit tests do that.
 * - The registers of D and A have the layout of mma.sync: every warp has 16 of the 64 rows, as m16n8 and m16n8k16 (DEPTH 16)
 *   or m16n8k32 (DEPTH 32) fragments. So the scores of a thread, turned into probabilities, are its A of P V.
 * - The first product of a tile of scores is D = A B: get<0> of the INIT IOp is not used.
 * - The bytes of Q, K and V are copied, so the reads are PerThreadRead<ND::_3D, T>. With NoStage as the stages (COPY of
 *   FlashAttentionMmaDPP) T has 32 / DEPTH bytes. K and V can also be stored in 1 byte per element and have stages that
 *   convert them to bf16, for products of DEPTH 16 (COPY_THEN_STAGE of FlashAttentionMmaDPP, TokenDequantStage). The type of
 *   the DPP does not name that: it follows from the stages.
 * - One thread loads a whole tile (cp.async.bulk.tensor), through a tensor map that the executor makes for each call. The
 *   rows past the end of a sequence arrive as zeros. No warp only loads: see "The loads" below.
 * - No block sparsity and no split of the KV range: details that have one of them throw std::invalid_argument.
 *
 * CLUSTER: 1, or 2 for clusters of two blocks, neighbours in the queries of one head. The tiles of K and V that both need
 * are loaded once and written to the shared memory of both (multicast).
 *
 * The tiles have 128 keys and 128 rows of Q, or 192 rows with HEAD_DIM 64 and no stages (flashAttentionWgmmaRows). The full
 * type can name others, for a GPU with less shared memory: TILE_ROWS 64, 128 or 192, TILE_KEYS 64 or 128. */

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>

#if (defined(__NVCC__) || CLANG_HOST_DEVICE)

#include <cuda.h>
#include <cuda_bf16.h>
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

// The device pass that has wgmma: the target of one architecture, sm_90a. The generic sm_90 does not have it
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define FK_HAS_WGMMA
#endif

namespace fk {

// ---- The products of a warpgroup, and their machine ------------------------------------------------------------------

/* The operands of one product of a warpgroup, D = A B or D = A B + D, with D of 64 x n fp32, A of 64 x k and B of k x n. The k
 * is the DEPTH of the operation: 32 elements of 1 byte or 16 of 2 bytes. All the threads of the warpgroup execute it, with
 * the same descriptors (PTX ISA 9.5, 9.7.17.5.1.2.2). */
struct WgmmaOperands {
    float* d;               // the n / 2 registers of D of this thread: n / 8 fragments m16n8
    const uint32_t* a;      // the 4 registers of A of this thread, or nullptr: A is in shared memory
    uint64_t aShared;       // A in shared memory: a descriptor of 64 rows of k elements
    uint64_t b;             // B: a descriptor of n rows of k elements or, with transposeB, of k rows of n elements
    int n;                  // 64 or 128
    bool transposeB;        // only for elements of 2 bytes
    bool accumulate;        // D = A B + D
};

/* The machine of wgmma.mma_async, and the functions that the machine of any product has for FlashAttentionWgmmaDPP
 * (attention_wgmma_detail::MachineCheck looks for them). All the threads of a warpgroup call them together.
 *
 *   fence()          what the threads have written to the registers of D and A is there for the products after it
 *   commit()         the products since the last commit are one group
 *   wait<N>()        until all the groups are complete but the last N. A product has D, A and B for itself until then
 *   registers(r)     the registers r are read or written by products (before fence() and after wait()): the compiler does
 *                    not see that by itself */
struct WgmmaMachine {
    __device__ __forceinline__ void fence() const { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
    __device__ __forceinline__ void commit() const { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
    template <int N>
    __device__ __forceinline__ void wait() const {
        asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
    }
    template <int N>
    __device__ __forceinline__ void registers(float (&r)[N]) const {
        #pragma unroll
        for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
    }
    template <int N>
    __device__ __forceinline__ void registers(uint32_t (&r)[N][4]) const {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
        }
    }
};

#if defined(FK_HAS_WGMMA)
// The 32 or 64 registers of D in one instruction
#define FK_WGMMA_NAMES_32 \
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, " \
        "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define FK_WGMMA_REGISTERS_32(C) \
        C(d[0]), C(d[1]), C(d[2]), C(d[3]), C(d[4]), C(d[5]), C(d[6]), C(d[7]), C(d[8]), C(d[9]), C(d[10]), \
        C(d[11]), C(d[12]), C(d[13]), C(d[14]), C(d[15]), C(d[16]), C(d[17]), C(d[18]), C(d[19]), C(d[20]), \
        C(d[21]), C(d[22]), C(d[23]), C(d[24]), C(d[25]), C(d[26]), C(d[27]), C(d[28]), C(d[29]), C(d[30]), C(d[31])
#define FK_WGMMA_NAMES_64 \
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, " \
        "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, " \
        "%42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, " \
        "%62, %63}"
#define FK_WGMMA_REGISTERS_64(C) \
        C(d[0]), C(d[1]), C(d[2]), C(d[3]), C(d[4]), C(d[5]), C(d[6]), C(d[7]), C(d[8]), C(d[9]), C(d[10]), \
        C(d[11]), C(d[12]), C(d[13]), C(d[14]), C(d[15]), C(d[16]), C(d[17]), C(d[18]), C(d[19]), C(d[20]), \
        C(d[21]), C(d[22]), C(d[23]), C(d[24]), C(d[25]), C(d[26]), C(d[27]), C(d[28]), C(d[29]), C(d[30]), \
        C(d[31]), C(d[32]), C(d[33]), C(d[34]), C(d[35]), C(d[36]), C(d[37]), C(d[38]), C(d[39]), C(d[40]), \
        C(d[41]), C(d[42]), C(d[43]), C(d[44]), C(d[45]), C(d[46]), C(d[47]), C(d[48]), C(d[49]), C(d[50]), \
        C(d[51]), C(d[52]), C(d[53]), C(d[54]), C(d[55]), C(d[56]), C(d[57]), C(d[58]), C(d[59]), C(d[60]), \
        C(d[61]), C(d[62]), C(d[63])
#define FK_WGMMA_SUM(x) "+f"(x)
#define FK_WGMMA_NEW(x) "=f"(x)
#define FK_WGMMA_SHARED_32 "%32, %33, "
#define FK_WGMMA_SHARED_64 "%64, %65, "
#define FK_WGMMA_FRAGMENT_32 "{%32, %33, %34, %35}, %36, "
#define FK_WGMMA_FRAGMENT_64 "{%64, %65, %66, %67}, %68, "
// One product: N the n of the product, R = N / 2, TYPE the k and the types, FORM the use of D (SUM: D = A B + D, the number
// 1; NEW: D = A B, the number 0), END the numbers after it: A and B are not negated and, for bf16, whether they are
// transposed (A only in shared memory)
#define FK_WGMMA_A_IN_SHARED(N, R, TYPE, FORM, NUMBER, END) \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N TYPE " " FK_WGMMA_NAMES_##R ", " FK_WGMMA_SHARED_##R NUMBER END \
                 : FK_WGMMA_REGISTERS_##R(FORM) : "l"(input.aShared), "l"(input.b) : "memory")
#define FK_WGMMA_A_IN_REGISTERS(N, R, TYPE, FORM, NUMBER, END) \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N TYPE " " FK_WGMMA_NAMES_##R ", " FK_WGMMA_FRAGMENT_##R NUMBER END \
                 : FK_WGMMA_REGISTERS_##R(FORM) \
                 : "r"(input.a[0]), "r"(input.a[1]), "r"(input.a[2]), "r"(input.a[3]), "l"(input.b) : "memory")
#define FK_WGMMA_SUM_OR_NEW(PRODUCT, N, R, TYPE, END) \
    if (input.accumulate) { \
        PRODUCT(N, R, TYPE, FK_WGMMA_SUM, "1", END); \
    } else { \
        PRODUCT(N, R, TYPE, FK_WGMMA_NEW, "0", END); \
    }
#define FK_WGMMA_64_OR_128(PRODUCT, TYPE, END) \
    if (input.n == 64) { \
        FK_WGMMA_SUM_OR_NEW(PRODUCT, 64, 32, TYPE, END) \
    } else { \
        FK_WGMMA_SUM_OR_NEW(PRODUCT, 128, 64, TYPE, END) \
    }
#endif // defined(FK_HAS_WGMMA)

/* One wgmma.mma_async: T is __nv_fp8_e4m3 (DEPTH 32) or __nv_bfloat16 (DEPTH 16), for both A and B; D is fp32. It returns D.
 * The instruction is asynchronous: see WgmmaMachine. Products of the same D follow each other in their order (9.7.17.7.1).
 * With e4m3 the tensor cores keep fewer bits of a sum than fp32 has (9.7.17.5.2, note). */
template <typename T>
struct Wgmma {
private:
    using SelfType = Wgmma<T>;
#if __has_include(<cuda_fp8.h>)
    static constexpr bool FP8 = std::is_same_v<T, __nv_fp8_e4m3>;
#else
    static constexpr bool FP8 = false;
#endif
    static_assert(FP8 || std::is_same_v<T, __nv_bfloat16>, "Wgmma<T>: T is __nv_fp8_e4m3 or __nv_bfloat16");
public:
    FK_STATIC_STRUCT(Wgmma, SelfType)
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Parent = UnaryOperation<WgmmaOperands, float*, Wgmma<T>>;
    DECLARE_UNARY_PARENT

    FK_DEVICE_STATIC WgmmaMachine machine(const InstantiableType&) { return {}; }

    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(FK_HAS_WGMMA)
        float* const d = input.d;
        // The numbers n and the places of the operands are constants of the DPP, so that one of these instructions is left
        if constexpr (FP8) {
            if (input.a == nullptr) {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_SHARED, "k32.f32.e4m3.e4m3", ", 1, 1;")
            } else {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_REGISTERS, "k32.f32.e4m3.e4m3", ", 1, 1;")
            }
        } else if (input.a == nullptr) {
            if (input.transposeB) {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_SHARED, "k16.f32.bf16.bf16", ", 1, 1, 0, 1;")
            } else {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_SHARED, "k16.f32.bf16.bf16", ", 1, 1, 0, 0;")
            }
        } else {
            if (input.transposeB) {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_REGISTERS, "k16.f32.bf16.bf16", ", 1, 1, 1;")
            } else {
                FK_WGMMA_64_OR_128(FK_WGMMA_A_IN_REGISTERS, "k16.f32.bf16.bf16", ", 1, 1, 0;")
            }
        }
#elif defined(__CUDA_ARCH__)
        static_assert(sizeof(T) == 0, "WgmmaBf16 and WgmmaE4m3 need wgmma.mma_async: compile for sm_90a, and for no other GPU");
#endif
        return input.d;
    }
};
#if __has_include(<cuda_fp8.h>)
using WgmmaE4m3 = Wgmma<__nv_fp8_e4m3>;
#endif
using WgmmaBf16 = Wgmma<__nv_bfloat16>;

#if defined(FK_HAS_WGMMA)
#undef FK_WGMMA_64_OR_128
#undef FK_WGMMA_SUM_OR_NEW
#undef FK_WGMMA_A_IN_REGISTERS
#undef FK_WGMMA_A_IN_SHARED
#undef FK_WGMMA_FRAGMENT_64
#undef FK_WGMMA_FRAGMENT_32
#undef FK_WGMMA_SHARED_64
#undef FK_WGMMA_SHARED_32
#undef FK_WGMMA_NEW
#undef FK_WGMMA_SUM
#undef FK_WGMMA_REGISTERS_64
#undef FK_WGMMA_NAMES_64
#undef FK_WGMMA_REGISTERS_32
#undef FK_WGMMA_NAMES_32
#endif

// The details of the kernel: the ones of the call and the tensor maps of Q, K and V, which the executor makes
struct FlashAttentionWgmmaKernelDetails {
    FlashAttentionMmaDetails attention;
    CUtensorMap q;
    CUtensorMap k;
    CUtensorMap v;
};

namespace attention_wgmma_detail {
using attention_mma_detail::computeTakes;
using attention_mma_detail::ElementOf;
using attention_mma_detail::IsTupleOf;
using attention_mma_detail::selectBytes;

/* A tile of ROWS rows of ROW_B bytes in shared memory, as the tensor copies write it and the descriptors of the products say
 * it: a row of 256 bytes is in two parts, one after the other, and every part has lines of 64 or 128 bytes, swizzled. The
 * swizzle (PTX ISA 9.5, 5.5.7) exchanges the 16-byte pieces of a line: the bits 4-6 of the address XOR the bits 7-9 for lines
 * of 128 bytes, the bits 4-5 XOR the bits 7-8 for lines of 64 bytes. It repeats every 1024 bytes, so a tile starts at a
 * multiple of them. */
template <int ROW_BYTES, int TILE_ROWS>
struct SharedTile {
    static constexpr int ROWS = TILE_ROWS, ROW_B = ROW_BYTES;
    static constexpr int LINE_B = ROW_B < 128 ? ROW_B : 128;
    static constexpr int PARTS = ROW_B / LINE_B;
    static constexpr int PART_B = ROWS * LINE_B;
    static constexpr int BYTES = ROWS * ROW_B;
    static_assert((LINE_B == 64 || LINE_B == 128) && ROW_B % LINE_B == 0 && PART_B % 1024 == 0,
                  "SharedTile: lines of 64 or 128 bytes, and parts of a multiple of 1024 bytes");

    FK_HOST_DEVICE_FUSE uint32_t offset(const int row, const int byte) {
        return static_cast<uint32_t>((byte / LINE_B) * PART_B + row * LINE_B + byte % LINE_B);
    }
    // Where the byte of a row is, with the swizzle
    FK_HOST_DEVICE_FUSE uint32_t swizzled(const int row, const int byte) {
        const uint32_t o = offset(row, byte);
        return o ^ (((o >> 7) & static_cast<uint32_t>(LINE_B / 16 - 1)) << 4);
    }
    // The descriptor of the rows from row on, 32 bytes from byte on of every row (A, or B not transposed): the leading stride
    // of a swizzled matrix like this one is not used, and has to be 1
    FK_HOST_DEVICE_FUSE uint64_t columns(const uint32_t tile, const int row, const int byte) {
        return descriptor(tile + offset(row, byte), 16);
    }
    // The descriptor of complete rows, from row on (B transposed): the leading stride goes from a part to the next one
    FK_HOST_DEVICE_FUSE uint64_t rows(const uint32_t tile, const int row) {
        return descriptor(tile + offset(row, 0), PART_B);
    }
private:
    // PTX ISA 9.5, 9.7.17.5.1.2.2: the start (bits 0-13), the leading stride (16-29) and the stride, from 8 lines to the next
    // 8 (32-45), each of them / 16; the base offset (49-51) is 0, because the swizzle starts at a multiple of 1024 bytes; the
    // swizzle (62-63), 1 for lines of 128 bytes and 2 for 64 bytes
    FK_HOST_DEVICE_FUSE uint64_t descriptor(const uint32_t start, const int leadingStride) {
        return static_cast<uint64_t>((start >> 4) & 0x3fff) | (static_cast<uint64_t>(leadingStride >> 4) << 16) |
               (static_cast<uint64_t>((8 * LINE_B) >> 4) << 32) | ((LINE_B == 128 ? 1ull : 2ull) << 62);
    }
};

// ---- Barriers, loads and clusters: the instructions of sm_90 and later that the DPP uses, the same for every product
__device__ __forceinline__ void initBarrier(const uint32_t at, const int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(at), "r"(count) : "memory");
}
// The barrier expects one arrival, this one, and bytes from loads
__device__ __forceinline__ void expectLoad(const uint32_t barrier, const int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(barrier), "r"(bytes) : "memory");
}
__device__ __forceinline__ void arriveAt(const uint32_t barrier) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(barrier) : "memory");
}
// Until the phase number phase (0, 1, ...) of the barrier is complete. Every thread waits for a phase before the arrivals of
// the next one: it knows a phase only by its parity. OTHER_BLOCKS: a thread of another block can have started the load, so the
// wait acquires at the scope of the cluster, for shared memory only (the PTX ISA has this pair as the example of 9.7.15.4)
//
// FK_WGMMA_WAIT_CYCLES (for tests only): a wait that takes longer gives up, notes itself in *abandonedWait (the first one of
// all the threads) and goes on, so that a kernel that would hang ends, with a wrong output or an error, and the test can say
// where it hung. The test gives the address, of host memory: that can be read after an error of the GPU too. No program that is
// timed can define it: it would be another kernel, and the build of a benchmark (ENABLE_BENCHMARK) stops here
#if defined(FK_WGMMA_WAIT_CYCLES) && defined(ENABLE_BENCHMARK)
#error "FK_WGMMA_WAIT_CYCLES is only for tests: a program that is timed must not define it"
#endif
#if defined(FK_WGMMA_WAIT_CYCLES)
struct AbandonedWait {
    uint32_t happened, blockX, blockY, thread, barrier, phase;
};
static __device__ AbandonedWait* abandonedWait = nullptr;
static __device__ uint32_t abandonedWaits = 0;
#endif
template <bool OTHER_BLOCKS = false>
__device__ __forceinline__ void waitFor(const uint32_t barrier, const int phase) {
    uint32_t complete;
#if defined(FK_WGMMA_WAIT_CYCLES)
    const long long begin = clock64();
#endif
    do {
        if constexpr (OTHER_BLOCKS) {
            asm volatile("{\n"
                         "    .reg .pred complete;\n"
                         "    mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 complete, [%1], %2;\n"
                         "    selp.b32 %0, 1, 0, complete;\n"
                         "}"
                         : "=r"(complete) : "r"(barrier), "r"(phase & 1) : "memory");
        } else {
            asm volatile("{\n"
                         "    .reg .pred complete;\n"
                         "    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%1], %2;\n"
                         "    selp.b32 %0, 1, 0, complete;\n"
                         "}"
                         : "=r"(complete) : "r"(barrier), "r"(phase & 1) : "memory");
        }
#if defined(FK_WGMMA_WAIT_CYCLES)
        if (complete == 0 && clock64() - begin > FK_WGMMA_WAIT_CYCLES) {
            if (abandonedWait != nullptr && atomicAdd(&abandonedWaits, 1u) == 0u) {
                *abandonedWait = { 1u, blockIdx.x, blockIdx.y, threadIdx.x, barrier & 0x3ffff, static_cast<uint32_t>(phase) };
            }
            break;
        }
#endif
    } while (complete == 0);
    if constexpr (OTHER_BLOCKS) asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}
// The arrival of this thread, when its copies (cp.async) before it are complete
__device__ __forceinline__ void arriveAfterCopies(const uint32_t barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(barrier) : "memory");
}
// The box of a tensor map from (x, y, z) on, to the shared memory of this block, or of the blocks of a mask
__device__ __forceinline__ void loadBox(const uint32_t to, const CUtensorMap& map, const int x, const int y, const int z,
                                        const uint32_t barrier) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(to), "l"(&map), "r"(x), "r"(y), "r"(z), "r"(barrier) : "memory");
}
__device__ __forceinline__ void loadBoxToBlocks(const uint32_t to, const CUtensorMap& map, const int x, const int y,
                                                const int z, const uint32_t barrier, const uint16_t blocks) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
                 "[%0], [%1, {%2, %3, %4}], [%5], %6;"
                 :: "r"(to), "l"(&map), "r"(x), "r"(y), "r"(z), "r"(barrier), "h"(blocks) : "memory");
}
// Adds 1 to a counter and returns what it was. What the threads that counted before did to memory is ordered before what the
// caller does after it
__device__ __forceinline__ uint32_t countInBlock(const uint32_t at) {
    uint32_t before;
    asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(before) : "r"(at) : "memory");
    return before;
}
__device__ __forceinline__ uint32_t countInCluster(const uint32_t at) {
    uint32_t first, before;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(first) : "r"(at));   // at, in the first block of the cluster
    // The order is needed for shared memory only. Fences for all memory (acq_rel.cluster) would wait for the L2
    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
    asm volatile("atom.relaxed.cluster.shared::cluster.add.u32 %0, [%1], 1;" : "=r"(before) : "r"(first) : "memory");
    asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");   // for the load
    return before;
}
// All the threads of the cluster; the barriers that they have initialised are ready for the loads of any block
__device__ __forceinline__ void clusterBarrier() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");   // for the loads
}
// The same barrier in two halves: this thread has all the loads that other blocks can have started for it; and, before it ends,
// all the threads of the cluster have theirs. So no block ends while a load that it started is on the way to another one
__device__ __forceinline__ void arriveInCluster() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void waitForCluster() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
// What this thread stored in shared memory can be read by the products after a barrier: they read through the async proxy
__device__ __forceinline__ void fenceStoresForProducts() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ---- The check of the IOps that the executor makes, as the one of FlashAttentionMmaDPP: iopsAreValid is a plain bool
// without errors inside, and the reports have the static_asserts (one fails, and nothing else is instantiated after it)

// The machine that a product operation names, NullType if it names none
template <typename ProductIOp, typename = void>
struct MachineOf {
    using type = NullType;
};
template <typename ProductIOp>
struct MachineOf<ProductIOp,
                 std::void_t<decltype(ProductIOp::Operation::machine(std::declval<const ProductIOp&>()))>> {
    using type = std::decay_t<decltype(ProductIOp::Operation::machine(std::declval<const ProductIOp&>()))>;
};
template <typename Machine, typename = void>
struct MachineCheck : std::false_type {};
template <typename M>
struct MachineCheck<M, std::void_t<decltype(std::declval<M&>().fence(), std::declval<M&>().commit(),
                                            std::declval<M&>().template wait<0>(), std::declval<M&>().template wait<1>(),
                                            std::declval<M&>().registers(std::declval<float (&)[32]>()),
                                            std::declval<M&>().registers(std::declval<uint32_t (&)[4][4]>()))>>
    : std::true_type {};

template <typename ProductIOp>
struct ProductCheck {
    using Machine = typename MachineOf<ProductIOp>::type;
    static constexpr int DEPTH = attention_mma_detail::ProductDepth<ProductIOp>::value;
    static constexpr bool operands = computeTakes<ProductIOp, WgmmaOperands, float*>;
    static constexpr bool depth = DEPTH == 16 || DEPTH == 32;
    static constexpr bool machine = MachineCheck<Machine>::value;
    static constexpr bool valid = operands && depth && machine;
};
template <typename Products>
struct ProductsCheck {
    using QK = ProductCheck<ElementOf<FlashAttentionMmaProducts::QK, Products>>;
    using PV = ProductCheck<ElementOf<FlashAttentionMmaProducts::PV, Products>>;
    static constexpr int DEPTH = QK::DEPTH;
    static constexpr bool same = QK::DEPTH == PV::DEPTH && std::is_same_v<typename QK::Machine, typename PV::Machine>;
    static constexpr bool valid = QK::valid && PV::valid && same;
};

// The read of one operand and its stage: COPY of the FlashAttentionMmaDPP or, for K and V (CAN_STAGE), COPY_THEN_STAGE
template <int DEPTH, typename ReadIOp, typename StageIOp, bool CAN_STAGE>
struct OperandCheck {
    static constexpr bool plain = std::is_same_v<StageIOp, NoStage>;
    static constexpr bool copied = attention_mma_detail::CopiedBytes<ReadIOp>::value == (plain ? 32 / DEPTH : 1);
    static constexpr bool stage =
        plain || (CAN_STAGE && attention_mma_detail::OperandCheck<AttentionStaging::COPY_THEN_STAGE, DEPTH, ReadIOp, StageIOp>::valid);
    static constexpr bool valid = copied && stage;
};

template <typename Stages, typename Products, typename Softmax>
inline constexpr bool shapeIsValid = IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value &&
                                     IsTupleOf<Products, FlashAttentionMmaProducts::SIZE>::value &&
                                     IsTupleOf<Softmax, FlashAttentionMmaSoftmax::SIZE>::value;

template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp, bool Shape = shapeIsValid<Stages, Products, Softmax>>
struct IOpsCheck {
    static constexpr bool valid = false;
};
template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp>
struct IOpsCheck<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp, true> {
    using Both = ProductsCheck<Products>;
    static constexpr int DEPTH = Both::valid ? Both::DEPTH : 16;
    using Q = OperandCheck<DEPTH, QIOp, ElementOf<FlashAttentionMmaStages::Q, Stages>, false>;
    using K = OperandCheck<DEPTH, KIOp, ElementOf<FlashAttentionMmaStages::K, Stages>, true>;
    using V = OperandCheck<DEPTH, VIOp, ElementOf<FlashAttentionMmaStages::V, Stages>, true>;
    static constexpr bool sameKV = K::plain == V::plain;
    using Compute = attention_mma_detail::ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static constexpr bool valid = Both::valid && Q::valid && K::valid && V::valid && sameKV && Compute::valid;
};

template <typename Stages, typename Products, typename Softmax>
struct ShapeReport {
    static_assert(IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value,
                  "FlashAttentionWgmmaDPP needs its stages as a Tuple<NoStage, K stage, V stage>");
    static_assert(IsTupleOf<Products, FlashAttentionMmaProducts::SIZE>::value,
                  "FlashAttentionWgmmaDPP needs its products as a Tuple<QK^T product, P V product>");
    static_assert(IsTupleOf<Softmax, FlashAttentionMmaSoftmax::SIZE>::value,
                  "FlashAttentionWgmmaDPP needs its softmax as a Tuple of 14 IOps, in the order of FlashAttentionMmaSoftmax");
    static constexpr bool reported = true;
};
// One instance per product: the compiler names it when a static_assert fails
template <typename ProductIOp>
struct ProductReport {
    using Check = ProductCheck<ProductIOp>;
    static_assert(Check::operands,
                  "FlashAttentionWgmmaDPP: a product IOp must take WgmmaOperands, the matrices of a warpgroup, and give the "
                  "registers of D as float* (WgmmaE4m3, WgmmaBf16)");
    static_assert(!Check::operands || Check::depth,
                  "FlashAttentionWgmmaDPP: a product operation must declare its k as static constexpr int DEPTH = 16 or 32");
    static_assert(!Check::operands || !Check::depth || Check::machine,
                  "FlashAttentionWgmmaDPP: a product operation must have a static function machine(iop) that gives an object "
                  "with fence(), commit(), wait<N>() and registers(r) for float (&r)[N] and uint32_t (&r)[N][4]");
    static constexpr bool reported = true;
};
template <typename Products>
struct ProductsReport {
    static_assert(ProductsCheck<Products>::same,
                  "FlashAttentionWgmmaDPP: the QK^T product and the P V product must have the same DEPTH and the same machine");
    static constexpr bool reported = true;
};
template <int DEPTH, typename ReadIOp, typename StageIOp, bool CAN_STAGE>
struct OperandReport {
    using Check = OperandCheck<DEPTH, ReadIOp, StageIOp, CAN_STAGE>;
    static_assert(Check::copied,
                  "FlashAttentionWgmmaDPP copies the bytes of Q, K and V: each one is a PerThreadRead<ND::_3D, T>, with a "
                  "2-byte T for products of DEPTH 16 and a 1-byte T for DEPTH 32, or for K and V with a stage");
    static_assert(!Check::copied || Check::stage,
                  "FlashAttentionWgmmaDPP: the stage of Q is NoStage; the ones of K and V are NoStage or, with products of DEPTH "
                  "16, take Tuple<uint64_t, Point, bool> and give uint4 (TokenDequantStage)");
    static constexpr bool reported = true;
};
template <bool SAME>
struct StagesReport {
    static_assert(SAME, "FlashAttentionWgmmaDPP: K and V must both have a stage, or none of them");
    static constexpr bool reported = true;
};

template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp, bool Shape = shapeIsValid<Stages, Products, Softmax>>
struct IOpsReport {
    static constexpr bool reported = ShapeReport<Stages, Products, Softmax>::reported;
};
template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp>
struct IOpsReport<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp, true> {
    using Check = IOpsCheck<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;
    using QK = ElementOf<FlashAttentionMmaProducts::QK, Products>;
    using PV = ElementOf<FlashAttentionMmaProducts::PV, Products>;
    using QStage = ElementOf<FlashAttentionMmaStages::Q, Stages>;
    using KStage = ElementOf<FlashAttentionMmaStages::K, Stages>;
    using VStage = ElementOf<FlashAttentionMmaStages::V, Stages>;
    // One report, the one of the first mistake: the others are not instantiated. The products go first, because their DEPTH
    // decides what the operands must be. The softmax and the output have the report of FlashAttentionMmaDPP
    template <bool WRONG, typename Report, typename Next>
    using First = std::conditional_t<WRONG, Report, Next>;
    static constexpr bool reported =
        First<!Check::Both::QK::valid, ProductReport<QK>,
        First<!Check::Both::PV::valid, ProductReport<PV>,
        First<!Check::Both::valid, ProductsReport<Products>,
        First<!Check::Q::valid, OperandReport<Check::DEPTH, QIOp, QStage, false>,
        First<!Check::K::valid, OperandReport<Check::DEPTH, KIOp, KStage, true>,
        First<!Check::V::valid, OperandReport<Check::DEPTH, VIOp, VStage, true>,
        First<!Check::sameKV, StagesReport<Check::sameKV>,
              attention_mma_detail::ComputeReport<Check::DEPTH, Softmax, OutputIOp>>>>>>>>::reported;
};

// The IOps can be references (the arguments of the executors) or plain types
template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp>
inline constexpr bool iopsAreValid =
    IOpsCheck<std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Stages>, std::decay_t<Products>,
              std::decay_t<Softmax>, std::decay_t<OutputIOp>>::valid;
template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
          typename OutputIOp>
inline constexpr bool reportIOps =
    IOpsReport<std::decay_t<QIOp>, std::decay_t<KIOp>, std::decay_t<VIOp>, std::decay_t<Stages>, std::decay_t<Products>,
               std::decay_t<Softmax>, std::decay_t<OutputIOp>>::reported;
} // namespace attention_wgmma_detail

// ---- The DPP -----------------------------------------------------------------------------------------------------------

/* The rows of a tile of Q in a call that does not say them (TILE_ROWS), 64 for every warpgroup. The registers of an SM decide
 * them: two warpgroups can have 255 registers per thread, three of them 168. The output of a thread needs HEAD_DIM / 2. With
 * HEAD_DIM 64 the kernels need 153 to 168 of them; with stages for K and V (stageKV) up to 211, it depends on the rest of the
 * translation unit (nvcc 13.4, sm_90a). */
FK_HOST_DEVICE_CNST int flashAttentionWgmmaRows(const int headDim, const bool stageKV = false) {
    return headDim == 64 && !stageKV ? 192 : 128;
}

// Without the IOp types (void) this is the short type: its executor takes them from the arguments
template <ParArch PA, int HEAD_DIM, int CLUSTER = 1, typename QIOp = void, typename KIOp = void, typename VIOp = void,
          typename Stages = void, typename Products = void, typename Softmax = void, typename OutputIOp = void,
          int TILE_ROWS = 0, int TILE_KEYS = 128>
struct FlashAttentionWgmmaDPP;

template <int HEAD_DIM, int CLUSTER, typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products,
          typename Softmax, typename OutputIOp, int TILE_ROWS, int TILE_KEYS>
struct FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp,
                              TILE_ROWS, TILE_KEYS> {
private:
    using SelfType = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products,
                                            Softmax, OutputIOp, TILE_ROWS, TILE_KEYS>;
    using SM = FlashAttentionMmaSoftmax;
public:
    FK_STATIC_STRUCT(FlashAttentionWgmmaDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128, "FlashAttentionWgmmaDPP: HEAD_DIM is 64 or 128");
    static_assert(CLUSTER == 1 || CLUSTER == 2, "FlashAttentionWgmmaDPP: CLUSTER is 1 or 2");
    static_assert(TILE_ROWS == 0 || TILE_ROWS == 64 || TILE_ROWS == 128 || TILE_ROWS == 192,
                  "FlashAttentionWgmmaDPP: TILE_ROWS is 64, 128 or 192");
    static_assert(TILE_KEYS == 64 || TILE_KEYS == 128, "FlashAttentionWgmmaDPP: TILE_KEYS is 64 or 128");

    static constexpr int DEPTH = attention_wgmma_detail::ProductsCheck<Products>::DEPTH;
    static constexpr int GROUP_ROWS = 64, WARP_ROWS = 16;      // the rows of a warpgroup and of a warp
    template <size_t OPERAND>
    using StageOf = attention_mma_detail::ElementOf<OPERAND, Stages>;
    static constexpr bool STAGE_KV = !std::is_same_v<StageOf<FlashAttentionMmaStages::K>, NoStage>;   // see "What the threads do"
    static constexpr int TILE_Q = TILE_ROWS != 0 ? TILE_ROWS : flashAttentionWgmmaRows(HEAD_DIM, STAGE_KV);
    static constexpr int TILE_KV = TILE_KEYS;
    static constexpr int WARPS = TILE_Q / WARP_ROWS, THREADS = WARPS * 32;
    static constexpr int CLUSTER_BLOCKS = CLUSTER;

    // What the threads do with a tile between its load and its products:
    // - TURN_V, elements of 1 byte: a product cannot take V as it is (its columns side by side), so the threads turn it
    // - STAGE_KV: K and V are stored in 1 byte per element, and their stages convert them to the 2 bytes of the products
    static constexpr bool TURN_V = DEPTH == 32;

    // Shared memory: the tile of Q; LOADS buffers for the loads of K, and of V; two buffers for the prepared tiles, of V with
    // TURN_V, of K and of V with STAGE_KV; with STAGE_KV two buffers for the values per token of the stages (TokenValue, see
    // TokenDequantStage). Then the barriers
    static constexpr int LOADS = STAGE_KV ? 1 : 2;
    using QTile = attention_wgmma_detail::SharedTile<HEAD_DIM * (32 / DEPTH), TILE_Q>;
    using ProductTile = attention_wgmma_detail::SharedTile<HEAD_DIM * (32 / DEPTH), TILE_KV>;      // K and V for the products
    using KVTile = attention_wgmma_detail::SharedTile<HEAD_DIM * (STAGE_KV ? 1 : 32 / DEPTH), TILE_KV>;       // as loaded
    using TurnedTile = attention_wgmma_detail::SharedTile<TILE_KV, HEAD_DIM>;
    static constexpr int K_AT = QTile::BYTES, V_AT = K_AT + LOADS * KVTile::BYTES, PREPARED_AT = V_AT + LOADS * KVTile::BYTES;
    static constexpr int PREPARED_B = TURN_V ? TurnedTile::BYTES : ProductTile::BYTES;
    static constexpr int VALUES_AT = PREPARED_AT + (STAGE_KV ? 4 : TURN_V ? 2 : 0) * PREPARED_B;
    template <size_t OPERAND>
    static constexpr int VALUE_B = STAGE_KV ? attention_mma_detail::TokenValueOf<StageOf<OPERAND>>::BYTES : 0;
    static constexpr int VALUES_B = TILE_KV * (VALUE_B<FlashAttentionMmaStages::K> + VALUE_B<FlashAttentionMmaStages::V>);
    static constexpr int BARRIERS_AT = VALUES_AT + (2 * VALUES_B + 1023) / 1024 * 1024;
    static constexpr int SMEM_BYTES = BARRIERS_AT + (STAGE_KV ? 192 : 128);

    // The arguments of the kernel of this DPP, launchDPP_Kernel<DPP, KernelArguments...> (for the shared-memory attribute)
    using KernelArguments = TypeList<FlashAttentionWgmmaKernelDetails, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;

    // The blocks with rows of a plane. The grid has more if this is not a multiple of the cluster
    FK_HOST_DEVICE_STATIC int blocksWithRows(const FlashAttentionMmaDetails& details) {
        return (details.seqQ + TILE_Q - 1) / TILE_Q;
    }
    // The first row of a block, the x of the grid. causal: the blocks with the most tiles start first, as in
    // FlashAttentionMmaDPP
    FK_HOST_DEVICE_STATIC int firstRowOf(const FlashAttentionMmaDetails& details, const int block) {
        return (details.causal ? blocksWithRows(details) - 1 - block : block) * TILE_Q;
    }
    // The tiles of keys that a block executes: 0 for a block without rows; causal: up to the one of its last row
    FK_HOST_DEVICE_STATIC int tilesOf(const FlashAttentionMmaDetails& details, const int block) {
        if (block >= blocksWithRows(details)) return 0;
        const int endRow = ::min(details.seqQ, firstRowOf(details, block) + TILE_Q);
        const int keys = details.causal ? ::min(details.seqK, endRow) : details.seqK;
        return (keys + TILE_KV - 1) / TILE_KV;
    }

private:
    // ---- The loads
    // The tiles of K and of V go to LOADS buffers each, the tile i to the buffer i % LOADS. A buffer has a barrier, whose phase
    // i / LOADS is complete when the tile i is there, and a counter of the warps that have finished with the buffer. The last
    // warp starts the load of the tile i + LOADS. So no warp waits for the others to load, and none has to do only that.
    // In a cluster the last warp of a block counts for its block, in the first block of the cluster, and the last block
    // starts the load for all the blocks that execute the tile. The first block of a cluster has always the most tiles
    enum Operand : int { K = 0, V = 1 };
    template <Operand OPERAND>
    static constexpr bool PREPARED = STAGE_KV || (TURN_V && OPERAND == V);
    static constexpr int BARRIERS = 8;                     // the bytes of one
    // The barriers: 0 Q; 1, 2 the loads of K; 3, 4 of V; 5, 6 V prepared; 7, 8 a buffer for V prepared is free; 9 to 12 the
    // counters of the loads; with STAGE_KV 13, 14 K prepared; 15, 16 a buffer for K prepared is free; 17, 18 the values per
    // token of K; 19, 20 of V
    FK_DEVICE_STATIC uint32_t barrierOfQ(const uint32_t shared) { return shared + BARRIERS_AT; }
    FK_DEVICE_STATIC uint32_t barrierOf(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + (1 + 2 * operand + tile % LOADS) * BARRIERS;
    }
    FK_DEVICE_STATIC uint32_t barrierOfPrepared(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + ((operand == V ? 5 : 13) + tile % 2) * BARRIERS;
    }
    FK_DEVICE_STATIC uint32_t barrierOfFree(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + ((operand == V ? 7 : 15) + tile % 2) * BARRIERS;
    }
    FK_DEVICE_STATIC uint32_t barrierOfValues(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + (17 + 2 * operand + tile % 2) * BARRIERS;
    }
    FK_DEVICE_STATIC uint32_t warpsAt(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + 9 * BARRIERS + (2 * operand + tile % LOADS) * 4;
    }
    FK_DEVICE_STATIC uint32_t blocksAt(const uint32_t shared, const Operand operand, const int tile) {
        return shared + BARRIERS_AT + 11 * BARRIERS + (2 * operand + tile % LOADS) * 4;
    }
    static_assert((STAGE_KV ? 21 : 13) * BARRIERS <= SMEM_BYTES - BARRIERS_AT,
                  "FlashAttentionWgmmaDPP: too few bytes for the barriers");
    FK_DEVICE_STATIC uint32_t tileOf(const uint32_t shared, const Operand operand, const int tile) {
        return shared + (operand == K ? K_AT : V_AT) + (tile % LOADS) * KVTile::BYTES;
    }
    FK_DEVICE_STATIC uint32_t preparedTile(const uint32_t shared, const Operand operand, const int tile) {
        return shared + PREPARED_AT + ((STAGE_KV ? 2 * operand : 0) + tile % 2) * PREPARED_B;
    }
    // The tile that the products read
    template <Operand OPERAND>
    FK_DEVICE_STATIC uint32_t productTile(const uint32_t shared, const int tile) {
        return PREPARED<OPERAND> ? preparedTile(shared, OPERAND, tile) : tileOf(shared, OPERAND, tile);
    }

    // The blocks of this cluster that execute a tile, as a mask, and how many counts of blocks its buffer has when all of
    // them have finished with the tiles before it
    FK_DEVICE_STATIC uint32_t blocksWithTile(const FlashAttentionMmaDetails& details, const int tile) {
        const int first = static_cast<int>(blockIdx.x) / CLUSTER * CLUSTER;
        uint32_t mask = 0;
        #pragma unroll
        for (int b = 0; b < CLUSTER; ++b) mask |= (tilesOf(details, first + b) > tile ? 1u : 0u) << b;
        return mask;
    }
    FK_DEVICE_STATIC uint32_t countsBefore(const FlashAttentionMmaDetails& details, const int tile) {
        const int first = static_cast<int>(blockIdx.x) / CLUSTER * CLUSTER;
        int counts = 0;
        #pragma unroll
        for (int b = 0; b < CLUSTER; ++b) {
            const int last = ::min(tile, tilesOf(details, first + b) - 1);    // a block counts for the tiles LOADS ... last
            counts += last < tile % LOADS ? 0 : (last - tile % LOADS) / LOADS;
        }
        return static_cast<uint32_t>(counts);
    }

    // Starts the load of a tile of K or V, for this block or for the blocks of the mask
    FK_DEVICE_STATIC void loadTile(const FlashAttentionWgmmaKernelDetails& details, const uint32_t shared,
                                   const Operand operand, const int tile, const uint32_t blocks) {
        using namespace attention_wgmma_detail;
        const CUtensorMap& map = operand == K ? details.k : details.v;
        #pragma unroll
        for (int part = 0; part < KVTile::PARTS; ++part) {
            const uint32_t to = tileOf(shared, operand, tile) + part * KVTile::PART_B;
            const int x = part * KVTile::LINE_B / (KVTile::ROW_B / HEAD_DIM);
            if constexpr (CLUSTER == 1) {
                loadBox(to, map, x, tile * TILE_KV, blockIdx.y, barrierOf(shared, operand, tile));
            } else {
                loadBoxToBlocks(to, map, x, tile * TILE_KV, blockIdx.y, barrierOf(shared, operand, tile),
                                static_cast<uint16_t>(blocks));
            }
        }
    }
    // This warp has finished with a tile of K or V, and with its buffer
    FK_DEVICE_STATIC void release(const FlashAttentionWgmmaKernelDetails& details, const uint32_t shared,
                                  const Operand operand, const int tile, const int tiles) {
        using namespace attention_wgmma_detail;
        const int next = tile + LOADS;
        if (next >= tiles) return;
        __syncwarp();
        if (threadIdx.x % 32 != 0) return;
        if ((countInBlock(warpsAt(shared, operand, tile)) + 1) % WARPS != 0) return;
        expectLoad(barrierOf(shared, operand, next), KVTile::BYTES);
        if constexpr (CLUSTER == 1) {
            loadTile(details, shared, operand, next, 1u);
        } else {
            const uint32_t counted = countInCluster(blocksAt(shared, operand, next)) + 1;
            if (counted == countsBefore(details.attention, next)) {
                loadTile(details, shared, operand, next, blocksWithTile(details.attention, next));
            }
        }
    }

    // The barriers and the first loads: Q, and the first LOADS tiles of K and V
    FK_DEVICE_STATIC void start(const FlashAttentionWgmmaKernelDetails& details, const uint32_t shared, const int firstRow,
                                const int tiles) {
        using namespace attention_wgmma_detail;
        if (threadIdx.x == 0) {
            initBarrier(barrierOfQ(shared), 1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const Operand operand = static_cast<Operand>(o);
                    if (i < LOADS) {
                        initBarrier(barrierOf(shared, operand, i), 1);
                        *static_cast<uint32_t*>(__cvta_shared_to_generic(warpsAt(shared, operand, i))) = 0;
                        *static_cast<uint32_t*>(__cvta_shared_to_generic(blocksAt(shared, operand, i))) = 0;
                        if (i < tiles) expectLoad(barrierOf(shared, operand, i), KVTile::BYTES);
                    }
                    if constexpr (STAGE_KV) {
                        initBarrier(barrierOfPrepared(shared, operand, i), THREADS);
                        initBarrier(barrierOfFree(shared, operand, i), WARPS);
                        initBarrier(barrierOfValues(shared, operand, i), THREADS);
                    }
                }
                if constexpr (TURN_V) {
                    initBarrier(barrierOfPrepared(shared, V, i), THREADS);
                    initBarrier(barrierOfFree(shared, V, i), WARPS);
                }
            }
            expectLoad(barrierOfQ(shared), QTile::BYTES);
            #pragma unroll
            for (int part = 0; part < QTile::PARTS; ++part) {
                loadBox(shared + part * QTile::PART_B, details.q, part * QTile::LINE_B / (32 / DEPTH), firstRow, blockIdx.y,
                        barrierOfQ(shared));
            }
        }
        if constexpr (CLUSTER == 1) {
            __syncthreads();
        } else {
            clusterBarrier();
        }
        if (threadIdx.x == 0 && blockIdx.x % CLUSTER == 0) {
            for (int i = 0; i < ::min(tiles, LOADS); ++i) {
                const uint32_t blocks = CLUSTER == 1 ? 1u : blocksWithTile(details.attention, i);
                loadTile(details, shared, K, i, blocks);
                loadTile(details, shared, V, i, blocks);
            }
        }
    }

    // ---- A tile prepared for the products: by all the threads together, each one its part. The products wait for all of them
    template <Operand OPERAND>
    FK_DEVICE_STATIC void prepare(const FlashAttentionWgmmaKernelDetails& details, const Stages& stages, const uint32_t shared,
                                  const int tile, const int tiles) {
        using namespace attention_wgmma_detail;
        waitFor<(CLUSTER > 1)>(barrierOf(shared, OPERAND, tile), tile / LOADS);
        if (tile >= 2) waitFor(barrierOfFree(shared, OPERAND, tile), tile / 2 - 1);
        if constexpr (TURN_V) {
            turnV(shared, tile);
        } else {
            waitFor(barrierOfValues(shared, OPERAND, tile), tile / 2);
            stageTile<OPERAND>(details.attention, stages, shared, tile);
        }
        fenceStoresForProducts();
        arriveAt(barrierOfPrepared(shared, OPERAND, tile));
        if constexpr (STAGE_KV) {
            if (tile + 1 < tiles) copyValues<OPERAND>(details.attention, stages, shared, tile + 1);
        }
        release(details, shared, OPERAND, tile, tiles);
    }

    // The values per token of a stage for the tile, one thread for each, and the arrival of every thread when its copy is
    // there. The buffer has the values of the tile - 2: all the threads have converted it, because this one has waited for
    // the prepared tile - 2 before its products
    template <Operand OPERAND>
    FK_DEVICE_STATIC uint32_t valuesOf(const uint32_t shared, const int tile) {
        return shared + VALUES_AT + (tile % 2) * VALUES_B + (OPERAND == V ? TILE_KV * VALUE_B<FlashAttentionMmaStages::K> : 0);
    }
    template <Operand OPERAND>
    static constexpr size_t STAGE = OPERAND == K ? FlashAttentionMmaStages::K : FlashAttentionMmaStages::V;
    template <Operand OPERAND>
    FK_DEVICE_STATIC void copyValues(const FlashAttentionMmaDetails& details, const Stages& stages, const uint32_t shared,
                                     const int tile) {
        static_assert(!STAGE_KV || TILE_KV <= THREADS, "FlashAttentionWgmmaDPP: more keys in a tile than threads");
        constexpr int BYTES = VALUE_B<STAGE<OPERAND>>;
        const int t = threadIdx.x;
        if constexpr (BYTES > 0) {
            if (t < TILE_KV) {
                const auto& stage = get<STAGE<OPERAND>>(stages);
                const bool inside = tile * TILE_KV + t < details.seqK;
                const Point token{ 0, inside ? tile * TILE_KV + t : 0, static_cast<int>(blockIdx.y) };
                attention_mma_detail::cp_async_value<BYTES>(valuesOf<OPERAND>(shared, tile) + t * BYTES,
                                                            StageOf<STAGE<OPERAND>>::Operation::tokenValueAt(token, stage.params),
                                                            inside ? BYTES : 0);
            }
        }
        attention_wgmma_detail::arriveAfterCopies(barrierOfValues(shared, OPERAND, tile));
    }
    // The stage IOp of K or V on a tile, as in FlashAttentionMmaDPP: 8 bytes, the Point of the first one and whether their
    // token is inside the sequence -> 8 elements of 2 bytes. A stage with a value per token gets it from shared memory
    template <Operand OPERAND>
    FK_DEVICE_STATIC void stageTile(const FlashAttentionMmaDetails& details, const Stages& stages, const uint32_t shared,
                                    const int tile) {
        using StageIOp = StageOf<STAGE<OPERAND>>;
        using Value = attention_mma_detail::TokenValueOf<StageIOp>;
        const auto& stage = get<STAGE<OPERAND>>(stages);
        const char* const from = static_cast<const char*>(__cvta_shared_to_generic(tileOf(shared, OPERAND, tile)));
        char* const to = static_cast<char*>(__cvta_shared_to_generic(preparedTile(shared, OPERAND, tile)));
        static_assert(!STAGE_KV || TILE_KV * HEAD_DIM / 8 % THREADS == 0 || TILE_KV * HEAD_DIM / 8 > THREADS,
                      "FlashAttentionWgmmaDPP: too few elements in a tile");
        for (int i = threadIdx.x; i < TILE_KV * HEAD_DIM / 8; i += THREADS) {
            const int r = i / (HEAD_DIM / 8), column = i % (HEAD_DIM / 8) * 8, key = tile * TILE_KV + r;
            const auto input = make_tuple(*reinterpret_cast<const uint64_t*>(from + KVTile::swizzled(r, column)),
                                          Point{ column, key, static_cast<int>(blockIdx.y) }, key < details.seqK);
            uint4& output = *reinterpret_cast<uint4*>(to + ProductTile::swizzled(r, column * 2));
            if constexpr (Value::BYTES > 0) {
                const void* const values = __cvta_shared_to_generic(valuesOf<OPERAND>(shared, tile));
                output = StageIOp::Operation::exec(input, static_cast<const typename Value::type*>(values)[r]);
            } else {
                output = input | stage;
            }
        }
    }

    // V turned: a row for every column of V, with the bytes of its keys side by side
    // The 32 keys of an A and a B fragment can come in any order, if it is the same in both. A lane has the scores of the
    // keys 2t and 2t + 1 (t = laneId % 4) of every 8, and the 4 bytes of a register of its A are the keys at the positions
    // 4t ... 4t + 3 of 16. So the position 4t + r takes the key 2t + r % 2 + 8 (r / 2), as in FlashAttentionMmaDPP.
    // A thread turns 4 x 4 bytes at a time: the bytes of 4 columns for the 4 keys of a register. The 32 threads of a warp take
    // 64 keys and 8 columns at a time, so that they read, and write, 32 different banks of shared memory with lines of 128
    // bytes. This moves bytes and changes no value.
    FK_DEVICE_STATIC void turnV(const uint32_t shared, const int tile) {
        using namespace attention_wgmma_detail;
        const char* const from = static_cast<const char*>(__cvta_shared_to_generic(tileOf(shared, V, tile)));
        char* const to = static_cast<char*>(__cvta_shared_to_generic(preparedTile(shared, V, tile)));
        const int lane = threadIdx.x % 32;
        const int t = lane % 4, keys16 = lane / 4 % 4;
        constexpr int STEPS = (TILE_KV / 64) * (HEAD_DIM / 32) * 4;
        for (int step = threadIdx.x / 32; step < STEPS; step += WARPS) {
            const int block16 = step / (STEPS / (TILE_KV / 64)) * 4 + keys16;           // the 16 keys
            const int columns8 = keys16 ^ (step % 4);                                   // the 8 columns of 32
            const int column = (step / 4 % (HEAD_DIM / 32)) * 32 + (columns8 % 2) * 16 + (columns8 / 2) * 8 + (lane / 16) * 4;
            uint32_t w[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int key = block16 * 16 + 2 * t + r % 2 + 8 * (r / 2);
                w[r] = *reinterpret_cast<const uint32_t*>(from + KVTile::swizzled(key, column));
            }
            const uint32_t low[2] = { selectBytes<0x5140>(w[0], w[1]), selectBytes<0x5140>(w[2], w[3]) };
            const uint32_t high[2] = { selectBytes<0x7362>(w[0], w[1]), selectBytes<0x7362>(w[2], w[3]) };
            const uint32_t turned[4] = { selectBytes<0x5410>(low[0], low[1]), selectBytes<0x7632>(low[0], low[1]),
                                         selectBytes<0x5410>(high[0], high[1]), selectBytes<0x7632>(high[0], high[1]) };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                *reinterpret_cast<uint32_t*>(to + TurnedTile::swizzled(column + c, block16 * 16 + 4 * t)) = turned[c];
            }
        }
    }

    // ---- The products of a tile, DEPTH elements after DEPTH elements
    // S = Q K^T
    template <typename Product>
    FK_DEVICE_STATIC void multiplyQK(const Product& qk, float (&s)[TILE_KV / 2], const uint32_t shared, const int tile) {
        const int row = threadIdx.x / 128 * GROUP_ROWS;
        #pragma unroll
        for (int j = 0; j < HEAD_DIM / DEPTH; ++j) {
            static_cast<void>(WgmmaOperands{ s, nullptr, QTile::columns(shared, row, j * 32),
                                             ProductTile::columns(productTile<K>(shared, tile), 0, j * 32), TILE_KV, false,
                                             j > 0 } | qk);
        }
    }
    // O = P V + O
    template <typename Product>
    FK_DEVICE_STATIC void multiplyPV(const Product& pv, float (&o)[HEAD_DIM / 2], const uint32_t (&p)[TILE_KV / DEPTH][4],
                                     const uint32_t shared, const int tile) {
        #pragma unroll
        for (int j = 0; j < TILE_KV / DEPTH; ++j) {
            const uint64_t v = TURN_V ? TurnedTile::columns(productTile<V>(shared, tile), 0, j * 32)
                                      : ProductTile::rows(productTile<V>(shared, tile), j * DEPTH);
            static_cast<void>(WgmmaOperands{ o, p[j], 0, v, HEAD_DIM, !TURN_V, true } | pv);
        }
    }
    // Until the products can read a tile of K or V
    template <Operand OPERAND>
    FK_DEVICE_STATIC void waitForTile(const uint32_t shared, const int tile) {
        using namespace attention_wgmma_detail;
        if constexpr (PREPARED<OPERAND>) {
            waitFor(barrierOfPrepared(shared, OPERAND, tile), tile / 2);
        } else {
            waitFor<(CLUSTER > 1)>(barrierOf(shared, OPERAND, tile), tile / LOADS);
        }
    }
    // The products of this warp have finished with a tile
    template <Operand OPERAND>
    FK_DEVICE_STATIC void finish(const FlashAttentionWgmmaKernelDetails& details, const uint32_t shared, const int tile,
                                 const int tiles) {
        if constexpr (PREPARED<OPERAND>) {
            if (tile + 2 >= tiles) return;
            __syncwarp();
            if (threadIdx.x % 32 == 0) attention_wgmma_detail::arriveAt(barrierOfFree(shared, OPERAND, tile));
        } else {
            release(details, shared, OPERAND, tile, tiles);
        }
    }

    // ---- The softmax of a tile, for the two rows of this thread
    struct Rows {
        float max[2];
        float sum[2];
        float correction[2];     // for the output of the tiles before
        bool rescale;
    };
    /* The scores s of a tile become its probabilities, not packed: P of the tile before is still an operand. EDGE: the tile
     * crosses the shape for a row of the warp, and the DPP says which positions are outside: a key past the end or, causal,
     * past the row. */
    template <bool EDGE>
    FK_DEVICE_STATIC void softmaxTile(float (&s)[TILE_KV / 2], Rows& rows, const FlashAttentionMmaDetails& details,
                                      const Softmax& softmax, const int firstRowOfWarp, const int firstKey) {
        const auto start = NullType{} | get<SM::INIT>(softmax);
        const auto& maxOp = get<SM::MAX>(softmax);
        const auto& sumOp = get<SM::SUM>(softmax);
        const int lane = threadIdx.x % 32;
        const int row[2] = { firstRowOfWarp + lane / 4, firstRowOfWarp + lane / 4 + 8 };
        [[maybe_unused]] const int end[2] = { details.causal ? ::min(details.seqK, row[0] + 1) : details.seqK,
                                              details.causal ? ::min(details.seqK, row[1] + 1) : details.seqK };
        float tileMax[2] = { get<3>(start), get<3>(start) };
        #pragma unroll
        for (int f = 0; f < TILE_KV / 8; ++f) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int half = e / 2, key = firstKey + f * 8 + (lane % 4) * 2 + e % 2;
                float& score = s[f * 4 + e];
                if constexpr (EDGE) {
                    score = make_tuple(score, row[half], key, key >= end[half]) | get<SM::SCORE_EDGE>(softmax);
                } else {
                    score = make_tuple(score, row[half], key) | get<SM::SCORE>(softmax);
                }
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                tileMax[half] = make_tuple(tileMax[half], make_tuple(s[f * 4 + 2 * half], s[f * 4 + 2 * half + 1]) | maxOp) |
                                maxOp;
            }
        }
        float tileSum[2] = { get<2>(start), get<2>(start) };
        float newMax[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float m = tileMax[half];
            m = make_tuple(m, __shfl_xor_sync(0xffffffffu, m, 1)) | maxOp;
            m = make_tuple(m, __shfl_xor_sync(0xffffffffu, m, 2)) | maxOp;
            newMax[half] = make_tuple(m, rows.max[half]) | get<SM::ROW_MAX>(softmax);
            rows.correction[half] = make_tuple(rows.max[half], newMax[half]) | get<SM::CORRECTION>(softmax);
        }
        rows.rescale = (make_tuple(rows.max[0], newMax[0]) | get<SM::RESCALE_NEEDED>(softmax)) ||
                       (make_tuple(rows.max[1], newMax[1]) | get<SM::RESCALE_NEEDED>(softmax));
        rows.max[0] = newMax[0];
        rows.max[1] = newMax[1];
        #pragma unroll
        for (int f = 0; f < TILE_KV / 8; ++f) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float& score = s[f * 4 + e];
                if constexpr (EDGE) {
                    score = make_tuple(score, newMax[e / 2]) | get<SM::PROBABILITY_EDGE>(softmax);
                } else {
                    score = make_tuple(score, newMax[e / 2]) | get<SM::PROBABILITY>(softmax);
                }
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                tileSum[half] = make_tuple(tileSum[half], make_tuple(s[f * 4 + 2 * half], s[f * 4 + 2 * half + 1]) | sumOp) |
                                sumOp;
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float l = tileSum[half];
            l = make_tuple(l, __shfl_xor_sync(0xffffffffu, l, 1)) | sumOp;
            l = make_tuple(l, __shfl_xor_sync(0xffffffffu, l, 2)) | sumOp;
            rows.sum[half] = make_tuple(make_tuple(rows.sum[half], rows.correction[half]) | get<SM::RESCALE>(softmax), l) |
                             sumOp;
        }
    }
    FK_DEVICE_STATIC void softmaxOf(float (&s)[TILE_KV / 2], Rows& rows, const FlashAttentionMmaDetails& details,
                                    const Softmax& softmax, const int firstRowOfWarp, const int tile) {
        const int firstKey = tile * TILE_KV;
        const bool inside = firstKey + TILE_KV <= details.seqK &&
                            (!details.causal || firstKey + TILE_KV - 1 <= firstRowOfWarp);
        if (inside) {
            softmaxTile<false>(s, rows, details, softmax, firstRowOfWarp, firstKey);
        } else {
            softmaxTile<true>(s, rows, details, softmax, firstRowOfWarp, firstKey);
        }
    }
    // The probabilities as the A of P V. DEPTH 32: a register has two keys of a score fragment and two of the next one, all of
    // this lane (see turnV)
    FK_DEVICE_STATIC void pack(const float (&s)[TILE_KV / 2], uint32_t (&p)[TILE_KV / DEPTH][4], const Softmax& softmax) {
        #pragma unroll
        for (int j = 0; j < TILE_KV / DEPTH; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int half = i % 2;
                if constexpr (DEPTH == 16) {
                    const float* const e = s + (2 * j + i / 2) * 4 + 2 * half;
                    p[j][i] = make_tuple(e[0], e[1]) | get<SM::PACK>(softmax);
                } else {
                    const float* const e = s + (4 * j + 2 * (i / 2)) * 4 + 2 * half;
                    p[j][i] = make_tuple(e[0], e[1], e[4], e[5]) | get<SM::PACK>(softmax);
                }
            }
        }
    }
    // The output of the tiles before, from the old maximum of its row to the new one
    FK_DEVICE_STATIC void rescaleOutput(float (&o)[HEAD_DIM / 2], const Rows& rows, const Softmax& softmax) {
        if (rows.rescale) {
            #pragma unroll
            for (int i = 0; i < HEAD_DIM / 2; ++i) {
                o[i] = make_tuple(o[i], rows.correction[i / 2 % 2]) | get<SM::RESCALE>(softmax);
            }
        }
    }
    // The output: the factor of each row from its sum (once per row), every value with it through the FINAL IOp (the epilogue
    // fused after it), then each pair of adjacent columns (2x, 2x + 1) of a row through the output IOp at Point{x, row, plane}
    FK_DEVICE_STATIC void writeOutput(const float (&o)[HEAD_DIM / 2], const Rows& rows, const FlashAttentionMmaDetails& details,
                                      const Softmax& softmax, const OutputIOp& output, const int firstRowOfWarp) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = firstRowOfWarp + lane / 4 + 8 * half;
            if (row < details.seqQ) {
                const float factor = rows.sum[half] | get<SM::NORMALIZER>(softmax);
                #pragma unroll
                for (int f = 0; f < HEAD_DIM / 8; ++f) {
                    const float* const e = o + f * 4 + 2 * half;
                    OutputIOp::Operation::exec(Point{ f * 4 + lane % 4, row, static_cast<int>(blockIdx.y) },
                                               make_float2(make_tuple(e[0], factor) | get<SM::FINAL>(softmax),
                                                           make_tuple(e[1], factor) | get<SM::FINAL>(softmax)),
                                               output);
                }
            }
        }
    }

public:
    /* One thread. Every warpgroup goes through the tiles of keys at its own pace. The order of its asynchronous work:
     *   start     S of tile 0; its softmax
     *   tile i    a. start S of tile i + 1, then P V of tile i: two groups of products
     *             b. wait for the first group; K of tile i + 1 is free
     *             c. the softmax of tile i + 1, while P V runs. Then a part of the tiles that have to be prepared: V of tile
     *                i + 1 and, with STAGE_KV, K of tile i + 2
     *             d. wait for the second group; V of tile i is free
     *             e. the output rescaled, if a maximum changed; P of tile i + 1 packed
     *   end       P V of the last tile; the output normalised and written. A block of a cluster ends when the other one has all
     *             its tiles too */
    static __device__ void exec(const FlashAttentionWgmmaKernelDetails& details, const QIOp&, const KIOp&, const VIOp&,
                                const Stages& stages, const Products& products, const Softmax& softmax, const OutputIOp& output) {
#if defined(__CUDA_ARCH__)
        static_assert(sizeof(Products) == 0 || __CUDA_ARCH__ >= 900,
                      "FlashAttentionWgmmaDPP needs the loads and the barriers of compute capability 9.0 or later (sm_90)");
#endif
        using namespace attention_wgmma_detail;
        extern __shared__ __align__(1024) char wgmmaAttentionShared[];   // the swizzle repeats every 1024 bytes
        const FlashAttentionMmaDetails& attention = details.attention;
        const int block = blockIdx.x;
        const int tiles = tilesOf(attention, block);
        if constexpr (CLUSTER > 1) {
            if (tiles == 0) return;   // the cluster barrier does not wait for threads that have ended
        }
        const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(wgmmaAttentionShared));
        const int firstRow = firstRowOf(attention, block);
        const int firstRowOfWarp = firstRow + static_cast<int>(threadIdx.x) / 32 * WARP_ROWS;
        const auto& qk = get<FlashAttentionMmaProducts::QK>(products);
        const auto& pv = get<FlashAttentionMmaProducts::PV>(products);
        auto machine = std::decay_t<decltype(qk)>::Operation::machine(qk);

        start(details, shared, firstRow, tiles);

        const auto init = NullType{} | get<SM::INIT>(softmax);
        float s[TILE_KV / 2];                  // the scores of a tile, then its probabilities
        uint32_t p[TILE_KV / DEPTH][4];        // the probabilities packed
        float o[HEAD_DIM / 2];
        #pragma unroll
        for (int i = 0; i < HEAD_DIM / 2; ++i) o[i] = get<1>(init);
        Rows rows{ { get<3>(init), get<3>(init) }, { get<2>(init), get<2>(init) }, {}, false };

        if constexpr (STAGE_KV) {
            copyValues<K>(attention, stages, shared, 0);
            copyValues<V>(attention, stages, shared, 0);
            prepare<K>(details, stages, shared, 0, tiles);
        }
        waitFor(barrierOfQ(shared), 0);
        waitForTile<K>(shared, 0);
        machine.fence();
        multiplyQK(qk, s, shared, 0);
        machine.commit();
        if constexpr (STAGE_KV) {
            if (tiles > 1) prepare<K>(details, stages, shared, 1, tiles);
        }
        if constexpr (PREPARED<V>) prepare<V>(details, stages, shared, 0, tiles);
        machine.template wait<0>();
        machine.registers(s);
        finish<K>(details, shared, 0, tiles);
        softmaxOf(s, rows, attention, softmax, firstRowOfWarp, 0);
        pack(s, p, softmax);

        for (int i = 0; i + 1 < tiles; ++i) {
            waitForTile<K>(shared, i + 1);
            machine.registers(p);
            machine.registers(o);
            machine.fence();
            multiplyQK(qk, s, shared, i + 1);
            machine.commit();
            waitForTile<V>(shared, i);
            machine.fence();
            multiplyPV(pv, o, p, shared, i);
            machine.commit();

            machine.template wait<1>();
            machine.registers(s);
            finish<K>(details, shared, i + 1, tiles);
            softmaxOf(s, rows, attention, softmax, firstRowOfWarp, i + 1);
            if constexpr (STAGE_KV) {
                if (i + 2 < tiles) prepare<K>(details, stages, shared, i + 2, tiles);
            }
            if constexpr (PREPARED<V>) prepare<V>(details, stages, shared, i + 1, tiles);

            machine.template wait<0>();
            machine.registers(o);
            machine.registers(p);
            finish<V>(details, shared, i, tiles);
            rescaleOutput(o, rows, softmax);
            machine.registers(s);   // pack() depends on s only: without this nothing would keep it behind the wait
            pack(s, p, softmax);
        }

        waitForTile<V>(shared, tiles - 1);
        if constexpr (CLUSTER > 1) arriveInCluster();
        machine.registers(p);
        machine.registers(o);
        machine.fence();
        multiplyPV(pv, o, p, shared, tiles - 1);
        machine.commit();
        machine.template wait<0>();
        machine.registers(o);
        machine.registers(p);
        writeOutput(o, rows, attention, softmax, output, firstRowOfWarp);
        if constexpr (CLUSTER > 1) waitForCluster();
    }
};

namespace attention_wgmma_detail {
// The function of the driver that makes a tensor map, found at run time: a program that uses the DPP links nothing for it
inline decltype(&cuTensorMapEncodeTiled) encodeTiled() {
    static const auto function = [] {
        void* address = nullptr;
        cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
        gpuErrchk(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &address, 12000, cudaEnableDefault, &found));
        if (found != cudaDriverEntryPointSuccess || address == nullptr) {
            throw std::runtime_error("FlashAttentionWgmmaDPP: this driver has no cuTensorMapEncodeTiled");
        }
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(address);
    }();
    return function;
}

/* The tensor map of the tiles of a read of (batchHeads, seq, HEAD_DIM) contiguous elements: boxes of a line of the tile in
 * shared memory (at most 128 bytes of a row) x the rows of the tile, with the swizzle of Tile. The rows of a box past the end
 * of the sequence are zeros. */
template <typename Tile, int HEAD_DIM, typename ReadIOp>
inline CUtensorMap tensorMapOf(const ReadIOp& read, const int batchHeads, const int seq) {
    using T = typename ReadIOp::Operation::ReadDataType;
    static_assert(Tile::ROW_B == HEAD_DIM * sizeof(T), "tensorMapOf: the tile is not one of this read");
    const cuuint64_t dims[3] = { static_cast<cuuint64_t>(HEAD_DIM), static_cast<cuuint64_t>(seq),
                                 static_cast<cuuint64_t>(batchHeads) };
    const cuuint64_t strides[2] = { static_cast<cuuint64_t>(Tile::ROW_B), static_cast<cuuint64_t>(Tile::ROW_B) * seq };
    const cuuint32_t box[3] = { static_cast<cuuint32_t>(Tile::LINE_B / sizeof(T)), static_cast<cuuint32_t>(Tile::ROWS), 1 };
    const cuuint32_t steps[3] = { 1, 1, 1 };
    CUtensorMap map;
    const CUresult result = encodeTiled()(
        &map, sizeof(T) == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_UINT16, 3,
        const_cast<void*>(static_cast<const void*>(read.params.data)), dims, strides, box, steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        Tile::LINE_B == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    executor_detail::requireArguments(result == CUDA_SUCCESS, "FlashAttentionWgmmaDPP",
        "the driver makes no tensor map for a read: its address must be a multiple of 16 bytes, on a GPU of compute "
        "capability 9.0 or later");
    return map;
}
} // namespace attention_wgmma_detail

/* The executor of the full FlashAttentionWgmmaDPP, one kernel. The IOps are checked at compile time
 * (attention_wgmma_detail::iopsAreValid, reportIOps). A read that is not (batchHeads, seq, HEAD_DIM) and contiguous, an output
 * with fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows and planes, a block-sparse mask, a split workspace or an empty
 * sequence throw std::invalid_argument. */
template <int HEAD_DIM, int CLUSTER, typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products,
          typename Softmax, typename OutputIOp, int TILE_ROWS, int TILE_KEYS>
struct Executor<FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                       OutputIOp, TILE_ROWS, TILE_KEYS>> {
private:
    using DPP = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                       OutputIOp, TILE_ROWS, TILE_KEYS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        if constexpr (attention_wgmma_detail::iopsAreValid<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>) {
            constexpr const char* NAME = "FlashAttentionWgmmaDPP";
            executor_detail::requireArguments(details.sparse.mask == nullptr, NAME, "it has no block sparsity");
            executor_detail::requireArguments(details.partial == nullptr && details.splits == 1, NAME,
                "the details have a split workspace: it is FlashAttentionMmaSplitKVDPP's");
            executor_detail::requireArguments(details.batchHeads > 0 && details.seqQ > 0 && details.seqK > 0, NAME,
                "batchHeads, seqQ and seqK must be at least 1");
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(q, details.batchHeads, details.seqQ, NAME);
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(k, details.batchHeads, details.seqK, NAME);
            attention_mma_detail::checkCopiedRead<HEAD_DIM>(v, details.batchHeads, details.seqK, NAME);
            const Point origin{ 0, 0, 0 };
            executor_detail::requireArguments(
                OutputIOp::Operation::num_elems_x(origin, output) >= static_cast<uint>(HEAD_DIM / 2) &&
                OutputIOp::Operation::num_elems_y(origin, output) >= static_cast<uint>(details.seqQ) &&
                OutputIOp::Operation::num_elems_z(origin, output) >= static_cast<uint>(details.batchHeads),
                NAME, "the output has fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows and planes");
            // The kernel of a call without the last two numbers is the one of the call that says them
            using Kernel = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products,
                                                  Softmax, OutputIOp, DPP::TILE_Q, DPP::TILE_KV>;
            const FlashAttentionWgmmaKernelDetails kernelDetails{
                details,
                attention_wgmma_detail::tensorMapOf<typename Kernel::QTile, HEAD_DIM>(q, details.batchHeads, details.seqQ),
                attention_wgmma_detail::tensorMapOf<typename Kernel::KVTile, HEAD_DIM>(k, details.batchHeads, details.seqK),
                attention_wgmma_detail::tensorMapOf<typename Kernel::KVTile, HEAD_DIM>(v, details.batchHeads, details.seqK)
            };
            // The x of the grid is a multiple of the cluster
            const int blocks = (Kernel::blocksWithRows(details) + CLUSTER - 1) / CLUSTER * CLUSTER;
            const dim3 grid(blocks, details.batchHeads, 1);
            const dim3 block(Kernel::THREADS, 1, 1);
            attention_mma_detail::setDynamicSharedMemory<Kernel>(typename Kernel::KernelArguments{});
            // Once per kernel: the registers of the compiler decide it, and an epilogue can add some
            static const bool fits = attention_mma_detail::blocksPerMultiprocessor<Kernel>(typename Kernel::KernelArguments{}) > 0;
            if (!fits) {
                throw std::runtime_error("FlashAttentionWgmmaDPP: no block of this kernel fits on a multiprocessor of this GPU: it "
                                         "needs too many registers or too much shared memory. Name the full type with a smaller "
                                         "TILE_ROWS or TILE_KEYS");
            }
            if constexpr (CLUSTER == 1) {
                launchDPP_Kernel<Kernel><<<grid, block, Kernel::SMEM_BYTES, stream.getCUDAStream()>>>(
                    kernelDetails, q, k, v, stages, products, softmax, output);
            } else {
                cudaLaunchAttribute cluster{};
                cluster.id = cudaLaunchAttributeClusterDimension;
                cluster.val.clusterDim.x = CLUSTER;
                cluster.val.clusterDim.y = 1;
                cluster.val.clusterDim.z = 1;
                cudaLaunchConfig_t config{};
                config.gridDim = grid;
                config.blockDim = block;
                config.dynamicSmemBytes = Kernel::SMEM_BYTES;
                config.stream = stream.getCUDAStream();
                config.attrs = &cluster;
                config.numAttrs = 1;
                gpuErrchk(cudaLaunchKernelEx(&config,
                                             attention_mma_detail::kernelOf<Kernel>(typename Kernel::KernelArguments{}),
                                             kernelDetails, q, k, v, stages, products, softmax, output));
            }
            gpuErrchk(cudaGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_wgmma_detail::reportIOps<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;
        }
    }
};

/* The short FlashAttentionWgmmaDPP: its executor calls the one of the full type of the IOps it receives. */
template <int HEAD_DIM, int CLUSTER, int TILE_ROWS, int TILE_KEYS>
struct FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, void, void, void, void, void, void, void, TILE_ROWS,
                              TILE_KEYS> {
private:
    using SelfType = FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, void, void, void, void, void, void, void,
                                            TILE_ROWS, TILE_KEYS>;
public:
    FK_STATIC_STRUCT(FlashAttentionWgmmaDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
};
template <int HEAD_DIM, int CLUSTER, int TILE_ROWS, int TILE_KEYS>
struct Executor<FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, void, void, void, void, void, void, void,
                                       TILE_ROWS, TILE_KEYS>> {
private:
    using SelfType = Executor<FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, void, void, void, void, void,
                                                     void, void, TILE_ROWS, TILE_KEYS>>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
              typename OutputIOp>
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        Executor<FlashAttentionWgmmaDPP<ParArch::GPU_NVIDIA, HEAD_DIM, CLUSTER, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                        OutputIOp, TILE_ROWS, TILE_KEYS>>::executeOperations(
            stream, details, q, k, v, stages, products, softmax, output);
    }
};

} // namespace fk

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE

#endif // FK_ATTENTION_FLASH_ATTENTION_WGMMA_H
