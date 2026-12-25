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

#ifndef FK_ATTENTION_FLASH_ATTENTION_TMEM_H
#define FK_ATTENTION_FLASH_ATTENTION_TMEM_H

/* FlashAttentionTmemDPP: the attention of FlashAttentionMmaDPP on the tensor cores that leave their results in tensor
 * memory (tcgen05.mma: sm_100a, sm_103a, sm_110a and their families).
 *
 *   executeOperations<FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM>>(
 *       stream, details, qRead, kRead, vRead, stages, products, softmax, output)
 *
 * The call is the one of the short FlashAttentionMmaDPP, with the same details, reads, softmax and output
 * (flash_attention_mma.h describes them). Only the type and the products are others: make_tuple(MmaTmemE4m3::build(),
 * MmaTmemE4m3::build()) for Q, K and V in e4m3, MmaTmemBf16 for bf16. HEAD_DIM is 64 or 128.
 *
 * As the other DPPs, it does not operate on the data (Oscar's decision of 2026-12-05): every value it computes or
 * converts comes from an IOp it receives. It keeps the thread organisation: the grid, the tiles, the layout of shared
 * and tensor memory, the copies between the memories, the descriptors, the order of the asynchronous work, the tiles of
 * the causal triangle, and which positions of a tile are outside the shape.
 *
 * What is different from FlashAttentionMmaDPP:
 * - A product takes ADDRESSES (TmemOperands), not registers: one thread starts the product of whole tiles, the tensor
 *   cores read them from shared or tensor memory and leave D in tensor memory. So a product belongs to a machine: the
 *   memories its addresses are in, and the instructions that order the work on them. The product names it:
 *   Operation::machine(iop) gives the object that the DPP asks for everything it does besides the IOps (TmemMachine has
 *   the list of the functions). Both products have the same machine. With other products, and their machine, the same
 *   exec runs elsewhere: the unit tests run it on the CPU.
 * - One block has 128 threads and one tile of 128 queries; a tile of K and V has 128 keys, or 64 (TILE_KEYS). Thread t
 *   computes the row of query t: tcgen05.ld gives it complete, so there are no exchanges between lanes.
 * - The first product of a tile is D = A B: the products need no start value, and get<0> and get<1> of the INIT IOp are
 *   not used.
 * - The stages are NoStage: the bytes of Q, K and V are copied (AttentionStaging::COPY), so the reads are
 *   PerThreadRead<ND::_3D, T> with a T of 32 / DEPTH bytes.
 * - No block sparsity and no split of the KV range: details that have one of them throw std::invalid_argument.
 * - The IOps that work on the values of a row can take two neighbours at once, a float2, in the place of one value. The
 *   DPP reads that from their InputType, and hands over one value or two. It is so for seven IOps of the softmax, all of
 *   them for one value or all of them for pairs: INIT, PROBABILITY, PROBABILITY_EDGE, SUM, RESCALE, NORMALIZER and FINAL
 *   (attention_operations.h has the pair forms, AttentionInitPair to InvSumPair). sm_100 and sm_103 have fp32 instructions
 *   for pairs, and the compiler does not find them by itself.
 * - products can have a third IOp, Tuple<float, float> -> float, or for pairs Tuple<float2, float2> -> float2. Without it
 *   the tensor cores add the products of all the tiles, D = P V + D. With it every tile is D = P V, and the IOp adds it to
 *   the output: for tensor cores that keep fewer bits of D than the sum needs.
 *
 * The tiles of a causal call that are completely above the diagonal are not executed: a block runs the tiles of keys up to
 * the one of its last query. Only the tiles from the key of its first query on can cross the diagonal, and only the last
 * tile the end of the keys. A warp takes such a tile in parts of 32 keys (softmaxEdgeTile): SCORE_EDGE and PROBABILITY_EDGE
 * are for the part that the diagonal or the end crosses, and for the ones after it. S is not read for these last ones, and
 * SCORE_EDGE gets a product of 0.
 *
 * Tensor memory (columns of 128 lanes x 32 bits): the scores S of a tile, a column per key; the probabilities P over the
 * first of them, 4 (DEPTH 32) or 2 (DEPTH 16) in a column; the output O, HEAD_DIM columns; with a third product, HEAD_DIM
 * more. Shared memory: Q, and two buffers of K and V.
 *
 * TILE_KEYS: the keys of a tile of K and V, 128 or 64. Without it (0) flashAttentionTmemTileKeys chooses, from the DEPTH of
 * the products and HEAD_DIM. Tiles of 64 keys need less shared memory, so that more blocks fit on an SM (bf16 with HEAD_DIM
 * 128: 96 KB for a block instead of 160 KB), but twice as many waits and barriers.
 *
 * SCORE_COLUMNS: the columns of S that a thread holds in registers at a time. Without it (0) they are all the columns of a
 * tile, and a thread reads S once. With fewer, 32 or 64, it reads S twice, first for the maximum of the row and then for the
 * probabilities, and writes the P of each part over columns it has read already. A tile with keys outside the shape is
 * always read once. */

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>

#if (defined(__NVCC__) || CLANG_HOST_DEVICE)

#include <cuda_bf16.h>
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

// The device passes that have tcgen05: the targets of one architecture (a) or of a family (f) of these GPUs. A generic pass
// (sm_103) does not have it.
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#if __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030 || __CUDA_ARCH__ == 1100
#define FK_HAS_TCGEN05
#endif
#endif

namespace fk {

// ---- The products on tensor memory, and their machine ----------------------------------------------------------------

/* The operands of a product on tensor memory, D = A B or D = A B + D, with D of m x n fp32, A of m x k and B of k x n. The k
 * is the DEPTH of the operation: 32 elements of 1 byte or 16 of 2 bytes. Addresses in tensor memory are lane << 16 | column;
 * descriptors are the 64-bit ones of shared memory (PTX ISA, "Shared memory descriptor"). */
struct TmemOperands {
    uint32_t d;             // D in tensor memory: a lane per row, a column per element
    uint64_t a;             // A: a descriptor of m rows of k elements, or, with aInTensorMemory, an address in tensor
                            // memory, a lane per row and k elements packed in 8 columns
    uint64_t b;             // B: a descriptor of n rows of k elements or, with transposeB, of k rows of n elements
    int m;
    int n;
    bool aInTensorMemory;
    bool transposeB;
    bool accumulate;        // D = A B + D
};

/* The machine of tcgen05.mma, and the functions that the machine of any product has for FlashAttentionTmemDPP
 * (attention_tmem_detail::MachineCheck looks for them). "Asynchronous" work is complete only after its wait function.
 *
 *   thread(), blockX(), blockY(), gridX()    the thread in its block, the block in the grid, the blocks of the grid
 *   issues()                                 whether this thread executes the products, their commit and the fence before
 *                                            them: one thread, always the same one. All the threads of the block ask
 *   sharedMemory()                           the address of the shared memory of the block, as the descriptors have it
 *   barrier()                                all the threads of the block
 *   anyOfWarp(x)                             whether x is true in a thread of the warp
 *   copy(to, from, inside)                   16 bytes from global memory to shared memory, or 16 zeros; asynchronous
 *   waitCopies()                             for the copies of this thread
 *   fenceProxies()                           what this thread copied before it can be read by the products after it, and
 *                                            what the products read before it can be overwritten by the copies after it
 *   allocate(at, columns)                    tensor memory for the block, once, by the 32 threads of one warp; its address
 *                                            goes to shared memory (at)
 *   tensorMemory(at)                         that address, for any thread after a barrier
 *   release(address, columns)                by the 32 threads of one warp
 *   load(r, from), waitLoads()               the columns from ... from + N - 1 of the lane of this thread in r[0 ... N - 1];
 *                                            from has the first lane of the warp; asynchronous
 *   store(to, r), waitStores()               the same in the other direction. The 32 threads of a warp execute the same
 *                                            loads, stores and waits, with the same addresses (9.7.18.8.3 to 9.7.18.8.5)
 *   startPhases(at)                          the counter of the commits, in 8 bytes of shared memory; by one thread
 *   commit(at)                               marks the end of the products of a phase; asynchronous, as the products
 *   waitProducts(at, phase)                  for all the products before the commit number phase (0, 1, ...). Every thread
 *                                            waits for a phase before the products of the next one start
 *   fenceBeforeBarrier()                     the loads and stores of this thread before it, which it has waited for, are
 *                                            ordered before the products and the release of other threads after a barrier
 *   fenceAfterBarrier()                      the other half, in the threads that start the products or release
 *
 * The comments name the sections of the PTX ISA 9.5 that say why the instructions are enough. */
struct TmemMachine {
    __device__ __forceinline__ int thread() const { return static_cast<int>(threadIdx.x); }
    __device__ __forceinline__ int blockX() const { return static_cast<int>(blockIdx.x); }
    __device__ __forceinline__ int blockY() const { return static_cast<int>(blockIdx.y); }
    __device__ __forceinline__ int gridX() const { return static_cast<int>(gridDim.x); }
    // One thread executes tcgen05.mma and tcgen05.commit (9.7.18.5). elect.sync (9.7.15.15) chooses it in the first warp:
    // the compiler knows then that it is only one, and makes no loop over the threads around every product
    __device__ __forceinline__ bool issues() const {
        if (threadIdx.x >= 32) return false;
        uint32_t elected;
        asm volatile("{\n"
                     "    .reg .pred elected;\n"
                     "    elect.sync _|elected, 0xffffffff;\n"
                     "    selp.b32 %0, 1, 0, elected;\n"
                     "}"
                     : "=r"(elected));
        return elected != 0;
    }
    __device__ __forceinline__ uint32_t sharedMemory() const {
        extern __shared__ __align__(1024) char tmemAttentionShared[];   // the swizzle repeats every 1024 bytes
        return static_cast<uint32_t>(__cvta_generic_to_shared(tmemAttentionShared));
    }
    __device__ __forceinline__ void barrier() const { __syncthreads(); }
    __device__ __forceinline__ bool anyOfWarp(const bool x) const { return __any_sync(0xffffffffu, x) != 0; }

    __device__ __forceinline__ void copy(const uint32_t to, const void* from, const bool inside) const {
        attention_mma_detail::cp_async_16(to, from, inside ? 16 : 0);
    }
    __device__ __forceinline__ void waitCopies() const { asm volatile("cp.async.wait_all;" ::: "memory"); }
    // cp.async writes shared memory through the generic proxy and tcgen05.mma reads it through the async proxy
    // (9.7.18.6.5). The fence is bi-directional and acts within a thread, so it goes between the wait and the barrier, or
    // between the wait for the products and the copies
    __device__ __forceinline__ void fenceProxies() const {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    // The block allocates only once, so it gives up the right to allocate, which other blocks may wait for (9.7.18.7.1)
    __device__ __forceinline__ void allocate(const uint32_t at, const int columns) const {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(at), "r"(columns) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __device__ __forceinline__ uint32_t tensorMemory(const uint32_t at) const {
        uint32_t address;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(address) : "r"(at) : "memory");
        return address;
    }
    __device__ __forceinline__ void release(const uint32_t address, const int columns) const {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(address), "r"(columns) : "memory");
    }

    // Shape 32x32b: every thread of the warp has one lane, column after column (9.7.18.2.3.1.1). A load after a store, a
    // store after a load and a store after a store of the same warp are pipelined: they need no wait between them
    // (9.7.18.6.2)
    template <int N>
    __device__ __forceinline__ void load(float (&r)[N], const uint32_t from) const {
        static_assert(N % 16 == 0, "TmemMachine: 16 columns, or a multiple of them");
        #pragma unroll
        for (int c = 0; c < N; c += 16) {
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
                         "%12, %13, %14, %15}, [%16];"
                         : "=f"(r[c]), "=f"(r[c + 1]), "=f"(r[c + 2]), "=f"(r[c + 3]), "=f"(r[c + 4]), "=f"(r[c + 5]),
                           "=f"(r[c + 6]), "=f"(r[c + 7]), "=f"(r[c + 8]), "=f"(r[c + 9]), "=f"(r[c + 10]),
                           "=f"(r[c + 11]), "=f"(r[c + 12]), "=f"(r[c + 13]), "=f"(r[c + 14]), "=f"(r[c + 15])
                         : "r"(from + c));
        }
    }
    __device__ __forceinline__ void waitLoads() const { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
    __device__ __forceinline__ void store16(const uint32_t to, const uint32_t* r) const {
        asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
                     "%13, %14, %15, %16};"
                     :: "r"(to), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                        "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
                     : "memory");
    }
    template <int N>
    __device__ __forceinline__ void store(const uint32_t to, const uint32_t (&r)[N]) const {
        static_assert(N == 8 || N % 16 == 0, "TmemMachine: 8 or 16 columns, or a multiple of 16");
        if constexpr (N == 8) {
            asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                         :: "r"(to), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]),
                            "r"(r[7])
                         : "memory");
        } else {
            #pragma unroll
            for (int c = 0; c < N; c += 16) store16(to + c, r + c);
        }
    }
    template <int N>
    __device__ __forceinline__ void store(const uint32_t to, const float (&r)[N]) const {
        uint32_t bits[N];
        #pragma unroll
        for (int c = 0; c < N; ++c) bits[c] = __float_as_uint(r[c]);
        store(to, bits);
    }
    __device__ __forceinline__ void waitStores() const { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

    // An mbarrier with one arrival per phase, the one of tcgen05.commit when the products before it are complete
    // (9.7.18.6.2.1.1). It has 8 bytes and the generic proxy
    __device__ __forceinline__ void startPhases(const uint32_t at) const {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(at) : "memory");
    }
    __device__ __forceinline__ void commit(const uint32_t at) const {
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(at) : "memory");
    }
    __device__ __forceinline__ void waitProducts(const uint32_t at, const int phase) const {
        uint32_t complete;
        do {
            asm volatile("{\n"
                         "    .reg .pred complete;\n"
                         "    mbarrier.try_wait.parity.shared::cta.b64 complete, [%1], %2;\n"
                         "    selp.b32 %0, 1, 0, complete;\n"
                         "}"
                         : "=r"(complete) : "r"(at), "r"(phase & 1) : "memory");
        } while (complete == 0);
        fenceAfterBarrier();   // the tensor-memory work after it, ordered after the products (9.7.18.6.4.4)
    }
    __device__ __forceinline__ void fenceBeforeBarrier() const {
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __device__ __forceinline__ void fenceAfterBarrier() const {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
};

/* One tcgen05.mma: T is __nv_fp8_e4m3 (DEPTH 32) or __nv_bfloat16 (DEPTH 16), for both A and B; D is fp32. It returns the
 * address of D. The instruction is asynchronous: D is there after commit and waitProducts of its machine, and until then
 * the memory of A and B must not change. Products of one thread on the same D, and a product that writes the columns that an
 * earlier one reads as A, are executed in their order (9.7.18.6.2). */
template <typename T>
struct MmaTmem {
private:
    using SelfType = MmaTmem<T>;
#if __has_include(<cuda_fp8.h>)
    static constexpr bool FP8 = std::is_same_v<T, __nv_fp8_e4m3>;
#else
    static constexpr bool FP8 = false;
#endif
    static_assert(FP8 || std::is_same_v<T, __nv_bfloat16>, "MmaTmem<T>: T is __nv_fp8_e4m3 or __nv_bfloat16");
public:
    FK_STATIC_STRUCT(MmaTmem, SelfType)
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Parent = UnaryOperation<TmemOperands, uint32_t, MmaTmem<T>>;
    DECLARE_UNARY_PARENT

    FK_DEVICE_STATIC TmemMachine machine(const InstantiableType&) { return {}; }

    // The instruction descriptor (PTX ISA, table 51): D of fp32 (1 in the bits 4-5), the type of A and of B (7-9, 10-12;
    // e4m3 is 0 of .kind::f8f6f4, bf16 is 1 of .kind::f16), B transposed (16), n / 8 (17-22), m / 16 (24-28)
    FK_HOST_DEVICE_FUSE uint32_t instruction(const int m, const int n, const bool transposeB) {
        const uint32_t type = FP8 ? 0u : 1u;
        return (1u << 4) | (type << 7) | (type << 10) | ((transposeB ? 1u : 0u) << 16) |
               (static_cast<uint32_t>(n >> 3) << 17) | (static_cast<uint32_t>(m >> 4) << 24);
    }

    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(FK_HAS_TCGEN05)
        const uint32_t type = instruction(input.m, input.n, input.transposeB);
        const int accumulate = input.accumulate ? 1 : 0;
        if (input.aInTensorMemory) {
            const uint32_t a = static_cast<uint32_t>(input.a);
            if constexpr (FP8) {
                asm volatile("{\n"
                             "    .reg .pred accumulate;\n"
                             "    setp.ne.b32 accumulate, %4, 0;\n"
                             "    tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, accumulate;\n"
                             "}"
                             :: "r"(input.d), "r"(a), "l"(input.b), "r"(type), "r"(accumulate) : "memory");
            } else {
                asm volatile("{\n"
                             "    .reg .pred accumulate;\n"
                             "    setp.ne.b32 accumulate, %4, 0;\n"
                             "    tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, accumulate;\n"
                             "}"
                             :: "r"(input.d), "r"(a), "l"(input.b), "r"(type), "r"(accumulate) : "memory");
            }
        } else {
            if constexpr (FP8) {
                asm volatile("{\n"
                             "    .reg .pred accumulate;\n"
                             "    setp.ne.b32 accumulate, %4, 0;\n"
                             "    tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, accumulate;\n"
                             "}"
                             :: "r"(input.d), "l"(input.a), "l"(input.b), "r"(type), "r"(accumulate) : "memory");
            } else {
                asm volatile("{\n"
                             "    .reg .pred accumulate;\n"
                             "    setp.ne.b32 accumulate, %4, 0;\n"
                             "    tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate;\n"
                             "}"
                             :: "r"(input.d), "l"(input.a), "l"(input.b), "r"(type), "r"(accumulate) : "memory");
            }
        }
#elif defined(__CUDA_ARCH__)
        static_assert(sizeof(T) == 0, "MmaTmemE4m3 and MmaTmemBf16 need tcgen05: compile for sm_100a, sm_103a, sm_110a or "
                                      "their families, and for no other GPU");
#endif
        return input.d;
    }
};
#if __has_include(<cuda_fp8.h>)
using MmaTmemE4m3 = MmaTmem<__nv_fp8_e4m3>;
#endif
using MmaTmemBf16 = MmaTmem<__nv_bfloat16>;

// The positions of the products of FlashAttentionTmemDPP. SUM is optional
struct FlashAttentionTmemProducts {
    enum : size_t { QK, PV, SUM };
};

namespace attention_tmem_detail {
using attention_mma_detail::computeTakes;
using attention_mma_detail::ElementOf;
using attention_mma_detail::IsTupleOf;

/* A tile of TILE_ROWS rows (queries or keys) of HEAD_DIM elements in shared memory, as the descriptors of its products say
 * it: a row of 256 bytes is in two parts, one after the other, and every part has lines of 64 or 128 bytes, swizzled. The
 * swizzle (PTX ISA, "Shared Memory Layout and Swizzling") exchanges the 16-byte pieces of a line: the bits 4-6 of the offset
 * XOR the bits 7-9 for lines of 128 bytes, the bits 4-5 XOR the bits 7-8 for lines of 64 bytes. */
template <int HEAD_DIM, int DEPTH, int TILE_ROWS = 128>
struct SharedTile {
    static constexpr int ROWS = TILE_ROWS;
    static constexpr int ROW_B = HEAD_DIM * (32 / DEPTH);
    static constexpr int LINE_B = ROW_B < 128 ? ROW_B : 128;
    static constexpr int PART_B = ROWS * LINE_B;
    static constexpr int BYTES = ROWS * ROW_B;

    FK_HOST_DEVICE_FUSE uint32_t offset(const int row, const int byte) {
        return static_cast<uint32_t>((byte / LINE_B) * PART_B + row * LINE_B + byte % LINE_B);
    }
    // Where the 16 bytes from byte on of a row are
    FK_HOST_DEVICE_FUSE uint32_t swizzled(const int row, const int byte) {
        const uint32_t o = offset(row, byte);
        return o ^ (((o >> 7) & static_cast<uint32_t>(LINE_B / 16 - 1)) << 4);
    }
    // The descriptor of all the rows of the tile at an address, DEPTH elements from byte on of every row (A, or B not
    // transposed): the leading stride of a swizzled matrix like this one is not used, and has to be 1
    FK_HOST_DEVICE_FUSE uint64_t columns(const uint32_t tile, const int byte) {
        return descriptor(tile + offset(0, byte), 16);
    }
    // The descriptor of DEPTH complete rows, from row on (B transposed): the leading stride goes from a part to the next one
    FK_HOST_DEVICE_FUSE uint64_t rows(const uint32_t tile, const int row) {
        return descriptor(tile + offset(row, 0), PART_B);
    }
private:
    // PTX ISA, table 49: the start (bits 0-14), the leading stride (16-30) and the stride, from 8 lines to the next 8
    // (32-45), each of them / 16; 1 in the bits 46-48; the swizzle (61-63), 2 for lines of 128 bytes and 4 for 64 bytes
    FK_HOST_DEVICE_FUSE uint64_t descriptor(const uint32_t start, const int leadingStride) {
        return static_cast<uint64_t>(start >> 4) | (static_cast<uint64_t>(leadingStride >> 4) << 16) |
               (static_cast<uint64_t>((8 * LINE_B) >> 4) << 32) | (1ull << 46) | ((LINE_B == 128 ? 2ull : 4ull) << 61);
    }
};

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

// Whether a machine has the functions of a group: Calls<Machine> names a type only if all of them can be called
template <template <typename> class Calls, typename Machine, typename = void>
struct MachineHas : std::false_type {};
template <template <typename> class Calls, typename Machine>
struct MachineHas<Calls, Machine, std::void_t<Calls<Machine>>> : std::true_type {};

template <typename M>
using PlaceCalls = decltype(std::declval<M&>().thread() + std::declval<M&>().blockX() + std::declval<M&>().blockY() +
                            std::declval<M&>().gridX() + std::declval<M&>().issues() +
                            std::declval<M&>().sharedMemory());
template <typename M>
using BlockCalls = decltype(std::declval<M&>().barrier(), std::declval<M&>().anyOfWarp(true) ? 1 : 0);
template <typename M>
using CopyCalls = decltype(std::declval<M&>().copy(uint32_t{}, std::declval<const void*>(), true),
                           std::declval<M&>().waitCopies(), std::declval<M&>().fenceProxies());
template <typename M>
using AllocationCalls = decltype(std::declval<M&>().allocate(uint32_t{}, int{}),
                                 uint32_t{std::declval<M&>().tensorMemory(uint32_t{})},
                                 std::declval<M&>().release(uint32_t{}, int{}));
template <typename M>
using RegisterCalls = decltype(std::declval<M&>().load(std::declval<float (&)[16]>(), uint32_t{}),
                               std::declval<M&>().waitLoads(),
                               std::declval<M&>().store(uint32_t{}, std::declval<const float (&)[16]>()),
                               std::declval<M&>().store(uint32_t{}, std::declval<const uint32_t (&)[16]>()),
                               std::declval<M&>().waitStores());
template <typename M>
using PhaseCalls = decltype(std::declval<M&>().startPhases(uint32_t{}), std::declval<M&>().commit(uint32_t{}),
                            std::declval<M&>().waitProducts(uint32_t{}, int{}),
                            std::declval<M&>().fenceBeforeBarrier(), std::declval<M&>().fenceAfterBarrier());

template <typename Machine>
struct MachineCheck {
    static constexpr bool named = !std::is_same_v<Machine, NullType>;
    static constexpr bool place = MachineHas<PlaceCalls, Machine>::value;
    static constexpr bool block = MachineHas<BlockCalls, Machine>::value;
    static constexpr bool copies = MachineHas<CopyCalls, Machine>::value;
    static constexpr bool allocation = MachineHas<AllocationCalls, Machine>::value;
    static constexpr bool registers = MachineHas<RegisterCalls, Machine>::value;
    static constexpr bool phases = MachineHas<PhaseCalls, Machine>::value;
    static constexpr bool valid = named && place && block && copies && allocation && registers && phases;
};

template <typename ProductIOp>
struct ProductCheck {
    using Machine = typename MachineOf<ProductIOp>::type;
    static constexpr int DEPTH = attention_mma_detail::ProductDepth<ProductIOp>::value;
    static constexpr bool operands = computeTakes<ProductIOp, TmemOperands, uint32_t>;
    static constexpr bool depth = DEPTH == 16 || DEPTH == 32;
    static constexpr bool valid = operands && depth && MachineCheck<Machine>::valid;
};

// The optional third product: the sum of the products of the tiles. Values is what it takes at a time, one value or two
template <typename Products, bool = IsTupleOf<Products, 3>::value>
struct SumCheck {
    static constexpr bool present = false;
    static constexpr bool valid = true;
    using Values = float;
};
template <typename Products>
struct SumCheck<Products, true> {
    using Sum = ElementOf<FlashAttentionTmemProducts::SUM, Products>;
    static constexpr bool present = true;
    static constexpr bool pairs = computeTakes<Sum, Tuple<float2, float2>, float2>;
    static constexpr bool valid = pairs || computeTakes<Sum, Tuple<float, float>, float>;
    using Values = std::conditional_t<pairs, float2, float>;
};

template <typename Products>
struct ProductsCheck {
    using QK = ProductCheck<ElementOf<FlashAttentionTmemProducts::QK, Products>>;
    using PV = ProductCheck<ElementOf<FlashAttentionTmemProducts::PV, Products>>;
    static constexpr int DEPTH = QK::DEPTH;
    static constexpr bool same = QK::DEPTH == PV::DEPTH && std::is_same_v<typename QK::Machine, typename PV::Machine>;
    static constexpr bool valid = QK::valid && PV::valid && same && SumCheck<Products>::valid;
};

// The read of one operand and its stage: COPY of the FlashAttentionMmaDPP
template <int DEPTH, typename ReadIOp, typename StageIOp>
struct OperandCheck {
    static constexpr bool copied = attention_mma_detail::CopiedBytes<ReadIOp>::value == 32 / DEPTH;
    static constexpr bool stage = std::is_same_v<StageIOp, NoStage>;
    static constexpr bool valid = copied && stage;
};

// The softmax and the output: the ones of FlashAttentionMmaDPP, or with the pair forms of the seven IOps that work on the
// values of a row, all of them. Values is what these IOps take at a time, one value or two
template <int DEPTH, typename Softmax, typename OutputIOp>
struct ComputeCheck {
    using S = FlashAttentionMmaSoftmax;
    template <size_t I>
    using Sm = ElementOf<I, Softmax>;
    using F2 = Tuple<float, float>;
    using Packed = std::conditional_t<DEPTH == 32, Tuple<float, float, float, float>, F2>;
    using Single = attention_mma_detail::ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static constexpr int PAIR_FORMS = (computeTakes<Sm<S::INIT>, NullType, Tuple<float, float, float2, float>> ? 1 : 0) +
                                      (computeTakes<Sm<S::PROBABILITY>, Tuple<float2, float>, float2> ? 1 : 0) +
                                      (computeTakes<Sm<S::PROBABILITY_EDGE>, Tuple<float2, float>, float2> ? 1 : 0) +
                                      (computeTakes<Sm<S::SUM>, Tuple<float2, float2>, float2> ? 1 : 0) +
                                      (computeTakes<Sm<S::RESCALE>, Tuple<float2, float>, float2> ? 1 : 0) +
                                      (computeTakes<Sm<S::NORMALIZER>, float2, float> ? 1 : 0) +
                                      (computeTakes<Sm<S::FINAL>, Tuple<float2, float>, float2> ? 1 : 0);
    static constexpr bool pairs = PAIR_FORMS == 7;
    static constexpr bool oneKind = pairs || PAIR_FORMS == 0;
    static constexpr bool init = pairs || Single::init;
    static constexpr bool scores = Single::scores;
    static constexpr bool stepsWithPairs = computeTakes<Sm<S::MAX>, F2, float> && computeTakes<Sm<S::ROW_MAX>, F2, float> &&
                                           computeTakes<Sm<S::CORRECTION>, F2, float> &&
                                           computeTakes<Sm<S::RESCALE_NEEDED>, F2, bool> &&
                                           computeTakes<Sm<S::PACK>, Packed, uint32_t>;
    static constexpr bool steps = pairs ? stepsWithPairs : Single::steps;
    static constexpr bool output = Single::output;
    static constexpr bool valid = oneKind && init && scores && steps && output;
    using Values = std::conditional_t<pairs, float2, float>;
};

template <typename Stages, typename Products, typename Softmax>
inline constexpr bool shapeIsValid = IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value &&
                                     (IsTupleOf<Products, 2>::value || IsTupleOf<Products, 3>::value) &&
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
    using Q = OperandCheck<DEPTH, QIOp, ElementOf<FlashAttentionMmaStages::Q, Stages>>;
    using K = OperandCheck<DEPTH, KIOp, ElementOf<FlashAttentionMmaStages::K, Stages>>;
    using V = OperandCheck<DEPTH, VIOp, ElementOf<FlashAttentionMmaStages::V, Stages>>;
    using Compute = ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static constexpr bool valid = Both::valid && Q::valid && K::valid && V::valid && Compute::valid;
};

template <typename Stages, typename Products, typename Softmax>
struct ShapeReport {
    static_assert(IsTupleOf<Stages, FlashAttentionMmaStages::SIZE>::value,
                  "FlashAttentionTmemDPP needs its stages as a Tuple<NoStage, NoStage, NoStage>");
    static_assert(IsTupleOf<Products, 2>::value || IsTupleOf<Products, 3>::value,
                  "FlashAttentionTmemDPP needs its products as a Tuple<QK^T product, P V product>, or with the sum of the "
                  "products of the tiles as a third IOp");
    static_assert(IsTupleOf<Softmax, FlashAttentionMmaSoftmax::SIZE>::value,
                  "FlashAttentionTmemDPP needs its softmax as a Tuple of 14 IOps, in the order of FlashAttentionMmaSoftmax");
    static constexpr bool reported = true;
};

struct NoReport {
    static constexpr bool reported = true;
};
// One instance per machine and per product: the compiler names it when a static_assert fails
template <typename Machine>
struct MachineReport {
    using Check = MachineCheck<Machine>;
    static_assert(Check::named, "FlashAttentionTmemDPP: a product operation must name the machine of its addresses, with "
                                "a static function machine(iop) that gives it");
    static_assert(!Check::named || Check::place,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of thread(), blockX(), blockY(), gridX(), "
                  "issues(), sharedMemory()");
    static_assert(!Check::named || Check::block,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of barrier(), anyOfWarp(bool)");
    static_assert(!Check::named || Check::copies,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of copy(uint32_t to, const void* from, bool "
                  "inside), waitCopies(), fenceProxies()");
    static_assert(!Check::named || Check::allocation,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of allocate(uint32_t at, int columns), "
                  "tensorMemory(uint32_t at), release(uint32_t address, int columns)");
    static_assert(!Check::named || Check::registers,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of load(float (&r)[N], uint32_t from), "
                  "waitLoads(), store(uint32_t to, const float or uint32_t (&r)[N]), waitStores()");
    static_assert(!Check::named || Check::phases,
                  "FlashAttentionTmemDPP: the machine of the products lacks one of startPhases(uint32_t at), "
                  "commit(uint32_t at), waitProducts(uint32_t at, int phase), fenceBeforeBarrier(), fenceAfterBarrier()");
    static constexpr bool reported = true;
};
template <typename ProductIOp>
struct ProductReport {
    using Check = ProductCheck<ProductIOp>;
    static_assert(Check::operands,
                  "FlashAttentionTmemDPP: a product IOp must take TmemOperands, the addresses of its matrices, and give the "
                  "address of D as uint32_t (MmaTmemE4m3, MmaTmemBf16)");
    static_assert(!Check::operands || Check::depth,
                  "FlashAttentionTmemDPP: a product operation must declare its k as static constexpr int DEPTH = 16 or 32");
    static constexpr bool reported =
        std::conditional_t<Check::operands && Check::depth, MachineReport<typename Check::Machine>, NoReport>::reported;
};
template <typename Products>
struct ProductsReport {
    using Check = ProductsCheck<Products>;
    static_assert(Check::same, "FlashAttentionTmemDPP: the QK^T product and the P V product must have the same DEPTH and "
                               "the same machine");
    static_assert(!Check::same || SumCheck<Products>::valid,
                  "FlashAttentionTmemDPP: the third product, the sum of the products of the tiles, must take Tuple<float, "
                  "float> and give float, or take Tuple<float2, float2> and give float2");
    static constexpr bool reported = true;
};

template <int DEPTH, typename ReadIOp, typename StageIOp>
struct OperandReport {
    using Check = OperandCheck<DEPTH, ReadIOp, StageIOp>;
    static_assert(Check::copied,
                  "FlashAttentionTmemDPP copies the bytes of Q, K and V: each one is a PerThreadRead<ND::_3D, T>, with a "
                  "2-byte T for products of DEPTH 16 and a 1-byte T for DEPTH 32");
    static_assert(!Check::copied || Check::stage, "FlashAttentionTmemDPP has no stages: Q, K and V have NoStage");
    static constexpr bool reported = true;
};

template <int DEPTH, typename Softmax, typename OutputIOp>
struct ComputeReport {
    using Check = ComputeCheck<DEPTH, Softmax, OutputIOp>;
    static_assert(Check::oneKind,
                  "FlashAttentionTmemDPP: the INIT, PROBABILITY, PROBABILITY_EDGE, SUM, RESCALE, NORMALIZER and FINAL IOps "
                  "must all be for one value or all for pairs (the pair forms of attention_operations.h, AttentionInitPair "
                  "to InvSumPair)");
    static_assert(!Check::oneKind || Check::init,
                  "FlashAttentionTmemDPP: the INIT IOp must take NullType and give Tuple<float, float, float, float>");
    static_assert(!Check::oneKind || Check::scores,
                  "FlashAttentionTmemDPP: the SCORE IOp must take Tuple<float, int, int> and SCORE_EDGE Tuple<float, int, "
                  "int, bool>, and both give float");
    static_assert(!Check::oneKind || Check::steps,
                  "FlashAttentionTmemDPP: a softmax step IOp must take Tuple<float, float> and give float (bool for "
                  "RESCALE_NEEDED; uint32_t for PACK, which takes four floats with products of DEPTH 32; NORMALIZER "
                  "takes float), if it is not a pair form");
    static_assert(!Check::oneKind || Check::output,
                  "FlashAttentionTmemDPP needs a Write IOp of float2 (a pair of outputs) for the output");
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
    using QK = ElementOf<FlashAttentionTmemProducts::QK, Products>;
    using PV = ElementOf<FlashAttentionTmemProducts::PV, Products>;
    using QStage = ElementOf<FlashAttentionMmaStages::Q, Stages>;
    using KStage = ElementOf<FlashAttentionMmaStages::K, Stages>;
    using VStage = ElementOf<FlashAttentionMmaStages::V, Stages>;
    // One report, the one of the first mistake: the others are not instantiated. The products go first, because their DEPTH
    // decides what the operands must be
    template <bool WRONG, typename Report, typename Next>
    using First = std::conditional_t<WRONG, Report, Next>;
    static constexpr bool reported =
        First<!Check::Both::QK::valid, ProductReport<QK>,
        First<!Check::Both::PV::valid, ProductReport<PV>,
        First<!Check::Both::valid, ProductsReport<Products>,
        First<!Check::Q::valid, OperandReport<Check::DEPTH, QIOp, QStage>,
        First<!Check::K::valid, OperandReport<Check::DEPTH, KIOp, KStage>,
        First<!Check::V::valid, OperandReport<Check::DEPTH, VIOp, VStage>,
              ComputeReport<Check::DEPTH, Softmax, OutputIOp>>>>>>>::reported;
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
} // namespace attention_tmem_detail

// ---- The DPP -----------------------------------------------------------------------------------------------------------

/* The keys of a tile of K and V in a call that does not say it (TILE_KEYS), from the DEPTH of its products (32: elements of
 * 1 byte, 16: of 2 bytes) and its HEAD_DIM. Tiles of 128 keys need half as many waits and barriers. But with 2-byte
 * elements and a HEAD_DIM of 128 they fill 160 KB of shared memory, so that only one block fits on an SM: there a tile has
 * 64 keys. */
FK_HOST_DEVICE_CNST int flashAttentionTmemTileKeys(const int depth, const int headDim) {
    return depth == 16 && headDim == 128 ? 64 : 128;
}

// Without the IOp types (void) this is the short type: its executor takes them from the arguments
template <ParArch PA, int HEAD_DIM, typename QIOp = void, typename KIOp = void, typename VIOp = void,
          typename Stages = void, typename Products = void, typename Softmax = void, typename OutputIOp = void,
          int SCORE_COLUMNS = 0, int TILE_KEYS = 0>
struct FlashAttentionTmemDPP;

template <int HEAD_DIM, typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products,
          typename Softmax, typename OutputIOp, int SCORE_COLUMNS, int TILE_KEYS>
struct FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp,
                             SCORE_COLUMNS, TILE_KEYS> {
private:
    using SelfType = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                           OutputIOp, SCORE_COLUMNS, TILE_KEYS>;
    using SM = FlashAttentionMmaSoftmax;
    using PR = FlashAttentionTmemProducts;
public:
    FK_STATIC_STRUCT(FlashAttentionTmemDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
    static constexpr bool HEAD_DIM_IS_VALID = HEAD_DIM == 64 || HEAD_DIM == 128;
    static_assert(HEAD_DIM_IS_VALID, "FlashAttentionTmemDPP: HEAD_DIM is 64 or 128");
    static_assert(SCORE_COLUMNS == 0 || SCORE_COLUMNS == 32 || SCORE_COLUMNS == 64 || SCORE_COLUMNS == 128,
                  "FlashAttentionTmemDPP: SCORE_COLUMNS is 32, 64 or 128");
    static_assert(TILE_KEYS == 0 || TILE_KEYS == 64 || TILE_KEYS == 128, "FlashAttentionTmemDPP: TILE_KEYS is 64 or 128");

    static constexpr int DEPTH = attention_tmem_detail::ProductsCheck<Products>::DEPTH;
    static constexpr int THREADS = 128, WARP = 32, TILE_Q = 128;
    static constexpr int TILE_KV = TILE_KEYS != 0 ? TILE_KEYS : flashAttentionTmemTileKeys(DEPTH, HEAD_DIM);
    // The columns of S in registers at a time
    static constexpr int SCORE_PART = SCORE_COLUMNS != 0 ? SCORE_COLUMNS : TILE_KV;
    static_assert(SCORE_PART <= TILE_KV, "FlashAttentionTmemDPP: SCORE_COLUMNS is at most TILE_KEYS");
    // What the IOps that work on the values of a row take at a time, one value (float) or two neighbours (float2): the ones
    // of the softmax, and the sum of the products of the tiles
    using Values = typename attention_tmem_detail::ComputeCheck<DEPTH, Softmax, OutputIOp>::Values;
    using SumValues = typename attention_tmem_detail::SumCheck<Products>::Values;
    // The products of the tiles are added by the third IOp, not by the tensor cores
    static constexpr bool SEPARATE_SUM = attention_tmem_detail::SumCheck<Products>::present;

    // Shared memory: the tile of Q, the first buffers of K and V, the second ones, the counter of the commits (8 bytes) and
    // the address of the tensor memory (4 bytes)
    using QTile = attention_tmem_detail::SharedTile<HEAD_DIM, DEPTH, TILE_Q>;
    using KVTile = attention_tmem_detail::SharedTile<HEAD_DIM, DEPTH, TILE_KV>;
    static constexpr int PHASES_AT = QTile::BYTES + 4 * KVTile::BYTES;
    static constexpr int SMEM_BYTES = PHASES_AT + 16;

    // Tensor memory, in columns: a word of P has DEPTH / 8 probabilities; the output starts at a multiple of its width. The
    // number of columns allocated is a power of 2
    static constexpr int SCORES = 0, PROBABILITIES = 0, OUTPUT = TILE_KV > HEAD_DIM ? TILE_KV : HEAD_DIM;
    static constexpr int LAST_PRODUCT = OUTPUT + HEAD_DIM;
    static constexpr int PACKED = DEPTH / 8;
    static constexpr int USED_COLUMNS = OUTPUT + HEAD_DIM * (SEPARATE_SUM ? 2 : 1);
    static constexpr int COLUMNS = USED_COLUMNS <= 128 ? 128 : USED_COLUMNS <= 256 ? 256 : 512;
    static_assert(USED_COLUMNS <= COLUMNS, "FlashAttentionTmemDPP: too few columns");
    // The columns of the output in registers at a time
    static constexpr int OUTPUT_COLUMNS = 16;

    // The arguments of the kernel of this DPP, launchDPP_Kernel<DPP, KernelArguments...> (for the shared-memory attribute)
    using KernelArguments = TypeList<FlashAttentionMmaDetails, QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;

    // The tiles of keys that the block of the queries from firstRow on executes. causal: up to the one of its last query,
    // which can be another one in a block that is not full only if the tiles are shorter than the one of Q
    FK_HOST_DEVICE_STATIC int tilesOfBlock(const FlashAttentionMmaDetails& details, const int firstRow) {
        const int endRow = TILE_KV < TILE_Q ? ::min(details.seqQ, firstRow + TILE_Q) : firstRow + TILE_Q;
        const int keys = details.causal ? ::min(details.seqK, endRow) : details.seqK;
        return (keys + TILE_KV - 1) / TILE_KV;
    }

private:
    // ---- The copies: 128 threads copy 2048 consecutive bytes, 16 each, and then the next ones. The rows past the end of
    // the sequence are zeros. 2048 bytes are 8 rows or a multiple of them, and the swizzle repeats every 8 rows, so all the
    // pieces of a thread are swizzled like its first one
    #pragma nv_exec_check_disable
    template <typename Tile, bool WHOLE, typename Machine>
    FK_HOST_DEVICE_STATIC void copyPieces(Machine& machine, const uint32_t tile, const char* firstByte,
                                          [[maybe_unused]] const int rowsLeft) {
        constexpr int STEP_B = THREADS * 16, STEP_ROWS = STEP_B / Tile::ROW_B;
        static_assert(!HEAD_DIM_IS_VALID || STEP_ROWS % 8 == 0,
                      "FlashAttentionTmemDPP: the pieces of a thread have different swizzles");
        const int from = machine.thread() * 16;
        const int row = from / Tile::ROW_B;
        const uint32_t to = tile + Tile::swizzled(row, from % Tile::ROW_B);
        #pragma unroll
        for (int n = 0; n < Tile::BYTES / STEP_B; ++n) {
            const bool inside = WHOLE || row + n * STEP_ROWS < rowsLeft;
            machine.copy(to + n * STEP_ROWS * Tile::LINE_B, firstByte + (inside ? from + n * STEP_B : 0), inside);
        }
    }
    #pragma nv_exec_check_disable
    template <typename Tile, typename Machine, typename T>
    FK_HOST_DEVICE_STATIC void copyTile(Machine& machine, const uint32_t tile, const T* plane, const int firstRow,
                                        const int rows) {
        const char* firstByte = reinterpret_cast<const char*>(plane + static_cast<size_t>(firstRow) * HEAD_DIM);
        if (firstRow + Tile::ROWS <= rows) {
            copyPieces<Tile, true>(machine, tile, firstByte, Tile::ROWS);
        } else {
            copyPieces<Tile, false>(machine, tile, firstByte, rows - firstRow);
        }
    }
    FK_HOST_DEVICE_STATIC uint32_t tileOfK(const uint32_t shared, const int i) {
        return shared + static_cast<uint32_t>(QTile::BYTES + 2 * KVTile::BYTES * (i % 2));
    }
    FK_HOST_DEVICE_STATIC uint32_t tileOfV(const uint32_t shared, const int i) {
        return tileOfK(shared, i) + static_cast<uint32_t>(KVTile::BYTES);
    }

    // ---- The products of a tile, DEPTH elements after DEPTH elements
    // S = Q K^T
    template <typename Product>
    FK_HOST_DEVICE_STATIC void multiplyQK(const Product& qk, const uint32_t tensor, const uint32_t q, const uint32_t k) {
        #pragma unroll
        for (int j = 0; j < HEAD_DIM / DEPTH; ++j) {
            static_cast<void>(TmemOperands{ tensor + SCORES, QTile::columns(q, j * 32), KVTile::columns(k, j * 32), TILE_Q,
                                            TILE_KV, false, false, j > 0 } | qk);
        }
    }
    // O = P V + O, or, with SEPARATE_SUM, the P V of this tile alone
    template <typename Product>
    FK_HOST_DEVICE_STATIC void multiplyPV(const Product& pv, const uint32_t tensor, const uint32_t v, const int i) {
        constexpr int D = SEPARATE_SUM ? LAST_PRODUCT : OUTPUT;
        #pragma unroll
        for (int j = 0; j < TILE_KV / DEPTH; ++j) {
            static_cast<void>(TmemOperands{ tensor + D, tensor + PROBABILITIES + j * 8, KVTile::rows(v, j * DEPTH), TILE_Q,
                                            HEAD_DIM, true, true, j > 0 || (!SEPARATE_SUM && i > 0) } | pv);
        }
    }

    // ---- What an IOp takes and gives at a time: the value i, or the values i and i + 1
    template <typename V>
    static constexpr int NUMBER_OF = static_cast<int>(sizeof(V) / sizeof(float));
    template <typename V, int N>
    FK_HOST_DEVICE_STATIC V valuesAt(const float (&x)[N], const int i) {
        if constexpr (std::is_same_v<V, float2>) {
            return make_float2(x[i], x[i + 1]);
        } else {
            return x[i];
        }
    }
    template <int N>
    FK_HOST_DEVICE_STATIC void setValues(float (&x)[N], const int i, const float value) {
        x[i] = value;
    }
    template <int N>
    FK_HOST_DEVICE_STATIC void setValues(float (&x)[N], const int i, const float2 values) {
        x[i] = values.x;
        x[i + 1] = values.y;
    }

    // ---- The softmax of one tile, for the row of this thread
    // Turns the products of the row with N keys, from firstKey on, into their scores. EDGE: only the first keysOfRow of
    // these keys are inside the shape
    template <bool EDGE, int N>
    FK_HOST_DEVICE_STATIC void setScores(float (&s)[N], const int row, const int firstKey,
                                         [[maybe_unused]] const int keysOfRow, const Softmax& softmax) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            if constexpr (EDGE) {
                s[j] = make_tuple(s[j], row, firstKey + j, j >= keysOfRow) | get<SM::SCORE_EDGE>(softmax);
            } else {
                s[j] = make_tuple(s[j], row, firstKey + j) | get<SM::SCORE>(softmax);
            }
        }
    }
    template <int N>
    FK_HOST_DEVICE_STATIC float largest(const float (&s)[N], float max, const Softmax& softmax) {
        #pragma unroll
        for (int j = 0; j < N; ++j) max = make_tuple(max, s[j]) | get<SM::MAX>(softmax);
        return max;
    }
    template <bool EDGE>
    FK_HOST_DEVICE_STATIC Values probability(const Values s, const float rowMax, const Softmax& softmax) {
        if constexpr (EDGE) {
            return make_tuple(s, rowMax) | get<SM::PROBABILITY_EDGE>(softmax);
        } else {
            return make_tuple(s, rowMax) | get<SM::PROBABILITY>(softmax);
        }
    }
    FK_HOST_DEVICE_STATIC uint32_t pack(const float (&p)[PACKED], const Softmax& softmax) {
        if constexpr (PACKED == 4) {
            return make_tuple(p[0], p[1], p[2], p[3]) | get<SM::PACK>(softmax);
        } else {
            return make_tuple(p[0], p[1]) | get<SM::PACK>(softmax);
        }
    }

    // The probabilities of N scores, whose columns of S start at column: they are added to sum, and their words go to the
    // columns of P from column / PACKED on, over S. lanes: the tensor memory of the block at the first lane of the warp
    #pragma nv_exec_check_disable
    template <bool EDGE, int N, typename Machine>
    FK_HOST_DEVICE_STATIC void storeProbabilities(Machine& machine, const uint32_t lanes, const int column,
                                                  const float (&s)[N], const float rowMax, const Softmax& softmax,
                                                  Values& sum) {
        uint32_t words[N / PACKED];
        #pragma unroll
        for (int w = 0; w < N / PACKED; ++w) {
            float p[PACKED];
            #pragma unroll
            for (int e = 0; e < PACKED; e += NUMBER_OF<Values>) {
                const Values values = probability<EDGE>(valuesAt<Values>(s, w * PACKED + e), rowMax, softmax);
                sum = make_tuple(sum, values) | get<SM::SUM>(softmax);
                setValues(p, e, values);
            }
            words[w] = pack(p, softmax);
        }
        machine.store(lanes + PROBABILITIES + column / PACKED, words);
    }

    // A tile whose keys are inside the shape for all the rows of the warp: updates the maximum of the row, stores P and
    // returns the sum of the probabilities. With SCORE_PART < TILE_KV the P of a part goes over columns that the second pass
    // has read
    #pragma nv_exec_check_disable
    template <typename Machine>
    FK_HOST_DEVICE_STATIC Values softmaxTile(Machine& machine, const uint32_t lanes, const int row, const int firstKey,
                                             const Softmax& softmax, float& rowMax) {
        const auto start = NullType{} | get<SM::INIT>(softmax);
        float s[SCORE_PART];
        float tileMax = get<3>(start);
        #pragma unroll
        for (int c = 0; c < TILE_KV; c += SCORE_PART) {
            machine.load(s, lanes + SCORES + c);
            machine.waitLoads();
            setScores<false>(s, row, firstKey + c, SCORE_PART, softmax);
            tileMax = largest(s, tileMax, softmax);
        }
        rowMax = make_tuple(tileMax, rowMax) | get<SM::ROW_MAX>(softmax);
        Values sum = get<2>(start);
        #pragma unroll
        for (int c = 0; c < TILE_KV; c += SCORE_PART) {
            if constexpr (SCORE_PART < TILE_KV) {
                machine.load(s, lanes + SCORES + c);
                machine.waitLoads();
                setScores<false>(s, row, firstKey + c, SCORE_PART, softmax);
            }
            storeProbabilities<false>(machine, lanes, c, s, rowMax, softmax, sum);
        }
        return sum;
    }

    /* The same for a tile with keys outside the shape. All the rows of the warp have the keys before commonEnd, and the row
     * of this thread the ones before endKey. The tile is done in parts of 32 keys:
     * - COMPLETE parts that all the rows have;
     * - one part with the mask of the row. It is the last one with keys of the warp: in a causal call the first row of a
     *   warp and the first key of a part are multiples of 32, so that the ends of the 32 rows are in the same part;
     * - the other parts, outside the shape for all the rows. Their S is not read.
     * All the threads of a warp have to execute the same loads and stores: commonEnd, which is the same for all of them,
     * decides the number of parts. Each number has its own code, with the registers for S that it needs. */
    #pragma nv_exec_check_disable
    template <int COMPLETE, typename Machine>
    FK_HOST_DEVICE_STATIC Values softmaxEdgeTile(Machine& machine, const uint32_t lanes, const int row, const int firstKey,
                                                 const int endKey, const int commonEnd, const Softmax& softmax,
                                                 float& rowMax) {
        constexpr int PART = WARP, PARTS = TILE_KV / PART;
        if constexpr (COMPLETE + 1 < PARTS) {
            if (firstKey + (COMPLETE + 1) * PART < commonEnd) {
                return softmaxEdgeTile<COMPLETE + 1>(machine, lanes, row, firstKey, endKey, commonEnd, softmax, rowMax);
            }
        }
        float s[COMPLETE + 1][PART];
        #pragma unroll
        for (int n = 0; n <= COMPLETE; ++n) machine.load(s[n], lanes + SCORES + n * PART);
        machine.waitLoads();
        const auto start = NullType{} | get<SM::INIT>(softmax);
        float tileMax = get<3>(start);
        #pragma unroll
        for (int n = 0; n < COMPLETE; ++n) {
            setScores<false>(s[n], row, firstKey + n * PART, PART, softmax);
            tileMax = largest(s[n], tileMax, softmax);
        }
        const int firstOfPart = firstKey + COMPLETE * PART;
        setScores<true>(s[COMPLETE], row, firstOfPart, endKey - firstOfPart, softmax);
        tileMax = largest(s[COMPLETE], tileMax, softmax);
        rowMax = make_tuple(tileMax, rowMax) | get<SM::ROW_MAX>(softmax);
        Values sum = get<2>(start);
        #pragma unroll
        for (int n = 0; n < COMPLETE; ++n) {
            storeProbabilities<false>(machine, lanes, n * PART, s[n], rowMax, softmax, sum);
        }
        storeProbabilities<true>(machine, lanes, COMPLETE * PART, s[COMPLETE], rowMax, softmax, sum);
        Values sumOutside = get<2>(start);   // not used: the keys outside the shape add nothing to the sum
        #pragma unroll
        for (int n = COMPLETE + 1; n < PARTS; ++n) {
            float outside[PART] = {};        // in the place of S
            setScores<true>(outside, row, firstKey + n * PART, 0, softmax);
            storeProbabilities<true>(machine, lanes, n * PART, outside, rowMax, softmax, sumOutside);
        }
        return sum;
    }

    // ---- The output
    // OUTPUT_COLUMNS columns of the row of this thread, from column on: the sum of the products of the first tiles
    #pragma nv_exec_check_disable
    template <typename Machine>
    FK_HOST_DEVICE_STATIC void loadOutput(Machine& machine, float (&o)[OUTPUT_COLUMNS], const uint32_t lanes,
                                          const int column, [[maybe_unused]] const int tiles,
                                          [[maybe_unused]] const Products& products) {
        if constexpr (SEPARATE_SUM) {
            // OUTPUT has the products of all the tiles but the last one, if there are others
            machine.load(o, lanes + LAST_PRODUCT + column);
            if (tiles > 1) {
                float before[OUTPUT_COLUMNS];
                machine.load(before, lanes + OUTPUT + column);
                machine.waitLoads();
                #pragma unroll
                for (int e = 0; e < OUTPUT_COLUMNS; e += NUMBER_OF<SumValues>) {
                    setValues(o, e, make_tuple(valuesAt<SumValues>(before, e), valuesAt<SumValues>(o, e)) |
                                        get<PR::SUM>(products));
                }
            } else {
                machine.waitLoads();
            }
        } else {
            machine.load(o, lanes + OUTPUT + column);
            machine.waitLoads();
        }
    }
    // The output of the first tiles, from the old maximum of its row to the new one. The tensor cores have it: only a warp
    // with a row whose maximum changed moves it to registers, except with SEPARATE_SUM
    #pragma nv_exec_check_disable
    template <typename Machine>
    FK_HOST_DEVICE_STATIC void rescaleOutput(Machine& machine, const uint32_t lanes, const int tiles, const float oldMax,
                                             const float newMax, const float correction, const Products& products,
                                             const Softmax& softmax) {
        if constexpr (!SEPARATE_SUM) {
            if (!machine.anyOfWarp(make_tuple(oldMax, newMax) | get<SM::RESCALE_NEEDED>(softmax))) return;
        }
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += OUTPUT_COLUMNS) {
            float o[OUTPUT_COLUMNS];
            loadOutput(machine, o, lanes, c, tiles, products);
            #pragma unroll
            for (int e = 0; e < OUTPUT_COLUMNS; e += NUMBER_OF<Values>) {
                setValues(o, e, make_tuple(valuesAt<Values>(o, e), correction) | get<SM::RESCALE>(softmax));
            }
            machine.store(lanes + OUTPUT + c, o);
        }
    }
    #pragma nv_exec_check_disable
    template <typename Machine>
    FK_HOST_DEVICE_STATIC void writeOutput(Machine& machine, const uint32_t lanes, const int tiles, const Point first,
                                           const bool inside, const Values rowSum, const Products& products,
                                           const Softmax& softmax, const OutputIOp& output) {
        const float factor = rowSum | get<SM::NORMALIZER>(softmax);
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += OUTPUT_COLUMNS) {
            float o[OUTPUT_COLUMNS];
            loadOutput(machine, o, lanes, c, tiles, products);
            if (inside) {
                #pragma unroll
                for (int e = 0; e < OUTPUT_COLUMNS; e += NUMBER_OF<Values>) {
                    setValues(o, e, make_tuple(valuesAt<Values>(o, e), factor) | get<SM::FINAL>(softmax));
                }
                #pragma unroll
                for (int e = 0; e < OUTPUT_COLUMNS; e += 2) {
                    OutputIOp::Operation::exec(Point{ (c + e) / 2, first.y, first.z }, valuesAt<float2>(o, e), output);
                }
            }
        }
    }

public:
    /* One thread of the block. The order of the asynchronous work:
     *   start     the copies of Q, K and V of tile 0; the products S of tile 0
     *   tile i    a. wait: S of tile i and the P V of tile i - 1 are complete
     *             b. start the copies of K and V of tile i + 1, over the buffers of tile i - 1
     *             c. the softmax: S to registers, P over S; the output rescaled, if a maximum changed
     *             d. wait for the stores and the copies; barrier
     *             e. the products P V of tile i and S of tile i + 1, which is written over P. The tensor cores execute them
     *                in this order, so nothing has to wait between them
     *   end       wait; the output to registers, normalised and written */
    #pragma nv_exec_check_disable
    FK_HOST_DEVICE_STATIC void exec(const FlashAttentionMmaDetails& details, const QIOp& qRead, const KIOp& kRead,
                                    const VIOp& vRead, const Stages&, const Products& products, const Softmax& softmax,
                                    const OutputIOp& output) {
        const auto& qk = get<PR::QK>(products);
        const auto& pv = get<PR::PV>(products);
        auto machine = std::decay_t<decltype(qk)>::Operation::machine(qk);
        const int thread = machine.thread();
        const int warp = thread / WARP;
        const int plane = machine.blockY();
        // causal: the blocks with the most tiles start first, as in FlashAttentionMmaDPP
        const int firstRow = (details.causal ? machine.gridX() - 1 - machine.blockX() : machine.blockX()) * TILE_Q;
        const int row = firstRow + thread;
        // The keys inside the shape: before endKey for the row of this thread, before commonEnd for all the rows of its warp
        const int endKey = details.causal ? ::min(details.seqK, row + 1) : details.seqK;
        const int commonEnd = details.causal ? ::min(details.seqK, firstRow + warp * WARP + 1) : details.seqK;
        const int tiles = tilesOfBlock(details, firstRow);
        const auto* q = qRead.params.data + static_cast<size_t>(plane) * details.seqQ * HEAD_DIM;
        const auto* k = kRead.params.data + static_cast<size_t>(plane) * details.seqK * HEAD_DIM;
        const auto* v = vRead.params.data + static_cast<size_t>(plane) * details.seqK * HEAD_DIM;
        const uint32_t shared = machine.sharedMemory();
        const uint32_t phases = shared + PHASES_AT;
        const uint32_t tensorAt = phases + 8;

        if (warp == 0) machine.allocate(tensorAt, COLUMNS);
        if (thread == 0) machine.startPhases(phases);
        copyTile<QTile>(machine, shared, q, firstRow, details.seqQ);
        copyTile<KVTile>(machine, tileOfK(shared, 0), k, 0, details.seqK);
        copyTile<KVTile>(machine, tileOfV(shared, 0), v, 0, details.seqK);
        machine.waitCopies();
        machine.fenceProxies();
        machine.barrier();
        const uint32_t tensor = machine.tensorMemory(tensorAt);
        const uint32_t lanes = tensor + (static_cast<uint32_t>(warp * WARP) << 16);
        if (machine.issues()) {
            multiplyQK(qk, tensor, shared, tileOfK(shared, 0));
            machine.commit(phases);
        }

        const auto start = NullType{} | get<SM::INIT>(softmax);
        Values rowSum = get<2>(start);
        float rowMax = get<3>(start);
        for (int i = 0; i < tiles; ++i) {
            machine.waitProducts(phases, i);
            const bool more = i + 1 < tiles;
            const int firstKey = i * TILE_KV;
            if (more) {
                machine.fenceProxies();
                copyTile<KVTile>(machine, tileOfK(shared, i + 1), k, firstKey + TILE_KV, details.seqK);
                copyTile<KVTile>(machine, tileOfV(shared, i + 1), v, firstKey + TILE_KV, details.seqK);
            }
            const float oldMax = rowMax;
            // All the threads of a warp take the same way, because they have the same commonEnd. The vote is for the
            // compiler, which does not know that
            const Values sum =
                machine.anyOfWarp(commonEnd < firstKey + TILE_KV)
                    ? softmaxEdgeTile<0>(machine, lanes, row, firstKey, endKey, commonEnd, softmax, rowMax)
                    : softmaxTile(machine, lanes, row, firstKey, softmax, rowMax);
            const float correction = make_tuple(oldMax, rowMax) | get<SM::CORRECTION>(softmax);
            rowSum = make_tuple(make_tuple(rowSum, correction) | get<SM::RESCALE>(softmax), sum) | get<SM::SUM>(softmax);
            if (i > 0) rescaleOutput(machine, lanes, i, oldMax, rowMax, correction, products, softmax);
            machine.waitStores();
            machine.fenceBeforeBarrier();
            if (more) {
                machine.waitCopies();
                machine.fenceProxies();
            }
            machine.barrier();
            if (machine.issues()) {
                machine.fenceAfterBarrier();
                multiplyPV(pv, tensor, tileOfV(shared, i), i);
                if (more) multiplyQK(qk, tensor, shared, tileOfK(shared, i + 1));
                machine.commit(phases);
            }
        }
        machine.waitProducts(phases, tiles);
        writeOutput(machine, lanes, tiles, Point{ 0, row, plane }, row < details.seqQ, rowSum, products, softmax, output);
        // No thread reads the tensor memory any more
        machine.fenceBeforeBarrier();
        machine.barrier();
        if (warp == 0) {
            machine.fenceAfterBarrier();
            machine.release(tensor, COLUMNS);
        }
    }
};

/* The executor of the full FlashAttentionTmemDPP, one kernel. The IOps are checked at compile time
 * (attention_tmem_detail::iopsAreValid, reportIOps). A read that is not (batchHeads, seq, HEAD_DIM) and contiguous, an
 * output with fewer than (HEAD_DIM / 2, seqQ, batchHeads) pairs, rows and planes, a block-sparse mask, a split workspace or
 * an empty sequence throw std::invalid_argument. */
template <int HEAD_DIM, typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products,
          typename Softmax, typename OutputIOp, int SCORE_COLUMNS, int TILE_KEYS>
struct Executor<FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                      OutputIOp, SCORE_COLUMNS, TILE_KEYS>> {
private:
    using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                      OutputIOp, SCORE_COLUMNS, TILE_KEYS>;
    using SelfType = Executor<DPP>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        if constexpr (attention_tmem_detail::iopsAreValid<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>) {
            constexpr const char* NAME = "FlashAttentionTmemDPP";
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
            using Kernel = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                                 OutputIOp, DPP::SCORE_PART, DPP::TILE_KV>;
            const dim3 grid((details.seqQ + Kernel::TILE_Q - 1) / Kernel::TILE_Q, details.batchHeads, 1);
            const dim3 block(Kernel::THREADS, 1, 1);
            attention_mma_detail::setDynamicSharedMemory<Kernel>(typename Kernel::KernelArguments{});
            launchDPP_Kernel<Kernel><<<grid, block, Kernel::SMEM_BYTES, stream.getCUDAStream()>>>(
                details, q, k, v, stages, products, softmax, output);
            gpuErrchk(cudaGetLastError());
        } else {
            [[maybe_unused]] constexpr bool reported =
                attention_tmem_detail::reportIOps<QIOp, KIOp, VIOp, Stages, Products, Softmax, OutputIOp>;
        }
    }
};

/* The short FlashAttentionTmemDPP: its executor calls the one of the full type of the IOps it receives. */
template <int HEAD_DIM, int SCORE_COLUMNS, int TILE_KEYS>
struct FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, void, void, void, void, void, void, void, SCORE_COLUMNS,
                             TILE_KEYS> {
private:
    using SelfType = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, void, void, void, void, void, void, void,
                                           SCORE_COLUMNS, TILE_KEYS>;
public:
    FK_STATIC_STRUCT(FlashAttentionTmemDPP, SelfType)
    static constexpr ParArch PAR_ARCH = ParArch::GPU_NVIDIA;
};
template <int HEAD_DIM, int SCORE_COLUMNS, int TILE_KEYS>
struct Executor<FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, void, void, void, void, void, void, void,
                                      SCORE_COLUMNS, TILE_KEYS>> {
private:
    using SelfType = Executor<FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, void, void, void, void, void, void,
                                                    void, SCORE_COLUMNS, TILE_KEYS>>;
public:
    FK_STATIC_STRUCT(Executor, SelfType)
    FK_HOST_FUSE ParArch parArch() { return ParArch::GPU_NVIDIA; }
    template <typename QIOp, typename KIOp, typename VIOp, typename Stages, typename Products, typename Softmax,
              typename OutputIOp>
    FK_HOST_STATIC void executeOperations(Stream_<ParArch::GPU_NVIDIA>& stream, const FlashAttentionMmaDetails& details,
                                          const QIOp& q, const KIOp& k, const VIOp& v, const Stages& stages,
                                          const Products& products, const Softmax& softmax, const OutputIOp& output) {
        Executor<FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, HEAD_DIM, QIOp, KIOp, VIOp, Stages, Products, Softmax,
                                       OutputIOp, SCORE_COLUMNS, TILE_KEYS>>::executeOperations(
            stream, details, q, k, v, stages, products, softmax, output);
    }
};

} // namespace fk

#endif // defined(__NVCC__) || CLANG_HOST_DEVICE

#endif // FK_ATTENTION_FLASH_ATTENTION_TMEM_H
