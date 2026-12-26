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

#define __ONLY_CU__ // This file is only generated and compiled with nvcc, not with the host compiler
#include <tests/main.h>

#include "utest_flash_attention_tmem_cpu_common.h"

#include <fused_kernel/core/execution_model/executors.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(FKL_TEST_TCGEN05)
#include <csignal>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

/* What FlashAttentionTmemDPP assumes about the instructions of tensor memory, one assumption after the other, for the first
 * minutes on a GPU that has them. Every check prints one line: whether the assumption is true, what was checked, and the
 * functions of flash_attention_tmem.h that depend on it. The most basic ones come first, so the first line that fails says
 * where to look.
 *
 * With FKL_TEST_TCGEN05 defined, in a build for sm_100a, sm_103a or sm_110a, the checks run on the GPU. Every build runs them
 * also on the CPU, on the emulated machine of utest_flash_attention_tmem_cpu_common.h: the threads execute the same code,
 * because it uses only the product and the functions of its machine. That run tests the checks. All of them pass on a right
 * machine, and for every assumption there is a machine on which it is false, and its check must find it.
 *
 * The last check is another one: it compares the pair forms of the IOps with the ones for one value, and it runs on any GPU,
 * also in a build without FKL_TEST_TCGEN05. */

// Integers from -2 to 2. Both types have them, and a sum of 128 products of them has at most 10 bits: a result that is not
// exact is wrong, also on tensor cores that keep few bits
template <typename T>
static std::vector<T> smallIntegers(const size_t n, const unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<T> x(n);
    for (T& e : x) {
        const float value = static_cast<float>(rng() % 5) - 2.f;
        if constexpr (sizeof(T) == 1) e.__x = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
        else e = __float2bfloat16(value);
    }
    return x;
}

// ---- The code of one thread of a block -----------------------------------------------------------------------------------

/* Every check has 16 bytes of shared memory after its tiles, as the DPP: the counter of the commits and the address of the
 * tensor memory. S and P are at column 0 of tensor memory and O at column 128, as in the DPP too. */
constexpr int O_AT = 128, CHECK_COLUMNS = 256;

#pragma nv_exec_check_disable
template <typename Machine>
static __host__ __device__ uint32_t startBlock(Machine& machine, const uint32_t phases, const int columns = CHECK_COLUMNS) {
    if (machine.thread() < WARP) machine.allocate(phases + 8, columns);
    if (machine.thread() == 0) machine.startPhases(phases);
    machine.barrier();
    return machine.tensorMemory(phases + 8);
}
#pragma nv_exec_check_disable
template <typename Machine>
static __host__ __device__ void endBlock(Machine& machine, const uint32_t tensor, const int columns = CHECK_COLUMNS) {
    machine.fenceBeforeBarrier();
    machine.barrier();
    if (machine.thread() < WARP) {
        machine.fenceAfterBarrier();
        machine.release(tensor, columns);
    }
}
#pragma nv_exec_check_disable
template <typename Machine>
static __host__ __device__ uint32_t lanesOfWarp(const Machine& machine, const uint32_t tensor) {
    return tensor + (static_cast<uint32_t>(machine.thread() / WARP * WARP) << 16);
}
// 128 rows from x on; the ones from the row number rows on are zeros
#pragma nv_exec_check_disable
template <typename Tile, typename Machine>
static __host__ __device__ void copyTile(Machine& machine, const uint32_t tile, const char* x, const int rows = 128) {
    for (int n = 0; n < Tile::BYTES / 16 / THREADS; ++n) {
        const int from = (n * THREADS + machine.thread()) * 16;
        const bool inside = from / Tile::ROW_B < rows;
        machine.copy(tile + Tile::swizzled(from / Tile::ROW_B, from % Tile::ROW_B), x + (inside ? from : 0), inside);
    }
}

// The address of the tensor memory, as every thread sees it
struct AllocationCheck {
    static constexpr int SMEM_BYTES = 16;
    struct Arguments {
        int columns;
        uint32_t* address;
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t tensor = startBlock(machine, machine.sharedMemory(), x.columns);
        x.address[machine.thread()] = tensor;
        endBlock(machine, tensor, x.columns);
    }
};

// How many times of 4 every thread is the one that executes the products
struct IssuerCheck {
    static constexpr int SMEM_BYTES = 16;
    static constexpr int TIMES = 4;
    struct Arguments {
        int* issued;
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t tensor = startBlock(machine, machine.sharedMemory());
        int issued = 0;
        for (int n = 0; n < TIMES; ++n) {
            issued += machine.issues() ? 1 : 0;
            machine.barrier();
        }
        x.issued[machine.thread()] = issued;
        endBlock(machine, tensor);
    }
};

// Every thread stores its row, 128 columns and then 8, and loads it
struct MovesCheck {
    static constexpr int SMEM_BYTES = 16;
    static constexpr int COLUMNS = 128 + 16;
    struct Arguments {
        bool wait;       // for the stores, before the loads start
        float* row;      // 128 x COLUMNS; the last 8 columns are not stored
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t tensor = startBlock(machine, machine.sharedMemory());
        const uint32_t lanes = lanesOfWarp(machine, tensor);
        float values[128];
        for (int c = 0; c < 128; ++c) values[c] = static_cast<float>(machine.thread() * 1000 + c);
        uint32_t words[8];
        for (int c = 0; c < 8; ++c) words[c] = 0x3f800000u + static_cast<uint32_t>(machine.thread() * 8 + c);   // near 1
        float row[128], end[16];
        machine.store(lanes, values);
        machine.store(lanes + 128, words);
        if (x.wait) machine.waitStores();
        machine.load(row, lanes);
        machine.load(end, lanes + 128);
        machine.waitLoads();
        if (!x.wait) machine.waitStores();
        for (int c = 0; c < 128; ++c) x.row[machine.thread() * COLUMNS + c] = row[c];
        for (int c = 0; c < 16; ++c) x.row[machine.thread() * COLUMNS + 128 + c] = end[c];
        endBlock(machine, tensor);
    }
};

/* D = A B, one product or a sum of them, with every place of A and every order of B: A of 128 rows in shared memory, or
 * packed in tensor memory; B in shared memory as KEYS rows that are the columns of B (as K), or as the rows of B (as V). */
template <typename T, int D, bool A_IN_TENSOR_MEMORY, bool TRANSPOSE_B, int KEYS = 128>
struct ProductsCheck {
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using TileOfA = attention_tmem_detail::SharedTile<D, DEPTH>;
    using TileOfB = attention_tmem_detail::SharedTile<D, DEPTH, KEYS>;
    static constexpr int SMEM_BYTES = TileOfA::BYTES + TileOfB::BYTES + 16;
    static constexpr int N = TRANSPOSE_B ? D : KEYS;
    static constexpr int PRODUCTS = A_IN_TENSOR_MEMORY && TRANSPOSE_B ? KEYS / DEPTH : D / DEPTH;
    static constexpr int D_AT = KEYS > D ? KEYS : D;   // the column of D, where the DPP has O
    // The elements in a row of A
    static constexpr int ROW_OF_A = A_IN_TENSOR_MEMORY ? PRODUCTS * DEPTH : D;
    struct Arguments {
        const char* a;
        const char* b;
        float* d;        // 128 x N
        int products;    // 1 ... PRODUCTS
        int rowsOfA;     // the rows of both tiles from these on are zeros
        int rowsOfB;
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t a = machine.sharedMemory(), b = a + TileOfA::BYTES, phases = b + TileOfB::BYTES;
        const uint32_t tensor = startBlock(machine, phases), lanes = lanesOfWarp(machine, tensor);
        const int thread = machine.thread();
        float d[N];
        for (int c = 0; c < N; ++c) d[c] = NAN;   // the first product must not use the old D
        machine.store(lanes + D_AT, d);
        if constexpr (A_IN_TENSOR_MEMORY) {
            uint32_t words[PRODUCTS * 8];
            for (int w = 0; w < PRODUCTS * 8; ++w) words[w] = reinterpret_cast<const uint32_t*>(x.a)[thread * PRODUCTS * 8 + w];
            machine.store(lanes, words);
        } else {
            copyTile<TileOfA>(machine, a, x.a, x.rowsOfA);
        }
        copyTile<TileOfB>(machine, b, x.b, x.rowsOfB);
        machine.waitStores();
        machine.fenceBeforeBarrier();
        machine.waitCopies();
        machine.fenceProxies();
        machine.barrier();
        if (machine.issues()) {
            machine.fenceAfterBarrier();
            for (int j = 0; j < x.products; ++j) {
                const uint64_t ofA = A_IN_TENSOR_MEMORY ? static_cast<uint64_t>(tensor + j * 8) : TileOfA::columns(a, j * 32);
                const uint64_t ofB = TRANSPOSE_B ? TileOfB::rows(b, j * DEPTH) : TileOfB::columns(b, j * 32);
                static_cast<void>(TmemOperands{ tensor + D_AT, ofA, ofB, 128, N, A_IN_TENSOR_MEMORY, TRANSPOSE_B, j > 0 } |
                                  product);
            }
            machine.commit(phases);
        }
        machine.waitProducts(phases, 0);
        machine.load(d, lanes + D_AT);
        machine.waitLoads();
        for (int c = 0; c < N; ++c) x.d[thread * N + c] = d[c];
        endBlock(machine, tensor);
    }
};

// S = Q K^T with a new K in the same shared memory in every phase: the products must not see the K of the phase before, and
// the wait of a phase must not end with the commit of the one before
template <typename T, int D>
struct PhasesCheck {
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Tile = attention_tmem_detail::SharedTile<D, DEPTH>;
    static constexpr int SMEM_BYTES = 2 * Tile::BYTES + 16;
    static constexpr int PHASES = 16;
    struct Arguments {
        const char* q;
        const char* k;      // PHASES tiles
        const float* s;     // the expected S of every phase
        int* wrong;         // for every thread of every block: how many values, and in which phase the first ones
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t q = machine.sharedMemory(), k = q + Tile::BYTES, phases = k + Tile::BYTES;
        const uint32_t tensor = startBlock(machine, phases), lanes = lanesOfWarp(machine, tensor);
        const int thread = machine.thread();
        int wrong = 0, firstPhase = -1;
        copyTile<Tile>(machine, q, x.q);
        for (int i = 0; i < PHASES; ++i) {
            copyTile<Tile>(machine, k, x.k + static_cast<size_t>(i) * Tile::BYTES);
            machine.waitCopies();
            machine.fenceProxies();
            machine.barrier();
            if (machine.issues()) {
                machine.fenceAfterBarrier();
                for (int j = 0; j < D / DEPTH; ++j) {
                    static_cast<void>(TmemOperands{ tensor, Tile::columns(q, j * 32), Tile::columns(k, j * 32), 128, 128, false,
                                                    false, j > 0 } | product);
                }
                machine.commit(phases);
            }
            machine.waitProducts(phases, i);
            machine.fenceProxies();
            float s[128];
            machine.load(s, lanes);
            machine.waitLoads();
            machine.fenceBeforeBarrier();
            for (int c = 0; c < 128; ++c) wrong += s[c] == x.s[(i * 128 + thread) * 128 + c] ? 0 : 1;
            if (wrong > 0 && firstPhase < 0) firstPhase = i;
        }
        x.wrong[(machine.blockX() * THREADS + thread) * 2] = wrong;
        x.wrong[(machine.blockX() * THREADS + thread) * 2 + 1] = firstPhase;
        endBlock(machine, tensor);
    }
};

// The products of one tile of the DPP, several times: O = P V, and then S = Q K^T over the columns of P without a wait
template <typename T, int D>
struct PairCheck {
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Tile = attention_tmem_detail::SharedTile<D, DEPTH>;
    static constexpr int SMEM_BYTES = 3 * Tile::BYTES + 16;
    static constexpr int TIMES = 32, WORDS = 128 / DEPTH * 8;
    struct Arguments {
        const char* q;
        const char* k;
        const char* v;
        const uint32_t* p;    // 128 x WORDS
        const float* s;       // the expected S, 128 x 128, and O, 128 x D
        const float* o;
        int* wrong;           // for every thread of every block: how many values of O and of S
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t q = machine.sharedMemory(), k = q + Tile::BYTES, v = k + Tile::BYTES, phases = v + Tile::BYTES;
        const uint32_t tensor = startBlock(machine, phases), lanes = lanesOfWarp(machine, tensor);
        const int thread = machine.thread();
        copyTile<Tile>(machine, q, x.q);
        copyTile<Tile>(machine, k, x.k);
        copyTile<Tile>(machine, v, x.v);
        machine.waitCopies();
        machine.fenceProxies();
        uint32_t words[WORDS];
        for (int w = 0; w < WORDS; ++w) words[w] = x.p[thread * WORDS + w];
        int wrongO = 0, wrongS = 0;
        for (int n = 0; n < TIMES; ++n) {
            machine.store(lanes, words);
            machine.waitStores();
            machine.fenceBeforeBarrier();
            machine.barrier();
            if (machine.issues()) {
                machine.fenceAfterBarrier();
                for (int j = 0; j < 128 / DEPTH; ++j) {
                    static_cast<void>(TmemOperands{ tensor + O_AT, tensor + j * 8, Tile::rows(v, j * DEPTH), 128, D, true, true,
                                                    j > 0 } | product);
                }
                for (int j = 0; j < D / DEPTH; ++j) {
                    static_cast<void>(TmemOperands{ tensor, Tile::columns(q, j * 32), Tile::columns(k, j * 32), 128, 128, false,
                                                    false, j > 0 } | product);
                }
                machine.commit(phases);
            }
            machine.waitProducts(phases, n);
            float s[128], o[D];
            machine.load(s, lanes);
            machine.load(o, lanes + O_AT);
            machine.waitLoads();
            for (int c = 0; c < D; ++c) wrongO += o[c] == x.o[thread * D + c] ? 0 : 1;
            for (int c = 0; c < 128; ++c) wrongS += s[c] == x.s[thread * 128 + c] ? 0 : 1;
        }
        x.wrong[(machine.blockX() * THREADS + thread) * 2] = wrongO;
        x.wrong[(machine.blockX() * THREADS + thread) * 2 + 1] = wrongS;
        endBlock(machine, tensor);
    }
};

// D = A B + C with ones in A and B, and 2^(j % 32) in the column j of C: what D has more than C
template <typename T>
struct SumCheck {
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Tile = attention_tmem_detail::SharedTile<64, DEPTH>;
    static constexpr int SMEM_BYTES = Tile::BYTES + 16;
    struct Arguments {
        const char* ones;
        float* kept;     // 128 x 128
    };
    #pragma nv_exec_check_disable
    template <typename Product>
    static __host__ __device__ void exec(const Product& product, const Arguments& x) {
        auto machine = Product::Operation::machine(product);
        const uint32_t ones = machine.sharedMemory(), phases = ones + Tile::BYTES;
        const uint32_t tensor = startBlock(machine, phases), lanes = lanesOfWarp(machine, tensor);
        float c[128], d[128];
        for (int j = 0; j < 128; ++j) c[j] = static_cast<float>(1u << (j % 32));
        machine.store(lanes + O_AT, c);
        copyTile<Tile>(machine, ones, x.ones);
        machine.waitStores();
        machine.fenceBeforeBarrier();
        machine.waitCopies();
        machine.fenceProxies();
        machine.barrier();
        if (machine.issues()) {
            machine.fenceAfterBarrier();
            const uint64_t matrix = Tile::columns(ones, 0);
            static_cast<void>(TmemOperands{ tensor + O_AT, matrix, matrix, 128, 128, false, false, true } | product);
            machine.commit(phases);
        }
        machine.waitProducts(phases, 0);
        machine.load(d, lanes + O_AT);
        machine.waitLoads();
        for (int j = 0; j < 128; ++j) x.kept[machine.thread() * 128 + j] = d[j] - c[j];
        endBlock(machine, tensor);
    }
};

// ---- Where the checks run -------------------------------------------------------------------------------------------------

class OnCpu {
    CpuBlock& block;
public:
    static constexpr bool GPU = false;
    static constexpr int BLOCKS = 1;
    template <typename T>
    struct Buffer {
        std::vector<T> host;
        T* ptr;
        explicit Buffer(const std::vector<T>& x) : host(x), ptr(host.data()) {}
        explicit Buffer(const size_t n) : host(n), ptr(host.data()) {
            std::memset(static_cast<void*>(ptr), 0xff, n * sizeof(T));
        }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        const std::vector<T>& download() const { return host; }
    };
    explicit OnCpu(CpuBlock& cpuBlock) : block(cpuBlock) {}

    template <typename T, typename Check>
    void run(const typename Check::Arguments& arguments, const int blocks = 1) {
        const auto product = CpuProduct<T>::build(&block);
        onThreadsOfBlock([&](const int thread) {
            for (int x = 0; x < blocks; ++x) {
                if (thread == 0) {
                    block.start(x, 0, blocks, Check::SMEM_BYTES);
                    block.operands[0] = { nullptr, reinterpret_cast<const char*>(UINTPTR_MAX) };   // not a rule of these checks
                }
                block.all.meet(THREADS);
                Check::exec(product, arguments);
                block.all.meet(THREADS);
                if (thread == 0) block.end();
                block.all.meet(THREADS);
            }
        });
    }
};

#if defined(FKL_TEST_TCGEN05)
template <typename Check, typename ProductIOp>
__global__ void checkKernel(const ProductIOp product, const typename Check::Arguments arguments) {
    Check::exec(product, arguments);
}

class OnGpu {
public:
    static constexpr bool GPU = true;
    static constexpr int BLOCKS = 512;   // for the checks that depend on time: several for every SM
    template <typename T>
    using Buffer = DeviceBuffer<T>;

    template <typename T, typename Check>
    void run(const typename Check::Arguments& arguments, const int blocks = 1) {
        const auto product = MmaTmem<T>::build();
        using ProductIOp = std::decay_t<decltype(product)>;
        gpuErrchk(cudaFuncSetAttribute(checkKernel<Check, ProductIOp>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       Check::SMEM_BYTES));
        checkKernel<Check, ProductIOp><<<blocks, THREADS, Check::SMEM_BYTES>>>(product, arguments);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    }
};
#endif

// ---- The checks: what they give to the threads, and what they expect -------------------------------------------------------

struct Result {
    bool ok;
    std::string text;   // what is wrong, or something to know
};

// Compares a matrix with the expected one: nothing if they are equal. A NaN is right only if a NaN is expected
static std::string wrongValues(const std::vector<float>& got, const std::vector<float>& expected, const int columns) {
    size_t wrong = 0, first = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] == expected[i] || (std::isnan(got[i]) && std::isnan(expected[i]))) continue;
        if (wrong++ == 0) first = i;
    }
    if (wrong == 0) return "";
    return std::to_string(wrong) + " of " + std::to_string(got.size()) + " values are wrong, the first in row " +
           std::to_string(first / columns) + ", column " + std::to_string(first % columns) + ": " + std::to_string(got[first]) +
           " instead of " + std::to_string(expected[first]);
}

template <typename Place>
static Result testAllocation(Place& place, const int columns) {
    typename Place::template Buffer<uint32_t> address(THREADS);
    place.template run<__nv_bfloat16, AllocationCheck>({ columns, address.ptr });
    const std::vector<uint32_t> got = address.download();
    const uint32_t lane = got[0] >> 16, column = got[0] & 0xffff;
    const bool same = std::all_of(got.begin(), got.end(), [&](const uint32_t x) { return x == got[0]; });
    return { same && lane == 0 && column + columns <= TENSOR_COLUMNS,
             "lane " + std::to_string(lane) + ", column " + std::to_string(column) +
                 (same ? "" : ", not the same in all the threads") };
}

template <typename Place>
static Result testIssuer(Place& place) {
    typename Place::template Buffer<int> issued(THREADS);
    place.template run<__nv_bfloat16, IssuerCheck>({ issued.ptr });
    std::string threads;
    bool always = true;
    const std::vector<int> got = issued.download();
    for (int t = 0; t < THREADS; ++t) {
        if (got[t] == 0) continue;
        threads += (threads.empty() ? "thread " : ", ") + std::to_string(t);
        always = always && got[t] == IssuerCheck::TIMES;
    }
    const bool one = std::count(got.begin(), got.end(), 0) == THREADS - 1;
    return { one && always, (threads.empty() ? "no thread" : threads) + (always ? "" : ", not always the same") };
}

template <typename Place>
static Result testMoves(Place& place, const bool wait) {
    constexpr int COLUMNS = MovesCheck::COLUMNS;
    typename Place::template Buffer<float> row(static_cast<size_t>(THREADS) * COLUMNS);
    place.template run<__nv_bfloat16, MovesCheck>({ wait, row.ptr });
    std::vector<float> got = row.download(), expected(got.size());
    for (int t = 0; t < THREADS; ++t) {
        for (int c = 0; c < COLUMNS; ++c) {
            expected[t * COLUMNS + c] = c < 128 ? static_cast<float>(t * 1000 + c) : asFloat(0x3f800000u + t * 8 + c - 128);
            if (c >= 128 + 8) expected[t * COLUMNS + c] = got[t * COLUMNS + c] = 0.f;   // nobody stored these
        }
    }
    const std::string wrong = wrongValues(got, expected, COLUMNS);
    return { wrong.empty(), wrong };
}

// D = A B of matrices of elements, A by rows and B by columns
static std::vector<float> productOf(const std::vector<float>& a, const std::vector<float>& b, const int k) {
    const size_t m = a.size() / k, n = b.size() / k;
    std::vector<float> d(m * n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float sum = 0.f;
            for (int e = 0; e < k; ++e) sum += a[i * k + e] * b[j * k + e];
            d[i * n + j] = sum;
        }
    }
    return d;
}

// What the products read from a tile in shared memory: count vectors of products * DEPTH elements
template <typename Tile, typename T>
static std::vector<float> readTile(const std::vector<T>& x, const int rows, const int count, const int products,
                                   const bool transposed, const Reading reading) {
    constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    std::vector<char> shared(Tile::BYTES, 0);
    const char* const bytes = reinterpret_cast<const char*>(x.data());
    for (int from = 0; from < rows * Tile::ROW_B; from += 16) {
        std::memcpy(&shared[Tile::swizzled(from / Tile::ROW_B, from % Tile::ROW_B)], bytes + from, 16);
    }
    std::vector<float> elements(static_cast<size_t>(count) * products * DEPTH, NAN);
    for (int j = 0; j < products; ++j) {
        const uint64_t descriptor = transposed ? Tile::rows(0, j * DEPTH) : Tile::columns(0, j * 32);
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < DEPTH; ++k) {
                const size_t at = elementAddress(descriptor, transposed, i, k, sizeof(T), reading);
                T value;
                if (at + sizeof(T) > shared.size()) continue;
                std::memcpy(static_cast<void*>(&value), &shared[at], sizeof(T));
                elements[(static_cast<size_t>(i) * products + j) * DEPTH + k] = valueOf(value);
            }
        }
    }
    return elements;
}
static std::string nameOf(const std::string& matrix, const Reading reading) {
    return std::string(reading.swizzle ? "" : " " + matrix + " without the swizzle") +
           (reading.strides ? "" : " " + matrix + " with its strides exchanged") +
           (reading.order ? "" : " " + matrix + " in the other order");
}

template <typename T, int D, bool A_IN_TENSOR_MEMORY, bool TRANSPOSE_B, int KEYS = 128, typename Place>
static Result testProducts(Place& place, const int products, const int rowsOfA = 128, const int rowsOfB = KEYS) {
    using Check = ProductsCheck<T, D, A_IN_TENSOR_MEMORY, TRANSPOSE_B, KEYS>;
    constexpr int N = Check::N;
    const int k = products * Check::DEPTH;
    const std::vector<T> a = smallIntegers<T>(128 * Check::ROW_OF_A, 1), b = smallIntegers<T>(KEYS * D, 2);
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    typename Place::template Buffer<float> d(128 * N);
    place.template run<T, Check>({ reinterpret_cast<const char*>(bufferA.ptr), reinterpret_cast<const char*>(bufferB.ptr), d.ptr,
                                   products, rowsOfA, rowsOfB });
    const std::vector<float> got = d.download();

    std::vector<float> elementsOfA(static_cast<size_t>(128) * k), elementsOfB(static_cast<size_t>(N) * k);
    for (int i = 0; i < 128; ++i) {
        for (int e = 0; e < k; ++e) elementsOfA[i * k + e] = i < rowsOfA ? valueOf(a[i * Check::ROW_OF_A + e]) : 0.f;
    }
    for (int j = 0; j < N; ++j) {
        for (int e = 0; e < k; ++e) {
            const int row = TRANSPOSE_B ? e : j, column = TRANSPOSE_B ? j : e;
            elementsOfB[j * k + e] = row < rowsOfB ? valueOf(b[row * D + column]) : 0.f;
        }
    }
    std::string wrong = wrongValues(got, productOf(elementsOfA, elementsOfB, k), N);
    if (wrong.empty()) return { true, "" };
    // Is it the result of another reading of the tiles?
    for (int n = 1; n < 64; ++n) {
        const Reading ofA{ (n & 8) == 0, (n & 16) == 0, (n & 32) == 0 }, ofB{ (n & 1) == 0, (n & 2) == 0, (n & 4) == 0 };
        if (A_IN_TENSOR_MEMORY && n >= 8) break;
        const std::vector<float> readA =
            A_IN_TENSOR_MEMORY ? elementsOfA : readTile<typename Check::TileOfA>(a, rowsOfA, 128, products, false, ofA);
        const std::vector<float> readB = readTile<typename Check::TileOfB>(b, rowsOfB, N, products, TRANSPOSE_B, ofB);
        if (wrongValues(got, productOf(readA, readB, k), N).empty()) {
            const std::string nameOfA = nameOf("A", ofA), nameOfB = nameOf("B", ofB);
            return { false, wrong + ". It is the result of" + nameOfA + (nameOfA.empty() || nameOfB.empty() ? "" : " and") + nameOfB };
        }
    }
    return { false, wrong };
}

// The sum of the wrong values of all the threads, in pairs of numbers
static std::pair<long, long> sumOfPairs(const std::vector<int>& x) {
    std::pair<long, long> sum{ 0, 0 };
    for (size_t i = 0; i < x.size(); i += 2) {
        sum.first += x[i];
        sum.second += x[i + 1];
    }
    return sum;
}
template <typename T>
static std::vector<float> valuesOf(const std::vector<T>& x, const size_t first, const size_t n) {
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i) values[i] = valueOf(x[first + i]);
    return values;
}

template <typename T, int D, typename Place>
static Result testPhases(Place& place) {
    using Check = PhasesCheck<T, D>;
    constexpr size_t TILE = static_cast<size_t>(128) * D;
    const std::vector<T> q = smallIntegers<T>(TILE, 3), k = smallIntegers<T>(Check::PHASES * TILE, 4);
    std::vector<float> s;
    for (int i = 0; i < Check::PHASES; ++i) {
        const std::vector<float> ofPhase = productOf(valuesOf(q, 0, TILE), valuesOf(k, i * TILE, TILE), D);
        s.insert(s.end(), ofPhase.begin(), ofPhase.end());
    }
    const typename Place::template Buffer<T> bufferQ(q), bufferK(k);
    const typename Place::template Buffer<float> bufferS(s);
    typename Place::template Buffer<int> wrong(static_cast<size_t>(Place::BLOCKS) * THREADS * 2);
    place.template run<T, Check>({ reinterpret_cast<const char*>(bufferQ.ptr), reinterpret_cast<const char*>(bufferK.ptr),
                                   bufferS.ptr, wrong.ptr }, Place::BLOCKS);
    long count = 0, threads = 0;
    int firstPhase = Check::PHASES;
    const std::vector<int> got = wrong.download();
    for (size_t i = 0; i < got.size(); i += 2) {
        if (got[i] == 0) continue;
        count += got[i];
        ++threads;
        firstPhase = std::min(firstPhase, got[i + 1]);
    }
    return { threads == 0, threads == 0 ? "" : std::to_string(count) + " wrong values in " + std::to_string(threads) +
                                                   " threads, the first ones in phase " + std::to_string(firstPhase) };
}

template <typename T, int D, typename Place>
static Result testPair(Place& place) {
    using Check = PairCheck<T, D>;
    constexpr size_t TILE = static_cast<size_t>(128) * D;
    const std::vector<T> q = smallIntegers<T>(TILE, 5), k = smallIntegers<T>(TILE, 6), v = smallIntegers<T>(TILE, 7),
                         p = smallIntegers<T>(128 * 128, 8);
    const std::vector<float> s = productOf(valuesOf(q, 0, TILE), valuesOf(k, 0, TILE), D);
    std::vector<float> columnsOfV(TILE);
    for (int key = 0; key < 128; ++key) {
        for (int e = 0; e < D; ++e) columnsOfV[e * 128 + key] = valueOf(v[key * D + e]);
    }
    const std::vector<float> o = productOf(valuesOf(p, 0, p.size()), columnsOfV, 128);
    const typename Place::template Buffer<T> bufferQ(q), bufferK(k), bufferV(v), bufferP(p);
    const typename Place::template Buffer<float> bufferS(s), bufferO(o);
    typename Place::template Buffer<int> wrong(static_cast<size_t>(Place::BLOCKS) * THREADS * 2);
    place.template run<T, Check>({ reinterpret_cast<const char*>(bufferQ.ptr), reinterpret_cast<const char*>(bufferK.ptr),
                                   reinterpret_cast<const char*>(bufferV.ptr), reinterpret_cast<const uint32_t*>(bufferP.ptr),
                                   bufferS.ptr, bufferO.ptr, wrong.ptr }, Place::BLOCKS);
    const std::pair<long, long> count = sumOfPairs(wrong.download());
    return { count.first == 0 && count.second == 0,
             count.first == 0 && count.second == 0 ? "" : std::to_string(count.first) + " wrong values of O and " +
                                                              std::to_string(count.second) + " of S" };
}

// The bits are enough if the sum of testPeakedRow (utest_flash_attention_tmem.h) is right without the third product: 19
template <typename T, typename Place>
static Result testSum(Place& place) {
    constexpr int DEPTH = SumCheck<T>::DEPTH;
    std::vector<T> ones(static_cast<size_t>(128) * 64);
    for (T& e : ones) {
        if constexpr (sizeof(T) == 1) e.__x = __nv_cvt_float_to_fp8(1.f, __NV_SATFINITE, __NV_E4M3);
        else e = __float2bfloat16(1.f);
    }
    const typename Place::template Buffer<T> buffer(ones);
    typename Place::template Buffer<float> kept(128 * 128);
    place.template run<T, SumCheck<T>>({ reinterpret_cast<const char*>(buffer.ptr), kept.ptr });
    const std::vector<float> got = kept.download();
    int bits = 32;
    for (int i = 0; i < 128 * 128; ++i) {
        if (got[i] != static_cast<float>(DEPTH)) bits = std::min(bits, i % 128 % 32);
    }
    return { bits >= 19, "products of 1 are lost in a sum of 2^" + std::to_string(bits) +
                             (bits >= 19 ? "" : ": give the call its third product, Add<float, float, float, UnaryType>") };
}

#if defined(FKL_TEST_TCGEN05)
// ---- The blocks of the DPP on the SMs of the GPU ---------------------------------------------------------------------------

// The cycles of a block of FlashAttentionTmemDPP: from its allocation to its release, and what its first thread waited for
struct BlockTimes {
    long long begin, end, products, copies, barriers;
    int processor;
};

// The machine of MmaTmem, with a clock. KEEPS_PERMIT: the block gives up its right to allocate only at its end
template <bool KEEPS_PERMIT>
struct TimedMachine : TmemMachine {
    BlockTimes* blocks;
    BlockTimes times{};
    __device__ explicit TimedMachine(BlockTimes* ofBlocks) : blocks(ofBlocks) {}

    __device__ void allocate(const uint32_t at, const int columns) const {
        if constexpr (KEEPS_PERMIT) {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                         :: "r"(at), "r"(columns) : "memory");
        } else {
            TmemMachine::allocate(at, columns);
        }
    }
    __device__ uint32_t tensorMemory(const uint32_t at) {
        const uint32_t address = TmemMachine::tensorMemory(at);
        times.begin = clock64();
        return address;
    }
    __device__ void waitProducts(const uint32_t at, const int phase) {
        const long long start = clock64();
        TmemMachine::waitProducts(at, phase);
        times.products += clock64() - start;
    }
    __device__ void waitCopies() {
        const long long start = clock64();
        TmemMachine::waitCopies();
        times.copies += clock64() - start;
    }
    __device__ void barrier() {
        const long long start = clock64();
        TmemMachine::barrier();
        times.barriers += clock64() - start;
    }
    __device__ void release(const uint32_t address, const int columns) {
        if (threadIdx.x == 0) {
            times.end = clock64();
            asm volatile("mov.u32 %0, %%smid;" : "=r"(times.processor));
            blocks[blockIdx.y * gridDim.x + blockIdx.x] = times;
        }
        TmemMachine::release(address, columns);
        if constexpr (KEEPS_PERMIT) asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
};
template <typename T, bool KEEPS_PERMIT>
struct TimedProduct {
private:
    using SelfType = TimedProduct<T, KEEPS_PERMIT>;
public:
    FK_STATIC_STRUCT(TimedProduct, SelfType)
    static constexpr int DEPTH = MmaTmem<T>::DEPTH;
    using Parent = BinaryOperation<TmemOperands, BlockTimes*, uint32_t, TimedProduct<T, KEEPS_PERMIT>>;
    DECLARE_BINARY_PARENT
    FK_DEVICE_STATIC TimedMachine<KEEPS_PERMIT> machine(const InstantiableType& iop) {
        return TimedMachine<KEEPS_PERMIT>(iop.params);
    }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType&) { return MmaTmem<T>::exec(input); }
};

struct BlocksOnGpu {
    int atOnce = 0;               // the most blocks that had their tensor memory at the same time on one SM
    double cyclesOfTile = 0.0;    // for 128 keys in a block: a tile of 128, or two of 64
    double products = 0.0, copies = 0.0, barriers = 0.0;   // the parts of them
};
static BlocksOnGpu blocksOf(const std::vector<BlockTimes>& times, const int tiles) {
    BlocksOnGpu result;
    double all = 0.0;
    for (const BlockTimes& block : times) {
        int others = 0;   // the blocks that are there when this one begins
        for (const BlockTimes& x : times) {
            others += x.processor == block.processor && x.begin <= block.begin && x.end > block.begin ? 1 : 0;
        }
        result.atOnce = std::max(result.atOnce, others);
        all += static_cast<double>(block.end - block.begin);
        result.products += static_cast<double>(block.products);
        result.copies += static_cast<double>(block.copies);
        result.barriers += static_cast<double>(block.barriers);
    }
    result.products /= all;
    result.copies /= all;
    result.barriers /= all;
    result.cyclesOfTile = all / static_cast<double>(times.size()) / tiles;
    return result;
}

// mostThatFit: the blocks that have shared memory, registers and tensor memory on one SM
template <typename T, int D, int TILE_KEYS, bool KEEPS_PERMIT>
static BlocksOnGpu runBlocks(int& mostThatFit) {
    const FlashAttentionMmaDetails details{ 128, 1024, 1024, false };
    const size_t n = static_cast<size_t>(details.batchHeads) * details.seqK * D;
    const DeviceBuffer<T> x(smallIntegers<T>(n, 9));
    const DeviceBuffer<float> o(n);
    const DeviceBuffer<BlockTimes> times(static_cast<size_t>(details.batchHeads) * details.seqQ / 128);
    const auto read = makeAttentionRead<T>(x.ptr, details.batchHeads, details.seqK, D);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    const auto product = TimedProduct<T, KEEPS_PERMIT>::build(times.ptr);
    const auto products = make_tuple(product, product);
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D));
    const auto softmax = softmaxOfPairs<T>(scale2, 1.f, KeepScore::build(), MaskOutsideScore::build(),
                                           Exp2ScaledProbabilityPair::build(scale2));
    const auto output = PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(o.ptr), PtrDims<ND::_3D>(D / 2, details.seqQ, details.batchHeads, 1, D * sizeof(float)) });
    using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, D, std::decay_t<decltype(read)>, std::decay_t<decltype(read)>,
                                      std::decay_t<decltype(read)>, std::decay_t<decltype(stages)>,
                                      std::decay_t<decltype(products)>, std::decay_t<decltype(softmax)>,
                                      std::decay_t<decltype(output)>, TILE_KEYS, TILE_KEYS>;
    Stream stream;
    executeOperations<DPP>(stream, details, read, read, read, stages, products, softmax, output);
    stream.sync();
    gpuErrchk(cudaGetLastError());
    mostThatFit = std::min(attention_mma_detail::blocksPerMultiprocessor<DPP>(typename DPP::KernelArguments{}),
                           TENSOR_COLUMNS / DPP::COLUMNS);
    return blocksOf(times.download(), details.seqK / 128);
}

template <typename T, int D, int TILE_KEYS = 128>
static Result testBlocks() {
    int expected = 0;
    const BlocksOnGpu blocks = runBlocks<T, D, TILE_KEYS, false>(expected), kept = runBlocks<T, D, TILE_KEYS, true>(expected);
    const auto number = [](const double x) { return std::to_string(static_cast<int>(x + 0.5)); };
    return { blocks.atOnce >= expected,
             number(blocks.atOnce) + " at once, " + number(expected) + " expected (" + number(kept.atOnce) +
                 " if they keep the right to allocate); " + number(blocks.cyclesOfTile) + " cycles for 128 keys, waiting " +
                 "for the products " + number(100.0 * blocks.products) + " %, the copies " + number(100.0 * blocks.copies) +
                 " %, the barriers " + number(100.0 * blocks.barriers) + " %" };
}
#endif

// ---- The pair forms of the IOps ------------------------------------------------------------------------------------------

/* The IOps of the softmax have pair forms because sm_100 and sm_103 have fp32 instructions for two values. Do they give the
 * bits of the IOps for one value, and are they faster? For the second question a block computes the same fma twice, one
 * value at a time and two at a time. The other GPUs have no such instructions: there a pair is two of them, and the cycles
 * are the same. */
static const std::string PAIR_FORMS = "the pair forms give the bits of the IOps for one value",
                         OF_PAIR_FORMS = "AttentionInitPair to InvSumPair, PackE4m3x4AtOnce (attention_operations.h)";

// Thread i compares the results for the values 2 i and 2 i + 1 of x, and of y for the sums. different: how many threads find
// another bit in the probability, in the one of a tile that crosses the shape, in the sum, in the product with a factor, and
// in the word of four e4m3 from PackE4m3x4AtOnce
static __global__ void comparePairs(const float* x, const float* y, const int n, const float scale, int* different) {
    const int i = 2 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float a = x[i], b = x[i + 1], c = y[i], d = y[i + 1];
    const float2 ab = make_float2(a, b);
    const float2 pairs[] = { Exp2ScaledProbabilityPair::exec(make_tuple(ab, c), scale),
                             Exp2ScaledEdgeProbabilityPair::exec(make_tuple(ab, c), scale),
                             AddPair::exec(make_tuple(ab, make_float2(c, d))), MulPair::exec(make_tuple(ab, c)) };
    const float2 expected[] = {
        make_float2(Exp2ScaledProbability::exec(make_tuple(a, c), scale),
                    Exp2ScaledProbability::exec(make_tuple(b, c), scale)),
        make_float2(Exp2ScaledEdgeProbability::exec(make_tuple(a, c), scale),
                    Exp2ScaledEdgeProbability::exec(make_tuple(b, c), scale)),
        make_float2(Add<float, float, float, UnaryType>::exec(make_tuple(a, c)),
                    Add<float, float, float, UnaryType>::exec(make_tuple(b, d))),
        make_float2(Mul<float, float, float, UnaryType>::exec(make_tuple(a, c)),
                    Mul<float, float, float, UnaryType>::exec(make_tuple(b, c)))
    };
    const auto isOther = [](const float u, const float w) {
        return __float_as_uint(u) != __float_as_uint(w) && !(isnan(u) && isnan(w));
    };
    for (int r = 0; r < 4; ++r) {
        if (isOther(pairs[r].x, expected[r].x) || isOther(pairs[r].y, expected[r].y)) atomicAdd(different + r, 1);
    }
    const auto four = make_tuple(a, b, c, d);
    if (PackE4m3x4AtOnce::exec(four) != PackE4m3x4::exec(four)) atomicAdd(different + 4, 1);
}

// v a + b for two values: with one fma for both, if the compiler has it for this GPU, or with two
template <bool PAIR>
static __device__ float2 fmaOfTwo(const float2 v, const float a, const float b) {
#if defined(FK_HAS_FFMA2)
    if constexpr (PAIR) return __ffma2_rn(v, make_float2(a, a), make_float2(b, b));
    else
#endif
    return make_float2(fmaf(v.x, a, b), fmaf(v.y, a, b));
}

// The cycles of every thread for FMA_STEPS fma of each of its FMA_VALUES values: v = v a + b
constexpr int FMA_VALUES = 16, FMA_STEPS = 1024;
template <bool PAIRS>
static __global__ void timeFma(const float a, const float b, float* values, long long* cycles) {
    float v[FMA_VALUES];
    for (int j = 0; j < FMA_VALUES; ++j) v[j] = values[threadIdx.x * FMA_VALUES + j];
    // the values are in registers before the clock is read, and the clock is read after the last fma
    const auto waitForValues = [&v] {
        #pragma unroll
        for (int j = 0; j < FMA_VALUES; ++j) asm volatile("" :: "f"(v[j]));
    };
    // The first round loads the instructions, the second one counts: both have to be the same code
    #pragma unroll 1
    for (int round = 0; round < 2; ++round) {
        waitForValues();
        __syncthreads();
        const long long start = clock64();
        #pragma unroll 8
        for (int n = 0; n < FMA_STEPS; ++n) {
            #pragma unroll
            for (int j = 0; j < FMA_VALUES; j += 2) {
                const float2 r = fmaOfTwo<PAIRS>(make_float2(v[j], v[j + 1]), a, b);
                v[j] = r.x;
                v[j + 1] = r.y;
            }
        }
        waitForValues();
        cycles[threadIdx.x] = clock64() - start;
    }
    for (int j = 0; j < FMA_VALUES; ++j) values[threadIdx.x * FMA_VALUES + j] = v[j];
}

static Result testPairForms() {
    // Scores and maxima as the ones of an attention, some of them outside the shape, and any other float
    constexpr int N = 1 << 21;
    std::mt19937 rng(10);
    std::uniform_real_distribution<float> scores(-1000.f, 1000.f);
    std::vector<float> x(N), y(N);
    for (int i = 0; i < N; ++i) {
        const uint32_t bits[] = { static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()) };
        if (i % 4 < 2) {
            x[i] = rng() % 8 == 0 ? -FLT_MAX : scores(rng);
            y[i] = scores(rng) * 0.02f;
        } else {
            std::memcpy(&x[i], &bits[0], sizeof(float));
            std::memcpy(&y[i], &bits[1], sizeof(float));
        }
    }
    const DeviceBuffer<float> deviceX(x), deviceY(y);
    const DeviceBuffer<int> different(std::vector<int>(5, 0));
    comparePairs<<<N / 2 / THREADS, THREADS>>>(deviceX.ptr, deviceY.ptr, N, 0.02f, different.ptr);
    // The same values one at a time and in pairs, on one SM
    std::vector<float> start(static_cast<size_t>(THREADS) * FMA_VALUES);
    for (float& value : start) value = scores(rng);
    const DeviceBuffer<float> single(start), paired(start);
    const DeviceBuffer<long long> cyclesOfSingle(THREADS), cyclesOfPaired(THREADS);
    timeFma<false><<<1, THREADS>>>(0.999f, 0.001f, single.ptr, cyclesOfSingle.ptr);
    timeFma<true><<<1, THREADS>>>(0.999f, 0.001f, paired.ptr, cyclesOfPaired.ptr);
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaGetLastError());
    const std::vector<int> count = different.download();
    const bool sameFma = single.download() == paired.download();
    const auto longest = [](const std::vector<long long>& c) { return *std::max_element(c.begin(), c.end()); };
    const long long one = longest(cyclesOfSingle.download()), two = longest(cyclesOfPaired.download());
    std::string text;
    const char* const names[] = { "probability", "edge probability", "sum", "product with a factor", "word of four e4m3" };
    for (int r = 0; r < 5; ++r) {
        if (count[r] != 0) {
            text += std::to_string(count[r]) + " of " + std::to_string(N / 2) + " pairs differ in the " + names[r] + ", ";
        }
    }
    if (!sameFma) text += "the fma differ, ";
    const int ratio = static_cast<int>(1000.0 * static_cast<double>(two) / static_cast<double>(one) + 0.5);
    text += std::to_string(FMA_VALUES * FMA_STEPS) + " fma of a thread take " + std::to_string(one) +
            " cycles one at a time and " + std::to_string(two) + " in pairs, " + std::to_string(ratio / 1000) + "." +
            std::to_string(1000 + ratio % 1000).substr(1) + " of them";
    return { sameFma && std::all_of(count.begin(), count.end(), [](const int c) { return c == 0; }), text };
}

// ---- The list of the checks -------------------------------------------------------------------------------------------------

template <typename Place>
struct Check {
    std::string what;
    std::string functions;   // of flash_attention_tmem.h
    std::function<Result(Place&)> run;
};
template <typename T, int D>
struct Case {
    using Type = T;
    static constexpr int HEAD_DIM = D;
};

template <typename Place>
static std::vector<Check<Place>> allChecks() {
    using Fp8 = __nv_fp8_e4m3;
    using Bf16 = __nv_bfloat16;
    std::vector<Check<Place>> checks;
    const auto forCases = [&](const std::string& what, const std::string& functions, const auto& test) {
        checks.push_back({ what + ", e4m3, D 64", functions, [test](Place& place) { return test(place, Case<Fp8, 64>{}); } });
        checks.push_back({ what + ", e4m3, D 128", functions, [test](Place& place) { return test(place, Case<Fp8, 128>{}); } });
        checks.push_back({ what + ", bf16, D 64", functions, [test](Place& place) { return test(place, Case<Bf16, 64>{}); } });
        checks.push_back({ what + ", bf16, D 128", functions, [test](Place& place) { return test(place, Case<Bf16, 128>{}); } });
    };
    checks.push_back({ "allocation of 256 columns", "TmemMachine::allocate, tensorMemory, release",
                       [](Place& place) { return testAllocation(place, 256); } });
    checks.push_back({ "allocation of 512 columns", "TmemMachine::allocate, tensorMemory, release",
                       [](Place& place) { return testAllocation(place, 512); } });
    checks.push_back({ "one thread executes the products, always the same", "TmemMachine::issues",
                       [](Place& place) { return testIssuer(place); } });
    checks.push_back({ "store, wait, load", "TmemMachine::store, waitStores, load, waitLoads",
                       [](Place& place) { return testMoves(place, true); } });
    checks.push_back({ "store and load without a wait between them", "TmemMachine::load, the comment on pipelined moves",
                       [](Place& place) { return testMoves(place, false); } });
    forCases("one product, A and B from shared memory",
             "MmaTmem::exec, instruction; SharedTile::columns, swizzled; TmemMachine::copy, fenceProxies, commit, waitProducts",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testProducts<typename C::Type, C::HEAD_DIM, false, false>(place, 1);
             });
    forCases("the sum of the products S = Q K^T", "MmaTmem::exec (accumulate); FlashAttentionTmemDPP::multiplyQK",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testProducts<typename C::Type, C::HEAD_DIM, false, false>(
                     place, ProductsCheck<typename C::Type, C::HEAD_DIM, false, false>::PRODUCTS);
             });
    checks.push_back({ "rows past the end are zeros, e4m3, D 64", "TmemMachine::copy (inside = false)", [](Place& place) {
        return testProducts<Fp8, 64, false, false>(place, ProductsCheck<Fp8, 64, false, false>::PRODUCTS, 100, 67);
    } });
    forCases("A from tensor memory",
             "MmaTmem::exec (aInTensorMemory); TmemMachine::fenceBeforeBarrier, fenceAfterBarrier; the PACK IOps",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testProducts<typename C::Type, C::HEAD_DIM, true, false>(
                     place, ProductsCheck<typename C::Type, C::HEAD_DIM, true, false>::PRODUCTS);
             });
    forCases("B transposed", "MmaTmem::instruction (transposeB); SharedTile::rows", [](Place& place, const auto c) {
        using C = std::decay_t<decltype(c)>;
        return testProducts<typename C::Type, C::HEAD_DIM, false, true>(
            place, ProductsCheck<typename C::Type, C::HEAD_DIM, false, true>::PRODUCTS);
    });
    forCases("the products O = P V", "FlashAttentionTmemDPP::multiplyPV", [](Place& place, const auto c) {
        using C = std::decay_t<decltype(c)>;
        return testProducts<typename C::Type, C::HEAD_DIM, true, true>(
            place, ProductsCheck<typename C::Type, C::HEAD_DIM, true, true>::PRODUCTS);
    });
    forCases("16 phases, a new K in the same shared memory", "TmemMachine::fenceProxies, commit, waitProducts",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testPhases<typename C::Type, C::HEAD_DIM>(place);
             });
    forCases("P V, and S over P without a wait", "FlashAttentionTmemDPP::exec (step e)", [](Place& place, const auto c) {
        using C = std::decay_t<decltype(c)>;
        return testPair<typename C::Type, C::HEAD_DIM>(place);
    });
    checks.push_back({ "the bits of the sum, e4m3", "FlashAttentionTmemProducts::SUM",
                       [](Place& place) { return testSum<Fp8>(place); } });
    checks.push_back({ "the bits of the sum, bf16", "FlashAttentionTmemProducts::SUM",
                       [](Place& place) { return testSum<Bf16>(place); } });
    // What only the DPP with TILE_KEYS = 64 needs
    checks.push_back({ "tiles of 64 keys: allocation of 128 columns", "TmemMachine::allocate, tensorMemory, release",
                       [](Place& place) { return testAllocation(place, 128); } });
    forCases("tiles of 64 keys: the sum of the products S = Q K^T", "FlashAttentionTmemDPP::multiplyQK; SharedTile::columns",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testProducts<typename C::Type, C::HEAD_DIM, false, false, 64>(
                     place, ProductsCheck<typename C::Type, C::HEAD_DIM, false, false, 64>::PRODUCTS);
             });
    forCases("tiles of 64 keys: the products O = P V", "FlashAttentionTmemDPP::multiplyPV; SharedTile::rows",
             [](Place& place, const auto c) {
                 using C = std::decay_t<decltype(c)>;
                 return testProducts<typename C::Type, C::HEAD_DIM, true, true, 64>(
                     place, ProductsCheck<typename C::Type, C::HEAD_DIM, true, true, 64>::PRODUCTS);
             });
#if defined(FKL_TEST_TCGEN05)
    if constexpr (Place::GPU) {
        forCases("blocks at once on one SM", "TmemMachine::allocate (relinquish_alloc_permit)", [](Place&, const auto c) {
            using C = std::decay_t<decltype(c)>;
            return testBlocks<typename C::Type, C::HEAD_DIM>();
        });
        forCases("tiles of 64 keys: blocks at once on one SM", "FlashAttentionTmemDPP with TILE_KEYS = 64",
                 [](Place&, const auto c) {
                     using C = std::decay_t<decltype(c)>;
                     return testBlocks<typename C::Type, C::HEAD_DIM, 64>();
                 });
        checks.push_back({ PAIR_FORMS, OF_PAIR_FORMS, [](Place&) { return testPairForms(); } });
    }
#endif
    return checks;
}

// ---- The run on the GPU -------------------------------------------------------------------------------------------------

#if defined(FKL_TEST_TCGEN05)
template <typename Place>
static void printLine(const Check<Place>& check, const size_t n, const Result& result) {
    std::cout << (result.ok ? "ok   " : "FAIL ") << n + 1 << "  " << check.what
              << (result.text.empty() ? "" : ": " + result.text) << "   [" << check.functions << "]" << std::endl;
}
static void printDevice() {
    cudaDeviceProp device;
    gpuErrchk(cudaGetDeviceProperties(&device, 0));
    std::cout << "FA-TMEM instructions on " << device.name << ", compute capability " << device.major << "." << device.minor << ", "
              << device.multiProcessorCount << " SMs, " << device.sharedMemPerBlockOptin << " bytes of shared memory for a block"
              << std::endl;
}

/* The checks run in a child process, because CUDA can not be used any more after a wrong instruction, and a wait can last for
 * ever. After such a check the next ones run in a new child. This process does not use CUDA. */
static int runOnGpu() {
    struct Progress {
        volatile size_t current;
        volatile int failed;
    };
    constexpr int SECONDS = 60;   // for one check, with the start of CUDA
    void* const shared = mmap(nullptr, sizeof(Progress), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) throw std::runtime_error("mmap failed");
    Progress* const progress = static_cast<Progress*>(shared);
    const std::vector<Check<OnGpu>> checks = allChecks<OnGpu>();
    int lost = 0;
    for (size_t first = 0; first < checks.size();) {
        progress->current = first;
        std::cout << std::flush;
        const pid_t child = fork();
        if (child < 0) throw std::runtime_error("fork failed");
        if (child == 0) {
            OnGpu place;
            for (size_t n = first; n < checks.size(); ++n) {
                progress->current = n;
                try {
                    if (n == 0) printDevice();
                    const Result result = checks[n].run(place);
                    printLine(checks[n], n, result);
                    if (!result.ok) progress->failed = progress->failed + 1;
                } catch (const std::exception& error) {   // an error of CUDA
                    const std::string text = error.what();
                    printLine(checks[n], n, { false, text.substr(0, text.find_last_not_of(" \n") + 1) });
                    _exit(1);
                }
            }
            _exit(0);
        }
        int status = 0;
        size_t current = first;
        bool late = false;
        for (int tenths = 0; waitpid(child, &status, WNOHANG) == 0; ++tenths) {
            usleep(100000);
            if (progress->current != current) {
                current = progress->current;
                tenths = 0;
            } else if (tenths > 10 * SECONDS && !late) {
                late = true;
                kill(child, SIGKILL);
            }
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) break;
        current = progress->current;
        if (late) {
            printLine(checks[current], current,
                      { false, "no answer in " + std::to_string(SECONDS) + " s: a wait does not end" });
        } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 1) {
            printLine(checks[current], current, { false, "the process ended" });
        }
        ++lost;
        first = current + 1;
    }
    const int failed = progress->failed + lost;
    munmap(shared, sizeof(Progress));
    std::cout << "FA-TMEM instructions on the GPU: " << checks.size() << " checks, " << failed << " failed" << std::endl;
    return failed;
}
#endif

// ---- The test of the checks, on the CPU ----------------------------------------------------------------------------------

// The number of the first check that fails on a machine, from 1 on; 0 if none does. text: what the check says
static size_t firstThatFails(CpuBlock& block, std::string& text) {
    OnCpu place(block);
    const std::vector<Check<OnCpu>> checks = allChecks<OnCpu>();
    for (size_t n = 0; n < checks.size(); ++n) {
        const Result result = checks[n].run(place);
        if (!result.ok) {
            text = checks[n].what + ": " + result.text;
            return n + 1;
        }
    }
    return 0;
}

static void testChecks() {
    for (const bool late : { false, true }) {
        CpuBlock block;
        block.late = late;
        std::string text;
        const size_t first = firstThatFails(block, text);
        for (const std::string& rule : block.broken) text += "\n     broken rule: " + rule;
        report(std::string("FA-TMEM instructions: all the checks on the machine of the CPU, ") + (late ? "late" : "early"),
               first == 0 && block.broken.empty(), text);
    }
    // A machine with one thing that is not as the PTX ISA says, and the check that must be the first one to fail
    const auto wrongMachine = [](const std::string& what, const std::string& expected, const auto& change) {
        CpuBlock block;
        block.late = true;
        change(block);
        std::string text;
        firstThatFails(block, text);
        report("FA-TMEM instructions: a machine with " + what, text.find(expected) == 0,
               "(" + (text.empty() ? "no check fails" : text) + ")");
    };
    const auto deviation = [&](const std::string& what, const std::string& expected, const Deviation x) {
        wrongMachine(what, expected, [&](CpuBlock& block) { block.deviation = x; });
    };
    deviation("another address of the allocation", "allocation of 256 columns", Deviation::ALLOCATION);
    deviation("two threads that execute the products", "one thread executes the products", Deviation::TWO_ISSUERS);
    deviation("stores in other lanes", "store, wait, load", Deviation::LANES);
    deviation("loads before the stores", "store and load without a wait", Deviation::LOADS_FIRST);
    deviation("products that always add to D", "one product, A and B from shared memory, e4m3, D 64",
              Deviation::ALWAYS_ACCUMULATES);
    deviation("products that never add to D", "the sum of the products S = Q K^T, e4m3, D 64", Deviation::NEVER_ACCUMULATES);
    deviation("copies that write no zeros", "rows past the end", Deviation::NO_ZEROS);
    deviation("another packing in tensor memory", "A from tensor memory, e4m3, D 64", Deviation::PACKING);
    deviation("products that read an old tile", "16 phases", Deviation::OLD_TILES);
    deviation("P V after the product that writes over P", "P V, and S over P", Deviation::PAIR_ORDER);
    wrongMachine("14 bits of D", "the bits of the sum, e4m3: products of 1 are lost in a sum of 2^14",
                 [](CpuBlock& block) { block.sumBits = 14; });
    // Products that read one of their matrices in another way: the check must also say which one and how
    const auto wrongReading = [](const std::string& what, const std::string& expected, const std::string& matrix,
                                 const Reading reading, Reading CpuBlock::* const ofMatrix) {
        CpuBlock block;
        block.late = true;
        block.*ofMatrix = reading;
        std::string text;
        firstThatFails(block, text);
        const std::string end = "It is the result of" + nameOf(matrix, reading);
        report("FA-TMEM instructions: products that read" + nameOf(what, reading),
               text.find(expected) == 0 && text.size() > end.size() &&
                   text.compare(text.size() - end.size(), end.size(), end) == 0,
               "(" + (text.empty() ? "no check fails" : text) + ")");
    };
    for (const Reading reading : { Reading{ false, true, true }, Reading{ true, false, true }, Reading{ true, true, false } }) {
        wrongReading("A", "one product, A and B from shared memory", "A", reading, &CpuBlock::readingA);
        wrongReading("B", "one product, A and B from shared memory", "B", reading, &CpuBlock::readingB);
        wrongReading("a transposed B", "B transposed", "B", reading, &CpuBlock::readingTransposedB);
    }
}

int launch() {
#if defined(FKL_TEST_TCGEN05)
    failures += runOnGpu();
#else
    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) == cudaSuccess && gpus > 0) {
        const Result result = testPairForms();
        report("FA-TMEM instructions: " + PAIR_FORMS, result.ok, result.text);
    } else {
        std::cout << "FA-TMEM instructions: LEFT OUT, there is no GPU: " << PAIR_FORMS << std::endl;
    }
#endif
    testChecks();
    if (failures == 0) { return 0; }
    std::cout << failures << " check(s) of the instructions of FlashAttentionTmemDPP FAILED" << std::endl;
    return -1;
}
