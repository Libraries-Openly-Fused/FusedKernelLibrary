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

#include "utest_wgmma_instructions_common.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>

#include <csignal>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

/* What an attention with wgmma.mma_async assumes about the instructions, one assumption after the other, for the first
 * minutes on a GPU of compute capability 9.0. Every check prints one line: ok, FAIL or LEFT OUT (the GPU or the build does
 * not have what it needs), what was checked, and, if it is wrong, what the hardware did: the values, the threads that have
 * them, and the other layout or order that they fit. The most basic ones come first, so the first line that fails says where
 * to look. The program ends with 0 only if no check failed.
 *
 * Compiled for sm_90a (-gencode arch=compute_90a,code=sm_90a) the products are wgmma.mma_async. On any other GPU a loop of
 * mma.sync stands in for them (utest_wgmma_instructions_common.h), and all the checks run twice, with the products at once
 * and as late as possible.
 *
 * Every run also tests the checks on the CPU: the threads execute the same code on an emulated block, or on a cluster of
 * them. All the checks pass on a right machine and break none of its rules, a rule finds every wait and fence that is left
 * out, and for a machine with one thing that is not as the PTX ISA says its check fails.
 *
 * FKL_WGMMA_ONLY=<text> runs only the checks with this text in their line; FKL_WGMMA_CPU=0 leaves the CPU out. */

// ---- What a check gives back ---------------------------------------------------------------------------------------------

struct Result {
    enum State { FAILED, OK, LEFT_OUT } state;
    std::string text;   // what is wrong, or something to know
};
static Result okIf(const bool ok, const std::string& text = "") { return { ok ? Result::OK : Result::FAILED, text }; }

static std::string number(const double x) {
    if (std::isnan(x)) return "NaN";
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", x);
    return text;
}
static std::string percent(const size_t part, const size_t all) { return number(std::floor(1000.0 * part / all) / 10.0) + " %"; }

// ---- The code of a thread --------------------------------------------------------------------------------------------------

// Bits of the elements in global memory
template <typename T>
static __host__ __device__ uint32_t bitsAt(const T* x, const size_t n) {
    if constexpr (sizeof(T) == 1) return reinterpret_cast<const uint8_t*>(x)[n];
    else return reinterpret_cast<const uint16_t*>(x)[n];
}
// The four registers of A of a thread: DEPTH columns, from column on, of a matrix with rows of rowLength elements
template <typename T>
static __host__ __device__ void registersOfA(uint32_t (&a)[4], const T* x, const int rowLength, const int thread, const int column) {
    constexpr int IN_WORD = 4 / static_cast<int>(sizeof(T));
    for (int w = 0; w < 4; ++w) {
        a[w] = 0;
        for (int e = 0; e < IN_WORD; ++e) {
            const Position p = positionInA<T>(thread, w * IN_WORD + e);
            a[w] |= bitsAt(x, static_cast<size_t>(p.row) * rowLength + column + p.column) << (8 * static_cast<int>(sizeof(T)) * e);
        }
    }
}
// The threads threads of a block (from the number first on) copy a tile
#pragma nv_exec_check_disable
template <typename Tile, typename Machine>
static __host__ __device__ void copyTile(Machine& machine, const uint32_t tile, const void* x, const int first, const int threads) {
    for (int n = machine.thread() - first; n < Tile::BYTES / 16; n += threads) {
        const int row = n * 16 / Tile::ROW_BYTES, byte = n * 16 % Tile::ROW_BYTES;
        machine.copy(tile + Tile::place(row, byte), static_cast<const char*>(x) + static_cast<size_t>(n) * 16);
    }
}
// After it the products of all the threads can read what the threads have copied
#pragma nv_exec_check_disable
template <typename Machine>
static __host__ __device__ void publishTiles(Machine& machine) {
    machine.waitCopies();
    machine.fenceProxies();
    machine.barrier();
}

/* Which thread has which element of D: D = A B with all the elements of a row of A, or of a column of B, equal, so the
 * swizzle does not matter. A digit is one hexadecimal digit of the row (0 and 1) or of the column (2 and 3). */
constexpr int DIGITS = 4;
template <typename T>
struct LayoutOfDCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = 128, ROW = 128 / static_cast<int>(sizeof(T));
    using TileOfA = SharedTile<128, 128, 64>;
    using TileOfB = SharedTile<128, 128, N>;
    static constexpr int SMEM_BYTES = TileOfA::BYTES + TileOfB::BYTES;
    struct Arguments {
        const T* a;   // DIGITS x 64 x ROW
        const T* b;   // DIGITS x N x ROW
        float* d;     // DIGITS x THREADS x N / 2
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t a = machine.sharedMemory(), b = a + TileOfA::BYTES;
        const int thread = machine.thread();
        for (int digit = 0; digit < DIGITS; ++digit) {
            copyTile<TileOfA>(machine, a, x.a + digit * 64 * ROW, 0, THREADS);
            copyTile<TileOfB>(machine, b, x.b + digit * N * ROW, 0, THREADS);
            publishTiles(machine);
            float d[N / 2];
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) d[r] = NAN;
            machine.fence();
            machine.template product<T, false>(d, TileOfA::kMajor(a, 0), TileOfB::kMajor(b, 0), false);
            machine.commit();
            machine.template wait<0>();
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) x.d[(digit * THREADS + thread) * (N / 2) + r] = d[r];
            machine.barrier();
        }
    }
};

/* Which thread has which element of A: D = A B with the digits of the row or of the column of an element in A. For the rows
 * all the elements of B are ones, for the columns B is the unit matrix. */
template <typename T>
struct LayoutOfACheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = 64, ROW = 128 / static_cast<int>(sizeof(T));
    using TileOfB = SharedTile<128, 128, N>;
    static constexpr int SMEM_BYTES = TileOfB::BYTES;
    struct Arguments {
        const T* a;   // DIGITS x 64 x DEPTH
        const T* b;   // DIGITS x N x ROW
        float* d;     // DIGITS x THREADS x N / 2
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t b = machine.sharedMemory();
        const int thread = machine.thread();
        for (int digit = 0; digit < DIGITS; ++digit) {
            copyTile<TileOfB>(machine, b, x.b + digit * N * ROW, 0, THREADS);
            publishTiles(machine);
            uint32_t a[4];
            registersOfA(a, x.a + digit * 64 * DEPTH<T>, DEPTH<T>, thread, 0);
            float d[N / 2];
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) d[r] = NAN;
            machine.fence();
            machine.template product<T, false>(d, a, TileOfB::kMajor(b, 0), false);
            machine.commit();
            machine.template wait<0>();
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) x.d[(digit * THREADS + thread) * (N / 2) + r] = d[r];
            machine.barrier();
        }
    }
};

/* From where in shared memory a product reads: every element of the tile has a digit of its own number (its address divided
 * by its size), and the other matrix is the unit matrix, in registers for B and in shared memory for A (so B comes first). The tile has rows of two lines, and all its products are checked. */
enum class Matrix { A, B, MN_MAJOR_B };
template <typename T, int LINE, Matrix MATRIX>
struct AddressesCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = 64;
    using Tile = SharedTile<LINE, 2 * LINE, 64>;
    using Unit = SharedTile<128, 128, N>;
    static constexpr int SMEM_BYTES = Tile::BYTES + Unit::BYTES;
    static constexpr int PRODUCTS = MATRIX == Matrix::MN_MAJOR_B ? 64 / DEPTH<T> : 2 * LINE / 32;
    static_assert(2 * LINE / static_cast<int>(sizeof(T)) >= N || MATRIX != Matrix::MN_MAJOR_B, "B has less than N columns");
    static __host__ __device__ uint64_t descriptor(const uint32_t tile, const int product) {
        return MATRIX == Matrix::MN_MAJOR_B ? Tile::mnMajor(tile, product * DEPTH<T>) : Tile::kMajor(tile, product * 32);
    }
    struct Arguments {
        const uint32_t* digits;   // DIGITS x 16: the bits of the values 0 to 15
        const T* unitA;           // 64 x DEPTH: 1 where the row is the column
        const T* unitB;           // N x 128 bytes: 1 where the column of B is k
        int* element;             // PRODUCTS x THREADS x N / 2: the number of the element that the product read
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        constexpr int IN_WORD = 4 / static_cast<int>(sizeof(T));
        const uint32_t tile = machine.sharedMemory(), unit = tile + Tile::BYTES;
        const int thread = machine.thread();
        uint32_t a[4];
        registersOfA(a, x.unitA, DEPTH<T>, thread, 0);
        copyTile<Unit>(machine, unit, x.unitB, 0, THREADS);
        int element[PRODUCTS][N / 2];
        for (int j = 0; j < PRODUCTS; ++j) for (int r = 0; r < N / 2; ++r) element[j][r] = 0;
        for (int digit = 0; digit < DIGITS; ++digit) {
            for (int n = thread; n < Tile::BYTES / 16; n += THREADS) {
                uint32_t words[4] = { 0, 0, 0, 0 };
                for (int e = 0; e < 4 * IN_WORD; ++e) {
                    words[e / IN_WORD] |= x.digits[(n * 4 * IN_WORD + e) >> (4 * digit) & 15] << (8 * static_cast<int>(sizeof(T)) * (e % IN_WORD));
                }
                machine.store(tile + n * 16, make_uint4(words[0], words[1], words[2], words[3]));
            }
            publishTiles(machine);
            for (int j = 0; j < PRODUCTS; ++j) {
                float d[N / 2];
                #pragma unroll
                for (int r = 0; r < N / 2; ++r) d[r] = NAN;
                machine.fence();
                if constexpr (MATRIX == Matrix::A) machine.template product<T, false>(d, descriptor(tile, j), Unit::kMajor(unit, 0), false);
                else machine.template product<T, MATRIX == Matrix::MN_MAJOR_B>(d, a, descriptor(tile, j), false);
                machine.commit();
                machine.template wait<0>();
                #pragma unroll
                for (int r = 0; r < N / 2; ++r) {
                    const bool isDigit = d[r] >= 0.f && d[r] <= 15.f;
                    element[j][r] = isDigit && element[j][r] >= 0 ? element[j][r] + (static_cast<int>(d[r]) << (4 * digit)) : -1;
                }
            }
            machine.barrier();
        }
        for (int j = 0; j < PRODUCTS; ++j) {
            for (int r = 0; r < N / 2; ++r) x.element[(j * THREADS + thread) * (N / 2) + r] = element[j][r];
        }
    }
};

/* D = A B or D = D + A B, a sum of products on the same D without a wait between them. A has 64 rows of PRODUCTS * DEPTH
 * elements, in registers or in a tile; B is a tile whose rows are its columns (as K), or its rows (as V, MN-major). */
template <typename T, int LINE, int N_OF_D, int K, bool A_IN_REGISTERS, bool B_MN_MAJOR>
struct ProductsCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = N_OF_D, PRODUCTS = K / DEPTH<T>;
    static constexpr int SIZE = static_cast<int>(sizeof(T));
    static constexpr bool IN_REGISTERS = A_IN_REGISTERS, MN_MAJOR = B_MN_MAJOR;
    using TileOfA = SharedTile<LINE, K * SIZE, 64>;
    using TileOfB = std::conditional_t<B_MN_MAJOR, SharedTile<LINE, N * SIZE, K>, SharedTile<LINE, K * SIZE, N>>;
    static constexpr int SMEM_BYTES = TileOfB::BYTES + (A_IN_REGISTERS ? 0 : TileOfA::BYTES);
    static __host__ __device__ uint64_t descriptorOfB(const uint32_t tile, const int product) {
        return B_MN_MAJOR ? TileOfB::mnMajor(tile, product * DEPTH<T>) : TileOfB::kMajor(tile, product * 32);
    }
    struct Arguments {
        const T* a;      // 64 x K
        const T* b;      // the rows of the tile
        bool adds;       // to preset(thread, r); if not, D is NaN before the first product
        float* d;        // THREADS x N / 2
    };
    static __host__ __device__ float preset(const int thread, const int r) { return static_cast<float>((thread + r) % 64); }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t tileOfB = machine.sharedMemory(), tileOfA = tileOfB + TileOfB::BYTES;
        const int thread = machine.thread();
        copyTile<TileOfB>(machine, tileOfB, x.b, 0, THREADS);
        if constexpr (!A_IN_REGISTERS) copyTile<TileOfA>(machine, tileOfA, x.a, 0, THREADS);
        publishTiles(machine);
        uint32_t a[PRODUCTS][4];
        if constexpr (A_IN_REGISTERS) {
            #pragma unroll
            for (int j = 0; j < PRODUCTS; ++j) registersOfA(a[j], x.a, K, thread, j * DEPTH<T>);
        }
        float d[N / 2];
        #pragma unroll
        for (int r = 0; r < N / 2; ++r) d[r] = x.adds ? preset(thread, r) : NAN;
        machine.fence();
        #pragma unroll
        for (int j = 0; j < PRODUCTS; ++j) {
            const bool accumulate = j > 0 || x.adds;
            if constexpr (A_IN_REGISTERS) machine.template product<T, B_MN_MAJOR>(d, a[j], descriptorOfB(tileOfB, j), accumulate);
            else machine.template product<T, B_MN_MAJOR>(d, TileOfA::kMajor(tileOfA, j * 32), descriptorOfB(tileOfB, j), accumulate);
        }
        machine.commit();
        machine.template wait<0>();
        #pragma unroll
        for (int r = 0; r < N / 2; ++r) x.d[thread * (N / 2) + r] = d[r];
        machine.barrier();
    }
};

/* What a store or a cp.async wrote is visible to the next products only after fence.proxy.async: a new B in the same tile,
 * and new registers of A, PHASES times. Without the fence it is something to know, not a failure. */
template <typename T, bool STORES, bool FENCE>
struct PhasesCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = 64, PHASES = 16, ROW = 128 / static_cast<int>(sizeof(T));
    using Tile = SharedTile<128, 128, N>;
    static constexpr int SMEM_BYTES = Tile::BYTES;
    struct Arguments {
        const T* a;         // (64 + PHASES) x DEPTH: the A of a phase starts at the row of its number
        const T* b;         // PHASES x N x ROW
        const float* d;     // the expected D of every phase, 64 x N
        int* wrong;         // BLOCKS x THREADS x 2: how many values, and the first phase with one
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t tile = machine.sharedMemory();
        const int thread = machine.thread();
        int wrong = 0, firstPhase = -1;
        for (int phase = 0; phase < PHASES; ++phase) {
            const T* const b = x.b + phase * N * ROW;
            if constexpr (STORES) {
                for (int n = thread; n < Tile::BYTES / 16; n += THREADS) {
                    const uint4 value = reinterpret_cast<const uint4*>(b)[n];
                    machine.store(tile + Tile::place(n / 8, n % 8 * 16), value);
                }
            } else {
                copyTile<Tile>(machine, tile, b, 0, THREADS);
                machine.waitCopies();
            }
            if constexpr (FENCE) machine.fenceProxies();
            machine.barrier();
            uint32_t a[4];
            registersOfA(a, x.a + phase * DEPTH<T>, DEPTH<T>, thread, 0);
            float d[N / 2];
            machine.fence();
            machine.template product<T, false>(d, a, Tile::kMajor(tile, 0), false);
            machine.commit();
            machine.template wait<0>();
            for (int r = 0; r < N / 2; ++r) {
                const Position p = positionInD(thread, r);
                wrong += d[r] == x.d[(phase * 64 + p.row) * N + p.column] ? 0 : 1;
            }
            if (wrong > 0 && firstPhase < 0) firstPhase = phase;
            machine.barrier();   // no warp reads the tile any more
        }
        x.wrong[(machine.block() * THREADS + thread) * 2] = wrong;
        x.wrong[(machine.block() * THREADS + thread) * 2 + 1] = firstPhase;
    }
};

// D = A B + C with 1 as the product and 2^(column % 32) in C: what D has more than C. And the same with C as another element
// of the product
template <typename T>
struct SumCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = 1, N = 64, ROW = 128 / static_cast<int>(sizeof(T));
    using Tile = SharedTile<128, 128, N>;
    static constexpr int SMEM_BYTES = Tile::BYTES;
    struct Arguments {
        const T* a;       // 64 x DEPTH: 1, 0, 256, 0 ...
        const T* b;       // 2 x N x ROW: 1 and 0; and 1 and 2^(column % 17 - 8), from column % 17 = 2 on
        float* kept;      // 2 x THREADS x N / 2
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t tile = machine.sharedMemory();
        const int thread = machine.thread();
        uint32_t a[4];
        registersOfA(a, x.a, DEPTH<T>, thread, 0);
        for (int inProduct = 0; inProduct < 2; ++inProduct) {
            copyTile<Tile>(machine, tile, x.b + inProduct * N * ROW, 0, THREADS);
            publishTiles(machine);
            float c[N / 2], d[N / 2];
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) {
                const int column = positionInD(thread, r).column;
                c[r] = static_cast<float>(1u << (inProduct ? column % 17 : column % 32));
                d[r] = c[r];
            }
            machine.fence();
            machine.template product<T, false>(d, a, Tile::kMajor(tile, 0), inProduct == 0);
            machine.commit();
            machine.template wait<0>();
            #pragma unroll
            for (int r = 0; r < N / 2; ++r) x.kept[(inProduct * THREADS + thread) * (N / 2) + r] = d[r] - c[r];
            machine.barrier();
        }
    }
};

/* The order of an attention: S = Q K^T of the next tile and O = O + P V of this one, two groups in flight. wait_group 1 waits
 * for S; then the threads check S and write the registers of the next P, while the products of O still read those of this P;
 * then wait_group 0. K and V have two buffers each. The values of P come from global memory, not from S, so that every S and
 * O is known.
 *
 *  COPIES  all the threads copy the next K and V with cp.async, between two barriers of the block
 *  LOADS   the last warp that has finished with a buffer starts the tile loads of the next K and V into it (sm_90 or newer);
 *          an mbarrier for each buffer counts their bytes. There is no barrier of the block in the loop, so a warpgroup
 *          starts its products while another one computes
 *  CLUSTER_OF_2   the same for two blocks with other rows of Q. The first block that still has work starts one multicast load
 *          for both, or for itself only when the other block has no work left. The warps of both say in an mbarrier of the
 *          sender of the next load that a buffer is free */
enum class Feed { COPIES, LOADS, CLUSTER_OF_2 };
struct Wrong {   // of one thread, for S and for O
    int count, tile, reg;
    float got, expected;
    int like[4];   // how many values of S are those of the tiles 2 before, 1 before, 1 after and 2 after
};
template <typename T, int D, int KEYS, int WARPGROUPS, Feed FEED>
struct FlightCheck {
    static constexpr int THREADS = WARPGROUPS * WARPGROUP, CLUSTER = FEED == Feed::CLUSTER_OF_2 ? 2 : 1;
    static constexpr int WARPS = WARPGROUPS * 4, TILES = 8, SIZE = static_cast<int>(sizeof(T));
    static constexpr int LINE = D * SIZE == 64 ? 64 : 128;
    using TileOfQ = SharedTile<LINE, D * SIZE, 64>;
    using TileOfK = SharedTile<LINE, D * SIZE, KEYS>;
    // In e4m3 there is no MN-major B: the keys of V are side by side
    using TileOfV = std::conditional_t<SIZE == 1, SharedTile<KEYS == 64 ? 64 : 128, KEYS, D>, SharedTile<LINE, D * SIZE, KEYS>>;
    static constexpr int BUFFER_BYTES = TileOfK::BYTES + TileOfV::BYTES;
    static constexpr int SMEM_BYTES = WARPGROUPS * TileOfQ::BYTES + 2 * BUFFER_BYTES + 48;
    static constexpr int PRODUCTS_S = D / DEPTH<T>, PRODUCTS_O = KEYS / DEPTH<T>;
    struct Arguments {
        TileMap mapOfK, mapOfV;
        const T* q;           // CLUSTER * WARPGROUPS * 64 rows of D
        const T* k;           // TILES tiles
        const T* v;
        const T* p;           // TILES x rows x KEYS
        const float* s;       // the expected S of every tile, TILES x rows x KEYS
        const float* o;       // the expected O after every tile, TILES x rows x D
        int tiles[2];         // of the blocks of a cluster; without one, the first
        bool leaves;          // a block does not wait for the other one at its end
        Wrong* wrong;         // blocks x THREADS x 2
    };
    static __host__ __device__ int blocksOfTile(const Arguments& x, const int tile) {   // as a mask
        return (tile < x.tiles[0] ? 1 : 0) | (CLUSTER == 2 && tile < x.tiles[1] ? 2 : 0);
    }
    static __host__ __device__ int senderOfTile(const Arguments& x, const int tile) { return blocksOfTile(x, tile) & 1 ? 0 : 1; }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void loadBuffer(Machine& machine, const Arguments& x, const uint32_t buffer, const int tile, const uint32_t loaded) {
        for (int slab = 0; slab < TileOfK::SLABS; ++slab) {
            loadSlab(machine, x, buffer + slab * TileOfK::SLAB_BYTES, x.mapOfK, slab * TileOfK::LINE / SIZE, tile * KEYS, tile, loaded);
        }
        for (int slab = 0; slab < TileOfV::SLABS; ++slab) {
            loadSlab(machine, x, buffer + TileOfK::BYTES + slab * TileOfV::SLAB_BYTES, x.mapOfV, slab * TileOfV::LINE / SIZE, tile * TileOfV::ROWS, tile, loaded);
        }
    }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void loadSlab(Machine& machine, const Arguments& x, const uint32_t to, const TileMap& map, const int element,
                                             const int row, const int tile, const uint32_t loaded) {
        if constexpr (CLUSTER == 2) machine.loadTileOfAll(to, map, element, row, loaded, blocksOfTile(x, tile));
        else machine.loadTile(to, map, element, row, loaded);
    }
    static __host__ __device__ void compare(Wrong& wrong, const float got, const float* expected, const size_t at, const size_t ofTile,
                                            const int tile, const int reg, const bool isS) {
        if (got == expected[tile * ofTile + at]) return;
        if (wrong.count++ == 0) {
            wrong.tile = tile;
            wrong.reg = reg;
            wrong.got = got;
            wrong.expected = expected[tile * ofTile + at];
        }
        for (int n = 0; n < 4 && isS; ++n) {
            const int other = tile + (n < 2 ? n - 2 : n - 1);
            if (other >= 0 && other < TILES && got == expected[other * ofTile + at]) ++wrong.like[n];
        }
    }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void startS(Machine& machine, float (&s)[KEYS / 2], const uint32_t q, const uint32_t k) {
        #pragma unroll
        for (int j = 0; j < PRODUCTS_S; ++j) machine.template product<T, false>(s, TileOfQ::kMajor(q, j * 32), TileOfK::kMajor(k, j * 32), j > 0);
        machine.commit();
    }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void startO(Machine& machine, float (&o)[D / 2], const uint32_t (&p)[PRODUCTS_O][4], const uint32_t v) {
        #pragma unroll
        for (int j = 0; j < PRODUCTS_O; ++j) {
            if constexpr (SIZE == 1) machine.template product<T, false>(o, p[j], TileOfV::kMajor(v, j * 32), true);
            else machine.template product<T, true>(o, p[j], TileOfV::mnMajor(v, j * DEPTH<T>), true);
        }
        machine.commit();
    }
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void waitLoaded(Machine& machine, const uint32_t loaded, const int tile) {
        if constexpr (FEED != Feed::COPIES) machine.waitPhase(loaded + (tile & 1) * 8, tile / 2);
    }
    static __host__ __device__ void readP(uint32_t (&p)[PRODUCTS_O][4], const Arguments& x, const int thread, const int firstRow, const int tile) {
        const T* const matrix = x.p + (static_cast<size_t>(tile) * ROWS + firstRow) * KEYS;
        #pragma unroll
        for (int j = 0; j < PRODUCTS_O; ++j) registersOfA(p[j], matrix, KEYS, thread, j * DEPTH<T>);
    }
    static constexpr int ROWS = CLUSTER * WARPGROUPS * 64;

    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const int id = machine.thread(), group = id / WARPGROUP, thread = id % WARPGROUP;
        const int rank = CLUSTER == 2 ? machine.rank() : 0, firstRow = (rank * WARPGROUPS + group) * 64, tiles = x.tiles[rank];
        const uint32_t q = machine.sharedMemory() + group * TileOfQ::BYTES;
        const uint32_t buffers = machine.sharedMemory() + WARPGROUPS * TileOfQ::BYTES, loaded = buffers + 2 * BUFFER_BYTES;
        const uint32_t released = loaded + 16, counts = loaded + 32;
        const auto bufferOf = [&](const int tile) { return buffers + (tile & 1) * BUFFER_BYTES; };
        // The first two tiles
        copyTile<TileOfQ>(machine, q, x.q + firstRow * D, group * WARPGROUP, WARPGROUP);
        const auto copyBuffer = [&](const int tile) {
            copyTile<TileOfK>(machine, bufferOf(tile), x.k + static_cast<size_t>(tile) * TileOfK::BYTES / SIZE, 0, THREADS);
            copyTile<TileOfV>(machine, bufferOf(tile) + TileOfK::BYTES, x.v + static_cast<size_t>(tile) * TileOfV::BYTES / SIZE, 0, THREADS);
        };
        if constexpr (FEED == Feed::COPIES) {
            copyBuffer(0);
            copyBuffer(1);
        } else if (id == 0) {
            for (int b = 0; b < 2; ++b) {
                machine.startPhases(loaded + b * 8, 1);
                if constexpr (CLUSTER == 2) machine.startPhases(released + b * 8, 2 * WARPS);
                else machine.startCount(counts + b * 4);
            }
        }
        publishTiles(machine);
        if constexpr (CLUSTER == 2) machine.clusterBarrier();   // the mbarriers of both blocks exist
        if constexpr (FEED != Feed::COPIES) {
            if (id == 0) {
                for (int b = 0; b < 2; ++b) {
                    machine.expect(loaded + b * 8, BUFFER_BYTES);
                    if (senderOfTile(x, b) == rank) loadBuffer(machine, x, bufferOf(b), b, loaded + b * 8);
                }
            }
        }

        Wrong wrongS{}, wrongO{};
        float s[KEYS / 2], o[D / 2];
        uint32_t p[PRODUCTS_O][4];
        #pragma unroll
        for (int r = 0; r < D / 2; ++r) o[r] = 0.f;
        // The loops that compare have an index of the run time, so they read a copy
        const auto checkS = [&](const int tile) {
            float done[KEYS / 2];
            #pragma unroll
            for (int r = 0; r < KEYS / 2; ++r) done[r] = s[r];
            for (int r = 0; r < KEYS / 2; ++r) {
                const Position at = positionInD(thread, r);
                compare(wrongS, done[r], x.s, static_cast<size_t>(firstRow + at.row) * KEYS + at.column, static_cast<size_t>(ROWS) * KEYS, tile, r, true);
            }
        };
        const auto checkO = [&](const int tile) {
            float done[D / 2];
            #pragma unroll
            for (int r = 0; r < D / 2; ++r) done[r] = o[r];
            for (int r = 0; r < D / 2; ++r) {
                const Position at = positionInD(thread, r);
                compare(wrongO, done[r], x.o, static_cast<size_t>(firstRow + at.row) * D + at.column, static_cast<size_t>(ROWS) * D, tile, r, false);
            }
        };
        int sent[2] = { 0, 0 };   // the loads that waited for a free buffer of this block
        waitLoaded(machine, loaded, 0);
        machine.fence();
        startS(machine, s, q, bufferOf(0));
        machine.template wait<0>();
        checkS(0);
        readP(p, x, thread, firstRow, 0);
        /* In this form ptxas leaves the two groups in flight. It is careful with wait_group 1 in a loop: if the last tile is a
         * condition in the loop, or if the next P is written before wait_group 0 (also into other registers), it makes every
         * product wait for the one before and says "wgmma.mma_async instructions are serialized" (C7513, C7514) */
        int tile = 0;
        for (; tile + 1 < tiles; ++tile) {
            waitLoaded(machine, loaded, tile + 1);
            machine.fence();
            startS(machine, s, q, bufferOf(tile + 1));
            startO(machine, o, p, bufferOf(tile) + TileOfK::BYTES);
            machine.template wait<1>();
            checkS(tile + 1);
            machine.template wait<0>();
            checkO(tile);
            readP(p, x, thread, firstRow, tile + 1);
            // The buffer is free for the tile after the next one
            const int free = tile + 2;
            if constexpr (FEED == Feed::COPIES) {
                machine.barrier();
                if (free < TILES) copyBuffer(free);
                publishTiles(machine);
            } else if constexpr (FEED == Feed::LOADS) {
                if (free < TILES && id % WARP == 0 && machine.isLast(counts + (free & 1) * 4, WARPS)) {
                    machine.expect(loaded + (free & 1) * 8, BUFFER_BYTES);
                    loadBuffer(machine, x, bufferOf(free), free, loaded + (free & 1) * 8);
                }
            } else if (free < tiles && id % WARP == 0) {
                const int b = free & 1, sender = senderOfTile(x, free);
                if (id == 0) machine.expect(loaded + b * 8, BUFFER_BYTES);
                machine.arrive(sender, released + b * 8, blocksOfTile(x, free) == 3 ? 1 : 2);
                if (id == 0 && sender == rank) {
                    machine.waitPhase(released + b * 8, sent[b]++);
                    loadBuffer(machine, x, bufferOf(free), free, loaded + b * 8);
                }
            }
        }
        machine.fence();
        startO(machine, o, p, bufferOf(tile) + TileOfK::BYTES);
        machine.template wait<0>();
        checkO(tile);
        x.wrong[(machine.block() * THREADS + id) * 2] = wrongS;
        x.wrong[(machine.block() * THREADS + id) * 2 + 1] = wrongO;
        if (CLUSTER == 2 && !x.leaves) machine.clusterBarrier();
    }
};

// A tile load into the own block, or one of the first block into all the blocks of a cluster: what is in shared memory after
// it, and D = A B with it as B, without a fence between them
template <typename T, int LINE, int CLUSTER_SIZE>
struct LoadCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = CLUSTER_SIZE, N = 64, SIZE = static_cast<int>(sizeof(T));
    using Tile = SharedTile<LINE, 2 * LINE, N>;
    static constexpr int SMEM_BYTES = Tile::BYTES + 16;
    struct Arguments {
        TileMap map;
        int row;          // the first row of the tile in the plane
        const T* a;       // 64 x DEPTH
        uint4* tile;      // blocks x Tile::BYTES / 16
        float* d;         // blocks x THREADS x N / 2, of the product with the second line of the rows
        int* cluster;     // blocks x 2: the rank and the size of the cluster
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t tile = machine.sharedMemory(), loaded = tile + Tile::BYTES;
        const int thread = machine.thread(), block = machine.block();
        if (thread == 0) {
            x.cluster[block * 2] = machine.rank();
            x.cluster[block * 2 + 1] = machine.clusterSize();
            machine.startPhases(loaded, 1);
        }
        machine.barrier();
        if constexpr (CLUSTER > 1) machine.clusterBarrier();
        if (thread == 0) {
            machine.expect(loaded, Tile::BYTES);
            for (int slab = 0; slab < Tile::SLABS; ++slab) {
                if constexpr (CLUSTER == 1) machine.loadTile(tile + slab * Tile::SLAB_BYTES, x.map, slab * LINE / SIZE, x.row, loaded);
                else if (machine.rank() == 0) machine.loadTileOfAll(tile + slab * Tile::SLAB_BYTES, x.map, slab * LINE / SIZE, x.row, loaded, (1u << CLUSTER) - 1);
            }
        }
        machine.waitPhase(loaded, 0);
        uint32_t a[4];
        registersOfA(a, x.a, DEPTH<T>, thread, 0);
        float d[N / 2];
        machine.fence();
        machine.template product<T, false>(d, a, Tile::kMajor(tile, LINE), false);
        machine.commit();
        machine.template wait<0>();
        for (int r = 0; r < N / 2; ++r) x.d[(block * THREADS + thread) * (N / 2) + r] = d[r];
        for (int n = thread; n < Tile::BYTES / 16; n += THREADS) x.tile[block * (Tile::BYTES / 16) + n] = machine.load(tile + n * 16);
        machine.barrier();
        if constexpr (CLUSTER > 1) machine.clusterBarrier();
    }
};

// Every block writes its shared memory and reads the one of the next block of its cluster
template <int CLUSTER_SIZE>
struct NeighbourCheck {
    static constexpr int THREADS = WARPGROUP, CLUSTER = CLUSTER_SIZE, SMEM_BYTES = THREADS * 16;
    struct Arguments {
        uint4* read;      // blocks x THREADS: block, thread, rank and cluster size of the thread that wrote it
    };
    #pragma nv_exec_check_disable
    template <typename Machine>
    static __host__ __device__ void exec(Machine& machine, const Arguments& x) {
        const uint32_t at = machine.sharedMemory() + machine.thread() * 16;
        const auto u = [](const int n) { return static_cast<unsigned int>(n); };
        machine.store(at, make_uint4(u(machine.block()), u(machine.thread()), u(machine.rank()), u(machine.clusterSize())));
        machine.clusterBarrier();
        x.read[machine.block() * THREADS + machine.thread()] = machine.loadOf((machine.rank() + 1) % CLUSTER, at);
        machine.clusterBarrier();
    }
};

// ---- Where the checks run -------------------------------------------------------------------------------------------------

static void check(const cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

class OnCpu {
    CpuCluster& machine;
public:
    static constexpr int CLUSTERS = 1;
    template <typename T>
    struct Buffer {
        std::vector<T> host;
        T* ptr;
        explicit Buffer(const std::vector<T>& x) : host(x), ptr(host.data()) {}
        explicit Buffer(const size_t n) : host(n), ptr(host.data()) { std::memset(static_cast<void*>(ptr), 0xff, n * sizeof(T)); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        const std::vector<T>& download() const { return host; }
    };
    explicit OnCpu(CpuCluster& cluster) : machine(cluster) {}
    Features features() const { return { 0, 1, 1, 1, 1 }; }
    int sharedBytes() const { return 1 << 18; }

    template <typename T>
    TileMap map(const T* plane, const int rowElements, const int rows, const int line, const int boxRows) const {
        const CpuTileMap x{ reinterpret_cast<const char*>(plane), rowElements * static_cast<int>(sizeof(T)), rows,
                            static_cast<int>(sizeof(T)), boxRows, line };
        TileMap map{};
        std::memcpy(map.bytes, &x, sizeof(x));
        return map;
    }
    template <typename Check>
    void run(const typename Check::Arguments& arguments, const int = 1) {
        machine.blocks.clear();
        machine.loads.clear();
        machine.threads = Check::THREADS;
        for (int r = 0; r < Check::CLUSTER; ++r) machine.blocks.push_back(std::make_unique<CpuBlock>(Check::SMEM_BYTES, Check::THREADS));
        std::vector<std::thread> threads;
        for (int t = 0; t < Check::THREADS * Check::CLUSTER; ++t) {
            threads.emplace_back([&, t] {
                CpuMachine thread(machine, t / Check::THREADS, t / Check::THREADS, t % Check::THREADS);
                Check::exec(thread, arguments);
            });
        }
        for (std::thread& thread : threads) thread.join();
    }
};

template <typename Check>
__global__ void checkKernel(const __grid_constant__ typename Check::Arguments arguments, const __grid_constant__ bool late) {
    GpuMachine machine(late);
    Check::exec(machine, arguments);
}
__global__ void featuresKernel(Features* const x) { *x = GpuMachine::features(); }

class OnGpu {
    bool late;
    Features x{};
    int mostSharedBytes = 0;
    decltype(&cuTensorMapEncodeTiled) encode = nullptr;
public:
    static constexpr int CLUSTERS = 256;   // for the checks that depend on time: several for every SM
    template <typename T>
    struct Buffer {   // the bytes 0xff (NaN), or host values
        T* ptr = nullptr;
        size_t n;
        explicit Buffer(const size_t count) : n(count) {
            check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
            check(cudaMemset(static_cast<void*>(ptr), 0xff, n * sizeof(T)), "cudaMemset");
        }
        explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
            check(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
        }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        ~Buffer() { cudaFree(ptr); }
        std::vector<T> download() const {
            std::vector<T> host(n);
            check(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
            return host;
        }
    };
    explicit OnGpu(const bool lateProducts) : late(lateProducts) {
        const Buffer<Features> features(1);
        featuresKernel<<<1, 1>>>(features.ptr);
        check(cudaGetLastError(), "the first kernel");
        x = features.download()[0];
        check(cudaDeviceGetAttribute(&mostSharedBytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "cudaDeviceGetAttribute");
        // The function of the driver, without linking its library
        if (void* const driver = dlopen("libcuda.so.1", RTLD_NOW)) encode = reinterpret_cast<decltype(encode)>(dlsym(driver, "cuTensorMapEncodeTiled"));
    }
    Features features() const { return x; }
    int sharedBytes() const { return mostSharedBytes; }

    template <typename T>
    TileMap map(const T* plane, const int rowElements, const int rows, const int line, const int boxRows) const {
        if (!encode) throw std::runtime_error("the driver has no cuTensorMapEncodeTiled");
        CUtensorMap map{};
        const cuuint64_t dims[2] = { static_cast<cuuint64_t>(rowElements), static_cast<cuuint64_t>(rows) };
        const cuuint64_t strides[1] = { rowElements * sizeof(T) };
        const cuuint32_t box[2] = { static_cast<cuuint32_t>(line / sizeof(T)), static_cast<cuuint32_t>(boxRows) }, steps[2] = { 1, 1 };
        const CUtensorMapDataType type = sizeof(T) == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_UINT16;
        const CUresult error = encode(&map, type, 2, const_cast<T*>(plane), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                      line == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (error != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled: error " + std::to_string(error));
        TileMap result;
        static_assert(sizeof(result) == sizeof(map), "A tensor map has 128 bytes");
        std::memcpy(result.bytes, &map, sizeof(map));
        return result;
    }
    template <typename Check>
    void run(const typename Check::Arguments& arguments, const int clusters = 1) {
        check(cudaFuncSetAttribute(checkKernel<Check>, cudaFuncAttributeMaxDynamicSharedMemorySize, Check::SMEM_BYTES), "the shared memory");
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(clusters * Check::CLUSTER);
        config.blockDim = dim3(Check::THREADS);
        config.dynamicSmemBytes = Check::SMEM_BYTES;
        cudaLaunchAttribute cluster{};
        cluster.id = cudaLaunchAttributeClusterDimension;
        cluster.val.clusterDim.x = Check::CLUSTER;
        cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
        config.attrs = &cluster;
        config.numAttrs = Check::CLUSTER > 1 ? 1 : 0;
        check(cudaLaunchKernelEx(&config, checkKernel<Check>, arguments, late), "cudaLaunchKernelEx");
        check(cudaDeviceSynchronize(), "the kernel");
    }
};

// ---- What the checks give to the threads, and what they expect --------------------------------------------------------------

template <typename T>
static T fromFloat(const float x) {
    T value;
    if constexpr (std::is_same_v<T, Fp8>) value.__x = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    else if constexpr (std::is_same_v<T, Fp16>) value = __float2half(x);
    else value = __float2bfloat16(x);
    return value;
}
template <typename T, typename Function>
static std::vector<T> matrixOf(const size_t rows, const size_t columns, const Function& value) {
    std::vector<T> x(rows * columns);
    for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < columns; ++j) x[i * columns + j] = fromFloat<T>(static_cast<float>(value(i, j)));
    return x;
}
// Integers from -2 to 2. All the types have them, and a sum of 128 products of them has at most 10 bits: a result that is not
// exact is wrong, also on tensor cores that keep few bits
template <typename T>
static std::vector<T> smallIntegers(const size_t rows, const size_t columns, const unsigned seed, const int largest = 2) {
    std::mt19937 rng(seed);
    return matrixOf<T>(rows, columns, [&](size_t, size_t) { return static_cast<int>(rng() % (2 * largest + 1)) - largest; });
}

static std::string nameOf(const Reading x) {
    return std::string(x.swizzle ? "" : ", without the swizzle") + (x.strides ? "" : ", with its two strides exchanged") +
           (x.order ? "" : ", in the other order (MN-major and K-major exchanged)");
}
static std::vector<Reading> allReadings() {
    std::vector<Reading> all;
    for (const bool order : { true, false }) for (const bool strides : { true, false }) for (const bool swizzle : { true, false }) all.push_back({ swizzle, strides, order });
    return all;
}
static std::string threadHas(const int thread, const int r) { return "thread " + std::to_string(thread) + ", register " + std::to_string(r); }

// A digit of the values of a check: -1 if it is none
static int digitOf(const float x) { return x >= 0.f && x <= 15.f && x == std::floor(x) ? static_cast<int>(x) : -1; }
static int positionFrom(const float low, const float high) { return digitOf(low) < 0 || digitOf(high) < 0 ? -1 : digitOf(low) + 16 * digitOf(high); }

template <typename T, typename Place>
static Result testLayoutOfD(Place& place) {
    using Check = LayoutOfDCheck<T>;
    constexpr int N = Check::N, ROW = Check::ROW, REGISTERS = N / 2;
    const auto a = matrixOf<T>(DIGITS * 64, ROW, [](const size_t i, size_t) { return i / 64 == 0 ? i % 16 : i / 64 == 1 ? i % 64 / 16 : 1; });
    const auto b = matrixOf<T>(DIGITS * N, ROW, [](const size_t j, size_t) { return j / N == 2 ? j % 16 : j / N == 3 ? j % N / 16 : 1; });
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    typename Place::template Buffer<float> d(static_cast<size_t>(DIGITS) * WARPGROUP * REGISTERS);
    place.template run<Check>({ bufferA.ptr, bufferB.ptr, d.ptr });
    const std::vector<float> got = d.download();
    int wrong = 0, likeOther = 0;
    std::string first;
    for (int t = 0; t < WARPGROUP; ++t) {
        for (int r = 0; r < REGISTERS; ++r) {
            const auto digit = [&](const int n) { return got[(static_cast<size_t>(n) * WARPGROUP + t) * REGISTERS + r] / DEPTH<T>; };
            const int row = positionFrom(digit(0), digit(1)), column = positionFrom(digit(2), digit(3));
            const Position p = positionInD(t, r), other = positionInD(t, r ^ 2);
            if (row == p.row && column == p.column) continue;
            if (row == other.row && column == other.column) ++likeOther;
            if (++wrong > 3) continue;
            first += (first.empty() ? "" : "; ") + threadHas(t, r) + " has the row " + std::to_string(row) + ", column " + std::to_string(column) +
                     " of D, not " + std::to_string(p.row) + ", " + std::to_string(p.column) +
                     (row < 0 || column < 0 ? " (values " + number(digit(0)) + " " + number(digit(1)) + " " + number(digit(2)) + " " + number(digit(3)) + ")" : "");
        }
    }
    return okIf(wrong == 0, wrong == 0 ? "" : std::to_string(wrong) + " of " + std::to_string(WARPGROUP * REGISTERS) + " registers: " + first +
                (likeOther == wrong ? "; all of them fit if the registers r and r + 2 are exchanged" : ""));
}

template <typename T, typename Place>
static Result testLayoutOfA(Place& place) {
    using Check = LayoutOfACheck<T>;
    constexpr int N = Check::N, K = DEPTH<T>;
    const auto a = matrixOf<T>(DIGITS * 64, K, [](const size_t i, const size_t k) {
        return i / 64 == 0 ? i % 16 : i / 64 == 1 ? i % 64 / 16 : i / 64 == 2 ? k % 16 : k / 16;
    });
    const auto b = matrixOf<T>(DIGITS * N, Check::ROW, [](const size_t j, const size_t k) { return j / N < 2 || j % N == k ? 1 : 0; });
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    typename Place::template Buffer<float> d(static_cast<size_t>(DIGITS) * WARPGROUP * N / 2);
    place.template run<Check>({ bufferA.ptr, bufferB.ptr, d.ptr });
    const std::vector<float> got = d.download();
    int wrongRows = 0, wrongColumns = 0;
    std::string firstRow, firstColumn;
    for (int t = 0; t < WARPGROUP; ++t) {
        for (int r = 0; r < N / 2; ++r) {
            const Position p = positionInD(t, r);
            if (p.column >= K) continue;
            const auto value = [&](const int n) { return got[(static_cast<size_t>(n) * WARPGROUP + t) * (N / 2) + r]; };
            const int row = positionFrom(value(0) / K, value(1) / K), column = positionFrom(value(2), value(3));
            const std::string where = "for the row " + std::to_string(p.row) + ", column " + std::to_string(p.column) + " of A the product took ";
            if (row != p.row && wrongRows++ == 0) firstRow = where + "an element that the PTX ISA has in the row " + std::to_string(row) + " (values " + number(value(0)) + " " + number(value(1)) + ")";
            if (column != p.column && wrongColumns++ == 0) firstColumn = where + "an element that the PTX ISA has in the column " + std::to_string(column) + " (values " + number(value(2)) + " " + number(value(3)) + ")";
        }
    }
    std::string text;
    if (wrongRows > 0) text = std::to_string(wrongRows) + " rows of " + std::to_string(64 * K) + ": " + firstRow;
    if (wrongColumns > 0) text += (text.empty() ? "" : "; ") + std::to_string(wrongColumns) + " columns of " + std::to_string(64 * K) + ": " + firstColumn;
    return okIf(text.empty(), text);
}

template <typename T, int LINE, Matrix MATRIX, typename Place>
static Result testAddresses(Place& place) {
    using Check = AddressesCheck<T, LINE, MATRIX>;
    constexpr int N = Check::N, SIZE = static_cast<int>(sizeof(T)), K = DEPTH<T>;
    constexpr bool MN_MAJOR = MATRIX == Matrix::MN_MAJOR_B;
    std::vector<uint32_t> digits(16);
    for (int n = 0; n < 16; ++n) {
        const T value = fromFloat<T>(static_cast<float>(n));
        digits[n] = bitsAt(&value, 0);
    }
    const auto unit = [](const size_t i, const size_t k) { return i == k ? 1 : 0; };
    const typename Place::template Buffer<uint32_t> bufferDigits(digits);
    const typename Place::template Buffer<T> unitA(matrixOf<T>(64, K, unit)), unitB(matrixOf<T>(N, 128 / SIZE, unit));
    typename Place::template Buffer<int> element(static_cast<size_t>(Check::PRODUCTS) * WARPGROUP * N / 2);
    place.template run<Check>({ bufferDigits.ptr, unitA.ptr, unitB.ptr, element.ptr });
    const std::vector<int> got = element.download();
    const std::vector<Reading> readings = allReadings();
    std::vector<size_t> fits(readings.size(), 0);
    size_t all = 0;
    std::string first;
    for (int j = 0; j < Check::PRODUCTS; ++j) {
        const uint64_t descriptor = Check::descriptor(0, j);
        for (int t = 0; t < WARPGROUP; ++t) {
            for (int r = 0; r < N / 2; ++r) {
                const Position p = positionInD(t, r);
                const int i = MATRIX == Matrix::A ? p.row : p.column, k = MATRIX == Matrix::A ? p.column : p.row;
                if (k >= K) continue;
                ++all;
                const int from = got[(static_cast<size_t>(j) * WARPGROUP + t) * (N / 2) + r];
                for (size_t n = 0; n < readings.size(); ++n) {
                    fits[n] += static_cast<int>(elementAddress(descriptor, MN_MAJOR, i, k, SIZE, readings[n])) == from * SIZE;
                }
                if (first.empty() && fits[0] != all) {
                    first = "product " + std::to_string(j) + ", element k = " + std::to_string(k) + " of the " + (MATRIX == Matrix::A ? "row " : "column ") +
                            std::to_string(i) + " comes from " + (from < 0 ? "no place of the tile" : "byte " + std::to_string(from * SIZE)) +
                            " of the tile, not from " + std::to_string(elementAddress(descriptor, MN_MAJOR, i, k, SIZE));
                }
            }
        }
    }
    if (fits[0] == all) return okIf(true);
    const size_t best = std::max_element(fits.begin(), fits.end()) - fits.begin();
    return okIf(false, std::to_string(all - fits[0]) + " of " + std::to_string(all) + " elements: " + first +
                (best > 0 && fits[best] > all / 2 ? "; " + percent(fits[best], all) + " fit a matrix that is read" + nameOf(readings[best]).substr(1) : ""));
}

// D = A B of matrices of elements, A by rows and B by columns
static std::vector<float> productOf(const std::vector<float>& a, const std::vector<float>& b, const int k, const int from, const int to) {
    const size_t m = a.size() / k, n = b.size() / k;
    std::vector<float> d(m * n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float sum = 0.f;
            for (int e = from; e < to; ++e) sum += a[i * k + e] * b[j * k + e];
            d[i * n + j] = sum;
        }
    }
    return d;
}
// The elements that the products read from a tile: count vectors of products * DEPTH elements
template <typename Tile, typename T, typename Descriptor>
static std::vector<float> readTile(const std::vector<T>& x, const int count, const int products, const bool mnMajor, const Reading reading,
                                   const Descriptor& descriptor) {
    std::vector<char> shared(Tile::BYTES);
    for (int n = 0; n < Tile::BYTES / 16; ++n) {
        std::memcpy(&shared[Tile::place(n * 16 / Tile::ROW_BYTES, n * 16 % Tile::ROW_BYTES)], reinterpret_cast<const char*>(x.data()) + n * 16, 16);
    }
    std::vector<float> elements(static_cast<size_t>(count) * products * DEPTH<T>, NAN);
    for (int j = 0; j < products; ++j) {
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < DEPTH<T>; ++k) {
                const size_t at = elementAddress(descriptor(j), mnMajor, i, k, sizeof(T), reading);
                T value;
                if (at + sizeof(T) > shared.size()) continue;
                std::memcpy(static_cast<void*>(&value), &shared[at], sizeof(T));
                elements[(static_cast<size_t>(i) * products + j) * DEPTH<T> + k] = valueOf(value);
            }
        }
    }
    return elements;
}
template <typename T>
static std::vector<float> valuesOf(const std::vector<T>& x) {
    std::vector<float> values(x.size());
    std::transform(x.begin(), x.end(), values.begin(), [](const T e) { return valueOf(e); });
    return values;
}

// The registers of D of the threads of a warpgroup against the expected matrix: nothing if they are equal
static std::string wrongRegisters(const float* got, const std::vector<float>& expected, const int n) {
    int wrong = 0, notANumber = 0;
    std::set<int> warps;
    std::string first;
    for (int t = 0; t < WARPGROUP; ++t) {
        for (int r = 0; r < n / 2; ++r) {
            const Position p = positionInD(t, r);
            const float x = got[t * (n / 2) + r], right = expected[static_cast<size_t>(p.row) * n + p.column];
            if (x == right) continue;
            notANumber += std::isnan(x) ? 1 : 0;
            warps.insert(t / WARP);
            if (++wrong <= 4) first += (first.empty() ? "" : "; ") + threadHas(t, r) + " (row " + std::to_string(p.row) + ", column " + std::to_string(p.column) + "): " + number(x) + " instead of " + number(right);
        }
    }
    if (wrong == 0) return "";
    std::string ofWarps;
    for (const int w : warps) ofWarps += (ofWarps.empty() ? "" : ", ") + std::to_string(w);
    return std::to_string(wrong) + " of " + std::to_string(WARPGROUP * n / 2) + " values are wrong, " + std::to_string(notANumber) + " of them NaN, in the warps " + ofWarps + ": " + first;
}

template <typename Check, typename T, typename Place>
static Result testProducts(Place& place, const bool adds) {
    constexpr int N = Check::N, PRODUCTS = Check::PRODUCTS, K = PRODUCTS * DEPTH<T>;
    const std::vector<T> a = smallIntegers<T>(64, K, 1);
    const std::vector<T> b = Check::MN_MAJOR ? smallIntegers<T>(K, N, 2) : smallIntegers<T>(N, K, 2);
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    typename Place::template Buffer<float> d(static_cast<size_t>(WARPGROUP) * N / 2);
    place.template run<Check>({ bufferA.ptr, bufferB.ptr, adds, d.ptr });
    const std::vector<float> got = d.download();

    const auto matrixB = [&](const Reading reading) {
        return readTile<typename Check::TileOfB>(b, N, PRODUCTS, Check::MN_MAJOR, reading, [](const int j) { return Check::descriptorOfB(0, j); });
    };
    const auto matrixA = [&](const Reading reading) {
        return readTile<typename Check::TileOfA>(a, 64, PRODUCTS, false, reading, [](const int j) { return Check::TileOfA::kMajor(0, j * 32); });
    };
    // The expected D without any descriptor: from the matrices as they are in global memory
    std::vector<float> columnsOfB(static_cast<size_t>(N) * K);
    for (int j = 0; j < N; ++j) for (int k = 0; k < K; ++k) columnsOfB[static_cast<size_t>(j) * K + k] = valueOf(Check::MN_MAJOR ? b[static_cast<size_t>(k) * N + j] : b[static_cast<size_t>(j) * K + k]);
    const std::vector<float> rowsOfA = valuesOf(a);
    std::vector<float> presets(static_cast<size_t>(64) * N, 0.f);
    for (int t = 0; t < WARPGROUP; ++t) for (int r = 0; r < N / 2; ++r) {
        const Position p = positionInD(t, r);
        presets[static_cast<size_t>(p.row) * N + p.column] = Check::preset(t, r);
    }
    const auto withPresets = [&](std::vector<float> x) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += presets[i];
        return x;
    };
    std::vector<float> expected = productOf(rowsOfA, columnsOfB, K, 0, K);
    if (adds) expected = withPresets(expected);
    const std::string wrong = wrongRegisters(got.data(), expected, N);
    if (wrong.empty()) return okIf(true);

    // What the values fit
    size_t most = 0;
    std::string what;
    const auto consider = [&](const std::vector<float>& candidate, const std::string& name) {
        for (const int exchanged : { 0, 2 }) {
            size_t fits = 0;
            for (int t = 0; t < WARPGROUP; ++t) for (int r = 0; r < N / 2; ++r) {
                const Position p = positionInD(t, r ^ exchanged);
                fits += got[static_cast<size_t>(t) * (N / 2) + r] == candidate[static_cast<size_t>(p.row) * N + p.column];
            }
            if (fits > most) {
                most = fits;
                what = name + (exchanged ? ", with the registers r and r + 2 of D exchanged" : "");
            }
        }
    };
    const std::vector<Reading> readings = allReadings();
    for (size_t i = 0; i < (Check::IN_REGISTERS ? 1 : readings.size()); ++i) {
        const std::vector<float> ofA = Check::IN_REGISTERS ? rowsOfA : matrixA(readings[i]);
        for (const Reading ofB : readings) {
            const std::vector<float> b1 = matrixB(ofB), sum = productOf(ofA, b1, K, 0, K);
            const std::string readA = nameOf(readings[i]), readB = nameOf(ofB);
            const std::string name = (readA.empty() ? "" : "A read" + readA.substr(1)) + (readA.empty() || readB.empty() ? "" : " and ") + (readB.empty() ? "" : "B read" + readB.substr(1));
            const std::string also = name.empty() ? "" : ", " + name;
            consider(adds ? withPresets(sum) : sum, name.empty() ? "the right matrices" : name);
            if (adds) consider(sum, "the old D ignored" + also);
            else consider(withPresets(sum), "the preset of another check added" + also);
            consider(productOf(ofA, b1, K, K - DEPTH<T>, K), "only the last product, without the sum" + also);
            consider(productOf(ofA, b1, K, 0, DEPTH<T>), "only the first product" + also);
            if (PRODUCTS > 1) consider(productOf(ofA, b1, K, DEPTH<T>, K), "all the products but the first" + also);
        }
    }
    const size_t all = static_cast<size_t>(WARPGROUP) * N / 2;
    return okIf(false, wrong + ". " + (most * 4 > all ? percent(most, all) + " of the values fit: " + what : "They fit none of the other readings, sums or layouts that this check knows"));
}

template <typename T, bool STORES, bool FENCE, typename Place>
static Result testPhases(Place& place) {
    using Check = PhasesCheck<T, STORES, FENCE>;
    constexpr int N = Check::N, PHASES = Check::PHASES, K = DEPTH<T>, ROW = Check::ROW;
    const std::vector<T> a = smallIntegers<T>(64 + PHASES, K, 3), b = smallIntegers<T>(PHASES * N, ROW, 4);
    std::vector<float> expected;
    for (int phase = 0; phase < PHASES; ++phase) {
        std::vector<float> rows(64 * K), columns(static_cast<size_t>(N) * K);
        for (int i = 0; i < 64 * K; ++i) rows[i] = valueOf(a[phase * K + i]);
        for (int j = 0; j < N; ++j) for (int k = 0; k < K; ++k) columns[j * K + k] = valueOf(b[(static_cast<size_t>(phase) * N + j) * ROW + k]);
        const std::vector<float> d = productOf(rows, columns, K, 0, K);
        expected.insert(expected.end(), d.begin(), d.end());
    }
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    const typename Place::template Buffer<float> bufferD(expected);
    const int blocks = Place::CLUSTERS;
    typename Place::template Buffer<int> wrong(static_cast<size_t>(blocks) * WARPGROUP * 2);
    place.template run<Check>({ bufferA.ptr, bufferB.ptr, bufferD.ptr, wrong.ptr }, blocks);
    const std::vector<int> got = wrong.download();
    long values = 0;
    int threads = 0, firstPhase = PHASES;
    for (size_t t = 0; t < got.size(); t += 2) {
        values += got[t];
        threads += got[t] > 0 ? 1 : 0;
        if (got[t] > 0) firstPhase = std::min(firstPhase, got[t + 1]);
    }
    const std::string text = std::to_string(values) + " wrong values in " + std::to_string(threads) + " of " + std::to_string(blocks * WARPGROUP) +
                             " threads" + (values > 0 ? ", the first in the phase " + std::to_string(firstPhase) + " of " + std::to_string(PHASES) : "");
    return okIf(values == 0, values == 0 ? "" : text + (firstPhase > 0 ? ": the products read the tile of an earlier phase" : ""));
}

template <typename T, typename Place>
static Result testSum(Place& place) {
    using Check = SumCheck<T>;
    constexpr int N = Check::N;
    const auto a = matrixOf<T>(64, DEPTH<T>, [](size_t, const size_t k) { return k == 0 ? 1 : k == 2 ? 256 : 0; });
    const auto b = matrixOf<T>(2 * N, Check::ROW, [](const size_t j, const size_t k) {
        const int power = static_cast<int>(j % N % 17);
        return k == 0 ? 1.0 : k == 2 && j >= N && power >= 2 ? std::ldexp(1.0, power - 8) : 0.0;
    });
    const typename Place::template Buffer<T> bufferA(a), bufferB(b);
    typename Place::template Buffer<float> kept(static_cast<size_t>(2) * WARPGROUP * N / 2);
    place.template run<Check>({ bufferA.ptr, bufferB.ptr, kept.ptr });
    const std::vector<float> got = kept.download();
    // The largest power from which on 1 is not exactly 1 any more, for each way of adding it
    int bits[2];
    std::string values;
    for (int inProduct = 0; inProduct < 2; ++inProduct) {
        const int first = inProduct ? 2 : 0, end = inProduct ? 17 : 32;
        bits[inProduct] = end;
        for (int power = end - 1; power >= first; --power) {
            for (int t = 0; t < WARPGROUP; ++t) for (int r = 0; r < N / 2; ++r) {
                const int column = positionInD(t, r).column;
                const float x = got[(static_cast<size_t>(inProduct) * WARPGROUP + t) * (N / 2) + r];
                if ((inProduct ? column % 17 : column % 32) != power) continue;
                if (x != 1.f) bits[inProduct] = power;
                if (t == 0 && r < 2 && power <= 1) values += (values.empty() ? "" : ", ") + number(x);
            }
        }
    }
    // Added to 2^power, 1 needs power + 1 bits
    return okIf(bits[0] >= 12 && bits[1] >= 12, "D keeps " + std::to_string(bits[0]) + " bits when a product is added to it, and " +
                (bits[1] == 17 ? "17 or more" : std::to_string(bits[1])) + " in the sum of one product");
}

template <typename Check, typename T, int D, int KEYS, typename Place>
static Result testFlight(Place& place, const int tilesOfFirst, const int tilesOfSecond, const bool leaves) {
    constexpr int TILES = Check::TILES, ROWS = Check::ROWS;
    const std::vector<T> q = smallIntegers<T>(ROWS, D, 5), k = smallIntegers<T>(TILES * KEYS, D, 6), values = smallIntegers<T>(TILES * KEYS, D, 7);
    const std::vector<T> p = smallIntegers<T>(static_cast<size_t>(TILES) * ROWS, KEYS, 8, 1);
    // In e4m3 every tile of V is transposed
    std::vector<T> v(values);
    if (sizeof(T) == 1) for (int n = 0; n < TILES; ++n) for (int e = 0; e < D; ++e) for (int key = 0; key < KEYS; ++key) v[(static_cast<size_t>(n) * D + e) * KEYS + key] = values[(static_cast<size_t>(n) * KEYS + key) * D + e];
    std::vector<float> s, o, sum(static_cast<size_t>(ROWS) * D, 0.f);
    const std::vector<float> rowsOfQ = valuesOf(q), rowsOfK = valuesOf(k), rowsOfV = valuesOf(values), rowsOfP = valuesOf(p);
    for (int n = 0; n < TILES; ++n) {
        const auto firstOfK = rowsOfK.begin() + static_cast<size_t>(n) * KEYS * D;
        const std::vector<float> scores = productOf(rowsOfQ, { firstOfK, firstOfK + KEYS * D }, D, 0, D);
        s.insert(s.end(), scores.begin(), scores.end());
        for (int row = 0; row < ROWS; ++row) for (int key = 0; key < KEYS; ++key) {
            const float probability = rowsOfP[(static_cast<size_t>(n) * ROWS + row) * KEYS + key];
            for (int e = 0; e < D; ++e) sum[static_cast<size_t>(row) * D + e] += probability * rowsOfV[(static_cast<size_t>(n) * KEYS + key) * D + e];
        }
        o.insert(o.end(), sum.begin(), sum.end());
    }
    const typename Place::template Buffer<T> bufferQ(q), bufferK(k), bufferV(v), bufferP(p);
    const typename Place::template Buffer<float> bufferS(s), bufferO(o);
    const int blocks = Place::CLUSTERS * Check::CLUSTER;
    typename Place::template Buffer<Wrong> wrong(static_cast<size_t>(blocks) * Check::THREADS * 2);
    typename Check::Arguments x{ {}, {}, bufferQ.ptr, bufferK.ptr, bufferV.ptr, bufferP.ptr, bufferS.ptr, bufferO.ptr,
                                 { tilesOfFirst, tilesOfSecond }, leaves, wrong.ptr };
    using TileOfK = typename Check::TileOfK;
    using TileOfV = typename Check::TileOfV;
    if (place.features().tileLoads) {
        x.mapOfK = place.map(static_cast<const T*>(bufferK.ptr), D, TILES * KEYS, TileOfK::LINE, KEYS);
        x.mapOfV = place.map(static_cast<const T*>(bufferV.ptr), TileOfV::ROW_BYTES / static_cast<int>(sizeof(T)), TILES * TileOfV::ROWS, TileOfV::LINE, TileOfV::ROWS);
    }
    place.template run<Check>(x, Place::CLUSTERS);
    const std::vector<Wrong> got = wrong.download();
    std::string text;
    for (int isO = 0; isO < 2; ++isO) {
        long count = 0, like[4] = { 0, 0, 0, 0 };
        std::set<int> wrongBlocks;
        std::string first;
        for (size_t n = isO; n < got.size(); n += 2) {
            if (got[n].count == 0) continue;
            const int block = static_cast<int>(n / 2) / Check::THREADS, thread = static_cast<int>(n / 2) % Check::THREADS;
            if (count == 0) first = "block " + std::to_string(block) + ", " + threadHas(thread, got[n].reg) + ", tile " + std::to_string(got[n].tile) + ": " + number(got[n].got) + " instead of " + number(got[n].expected);
            count += got[n].count;
            for (int i = 0; i < 4; ++i) like[i] += got[n].like[i];
            wrongBlocks.insert(block);
        }
        if (count == 0) continue;
        text += (text.empty() ? "" : ". ") + std::string(isO ? "O" : "S") + ": " + std::to_string(count) + " wrong values in " + std::to_string(wrongBlocks.size()) + " of " + std::to_string(blocks) + " blocks, the first in " + first;
        const int best = static_cast<int>(std::max_element(like, like + 4) - like);
        const char* const names[4] = { "2 tiles before (a buffer that is read too early)", "the tile before (a wait that ends too early)",
                                       "the tile after (the buffers exchanged)", "2 tiles after (a buffer that is overwritten too early)" };
        if (!isO && like[best] * 2 > count) text += "; " + percent(like[best], count) + " of them are the values of " + names[best];
    }
    return okIf(text.empty(), text);
}

template <typename T, int LINE, int CLUSTER, typename Place>
static Result testLoad(Place& place, const int row) {
    using Check = LoadCheck<T, LINE, CLUSTER>;
    using Tile = typename Check::Tile;
    constexpr int N = Check::N, PLANE = 100, ROW = 2 * LINE / static_cast<int>(sizeof(T)), K = DEPTH<T>;
    const std::vector<T> plane = smallIntegers<T>(PLANE, ROW, 9), a = smallIntegers<T>(64, K, 10);
    const typename Place::template Buffer<T> bufferB(plane), bufferA(a);
    const int blocks = Place::CLUSTERS * CLUSTER;
    typename Place::template Buffer<uint4> tile(static_cast<size_t>(blocks) * Tile::BYTES / 16);
    typename Place::template Buffer<float> d(static_cast<size_t>(blocks) * WARPGROUP * N / 2);
    typename Place::template Buffer<int> cluster(static_cast<size_t>(blocks) * 2);
    place.template run<Check>({ place.map(static_cast<const T*>(bufferB.ptr), ROW, PLANE, LINE, N), row, bufferA.ptr, tile.ptr, d.ptr, cluster.ptr }, Place::CLUSTERS);
    const std::vector<int> ranks = cluster.download();
    for (int b = 0; b < blocks; ++b) {
        if (ranks[b * 2] != b % CLUSTER || ranks[b * 2 + 1] != CLUSTER) return okIf(false, "block " + std::to_string(b) + " has the rank " + std::to_string(ranks[b * 2]) + " in a cluster of " + std::to_string(ranks[b * 2 + 1]));
    }
    std::vector<char> right(Tile::BYTES, 0), plain(Tile::BYTES, 0);
    std::vector<float> columns(static_cast<size_t>(N) * K, 0.f);
    for (int i = 0; i < N && row + i < PLANE; ++i) {
        const T* const from = &plane[static_cast<size_t>(row + i) * ROW];
        for (int byte = 0; byte < 2 * LINE; byte += 16) {
            std::memcpy(&right[Tile::place(i, byte)], reinterpret_cast<const char*>(from) + byte, 16);
            std::memcpy(&plain[byte / LINE * Tile::SLAB_BYTES + i * LINE + byte % LINE], reinterpret_cast<const char*>(from) + byte, 16);
        }
        for (int k = 0; k < K; ++k) columns[static_cast<size_t>(i) * K + k] = valueOf(from[LINE / static_cast<int>(sizeof(T)) + k]);
    }
    const std::vector<uint4> tiles = tile.download();
    const std::vector<float> products = d.download(), expected = productOf(valuesOf(a), columns, K, 0, K);
    std::vector<int> wrongPieces(CLUSTER, 0), notWritten(CLUSTER, 0);
    int withoutSwizzle = 0, all = 0;
    std::string first, wrongProduct;
    for (int b = 0; b < blocks; ++b) {
        const char* const got = reinterpret_cast<const char*>(&tiles[static_cast<size_t>(b) * Tile::BYTES / 16]);
        for (int n = 0; n < Tile::BYTES; n += 16) {
            if (std::memcmp(got + n, &right[n], 16) == 0) continue;
            unsigned char bytes[16];
            std::memcpy(bytes, got + n, 16);
            ++all;
            ++wrongPieces[b % CLUSTER];
            notWritten[b % CLUSTER] += std::all_of(bytes, bytes + 16, [](const unsigned char x) { return x == 0xff; }) ? 1 : 0;
            withoutSwizzle += std::memcmp(got + n, &plain[n], 16) == 0 ? 1 : 0;
            if (!first.empty()) continue;
            first = "block " + std::to_string(b) + ", byte " + std::to_string(n) + " of the tile has the 16 bytes";
            for (int source = 0; source < N * 2 * LINE; source += 16) {
                const int fromRow = row + source / (2 * LINE);
                if (fromRow < PLANE && std::memcmp(got + n, reinterpret_cast<const char*>(plane.data()) + static_cast<size_t>(fromRow) * 2 * LINE + source % (2 * LINE), 16) == 0) {
                    first += " of the row " + std::to_string(fromRow) + ", byte " + std::to_string(source % (2 * LINE)) + " of the plane";
                    break;
                }
            }
            char hex[40];
            for (int i = 0; i < 16; ++i) std::snprintf(hex + 2 * i, 3, "%02x", bytes[i]);
            first += std::string(" (") + hex + ")";
        }
        if (wrongProduct.empty()) {
            wrongProduct = wrongRegisters(&products[static_cast<size_t>(b) * WARPGROUP * N / 2], expected, N);
            if (!wrongProduct.empty()) wrongProduct = "block " + std::to_string(b) + ": " + wrongProduct;
        }
    }
    std::string text;
    if (all > 0) {
        text = std::to_string(all) + " wrong pieces of 16 bytes: " + first;
        for (int r = 0; r < CLUSTER; ++r) text += "; rank " + std::to_string(r) + ": " + std::to_string(wrongPieces[r]);
        if (withoutSwizzle == all) text += "; all of them fit a load without the swizzle";
    }
    if (!wrongProduct.empty()) text += (text.empty() ? "the tile is right, but not the product with it, " : "; the product with it, ") + wrongProduct;
    return okIf(text.empty(), text);
}

template <int CLUSTER, typename Place>
static Result testNeighbour(Place& place) {
    using Check = NeighbourCheck<CLUSTER>;
    const int blocks = Place::CLUSTERS * CLUSTER;
    typename Place::template Buffer<uint4> read(static_cast<size_t>(blocks) * WARPGROUP);
    place.template run<Check>({ read.ptr }, Place::CLUSTERS);
    const std::vector<uint4> got = read.download();
    size_t wrong = 0;
    std::string first;
    for (size_t n = 0; n < got.size(); ++n) {
        const unsigned int block = static_cast<unsigned int>(n / WARPGROUP), thread = static_cast<unsigned int>(n % WARPGROUP);
        const unsigned int rank = (block + 1) % CLUSTER, from = block / CLUSTER * CLUSTER + rank;
        const uint4 x = got[n];
        if (x.x == from && x.y == thread && x.z == rank && x.w == CLUSTER) continue;
        if (wrong++ == 0) {
            first = "block " + std::to_string(block) + ", thread " + std::to_string(thread) + " read what the block " + std::to_string(x.x) + ", thread " + std::to_string(x.y) + " wrote (rank " +
                    std::to_string(x.z) + " of a cluster of " + std::to_string(x.w) + "), not the block " + std::to_string(from) + ", rank " + std::to_string(rank);
        }
    }
    return okIf(wrong == 0, wrong == 0 ? "" : std::to_string(wrong) + " of " + std::to_string(got.size()) + " threads: " + first);
}

// ---- The list ----------------------------------------------------------------------------------------------------------------

template <typename Place>
struct Check {
    std::string what;
    std::function<Result(Place&)> run;
    bool toKnow = false;   // what the PTX ISA does not promise: the line says what happens, and it never fails
};
template <typename T>
static std::string nameOfType() { return std::is_same_v<T, Fp8> ? "e4m3" : std::is_same_v<T, Fp16> ? "fp16" : "bf16"; }

template <typename Place>
class ListOfChecks {
    struct Needs {
        int fp8, tileLoads, multicast, sharedBytes;
    };
    void add(const std::string& what, const Needs needs, const std::function<Result(Place&)>& run, const bool toKnow = false) {
        checks.push_back({ what, [needs, run](Place& place) -> Result {
            const Features x = place.features();
            if (needs.fp8 && !x.fp8) return { Result::LEFT_OUT, "needs products of e4m3 (sm_89 or newer)" };
            if (needs.tileLoads && !x.tileLoads) return { Result::LEFT_OUT, "needs tile loads and clusters (sm_90 or newer)" };
            if (needs.multicast && !x.multicast) return { Result::LEFT_OUT, "needs multicast (a build for sm_90a)" };
            if (needs.sharedBytes > place.sharedBytes()) return { Result::LEFT_OUT, "needs " + std::to_string(needs.sharedBytes) + " bytes of shared memory for a block" };
            return run(place);
        }, toKnow });
    }
    template <typename T>
    static constexpr int FP8 = sizeof(T) == 1 ? 1 : 0;

    template <typename T>
    void addLayouts() {
        add("which thread has which element of D, " + nameOfType<T>(), { FP8<T>, 0, 0, 0 }, [](Place& place) { return testLayoutOfD<T>(place); });
        add("which thread has which element of A, " + nameOfType<T>(), { FP8<T>, 0, 0, 0 }, [](Place& place) { return testLayoutOfA<T>(place); });
    }
    template <typename T, int LINE, Matrix MATRIX>
    void addAddresses() {
        const std::string matrix = MATRIX == Matrix::A ? "A" : MATRIX == Matrix::B ? "B" : "a transposed B";
        add("where a product reads " + matrix + ", swizzle of " + std::to_string(LINE) + " bytes, " + nameOfType<T>(), { FP8<T>, 0, 0, 0 },
            [](Place& place) { return testAddresses<T, LINE, MATRIX>(place); });
    }
    template <typename T, int LINE, int N, int K, bool A_IN_REGISTERS, bool B_MN_MAJOR>
    void addProducts(const std::string& what, const bool adds) {
        using Products = ProductsCheck<T, LINE, N, K, A_IN_REGISTERS, B_MN_MAJOR>;
        add(what + ", 64 x " + std::to_string(N) + " x " + std::to_string(DEPTH<T>) + ", " + std::to_string(Products::PRODUCTS) + (Products::PRODUCTS > 1 ? " products" : " product") + ", A in " +
            (A_IN_REGISTERS ? "registers" : "shared memory") + (B_MN_MAJOR ? ", B transposed" : "") + ", swizzle " + std::to_string(LINE) + ", " + nameOfType<T>(),
            { FP8<T>, 0, 0, Products::SMEM_BYTES }, [adds](Place& place) { return testProducts<Products, T>(place, adds); });
    }
    template <typename T, bool STORES>
    void addPhases() {
        const std::string by = STORES ? "stores" : "cp.async";
        add("16 phases, a new B by " + by + " and fence.proxy.async, " + nameOfType<T>(), { FP8<T>, 0, 0, 0 }, [](Place& place) { return testPhases<T, STORES, true>(place); });
    }
    template <typename T, int D, int KEYS, int WARPGROUPS, Feed FEED>
    void addFlight(const std::string& what, const int tilesOfFirst = 8, const int tilesOfSecond = 8, const bool leaves = false) {
        using Flight = FlightCheck<T, D, KEYS, WARPGROUPS, FEED>;
        add(what + ", D " + std::to_string(D) + ", " + std::to_string(KEYS) + " keys, " + std::to_string(4 * WARPGROUPS) + " warps, " + nameOfType<T>(),
            { FP8<T>, FEED == Feed::COPIES ? 0 : 1, FEED == Feed::CLUSTER_OF_2 ? 1 : 0, Flight::SMEM_BYTES },
            [=](Place& place) { return testFlight<Flight, T, D, KEYS>(place, tilesOfFirst, tilesOfSecond, leaves); }, leaves);
    }
public:
    std::vector<Check<Place>> checks;
    ListOfChecks() {
        addLayouts<Bf16>();
        addLayouts<Fp16>();
        addLayouts<Fp8>();
        addAddresses<Bf16, 128, Matrix::B>();
        addAddresses<Bf16, 128, Matrix::A>();
        addAddresses<Bf16, 128, Matrix::MN_MAJOR_B>();
        addAddresses<Bf16, 64, Matrix::B>();
        addAddresses<Bf16, 64, Matrix::A>();
        addAddresses<Bf16, 64, Matrix::MN_MAJOR_B>();
        addAddresses<Fp16, 128, Matrix::MN_MAJOR_B>();
        addAddresses<Fp8, 128, Matrix::B>();
        addAddresses<Fp8, 128, Matrix::A>();
        addAddresses<Fp8, 64, Matrix::B>();
        addAddresses<Fp8, 64, Matrix::A>();
        const std::string equal = "D = A B (D is NaN before it)", plus = "D = A B + D";
        addProducts<Bf16, 128, 64, 64, true, false>(equal, false);
        addProducts<Bf16, 128, 64, 64, true, false>(plus, true);
        addProducts<Fp16, 128, 64, 64, true, false>(equal, false);
        addProducts<Fp16, 128, 64, 64, true, false>(plus, true);
        addProducts<Fp8, 64, 64, 64, true, false>(equal, false);
        addProducts<Fp8, 64, 64, 64, true, false>(plus, true);
        // The products of an attention, for D 64 and 128
        const std::string s = "S = Q K^T", o = "O = O + P V", other = "other forms";
        addProducts<Bf16, 128, 128, 64, false, false>(s, false);
        addProducts<Bf16, 128, 128, 128, false, false>(s, false);
        addProducts<Bf16, 128, 64, 64, false, false>(s, false);
        addProducts<Bf16, 128, 64, 128, false, false>(s, false);
        addProducts<Bf16, 128, 64, 128, true, true>(o, true);
        addProducts<Bf16, 128, 128, 128, true, true>(o, true);
        addProducts<Fp16, 128, 128, 64, false, false>(s, false);
        addProducts<Fp16, 128, 128, 128, false, false>(s, false);
        addProducts<Fp16, 128, 64, 128, true, true>(o, true);
        addProducts<Fp16, 128, 128, 128, true, true>(o, true);
        addProducts<Fp8, 64, 128, 64, false, false>(s, false);
        addProducts<Fp8, 128, 128, 128, false, false>(s, false);
        addProducts<Fp8, 64, 64, 64, false, false>(s, false);
        addProducts<Fp8, 128, 64, 128, false, false>(s, false);
        addProducts<Fp8, 128, 64, 128, true, false>(o + " (V turned)", true);
        addProducts<Fp8, 128, 128, 128, true, false>(o + " (V turned)", true);
        addProducts<Bf16, 64, 64, 64, true, false>(other, false);
        addProducts<Bf16, 64, 64, 64, true, true>(other, false);
        addProducts<Bf16, 64, 64, 64, false, true>(other, false);
        addProducts<Bf16, 128, 64, 64, false, true>(other, false);
        addProducts<Fp16, 128, 64, 64, false, true>(other, false);
        addProducts<Fp16, 64, 64, 64, false, false>(other, false);
        addPhases<Bf16, true>();
        addPhases<Bf16, false>();
        addPhases<Fp8, true>();
        addPhases<Fp8, false>();
        add("the same by stores, without fence.proxy.async, bf16", { 0, 0, 0, 0 }, [](Place& place) { return testPhases<Bf16, true, false>(place); }, true);
        add("the same by cp.async, without fence.proxy.async, bf16", { 0, 0, 0, 0 }, [](Place& place) { return testPhases<Bf16, false, false>(place); }, true);
        add("the bits of a sum, bf16", { 0, 0, 0, 0 }, [](Place& place) { return testSum<Bf16>(place); });
        add("the bits of a sum, fp16", { 0, 0, 0, 0 }, [](Place& place) { return testSum<Fp16>(place); });
        add("the bits of a sum, e4m3", { 1, 0, 0, 0 }, [](Place& place) { return testSum<Fp8>(place); });
        const std::string flight = "S and O in flight, wait_group 1 and 0, buffers by cp.async";
        addFlight<Bf16, 64, 128, 1, Feed::COPIES>(flight);
        addFlight<Bf16, 64, 64, 2, Feed::COPIES>(flight);
        addFlight<Bf16, 128, 64, 1, Feed::COPIES>(flight);
        addFlight<Bf16, 128, 128, 2, Feed::COPIES>(flight);
        addFlight<Fp8, 64, 128, 2, Feed::COPIES>(flight);
        addFlight<Fp8, 128, 128, 2, Feed::COPIES>(flight);
        // Tile loads
        const Needs loads{ 0, 1, 0, 0 };
        add("a tile load, swizzle of 128 bytes, and a product without a fence, bf16", loads, [](Place& place) { return testLoad<Bf16, 128, 1>(place, 16); });
        add("a tile load, swizzle of 64 bytes, and a product without a fence, bf16", loads, [](Place& place) { return testLoad<Bf16, 64, 1>(place, 16); });
        add("a tile load, swizzle of 64 bytes, and a product without a fence, e4m3", { 1, 1, 0, 0 }, [](Place& place) { return testLoad<Fp8, 64, 1>(place, 16); });
        add("rows past the end of the tensor are zeros, bf16", loads, [](Place& place) { return testLoad<Bf16, 128, 1>(place, 67); });
        add("rows past the end of the tensor are zeros, e4m3", { 1, 1, 0, 0 }, [](Place& place) { return testLoad<Fp8, 64, 1>(place, 67); });
        const std::string byLoads = "the last warp loads the next tile into a free buffer";
        addFlight<Bf16, 64, 64, 1, Feed::LOADS>(byLoads);
        addFlight<Bf16, 64, 128, 2, Feed::LOADS>(byLoads);
        addFlight<Bf16, 64, 64, 3, Feed::LOADS>(byLoads);
        addFlight<Bf16, 64, 128, 3, Feed::LOADS>(byLoads);
        addFlight<Bf16, 128, 64, 2, Feed::LOADS>(byLoads);
        addFlight<Bf16, 128, 128, 2, Feed::LOADS>(byLoads);
        addFlight<Fp8, 64, 128, 2, Feed::LOADS>(byLoads);
        addFlight<Fp8, 128, 128, 2, Feed::LOADS>(byLoads);
        // Clusters
        add("clusters of 2: a load from the shared memory of the other block", loads, [](Place& place) { return testNeighbour<2>(place); });
        add("clusters of 4: a load from the shared memory of the next block", loads, [](Place& place) { return testNeighbour<4>(place); });
        const Needs multicast{ 0, 1, 1, 0 };
        add("clusters of 2: one tile load for all the blocks, bf16", multicast, [](Place& place) { return testLoad<Bf16, 128, 2>(place, 16); });
        add("clusters of 4: one tile load for all the blocks, bf16", multicast, [](Place& place) { return testLoad<Bf16, 128, 4>(place, 16); });
        add("clusters of 2: one tile load for all the blocks, rows past the end, e4m3", { 1, 1, 1, 0 }, [](Place& place) { return testLoad<Fp8, 64, 2>(place, 67); });
        addFlight<Bf16, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: one load for both");
        addFlight<Bf16, 128, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: one load for both");
        addFlight<Fp8, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: one load for both");
        addFlight<Bf16, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: the second block has 5 tiles, the last loads are for one block", 8, 5);
        addFlight<Bf16, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: the first block has 5 tiles, and the second one loads the last ones", 5, 8);
        addFlight<Bf16, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: the second block ends after 5 tiles without a barrier of the cluster", 8, 5, true);
        addFlight<Bf16, 64, 128, 2, Feed::CLUSTER_OF_2>("clusters of 2: the first block, which loads for both, ends after 5 tiles without a barrier of the cluster", 5, 8, true);
    }
};

// ---- The run on the GPU -------------------------------------------------------------------------------------------------

struct Counts {
    volatile size_t current;
    volatile int passed, failed, leftOut;
};
template <typename Place>
static void printLine(const Check<Place>& check, const size_t n, Result result, Counts& counts) {
    if (check.toKnow && result.state != Result::LEFT_OUT) result = okIf(true, "to know: " + (result.text.empty() ? "all the values are right" : result.text));
    const char* const names[3] = { "FAIL     ", "ok       ", "LEFT OUT " };
    std::cout << names[result.state] << n + 1 << "  " << check.what << (result.text.empty() ? "" : ": " + result.text) << std::endl;
    if (result.state == Result::OK) counts.passed = counts.passed + 1;
    else if (result.state == Result::FAILED) counts.failed = counts.failed + 1;
    else counts.leftOut = counts.leftOut + 1;
}

/* The checks run in a child process, because CUDA can not be used any more after a wrong instruction, and a wait can last for
 * ever. After such a check the next ones run in a new child. This process does not use CUDA. late: how the stand-in works. */
static void runOnGpu(const bool late, const std::string& only, Counts& counts) {
    constexpr int SECONDS = 60;   // for one check, with the start of CUDA
    const std::vector<Check<OnGpu>> checks = ListOfChecks<OnGpu>().checks;
    for (size_t first = 0; first < checks.size();) {
        counts.current = first;
        std::cout << std::flush;
        const pid_t child = fork();
        if (child < 0) throw std::runtime_error("fork failed");
        if (child == 0) {
            size_t n = first;
            try {
                OnGpu place(late);
                if (first == 0) {
                    cudaDeviceProp device;
                    check(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties");
                    std::cout << "WGMMA instructions on " << device.name << ", compute capability " << device.major << "." << device.minor << ", " << device.multiProcessorCount
                              << " SMs, " << place.sharedBytes() << " bytes of shared memory for a block. The products are "
                              << (place.features().wgmma ? "wgmma.mma_async" : late ? "loops of mma.sync, executed at the wait" : "loops of mma.sync, executed at once")
                              << " (a build for __CUDA_ARCH__ " << place.features().arch << ")" << std::endl;
                }
                for (; n < checks.size(); ++n) {
                    counts.current = n;
                    if (checks[n].what.find(only) != std::string::npos) printLine(checks[n], n, checks[n].run(place), counts);
                }
            } catch (const std::exception& error) {   // an error of CUDA
                printLine(checks[n], n, okIf(false, error.what()), counts);
                _exit(1);
            }
            _exit(0);
        }
        int status = 0;
        size_t current = first;
        bool tooLate = false;
        for (int tenths = 0; waitpid(child, &status, WNOHANG) == 0; ++tenths) {
            usleep(100000);
            if (counts.current != current) {
                current = counts.current;
                tenths = 0;
            } else if (tenths > 10 * SECONDS && !tooLate) {
                tooLate = true;
                kill(child, SIGKILL);
            }
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) break;
        current = counts.current;
        if (tooLate) printLine(checks[current], current, okIf(false, "no answer in " + std::to_string(SECONDS) + " s: a wait or a product does not end"), counts);
        else if (!WIFEXITED(status) || WEXITSTATUS(status) != 1) printLine(checks[current], current, okIf(false, "the process ended"), counts);
        first = current + 1;
    }
}

// What the products are on this computer, from a child process
enum { NO_GPU, STAND_IN, WGMMA, WRONG_BUILD };
static int gpuOfThisBuild() {
    std::cout << std::flush;
    const pid_t child = fork();
    if (child < 0) throw std::runtime_error("fork failed");
    if (child == 0) {
        int gpus = 0;
        if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus == 0) _exit(NO_GPU);
        try {
            if (OnGpu(false).features().wgmma) _exit(WGMMA);
            cudaDeviceProp device;
            check(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties");
            _exit(device.major == 9 ? WRONG_BUILD : STAND_IN);
        } catch (const std::exception& error) {
            std::cout << "FAIL     the first kernel: " << error.what() << std::endl;
            _exit(WGMMA);   // the checks will say it too
        }
    }
    int status = 0;
    waitpid(child, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : WGMMA;
}

// ---- The test of the checks, on the CPU ----------------------------------------------------------------------------------

static int failures = 0;
static void report(const std::string& what, const bool ok, const std::string& text = "") {
    std::cout << (ok ? "ok       " : "FAIL     ") << what << (text.empty() ? "" : ": " + text) << std::endl;
    failures += ok ? 0 : 1;
}

// All the checks on a machine, or those with a text in their line. The first one that fails, with what it says
static std::string firstThatFails(CpuCluster& cluster, const std::string& only = "") {
    static const std::vector<Check<OnCpu>> checks = ListOfChecks<OnCpu>().checks;
    OnCpu place(cluster);
    for (const Check<OnCpu>& check : checks) {
        if (check.what.find(only) == std::string::npos) continue;
        const Result result = check.run(place);
        if (result.state != Result::OK) return check.what + ": " + result.text;
    }
    return "";
}

static void testChecks() {
    const std::string unfenced = "without fence.proxy.async";
    const std::vector<Check<OnCpu>> checks = ListOfChecks<OnCpu>().checks;
    for (const bool late : { false, true }) {
        std::string text, rules;
        for (const Check<OnCpu>& check : checks) {
            const bool wrongOrder = check.what.find(unfenced) != std::string::npos;
            CpuCluster cluster;
            cluster.late = late;
            OnCpu place(cluster);
            const Result result = check.run(place);
            if (result.state != Result::OK) text += "\n     " + check.what + ": " + result.text;
            for (const std::string& rule : cluster.broken) (wrongOrder ? rules : text) += "\n     " + check.what + ": broken rule: " + rule;
        }
        const std::string machine = std::string("a right machine, ") + (late ? "late" : "early");
        report("CPU: all the checks on " + machine, text.empty(), text);
        report("CPU: the checks without fence.proxy.async on " + machine + " break a rule", !rules.empty());
    }
    // A wait or a fence that is left out: a rule must find it, whatever the values are
    const auto withoutFunction = [](const std::string& what, const std::string& only, const std::string& rule, const LeftOut x) {
        CpuCluster cluster;
        cluster.late = true;
        cluster.leftOut = x;
        firstThatFails(cluster, only);
        std::string text;
        bool found = false;
        for (const std::string& broken : cluster.broken) {
            found = found || broken.find(rule) != std::string::npos;
            text += (text.empty() ? "" : "; ") + broken;
        }
        report("CPU: the code without " + what, found, "(" + (text.empty() ? "no broken rule" : text) + ")");
    };
    withoutFunction("wgmma.fence", "D = A B (D is NaN", "without fence", LeftOut::FENCE);
    withoutFunction("fence.proxy.async", "D = A B (D is NaN", "fenceProxies", LeftOut::FENCE_PROXIES);
    withoutFunction("the wait for the copies", "D = A B (D is NaN", "waitCopies", LeftOut::WAIT_COPIES);
    withoutFunction("wgmma.wait_group", "D = A B (D is NaN", "before its products are complete", LeftOut::WAIT);
    withoutFunction("the barrier", "D = A B (D is NaN", "barrier", LeftOut::BARRIER);
    withoutFunction("the wait for a load", "a tile load, swizzle of 128", "before the end of its", LeftOut::WAIT_PHASE);
    withoutFunction("the count of the last warp", "the last warp loads", "still reads", LeftOut::IS_LAST);
    withoutFunction("the arrivals at the sender", "clusters of 2: one load for both", "does not end", LeftOut::ARRIVE);
    withoutFunction("the barrier of the cluster", "clusters of 2: a load from", "barrier of the cluster", LeftOut::CLUSTER_BARRIER);
    // A machine with one thing that is not as the PTX ISA says, the check that must be the first one to fail, and a part of
    // what it must say
    const auto wrongMachine = [](const std::string& what, const std::string& only, const std::string& expected, const std::string& says,
                                 const auto& change) {
        CpuCluster cluster;
        cluster.late = true;
        change(cluster);
        const std::string text = firstThatFails(cluster, only);
        report("CPU: a machine with " + what, text.find(expected) == 0 && text.find(says) != std::string::npos,
               "(" + (text.empty() ? "no check fails" : text) + ")");
    };
    const auto deviation = [&](const std::string& what, const std::string& only, const std::string& expected, const std::string& says, const Deviation x) {
        wrongMachine(what, only, expected, says, [x](CpuCluster& cluster) { cluster.deviation = x; });
    };
    deviation("other rows in the registers of D", "", "which thread has which element of D, bf16", "r and r + 2 are exchanged", Deviation::D_ROWS);
    deviation("other rows in the registers of A", "", "which thread has which element of A, bf16", "rows of", Deviation::A_ROWS);
    deviation("products that never add", "", "D = A B (D is NaN", "only the last product, without the sum", Deviation::NEVER_ACCUMULATES);
    deviation("products that never add to O", "O = O + P V", "O = O + P V", "only the last product, without the sum", Deviation::NEVER_ACCUMULATES);
    deviation("products that always add", "", "which thread has which element of D, bf16", "values NaN", Deviation::ALWAYS_ACCUMULATES);
    deviation("products that read an old tile", "16 phases", "16 phases, a new B by stores", "an earlier phase", Deviation::OLD_TILES);
    deviation("a wait_group 1 that does not wait", "in flight", "S and O in flight", "S: ", Deviation::WAIT_ONE_IS_EARLY);
    deviation("loads that write no zeros", "", "rows past the end of the tensor", "(ffffffff", Deviation::NO_ZEROS);
    deviation("loads without the swizzle", "", "a tile load, swizzle of 128", "a load without the swizzle", Deviation::LOAD_WITHOUT_SWIZZLE);
    deviation("a multicast to one block", "clusters", "clusters of 2: one tile load for all", "rank 0: 0; rank 1: ", Deviation::MULTICAST_TO_ONE);
    deviation("loads that ignore the block", "clusters", "clusters of 2: a load from", "read what the block 0", Deviation::NEIGHBOUR_IS_SELF);
    deviation("clusters of one block", "one tile load", "clusters of 2: one tile load", "in a cluster of 1", Deviation::CLUSTER_OF_ONE);
    wrongMachine("11 bits of D", "the bits of a sum", "the bits of a sum, bf16", "D keeps 11 bits", [](CpuCluster& cluster) { cluster.sumBits = 11; });
    // Products that read one of their matrices in another way: the check must also say how
    const auto wrongReading = [&](const std::string& what, const Reading reading, Reading CpuCluster::* const ofMatrix) {
        wrongMachine("a product that reads " + what + nameOf(reading), "where a product reads", "where a product reads " + what + ",",
                     "a matrix that is read" + nameOf(reading).substr(1), [&](CpuCluster& cluster) { cluster.*ofMatrix = reading; });
    };
    for (const Reading reading : { Reading{ false, true, true }, Reading{ true, false, true }, Reading{ true, true, false } }) {
        wrongReading("A", reading, &CpuCluster::readingA);
        wrongReading("B", reading, &CpuCluster::readingB);
        wrongReading("a transposed B", reading, &CpuCluster::readingOfMnMajorB);
    }
}

int launch() {
    const char* const text = std::getenv("FKL_WGMMA_ONLY");
    const char* const cpu = std::getenv("FKL_WGMMA_CPU");
    const std::string only = text ? text : "";
    // This process does not start CUDA before its children: a child without a GPU ends with an error of the first check
    void* const shared = mmap(nullptr, sizeof(Counts), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) throw std::runtime_error("mmap failed");
    Counts& counts = *static_cast<Counts*>(shared);
    const int gpu = gpuOfThisBuild();
    if (gpu == NO_GPU) {
        std::cout << "WGMMA instructions: the GPU part is LEFT OUT, there is no GPU" << std::endl;
    } else {
        runOnGpu(false, only, counts);
        if (gpu != WGMMA) runOnGpu(true, only, counts);
    }
    failures = counts.failed;
    if (gpu == WRONG_BUILD) {
        report("the build", false, "this GPU has wgmma.mma_async, but the program was not compiled for it: it needs -gencode arch=compute_90a,code=sm_90a");
    }
    if (gpu != NO_GPU && counts.passed + counts.failed + counts.leftOut == 0) report("FKL_WGMMA_ONLY", false, "no check has this text: " + only);
    if (gpu != NO_GPU) {
        std::cout << "WGMMA instructions on the GPU" << (gpu != WGMMA ? " (mma.sync instead of wgmma, twice)" : "") << ": " << counts.passed << " ok, "
                  << counts.failed << " failed, " << counts.leftOut << " left out" << std::endl;
    }
    munmap(shared, sizeof(Counts));
    if (!cpu || std::string(cpu) != "0") testChecks();
    std::cout << "WGMMA instructions: " << (failures == 0 ? "all passed" : std::to_string(failures) + " FAILED") << std::endl;
    return failures == 0 ? 0 : -1;
}
