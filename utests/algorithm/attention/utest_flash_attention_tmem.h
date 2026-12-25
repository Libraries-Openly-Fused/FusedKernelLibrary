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

#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_tmem.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using namespace fk;

/* The kernel of FlashAttentionTmemDPP needs a GPU with tensor memory (sm_100a, sm_103a, ...). This test needs no GPU: it
 * runs FlashAttentionTmemDPP::exec, the code of the kernel, on the CPU, one block after the other, with 128 std::threads.
 *
 * The products are emulated. CpuProduct takes the operands of MmaTmem and finds the elements of its matrices as the PTX ISA
 * defines them, with its own decoder of the descriptors. Its machine, CpuMachine, does the asynchronous work either at once
 * or only when a thread waits for it, and it checks the rules of the memories (CpuBlock::wrong): a wait, a fence or a
 * barrier that the DPP leaves out is found also when the output is right by chance.
 *
 * What is checked:
 *   1. The output against plainAttention, a loop over the rows with the same IOps. It does the same operations on the same
 *      values in the same order, so the difference is 0, or a few last bits: a key too many, or the maximum of another tile,
 *      is found.
 *   2. The output against an oracle in double precision, with the bounds of the tests of FlashAttentionMmaDPP.
 *   3. The rules of the memories.
 *   4. The number of products: a causal call must not execute the tiles above the diagonal, and that can not be seen in the
 *      output.
 *   5. The bits of the descriptors and of the instruction words of the real products.
 *   6. The rules themselves: a machine that leaves one of its functions out must be found. */

constexpr float LOG2E = 1.4426950408889634f;
constexpr int THREADS = 128, WARP = 32, LANES = 128, TENSOR_COLUMNS = 512;
constexpr uint32_t SHARED_BASE = 3072;   // not 0: an offset that is used as an address is found
constexpr int ISSUER = 5;                // the elected thread, not 0: the DPP must not count on which one it is

static int failures = 0;
static void report(const std::string& name, const bool ok, const std::string& what) {
    std::cout << (ok ? "Running test " : "FAIL ") << name << (ok ? ": Success!! " : ": ") << what << std::endl;
    failures += ok ? 0 : 1;
}

// ---- The emulated block ----------------------------------------------------------------------------------------------

/* The address of an element of a matrix in shared memory, from the descriptor of the matrix (PTX ISA, "Shared memory
 * descriptor" and "Major-ness supported by Strides"): the element k of the row i, or, if the matrix is transposed, the
 * element i of the row k. The stride is the distance of 8 rows, and the leading stride the one of two parts of a row, a line
 * (64 or 128 bytes) each. The swizzle exchanges the 16-byte pieces of a line. */
static __host__ __device__ uint32_t elementAddress(const uint64_t descriptor, const bool transposed, const int i,
                                                   const int k, const int bytes) {
    const uint32_t start = static_cast<uint32_t>(descriptor & 0x7fff) << 4;
    const uint32_t leading = static_cast<uint32_t>((descriptor >> 16) & 0x7fff) << 4;
    const uint32_t stride = static_cast<uint32_t>((descriptor >> 32) & 0x3fff) << 4;
    const uint32_t line = (descriptor >> 61) == 2 ? 128 : 64;
    const uint32_t row = static_cast<uint32_t>(transposed ? k : i);
    const uint32_t byte = static_cast<uint32_t>((transposed ? i : k) * bytes);
    const uint32_t address = start + row / 8 * stride + row % 8 * line + byte / line * leading + byte % line;
    return address ^ (((address >> 7) & (line / 16 - 1)) << 4);
}

static float asFloat(const uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}
static uint32_t asBits(const float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    return bits;
}
static float valueOf(const __nv_fp8_e4m3 x) { return static_cast<float>(x); }
static float valueOf(const __nv_bfloat16 x) { return __bfloat162float(x); }

// A function of the machine that does nothing, to see that the rules find it
enum class LeftOut {
    NOTHING, WAIT_COPIES, FENCE_PROXIES, WAIT_PRODUCTS, WAIT_LOADS, WAIT_STORES, FENCE_BEFORE_BARRIER, FENCE_AFTER_BARRIER,
    RELEASE
};

// Threads that wait for each other: the barrier of the block and the vote of a warp
class Meeting {
    std::mutex mutex;
    std::condition_variable changed;
    int arrived = 0, meetings = 0;
    bool any = false, result = false;
public:
    bool meet(const int threads, const bool x = false) {
        std::unique_lock<std::mutex> lock(mutex);
        any = any || x;
        if (++arrived == threads) {
            arrived = 0;
            result = any;
            any = false;
            ++meetings;
            changed.notify_all();
            return result;
        }
        const int mine = meetings;
        changed.wait(lock, [&] { return meetings != mine; });
        return result;
    }
};

static thread_local int cpuThread = 0;
static std::atomic<bool> timedOut{ false };   // a wait that never ends was found: the next ones end soon

/* The memories of a block, its tensor cores, and what is known about their asynchronous work. A thread that uses it holds
 * the mutex. The commits are numbered from 0: the work of commit c is complete for a thread that has waited for more than c
 * commits. */
struct CpuBlock {
    enum class State { EMPTY, COPYING, COPIED, FENCED, READY, RESERVED };
    struct Piece {             // 16 bytes of shared memory
        State state = State::EMPTY;
        int reader = -1;       // the commit of the last product that reads them
    };

    bool late = false;         // the asynchronous work is done when a thread waits for it, not at once
    LeftOut leftOut = LeftOut::NOTHING;
    int sumBits = 24;          // the bits that the tensor cores keep of D
    std::set<std::string> broken;
    long products = 0;

    int x = 0, y = 0, gridX = 1;
    std::array<std::pair<const char*, const char*>, 3> operands{};   // the plane of the block in Q, K and V, first and end
    std::mutex mutex;
    std::condition_variable committed;
    Meeting all, warps[THREADS / WARP];
    std::vector<char> shared;
    std::vector<Piece> pieces;
    std::vector<uint32_t> tensor;
    std::array<int, TENSOR_COLUMNS> user{};     // the commit of the last product that uses a column
    int firstColumn = 0, columns = 0, allocations = 0, releases = 0;
    uint32_t counter = 0;                       // the address of the counter of the commits
    int commits = 0, complete = 0;
    std::array<int, THREADS> waited{};          // the commits that each thread has waited for
    std::deque<std::function<void()>> work;     // the products that are not executed yet; an empty function is a commit
    bool moved = false, movedUnfenced = false;  // there are loads or stores before the last barrier
    std::array<bool, THREADS> fencedAfter{};    // the threads with a fenceAfterBarrier after it

    void start(const int blockX, const int blockY, const int blocksX, const int sharedBytes) {
        x = blockX;
        y = blockY;
        gridX = blocksX;
        shared.assign(sharedBytes, static_cast<char>(0xff));
        pieces.assign((sharedBytes + 15) / 16, Piece{});
        tensor.assign(LANES * TENSOR_COLUMNS, 0xffffffffu);   // NaN
        user.fill(-1);
        firstColumn = columns = allocations = releases = 0;
        counter = 0;
        commits = complete = 0;
        waited.fill(0);
        work.clear();
        moved = movedUnfenced = false;
        fencedAfter.fill(false);
    }
    void end() {
        if (allocations != WARP || releases != WARP) wrong("the 32 threads of one warp allocate and release the tensor memory");
        if (!work.empty()) wrong("the end of the block before its products are complete");
    }
    void wrong(const char* rule) { broken.insert(rule); }

    bool isOperand(const void* from) const {
        const char* const first = static_cast<const char*>(from);
        return std::any_of(operands.begin(), operands.end(), [&](const auto& plane) {
            return first >= plane.first && first + 16 <= plane.second;
        });
    }
    // For the products and the release: the loads and stores of all the threads come before them
    void needsFences() {
        if (movedUnfenced) wrong("products or release after loads or stores without fenceBeforeBarrier");
        if (moved && !fencedAfter[cpuThread]) wrong("products or release after loads or stores without fenceAfterBarrier");
    }

    Piece* pieceAt(const uint32_t address) {
        const bool inside = address >= SHARED_BASE && address + 16 <= SHARED_BASE + shared.size();
        if (!inside) wrong("an address outside the shared memory of the block");
        return inside ? &pieces[(address - SHARED_BASE) / 16] : nullptr;
    }
    // bytes of shared memory that are not for copies: the counter and the address of the tensor memory
    bool reserve(const uint32_t address, const uint32_t bytes) {
        Piece* piece = pieceAt(address / 16 * 16);
        const bool free = piece && address % bytes == 0 && (piece->state == State::EMPTY || piece->state == State::RESERVED);
        if (free) piece->state = State::RESERVED; else wrong("the counter or the address of the tensor memory over a tile");
        return free;
    }
    bool ownsColumns(const uint32_t address, const int count) {
        const int column = static_cast<int>(address & 0xffff);
        const bool own = allocations == WARP && releases == 0 && column >= firstColumn &&
                         column + count <= firstColumn + columns;
        if (!own) wrong("columns that the block has not allocated, or has released");
        return own;
    }

    template <typename T>
    T element(const uint64_t descriptor, const bool transposed, const int i, const int k) const {
        T value;
        std::memcpy(&value, &shared[elementAddress(descriptor, transposed, i, k, sizeof(T)) - SHARED_BASE], sizeof(T));
        return value;
    }
    // One of the products added to D = sum. Tensor cores that keep fewer bits than fp32 lose the bits of the product that
    // are below the last one of the sum
    float added(const float sum, const float product) const {
        if (sumBits >= 24 || sum == 0.f) return sum + product;
        const float last = std::ldexp(1.f, std::ilogb(sum) - sumBits + 1);
        return sum + std::trunc(product / last) * last;
    }
    template <typename T>
    void multiply(const TmemOperands& o) {
        constexpr int K = 32 / sizeof(T), PACKED = 4 / sizeof(T);
        std::vector<float> a(K), b(static_cast<size_t>(o.n) * K);
        for (int j = 0; j < o.n; ++j) {
            for (int k = 0; k < K; ++k) b[static_cast<size_t>(j) * K + k] = valueOf(element<T>(o.b, o.transposeB, j, k));
        }
        for (int i = 0; i < o.m; ++i) {
            uint32_t* const row = &tensor[static_cast<size_t>(i) * TENSOR_COLUMNS];
            for (int k = 0; k < K; ++k) {
                T value;
                if (o.aInTensorMemory) {
                    std::memcpy(&value, reinterpret_cast<const char*>(row + (o.a & 0xffff) + k / PACKED) +
                                            k % PACKED * sizeof(T), sizeof(T));
                } else {
                    value = element<T>(o.a, false, i, k);
                }
                a[k] = valueOf(value);
            }
            for (int j = 0; j < o.n; ++j) {
                uint32_t& d = row[(o.d & 0xffff) + j];
                float sum = o.accumulate ? asFloat(d) : 0.f;
                for (int k = 0; k < K; ++k) sum = added(sum, a[k] * b[static_cast<size_t>(j) * K + k]);
                d = asBits(sum);
            }
        }
    }

    // A matrix that a product reads from shared memory: its copies have to be complete, with a proxy fence and a barrier
    template <typename T>
    bool reads(const uint64_t descriptor, const bool transposed, const int count) {
        const uint64_t swizzle = descriptor >> 61;
        if ((swizzle != 2 && swizzle != 4) || ((descriptor >> 46) & 0x7fff) != 1 || (descriptor & 0x80008000u) != 0) {
            wrong("a descriptor with wrong constant bits");
            return false;
        }
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < static_cast<int>(32 / sizeof(T)); ++k) {
                Piece* piece = pieceAt(elementAddress(descriptor, transposed, i, k, sizeof(T)) / 16 * 16);
                if (!piece) return false;
                if (piece->state != State::READY) {
                    wrong("a product that reads a tile before waitCopies, fenceProxies and a barrier");
                }
                piece->reader = commits;
            }
        }
        return true;
    }
    template <typename T>
    void startProduct(const TmemOperands& o) {
        const std::lock_guard<std::mutex> lock(mutex);
        ++products;
        if (cpuThread != ISSUER) wrong("only the elected thread starts products");
        needsFences();
        if (o.m != LANES || (o.d >> 16) != 0 || (o.aInTensorMemory && (o.a >> 16) != 0)) {
            wrong("a product of 128 rows starts at lane 0");
            return;
        }
        if (!ownsColumns(o.d, o.n) || !reads<T>(o.b, o.transposeB, o.n)) return;
        if (o.aInTensorMemory) {
            if (!ownsColumns(static_cast<uint32_t>(o.a), 8)) return;
            for (int c = 0; c < 8; ++c) user[(o.a & 0xffff) + c] = commits;
        } else if (!reads<T>(o.a, false, o.m)) {
            return;
        }
        for (int c = 0; c < o.n; ++c) user[(o.d & 0xffff) + c] = commits;
        work.push_back([this, o] { multiply<T>(o); });
        if (!late) executeUntilCommit();
    }
    void executeUntilCommit() {
        while (!work.empty()) {
            const std::function<void()> next = std::move(work.front());
            work.pop_front();
            if (!next) {
                ++complete;
                return;
            }
            next();
        }
    }
};

// One thread of the block: the functions that attention_tmem_detail::MachineCheck looks for
class CpuMachine {
    struct Copy {
        uint32_t to;
        const void* from;
        bool inside;
    };
    struct Move {   // a load (to registers), or a store of values
        float* registers;
        uint32_t* cells;
        std::vector<uint32_t> values;
    };
    CpuBlock& block;
    const int id;
    std::vector<Copy> copies;
    std::vector<CpuBlock::Piece*> copied, fenced;
    std::vector<Move> moves;
    int fencedCommits = 0;     // the commits this thread had waited for at its last proxy fence
    bool loading = false, storing = false, moved = false, unfenced = false;

    using Lock = std::lock_guard<std::mutex>;
    bool leftOut(const LeftOut function) const { return block.leftOut == function; }
    void execute(const Copy& copy) {
        char* const to = &block.shared[copy.to - SHARED_BASE];
        if (copy.inside) std::memcpy(to, copy.from, 16); else std::memset(to, 0, 16);
    }
    void execute(const Move& move) {
        if (move.registers) std::memcpy(move.registers, move.cells, move.values.size() * 4);
        else std::memcpy(move.cells, move.values.data(), move.values.size() * 4);
    }
    // The loads and stores of a warp are executed in their order
    void startMove(float* registers, const uint32_t address, std::vector<uint32_t> values) {
        const Lock lock(block.mutex);
        const int count = static_cast<int>(values.size());
        if (!block.ownsColumns(address, count)) return;
        if (static_cast<int>(address >> 16) != id / WARP * WARP) {
            block.wrong("a warp moves the 32 lanes that it can reach");
            return;
        }
        const size_t column = address & 0xffff;
        for (int c = 0; c < count; ++c) {
            if (block.user[column + c] >= block.waited[id]) block.wrong("a load or a store before waitProducts");
        }
        (registers ? loading : storing) = moved = unfenced = true;
        moves.push_back({ registers, &block.tensor[id * TENSOR_COLUMNS + column], std::move(values) });
        if (!block.late) execute(moves.back());
        else if (registers) std::fill(registers, registers + count, NAN);
    }
    void finishMoves() {
        if (block.late) for (const Move& move : moves) execute(move);
        moves.clear();
    }

public:
    CpuMachine(CpuBlock& cpuBlock, const int thread) : block(cpuBlock), id(thread) {}
    CpuMachine(const CpuMachine&) = delete;
    CpuMachine& operator=(const CpuMachine&) = delete;
    ~CpuMachine() {
        const Lock lock(block.mutex);
        if (!copies.empty() || loading || storing) block.wrong("the end of the block before its loads, stores or copies are complete");
    }

    int thread() const { return id; }
    int blockX() const { return block.x; }
    int blockY() const { return block.y; }
    int gridX() const { return block.gridX; }
    bool issues() const { return id == ISSUER; }
    uint32_t sharedMemory() const { return SHARED_BASE; }
    bool anyOfWarp(const bool x) { return block.warps[id / WARP].meet(WARP, x); }
    void barrier() {
        {
            const Lock lock(block.mutex);
            if (loading) block.wrong("a barrier before waitLoads");
            if (storing) block.wrong("a barrier before waitStores");
            block.moved = block.moved || moved;
            block.movedUnfenced = block.movedUnfenced || unfenced;
            moved = false;
            for (CpuBlock::Piece* piece : fenced) {
                if (piece->state == CpuBlock::State::FENCED) piece->state = CpuBlock::State::READY;
            }
            fenced.clear();
            block.fencedAfter[id] = false;
        }
        block.all.meet(THREADS);
    }

    void copy(const uint32_t to, const void* from, const bool inside) {
        const Lock lock(block.mutex);
        CpuBlock::Piece* piece = block.pieceAt(to);
        if (!piece) return;
        if (inside && !block.isOperand(from)) return block.wrong("a copy from outside the rows of its plane");
        if (piece->state == CpuBlock::State::RESERVED) block.wrong("the counter or the address of the tensor memory over a tile");
        if (piece->reader >= fencedCommits) {
            block.wrong("a copy over a tile that a product reads before waitProducts and fenceProxies");
        }
        piece->state = CpuBlock::State::COPYING;
        copies.push_back({ to, from, inside });
        if (!block.late) execute(copies.back());
    }
    void waitCopies() {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::WAIT_COPIES)) return copies.clear();
        for (const Copy& copy : copies) {
            if (block.late) execute(copy);
            copied.push_back(block.pieceAt(copy.to));
            copied.back()->state = CpuBlock::State::COPIED;
        }
        copies.clear();
    }
    void fenceProxies() {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::FENCE_PROXIES)) return;
        fencedCommits = block.waited[id];
        for (CpuBlock::Piece* piece : copied) piece->state = CpuBlock::State::FENCED;
        fenced.insert(fenced.end(), copied.begin(), copied.end());
        copied.clear();
    }

    void allocate(const uint32_t at, const int columns) {
        const Lock lock(block.mutex);
        if (columns < 32 || columns > TENSOR_COLUMNS || (columns & (columns - 1)) != 0) {
            block.wrong("the number of columns is a power of 2 from 32 to 512");
        }
        if (id >= WARP || !block.reserve(at, 4)) return;
        ++block.allocations;
        block.columns = columns;
        block.firstColumn = TENSOR_COLUMNS - columns;   // not 0, if there is more than the block needs
        std::memcpy(&block.shared[at - SHARED_BASE], &block.firstColumn, 4);
    }
    uint32_t tensorMemory(const uint32_t at) {
        const Lock lock(block.mutex);
        uint32_t address = 0;
        if (block.allocations != WARP) block.wrong("tensorMemory before the allocation");
        else if (block.pieceAt(at / 16 * 16)) std::memcpy(&address, &block.shared[at - SHARED_BASE], 4);
        return address;
    }
    void release(const uint32_t address, const int columns) {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::RELEASE)) return;
        if (id >= WARP || static_cast<int>(address) != block.firstColumn || columns != block.columns) {
            block.wrong("the warp that allocated releases what it allocated");
        }
        block.needsFences();
        ++block.releases;
    }

    template <int N>
    void load(float (&r)[N], const uint32_t from) { startMove(r, from, std::vector<uint32_t>(N)); }
    void waitLoads() {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::WAIT_LOADS)) {
            moves.erase(std::remove_if(moves.begin(), moves.end(), [](const Move& move) { return move.registers; }), moves.end());
            return;
        }
        finishMoves();
        loading = false;
    }
    template <int N>
    void store(const uint32_t to, const uint32_t (&r)[N]) { startMove(nullptr, to, std::vector<uint32_t>(r, r + N)); }
    template <int N>
    void store(const uint32_t to, const float (&r)[N]) {
        std::vector<uint32_t> bits(N);
        std::transform(r, r + N, bits.begin(), asBits);
        startMove(nullptr, to, std::move(bits));
    }
    void waitStores() {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::WAIT_STORES)) return;
        finishMoves();
        storing = false;
    }

    void startPhases(const uint32_t at) {
        const Lock lock(block.mutex);
        if (block.counter != 0) block.wrong("one thread starts the counter");
        if (block.reserve(at, 8)) block.counter = at;
    }
    void commit(const uint32_t at) {
        const Lock lock(block.mutex);
        if (at != block.counter) block.wrong("a commit without startPhases");
        if (id != ISSUER) block.wrong("the thread that starts the products commits them");
        for (const int commitsOfThread : block.waited) {
            if (commitsOfThread < block.commits) block.wrong("a commit before all the threads have waited for the one before it");
        }
        ++block.commits;
        block.work.push_back({});
        if (!block.late) block.executeUntilCommit();
        block.moved = block.movedUnfenced = false;
        block.committed.notify_all();
    }
    // As an mbarrier: a thread can only see the parity of the number of complete commits
    void waitProducts(const uint32_t at, const int phase) {
        std::unique_lock<std::mutex> lock(block.mutex);
        if (leftOut(LeftOut::WAIT_PRODUCTS)) return;
        if (at != block.counter) block.wrong("waitProducts without startPhases");
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(timedOut ? 5 : 20000);
        while (((block.complete ^ phase) & 1) == 0) {
            if (!block.work.empty()) {
                block.executeUntilCommit();
            } else if (block.committed.wait_until(lock, limit) == std::cv_status::timeout) {
                block.wrong("waitProducts of a phase without commit");
                timedOut = true;
                break;
            }
        }
        block.waited[id] = block.complete;
    }
    void fenceBeforeBarrier() {
        const Lock lock(block.mutex);
        if (leftOut(LeftOut::FENCE_BEFORE_BARRIER)) return;
        if (loading || storing) block.wrong("fenceBeforeBarrier before waitLoads or waitStores");
        unfenced = false;
    }
    void fenceAfterBarrier() {
        const Lock lock(block.mutex);
        if (!leftOut(LeftOut::FENCE_AFTER_BARRIER)) block.fencedAfter[id] = true;
    }
};

// The emulated MmaTmem<T>. Its parameter is the block
template <typename T>
struct CpuProduct {
private:
    using SelfType = CpuProduct<T>;
public:
    FK_STATIC_STRUCT(CpuProduct, SelfType)
    static constexpr int DEPTH = 32 / static_cast<int>(sizeof(T));
    using Parent = BinaryOperation<TmemOperands, CpuBlock*, uint32_t, CpuProduct<T>>;
    DECLARE_BINARY_PARENT
    static CpuMachine machine(const InstantiableType& iop) { return CpuMachine(*iop.params, cpuThread); }
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& block) {
#if !defined(__CUDA_ARCH__)
        block->template startProduct<T>(input);
#endif
        return input.d;
    }
};

// ---- The two references ----------------------------------------------------------------------------------------------

// Random values, or given ones, in bf16 or in e4m3 with one scale (the largest |x| becomes 448, or largestFp8): the
// elements for the DPP, and their exact values for the oracle
template <typename T>
struct Operand {
    std::vector<T> bits;
    std::vector<double> exact;
    float scale = 1.f;
    explicit Operand(const std::vector<float>& x, const float largestFp8 = 448.f) : bits(x.size()), exact(x.size()) {
        if constexpr (sizeof(T) == 1) {
            float largest = 0.f;
            for (const float e : x) largest = std::max(largest, std::abs(e));
            scale = largest / largestFp8;
        }
        for (size_t i = 0; i < x.size(); ++i) {
            if constexpr (sizeof(T) == 1) bits[i].__x = __nv_cvt_float_to_fp8(x[i] / scale, __NV_SATFINITE, __NV_E4M3);
            else bits[i] = __float2bfloat16(x[i]);
            exact[i] = static_cast<double>(valueOf(bits[i])) * scale;
        }
    }
};
static std::vector<float> randomValues(const int bh, const int seq, const int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> values(-1.f, 1.f);
    std::vector<float> x(static_cast<size_t>(bh) * seq * d);
    for (float& e : x) e = values(rng);
    return x;
}

// The attention of every row as plain loops, with the IOps of the DPP: the same tiles of 128 keys, the same maximum for the
// probabilities of a tile, the same order of the sums. The score of a key outside the shape is the one of zeros
template <int D, typename T, typename Softmax>
static std::vector<float> plainAttention(const FlashAttentionMmaDetails& details, const std::vector<T>& q,
                                         const std::vector<T>& k, const std::vector<T>& v, const Softmax& softmax) {
    using SM = FlashAttentionMmaSoftmax;
    constexpr int PACKED = 4 / sizeof(T);
    const auto start = NullType{} | get<SM::INIT>(softmax);
    std::vector<float> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D);
    for (int h = 0; h < details.batchHeads; ++h) {
        const T* const kh = k.data() + static_cast<size_t>(h) * details.seqK * D;
        const T* const vh = v.data() + static_cast<size_t>(h) * details.seqK * D;
        for (int row = 0; row < details.seqQ; ++row) {
            const size_t firstOfRow = (static_cast<size_t>(h) * details.seqQ + row) * D;
            const int end = details.causal ? std::min(details.seqK, row + 1) : details.seqK;
            float rowSum = get<2>(start), rowMax = get<3>(start), o[D] = {};
            for (int first = 0; first < end; first += 128) {
                float s[128], tileMax = get<3>(start), tileSum = get<2>(start);
                for (int j = 0; j < 128; ++j) {
                    float sum = 0.f;
                    for (int e = 0; e < D && first + j < details.seqK; ++e) {
                        sum += valueOf(q[firstOfRow + e]) * valueOf(kh[static_cast<size_t>(first + j) * D + e]);
                    }
                    s[j] = make_tuple(sum, row, first + j, first + j >= end) | get<SM::SCORE_EDGE>(softmax);
                    tileMax = make_tuple(tileMax, s[j]) | get<SM::MAX>(softmax);
                }
                const float newMax = make_tuple(tileMax, rowMax) | get<SM::ROW_MAX>(softmax);
                const float correction = make_tuple(rowMax, newMax) | get<SM::CORRECTION>(softmax);
                for (int e = 0; e < D && first > 0; ++e) o[e] = make_tuple(o[e], correction) | get<SM::RESCALE>(softmax);
                for (int j = 0; j < 128; j += PACKED) {
                    float p[PACKED];
                    for (int n = 0; n < PACKED; ++n) {
                        p[n] = make_tuple(s[j + n], newMax) | get<SM::PROBABILITY_EDGE>(softmax);
                        tileSum = make_tuple(tileSum, p[n]) | get<SM::SUM>(softmax);
                    }
                    uint32_t word;
                    if constexpr (PACKED == 4) word = make_tuple(p[0], p[1], p[2], p[3]) | get<SM::PACK>(softmax);
                    else word = make_tuple(p[0], p[1]) | get<SM::PACK>(softmax);
                    T packed[PACKED];
                    std::memcpy(static_cast<void*>(packed), &word, sizeof(word));
                    for (int n = 0; n < PACKED && first + j + n < details.seqK; ++n) {
                        const T* const value = vh + static_cast<size_t>(first + j + n) * D;
                        for (int e = 0; e < D; ++e) o[e] += valueOf(packed[n]) * valueOf(value[e]);
                    }
                }
                rowSum = make_tuple(make_tuple(rowSum, correction) | get<SM::RESCALE>(softmax), tileSum) | get<SM::SUM>(softmax);
                rowMax = newMax;
            }
            const float factor = rowSum | get<SM::NORMALIZER>(softmax);
            for (int e = 0; e < D; ++e) out[firstOfRow + e] = make_tuple(o[e], factor) | get<SM::FINAL>(softmax);
        }
    }
    return out;
}

// The change of a score of the oracle, with the row and the key
using ScoreChange = std::function<double(double, int, int)>;

// softmax(Q K^T / sqrt(D)) V in double precision
template <int D>
static std::vector<double> oracle(const FlashAttentionMmaDetails& details, const std::vector<double>& q,
                                  const std::vector<double>& k, const std::vector<double>& v, const ScoreChange& change) {
    std::vector<double> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D, 0.0);
    std::vector<double> s(details.seqK);
    for (int h = 0; h < details.batchHeads; ++h) {
        const double* const kh = k.data() + static_cast<size_t>(h) * details.seqK * D;
        const double* const vh = v.data() + static_cast<size_t>(h) * details.seqK * D;
        for (int row = 0; row < details.seqQ; ++row) {
            const size_t firstOfRow = (static_cast<size_t>(h) * details.seqQ + row) * D;
            const int end = details.causal ? std::min(details.seqK, row + 1) : details.seqK;
            double largest = -INFINITY, sum = 0.0;
            for (int key = 0; key < end; ++key) {
                double dot = 0.0;
                for (int e = 0; e < D; ++e) dot += q[firstOfRow + e] * kh[static_cast<size_t>(key) * D + e];
                s[key] = change ? change(dot / std::sqrt(static_cast<double>(D)), row, key) : dot / std::sqrt(static_cast<double>(D));
                largest = std::max(largest, s[key]);
            }
            for (int key = 0; key < end; ++key) {
                const double p = std::exp(s[key] - largest);
                sum += p;
                for (int e = 0; e < D; ++e) out[firstOfRow + e] += p * vh[static_cast<size_t>(key) * D + e];
            }
            for (int e = 0; e < D; ++e) out[firstOfRow + e] /= sum;
        }
    }
    return out;
}

// ---- The call ----------------------------------------------------------------------------------------------------------

// Scores that depend on their position, to check the row and the key that the DPP gives to the score IOps: bias times the
// distance from the diagonal is added to them, and the keys at a distance of window or more are masked
struct BandParams {
    float bias;
    int window;
};
struct BandScore {
private:
    using SelfType = BandScore;
public:
    FK_STATIC_STRUCT(BandScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int>, BandParams, float, BandScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        const int distance = get<1>(input) > get<2>(input) ? get<1>(input) - get<2>(input) : get<2>(input) - get<1>(input);
        return distance >= params.window ? -FLT_MAX : get<0>(input) + params.bias * static_cast<float>(distance);
    }
};
struct BandEdgeScore {
private:
    using SelfType = BandEdgeScore;
public:
    FK_STATIC_STRUCT(BandEdgeScore, SelfType)
    using Parent = BinaryOperation<Tuple<float, int, int, bool>, BandParams, float, BandEdgeScore>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input, const ParamsType& params) {
        return get<3>(input) ? -FLT_MAX : BandScore::exec(make_tuple(get<0>(input), get<1>(input), get<2>(input)), params);
    }
};

// The softmax of the usual attention for Q, K and V of type T. The FP8 one shifts the maximum by 8 (ScaledShiftedRowMax)
template <typename T, typename Score, typename ScoreEdge, typename Probability>
static auto softmaxOf(const float scale2, const float scaleV, const Score& score, const ScoreEdge& scoreEdge,
                      const Probability& probability) {
    const auto add = Add<float, float, float, UnaryType>::build();
    const auto mul = Mul<float, float, float, UnaryType>::build();
    const auto edgeProbability = Exp2ScaledEdgeProbability::build(scale2);
    if constexpr (sizeof(T) == 1) {
        return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), ScaledShiftedRowMax::build({ scale2, 8.f }),
                          Exp2Difference::build(), MaxChanged::build(), probability, edgeProbability, add, mul,
                          PackE4m3x4::build(), InvSum::build().then(Mul<float>::build(scaleV)), mul);
    } else {
        return make_tuple(AttentionInit::build(), score, scoreEdge, FMax::build(), ScaledRowMax::build(scale2),
                          Exp2Difference::build(), MaxChanged::build(), probability, edgeProbability, add, mul,
                          PackBf16x2::build(), InvSum::build(), mul);
    }
}

// The call of the DPP, block after block, on the threads of the CPU. sum: nothing, or the third product
template <int D, int SCORE_COLUMNS, typename T, typename Softmax, typename... Sum>
static std::vector<float> runOnCpu(CpuBlock& block, const FlashAttentionMmaDetails& details, const std::vector<T>& q,
                                   const std::vector<T>& k, const std::vector<T>& v, const Softmax& softmax,
                                   const Sum&... sum) {
    std::vector<float> out(static_cast<size_t>(details.batchHeads) * details.seqQ * D, NAN);
    const auto qRead = makeAttentionRead<T>(q.data(), details.batchHeads, details.seqQ, D);
    const auto kRead = makeAttentionRead<T>(k.data(), details.batchHeads, details.seqK, D);
    const auto vRead = makeAttentionRead<T>(v.data(), details.batchHeads, details.seqK, D);
    const auto stages = make_tuple(NoStage{}, NoStage{}, NoStage{});
    const auto product = CpuProduct<T>::build(&block);
    const auto products = make_tuple(product, product, sum...);
    const auto output = PerThreadWrite<ND::_3D, float2>::build(RawPtr<ND::_3D, float2>{
        reinterpret_cast<float2*>(out.data()),
        PtrDims<ND::_3D>(D / 2, details.seqQ, details.batchHeads, 1, D * sizeof(float)) });
    using DPP = FlashAttentionTmemDPP<ParArch::GPU_NVIDIA, D, std::decay_t<decltype(qRead)>, std::decay_t<decltype(kRead)>,
                                      std::decay_t<decltype(vRead)>, std::decay_t<decltype(stages)>,
                                      std::decay_t<decltype(products)>, Softmax, std::decay_t<decltype(output)>,
                                      SCORE_COLUMNS>;
    static_assert(attention_tmem_detail::iopsAreValid<decltype(qRead), decltype(kRead), decltype(vRead), decltype(stages),
                                                      decltype(products), Softmax, decltype(output)>,
                  "The executor of the DPP takes these IOps");
    const int blocksX = (details.seqQ + DPP::TILE_Q - 1) / DPP::TILE_Q;
    const auto planeOf = [](const std::vector<T>& x, const int seq, const int plane) {
        const T* const first = x.data() + static_cast<size_t>(plane) * seq * D;
        return std::make_pair(reinterpret_cast<const char*>(first), reinterpret_cast<const char*>(first + static_cast<size_t>(seq) * D));
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; ++t) {
        threads.emplace_back([&, t] {
            cpuThread = t;
            for (int y = 0; y < details.batchHeads; ++y) {
                for (int x = 0; x < blocksX; ++x) {
                    if (t == 0) {
                        block.start(x, y, blocksX, DPP::SMEM_BYTES);
                        block.operands = { planeOf(q, details.seqQ, y), planeOf(k, details.seqK, y), planeOf(v, details.seqK, y) };
                    }
                    block.all.meet(THREADS);
                    DPP::exec(details, qRead, kRead, vRead, stages, products, softmax, output);
                    block.all.meet(THREADS);
                    if (t == 0) block.end();
                    block.all.meet(THREADS);
                }
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    return out;
}

// The products of a call: a tile of keys has work for a block if one of the keys counts for one of its queries
template <int D, typename T>
static long productsOfCall(const FlashAttentionMmaDetails& details) {
    constexpr int DEPTH = 32 / sizeof(T);
    long tiles = 0;
    for (int firstRow = 0; firstRow < details.seqQ; firstRow += 128) {
        for (int firstKey = 0; firstKey < details.seqK; firstKey += 128) {
            const int lastRow = std::min(firstRow + 128, details.seqQ) - 1;
            tiles += !details.causal || firstKey <= lastRow ? 1 : 0;
        }
    }
    return tiles * details.batchHeads * (D / DEPTH + 128 / DEPTH);
}

static double largestDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double largest = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double difference = std::abs(static_cast<double>(a[i]) - b[i]);
        largest = std::isnan(difference) ? INFINITY : std::max(largest, difference);
    }
    return largest;
}

struct Bounds {
    double largest, mean;
};
template <typename T>
constexpr Bounds BOUNDS = sizeof(T) == 1 ? Bounds{ 0.0625, 4e-3 } : Bounds{ 3e-3, 3e-3 };

// One call with SCORE_COLUMNS, early and late, and everything that is checked about it. sumBits: the bits that the tensor
// cores keep of D (with fewer than 24 the plain loops, in fp32, are not a reference)
template <int D, int SCORE_COLUMNS, typename T, typename Softmax, typename... Sum>
static void check(const std::string& name, const FlashAttentionMmaDetails& details, const Operand<T>& q, const Operand<T>& k,
                  const Operand<T>& v, const Softmax& softmax, const std::vector<float>& plain, const std::vector<double>& exact,
                  const Bounds bounds, const int sumBits, const Sum&... sum) {
    for (const bool late : { false, true }) {
        CpuBlock block;
        block.late = late;
        block.sumBits = sumBits;
        const std::vector<float> got = runOnCpu<D, SCORE_COLUMNS>(block, details, q.bits, k.bits, v.bits, softmax, sum...);
        const double difference = sumBits < 24 ? 0.0 : largestDifference(got, plain);
        double largest = 0.0, mean = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double error = std::isnan(got[i]) ? INFINITY : std::abs(got[i] - exact[i]);
            largest = std::max(largest, error);
            mean += error / static_cast<double>(got.size());
        }
        const long expected = productsOfCall<D, T>(details);
        std::string what = "largest error " + std::to_string(largest) + ", mean " + std::to_string(mean) + ", difference to " +
                           "the plain loops " + std::to_string(difference * 1e6) + "e-6, " + std::to_string(block.products) + " products";
        if (block.products != expected) what += " instead of " + std::to_string(expected);
        for (const std::string& rule : block.broken) what += "\n     broken rule: " + rule;
        report(name + (SCORE_COLUMNS == 128 ? "" : ", S in parts of " + std::to_string(SCORE_COLUMNS)) + (late ? ", late" : ", early"),
               largest <= bounds.largest && mean <= bounds.mean && difference <= 1e-5 && block.products == expected &&
                   block.broken.empty(), what);
    }
}

// The usual attention on random values: S read once and in parts of 32 columns
template <int D, typename T>
static void testAttention(const std::string& name, const int bh, const int seqQ, const int seqK, const bool causal,
                          const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(bh, seqQ, D, rng)), k(randomValues(bh, seqK, D, rng)), v(randomValues(bh, seqK, D, rng));
    const FlashAttentionMmaDetails details{ bh, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<float> plain = plainAttention<D>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    check<D, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
    check<D, 32>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
}

// Scores that depend on the row and the key, with S in parts of 64 columns
template <int D, typename T>
static void testBand(const std::string& name, const int seqQ, const int seqK, const bool causal, const int window,
                     const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(1, seqQ, D, rng)), k(randomValues(1, seqK, D, rng)), v(randomValues(1, seqK, D, rng));
    const FlashAttentionMmaDetails details{ 1, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const float bias = 0.02f;   // of a score in the natural base, for each key of distance
    const BandParams band{ bias * LOG2E / scale2, window };
    const auto softmax = softmaxOf<T>(scale2, v.scale, BandScore::build(band), BandEdgeScore::build(band),
                                      Exp2ScaledEdgeProbability::build(scale2));
    const std::vector<float> plain = plainAttention<D>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, [&](const double s, const int row, const int key) {
        return std::abs(row - key) >= window ? -INFINITY : s + bias * std::abs(row - key);
    });
    check<D, 64>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24);
}

/* One key whose score is 8 above the ones of all the others, which have the same v = 1: every output is the weight of the
 * others, 0.5787 of 4095. All the products of the sum are equal, 38.5 in e4m3, and the sum needs 19 bits. With tensor cores
 * that keep 14 bits it is wrong; with the third product, which adds the tiles in fp32, it is right again. */
static void testPeakedRow() {
    using T = __nv_fp8_e4m3;
    constexpr int D = 64, S = 4096;
    const FlashAttentionMmaDetails details{ 1, 5, S, false };
    std::vector<float> kValues(static_cast<size_t>(S) * D, 0.f), vValues(static_cast<size_t>(S) * D, 1.f);
    std::fill(kValues.begin(), kValues.begin() + D, 1.f);
    std::fill(vValues.begin(), vValues.begin() + D, 0.f);
    const Operand<T> q(std::vector<float>(static_cast<size_t>(details.seqQ) * D, 1.f)), k(kValues), v(vValues);
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<float> plain = plainAttention<D>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    const Bounds bounds{ 4e-3, 4e-3 };
    const auto sum = Add<float, float, float, UnaryType>::build();
    check<D, 128>("FA-TMEM FP8 one key 8 above 4095 others, d64", details, q, k, v, softmax, plain, exact, bounds, 24);
    check<D, 128>("FA-TMEM FP8 one key 8 above 4095 others, d64, 14 bits of D, the tiles added by an IOp", details, q, k, v,
                  softmax, plain, exact, bounds, 14, sum);
    CpuBlock block;
    block.sumBits = 14;
    const double error = largestDifference(runOnCpu<D, 128>(block, details, q.bits, k.bits, v.bits, softmax), plain);
    report("FA-TMEM FP8 one key 8 above 4095 others, d64, 14 bits of D, the tiles added by the tensor cores", error > 0.02,
           "the error is " + std::to_string(error) + ", it has to be seen");
}

// The third product with tensor cores that lose nothing: the same output as without it, up to the order of the sum
template <int D, typename T>
static void testSeparateSum(const std::string& name, const int seqQ, const int seqK, const bool causal, const unsigned seed) {
    std::mt19937 rng(seed);
    const Operand<T> q(randomValues(1, seqQ, D, rng)), k(randomValues(1, seqK, D, rng)), v(randomValues(1, seqK, D, rng));
    const FlashAttentionMmaDetails details{ 1, seqQ, seqK, causal };
    const float scale2 = LOG2E / std::sqrt(static_cast<float>(D)) * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::vector<float> plain = plainAttention<D>(details, q.bits, k.bits, v.bits, softmax);
    const std::vector<double> exact = oracle<D>(details, q.exact, k.exact, v.exact, nullptr);
    check<D, 128>(name, details, q, k, v, softmax, plain, exact, BOUNDS<T>, 24, Add<float, float, float, UnaryType>::build());
}

// The rules find every function that a machine leaves out
static void testRules() {
    using T = __nv_fp8_e4m3;
    constexpr int D = 64;
    std::mt19937 rng(7);
    const FlashAttentionMmaDetails details{ 1, 128, 500, false };
    const Operand<T> q(randomValues(1, details.seqQ, D, rng)), k(randomValues(1, details.seqK, D, rng)),
                     v(randomValues(1, details.seqK, D, rng));
    const float scale2 = LOG2E / 8.f * q.scale * k.scale;
    const auto softmax = softmaxOf<T>(scale2, v.scale, KeepScore::build(), MaskOutsideScore::build(),
                                      Exp2ScaledProbability::build(scale2));
    const std::pair<LeftOut, const char*> machines[] = {
        { LeftOut::WAIT_COPIES, "waitCopies" }, { LeftOut::FENCE_PROXIES, "fenceProxies" },
        { LeftOut::WAIT_PRODUCTS, "waitProducts" }, { LeftOut::WAIT_LOADS, "waitLoads" },
        { LeftOut::WAIT_STORES, "waitStores" }, { LeftOut::FENCE_BEFORE_BARRIER, "fenceBeforeBarrier" },
        { LeftOut::FENCE_AFTER_BARRIER, "fenceAfterBarrier" }, { LeftOut::RELEASE, "release" }
    };
    for (const auto& [leftOut, function] : machines) {
        for (const bool late : { false, true }) {
            CpuBlock block;
            block.late = late;
            block.leftOut = leftOut;
            runOnCpu<D, 128>(block, details, q.bits, k.bits, v.bits, softmax);
            report(std::string("FA-TMEM a machine whose ") + function + " does nothing is found" + (late ? ", late" : ", early"),
                   !block.broken.empty(), block.broken.empty() ? "no rule is broken" : "(" + *block.broken.begin() + ")");
        }
    }
}

// The descriptors and the instruction words, against values made by hand from the tables 49 and 51 of the PTX ISA
static void testBits() {
    using attention_tmem_detail::SharedTile;
    using Fp8Rows64 = SharedTile<64, 32>;      // lines of 64 bytes
    using Fp8Rows128 = SharedTile<128, 32>;    // lines of 128 bytes
    using Bf16Rows256 = SharedTile<128, 16>;   // two parts, with lines of 128 bytes
    const bool descriptors =
        // start (3072 + 32) / 16, leading stride 1, stride 8 * 64 / 16, the constant 1, swizzle 4
        Fp8Rows64::columns(3072, 32) == 0x80004020000100c2ull &&
        // start (3072 + 32 * 64) / 16, leading stride 128 * 64 / 16
        Fp8Rows64::rows(3072, 32) == 0x8000402002000140ull &&
        // start (3072 + 96) / 16, stride 8 * 128 / 16, swizzle 2
        Fp8Rows128::columns(3072, 96) == 0x40004040000100c6ull &&
        // the byte 160 of a row: 32 in the second part, at 3072 + 128 * 128
        Bf16Rows256::columns(3072, 160) == 0x40004040000104c2ull &&
        // start (3072 + 16 * 128) / 16, leading stride 128 * 128 / 16
        Bf16Rows256::rows(3072, 16) == 0x4000404004000140ull;
    report("FA-TMEM descriptors of the tiles", descriptors, "");
    // F32 (0x10), BF16 for A and B (0x480), B transposed (0x10000), n / 8 (<< 17), m / 16 (<< 24)
    const bool instructions = MmaTmemE4m3::instruction(128, 128, false) == 0x08200010u &&
                              MmaTmemE4m3::instruction(128, 64, true) == 0x08110010u &&
                              MmaTmemBf16::instruction(128, 128, false) == 0x08200490u &&
                              MmaTmemBf16::instruction(128, 128, true) == 0x08210490u;
    report("FA-TMEM instruction words of the products", instructions, "");
}

int launch() {
    using Fp8 = __nv_fp8_e4m3;
    using Bf16 = __nv_bfloat16;
    testBits();
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 b2 s256", 2, 256, 256, false, 101);
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 ragged s67->s333", 2, 67, 333, false, 102);
    testAttention<64, Fp8>("FA-TMEM FP8 dense d64 ragged s300->s1", 1, 300, 1, false, 103);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 b2 s512", 2, 512, 512, true, 104);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s301", 2, 301, 301, true, 105);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s150->s400", 1, 150, 400, true, 106);
    testAttention<64, Fp8>("FA-TMEM FP8 causal d64 ragged s400->s150", 1, 400, 150, true, 107);
    testAttention<128, Fp8>("FA-TMEM FP8 dense d128 ragged s70->s300", 2, 70, 300, false, 108);
    testAttention<128, Fp8>("FA-TMEM FP8 causal d128 ragged s385", 1, 385, 385, true, 109);
    testAttention<64, Bf16>("FA-TMEM bf16 dense d64 ragged s67->s333", 2, 67, 333, false, 110);
    testAttention<64, Bf16>("FA-TMEM bf16 causal d64 ragged s301", 1, 301, 301, true, 111);
    testAttention<64, Bf16>("FA-TMEM bf16 causal d64 b2 s256", 2, 256, 256, true, 112);
    testAttention<128, Bf16>("FA-TMEM bf16 dense d128 ragged s130->s300", 1, 130, 300, false, 113);
    testAttention<128, Bf16>("FA-TMEM bf16 causal d128 ragged s300->s200", 2, 300, 200, true, 114);
    testBand<64, Fp8>("FA-TMEM FP8 bias and window 100, dense d64 s300->s400", 300, 400, false, 100, 115);
    testBand<128, Bf16>("FA-TMEM bf16 bias and window 200, causal d128 s500", 500, 500, true, 200, 116);
    testSeparateSum<64, Fp8>("FA-TMEM FP8 the tiles added by an IOp, dense d64 s67->s500", 67, 500, false, 117);
    testSeparateSum<128, Fp8>("FA-TMEM FP8 the tiles added by an IOp, causal d128 s300", 300, 300, true, 118);
    testSeparateSum<128, Bf16>("FA-TMEM bf16 the tiles added by an IOp, causal d128 s200", 200, 200, true, 119);
    testPeakedRow();
    testRules();
    if (failures == 0) { return 0; }
    std::cout << failures << " FlashAttentionTmemDPP check(s) FAILED" << std::endl;
    return -1;
}
