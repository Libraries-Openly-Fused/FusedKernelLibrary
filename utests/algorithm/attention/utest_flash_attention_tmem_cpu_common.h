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

#ifndef FK_UTEST_FLASH_ATTENTION_TMEM_CPU_COMMON_H
#define FK_UTEST_FLASH_ATTENTION_TMEM_CPU_COMMON_H

/* A machine of the CPU for the tests of FlashAttentionTmemDPP that need no GPU: the threads of a block are 128 std::threads
 * that execute the code of the kernel, one block after the other.
 *
 * The products are emulated. CpuProduct takes the operands of MmaTmem and finds the elements of its matrices as the PTX ISA
 * defines them, with its own decoder of the descriptors. Its machine, CpuMachine, does the asynchronous work either at once
 * or only when a thread waits for it, and it checks the rules of the memories (CpuBlock::wrong): a wait, a fence or a
 * barrier that is left out, or a load of tensor memory that not all the threads of a warp execute, is found also when the
 * output is right by chance. */

#include "utest_flash_attention_tmem_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

constexpr int THREADS = 128;
constexpr uint32_t SHARED_BASE = 3072;   // not 0: an offset that is used as an address is found
constexpr int ISSUER = 5;                // the elected thread, not 0: the DPP must not count on which one it is

// ---- The emulated block ----------------------------------------------------------------------------------------------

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

// A function of the machine that does nothing, to see that the rules find it
enum class LeftOut {
    NOTHING, WAIT_COPIES, FENCE_PROXIES, WAIT_PRODUCTS, WAIT_LOADS, WAIT_STORES, FENCE_BEFORE_BARRIER, FENCE_AFTER_BARRIER,
    RELEASE
};

// What a machine does and the PTX ISA does not say, to see that the checks of utest_flash_attention_tmem_instructions.h find
// it. How the products read their matrices in shared memory (Reading) and the bits of D are other things that can be wrong
enum class Deviation {
    NONE, ALLOCATION, TWO_ISSUERS, LANES, LOADS_FIRST, NO_ZEROS, PACKING, NEVER_ACCUMULATES, ALWAYS_ACCUMULATES, OLD_TILES,
    PAIR_ORDER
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
    Deviation deviation = Deviation::NONE;
    Reading readingA, readingB, readingTransposedB;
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
    struct Work {
        std::function<void()> product;          // empty: a commit
        bool fromTensorMemory;
    };
    std::deque<Work> work;                      // the products that are not executed yet
    std::vector<char> tilesOfFirstProduct;      // for OLD_TILES
    bool moved = false, movedUnfenced = false;  // there are loads or stores before the last barrier
    std::array<bool, THREADS> fencedAfter{};    // the threads with a fenceAfterBarrier after it
    enum : uint32_t { LOAD, STORE, WAIT_LOADS, WAIT_STORES };
    using Access = std::array<uint32_t, 3>;     // one of these, and for the first two the address and the columns
    std::array<std::vector<Access>, THREADS / WARP> accesses;   // the ones of a warp, in their order
    std::array<size_t, THREADS> executed{};     // how many of them each thread has executed
    std::array<long, TENSOR_COLUMNS> loads{};   // of a column of the block by a warp, in all the blocks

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
        tilesOfFirstProduct.clear();
        moved = movedUnfenced = false;
        fencedAfter.fill(false);
        for (std::vector<Access>& ofWarp : accesses) ofWarp.clear();
        executed.fill(0);
    }
    void end() {
        for (int t = 0; t < THREADS; ++t) needsSameAccess(executed[t] == accesses[t / WARP].size());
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
    // The loads and stores of tensor memory, and the waits for them, are instructions of a warp (.aligned): all its threads
    // have to execute the same ones. The first thread that comes to one writes it down for the others
    void needsSameAccess(const bool same) {
        if (!same) wrong("the threads of a warp execute the same loads, stores and waits");
    }
    void access(const Access& mine) {
        std::vector<Access>& ofWarp = accesses[cpuThread / WARP];
        const size_t n = executed[cpuThread]++;
        if (n < ofWarp.size()) return needsSameAccess(ofWarp[n] == mine);
        ofWarp.push_back(mine);
        for (uint32_t c = 0; mine[0] == LOAD && c < mine[2]; ++c) ++loads[(mine[1] & 0xffff) - firstColumn + c];
    }
    // How many columns of S the warps have loaded: S has the first columns of the block, one for each key of a tile
    long loadsOfScores(const int tileKeys) const { return std::accumulate(loads.begin(), loads.begin() + tileKeys, 0L); }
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
    T element(const uint64_t descriptor, const bool transposed, const int i, const int k, const Reading reading) const {
        const std::vector<char>& tiles = deviation == Deviation::OLD_TILES ? tilesOfFirstProduct : shared;
        const size_t at = elementAddress(descriptor, transposed, i, k, sizeof(T), reading) - SHARED_BASE;
        T value;
        std::memset(static_cast<void*>(&value), 0xff, sizeof(T));   // NaN, for a wrong reading that ends outside
        if (at + sizeof(T) <= tiles.size()) std::memcpy(static_cast<void*>(&value), &tiles[at], sizeof(T));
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
        const bool accumulate = (o.accumulate && deviation != Deviation::NEVER_ACCUMULATES) ||
                                deviation == Deviation::ALWAYS_ACCUMULATES;
        const Reading ofB = o.transposeB ? readingTransposedB : readingB;
        std::vector<float> a(K), b(static_cast<size_t>(o.n) * K);
        for (int j = 0; j < o.n; ++j) {
            for (int k = 0; k < K; ++k) b[static_cast<size_t>(j) * K + k] = valueOf(element<T>(o.b, o.transposeB, j, k, ofB));
        }
        for (int i = 0; i < o.m; ++i) {
            uint32_t* const row = &tensor[static_cast<size_t>(i) * TENSOR_COLUMNS];
            for (int k = 0; k < K; ++k) {
                T value;
                if (o.aInTensorMemory) {
                    const int inWord = deviation == Deviation::PACKING ? PACKED - 1 - k % PACKED : k % PACKED;
                    std::memcpy(&value, reinterpret_cast<const char*>(row + (o.a & 0xffff) + k / PACKED) +
                                            inWord * sizeof(T), sizeof(T));
                } else {
                    value = element<T>(o.a, false, i, k, readingA);
                }
                a[k] = valueOf(value);
            }
            for (int j = 0; j < o.n; ++j) {
                uint32_t& d = row[(o.d & 0xffff) + j];
                float sum = accumulate ? asFloat(d) : 0.f;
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
        if (tilesOfFirstProduct.empty()) tilesOfFirstProduct = shared;
        work.push_back({ [this, o] { multiply<T>(o); }, o.aInTensorMemory });
        if (!late) executeUntilCommit();
    }
    void executeUntilCommit() {
        if (deviation == Deviation::PAIR_ORDER) {   // the products that read tensor memory after the others of the phase
            const auto end = std::find_if(work.begin(), work.end(), [](const Work& w) { return !w.product; });
            std::stable_partition(work.begin(), end, [](const Work& w) { return !w.fromTensorMemory; });
        }
        while (!work.empty()) {
            const Work next = std::move(work.front());
            work.pop_front();
            if (!next.product) {
                ++complete;
                return;
            }
            next.product();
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
        if (copy.inside) std::memcpy(to, copy.from, 16);
        else if (block.deviation != Deviation::NO_ZEROS) std::memset(to, 0, 16);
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
        block.access({ registers ? CpuBlock::LOAD : CpuBlock::STORE, address, static_cast<uint32_t>(count) });
        const size_t column = address & 0xffff;
        for (int c = 0; c < count; ++c) {
            if (block.user[column + c] >= block.waited[id]) block.wrong("a load or a store before waitProducts");
        }
        (registers ? loading : storing) = moved = unfenced = true;
        const int lane = block.deviation == Deviation::LANES && !registers ? id ^ 1 : id;
        moves.push_back({ registers, &block.tensor[lane * TENSOR_COLUMNS + column], std::move(values) });
        if (!block.late) execute(moves.back());
        else if (registers) std::fill(registers, registers + count, NAN);
    }
    void finishMoves() {
        if (block.deviation == Deviation::LOADS_FIRST) {
            std::stable_partition(moves.begin(), moves.end(), [](const Move& move) { return move.registers; });
        }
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
    bool issues() const { return id == ISSUER || (block.deviation == Deviation::TWO_ISSUERS && id == ISSUER + 1); }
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
        const int address = block.firstColumn + (block.deviation == Deviation::ALLOCATION ? 64 << 16 : 0);
        std::memcpy(&block.shared[at - SHARED_BASE], &address, 4);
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
        block.access({ CpuBlock::WAIT_LOADS, 0, 0 });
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
        block.access({ CpuBlock::WAIT_STORES, 0, 0 });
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

// The 128 threads of a block execute body(thread)
template <typename Body>
static void onThreadsOfBlock(const Body& body) {
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; ++t) {
        threads.emplace_back([&body, t] {
            cpuThread = t;
            body(t);
        });
    }
    for (std::thread& thread : threads) thread.join();
}

#endif // FK_UTEST_FLASH_ATTENTION_TMEM_CPU_COMMON_H
