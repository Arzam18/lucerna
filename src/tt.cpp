#include "tt.h"
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <malloc.h>
#endif

TranspositionTable TT;

namespace {

// data layout: move 0-15 | score 16-31 | eval 32-47 | depth 48-55 | genBound 56-63
uint64_t pack(Move move, int score, int eval, int depth, int genBound) {
    return uint64_t(move)
         | uint64_t(uint16_t(int16_t(score))) << 16
         | uint64_t(uint16_t(int16_t(eval))) << 32
         | uint64_t(uint8_t(depth)) << 48
         | uint64_t(uint8_t(genBound)) << 56;
}

uint64_t load(const uint64_t& v) {
    // Keep the relaxed atomic access semantics without requiring C++20 atomic_ref,
    // which is not exposed by every Android NDK libc++ configuration.
    return __atomic_load_n(&v, __ATOMIC_RELAXED);
}

void save(uint64_t& v, uint64_t x) {
    __atomic_store_n(&v, x, __ATOMIC_RELAXED);
}

void* alloc_aligned(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    // POSIX allocation is available on Android Bionic and guarantees 64-byte alignment.
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 64, bytes) != 0) return nullptr;
    return ptr;
#endif
}

void free_aligned(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

TranspositionTable::~TranspositionTable() { free_aligned(table); }

void TranspositionTable::resize(size_t mb) {
    free_aligned(table);
    count = mb * 1024 * 1024 / sizeof(Bucket);
    table = static_cast<Bucket*>(alloc_aligned(count * sizeof(Bucket)));
    clear();
}

void TranspositionTable::clear() {
    std::memset(static_cast<void*>(table), 0, count * sizeof(Bucket));
    generation = 0;
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    for (const Slot& s : table[index(key)].slot) {
        uint64_t data = load(s.data);
        if ((load(s.keyXor) ^ data) != key || data == 0) continue;
        out.key = key;
        out.move = Move(data & 0xFFFF);
        out.score = int16_t(data >> 16);
        out.eval = int16_t(data >> 32);
        out.depth = uint8_t(data >> 48);
        out.genBound = uint8_t(data >> 56);
        return true;
    }
    return false;
}

void TranspositionTable::store(Key key, Move move, int score, int eval, int depth, int bound, int ply, bool pv) {
    Bucket& b = table[index(key)];
    Slot* s = nullptr;
    uint64_t old = 0;
    bool sameKey = false;
    int worst = 1 << 30;
    for (Slot& c : b.slot) {
        uint64_t d = load(c.data);
        if (d != 0 && (load(c.keyXor) ^ d) == key) {
            s = &c, old = d, sameKey = true;
            break;
        }
        // Otherwise the least useful slot goes: an empty one, else the shallowest after 8 plies per search of age.
        int age = ((generation - (uint8_t(d >> 56) & 0xF8)) & 0xFF) >> 3;
        int value = d == 0 ? -(1 << 20) : int(uint8_t(d >> 48)) - 8 * age;
        if (value < worst) worst = value, s = &c, old = d;
    }
    int oldDepth = int(uint8_t(old >> 48));
    bool oldGen = (uint8_t(old >> 56) & 0xF8) != generation;
    if (!sameKey || oldGen || bound == BOUND_EXACT || depth + 3 >= oldDepth) {
        if (move == NO_MOVE && sameKey) move = Move(old & 0xFFFF);
        uint64_t data = pack(move, score_to_tt(score, ply), eval, depth < 0 ? 0 : depth, generation | (pv ? 4 : 0) | bound);
        save(s->data, data);
        save(s->keyXor, key ^ data);
    }
}

int TranspositionTable::hashfull() const {
    int used = 0;
    for (size_t i = 0; i < 250 && i < count; i++)
        for (const Slot& s : table[i].slot) {
            uint64_t data = load(s.data);
            if (data && (uint8_t(data >> 56) & 0xF8) == generation) used++;
        }
    return used;
}
