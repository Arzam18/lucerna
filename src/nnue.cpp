#include "nnue.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef EVALFILE
#ifdef _WIN32
#define NJ_RODATA ".section .rdata,\"dr\"\n"
#else
#define NJ_RODATA ".section .rodata\n"
#endif
asm(NJ_RODATA
    ".global nj_net_data\n"
    ".p2align 6\n"
    "nj_net_data:\n"
    ".incbin \"" EVALFILE "\"\n"
    ".global nj_net_end\n"
    "nj_net_end:\n"
    ".byte 0\n"
    ".text\n");
extern "C" const unsigned char nj_net_data[];
extern "C" const unsigned char nj_net_end[];
#endif

namespace Nnue {

bool active = false;

namespace {

#if defined(__aarch64__) && defined(__ARM_NEON)
// Exact 16-bit accumulator operations for AArch64 NEON. Arithmetic intentionally
// wraps in the same 16-bit domain as the original scalar implementation.
inline void add_i16(int16_t* dst, const int16_t* src) {
    for (int i = 0; i < HIDDEN; i += 8)
        vst1q_s16(dst + i, vaddq_s16(vld1q_s16(dst + i), vld1q_s16(src + i)));
}

inline void sub_i16(int16_t* dst, const int16_t* src) {
    for (int i = 0; i < HIDDEN; i += 8)
        vst1q_s16(dst + i, vsubq_s16(vld1q_s16(dst + i), vld1q_s16(src + i)));
}

inline void add_sub_i16(int16_t* dst, const int16_t* add, const int16_t* sub) {
    for (int i = 0; i < HIDDEN; i += 8) {
        int16x8_t value = vaddq_s16(vld1q_s16(dst + i), vld1q_s16(add + i));
        value = vsubq_s16(value, vld1q_s16(sub + i));
        vst1q_s16(dst + i, value);
    }
}

inline void add_sub2_i16(int16_t* dst, const int16_t* add,
                         const int16_t* sub1, const int16_t* sub2) {
    for (int i = 0; i < HIDDEN; i += 8) {
        int16x8_t value = vaddq_s16(vld1q_s16(dst + i), vld1q_s16(add + i));
        value = vsubq_s16(value, vld1q_s16(sub1 + i));
        value = vsubq_s16(value, vld1q_s16(sub2 + i));
        vst1q_s16(dst + i, value);
    }
}
#endif

constexpr size_t NET_BYTES = sizeof(int16_t) * (INPUTS * HIDDEN + HIDDEN + OUTPUT_BUCKETS * 2 * HIDDEN)
                           + sizeof(int32_t) * OUTPUT_BUCKETS;
std::unique_ptr<Network> net(new Network());

// Output weights split as w = 128 * hi + lo with lo in 0..127 and hi in -16..15, so that v * lo and v * hi
// both fit in int16 for v <= QA and the output layer can use 16-bit multiplies (see screlu_dot).
struct alignas(64) SplitOut {
    int16_t lo[OUTPUT_BUCKETS][2 * HIDDEN];
    int16_t hi[OUTPUT_BUCKETS][2 * HIDDEN];
};
std::unique_ptr<SplitOut> split(new SplitOut());

bool load_bytes(const unsigned char* p, size_t size) {
    if (size != NET_BYTES) return false;
    std::memcpy(net->ftWeights, p, sizeof(net->ftWeights));
    p += sizeof(net->ftWeights);
    std::memcpy(net->ftBiases, p, sizeof(net->ftBiases));
    p += sizeof(net->ftBiases);
    std::memcpy(net->outWeights, p, sizeof(net->outWeights));
    p += sizeof(net->outWeights);
    std::memcpy(net->outBias, p, sizeof(net->outBias));
    for (int b = 0; b < OUTPUT_BUCKETS; b++)
        for (int i = 0; i < 2 * HIDDEN; i++) {
            int w = net->outWeights[b][i];
            split->lo[b][i] = int16_t(w & 127);
            split->hi[b][i] = int16_t(w >> 7);
        }
    active = true;
    return true;
}

} // namespace

bool load_embedded() {
#ifdef EVALFILE
    return load_bytes(nj_net_data, size_t(nj_net_end - nj_net_data));
#else
    return false;
#endif
}

bool load_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::unique_ptr<unsigned char[]> buf(new unsigned char[NET_BYTES + 1]);
    size_t n = std::fread(buf.get(), 1, NET_BYTES + 1, f);
    std::fclose(f);
    return load_bytes(buf.get(), n);
}

void add_piece(Accumulator& acc, int pc, int sq, const int kings[2]) {
    for (int p = 0; p < 2; p++) {
        const int16_t* w = net->ftWeights + feature(p, pc, sq, kings[p]) * HIDDEN;
        int16_t* a = acc.v[p];
#if defined(__aarch64__) && defined(__ARM_NEON)
        add_i16(a, w);
#else
        for (int i = 0; i < HIDDEN; i++) a[i] += w[i];
#endif
    }
}

void remove_piece(Accumulator& acc, int pc, int sq, const int kings[2]) {
    for (int p = 0; p < 2; p++) {
        const int16_t* w = net->ftWeights + feature(p, pc, sq, kings[p]) * HIDDEN;
        int16_t* a = acc.v[p];
#if defined(__aarch64__) && defined(__ARM_NEON)
        sub_i16(a, w);
#else
        for (int i = 0; i < HIDDEN; i++) a[i] -= w[i];
#endif
    }
}

void move_piece(Accumulator& acc, int pc, int from, int to, const int kings[2]) {
    for (int p = 0; p < 2; p++) {
        const int16_t* wf = net->ftWeights + feature(p, pc, from, kings[p]) * HIDDEN;
        const int16_t* wt = net->ftWeights + feature(p, pc, to, kings[p]) * HIDDEN;
        int16_t* a = acc.v[p];
#if defined(__aarch64__) && defined(__ARM_NEON)
        add_sub_i16(a, wt, wf);
#else
        for (int i = 0; i < HIDDEN; i++) a[i] += wt[i] - wf[i];
#endif
    }
}

void apply_delta(const Accumulator& in, Accumulator& out, const AccDelta& d) {
    for (int p = 0; p < 2; p++) {
        int16_t* o = out.v[p];
        // The common cases get a single fused loop; anything else falls back to repeated passes.
        if (d.nAdd == 1 && d.nSub == 1) {
            const int16_t* a = net->ftWeights + feature(p, d.addPc[0], d.addSq[0], d.kings[p]) * HIDDEN;
            const int16_t* s = net->ftWeights + feature(p, d.subPc[0], d.subSq[0], d.kings[p]) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
            std::memcpy(o, in.v[p], sizeof(in.v[p]));
            add_sub_i16(o, a, s);
#else
            for (int i = 0; i < HIDDEN; i++) o[i] = int16_t(in.v[p][i] + a[i] - s[i]);
#endif
        } else if (d.nAdd == 1 && d.nSub == 2) {
            const int16_t* a = net->ftWeights + feature(p, d.addPc[0], d.addSq[0], d.kings[p]) * HIDDEN;
            const int16_t* s1 = net->ftWeights + feature(p, d.subPc[0], d.subSq[0], d.kings[p]) * HIDDEN;
            const int16_t* s2 = net->ftWeights + feature(p, d.subPc[1], d.subSq[1], d.kings[p]) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
            std::memcpy(o, in.v[p], sizeof(in.v[p]));
            add_sub2_i16(o, a, s1, s2);
#else
            for (int i = 0; i < HIDDEN; i++) o[i] = int16_t(in.v[p][i] + a[i] - s1[i] - s2[i]);
#endif
        } else {
            std::memcpy(o, in.v[p], sizeof(in.v[p]));
            for (int k = 0; k < d.nAdd; k++) {
                const int16_t* w = net->ftWeights + feature(p, d.addPc[k], d.addSq[k], d.kings[p]) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
                add_i16(o, w);
#else
                for (int i = 0; i < HIDDEN; i++) o[i] += w[i];
#endif
            }
            for (int k = 0; k < d.nSub; k++) {
                const int16_t* w = net->ftWeights + feature(p, d.subPc[k], d.subSq[k], d.kings[p]) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
                sub_i16(o, w);
#else
                for (int i = 0; i < HIDDEN; i++) o[i] -= w[i];
#endif
            }
        }
    }
}

void refresh_perspective(Accumulator& acc, const int* board, int perspective, int ksq) {
    int16_t* a = acc.v[perspective];
    std::memcpy(a, net->ftBiases, sizeof(net->ftBiases));
    for (int sq = 0; sq < 64; sq++) {
        if (board[sq] == 12) continue;
        const int16_t* w = net->ftWeights + feature(perspective, board[sq], sq, ksq) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
        add_i16(a, w);
#else
        for (int i = 0; i < HIDDEN; i++) a[i] += w[i];
#endif
    }
}

void RefreshCache::reset() {
    for (auto& side : e)
        for (auto& en : side) {
            std::memcpy(en.v, net->ftBiases, sizeof(en.v));
            std::memset(en.bb, 0, sizeof(en.bb));
        }
}

void refresh_cached(Accumulator& acc, RefreshCache& cache, const uint64_t pieceBB[12], int perspective, int ksq) {
    RefreshEntry& en = cache.e[perspective][king_key(perspective, ksq)];
    for (int pc = 0; pc < 12; pc++) {
        uint64_t add = pieceBB[pc] & ~en.bb[pc], sub = en.bb[pc] & ~pieceBB[pc];
        for (; add; add &= add - 1) {
            const int16_t* w = net->ftWeights + feature(perspective, pc, __builtin_ctzll(add), ksq) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
            add_i16(en.v, w);
#else
            for (int i = 0; i < HIDDEN; i++) en.v[i] += w[i];
#endif
        }
        for (; sub; sub &= sub - 1) {
            const int16_t* w = net->ftWeights + feature(perspective, pc, __builtin_ctzll(sub), ksq) * HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
            sub_i16(en.v, w);
#else
            for (int i = 0; i < HIDDEN; i++) en.v[i] -= w[i];
#endif
        }
        en.bb[pc] = pieceBB[pc];
    }
    std::memcpy(acc.v[perspective], en.v, sizeof(en.v));
}

void refresh(Accumulator& acc, const int* board) {
    int kings[2] = {0, 0};
    for (int sq = 0; sq < 64; sq++) {
        if (board[sq] == 5) kings[WHITE] = sq;
        if (board[sq] == 11) kings[BLACK] = sq;
    }
    for (int p = 0; p < 2; p++) refresh_perspective(acc, board, p, kings[p]);
}

namespace {
#if defined(__AVX2__)
int64_t hsum_epi32(__m256i x) {
    __m256i s = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(x)),
                                 _mm256_cvtepi32_epi64(_mm256_extracti128_si256(x, 1)));
    alignas(32) int64_t t[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), s);
    return t[0] + t[1] + t[2] + t[3];
}
#endif

// Sum over HIDDEN entries of clamp(a[i], 0, QA)^2 * w[i] with w = 128 * hi + lo, exactly.
// v * lo <= 255 * 127 and |v * hi| <= 255 * 16 fit in int16; madd then adds v * (v * lo) pairwise into int32
// (each pair <= 16.5M, so even 1024 entries stay below 2^31). The two sums are combined in int64.
int64_t screlu_dot(const int16_t* a, const int16_t* lo, const int16_t* hi) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    __m256i sumLo = _mm256_setzero_si256(), sumHi = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        __m256i wl = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo + i));
        __m256i wh = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi + i));
        sumLo = _mm256_add_epi32(sumLo, _mm256_madd_epi16(v, _mm256_mullo_epi16(v, wl)));
        sumHi = _mm256_add_epi32(sumHi, _mm256_madd_epi16(v, _mm256_mullo_epi16(v, wh)));
    }
    return hsum_epi32(sumLo) + 128 * hsum_epi32(sumHi);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    // Reconstruct each original int16 weight exactly, then multiply v^2 by
    // the full signed weight in 64-bit lanes. This does not rely on the
    // narrower hi-product range used by the x86 AVX2 fast path.
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t qa = vdupq_n_s32(QA);
    int64x2_t sums[4] = {vdupq_n_s64(0), vdupq_n_s64(0),
                         vdupq_n_s64(0), vdupq_n_s64(0)};
    for (int i = 0; i < HIDDEN; i += 8) {
        int16x8_t av = vld1q_s16(a + i);
        int32x4_t v0 = vmaxq_s32(zero, vminq_s32(qa, vmovl_s16(vget_low_s16(av))));
        int32x4_t v1 = vmaxq_s32(zero, vminq_s32(qa, vmovl_s16(vget_high_s16(av))));
        int32x4_t wlo = vmovl_s16(vget_low_s16(vld1q_s16(lo + i)));
        int32x4_t whi = vmovl_s16(vget_low_s16(vld1q_s16(hi + i)));
        int32x4_t w0 = vaddq_s32(wlo, vshlq_n_s32(whi, 7));
        wlo = vmovl_s16(vget_high_s16(vld1q_s16(lo + i)));
        whi = vmovl_s16(vget_high_s16(vld1q_s16(hi + i)));
        int32x4_t w1 = vaddq_s32(wlo, vshlq_n_s32(whi, 7));
        int32x4_t sq0 = vmulq_s32(v0, v0);
        int32x4_t sq1 = vmulq_s32(v1, v1);
        sums[0] = vaddq_s64(sums[0], vmull_s32(vget_low_s32(sq0), vget_low_s32(w0)));
        sums[1] = vaddq_s64(sums[1], vmull_s32(vget_high_s32(sq0), vget_high_s32(w0)));
        sums[2] = vaddq_s64(sums[2], vmull_s32(vget_low_s32(sq1), vget_low_s32(w1)));
        sums[3] = vaddq_s64(sums[3], vmull_s32(vget_high_s32(sq1), vget_high_s32(w1)));
    }
    return vaddvq_s64(vaddq_s64(sums[0], sums[1]))
         + vaddvq_s64(vaddq_s64(sums[2], sums[3]));
#else
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN; i++) {
        int v = std::clamp<int>(a[i], 0, QA);
        sum += int64_t(v * v) * (128 * hi[i] + lo[i]);
    }
    return sum;
#endif
}
} // namespace

int evaluate(const Accumulator& acc, int stm, int bucket) {
    const int16_t *lo = split->lo[bucket], *hi = split->hi[bucket];
    int64_t sum = screlu_dot(acc.v[stm], lo, hi) + screlu_dot(acc.v[stm ^ 1], lo + HIDDEN, hi + HIDDEN);
    return int((sum / QA + net->outBias[bucket]) * SCALE / (int64_t(QA) * QB));
}

} // namespace Nnue
