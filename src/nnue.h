#pragma once
#include <string>
#include "types.h"

namespace Nnue {

constexpr int KING_BUCKETS = 4;
constexpr int INPUTS = 768 * KING_BUCKETS;
#ifndef LUCERNA_HIDDEN
#define LUCERNA_HIDDEN 512
#endif
constexpr int HIDDEN = LUCERNA_HIDDEN; // hidden width per side; set with make HIDDEN=1024
static_assert(HIDDEN % 16 == 0, "the AVX2 loops work on 16 values at a time");
constexpr int OUTPUT_BUCKETS = 8;

// Input bucket of a perspective's own king, indexed by its square seen from that
// side (a1 = own corner). Files e-h mirror onto a-d, so the table is symmetric.
// Must match KING_BUCKET_TABLE in tools/train.py.
constexpr int KingBucketTable[64] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
};
constexpr int QA = 255;
constexpr int QB = 1024; // output weights are small; a fine step keeps quantisation error low
constexpr int SCALE = 400;

struct alignas(64) Accumulator {
    int16_t v[2][HIDDEN];
};

struct alignas(64) Network {
    int16_t ftWeights[INPUTS * HIDDEN];
    int16_t ftBiases[HIDDEN];
    int16_t outWeights[OUTPUT_BUCKETS][2 * HIDDEN];
    int32_t outBias[OUTPUT_BUCKETS];
};

// Output layer chosen by how many pieces are on the board.
inline int output_bucket(int pieceCount) {
    int b = (pieceCount - 2) / 4;
    return b < OUTPUT_BUCKETS ? b : OUTPUT_BUCKETS - 1;
}

// True once a network is loaded; the hand-written eval is used otherwise.
extern bool active;

bool load_embedded();
bool load_file(const std::string& path);

// ksq is the perspective's own king square. The board is flipped to the
// perspective's side and mirrored horizontally when that king is on files e-h.
inline int feature(int perspective, int pc, int sq, int ksq) {
    int flip = perspective == WHITE ? 0 : 56;
    int rk = ksq ^ flip;
    int mirror = (rk & 7) >= 4 ? 7 : 0;
    int rel = sq ^ flip ^ mirror;
    return KingBucketTable[rk] * 768 + (piece_color(pc) != perspective) * 384 + piece_type(pc) * 64 + rel;
}

// Two king squares give the same features iff their keys match; a king move that
// changes the key needs a refresh of that perspective.
inline int king_key(int perspective, int ksq) {
    int rk = perspective == WHITE ? ksq : ksq ^ 56;
    return KingBucketTable[rk] * 2 + ((rk & 7) >= 4);
}

// kings[c] is the square of colour c's king.
void add_piece(Accumulator& acc, int pc, int sq, const int kings[2]);
void remove_piece(Accumulator& acc, int pc, int sq, const int kings[2]);
void move_piece(Accumulator& acc, int pc, int from, int to, const int kings[2]);
void refresh_perspective(Accumulator& acc, const int* board, int perspective, int ksq);
void refresh(Accumulator& acc, const int* board);

// Last accumulator half built for each perspective and king key, with the piece bitboards it
// was built from. A king that moves into another bucket (or across the mirror line) updates the
// cached half with only the pieces that differ instead of rebuilding it from all pieces.
struct alignas(64) RefreshEntry {
    int16_t v[HIDDEN];
    uint64_t bb[12];
};
struct RefreshCache {
    RefreshEntry e[2][2 * KING_BUCKETS];
    void reset();
};
// pieceBB[pc] = squares of piece pc. Writes the perspective's half of acc and updates the cache.
void refresh_cached(Accumulator& acc, RefreshCache& cache, const uint64_t pieceBB[12], int perspective, int ksq);

// Pieces added and removed by one move (castling and promotions need up to 3 each).
// kings[c] is colour c's king square after the move.
struct AccDelta {
    int addPc[4], addSq[4], subPc[4], subSq[4];
    int kings[2] = {0, 0};
    int nAdd = 0, nSub = 0;
    bool computed = false;
};
// out = in + added features - removed features, in one pass per perspective.
void apply_delta(const Accumulator& in, Accumulator& out, const AccDelta& d);
int evaluate(const Accumulator& acc, int stm, int bucket);

} // namespace Nnue
