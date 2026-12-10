#include "engine_thread.h"
#include "search.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>
#include "eval.h"
#include "movegen.h"
#include "tt.h"
#include "uci.h"

namespace {

int LMRTable[64][MAX_MOVES];
constexpr int HISTORY_MAX = 16384;
constexpr int THREAT_ESCAPE = 8192; // ordering bonus for saving a piece from a cheaper attacker

constexpr int SCORE_TT = 30'000'000;
constexpr int SCORE_GOOD_NOISY = 20'000'000;
constexpr int SCORE_KILLER1 = 15'000'000;
constexpr int SCORE_KILLER2 = 14'000'000;
constexpr int SCORE_COUNTER = 13'000'000;
constexpr int SCORE_BAD_NOISY = -20'000'000;
constexpr int SCORE_LOSING = -2'000'000'000; // qsearch: a capture that failed its SEE test
constexpr int SCORE_UNDERPROMO = SCORE_BAD_NOISY - 1'000'000; // plus the captured piece's value

constexpr bool is_underpromo(Move m) { return is_promo(m) && promo_type(m) != QUEEN; }

void pick_move(MoveList& list, int start) {
    int best = start;
    for (int i = start + 1; i < list.size; i++)
        if (list.scores[i] > list.scores[best]) best = i;
    std::swap(list.moves[start], list.moves[best]);
    std::swap(list.scores[start], list.scores[best]);
}

} // namespace

void init_search() {
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < MAX_MOVES; m++)
            LMRTable[d][m] = (d && m) ? int(0.77 + std::log(d) * std::log(m) / 2.36) : 0;
}

// Static exchange evaluation: does this move win at least `threshold`?
bool see_ge(const Position& pos, Move m, int threshold) {
    if (is_castle(m) || is_promo(m) || move_flag(m) == EP_CAPTURE) return threshold <= 0;

    int from = from_sq(m), to = to_sq(m);
    int swap = (is_capture(m) ? SeeValue[piece_type(pos.board[to])] : 0) - threshold;
    if (swap < 0) return false;
    swap = SeeValue[piece_type(pos.board[from])] - swap;
    if (swap <= 0) return true;

    Bitboard occ = pos.occupied() ^ sq_bb(from) ^ sq_bb(to);
    Bitboard attackers = pos.attackers_to(to, occ);
    Bitboard diag = pos.pieces(BISHOP) | pos.pieces(QUEEN);
    Bitboard orth = pos.pieces(ROOK) | pos.pieces(QUEEN);
    int stm = pos.side;
    int res = 1;

    while (true) {
        stm ^= 1;
        attackers &= occ;
        Bitboard stmAttackers = attackers & pos.byColor[stm];
        if (!stmAttackers) break;
        res ^= 1;

        Bitboard bb;
        if ((bb = stmAttackers & pos.pieces(PAWN))) {
            if ((swap = SeeValue[PAWN] - swap) < res) break;
            occ ^= sq_bb(lsb(bb));
            attackers |= bishop_attacks(to, occ) & diag;
        } else if ((bb = stmAttackers & pos.pieces(KNIGHT))) {
            if ((swap = SeeValue[KNIGHT] - swap) < res) break;
            occ ^= sq_bb(lsb(bb));
        } else if ((bb = stmAttackers & pos.pieces(BISHOP))) {
            if ((swap = SeeValue[BISHOP] - swap) < res) break;
            occ ^= sq_bb(lsb(bb));
            attackers |= bishop_attacks(to, occ) & diag;
        } else if ((bb = stmAttackers & pos.pieces(ROOK))) {
            if ((swap = SeeValue[ROOK] - swap) < res) break;
            occ ^= sq_bb(lsb(bb));
            attackers |= rook_attacks(to, occ) & orth;
        } else if ((bb = stmAttackers & pos.pieces(QUEEN))) {
            if ((swap = SeeValue[QUEEN] - swap) < res) break;
            occ ^= sq_bb(lsb(bb));
            attackers |= (bishop_attacks(to, occ) & diag) | (rook_attacks(to, occ) & orth);
        } else {
            // King capture is only legal if the other side has no attackers left.
            return (attackers & ~pos.byColor[stm]) ? res ^ 1 : res;
        }
    }
    return res;
}

void Searcher::clear_history() {
    std::memset(killers, 0, sizeof(killers));
    std::memset(history, 0, sizeof(history));
    std::memset(counterMoves, 0, sizeof(counterMoves));
    std::memset(captureHist, 0, sizeof(captureHist));
    std::memset(contHist, 0, sizeof(contHist));
}

void Searcher::compute_threats(int ply) {
    int them = pos.side ^ 1;
    Bitboard occ = pos.occupied();
    Threats& t = threats[ply];
    t.byPawn = 0;
    for (Bitboard b = pos.pieces(them, PAWN); b; b &= b - 1) t.byPawn |= PawnAttacks[them][lsb(b)];
    t.byMinor = t.byPawn;
    for (Bitboard b = pos.pieces(them, KNIGHT); b; b &= b - 1) t.byMinor |= KnightAttacks[lsb(b)];
    for (Bitboard b = pos.pieces(them, BISHOP); b; b &= b - 1) t.byMinor |= bishop_attacks(lsb(b), occ);
    t.byRook = t.byMinor;
    for (Bitboard b = pos.pieces(them, ROOK); b; b &= b - 1) t.byRook |= rook_attacks(lsb(b), occ);
    t.all = t.byRook | KingAttacks[pos.king_sq(them)];
    for (Bitboard b = pos.pieces(them, QUEEN); b; b &= b - 1) t.all |= queen_attacks(lsb(b), occ);
}

// Butterfly history (split by whether the from and to squares are attacked) plus continuation
// history for the moves one and two plies back.
int Searcher::quiet_score(Move m, int pc, int ply) const {
    int from = from_sq(m), to = to_sq(m);
    Bitboard att = threats[ply].all;
    int s = history[pos.side][bool(att & sq_bb(from))][bool(att & sq_bb(to))][from][to];
    if (ply >= 1 && moveStack[ply - 1] != NO_MOVE)
        s += contHist[pieceStack[ply - 1]][to_sq(moveStack[ply - 1])][pc][to];
    if (ply >= 2 && moveStack[ply - 2] != NO_MOVE)
        s += contHist[pieceStack[ply - 2]][to_sq(moveStack[ply - 2])][pc][to];
    return s;
}

int64_t Searcher::elapsed() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - startTime).count();
}

bool Searcher::should_stop() {
    if ((nodes & 1023) == 0) publishedNodes.store(nodes, std::memory_order_relaxed);
    if (stopFlag.load(std::memory_order_relaxed)) return true;
    if (rootDepth <= 1) return false; // always finish depth 1 so there is a move to play
    if (nodeLimit && nodes >= nodeLimit) { stopFlag = true; return true; }
    if (hardLimit && (nodes & 1023) == 0 && elapsed() >= hardLimit) { stopFlag = true; return true; }
    return false;
}

void Searcher::setup_time(const SearchLimits& limits) {
    softLimit = hardLimit = 0;
    if (limits.infinite) return;
    if (limits.movetime > 0) {
        softLimit = hardLimit = std::max<int64_t>(1, limits.movetime - moveOverhead);
        return;
    }
    int us = pos.side;
    if (!limits.hasTime[us]) return;
    int64_t avail = std::max<int64_t>(1, limits.time[us] - moveOverhead);
    int mtg = limits.movestogo > 0 ? std::min(limits.movestogo, 40) : 20;
    softLimit = avail / mtg + limits.inc[us] * 3 / 4;
    hardLimit = std::min<int64_t>(avail * 3 / 4, softLimit * 3);
    hardLimit = std::max<int64_t>(1, hardLimit);
    softLimit = std::max<int64_t>(1, std::min(softLimit, hardLimit));
}

// Order of a capture or queen promotion by the value it wins, refined by capture history (without the SEE test).
int Searcher::noisy_key(Move m) const {
    int victimType = is_capture(m) ? piece_type(pos.captured_piece(m)) : PAWN;
    int victim = is_capture(m) ? SeeValue[victimType] : 0;
    int promo = is_promo(m) ? SeeValue[QUEEN] : 0;
    return (victim + promo) * 16 + captureHist[pos.board[from_sq(m)]][to_sq(m)][victimType] / 8;
}

// Order of a quiet move: its history, plus a bonus for taking a piece out of reach of a cheaper attacker.
int Searcher::quiet_order(Move m, int ply) const {
    const Threats& th = threats[ply];
    int pc = pos.board[from_sq(m)], pt = piece_type(pc);
    int s = quiet_score(m, pc, ply);
    // Squares where this piece can be taken by something cheaper.
    Bitboard danger = pt == QUEEN ? th.byRook : pt == ROOK ? th.byMinor
                    : (pt == KNIGHT || pt == BISHOP) ? th.byPawn : 0;
    bool fromDanger = danger & sq_bb(from_sq(m)), toDanger = danger & sq_bb(to_sq(m));
    if (fromDanger && !toDanger) s += THREAT_ESCAPE;
    else if (toDanger && !fromDanger) s -= THREAT_ESCAPE;
    return s;
}

// Scores a whole list at once (qsearch). The threat map is only read for quiet moves; qsearch outside check
// has none, so it skips the map.
void Searcher::score_moves(MoveList& list, Move ttMove, int ply, bool threatsNeeded) {
    if (threatsNeeded) compute_threats(ply);
    Move counter = NO_MOVE;
    if (ply > 0 && moveStack[ply - 1] != NO_MOVE)
        counter = counterMoves[pieceStack[ply - 1]][to_sq(moveStack[ply - 1])];

    for (int i = 0; i < list.size; i++) {
        Move m = list.moves[i];
        int& s = list.scores[i];
        if (m == ttMove)
            s = SCORE_TT;
        else if (is_underpromo(m))
            s = SCORE_UNDERPROMO + (is_capture(m) ? SeeValue[piece_type(pos.captured_piece(m))] : 0);
        else if (!is_quiet(m))
            s = (see_ge(pos, m, 0) ? SCORE_GOOD_NOISY : SCORE_BAD_NOISY) + noisy_key(m);
        else if (m == killers[ply][0])
            s = SCORE_KILLER1;
        else if (m == killers[ply][1])
            s = SCORE_KILLER2;
        else if (m == counter)
            s = SCORE_COUNTER;
        else
            s = quiet_order(m, ply);
    }
}

namespace {
// Only called when the 50-move counter has run out, so its cost does not matter.
bool has_legal_move(Position& pos) {
    MoveList list;
    generate_moves(pos, list, GEN_ALL);
    for (int i = 0; i < list.size; i++)
        if (pos.make_move(list.moves[i])) {
            pos.unmake_move(list.moves[i]);
            return true;
        }
    return false;
}

template <typename T>
void gravity(T& h, int bonus) {
    h += T(bonus - int(h) * std::abs(bonus) / HISTORY_MAX);
}
}

void Searcher::update_cont_hist(int pc, int to, int ply, int bonus) {
    if (ply >= 1 && moveStack[ply - 1] != NO_MOVE)
        gravity(contHist[pieceStack[ply - 1]][to_sq(moveStack[ply - 1])][pc][to], bonus);
    if (ply >= 2 && moveStack[ply - 2] != NO_MOVE)
        gravity(contHist[pieceStack[ply - 2]][to_sq(moveStack[ply - 2])][pc][to], bonus);
}

// Called at a beta cutoff, before the cutoff move is added to the tried lists.
void Searcher::update_history(Move best, const Move* quiets, int quietCount, const Move* noisies, int noisyCount,
                              int depth, int ply) {
    int us = pos.side;
    int bonus = std::min(150 * depth, 1500);

    auto update_quiet = [&](Move m, int b) {
        int pc = pos.board[from_sq(m)], from = from_sq(m), to = to_sq(m);
        Bitboard att = threats[ply].all;
        gravity(history[us][bool(att & sq_bb(from))][bool(att & sq_bb(to))][from][to], b);
        update_cont_hist(pc, to, ply, b);
    };
    auto update_noisy = [&](Move m, int b) {
        int victimType = is_capture(m) ? piece_type(pos.captured_piece(m)) : PAWN;
        gravity(captureHist[pos.board[from_sq(m)]][to_sq(m)][victimType], b);
    };

    if (is_quiet(best)) {
        if (killers[ply][0] != best) {
            killers[ply][1] = killers[ply][0];
            killers[ply][0] = best;
        }
        if (ply > 0 && moveStack[ply - 1] != NO_MOVE)
            counterMoves[pieceStack[ply - 1]][to_sq(moveStack[ply - 1])] = best;
        update_quiet(best, bonus);
        for (int i = 0; i < quietCount; i++) update_quiet(quiets[i], -bonus);
    } else {
        update_noisy(best, bonus);
    }
    // Noisy moves that failed to cut get a malus whichever kind of move did.
    for (int i = 0; i < noisyCount; i++) update_noisy(noisies[i], -bonus);
}

int Searcher::qsearch(int alpha, int beta, int ply) {
    pvLength[ply] = ply;
    if (should_stop()) return 0;
    nodes++;
    if (ply > seldepth) seldepth = ply;

    bool inCheck = pos.in_check();
    if (ply >= MAX_PLY) return inCheck ? 0 : evaluate(pos);
    // negamax hands depth-0 nodes to qsearch before its own repetition test, so a quiet move that repeats a
    // position at the horizon is caught here.
    if ((pos.halfmove >= 100 && !(inCheck && !has_legal_move(pos))) || pos.insufficient_material()
        || pos.is_repetition(ply))
        return 0;

    TTEntry tte;
    bool ttHit = tt->probe(pos.key, tte);
    Move ttMove = ttHit ? tte.move : NO_MOVE;
    int ttScore = ttHit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    if (ttHit && beta - alpha == 1) {
        int b = tte.bound();
        if (b == BOUND_EXACT || (b == BOUND_LOWER && ttScore >= beta) || (b == BOUND_UPPER && ttScore <= alpha))
            return ttScore;
    }

    int bestScore, rawEval = SCORE_NONE;
    if (inCheck) {
        bestScore = -MATE + ply;
    } else {
        rawEval = ttHit && tte.eval != SCORE_NONE ? tte.eval : evaluate(pos);
        bestScore = rawEval;
        if (ttHit) {
            int b = tte.bound();
            if ((b == BOUND_LOWER && ttScore > bestScore) || (b == BOUND_UPPER && ttScore < bestScore) || b == BOUND_EXACT)
                bestScore = ttScore;
        }
        if (bestScore >= beta) return bestScore;
        alpha = std::max(alpha, bestScore);
    }

    MoveList list;
    generate_moves(pos, list, inCheck ? GEN_ALL : GEN_NOISY);
    if (inCheck)
        score_moves(list, ttMove, ply, true);
    else
        for (int i = 0; i < list.size; i++) list.scores[i] = list.moves[i] == ttMove ? SCORE_TT : noisy_key(list.moves[i]);

    Move bestMove = NO_MOVE;
    int legal = 0;
    for (int i = 0; i < list.size; i++) {
        if (inCheck) {
            pick_move(list, i);
        } else {
            // Captures go by value; each is SEE-tested only when it is reached, and a losing one is set aside
            // without moving the others, so the captures searched and their order are those of scoring them all
            // first. Losing captures are never searched here.
            int best;
            for (;;) {
                best = i;
                for (int j = i + 1; j < list.size; j++)
                    if (list.scores[j] > list.scores[best]) best = j;
                if (list.scores[best] == SCORE_LOSING || list.scores[best] == SCORE_TT
                    || see_ge(pos, list.moves[best], 0))
                    break;
                list.scores[best] = SCORE_LOSING;
            }
            if (list.scores[best] == SCORE_LOSING) break;
            std::swap(list.moves[i], list.moves[best]);
            std::swap(list.scores[i], list.scores[best]);
            if (list.scores[i] == SCORE_TT && !see_ge(pos, list.moves[i], 0)) continue;
        }
        Move m = list.moves[i];

        int pc = pos.board[from_sq(m)];
        if (!pos.make_move(m)) continue;
        tt->prefetch(pos.key);
        legal++;
        moveStack[ply] = m;
        pieceStack[ply] = pc;
        int score = -qsearch(-beta, -alpha, ply + 1);
        pos.unmake_move(m);
        if (stopFlag) return 0;

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                alpha = score;
                bestMove = m;
                if (alpha >= beta) break;
            }
        }
    }

    if (inCheck && legal == 0) return -MATE + ply;

    tt->store(pos.key, bestMove, bestScore, rawEval, 0, bestScore >= beta ? BOUND_LOWER : BOUND_UPPER, ply);
    return bestScore;
}

int Searcher::negamax(int alpha, int beta, int depth, int ply, bool cutNode) {
    pvLength[ply] = ply;
    if (depth <= 0) return qsearch(alpha, beta, ply);
    if (should_stop()) return 0;

    bool pvNode = beta - alpha > 1;
    bool root = ply == 0;
    nodes++;
    if (ply > seldepth) seldepth = ply;
    bool inCheck = pos.in_check();

    if (!root) {
        if ((pos.halfmove >= 100 && !(inCheck && !has_legal_move(pos))) || pos.insufficient_material()
            || pos.is_repetition(ply))
            return 0;
        if (ply >= MAX_PLY) return inCheck ? 0 : evaluate(pos);
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }
    if (ply + 1 < MAX_PLY) killers[ply + 1][0] = killers[ply + 1][1] = NO_MOVE;

    Move excludedMove = excluded[ply];
    TTEntry tte;
    bool ttHit = tt->probe(pos.key, tte);
    Move ttMove = ttHit ? tte.move : NO_MOVE;
    int ttScore = ttHit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    bool ttPv = pvNode || (ttHit && tte.pv()); // on the PV now or when this entry was stored
    if (!pvNode && !excludedMove && ttHit && tte.depth >= depth) {
        int b = tte.bound();
        if (b == BOUND_EXACT || (b == BOUND_LOWER && ttScore >= beta) || (b == BOUND_UPPER && ttScore <= alpha))
            return ttScore;
    }

    int rawEval = SCORE_NONE, eval = SCORE_NONE;
    if (!inCheck) {
        rawEval = ttHit && tte.eval != SCORE_NONE ? tte.eval : evaluate(pos);
        eval = rawEval;
        if (ttHit) {
            int b = tte.bound();
            if ((b == BOUND_LOWER && ttScore > eval) || (b == BOUND_UPPER && ttScore < eval) || b == BOUND_EXACT)
                eval = ttScore;
        }
    }
    staticEval[ply] = rawEval;
    bool improving = !inCheck && ply >= 2 && staticEval[ply - 2] != SCORE_NONE && rawEval > staticEval[ply - 2];

    if (!pvNode && !inCheck && !excludedMove) {
        // Reverse futility pruning
        if (!ttPv && depth <= 8 && eval < MATE_BOUND && eval - 80 * (depth - improving) >= beta)
            return eval;

        // Razoring
        if (depth <= 3 && eval + 200 + 250 * depth <= alpha) {
            int s = qsearch(alpha, alpha + 1, ply);
            if (s <= alpha) return s;
        }

        // Null move pruning
        if (!root && depth >= 3 && eval >= beta && moveStack[ply - 1] != NO_MOVE
            && pos.has_non_pawn(pos.side) && beta > -MATE_BOUND) {
            int R = 3 + depth / 3 + std::min((eval - beta) / 200, 3);
            moveStack[ply] = NO_MOVE;
            pieceStack[ply] = NO_PIECE;
            doubleExts[ply + 1] = doubleExts[ply]; // else the null-move subtree reads another line's count
            pos.make_null();
            tt->prefetch(pos.key);
            int s = -negamax(-beta, -beta + 1, depth - R, ply + 1, !cutNode);
            pos.unmake_null();
            if (stopFlag) return 0;
            if (s >= beta) return s >= MATE_BOUND ? beta : s;
        }
    }

    // Internal iterative reduction
    if (depth >= 4 && ttMove == NO_MOVE && !excludedMove && (pvNode || cutNode)) depth--;

    Move quiets[64], noisies[32];
    int quietCount = 0, noisyCount = 0;
    int bestScore = -INF;
    Move bestMove = NO_MOVE;
    int legal = 0;
    bool skipQuiets = false;

    // Moves come in stages, so a cutoff skips the work for the moves after it: the TT move; captures and queen
    // promotions by the value they win, each SEE-tested when reached (losing ones wait); the killers and the
    // counter move; the other quiet moves by history; then the losing captures and the underpromotions. Once
    // skipQuiets is set the quiet moves are not generated at all.
    compute_threats(ply);
    bool ttValid = ttMove != NO_MOVE && ttMove != excludedMove && is_pseudo_legal(pos, ttMove);
    Move counter = ply > 0 && moveStack[ply - 1] != NO_MOVE
                 ? counterMoves[pieceStack[ply - 1]][to_sq(moveStack[ply - 1])] : NO_MOVE;
    const Move refutations[3] = {killers[ply][0], killers[ply][1], counter};
    enum { TT_MOVE, GEN_NOISY_MOVES, GOOD_NOISY, REFUTATIONS, GEN_QUIET_MOVES, QUIET, BAD_NOISY, UNDERPROMOS, DONE };
    MoveList list;
    int stage = TT_MOVE, cur = 0, noisyEnd = 0, scan = 0, badScan = 0;
    auto next_move = [&](Move& m, int& s) {
        for (;;) {
            switch (stage) {
            case TT_MOVE:
                stage = GEN_NOISY_MOVES;
                if (ttValid) {
                    m = ttMove;
                    s = SCORE_TT;
                    return true;
                }
                continue;
            case GEN_NOISY_MOVES: {
                generate_moves(pos, list, GEN_NOISY);
                int n = 0;
                for (int i = 0; i < list.size; i++)
                    if (list.moves[i] != ttMove) {
                        list.moves[n] = list.moves[i];
                        list.scores[n++] = noisy_key(list.moves[i]);
                    }
                list.size = noisyEnd = n;
                stage = GOOD_NOISY;
                continue;
            }
            case GOOD_NOISY:
                while (cur < noisyEnd) {
                    pick_move(list, cur);
                    m = list.moves[cur];
                    bool good = see_ge(pos, m, 0);
                    s = list.scores[cur] += good ? SCORE_GOOD_NOISY : SCORE_BAD_NOISY;
                    cur++;
                    if (good) return true;
                }
                stage = REFUTATIONS;
                continue;
            case REFUTATIONS:
                while (!skipQuiets && scan < 3) {
                    int k = scan++;
                    Move r = refutations[k];
                    if (r == NO_MOVE || r == ttMove || (k > 0 && r == refutations[0]) || (k > 1 && r == refutations[1])
                        || !is_pseudo_legal(pos, r))
                        continue;
                    m = r;
                    s = k == 0 ? SCORE_KILLER1 : k == 1 ? SCORE_KILLER2 : SCORE_COUNTER;
                    return true;
                }
                stage = skipQuiets ? BAD_NOISY : GEN_QUIET_MOVES;
                continue;
            case GEN_QUIET_MOVES: {
                generate_moves(pos, list, GEN_QUIET);
                int n = noisyEnd;
                for (int i = noisyEnd; i < list.size; i++) {
                    Move q = list.moves[i];
                    if (q == ttMove || q == refutations[0] || q == refutations[1] || q == refutations[2]) continue;
                    list.moves[n] = q;
                    list.scores[n++] = is_underpromo(q)
                        ? SCORE_UNDERPROMO + (is_capture(q) ? SeeValue[piece_type(pos.captured_piece(q))] : 0)
                        : quiet_order(q, ply);
                }
                list.size = n;
                stage = QUIET;
                continue;
            }
            case QUIET:
                while (!skipQuiets && cur < list.size) {
                    pick_move(list, cur);
                    if (list.scores[cur] < SCORE_BAD_NOISY) break; // only underpromotions are left
                    m = list.moves[cur];
                    s = list.scores[cur++];
                    return true;
                }
                stage = BAD_NOISY;
                continue;
            case BAD_NOISY:
                while (badScan < noisyEnd) {
                    int i = badScan++;
                    if (list.scores[i] < 0) {
                        m = list.moves[i];
                        s = list.scores[i];
                        return true;
                    }
                }
                stage = UNDERPROMOS;
                continue;
            case UNDERPROMOS:
                // Quiet moves left over after skipQuiets are passed by; only underpromotions remain to be tried.
                while (cur < list.size) {
                    int i = cur++;
                    if (list.scores[i] < SCORE_BAD_NOISY) {
                        m = list.moves[i];
                        s = list.scores[i];
                        return true;
                    }
                }
                stage = DONE;
                continue;
            default:
                return false;
            }
        }
    };

    Move m;
    int moveScore;
    while (next_move(m, moveScore)) {
        if (m == excludedMove) continue;
        bool quiet = is_quiet(m);
        if (quiet && skipQuiets) continue;

        if (!root && bestScore > -MATE_BOUND) {
            if (quiet) {
                // Late move pruning
                if (depth <= 8 && legal >= (3 + depth * depth) / (2 - improving)) { skipQuiets = true; continue; }
                // Futility pruning
                if (!inCheck && depth <= 8 && eval + 100 + 100 * depth <= alpha) { skipQuiets = true; continue; }
                if (depth <= 8 && !see_ge(pos, m, -60 * depth)) continue;
            } else {
                // A capture from the winning-capture stage already passed SEE >= 0, so it passes this test too.
                bool provenGood = moveScore >= SCORE_GOOD_NOISY - 1'000'000 && moveScore < SCORE_TT;
                if (depth <= 6 && !provenGood && !see_ge(pos, m, -100 * depth)) continue;
            }
        }

        // Singular extension: if the TT move is much better than every alternative,
        // search it deeper; if alternatives also beat beta, cut the whole node.
        int extension = 0;
        if (!root && m == ttMove && !excludedMove && depth >= 8 && tte.depth >= depth - 3
            && (tte.bound() & BOUND_LOWER) && std::abs(ttScore) < MATE_BOUND) {
            int sBeta = ttScore - 2 * depth;
            excluded[ply] = m;
            int s = negamax(sBeta - 1, sBeta, (depth - 1) / 2, ply, cutNode);
            excluded[ply] = NO_MOVE;
            if (stopFlag) return 0;
            // Far below the bound: the move is forced, so look two plies deeper (a few times per line at most).
            if (s < sBeta - 20 && !pvNode && doubleExts[ply] < 6) extension = 2;
            else if (s < sBeta) extension = 1;
            else if (sBeta >= beta) return sBeta;
            else if (ttScore >= beta) extension = -1;
        }

        int pc = pos.board[from_sq(m)];
        int hist = quiet ? quiet_score(m, pc, ply) : 0;
        if (!pos.make_move(m)) continue;
        tt->prefetch(pos.key);
        uint64_t nodesBefore = nodes;
        legal++;
        moveStack[ply] = m;
        pieceStack[ply] = pc;

        bool givesCheck = pos.in_check();
        doubleExts[ply + 1] = doubleExts[ply] + (extension == 2);
        int newDepth = depth - 1 + (extension != 0 ? extension : givesCheck ? 1 : 0);
        int score;

        if (legal == 1) {
            score = -negamax(-beta, -alpha, newDepth, ply + 1, pvNode ? false : !cutNode);
        } else {
            int r = 0;
            if (depth >= 3 && legal > 1 + (pvNode ? 1 : 0)) {
                if (quiet) {
                    r = LMRTable[std::min(depth, 63)][std::min(legal, MAX_MOVES - 1)];
                    r += !pvNode;
                    r -= ttPv && !pvNode;
                    r += cutNode;
                    r += !improving;
                    r -= givesCheck;
                    r -= (m == killers[ply][0] || m == killers[ply][1]);
                    r -= hist / 10000;
                } else if (moveScore < 0) {
                    r = 1;
                }
                r = std::clamp(r, 0, newDepth - 1);
            }

            score = -negamax(-alpha - 1, -alpha, newDepth - r, ply + 1, true);
            if (score > alpha && r > 0) {
                // The reduced search beat alpha. Verify at full depth, one ply deeper when it beat the
                // best score so far by a wide margin and one ply shallower when it only just did.
                int reduced = newDepth - r;
                newDepth += (score > bestScore + 40 + 2 * newDepth) - (score < bestScore + 10);
                if (newDepth > reduced) score = -negamax(-alpha - 1, -alpha, newDepth, ply + 1, !cutNode);
                // Teach the continuation history whether the verified move held up.
                if (quiet && (score <= alpha || score >= beta)) {
                    int b = std::min(150 * newDepth, 1500);
                    update_cont_hist(pc, to_sq(m), ply, score >= beta ? b : -b);
                }
            }
            if (score > alpha && score < beta)
                score = -negamax(-beta, -alpha, newDepth, ply + 1, false);
        }

        pos.unmake_move(m);
        if (stopFlag) return 0;
        if (root) rootMoveNodes[from_sq(m)][to_sq(m)] += nodes - nodesBefore;

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                alpha = score;
                bestMove = m;
                pvTable[ply][ply] = m;
                if (root) iterBest = m;
                for (int j = ply + 1; j < pvLength[ply + 1]; j++) pvTable[ply][j] = pvTable[ply + 1][j];
                pvLength[ply] = std::max(pvLength[ply + 1], ply + 1);
                if (alpha >= beta) {
                    update_history(m, quiets, quietCount, noisies, noisyCount, depth, ply);
                    break;
                }
            }
        }
        if (quiet && quietCount < 64) quiets[quietCount++] = m;
        else if (!quiet && noisyCount < 32) noisies[noisyCount++] = m;
    }

    if (legal == 0) return excludedMove ? alpha : inCheck ? -MATE + ply : 0;

    if (!excludedMove) {
        int bound = bestScore >= beta ? BOUND_LOWER : (pvNode && bestMove != NO_MOVE) ? BOUND_EXACT : BOUND_UPPER;
        tt->store(pos.key, bestMove, bestScore, rawEval, depth, bound, ply, ttPv);
    }
    return bestScore;
}

void Searcher::print_info(int depth, int score) {
    if (silent) return;
    int64_t ms = elapsed();
    uint64_t total = nodes;
    for (Searcher* h : helpers) total += h->publishedNodes.load(std::memory_order_relaxed);
    std::ostringstream ss;
    ss << "info depth " << depth << " seldepth " << seldepth << " score ";
    if (std::abs(score) >= MATE_BOUND)
        ss << "mate " << (score > 0 ? (MATE - score + 1) / 2 : -(MATE + score) / 2);
    else
        ss << "cp " << score;
    ss << " nodes " << total << " nps " << total * 1000 / std::max<int64_t>(1, ms)
       << " hashfull " << tt->hashfull() << " time " << ms << " pv";
    for (int i = 0; i < pvLength[0]; i++) ss << ' ' << move_to_uci(pvTable[0][i]);
    sync_print(ss.str());
}

SearchResult Searcher::go(const SearchLimits& limits) {
    startTime = Clock::now();
    nodes = 0;
    publishedNodes = 0;
    rootDepth = 0;
    doubleExts[0] = 0;
    setup_time(limits);
    nodeLimit = limits.nodes;

    std::vector<EngineThread> helperThreads;
    if (isMain) {
        tt->new_search(); // only the main thread ages the table
        for (Searcher* h : helpers) {
            h->pos = pos;
            h->tt = tt;
            h->stopFlag = false;
            helperThreads.emplace_back([h] {
                SearchLimits helperLimits;
                helperLimits.infinite = true;
                h->go(helperLimits);
            });
        }
    }
    for (int i = 0; i < MAX_PLY + 4; i++) {
        staticEval[i] = SCORE_NONE;
        excluded[i] = NO_MOVE;
        moveStack[i] = NO_MOVE;
        pieceStack[i] = NO_PIECE;
    }

    SearchResult result;
    MoveList list;
    generate_moves(pos, list, GEN_ALL);
    for (int i = 0; i < list.size; i++) {
        if (pos.make_move(list.moves[i])) {
            pos.unmake_move(list.moves[i]);
            result.bestMove = list.moves[i];
            break;
        }
    }

    int maxDepth = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 1) : MAX_PLY - 1;
    int score = 0;
    std::memset(rootMoveNodes, 0, sizeof(rootMoveNodes));
    Move prevBest = NO_MOVE;
    int stability = 0;
    for (rootDepth = 1; rootDepth <= maxDepth; rootDepth++) {
        seldepth = 0;
        iterBest = NO_MOVE;
        int delta = 25;
        int alpha = -INF, beta = INF;
        if (rootDepth >= 5 && std::abs(score) < 1000) {
            alpha = std::max(score - delta, -INF);
            beta = std::min(score + delta, INF);
        }
        while (true) {
            int s = negamax(alpha, beta, rootDepth, 0, false);
            if (stopFlag) break;
            if (s <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(s - delta, -INF);
            } else if (s >= beta) {
                beta = std::min(s + delta, INF);
            } else {
                score = s;
                break;
            }
            delta += delta / 2;
        }
        if (stopFlag) {
            // The unfinished iteration still counts where a root move was searched to the end and beat the
            // window: that move is at least as good as the window says, and better informed than last iteration's.
            if (iterBest != NO_MOVE) result.bestMove = iterBest;
            break;
        }

        result.bestMove = pvTable[0][0];
        result.score = score;
        result.depth = rootDepth;
        print_info(rootDepth, score);

        // Think longer while the best move keeps changing, and less when one move
        // has stayed best and takes most of the search effort.
        stability = result.bestMove == prevBest ? std::min(stability + 1, 4) : 0;
        prevBest = result.bestMove;
        double scale = 1.0;
        if (rootDepth >= 7) {
            static constexpr double StabilityScale[5] = {2.2, 1.4, 1.1, 0.9, 0.8};
            double bestFrac = double(rootMoveNodes[from_sq(result.bestMove)][to_sq(result.bestMove)])
                            / double(std::max<uint64_t>(1, nodes));
            scale = StabilityScale[stability] * (1.5 - bestFrac) * 1.35;
        }
        if (softLimit && elapsed() >= int64_t(softLimit * scale)) break;
        if (nodeLimit && nodes >= nodeLimit) break;
    }

    for (Searcher* h : helpers) h->stopFlag = true;
    for (auto& t : helperThreads) t.join();

    publishedNodes = nodes;
    result.nodes = nodes;
    return result;
}
