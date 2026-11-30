<p align="center"><img src="docs/logo-horizontal.svg" width="420" alt="Lucerna"></p>

# Lucerna

Lucerna (Latin for "lamp") is a UCI chess engine written from scratch in C++20.
All code and every network are original. The networks were trained on Lucerna's own
self-play games, on positions from human games that Lucerna scored itself, and on the
open Leela Chess Zero training data (see [Training data](#training-data)).

### ⬇ [Download Lucerna 2.0](https://github.com/lucerna-chess/lucerna/releases/latest) · 🌐 [Website](https://lucerna-chess.github.io/lucerna/)

Lucerna 2.0 is the current version (released 15 Nov 2026). All releases: https://github.com/lucerna-chess/lucerna/releases

This branch holds the 2.0 source. Built with the network in `nets/` it reproduces the released
2.0 binaries exactly (`bench` = 947330 nodes); the engine reports itself as `Lucerna 2.0-dev`.

## The story

*Lucerna* is Latin for "lamp". The logo is a pawn standing in that lamp's light, and the shadow
it throws on the wall is a king's. Every engine starts as a pawn.

Lucerna began in October 2026 with one person who does not write code and one AI that does.
Tessera chose the direction, ran the tests and kept asking "can it be stronger?"; Claude wrote
the engine, the trainer and the test tools.

The first Lucerna knew almost nothing about chess: a few lines of hand-written evaluation. It
played thousands of games against itself, a network learned from those games, the new network
played the next generation of games, and so on. Six days later, Lucerna 1.0 was released, and in
its first match against an established engine (Stash 36) it scored 72.8%.

Between 1.0 and 2.0 more than ninety ideas were written down, numbered and tested. An idea was
kept only if it won its match, and most did not. The ones that survived became Lucerna 2.0: a
larger network taught by much larger "teacher" networks, a faster and smarter search, and about
+180 Elo over 1.0 in our own tests.

Then, at the end of November, a disk accident wiped the working folder: notes, training data and
the teacher networks. The source of 2.0 was found again in an old download, the network was cut
out of the released program, and the lost lab notes were pieced back together from old work logs.
The lamp is lit again, and work on Lucerna 3.0 has begun.

## Ideas from the lab notebook

Every idea got a number, a reason, a test decided in advance, and a result. A few of the 96 so far:

**Kept**
- **Teachers and students.** Large 3072-wide networks that never run in the engine are trained
  first; they rescore the training positions, and the small engine network learns from them.
  The first student taught this way gained about +21 Elo over the same network trained directly.
- **Three teachers, one label.** The 2.0 training positions carry the average of three teachers'
  scores, so their separate mistakes partly cancel.
- **A one-multiply output layer, exactly.** The squared activation `v²` (up to 65025) does not fit
  a signed 16-bit lane, so the usual code splits each weight in two and multiplies twice. Storing
  `v² − 32768` instead fits, and adding back `32768 × Σw` makes the result exact: the same evals
  bit for bit, about 7 % faster.
- **Testing under rating conditions.** A transposition-table change that looked neutral in normal
  tests scored +24 Elo once the hash table was put under the pressure of long rating games.

**Learned (not kept yet)**
- **"Who attacks whom" as network input.** Designed here as *relation inputs*, and later found to
  be the same idea as the threat inputs used by today's top engines. At equal search effort it was
  worth about +100 Elo, but the extra updates made the engine a third slower, which ate the gain at
  short time controls. Making it cheap is one of the big goals for 3.0.
- **Lower loss is not more strength.** Several networks with a clearly better held-out loss played
  no better; tactical inputs were worth about four times what their loss gain predicted. Every
  network is now judged by games.
- **Search noise.** Breaking ties between equal moves in a different order moves a depth-9 score by
  about 45 centipawns on average: the search is far noisier than the eval differences we train for.

## Features

**Board and move generation**
- Bitboards with magic sliding-piece attacks
- Pseudo-legal generation with legality checked on make, verified by perft

**Search**
- Principal variation search inside iterative deepening, with aspiration windows
- Shared transposition table (lockless, xor-verified) and Lazy SMP for multiple threads
- Pruning: null move, reverse futility, razoring, late move pruning, futility, SEE pruning
- Late move reductions, internal iterative reductions, check extension
- Singular extensions with double and negative extensions and multi-cut
- Staged move generation (TT move first, then captures and quiets generated on demand)
- Move ordering: MVV/LVA with capture history, threat-aware butterfly history (moves that escape
  an attack are ranked up) and 1-/2-ply continuation history
- Transposition table with 4 entries per bucket and a PV flag (ttPv)
- Quiescence search with SEE filtering
- Time management that adapts to best-move stability and node distribution

**Evaluation**
- NNUE: 4 king buckets (by the own king's rank, mirrored for files e–h) × 768 inputs → 768 hidden,
  × 2 perspectives, SCReLU activation, 8 output buckets chosen by piece count
- Incrementally updated, lazily computed accumulators; AVX2 output layer
- The network is embedded in the binary

## Building

Requires a C++20 compiler (GCC or Clang) and `make`.

```
make                      # native build for this CPU
make ARCH=x86-64-v3       # AVX2 build for distribution
make ARCH=x86-64-v2       # SSE4.2/POPCNT build
make ARCH=x86-64          # baseline build
```

The network in `nets/` is embedded at compile time. If the build fails while
linking statically on Linux, use `make LDFLAGS=`.

## UCI options

| Option | Default | Range | Description |
|---|---|---|---|
| Hash | 16 | 1–65536 | Transposition table size in MB |
| Threads | 1 | 1–64 | Search threads |
| Move Overhead | 30 | 0–5000 | Milliseconds reserved per move for GUI and network delays |
| EvalFile | `<embedded>` | path | Load a different network file |

Extra commands: `bench [depth]`, `d` (show board), `eval`, `go perft N`.

## How the network was trained

1. Self-play games at 5000 nodes per move from randomised, balanced openings. The first
   generation started from a simple hand-written evaluation; every later generation
   played with the previous network.
2. Each position stores a score and the game result. The training target is 75% of the
   sigmoid of the score and 25% of the result. Positions in check and positions whose
   best move is a capture or promotion are skipped.
3. A network is trained (PyTorch, cosine learning rate) and kept only if it beats the
   previous best in a match. Tools for data generation, conversion, training and testing
   are in `tools/`.
4. From 2.0 on, large 3072-wide "teacher" networks (`tools/teacher.py`) are trained first and
   relabel the training positions; the 2.0 network (768 hidden, 320 epochs)
   learns the average of three teachers' scores.

## Training data

The 2.0 network (`nets/default.nnue`) was trained on the same kinds of data, extended with later
self-play generations (7–13) and more Leela Chess Zero test80 files, about 1.9 billion positions in
all, scored by the teachers. The 1.0 network (80 epochs) was trained on about 270 million positions:

| Source | Positions | Scores from |
|---|---|---|
| Lucerna self-play, generations 7–11 | 125 M | Lucerna |
| [Leela Chess Zero training data](https://storage.lczero.org/files/training_data/) (test80, standard-chess games only) | 109 M | Lc0 search value |
| [Lichess Elite Database](https://database.nikonoel.fr/) (November 2025, from the CC0 [Lichess database](https://database.lichess.org/)) | 13.6 M | Lucerna, rescored with `lucerna rescore` |

The Leela Chess Zero training data is made available under the
[Open Database License (ODbL 1.0)](http://opendatacommons.org/licenses/odbl/1.0/), with its
contents under the [Database Contents License (DbCL 1.0)](http://opendatacommons.org/licenses/dbcl/1.0/).
Thank you to the Leela Chess Zero project, Lichess, and the maintainer of the Lichess Elite
Database for publishing this data.

## Testing

Search changes are accepted only after an SPRT test (cutechess-cli, 8+0.08,
elo0=0, elo1=5) against the current version.

## License

MIT, see [LICENSE](LICENSE).

## Authors

- Tessera: project owner, direction and testing
- Claude (Anthropic): co-author, wrote the engine, training pipeline and tests
