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

## Development history

- **21 Oct 2026** – Project started. Tessera sets the direction and runs the tests; Claude
  (Anthropic) writes the code. The first version uses a small hand-written evaluation.
- **Oct 2026** – Self-play generations: each network plays games at 5000 nodes per move, and the
  next network is trained on them. Leela Chess Zero data and rescored Lichess Elite games are added.
- **27 Oct 2026** – **Lucerna 1.0**: (768 → 512) × 2 network. 72.8 % against Stash 36 in our
  tests (200 games, 10+0.1).
- **Nov 2026** – Staged move generation, 4-entry transposition-table buckets, threat-aware move
  ordering; king-bucketed networks trained from 3072-wide teacher networks.
- **15 Nov 2026** – **Lucerna 2.0**: 768-wide network with 4 king buckets, about +180 Elo over 1.0
  in our tests (fixed nodes).
- **Late Nov 2026** – A disk accident erased the working folder (data, notes, teacher networks).
  The 2.0 source and network were recovered; the training pipeline is being rebuilt.
- **Dec 2026** – Work on Lucerna 3.0.

## How we test

Nothing goes into Lucerna because it looks good on paper.

- **Every idea is written down first.** It gets a number, the reason for trying it, the test that
  will decide it and the result that would kill it, all before the test runs. About 100 ideas so
  far; most were rejected, and the failures are recorded as carefully as the successes.
- **Search changes must win games.** A change is merged only after an SPRT match against the
  current version (8+0.08, elo0 = 0, elo1 = 5, pentanomial statistics). "No worse" is not enough.
- **Networks are judged by games, not by loss.** A lower validation loss has often meant nothing at
  the board, so every network plays a match (fixed nodes and real time controls) against the
  current one. Validation positions are never used for training.
- **Speed changes must change nothing else.** An optimisation is accepted only if the `bench` node
  count is identical and the evaluation of thousands of test positions matches bit for bit.
- **Move generation is checked with perft** against known node counts.
- **We test under rating conditions.** One thread, long time controls and a small, full hash table,
  as in CCRL games, because some changes only show their effect there.
- **Releases are reproducible.** Building this source with the network in `nets/` gives the same
  `bench` (947330 nodes) as the released 2.0 binaries.
- **Clean data.** No Stockfish networks or Stockfish evaluations are used for training; outside
  data is used under its licence (Leela Chess Zero data under ODbL).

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

## License

MIT, see [LICENSE](LICENSE).

## Authors

- Tessera: project owner, direction and testing
- Claude (Anthropic): co-author, wrote the engine, training pipeline and tests
