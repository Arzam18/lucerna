<p align="center"><img src="docs/logo-horizontal.svg" width="420" alt="Lucerna"></p>

# Lucerna

**Website: [lucerna-chess.github.io/lucerna](https://lucerna-chess.github.io/lucerna/)** · [Downloads](https://github.com/lucerna-chess/lucerna/releases)

Lucerna is a UCI chess engine written from scratch in C++20. The name is Latin for "lamp". The
code is written for this project and the networks are trained by us. Much of the training data
comes from Leela Chess Zero; the rest is Lucerna's own self-play and rescored Lichess games
(details below).

The current version is 2.0. Windows builds are on the
[download page](https://github.com/lucerna-chess/lucerna/releases/latest), and there is a small
[website](https://lucerna-chess.github.io/lucerna/) as well.

## Lucerna 1.0

The first release came out on 27 October 2026.

The board uses bitboards with magic attacks for the sliding pieces. Moves are generated
pseudo-legally and checked for legality when they are made, and move generation is verified with
perft.

The search is a principal variation search with iterative deepening and aspiration windows:

- Pruning: null move, reverse futility, razoring, futility, late move pruning, SEE
- Reductions and extensions: late move reductions, internal iterative reductions, check
  extension, singular extensions with double and negative extensions and multi-cut
- Move ordering: hash move, MVV/LVA with capture history, killers, counter moves, butterfly
  history, one- and two-ply continuation history
- Quiescence search with SEE filtering
- Shared transposition table with Lazy SMP, and time management that adapts to how stable the
  best move is

The evaluation is a small NNUE: 768 inputs feeding a 512-wide layer for each side, a squared clipped
ReLU, and one of eight outputs chosen by the number of pieces left. It was trained from nothing.
Lucerna started with a few lines of hand-written evaluation and played games against itself at 5000
nodes per move from random balanced openings. A network was trained on those games, that network
played the next round, and so on. Each position keeps a score and the final result, and the
training target is 75% score and 25% result. The 1.0 network saw about 270 million positions:

| Source | Positions | Scores from |
|---|---|---|
| Lucerna self-play, generations 7–11 | 125 M | Lucerna |
| [Leela Chess Zero training data](https://storage.lczero.org/files/training_data/) (test80, standard chess only) | 109 M | Lc0 search value |
| [Lichess Elite Database](https://database.nikonoel.fr/) (November 2025, from the CC0 [Lichess database](https://database.lichess.org/)) | 13.6 M | Lucerna, rescored with `lucerna rescore` |

In our tests 1.0 scored 72.8% against Stash 36 (200 games at 10+0.1, one thread).

## What's new in 2.0

Lucerna 2.0 was released on 15 November 2026. In our tests it is about 180 Elo stronger than 1.0
(fixed-node matches). We estimate it at around 3500 on the CCRL scale; it has been submitted to CCRL
but is not rated yet.

Most of the gain came from the network. It is now 768 wide, and each side's king position picks one
of four input buckets (by rank, with the board mirrored when the king is on the e to h files). It was
also trained differently: several much larger networks, 3072 wide, were trained first. They never
run inside the engine; their job is to score the training positions again. The 2.0 network then
learned the average of three teachers' scores over 320 epochs, on about 1.9 billion positions from
more self-play generations (7–13), more Leela Chess Zero test80 data and Lichess Elite games.

The search gained:

- Staged move generation: the hash move is tried before any moves are generated
- A history table that also looks at whether a move escapes an attack
- A transposition table with four entries per bucket
- A flag that remembers whether a position was on the principal variation

This repository holds the 2.0 source. If you build it with the network in `nets/`, you get the same
engine as the released binaries (`bench` gives 947330 nodes). It reports itself as `Lucerna 2.0-dev`.

## Testing

We write every idea down before testing it: why we want to try it, how it will be tested and what
result would make us drop it. There have been about a hundred so far, and most of them were dropped.

A search change goes in only if it wins an SPRT match against the current version at 8+0.08
(elo0 0, elo1 5). New networks have to win games too. A lower validation loss on its own has misled
us more than once, so we no longer trust it. Speed work is only accepted when it changes nothing
else, meaning the bench node count stays the same and thousands of test positions get exactly the
same evaluation. Some changes only show up under rating conditions, so we also test with one thread,
longer time controls and a small hash table, close to how CCRL runs its games.

## Building

You need a C++20 compiler (GCC or Clang) and `make`.

```
make                      # native build for this CPU
make ARCH=x86-64-v3       # AVX2 build for distribution
make ARCH=x86-64-v2       # SSE4.2/POPCNT build
make ARCH=x86-64          # baseline build
```

For Android ARM64 (Bionic, baseline ARMv8-A NEON), install Android NDK r27c and build with:

```
make CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++" \
  ARCH=armv8-a+simd EXE=lucerna-android-arm64-neon \
  CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -DLUCERNA_HIDDEN=768 -march=armv8-a+simd" \
  LDFLAGS="-static-libstdc++ -pthread -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"
```

The Android build uses Bionic and the standard `std::thread` implementation; no custom worker-thread stack-size override is applied.
Lucerna's current NNUE uses signed 16-bit weights, so an ARM DotProd build is not provided; the
Android backend uses baseline NEON widening arithmetic. The network in `nets/` is embedded at
compile time when `nets/default.nnue` is present. If no network is present, the engine retains
its documented hand-written evaluation fallback. The training scripts are in `tools/`.

## UCI options

| Option | Default | Range | Description |
|---|---|---|---|
| Hash | 16 | 1–65536 | Transposition table size in MB |
| Threads | 1 | 1–64 | Search threads |
| Move Overhead | 30 | 0–5000 | Milliseconds reserved per move for GUI and network delays |
| EvalFile | `<embedded>` | path | Load a different network file |

There are also a few extra commands: `bench [depth]`, `d` to show the board, `eval`, and
`go perft N`.

## Data and thanks

The Leela Chess Zero training data is published under the
[Open Database License (ODbL 1.0)](http://opendatacommons.org/licenses/odbl/1.0/), with its contents
under the [Database Contents License (DbCL 1.0)](http://opendatacommons.org/licenses/dbcl/1.0/).
Thanks to the Leela Chess Zero project, Lichess, and the maintainer of the Lichess Elite Database
for making this data available.

## License and authors

Lucerna is MIT licensed, see [LICENSE](LICENSE). It is made by Tessera, who runs the project and the
testing, together with Claude (Anthropic), who wrote the engine, the training code and the tests.
