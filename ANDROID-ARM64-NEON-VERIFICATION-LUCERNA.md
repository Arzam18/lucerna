# Lucerna Android ARM64 NEON verification

## Source inspection

- Engine source version: `2.0-dev`.
- Makefile hidden width: 768.
- NNUE feature inputs: 4 king buckets x 768 features = 3,072 inputs per perspective.
- NNUE feature weights, biases, and output weights are signed int16; output biases are int32.
- `nets/default.nnue` was absent from the uploaded source archive. The build therefore preserves the engine's existing hand-written evaluation fallback unless the trained network is supplied in the repository.
- DotProd is not applicable to the current signed-int16 NNUE kernels; no DotProd build is advertised.

## Implemented

- AArch64 NEON signed-int16 accumulator add/subtract, move, delta, refresh, and cache-update loops.
- AArch64 NEON SCReLU output calculation. It reconstructs each original signed-int16 weight from the existing `lo`/`hi` split and multiplies widened int32 activations by signed int32 weights into int64 lanes. This avoids relying on the narrower `hi` bounds used by the AVX2 fast path.
- Existing AVX2 code and scalar fallback remain available.
- Android and desktop worker threads use standard `std::thread`; no custom stack-size override is applied.
- Android NDK r27c, API 24, Bionic, ARMv8-A NEON build with 16 KiB ELF segment alignment checks.

## Local checks performed

- GCC 14.2 host build completed without compiler errors.
- Clang 17 host build completed without compiler errors.
- UCI handshake passed with both host builds.
- Start-position perft depth 4 returned 197,281 nodes.
- Clang four-thread depth-10 UCI search completed and returned `bestmove`.
- Confirmed Android worker creation now uses standard `std::thread`; no explicit stack-size setting remains in the source or workflow.
- The workflow YAML parsed successfully, and `scripts/build-android-arm64.sh` passed `bash -n`.

## Not yet verified

- Full Android NDK r27c build and final Android ELF checks have not run in this environment.
- Physical Android runtime, stack watermark, and DroidFish behavior have not been tested.
- Real NNUE loading was not tested because the trained `nets/default.nnue` file was absent from the uploaded source archive.

## Network size

For `HIDDEN=768`, the current packed NNUE layout requires exactly 4,744,736 bytes:

`2 * (3072 * 768 + 768 + 8 * 2 * 768) + 4 * 8`

The Android build script rejects a present network with a different serialized size rather than embedding a mismatched file.

## Compiler compatibility follow-up

- Transposition-table slot reads and writes use `__atomic_load_n` / `__atomic_store_n` with relaxed ordering, matching the previous `std::atomic_ref` ordering.
- The 64-byte-aligned table allocation uses `posix_memalign` on POSIX platforms, including Android Bionic, and `_aligned_malloc` on Windows.
- A full Android NDK r27c build is still required to verify the final target toolchain and ELF artifact.
