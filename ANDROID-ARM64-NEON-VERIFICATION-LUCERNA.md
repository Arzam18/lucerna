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
- Android engine-created threads use pthread attributes and a 4 MiB stack. Desktop retains `std::thread` via the `EngineThread` alias.
- Android NDK r27c, API 24, Bionic, ARMv8-A NEON build with 16 KiB ELF segment alignment checks.

## Local checks performed

- GCC 14 desktop build completed.
- Desktop UCI handshake passed.
- Start-position perft depth 4 returned 197,281 nodes.
- Recompiled the complete project with `__ANDROID__` defined on the host to compile the Android pthread wrapper branch.
- Android pthread-branch UCI depth-5 search completed and returned `bestmove`.
- Android pthread-branch two-thread depth-6 search completed and returned `bestmove`.
- Compiler stack-usage audit: largest recursive search frame 2,064 bytes; conservative estimate 804,992 bytes including 512 KiB allowance, against the 4 MiB configured worker stack.
- An isolated AArch64 Clang 17 probe compiled the NEON widening multiply/accumulate kernel and emitted `SMLAL` instructions for ARMv8-A SIMD.
- Workflow YAML parsed successfully.

## Not yet verified

- Full Android NDK r27c build and final Android ELF checks have not run in this environment.
- Physical Android runtime, stack watermark, and DroidFish behavior have not been tested.
- Real NNUE loading was not tested because the trained `nets/default.nnue` file was absent from the uploaded source archive.

## Network size

For `HIDDEN=768`, the current packed NNUE layout requires exactly 4,744,736 bytes:

`2 * (3072 * 768 + 768 + 8 * 2 * 768) + 4 * 8`

The Android build script rejects a present network with a different serialized size rather than embedding a mismatched file.
