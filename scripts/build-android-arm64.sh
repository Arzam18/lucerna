#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${ANDROID_NDK_HOME:?ANDROID_NDK_HOME must point to Android NDK r27c}"
ANDROID_API="${ANDROID_API:-24}"
HIDDEN="${HIDDEN:-768}"
OUT="${1:-dist/lucerna-android-arm64-neon}"
TOOLCHAIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
CXX="$TOOLCHAIN/aarch64-linux-android${ANDROID_API}-clang++"

if [[ ! -x "$CXX" ]]; then
  echo "Android C++ compiler not found: $CXX" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -DLUCERNA_HIDDEN=${HIDDEN} -march=armv8-a+simd"
LDFLAGS="-static-libstdc++ -pthread -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"

args=("CXX=$CXX" "ARCH=armv8-a+simd" "HIDDEN=$HIDDEN" "EXE=$OUT" "CXXFLAGS=$CXXFLAGS" "LDFLAGS=$LDFLAGS")
if [[ -s nets/default.nnue ]]; then
  expected_bytes=$((2 * (3072 * HIDDEN + HIDDEN + 8 * 2 * HIDDEN) + 4 * 8))
  actual_bytes="$(stat -c '%s' nets/default.nnue)"
  if [[ "$actual_bytes" != "$expected_bytes" ]]; then
    echo "nets/default.nnue has $actual_bytes bytes; HIDDEN=$HIDDEN requires exactly $expected_bytes bytes" >&2
    exit 1
  fi
  echo "Embedding nets/default.nnue ($actual_bytes bytes)"
  args+=("EVALFILE=nets/default.nnue")
else
  echo '::warning::nets/default.nnue is absent; building with Lucerna hand-written evaluation fallback.'
  args+=("EVALFILE=")
fi

make -B -j2 "${args[@]}" "$OUT"
test -s "$OUT"
echo "Built Android ARM64 NEON engine: $OUT"
