#!/usr/bin/env python3
"""Conservative source/compiler stack audit for Lucerna's recursive search."""
from __future__ import annotations
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECURSIVE = ("Searcher::negamax", "Searcher::qsearch")
STACK_LIMIT = 4 * 1024 * 1024
SAFETY_FRAMES = 8


def parse_su(path: Path) -> list[tuple[str, int]]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        try:
            size = int(fields[1].strip())
        except ValueError:
            continue
        rows.append((fields[0], size))
    return rows


def audit(su: Path) -> int:
    rows = parse_su(su)
    if not rows:
        raise SystemExit(f"No stack-usage records found in {su}")
    search_frames = [size for name, size in rows if any(term in name for term in RECURSIVE)]
    if not search_frames:
        demangled = subprocess.run(
            ["c++filt", "-n", "--"], input="\n".join(n for n, _ in rows),
            text=True, capture_output=True, check=True
        ).stdout.splitlines()
        search_frames = [size for (_, size), name in zip(rows, demangled)
                         if any(term in name for term in RECURSIVE)]
    if not search_frames:
        raise SystemExit("Could not identify Searcher::negamax or Searcher::qsearch stack frames")
    max_frame = max(search_frames)
    max_ply_match = re.search(r"constexpr int MAX_PLY = (\d+)", (ROOT / "src/types.h").read_text())
    hidden_match = re.search(r"^HIDDEN \?= (\d+)\s*$", (ROOT / "Makefile").read_text(), re.MULTILINE)
    if not max_ply_match:
        raise SystemExit("Could not determine MAX_PLY from src/types.h")
    if not hidden_match:
        raise SystemExit("Could not determine default HIDDEN width from Makefile")
    max_ply = int(max_ply_match.group(1))
    hidden = int(hidden_match.group(1))
    estimate = max_frame * (max_ply + SAFETY_FRAMES) + 512 * 1024
    print(f"Largest recursive search frame: {max_frame:,} bytes")
    print(f"MAX_PLY: {max_ply}; HIDDEN: {hidden}; additional safety frames: {SAFETY_FRAMES}")
    print(f"Conservative stack estimate including 512 KiB overhead: {estimate:,} bytes")
    print(f"Android worker stack: {STACK_LIMIT:,} bytes")
    if estimate > STACK_LIMIT:
        raise SystemExit("Search stack estimate exceeds the Android 4 MiB worker stack")
    print("PASS: recursive search stack estimate fits the configured Android worker stack")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack-usage", type=Path)
    args = parser.parse_args()
    if args.stack_usage:
        return audit(args.stack_usage)
    hidden_match = re.search(r"^HIDDEN \?= (\d+)\s*$", (ROOT / "Makefile").read_text(), re.MULTILINE)
    if not hidden_match:
        raise SystemExit("Could not determine default HIDDEN width from Makefile")
    hidden = int(hidden_match.group(1))
    with tempfile.TemporaryDirectory(prefix="lucerna-stack-") as tmp:
        obj = Path(tmp) / "search.o"
        subprocess.run([
            "g++", "-std=c++20", "-O3", "-DNDEBUG", "-pthread",
            "-fstack-usage", "-Isrc", f"-DLUCERNA_HIDDEN={hidden}",
            "-c", "src/search.cpp", "-o", str(obj),
        ], cwd=ROOT, check=True)
        return audit(obj.with_suffix(".su"))


if __name__ == "__main__":
    raise SystemExit(main())
