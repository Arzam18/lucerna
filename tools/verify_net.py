"""Compares the float model in a training checkpoint with the engine's quantised eval.

Positions are packed into the training record format and evaluated through the
trainer's own decode/forward path, so both sides see exactly the same features.

Usage: python tools/verify_net.py <engine.exe> <net.nnue> <checkpoint.pt> <fens.epd>
"""
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import KING_BUCKET_TABLE, SCALE, Net, forward_batch  # noqa: E402

PIECES = "PNBRQKpnbrqk"


def pack(fen):
    board, stm = fen.split()[:2]
    squares = {}
    sq = 56
    for ch in board:
        if ch == "/":
            sq -= 16
        elif ch.isdigit():
            sq += int(ch)
        else:
            squares[sq] = PIECES.index(ch)
            sq += 1
    rec = np.zeros(32, dtype=np.uint8)
    occ = 0
    for s in squares:
        occ |= 1 << s
    rec[:8] = np.frombuffer(occ.to_bytes(8, "little"), dtype=np.uint8)
    for i, s in enumerate(sorted(squares)):
        rec[8 + i // 2] |= squares[s] << (4 * (i & 1))
    rec[26] = 1
    rec[27] = 0 if stm == "w" else 1
    return rec


def main():
    exe, net, ckpt, epd = sys.argv[1:5]
    fens = [line.strip() for line in open(epd) if line.strip()][:40]
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Net(ck.get("hidden", 1024), ck.get("factor", False), ck.get("aux", False))
    model.load_state_dict(ck["model"])
    kb = torch.tensor(KING_BUCKET_TABLE)

    script = f"setoption name EvalFile value {net}\n"
    script += "".join(f"position fen {f}\neval\n" for f in fens) + "quit\n"
    out = subprocess.run([exe], input=script, capture_output=True, text=True).stdout
    if "failed to load" in out:
        sys.exit(f"engine could not load {net} (wrong size for this build?)")
    engine = [int(l.split()[1]) for l in out.splitlines() if l.startswith("eval ")]
    if len(engine) != len(fens):
        sys.exit(f"engine printed {len(engine)} evals for {len(fens)} positions")

    recs = torch.from_numpy(np.stack([pack(f) for f in fens]))
    with torch.no_grad():
        floats, _, _ = forward_batch(model, recs, "cpu", kb)
    worst = 0.0
    for fen, f, e in zip(fens, floats.tolist(), engine):
        f *= SCALE
        worst = max(worst, abs(f - e))
        print(f"float {f:8.1f}  engine {e:6d}  diff {f - e:6.1f}  {fen}")
    print(f"max diff {worst:.1f} cp over {len(engine)} positions")


if __name__ == "__main__":
    main()
