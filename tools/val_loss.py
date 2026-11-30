"""Validation loss of a big-net checkpoint and a small-net checkpoint on held-out data.

Usage: python tools/val_loss.py <big.pt> <small.pt> <main_tools_dir> <prefix> [--n 2000000]
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as big  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("big_ckpt")
    ap.add_argument("small_ckpt")
    ap.add_argument("main_tools")
    ap.add_argument("prefix")
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--wdl", type=float, default=0.25)
    args = ap.parse_args()

    device = "cuda"
    data = big.Data([args.prefix])
    rec_all = data.sample(np.random.default_rng(123), args.n)

    ck = torch.load(args.big_ckpt, map_location=device, weights_only=False)
    bnet = big.Net(ck.get("hidden", 1024), ck.get("factor", False), ck.get("aux", False)).to(device)
    bnet.load_state_dict(ck["model"])
    kb = torch.tensor(big.KING_BUCKET_TABLE, device=device)

    small = load_module(os.path.join(args.main_tools, "train.py"), "small_train")
    sk = torch.load(args.small_ckpt, map_location=device, weights_only=False)
    snet = small.Net(sk["model"]["ft.weight"].shape[0]).to(device)
    snet.load_state_dict(sk["model"])

    tot_b = tot_s = 0.0
    batches = 0
    with torch.no_grad():
        for i in range(0, args.n, 16384):
            rec = torch.from_numpy(rec_all[i:i + 16384]).to(device)
            out_b, score, result = big.forward_batch(bnet, rec, device, kb)
            if out_b.dim() == 2:
                out_b = out_b[:, 0]   # main head only
            target = (1 - args.wdl) * torch.sigmoid(score / big.SCALE) + args.wdl * result
            tot_b += torch.mean((torch.sigmoid(out_b) - target) ** 2).item()
            us, them, bucket, s2, r2 = small.decode(rec, device)
            out_s = snet(us, them, bucket).squeeze(1)
            tot_s += torch.mean((torch.sigmoid(out_s) - target) ** 2).item()
            batches += 1
    print(f"held-out positions: {args.n:,} from {args.prefix}")
    print(f"big   validation loss: {tot_b / batches:.6f}")
    print(f"small validation loss: {tot_s / batches:.6f}")


if __name__ == "__main__":
    main()
