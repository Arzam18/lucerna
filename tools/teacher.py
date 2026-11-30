"""Trains a large "teacher" net on the GPU (plan B of logs/big_idea.md). It never runs in the engine, so it
can be as wide and deep as the GPU allows; its only job is to label positions for the 512-wide student.

Architecture: (4 king buckets x 768, factorised) -> HIDDEN x 2 perspectives -> SCReLU -> 32 -> 32 -> 8 output
buckets, all in float. Same records, features and target as tools/train.py.

  python tools/teacher.py --data PREFIX ... --out nets/teacher1 [--hidden 2048 --epochs 120]
  python tools/teacher.py --eval nets/teacher1.pt --data PREFIX    # held-out loss only
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402


class Teacher(torch.nn.Module):
    def __init__(self, hidden, l1=32, l2=32):
        super().__init__()
        self.ft = torch.nn.EmbeddingBag(T.INPUTS, hidden, mode="sum")
        self.factor = torch.nn.EmbeddingBag(768, hidden, mode="sum")
        self.ft_bias = torch.nn.Parameter(torch.zeros(hidden))
        self.l1 = torch.nn.Linear(2 * hidden, l1)
        self.l2 = torch.nn.Linear(l1, l2)
        self.out = torch.nn.Linear(l2, T.BUCKETS)
        with torch.no_grad():
            self.ft.weight.uniform_(-0.05, 0.05)
            self.factor.weight.zero_()

    def forward(self, us_idx, us_off, them_idx, them_off, bucket):
        def side(idx, off):
            return torch.clamp(self.ft(idx, off) + self.factor(idx % 768, off) + self.ft_bias, 0, 1) ** 2
        h = torch.cat([side(us_idx, us_off), side(them_idx, them_off)], dim=1)
        h = torch.clamp(self.l1(h), 0, 1)
        h = torch.clamp(self.l2(h), 0, 1)
        return self.out(h).gather(1, bucket.unsqueeze(1))


def held_out_loss(model, prefix, n, wdl, device):
    data = T.Data([prefix])
    rec_all = data.sample(np.random.default_rng(123), n)
    kb = torch.tensor(T.KING_BUCKET_TABLE, device=device)
    total, batches = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, n, 16384):
            rec = torch.from_numpy(rec_all[i:i + 16384]).to(device)
            out, score, result = T.forward_batch(model, rec, device, kb)
            target = (1 - wdl) * torch.sigmoid(score / T.SCALE) + wdl * result
            total += torch.mean((torch.sigmoid(out) - target) ** 2).item()
            batches += 1
    model.train()
    return total / batches


def label(model, prefix, out_prefix, device, chunk=65536):
    """Copies every <prefix>_*.bin to <out_prefix>_*.bin with the score replaced by the teacher's value.
    The teacher already blends in the game result (its --wdl), so train the student on these with --wdl 0."""
    import glob
    kb = torch.tensor(T.KING_BUCKET_TABLE, device=device)
    model.eval()
    for i, f in enumerate(sorted(glob.glob(prefix + "_*.bin"))):
        src = np.memmap(f, dtype=np.uint8, mode="r").reshape(-1, T.RECORD)
        dst = np.empty_like(src)
        with torch.no_grad():
            for a in range(0, len(src), chunk):
                rec = torch.from_numpy(np.array(src[a:a + chunk])).to(device)
                out, _, _ = T.forward_batch(model, rec, device, kb)
                score = (out.float() * T.SCALE).round().clamp(-32000, 32000).int()
                score = torch.where(rec[:, 27].bool(), -score, score).cpu().numpy()  # back to white's view
                part = np.array(src[a:a + chunk])
                part[:, 24] = (score & 0xFF).astype(np.uint8)
                part[:, 25] = ((score >> 8) & 0xFF).astype(np.uint8)
                dst[a:a + chunk] = part
        dst.tofile(f"{out_prefix}_{i}.bin")
        print(f"labelled {f}: {len(src):,} positions", flush=True)


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = Teacher(ck["hidden"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--eval", help="only print the held-out loss of this checkpoint on --data")
    ap.add_argument("--label", help="relabel every --data prefix with this checkpoint into data/tl_<name>_*.bin")
    ap.add_argument("--label-tag", default="tl", help="output prefix tag for --label (data/<tag>_<name>)")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--epoch-size", type=int, default=25_000_000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wdl", type=float, default=0.25)
    ap.add_argument("--holdout", default="data/lc0/t80_20250801",
                    help="prefix scored after every 10 epochs (must not be in --data)")
    ap.add_argument("--holdout-n", type=int, default=1_000_000)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fresh optimizer and schedule)")
    ap.add_argument("--chunk", type=int, default=1,
                    help="sample runs of this many consecutive records (much faster when the data does not fit in RAM)")
    args = ap.parse_args()
    device = "cuda"

    if args.label:
        model, _ = load(args.label, device)
        for p in args.data:
            label(model, p, p.replace("data/", "data/" + args.label_tag + "_", 1), device)
        return
    if args.eval:
        model, _ = load(args.eval, device)
        print(f"held-out loss on {args.data[0]}: {held_out_loss(model, args.data[0], args.holdout_n, args.wdl, device):.6f}")
        return

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = T.Data(args.data)
    kb = torch.tensor(T.KING_BUCKET_TABLE, device=device)
    model = Teacher(args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    start = 1
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=False)["model"])
        rng = np.random.default_rng(12345)  # other batches than the run that made the checkpoint
    if args.resume:
        ck = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1
        rng = np.random.default_rng(start)
    steps = max(1, args.epoch_size // args.batch)

    for epoch in range(start, args.epochs + 1):
        lr = args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / args.epochs)))
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        total, seen = 0.0, 0
        for step in range(steps):
            rec = torch.from_numpy(data.sample(rng, args.batch, chunk=args.chunk)).to(device, non_blocking=True)
            out, score, result = T.forward_batch(model, rec, device, kb)
            target = (1 - args.wdl) * torch.sigmoid(score / T.SCALE) + args.wdl * result
            loss = torch.mean((torch.sigmoid(out) - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 64 == 0:
                total += loss.item()
                seen += 1
        dt = time.time() - t0
        line = (f"epoch {epoch}/{args.epochs} loss {total / max(1, seen):.6f} lr {lr:.6f} "
                f"{steps * args.batch / dt:,.0f} pos/s {dt:.0f}s")
        if epoch % 10 == 0 or epoch == args.epochs:
            line += f" held-out {held_out_loss(model, args.holdout, args.holdout_n, args.wdl, device):.6f}"
        print(line, flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "hidden": args.hidden}, args.out + ".pt")


if __name__ == "__main__":
    main()
