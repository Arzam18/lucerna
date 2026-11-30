"""Trains a Lucerna NNUE with king buckets on self-play data.

Architecture: (4 king buckets x 768 -> HIDDEN) x 2 perspectives -> SCReLU -> 8 output buckets.
Each perspective mirrors the board horizontally when its own king is on files e-h,
then picks one of 4 input buckets from where that king stands (see KING_BUCKETS).
The output bucket is chosen by piece count: min((pieces - 2) // 4, 7).

Usage:
  python tools/train.py --data data/gen1 data/gen2 ... --out nets/big1 [--epochs 30] [--hidden 1024]

--data takes one or more prefixes; every <prefix>_*.bin file is used. Files are
memory-mapped and sampled on demand, so RAM use stays small however much data
there is. A quantised net is written after every epoch as <out>-e<N>.nnue,
plus <out>.pt for resuming.
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import torch

QA = 255
QB = 1024
SCALE = 400
RECORD = 32
BUCKETS = 8          # output buckets
KING_BUCKETS = 4     # input buckets
INPUTS = 768 * KING_BUCKETS

# Bucket of the perspective's own king, indexed by its square (a1 = 0) after the
# board was flipped to the perspective's side and mirrored onto files a-d.
_KB_LEFT = [
    [0, 0, 0, 0],   # rank 1
    [1, 1, 1, 1],   # rank 2
    [2, 2, 2, 2],   # rank 3
    [2, 2, 2, 2],   # rank 4
    [3, 3, 3, 3],   # rank 5
    [3, 3, 3, 3],   # rank 6
    [3, 3, 3, 3],   # rank 7
    [3, 3, 3, 3],   # rank 8
]
KING_BUCKET_TABLE = [_KB_LEFT[sq // 8][min(sq % 8, 7 - sq % 8)] for sq in range(64)]

# Finer layouts for --king-buckets (same mirroring; columns are files a-d).
_KB_LAYOUTS = {
    4: _KB_LEFT,
    8: [[0, 0, 1, 2], [3, 3, 4, 4], [5, 5, 5, 5], [6, 6, 6, 6]] + [[7, 7, 7, 7]] * 4,
    16: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 8, 9, 9], [10, 10, 11, 11], [12, 12, 12, 12], [13, 13, 13, 13],
         [14, 14, 15, 15], [14, 14, 15, 15]],
}


def set_layout(king_buckets, out_buckets):
    """Switches the module to another king-bucket layout and output-bucket count (training sweeps)."""
    global KING_BUCKETS, INPUTS, KING_BUCKET_TABLE, BUCKETS
    rows = _KB_LAYOUTS[king_buckets]
    KING_BUCKETS, INPUTS, BUCKETS = king_buckets, 768 * king_buckets, out_buckets
    KING_BUCKET_TABLE = [rows[sq // 8][min(sq % 8, 7 - sq % 8)] for sq in range(64)]


class Net(torch.nn.Module):
    def __init__(self, hidden, factor=False, aux=False, layers=(), pairwise=False):
        super().__init__()
        self.layers, self.pairwise = tuple(layers), pairwise
        width = hidden if pairwise else 2 * hidden  # input width of the first layer after the accumulator
        # Optional second output layer trained only on the --aux-data sources; never exported.
        self.aux_out = torch.nn.Linear(2 * hidden, BUCKETS) if aux else None
        self.ft = torch.nn.EmbeddingBag(INPUTS, hidden, mode="sum")
        # Optional factoriser: one 768-row table shared by every king bucket, so the common
        # piece-square picture learns from all positions and the buckets only learn corrections.
        # It is folded into each bucket's rows on export, so the .nnue layout does not change.
        self.factor = torch.nn.EmbeddingBag(768, hidden, mode="sum") if factor else None
        self.ft_bias = torch.nn.Parameter(torch.zeros(hidden))
        # Hidden layers come in one stack per output bucket; with none, out is the old single layer.
        self.hidden_layers = torch.nn.ModuleList()
        for n in self.layers:
            self.hidden_layers.append(torch.nn.Linear(width, n * BUCKETS))
            width = n
        self.out = torch.nn.Linear(width, BUCKETS)
        with torch.no_grad():
            self.ft.weight.uniform_(-0.05, 0.05)
            if self.factor is not None:
                self.factor.weight.zero_()

    def features(self, idx, off):
        x = self.ft(idx, off)
        if self.factor is not None:
            x = x + self.factor(idx % 768, off)
        return x

    def folded_ft(self):
        w = self.ft.weight
        if self.factor is not None:
            w = w + self.factor.weight.repeat(KING_BUCKETS, 1)
        return w

    def activate(self, x):
        if not self.pairwise:
            return torch.clamp(x, 0, 1) ** 2
        x = torch.clamp(x, 0, 1)
        half = x.shape[1] // 2
        return x[:, :half] * x[:, half:]

    def forward(self, us_idx, us_off, them_idx, them_off, bucket):
        a = self.activate(self.features(us_idx, us_off) + self.ft_bias)
        b = self.activate(self.features(them_idx, them_off) + self.ft_bias)
        h = torch.cat([a, b], dim=1)
        for layer, n in zip(self.hidden_layers, self.layers):
            y = layer(h).view(h.shape[0], BUCKETS, n)
            h = torch.clamp(y.gather(1, bucket.view(-1, 1, 1).expand(-1, 1, n)).squeeze(1), 0, 1)
        main = self.out(h).gather(1, bucket.unsqueeze(1))
        if self.aux_out is None:
            return main
        return torch.cat([main, self.aux_out(h).gather(1, bucket.unsqueeze(1))], dim=1)

    def clip(self):
        # Keeps weights inside the range the int16 quantisation can represent.
        with torch.no_grad():
            # with a factoriser both parts stay within +-0.99 so their sum fits the int16 range
            lim = 0.99 if self.factor is not None else 1.98
            self.ft.weight.clamp_(-lim, lim)
            if self.factor is not None:
                self.factor.weight.clamp_(-lim, lim)
            self.out.weight.clamp_(-1.98, 1.98)
            for layer in self.hidden_layers:
                layer.weight.clamp_(-1.98, 1.98)  # int8 range at scale 64
            if self.aux_out is not None:
                self.aux_out.weight.clamp_(-1.98, 1.98)


class Data:
    """Memory-mapped view over all <prefix>_*.bin files."""

    def __init__(self, prefixes):
        files, srcs = [], []
        for i, p in enumerate(prefixes):
            found = sorted(glob.glob(p + "_*.bin"))
            files += found
            srcs += [i] * len(found)
        if not files:
            raise SystemExit(f"no data files for {prefixes}")
        self.maps, counts, self.src = [], [], []
        for f, i in zip(files, srcs):
            n = os.path.getsize(f) // RECORD
            if n:
                self.maps.append(np.memmap(f, dtype=np.uint8, mode="r", shape=(n, RECORD)))
                counts.append(n)
                self.src.append(i)
        self.src = np.array(self.src)
        self.ends = np.cumsum(counts)
        self.total = int(self.ends[-1])
        print(f"using {self.total:,} positions from {len(self.maps)} files (memory-mapped)")

    def sample(self, rng, n, with_source=False, chunk=1):
        """n random records; with_source also returns each record's index in the prefix list.
        chunk > 1 takes runs of that many consecutive records instead of single ones: far fewer page faults when the
        data is larger than RAM (records next to each other come from the same game)."""
        if chunk > 1:
            starts = rng.integers(0, self.total - chunk, n // chunk)
            idx = np.sort((starts[:, None] + np.arange(chunk)).reshape(-1))
            n = len(idx)
        else:
            idx = np.sort(rng.integers(0, self.total, n))
        which = np.searchsorted(self.ends, idx, side="right")
        out = np.empty((n, RECORD), dtype=np.uint8)
        src = np.empty(n, dtype=np.int64)
        start = 0
        for f in np.unique(which):
            sel = which == f
            local = idx[sel] - (self.ends[f - 1] if f else 0)
            cnt = int(sel.sum())
            out[start:start + cnt] = self.maps[f][local]
            src[start:start + cnt] = self.src[f]
            start += cnt
        return (out, src) if with_source else out


def decode(rec, device, kb_table):
    """rec: uint8 tensor (B, 32) -> sparse features for both perspectives, bucket, score, result."""
    B = rec.shape[0]
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    bits = ((rec[:, :8, None] >> shifts) & 1).reshape(B, 64).bool()
    pcs = rec[:, 8:24]
    nib = torch.stack([pcs & 15, pcs >> 4], dim=2).reshape(B, 32).long()
    order = (torch.cumsum(bits.long(), dim=1) - 1).clamp(0, 31)
    piece = torch.where(bits, torch.gather(nib, 1, order), torch.full_like(order, -1))

    wk = (piece == 5).long().argmax(dim=1)        # white king square
    bk = (piece == 11).long().argmax(dim=1)       # black king square
    rk_w, rk_b = wk, bk ^ 56                      # kings seen from their own side
    mir_w = ((rk_w & 7) >= 4).long() * 7
    mir_b = ((rk_b & 7) >= 4).long() * 7
    bucket_w = kb_table[rk_w]
    bucket_b = kb_table[rk_b]

    b_idx, sq = bits.nonzero(as_tuple=True)       # row-major, so grouped by board
    p = piece[b_idx, sq]
    color, ptype = p // 6, p % 6
    f_w = bucket_w[b_idx] * 768 + color * 384 + ptype * 64 + (sq ^ mir_w[b_idx])
    f_b = bucket_b[b_idx] * 768 + (1 - color) * 384 + ptype * 64 + ((sq ^ 56) ^ mir_b[b_idx])
    counts = bits.sum(dim=1)
    offsets = torch.cumsum(counts, dim=0) - counts

    score = (rec[:, 24].int() | (rec[:, 25].int() << 8))
    score = torch.where(score >= 32768, score - 65536, score).float()
    result = rec[:, 26].float() / 2.0
    stm_black = rec[:, 27].bool()
    score = torch.where(stm_black, -score, score)
    result = torch.where(stm_black, 1.0 - result, result)
    bucket = ((counts - 2) // (4 if BUCKETS == 8 else 2)).clamp(0, BUCKETS - 1)
    return f_w, f_b, offsets, stm_black, bucket, score, result


def forward_batch(model, rec, device, kb_table):
    f_w, f_b, off, stm_black, bucket, score, result = decode(rec, device, kb_table)
    # Side to move first: per feature, take the perspective of the board's side to move.
    counts = torch.diff(off, append=torch.tensor([f_w.numel()], device=device))
    black_feat = torch.repeat_interleave(stm_black, counts)
    us = torch.where(black_feat, f_b, f_w)
    them = torch.where(black_feat, f_w, f_b)
    return model(us, off, them, off, bucket).squeeze(1), score, result


def held_out(model, prefix, n, wdl, device, kb_table):
    """Mean MSE of the net against (1 - wdl) * sigmoid(score / 400) + wdl * result on n positions of prefix."""
    rec_all = Data([prefix]).sample(np.random.default_rng(123), n)
    total, batches = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, n, 16384):
            rec = torch.from_numpy(rec_all[i:i + 16384]).to(device)
            out, score, result = forward_batch(model, rec, device, kb_table)
            if out.dim() == 2:
                out = out[:, 0]
            target = (1 - wdl) * torch.sigmoid(score / SCALE) + wdl * result
            total += torch.mean((torch.sigmoid(out) - target) ** 2).item()
            batches += 1
    model.train()
    return total / batches


def save_quantised(model, path):
    ft_w = model.folded_ft().detach().cpu().numpy()        # (INPUTS, hidden)
    ft_b = model.ft_bias.detach().cpu().numpy()
    out_w = model.out.weight.detach().cpu().numpy().reshape(-1)  # [bucket][2 * hidden]
    out_b = model.out.bias.detach().cpu().numpy()
    parts = [
        np.round(ft_w * QA).astype(np.int16).reshape(-1),
        np.round(ft_b * QA).astype(np.int16),
        np.round(out_w * QB).astype(np.int16),
        np.round(out_b * QA * QB).astype(np.int32),
    ]
    with open(path, "wb") as f:
        for p in parts:
            f.write(p.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--factor", action="store_true", help="train with a shared king-bucket factoriser")
    ap.add_argument("--score-mult", nargs="*", default=[], metavar="PREFIX=X",
                    help="multiply the stored scores of one --data prefix by X (label scale correction)")
    ap.add_argument("--aux-data", nargs="*", default=[], metavar="PREFIX",
                    help="--data prefixes whose labels train a separate auxiliary head instead of the main one")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--epoch-size", type=int, default=50_000_000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wdl", type=float, default=0.25, help="weight of game result in the target")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fresh optimizer and schedule)")
    ap.add_argument("--king-buckets", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--out-buckets", type=int, default=8, choices=[8, 16])
    ap.add_argument("--layers", default="", help="hidden layer sizes after the accumulator, e.g. 16,32")
    ap.add_argument("--pairwise", action="store_true", help="multiply the two halves of each accumulator")
    ap.add_argument("--focal", type=float, default=0.0,
                    help="weight samples by (4 t (1 - t)) ** focal, t = target, to favour balanced positions")
    ap.add_argument("--holdout", nargs="*", default=[], metavar="PREFIX[:WDL]",
                    help="after training, print the loss on 2M positions of each prefix (target wdl, default 0.25)")
    ap.add_argument("--sweep-log", default=None, help="append one result line here after training")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x]
    if args.king_buckets != 4 or args.out_buckets != 8:
        set_layout(args.king_buckets, args.out_buckets)
    no_export = bool(layers) or args.pairwise or args.king_buckets != 4 or args.out_buckets != 8

    device = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = Data(args.data)
    kb_table = torch.tensor(KING_BUCKET_TABLE, device=device)

    model = Net(args.hidden, args.factor, bool(args.aux_data), layers, args.pairwise).to(device)
    mult = torch.ones(len(args.data), device=device)
    for item in args.score_mult:
        prefix, x = item.rsplit("=", 1)
        mult[args.data.index(prefix)] = float(x)
    is_aux = torch.zeros(len(args.data), dtype=torch.bool, device=device)
    for prefix in args.aux_data:
        is_aux[args.data.index(prefix)] = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    start_epoch = 1
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=False)["model"])
    if args.resume:
        ck = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        rng = np.random.default_rng(start_epoch)  # do not replay the batches of the first run

    steps = max(1, args.epoch_size // args.batch)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        lr = args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / args.epochs)))
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        total, seen = 0.0, 0
        for step in range(steps):
            rec, src = data.sample(rng, args.batch, with_source=True)
            rec = torch.from_numpy(rec).to(device, non_blocking=True)
            src = torch.from_numpy(src).to(device)
            out, score, result = forward_batch(model, rec, device, kb_table)
            score = score * mult[src]
            target = (1 - args.wdl) * torch.sigmoid(score / SCALE) + args.wdl * result
            if model.aux_out is None and args.focal:
                w = (4 * target * (1 - target)).clamp_min(1e-3) ** args.focal
                loss = torch.sum(w * (torch.sigmoid(out) - target) ** 2) / torch.sum(w)
            elif model.aux_out is None:
                loss = torch.mean((torch.sigmoid(out) - target) ** 2)
            else:
                # each sample trains the head of its own source; the feature transformer learns from both
                aux = is_aux[src]
                pred = torch.where(aux, out[:, 1], out[:, 0])
                loss = torch.mean((torch.sigmoid(pred) - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.clip()
            if step % 64 == 0:
                total += loss.item()
                seen += 1
        dt = time.time() - t0
        print(f"epoch {epoch}/{args.epochs} loss {total / max(1, seen):.6f} lr {lr:.6f} "
              f"{steps * args.batch / dt:,.0f} pos/s {dt:.0f}s", flush=True)
        if not no_export:  # the engine only reads the single-layer, 4-bucket format
            save_quantised(model, f"{args.out}-e{epoch}.nnue")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "hidden": args.hidden, "factor": args.factor, "aux": bool(args.aux_data),
                    "layers": layers, "pairwise": args.pairwise, "king_buckets": args.king_buckets,
                    "out_buckets": args.out_buckets}, args.out + ".pt")

    results = []
    for item in args.holdout:
        prefix, _, w = item.partition(":")
        loss = held_out(model, prefix, 2_000_000, float(w) if w else 0.25, device, kb_table)
        results.append(f"{prefix}{':' + w if w else ''} {loss:.6f}")
        print(f"held-out {results[-1]}", flush=True)
    if args.sweep_log:
        with open(args.sweep_log, "a", encoding="utf8") as f:
            f.write(f"- {time.strftime('%m-%d %H:%M')} {os.path.basename(args.out)}: hidden {args.hidden} "
                    f"kb {args.king_buckets} ob {args.out_buckets} layers {args.layers or '-'} "
                    f"pairwise {args.pairwise} factor {args.factor} focal {args.focal} epochs {args.epochs} | "
                    + " | ".join(results) + f" | {steps * args.batch / dt:,.0f} pos/s\n")


if __name__ == "__main__":
    main()
