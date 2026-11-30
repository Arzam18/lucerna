r"""Pentanomial SPRT of a new build against a base build, scored on game pairs.

Usage: python tools/sprt5.py NAME new.exe base.exe [--elo0 0 --elo1 5 --tc 8+0.08 --concurrency 6]

Each opening is played twice with colours swapped (cutechess -repeat). A pair scores 0, 0.5, 1,
1.5 or 2 for the new build; the SPRT works on these five outcomes, which is more sensitive than
counting single games because the opening's bias cancels inside a pair. Uses the generalised
SPRT approximation on logistic Elo bounds, alpha = beta = 0.05.
Log: D:\Lucerna\logs\sprt_NAME.log; verdict appended to D:\Lucerna\logs\sprt_results.md.
"""
import argparse
import math
import os
import re
import subprocess
import time

CLI = r"d:\Program Files (x86)\Cute Chess\cutechess-cli.exe"
LOGS = r"D:\Lucerna\logs"
BOOK = r"D:\Lucerna\external\uho\uho100k.epd"
FINISHED = re.compile(r"Finished game (\d+) \((\w+) vs (\w+)\): (1-0|0-1|1/2-1/2|\*)")


def score_of(elo):
    return 1 / (1 + 10 ** (-elo / 400))


def llr(penta, elo0, elo1):
    """penta[k] = number of pairs where new scored k/2 points (k = 0..4)."""
    n = sum(penta)
    if n == 0:
        return 0.0
    # a small prior keeps the variance positive in the first pairs
    counts = [c + 0.25 for c in penta]
    total = sum(counts)
    xs = [k / 4 for k in range(5)]
    mean = sum(c * x for c, x in zip(counts, xs)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, xs)) / total
    s0, s1 = score_of(elo0), score_of(elo1)
    return n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)


def elo_estimate(penta):
    n = sum(penta)
    if n == 0:
        return 0.0, 0.0
    xs = [k / 4 for k in range(5)]
    mean = sum(c * x for c, x in zip(penta, xs)) / n
    var = sum(c * (x - mean) ** 2 for c, x in zip(penta, xs)) / n
    mean = min(max(mean, 1e-6), 1 - 1e-6)
    elo = -400 * math.log10(1 / mean - 1)
    se = math.sqrt(var / n)
    hi = min(mean + 1.96 * se, 1 - 1e-6)
    return elo, -400 * math.log10(1 / hi - 1) - elo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("new")
    ap.add_argument("base")
    ap.add_argument("--elo0", type=float, default=0)
    ap.add_argument("--elo1", type=float, default=5)
    ap.add_argument("--tc", default="8+0.08")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--book", default=BOOK)
    ap.add_argument("--nodes", type=int, default=0,
                    help="fixed nodes per move instead of a clock (only for net-only changes at equal speed)")
    args = ap.parse_args()

    lower, upper = math.log(0.05 / 0.95), math.log(0.95 / 0.05)
    cmd = [CLI,
           "-engine", "name=new", f"cmd={os.path.abspath(args.new)}",
           "-engine", "name=base", f"cmd={os.path.abspath(args.base)}",
           "-each", "proto=uci", *( [f"nodes={args.nodes}", "tc=inf"] if args.nodes else [f"tc={args.tc}"] ),
           "option.Hash=16",
           "-openings", f"file={args.book}", "format=epd", "order=random", "-repeat",
           "-games", "2", "-rounds", str(args.max_games // 2),
           "-concurrency", str(args.concurrency), "-recover",
           "-draw", "movenumber=40", "movecount=8", "score=10",
           "-resign", "movecount=4", "score=800", "twosided=true"]
    t0 = time.time()
    results = {}            # game number -> points of new
    penta = [0] * 5
    wins = losses = draws = 0
    verdict = "INCONCLUSIVE"
    logfile = os.path.join(LOGS, f"sprt_{args.name}.log")
    with open(logfile, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            m = FINISHED.search(line)
            if not m:
                continue
            g, white, res = int(m.group(1)), m.group(2), m.group(4)
            if res == "*":
                pts = None
            else:
                white_pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
                pts = white_pts if white == "new" else 1 - white_pts
                wins += pts == 1.0
                losses += pts == 0.0
                draws += pts == 0.5
            results[g] = pts
            mate = g + 1 if g % 2 else g - 1          # games 2k-1 and 2k share an opening
            if mate in results:
                a, b = results.pop(g), results.pop(mate)
                if a is not None and b is not None:
                    penta[int(round((a + b) * 2))] += 1
                    value = llr(penta, args.elo0, args.elo1)
                    pairs = sum(penta)
                    if pairs % 25 == 0:
                        e, ci = elo_estimate(penta)
                        log.write(f"PENTA {penta} pairs {pairs} LLR {value:.2f} ({lower:.2f}, {upper:.2f}) "
                                  f"Elo {e:.1f} +/- {ci:.1f}\n")
                        log.flush()
                    if value >= upper or value <= lower:
                        verdict = "PASSED (H1)" if value >= upper else "FAILED (H0)"
                        break
        proc.kill()
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        e, ci = elo_estimate(penta)
        final = (f"FINAL {verdict} penta {penta} pairs {sum(penta)} LLR {llr(penta, args.elo0, args.elo1):.2f} "
                 f"Elo {e:.1f} +/- {ci:.1f}")
        log.write(final + "\n")
    line = (f"- {time.strftime('%m-%d %H:%M')} {args.name}: {verdict}, +{wins} -{losses} ={draws}, "
            f"penta {penta}, Elo {e:.1f} +/- {ci:.1f}, bounds [{args.elo0}, {args.elo1}], "
            f"{f'nodes {args.nodes}' if args.nodes else f'tc {args.tc}'}, "
            f"UHO pairs, {(time.time() - t0) / 60:.0f} min")
    print(line, flush=True)
    with open(os.path.join(LOGS, "sprt_results.md"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
