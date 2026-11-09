"""Is A's late-epoch fall a real degradation, or sampling spread?

Read-only over existing V2.4 P1 curves. No training, no GPU, no test evaluation.

The question: A's accuracy at its last epoch sits 1.5-3.9 points below its own
best epoch, while the memory rules barely move. Before proposing anything
inside rule A, we must know whether A's final drop is
  (a) irreversible degradation of the weights (a real algorithmic problem), or
  (b) ordinary epoch-to-epoch spread, i.e. the last epoch happens to be a low
      draw from the same distribution the middle epochs are drawn from.
These two have completely different fixes.
"""
from __future__ import annotations

import statistics
from pathlib import Path

CURVES = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v24\compare_efficiency\curves")
METHODS = ["A", "H2", "CUM"]
SEEDS = [2026, 1, 2]


def curve(method: str, dataset: str, seed: int):
    import json
    d = json.loads((CURVES / f"P1_{method}_{dataset}_seed_{seed}.json").read_text(encoding="utf-8"))
    return [pt["val_acc"] * 100 for pt in d["points"]]


def main() -> None:
    print("Per-run view: best epoch, last epoch, gap, and where the best sits")
    print(f"{'task':<8}{'seed':>6}{'method':>7} | {'best':>7}{'ep':>4}{'last':>7}"
          f"{'gap':>7} | {'mean(ep6-20)':>13}{'sd(ep6-20)':>11}")
    print("-" * 82)
    store = {}
    for dataset in ("mnist", "fmnist"):
        for seed in SEEDS:
            for m in METHODS:
                c = curve(m, dataset, seed)
                late = c[5:]
                best = max(c)
                bi = c.index(best) + 1
                store[(dataset, seed, m)] = (best, bi, c[-1], statistics.mean(late), statistics.stdev(late))
                print(f"{dataset:<8}{seed:>6}{m:>7} | {best:>7.2f}{bi:>4}{c[-1]:>7.2f}"
                      f"{c[-1]-best:>7.2f} | {statistics.mean(late):>13.2f}{statistics.stdev(late):>11.2f}")

    print()
    print("Aggregate: is the last epoch an outlier for A, or within its own spread?")
    for m in METHODS:
        gaps, zs = [], []
        for dataset in ("mnist", "fmnist"):
            for seed in SEEDS:
                best, bi, last, mu, sd = store[(dataset, seed, m)]
                gaps.append(last - best)
                zs.append((last - mu) / sd if sd > 0 else 0.0)
        print(f"  {m:>4}: last-minus-best  mean={statistics.mean(gaps):+.2f} pp  "
              f"range=[{min(gaps):+.2f}, {max(gaps):+.2f}]   |   "
              f"last-vs-late-mean z  mean={statistics.mean(zs):+.2f}  "
              f"range=[{min(zs):+.2f}, {max(zs):+.2f}]")

    print()
    print("How often does the best epoch come from the first half (1-10) vs second half (11-20)?")
    for m in METHODS:
        first = sum(1 for k, v in store.items() if k[2] == m and v[1] <= 10)
        print(f"  {m:>4}: best in first half {first}/6")

    print()
    print("Head-to-head at the LAST epoch vs at the BEST epoch (mean over 3 seeds)")
    for dataset in ("mnist", "fmnist"):
        for label, pick in (("last", lambda v: v[2]), ("best", lambda v: v[0])):
            vals = {m: statistics.mean(pick(store[(dataset, s, m)]) for s in SEEDS) for m in METHODS}
            print(f"  {dataset:<8} {label:<5}: A={vals['A']:6.2f} H2={vals['H2']:6.2f} "
                  f"CUM={vals['CUM']:6.2f}  | H2-A={vals['H2']-vals['A']:+5.2f}  "
                  f"CUM-A={vals['CUM']-vals['A']:+5.2f}")


if __name__ == "__main__":
    main()
