"""Quantify where A loses to H2 / CUM on the V2.4 P1 curves.

Read-only over existing artifacts. No training, no GPU, no test evaluation.

For each (dataset, seed) on identical data / split / order / epoch budget:
  * final and best validation accuracy of A, H2, CUM
  * the best accuracy A ever reaches, and whether H2/CUM beat it
  * how many epochs A needs to reach the level H2/CUM already have at epoch 1
  * mean over epochs 6..20 (late phase) for the three methods
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

CURVES = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v24\compare_efficiency\curves")
METHODS = ["A", "H2", "CUM"]
SEEDS = [2026, 1, 2]


def curve(method: str, dataset: str, seed: int) -> list[float]:
    d = json.loads((CURVES / f"P1_{method}_{dataset}_seed_{seed}.json").read_text(encoding="utf-8"))
    return [pt["val_acc"] * 100 for pt in d["points"]]


def main() -> None:
    print(f"{'task':<16}{'seed':>6} | {'A fin':>7}{'H2 fin':>8}{'CUM fin':>8} | "
          f"{'A best':>7}{'H2 best':>8}{'CUM best':>8} | {'A late':>7}{'H2 late':>8}{'CUM late':>8} | "
          f"{'ep A=H2@1':>10}{'ep A=CUM@1':>11}")
    print("-" * 118)
    rows = []
    for dataset in ["mnist", "fmnist"]:
        for seed in SEEDS:
            c = {m: curve(m, dataset, seed) for m in METHODS}
            fin = {m: c[m][-1] for m in METHODS}
            best = {m: max(c[m]) for m in METHODS}
            late = {m: statistics.mean(c[m][5:]) for m in METHODS}  # epochs 6..20

            def first_reach(series, target):
                return next((i + 1 for i, v in enumerate(series) if v >= target), None)

            ep_h2 = first_reach(c["A"], c["H2"][0])
            ep_cum = first_reach(c["A"], c["CUM"][0])
            rows.append((dataset, seed, fin, best, late, ep_h2, ep_cum))
            print(f"{dataset:<16}{seed:>6} | {fin['A']:7.2f}{fin['H2']:8.2f}{fin['CUM']:8.2f} | "
                  f"{best['A']:7.2f}{best['H2']:8.2f}{best['CUM']:8.2f} | "
                  f"{late['A']:7.2f}{late['H2']:8.2f}{late['CUM']:8.2f} | "
                  f"{str(ep_h2):>10}{str(ep_cum):>11}")

    print()
    for label, idx in [("final", 2), ("best", 3), ("late(6-20)", 4)]:
        print(f"[{label}] per-task means over 3 seeds")
        for dataset in ["mnist", "fmnist"]:
            vals = {m: statistics.mean(r[idx][m] for r in rows if r[0] == dataset) for m in METHODS}
            print(f"   {dataset:<8} A={vals['A']:6.2f}  H2={vals['H2']:6.2f}  CUM={vals['CUM']:6.2f}"
                  f"   | H2-A={vals['H2']-vals['A']:+5.2f}  CUM-A={vals['CUM']-vals['A']:+5.2f}"
                  f"  H2-CUM={vals['H2']-vals['CUM']:+5.2f}")

    print()
    print("[epoch in which A first reaches the accuracy H2 / CUM already hold at epoch 1]")
    for dataset in ["mnist", "fmnist"]:
        h2s = [r[5] for r in rows if r[0] == dataset]
        cums = [r[6] for r in rows if r[0] == dataset]
        print(f"   {dataset:<8} vs H2: {h2s}   vs CUM: {cums}   (None = never within 20 epochs)")


if __name__ == "__main__":
    main()
