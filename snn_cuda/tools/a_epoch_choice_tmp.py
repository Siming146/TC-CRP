"""Epoch-selection vs last-epoch on the 100-round A runs (novelty_v2).

Read-only. No training, no GPU, no test evaluation beyond what is already
recorded in the result files.

Why: the 20-round P1 curves show A ending 2.10 points below its own best epoch.
The 100-round novelty_v2 runs already report a validation-selected epoch. This
script quantifies, on those authoritative runs, how much the reporting choice
(last epoch vs best epoch vs late average) is worth -- and whether A's late
drop persists over 100 rounds or is an early-training effect.
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

RUNS = Path(r"D:\works\tc_crp\snn_cuda\runs")


def load_A():
    out = {}
    for f in sorted(glob.glob(str(RUNS / "novelty_v2" / "A" / "*" / "seed_*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        out[(d["dataset"], d["seed"])] = d
    return out


def main() -> None:
    data = load_A()
    print(f"A runs found: {len(data)}")
    print(f"{'task':<8}{'seed':>6} | {'last':>7}{'best':>7}{'best_ep':>8}{'gap':>7}"
          f" | {'mean(ep76-100)':>15}{'sd':>7}{'sel_val':>9}")
    print("-" * 84)
    gaps, zs = [], []
    for (ds, seed), d in sorted(data.items()):
        h = d["history"]
        vals = [x["val_acc"] * 100 for x in h]
        last = vals[-1]
        best = max(vals)
        bep = vals.index(best) + 1
        late = vals[75:]
        mu, sd = statistics.mean(late), statistics.stdev(late)
        gaps.append(last - best)
        zs.append((last - mu) / sd if sd else 0.0)
        print(f"{ds:<8}{seed:>6} | {last:>7.2f}{best:>7.2f}{bep:>8}{last-best:>7.2f}"
              f" | {mu:>15.2f}{sd:>7.2f}{d['selected_val_acc']*100:>9.2f}")

    print()
    print(f"last-minus-best: mean={statistics.mean(gaps):+.2f} pp  "
          f"range=[{min(gaps):+.2f}, {max(gaps):+.2f}]")
    print(f"last vs late(ep76-100) mean: z mean={statistics.mean(zs):+.2f}  "
          f"range=[{min(zs):+.2f}, {max(zs):+.2f}]")

    print()
    print("Where does the best epoch sit over 100 rounds?")
    beps = [ (d["history"].index(max(d["history"], key=lambda x: x['val_acc']))+1) for d in data.values() ]
    print(f"   best epochs: {sorted(beps)}")
    print(f"   fraction of runs whose best epoch is in the last quarter (76-100): "
          f"{sum(1 for b in beps if b >= 76)}/{len(beps)}")


if __name__ == "__main__":
    main()
