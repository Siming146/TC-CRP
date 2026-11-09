"""How many batches does it take to estimate a stable demand direction?

Read-only, CPU only, existing artifacts only.

Logic: the per-batch demand is noisy -- adjacent batches point in nearly
opposite directions (established by the shuffle control). If a single batch is
a poor estimate of the direction that the whole training set agrees on, then a
memory-free rule (A) repeatedly acts on noise, while a cumulative rule (CUM/H2)
effectively averages many noisy batches.

Measured quantities (all per class row, seed 2026 frozen sequence):
  * cos(one batch, whole-sequence total)   -> how good a 1-batch estimate is
  * cos(sum of first n batches, total)     -> how the estimate improves with n
  * fraction of batches whose direction agrees with the total
  * cosine between the total and the direction obtained by a sign vote
    (majority of batches decide each pixel) -- a different, more robust
    aggregator than plain summing
"""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

FROZEN = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v23\frozen_sequence")


def load(dataset: str):
    o = torch.load(FROZEN / f"{dataset}_seed2026_V.pt", map_location="cpu", weights_only=False)
    V = o["V"].to(torch.float64)
    d = V.shape[2]
    U = V * d - V.sum(dim=2, keepdim=True)
    return U, (V != 0).any(dim=2)


def cos(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return None
    return float((a * b).sum() / (na * nb))


def main() -> None:
    for ds in ("mnist", "fmnist"):
        U, active = load(ds)
        T, C, _ = U.shape
        total = U.sum(dim=0)  # (C, d) whole-sequence accumulated demand

        print("=" * 92)
        print(f"dataset = {ds}   batches = {T}   class rows = {C}")
        print("=" * 92)

        print("\n[A] how well does ONE batch estimate the whole-sequence direction?")
        vals = []
        for c in range(C):
            for t in range(T):
                if not active[t, c]:
                    continue
                cv = cos(U[t, c], total[c])
                if cv is not None:
                    vals.append(cv)
        print(f"   per (batch, class) cos: mean={statistics.mean(vals):+.4f} "
              f"median={statistics.median(vals):+.4f} "
              f"frac>0={sum(1 for v in vals if v > 0)/len(vals):.3f}  n={len(vals)}")
        print("   -> a single batch points in the right direction only about this often")

        print("\n[B] cosine between the running sum of the first n batches and the total")
        print(f"   {'n':>3}  {'mean cos (class rows)':>22}")
        for n in (1, 2, 4, 8, 12, 16, 24, 32):
            cvn = []
            for c in range(C):
                part = U[:n, c][active[:n, c]].sum(0) if active[:n, c].any() else None
                if part is None:
                    continue
                cv = cos(part, total[c])
                if cv is not None:
                    cvn.append(cv)
            if cvn:
                print(f"   {n:>3}  {statistics.mean(cvn):>22.4f}")

        print("\n[C] sign-vote aggregator vs plain sum (per class row)")
        print(f"   {'class':>6} {'cos(sum,total)':>15} {'cos(vote,total)':>17}")
        ssum, svote = [], []
        for c in range(C):
            cs = cos(U[:, c].sum(0), total[c])
            vote = torch.sign(U[:, c].sum(0))
            cv = cos(vote, total[c])
            if cs is not None:
                ssum.append(cs)
            if cv is not None:
                svote.append(cv)
            print(f"   {c:>6} {cs:>15.4f} {cv:>17.4f}")
        print(f"   {'mean':>6} {statistics.mean(ssum):>15.4f} {statistics.mean(svote):>17.4f}")
        print()


if __name__ == "__main__":
    main()
