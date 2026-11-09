"""Is the lag-1 sign flip a real property of the signal, or an order artifact?

Read-only, CPU only, existing artifacts only.

Test: compare the observed lag-1 row-level cosine against the distribution
obtained by randomly permuting the batch order many times. If the observed
value is far outside that null distribution, the alternation is a property of
the actual training order. If it sits inside, the order carries no such
structure and the alternation is accidental.

Also report: support-set overlap between adjacent batches for the same class
row, i.e. how much of the "please add here" pixel set is shared.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

FROZEN = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v23\frozen_sequence")
N_PERM = 200


def load_V(dataset: str) -> torch.Tensor:
    o = torch.load(FROZEN / f"{dataset}_seed2026_V.pt", map_location="cpu", weights_only=False)
    return o["V"].to(torch.float64)


def row_cos_series(U: torch.Tensor, active: torch.Tensor, lag: int) -> list[float]:
    T, C, _ = U.shape
    out = []
    for t in range(T - lag):
        for c in range(C):
            if not (active[t, c] and active[t + lag, c]):
                continue
            a, b = U[t, c], U[t + lag, c]
            na, nb = a.norm(), b.norm()
            if na == 0 or nb == 0:
                continue
            out.append(float((a * b).sum() / (na * nb)))
    return out


def main() -> None:
    for ds in ("mnist", "fmnist"):
        V = load_V(ds)
        T, C, d = V.shape
        U = V * d - V.sum(dim=2, keepdim=True)
        active = (V != 0).any(dim=2)

        obs1 = row_cos_series(U, active, 1)
        obs2 = row_cos_series(U, active, 2)

        g = torch.Generator().manual_seed(20260921)
        null1, null2 = [], []
        for _ in range(N_PERM):
            perm = torch.randperm(T, generator=g)
            Up, actp = U[perm], active[perm]
            null1.append(statistics.mean(row_cos_series(Up, actp, 1)))
            null2.append(statistics.mean(row_cos_series(Up, actp, 2)))

        print("=" * 88)
        print(f"dataset = {ds}")
        print(f"  observed lag-1 mean cos = {statistics.mean(obs1):+.4f}  "
              f"(frac>0 = {sum(1 for v in obs1 if v > 0)/len(obs1):.3f}, n={len(obs1)})")
        print(f"  observed lag-2 mean cos = {statistics.mean(obs2):+.4f}  "
              f"(frac>0 = {sum(1 for v in obs2 if v > 0)/len(obs2):.3f}, n={len(obs2)})")
        print(f"  null lag-1 (batch order shuffled {N_PERM}x): "
              f"mean={statistics.mean(null1):+.4f} sd={statistics.stdev(null1):.4f} "
              f"range=[{min(null1):+.4f}, {max(null1):+.4f}]")
        print(f"  null lag-2 (same shuffles):                 "
              f"mean={statistics.mean(null2):+.4f} sd={statistics.stdev(null2):.4f} "
              f"range=[{min(null2):+.4f}, {max(null2):+.4f}]")
        z1 = (statistics.mean(obs1) - statistics.mean(null1)) / max(statistics.stdev(null1), 1e-9)
        z2 = (statistics.mean(obs2) - statistics.mean(null2)) / max(statistics.stdev(null2), 1e-9)
        verdict1 = "OUTSIDE null" if abs(z1) > 3 else "inside null"
        verdict2 = "OUTSIDE null" if abs(z2) > 3 else "inside null"
        print(f"  -> lag-1: {verdict1} (z={z1:+.1f})   lag-2: {verdict2} (z={z2:+.1f})")

        # support-set overlap between adjacent batches, per class row
        print(f"\n  support overlap between adjacent batches (same class row):")
        print(f"  {'class':>6} {'pairs':>7} {'mean |A&B|/|A|':>17} {'mean |A&B|/|AUB|':>18}")
        for c in range(C):
            js, jacs = [], []
            for t in range(T - 1):
                a = V[t, c] > 0
                b = V[t + 1, c] > 0
                if not (a.any() and b.any()):
                    continue
                inter = int((a & b).sum())
                uni = int((a | b).sum())
                js.append(inter / max(1, int(a.sum())))
                jacs.append(inter / max(1, uni))
            if js:
                print(f"  {c:>6} {len(js):>7} {statistics.mean(js):>17.3f} "
                      f"{statistics.mean(jacs):>18.3f}")
        print()


if __name__ == "__main__":
    main()
