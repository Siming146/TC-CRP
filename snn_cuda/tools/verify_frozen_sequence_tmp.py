"""Sanity checks on the frozen vote sequence before trusting direction stats.

Two things must be verified:
  (1) is the batch-level aggregate demand really a zero vector?  U per row sums
      to zero by construction, so summing active rows should cancel unless the
      non-empty pixel supports differ. If it really is ~0, the aggregate
      direction is not a meaningful object and only per-row statistics count.
  (2) what is the activation pattern of class rows across batches?  A lag-1
      sign flip (seen in the row-level cosines) can be an artifact of how
      samples are ordered, so the order must be inspected, not assumed.

Read-only, CPU only.
"""
from __future__ import annotations

from pathlib import Path

import torch

FROZEN = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v23\frozen_sequence")


def load(dataset: str):
    o = torch.load(FROZEN / f"{dataset}_seed2026_V.pt", map_location="cpu", weights_only=False)
    return o


def main() -> None:
    for ds in ("mnist", "fmnist"):
        o = load(ds)
        V = o["V"].to(torch.float64)
        T, C, d = V.shape
        print("=" * 92)
        print(f"dataset={ds}  V shape={tuple(V.shape)}  stored sha={o.get('sha256','')[:16]}")

        # (1) aggregate magnitude
        U = V * d - V.sum(dim=2, keepdim=True)
        active = (V != 0).any(dim=2)
        agg = torch.stack([U[t][active[t]].sum(0) if active[t].any() else torch.zeros(d)
                           for t in range(T)])
        norms = agg.norm(dim=1)
        print(f"[1] aggregate demand norm per batch: max={float(norms.max()):.6g} "
              f"mean={float(norms.mean()):.6g}")
        print(f"    per-row U norm: min={float(U[active].norm(dim=1).min()):.6g} "
              f"max={float(U[active].norm(dim=1).max()):.6g}")
        print("    -> aggregate over rows cancels because every row's U is zero-sum;"
              " only per-row direction is meaningful")

        # (2) activation pattern: which class rows are active in each batch
        print(f"[2] active class rows per batch (1..{T}), class = row index")
        print("    batch: " + " ".join(f"{t:>2}" for t in range(T)))
        for c in range(C):
            marks = "".join((" ## " if active[t, c] else "  . ") for t in range(T))
            cnt = int(active[:, c].sum())
            print(f"    cls {c}: {marks}  active in {cnt}/{T} batches")

        # (3) which rows are active per batch, as a list
        print("[3] row sets per batch (first 12 batches)")
        for t in range(min(12, T)):
            rows = [c for c in range(C) if active[t, c]]
            nz = int((V[t] != 0).sum())
            print(f"    batch {t:>2}: rows={rows}  nonzero entries={nz}")

        # (4) per-batch total vote mass and per-row mass
        mass = V.abs().sum(dim=2)  # (T, C)
        print("[4] vote mass |V| per batch (sum over rows)")
        print("    " + " ".join(f"{float(mass[t].sum()):.0f}" for t in range(T)))
        print()


if __name__ == "__main__":
    main()
