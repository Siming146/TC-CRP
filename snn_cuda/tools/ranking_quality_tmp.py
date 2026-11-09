"""Does accumulation actually improve the RANKING that the rule acts on?

Read-only, CPU only, existing artifacts only.

The rule's only job is to pick the top-k "add" pixels and bottom-k "remove"
pixels. So the practically relevant question is not the cosine but the overlap
between the chosen set and the choice implied by the whole training sequence.

For each class row and each n, compare:
  * top-k of a single batch vs top-k of the whole sequence
  * top-k of the running sum of the first n batches vs top-k of the whole sequence
in units of "how many of the k chosen pixels are also chosen by the total".

k = 128, matching the actual rule.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

FROZEN = Path(r"D:\works\tc_crp\snn_cuda\runs\publication_v23\frozen_sequence")
K = 128


def load(dataset: str):
    o = torch.load(FROZEN / f"{dataset}_seed2026_V.pt", map_location="cpu", weights_only=False)
    V = o["V"].to(torch.float64)
    d = V.shape[2]
    U = V * d - V.sum(dim=2, keepdim=True)
    return U, (V != 0).any(dim=2)


def topk_set(vec: torch.Tensor, k: int = K):
    pos = torch.argsort(vec, descending=True, stable=True)[:k]
    neg = torch.argsort(vec, descending=True, stable=True)[-k:]
    return set(pos.tolist()), set(neg.tolist())


def main() -> None:
    for ds in ("mnist", "fmnist"):
        U, active = load(ds)
        T, C, _ = U.shape
        total = U.sum(dim=0)

        print("=" * 84)
        print(f"dataset = {ds}   k = {K}   batches = {T}")
        print("=" * 84)

        single_pos, single_neg = [], []
        for c in range(C):
            tp, tn = topk_set(total[c])
            for t in range(T):
                if not active[t, c]:
                    continue
                pp, pn = topk_set(U[t, c])
                single_pos.append(len(pp & tp) / K)
                single_neg.append(len(pn & tn) / K)
        print("\n[A] one single batch vs the whole-sequence choice")
        print(f"   add-side overlap    mean = {statistics.mean(single_pos):.3f} of k")
        print(f"   remove-side overlap mean = {statistics.mean(single_neg):.3f} of k")

        print("\n[B] running sum of first n batches vs the whole-sequence choice")
        print(f"   {'n':>3} {'add overlap':>13} {'remove overlap':>15}")
        for n in (1, 2, 4, 8, 12, 16, 24, 32):
            ps, ns = [], []
            for c in range(C):
                tp, tn = topk_set(total[c])
                sub = U[:n, c][active[:n, c]]
                if sub.shape[0] == 0:
                    continue
                pp, pn = topk_set(sub.sum(0))
                ps.append(len(pp & tp) / K)
                ns.append(len(pn & tn) / K)
            if ps:
                print(f"   {n:>3} {statistics.mean(ps):>13.3f} {statistics.mean(ns):>15.3f}")
        print()


if __name__ == "__main__":
    main()
