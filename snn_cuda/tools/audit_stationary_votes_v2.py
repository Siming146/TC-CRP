"""Inspect existing A checkpoints on training batches only; no persistent updates.

Each batch starts from the same saved checkpoint. This diagnoses local step behavior,
not an alternative training rule, convergence, or a selected improvement.
"""
import argparse
import json
from pathlib import Path

import torch

RUNS = Path(__file__).resolve().parents[1] / "runs/novelty_v2"


def margins(x, y, w):
    s = x @ w.t()
    truth = s.gather(1, y[:, None]).flatten()
    s.scatter_(1, y[:, None], float("-inf"))
    wrong, rival = s.max(1)
    return truth - wrong, rival


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit("Choose a new output path; audit artifacts are preserved.")
    torch.set_num_threads(2)
    result = {"scope": "32 frozen-checkpoint training batches per dataset/seed; margin-zero hinge; no sequential learning",
              "runs": []}
    for ds in ("mnist", "fmnist"):
        pack = torch.load(RUNS / "features" / f"{ds}_n60000.pt", weights_only=True, map_location="cpu")
        for seed in (2026, 1, 2, 3, 4):
            w = torch.load(RUNS / "A" / ds / f"seed_{seed}_W.pt", weights_only=True, map_location="cpu").to(torch.float64)
            split = torch.randperm(59000, generator=torch.Generator().manual_seed(seed))[5900:]
            order = torch.randperm(len(split), generator=torch.Generator().manual_seed(seed))[:4096]
            ix = split[order]
            x, y = pack["f_all"][ix].to(torch.float64), pack["y_all"][ix]
            rec = {"dataset": ds, "seed": seed, "batches": 32,
                   "selected_pairs": 0, "equal_vote_pairs": 0,
                   "hinge_increase_batches": 0, "hinge_decrease_batches": 0,
                   "linear_gain_sum": 0.0, "hinge_before_sum": 0.0, "hinge_after_sum": 0.0,
                   "cosines_projected_vote": []}
            for start in range(0, 4096, 128):
                xb, yb = x[start:start+128], y[start:start+128]
                margin, rival = margins(xb, yb, w)
                bad = margin <= 0
                v = torch.zeros_like(w)
                v.index_add_(0, yb[bad], xb[bad])
                v.index_add_(0, rival[bad], -xb[bad])
                delta = torch.zeros_like(w)
                for c in range(10):
                    if not bool(v[c].any()):
                        continue
                    order = torch.argsort(v[c], descending=True, stable=True)
                    plus, minus = order[:128], order[-128:]
                    delta[c, plus] += 1
                    delta[c, minus] -= 1
                    rec["selected_pairs"] += 128
                    rec["equal_vote_pairs"] += int((v[c, plus] == v[c, minus]).sum())
                projected = v - v.mean(1, keepdim=True)
                den = float(projected.norm() * delta.norm())
                if den:
                    rec["cosines_projected_vote"].append(float((projected * delta).sum()) / den)
                after, _ = margins(xb, yb, w + delta)
                l0, l1 = float(torch.relu(-margin).sum()), float(torch.relu(-after).sum())
                rec["hinge_before_sum"] += l0
                rec["hinge_after_sum"] += l1
                rec["linear_gain_sum"] += float((v * delta).sum())
                rec["hinge_increase_batches"] += l1 > l0
                rec["hinge_decrease_batches"] += l1 < l0
            result["runs"].append(rec)
            print(ds, seed, "hinge worse", rec["hinge_increase_batches"], "/32", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
