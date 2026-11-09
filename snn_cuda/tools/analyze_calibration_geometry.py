"""Read-only CPU diagnosis of saved U->q geometry; no training or accuracy tuning.

Twelve S-H2 pending-batch snapshots plus the OLD A-generated 32-batch
Fashion-MNIST vote sequence. The latter is not an S-H2 training history.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

from analyze_demand_execution import BASE, GRID, POINTS, REPO, cell_dir, sha

sys.path.insert(0, str(REPO / "snn_cuda"))
from snn_cuda.budget_tracking import Q_FIXED, calibrate_q_batch

K = 128


def geometry(u, k=K):
    """Continuous row scaling, integer q, and untuned shared-scale control."""
    assert not u.sum(1).any()
    m = u.clamp(min=0).sum(1)
    denominator = torch.maximum(k * u.abs().max(1).values, m)
    alpha = torch.where(denominator.gt(0), k / denominator.double(), 0.)
    z = alpha[:, None] * u.double()
    q = calibrate_q_batch(u, k)
    shared = u.double() * (k / int(denominator.max()) if denominator.max() else 0.)
    assert not q.sum(1).any()
    assert int(q.abs().max()) <= Q_FIXED
    assert not (q.abs().sum(1) > 2 * k * Q_FIXED).any()
    assert float(shared.abs().max()) <= 1 + 1e-12
    assert not (shared.abs().sum(1) > 2 * k + 1e-9).any()
    return alpha, z, q, shared


def signs(value, eps=1e-7):
    # The same fixed tolerance is used for all continuous projections.
    return torch.where(value > eps, 1, torch.where(value < -eps, -1, 0))


def pair_geometry(x, y, u, z, q):
    projections = [x.double() @ direction.double().t()
                   for direction in (u, z, q.double() / Q_FIXED)]
    margins = [p.gather(1, y[:, None]) - p for p in projections]
    raw, continuous, fixed = [signs(m) for m in margins]
    rivals = torch.arange(u.shape[0])[None, :].ne(y[:, None])

    def counts(mask):
        eligible = rivals & mask[:, None]
        return {
            "samples": int(mask.sum()), "all_true_vs_rival_pairs": int(eligible.sum()),
            "raw_positive": int((eligible & raw.gt(0)).sum()),
            "raw_negative": int((eligible & raw.lt(0)).sum()),
            "positive_to_negative_after_row_scaling": int((eligible & raw.gt(0) & continuous.lt(0)).sum()),
            "negative_to_positive_after_row_scaling": int((eligible & raw.lt(0) & continuous.gt(0)).sum()),
            "continuous_vs_quantized_sign_changes": int((eligible & continuous.ne(fixed)).sum()),
            "raw_positive_to_q_negative": int((eligible & raw.gt(0) & fixed.lt(0)).sum()),
            "raw_negative_to_q_positive": int((eligible & raw.lt(0) & fixed.gt(0)).sum()),
        }

    result = counts(torch.ones_like(y, dtype=torch.bool))
    result["classes"] = [{"class_id": c, **counts(y.eq(c))} for c in range(u.shape[0])]
    result["max_pair_projection_quantization_error"] = float((margins[1] - margins[2]).abs().max())
    bound = 2 * x.double().abs().sum(1) / Q_FIXED
    assert ((margins[1] - margins[2]).abs() <= bound[:, None] + 1e-7).all()
    # Removing a component shared by every class leaves all pair margins intact.
    centered = x.double() @ (z - z.mean(0)).t()
    centered_margins = centered.gather(1, y[:, None]) - centered
    assert torch.allclose(centered_margins, margins[1], atol=1e-7, rtol=1e-10)
    return result


def cosine(a, b):
    denominator = float(a.double().norm() * b.double().norm())
    return float((a.double() * b.double()).sum()) / denominator if denominator else None


def tensor_sha(tensor):
    import hashlib
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "posthoc_calibration_geometry_20260919")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()
    inputs = {}

    def remember(path):
        path = path.resolve()
        inputs[str(path.relative_to(REPO))] = sha(path)
        return path

    def load(path):
        return torch.load(remember(path), map_location="cpu", weights_only=False)

    for name in ("budget_tracking.py", "budget_tracking_pilot.py", "experiments/run_publication_v22.py"):
        remember(REPO / "snn_cuda/snn_cuda" / name)
    remember(Path(__file__).with_name("analyze_demand_execution.py"))
    protocol = json.loads(remember(BASE / "split_order_v1/protocol.json").read_text())
    cache = load(REPO / protocol["cache_path"])
    x_all, y_all = cache["f_all"], cache["y_all"].long()
    del cache  # Test tensors in the serialized container are never used.
    records = []
    for split, order in GRID:
        directory = cell_dir(split, order)
        ids = load(directory / "split_ids.pt")
        for budget in POINTS:
            state = load(directory / f"budget_{budget}.pt")["state"]
            p = state["engine"]["pending"]
            assert p is not None, "No pending batch: cannot substitute a new vote"
            v, u, saved_q = p["V"], p["U"], p["q"]
            assert not v.sum(0).any() and not u.sum(0).any()
            assert torch.equal(u, u.shape[1] * v - v.sum(1, keepdim=True))
            alpha, z, q, shared = geometry(u)
            assert torch.equal(q, saved_q)
            # No votes are regenerated, no updates are applied, and no pending
            # row is inserted into the saved cumulative demand.
            hi = state["sample_cursor"]
            lo = ((hi - 1) // 128) * 128
            batch_ids = ids["train"][state["perm"][lo:hi]]
            assert not torch.isin(batch_ids, ids["val"]).any()
            x, y = x_all[batch_ids], y_all[batch_ids]
            assert len(batch_ids) <= 128
            assert torch.equal(x.double(), x.double().round())
            # Exact raw integer and fixed-point dot-product signs in float64.
            assert 4 * int(x.abs().max()) * x.shape[1] * max(int(u.abs().max()), int(q.abs().max())) < 2**53
            pairs = pair_geometry(x, y, u, z, q)
            alignment = (v.double() * (q.double() / Q_FIXED)).sum(1)
            assert (alignment >= 0).all()
            assert torch.allclose(alignment, (u.double() * (q.double() / Q_FIXED)).sum(1) / u.shape[1])
            active = alpha.gt(0)
            rows = []
            for c in range(u.shape[0]):
                rows.append({"class_id": c, "U_l1": int(u[c].abs().sum()),
                             "q_over_Q_l1": float(q[c].abs().sum()) / Q_FIXED,
                             "alpha": float(alpha[c]), "vote_alignment": float(alignment[c]),
                             "q_vs_continuous_max_abs_error": float((q[c].double() / Q_FIXED - z[c]).abs().max())})
            records.append({"split_seed": split, "order_seed": order, "budget": budget,
                            "epoch": state["epoch"], "batch_cursor": [lo, hi],
                            "batch_cache_row_ids": batch_ids.tolist(), "pending_row_cursor": p["row_cursor"],
                            "pending_pair_cursor": p["pair_cursor"],
                            "active_row_scale_ratio": float(alpha[active].max() / alpha[active].min()),
                            "vote_alignment_total": float(alignment.sum()), "rows": rows,
                            "pair_geometry": pairs,
                            "shared_control_zero_sum_and_capacity": True,
                            "common_class_component_pair_invariant": True})
            print(split, order, budget, pairs["positive_to_negative_after_row_scaling"],
                  pairs["negative_to_positive_after_row_scaling"], flush=True)

    # Historical external sequence: only arithmetic on stored votes, not replay
    # training. Keep provenance separate from the twelve current S-H2 snapshots.
    historical_path = REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026_V.pt"
    historical_meta = REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026.json"
    meta = json.loads(remember(historical_meta).read_text())
    pack = load(historical_path)
    vs = pack["V"]
    assert tensor_sha(vs) == pack["sha256"] == meta["V_sequence_sha256"]
    us, zs, qs, alphas = [], [], [], []
    for v in vs:
        u = v.shape[1] * v - v.sum(1, keepdim=True)
        a, z, q, _ = geometry(u)
        us.append(u); zs.append(z); qs.append(q.double() / Q_FIXED); alphas.append(a)
    us, zs, qs, alphas = map(torch.stack, (us, zs, qs, alphas))
    raw_net, q_net = us.double().sum(0), qs.sum(0)
    # Class-common shifts are invisible to classification. Report geometry
    # after removing that gauge, plus actual class-pair difference vectors.
    raw_centered = raw_net - raw_net.mean(0)
    q_centered = q_net - q_net.mean(0)
    historical_rows = []
    for c in range(vs.shape[1]):
        a, b = us[:, c].double(), qs[:, c]
        alpha = alphas[:, c][alphas[:, c] > 0]
        # Cross-time cancellation is a norm ratio, not accuracy or evidence
        # that a particular opposing update was harmful.
        historical_rows.append({"class_id": c,
            "active_steps": len(alpha), "alpha_max_over_min": float(alpha.max() / alpha.min()),
            "raw_net_over_path_l2": float(a.sum(0).norm() / a.norm(dim=1).sum()),
            "q_net_over_path_l2": float(b.sum(0).norm() / b.norm(dim=1).sum()),
            "raw_vs_q_net_cosine": cosine(a.sum(0), b.sum(0)),
            "class_centered_raw_vs_q_net_cosine": cosine(raw_centered[c], q_centered[c]),
            "all_class_pair_raw_vs_q_net_cosine": cosine(raw_net[c] - raw_net, q_net[c] - q_net),
            "pair_net_cosines": {str(other): cosine(raw_net[c] - raw_net[other], q_net[c] - q_net[other])
                                 for other in range(vs.shape[1]) if other != c},
            "continuous_vs_q_net_cosine": cosine(zs[:, c].sum(0), b.sum(0))})
    all_pairs = [r["pair_geometry"] for r in records]
    count_names = [key for key, value in all_pairs[0].items() if isinstance(value, int)]
    totals = {key: sum(p[key] for p in all_pairs) for key in count_names}
    totals["classes"] = [{"class_id": c, **{
        key: sum(p["classes"][c][key] for p in all_pairs) for key in count_names}}
        for c in range(10)]
    assert all(sha(REPO / p) == digest for p, digest in inputs.items())
    result = {
        "kind": "saved same-vote row calibration geometry", "device": "cpu",
        "new_training_runs": 0, "gpu_used": False, "new_vote_batches": 0,
        "validation_evaluations": 0, "test_evaluations": 0,
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "conda": os.environ.get("CONDA_DEFAULT_ENV"), "cuda_available": torch.cuda.is_available()},
        "checks": {"snapshots": len(records), "saved_U_q_match": True,
                   "same_batch_ids_from_saved_cursor": True, "train_val_overlap": 0,
                   "all_row_vote_alignments_nonnegative": True, "inputs_unchanged": True},
        "snapshot_totals": totals, "snapshots": records,
        "historical_sequence": {"source": str(historical_path.relative_to(REPO)),
            "generator": meta["generator"], "steps": len(vs),
            "class_centered_global_raw_vs_q_net_cosine": cosine(raw_centered, q_centered),
            "V_sha256": pack["sha256"], "rows": historical_rows},
        "source_manifest": inputs, "analyzer_sha256": sha(Path(__file__)),
        "elapsed_seconds": time.time() - start,
        "limits": ["Pending snapshots are not a full S-H2 vote trajectory.",
                   "Pair counts cover all nine competitors, not just the originally selected rival or violating samples.",
                   "A sign change is in a proposed margin increment, not the current margin, prediction or actual update.",
                   "Counts are descriptive; reused batch samples and competitors are not independent replicates.",
                   "The 32-batch sequence came from historical A, not the current S-H2 grid.",
                   "Positive alignment with a chosen subgradient is not a descent guarantee at nonsmooth ties or finite steps.",
                   "Common-class drift is a prediction-invariant gauge component, not classification harm.",
                   "No hyperparameters or replacement method selected."]}
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Saved", dest, flush=True)


if __name__ == "__main__":
    main()
