"""CPU-only, validation-only S-H2 demand/execution checkpoint diagnosis.

S = seen / Q is diagnostic on W's own training trajectory, not a trained
counterfactual or a deployable replacement. Never drains pending batch rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "snn_cuda/runs/budget_tracking_v1"
Q = 65536
GRID = ((2026, 2026), (2026, 17), (17, 2026), (17, 17))
POINTS = (796800, 1593600, 3187200)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prediction(scores):
    maximum, pred = scores.max(1)
    pred[scores.eq(maximum[:, None]).sum(1).ne(1)] = -1
    return pred


def quantiles(values):
    if not values.numel():
        return None
    return dict(zip(("min", "q25", "median", "q75", "max"),
                    torch.quantile(values.double(), torch.tensor(
                        [0., .25, .5, .75, 1.], dtype=torch.float64)).tolist()))


def summarize(y, scores_s, scores_w):
    """Margins use all true-vs-rival pairs; ties always count as wrong."""
    ps, pw = prediction(scores_s), prediction(scores_w)
    good_s, good_w = ps.eq(y), pw.eq(y)
    ms = scores_s.gather(1, y[:, None]) - scores_s
    mw = scores_w.gather(1, y[:, None]) - scores_w
    error = ms - mw
    rivals = torch.arange(scores_s.shape[1])[None, :].ne(y[:, None])
    margin_s = ms.masked_fill(~rivals, float("inf")).min(1).values
    margin_w = mw.masked_fill(~rivals, float("inf")).min(1).values
    max_error = error.abs().masked_fill(~rivals, 0).max(1).values
    certified = margin_s.gt(max_error)
    assert not (certified & ~good_w).any()
    groups = {
        "both_correct": good_s & good_w,
        "lost_S_correct_W_wrong": good_s & ~good_w,
        "rescued_S_wrong_W_correct": ~good_s & good_w,
        "both_wrong": ~good_s & ~good_w,
    }

    def row(mask):
        n = int(mask.sum())
        counts = {key: int((value & mask).sum()) for key, value in groups.items()}
        net = counts["lost_S_correct_W_wrong"] - counts["rescued_S_wrong_W_correct"]
        return {
            "n": n, "S_correct": int((good_s & mask).sum()),
            "W_correct": int((good_w & mask).sum()),
            "S_accuracy": float(good_s[mask].double().mean()) if n else None,
            "W_accuracy": float(good_w[mask].double().mean()) if n else None,
            "S_minus_W_pp": 100 * net / n if n else None,
            "counts": counts, "S_ties": int((ps[mask] == -1).sum()),
            "W_ties": int((pw[mask] == -1).sum()),
            "prediction_disagreements": int((ps[mask] != pw[mask]).sum()),
            "certified_preserved_correct": int((certified & mask).sum()),
            "S_margin": quantiles(margin_s[mask]),
            "W_margin": quantiles(margin_w[mask]),
            "max_abs_pair_projection_error": quantiles(max_error[mask]),
            "S_prediction_counts": torch.bincount(ps[mask] + 1, minlength=11).tolist(),
            "W_prediction_counts": torch.bincount(pw[mask] + 1, minlength=11).tolist(),
        }

    total = row(torch.ones_like(y, dtype=torch.bool))
    total["classes"] = [{"class_id": c, **row(y.eq(c))} for c in range(10)]
    total["group_margins"] = {
        name: {"n": int(mask.sum()), "S_margin": quantiles(margin_s[mask]),
               "W_margin": quantiles(margin_w[mask]),
               "max_abs_pair_projection_error": quantiles(max_error[mask])}
        for name, mask in groups.items()
    }
    return total, {
        "pred_S": ps, "pred_W": pw, "margin_S": margin_s,
        "margin_W": margin_w, "max_abs_pair_projection_error": max_error,
        "certified_preserved_correct": certified,
    }


def cell_dir(split, order):
    if split == order:
        stage = "pilot" if split == 2026 else "confirmation_v1"
        return BASE / stage / "S-H2/fmnist" / f"seed_{split}"
    return BASE / "split_order_v1/S-H2/fmnist" / f"split_{split}" / f"order_{order}"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_demand_execution_20260919")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Output must be a new posthoc_* directory under budget_tracking_v1")
    torch.set_num_threads(2)
    started = time.time()
    inputs = {}

    def remember(path):
        inputs[str(path.relative_to(REPO))] = sha(path)
        return path

    def load(path):
        return torch.load(remember(path), map_location="cpu", weights_only=False)

    protocol = json.loads(remember(BASE / "split_order_v1/protocol.json").read_text())
    previous = json.loads(remember(BASE / "posthoc_split_order_20260919/analysis.json").read_text())
    panel = load(BASE / "split_order_v1/common_panel.pt")["cache_row_ids"].long()
    cache = load(REPO / protocol["cache_path"])
    X, labels = cache["f_all"], cache["y_all"].long()
    del cache
    assert len(panel) == 574
    records, sample_records = [], []
    for split, order in GRID:
        directory = cell_dir(split, order)
        ids = load(directory / "split_ids.pt")
        val_ids = ids["val"].long()
        assert len(val_ids) == 5900 and not torch.isin(panel, ids["train"]).any()
        panel_mask = torch.isin(val_ids, panel)
        assert int(panel_mask.sum()) == len(panel)
        x, y = X[val_ids].double(), labels[val_ids]
        assert torch.equal(x, x.round()), "Exact dyadic score audit requires integer features"
        for budget in POINTS:
            path = directory / f"budget_{budget}.pt"
            checkpoint = load(path)
            engine = checkpoint["state"]["engine"]
            w, seen, memory = engine["W"].long(), engine["seen"], engine["memory"]
            assert engine["method"] == "S-H2" and engine["J"] == budget
            assert torch.equal(seen - Q * w, memory)
            assert not w.sum(1).any() and not seen.sum(1).any()
            assert torch.equal(val_ids, checkpoint["val_cache_row_ids"])
            # Conservative absolute dot-product bound keeps integer numerators
            # exact in float64, including score and same-rival margin subtraction.
            bound = int(x.abs().max()) * x.shape[1] * max(
                int(seen.abs().max()), int((Q * w).abs().max()), int(memory.abs().max()))
            assert 4 * bound < 2**53
            scores_s = (x @ seen.double().t()) / Q
            scores_w = x @ w.double().t()
            residual_scores = (x @ memory.double().t()) / Q
            assert torch.equal(scores_s - scores_w, residual_scores)
            pair_error = residual_scores.gather(1, y[:, None]) - residual_scores
            pairs_s = scores_s.gather(1, y[:, None]) - scores_s
            pairs_w = scores_w.gather(1, y[:, None]) - scores_w
            assert torch.equal(pairs_s - pair_error, pairs_w)
            assert torch.equal(prediction(scores_w), checkpoint["predictions"])
            full, samples = summarize(y, scores_s, scores_w)
            panel_summary, _ = summarize(y[panel_mask], scores_s[panel_mask], scores_w[panel_mask])
            old = next(r for r in previous["records"] if r["method"] == "S-H2"
                       and r["split_seed"] == split and r["order_seed"] == order
                       and r["budget"] == budget)
            assert abs(full["W_accuracy"] - old["full_val"]["accuracy"]) < 1e-12
            record = {
                "split_seed": split, "order_seed": order, "budget": budget,
                "checkpoint": str(path.relative_to(REPO)),
                "pending_batch_present": engine["pending"] is not None,
                "exact_score_and_pair_margin_identity": True,
                "full_val": full, "common_panel": panel_summary,
            }
            records.append(record)
            sample_records.append({"split_seed": split, "order_seed": order,
                                   "budget": budget, "cache_row_ids": val_ids,
                                   "labels": y, "common_panel_mask": panel_mask, **samples})
            print(json.dumps({"split": split, "order": order, "budget": budget,
                              "S_acc": full["S_accuracy"], "W_acc": full["W_accuracy"],
                              "counts": full["counts"]}), flush=True)
    assert all(sha(REPO / path) == digest for path, digest in inputs.items())
    dest.mkdir()
    torch.save(sample_records, dest / "sample_evidence.pt")
    result = {
        "kind": "S-H2 own-trajectory virtual demand vs executed weights",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0,
        "test_evaluations": 0, "cache_shape": list(X.shape),
        "environment": {"python": sys.version, "executable": sys.executable,
                        "conda": os.environ.get("CONDA_DEFAULT_ENV"),
                        "torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
        "checks": {"checkpoints": len(records), "predictions_match_saved": True,
                   "integer_state_and_exact_score_identities": True,
                   "panel_train_leak": 0, "all_inputs_unchanged": True},
        "records": records, "source_manifest": inputs,
        "analyzer_sha256": sha(Path(__file__)),
        "sample_evidence_sha256": sha(dest / "sample_evidence.pt"),
        "prediction_counts_order": ["tie"] + list(range(10)),
        "elapsed_seconds": time.time() - started,
        "limits": ["Validation-only posthoc diagnosis of selected split/order cells.",
                   "S is accumulated entered-row demand on W's own trajectory, not a teacher, upper bound or retrained counterfactual.",
                   "Pending rows are not drained; no completed-step tracking bound is asserted.",
                   "lost/rescued is a fixed-checkpoint comparison, not causal training attribution.",
                   "Three saved points cannot establish oscillation or convergence.",
                   "No new model, hyperparameter selection, or promotion of S-H2 over A."]}
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
