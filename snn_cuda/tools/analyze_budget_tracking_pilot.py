"""CPU-only post-hoc audit of existing BT3 checkpoints; never trains.

Writes a new analysis directory, never edits inputs or selects a new model.
Cached test tensors are discarded without evaluation.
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
PILOT = REPO / "snn_cuda/runs/budget_tracking_v1/pilot"
METHODS = ("H2", "S-CUM", "S-H2")
SEEDS = (2026, 1)
DATASETS = ("mnist", "fmnist")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def error_comparison(y, candidate, reference):
    good_c, good_r = candidate.eq(y), reference.eq(y)
    repaired = good_c & ~good_r
    broken = ~good_c & good_r
    classes = []
    for label in range(10):
        mask = y.eq(label)
        n = int(mask.sum())
        a, b = int((mask & repaired).sum()), int((mask & broken).sum())
        classes.append({"class_id": label, "support": n, "repaired": a,
                        "broken": b, "net_correct": a - b,
                        "delta_recall_pp": 100 * (a - b) / n,
                        "candidate_recall": float(good_c[mask].double().mean()),
                        "reference_recall": float(good_r[mask].double().mean())})
    return {"repaired": int(repaired.sum()), "broken": int(broken.sum()),
            "net_correct": int(repaired.sum() - broken.sum()),
            "delta_pp": 100 * float((good_c.double() - good_r.double()).mean()),
            "both_wrong": int((~good_c & ~good_r).sum()), "classes": classes}


@torch.inference_mode()
def prediction_metrics(X, y, W):
    scores = X.double() @ W.double().t()
    top = scores.max(1).values
    ties = scores.eq(top[:, None]).sum(1).ne(1)
    pred = scores.argmax(1)
    pred[ties] = -1
    rivals = scores.clone()
    rivals.scatter_(1, y[:, None], float("-inf"))
    rival_index = rivals.argmax(1)
    raw_margin = scores.gather(1, y[:, None]).flatten() - rivals.max(1).values
    # Diagnostic invariant to a common positive scale of W. Not a new loss,
    # a calibration claim, or a replacement for the prespecified B accuracy.
    weight_diff = W[y].double() - W[rival_index].double()
    denom = weight_diff.norm(dim=1) * X.double().norm(dim=1)
    valid = denom.gt(0)
    normalized = raw_margin[valid] / denom[valid]
    confusion = torch.zeros(10, 11, dtype=torch.int64)
    pred_column = pred.clone()
    pred_column[pred_column < 0] = 10
    confusion.view(-1).scatter_add_(0, y * 11 + pred_column, torch.ones_like(y))
    return pred, {
        "accuracy": float(pred.eq(y).double().mean()), "ties": int(ties.sum()),
        "confusion_true_rows_pred_cols_last_is_tie": confusion.tolist(),
        "weight_frobenius": float(W.double().norm()),
        "raw_hinge": float((1 - raw_margin).clamp(min=0).mean()),
        "normalized_margin_mean": float(normalized.mean()),
        "normalized_margin_median": float(normalized.median()),
        "normalized_margin_undefined_count": int((~valid).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "snn_cuda/runs/budget_tracking_v1/posthoc_20260919")
    args = parser.parse_args()
    allowed = (REPO / "snn_cuda/runs/budget_tracking_v1").resolve()
    dest = args.out.resolve()
    if dest.parent != allowed or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* directory under budget_tracking_v1")
    torch.set_num_threads(2)
    started = time.time()
    inputs = {}

    def remember(path):
        inputs[str(path.relative_to(REPO))] = file_hash(path)

    def read_json(path):
        remember(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def load(path):
        remember(path)
        return torch.load(path, map_location="cpu", weights_only=False)

    protocol = read_json(PILOT / "protocol.json")
    proto_sha = file_hash(PILOT / "protocol.json")
    source_snapshot_ok = True
    for name, digest in protocol["sources"].items():
        path = PILOT / "source_snapshot" / name
        remember(path)
        source_snapshot_ok &= file_hash(path) == digest
    assert source_snapshot_ok, "Frozen source snapshot mismatch"
    records, comparisons = [], []
    for dataset in DATASETS:
        cache_path = REPO / protocol["cache_paths"][dataset]
        pack = load(cache_path)
        X, y = pack["f_all"], pack["y_all"].long()
        del pack
        metadata = protocol["cache_metadata"][dataset]
        assert tensor_hash(X) == metadata["feat_sha"]
        assert tensor_hash(y) == metadata["label_sha"]
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            order = torch.randperm(len(y), generator=generator)
            val_ids, train_ids = order[:len(y) // 10], order[len(y) // 10:]
            Xv, yv = X[val_ids], y[val_ids]
            predictions = {}
            group_records = {}
            for method in METHODS:
                root = PILOT / method / dataset / ("seed_" + str(seed))
                result = read_json(root / "result.json")
                ids = load(root / "split_ids.pt")
                assert torch.equal(ids["val"], val_ids) and torch.equal(ids["train"], train_ids)
                assert result["protocol_sha256"] == proto_sha
                assert result["identity"]["split_sha"] == tensor_hash(order)
                assert result["identity"]["cache_file_sha"] == inputs[str(cache_path.relative_to(REPO))]
                assert result["status"] == "complete" and result["J"] == result["B"]
                assert result["test_calls"] == 0
                expected_orders = []
                train_rng = torch.Generator().manual_seed(seed)
                for _ in result["order_hashes"]:
                    expected_orders.append(tensor_hash(torch.randperm(len(train_ids), generator=train_rng)))
                assert result["order_hashes"] == expected_orders
                for index, metric in enumerate(result["metrics"]):
                    J = metric["budget"]
                    checkpoint = load(root / ("budget_" + str(J) + ".pt"))
                    state = checkpoint["state"]
                    engine = state["engine"]
                    assert state["protocol_sha256"] == proto_sha
                    assert engine["J"] == J == state["points"][index]
                    assert torch.equal(checkpoint["val_cache_row_ids"], val_ids)
                    W = engine["W"]
                    expected = engine["seen"]
                    if method != "S-CUM":
                        expected = expected - (1 if method == "H2" else 65536) * W.long()
                    assert torch.equal(expected, engine["memory"])
                    assert not bool(W.long().sum(1).ne(0).any())
                    pred, measured = prediction_metrics(Xv, yv, W)
                    assert torch.equal(pred, checkpoint["predictions"])
                    assert tensor_hash(pred) == metric["pred_sha256"]
                    assert abs(measured["accuracy"] - metric["val"]["accuracy"]) < 1e-12
                    row = {"method": method, "dataset": dataset, "seed": seed,
                           "budget": J, "budget_fraction": J / result["B"],
                           "samples_seen": metric["samples_seen"],
                           "sample_passes": metric["samples_seen"] / len(train_ids),
                           "active_rows": metric["diagnostics"]["active_rows"],
                           "recorded_diagnostics": metric["diagnostics"], **measured}
                    records.append(row)
                    predictions[(method, index)] = pred
                    group_records[(method, index)] = row
            for index in range(3):
                for reference in ("H2", "S-CUM"):
                    candidate_row = group_records[("S-H2", index)]
                    reference_row = group_records[(reference, index)]
                    contrast = error_comparison(yv, predictions[("S-H2", index)],
                                                predictions[(reference, index)])
                    contrast.update({"dataset": dataset, "seed": seed,
                                     "budget_fraction": candidate_row["budget_fraction"],
                                     "reference": reference,
                                     "sample_delta": candidate_row["samples_seen"] - reference_row["samples_seen"],
                                     "sample_delta_pct": 100 * (candidate_row["samples_seen"] /
                                                                 reference_row["samples_seen"] - 1)})
                    comparisons.append(contrast)
    unchanged = all(file_hash(REPO / name) == digest for name, digest in inputs.items())
    assert unchanged, "Input changed during analysis"
    payload = {
        "kind": "post_hoc_existing_validation_only", "device": "cpu", "gpu_used": False,
        "new_training_runs": 0, "new_test_evaluations": 0,
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "conda": os.environ.get("CONDA_PREFIX"), "threads": 2},
        "checks": {"source_snapshot_matches": source_snapshot_ok, "inputs_unchanged": unchanged,
                   "checkpoints_recomputed": len(records), "predictions_hashes_accuracy_match": True,
                   "split_and_order_hashes_match": True, "row_sum_and_memory_identity": True},
        "records": records, "comparisons": comparisons,
        "source_manifest": inputs, "analyzer_sha256": file_hash(Path(__file__)),
        "elapsed_seconds": time.time() - started,
        "limits": ["post-hoc, not independent confirmation", "only three budget checkpoints",
                   str(len(SEEDS)) + " seeds with overlapping validation splits; do not pool as independent samples",
                   "shared order prefixes but different sample counts; no sample-matched causal estimate",
                   "cached container includes discarded test tensors; no test score computed"],
    }
    dest.mkdir()
    with (dest / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(dest / "analysis.json"), "checks": payload["checks"],
                      "seconds": payload["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
