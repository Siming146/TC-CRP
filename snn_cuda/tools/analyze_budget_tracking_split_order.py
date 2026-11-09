"""CPU-only audit of the split_seed × order_seed grid. Never trains.

Reads reused diagonal cells in place and new cross cells under split_order_v1.
Writes a new analysis directory; does not edit inputs, evaluate the test set,
or select a new model.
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
sys.path.insert(0, str(REPO / "snn_cuda"))

from snn_cuda.experiments import run_budget_tracking_split_order as runner

METHODS = ("H2", "S-CUM", "S-H2")
GRID = ((2026, 2026), (2026, 17), (17, 2026), (17, 17))
POINTS = runner.POINTS
Q_FIXED = 65536


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def pp(value):
    return 100.0 * float(value)


def memory_matches(method, engine):
    weights = engine["W"].long()
    seen = engine["seen"]
    memory = engine["memory"]
    if method == "S-CUM":
        return bool(torch.equal(seen, memory))
    scale = 1 if method == "H2" else Q_FIXED
    return bool(torch.equal(seen - scale * weights, memory))


def class_rows(y, pred):
    rows = []
    for label in range(10):
        mask = y.eq(label)
        n = int(mask.sum())
        correct = int((mask & pred.eq(y)).sum())
        recall = float(correct / n) if n else None
        flows = {str(other): int((mask & pred.eq(other)).sum()) for other in range(10)}
        flows["tie"] = int((mask & pred.eq(-1)).sum())
        rows.append({"class_id": label, "support": n, "correct": correct,
                     "recall": recall, "flows": flows})
    return rows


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
                        "delta_recall_pp": (100 * (a - b) / n) if n else None,
                        "candidate_recall": float(good_c[mask].double().mean()) if n else None,
                        "reference_recall": float(good_r[mask].double().mean()) if n else None})
    return {"repaired": int(repaired.sum()), "broken": int(broken.sum()),
            "net_correct": int(repaired.sum() - broken.sum()),
            "delta_pp": pp((good_c.double() - good_r.double()).mean()),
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
        "normalized_margin_mean": float(normalized.mean()) if int(valid.sum()) else None,
        "normalized_margin_median": float(normalized.median()) if int(valid.sum()) else None,
        "normalized_margin_undefined_count": int((~valid).sum()),
        "classes": class_rows(y, pred),
    }


def subset(ids, values, keep):
    locator = {int(item): index for index, item in enumerate(ids.tolist())}
    index = torch.tensor([locator[int(item)] for item in keep.tolist()], dtype=torch.long)
    return values[index]


def contrast_block(name, table):
    delta = {key: table[key]["S-H2"] - table[key]["H2"] for key in table}
    gamma = {key: table[key]["S-H2"] - table[key]["S-CUM"] for key in table}

    def pair(mapping, a, b):
        return mapping[a] - mapping[b]

    o_2026 = pair(delta, "2026/17", "2026/2026")
    o_17 = pair(delta, "17/17", "17/2026")
    s_2026 = pair(delta, "17/2026", "2026/2026")
    s_17 = pair(delta, "17/17", "2026/17")
    return {
        "name": name,
        "delta_S-H2_minus_H2": delta,
        "gamma_S-H2_minus_S-CUM": gamma,
        "O_2026": o_2026, "O_17": o_17,
        "S_2026": s_2026, "S_17": s_17,
        "I": o_17 - o_2026,
        "mean_O": 0.5 * (o_2026 + o_17),
        "mean_S": 0.5 * (s_2026 + s_17),
    }


def cell_dir(method, split_seed, order_seed):
    if (split_seed, order_seed) in runner.REUSE_CELLS:
        return runner.reuse_source(method, split_seed, order_seed)
    return runner.dest_dir(method, split_seed, order_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=REPO / "snn_cuda/runs/budget_tracking_v1/posthoc_split_order_20260919")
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
        return path

    def read_json(path):
        remember(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def load(path):
        remember(path)
        return torch.load(path, map_location="cpu", weights_only=False)

    protocol = read_json(runner.OUT / "protocol.json")
    proto_sha = file_hash(runner.OUT / "protocol.json")
    reuse = read_json(runner.OUT / "reuse_manifest.json")
    panel_pack = load(runner.OUT / "common_panel.pt")
    panel = panel_pack["cache_row_ids"]
    if int(panel.numel()) != runner.PANEL_N or tensor_hash(panel) != reuse["panel_sha256"]:
        raise RuntimeError("Frozen common panel does not match the reuse manifest")
    source_snapshot_ok = True
    for name, digest in protocol["sources"].items():
        path = runner.OUT / "source_snapshot" / name
        remember(path)
        source_snapshot_ok &= file_hash(path) == digest
    if not source_snapshot_ok:
        raise RuntimeError("Frozen source snapshot mismatch")
    cache_path = REPO / protocol["cache_path"]
    pack = load(cache_path)
    X, y_all = pack["f_all"], pack["y_all"].long()
    del pack
    metadata = read_json(cache_path.with_suffix(".identity.json"))
    if tensor_hash(X) != metadata["feat_sha"] or tensor_hash(y_all) != metadata["label_sha"]:
        raise RuntimeError("Feature/label hash mismatch")
    panel_y = y_all[panel]
    panel_support = {str(label): int(panel_y.eq(label).sum()) for label in range(10)}
    records, comparisons, checks = [], [], []
    predictions = {}
    full_table = {frac: {} for frac in (0.25, 0.5, 1.0)}
    panel_table = {frac: {} for frac in (0.25, 0.5, 1.0)}
    class6_full = {frac: {} for frac in (0.25, 0.5, 1.0)}
    class6_panel = {frac: {} for frac in (0.25, 0.5, 1.0)}

    for split_seed, order_seed in GRID:
        val_ids, train_ids, full = runner.split_pool(torch, 59000, split_seed)
        train_hit = int(sum(int(item) in set(train_ids.tolist()) for item in panel.tolist()))
        if train_hit:
            raise RuntimeError("Common panel leaked into train split %s" % split_seed)
        Xv, yv = X[val_ids], y_all[val_ids]
        group = {}
        for method in METHODS:
            root = cell_dir(method, split_seed, order_seed)
            result = read_json(root / "result.json")
            ids = load(root / "split_ids.pt")
            reused = (split_seed, order_seed) in runner.REUSE_CELLS
            origin = "reused" if reused else result.get("origin", "new_training")
            if not (torch.equal(ids["val"], val_ids) and torch.equal(ids["train"], train_ids)):
                raise RuntimeError("split_ids mismatch for %s" % root)
            if result["status"] != "complete" or result["J"] != POINTS[-1] or result["B"] != POINTS[-1]:
                raise RuntimeError("Incomplete cell %s" % root)
            if result["test_calls"] != 0:
                raise RuntimeError("Test evaluation is forbidden")
            if (not reused) and result["protocol_sha256"] != proto_sha:
                raise RuntimeError("New cell protocol hash mismatch")
            if result["identity"]["split_sha"] != tensor_hash(full):
                raise RuntimeError("split_sha mismatch")
            expected_orders = [runner.tensor_sha(perm) for perm in
                               runner.epoch_perms(torch, 53100, order_seed, len(result["order_hashes"]))]
            if result["order_hashes"] != expected_orders:
                raise RuntimeError("order_hashes mismatch")
            if (not reused) and result.get("sequence_hashes"):
                expected_seq = [runner.tensor_sha(train_ids[perm]) for perm in
                                runner.epoch_perms(torch, 53100, order_seed, len(result["order_hashes"]))]
                if result["sequence_hashes"] != expected_seq:
                    raise RuntimeError("sequence_hashes mismatch")
            for index, metric in enumerate(result["metrics"]):
                budget = metric["budget"]
                if budget != POINTS[index]:
                    raise RuntimeError("Budget point order mismatch")
                checkpoint = load(root / ("budget_" + str(budget) + ".pt"))
                state = checkpoint["state"]
                engine = state["engine"]
                if engine["J"] != budget:
                    raise RuntimeError("Checkpoint J mismatch")
                if not torch.equal(checkpoint["val_cache_row_ids"], val_ids):
                    raise RuntimeError("Validation index mismatch")
                if int(engine["W"].long().sum(1).abs().max()) != 0:
                    raise RuntimeError("Row-sum invariant failed")
                if not memory_matches(method, engine):
                    raise RuntimeError("Memory identity failed")
                pred, measured = prediction_metrics(Xv, yv, engine["W"])
                if not torch.equal(pred, checkpoint["predictions"]):
                    raise RuntimeError("Saved predictions mismatch")
                if tensor_hash(pred) != metric["pred_sha256"]:
                    raise RuntimeError("pred_sha256 mismatch")
                if abs(measured["accuracy"] - metric["val"]["accuracy"]) > 1e-12:
                    raise RuntimeError("Accuracy mismatch")
                panel_pred = subset(val_ids, pred, panel)
                panel_metrics = {
                    "accuracy": float(panel_pred.eq(panel_y).double().mean()),
                    "ties": int(panel_pred.eq(-1).sum()),
                    "classes": class_rows(panel_y, panel_pred),
                }
                fraction = budget / result["B"]
                key = "%s/%s" % (split_seed, order_seed)
                row = {
                    "method": method, "split_seed": split_seed, "order_seed": order_seed,
                    "origin": origin, "budget": budget, "budget_fraction": fraction,
                    "samples_seen": metric["samples_seen"],
                    "sample_passes": metric["samples_seen"] / 53100,
                    "active_rows": metric["diagnostics"]["active_rows"],
                    "recorded_diagnostics": metric["diagnostics"],
                    "full_val": measured, "common_panel": panel_metrics,
                    "class6_full_recall": measured["classes"][6]["recall"],
                    "class6_panel_recall": panel_metrics["classes"][6]["recall"],
                    "class6_full_to_024": sum(measured["classes"][6]["flows"][str(c)] for c in (0, 2, 4)),
                    "class6_panel_to_024": sum(panel_metrics["classes"][6]["flows"][str(c)] for c in (0, 2, 4)),
                }
                records.append(row)
                group[(method, index)] = {"pred": pred, "panel_pred": panel_pred, "row": row}
                full_table[fraction].setdefault(key, {})[method] = measured["accuracy"]
                panel_table[fraction].setdefault(key, {})[method] = panel_metrics["accuracy"]
                class6_full[fraction].setdefault(key, {})[method] = measured["classes"][6]["recall"]
                class6_panel[fraction].setdefault(key, {})[method] = panel_metrics["classes"][6]["recall"]
                checks.append({"method": method, "split_seed": split_seed, "order_seed": order_seed,
                               "budget": budget, "origin": origin, "matched": True})
        for index in range(3):
            y_panel = panel_y
            for reference in ("H2", "S-CUM"):
                candidate = group[("S-H2", index)]
                ref = group[(reference, index)]
                full_c = error_comparison(yv, candidate["pred"], ref["pred"])
                panel_c = error_comparison(y_panel, candidate["panel_pred"], ref["panel_pred"])
                comparisons.append({
                    "split_seed": split_seed, "order_seed": order_seed,
                    "budget": POINTS[index], "reference": reference,
                    "full_val": full_c, "common_panel": panel_c,
                    "sample_delta": candidate["row"]["samples_seen"] - ref["row"]["samples_seen"],
                })
            predictions[(split_seed, order_seed, index)] = {
                m: group[(m, index)]["pred"] for m in METHODS
            }

    if any(len(table) != 4 or any(len(v) != 3 for v in table.values())
           for table in (full_table[1.0], panel_table[1.0])):
        raise RuntimeError("B-point tables incomplete")
    contrasts = {
        "full_val_accuracy": {str(frac): contrast_block("full_val_acc", full_table[frac])
                              for frac in full_table},
        "common_panel_accuracy": {str(frac): contrast_block("panel_acc", panel_table[frac])
                                  for frac in panel_table},
        "full_val_class6_recall": {str(frac): contrast_block("full_c6", class6_full[frac])
                                   for frac in class6_full},
        "common_panel_class6_recall": {str(frac): contrast_block("panel_c6", class6_panel[frac])
                                       for frac in class6_panel},
    }
    unchanged = all(file_hash(REPO / name) == digest for name, digest in inputs.items())
    if not unchanged:
        raise RuntimeError("Input changed during analysis")
    payload = {
        "kind": "split_order_post_hoc_validation_only", "device": "cpu", "gpu_used": False,
        "new_training_runs": 0, "new_test_evaluations": 0,
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "conda": os.environ.get("CONDA_PREFIX"), "threads": 2},
        "checks": {
            "source_snapshot_matches": source_snapshot_ok, "inputs_unchanged": unchanged,
            "checkpoints_recomputed": len(records),
            "predictions_hashes_accuracy_match": True,
            "split_and_order_hashes_match": True, "row_sum_and_memory_identity": True,
            "panel_n": int(panel.numel()), "panel_train_leak": 0,
            "reused_cells": 6, "new_cells": 6,
        },
        "panel_support": panel_support,
        "full_val_B": full_table[1.0],
        "common_panel_B": panel_table[1.0],
        "full_val_all_points": full_table,
        "common_panel_all_points": panel_table,
        "contrasts": contrasts,
        "records": records, "comparisons": comparisons, "checkpoint_checks": checks,
        "source_manifest": inputs, "analyzer_sha256": file_hash(Path(__file__)),
        "protocol_sha256": proto_sha, "reuse_sha256": file_hash(runner.OUT / "reuse_manifest.json"),
        "elapsed_seconds": time.time() - started,
        "limits": [
            "two chosen seeds, not a random sample of splits or orders",
            "same order_seed across splits is a position permutation, not the same sample sequence",
            "common panel is 574 previously used validation rows; class 6 support is small",
            "does not overturn the three-seed confirmation failure or replace method A",
            "cached container includes discarded test tensors; no test score computed",
        ],
    }
    dest.mkdir()
    with (dest / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(dest / "analysis.json"), "checks": payload["checks"],
                      "seconds": payload["elapsed_seconds"],
                      "full_val_B": payload["full_val_B"],
                      "common_panel_B": payload["common_panel_B"],
                      "panel_contrasts_B": contrasts["common_panel_accuracy"]["1.0"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
