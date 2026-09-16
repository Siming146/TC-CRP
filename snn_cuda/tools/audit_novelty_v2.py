"""Read-only audit of saved V2 runs; writes only an explicitly named audit report.

No training, downloads, CUDA compilation, or changes to historical run artifacts.
CPU reevaluation uses frozen checkpoints, never selects a new model.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import struct

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "snn_cuda/runs/novelty_v2"
METHODS = ("A", "B", "C", "D", "E", "F", "N1")
SEEDS = (2026, 1, 2, 3, 4)


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_idx(path):
    raw = path.read_bytes()
    dims = raw[3]
    shape = struct.unpack(">" + "I" * dims, raw[4:4 + dims * 4])
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8, offset=4 + dims * 4).copy().reshape(shape))


def tensor_rows_hash(x, y):
    # Multiset comparison preserves duplicates and detects feature/label mismatch.
    arr = torch.cat((x.to(torch.int32), y.to(torch.int32).view(-1, 1)), dim=1).numpy()
    return sorted(hashlib.sha256(row.tobytes()).digest() for row in arr)


def evaluate(x, y, w):
    scores = x.to(torch.float64) @ w.to(torch.float64).t()
    mx, pred = scores.max(dim=1)
    uniq = (scores == mx[:, None]).sum(dim=1) == 1
    return float(((pred == y) & uniq).float().mean()), sha(pred), int((~uniq).sum())


def topk_geometry():
    checked = 0
    failures = 0
    # Exhaustive small-domain certificate for <= k pairs; no weight saturation.
    ds = [u for u in itertools.product((-1, 0, 1), repeat=4)
          if sum(u) == 0 and sum(abs(a) for a in u) <= 2]
    for v in itertools.product((-2, 0, 3), repeat=4):
        order = sorted(range(4), key=lambda j: (-v[j], j))
        got = v[order[0]] - v[order[-1]]
        best = max(sum(a*b for a, b in zip(v, u)) for u in ds)
        checked += 1
        failures += got != best
    return {"cases": checked, "failures": failures,
            "scope": "d=4, k=1, unconstrained weights, linear objective only",
            "counterexample": {"vote": [8, 3, 1, -2], "topk_k1": [1, 0, 0, -1],
                               "subtract_mean": [5.5, 0.5, -1.5, -4.5]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Audit output exists; choose a new path to preserve it.")
    torch.set_num_threads(2)
    report = {"audit_date": "2026-09-16", "scope": "frozen-artifact CPU verification, not retraining",
              "environment": {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
              "topk_geometry": topk_geometry(), "datasets": {}, "failures": []}
    source_paths = [REPO / "snn_cuda/snn_cuda/experiments/run_novelty_v2.py",
                    REPO / "snn_cuda/snn_cuda/experiments/conserved_ttfs.py",
                    REPO / "snn_cuda/snn_cuda/pairing.py", REPO / "snn_cuda/snn_cuda/encoding.py"]
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    report["current_source_sha256"] = sources
    for dataset, folder in (("mnist", "MNIST"), ("fmnist", "FashionMNIST")):
        pack = torch.load(RUNS / "features" / f"{dataset}_n60000.pt", map_location="cpu", weights_only=True)
        rawroot = REPO / "data" / folder / "raw"
        train_x = read_idx(rawroot / "train-images-idx3-ubyte").reshape(60000, -1).to(torch.int32)
        train_y = read_idx(rawroot / "train-labels-idx1-ubyte").to(torch.int64)
        test_x = read_idx(rawroot / "t10k-images-idx3-ubyte").reshape(10000, -1).to(torch.int32)
        test_y = read_idx(rawroot / "t10k-labels-idx1-ubyte").to(torch.int64)
        encode = lambda x: 1021 - 4*x + 3*(x == 0).to(torch.int32)
        subset = torch.randperm(60000, generator=torch.Generator().manual_seed(1701))[1000:]
        rec = {"cache_checks": {
            "test_features_match_local_idx": torch.equal(encode(test_x), pack["f_te"]),
            "test_labels_match_local_idx": torch.equal(test_y, pack["y_te"]),
            "train_feature_label_multiset_matches_local_idx": tensor_rows_hash(encode(train_x[subset]), train_y[subset]) == tensor_rows_hash(pack["f_all"], pack["y_all"]),
            "cached_feature_hash_matches": sha(pack["f_all"]) == pack["feat_sha"]}, "methods": {}}
        feature_hash = sha(pack["f_all"])
        splits = {seed: torch.randperm(len(pack["f_all"]), generator=torch.Generator().manual_seed(seed)) for seed in SEEDS}
        for method in METHODS:
            vals, l1s, times, rows = [], [], [], []
            for seed in SEEDS:
                path = RUNS / method / dataset / f"seed_{seed}.json"
                d = json.loads(path.read_text())
                w = torch.load(path.with_name(f"seed_{seed}_W.pt"), map_location="cpu", weights_only=True)
                h = d["history"]
                best = max(h, key=lambda e: e["val_acc"])
                test_acc, pred_sha, ties = evaluate(pack["f_te"], test_y, w)
                vi = splits[seed][:5900]
                val_acc, _, _ = evaluate(pack["f_all"][vi], pack["y_all"][vi], w)
                checks = {
                    "identity": (d["method"], d["dataset"], d["seed"]) == (method, dataset, seed),
                    "samples": (d["n_train"], d["n_val"], d["n_test"]) == (53100, 5900, 10000),
                    "history_100_epochs": [e["epoch"] for e in h] == list(range(1, 101)),
                    "selected_epoch_is_first_val_max": best["epoch"] == d["selected_epoch"],
                    "weight_hash": sha(w.to(torch.float64)) == d["best_weight_sha256"],
                    "test_accuracy": abs(test_acc - d["selected_test_acc"]) < 1e-7,
                    "prediction_hash": pred_sha == d["test_pred_sha256"],
                    "validation_accuracy": abs(val_acc - d["selected_val_acc"]) < 1e-7,
                    "split_hash": sha(splits[seed]) == d["split_hash"],
                    "feature_hash": feature_hash == d["feat_sha"],
                    "declared_test_calls_one": d["test_eval_calls"] == 1,
                    "source_manifest_matches_current": d["source_sha256"] == sources,
                }
                if method in ("A", "F"):
                    checks["integer_zero_sum"] = w.dtype == torch.int32 and bool((w.sum(1) == 0).all()) and all(e["rowsum_max_abs"] == 0 for e in h)
                rows.append({"seed": seed, "checks": checks, "test_ties": ties,
                             "test_acc_cpu": test_acc, "val_acc_cpu": val_acc,
                             "weight_dtype": str(w.dtype), "max_abs_weight": float(w.abs().max()),
                             "recorded_l1": d["stats"].get("l1"),
                             "checkpoint_rowsum_max_abs": float(w.to(torch.float64).sum(1).abs().max())})
                for key, ok in checks.items():
                    if not ok:
                        report["failures"].append(f"{method}/{dataset}/{seed}: {key}")
                vals.append(test_acc)
                times.append(d["train_seconds"])
                if "l1" in d["stats"]:
                    l1s.append(d["stats"]["l1"])
            rec["methods"][method] = {"runs": rows, "mean_test_acc": statistics.mean(vals),
                                       "sample_std": statistics.stdev(vals),
                                       "recorded_seconds_mean": statistics.mean(times),
                                       "recorded_l1_mean": statistics.mean(l1s) if l1s else None}
            print(dataset, method, f"acc={statistics.mean(vals):.6f}", flush=True)
        rec["B_to_A_recorded_l1_ratio"] = rec["methods"]["B"]["recorded_l1_mean"] / rec["methods"]["A"]["recorded_l1_mean"]
        rec["F_to_A_recorded_l1_ratio"] = rec["methods"]["F"]["recorded_l1_mean"] / rec["methods"]["A"]["recorded_l1_mean"]
        for key, ok in rec["cache_checks"].items():
            if not ok:
                report["failures"].append(f"{dataset}: {key}")
        report["datasets"][dataset] = rec
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("failures", report["failures"], flush=True)
    print("output", args.out, flush=True)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
