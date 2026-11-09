"""Read-only audit of the P3 RAND random-control artifacts.

Verifies, without any new model evaluation or training:

* the frozen protocol hash, the approval record and the source hashes;
* the ten RAND training cells (status, J, protocol hash, checkpoint hash);
* the thirty RAND validation records against the saved prediction tensors;
* the ten RAND test records against the saved prediction tensors;
* the ten frozen A reference endpoints used for the paired contrast;
* the ledger state and the recorded counts.

Usage (from the repository root, in the training environment):

    PYTHONPATH=snn_cuda /home/fail/anaconda3/bin/python snn_cuda/tools/audit_random_pair_control.py

The script refuses to overwrite an existing audit file.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
STAGE = "submission_optimization_v1_20260923"
RUNS = REPO / "snn_cuda/runs/budget_tracking_v1" / STAGE
OUT = RUNS / "random_control"
DATASETS = ("mnist", "fmnist")
SEEDS = (101, 211, 307, 401, 503)
POINTS = (3187200, 6374400, 12748800)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_tensor(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    protocol_path = OUT / "protocol.json"
    protocol = read_json(protocol_path)
    protocol_sha = sha(protocol_path)
    problems = []

    source_hashes = {}
    for relative, digest in protocol["source_sha256"].items():
        actual = sha(REPO / relative)
        source_hashes[relative] = {"expected": digest, "actual": actual, "match": actual == digest}
        if actual != digest:
            problems.append("source changed: " + relative)

    approval = None
    if (OUT / "approval.json").exists():
        approval = read_json(OUT / "approval.json")
        if (not approval.get("approved") or approval.get("protocol_sha256") != protocol_sha
                or approval.get("max_training_cells") != 10
                or approval.get("max_wall_seconds") != 3600):
            problems.append("approval does not match the frozen protocol")
    else:
        problems.append("approval record missing")

    cells = {"train": [], "test": [], "validation": []}
    for dataset in DATASETS:
        for seed in SEEDS:
            dest = OUT / dataset / ("seed_" + str(seed))
            result_path, test_path = dest / "result.json", dest / "test.json"
            if not result_path.exists() or not test_path.exists():
                problems.append("missing result/test for " + dataset + "/" + str(seed))
                continue
            result, test = read_json(result_path), read_json(test_path)
            endpoint = dest / ("budget_" + str(POINTS[-1]) + ".pt")
            endpoint_sha = sha(endpoint) if endpoint.exists() else None
            train_ok = (result["status"] == "complete" and result["J"] == POINTS[-1]
                        and result["protocol_sha256"] == protocol_sha
                        and test["protocol_sha256"] == protocol_sha
                        and test["checkpoint_sha256"] == endpoint_sha)
            if not train_ok:
                problems.append("training identity mismatch for " + dataset + "/" + str(seed))
            cells["train"].append({"dataset": dataset, "seed": seed, "status": result["status"],
                                   "J": result["J"],
                                   "endpoint_path": str(endpoint.relative_to(REPO)),
                                   "endpoint_sha256": endpoint_sha,
                                   "samples_seen": result["samples_seen"],
                                   "vote_calls": result["vote_calls"],
                                   "elapsed_seconds": result["elapsed_seconds"],
                                   "pair_rng_sha256": result.get("pair_rng_sha256")})
            payload = load_tensor(endpoint)
            core = payload["core"]
            for metric in result["metrics"]:
                checkpoint = dest / ("budget_" + str(metric["J"]) + ".pt")
                saved = metric["validation"]
                recorded = load_tensor(checkpoint)
                predictions = recorded["predictions"]
                recomputed = {"n": int(predictions.numel()),
                              "ties": int((predictions == -1).sum()),
                              "prediction_sha256": tensor_sha(predictions)}
                ok = (recomputed["n"] == saved["n"] and recomputed["ties"] == saved["ties"]
                      and recomputed["prediction_sha256"] == saved["prediction_sha256"])
                if not ok:
                    problems.append("validation record mismatch at J=%d for %s/%d"
                                    % (metric["J"], dataset, seed))
                cells["validation"].append({"dataset": dataset, "seed": seed, "J": metric["J"],
                                            "n": recomputed["n"], "ties": recomputed["ties"],
                                            "accuracy": saved["accuracy"],
                                            "recomputed_matches": ok})
                del recorded
            raw = load_tensor(dest / "test_predictions.pt")
            pred, labels = raw["predictions"], raw["labels"]
            metrics = test["metrics"]
            test_ok = (tensor_sha(pred) == metrics["prediction_sha256"]
                       and tensor_sha(labels) == test["test_label_sha256"]
                       and metrics["n"] == len(labels)
                       and metrics["correct"] == int((pred == labels).sum())
                       and metrics["ties"] == int((pred == -1).sum())
                       and math.isclose(metrics["accuracy"],
                                        float((pred == labels).double().mean()),
                                        rel_tol=0, abs_tol=1e-12))
            if not test_ok:
                problems.append("test record mismatch for " + dataset + "/" + str(seed))
            cells["test"].append({"dataset": dataset, "seed": seed,
                                  "accuracy": metrics["accuracy"], "correct": metrics["correct"],
                                  "ties": metrics["ties"], "n": metrics["n"],
                                  "prediction_sha256": metrics["prediction_sha256"],
                                  "recomputed_matches": test_ok})
            del payload, raw

    reference = []
    for cell in protocol["reuse"]["cells"]:
        endpoint = REPO / cell["endpoint_path"]
        actual = sha(endpoint)
        ok = actual == cell["endpoint_sha256"]
        if not ok:
            problems.append("A reference endpoint changed: " + cell["endpoint_path"])
        reference.append({"dataset": cell["dataset"], "seed": cell["seed"],
                          "endpoint_path": cell["endpoint_path"],
                          "expected_sha256": cell["endpoint_sha256"], "actual_sha256": actual,
                          "match": ok})

    ledger = read_json(OUT / "ledger.json") if (OUT / "ledger.json").exists() else {}
    audit = {
        "passed": not problems,
        "scope": "saved RAND artifacts only; zero new model predictions or training",
        "protocol_sha256": protocol_sha,
        "approval_sha256": (sha(OUT / "approval.json") if (OUT / "approval.json").exists() else None),
        "approval_user_instruction": approval.get("user_instruction") if approval else None,
        "ledger_status": ledger.get("status"),
        "ledger_started_at_unix": ledger.get("started_at_unix"),
        "ledger_elapsed_window_seconds": ledger.get("elapsed_window_seconds"),
        "source_hashes": source_hashes,
        "training_cells": len(cells["train"]), "validation_records": len(cells["validation"]),
        "test_records": len(cells["test"]), "reference_endpoints": len(reference),
        "cells": cells, "reference": reference,
        "problems": problems,
        "new_training": 0, "new_model_evaluations": 0,
    }
    path = OUT / "artifact_audit.json"
    if path.exists():
        raise SystemExit("artifact_audit.json already exists; refusing to overwrite")
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": audit["passed"], "problems": problems,
                      "training_cells": audit["training_cells"],
                      "validation_records": audit["validation_records"],
                      "test_records": audit["test_records"]}, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
