"""Read-only reuse audit: can confirmation_v1's S-H2 arm be the comparison?

Compares the two frozen protocols on every field that affects the learning
problem, the shared source hashes, and the per-dataset identity of the reused
runs against the adaptive runs. Writes a JSON verdict; changes nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "snn_cuda/runs/budget_tracking_v1"
sys.path.insert(0, str(REPO / "snn_cuda"))

from snn_cuda.experiments.run_budget_tracking_adaptive import sha  # noqa: E402

#: Fields that must agree for the two arms to answer the same question.
PROBLEM_FIELDS = ("batch", "k", "Q", "bound", "margin", "epochs_max", "budget",
                  "split", "order", "probe", "primary", "test", "execution", "commit")
IDENTITY_FIELDS = ("dataset", "seed", "N_train", "N_val", "feature_sha", "label_sha",
                   "split_sha", "cache_file_sha")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-root", default="adaptive_quota_v1",
                        help="stage directory holding the candidate arm")
    parser.add_argument("--out", type=Path,
                        default=BASE / "adaptive_quota_v1/reuse_audit.json")
    args = parser.parse_args()
    start = time.time()
    old_out = BASE / "confirmation_v1"
    new_out = BASE / args.new_root
    old_protocol = json.loads((old_out / "protocol.json").read_text())
    new_protocol = json.loads((new_out / "protocol.json").read_text())

    fields = {name: {"confirmation_v1": old_protocol.get(name),
                     "adaptive_quota_v1": new_protocol.get(name),
                     "match": old_protocol.get(name) == new_protocol.get(name)}
              for name in PROBLEM_FIELDS}
    shared = sorted(set(old_protocol["sources"]) & set(new_protocol["sources"]))
    differing = [name for name in shared
                 if old_protocol["sources"][name] != new_protocol["sources"][name]]
    changed_on_disk = [name for name in shared if sha(REPO / name) != new_protocol["sources"][name]]

    reused, adaptive, problems = {}, {}, []
    for dataset in ("mnist", "fmnist"):
        for label, root, method in (("confirmation_v1", old_out, "S-H2"),
                                    ("adaptive_quota_v1", new_out, "S-H2-ada")):
            path = root / method / dataset / "seed_17/result.json"
            if not path.exists():
                problems.append(f"missing {path.relative_to(REPO)}")
                continue
            result = json.loads(path.read_text())
            diag = result["diagnostics"]
            record = {"status": result["status"], "J": result["J"], "B": result["B"],
                      "J_equals_B": result["J"] == result["B"],
                      "identity_max_error": diag["identity_max_error"],
                      "rowsum_max_abs": diag["rowsum_max_abs"],
                      "test_calls": result["test_calls"],
                      "identity": {k: result["identity"][k] for k in IDENTITY_FIELDS}}
            (reused if label == "confirmation_v1" else adaptive)[dataset] = record

    identity_match = {}
    for dataset in ("mnist", "fmnist"):
        if dataset in reused and dataset in adaptive:
            identity_match[dataset] = all(
                reused[dataset]["identity"][k] == adaptive[dataset]["identity"][k]
                for k in IDENTITY_FIELDS)
    for dataset, record in reused.items():
        if not (record["J_equals_B"] and record["identity_max_error"] == 0
                and record["rowsum_max_abs"] == 0 and record["test_calls"] == 0):
            problems.append(f"reused {dataset} S-H2 arm fails a reuse condition")

    verdict = {
        "kind": "reuse audit: confirmation_v1 S-H2 as the adaptive-quota comparison arm",
        "generated_at_unix": time.time(), "device": "cpu",
        "problem_fields_match": all(f["match"] for f in fields.values()),
        "shared_source_files": len(shared),
        "shared_source_hashes_differing": differing,
        "shared_source_changed_on_disk": changed_on_disk,
        "identity_fields_match": identity_match,
        "fields": fields, "reused_arm": reused, "adaptive_arm": adaptive,
        "problems": problems,
        "reusable": (all(f["match"] for f in fields.values()) and not differing
                     and not changed_on_disk and all(identity_match.values())
                     and not problems),
        "required_approval_for_next_stage": "none granted: 2-task x 3-seed expansion is not approved",
        "elapsed_seconds": time.time() - start,
    }
    args.out.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: verdict[k] for k in (
        "problem_fields_match", "shared_source_files", "shared_source_hashes_differing",
        "shared_source_changed_on_disk", "identity_fields_match", "reusable", "problems")},
        indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
