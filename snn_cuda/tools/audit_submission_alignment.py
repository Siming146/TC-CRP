"""Read saved records and check the submission evidence contract; never infer/train.

No torch, dataset deserialization, model calls, or writes to historical runs.
The output records file hashes and checks reported arithmetic, not new evidence.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[2]
BT = Path("snn_cuda/runs/budget_tracking_v1")
METHODS = ("A", "CUM", "H2")


def main(output):
    output = output.resolve()
    if not output.is_relative_to((ROOT / BT / "alignment_20260922").resolve()):
        raise ValueError("Output must stay in this alignment's isolated directory")
    if output.exists():
        raise FileExistsError(output)
    inputs = {}

    def digest(path):
        path = ROOT / path
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        result = h.hexdigest()
        inputs[path.relative_to(ROOT).as_posix()] = result
        return result

    def read(path):
        digest(path)
        return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))

    def close(a, b):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)

    image_dir = BT / "equal_j_v1_20260922"
    event_dir = BT / "events_minimal_v2_20260922"
    protocols = [read(d / "protocol.json") for d in (image_dir, event_dir)]
    sources = {}
    for protocol in protocols:
        for name, expected in protocol["source_sha256"].items():
            assert name not in sources or sources[name] == expected
            assert digest(name) == expected, name
            sources[name] = expected
    frozen = read(BT / "core_freeze_v1_20260922/verification.json")
    for name, expected in frozen["legacy_sha256"].items():
        assert digest(name) == expected, name
        sources[name] = expected

    image_summary = read(image_dir / "summary.json")
    image_audit = read(image_dir / "artifact_audit.json")
    assert image_summary["complete"] and image_audit["passed"]
    image_protocol_hash = digest(image_dir / "protocol.json")
    assert image_summary["protocol_sha256"] == image_protocol_hash
    assert image_audit["protocol_sha256"] == image_protocol_hash
    assert len(image_audit["all_checkpoints"]) == 90
    for checkpoint in image_audit["all_checkpoints"]:
        assert digest(checkpoint["path"]) == checkpoint["sha256"]
    image_cells = {}
    image_values = {}
    for dataset in protocols[0]["datasets"]:
        for method in METHODS:
            values = []
            for seed in protocols[0]["seeds"]:
                test = read(image_dir / method / dataset / f"seed_{seed}" / "test.json")
                metric = test["metrics"]
                assert test["J"] == protocols[0]["points"][-1] == 12748800
                assert test["protocol_sha256"] == image_protocol_hash
                assert metric["n"] == 10000
                close(metric["accuracy"], metric["correct"] / metric["n"])
                checkpoint = image_dir / method / dataset / f"seed_{seed}" / "budget_12748800.pt"
                assert inputs[checkpoint.as_posix()] == test["checkpoint_sha256"]
                row = next(r for r in image_audit["final_rows"] if
                           (r["dataset"], r["method"], r["seed"]) == (dataset, method, seed))
                close(row["test_accuracy"], metric["accuracy"])
                values.append(metric["accuracy"])
            key = f"{dataset}/{method}"
            image_values[key] = values
            image_cells[key] = dict(n=len(values), mean_percent=100*statistics.mean(values),
                                    sample_sd_percent=100*statistics.stdev(values))
    for name, result in image_summary["primary_contrasts"].items():
        dataset, contrast = name.split("/")
        lhs, rhs = contrast.split("-")
        differences = [a-b for a, b in zip(image_values[f"{dataset}/{lhs}"],
                                         image_values[f"{dataset}/{rhs}"])]
        for a, b in zip(differences, result["paired_differences"]):
            close(a, b)
        close(statistics.mean(differences), result["mean"])
        lo, hi = result["simultaneous_ci"]
        assert result["positive_lower_bound"] == (lo > 0)
        if contrast == "H2-CUM":
            assert result["excludes_gain_at_least_0_5pp"] == (hi < .005)
            assert result["equivalent_within_0_5pp"] == (lo > -.005 and hi < .005)

    event_summary = read(event_dir / "summary.json")
    event_audit = read(event_dir / "artifact_audit.json")
    event_protocol_hash = digest(event_dir / "protocol.json")
    assert event_summary["complete"] and event_audit["passed"]
    assert event_summary["protocol_sha256"] == event_audit["protocol_sha256"] == event_protocol_hash
    event_cells = {}
    for name, cell in event_summary["cells"].items():
        test = read(event_dir / name / "test.json")
        assert test["protocol_sha256"] == event_protocol_hash
        assert test["metrics"] == cell
        assert cell["n"] == 288
        close(cell["accuracy"], cell["correct"] / 288)
        if not name.startswith("RIDGE/"):
            assert digest(event_dir / name / "final.pt") == test["checkpoint_sha256"]
        event_cells[name] = cell["correct"]
    assert len(event_cells) == 10
    for method, cell in event_summary["methods"].items():
        values = [event_cells[f"{method}/seed_{s}"]/288 for s in protocols[1]["seeds"]]
        close(statistics.mean(values), cell["mean"])
        close(statistics.stdev(values), cell["sample_sd"])
    for contrast, cell in event_summary["contrasts"].items():
        lhs, rhs = contrast.split("-")
        differences = [(event_cells[f"{lhs}/seed_{s}"]-event_cells[f"{rhs}/seed_{s}"])/288
                       for s in protocols[1]["seeds"]]
        close(statistics.mean(differences), cell["mean"])
        close(statistics.stdev(differences), cell["sample_sd"])

    baseline = {}
    baseline_ids = (*METHODS, "float_linear_free", "perceptron_multiclass")
    for dataset in ("mnist", "fmnist"):
        hashes = {}
        for method in baseline_ids:
            values = []
            for seed in (2026, 1, 2):
                record = read(Path("snn_cuda/runs/publication_v24/compare_efficiency/P1") /
                              method / dataset / f"seed_{seed}.json")
                assert record["metric_kind"] == "unique_max_argmax"
                assert record["protocol"] == "P1" and len(record["history"]) == 20
                assert record["selected_test_acc"] is None
                assert record["call_counts"]["test_eval_calls"] == 0
                identity = record["feat_sha"], record["split_hash"]
                assert seed not in hashes or hashes[seed] == identity
                hashes[seed] = identity
                values.append(record["selected_val_acc"])
            baseline[f"{dataset}/{method}"] = dict(n=3, mean_validation_percent=100*statistics.mean(values))

    mechanism = read(Path("snn_cuda/runs/publication_v23/frozen_sequence/summary.json"))
    absolute_demand = {}
    for dataset in ("mnist", "fmnist"):
        record = read(BT / "frozen_sequence" / f"{dataset}_replay.json")
        total = sum(step["U_l1"] for step in record["steps"])
        active = sum(step["n_active_rows"] for step in record["steps"])
        assert total == record["aggr"]["H2"]["u_l1"]
        assert active == record["n_active_row_steps"]
        close(total/(active*256), record["demand_capacity_ratio_U"])
        absolute_demand[dataset] = dict(sum_of_batch_l1=total, active_row_steps=active,
                                        mean_absolute_demand_capacity_ratio=total/(active*256),
                                        not_net_demand_or_clearance_time=True)
    deletion = read(BT / "alignment_20260922/draft_deletion_manifest.json")
    assert deletion["status"] == "deleted" and deletion["all_targets_absent"]
    for name in ("docs/paper_draft_v0_1_20260921.md",
                 "docs/paper_draft_v0_1_20260921.md.bak", "paper_build"):
        assert not (ROOT / name).exists()
    # Final re-hash catches accidental edits to all sources inspected in this pass.
    for name, expected in list(inputs.items()):
        assert digest(name) == expected, name
    report = dict(passed=True, scope="saved JSON arithmetic and hashes only",
                  new_training=0, new_votes=0, new_model_evaluations=0, gpu_calls=0,
                  source_files_checked=len(sources), image_test_records=30,
                  image_checkpoint_hashes=90, event_test_records=10,
                  event_checkpoint_hashes=9, baseline_p1_records=30,
                  image_cells=image_cells, image_contrasts=image_summary["primary_contrasts"],
                  event_methods=event_summary["methods"], event_contrasts=event_summary["contrasts"],
                  baseline_p1=baseline, mechanism=mechanism, absolute_demand=absolute_demand,
                  input_sha256=inputs,
                  limitations=["Does not recompute predictions or replay training",
                               "Intervals and their protocol are retained, not reselected",
                               "Hash identity is not independent validation of historical execution"])
    report["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("passed", "source_files_checked", "image_test_records",
                      "image_checkpoint_hashes", "event_test_records", "event_checkpoint_hashes", "baseline_p1_records")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
