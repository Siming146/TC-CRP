"""CPU-only comparison of existing pilot/confirmation artifacts; never trains."""
import ast
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "snn_cuda/runs/budget_tracking_v1"
OUT = BASE / "posthoc_confirmation_diagnosis_20260919"


def main():
    if OUT.exists():
        raise RuntimeError("Refusing to overwrite existing diagnosis")
    torch.set_num_threads(2)
    manifest = {}

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def remember(path):
        manifest[str(path.relative_to(ROOT))] = digest(path)

    def read(path):
        remember(path)
        return json.loads(path.read_text())

    def load(path):
        remember(path)
        return torch.load(path, map_location="cpu", weights_only=False)

    analyses = {"pilot": read(BASE / "posthoc_20260919/analysis.json"),
                "confirmation_v1": read(BASE / "posthoc_confirmation_20260919/analysis.json")}
    protocols = {stage: read(BASE / stage / "protocol.json") for stage in analyses}
    old, new = protocols["pilot"], protocols["confirmation_v1"]
    fixed_keys = ("methods", "datasets", "batch", "k", "Q", "bound", "margin", "epochs_max",
                  "budget", "split", "order", "probe", "cache_paths", "cache_metadata",
                  "primary", "test", "execution", "commit")
    assert all(old[k] == new[k] for k in fixed_keys)
    assert all(new["sources"][k] == v for k, v in old["sources"].items())
    assert digest(BASE / "confirmation_v1/plan_snapshot.md") == new["plan_sha256"]
    assert digest(BASE / "confirmation_v1/approval.json") == new["approval_sha256"]
    remember(BASE / "confirmation_v1/plan_snapshot.md")
    remember(BASE / "confirmation_v1/approval.json")
    functions = {}
    for stage, filename in (("pilot", "run_budget_tracking_pilot.py"),
                            ("confirmation_v1", "run_budget_tracking_confirmation.py")):
        path = BASE / stage / "source_snapshot/snn_cuda/snn_cuda/experiments" / filename
        remember(path)
        source = path.read_text().replace('OUT / "pilot"', "OUT")
        functions[stage] = {n.name: ast.dump(n) for n in ast.parse(source).body
                            if isinstance(n, ast.FunctionDef)}
    assert all(functions["pilot"][f] == functions["confirmation_v1"][f]
               for f in ("load_data", "evaluate", "one_run"))

    summary = read(BASE / "confirmation_v1/summary.json")
    records = analyses["confirmation_v1"]["records"]
    scores = {(r["dataset"], r["seed"], r["method"]): r["accuracy"]
              for r in records if r["budget_fraction"] == 1}
    deltas = {d: [scores[d, s, "S-H2"] - scores[d, s, "H2"] for s in (17, 29, 43)]
              for d in ("mnist", "fmnist")}
    feedback = [scores["fmnist", s, "S-H2"] - scores["fmnist", s, "S-CUM"] for s in (17, 29, 43)]
    gate = all(v > 0 for v in deltas["fmnist"]) and sum(deltas["fmnist"]) / 3 >= .005 and sum(deltas["mnist"]) / 3 >= -.005
    feedback_gate = all(v > 0 for v in feedback) and sum(feedback) / 3 >= .005
    assert len(scores) == 18 and summary["complete"]
    assert gate == summary["resource_gate_passed"] and feedback_gate == summary["feedback_gate_passed"]
    for run in summary["runs"]:
        actual = read(BASE / "confirmation_v1" / run["method"] / run["dataset"] /
                      ("seed_" + str(run["seed"])) / "result.json")
        assert actual == run

    shared_panels, class_rows, trajectories = [], [], []
    for stage, analysis in analyses.items():
        for dataset in ("mnist", "fmnist"):
            for ref in ("H2", "S-CUM"):
                for fraction in (.25, .5, 1.):
                    group = [x for x in analysis["comparisons"] if x["dataset"] == dataset
                             and x["reference"] == ref and x["budget_fraction"] == fraction]
                    trajectories.append({"stage": stage, "dataset": dataset, "reference": ref,
                                         "fraction": fraction,
                                         "mean_delta_pp": sum(x["delta_pp"] for x in group) / len(group),
                                         "per_seed": [{"seed": x["seed"], "delta_pp": x["delta_pp"]} for x in group]})
                final = [x for x in analysis["comparisons"] if x["dataset"] == dataset
                         and x["reference"] == ref and x["budget_fraction"] == 1]
                for c in range(10):
                    class_rows.append({"stage": stage, "dataset": dataset, "reference": ref, "class": c,
                                       "mean_recall_delta_pp": sum(x["classes"][c]["delta_recall_pp"] for x in final) / len(final),
                                       "per_seed": [{"seed": x["seed"], **x["classes"][c]} for x in final]})

    for dataset in ("mnist", "fmnist"):
        pack = load(ROOT / new["cache_paths"][dataset])
        labels = pack["y_all"].long()
        del pack
        predictions = {}
        for stage, seeds in (("pilot", (2026, 1)), ("confirmation_v1", (17, 29, 43))):
            for seed in seeds:
                for method in ("H2", "S-H2"):
                    checkpoint = load(BASE / stage / method / dataset / ("seed_" + str(seed)) / "budget_3187200.pt")
                    ids, pred = checkpoint["val_cache_row_ids"], checkpoint["predictions"]
                    lookup = torch.full((len(labels),), -2, dtype=torch.int64)
                    lookup[ids] = pred
                    predictions[seed, method] = lookup
        for old_seed in (2026, 1):
            for new_seed in (17, 29, 43):
                mask = (predictions[old_seed, "H2"] != -2) & (predictions[new_seed, "H2"] != -2)
                n = int(mask.sum())
                changes = []
                for seed in (old_seed, new_seed):
                    sh2 = predictions[seed, "S-H2"][mask].eq(labels[mask])
                    h2 = predictions[seed, "H2"][mask].eq(labels[mask])
                    changes.append(100 * float((sh2.double() - h2.double()).mean()))
                shared_panels.append({"dataset": dataset, "old_seed": old_seed, "new_seed": new_seed,
                                      "shared_validation_n": n, "old_delta_pp": changes[0], "new_delta_pp": changes[1],
                                      "change_pp": changes[1] - changes[0]})
    assert all(digest(ROOT / p) == h for p, h in manifest.items())
    payload = {"new_training": 0, "gpu_used": False, "new_test_evaluations": 0,
               "checks": {"same_fixed_configuration": True, "original_sources_unchanged_in_new_snapshot": True,
                          "same_training_computation_ast": True, "frozen_plan_approval_hashes_match": True,
                          "summary_matches_raw_runs_and_recomputed_gate": True, "inputs_unchanged": True},
               "resource_gate_passed": gate, "feedback_gate_passed": feedback_gate,
               "trajectories": trajectories, "class_rows": class_rows, "shared_validation_panels": shared_panels,
               "source_manifest": manifest, "script_sha256": digest(Path(__file__)),
               "limits": ["post-hoc validation-only diagnosis", "panels overlap; not independent replicates",
                          "shared-panel comparison controls evaluation membership only, not training split or order",
                          "no new checkpoint selection, training, or causal intervention"]}
    OUT.mkdir()
    with (OUT / "diagnosis.json").open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUT / "diagnosis.json"), "checks": payload["checks"],
                      "panels": shared_panels}, indent=2))


if __name__ == "__main__":
    main()
