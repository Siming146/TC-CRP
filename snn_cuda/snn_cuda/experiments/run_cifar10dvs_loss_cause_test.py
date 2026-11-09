"""One locked test pass for the CIFAR10-DVS accuracy-loss controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FULL, LocalConv, OUT as LEARNED, SEEDS, embed_all, image_of, quantize,
)
from snn_cuda.experiments.run_cifar10dvs_loss_cause import (
    FEATURES, J, OUT, a_path, fixed_artifacts, float_evaluate, scramble,
)
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_loss_cause_test.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_loss_cause_test_protocol_20260926.md"


def test_artifacts() -> dict[str, Path]:
    paths = dict(fixed_artifacts())
    paths["development_protocol"] = OUT / "protocol.json"
    paths["development_ledger"] = OUT / "ledger.json"
    paths["development_summary"] = OUT / "development_summary.json"
    paths["spatial_permutation"] = OUT / "spatial_permutation.pt"
    for name in FEATURES:
        paths[f"{name}_float"] = OUT / name / "float_head.pt"
    for name in ("random_conv", "scrambled_conv"):
        paths[f"{name}_front"] = OUT / name / "frontend.pt"
        paths[f"{name}_quantized_train"] = OUT / name / "quantized_train.pt"
        paths[f"{name}_quantized_validation"] = OUT / name / "quantized_validation.pt"
        for seed in SEEDS:
            paths[f"{name}_A_{seed}"] = a_path(name, seed)
    return paths


def freeze() -> dict:
    path = OUT / "test_protocol.json"
    if path.exists():
        raise RuntimeError("Attribution test protocol already frozen")
    development = read_json(OUT / "ledger.json")
    if development["status"] != "complete" or "all_training_finished_at_unix" not in development:
        raise RuntimeError("All control training must finish before test freeze")
    dev_protocol = read_json(OUT / "protocol.json")
    if sha(FULL / "test.pt") != dev_protocol["test_cache_sha256"]:
        raise RuntimeError("Historical test cache identity changed")
    protocol = dict(schema="cifar10dvs-loss-cause-test-v1", test_rows_expected=1000,
                    representations=list(FEATURES), heads=["A", "float_linear"],
                    A_seeds=list(SEEDS), J=J, no_retraining=True,
                    test_cache_sha256=dev_protocol["test_cache_sha256"],
                    source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC)},
                    artifact_sha256={key: sha(path) for key, path in test_artifacts().items()})
    write_json(path, protocol)
    return protocol


def check_frozen(protocol: dict) -> None:
    if sha(FULL / "test.pt") != protocol["test_cache_sha256"]:
        raise RuntimeError("Historical test cache changed")
    for path, digest in protocol["source_sha256"].items():
        if sha(REPO / path) != digest:
            raise RuntimeError("Frozen test source changed: " + path)
    for key, path in test_artifacts().items():
        if sha(path) != protocol["artifact_sha256"][key]:
            raise RuntimeError("Frozen test artifact changed: " + key)


def run() -> dict:
    protocol = read_json(OUT / "test_protocol.json")
    check_frozen(protocol)
    with stage_lock(OUT / "test_stage.lock"):
        if (OUT / "test_ledger.json").exists():
            raise RuntimeError("Attribution test already started")
        started = time.time()
        ledger = dict(status="running", started_at_unix=started,
                      test_cache_sha256=protocol["test_cache_sha256"],
                      representations={}, evaluations={})
        write_json(OUT / "test_ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            test = load_tensor(FULL / "test.pt")
            raw, y = test["x"], test["y"]
            if (raw.dtype != torch.int32 or raw.shape != (1000, 2048) or y.shape != (1000,) or
                    not torch.equal(torch.bincount(y, minlength=10), torch.full((10,), 100))):
                raise RuntimeError("Unexpected historical test data")
            image = image_of(raw)
            q = {"raw": raw}
            front_locations = {
                "random_conv": OUT / "random_conv" / "frontend.pt",
                "scrambled_conv": OUT / "scrambled_conv" / "frontend.pt",
                "learned_conv": LEARNED / "frontend.pt",
            }
            scales = {
                "random_conv": read_json(OUT / "ledger.json")["stages"]["random_conv"]["scale"],
                "scrambled_conv": read_json(OUT / "ledger.json")["stages"]["scrambled_conv"]["scale"],
                "learned_conv": read_json(LEARNED / "ledger.json")["quantization"]["scale"],
            }
            permutation = load_tensor(OUT / "spatial_permutation.pt")
            if permutation.shape != (1024,) or not torch.equal(torch.sort(permutation).values,
                                                                  torch.arange(1024)):
                raise ArithmeticError("Frozen spatial permutation invalid")
            for name in FEATURES[1:]:
                front = LocalConv().eval()
                front.load_state_dict(load_tensor(front_locations[name])["state_dict"])
                input_image = scramble(image, permutation) if name == "scrambled_conv" else image
                with torch.no_grad():
                    embedding = embed_all(front, input_image)
                q[name] = quantize(embedding, scales[name])
                save_tensor(OUT / name / "quantized_test.pt", dict(x=q[name], y=y))
                ledger["representations"][name] = dict(scale=scales[name],
                    quantized_test_sha256=sha(OUT / name / "quantized_test.pt"))
                write_json(OUT / "test_ledger.json", ledger)

            for name in FEATURES:
                float_x = image.flatten(1) if name == "raw" else q[name].float() / 1024
                metrics, pred = float_evaluate(OUT / name / "float_head.pt", float_x, y)
                key = f"{name}/float_linear"
                save_tensor(OUT / name / "test_float_predictions.pt",
                            dict(predictions=pred, labels=y))
                ledger["evaluations"][key] = metrics
                write_json(OUT / "test_ledger.json", ledger)
                for seed in SEEDS:
                    path = a_path(name, seed)
                    state = load_tensor(path)
                    core = TCCRPCore.from_state_dict(state["core"])
                    core.check_invariants()
                    if core.J != J or core.config["method"] != "A":
                        raise ArithmeticError("Frozen A head identity changed")
                    metrics, pred = evaluate(q[name], y, core.W)
                    key = f"{name}/A/{seed}"
                    save_tensor(OUT / name / f"test_A_{seed}_predictions.pt",
                                dict(predictions=pred, labels=y))
                    ledger["evaluations"][key] = metrics
                    write_json(OUT / "test_ledger.json", ledger)
                print(json.dumps(dict(representation=name,
                    float_accuracy=ledger["evaluations"][f"{name}/float_linear"]["accuracy"],
                    A_accuracies=[ledger["evaluations"][f"{name}/A/{seed}"]["accuracy"]
                                  for seed in SEEDS])), flush=True)
            ledger["status"] = "complete"
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "test_ledger.json", ledger)
            return summarize()
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "test_ledger.json", ledger)
            raise


def summarize() -> dict:
    ledger = read_json(OUT / "test_ledger.json")
    if ledger["status"] != "complete":
        raise RuntimeError("Attribution test incomplete")
    rows = {}
    for name in FEATURES:
        a = {str(seed): ledger["evaluations"][f"{name}/A/{seed}"]["accuracy"] for seed in SEEDS}
        rows[name] = dict(A_by_seed=a, A_mean=sum(a.values()) / len(a),
                          float_linear=ledger["evaluations"][f"{name}/float_linear"]["accuracy"])
    contrasts = {}
    for label, left, right in (
        ("natural_minus_scrambled", "learned_conv", "scrambled_conv"),
        ("learned_minus_random", "learned_conv", "random_conv"),
        ("learned_minus_raw", "learned_conv", "raw"),
    ):
        differences = {str(seed): rows[left]["A_by_seed"][str(seed)] -
                       rows[right]["A_by_seed"][str(seed)] for seed in SEEDS}
        contrasts[label] = dict(by_seed=differences,
                                mean=sum(differences.values()) / len(differences))
    for name in FEATURES:
        contrasts[f"{name}_float_minus_A"] = rows[name]["float_linear"] - rows[name]["A_mean"]
    result = dict(schema="cifar10dvs-loss-cause-test-v1", test_rows=1000, rows=rows,
                  contrasts=contrasts, no_retraining=True)
    write_json(OUT / "test_summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
