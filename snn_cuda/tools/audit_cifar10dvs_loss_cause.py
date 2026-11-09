"""Read-only audit of CIFAR10-DVS loss-cause control outputs."""
from pathlib import Path
import json
import math
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FULL, LocalConv, OUT as LEARNED, SEEDS, embed_all, image_of, quantize,
)
from snn_cuda.experiments.run_cifar10dvs_loss_cause import (
    FEATURES, J, OUT, a_path, float_evaluate, scramble,
)
from snn_cuda.experiments.run_cifar10dvs_loss_cause_test import test_artifacts
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, sha,
)
from snn_cuda.tc_crp_core import TCCRPCore


def main():
    torch.set_num_threads(4)
    dev_protocol = read_json(OUT / "protocol.json")
    test_protocol = read_json(OUT / "test_protocol.json")
    dev_ledger = read_json(OUT / "ledger.json")
    test_ledger = read_json(OUT / "test_ledger.json")
    assert dev_ledger["status"] == test_ledger["status"] == "complete"
    assert test_ledger["started_at_unix"] > dev_ledger["all_training_finished_at_unix"]
    assert sha(FULL / "test.pt") == dev_protocol["test_cache_sha256"] == test_protocol["test_cache_sha256"]
    for key, path in test_artifacts().items():
        assert sha(path) == test_protocol["artifact_sha256"][key]

    train = load_tensor(FULL / "train.pt")
    test = load_tensor(FULL / "test.pt")
    ids = load_tensor(ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926/indices.pt")
    tr, val = ids["train"], ids["validation"]
    assert len(tr) == 8100 and len(val) == 900
    assert len(set(tr.tolist()) & set(val.tolist())) == 0
    permutation = load_tensor(OUT / "spatial_permutation.pt")
    assert permutation.shape == (1024,)
    assert torch.equal(torch.sort(permutation).values, torch.arange(1024))

    validation_checked = test_checked = 0
    for name in FEATURES:
        if name == "raw":
            qtrain, qval, qtest = train["x"][tr], train["x"][val], test["x"]
            float_val = image_of(qval).flatten(1)
            float_test = image_of(qtest).flatten(1)
        else:
            location = LEARNED if name == "learned_conv" else OUT / name
            saved_train = load_tensor(location / "quantized_train.pt")
            saved_val = load_tensor(location / "quantized_validation.pt")
            saved_test = load_tensor(OUT / name / "quantized_test.pt")
            assert torch.equal(saved_train["y"], train["y"][tr])
            assert torch.equal(saved_val["y"], train["y"][val])
            assert torch.equal(saved_test["y"], test["y"])
            assert torch.equal(saved_train["row_ids"], tr)
            assert torch.equal(saved_val["row_ids"], val)
            qtrain, qval, qtest = saved_train["x"], saved_val["x"], saved_test["x"]
            assert qtrain.dtype == qval.dtype == qtest.dtype == torch.int32
            assert 0 <= int(qtrain.min()) <= int(qtrain.max()) <= 1024
            assert 0 <= int(qval.min()) <= int(qval.max()) <= 1024
            assert 0 <= int(qtest.min()) <= int(qtest.max()) <= 1024
            front = LocalConv().eval()
            front.load_state_dict(load_tensor(location / "frontend.pt")["state_dict"])
            source_train = image_of(train["x"][tr])
            source_val = image_of(train["x"][val])
            source_test = image_of(test["x"])
            if name == "scrambled_conv":
                source_train = scramble(source_train, permutation)
                source_val = scramble(source_val, permutation)
                source_test = scramble(source_test, permutation)
            with torch.no_grad():
                embed_train = embed_all(front, source_train)
                embed_val = embed_all(front, source_val)
                embed_test = embed_all(front, source_test)
            scale = (read_json(LEARNED / "ledger.json")["quantization"]["scale"]
                     if name == "learned_conv" else dev_ledger["stages"][name]["scale"])
            rank = math.ceil(0.999 * embed_train.numel())
            assert float(torch.kthvalue(embed_train.flatten(), rank).values) == scale
            assert torch.equal(quantize(embed_train, scale), qtrain)
            assert torch.equal(quantize(embed_val, scale), qval)
            assert torch.equal(quantize(embed_test, scale), qtest)
            float_val, float_test = qval.float() / 1024, qtest.float() / 1024

        for split, features, float_features, labels, ledger, prefix in (
            ("validation", qval, float_val, train["y"][val], dev_ledger, "validation"),
            ("test", qtest, float_test, test["y"], test_ledger, "evaluations"),
        ):
            metrics, pred = float_evaluate(OUT / name / "float_head.pt", float_features, labels)
            saved = load_tensor(OUT / name / f"{split}_float_predictions.pt")
            assert torch.equal(pred, saved["predictions"])
            assert torch.equal(saved["labels"], labels)
            assert metrics == ledger[prefix][f"{name}/float_linear"]
            for seed in SEEDS:
                state = load_tensor(a_path(name, seed))
                core = TCCRPCore.from_state_dict(state["core"])
                core.check_invariants()
                assert core.J == J and core.config["method"] == "A"
                assert torch.equal(core.W.sum(1), torch.zeros(10, dtype=core.W.dtype))
                metrics, pred = evaluate(features, labels, core.W)
                saved = load_tensor(OUT / name / f"{split}_A_{seed}_predictions.pt")
                assert torch.equal(pred, saved["predictions"])
                assert torch.equal(saved["labels"], labels)
                assert metrics == ledger[prefix][f"{name}/A/{seed}"]
            if split == "validation":
                validation_checked += 4
            else:
                test_checked += 4

    print(json.dumps(dict(status="passed", validation_predictions=validation_checked,
                          test_predictions=test_checked,
                          quantized_representations_recomputed=3,
                          test_started_after_all_training=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
