"""Read-only audit of the frozen CIFAR10-DVS conv plus A development run."""
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FRONT_SEED, LocalConv, OUT, POINTS, SEEDS, frontend_predictions, image_of,
)
from snn_cuda.experiments.run_equal_j_confirmation import evaluate, load_tensor, read_json
from snn_cuda.tc_crp_core import TCCRPCore


def main():
    torch.set_num_threads(4)
    qtr = load_tensor(OUT / "quantized_train.pt")
    qv = load_tensor(OUT / "quantized_validation.pt")
    assert qtr["x"].shape == (8100, 2048) and qv["x"].shape == (900, 2048)
    assert qtr["x"].dtype == torch.int32 and qv["x"].dtype == torch.int32
    assert 0 <= int(qtr["x"].min()) <= int(qtr["x"].max()) <= 1024
    assert 0 <= int(qv["x"].min()) <= int(qv["x"].max()) <= 1024
    assert len(set(qtr["row_ids"].tolist()) & set(qv["row_ids"].tolist())) == 0
    assert len(torch.unique(torch.cat((qtr["row_ids"], qv["row_ids"])))) == 9000

    first_train = load_tensor(ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925/train.pt")
    assert torch.equal(qtr["y"], first_train["y"][qtr["row_ids"]])
    assert torch.equal(qv["y"], first_train["y"][qv["row_ids"]])

    front_saved = load_tensor(OUT / "frontend.pt")
    assert front_saved["seed"] == FRONT_SEED
    model = LocalConv().eval()
    model.load_state_dict(front_saved["state_dict"])
    with torch.no_grad():
        recomputed = frontend_predictions(model, image_of(first_train["x"][qv["row_ids"]]))
    front_predictions = load_tensor(OUT / "frontend_validation_predictions.pt")
    assert torch.equal(recomputed, front_predictions["predictions"])
    assert torch.equal(front_predictions["labels"], qv["y"])

    checked = 0
    for seed in SEEDS:
        for point in POINTS:
            location = OUT / "A" / f"seed_{seed}"
            state = load_tensor(location / f"budget_{point}.pt")
            core = TCCRPCore.from_state_dict(state["core"])
            core.check_invariants()
            assert core.J == point and core.config["method"] == "A"
            assert torch.equal(core.W.sum(1), torch.zeros(10, dtype=core.W.dtype))
            assert int(core.W.abs().max()) < 10**9
            metrics, predictions = evaluate(qv["x"], qv["y"], core.W)
            saved = load_tensor(location / f"validation_{point}_predictions.pt")
            receipt = read_json(location / f"validation_{point}.json")
            assert torch.equal(predictions, saved["predictions"])
            assert torch.equal(saved["labels"], qv["y"])
            assert metrics == receipt["metrics"]
            checked += 1

    ledger = read_json(OUT / "ledger.json")
    assert ledger["status"] == "complete"
    report = dict(status="passed", checkpoint_and_prediction_pairs=checked,
                  frontend_predictions_recomputed=True, input_train_rows=8100,
                  input_validation_rows=900, original_test_rows_loaded=0,
                  cpu_window_seconds=ledger["elapsed_window_seconds"])
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
