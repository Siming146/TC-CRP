"""Read-only audit of matched CIFAR10-DVS baseline training rates."""
from pathlib import Path
import json
import math
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_baseline_rate import (
    OUT, evaluate_nn, make_model,
)
from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FULL, OUT as CONV, PRIOR, image_of,
)
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, sha,
)
from snn_cuda.tc_crp_core import TCCRPCore


def main():
    torch.set_num_threads(4)
    protocol = read_json(OUT / "protocol.json")
    ledger = read_json(OUT / "ledger.json")
    summary = read_json(OUT / "summary.json")
    assert ledger["status"] == "complete"
    assert sha(FULL / "train.pt") == protocol["train_sha256"]
    assert sha(PRIOR / "indices.pt") == protocol["split_sha256"]
    for path, digest in protocol["source_sha256"].items():
        assert sha(ROOT / path) == digest
    data = load_tensor(FULL / "train.pt")
    ids = load_tensor(PRIOR / "indices.pt")
    train, val = ids["train"], ids["validation"]
    assert len(train) == 8100 and len(val) == 900
    yv = data["y"][val]
    xv = data["x"][val]
    assert len(set(train.tolist()) & set(val.tolist())) == 0
    a_state = load_tensor(OUT / "A" / "final.pt")
    core = TCCRPCore.from_state_dict(a_state["core"])
    core.check_invariants()
    assert core.J == 1_966_080 and core.config["method"] == "A"
    assert evaluate(xv, yv, core.W)[0] == ledger["validation"]["A"]
    assert torch.equal(core.W, TCCRPCore.from_state_dict(
        load_tensor(PRIOR / "first/seed_101/budget_1966080.pt")["core"]).W)
    for name in ("float_linear", "mlp", "cnn"):
        model = make_model(name).eval()
        state = load_tensor(OUT / name / "model.pt")
        model.load_state_dict(state["state_dict"])
        features = image_of(xv)
        if name != "cnn":
            features = features.flatten(1)
        assert evaluate_nn(model, features, yv) == ledger["validation"][name]
        info = ledger["methods"][name]
        assert info["samples_seen"] == 8100 * info["epochs"]
        assert math.isclose(info["samples_per_second"],
                            info["samples_seen"] / info["train_seconds"])
        assert sha(OUT / name / "model.pt") == info["checkpoint_sha256"]
    for new_name, old_path in (
        ("float_linear", ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_loss_cause_20260926/raw/float_head.pt"),
        ("cnn", CONV / "frontend.pt"),
    ):
        new = load_tensor(OUT / new_name / "model.pt")["state_dict"]
        old = load_tensor(old_path)["state_dict"]
        assert new.keys() == old.keys()
        assert all(torch.equal(new[key], old[key]) for key in new)
    assert all(math.isclose(summary["rows"][name]["validation_accuracy"],
                            ledger["validation"][name]["accuracy"])
               for name in protocol["methods"])
    print(json.dumps(dict(status="passed", methods=protocol["methods"],
                          validation_recomputed=4,
                          float_linear_and_cnn_reproduced_prior_weights=True,
                          original_test_rows_loaded=0)))


if __name__ == "__main__":
    main()
