"""Read-only recomputation audit for the locked conv plus A test evaluation."""
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    LocalConv, OUT as DEV, PRIOR, SEEDS, frontend_predictions, image_of, quantize,
)
from snn_cuda.experiments.run_cifar10dvs_conv_holdout import (
    FULL, J, OUT, checkpoint_paths,
)
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, sha,
)
from snn_cuda.tc_crp_core import TCCRPCore


def main():
    torch.set_num_threads(4)
    protocol = read_json(OUT / "protocol.json")
    ledger = read_json(OUT / "ledger.json")
    assert ledger["status"] == "complete"
    assert sha(FULL / "test.pt") == protocol["test_cache_sha256"]
    for key, path in checkpoint_paths().items():
        assert sha(path) == protocol["frozen_artifact_sha256"][key]
    test = load_tensor(FULL / "test.pt")
    x, y = test["x"], test["y"]
    assert x.shape == (1000, 2048) and y.shape == (1000,)
    qtest = load_tensor(OUT / "quantized_test.pt")
    assert qtest["x"].dtype == torch.int32
    assert 0 <= int(qtest["x"].min()) <= int(qtest["x"].max()) <= 1024
    assert torch.equal(qtest["y"], y)
    assert sha(OUT / "quantized_test.pt") == ledger["quantized_test_sha256"]
    model = LocalConv().eval()
    model.load_state_dict(load_tensor(DEV / "frontend.pt")["state_dict"])
    image = image_of(x)
    with torch.no_grad():
        front_pred = frontend_predictions(model, image)
        embedding = torch.cat([model.embedding(image[i:i + 256])
                               for i in range(0, len(image), 256)])
    assert torch.equal(quantize(embedding, protocol["quantization_scale"]), qtest["x"])
    assert torch.equal(front_pred, load_tensor(OUT / "frontend_float_predictions.pt")["predictions"])
    assert int((front_pred == y).sum()) == ledger["evaluations"]["frontend_float"]["correct"]
    count = 0
    for seed in SEEDS:
        for kind, features in (("conv", qtest["x"]), ("raw", x)):
            key = f"{kind}_A_{seed}"
            state = load_tensor(checkpoint_paths()[key])
            core = TCCRPCore.from_state_dict(state["core"])
            core.check_invariants()
            assert core.J == J and core.config["method"] == "A"
            metrics, pred = evaluate(features, y, core.W)
            saved = load_tensor(OUT / f"{key}_predictions.pt")
            assert torch.equal(pred, saved["predictions"])
            assert torch.equal(y, saved["labels"])
            assert metrics["accuracy"] == ledger["evaluations"][key]["accuracy"]
            count += 1
    print(json.dumps(dict(status="passed", evaluated_head_predictions=count,
                          frontend_prediction_recomputed=True,
                          quantized_test_recomputed=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
