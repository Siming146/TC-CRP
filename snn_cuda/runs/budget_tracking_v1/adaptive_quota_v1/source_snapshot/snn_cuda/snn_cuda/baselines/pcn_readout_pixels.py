"""官方 Readout + 延迟编码像素（README 独立用法）。CSNN 编译失败时的对照路径。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from torchvision import datasets

REPO = Path(__file__).resolve().parents[3]
PCN = REPO / "third_party" / "snn-pcn"
sys.path.insert(0, str(PCN / "readout"))

from spiking_readout.dataset import SpikingDataset  # type: ignore
from spiking_readout.readout import Readout, ReadoutParameters  # type: ignore

PCN_DIRNAME = {"mnist": "MNIST", "fmnist": "F-MNIST", "cifar10": "CIFAR10"}
RULE_FILE = {
    "s2stdp": "s2stdp.json",
    "s2stdp_pcn": "pcn-s2stdp.json",
    "sstdp": "sstdp.json",
    "rstdp": "rstdp.json",
}


def _xy(name: str, train: bool, root: Path):
    if name == "mnist":
        raw = datasets.MNIST(str(root), train=train, download=True)
        x = raw.data.numpy().reshape(len(raw), -1).astype(np.float32) / 255.0
        y = np.asarray(raw.targets)
    elif name == "fmnist":
        raw = datasets.FashionMNIST(str(root), train=train, download=True)
        x = raw.data.numpy().reshape(len(raw), -1).astype(np.float32) / 255.0
        y = np.asarray(raw.targets)
    else:
        raw = datasets.CIFAR10(str(root), train=train, download=True)
        rgb = np.asarray(raw.data, dtype=np.float32) / 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        x = gray.reshape(len(raw), -1)
        y = np.asarray(raw.targets)
    return (1.0 - x).astype(np.float32), y


def run_one(dataset: str, rule: str, seed: int, out_path: Path, data_root: Path, csnn: str) -> dict:
    np.random.seed(seed)
    x_tr, y_tr = _xy(dataset, True, data_root)
    x_te, y_te = _xy(dataset, False, data_root)
    n_val = 1000
    trainset = SpikingDataset().init_from_numpy(x_tr[n_val:], y_tr[n_val:], max_time=1)
    valset = SpikingDataset().init_from_numpy(x_tr[:n_val], y_tr[:n_val], max_time=1)
    testset = SpikingDataset().init_from_numpy(x_te, y_te, max_time=1)
    cfg_path = PCN / "scripts" / "config" / PCN_DIRNAME[dataset] / csnn / RULE_FILE[rule]
    cfg = ReadoutParameters.from_json(str(cfg_path))
    cfg.seed = seed
    model = Readout(cfg, trainset.shape[1], 10)
    t0 = time.time()
    model.fit(train_dataset=trainset, val_dataset=valset, test_dataset=None)
    acc = float(model.predict(testset))
    result = {
        "method": rule, "dataset": dataset, "seed": seed,
        "protocol": "official_readout_pixels",
        "metric_kind": "ttfs_wta",
        "acc": acc,
        "elapsed_seconds": time.time() - t0,
        "config": str(cfg_path.name),
        "note": "官方 Readout，延迟编码像素，未经 CSNN",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{rule} {dataset} acc={acc:.4f}", flush=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--rule", required=True, choices=list(RULE_FILE))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csnn", default="csnn-128")
    p.add_argument("--out", default=None)
    p.add_argument("--data_root", default=None)
    args = p.parse_args(argv)
    root = Path(args.data_root) if args.data_root else REPO / "data"
    out = Path(args.out) if args.out else Path("runs/compare") / f"{args.rule}_pixels" / args.dataset / f"seed_{args.seed}.json"
    run_one(args.dataset, args.rule, args.seed, out, root, args.csnn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
