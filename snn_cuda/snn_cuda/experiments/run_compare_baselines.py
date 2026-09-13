"""外部对比实验入口。每个方法独立写出 ``runs/compare/<method>/<dataset>/seed_*.json``。

不改 TC-CRP 学习规则，不写 ``runs/agg_iter/``。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_SNN = Path(__file__).resolve().parents[2]          # snn_cuda/
REPO = REPO_SNN.parent
THIRD = REPO / "third_party"
COMPARE = REPO_SNN / "runs" / "compare"

DATASET_ALIASES = {"mnist": "mnist", "fmnist": "fmnist", "fashion-mnist": "fmnist", "cifar10": "cifar10"}
PCN_DIRNAME = {"mnist": "MNIST", "fmnist": "F-MNIST", "cifar10": "CIFAR10"}
PCN_RULE_FILE = {
    "s2stdp": "s2stdp.json",
    "s2stdp_pcn": "pcn-s2stdp.json",
    "sstdp": "sstdp.json",
    "rstdp": "rstdp.json",
}


def _dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_tccrp(dataset: str, seed: int, epochs: int, max_train, extra: list[str]) -> Path:
    out = COMPARE / "tccrp" / dataset / f"seed_{seed}.json"
    tag = f"compare_{dataset}"
    cmd = [
        sys.executable, "-m", "snn_cuda.experiments.run_tccrp",
        "--dataset", dataset, "--tag", tag, "--out_dir", str(COMPARE / "_tccrp_raw"),
        "--seed", str(seed), "--epochs", str(epochs), "--batch", "128",
        "--mu_max", "4", "--tau_ticks", "200", "--v_th", "24", "--v_th_hidden", "8",
        "--theta_spread", "4", "--hidden_theta_spread", "0", "--freeze_hidden",
        "--neuron_model", "bio",
    ]
    if max_train:
        cmd += ["--max_train", str(max_train)]
    cmd += extra
    t0 = time.time()
    subprocess.check_call(cmd, cwd=str(REPO_SNN))
    raw = COMPARE / "_tccrp_raw" / tag / f"seed_{seed}.json"
    data = json.loads(raw.read_text(encoding="utf-8"))
    payload = {
        "method": "tccrp", "dataset": dataset, "seed": seed, "protocol": "best_config",
        "metric_kind": "ttfs",
        "acc": data["test"]["acc"],
        "silent_rate": data["test"]["silent_rate"],
        "tie_rate": data["test"]["tie_rate"],
        "elapsed_seconds": time.time() - t0,
        "source": str(raw),
    }
    _dump(out, payload)
    return out


def run_stidi(dataset: str, seed: int, epochs: int, max_train, device: str) -> Path:
    out = COMPARE / "stidi_bp" / dataset / f"seed_{seed}.json"
    cmd = [
        sys.executable, "-m", "snn_cuda.baselines.stidi_bp",
        "--dataset", dataset, "--seed", str(seed), "--epochs", str(epochs),
        "--device", device, "--out", str(out),
    ]
    if max_train:
        cmd += ["--max_train", str(max_train)]
    subprocess.check_call(cmd, cwd=str(REPO_SNN))
    return out


def run_tet(dataset: str, seed: int, epochs: int, device: str) -> Path:
    out = COMPARE / "tet" / dataset / f"seed_{seed}.json"
    cmd = [
        sys.executable, "-m", "snn_cuda.baselines.tet_static",
        "--dataset", dataset, "--seed", str(seed), "--epochs", str(epochs),
        "--device", device, "--out", str(out),
        "--data_root", str(REPO / "data"),
    ]
    subprocess.check_call(cmd, cwd=str(REPO_SNN))
    return out


def run_balancing(dataset: str, seed: int, epochs: int, device: str) -> Path:
    out = COMPARE / "synaptic_balancing" / dataset / f"seed_{seed}.json"
    cmd = [
        sys.executable, "-m", "snn_cuda.baselines.synaptic_balancing_run",
        "--dataset", dataset, "--seed", str(seed), "--epochs", str(epochs),
        "--device", device, "--out", str(out),
    ]
    subprocess.check_call(cmd, cwd=str(REPO_SNN))
    return out


def run_pcn_official(dataset: str, rule: str, seed: int, csnn: str, skip_csnn: bool) -> Path:
    """调用官方 snn-pcn：先准备 bin，再 ``scripts/run.py``。"""
    from snn_cuda.baselines.pcn_prepare import write_bins

    # 主表用 CSNN-128 的 seed_0.json；CSNN-16 冒烟另存，避免互相覆盖。
    stamp = f"seed_{seed}.json" if csnn == "csnn-128" else f"seed_{seed}_{csnn}.json"
    out = COMPARE / rule / dataset / stamp
    pcn = THIRD / "snn-pcn"
    data_dir = COMPARE / "_pcn_data" / dataset
    write_bins(dataset, data_dir, REPO / "data")
    sys.path.insert(0, str(pcn / "scripts"))
    from utils.generate_train_val import generate_train_val  # type: ignore
    with_val = data_dir / "with-val"
    generate_train_val(str(data_dir), str(with_val), 0.1, seed)
    for name in ("X_test.bin", "y_test.bin"):
        src = data_dir / name
        dst = with_val / name
        if src.exists():
            dst.write_bytes(src.read_bytes())

    cfg_csnn = pcn / "scripts" / "config" / PCN_DIRNAME[dataset] / csnn / "csnn.json"
    cfg_rule = pcn / "scripts" / "config" / PCN_DIRNAME[dataset] / csnn / PCN_RULE_FILE[rule]
    feat_dir = COMPARE / "_pcn_logs" / f"csnn_{dataset}_{csnn}_s{seed}"
    log_dir = COMPARE / "_pcn_logs" / f"{rule}_{dataset}_{csnn}_s{seed}"
    t0 = time.time()
    try:
        sys.path.insert(0, str(pcn / "scripts"))
        from run import run_csnn, run_readout  # type: ignore
        if not (feat_dir / "trainset.npy").exists():
            if feat_dir.exists():
                feat_dir = feat_dir.parent / f"{feat_dir.name}_{int(time.time())}"
            run_csnn(str(with_val) + "/", str(cfg_csnn), str(feat_dir) + "/", seed)
        if log_dir.exists():
            log_dir = log_dir.parent / f"{log_dir.name}_{int(time.time())}"
        run_readout(str(feat_dir) + "/", str(cfg_rule), str(log_dir) + "/", seed)
        acc_file = log_dir / "test_accuracy.txt"
        acc = None
        if acc_file.exists():
            text = acc_file.read_text().strip()
            acc = float(text.split()[-1])
        payload = {
            "method": rule, "dataset": dataset, "seed": seed,
            "protocol": f"official_{csnn}", "metric_kind": "ttfs_wta",
            "acc": acc, "elapsed_seconds": time.time() - t0,
            "feature_dir": str(feat_dir), "log_dir": str(log_dir),
        }
    except Exception as exc:
        payload = {
            "method": rule, "dataset": dataset, "seed": seed,
            "protocol": f"official_{csnn}", "status": "failed",
            "error": str(exc), "elapsed_seconds": time.time() - t0,
        }
    _dump(out, payload)
    return out


def build_parser():
    p = argparse.ArgumentParser(description="TC-CRP 外部对比实验")
    p.add_argument("--method", required=True,
                   choices=["tccrp", "stidi_bp", "tet", "synaptic_balancing",
                            "s2stdp", "s2stdp_pcn", "sstdp", "rstdp"])
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--csnn", default="csnn-128", choices=["csnn-16", "csnn-64", "csnn-128"])
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dataset = DATASET_ALIASES[args.dataset]
    defaults = {
        "tccrp": (2026, 40),
        "stidi_bp": (2026, 100),
        "tet": (1000, 150),
        "synaptic_balancing": (2026, 20),
        "s2stdp": (0, 100),
        "s2stdp_pcn": (0, 100),
        "sstdp": (0, 100),
        "rstdp": (0, 100),
    }
    seed = args.seed if args.seed is not None else defaults[args.method][0]
    epochs = args.epochs if args.epochs is not None else defaults[args.method][1]
    if args.method == "tccrp":
        run_tccrp(dataset, seed, epochs, args.max_train, [])
    elif args.method == "stidi_bp":
        run_stidi(dataset, seed, epochs, args.max_train, args.device)
    elif args.method == "tet":
        run_tet(dataset, seed, epochs, args.device)
    elif args.method == "synaptic_balancing":
        run_balancing(dataset, seed, epochs, args.device)
    else:
        run_pcn_official(dataset, args.method, seed, args.csnn, skip_csnn=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
