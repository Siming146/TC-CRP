"""复现率诊断：对照论文工作点，决定方法能否进主表。

当前对象：STiDi-BP。旧对比里的 0.3982 不得当作对手成绩。
产物只写 compare_efficiency/checks/。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.baselines.stidi_bp import run_stidi
from snn_cuda.experiments.run_publication_v23 import write_json

ROOT = Path(__file__).resolve().parents[2]
CE = ROOT / "runs" / "publication_v23" / "compare_efficiency"
PAPER = {
    "stidi_bp": {
        "mnist": {"paper_acc": 0.992, "source": "Mirsadeghi et al. 2023 CSNN report (needs PDF re-check)"},
        "fmnist": {"paper_acc": 0.928, "source": "same"},
    }
}
# 在 smoke 预算内，验证准确率低于该门槛则判定未达原文工作点。
GATE = 0.90


def diagnose_stidi(dataset: str, epochs: int, max_train: int, seed: int, device: str) -> dict:
    dest = CE / "checks" / f"stidi_diagnose_{dataset}_seed_{seed}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = run_stidi(
        dataset=dataset,
        epochs=epochs,
        batch=32,
        seed=seed,
        t_max=100,
        max_train=max_train,
        max_eval_batches=None,
        out_path=dest,
        device=device,
    )
    hist = raw.get("history") or []
    silent = [h.get("val", {}).get("silent_rate") for h in hist]
    tie = [h.get("val", {}).get("tie_rate") for h in hist]
    mean_t = [h.get("mean_t") for h in hist]
    val_acc = [h.get("val", {}).get("acc") for h in hist]
    best_val = max((a for a in val_acc if a is not None), default=None)
    paper = PAPER["stidi_bp"].get(dataset, {})
    paper_acc = paper.get("paper_acc")
    reached = (best_val is not None and paper_acc is not None and best_val >= GATE)
    verdict = (
        "keep_candidate"
        if reached
        else "exclude_from_main_table_reproduction_missed_paper_working_point"
    )
    report = {
        "method": "stidi_bp",
        "dataset": dataset,
        "seed": seed,
        "metric_kind": "strict_ttfs",
        "epochs": epochs,
        "max_train": max_train,
        "best_val_acc": best_val,
        "paper_acc_background": paper_acc,
        "paper_acc_role": "literature_background_not_efficiency",
        "silent_rate_per_epoch": silent,
        "tie_rate_per_epoch": tie,
        "mean_output_spike_time_per_epoch": mean_t,
        "val_acc_per_epoch": val_acc,
        "gate_val_acc": GATE,
        "verdict": verdict,
        "do_not_use_old_0.3982_as_opponent": True,
        "hardware_note": "local device only; paper training time unused",
        "raw_path": str(dest.relative_to(ROOT.parent)),
        "elapsed_seconds": raw.get("elapsed_seconds"),
        "test_acc_in_raw_json": raw.get("acc"),
        "note": (
            "test_acc in the raw dump is diagnostic only and must not enter the ranking table"
        ),
    }
    write_json(CE / "checks" / f"stidi_verdict_{dataset}.json", report)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_train", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    CE.mkdir(parents=True, exist_ok=True)
    (CE / "checks").mkdir(parents=True, exist_ok=True)
    rep = diagnose_stidi(args.dataset, args.epochs, args.max_train, args.seed, args.device)
    print(json.dumps({k: rep[k] for k in (
        "method", "best_val_acc", "paper_acc_background", "verdict")},
        ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
