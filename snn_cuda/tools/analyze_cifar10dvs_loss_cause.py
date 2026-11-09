"""Paired class-stratified descriptive bootstrap of saved test predictions."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_loss_cause import FEATURES, OUT
from snn_cuda.experiments.run_equal_j_confirmation import load_tensor, read_json, write_json


def main():
    ledger = read_json(OUT / "test_ledger.json")
    if ledger["status"] != "complete":
        raise RuntimeError("Fixed test evaluation incomplete")
    labels = None
    correct = {}
    for name in FEATURES:
        correct[name] = {}
        for head in ("float", "A_101", "A_211", "A_307"):
            path = (OUT / name / "test_float_predictions.pt" if head == "float" else
                    OUT / name / f"test_{head}_predictions.pt")
            saved = load_tensor(path)
            y = saved["labels"].numpy()
            if labels is None:
                labels = y
            elif not np.array_equal(labels, y):
                raise ArithmeticError("Saved test labels disagree")
            correct[name][head] = (saved["predictions"].numpy() == y).astype(np.float64)
    mean_a = {name: np.mean(np.stack([correct[name][f"A_{seed}"]
                                      for seed in (101, 211, 307)]), axis=0)
              for name in FEATURES}
    effects = {
        "learned_minus_random_A": mean_a["learned_conv"] - mean_a["random_conv"],
        "natural_minus_scrambled_A": mean_a["learned_conv"] - mean_a["scrambled_conv"],
        "learned_minus_raw_A": mean_a["learned_conv"] - mean_a["raw"],
        "learned_minus_raw_float": correct["learned_conv"]["float"] - correct["raw"]["float"],
        "learned_minus_random_float": correct["learned_conv"]["float"] - correct["random_conv"]["float"],
        "natural_minus_scrambled_float": correct["learned_conv"]["float"] - correct["scrambled_conv"]["float"],
        "raw_float_minus_raw_A": correct["raw"]["float"] - mean_a["raw"],
        "learned_float_minus_learned_A": correct["learned_conv"]["float"] - mean_a["learned_conv"],
    }
    effects["learned_gain_minus_raw_head_gain"] = (
        effects["learned_minus_random_A"] - effects["raw_float_minus_raw_A"])
    rng = np.random.default_rng(20260926)
    groups = [np.flatnonzero(labels == c) for c in range(10)]
    assert all(len(group) == 100 for group in groups)
    draws = 10000
    samples = {name: np.empty(draws, dtype=np.float64) for name in effects}
    for b in range(draws):
        picked = np.concatenate([rng.choice(group, size=100, replace=True)
                                 for group in groups])
        for name, values in effects.items():
            samples[name][b] = values[picked].mean()
    report = dict(schema="cifar10dvs-loss-cause-bootstrap-descriptive-v1",
                  draws=draws, resample="paired within each of ten classes; head seeds averaged per sample",
                  front_seed_count=1, intervals={})
    for name, values in effects.items():
        low, high = np.quantile(samples[name], [0.025, 0.975])
        report["intervals"][name] = dict(estimate_pp=float(values.mean() * 100),
                                          percentile95_pp=[float(low * 100), float(high * 100)])
    write_json(OUT / "bootstrap_descriptive.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
