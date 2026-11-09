"""TTFS（Time-To-First-Spike）严格解码与评测指标。

口径与主线 ``hts.metrics`` / ``spike_rt.metrics`` 完全一致：
    谁最先发放，谁就是预测类别；
    **静默**（所有输出神经元都没发放）与**并列**（多个神经元同时最早）都算弃答，
    弃答一律判错（不做任何补救），同时单独上报 coverage / silent / tie 比例。
"""

from __future__ import annotations

import torch


def strict_ttfs_predictions(first: torch.Tensor, t_max: int):
    """``(B, N)`` 首脉冲时刻 -> ``(pred, valid, silent, tied)``。

    ``t_max`` 是“从未发放”的哨兵值；弃答位置的 pred 记为 -1。
    """
    if first.ndim != 2:
        raise ValueError("first 必须是 (B, N)")
    earliest = first.min(dim=1).values
    silent = earliest >= t_max
    tied = (first == earliest.unsqueeze(1)).sum(dim=1) != 1
    valid = ~(silent | tied)
    pred = first.argmin(dim=1)
    pred = torch.where(valid, pred, torch.full_like(pred, -1))
    return pred, valid, silent, tied & ~silent


def ttfs_metrics(first: torch.Tensor, labels: torch.Tensor, targets: torch.Tensor, t_max: int):
    """严格准确率、弃答构成与首脉冲时刻误差。"""
    pred, valid, silent, tied = strict_ttfs_predictions(first, t_max)
    correct = (pred == labels) & valid
    rows = torch.arange(first.shape[0], device=first.device)
    label_times = first[rows, labels]
    target_times = targets[rows, labels]
    timing_abs = (first.to(torch.float64) - targets.to(torch.float64)).abs()
    return {
        "accuracy": correct.to(torch.float64).mean(),
        "coverage": valid.to(torch.float64).mean(),
        "conditional_accuracy": correct.to(torch.float64).sum() / valid.sum().clamp_min(1),
        "silent_rate": silent.to(torch.float64).mean(),
        "tie_rate": tied.to(torch.float64).mean(),
        "timing_mae": timing_abs.mean(),
        "timing_mae_correct_class": (label_times.to(torch.float64) - target_times.to(torch.float64)).abs().mean(),
        "first_spike_mean": label_times.to(torch.float64).mean(),
    }


def batch_metrics(
    first: torch.Tensor,
    labels: torch.Tensor,
    targets: torch.Tensor,
    t_max: int,
    tape: torch.Tensor | None = None,
) -> dict[str, float]:
    """转成 Python float 的指标字典（可直接写 JSON）。"""
    raw = ttfs_metrics(first, labels, targets, t_max)
    out = {key: float(value.item()) for key, value in raw.items()}
    if tape is not None:
        out["spikes_per_sample"] = float(tape.sum().item()) / max(int(tape.shape[1]), 1)
        out["spikes_per_neuron"] = float(tape.sum().item()) / max(int(tape[0].numel()), 1)
    return out


def target_times(
    labels: torch.Tensor,
    n_out: int,
    t_max: int,
    *,
    early_frac: float = 0.2,
    late_frac: float = 0.75,
) -> torch.Tensor:
    """目标时刻表：正确类目标为 ``early_frac·T``，其余类为 ``late_frac·T``。"""
    if not 0.0 < early_frac < late_frac < 1.0:
        raise ValueError("需要 0 < early_frac < late_frac < 1")
    targets = torch.full((labels.shape[0], n_out), int(round(late_frac * t_max)),
                         dtype=torch.int32, device=labels.device)
    targets.scatter_(1, labels.to(torch.int64).view(-1, 1), int(round(early_frac * t_max)))
    return targets
