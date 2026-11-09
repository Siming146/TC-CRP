"""原理化的配对选择：**只用有票的线**，从而消除并列块的任意裁决。

背景（见 `runs/gpt_plan/t8_probe/SUMMARY.md`）
---------------------------------------------
现有 `topk` 取 ``minus = order[-k:]``，即"票数最低的 k 条"。而在 `value` 票模式下
票是首个脉冲时刻的整数和，**大量线恰好得到 0 票**（该线既没被真类、也没被误判类投过），
`csrc/lif_bio.cu:157` 的哨兵 ``first_t = n_steps`` 又使未放电神经元取同一值，
于是"票数最低的 k 条"往往是**一个巨大并列块里的任意 k 条**。

实测该并列裁决值 **0.0164**（MNIST / frozen_lif / seed 2026：
旧 CUDA 排序 0.8819 → 显式 stable 排序 0.8655），且 CUDA 的并列顺序
未文档化、随硬件/库版本可能变化——**这种数字不能写进论文**。

本模块给出的做法不是"选一个并列裁决"，而是**让并列块不参与选择**：

* :func:`signal_only_pairs`：``plus`` 只取**票数为正**的线，``minus`` 只取**票数为负**的线。
  语义上正是"抬高真类投过票的线、压低误判类投过票的线"，零票线完全不动。
  由于正负号天然互斥，``plus`` 与 ``minus`` **不可能重合**，连冲突消解都不需要。
* :func:`signal_first_pairs`：优先用有票的线，若不足 k 再**按稳定顺序**用零票线补足。
  用作对照——它保留了零票线参与，但把裁决写成显式规则。

两者都保持核心不变式：**成对 ±1**、行和恒零、只做界内更新、无导数、纯整数。
"""

from __future__ import annotations

import torch

__all__ = ["signal_only_pairs", "signal_first_pairs", "SIGNAL_MODES"]

SIGNAL_MODES = ("signal_only", "signal_first")


def _in_bound(w_row: torch.Tensor, idx: torch.Tensor, bound: int, sign: int) -> torch.Tensor:
    """sign=+1 取还能 +1 的线；sign=-1 取还能 -1 的线。"""
    if sign > 0:
        return idx[w_row[idx] < bound]
    return idx[w_row[idx] > -bound]


def signal_only_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int):
    """minus 只从**负票**线取，plus 只从**正票**线取；零票线完全不参与。

    返回 ``(plus_idx, minus_idx)``，长度相同且 <= ``k``。
    """
    order = torch.argsort(vote_row, descending=True, stable=True)
    pos = vote_row > 0
    neg = vote_row < 0

    plus_pool = _in_bound(w_row, order[pos[order]], bound, +1)
    rev = torch.flip(order, dims=[0])            # 票数升序：最负的在前
    minus_pool = _in_bound(w_row, rev[neg[rev]], bound, -1)

    m = min(k, int(plus_pool.numel()), int(minus_pool.numel()))
    if m <= 0:
        return plus_pool[:0], minus_pool[:0]
    # 正负号互斥 ⇒ 两个池天然不交，无需消解下标冲突
    return plus_pool[:m].clone(), minus_pool[:m].clone()


def signal_first_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int):
    """有票优先，不足 k 时用**零票线**按显式规则补足（对照组）。

    ``minus`` 的补足顺序：票数升序（即零票）、并列时**取低下标**——
    把原来隐式的裁决写成显式规则，便于与 `signal_only` 对照。
    """
    order = torch.argsort(vote_row, descending=True, stable=True)
    rev = torch.flip(order, dims=[0])

    plus_sig = _in_bound(w_row, order[vote_row[order] > 0], bound, +1)
    minus_sig = _in_bound(w_row, rev[vote_row[rev] < 0], bound, -1)

    def fill(sig: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
        need = k - int(sig.numel())
        if need <= 0:
            return sig[:k]
        taken = set(sig.tolist())
        extra = [int(x) for x in pool.tolist() if int(x) not in taken]
        return torch.cat([sig, torch.tensor(extra[:need], dtype=sig.dtype)])

    plus_pool = _in_bound(w_row, order, bound, +1)
    minus_pool = _in_bound(w_row, rev, bound, -1)
    plus = fill(plus_sig, plus_pool)
    minus = fill(minus_sig, minus_pool)

    m = min(int(plus.numel()), int(minus.numel()))
    plus, minus = plus[:m], minus[:m]
    keep = plus != minus
    return plus[keep], minus[keep]
