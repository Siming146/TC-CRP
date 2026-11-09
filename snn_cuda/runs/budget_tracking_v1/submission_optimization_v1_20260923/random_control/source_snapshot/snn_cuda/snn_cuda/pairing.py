"""守恒配对选择的两种策略（**纯 CPU，可单测**）。

背景（`gpt_plan.md` §7 P2.3）
-----------------------------
现有转移规则先取"票数最高的 k 条"作 `plus`、"票数最低的 k 条"作 `minus`，
然后**逐对**检查两端是否越界（`W_plus < B`、`W_minus > -B`）；任一端饱和就**丢弃这一对**，
**不向后寻找下一个合法候选**。实测阻塞比例很高（`conserved_ttfs` 的 raw_ttfs 臂：
成功 3150 万 / 阻塞 1951 万，即 38% 的配对提议被浪费）。

本模块提供两种策略：

* :func:`topk_pairs`：现有行为（先按名次取 k 对，再逐对做界检查，越界即丢）。
* :func:`capacity_aware_pairs`：**容量感知**——沿名次顺序**跳过已饱和的线**，
  继续向后找合法候选，直到凑足 k 对或候选耗尽。

两者都保持核心不变式：**成对 ±1**、行和恒为零、按名次选线、只做界内更新。
容量感知版**不改变算法语义**，只是不浪费被阻塞的配额。

注意 ``plus`` 与 ``minus`` 必须下标不同，否则那一对是"给自己搬"，净效果为零。
"""

from __future__ import annotations

import torch

# `signal_only` / `signal_first` 定义在 `pairing2.py`（那里有完整的机制说明与
# 与主线的逐位等价测试）。这里**重导出**，使 `PAIRING_MODES` 成为唯一的策略清单，
# 调用方只需 import 这一个模块。`pairing2` 不反向 import `pairing`，无循环依赖。
from snn_cuda.pairing2 import signal_first_pairs, signal_only_pairs  # noqa: F401

__all__ = ["topk_pairs", "capacity_aware_pairs", "signal_only_pairs",
           "signal_first_pairs", "PAIRING_MODES", "PAIR_FNS"]

PAIRING_MODES = ("topk", "capacity_aware", "signal_only", "signal_first")


def topk_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int):
    """现有行为：按票数名次取前 k / 后 k，逐对界检查，越界丢弃。

    返回 ``(plus_idx, minus_idx)``，长度相同且 <= ``k``（已剔除越界对）。
    """
    # stable=True ⇒ 并列时保持原下标顺序（即**下标小者优先**）。
    # 这个裁决必须写死，CUDA 端的 select 才能与 Python 参考实现逐位对齐（T7）。
    order = torch.argsort(vote_row, descending=True, stable=True)
    plus, minus = order[:k], order[-k:]
    ok = (w_row[plus] < bound) & (w_row[minus] > -bound)
    plus, minus = plus[ok], minus[ok]
    keep = plus != minus                      # 成对必须下标不同
    return plus[keep], minus[keep]


def capacity_aware_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int):
    """容量感知：沿名次顺序跳过饱和线，向后补齐候选，直到凑足 k 对或候选耗尽。

    返回 ``(plus_idx, minus_idx)``，长度相同且 <= ``k``。
    """
    n = vote_row.numel()
    order = torch.argsort(vote_row, descending=True, stable=True)   # 并列时下标小者优先
    # 高票侧：只要还能 +1；低票侧：只要还能 -1
    plus_pool = order[w_row[order] < bound]
    rev = torch.flip(order, dims=[0])
    minus_pool = rev[w_row[rev] > -bound]

    m = min(k, plus_pool.numel(), minus_pool.numel())
    if m <= 0:
        return plus_pool[:0], minus_pool[:0]
    plus, minus = plus_pool[:m].clone(), minus_pool[:m].clone()

    # 解决下标重合：把冲突的 minus 换成池中尚未使用的后续候选（保持名次顺序）
    coll = plus == minus
    if bool(coll.any()):
        used = set(plus.tolist()) | set(minus[~coll].tolist())
        spare = [int(x) for x in minus_pool[m:] if int(x) not in used]
        si = 0
        for pos in torch.nonzero(coll, as_tuple=False).flatten().tolist():
            while si < len(spare) and spare[si] in used:
                si += 1
            if si >= len(spare):
                # 补不到就丢掉这一对（宁可少搬，也不做无效搬运）
                plus[pos] = -1
                minus[pos] = -1
                break
            new = spare[si]
            si += 1
            used.add(new)
            minus[pos] = new
        keep = plus >= 0
        plus, minus = plus[keep], minus[keep]
    return plus, minus


def apply_pairs(w_row: torch.Tensor, plus: torch.Tensor, minus: torch.Tensor, bound: int):
    """按 ``(plus, minus)`` 做成对 ±1 更新（原地），返回实际搬动对数。

    会把两端都未越界的那些对施加；``plus``/``minus`` 理论上已保证合法，
    这里再查一次以防御性返回真实搬动数。
    """
    if plus.numel() == 0:
        return 0
    ok = (w_row[plus] < bound) & (w_row[minus] > -bound)
    n_ok = int(ok.sum())
    if n_ok:
        p, m = plus[ok], minus[ok]
        ones = torch.ones(n_ok, dtype=w_row.dtype, device=w_row.device)
        w_row.scatter_add_(0, p, ones)
        w_row.scatter_add_(0, m, -ones)
    return n_ok


# 名字 → 函数的分派表。**按名分派**而不是 if/else 三元，避免新增策略时
# 静默落到 else 分支（`signal_first` 曾经就这样被误路由到 capacity_aware）。
PAIR_FNS = {"topk": topk_pairs, "capacity_aware": capacity_aware_pairs,
            "signal_only": signal_only_pairs, "signal_first": signal_first_pairs}
