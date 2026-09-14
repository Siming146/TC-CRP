"""权重体制：零和守恒 / 正权和归一化 / 无约束整数（T9 实验 B 的对照轴）。

`gpt_plan.md` §9 P4.1 实验 B 要求把三组权重体制**分别从头训练并匹配比较**：

| 体制 | 含义 | 初始化 | 可行域 $(\\text{lo},\\text{hi})$ |
|---|---|---|---|
| `zero_sum` | 主线：每行零和、对称有界 | 成对 $\\pm a$（和恒 0） | $(-B,\\ +B)$ |
| `positive` | 非负权重、行和固定（"归一化"） | 全行 $B/2$（和 $=Bd/2$） | $(0,\\ B)$ |
| `unconstrained` | 无零和、无界 | 随机整数（一般非零和） | $(-\\infty,\\ +\\infty)$ |

**关键的结构性事实**：守恒的成对 $\\pm1$ 转移**自动保持行和不变**
（每一对的和为 0，整行和自然不变）。因此"正权且归一化"**不需要额外的归一化步骤**——
只要把下界设成 0（拒绝任何会把某条线压到负数的搬动），
从"全行 $=B/2$"出发的行就永远非负、且行和恒为 $Bd/2$。

三个体制于是可以用**同一套算子**表达，只差初始化与 $(\\text{lo},\\text{hi})$。
这正是本模块的写法：`bounds(regime, B)` 返回 $(\\text{lo},\\text{hi})$，
配对选择与施加都用它，不再有第二份逻辑。

设计取舍
--------
把体制抽象成 $(\\text{lo},\\text{hi})$ 而不是三条独立代码路径，是为了让
**零和体制与主线逐位等价**（`bounds("zero_sum", B) == (-B, B)`，
与 `pairing2._in_bound` 完全一致）。`tests/test_regimes.py` 里有一条断言
专门钉住这一点：零和体制必须能与主线 `topk_pairs` + `apply_pairs`
在同样的输入上给出**逐位相同**的结果。
"""

from __future__ import annotations

import torch

__all__ = ["REGIMES", "bounds", "init_weights", "in_bounds_mask", "BIG"]

REGIMES = ("zero_sum", "positive", "unconstrained")

# "无界"用一个足够大的哨兵表示；权重是 int32，取 2^30 留足余量且不会溢出。
BIG = 1 << 30


def bounds(regime: str, bound: int):
    """返回该体制的可行域 ``(lo, hi)``：搬动要求 ``lo < w < hi`` 才能施加。

    注意与主线的口径对齐：`pairing2._in_bound` 用的是 ``w < B``（plus）
    与 ``w > -B``（minus），即开区间 $(-B, B)$——这里必须一致。
    """
    if regime == "zero_sum":
        return -int(bound), int(bound)
    if regime == "positive":
        return 0, int(bound)
    if regime == "unconstrained":
        return -BIG, BIG
    raise ValueError(f"未知权重体制：{regime}")


def init_weights(regime: str, n_out: int, d: int, bound: int, generator,
                 device="cpu", dtype=torch.int32, init: str = "native") -> torch.Tensor:
    """按体制生成初始权重 ``(n_out, d)``。

    ``init``：

    * ``"native"``（默认）：该体制的**自然**初始化——零和用成对 $\\pm a$、
      正权用全行 $B/2$、无约束用随机整数。跨体制比较应当用这个，
      否则比较的就不是约束本身而是初始化。
    * ``"zeros"``：全零（= 主线的初始化）。零和体制下它与 native 都是合法零和，
      保留它是为了能和 §6.50 之后的主线数字对齐。
    """
    if init == "zeros":
        return torch.zeros(n_out, d, dtype=dtype, device=device)
    if init != "native":
        raise ValueError(f"未知初始化：{init}")
    if regime == "zero_sum":
        # 成对 ±a：每对和为 0 ⇒ 整行和恒为 0，且 |w| <= bound。
        half = d // 2
        mag = torch.randint(1, bound + 1, (n_out, half), generator=generator, dtype=dtype)
        W = torch.zeros(n_out, d, dtype=dtype)
        W[:, :half] = mag
        W[:, half:2 * half] = -mag          # d 为奇数时最后一列恒为 0
        return W.to(device)

    if regime == "positive":
        # 全行同一个非负值 ⇒ 行和固定为 (bound//2)*d；后续 ±1 转移保持该行和。
        fill = max(1, bound // 2)
        return torch.full((n_out, d), fill, dtype=dtype, device=device)

    if regime == "unconstrained":
        # 无零和约束的随机整数；一般行和非零。
        return torch.randint(-bound, bound + 1, (n_out, d),
                             generator=generator, dtype=dtype).to(device)

    raise ValueError(f"未知权重体制：{regime}")


def in_bounds_mask(regime: str, w_row: torch.Tensor, bound: int) -> torch.Tensor:
    """整行的可行掩码：``lo < w < hi``。"""
    lo, hi = bounds(regime, bound)
    return (w_row > lo) & (w_row < hi)


def rowsum_target(regime: str, d: int, bound: int):
    """该体制下行和的**不变量**（守恒转移必须保持它）。

    * `zero_sum`：0
    * `positive`：``(bound//2) * d``
    * `unconstrained`：无约束 ⇒ 返回 None（不断言）
    """
    if regime == "zero_sum":
        return 0
    if regime == "positive":
        return max(1, bound // 2) * d
    return None


# ---------------------------------------------------------------------------
# 统一的配对选择与施加：三个体制共用同一套算子，只差 (lo, hi)
# ---------------------------------------------------------------------------
def select_pairs(regime: str, vote_row: torch.Tensor, w_row: torch.Tensor,
                 bound: int, k: int, policy: str = "signal_only"):
    """按体制的可行域选 ``(plus, minus)``，下标成对、长度相同且 ``<= k``。

    ``policy`` 与主线的配对策略同名：

    * ``"signal_only"``：minus 只从**负票**线取、plus 只从**正票**线取；
    * ``"topk"``：按票数取前 k / 后 k，越界即丢该对。

    两者都只用名次与比较，不引入浮点。
    """
    lo, hi = bounds(regime, bound)
    order = torch.argsort(vote_row, descending=True, stable=True)

    if policy == "signal_only":
        plus_pool = order[(vote_row[order] > 0) & (w_row[order] < hi)]
        rev = torch.flip(order, dims=[0])
        minus_pool = rev[(vote_row[rev] < 0) & (w_row[rev] > lo)]
        m = min(k, int(plus_pool.numel()), int(minus_pool.numel()))
        if m <= 0:
            return plus_pool[:0], minus_pool[:0]
        # 正负号互斥 ⇒ 两池天然不交
        return plus_pool[:m].clone(), minus_pool[:m].clone()

    if policy == "topk":
        plus, minus = order[:k], order[-k:]
        ok = (w_row[plus] < hi) & (w_row[minus] > lo)
        plus, minus = plus[ok], minus[ok]
        keep = plus != minus
        return plus[keep], minus[keep]

    raise ValueError(f"未知配对策略：{policy}")


def apply_pairs_regime(w_row: torch.Tensor, plus: torch.Tensor, minus: torch.Tensor,
                       regime: str, bound: int) -> int:
    """施加成对 $\pm1$（原地），返回实际搬动对数。行和自动守恒。"""
    if plus.numel() == 0:
        return 0
    lo, hi = bounds(regime, bound)
    ok = (w_row[plus] < hi) & (w_row[minus] > lo)
    n_ok = int(ok.sum())
    if n_ok:
        w_row.scatter_add_(0, plus[ok], torch.ones(n_ok, dtype=w_row.dtype))
        w_row.scatter_add_(0, minus[ok], -torch.ones(n_ok, dtype=w_row.dtype))
    return n_ok
