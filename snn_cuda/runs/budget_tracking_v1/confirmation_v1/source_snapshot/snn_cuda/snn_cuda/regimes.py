"""权重体制：零和守恒 / 正权和归一化 / 无约束整数 / 两个核心消融（T9-B 与 §10.1）。

`gpt_plan.md` §9 P4.1 实验 B 要求把三组权重体制**分别从头训练并匹配比较**，
§10.1 又要求把「无守恒」与「更新后投影零和」作为核心消融：

| 体制 | 含义 | 初始化 | 可行域 $(\\text{lo},\\text{hi})$ | 成对 $\\pm1$？ |
|---|---|---|---|---|
| `zero_sum` | 主线：每行零和、对称有界 | 成对 $\\pm a$（和恒 0） | $(-B,\\ +B)$ | 是 |
| `positive` | 非负权重、行和固定（"归一化"） | 全行 $B/2$ | $(0,\\ B)$ | 是 |
| `unconstrained` | 无零和、无界 | 随机整数 | $(-\\infty,\\ +\\infty)$ | 是 |
| `no_conservation` | **只搬 plus 一侧**，行和不守恒 | 全零 | $(-B,\\ +B)$（只用上界） | **否** |
| `project_zero_sum` | 同上，但每轮末把行**投影**回零和 | 全零 | 同上 | **否** |

后两个消融用来分离一个具体问题：**值钱的是"守恒"这个约束，还是"最终零和"这个状态？**
`no_conservation` 两者都没有；`project_zero_sum` 有最终状态但没有守恒过程。

**关键的结构性事实**：守恒的成对 $\\pm1$ 转移**自动保持行和不变**
（每一对的和为 0，整行和自然不变）。因此"正权且归一化"**不需要额外的归一化步骤**——
只要把下界设成 0（拒绝任何会把某条线压到负数的搬动），
从"全行 $=B/2$"出发的行就永远非负、且行和恒为 $Bd/2$。

三个守恒体制于是可以用**同一套算子**表达，只差初始化与 $(\\text{lo},\\text{hi})$。
`tests/test_regimes.py` 里有一条断言专门钉住这点：零和体制必须与主线
`topk_pairs` / `signal_only_pairs` / `apply_pairs` 在同样输入上**逐位相同**。
"""

from __future__ import annotations

import torch

__all__ = ["REGIMES", "CONSERVED", "bounds", "init_weights", "in_bounds_mask",
           "rowsum_target", "select_pairs", "select_plus_only", "apply_pairs_regime",
           "update_row", "project_row_to_zero_sum", "needs_projection", "BIG"]

REGIMES = ("zero_sum", "positive", "unconstrained",
           "no_conservation", "project_zero_sum")

# 哪些体制做成对 ±1（守恒），哪些只搬 plus 一侧（非守恒）
CONSERVED = {"zero_sum": True, "positive": True, "unconstrained": True,
             "no_conservation": False, "project_zero_sum": False}

# "无界"用一个足够大的哨兵表示；权重是 int32，取 2^30 留足余量且不会溢出。
BIG = 1 << 30


def needs_projection(regime: str) -> bool:
    return regime == "project_zero_sum"


def bounds(regime: str, bound: int):
    """返回该体制的可行域 ``(lo, hi)``：搬动要求 ``lo < w < hi`` 才能施加。

    注意与主线的口径对齐：`pairing2._in_bound` 用的是 ``w < B``（plus）
    与 ``w > -B``（minus），即开区间 $(-B, B)$——这里必须一致。
    非守恒体制只搬 plus，因此实际只用到 `hi`；`lo` 仍返回以保持接口一致。
    """
    if regime == "zero_sum":
        return -int(bound), int(bound)
    if regime == "positive":
        return 0, int(bound)
    if regime == "unconstrained":
        return -BIG, BIG
    if regime in ("no_conservation", "project_zero_sum"):
        return -int(bound), int(bound)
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

    两个消融体制（`no_conservation` / `project_zero_sum`）**强制全零**：
    它们不守恒，若给随机非零和初始化就同时混入了"初始行和非零"这个额外变量。
    """
    if init == "zeros" or regime in ("no_conservation", "project_zero_sum"):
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

    * `zero_sum` / `no_conservation` / `project_zero_sum`：0
    * `positive`：``(bound//2) * d``
    * `unconstrained`：无约束 ⇒ 返回 None（不断言）

    注意 `no_conservation` 的 0 只是**初值**，不是不变量——它会被更新破坏。
    调用方须用 `CONSERVED[regime]` 判断能否断言。
    """
    if regime in ("zero_sum", "no_conservation", "project_zero_sum"):
        return 0
    if regime == "positive":
        return max(1, bound // 2) * d
    return None


# ---------------------------------------------------------------------------
# 统一的配对选择与施加：守恒体制共用同一套算子，只差 (lo, hi)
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


def select_plus_only(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int):
    """非守恒体制的选线：只取**正票且在界内**的线（不需要 minus）。"""
    _, hi = bounds("no_conservation", bound)
    order = torch.argsort(vote_row, descending=True, stable=True)
    pool = order[(vote_row[order] > 0) & (w_row[order] < hi)]
    return pool[:k].clone()


def apply_pairs_regime(w_row: torch.Tensor, plus: torch.Tensor, minus: torch.Tensor,
                       regime: str, bound: int) -> int:
    """施加成对 $\\pm1$（原地），返回实际搬动对数。守恒体制下行和自动不变。"""
    if plus.numel() == 0:
        return 0
    lo, hi = bounds(regime, bound)
    ok = (w_row[plus] < hi) & (w_row[minus] > lo)
    n_ok = int(ok.sum())
    if n_ok:
        w_row.scatter_add_(0, plus[ok], torch.ones(n_ok, dtype=w_row.dtype))
        w_row.scatter_add_(0, minus[ok], -torch.ones(n_ok, dtype=w_row.dtype))
    return n_ok


def update_row(regime: str, vote_row: torch.Tensor, w_row: torch.Tensor,
               bound: int, k: int, policy: str = "signal_only") -> int:
    """**统一更新入口**：对一行施加一次更新，返回实际搬动数。

    守恒体制搬成对 $\\pm1$（调用方按 `proposed = k` 统计阻塞）；
    非守恒体制只搬 plus 一侧（同样以 `k` 为配额的参照）。
    """
    lo, hi = bounds(regime, bound)
    if CONSERVED[regime]:
        plus, minus = select_pairs(regime, vote_row, w_row, bound, k, policy)
        return apply_pairs_regime(w_row, plus, minus, regime, bound)

    plus = select_plus_only(vote_row, w_row, bound, k)
    if plus.numel() == 0:
        return 0
    n_ok = int(plus.numel())
    w_row.scatter_add_(0, plus, torch.ones(n_ok, dtype=w_row.dtype))
    return n_ok


def project_row_to_zero_sum(w_row: torch.Tensor) -> int:
    """把一行**精确**投影回零和（原地），返回修正前该行的和。

    做法：先给全行减去 $q=\\lfloor s/d\\rfloor$，此时行和变成 $r=s-qd\\in[0,d)$，
    再从**前 $r$ 条**线各减 1。由于 $r<d$，一定够减，结果是**精确的 0**
    （不是浮点意义下的近似零）。修正量确定、可复现、与名次无关。
    """
    s = int(w_row.sum())
    if s == 0:
        return 0
    d = int(w_row.numel())
    q = s // d                     # Python 向下取整，s<0 时 q<=0
    if q:
        w_row -= q
    r = s - q * d                  # 0 <= r < d
    if r:
        w_row[:r] -= 1
    return s
