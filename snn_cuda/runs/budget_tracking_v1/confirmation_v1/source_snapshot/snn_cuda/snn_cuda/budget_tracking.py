"""V2.5 BT1 隔离候选算子：需求标定 + 单位记忆（S-H2 / S-CUM / S-A）。

来源计划：``gpt_plan.md`` V2.5（2026-09-18）§4 BT1；公式来自
``docs/research_proposal_budget_tracking_v1.md`` §3。

与既有实现的关系
----------------
本模块**只读地**复用 ``snn_cuda.pairing`` 的 ``topk_pairs`` / ``apply_pairs``，
不修改 ``run_publication_v22.py``、``run_publication_v23.py`` 或 V2.4 入口，
也不改变共享函数语义。所有函数为纯函数（除 ``apply_*`` 按名原地修改传入张量，
与既有 runner 的调用风格一致）。

唯一的新增机制（每活跃行、每批）
--------------------------------
1. 需求标定：``z* = kU/D``，``D = max(k·||U||_inf, ||U||_1/2)``，定点整数 ``q ≈ Q·z*``，
   ``Q = 2^16``；
2. 记忆与执行同单位：记忆存 ``q``，执行 ``ΔW`` 为 ±1 单位，扣除 ``Q·ΔW``。

标识符 S-H2 / S-CUM / S-A 只用于实验辨识，不是已确认的新算法名称。
"""

from __future__ import annotations

import torch

from snn_cuda.experiments.run_publication_v22 import h1_update_from_V
from snn_cuda.pairing import apply_pairs, topk_pairs

Q_FIXED = 1 << 16  # 2^16，定点分母；第一版不扫描、不按验证集调优


def feasible_domain_ok(z: torch.Tensor, k: int, tol: float = 1e-12) -> bool:
    """检查 ``z ∈ C_k``：行和为零、``||z||_inf <= 1``、``||z||_1 <= 2k``。"""
    return bool(
        abs(float(z.sum())) <= tol
        and float(z.abs().max()) <= 1.0 + tol
        and float(z.abs().sum()) <= 2 * k + tol
    )


def calibrate_q(U: torch.Tensor, k: int, Q: int = Q_FIXED) -> torch.Tensor:
    """**逐行**定点标定需求：返回 int64 ``q``，满足 ``Σq=0``、``|q_j|<=Q``、``||q||_1<=2kQ``。

    定义（方案 §3.2，全部整数运算，不经过浮点）：

    * ``m = ||U||_1 / 2 = Σ_j max(U_j, 0)``，``M = ||U||_inf``，``D = max(kM, m)``；
    * ``n_j = Q·k·|U_j|``，``b_j = n_j // D``，``r_j = n_j % D``；
    * ``h = (Q·k·m) // D``；在正侧与负侧各把 ``h - Σb_j`` 个 1 补给余数最大的坐标，
      余数并列取小下标；恢复符号。

    ``U = 0`` 时返回全零 ``q``（不计算零分母）。``U`` 为非零常数行时 ``m=0, M=|c|``，
    ``D = k|c|``，给出 ``q = Q·sign(c)``，仍满足 ``||q||_1 = d·Q``；此时若 ``d > 2k``
    则该行不满足可执行域（``||z||_1 = d/…``），调用方必须据此判为不可执行行。
    """
    U = U.to(torch.int64)
    d = int(U.shape[-1])
    u = U.abs()
    m = int((U.clamp(min=0)).sum().item())
    M = int(u.max().item())
    if M == 0:
        return torch.zeros_like(U)
    D = max(k * M, m)
    if D <= 0:  # 理论上不可达：M>0 ⇒ D>0
        return torch.zeros_like(U)
    n = Q * k * u                     # int64：Q·k·|U_j|
    b = torch.div(n, D, rounding_mode="floor")
    r = n - b * D
    h = (Q * k * m) // D
    out = b.clone()
    for side in (1, -1):
        if side == 1:
            mask = U > 0
        else:
            mask = U < 0
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        need = h - int(b[mask].sum().item())
        if need <= 0:
            continue
        idx = mask.nonzero(as_tuple=False).view(-1)
        # 稳定降序：余数大的优先，并列取小下标（stable 排序保持原下标顺序）
        order = torch.argsort(r[idx], descending=True, stable=True)
        pick = idx[order[:need]]
        out[pick] += 1
    q = out * torch.sign(U)
    return q.to(torch.int64)


def z_from_q(q: torch.Tensor, Q: int = Q_FIXED) -> torch.Tensor:
    """``z = q / Q``（float64，仅诊断用；训练路径不依赖浮点）。"""
    return q.to(torch.float64) / float(Q)


def calibrate_q_batch(U: torch.Tensor, k: int, Q: int = Q_FIXED) -> torch.Tensor:
    """对 ``(C, d)`` 的需求矩阵逐行调用 :func:`calibrate_q`。"""
    return torch.stack([calibrate_q(U[c], k, Q) for c in range(U.shape[0])])


# --------------------------------------------------------------------------- #
# 三臂更新：与既有 apply_H2/apply_CUM/apply_A 同构，只把「记忆单位」换成 q
# --------------------------------------------------------------------------- #

def _active_rows(V: torch.Tensor) -> list:
    return (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()


def _rank_diff_vs_v(V: torch.Tensor, D_rows: torch.Tensor, W: torch.Tensor,
                    bound: int, k: int) -> list:
    """比较「按 D_rows 配对」与「按 V 配对」是否给出同一动作（舍入排序诊断）。"""
    out = []
    for c in _active_rows(V):
        p_d, m_d = topk_pairs(D_rows[c], W[c].to(torch.int32), bound, k)
        p_v, m_v = topk_pairs(V[c], W[c].to(torch.int32), bound, k)
        same = (p_d.numel() == p_v.numel()
                and torch.equal(p_d.to(p_v.device), p_v.to(p_v.device))
                and torch.equal(m_d.to(m_v.device), m_v.to(m_v.device)))
        out.append(int(not same))
    return out


def apply_S(method: str, W: torch.Tensor, mem: torch.Tensor, V: torch.Tensor,
            k: int, bound: int, Q: int = Q_FIXED) -> dict:
    """S-A / S-CUM / S-H2 的统一入口。

    * ``S-A``：``ΔW = P_k(q)``，无记忆；
    * ``S-CUM``：``C ← C + q``，``ΔW = P_k(C)``，不扣执行量；
    * ``S-H2``：``R ← R + q``，``ΔW = P_k(R)``，``R ← R − Q·ΔW``（扣除**实际**执行量）。

    只有 ``V`` 非零的类行行动；``U=0`` 的活跃行仍按原规则（``q=0`` ⇒ 无动作）。
    返回预算字典，键名与既有 runner 的 ``empty_budget()`` 对齐，另加候选专属诊断。
    """
    if method not in ("S-A", "S-CUM", "S-H2"):
        raise ValueError(method)
    U = h1_update_from_V(V)
    q = calibrate_q_batch(U, k, Q)
    active = _active_rows(V)

    bud = {
        "raw_proposal_l1": 0,
        "final_update_l1": 0,
        "n_pairs_ok": 0,
        "nnz_coords": 0,
        "n_active_rows": len(active),
        "n_rows_rank_eq_V": 0,
        "n_rows_rank_diff_V": 0,
        # 候选专属
        "n_rows_q_zero": 0,
        "n_rows_q_infeasible": 0,
        "n_pairs_dropped_by_bound": 0,
        "n_pairs_proposed_free": 0,
        "mem_before_l1": int(mem.abs().sum().item()),
        "q_l1": 0,
        "q_max_abs": 0,
        "U_l1": int(U.abs().sum().item()),
        "U_max_abs": int(U.abs().max().item()),
        "D_max": 0,
    }

    rank_diff = _rank_diff_vs_v(V, q, W, bound, k) if active else []
    ri = 0
    for c in active:
        k_eff = min(k, int(V.shape[1]))
        bud["raw_proposal_l1"] += 2 * k_eff
        qc = q[c]
        q_l1 = int(qc.abs().sum().item())
        bud["q_l1"] += q_l1
        bud["q_max_abs"] = max(bud["q_max_abs"], int(qc.abs().max().item()))
        if not bool(qc.any()):
            bud["n_rows_q_zero"] += 1
        if q_l1 > 2 * k * Q:
            bud["n_rows_q_infeasible"] += 1
        u_c = U[c]
        u_m = int(u_c.clamp(min=0).sum().item())
        u_M = int(u_c.abs().max().item())
        bud["D_max"] = max(bud["D_max"], max(k * u_M, u_m))

        before = W[c].clone()
        if method == "S-A":
            target = qc
        elif method == "S-CUM":
            mem[c].copy_(mem[c] + qc)
            target = mem[c]
        else:  # S-H2
            mem[c].copy_(mem[c] + qc)
            target = mem[c]
        plus, minus = topk_pairs(target, W[c].to(torch.int32), bound, k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        n_ok = apply_pairs(W[c], plus, minus, bound)
        # 提议量：按同一排序但**无边界**取对，用来区分「越界丢对」与「并列重合过滤」。
        # 注意：参考行的 dtype 必须与 W 一致（int32），否则 Python int 边界会溢出比较。
        ref_w = torch.zeros_like(W[c])
        p_free, m_free = topk_pairs(target, ref_w, int(torch.iinfo(torch.int32).max), k)
        n_free = int(min(p_free.numel(), m_free.numel()))
        if method == "S-H2":
            # 扣除 Q × 实际执行的 ΔW（不是拟议动作）
            delta = W[c].to(torch.int64) - before.to(torch.int64)
            mem[c] -= Q * delta
        delta = W[c].to(torch.int64) - before.to(torch.int64)
        bud["n_pairs_ok"] += n_ok
        bud["n_pairs_proposed_free"] += n_free
        bud["n_pairs_dropped_by_bound"] += int(n_free - n_ok)
        bud["final_update_l1"] += int(delta.abs().sum().item())
        bud["nnz_coords"] += int((delta != 0).sum().item())
        if rank_diff and ri < len(rank_diff):
            if rank_diff[ri]:
                bud["n_rows_rank_diff_V"] += 1
            else:
                bud["n_rows_rank_eq_V"] += 1
        ri += 1
    return bud
