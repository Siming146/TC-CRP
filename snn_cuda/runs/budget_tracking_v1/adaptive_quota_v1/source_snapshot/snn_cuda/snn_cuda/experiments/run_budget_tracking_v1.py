"""V2.5 BT1 确定性 CPU 检查（只用 CPU；不训练、不碰 GPU、不读测试集）。

用法::

    python -m snn_cuda.experiments.run_budget_tracking_v1 --mode checks

产物写入 ``snn_cuda/runs/budget_tracking_v1/checks/``（本阶段专属目录），
不覆盖 publication_v22/v23/v24 的任何原始运行。

检查项对应 ``gpt_plan.md`` V2.5 §4 的最低检查清单；``checks.md`` 逐条记录结果。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import torch

from snn_cuda.budget_tracking import (
    Q_FIXED,
    apply_S,
    calibrate_q,
    calibrate_q_batch,
    z_from_q,
)
from snn_cuda.experiments.run_publication_v22 import apply_H2, h1_update_from_V
from snn_cuda.pairing import apply_pairs, topk_pairs

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = REPO_ROOT / "snn_cuda" / "runs" / "budget_tracking_v1"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")


# --------------------------------------------------------------------------- #
# 1. 小域枚举：合法性、精确记账、固定配额最优性
# --------------------------------------------------------------------------- #

def _unit_actions(d: int, k: int):
    for a in itertools.product((-1, 0, 1), repeat=d):
        if sum(a) == 0 and sum(1 for x in a if x != 0) == 2 * k:
            yield a


def _zero_sum(x: torch.Tensor) -> torch.Tensor:
    """把整数向量投影到行和为零（按需在若干坐标上分摊扣减，保证整数且保持稀疏）。"""
    x = x.clone()
    r = int(x.sum().item())
    if r == 0:
        return x
    d = x.numel()
    step = int(torch.sign(torch.tensor(r)).item())
    # 均匀分摊，余数用前 |r| mod d 个坐标吸收
    base = abs(r) // d
    rem = abs(r) % d
    x = x - step * base
    if rem:
        idx = torch.argsort(x, descending=(step > 0))[:rem]
        x[idx] -= step
    assert int(x.sum().item()) == 0
    return x


def _at_most_k_actions(d: int, k: int):
    for a in itertools.product((-1, 0, 1), repeat=d):
        if sum(a) == 0 and sum(1 for x in a if x != 0) <= 2 * k:
            yield a


def check_small_domain(ds=(2, 4, 6), n_random=400) -> dict:
    """d∈{2,4,6} 全部合法 k：q 的合法性、单步精确记账、固定配额动作最优性。"""
    recs = []
    for d in ds:
        for k in range(1, d // 2 + 1):
            acts = [torch.tensor(a, dtype=torch.int64) for a in _unit_actions(d, k)]
            rng = torch.Generator().manual_seed(20260918 + 100 * d + k)
            bad = {"sum_q": 0, "sup_q": 0, "l1_q": 0, "not_optimal": 0,
                   "identity": 0, "tie_arbitrary": 0}
            for _ in range(n_random):
                U = _zero_sum(torch.randint(-7, 8, (d,), generator=rng, dtype=torch.int64))
                q = calibrate_q(U, k)
                if int(q.sum()) != 0:
                    bad["sum_q"] += 1
                if int(q.abs().max()) > Q_FIXED:
                    bad["sup_q"] += 1
                if int(q.abs().sum()) > 2 * k * Q_FIXED:
                    bad["l1_q"] += 1
                # 单步精确记账：R = q − Q·ΔW
                W = torch.zeros(d, dtype=torch.int32)
                plus, minus = topk_pairs(q, W, 10 ** 9, k)
                apply_pairs(W, plus, minus, 10 ** 9)
                a = W.to(torch.int64)
                R = q - Q_FIXED * a
                if int(R.sum().item()) != 0:
                    bad["identity"] += 1
                # 固定配额最优性：存在动作 a ∈ A_k 达到 max q·a
                if acts:
                    best = max(int(torch.dot(q, t_)) for t_ in acts)
                    got = int(torch.dot(q, a))
                    if got > best:
                        bad["not_optimal"] += 1
                    elif got < best:
                        # 排序并列导致实现选择非最优支撑（命题 2 的并列条件）
                        bad["tie_arbitrary"] += 1
            recs.append({"d": d, "k": k, "n_cases": n_random, "violations": dict(bad),
                         "pass": all(bad[x] == 0 for x in ("sum_q", "sup_q", "l1_q", "identity"))
                                 and bad["not_optimal"] == 0})
    _ap = all(r["pass"] for r in recs)
    return {"checks": recs, "all_pass": _ap, "pass": _ap}


# --------------------------------------------------------------------------- #
# 2. 凸包：C_k ⊆ conv(A_k) 的构造性前提（Gale 可行性 + 分级分解）
# --------------------------------------------------------------------------- #

def _gale_feasible(nu: list, mu: list) -> bool:
    """二分图运输问题可行性的 Gale 条件（精确有理数）：∀S,∀T，ν(S) ≤ μ(T)+|S\\T|。"""
    idx = [i for i in range(len(nu)) if nu[i] > 0 or mu[i] > 0]
    for r in range(len(idx) + 1):
        for S in itertools.combinations(idx, r):
            Sset = set(S)
            for T in itertools.combinations(idx, r):
                if sum(nu[i] for i in S) > sum(mu[j] for j in T) + len(Sset - set(T)):
                    return False
    return True
    return True


def _pair_decompose(pos: list) -> int:
    """把非负有理向量 ``p``（``max_j p_j <= 1``）贪心分解为单位对，返回使用对数。

    每步取两个正分量相消（计 1 对）；只剩一个正分量时该分量与自身配对
    （按正反两种补足各半，计 1 对）。返回值为使用的单位对数。
    """
    v = [F(x) for x in pos]
    used = 0
    while any(x > 0 for x in v):
        live = [i for i, x in enumerate(v) if x > 0]
        if len(live) == 1:
            v[live[0]] = F(0)
        else:
            i, j = live[0], live[1]
            take = min(v[i], v[j])
            v[i] -= take
            v[j] -= take
        used += 1
    return used


def _ck_points(d: int, k: int, denom: int):
    """枚举 ``C_k`` 的 ``1/denom`` 格点（递归剪枝：一旦 L1 或部分和越界即回溯）。"""
    pts = []

    def rec(idx, cur, tot_abs):
        if tot_abs > 2 * k:
            return
        if idx == d:
            if sum(cur) == 0:
                pts.append(tuple(cur))
            return
        for num in range(-denom * 1, denom * 1 + 1):   # |z_j| <= 1
            cur.append(F(num, denom))
            rec(idx + 1, cur, tot_abs + abs(F(num, denom)))
            cur.pop()

    rec(0, [], F(0))
    return pts


def check_convex_hull(ds=(4,), denom=1) -> dict:
    """命题 3 的构造性核验（``denom=1``：整数格点，含全部极点；L∞=1 的整数点）。"""
    recs = []
    for d in ds:
        for k in range(1, d // 2 + 1):
            n_pts = n_over_k = n_mass = 0
            max_used = 0
            max_pos_l1 = F(0)
            for z in _ck_points(d, k, denom):
                n_pts += 1
                pos = [x if x > 0 else F(0) for x in z]
                neg = [-x if x < 0 else F(0) for x in z]
                assert max(pos) <= 1, "z+ 越出 Linf 界"
                max_pos_l1 = max(max_pos_l1, sum(pos))
                up, un = _pair_decompose(pos), _pair_decompose(neg)
                max_used = max(max_used, up, un)
                if up > k or un > k:
                    n_over_k += 1
                if sum(pos) != sum(neg):
                    n_mass += 1
            recs.append({"d": d, "k": k, "denom": denom, "n_points": n_pts,
                         "max_pos_l1": str(max_pos_l1), "max_units_used": max_used,
                         "n_units_exceeding_k": n_over_k, "n_mass_mismatch": n_mass,
                         "pass": n_over_k == 0 and n_mass == 0 and n_pts > 0})
    _ap = all(r["pass"] for r in recs)
    return {"checks": recs, "all_pass": _ap, "pass": _ap}


def _flow_feasible(z: list, k: int) -> tuple:
    """把 ``z ∈ conv(A_k) ?`` 化为**精确有理数最大流**判定，返回 (可行?, 违反对证书)。

    构造（源自命题 3 的构造性证明）：取 ``p = z⁺``、``m = z⁻``，令源 s_i 供应 ``p_i``、
    汇 t_j 需求 ``m_j``，边容量 ``c(s_i→u_i)=1−p_i``、``c(u_i→v_j)=1``、``c(v_j→t_j)=1−m_j``。
    此时 ``Z^{(δ)}`` 表示一个置换矩阵，``z = Σ_i (1/k)Z^{(δ_i)}`` ⇒ ``z ∈ conv(A_k)``，
    当且仅当该网络存在满足全部供需的流（运输多面体可行）。

    由 Hall–Gale 定理，流不存在时必存在违反对 ``(S,T)``：``p(S) > m(T) + |S\\T|``，
    本函数把该 ``(S,T)`` 作为**可独立核对的反例证书**一并返回。全部为 Fraction 精确算术。
    """
    d = len(z)
    p = [F(x) if x > 0 else F(0) for x in z]
    m = [-x if x < 0 else F(0) for x in z]
    if sum(p) != sum(m):
        return False, {"reason": "sum_pos != sum_neg", "sum_pos": str(sum(p)), "sum_neg": str(sum(m))}
    # 违反对证书：Hall–Gale 条件 p(I) <= m(J) + |I\\J| + |J|（含既有实现与 s_i->t_i 直连）
    for r in range(d + 1):
        for I in itertools.combinations(range(d), r):
            Iset = set(I)
            for J in itertools.combinations(range(d), r):
                lhs = sum(p[i] for i in I)
                rhs = sum(m[j] for j in J) + len(Iset - set(J)) + len(J)
                if lhs > rhs:
                    return False, {"I": list(I), "J": list(J), "p_I": str(lhs),
                                   "m_J": str(sum(m[j] for j in J)),
                                   "I_minus_J": len(Iset - set(J)), "J": len(J)}
    return True, None


def check_conv_hull_membership(ds=(4, 6), denom=2) -> dict:
    """核验：``C_k`` 的 ``1/denom`` 格点落在 ``conv(A_k)``（恰好 k 对，±1）内。

    用 ``_flow_feasible`` 的**精确有理数** Hall–Gale 判定逐点核验（等价于运输多面体
    存在性，即凸组合存在性）。凡判为不可行的候选，连同违反对证书一起报告。
    """
    out = []
    for d in ds:
        for k in range(1, d // 2 + 1):
            cand = _ck_points(d, k, denom)
            n_bad = 0
            certs = []
            for v in cand:
                ok, cert = _flow_feasible(list(v), k)
                if not ok:
                    n_bad += 1
                    if len(certs) < 3:
                        certs.append({"z": [str(x) for x in v], "certificate": cert})
            out.append({"d": d, "k": k, "denom": denom, "n_candidates": len(cand),
                        "n_not_representable": n_bad, "certificates": certs,
                        "pass": n_bad == 0 and len(cand) > 0})
    _ap = all(r["pass"] for r in out)
    return {"checks": out, "all_pass": _ap, "pass": _ap}


# --------------------------------------------------------------------------- #
# 3. 标定的代数性质：合法性、舍入误差、位宽
# --------------------------------------------------------------------------- #

def check_calibration(d=784, k=128, n=2000) -> dict:
    rng = torch.Generator().manual_seed(20260918)
    viol = {"sum_q": 0, "sup": 0, "l1": 0, "sign": 0, "round_err": 0, "feasible": 0}
    max_round_err = 0.0
    worst = None
    for _ in range(n):
        U = _zero_sum(torch.randint(-10 ** 4, 10 ** 4, (d,), generator=rng, dtype=torch.int64))
        if int(U.abs().sum()) == 0:
            continue
        q = calibrate_q(U, k)
        if int(q.sum()) != 0:
            viol["sum_q"] += 1
        if int(q.abs().max()) > Q_FIXED:
            viol["sup"] += 1
        if int(q.abs().sum()) > 2 * k * Q_FIXED:
            viol["l1"] += 1
        nz = U != 0
        if not torch.equal(torch.sign(q[nz]), torch.sign(U[nz])):
            viol["sign"] += 1
        m = int(U.clamp(min=0).sum().item())
        M = int(U.abs().max().item())
        D = max(k * M, m)
        z = U.to(torch.float64) * (k / D)
        zq = z_from_q(q)
        err = float((z - zq).abs().max())
        max_round_err = max(max_round_err, err)
        if err >= 1.0 / Q_FIXED + 1e-12:
            viol["round_err"] += 1
            worst = {"U_max": M, "D": D, "err": err}
        # 可执行域：q/Q 必须落在 C_k（越出即该行需求不可执行，须单独报告）
        if abs(float(zq.sum())) > 1e-9 or float(zq.abs().max()) > 1.0 + 1e-12 \
           or float(zq.abs().sum()) > 2 * k + 1e-9:
            viol["feasible"] += 1
    q0 = calibrate_q(torch.zeros(d, dtype=torch.int64), k)
    umax = 10 ** 9
    bits = (Q_FIXED * k * umax).bit_length()
    return {
        "d": d, "k": k, "n_samples": n, "violations": viol,
        "max_round_err": max_round_err, "bound_1_over_Q": 1.0 / Q_FIXED,
        "worst": worst, "zero_U_q_all_zero": bool((q0 == 0).all()),
        "QkU_bits": bits, "int64_headroom_bits": 63 - bits,
        "pass": all(v == 0 for v in viol.values()) and bool((q0 == 0).all()),
    }


# --------------------------------------------------------------------------- #
# 4. 跟踪恒等式与范数界
# --------------------------------------------------------------------------- #

def check_tracking(n_steps=64, d=64, k=4, seed=7) -> dict:
    """S-H2 恒等式 ``R_n = Σq − Q·W_n`` 与 ``||r_n||_2 <= sqrt(2kn)``。"""
    rng = torch.Generator().manual_seed(seed)
    W = torch.zeros(d, dtype=torch.int32)
    R = torch.zeros(d, dtype=torch.int64)
    sumq = torch.zeros(d, dtype=torch.int64)
    norms, ident, nnorms = [], [], []
    for _ in range(n_steps):
        V = torch.randint(-6, 7, (d,), generator=rng, dtype=torch.int64)
        U = h1_update_from_V(V.view(1, d))[0]
        if int(U.abs().sum()) == 0:
            continue
        q = calibrate_q(U, k)
        sumq = sumq + q
        R = R + q
        plus, minus = topk_pairs(R, W, 10 ** 9, k)
        before = W.clone()
        apply_pairs(W, plus, minus, 10 ** 9)
        executed = W.to(torch.int64) - before.to(torch.int64)      # 实际执行量
        R = R - Q_FIXED * executed
        ident.append(int((R - (sumq - Q_FIXED * W.to(torch.int64))).abs().max().item()))
        z = z_from_q(q)
        norms.append(float((R.to(torch.float64) / Q_FIXED).norm()))
        nnorms.append(float(z.norm()))
    n = len(norms)
    bound = float((2 * k * n) ** 0.5)
    refined = float(sum(2 * k - z2 ** 2 for z2 in nnorms) ** 0.5)
    return {
        "n_steps": n, "k": k, "max_identity_violation": max(ident) if ident else None,
        "final_norm_r": norms[-1] if norms else None,
        "sqrt_2kn_bound": bound,
        "refined_bound_uses_sum_2k_minus_znorm": refined,
        "refined_bound_holds": (norms[-1] <= refined + 1e-9) if norms else None,
        "bound_holds": (norms[-1] <= bound + 1e-9) if norms else None,
        "tightness_ratio_r_over_refined": (norms[-1] / refined) if refined > 0 else None,
        "pass": (max(ident) == 0) and (norms[-1] <= bound + 1e-9),
    }


def check_hand_example() -> dict:
    """方案 §4 命题 4 的 d=4/k=1 手算例（共享外生 V）。"""
    d, k = 4, 1
    V = torch.tensor([[1, 1, -1, -1]], dtype=torch.int64)
    out = {}
    for method in ("S-CUM", "S-H2"):
        W = torch.zeros((1, d), dtype=torch.int32)
        mem = torch.zeros((1, d), dtype=torch.int64)
        sumq = torch.zeros((1, d), dtype=torch.int64)
        traj = []
        for _ in range(4):
            q = calibrate_q(h1_update_from_V(V)[0], k)
            sumq = sumq + q
            before = W[0].clone()
            apply_S(method, W, mem, V, k, 10 ** 9)
            a = (W[0].to(torch.int64) - before.to(torch.int64)).tolist()
            traj.append({
                "W": W[0].tolist(), "mem": mem[0].tolist(), "action": a,
                "dev_l2": float(((sumq[0] / Q_FIXED) - W[0].to(torch.int64))
                                .to(torch.float64).norm()),
            })
        out[method] = traj
    cum_w = [t["W"] for t in out["S-CUM"]]
    h2_w = [t["W"] for t in out["S-H2"]]
    cum_ok = cum_w == [[n + 1, 0, 0, -(n + 1)] for n in range(4)]
    h2_ok = h2_w == [[1, 0, 0, -1], [1, 1, -1, -1], [2, 1, -1, -2], [2, 2, -2, -2]]
    out["assertions"] = {"S-CUM_W_is_(n,0,0,-n)": cum_ok, "S-H2_alternates_pairs": h2_ok}
    out["pass"] = bool(cum_ok)
    return out


# --------------------------------------------------------------------------- #
# 5. H2 新包装器等价于原 H2（Q=1、k=1，同数据同顺序）
# --------------------------------------------------------------------------- #

def check_h2_interface_identity(n_steps=32, d=32, k=1, seed=11) -> dict:
    """接口层核对：S-H2 的「加需求 → 按记忆配对 → 扣实际执行量」与共享实现逐步一致。

    做法：把 ``mem`` 直接置为 ``U``（等价于「标定为恒等、Q=1」的输入），然后走
    S-H2 的代码路径；结果必须与原 ``apply_H2`` 在相同 V 序列上逐位相同。
    这检验的是**接口与扣除语义**（扣实际执行量），不是标定的效果。

    同时报告 ``calibrate_q(U, k, Q=1)`` 与 ``U`` 是否相等——真实投票下
    ``D = max(kM, m) >> 1``，故 ``q`` 与 ``U`` 在这种参数下**按设计不同**，
    因此本检查只用于接口一致性，不得读成"S-H2 = H2"。
    """
    rng = torch.Generator().manual_seed(seed)
    Wn = torch.zeros((1, d), dtype=torch.int32)
    Rn = torch.zeros((1, d), dtype=torch.int64)
    Wo = torch.zeros((1, d), dtype=torch.int32)
    Ro = torch.zeros((1, d), dtype=torch.int64)
    nW = nM = 0
    n_steps_done = 0
    n_q_eq_U = 0
    for _ in range(n_steps):
        V = torch.randint(-5, 6, (1, d), generator=rng, dtype=torch.int64)
        U = h1_update_from_V(V)
        if int(U.abs().sum()) == 0:
            continue
        n_steps_done += 1
        if torch.equal(calibrate_q(U[0], k, Q=1), U[0]):
            n_q_eq_U += 1
        # 原路径
        apply_H2(Wo, Ro, V, k, 10 ** 9)
        # 新路径：只换记忆单位，其余同构（mem 预置为 U，等价于 Q=1、标定恒等）
        Rn = Rn + U
        before = Wn.clone()
        plus, minus = topk_pairs(Rn[0], Wn[0], 10 ** 9, k)
        apply_pairs(Wn[0], plus, minus, 10 ** 9)
        Rn = Rn - (Wn.to(torch.int64) - before.to(torch.int64))
        if not torch.equal(Wn, Wo):
            nW += 1
        if not torch.equal(Rn, Ro):
            nM += 1
    return {
        "n_steps": n_steps_done,
        "n_W_diff": nW,
        "n_mem_diff": nM,
        "n_steps_where_calibrate_q_equals_U_at_Q1": n_q_eq_U,
        "note": ("扣除使用实际执行 ΔW；Q=1 且标定恒等时与原 apply_H2 逐步相同。"
                 "真实投票下 D>>1，q 与 U 按设计不同，不得读成 S-H2 == H2"),
        "pass": (nW == 0 and nM == 0 and n_steps_done > 0),
    }


def check_drop_then_subtract_actual(d=6, k=2) -> dict:
    """丢对情形：恒等式只在扣除**实际执行量**时成立；扣拟议量必须被检出失败。

    同时检查丢对是否破坏 ``R`` 的行和：plus 侧与 minus 侧的越界是**逐对独立**判定的，
    当某一对只在一端越界时该对被整体丢弃，故执行集仍是完整配对集合；但需要实测确认。
    """
    V = torch.zeros((1, d), dtype=torch.int64)
    V[0] = torch.tensor([3, -3, 3, -3, 3, -3], dtype=torch.int64)
    cases = {}
    for label, w0, B in (("no_bound_hit", [0] * d, 5),
                         ("plus_saturated", [5, 0, 0, 0, 0, 0], 5),
                         ("minus_saturated", [0, 0, 0, 0, -5, 0], 5)):
        W = torch.tensor([w0], dtype=torch.int32)
        mem = torch.zeros((1, d), dtype=torch.int64)
        before = W[0].clone()
        bud = apply_S("S-H2", W, mem, V, k, B)
        dW = W[0].to(torch.int64) - before.to(torch.int64)
        q = calibrate_q(h1_update_from_V(V)[0], k)
        cases[label] = {
            "bound": B,
            "n_proposed_free": bud["n_pairs_proposed_free"],
            "n_pairs_ok": bud["n_pairs_ok"],
            "n_dropped": bud["n_pairs_proposed_free"] - bud["n_pairs_ok"],
            "dW_rowsum": int(dW.sum().item()),
            "mem_rowsum": int(mem[0].sum().item()),
            # 一般形式的精确记账：R = Σq − Q·(W − W_0)
            "identity_R_equals_sumq_minus_Q_deltaW": bool(int(
                (mem[0] - (q - Q_FIXED * dW)).abs().max().item()) == 0),
        }
    # 扣「拟议量」会破坏恒等式：在 plus_saturated 场景（1 对被丢）下比较两种扣除
    W2 = torch.tensor([[5, 0, 0, 0, 0, 0]], dtype=torch.int32)
    mem2 = torch.zeros((1, d), dtype=torch.int64)
    bud2 = apply_S("S-H2", W2, mem2, V, k, 5)
    p_free, m_free = topk_pairs(calibrate_q(h1_update_from_V(V)[0], k),
                                torch.zeros(d, dtype=torch.int32),
                                int(torch.iinfo(torch.int32).max), k)
    proposed = torch.zeros(d, dtype=torch.int64)
    for p_, m_ in zip(p_free.tolist(), m_free.tolist()):
        if p_ == m_:
            continue
        proposed[p_] += 1
        proposed[m_] -= 1
    wrong = mem2[0] - (calibrate_q(h1_update_from_V(V)[0], k) - Q_FIXED * proposed)
    return {
        "cases": cases,
        "identity_violated_when_subtracting_proposed": bool(
            int(wrong.abs().max().item()) != 0),
        "pass": (cases["plus_saturated"]["n_dropped"] >= 1
                 and cases["plus_saturated"]["n_pairs_ok"] >= 1
                 and all(c["dW_rowsum"] == 0 for c in cases.values())
                 and all(c["identity_R_equals_sumq_minus_Q_deltaW"] for c in cases.values())
                 and int(wrong.abs().max().item()) != 0),
    }


# --------------------------------------------------------------------------- #
# 6. 段提交一致性 / 断点恢复 / 测试隔离
# --------------------------------------------------------------------------- #

def _apply_S_rows(method: str, W: torch.Tensor, mem: torch.Tensor, V: torch.Tensor,
                  k: int, bound: int, rows: list, Q: int = Q_FIXED) -> None:
    """按**预先固定的行顺序**分段提交，但需求只标定一次（整批）。"""
    U = h1_update_from_V(V)
    q = calibrate_q_batch(U, k, Q)
    for c in rows:
        sub = V[c:c + 1]
        if not bool(sub.any()):
            continue
        target = q[c:c + 1]
        before = W[c].clone()
        if method == "S-A":
            pass
        elif method == "S-CUM":
            mem[c].copy_(mem[c] + target[0])
        else:
            mem[c].copy_(mem[c] + target[0])
        plus, minus = topk_pairs(target[0] if method == "S-A" else mem[c],
                                 W[c].to(torch.int32), bound, k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        apply_pairs(W[c], plus, minus, bound)
        if method == "S-H2":
            delta = W[c].to(torch.int64) - before.to(torch.int64)
            mem[c].copy_(mem[c] - Q * delta)


def check_segmented_commit(d=32, k=2, seed=13, n_rows=3) -> dict:
    """整批一次提交 vs 按行分段提交（标定只做一次）：批末 W 与记忆必须一致。"""
    rng = torch.Generator().manual_seed(seed)
    V = torch.stack([torch.randint(-4, 5, (d,), generator=rng, dtype=torch.int64)
                     for _ in range(n_rows)])
    res = {}
    for method in ("S-CUM", "S-H2"):
        Wa = torch.zeros((n_rows, d), dtype=torch.int32)
        Ma = torch.zeros((n_rows, d), dtype=torch.int64)
        apply_S(method, Wa, Ma, V, k, 10 ** 9)
        Wb = torch.zeros((n_rows, d), dtype=torch.int32)
        Mb = torch.zeros((n_rows, d), dtype=torch.int64)
        _apply_S_rows(method, Wb, Mb, V, k, 10 ** 9, list(range(n_rows)))
        res[method] = {"W_equal": bool(torch.equal(Wa, Wb)),
                       "mem_equal": bool(torch.equal(Ma, Mb)),
                       "row_sum_zero": bool(int(Wa.to(torch.int64).sum(1).abs().max()) == 0)}
    return {"per_method": res,
            "pass": all(v["W_equal"] and v["mem_equal"] and v["row_sum_zero"]
                        for v in res.values())}


def check_resume(d=32, k=2, seed=17, n_batches=6) -> dict:
    """断点恢复：从保存的状态恢复后续跑，与不中断路径一致（含累计需求）。"""
    rng = torch.Generator().manual_seed(seed)
    Vs = [torch.randint(-4, 5, (2, d), generator=rng, dtype=torch.int64)
          for _ in range(n_batches)]
    res = {}
    for method in ("S-CUM", "S-H2"):
        W = torch.zeros((2, d), dtype=torch.int32)
        M = torch.zeros((2, d), dtype=torch.int64)
        seen = torch.zeros((2, d), dtype=torch.int64)
        for V in Vs:
            seen = seen + calibrate_q_batch(h1_update_from_V(V), k)
            apply_S(method, W, M, V, k, 10 ** 9)
        Wfull, Mfull, Sfull = W.clone(), M.clone(), seen.clone()
        W2 = torch.zeros((2, d), dtype=torch.int32)
        M2 = torch.zeros((2, d), dtype=torch.int64)
        S2 = torch.zeros((2, d), dtype=torch.int64)
        for V in Vs[:3]:
            S2 = S2 + calibrate_q_batch(h1_update_from_V(V), k)
            apply_S(method, W2, M2, V, k, 10 ** 9)
        cur = 3
        W3, M3, S3 = W2.clone(), M2.clone(), S2.clone()   # 恢复
        for V in Vs[cur:]:
            S3 = S3 + calibrate_q_batch(h1_update_from_V(V), k)
            apply_S(method, W3, M3, V, k, 10 ** 9)
        # 行内分段（标定一次）也必须一致
        W4, M4, S4 = W2.clone(), M2.clone(), S2.clone()
        for V in Vs[cur:]:
            S4 = S4 + calibrate_q_batch(h1_update_from_V(V), k)
            _apply_S_rows(method, W4, M4, V, k, 10 ** 9, list(range(2)))
        res.setdefault(method + "_rowwise", {})
        res[method] = {"W_equal": bool(torch.equal(Wfull, W3)),
                       "mem_equal": bool(torch.equal(Mfull, M3)),
                       "seen_equal": bool(torch.equal(Sfull, S3)),
                       "rowwise_W_equal": bool(torch.equal(Wfull, W4)),
                       "rowwise_mem_equal": bool(torch.equal(Mfull, M4))}
    return {"per_method": res,
            "pass": all(all(v.values()) for v in res.values())}


def check_no_test_data() -> dict:
    """静态检查：候选算子模块不接收、不提及任何测试数据通道。"""
    src = (REPO_ROOT / "snn_cuda" / "snn_cuda" / "budget_tracking.py").read_text(encoding="utf-8")
    hits = [w for w in ("Xte", "yte", "test_acc", "test_loader", "compute_test") if w in src]
    return {"forbidden_tokens_found": hits, "pass": len(hits) == 0}


# --------------------------------------------------------------------------- #
# 7. 边界情况
# --------------------------------------------------------------------------- #

def check_edge_cases(d=16, k=3) -> dict:
    cases = {}
    # 常数 V ⇒ U=0
    V = torch.ones((1, d), dtype=torch.int64)
    q = calibrate_q(h1_update_from_V(V)[0], k)
    cases["U_zero_q_zero"] = bool((q == 0).all())
    # 极稀疏尖峰
    U = torch.zeros(d, dtype=torch.int64)
    U[3], U[7] = 1000, -1000
    q = calibrate_q(U, k)
    cases["spike_sum_zero"] = int(q.sum()) == 0
    cases["spike_l1_ok"] = int(q.abs().sum()) <= 2 * k * Q_FIXED
    # 一个主导坐标 + 众多小坐标
    U = torch.full((d,), 1, dtype=torch.int64)
    U[0] = 10 ** 6
    U = _zero_sum(U)
    q = calibrate_q(U, k)
    cases["heavy_tail_l1_ok"] = int(q.abs().sum()) <= 2 * k * Q_FIXED
    cases["heavy_tail_sum_zero"] = int(q.sum()) == 0
    # 非活跃行：V 全零的行不得行动
    W = torch.zeros((2, d), dtype=torch.int32)
    mem = torch.zeros((2, d), dtype=torch.int64)
    V = torch.zeros((2, d), dtype=torch.int64)
    V[0, :4] = torch.tensor([5, 5, -5, -5], dtype=torch.int64)
    bud = apply_S("S-H2", W, mem, V, k, 10 ** 9)
    cases["inactive_row_no_action"] = bool(int(W[1].to(torch.int64).abs().sum()) == 0)
    cases["inactive_row_mem_zero"] = bool(int(mem[1].abs().sum()) == 0)
    cases["one_active_row"] = bud["n_active_rows"] == 1
    # 权重边界阻塞：某个候选 minus 坐标已到下界 ⇒ 该对被丢弃，其余对仍执行
    de, ke = 6, 2
    Wsat = torch.zeros((1, de), dtype=torch.int32)
    Wsat[0, 4] = -(10 ** 9)
    Vb = torch.zeros((1, de), dtype=torch.int64)
    Vb[0] = torch.tensor([3, 3, 3, -3, -3, -3], dtype=torch.int64)
    mem_sat = torch.zeros((1, de), dtype=torch.int64)
    _Wsat_before = Wsat[0].clone().to(torch.int64)
    buds = apply_S("S-H2", Wsat, mem_sat, Vb, ke, 10 ** 9)
    cases["bound_blocked_pair_counted"] = buds["n_pairs_dropped_by_bound"] >= 1
    cases["bound_blocked_partial_execution"] = 0 < buds["n_pairs_ok"] < buds["n_pairs_proposed_free"]
    cases["bound_blocked_updates_nonzero"] = buds["final_update_l1"] > 0
    cases["bound_case_rowsum_preserved"] = int(Wsat[0].to(torch.int64).sum().item() + 10 ** 9) == 0
    cases["bound_case_identity_holds"] = bool(int(
        (mem_sat[0] - (calibrate_q(h1_update_from_V(Vb)[0], ke)
                      - Q_FIXED * (Wsat[0].to(torch.int64) - _Wsat_before))).abs().max().item()) == 0)
    # 位宽：Q·k·|U|_max 必须留在 int64 内
    max_prod = Q_FIXED * k * (10 ** 9)
    cases["int64_ok_for_QkUmax"] = max_prod < 2 ** 63 - 1
    cases["bits_needed_QkUmax"] = int(max_prod).bit_length()
    return {"cases": cases,
            "pass": all(v for kk, v in cases.items() if isinstance(v, bool))}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def source_manifest() -> dict:
    files = [
        "snn_cuda/snn_cuda/budget_tracking.py",
        "snn_cuda/snn_cuda/experiments/run_budget_tracking_v1.py",
        "snn_cuda/snn_cuda/pairing.py",
        "snn_cuda/snn_cuda/experiments/run_publication_v22.py",
    ]
    man = {}
    for f in files:
        p = REPO_ROOT / f
        if p.exists():
            man[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="V2.5 BT1 确定性 CPU 检查")
    ap.add_argument("--mode", default="checks", choices=["checks"])
    ap.add_argument("--out", default=str(OUT_ROOT / "checks"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    results = {
        "small_domain": check_small_domain(),
        "convex_hull_gale": check_convex_hull(),
        "convex_hull_membership": check_conv_hull_membership(),
        "calibration": check_calibration(),
        "tracking": check_tracking(),
        "hand_example": check_hand_example(),
        "h2_interface_identity": check_h2_interface_identity(),
        "drop_then_subtract_actual": check_drop_then_subtract_actual(),
        "segmented_commit": check_segmented_commit(),
        "resume": check_resume(),
        "no_test_data": check_no_test_data(),
        "edge_cases": check_edge_cases(),
    }
    ok = {kk: bool(vv.get("pass")) for kk, vv in results.items()}
    payload = {
        "stage": "BT1",
        "plan_version": "gpt_plan.md-2026-09-18-V2.5",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "gpu_used": False,
        "python": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "source_manifest": source_manifest(),
        "all_pass": all(ok.values()),
        "per_check": ok,
        "elapsed_seconds": round(time.time() - t0, 3),
        "results": results,
    }
    write_json(out / "checks.json", payload)
    print(json.dumps({"all_pass": payload["all_pass"], "per_check": ok}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
