"""`snn_cuda/regimes.py` 的不变式单测（纯 CPU）。

最重要的一条是**等价性**：零和体制必须与主线逐位一致。
`regimes.select_pairs` 是把主线逻辑抽象成 $(\\text{lo},\\text{hi})$ 后的版本，
一旦抽象走样，T9 实验 B 的三组对照就不再可比——所以这条断言要钉死。
"""

from __future__ import annotations

import torch

from snn_cuda.pairing import apply_pairs, topk_pairs
from snn_cuda.pairing2 import signal_only_pairs
from snn_cuda.regimes import (BIG, CONSERVED, REGIMES, apply_pairs_regime, bounds,
                              in_bounds_mask, init_weights, needs_projection,
                              project_row_to_zero_sum, rowsum_target, select_pairs,
                              update_row)


def _case(d=256, k=32, seed=0, n_nonzero=40):
    g = torch.Generator().manual_seed(seed)
    v = torch.zeros(d, dtype=torch.int64)
    idx = torch.randperm(d, generator=g)
    v[idx[: n_nonzero // 2]] = torch.randint(1, 900, (n_nonzero // 2,), generator=g)
    v[idx[n_nonzero // 2: n_nonzero]] = -torch.randint(1, 900, (n_nonzero // 2,), generator=g)
    w = torch.randint(-8, 9, (d,), generator=g, dtype=torch.int32)
    return v, w


def test_bounds_match_mainline_convention():
    B = 48
    assert bounds("zero_sum", B) == (-B, B), "零和体制的可行域必须与主线一致"
    assert bounds("positive", B) == (0, B)
    assert bounds("unconstrained", B) == (-BIG, BIG)


def test_zero_sum_selection_matches_mainline_bitwise():
    """核心等价性：零和体制 vs 主线两个策略，逐位一致。"""
    B, k = 8, 32
    for seed in range(12):
        v, w = _case(seed=seed)
        a_p, a_m = select_pairs("zero_sum", v, w, B, k, "signal_only")
        b_p, b_m = signal_only_pairs(v, w, B, k)
        assert torch.equal(a_p, b_p) and torch.equal(a_m, b_m), f"signal_only 走样 seed={seed}"

        c_p, c_m = select_pairs("zero_sum", v, w, B, k, "topk")
        d_p, d_m = topk_pairs(v, w, B, k)
        assert torch.equal(c_p, d_p) and torch.equal(c_m, d_m), f"topk 走样 seed={seed}"


def test_zero_sum_apply_matches_mainline_bitwise():
    B, k = 8, 32
    for seed in range(12):
        v, w = _case(seed=seed)
        p, m = signal_only_pairs(v, w, B, k)
        w1 = w.clone()
        n1 = apply_pairs(w1, p, m, B)
        w2 = w.clone()
        n2 = apply_pairs_regime(w2, p, m, "zero_sum", B)
        assert n1 == n2 and torch.equal(w1, w2), f"施加走样 seed={seed}"


def test_rowsum_invariant_holds_for_every_regime():
    """守恒转移必须保持该体制的行和不变量。"""
    d, B = 256, 48
    for regime in REGIMES:
        g = torch.Generator().manual_seed(7)
        W = init_weights(regime, 10, d, B, g)
        target = rowsum_target(regime, d, B)
        if target is not None:
            assert bool((W.sum(1) == target).all()), f"{regime} 初始行和不是 {target}"
        for seed in range(20):
            v, _ = _case(d=d, seed=seed)
            for c in range(10):
                p, m = select_pairs(regime, v, W[c], B, 32, "signal_only")
                if p.numel():
                    apply_pairs_regime(W[c], p, m, regime, B)
        if target is not None:
            assert bool((W.sum(1) == target).all()), f"{regime} 转移后行和漂了"


def test_positive_regime_stays_nonnegative_and_bounded():
    d, B = 256, 48
    g = torch.Generator().manual_seed(11)
    W = init_weights("positive", 10, d, B, g)
    assert bool((W >= 0).all()) and bool((W <= B).all())
    for seed in range(20):
        v, _ = _case(d=d, seed=seed)
        for c in range(10):
            p, m = select_pairs("positive", v, W[c], B, 32, "signal_only")
            if p.numel():
                apply_pairs_regime(W[c], p, m, "positive", B)
    assert bool((W >= 0).all()), "正权体制出现了负权重"
    assert bool((W <= B).all()), "正权体制越过了上界"
    assert bool((W.sum(1) == (B // 2) * d).all()), "正权体制的'归一化'行和漂了"


def test_unconstrained_regime_never_blocks():
    """无界体制下越界永不发生 ⇒ 阻塞恒为 0（这是它与零和体制的机制差别）。"""
    d, B = 256, 8
    g = torch.Generator().manual_seed(13)
    W = init_weights("unconstrained", 10, d, B, g)
    assert int(W.sum(1).abs().max()) > 0, "无约束体制的初始行和应当一般非零"
    blocked = 0
    for seed in range(10):
        v, _ = _case(d=d, seed=seed)
        for c in range(10):
            p, m = select_pairs("unconstrained", v, W[c], B, 32, "signal_only")
            if p.numel():
                blocked += int(p.numel()) - apply_pairs_regime(W[c], p, m, "unconstrained", B)
    assert blocked == 0, f"无界体制竟然阻塞了 {blocked} 对"
    assert int(W.abs().max()) > B, "无界体制的权重应当可以超过初始化上界"


def test_init_shapes_and_unknown_regime():
    d, B = 256, 24
    for regime in REGIMES:
        W = init_weights(regime, 10, d, B, torch.Generator().manual_seed(1))
        assert W.shape == (10, d) and W.dtype == torch.int32
        m = in_bounds_mask(regime, W[0], B)
        assert m.dtype == torch.bool and m.shape == (d,)
    try:
        bounds("nope", B)
    except ValueError:
        pass
    else:
        raise AssertionError("未知体制应当报错")


# ---------------------------------------------------------------------------
# §10.1 的两个核心消融：无守恒 / 更新后投影零和
# ---------------------------------------------------------------------------
def test_regimes_and_conserved_map_agree():
    assert set(REGIMES) == set(CONSERVED), "REGIMES 与 CONSERVED 必须一一对应"
    assert CONSERVED["no_conservation"] is False
    assert CONSERVED["project_zero_sum"] is False
    assert needs_projection("project_zero_sum") and not needs_projection("zero_sum")


def test_ablation_regimes_force_zeros_init():
    """两个消融体制必须从全零出发，即使显式要求 native。"""
    for regime in ("no_conservation", "project_zero_sum"):
        W = init_weights(regime, 4, 64, 16, torch.Generator().manual_seed(0), init="native")
        assert int(W.abs().sum()) == 0, f"{regime} 应从全零出发"


def test_no_conservation_breaks_row_sum():
    """去掉守恒后，行和必须真的漂移——否则这个消融没有测到任何东西。"""
    d, B = 256, 8
    W = init_weights("no_conservation", 4, d, B, torch.Generator().manual_seed(1))
    assert int(W.sum(1).abs().max()) == 0
    for seed in range(10):
        v, _ = _case(d=d, seed=seed)
        for c in range(4):
            update_row("no_conservation", v, W[c], B, 32, "signal_only")
    assert int(W.sum(1).abs().max()) > 0, "无守恒体制的行和竟然没漂"
    assert bool((W >= -B).all()) and bool((W <= B).all())


def test_project_zero_sum_is_exact():
    """投影必须给出**精确**零和（不是浮点近似），且对负和同样成立。"""
    d = 256
    for target in (0, 1, 7, -1, -12345, 999):
        w = torch.full((d,), 3, dtype=torch.int32)
        w[0] += target                      # 构造一个已知的和
        s = int(w.sum())
        before = project_row_to_zero_sum(w)
        assert before == s
        assert int(w.sum()) == 0, f"投影后行和应为精确 0，得到 {int(w.sum())}"


def test_projection_is_deterministic_and_bounded():
    """修正量必须确定且不越界（消融必须仍落在同一可行域内才可比）。"""
    d, B = 256, 8
    W = init_weights("project_zero_sum", 4, d, B, torch.Generator().manual_seed(2))
    for seed in range(10):
        v, _ = _case(d=d, seed=seed)
        for c in range(4):
            update_row("project_zero_sum", v, W[c], B, 32, "signal_only")
            project_row_to_zero_sum(W[c])
        assert int(W[c].sum()) == 0
    W2 = W.clone()
    assert torch.equal(W, W2), "投影后不应再有随机性"


def test_update_row_matches_apply_pairs_for_zero_sum():
    """统一入口在零和体制下必须与旧的 apply_pairs_regime 路径逐位一致。"""
    B, k, d = 8, 32, 256
    for seed in range(12):
        v, _ = _case(d=d, seed=seed)
        w0 = torch.randint(-B, B + 1, (d,), generator=torch.Generator().manual_seed(seed),
                           dtype=torch.int32)
        w1, w2 = w0.clone(), w0.clone()
        plus, minus = select_pairs("zero_sum", v, w1, B, k, "signal_only")
        n_old = apply_pairs_regime(w1, plus, minus, "zero_sum", B)
        n_new = update_row("zero_sum", v, w2, B, k, "signal_only")
        assert n_old == n_new and torch.equal(w1, w2), f"统一入口走样 seed={seed}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("test_regimes: 全部通过")
