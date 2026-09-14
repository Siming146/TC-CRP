"""`snn_cuda/regimes.py` 的不变式单测（纯 CPU）。

最重要的一条是**等价性**：零和体制必须与主线逐位一致。
`regimes.select_pairs` 是把主线逻辑抽象成 $(\\text{lo},\\text{hi})$ 后的版本，
一旦抽象走样，T9 实验 B 的三组对照就不再可比——所以这条断言要钉死。
"""

from __future__ import annotations

import torch

from snn_cuda.pairing import apply_pairs, topk_pairs
from snn_cuda.pairing2 import signal_only_pairs
from snn_cuda.regimes import (BIG, REGIMES, apply_pairs_regime, bounds, in_bounds_mask,
                              init_weights, rowsum_target, select_pairs)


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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("test_regimes: 全部通过")
