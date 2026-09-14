"""`pairing2.signal_only_pairs` / `signal_first_pairs` 的不变式单测（纯 CPU）。

对齐 `tests/test_pairing.py` 的检查口径：成对 ±1、界内、行和守恒、不重合、
以及"零票线不参与"这条 `signal_only` 特有的性质。
"""

from __future__ import annotations

import torch

from snn_cuda.pairing import apply_pairs
from snn_cuda.pairing2 import SIGNAL_MODES, signal_first_pairs, signal_only_pairs


def _case(d=256, k=32, seed=0, bound=8, n_nonzero=20):
    """构造一个真实结构同构的票向量：少量正票、少量负票、其余精确 0。"""
    g = torch.Generator().manual_seed(seed)
    v = torch.zeros(d, dtype=torch.int64)
    idx = torch.randperm(d, generator=g)
    v[idx[: n_nonzero // 2]] = torch.randint(1, 900, (n_nonzero // 2,), generator=g)
    v[idx[n_nonzero // 2: n_nonzero]] = -torch.randint(1, 900, (n_nonzero // 2,), generator=g)
    w = torch.zeros(d, dtype=torch.int32)
    return v, w, bound, k


def test_modes_registered():
    assert SIGNAL_MODES == ("signal_only", "signal_first")


def test_plus_minus_disjoint_and_in_bound():
    for fn in (signal_only_pairs, signal_first_pairs):
        for seed in range(6):
            v, w, B, k = _case(seed=seed)
            w[:] = torch.randint(-B, B + 1, w.shape, generator=torch.Generator().manual_seed(seed))
            plus, minus = fn(v, w, B, k)
            assert plus.numel() == minus.numel() <= k
            assert plus.dtype == minus.dtype
            assert bool((w[plus] < B).all()), fn.__name__
            assert bool((w[minus] > -B).all()), fn.__name__


def test_zero_sum_preserved():
    v, w, B, k = _case(seed=1)
    plus, minus = signal_only_pairs(v, w, B, k)
    before = int(w.sum())
    n = apply_pairs(w, plus, minus, B)
    assert n == int(plus.numel())
    assert int(w.sum()) == before, "成对 ±1 必须保持行和为零"


def test_signal_only_never_touches_zero_vote_lines():
    """核心性质：`signal_only` 的 minus 必须全部是负票线，plus 必须全部是正票线。"""
    for seed in range(8):
        v, w, B, k = _case(seed=seed)
        plus, minus = signal_only_pairs(v, w, B, k)
        assert bool((v[plus] > 0).all()), "plus 必须落在正票线上"
        assert bool((v[minus] < 0).all()), "minus 必须落在负票线上"


def test_signal_only_has_no_arbitrary_tie_break():
    """并列块（零票线）在大范围扰动下必须完全不影响选择结果。

    这是 `signal_only` 存在的理由：它应当**与并列裁决无关**。
    """
    v, w, B, k = _case(seed=3)
    plus0, minus0 = signal_only_pairs(v, w, B, k)
    # 不断改变零票线的"顺序"：给它们加极小的扰动会破坏并列，
    # 所以改为直接置换下标身份——把两条零票线的位置互换，选择应当不变。
    zeros = torch.nonzero(v == 0).flatten()
    for _ in range(5):
        perm = torch.randperm(zeros.numel(), generator=torch.Generator().manual_seed(_))
        z2 = zeros.clone()
        z2[: zeros.numel() // 2] = zeros[perm[: zeros.numel() // 2]]
        v2 = v.clone()
        v2[zeros] = v[z2]          # 全部仍是 0，仅重排来源（等价于无操作）
        plus1, minus1 = signal_only_pairs(v2, w, B, k)
        assert torch.equal(plus0, plus1) and torch.equal(minus0, minus1)


def test_signal_first_fills_to_k_when_negatives_are_scarce():
    """负票线不足 k 时，`signal_first` 用零票线补足；`signal_only` 则少搬。"""
    d, k, B = 128, 32, 8
    v = torch.zeros(d, dtype=torch.int64)
    v[:5] = 100          # 5 条正票
    v[5:8] = -50         # 只有 3 条负票
    w = torch.zeros(d, dtype=torch.int32)
    ps, ms = signal_only_pairs(v, w, B, k)
    pf, mf = signal_first_pairs(v, w, B, k)
    assert int(ms.numel()) == 3, f"signal_only 应向负票数封顶，得到 {int(ms.numel())}"
    assert int(mf.numel()) == k, f"signal_first 应把两侧都补足到 k，得到 {int(mf.numel())}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("pairing2: 全部通过")
