"""T8 单元测试：守恒配对的两种选择策略（**纯 CPU**）。

对应 `gpt_plan.md` §7 P2.3。要证明的性质：

1. **守恒**：两种策略施加后，行和**严格**保持为零；
2. **界内**：任何一次更新都不越过 ``|W| <= B``；
3. **成对**：``plus`` 与 ``minus`` 下标不重合，长度相同；
4. **容量感知确实更强**：在存在饱和线时，它凑出的合法对数 **>= top-k**；
5. **不改变语义**：候选都合法时，两种策略结果一致（容量感知不发明新偏好）；
6. **排序仍按名次**：容量感知取到的 plus 仍是"跳过饱和后票数最高"的那些。

运行：
    python -m pytest tests/test_pairing.py -q
    python tests/test_pairing.py
"""

from __future__ import annotations

import torch

from snn_cuda.pairing import (PAIR_FNS, PAIRING_MODES, apply_pairs,
                              capacity_aware_pairs, topk_pairs)


def _force_zero_sum(w: torch.Tensor, bound: int) -> torch.Tensor:
    """把整数权重调成**严格**行和为零，且保持 |w| <= bound。"""
    r = int(w.sum())
    guard = 0
    while r != 0 and guard < 10000:
        guard += 1
        if r > 0:                      # 总和偏高：找一个还能减的位置
            cand = (w > -bound).nonzero()
            if cand.numel() == 0:
                break
            j = int(cand[0])
            delta = min(r, int(w[j]) + bound)
            w[j] -= delta
            r -= delta
        else:                          # 总和偏低：找一个还能加的位置
            cand = (w < bound).nonzero()
            if cand.numel() == 0:
                break
            j = int(cand[0])
            delta = min(-r, bound - int(w[j]))
            w[j] += delta
            r += delta
    return w


def _setup(d=64, seed=0, saturate_frac=0.0, bound=4, k=8):
    """构造一个**严格零和**的整数权重行，并可选地人为制造饱和线。

    注意：不能靠"减去四舍五入的均值"来造零和——那会把总和改成
    −d·round(mean)，而不是 0（这个错误曾让本文件的前三版断言全部失效）。
    这里用成对 ±m 的构造，天然精确零和。
    """
    g = torch.Generator().manual_seed(seed)
    vote = torch.randint(-50, 51, (d,), generator=g, dtype=torch.int32)
    half = d // 2
    mag = torch.randint(1, bound + 1, (half,), generator=g, dtype=torch.int32)
    w = torch.zeros(d, dtype=torch.int32)
    perm = torch.randperm(d, generator=g)
    w[perm[:half]] = mag
    w[perm[half:2 * half]] = -mag
    if saturate_frac > 0:
        n_sat = int(d * saturate_frac)
        idx = torch.randperm(d, generator=g)[:n_sat]
        w[idx[:n_sat // 2]] = bound          # 顶部饱和：不能再 +1
        w[idx[n_sat // 2:]] = -bound         # 底部饱和：不能再 -1
        w = _force_zero_sum(w, bound)
    assert int(w.sum()) == 0, f"构造失败：行和 {int(w.sum())} ≠ 0"
    assert int(w.abs().max()) <= bound, f"构造失败：越界 {int(w.abs().max())}"
    return vote, w


def _apply(vote, w, bound, k, mode):
    w = w.clone()
    fn = topk_pairs if mode == "topk" else capacity_aware_pairs
    plus, minus = fn(vote, w, bound, k)
    n = apply_pairs(w, plus, minus, bound)
    return w, int(plus.numel()), n


# ---------------------------------------------------------------------------
def test_conservation_and_bounds():
    for frac in (0.0, 0.3, 0.7):
        for mode in PAIRING_MODES:
            vote, w0 = _setup(saturate_frac=frac)
            w, n_pairs, n_applied = _apply(vote, w0, 4, 8, mode)
            assert int(w.sum()) == int(w0.sum()) == 0, \
                f"{mode} frac={frac} 破坏了行和守恒：{int(w.sum())}"
            assert int(w.abs().max()) <= 4, \
                f"{mode} frac={frac} 越界：max|W|={int(w.abs().max())}"


def test_pairs_are_well_formed():
    for mode in PAIRING_MODES:
        vote, w = _setup(saturate_frac=0.3)
        fn = topk_pairs if mode == "topk" else capacity_aware_pairs
        plus, minus = fn(vote, w, 4, 8)
        assert plus.numel() == minus.numel(), f"{mode} 两端对数不等"
        assert plus.numel() <= 8
        if plus.numel():
            assert not bool((plus == minus).any()), f"{mode} 出现自己给自己搬"


def test_capacity_aware_never_worse_than_topk():
    """饱和越多，容量感知的优势越明显；任何情况下都不应更差。"""
    worse = []
    for seed in range(8):
        for frac in (0.0, 0.2, 0.5, 0.8):
            vote, w = _setup(seed=seed, saturate_frac=frac)
            _, n_top, _ = _apply(vote, w, 4, 8, "topk")
            _, n_cap, _ = _apply(vote, w, 4, 8, "capacity_aware")
            if n_cap < n_top:
                worse.append((seed, frac, n_top, n_cap))
    assert not worse, f"容量感知在以下情形更差：{worse}"


def test_capacity_aware_strictly_better_when_saturated():
    """高饱和 + 大 k 时，容量感知应当**严格**凑出更多合法对（否则开关无意义）。"""
    vote, w = _setup(seed=1, saturate_frac=0.6, d=128, bound=4, k=32)
    _, n_top, _ = _apply(vote, w, 4, 32, "topk")
    _, n_cap, _ = _apply(vote, w, 4, 32, "capacity_aware")
    assert n_cap > n_top, f"高饱和下容量感知未取得更多合法对：{n_top} vs {n_cap}"


def test_identical_when_no_saturation():
    """**确实没有**饱和线时，两种策略必须完全一致（容量感知不发明新偏好）。

    注意：``saturate_frac=0`` 并不等于"没有饱和线"——构造里幅度可取到 bound，
    那些线本来就已饱和。这里显式把幅度限制在 [1, bound−1]，确保无一条线在界上。
    """
    d, bound, k = 128, 4, 8
    g = torch.Generator().manual_seed(3)
    vote = torch.randint(-50, 51, (d,), generator=g, dtype=torch.int32)
    mag = torch.randint(1, bound, (d // 2,), generator=g, dtype=torch.int32)   # 1..bound-1
    w = torch.zeros(d, dtype=torch.int32)
    perm = torch.randperm(d, generator=g)
    w[perm[:d // 2]] = mag
    w[perm[d // 2:]] = -mag
    assert int(w.abs().max()) < bound, "前置条件失败：仍有线在界上"
    p1, m1 = topk_pairs(vote, w, bound, k)
    p2, m2 = capacity_aware_pairs(vote, w, bound, k)
    # 语义等价只能按**集合**比较：apply_pairs 对 plus / minus 各自独立 scatter_add，
    # 哪条 plus 配哪条 minus 不影响最终权重（顺序无关）。
    assert sorted(p1.tolist()) == sorted(p2.tolist()), \
        f"无饱和时 plus 集合不同：{sorted(p1.tolist())} vs {sorted(p2.tolist())}"
    assert sorted(m1.tolist()) == sorted(m2.tolist()), \
        f"无饱和时 minus 集合不同：{sorted(m1.tolist())} vs {sorted(m2.tolist())}"


def test_capacity_aware_respects_ranking():
    """容量感知取到的 plus 必须仍是"跳过饱和后票数最高"的那些。"""
    vote, w = _setup(seed=5, saturate_frac=0.4, d=64, bound=4, k=6)
    plus, _ = capacity_aware_pairs(vote, w, 4, 6)
    # 必须与实现用同一个并列裁决（stable ⇒ 下标小者优先），否则并列时构不出期望顺序
    order = torch.argsort(vote, descending=True, stable=True)
    feas = [int(j) for j in order if int(w[j]) < 4]
    assert plus.tolist() == feas[:plus.numel()], "容量感知没有按名次取线"


def test_row_sum_stays_zero_over_many_updates():
    """反复更新 200 次，行和必须始终严格为零。"""
    vote, w = _setup(seed=7, saturate_frac=0.3, d=64, bound=4, k=8)
    w = w.clone()
    g = torch.Generator().manual_seed(11)
    for _ in range(200):
        v = vote + torch.randint(-20, 21, vote.shape, generator=g, dtype=torch.int32)
        plus, minus = capacity_aware_pairs(v, w, 4, 8)
        apply_pairs(w, plus, minus, 4)
        assert int(w.sum()) == 0
        assert int(w.abs().max()) <= 4


def test_pairing_modes_registry():
    """四个策略都必须在册，**且每一个都有分派函数**。

    第二条断言是这条测试真正的价值：`signal_first` 曾经因为
    `pair_fn = topk_pairs if ... else capacity_aware_pairs` 这种三元分派
    被静默路由到 `capacity_aware`，跑出来的结果其实是另一条规则的。
    按名分派 + 覆盖性断言可以杜绝这一类静默错配。
    """
    assert set(PAIRING_MODES) == {"topk", "capacity_aware", "signal_only", "signal_first"}
    assert set(PAIR_FNS) == set(PAIRING_MODES), "有策略没有分派函数，或反之"
    for name, fn in PAIR_FNS.items():
        assert callable(fn), f"{name} 的分派目标不是可调用的"


# ---------------------------------------------------------------------------
def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
