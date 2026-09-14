"""T7 逐位等价测试：整数 CUDA 读出路径 vs Python 参考实现。

对应 `gpt_plan.md` §7 P2.2。两个断言：

1. ``tccrp_score_argmax``（整数点积 + argmax）与 Python 的
   ``float64`` 参考实现**逐位一致**（两者都在算精确整数，只是承载不同）；
2. ``tccrp_transfer_k``（k 直到 128）与 Python 的
   ``snn_cuda.pairing.topk_pairs`` + ``apply_pairs`` **逐位一致**，
   包括"先用更新前的权重算全部可行性、再统一施加"这个顺序。

需要 CUDA；无 CUDA 或无新符号时**跳过**而不是失败（编译在 T5 之后进行）。

运行：
    python tests/test_conserved_cuda.py
    python -m pytest tests/test_conserved_cuda.py -q
"""

from __future__ import annotations

import torch

from snn_cuda.pairing import apply_pairs, topk_pairs

SKIP = "SKIP"


def _ext_or_skip():
    if not torch.cuda.is_available():
        return None
    from snn_cuda.ext import get_ext
    ext = get_ext()
    if not hasattr(ext, "tccrp_score_argmax") or not hasattr(ext, "tccrp_transfer_k"):
        return None
    return ext


def _zero_sum_row(d, bound, g):
    """成对 ±m 构造，严格零和（与 tests/test_pairing.py 同法）。"""
    half = d // 2
    mag = torch.randint(1, bound + 1, (half,), generator=g, dtype=torch.int32)
    w = torch.zeros(d, dtype=torch.int32)
    perm = torch.randperm(d, generator=g)
    w[perm[:half]] = mag
    w[perm[half:2 * half]] = -mag
    return w


def _force_zero_sum_row(w: torch.Tensor, bound: int) -> torch.Tensor:
    """把一行整数权重调回**严格**行和为零且 |w| <= bound（加饱和后必须修复）。"""
    r = int(w.sum())
    guard = 0
    while r != 0 and guard < 10000:
        guard += 1
        if r > 0:
            cand = (w > -bound).nonzero()
            if cand.numel() == 0:
                break
            j = int(cand[0])
            delta = min(r, int(w[j]) + bound)
            w[j] -= delta
            r -= delta
        else:
            cand = (w < bound).nonzero()
            if cand.numel() == 0:
                break
            j = int(cand[0])
            delta = min(-r, bound - int(w[j]))
            w[j] += delta
            r += delta
    return w


def _py_score_argmax(x, w):
    S = x.to(torch.float64) @ w.t().to(torch.float64)     # 精确整数
    best = S.max(dim=1).values
    uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
    return S, S.argmax(1), uniq


# ---------------------------------------------------------------------------
def test_score_argmax_bit_exact():
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} test_score_argmax_bit_exact（无 CUDA 或新符号未编译）")
        return
    g = torch.Generator().manual_seed(0)
    N, d, n_out, bound = 64, 128, 10, 48
    x = torch.randint(0, 1024, (N, d), generator=g, dtype=torch.int32)
    w = torch.stack([_zero_sum_row(d, bound, g) for _ in range(n_out)])

    S_py, pred_py, uniq_py = _py_score_argmax(x, w)
    S_cu, pred_cu, uniq_cu = ext.tccrp_score_argmax(x.cuda(), w.cuda())
    S_cu, pred_cu, uniq_cu = S_cu.cpu(), pred_cu.cpu(), uniq_cu.cpu()

    assert torch.equal(S_cu.to(torch.int64), S_py.to(torch.int64)), "整数得分不一致"
    assert torch.equal(pred_cu.to(torch.int32), pred_py.to(torch.int32)), "argmax 不一致"
    assert torch.equal(uniq_cu.to(torch.bool), uniq_py), "唯一最高标记不一致"


def test_score_argmax_ties():
    """并列时必须两边都判为"不唯一"，且下标都取最小者。"""
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} test_score_argmax_ties（无 CUDA 或新符号未编译）")
        return
    d, n_out = 32, 4
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 5, (8, d), generator=g, dtype=torch.int32)
    w = torch.zeros(n_out, d, dtype=torch.int32)          # 全零 ⇒ 全部并列
    S_py, pred_py, uniq_py = _py_score_argmax(x, w)
    S_cu, pred_cu, uniq_cu = ext.tccrp_score_argmax(x.cuda(), w.cuda())
    assert torch.equal(S_cu.cpu().to(torch.int64), S_py.to(torch.int64))
    assert torch.equal(pred_cu.cpu().to(torch.int32), pred_py.to(torch.int32))
    assert torch.equal(uniq_cu.cpu().to(torch.bool), uniq_py)
    assert not bool(uniq_cu.any()), "全零权重下不应出现唯一最高"


def test_transfer_k_bit_exact():
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} test_transfer_k_bit_exact（无 CUDA 或新符号未编译）")
        return
    for k in (1, 8, 32, 128):
        for sat in (0.0, 0.5):
            g = torch.Generator().manual_seed(100 + k)
            d, n_out, bound = 512, 10, 8
            vote = torch.randint(-40, 41, (n_out, d), generator=g, dtype=torch.int32)
            mu = torch.stack([_zero_sum_row(d, bound, g) for _ in range(n_out)]).contiguous()
            if sat > 0:
                n_sat = int(d * sat)
                idx = torch.randperm(d, generator=g)[:n_sat]
                mu[:, idx[:n_sat // 2]] = bound
                mu[:, idx[n_sat // 2:]] = -bound
                for o in range(n_out):                     # 加饱和会破坏零和，逐行修回
                    mu[o] = _force_zero_sum_row(mu[o], bound)
            assert int(mu.sum(1).abs().max()) == 0, "构造失败：行和不为零"
            assert int(mu.abs().max()) <= bound, "构造失败：越界"

            # ---- Python 参考 ----
            mu_py = mu.clone()
            applied_py = blocked_py = 0
            for o in range(n_out):
                order = torch.argsort(vote[o], descending=True, stable=True)
                plus, minus = topk_pairs(vote[o], mu_py[o], bound, k)
                proposed = k
                n_ok = apply_pairs(mu_py[o], plus, minus, bound)
                applied_py += n_ok
                blocked_py += proposed - n_ok

            # ---- CUDA ----
            mu_cu = mu.cuda()
            order_cu = torch.argsort(vote.cuda(), descending=True, stable=True, dim=1)
            stats = ext.tccrp_transfer_k(order_cu.to(torch.int32), mu_cu,
                                         bound, k).cpu()
            applied_cu, blocked_cu = int(stats[0]), int(stats[1])

            assert torch.equal(mu_cu.cpu(), mu_py), \
                f"k={k} sat={sat} 权重不一致（逐位比较失败）"
            assert applied_cu == applied_py, f"k={k} sat={sat} applied 不一致"
            assert blocked_cu == blocked_py, f"k={k} sat={sat} blocked 不一致"
            assert int(mu_cu.cpu().sum(1).abs().max()) == 0, "转移后行和不再为零"
            assert int(mu_cu.cpu().abs().max()) <= bound, "转移后越界"


def test_transfer_k_rejects_k_over_128():
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} test_transfer_k_rejects_k_over_128（无 CUDA 或新符号未编译）")
        return
    g = torch.Generator().manual_seed(7)
    d, n_out = 512, 10
    vote = torch.zeros(n_out, d, dtype=torch.int32)
    mu = torch.zeros(n_out, d, dtype=torch.int32)
    order = torch.argsort(vote.cuda(), descending=True, stable=True, dim=1).to(torch.int32)
    for bad in (0, 129, 1000):
        try:
            ext.tccrp_transfer_k(order, mu.cuda(), 8, bad)
        except Exception:  # noqa: BLE001
            continue
        raise AssertionError(f"k={bad} 未被拒绝")


# ---------------------------------------------------------------------------
def main() -> int:
    tests = [v for kk, v in sorted(globals().items()) if kk.startswith("test_") and callable(v)]
    failed = skipped = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过（跳过项在输出中标注 SKIP）")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
