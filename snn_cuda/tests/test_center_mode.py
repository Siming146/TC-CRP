"""T1 回归测试：``center_mode`` 口径（**纯 CPU，不需要 GPU**）。

背景见 ``snn_cuda/features.py`` 与 ``gpt_plan.md`` §3.3.1：
``conserved_learn.py`` 一直**隐式**使用"逐线减去训练集均值"，而文档 §6.50 却称
$m_j\\equiv0$、不使用全局统计。本测试把该口径钉死：

* ``train_line_mean`` 必须**逐位复现历史口径**（回归）；
* ``none`` 必须**完全不读取训练集统计量**（改训练集不能改变测试集的变换）；
* 两者必须真的不同（否则开关是假动作）；
* 只用训练集定标（改测试集不能改变 $m$）；
* 未知模式必须报错。

运行：
    python -m pytest tests/test_center_mode.py -q
    python tests/test_center_mode.py          # 不依赖 pytest
"""

from __future__ import annotations

import torch

from snn_cuda.features import CENTER_MODES, apply_center_mode


def _rand_feats(n_tr=64, n_te=17, d=32, t_max=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    f_tr = torch.randint(0, t_max + 1, (n_tr, d), generator=g, dtype=torch.int32)
    f_te = torch.randint(0, t_max + 1, (n_te, d), generator=g, dtype=torch.int32)
    return f_tr, f_te


# ---------------------------------------------------------------------------
# 1. `train_line_mean` 逐位复现历史口径（回归）
# ---------------------------------------------------------------------------
def test_train_line_mean_reproduces_history():
    f_tr, f_te = _rand_feats()
    Xtr, Xte, m = apply_center_mode(f_tr, f_te, "train_line_mean")

    # 历史公式：m = round(mean(f_tr, dim=0))，X = f - m
    m_ref = f_tr.to(torch.int64).float().mean(0).round().to(torch.int64)
    assert torch.equal(m, m_ref), "每线基准 m 与历史公式不一致"
    assert torch.equal(Xtr, (f_tr.to(torch.int64) - m_ref).to(torch.int32))
    assert torch.equal(Xte, (f_te.to(torch.int64) - m_ref).to(torch.int32))
    assert Xtr.dtype == torch.int32 and Xte.dtype == torch.int32


# ---------------------------------------------------------------------------
# 2. `none` 完全不读取训练集统计量
# ---------------------------------------------------------------------------
def test_none_reads_no_training_statistics():
    f_tr, f_te = _rand_feats()

    Xtr, Xte, m = apply_center_mode(f_tr, f_te, "none")
    assert m is None, "center_mode=none 不应产出每线基准"
    assert torch.equal(Xtr, f_tr.to(torch.int32)), "none 下 Xtr 必须逐位等于 f_tr"
    assert torch.equal(Xte, f_te.to(torch.int32)), "none 下 Xte 必须逐位等于 f_te"

    # 机械证据：换掉整个训练集，同一个测试集的变换必须**逐位不变**
    f_tr2 = torch.randint_like(f_tr, 0, 100)
    _, Xte2, _ = apply_center_mode(f_tr2, f_te, "none")
    assert torch.equal(Xte, Xte2), "none 下测试集变换受了训练集影响 —— 说明读了统计量"

    # 反向对照：train_line_mean 下同样的替换**必须**改变结果（否则测试无效）
    _, Xte_c1, _ = apply_center_mode(f_tr, f_te, "train_line_mean")
    _, Xte_c2, _ = apply_center_mode(f_tr2, f_te, "train_line_mean")
    assert not torch.equal(Xte_c1, Xte_c2), "对照失效：train_line_mean 竟未受训练集影响"


# ---------------------------------------------------------------------------
# 3. 两个口径真的不同（开关不是假动作）
# ---------------------------------------------------------------------------
def test_modes_differ():
    f_tr, f_te = _rand_feats()
    Xtr_n, _, m_n = apply_center_mode(f_tr, f_te, "none")
    Xtr_c, _, m_c = apply_center_mode(f_tr, f_te, "train_line_mean")
    assert m_n is None and m_c is not None
    assert not torch.equal(Xtr_n, Xtr_c), "两个 center_mode 结果相同，开关无意义"
    # 且差异确实来自逐线偏移：Xtr_c - Xtr_n == -m_c（m_c 形状 (d,)，需广播到 (n,d) 再比）
    diff = Xtr_c.to(torch.int64) - Xtr_n.to(torch.int64)
    assert torch.equal(diff, (-m_c).expand_as(diff)), "差异并非恰好等于逐线偏移 −m"


# ---------------------------------------------------------------------------
# 4. 只用训练集定标：改测试集不得改变 m 与 Xtr
# ---------------------------------------------------------------------------
def test_only_training_set_used_for_calibration():
    f_tr, f_te = _rand_feats()
    Xtr1, _, m1 = apply_center_mode(f_tr, f_te, "train_line_mean")
    f_te2 = torch.randint_like(f_te, 0, 100)
    Xtr2, _, m2 = apply_center_mode(f_tr, f_te2, "train_line_mean")
    assert torch.equal(m1, m2), "每线基准被测试集影响了"
    assert torch.equal(Xtr1, Xtr2), "训练特征被测试集影响了"


# ---------------------------------------------------------------------------
# 5. 形状 / 静默语义 / 未知模式
# ---------------------------------------------------------------------------
def test_shape_dtype_and_silence_preserved():
    t_max = 100
    f_tr, f_te = _rand_feats(t_max=t_max)
    f_tr[0, 0] = t_max          # 静默线：首脉冲记 t_max
    f_te[0, 0] = t_max
    for mode in CENTER_MODES:
        Xtr, Xte, _ = apply_center_mode(f_tr, f_te, mode)
        assert Xtr.shape == f_tr.shape and Xte.shape == f_te.shape
        assert Xtr.dtype == torch.int32 and Xte.dtype == torch.int32
    # train_line_mean 会平移静默值（这是它的语义），但 none 必须原样保留 t_max
    Xtr_n, _, _ = apply_center_mode(f_tr, f_te, "none")
    assert int(Xtr_n[0, 0]) == t_max


def test_unknown_mode_raises():
    f_tr, f_te = _rand_feats()
    for bad in ("train_mean", "line_mean", "", "NONE"):
        try:
            apply_center_mode(f_tr, f_te, bad)
        except ValueError:
            continue
        raise AssertionError(f"未知 center_mode {bad!r} 未报错")


def test_center_modes_registry():
    assert set(CENTER_MODES) == {"none", "train_line_mean"}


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
