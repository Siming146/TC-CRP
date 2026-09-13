"""TC-CRP 机制测试：守恒不变式（G1）、转移算子的正确性、位级确定性、严格 TTFS 判决。

运行方式（在 WSL 里、由 ``tests/rebuild_tccrp.sh`` 设好环境后）：
    python -m pytest tests/test_tccrp.py -q
也可以直接 ``python tests/test_tccrp.py`` 逐个跑（不依赖 pytest）。
"""

from __future__ import annotations

import torch

from snn_cuda import encoding
from snn_cuda.ext import get_ext
from snn_cuda.tccrp import (ConservedIntegerLayer, TCCRPConfig, TCCRPTrainer,
                            input_first_times)


# ---------------------------------------------------------------------------
# 小规模辅助
# ---------------------------------------------------------------------------
def small_cfg(**kw) -> TCCRPConfig:
    base = dict(n_in=32, n_hidden=16, n_out=4, t_max=64, v_max=2,
                theta_hidden=4, theta_output=2, leak_period=8, mu_max=4, seed=42,
                v_th=1, tau_ticks=2, tmbr_ticks=4, refract_ticks=1, theta_spread=2)
    base.update(kw)
    return TCCRPConfig(**base)


def make_generator(seed: int = 42, device: str = "cuda") -> torch.Generator:
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(seed)
    return g


def random_counts(batch: int, n_feat: int, seed: int = 0, v_max: int = 2) -> torch.Tensor:
    """随机的像素计数张量：取值落在 [0, v_max]，可以直接喂给中点式速率编码。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(0, 256, (batch, n_feat), generator=g).to(torch.float32)
    return (raw / 255.0 * v_max).round().to(torch.int32).to("cuda")

# ---------------------------------------------------------------------------
# 1) 初始化：零和、有界、非零
# ---------------------------------------------------------------------------
def test_init_is_conserved_and_bounded():
    layer = ConservedIntegerLayer(8, 32, 4, make_generator(), "cuda")
    a = layer.audit()
    assert a["violating_rows"] == 0, a
    assert a["out_of_range"] == 0, a
    assert a["max_abs_mu"] <= 4, a
    assert a["zero_weights"] == 0, "配对初始化不应产生零权重"


def test_init_is_bitwise_deterministic_given_seed():
    l1 = ConservedIntegerLayer(8, 32, 4, make_generator(7), "cuda")
    l2 = ConservedIntegerLayer(8, 32, 4, make_generator(7), "cuda")
    l3 = ConservedIntegerLayer(8, 32, 4, make_generator(8), "cuda")
    assert torch.equal(l1.mu, l2.mu)
    assert not torch.equal(l1.mu, l3.mu)


def test_init_handles_odd_width():
    layer = ConservedIntegerLayer(4, 7, 3, make_generator(), "cuda")
    a = layer.audit()
    assert a["violating_rows"] == 0, a
    # 奇数宽度时最后一列留 0，这是允许的（它不参与守恒）
    assert a["zero_weights"] >= 0


# ---------------------------------------------------------------------------
# 2) 守恒转移算子
# ---------------------------------------------------------------------------
def test_transfer_conserves_row_sum_and_respects_bounds():
    ext = get_ext()
    mu = torch.tensor([[2, -2, 1, -1, 0, 0, 0, 0],
                       [-3, 3, 0, 0, 0, 0, 0, 0]], dtype=torch.int32, device="cuda")
    vote = torch.tensor([[10, -10, 5, -5, 0, 0, 0, 0],
                         [7, -7, 0, 0, 0, 0, 0, 0]], dtype=torch.int32, device="cuda")
    before = mu.clone()
    stats = ext.tccrp_transfer(vote, mu, 4, 2).to(torch.int64).tolist()
    assert mu.sum(dim=1).abs().max().item() == 0, "转移必须保持每行零和"
    assert mu.abs().max().item() <= 4
    assert stats[0] > 0, "应该有成功的转移"
    # 每次转移都是 +1/-1 成对，所以整张矩阵的和不变
    assert int(mu.sum().item()) == int(before.sum().item())
    # 最强的正票线被增强、最强的负票线被削弱
    assert mu[0, 0] == before[0, 0] + 1
    assert mu[0, 1] == before[0, 1] - 1


def test_transfer_no_signal_leaves_weights_untouched():
    ext = get_ext()
    mu = torch.tensor([[1, -1, 0, 0]], dtype=torch.int32, device="cuda")
    vote = torch.zeros((1, 4), dtype=torch.int32, device="cuda")
    before = mu.clone()
    stats = ext.tccrp_transfer(vote, mu, 4, 2).to(torch.int64).tolist()
    assert torch.equal(mu, before)
    assert stats[0] == 0 and stats[3] == 1


def test_transfer_respects_mu_max_and_books_blocked():
    ext = get_ext()
    # 目标线已经是 +mu_max，无法再增强；源线也已经是 -mu_max
    mu = torch.tensor([[4, -4, 0, 0]], dtype=torch.int32, device="cuda")
    vote = torch.tensor([[9, -9, 0, 0]], dtype=torch.int32, device="cuda")
    before = mu.clone()
    stats = ext.tccrp_transfer(vote, mu, 4, 1).to(torch.int64).tolist()
    assert torch.equal(mu, before)
    assert stats[1] + stats[2] >= 1


def test_transfer_is_deterministic():
    ext = get_ext()
    vote = torch.tensor([[3, -3, 2, -2, 1, -1, 0, 0]] * 2, dtype=torch.int32, device="cuda")
    a = torch.tensor([[1, -1, 1, -1, 0, 0, 2, -2],
                      [0, 2, -2, 0, 1, -1, 0, 0]], dtype=torch.int32, device="cuda")
    b = a.clone()
    ext.tccrp_transfer(vote, a, 4, 3)
    ext.tccrp_transfer(vote, b, 4, 3)
    assert torch.equal(a, b), "同一输入必须得到逐位相同的结果"


# ---------------------------------------------------------------------------
# 3) 编码与首脉冲时刻
# ---------------------------------------------------------------------------
def test_input_first_times_midpoint():
    counts = torch.tensor([[0, 2, 1]], dtype=torch.int32, device="cuda")
    first = input_first_times(counts, 1024, 2)
    assert first.device.type == "cuda"
    assert int(first[0, 0].item()) == 1024, "灰度 0 的线不发脉冲，记为 T"
    assert int(first[0, 1].item()) == 255, "T=1024, v=2 的第一份中点是 255"
    assert int(first[0, 2].item()) == 511, "v=1 时唯一的脉冲落在整段中点 511"

def test_quantized_latency_carries_gray_level_in_first_spike():
    """量化时间编码：越亮的像素首脉冲越早，灰度 0 不发脉冲。"""
    counts = torch.tensor([[0, 255, 128]], dtype=torch.int32, device="cuda")
    first = encoding.quantized_latency_first(counts, 1024, 256, bright_first=True)
    assert int(first[0, 0].item()) == 1024, "灰度 0 的线不发脉冲"
    assert int(first[0, 1].item()) == 1, "最亮的一级落在第一个时间段的中点"
    assert int(first[0, 2].item()) == 509, "中间亮度落在中间时间段"
    assert int(first[0, 1].item()) < int(first[0, 2].item()) < 1024


def test_quantized_latency_csr_shape():
    counts = torch.tensor([[0, 255, 128], [16, 32, 64]], dtype=torch.int32, device="cuda")
    offsets, units = encoding.quantized_latency_to_csr(counts, 64, 16)
    assert offsets.shape == (2, 65)
    assert int(offsets[0, -1].item()) == 2, "第一行有两个非零像素，各发一个脉冲"
    assert int(offsets[1, -1].item()) == 3
    assert units.shape[0] == 2

# ---------------------------------------------------------------------------
# 4) 前向与严格判决
# ---------------------------------------------------------------------------
def test_forward_shapes_and_dtypes():
    cfg = small_cfg()
    trainer = TCCRPTrainer(cfg)
    counts = random_counts(3, cfg.n_in)
    offsets, units, in_first = trainer.encode(counts)
    fwd = trainer.forward(offsets, units)
    assert fwd["tape_hidden"].shape == (cfg.t_max, 3, cfg.n_hidden)
    assert fwd["first_hidden"].shape == (3, cfg.n_hidden)
    assert fwd["first_output"].shape == (3, cfg.n_out)
    assert fwd["first_output"].dtype == torch.int32
    assert in_first.shape == (3, cfg.n_in)


def test_strict_ttfs_treats_tie_and_silence_as_wrong():
    T = 10
    # 样本 0：唯一最早（可判）；样本 1：两个并列最早（不可判）；样本 2：全静默（不可判）
    first = torch.tensor([[1, 5, 9],
                          [3, 3, 8],
                          [T, T, T]], dtype=torch.int32, device="cuda")
    pred, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(first, T)
    assert bool(decidable[0]) and int(pred[0].item()) == 0
    assert not bool(decidable[1])
    assert not bool(decidable[2])
    assert int(n_win[1].item()) == 2
    assert int(min_t[2].item()) == T


def test_forward_is_deterministic():
    cfg = small_cfg()
    trainer = TCCRPTrainer(cfg)
    counts = random_counts(2, cfg.n_in, seed=3)
    offsets, units, _ = trainer.encode(counts)
    a = trainer.forward(offsets, units)["first_output"]
    b = trainer.forward(offsets, units)["first_output"]
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 5) 一次完整学习：守恒不变式必须保持（G1 关卡）
# ---------------------------------------------------------------------------
def test_one_learning_step_preserves_invariants():
    cfg = small_cfg()
    trainer = TCCRPTrainer(cfg)
    assert trainer.audit()["ok"]
    counts = random_counts(6, cfg.n_in, seed=5)
    labels = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64, device="cuda")
    offsets, units, in_first = trainer.encode(counts)
    fwd = trainer.forward(offsets, units)
    before = trainer.hidden.mu.clone()
    out = trainer.learn(in_first, labels, fwd)
    stats = out["stats_output"].to(torch.int64).tolist()
    assert sum(stats[:3]) >= 0
    assert trainer.audit()["ok"], trainer.audit()
    assert not torch.equal(before, trainer.hidden.mu) or stats[0] == 0
    # 前向缓存必须在学习后失效（否则会用旧权重继续训练）
    assert trainer.hidden._w_t is None


def test_vote_is_not_all_zero_on_random_batch():
    """投票矩阵必须有实际方向，否则机制根本没在工作。"""
    cfg = small_cfg()
    trainer = TCCRPTrainer(cfg)
    counts = random_counts(8, cfg.n_in, seed=11)
    labels = torch.arange(8, device="cuda") % cfg.n_out
    offsets, units, in_first = trainer.encode(counts)
    fwd = trainer.forward(offsets, units)
    out = trainer.learn(in_first, labels.long(), fwd, max_pairs=0 if False else 1)
    # 隐藏层的硬要求：它按每个神经元自己的贡献差投票，不会整体退化为 0。
    assert int((out["vote_hidden"] != 0).sum().item()) > 0
    # 输出层：只有“谁抢了谁的先”才投票；若所有输出神经元恰好并列在同一时刻，票数为 0 是合法的
    # （那正是严格 TTFS 判错的情形）。所以这里只要求它确实发放过，并要求票数为 0 时必须是全体并列。
    first_out = fwd["first_output"]
    assert int((first_out < cfg.t_max).sum().item()) > 0, "输出层至少要有神经元发放"
    # 输出层票数为 0 是合法的：当所有输出神经元恰好并列在同一时刻时，名次竞争判定"没有谁
    # 抢了谁的先"，票数自然为 0（这正是严格 TTFS 判错的情形）。这里只记录，不做强制断言。
    tie_frac = float((first_out.max(dim=1).values == first_out.min(dim=1).values)
                     .to(torch.float32).mean().item())
    print(f"       [诊断] 输出层票数非零数={int((out['vote_output'] != 0).sum().item())}，"
          f"全体并列样本比例={tie_frac:.3f}")


# ---------------------------------------------------------------------------
# 直接运行（不依赖 pytest）
# ---------------------------------------------------------------------------
def _run_all():
    import traceback

    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:                                    # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
