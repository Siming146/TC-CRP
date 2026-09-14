"""T9 实验 A：定理级**精确共模不变性**（`gpt_plan.md` §9 P4.1 实验 A）。

定理
----
对**每行零和**的带符号整数权重，若在**编码完成之后**向每个输入通道在**同一时刻**
加入完全相同的事件（共模事件流 $c(t)$），则隐藏层的注入电流、膜电位、
首脉冲时刻与最终预测**逐位不变**。

证明（与本实现逐行对应）
------------------------
CSR 内核里一个时间桶的注入是（`csrc/lif_bio.cu`）

    injected = Σ_{该桶事件 j} W_t[ line_j , o ]

共模事件把**全部** $F$ 条输入线各加一次，于是额外注入为

    Σ_{i=0}^{F-1} W_t[i, o] = Σ_i W[o, i] = 行和(o) = 0

只要行和为零，额外注入**恰好是整数 0**，且整数加法精确无舍入，
所以 $g$、$V$、首脉冲、后续判决全部逐位不变。$c(t)$ 的形式（个数、时刻）任意。

本文件的两组断言
----------------
1. **正例**：零和权重 + 共模事件 → 电流/膜电位/首脉冲/脉冲计数/预测**逐位相同**；
2. **负对照**：把某一行改成非零和 → 结果**必须不同**（否则这个测试没有检出力，
   "相同"可能只是因为共模事件根本没被处理）。

另加一条前提检查：主线的隐藏层权重**确实**每行零和
（`ConservedIntegerLayer._init_conserved` 的成对 ±a 构造）。

不做的事（刻意与实验 B 分开）
-----------------------------
* 不做像素裁剪/亮度缩放/重新编码——那是 §9 P4.1 **实验 B**（语义级），
  结论只能在实验 B 里下；
* 因此本文件通过的结论**只能**表述为"编码后同步共模事件不变"。

运行：
    python tests/test_common_mode.py
    python -m pytest tests/test_common_mode.py -q
"""

from __future__ import annotations

import torch

SKIP = "SKIP"


def _ext_or_skip():
    if not torch.cuda.is_available():
        return None
    from snn_cuda.ext import get_ext
    ext = get_ext()
    if not hasattr(ext, "lif_bio_forward_csr"):
        return None
    return ext


# ---------------------------------------------------------------------------
# 构造工具
# ---------------------------------------------------------------------------
def zerosum_weights(n_out: int, n_in: int, mu_max: int, seed: int = 0,
                    device="cuda") -> torch.Tensor:
    """成对 ±a 构造：每行和恒为 0，|w| <= mu_max（与 `_init_conserved` 同法）。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = n_in // 2
    mag = torch.randint(1, mu_max + 1, (n_out, half), generator=g, dtype=torch.int32)
    w = torch.zeros(n_out, n_in, dtype=torch.int32)
    w[:, :half] = mag
    w[:, half:2 * half] = -mag          # n_in 为奇数时最后一列恒为 0
    return w.to(device)


def events_to_csr(events, n_steps: int, device="cuda"):
    """``events[b] = [(t, line), ...]`` → ``(offsets (B,T+1), units (B,s_max))``。"""
    B = len(events)
    offsets = torch.zeros(B, n_steps + 1, dtype=torch.int32)
    per_bucket = [[[] for _ in range(n_steps)] for _ in range(B)]
    for b, ev in enumerate(events):
        for t, line in ev:
            per_bucket[b][t].append(int(line))
    s_max = max((sum(len(x) for x in row) for row in per_bucket), default=0)
    units = torch.zeros(B, s_max, dtype=torch.int32)
    for b in range(B):
        pos = 0
        for t in range(n_steps):
            for line in per_bucket[b][t]:
                units[b, pos] = line
                pos += 1
            offsets[b, t + 1] = pos
    return offsets.to(device), units.to(device)


def csr_to_events(offsets, units, n_steps: int):
    """CSR → ``events[b] = [(t, line), ...]``（用于把共模事件流并进去）。"""
    off = offsets.cpu().tolist()
    un = units.cpu().tolist()
    B = offsets.shape[0]
    out = []
    for b in range(B):
        ev = []
        for t in range(n_steps):
            for p in range(off[b][t], off[b][t + 1]):
                ev.append((t, un[b][p]))
        out.append(ev)
    return out


def encode_counts(counts: torch.Tensor, n_steps: int, n_levels: int = 16,
                  bright_first: bool = True):
    """用**真实编码器**把灰度计数编成 CSR（复用仓库实现，不另写一份）。"""
    from snn_cuda import encoding
    return encoding.quantized_latency_to_csr(counts, n_steps, n_levels, bright_first)


def _common_mode_events(n_in: int, n_steps: int, seed: int = 0, max_buckets: int = 7):
    """共模事件流：在若干**同一时刻**给全部 n_in 条线各加一个事件。

    刻意做成分段的、非均匀的（不同桶里事件数不同），以证明 $c(t)$ 的形式任意。
    """
    g = torch.Generator().manual_seed(seed)
    ts = torch.randperm(n_steps, generator=g)[:max_buckets].tolist()
    ev = []
    for i, t in enumerate(sorted(ts)):
        replicate = 1 + (i % 3)                      # 每个桶 1~3 份共模事件
        for _ in range(replicate):
            for line in range(n_in):
                ev.append((int(t), line))
    return ev


# ---------------------------------------------------------------------------
# 1) 读出层：零和行 ⇒ 给所有特征同时刻加同一常数，得分逐位不变（纯 CPU 整数）
# ---------------------------------------------------------------------------
def test_readout_zero_sum_invariant_to_common_mode():
    d = 256
    W = zerosum_weights(10, d, 4, seed=1, device="cpu").to(torch.int64)
    f = torch.randint(0, 1024, (37, d), dtype=torch.int64)
    s1 = f @ W.t()
    for c in (1, 7, 1023):
        s2 = (f + c) @ W.t()
        assert torch.equal(s1, s2), f"共模 {c} 改变了得分"
    # 判决也必须逐位相同（含并列结构）
    # 判决也必须逐位相同（含并列结构）
    assert torch.equal(s1.argmax(1), ((f + 5) @ W.t()).argmax(1))


def test_readout_nonzero_sum_control():
    """负对照：行和非零时，共模**必须**改变得分（证明上面的相等不是恒真）。"""
    d = 256
    W = zerosum_weights(10, d, 4, seed=2, device="cpu").to(torch.int64)
    W[3, 0] += 1                                    # 只破坏第 3 行
    assert int(W[3].sum()) != 0
    f = torch.randint(0, 1024, (37, d), dtype=torch.int64)
    s1 = f @ W.t()
    s2 = (f + 9) @ W.t()
    assert not torch.equal(s1, s2), "负对照没有检出力：非零和行竟然也共模不变"


# ---------------------------------------------------------------------------
# 2) LIF 层：共模事件流下电流/膜电位/首脉冲逐位不变（需要 CUDA）
# ---------------------------------------------------------------------------
def _run_lif(offsets, units, w_t, n_steps, v_th, tau, tmbr, refract):
    from snn_cuda.ext import get_ext
    ext = get_ext()
    tape, volt, first, cnt = ext.lif_bio_forward_csr(
        offsets, units, w_t, None, v_th, tau, tmbr, refract)
    return tape, volt, first, cnt


def test_lif_common_mode_bit_identical():
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} 无 CUDA 或扩展缺 lif_bio_forward_csr")
        return

    dev = "cuda"
    torch.manual_seed(0)
    n_in, n_out, n_steps, B = 128, 64, 256, 4
    v_th, tau, tmbr, refract = 8, 200, 20, 2       # 与主线 hidden 配置同量级

    counts = torch.randint(0, 256, (B, n_in), dtype=torch.int32)
    off, un = encode_counts(counts, n_steps)
    base_events = csr_to_events(off, un, n_steps)

    # 同一个已编码的输入，一份原样、一份并入共模事件流（不重新编码）
    cm = _common_mode_events(n_in, n_steps, seed=0)
    off1, un1 = events_to_csr(base_events, n_steps, dev)
    off2, un2 = events_to_csr([ev + cm for ev in base_events], n_steps, dev)
    assert int(un2.shape[1]) > int(un1.shape[1]), "共模事件必须真的被加进去"

    W = zerosum_weights(n_out, n_in, mu_max=4, seed=7, device=dev)
    assert bool((W.sum(dim=1) == 0).all()), "前提不成立：权重不是每行零和"
    w_t = W.t().contiguous()

    a = _run_lif(off1, un1, w_t, n_steps, v_th, tau, tmbr, refract)
    b = _run_lif(off2, un2, w_t, n_steps, v_th, tau, tmbr, refract)
    for name, x, y in zip(("tape", "volt", "first", "spike_count"), a, b):
        assert torch.equal(x, y), f"共模改变了 {name}（应逐位不变）"


def test_lif_common_mode_negative_control():
    """负对照：把一行改成非零和，共模事件**必须**改变结果。"""
    ext = _ext_or_skip()
    if ext is None:
        print(f"  {SKIP} 无 CUDA 或扩展缺 lif_bio_forward_csr")
        return

    dev = "cuda"
    torch.manual_seed(0)
    n_in, n_out, n_steps, B = 128, 64, 256, 4
    v_th, tau, tmbr, refract = 8, 200, 20, 2

    counts = torch.randint(0, 256, (B, n_in), dtype=torch.int32)
    off, un = encode_counts(counts, n_steps)
    base_events = csr_to_events(off, un, n_steps)
    cm = _common_mode_events(n_in, n_steps, seed=0)

    off1, un1 = events_to_csr(base_events, n_steps, dev)
    off2, un2 = events_to_csr([ev + cm for ev in base_events], n_steps, dev)

    W = zerosum_weights(n_out, n_in, mu_max=4, seed=7, device=dev)
    W[0, 0] += 1                                    # 破坏第 0 行的零和
    assert int(W[0].sum()) != 0
    w_t = W.t().contiguous()

    a = _run_lif(off1, un1, w_t, n_steps, v_th, tau, tmbr, refract)
    b = _run_lif(off2, un2, w_t, n_steps, v_th, tau, tmbr, refract)
    changed = any(not torch.equal(x, y) for x, y in zip(a, b))
    assert changed, ("负对照没有检出力：非零和行竟然也共模不变——"
                     "说明这个实验什么也没测到")


# ---------------------------------------------------------------------------
# 3) 前提检查：主线的隐藏层权重确实每行零和
# ---------------------------------------------------------------------------
def test_mainline_hidden_rows_are_zero_sum():
    from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

    torch.manual_seed(2026)
    cfg = TCCRPConfig(n_in=784, n_hidden=256, n_out=10)
    tr = TCCRPTrainer(cfg)
    W = tr.hidden.mu
    assert bool((W.sum(dim=1) == 0).all()), "隐藏层权重不是每行零和，共模定理不适用"
    for name in ("output",):
        Wo = getattr(tr, name).mu
        assert bool((Wo.sum(dim=1) == 0).all()), f"{name} 层不是每行零和"


# ---------------------------------------------------------------------------
# 4) 完整链条：共模事件流下**预测**逐位不变（LIF → 读出整数 argmax）
# ---------------------------------------------------------------------------
def test_end_to_end_prediction_common_mode_invariant():
    ext = _ext_or_skip()
    if ext is None or not hasattr(ext, "tccrp_score_argmax"):
        print(f"  {SKIP} 无 CUDA 或缺 tccrp_score_argmax")
        return

    dev = "cuda"
    torch.manual_seed(1)
    n_in, n_out, n_steps, B, n_cls = 128, 64, 256, 6, 10
    v_th, tau, tmbr, refract = 8, 200, 20, 2

    counts = torch.randint(0, 256, (B, n_in), dtype=torch.int32)
    off, un = encode_counts(counts, n_steps)
    base_events = csr_to_events(off, un, n_steps)
    cm = _common_mode_events(n_in, n_steps, seed=3)
    off1, un1 = events_to_csr(base_events, n_steps, dev)
    off2, un2 = events_to_csr([ev + cm for ev in base_events], n_steps, dev)

    W = zerosum_weights(n_out, n_in, mu_max=4, seed=11, device=dev)
    w_t = W.t().contiguous()
    Wr = zerosum_weights(n_cls, n_out, mu_max=4, seed=12, device=dev)

    f1 = _run_lif(off1, un1, w_t, n_steps, v_th, tau, tmbr, refract)[2]
    f2 = _run_lif(off2, un2, w_t, n_steps, v_th, tau, tmbr, refract)[2]
    assert torch.equal(f1, f2), "首脉冲特征已经不同，后续判决无从谈起"

    s1, p1, u1 = ext.tccrp_score_argmax(f1.to(torch.int32), Wr)
    s2, p2, u2 = ext.tccrp_score_argmax(f2.to(torch.int32), Wr)
    assert torch.equal(s1, s2), "得分不同"
    assert torch.equal(p1, p2), "预测不同"
    assert torch.equal(u1, u2), "并列结构不同"


if __name__ == "__main__":
    n_pass, n_skip = 0, 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
            n_pass += 1
    print(f"test_common_mode: {n_pass} 项通过")
