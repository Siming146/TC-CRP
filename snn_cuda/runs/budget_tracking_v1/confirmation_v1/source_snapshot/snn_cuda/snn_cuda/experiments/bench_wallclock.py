"""实测墙钟对比：守恒整数转移 vs 浮点 STDP vs 代理梯度。

目的
----
`docs/results_mechanism.md` §6.35 与 `analyze.md` §8.2 给了 TC-CRP 的**算子计数**
（每个突触每步 1 次整数比较 + 摊薄后的整数加，无乘法、无浮点），但一直没有
**实测墙钟**。本脚本补上这个缺口，回答"门级代价可数"这条主张能否落到实测时间上。

三条路径（同一批数据、同一 batch、同一设备）
-------------------------------------------
  A. TC-CRP：一次完整学习步骤 = 前向（可关闭）+ 票数聚合 + 守恒转移
  B. 浮点 STDP 基线：标准三件套——突触前迹衰减、权重的迹衰减 + Hebb 外积、权重裁剪
  C. 代理梯度 BPTT 基线：前向 + 反向（两次矩阵乘 + 代理导数）

口径说明（必须与数字一起读）
  * A 的**学习算子本身**很便宜（每次转移只碰 2 条线）；
  * B/C 的代价集中在**对整张权重矩阵的逐时间步运算**（$O(TFS)$），因此必须真实实现
    才能比较，不能只比"单次转移"vs"单次乘加"；
  * 三者都用 float32 存 STDP/SG 的权重（它们的原文口径），A 用 int32。
  * 计时用 CUDA event，包含 warmup，重复若干次取中位数。
  * **工作量必须一起看**：B/C 的代价是 O(T·B·n_pre·n_post) 的稠密浮点运算；
    A 的学习算子是 O(F) 的整数取极值与加法。两者的**运算结构**不同，
    本脚本量的是各自的端到端时间，不是"同一种运算谁快"。

用法：
    python -m snn_cuda.experiments.bench_wallclock --batch 128 --iters 30
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=1,
        t_max=args.t_max, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=24, v_th_hidden=8, tau_ticks=200, tmbr_ticks=20, refract_ticks=2,
        theta_spread=4, hidden_theta_spread=8, mu_max=4, max_pairs=1,
        gain_delta=16, gain_max=4, freeze_hidden=True,
        neuron_model="bio", seed=2026, device="cuda",
    )


def timeit(fn, iters: int, warmup: int = 5):
    """CUDA event 计时，返回中位毫秒数。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def bench_tccrp(trainer, batch_counts, labels, args):
    """A. TC-CRP 一次学习步骤。"""
    offsets, units, in_first = trainer.encode(batch_counts)
    cfg = trainer.cfg

    def forward_only():
        trainer.forward(offsets, units)

    fwd = trainer.forward(offsets, units)
    # 输出层看到的是隐藏层首脉冲（256 条线），不是输入层的 784 条线
    hid_first = fwd["first_hidden"]
    # 只测两个学习内核（票数聚合 + 守恒转移）
    def learn_kernels():
        fo = fwd["first_output"]
        rows = torch.arange(labels.shape[0], device=fo.device)
        t_correct = fo[rows, labels]
        masked = fo.clone()
        masked[rows, labels] = cfg.t_max + 1
        first_wrong = masked.min(dim=1).values
        v = trainer.ext.tccrp_votes(
            hid_first, fo, labels.to(torch.int32), None, t_correct, first_wrong,
            None, None, 0, cfg.t_max, cfg.gain_delta, cfg.gain_max, True, 1)
        trainer.ext.tccrp_transfer(v, trainer.output.mu, trainer.output.mu_max, 1)

    def full_step():
        f2 = trainer.forward(offsets, units)
        fo = f2["first_output"]
        rows = torch.arange(labels.shape[0], device=fo.device)
        t_correct = fo[rows, labels]
        masked = fo.clone()
        masked[rows, labels] = cfg.t_max + 1
        first_wrong = masked.min(dim=1).values
        v = trainer.ext.tccrp_votes(
            f2["first_hidden"], fo, labels.to(torch.int32), None, t_correct, first_wrong,
            None, None, 0, cfg.t_max, cfg.gain_delta, cfg.gain_max, True, 1)
        trainer.ext.tccrp_transfer(v, trainer.output.mu, trainer.output.mu_max, 1)

    return {
        "forward_only": timeit(forward_only, args.iters),
        "learn_kernels": timeit(learn_kernels, args.iters),
        "full_step": timeit(full_step, args.iters),
    }


def bench_stdp(spike_tape, counts, args):
    """B. 浮点 STDP：逐时间步对整张权重矩阵做迹衰减 + Hebb 外积 + 裁剪。

    这是 STDP 的**标准实现形态**（Diehl & Cook 2015 一类的无监督 STDP 都是这个结构）：
    每个时间步对整个 (n_pre, n_post) 权重矩阵做运算，因此代价 ~ O(T * B * n_pre * n_post)。

    输入编码的影响必须点明：TC-CRP 用的是"每条输入线一个脉冲"，在那种输入下 STDP 的
    突触前迹无法累积（每线只发一次）。因此这里另给一个 ``--stdp_poisson`` 变体，
    把同样的图像按像素强度做成 Poisson 脉冲串（多次发放）——那才是 STDP 的常规输入，
    也是计算量上对 STDP 最公平的设定。
    """
    T, B, n_pre = spike_tape.shape
    n_post = args.stdp_post
    dev = spike_tape.device

    if args.stdp_poisson:
        # 用隐藏层在该 batch 上的实际发放率作为 Poisson 速率（每个突触前神经元一条速率），
        # 再生成多次发放的脉冲串——这是 STDP 的常规输入口径（迹能够累积）。
        rate = spike_tape.float().mean(dim=0) * args.stdp_rate    # (B, n_pre)
        x = (torch.rand(T, B, n_pre, device=dev) < rate.unsqueeze(0)).float()
    else:
        x = spike_tape.float()

    w = torch.randn(n_pre, n_post, device=dev) * 0.1
    pre_trace = torch.zeros(B, n_pre, device=dev)
    post_trace = torch.zeros(B, n_post, device=dev)
    lr = 0.01
    decay = float(torch.exp(torch.tensor(-1.0 / 20.0)))
    w_max, w_min = 1.0, 0.0

    def step():
        nonlocal w, pre_trace, post_trace
        for t in range(T):
            pre_trace = pre_trace * decay + x[t]
            post_trace = post_trace * decay
            dw = torch.einsum("bi,bj->ij", pre_trace, post_trace)
            w = (w + lr * dw).clamp_(w_min, w_max)

    return timeit(step, max(3, args.iters // 6))


def bench_surrogate(tape_hidden, args):
    """C. 代理梯度 BPTT：前向两次矩阵乘 + 反向两次矩阵乘 + 代理导数。"""
    T, B, F = tape_hidden.shape
    N = args.sg_hidden
    dev = tape_hidden.device
    w1 = (torch.randn(F, N, device=dev) * 0.05).requires_grad_(True)
    w2 = (torch.randn(N, 10, device=dev) * 0.05).requires_grad_(True)
    x = tape_hidden.float()
    target = torch.randint(0, 10, (B,), device=dev)

    def step():
        h = torch.zeros(B, N, device=dev)
        o = torch.zeros(B, 10, device=dev)
        for t in range(T):
            h = h * 0.9 + x[t] @ w1
            o = o + h @ w2 / T
        loss = torch.nn.functional.cross_entropy(o, target)
        loss.backward()
        w1.grad = None
        w2.grad = None

    return timeit(step, max(5, args.iters // 5))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="实测墙钟对比")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--t_max", type=int, default=1024)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--stdp_post", type=int, default=256)
    p.add_argument("--sg_hidden", type=int, default=256)
    p.add_argument("--stdp_poisson", action="store_true",
                   help="STDP 用 Poisson 多次发放输入（其常规输入口径）")
    p.add_argument("--stdp_rate", type=float, default=0.2, help="Poisson 每步发放概率上限")
    p.add_argument("--out", default="runs/agg_iter/bench_wallclock.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    counts, labels = next(iter(loaders["train"]))
    counts = counts.to("cuda")
    labels = labels.to("cuda")

    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    offsets, units, _ = trainer.encode(counts)
    fwd = trainer.forward(offsets, units)
    tape_hidden = fwd["tape_hidden"]

    print(f"配置：batch={args.batch}  T={args.t_max}  n_hidden={args.n_hidden}  "
          f"STDP post={args.stdp_post}  SG hidden={args.sg_hidden}", flush=True)
    print(f"设备：{torch.cuda.get_device_name(0)}\n", flush=True)

    a = bench_tccrp(trainer, counts, labels, args)
    print("A. TC-CRP（int32，无乘法）", flush=True)
    for k, v in a.items():
        print(f"     {k:<16}{v:8.3f} ms", flush=True)

    b_ms = bench_stdp(tape_hidden, counts, args)
    print(f"\nB. 浮点 STDP（整张 {args.n_hidden}x{args.stdp_post} 权重矩阵 x {args.t_max} 步）"
          f"\n     {'one_step':<16}{b_ms:8.3f} ms", flush=True)

    c_ms = bench_surrogate(tape_hidden, args)
    print(f"\nC. 代理梯度 BPTT（{args.n_hidden}->{args.sg_hidden}->10，含反向）"
          f"\n     {'one_step':<16}{c_ms:8.3f} ms", flush=True)

    print("\n=== 比值（以 A 的 full_step 为 1）===", flush=True)
    base = a["full_step"]
    print(f"  A full_step : 1.00x  ({base:.3f} ms)", flush=True)
    print(f"  B STDP      : {b_ms/base:6.2f}x  ({b_ms:.3f} ms)", flush=True)
    print(f"  C SG-BPTT   : {c_ms/base:6.2f}x  ({c_ms:.3f} ms)", flush=True)

    res = {"config": {"batch": args.batch, "t_max": args.t_max,
                      "n_hidden": args.n_hidden, "stdp_post": args.stdp_post,
                      "sg_hidden": args.sg_hidden, "iters": args.iters},
           "device": torch.cuda.get_device_name(0),
           "tccrp": a, "stdp_float": b_ms, "surrogate_bptt": c_ms,
           "ratio_stdp_over_tccrp": b_ms / base,
           "ratio_sg_over_tccrp": c_ms / base}
    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
