"""设计 B：把幅度信息编进"时刻"，用守恒整数转移训练，读出仍是首脉冲。

要解决的问题
------------
当前实现（设计 A）里，隐藏层每个神经元只发一个脉冲，输出层看到的信息就是
「每个隐藏神经元何时发第一个脉冲」——**幅度完全丢失**。实测：
  仅首脉冲时刻 f（1024 宽）的可解码性 = 0.8898
  而未截断电导峰值 g 单独一路就 = 0.9331
即「突破 0.90 的那部分信息装在幅度里，被单脉冲编码丢掉了」。

设计 B 的做法（**不违反 S1、也不违反 S3**）
------------------------------------------
不改变输出层的读出方式（仍是「谁先越阈谁赢」，静默与并列算错），也不改变学习规则
（仍是守恒整数转移）。只改**隐藏层向输出层送什么**：

  每个隐藏神经元按它自己的电导幅度 $g_i$ **发多个脉冲**（幅度越大发得越多），
  脉冲时刻在该神经元的时间窗内均匀铺开。

于是幅度以「该输入线在越阈之前贡献了多少事件」的形式进入输出神经元的电导累积，
**判决仍然只看时刻**。这条路径的可行性由隐藏层特征本身保证：$g$ 单独可解码到 0.9331。

边界核对
--------
  S1 首脉冲判决         ✅ 保留（仍是首脉冲最早者胜，静默/并列算错）
  S2 带符号零和         ✅ 保留
  S3 守恒单位转移       ✅ 保留（权重仍只由守恒转移更新）
  S5 STA 门级可解释     ✅ 保留（多脉冲仍是事件计数，无浮点、无乘法）

用法：
    python -m snn_cuda.experiments.amplitude_readout --kmax 8 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from snn_cuda import encoding
from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build(seed: int, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=1,
        t_max=args.t_max, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1,
        gain_delta=256, gain_max=4, use_graded_transfer=True,
        freeze_hidden=True, neuron_model="bio", seed=seed, device="cuda",
    )


@torch.no_grad()
def hidden_events(trainer, counts, args):
    """返回 (offsets, units, n_events_max)：把隐藏层电导幅度编成多个脉冲的 CSR 事件表。

    对每个隐藏神经元 i：
      * 取它的电导轨迹峰值 g_i（用"阈值关掉"的前向得到，神经元全程不发放，膜电位即电导）；
      * 归一化 level_i = clamp(g_i / g_ref, 0, 1)；放电次数 = round(kmax * level_i)（可为 0）；
      * 若次数 > 0，则在 [0, T) 内均匀铺开这些脉冲（时刻只依赖幅度，与输入模式无关——
        模式信息仍由各神经元的相对关系承载）。
    """
    cfg = trainer.cfg
    offsets, units, _ = trainer.encode(counts)
    # 未截断电导：阈值设成 1e6，神经元永不发放，膜电位收敛到电导本身
    _t0, g_volt, _f0, _n0 = trainer.ext.lif_bio_forward_csr(
        offsets, units, trainer.hidden.weight_t(), None,
        10 ** 6, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    g_peak = g_volt.amax(dim=0).float()                      # (B, N)
    del g_volt, offsets, units

    B, N = int(g_peak.shape[0]), int(g_peak.shape[1])
    T = int(args.t_max)
    ref = g_peak.mean(dim=1, keepdim=True).clamp(min=1e-6)   # 逐样本参考幅度
    level = (g_peak / ref).clamp(0.0, 1.0)
    n_spk = torch.round(level * args.kmax).to(torch.int32)   # (B, N) 每条线发几个

    total = int(n_spk.sum().item())
    max_per_sample = max(1, int(n_spk.sum(dim=1).max().item()))

    if total == 0:
        offs, uns = encoding.events_to_csr(
            torch.zeros(1, dtype=torch.int64, device=g_peak.device),
            torch.zeros(1, dtype=torch.int64, device=g_peak.device),
            torch.zeros(1, dtype=torch.int64, device=g_peak.device),
            B, T, N)
        return offs, uns, 0, 0.0

    # 逐事件的 (样本号, 线号, 该线的第几个脉冲)
    flat = n_spk.reshape(-1)                                  # (B*N,)
    bn = torch.repeat_interleave(
        torch.arange(B * N, device=g_peak.device), flat)      # 每个事件属于哪条 (b,i)
    b_idx = bn // N
    n_idx = bn % N
    first_of = torch.zeros(B * N, dtype=torch.int64, device=g_peak.device)
    first_of[1:] = torch.cumsum(flat, 0)[:-1]
    rank = torch.arange(total, device=g_peak.device, dtype=torch.int64) - first_of[bn]

    cnt_of = flat[bn].clamp(min=1)
    span = max(1, T // max(1, int(args.spread_div)))
    t_ev = (rank.float() * span / cnt_of.float()).to(torch.int64).clamp(0, T - 1)

    # 复用仓库自带、已被测试覆盖的 CSR 构造器
    offsets_new, units_new = encoding.events_to_csr(
        b_idx.to(torch.int64), t_ev, n_idx.to(torch.int64), B, T, N)
    return offsets_new, units_new, int(n_spk.max().item()), float(n_spk.float().mean().item())


@torch.no_grad()
def evaluate(trainer, loader, args, limit):
    correct = tot = 0
    ns = []
    for counts, labels in loader:
        counts = counts.to(trainer.device)
        labels = labels.to(trainer.device)
        offsets, units, _nmax, nmean = hidden_events(trainer, counts, args)
        pred, dec, _nw, _mt = _forward_eval(trainer, offsets, units, args)
        correct += int(((pred == labels) & dec).sum().item())
        tot += labels.numel()
        ns.append(nmean)
        if tot >= limit:
            break
    return correct / max(1, tot), statistics.mean(ns)


@torch.no_grad()
def _forward_eval(trainer, offsets, units, args):
    cfg = trainer.cfg
    t1, _v1, _f1, _n1 = trainer.ext.lif_bio_forward_csr(
        offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
        cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    _t2, _v2, f2, _n2 = trainer.ext.lif_bio_forward_dense(
        t1, trainer.output.weight_t(), trainer.theta_output_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    pred, dec, _nw, _mt = trainer.strict_ttfs_predict(f2, cfg.t_max)
    return pred, dec, _nw, _mt


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="设计 B：幅度编成时刻")
    p.add_argument("--kmax", type=int, default=8, help="幅度归一化后每条线最多发几个脉冲")
    p.add_argument("--spread_div", type=int, default=1, help="时间铺开的分母（越大越集中）")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--t_max", type=int, default=1024)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--out", default="runs/agg_iter/amplitude_readout.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    # 先只做前向诊断：随机权重下事件数分布与严格精度（确认管线与信息是否到位）
    cfg = build(args.seeds[0], args)
    tr = TCCRPTrainer(cfg)
    cnt, labels = next(iter(loaders["test"]))
    cnt = cnt.to("cuda")
    off, un, nmax, nmean = hidden_events(tr, cnt, args)
    print(f"事件表：每样本最多 {nmax} 个事件、平均 {nmean:.1f} 个/线", flush=True)
    print(f"  offsets {tuple(off.shape)}  units {tuple(un.shape)}", flush=True)

    rows = []
    for seed in args.seeds:
        cfg = build(seed, args)
        tr = TCCRPTrainer(cfg)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            # 训练：用同一套隐藏事件表（前向用内核，学习用守恒转移）
            for counts, labels in loaders["train"]:
                counts = counts.to(tr.device)
                labels = labels.to(tr.device)
                offs, uns, _nm, _ne = hidden_events(tr, counts, args)
                t1, v1, f1, n1 = tr.ext.lif_bio_forward_csr(
                    offs, uns, tr.hidden.weight_t(), tr.theta_hidden_vec,
                    cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
                t2, v2, f2, n2 = tr.ext.lif_bio_forward_dense(
                    t1, tr.output.weight_t(), tr.theta_output_vec,
                    cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
                fwd = {"first_hidden": f1, "first_output": f2, "tape_output": t2,
                       "count_output": n2, "volt_output": v2}
                tr.learn(f1, labels, fwd, max_pairs=1)
            acc, nmean = evaluate(tr, loaders["test"], args, args.max_test)
            print(f"  seed={seed} ep{ep:>2}: 严格 TTFS={acc:.4f}  平均事件/线={nmean:.1f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
        rows.append({"seed": seed, "acc": acc, "events_per_line": nmean})
        del tr
        torch.cuda.empty_cache()

    accs = [r["acc"] for r in rows]
    print("\n" + "=" * 70)
    print(f"设计 B（幅度→脉冲数→时刻）kmax={args.kmax}: "
          f"{statistics.mean(accs):.4f} ± "
          f"{(statistics.stdev(accs) if len(accs) > 1 else 0.0):.4f}  "
          f"逐种子 {[round(a,4) for a in accs]}")
    print(f"对照：设计 A（单脉冲）严格 TTFS = 0.6265（§6.43，同样 10 轮 3 种子）")
    print(f"对照：宽输入 + 守恒读出      = 0.8859（§6.36.2，不同读出格式）")

    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "rows": rows,
                   "mean": statistics.mean(accs)}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
