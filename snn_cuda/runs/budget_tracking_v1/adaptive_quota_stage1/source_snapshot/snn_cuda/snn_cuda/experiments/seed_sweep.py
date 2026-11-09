"""K=2 计数聚合的多种子验证（把单次峰值 0.7327 变成可辩护成绩）。

判决语义说明（两种口径同时记录）
--------------------------------
  * ``strict_first``：严格 TTFS——先取每类最早首事件，再在 10 类之间比先后，
    静默与并列都算错。这是主线口径（S1 的直译）。
  * ``count_first``：类内发放计数优先、并列再用最早时刻打破。这是 §6.33 里得到
    0.7327 的那种判决；它把"计数"提到第一关键字，**需要单独声明其 S1 地位**。

两种口径下**权重更新规则完全相同**：守恒整数转移 + 纯名次竞争（S2+S3+S5 全部保留）。
本脚本只改判决的读法，不改学习。

用法：
    python -m snn_cuda.experiments.seed_sweep --seeds 2026 1 2 3 4 --k 2 --epochs 40
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_cfg(args, k: int, seed: int) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1, gain_delta=16, gain_max=4,
        freeze_hidden=True, neuron_model="bio", seed=seed, device="cuda",
    )


@torch.no_grad()
def collect_states(trainer: TCCRPTrainer, loader, limit: int):
    """取输出层逐神经元的 (首脉冲, 发放次数, 电位峰值) 与标签。"""
    fs, cs, vs, ys = [], [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        fs.append(fwd["first_output"].to(torch.int32).cpu())
        cs.append(fwd["count_output"].to(torch.int32).cpu())
        vs.append(fwd["volt_output"].amax(dim=0).to(torch.int32).cpu())
        ys.append(labels.cpu())
        seen += counts.shape[0]
        if seen >= limit:
            break
    cut = lambda x: torch.cat(x)[:limit]  # noqa: E731
    return cut(fs), cut(cs), cut(vs), cut(ys)


def strict_first_acc(first, y, n_class, k, n_steps):
    """严格口径：先类内取最早首事件，再比 10 个类的先后；静默/并列算错。"""
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    per_cls = fo.min(dim=2).values                       # (B, 10)
    best = per_cls.min(dim=1).values
    winners = (per_cls == best.unsqueeze(1)).sum(dim=1)
    pred = per_cls.argmin(dim=1)
    dec = (best < n_steps) & (winners == 1)
    return float(((pred == y) & dec).to(torch.float64).mean())


def count_first_acc(first, count, y, n_class, k, n_steps):
    """计数优先：类内发放计数之和当第一关键字，并列再用最早首事件。"""
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    co = count.view(b, n_class, k)
    per_cls = fo.min(dim=2).values
    sum_c = co.sum(dim=2)
    key = sum_c.to(torch.int64) * (n_steps + 1) + (n_steps - per_cls.clamp(max=n_steps))
    pred = key.argmax(dim=1)
    return float((pred == y).to(torch.float64).mean())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="K=2 计数聚合的多种子验证")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2, 3, 4])
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--data_seed", type=int, default=1701)
    p.add_argument("--out", default="runs/agg_iter/seed_sweep_k2.json")
    args = p.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    out_path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=args.data_seed)
    runs = []
    for seed in args.seeds:
        cfg = build_cfg(args, args.k, seed)
        trainer = TCCRPTrainer(cfg)
        t0 = time.time()
        traj = []
        for ep in range(1, args.epochs + 1):
            st = trainer.train_epoch(loaders["train"])
            first, count, vpeak, y = collect_states(trainer, loaders["test"], args.max_test)
            rec = {
                "epoch": ep,
                "train_acc_class": st["train_acc"],
                "applied": st["applied_per_batch_out"],
                "blocked": st["blocked_per_batch_out"],
                "hidden_silent": st["silent_hidden_rate"],
                "strict_first": strict_first_acc(first, y, cfg.n_out, args.k, cfg.t_max),
                "count_first": count_first_acc(first, count, y, cfg.n_out, args.k, cfg.t_max),
            }
            traj.append(rec)
            print(f"  seed={seed} ep{ep:>2}: strict_first={rec['strict_first']:.4f}  "
                  f"count_first={rec['count_first']:.4f}  "
                  f"train={rec['train_acc_class']:.4f}  applied={rec['applied']:.1f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        audit = trainer.audit()
        runs.append({"seed": seed, "audit_ok": audit["ok"], "trajectory": traj})
        best_cf = max(r["count_first"] for r in traj)
        best_sf = max(r["strict_first"] for r in traj)
        print(f"  seed={seed} 完成: best count_first={best_cf:.4f}  "
              f"best strict_first={best_sf:.4f}  audit_ok={audit['ok']}", flush=True)
        del trainer
        torch.cuda.empty_cache()

    cf = [max(r["count_first"] for r in run["trajectory"]) for run in runs]
    sf = [max(r["strict_first"] for r in run["trajectory"]) for run in runs]
    cf40 = [run["trajectory"][-1]["count_first"] for run in runs]
    summary = {
        "k": args.k, "epochs": args.epochs, "seeds": args.seeds,
        "count_first_best_per_seed": cf,
        "count_first_best_mean": statistics.mean(cf),
        "count_first_best_std": statistics.stdev(cf) if len(cf) > 1 else 0.0,
        "strict_first_best_per_seed": sf,
        "strict_first_best_mean": statistics.mean(sf),
        "count_first_at_epoch40": cf40,
        "count_first_at_epoch40_mean": statistics.mean(cf40),
    }
    print("\n" + "=" * 70)
    print(f"count_first 最优（每种子）: {[round(v, 4) for v in cf]}")
    print(f"  均值 ± 标准差 = {summary['count_first_best_mean']:.4f} "
          f"± {summary['count_first_best_std']:.4f}")
    print(f"strict_first 最优（每种子）: {[round(v, 4) for v in sf]}")
    print(f"  均值 = {summary['strict_first_best_mean']:.4f}")
    print(f"第 40 轮 count_first: {[round(v, 4) for v in cf40]}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "runs": runs}, fh, ensure_ascii=False, indent=2)
    print(f"写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
