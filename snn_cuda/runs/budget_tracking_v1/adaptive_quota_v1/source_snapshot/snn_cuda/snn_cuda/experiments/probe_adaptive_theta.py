"""输出层自适应阈值：按每个输出神经元的获胜率调整它的阈值。

动机来自 6.28 的分解：8192x10 基线的严格精度 0.5441，静默 0.207、并列 0.216，
可判内准确率其实有 0.943。失分几乎全在「不可判」上，而静默与并列是同一枚硬币的两面：
直接降阈值会少静默但多并列，直接升阈值反之，实测两边都变差。

自适应阈值把这件事交给反馈：某个类长期垄断最早发放，就把它的阈值抬高（让它晚一点，
把机会让给别的类）；某个类几乎从不发放，就把它的阈值降下来。这是 6.22 在隐藏层用过的
同一种机制（K-WTA 那版），但它当时接在隐藏层上，这次接在输出层——也就是 6.28 列出的候选 1。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_adaptive_theta.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_adaptive_theta.py --epochs 10 --adapt_gain 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def main() -> int:
    ap = argparse.ArgumentParser(description="输出层自适应阈值")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--v_th", type=int, default=16)
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--theta_spread", type=int, default=4)
    ap.add_argument("--adapt_gain", type=int, default=1, help="每轮阈值调整的步长；0 表示关闭")
    ap.add_argument("--adapt_stat_batches", type=int, default=8, help="统计获胜率用多少个 batch")
    ap.add_argument("--adapt_hi", type=float, default=1.5, help="获胜率高于 target 的几倍就抬阈值")
    ap.add_argument("--adapt_lo", type=float, default=0.5, help="获胜率低于 target 的几倍就降阈值")
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--tag", default="adapt_theta")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=args.v_th, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=args.theta_spread,
                      freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    n_out = cfg.n_out
    T = cfg.t_max
    if trainer.theta_output_vec is None:
        trainer.theta_output_vec = torch.full((n_out,), args.v_th, dtype=torch.int32, device=dev)

    def win_rates():
        """统计每个输出神经元在多少个样本上是最早发放的那一类。"""
        win = torch.zeros(n_out, device=dev)
        total = 0
        with torch.no_grad():
            for bi, (counts, _labels) in enumerate(loaders["train"]):
                if bi >= args.adapt_stat_batches:
                    break
                counts = counts.to(dev)
                offs, units, _ = trainer.encode(counts)
                fwd = trainer.forward(offs, units)
                fo = fwd["first_output"]
                winner = fo.argmin(dim=1)
                # 全体静默（最早时刻就是 t_max）时不算任何类获胜
                valid = fo.amin(dim=1) < T
                win += torch.bincount(winner[valid], minlength=n_out).float()
                total += int(valid.sum())
        return win / max(1, total), total

    base = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
    print(f"起点：严格 TTFS = {base['acc']:.4f} 静默 {base.get('silent_rate', 0):.4f} "
          f"并列 {base.get('tie_rate', 0):.4f}")

    history = []
    for ep in range(1, args.epochs + 1):
        st = trainer.train_epoch(loaders["train"])
        rate, n_win = win_rates()
        adapt = 0
        if args.adapt_gain > 0:
            target = 1.0 / n_out
            up = (rate > target * args.adapt_hi).to(torch.int32)
            down = (rate < target * args.adapt_lo).to(torch.int32)
            trainer.theta_output_vec.add_(args.adapt_gain * (up - down))
            trainer.theta_output_vec.clamp_(min=1, max=4096)
            adapt = int(up.sum()) - int(down.sum())
        ev = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
        th = trainer.theta_output_vec.float()
        history.append({"epoch": ep, "acc": round(float(ev["acc"]), 4),
                        "silent": round(float(ev.get("silent_rate", 0.0)), 4),
                        "tie": round(float(ev.get("tie_rate", 0.0)), 4),
                        "adapt": adapt, "theta_mean": round(float(th.mean()), 2),
                        "theta_std": round(float(th.std()), 2),
                        "win_max": round(float(rate.max()), 4),
                        "win_min": round(float(rate.min()), 4)})
        print(f"[epoch {ep:>2}/{args.epochs}] 严格 TTFS={ev['acc']:.4f} "
              f"静默={ev.get('silent_rate', 0):.4f} 并列={ev.get('tie_rate', 0):.4f} "
              f"不可判={ev.get('silent_rate', 0) + ev.get('tie_rate', 0):.4f} "
              f"阈值调整={adapt:+d} 阈值={th.mean():.1f}±{th.std():.1f} "
              f"获胜率 max={rate.max():.3f}")

    best = max(history, key=lambda h: h["acc"]) if history else {"acc": 0.0}
    results = {
        "config": {"epochs": args.epochs, "v_th": args.v_th, "theta_spread": args.theta_spread,
                   "adapt_gain": args.adapt_gain, "mu_max": args.mu_max,
                   "max_train": args.max_train},
        "baseline_accuracy": round(float(base["acc"]), 4),
        "best": best,
        "history": history,
    }
    print()
    print("=" * 84)
    print("输出层自适应阈值")
    print(f"  起点 {results['baseline_accuracy']:.4f} -> 十轮内最好 {best['acc']:.4f}"
          f"（静默 {best['silent']:.4f} 并列 {best['tie']:.4f}，不可判 "
          f"{best['silent'] + best['tie']:.4f}）")
    print(f"  对照：不做自适应、同配置的基线是 0.5441（可判内 0.943）")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
