"""K=2 计数聚合的**无偏**评估：验证集选轮，测试集只报告。

为什么不能只在验证集上取"最优轮"
--------------------------------
验证集只有 1000 样本（±1.5pp 标准误），而种子间波动只有 0.7pp。在验证集上取 argmax
等于把选择偏差从测试集搬到验证集，并不比原来更干净。因此本脚本同时给三种规范协议：

  P1. **固定轮数**：在 40 轮里预先固定一个（这里给 10 与 20），不做任何选择。
      最干净、最保守，也最少信息浪费。
  P2. **早停（固定耐心）**：验证精度连续 `patience` 轮不改善就停，报告停止时的测试精度。
      这是实践中最常用的协议，选择规则预先声明、不看测试集。
  P3. **末 N 轮平均**：对最后 N 轮的测试精度取平均，消除单轮噪声，同样不做选择。

三种协议都**不使用测试集做任何决定**。同时把全部逐轮曲线存进 JSON，
便于事后用别的规则复算——而不是只能接受一个数字。

用法：
    python -m snn_cuda.experiments.seed_sweep_unbiased --seeds 2026 1 2 3 4 --k 2 --epochs 40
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
def collect_first_count(trainer: TCCRPTrainer, loader, limit: int):
    fs, cs, ys = [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        fs.append(fwd["first_output"].to(torch.int32).cpu())
        cs.append(fwd["count_output"].to(torch.int32).cpu())
        ys.append(labels.cpu())
        seen += counts.shape[0]
        if seen >= limit:
            break
    cut = lambda x: torch.cat(x)[:limit]  # noqa: E731
    return cut(fs), cut(cs), cut(ys)


def strict_first_acc(first, y, n_class, k, n_steps):
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    per_cls = fo.min(dim=2).values
    best = per_cls.min(dim=1).values
    winners = (per_cls == best.unsqueeze(1)).sum(dim=1)
    pred = per_cls.argmin(dim=1)
    dec = (best < n_steps) & (winners == 1)
    return float(((pred == y) & dec).to(torch.float64).mean())


def count_first_acc(first, count, y, n_class, k, n_steps):
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    co = count.view(b, n_class, k)
    per_cls = fo.min(dim=2).values
    sum_c = co.sum(dim=2)
    key = sum_c.to(torch.int64) * (n_steps + 1) + (n_steps - per_cls.clamp(max=n_steps))
    return float((key.argmax(dim=1) == y).to(torch.float64).mean())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="K=2 计数聚合的无偏评估")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2, 3, 4])
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--val_size", type=int, default=5000,
                   help="验证集规模（从官方训练集切分；越大选轮越稳）")
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--patience", type=int, default=5, help="P2 早停耐心")
    p.add_argument("--last_n", type=int, default=10, help="P3 末 N 轮平均")
    p.add_argument("--fixed_epochs", type=int, nargs="+", default=[10, 20])
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--out", default="runs/agg_iter/seed_sweep_unbiased.json")
    args = p.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    out_path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, val_size=args.val_size,
                                 seed=1701)
    n_val = len(loaders["val"].dataset)
    print(f"数据划分：训练 {len(loaders['train'].dataset)}  验证 {n_val}  "
          f"测试 {len(loaders['test'].dataset)}", flush=True)

    runs = []
    for seed in args.seeds:
        cfg = build_cfg(args, args.k, seed)
        trainer = TCCRPTrainer(cfg)
        t0 = time.time()
        traj = []
        for ep in range(1, args.epochs + 1):
            st = trainer.train_epoch(loaders["train"])
            fv, cv, yv = collect_first_count(trainer, loaders["val"], n_val)
            ft, ct, yt = collect_first_count(trainer, loaders["test"], args.max_test)
            rec = {
                "epoch": ep,
                "train_acc": st["train_acc"],
                "val_count_first": count_first_acc(fv, cv, yv, cfg.n_out, args.k, cfg.t_max),
                "test_count_first": count_first_acc(ft, ct, yt, cfg.n_out, args.k, cfg.t_max),
                "test_strict_first": strict_first_acc(ft, yt, cfg.n_out, args.k, cfg.t_max),
            }
            traj.append(rec)
            print(f"  seed={seed} ep{ep:>2}: val={rec['val_count_first']:.4f}  "
                  f"test={rec['test_count_first']:.4f}  "
                  f"strict={rec['test_strict_first']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        runs.append({"seed": seed, "audit_ok": trainer.audit()["ok"], "trajectory": traj})
        del trainer
        torch.cuda.empty_cache()

    # ---- 三种协议 ----
    def p1_fixed(ep):
        return [r["trajectory"][ep - 1]["test_count_first"] for r in runs]

    def p2_early_stop():
        out = []
        for r in runs:
            best, best_ep, bad = -1.0, 1, 0
            for rec in r["trajectory"]:
                if rec["val_count_first"] > best:
                    best, best_ep, bad = rec["val_count_first"], rec["epoch"], 0
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            out.append((best_ep, r["trajectory"][best_ep - 1]["test_count_first"]))
        return out

    def p3_last_n(n):
        return [statistics.mean(x["test_count_first"] for x in r["trajectory"][-n:])
                for r in runs]

    summary = {"k": args.k, "epochs": args.epochs, "seeds": args.seeds,
               "val_size": n_val, "patience": args.patience, "last_n": args.last_n}
    print("\n" + "=" * 78)
    print("三种无偏协议（测试集从不参与任何决定）")
    print("=" * 78)
    print(f"{'协议':<34}{'均值':>9}{'标准差':>10}  逐种子")
    for ep in args.fixed_epochs:
        v = p1_fixed(ep)
        summary[f"P1_fixed_epoch{ep}"] = {"mean": statistics.mean(v),
                                          "std": statistics.stdev(v), "per_seed": v}
        print(f"{'P1 固定 ' + str(ep) + ' 轮':<34}{statistics.mean(v):>9.4f}"
              f"{statistics.stdev(v):>10.4f}  {[round(x,4) for x in v]}")
    es = p2_early_stop()
    vt = [x[1] for x in es]
    summary["P2_early_stop"] = {"mean": statistics.mean(vt),
                                "std": statistics.stdev(vt),
                                "per_seed": vt,
                                "stop_epochs": [x[0] for x in es]}
    print(f"{'P2 早停(耐心 ' + str(args.patience) + ')':<34}{statistics.mean(vt):>9.4f}"
          f"{statistics.stdev(vt):>10.4f}  {[round(x,4) for x in vt]}")
    print(f"{'   停止轮数':<34}{'':>9}{'':>10}  {[x[0] for x in es]}")
    ln = p3_last_n(args.last_n)
    summary[f"P3_last{args.last_n}_mean"] = {"mean": statistics.mean(ln),
                                             "std": statistics.stdev(ln), "per_seed": ln}
    print(f"{'P3 末 ' + str(args.last_n) + ' 轮平均':<34}{statistics.mean(ln):>9.4f}"
          f"{statistics.stdev(ln):>10.4f}  {[round(x,4) for x in ln]}")
    oracle = [max(x["test_count_first"] for x in r["trajectory"]) for r in runs]
    summary["oracle_test_argmax_biased"] = {"mean": statistics.mean(oracle),
                                            "per_seed": oracle}
    print(f"{'（对照）测试集 argmax（有偏）':<34}{statistics.mean(oracle):>9.4f}"
          f"{'':>10}  {[round(x,4) for x in oracle]}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "runs": runs}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
