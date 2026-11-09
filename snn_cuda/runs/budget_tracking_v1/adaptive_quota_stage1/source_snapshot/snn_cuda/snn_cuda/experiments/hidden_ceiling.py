"""打开隐藏层训练后，表示的上界能抬到多少？（把 §6.56 的瓶颈补上）

背景
----
§6.55/§6.56 的所有实验**都冻结了隐藏层**（`freeze_hidden=True`），
而 `TCCRPConfig.freeze_hidden` 的默认是 `False`、主线 `run_tccrp.py` 本来就训练隐藏层。
冻结随机投影在 Fashion-MNIST 上的首脉冲可解码性只有 $f$=0.7987（MNIST 0.8898），
**表示本身可能就是瓶颈**。本脚本把这条补上：

  1. 按**主线规则**训练（时间竞争立场 + `≺` 自指投票 + 守恒配对转移，两层都动）；
  2. 训练**之后**测：
     * $f$：训练后隐藏层首脉冲的线性可解码性（5 折 CV）——训练后表示的**可解码上界**；
     * 零和整数闭式上界：在训练后特征上拟一次零和最小二乘 + 精确整数化（架构上界）；
     * 严格 TTFS 精度 与 **早到 argmax** 精度（同一份权重两种判决）。
  3. 与「冻结隐藏层」的同一组数字并排。

这样就能回答：**隐藏层训练把天花板抬了多少，实测又跟上了多少。**

用法：
    python -m snn_cuda.experiments.hidden_ceiling --dataset fmnist --epochs 20
    python -m snn_cuda.experiments.hidden_ceiling --dataset fmnist --epochs 20 --freeze_hidden
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import DATASET_FLAT_SIZE, make_image_loaders
from snn_cuda.experiments.ceiling import cv_closed_form
from snn_cuda.experiments.conserved_readout import zero_sum_solve
from snn_cuda.experiments.readout_cap import quantize_exact
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def make_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=DATASET_FLAT_SIZE[args.dataset], n_hidden=args.n_hidden, n_out=10, k_per_class=1,
        t_max=args.t_max, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=args.max_pairs,
        gain_delta=args.gain_delta, gain_max=args.gain_max,
        freeze_hidden=args.freeze_hidden, neuron_model="bio",
        seed=args.seed, device="cuda")


@torch.no_grad()
def hidden_first(trainer, loader, limit):
    """只取隐藏层首脉冲时刻（比 ceiling.collect_features 轻，不算 v/g）。"""
    cfg = trainer.cfg
    fs, ys = [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device)
        off, un, _ = trainer.encode(counts)
        _t, _v, f, _n = trainer.ext.lif_bio_forward_csr(
            off, un, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
            cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        fs.append(f.to(torch.int32).cpu())
        ys.append(labels)
        seen += counts.shape[0]
        if seen >= limit:
            break
    cut = lambda x: torch.cat(x)[:limit]  # noqa: E731
    return cut(fs), cut(ys)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="打开隐藏层训练后的表示上界与实测")
    p.add_argument("--dataset", default="fmnist")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--mu_max", type=int, default=8)
    p.add_argument("--max_pairs", type=int, default=8,
                   help="内核限制：必须 <= 8（kMaxPairsPerCall）")
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--v_th", type=int, default=112)
    p.add_argument("--v_th_hidden", type=int, default=16)
    p.add_argument("--t_max", type=int, default=1024)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=0)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--freeze_hidden", action="store_true")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = make_cfg(args)
    tr = TCCRPTrainer(cfg)
    mode = "冻结" if args.freeze_hidden else "训练"
    print(f"数据集 {args.dataset}  隐藏层 1024（{mode}）  {args.epochs} 轮  "
          f"v_th={args.v_th} v_th_hidden={args.v_th_hidden}", flush=True)

    # ---- 训练前的表示（随机初始化）作为基线 ----
    t0 = time.time()
    n_feat = args.max_train - 1000          # 与训练集规模对齐，便于与其它测量同口径
    f0_tr, y0_tr = hidden_first(tr, loaders["train"], n_feat)
    f_pre = cv_closed_form(f0_tr.float(), y0_tr)
    print(f"  训练前 f（随机隐藏层，{n_feat} 样本 5 折 CV）= {f_pre:.4f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    del f0_tr

    # ---- 训练 ----
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        st = tr.train_epoch(loaders["train"])
        print(f"  轮 {ep:>3}/{args.epochs}: 搬动/批(out,hid)=("
              f"{st['applied_per_batch_out']:.1f},{st['applied_per_batch_hid']:.1f})  "
              f"隐藏spread={st['first_hidden_spread']:.0f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- 训练后的表示上界 ----
    t0 = time.time()
    f_tr, y_tr = hidden_first(tr, loaders["train"], n_feat)
    f_post = cv_closed_form(f_tr.float(), y_tr)
    print(f"\n  训练后 f（{n_feat} 样本 5 折 CV）= {f_post:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    # 架构上界：在训练后特征上拟零和整数闭式解（训练集 30000 → 测试集 10000）
    t0 = time.time()
    f_fit, y_fit = hidden_first(tr, loaders["train"], 30000)
    f_te, y_te = hidden_first(tr, loaders["test"], args.max_test)
    Y = torch.nn.functional.one_hot(y_fit, 10).float()
    ceil_rows = []
    for B in (8, 16, 32, 48):
        Wc = quantize_exact(zero_sum_solve(f_fit.float(), Y, args.lam), B)
        Wc = Wc.to(torch.int32)
        assert int(Wc.sum(0).abs().max()) == 0
        acc = float(((f_te.to(torch.int32) @ Wc).argmax(1) == y_te).float().mean())
        ceil_rows.append({"bound": B, "acc": acc})
        print(f"  架构上界 |W|<={B:<3} → argmax {acc:.4f}", flush=True)
    del f_fit, f_te

    # ---- 实测：同一份权重、两种判决 ----
    stats = tr.evaluate(loaders["test"], max_batches=args.max_test // args.batch)
    print(f"\n  实测（同一份权重）：严格 TTFS = {stats['acc']:.4f}   "
          f"**早到 argmax = {stats['acc_early_argmax']:.4f}**   "
          f"静默 {stats['silent_rate']:.3f} 并列 {stats['tie_rate']:.3f}", flush=True)
    audit = tr.audit()

    row = {"dataset": args.dataset, "freeze_hidden": args.freeze_hidden,
           "epochs": args.epochs, "f_pre": f_pre, "f_post": f_post,
           "arch_ceiling": ceil_rows, "strict_acc": stats["acc"],
           "early_argmax_acc": stats["acc_early_argmax"],
           "silent_rate": stats["silent_rate"], "tie_rate": stats["tie_rate"],
           "audit_ok": audit["ok"], "hidden_div": audit["hidden_div"],
           "seconds": round(time.time() - t0, 1)}
    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out or f"runs/agg_iter/hidden_ceiling_{args.dataset}" \
                      f"{'_freeze' if args.freeze_hidden else ''}.json"
    path = out if os.path.isabs(out) else os.path.abspath(os.path.join(here, "..", "..", out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), **row}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
