"""直接搜索「最早越阈仲裁」的上界——不依赖任何投票启发式。

为什么必须做这一步
------------------
`arbiter_compare.py` 显示：同一个守恒 ±1 算子，用各自目标的梯度符号做投票，
argmax 臂到 **0.8676**，时间臂只有 **0.3615**；而且从闭式解（时间仲裁下 ≈0.65）
出发还会**退化**到 0.37。这说明那条简单投票规则对时间目标是**有害的**，
**不能**据此宣称"时间仲裁的上界是 0.36"。

要回答「0.6903 是时间仲裁的天花板，还是只是没训好」，必须用**不做梯度假设**的
直接搜索：在零和整数约束下，以**验证集上的严格 TTFP 精度**为唯一目标，
做接受/拒绝式爬山。

方法
----
  * 状态：$W$（10×1024，带符号整数、行和恒为 0、$\\lvert W\\rvert\\le B$）；
  * 提议：随机取一个类 $c$ 与随机 $k$ 条线，`+1` 到其中 $k$ 条、`-1` 到另 $k$ 条
    （**成对 ⇒ 行和仍为零**），两端都做界检查；
    另有一半提议走"投票方向"（用累加 $f$ 的名次），但**同样只在不降低验证精度时才接受**；
  * 接受：验证精度**严格提升**才接受（可加 `--tol` 允许持平接受以逃出平台）；
  * 评估走 CSR 快路（与 `lif_bio_forward_dense` 逐位等价），每次 ~10 ms 量级，
    因此几万次提议可行。

同时跑一个 **argmax 对照**：同样的爬山算法、同样的提议分布，只把目标换成
argmax 精度。若 argmax 臂能爬很高而时间臂爬不动，则"仲裁"确实是limiting factor；
若两臂都能爬高，则时间仲裁没被冤枉。

用法：
    python -m snn_cuda.experiments.temporal_hillclimb --bound 48 --iters 20000
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.experiments.arbiter_compare import (argmax_acc, prepare, temporal_acc,
                                                  temporal_first)
from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg
from snn_cuda.experiments.conserved_readout import zero_sum_solve
from snn_cuda.experiments.readout_cap import quantize_exact
from snn_cuda.tccrp import TCCRPTrainer


def make_proposal(W, k, f_ref, rng, mode):
    """返回 (class, plus_idx, minus_idx)：守恒的 ±1 配对提议。

    ``mode="rand"``：在候选线里随机取 k 条 +1、另 k 条 −1（无方向偏好）；
    ``mode="vote"``：按 ``f_ref``（每线平均首脉冲时刻）排序，**早到达的线 +1、晚到达的 −1**
    —— 这是"让该神经元更早越阈"的结构化方向，但仍**不做任何梯度假设**，
    是否采纳完全由验证精度决定。
    """
    c = int(torch.randint(0, W.shape[0], (1,), generator=rng))
    d = W.shape[1]
    cand = torch.randperm(d, generator=rng)[:max(4 * k, 256)]   # 候选子集，避免全排
    if mode == "vote" and f_ref is not None:
        order = torch.argsort(f_ref[cand])                          # 升序：最早在前
        plus, minus = cand[order[:k]], cand[order[-k:]]
    else:
        perm = torch.randperm(cand.numel(), generator=rng)
        plus, minus = cand[perm[:k]], cand[perm[k:2 * k]]
    return c, plus, minus


def apply_move(Wc, plus, minus, B):
    """在行 Wc 上成对搬动；返回实际搬动数（两端都未越界才搬）。"""
    ok = (Wc[plus] < B) & (Wc[minus] > -B)
    n_ok = int(ok.sum())
    if n_ok:
        p, m = plus[ok], minus[ok]
        Wc.scatter_add_(0, p, torch.ones(n_ok, dtype=torch.int32))
        Wc.scatter_add_(0, m, -torch.ones(n_ok, dtype=torch.int32))
    return n_ok


def evaluate(arm, trainer, off, un, f, y, W):
    if arm == "argmax":
        f64 = f.to(device=trainer.device, dtype=torch.float64)
        return argmax_acc((f64 @ W.t().to(torch.float64)).cpu(), y)
    return temporal_acc(temporal_first(trainer, off, un, W), y, trainer.cfg.t_max)


def hillclimb(arm, args, trainer, tr, va, te, W_init, f_ref, seed):
    rng = torch.Generator().manual_seed(seed)
    W = W_init.clone()
    cur = evaluate(arm, trainer, va[0], va[1], va[2], va[3], W)
    best_acc, best_W = cur, W.clone()
    accepted = tried = 0
    traj = [{"iter": 0, "val": cur}]
    t0 = time.time()
    for it in range(1, args.iters + 1):
        c, plus, minus = make_proposal(W, args.pairs, f_ref, rng,
                                       "vote" if (it % 2 == 0) else "rand")
        Wc = W[c].cpu()
        n_ok = apply_move(Wc, plus, minus, args.bound)
        if not n_ok:
            continue
        W[c].copy_(Wc.to(trainer.device))
        tried += 1
        new = evaluate(arm, trainer, va[0], va[1], va[2], va[3], W)
        if new > cur + args.tol:
            cur, accepted = new, accepted + 1
            if new > best_acc:
                best_acc, best_W = new, W.clone()
        else:
            # 回滚
            Wc = W[c].cpu()
            apply_move(Wc, minus, plus, args.bound)      # 反向搬回
            W[c].copy_(Wc.to(trainer.device))
        if it % args.log_every == 0:
            traj.append({"iter": it, "val": cur, "best": best_acc,
                         "accept_rate": accepted / max(tried, 1)})
            print(f"  [{arm}] it={it:<6} val={cur:.4f}  best={best_acc:.4f}  "
                  f"接受率={accepted/max(tried,1):.3f}  ({time.time()-t0:.0f}s)", flush=True)
    te_best = evaluate(arm, trainer, te[0], te[1], te[2], te[3], best_W)
    te_cur = evaluate(arm, trainer, te[0], te[1], te[2], te[3], W)
    return {"best_val": best_acc, "best_test": te_best, "final_val": cur,
            "final_test": te_cur, "accepted": accepted, "tried": tried,
            "rowsum_max": int(best_W.sum(1).abs().max()), "traj": traj,
            "seconds": time.time() - t0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="直接搜索最早越阈仲裁的上界")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bound", type=int, default=48)
    p.add_argument("--pairs", type=int, default=8, help="每次提议搬动的配对数")
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--tol", type=float, default=0.0, help="接受阈值（>0 允许持平接受）")
    p.add_argument("--log_every", type=int, default=2000)
    p.add_argument("--max_train", type=int, default=30000)
    p.add_argument("--max_val", type=int, default=3000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--init", choices=["closed", "zero", "centered"], default="centered",
                   help="closed=原始特征闭式解；centered=中心化特征闭式解（隐含逐类偏置，"
                        "在时间仲裁下实测最好 0.7250）")
    p.add_argument("--uniform_theta", action="store_true",
                   help="输出层用统一阈值（theta_spread=0）；实测比默认抖动更好")
    p.add_argument("--arms", nargs="+", default=["argmax", "temporal"])
    p.add_argument("--out", default="runs/agg_iter/temporal_hillclimb.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    cfg = build_cfg(args, args.n_hidden)
    tr = TCCRPTrainer(cfg)
    if args.uniform_theta:
        tr.theta_output_vec = None          # 统一阈值（内核 th=nullptr 时用 v_th）
        print("输出层阈值：统一（theta_spread=0）", flush=True)
    t0 = time.time()
    all_tr = prepare(tr, loaders["train"], args.max_train + args.max_val, args.batch)
    tr_set = tuple(x[:args.max_train] for x in all_tr)
    va_set = tuple(x[args.max_train:args.max_train + args.max_val] for x in all_tr)
    te_set = prepare(tr, loaders["test"], args.max_test, args.batch)
    print(f"训练 {tuple(tr_set[2].shape)} 验证 {tuple(va_set[2].shape)} "
          f"测试 {tuple(te_set[2].shape)}  ({time.time()-t0:.0f}s)", flush=True)

    Y = torch.nn.functional.one_hot(tr_set[3], 10).float()
    if args.init == "zero":
        W_init = torch.zeros(10, args.n_hidden, dtype=torch.int32, device=tr.device)
    elif args.init == "centered":
        from snn_cuda.experiments.readout_cap import fit_zero_sum
        Wc, _mu = fit_zero_sum(tr_set[2].float(), Y, 1e-3)
        W_init = quantize_exact(Wc, args.bound).t().contiguous().to(torch.int32).to(tr.device)
    else:
        W_init = quantize_exact(zero_sum_solve(tr_set[2].float(), Y, 1.0),
                                args.bound).t().contiguous().to(torch.int32).to(tr.device)

    # 每线平均首脉冲时刻：`vote` 模式的结构化方向（固定统计量，不是梯度）
    f_ref = tr_set[2].float().mean(0)
    results = {}
    for arm in args.arms:
        Wi = W_init if arm == "argmax" else -W_init
        a0 = evaluate(arm, tr, tr_set[0], tr_set[1], tr_set[2], tr_set[3], Wi)
        print(f"\n{'='*80}\n[{arm}] 初值 = {args.init}，训练集精度 = {a0:.4f}"
              f"（bound={args.bound}, pairs={args.pairs}, iters={args.iters}）\n{'='*80}",
              flush=True)
        results[arm] = {"init_train_acc": a0,
                        **hillclimb(arm, args, tr, tr_set, va_set, te_set,
                                    Wi, f_ref, args.seed)}
        r = results[arm]
        print(f"  → [{arm}] best_val={r['best_val']:.4f} **best_test={r['best_test']:.4f}**"
              f"  末态 test={r['final_test']:.4f}  行和={r['rowsum_max']}", flush=True)

    print("\n" + "=" * 84)
    print(f"{'仲裁器':<12}{'初值集精度':<12}{'best_val':<11}{'best_test':<12}"
          f"{'末态test':<11}{'接受率'}")
    for arm, r in results.items():
        print(f"{arm:<12}{r['init_train_acc']:<12.4f}{r['best_val']:<11.4f}"
              f"{r['best_test']:<12.4f}{r['final_test']:<11.4f}"
              f"{r['accepted']/max(r['tried'],1):.3f}")
    if len(results) == 2:
        d = results["argmax"]["best_test"] - results["temporal"]["best_test"]
        print(f"\n  argmax − temporal（best_test）= {d:+.4f}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "results": results}, fh,
                  ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
