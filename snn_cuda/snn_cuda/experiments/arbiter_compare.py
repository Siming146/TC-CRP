"""S1 还是 S3？——同一个守恒 ±1 算子，只换仲裁器，看各自能到多少。

这是 §6.48.5 点名的那个实验，也是唯一能把两个嫌疑分开的测量。

设计（严格对照）
----------------
两臂**共用全部**：同一冻结隐藏层、同一份首脉冲特征 $f$、同一个守恒 ±1 配对转移算子
（行和恒为零、有界整数、按票数名次选 top-k）、同样的 $|W|\\le B$、同样的 $k$、同样的轮数、
同样的数据划分、同样的验证集选轮、同样的初值。**唯一不同的是"谁赢了"**：

| | 判决 | 违例判定 | 投票信号 |
|---|---|---|---|
| **argmax 臂** | $\\arg\\max_i\\sum_j W_{ij}f_j$ | 正确类得分**没有严格最大** | $+f$（$\\partial s_y/\\partial W_{yj}=f_j$） |
| **时间臂** | $\\arg\\min_i T_i$（输出层**最早越阈**，走真实内核） | 未发放 / 并列 / 判错 | $-f$（越早到达的线越有价值） |

投票信号取各自目标的梯度方向，这是**公平**的：让每一臂都拿到自己正确的信号，
差别只落在"赢家是谁"以及由此产生的学习目标上。

**并列判据两臂一致**：argmax 臂"两个类得分并列最高 = 错"；时间臂"两个神经元同时最早
发放 = 错"（外加"无人发放 = 错"）。这是 S1 的原语义在两套判决下的对应物。

结论怎么读
----------
  * 两臂都爬到 ~0.88 → **仲裁不是瓶颈**，S1 可以完整保住，
    §6.50 的 0.8812 只是"没把时间仲裁训好"；
  * 时间臂卡在 ~0.69 而 argmax 臂到 0.88 → **仲裁本身是瓶颈**，必须在两者间取舍。

实现
----
输出层评估走 **CSR 快路**：隐藏层脉冲是稀疏的，把 (T,B,N) 脉冲表转成 CSR 事件表后
调用真实内核 `lif_bio_forward_csr`，与原路 `lif_bio_forward_dense` **逐位等价**
（由 `csr_equiv.py` 验证），但每次评估便宜得多，使上千次搜索可行。

用法：
    python -m snn_cuda.experiments.arbiter_compare --bound 48 --pairs 128 --epochs 100
    python -m snn_cuda.experiments.arbiter_compare --init closed --epochs 100
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg
from snn_cuda.experiments.conserved_readout import zero_sum_solve
from snn_cuda.experiments.csr_equiv import tape_to_csr
from snn_cuda.experiments.readout_cap import quantize_exact
from snn_cuda.tccrp import TCCRPTrainer


# ---------------------------------------------------------------------------
# 数据准备：隐藏层脉冲表 → CSR 事件表（两臂共用）
# ---------------------------------------------------------------------------
@torch.no_grad()
def prepare(trainer, loader, limit, batch):
    cfg = trainer.cfg
    offs, units, feats, labels = [], [], [], []
    seen = 0
    for counts, y in loader:
        counts = counts.to(trainer.device)
        off_in, un_in, _ = trainer.encode(counts)
        tape, _v, first, _n = trainer.ext.lif_bio_forward_csr(
            off_in, un_in, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
            cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        o, u, _s = tape_to_csr(tape, cfg.t_max)
        offs.append(o.cpu())
        units.append(u.cpu())
        feats.append(first.to(torch.int32).cpu())
        labels.append(y)
        seen += counts.shape[0]
        del tape
        if seen >= limit:
            break
    n = min(limit, seen)
    # 各 batch 的 s_max 不同，拼接前先补零对齐到全局最大宽度（补零不影响内核：靠 offsets 定界）
    w = max(u.shape[1] for u in units)
    units = [torch.nn.functional.pad(u, (0, w - u.shape[1])) for u in units]
    return (torch.cat(offs)[:n], torch.cat(units)[:n],
            torch.cat(feats)[:n], torch.cat(labels)[:n])


@torch.no_grad()
def temporal_first(trainer, offs, units, W, batch=256):
    """给定整数权重 W (10, d)，用真实内核求输出层最早越阈时刻 (N, 10)。"""
    cfg = trainer.cfg
    wt = W.t().contiguous()                       # (d, 10)
    out = []
    for i in range(0, offs.shape[0], batch):
        _t, _v, first, _c = trainer.ext.lif_bio_forward_csr(
            offs[i:i + batch].to(trainer.device), units[i:i + batch].to(trainer.device),
            wt, trainer.theta_output_vec,
            cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        out.append(first.to(torch.int32).cpu())
    return torch.cat(out)


def temporal_acc(first, y, T):
    """严格 TTFS：唯一最早者获胜；无人发放或并列都算错。"""
    best = first.min(dim=1).values
    uniq = (first == best.unsqueeze(1)).sum(dim=1) == 1
    ok = (best < T) & uniq
    return float(((first.argmin(1) == y) & ok).float().mean())


def argmax_acc(S, y):
    """argmax 仲裁：得分唯一最高者获胜；并列最高算错（与时间臂的"并列算错"对应）。"""
    best = S.max(dim=1).values
    uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
    return float(((S.argmax(1) == y) & uniq).float().mean())


# ---------------------------------------------------------------------------
# 训练：同一个算子，两个仲裁器
# ---------------------------------------------------------------------------
def run_arm(arm, args, trainer, tr, va, te, W_init):
    tr_off, tr_un, tr_f, tr_y = tr
    W = W_init.clone()
    n_out, d = 10, tr_f.shape[1]
    B, k, T = args.bound, args.pairs, trainer.cfg.t_max
    g = 1 if arm == "argmax" else -1               # 各自目标的梯度方向
    n = tr_f.shape[0]
    hist, best = [], (-1.0, None, 0)

    def scores(f):                                  # 仅 argmax 臂用（整数点积，float64 精确承载）
        f64 = f.to(device=trainer.device, dtype=torch.float64)
        return (f64 @ W.t().to(torch.float64)).cpu()

    def judge(off, un, f, y):
        """返回 (精度, 用于投票的 winner, 违例掩码)。"""
        if arm == "argmax":
            S = scores(f)
            best_v = S.max(dim=1).values
            uniq = (S == best_v.unsqueeze(1)).sum(dim=1) == 1
            pred = S.argmax(1)
            return argmax_acc(S, y), pred, ~(uniq & (pred == y))
        first = temporal_first(trainer, off, un, W)
        best_v = first.min(dim=1).values
        uniq = (first == best_v.unsqueeze(1)).sum(dim=1) == 1
        ok = (best_v < T) & uniq
        pred = first.argmin(1)
        winner = pred.clone()
        winner[~uniq] = first[~uniq].argmin(1)      # 并列样本仍给一个竞争类
        return temporal_acc(first, y, T), winner, ~(ok & (pred == y))

    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        applied = blocked = viol = 0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            fb, yb = tr_f[idx], tr_y[idx]
            _acc, winner, bad = judge(tr_off[idx], tr_un[idx], fb, yb)
            if not bool(bad.any()):
                continue
            viol += int(bad.sum())
            xw = fb[bad].to(torch.int64) * g
            yw = yb[bad].to(torch.int64)
            ww = winner[bad].to(torch.int64)
            V = torch.zeros(n_out, d, dtype=torch.int64)
            V.index_add_(0, yw, xw)                 # 正确类：+（或 −）f
            V.index_add_(0, ww, -xw)                # 竞争类：反向
            for c in range(n_out):
                v = V[c]
                if not bool(v.any()):
                    continue
                order = torch.argsort(v, descending=True)
                plus, minus = order[:k], order[-k:]
                Wc = W[c].cpu()
                ok = (Wc[plus] < B) & (Wc[minus] > -B)
                n_ok = int(ok.sum())
                blocked += k - n_ok
                if n_ok:
                    p_ok, m_ok = plus[ok], minus[ok]
                    Wc.scatter_add_(0, p_ok, torch.ones(n_ok, dtype=torch.int32))
                    Wc.scatter_add_(0, m_ok, -torch.ones(n_ok, dtype=torch.int32))
                    W[c].copy_(Wc.to(trainer.device))
                    applied += n_ok
        va_acc = judge(va[0], va[1], va[2], va[3])[0]
        te_acc = judge(te[0], te[1], te[2], te[3])[0]
        if va_acc > best[0]:
            best = (va_acc, W.clone(), ep)
        hist.append({"epoch": ep, "val": va_acc, "test": te_acc, "applied": applied,
                     "blocked": blocked, "violations": viol,
                     "rowsum_max": int(W.sum(1).abs().max()),
                     "seconds": round(time.time() - t0, 2)})
        print(f"  [{arm:<8}] 轮 {ep:>3}: val={va_acc:.4f}  test={te_acc:.4f}  "
              f"搬动={applied:<7} 违例={viol:<6} 行和={int(W.sum(1).abs().max())}  "
              f"({time.time()-t0:.1f}s)", flush=True)
    return W, hist, best


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="守恒 ±1 算子下，argmax 仲裁 vs 时间仲裁")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bound", type=int, default=48)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max_train", type=int, default=30000)
    p.add_argument("--max_val", type=int, default=3000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--init", choices=["zero", "closed"], default="zero")
    p.add_argument("--arms", nargs="+", default=["argmax", "temporal"])
    p.add_argument("--out", default="runs/agg_iter/arbiter_compare.json")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    cfg = build_cfg(args, args.n_hidden)
    tr = TCCRPTrainer(cfg)

    t0 = time.time()
    all_tr = prepare(tr, loaders["train"], args.max_train + args.max_val, args.batch)
    tr_set = tuple(x[:args.max_train] for x in all_tr)
    va_set = tuple(x[args.max_train:args.max_train + args.max_val] for x in all_tr)
    te_set = prepare(tr, loaders["test"], args.max_test, args.batch)
    print(f"训练 {tuple(tr_set[2].shape)} | 验证 {tuple(va_set[2].shape)} | "
          f"测试 {tuple(te_set[2].shape)}   事件总数 {int(all_tr[0][:, -1].sum())}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # 初值：两臂**完全相同**（zero 或 闭式解的符号按各自仲裁器取向）
    if args.init == "zero":
        W_init = torch.zeros(10, args.n_hidden, dtype=torch.int32, device=tr.device)
        print("初值：全零（两臂相同）", flush=True)
    else:
        Y = torch.nn.functional.one_hot(tr_set[3], 10).float()
        Wc = quantize_exact(zero_sum_solve(tr_set[2].float(), Y, args.lam), args.bound)
        W_init = Wc.t().contiguous().to(torch.int32).to(tr.device)
        print(f"初值：闭式零和整数解（|W|<={args.bound}），两臂取相反符号", flush=True)

    results = {}
    for arm in args.arms:
        Wi = W_init if arm == "argmax" else -W_init
        print(f"\n{'='*80}\n仲裁器 = {arm}   初值 = {args.init}\n{'='*80}", flush=True)
        if args.init == "closed":
            if arm == "argmax":
                _f = tr_set[2].to(device=tr.device, dtype=torch.float64)
                a0 = argmax_acc((_f @ Wi.t().to(torch.float64)).cpu(), tr_set[3])
            else:
                a0 = temporal_acc(temporal_first(tr, tr_set[0], tr_set[1], Wi), tr_set[3], cfg.t_max)
            print(f"  初值精度（训练集）= {a0:.4f}", flush=True)
        W, hist, best = run_arm(arm, args, tr, tr_set, va_set, te_set, Wi)
        va_sel, W_sel, ep_sel = best
        if arm == "argmax":
            _f = te_set[2].to(device=tr.device, dtype=torch.float64)
            te_sel = argmax_acc((_f @ W_sel.t().to(torch.float64)).cpu(), te_set[3])
        else:
            te_sel = temporal_acc(temporal_first(tr, te_set[0], te_set[1], W_sel),
                                  te_set[3], cfg.t_max)
        results[arm] = {"best_epoch": ep_sel, "selected_val": va_sel,
                        "selected_test": te_sel, "final_test": hist[-1]["test"],
                        "max_test": max(h["test"] for h in hist),
                        "rowsum_max": hist[-1]["rowsum_max"], "history": hist}
        print(f"  → 选中第 {ep_sel} 轮（val={va_sel:.4f}）**测试 = {te_sel:.4f}**"
              f"  末轮 {hist[-1]['test']:.4f}", flush=True)

    print("\n" + "=" * 80)
    print(f"{'仲裁器':<12}{'选中轮':<8}{'val':<10}{'测试(无偏)':<12}{'末轮':<10}{'行和'}")
    for arm, r in results.items():
        print(f"{arm:<12}{r['best_epoch']:<8}{r['selected_val']:<10.4f}"
              f"{r['selected_test']:<12.4f}{r['final_test']:<10.4f}{r['rowsum_max']}")
    if "argmax" in results and "temporal" in results:
        d = results["argmax"]["selected_test"] - results["temporal"]["selected_test"]
        print(f"\n  argmax 仲裁 − 时间仲裁 = {d:+.4f}")
        print(f"  → {'仲裁方式就是瓶颈' if d > 0.05 else '两臂接近：仲裁不是主要瓶颈'}")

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
