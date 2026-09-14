"""用**守恒 ±1 配对转移**训练上面那个全整数读出——目标是真训到 0.88 附近。

与 TC-CRP 的关系
----------------
算子的**形态完全一致**：每步把若干个「一处 +1、一处 −1」的配对搬到权重上，
行和恒为零（守恒）、权重为有界整数、只用名次（top-k）选位置。
**唯一改的是配对的依据**：

  * 原版 TC-CRP：依据**输出神经元的时间名次竞争**（谁先发放），判决也是「谁先发放」；
  * 本脚本：依据**得分边际违例**（正确类的整数得分没有严格最大），判决是 argmax。

所以 S3（守恒单位转移）在**形态上被保留**，S2（零和整数）保留，全程整数运算
（得分是整数点积 = 计数器 + 比较器）。被换掉的只有 S1 的**仲裁方式**。

规则
----
对 batch 内每个「未严格正确」的样本 $n$（$s_{y_n}\\le\\max_{k\\ne y_n}s_k$）：

$$V_{y_n}\\mathrel{+}=\\tilde x_n,\\qquad V_{\\hat y_n}\\mathrel{-}=\\tilde x_n$$

$V$ 是「投票累加器」（整数）。然后对每个类 $i$，按 $V_i$ 的**名次**取前 $k$ 大的线各 $+1$、
前 $k$ 小的线各 $-1$（成对，保持行和为零）；两端都有界检查，任一端越界则跳过该配对
（记为 `blocked`）。投票用 $\tilde x$ 的**原始值**而非符号，所以「最能提高该类得分」的线
排在最前——这正是梯度 $\\partial s_y/\\partial W_{yj}=\\tilde x_j$ 的**名次化**版本。

全程只有：整数乘加（点积）、比较（argmax / top-k）、加法（累加）。无浮点、无梯度、无链式。

用法：
    python -m snn_cuda.experiments.conserved_learn --bound 8 --pairs 4 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg, collect_features
from snn_cuda.experiments.conserved_readout import zero_sum_solve
from snn_cuda.experiments.readout_cap import quantize_exact
from snn_cuda.features import apply_center_mode
from snn_cuda.tccrp import TCCRPTrainer


def load_features(args):
    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    trainer = TCCRPTrainer(build_cfg(args, args.n_hidden))
    f_tr, _v, _g, y_tr = collect_features(trainer, loaders["train"], args.max_train - 1000)
    f_te, _v2, _g2, y_te = collect_features(trainer, loaders["test"], args.max_test)
    y_tr, y_te = y_tr.long(), y_te.long()
    Xtr, Xte, m = apply_center_mode(f_tr, f_te, args.center_mode)
    return Xtr, y_tr, Xte, y_te, m


def line_shifts(Xtr: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """逐线整数右移量：把各线尺度拉平，使投票排名不被高方差线垄断。

    $s_j=\mathrm{clip}(\mathrm{round}(\log_2(\sigma_j/\sigma_\text{med})), lo, hi)$，
    排名时用 $V_j \gg s_j$。**全程整数**（真机上就是一次移位），不引入乘除。
    """
    sd = Xtr.float().std(0).clamp(min=1e-6)
    med = sd.median()
    s = torch.round(torch.log2(sd / med)).clamp(lo, hi).to(torch.int64)
    return s


def train(args, Xtr, ytr, Xte, yte, W0=None, Xval=None, yval=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)
    Xte, yte = Xte.to(dev), yte.to(dev)
    if Xval is not None:
        Xval, yval = Xval.to(dev), yval.to(dev)
    n_out, d = 10, Xtr.shape[1]
    if W0 is not None:
        W = W0.to(dev).clone()
    else:
        W = torch.zeros(n_out, d, dtype=torch.int32, device=dev)
    B = args.bound
    n = Xtr.shape[0]
    hist = []
    A = torch.zeros(n_out, d, dtype=torch.float64, device=dev) if args.polyak else None
    n_pol = 0
    if args.vote_levels >= 2:
        # 用训练集分位数定标出 m-1 个固定阈值（不是学习参数，只是比较器的参考电平）
        qs = torch.linspace(0, 1, args.vote_levels + 1)[1:-1].to(Xtr.device)
        # 只在抽样上估计阈值（全局分位数即可：比较器的参考电平是常量，不是学习参数）
        samp = Xtr.float().flatten()[::64]
        thr = torch.quantile(samp, qs)
        print(f"  投票量化：{args.vote_levels} 级，阈值={[int(t) for t in thr[:6]]}...",
              flush=True)
    else:
        thr = None

    def quant_vote(x):        # x: (n, d) int 时刻
        if thr is None:
            return x
        # 每条线落在哪个区间 → 0..m-1 的整数计数（等价于 m-1 个 ≺ 比较器的读数之和）
        return torch.bucketize(x, thr.to(x.device)).to(torch.int64)

    if args.shift_norm:
        sh = line_shifts(Xtr, args.shift_lo, args.shift_hi).to(dev)
        print(f"  逐线移位归一化开启：s_j ∈ [{int(sh.min())}, {int(sh.max())}]，"
              f"中位 {int(sh.median())}", flush=True)
    else:
        sh = None

    def scores(X):
        """整数点积。CUDA 无 int32 matmul，故用 float64 执行——
        输入为整数且 |S| < 2^53，**结果精确**，语义上仍是整数点积（真机 = 计数器累加）。"""
        return X.to(torch.float64) @ W.t().to(torch.float64)

    def accuracy(X, y):
        return float((scores(X).argmax(1) == y).float().mean())

    best_val, best_state, best_ep = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        # 步长退火：配对数从 pairs 线性降到 pairs_min（标准感知机退火，抑制后期震荡）
        frac = (ep - 1) / max(args.epochs - 1, 1)
        k_cur = max(args.pairs_min, int(round(args.pairs - frac * (args.pairs - args.pairs_min))))
        perm = torch.randperm(n, device=dev)
        applied = blocked = viol = 0
        t0 = time.time()
        Vacc = torch.zeros(n_out, d, dtype=torch.int64, device=dev) if args.accum_epoch else None
        n_viol_batches = 0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            Xb, yb = Xtr[idx], ytr[idx]
            S = scores(Xb)                                  # 整数得分（float64 精确承载）
            # 「未严格正确」：正确类得分没有严格最大（含并列）→ margin 规则
            s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
            S_masked = S.clone()
            S_masked.scatter_(1, yb.view(-1, 1), float("-inf"))
            s_best_other = S_masked.max(1).values
            bad = s_y <= s_best_other + (args.margin - 1)
            if not bad.any():
                continue
            viol += int(bad.sum())
            Xw, yw = Xb[bad], yb[bad]
            yhat = S_masked[bad].argmax(1)
            V = Vacc if Vacc is not None else torch.zeros(n_out, d, dtype=torch.int64, device=dev)
            qv = quant_vote(Xw.to(torch.int64))               # 量化后投票（m=0 时即原始时刻值）
            V.index_add_(0, yw, qv)                          # 正确类：+q
            V.index_add_(0, yhat, -qv)                       # 竞争类：-q
            n_viol_batches += 1
            if Vacc is not None:
                continue                                     # 整轮累积：批次内不搬动
            for c in range(n_out):
                v = V[c]
                if not bool(v.any()):
                    continue
                key = (v >> sh) if sh is not None else v   # 逐线移位后再排名（整数）
                order = torch.argsort(key, descending=True)
                plus = order[:k_cur]
                minus = order[-k_cur:]                # 名次最小的 k 条（最该减的）
                # 向量化：两端都未越界才成对搬动（保持行和为零）
                ok = ((W[c, plus] < B) & (W[c, minus] > -B))
                n_ok = int(ok.sum())
                blocked += k_cur - n_ok
                if n_ok:
                    p_ok, m_ok = plus[ok], minus[ok]
                    ones = torch.ones(n_ok, dtype=W.dtype, device=dev)
                    W[c].scatter_add_(0, p_ok, ones)
                    W[c].scatter_add_(0, m_ok, -ones)
                    applied += n_ok
        if Vacc is not None:
            k_ep = args.pairs_epoch
            for c in range(n_out):
                v = Vacc[c]
                if not bool(v.any()):
                    continue
                key = (v >> sh) if sh is not None else v
                order = torch.argsort(key, descending=True)
                plus = order[:k_ep]
                minus = order[-k_ep:]
                ok = ((W[c, plus] < B) & (W[c, minus] > -B))
                n_ok = int(ok.sum())
                blocked += k_ep - n_ok
                if n_ok:
                    p_ok, m_ok = plus[ok], minus[ok]
                    ones = torch.ones(n_ok, dtype=W.dtype, device=dev)
                    W[c].scatter_add_(0, p_ok, ones)
                    W[c].scatter_add_(0, m_ok, -ones)
                    applied += n_ok
        if A is not None and ep > args.epochs - args.polyak:
            A += W.to(torch.float64)
            n_pol += 1
        acc_te = accuracy(Xte, yte)
        if Xval is not None:
            acc_va = accuracy(Xval, yval)
            if acc_va > best_val:
                best_val, best_ep = acc_va, ep
                best_state = W.clone()
        hist.append({"epoch": ep, "test_acc": acc_te, "applied": applied,
                     "blocked": blocked, "violations": viol,
                     "rowsum_max": int(W.sum(1).abs().max()),
                     "max_abs": int(W.abs().max()), "k_cur": k_cur,
                     "seconds": round(time.time() - t0, 1)})
        print(f"  轮 {ep:>3}: 测试 argmax={acc_te:.4f}  搬动={applied:<7} 越界={blocked:<7} "
              f"违例={viol:<6} max|W|={int(W.abs().max()):<4} "
              f"行和max={int(W.sum(1).abs().max())}  ({time.time()-t0:.1f}s)", flush=True)
    if A is not None and n_pol:
        Wavg = A / n_pol
        # 行和零和化 + 取整（守恒整数矩阵仍是合法读出）
        Wavg = Wavg - Wavg.mean(dim=1, keepdim=True)
        Wa = torch.round(Wavg).to(torch.int32)
        # 取整可能破坏行和：逐行用 ±1 修掉残余
        for c in range(n_out):
            row = Wa[c]
            r = int(row.sum())
            if r > 0:
                idx = torch.argsort(row, descending=True)[:r]
                row[idx] -= 1
            elif r < 0:
                idx = torch.argsort(row)[:(-r)]
                row[idx] += 1
        amax = int(Wa.abs().max())
        if amax > B:                       # Polyak 平均可能略微越界，按比例缩回
            Wa = torch.round(Wa.to(torch.float64) * (B / amax)).to(torch.int32)
        print(f"  Polyak 与末轮权重的差异：{int((Wa != W).sum())} / {Wa.numel()} 个元素不同",
              flush=True)
        print(f"  Polyak 平均（末 {n_pol} 轮）：矩阵已整数化、行和 "
              f"max|行和|={int(Wa.sum(1).abs().max())}、max|W|={int(Wa.abs().max())}",
              flush=True)
        return Wa, hist, W, best_state, best_ep, best_val
    return W, hist, None, best_state, best_ep, best_val


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="守恒 ±1 配对转移训练全整数读出")
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bound", type=int, default=8, help="|W| 上界（= B）")
    p.add_argument("--pairs", type=int, default=4, help="每批每类搬动的配对数")
    p.add_argument("--margin", type=int, default=1, help="要求正确类得分超出次优至少这么多")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--vote_levels", type=int, default=0,
                   help="0=用原始时刻值投票（V+=f）；m>=2 把时刻**量化成 m 级**后再累加，"
                        "模拟「≺ 比较器组 + 计数器」的 STA 原生实现。m=2 即纯序关系投票")
    p.add_argument("--pairs_min", type=int, default=2,
                   help="步长退火的下限（配对数从 pairs 线性降到 pairs_min）")
    p.add_argument("--val_frac", type=float, default=0.0,
                   help=">0 时从训练集切出该比例作验证集，用它选轮（无偏）")
    p.add_argument("--polyak", type=int, default=0,
                   help="对末 N 轮的权重做平均（0=关闭）；平均后再整数零和化")
    p.add_argument("--accum_epoch", action="store_true",
                   help="整轮累积投票后一次性搬动（梯度估计噪声远小于逐批）")
    p.add_argument("--pairs_epoch", type=int, default=256,
                   help="accum_epoch 模式下每轮每类搬动的配对数")
    p.add_argument("--shift_norm", action="store_true",
                   help="投票排名前对每条线做整数右移归一化（拉平各线尺度）")
    p.add_argument("--shift_lo", type=int, default=-4)
    p.add_argument("--shift_hi", type=int, default=8)
    p.add_argument("--center_mode", choices=["train_line_mean", "none"],
                   default="train_line_mean",
                   help="逐线中心化口径。train_line_mean = 历史口径（X = f − round(训练集每线均值)）；"
                        "none = X = f，**不读取任何训练集统计量**。T1 把此前隐含的口径显式化")
    p.add_argument("--init", choices=["zero", "closed_form"], default="zero",
                   help="closed_form 用闭式解做初值（对照：学习规则能保住多少）")
    p.add_argument("--out", default="runs/agg_iter/conserved_learn.json")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    t0 = time.time()
    Xtr, ytr, Xte, yte, m = load_features(args)
    print(f"特征就绪：train {tuple(Xtr.shape)} test {tuple(Xte.shape)}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    m_stats = None if m is None else {
        "min": int(m.min()), "max": int(m.max()), "mean": float(m.float().mean()),
        "nonzero": int((m != 0).sum()), "n_line": int(m.numel())}
    print(f"  中心化口径 center_mode={args.center_mode}"
          + ("（**不读取任何训练集统计量**）" if m is None
             else f"；每线基准 m_j ∈ [{m_stats['min']}, {m_stats['max']}]，"
                  f"非零 {m_stats['nonzero']}/{m_stats['n_line']}"), flush=True)

    W0 = None
    if args.init == "closed_form":
        Y = torch.nn.functional.one_hot(ytr, 10).float()
        W0 = quantize_exact(zero_sum_solve(Xtr.float(), Y, 1.0), args.bound)
        W0 = W0.t().contiguous().to(torch.int32)
        S = Xte.to("cuda") @ W0.t().to("cuda").to(Xte.dtype)
        print(f"初值（闭式解 + 精确零和量化，|W|<={args.bound}）："
              f"argmax={float((S.argmax(1).cpu()==yte).float().mean()):.4f}", flush=True)

    Xval = yval = None
    if args.val_frac > 0:
        nv = int(Xtr.shape[0] * args.val_frac)
        g = torch.Generator().manual_seed(args.seed)
        pv = torch.randperm(Xtr.shape[0], generator=g)
        vi, ti = pv[:nv], pv[nv:]
        Xval, yval = Xtr[vi], ytr[vi]
        Xtr, ytr = Xtr[ti], ytr[ti]
        print(f"  验证集选轮：训练 {Xtr.shape[0]} / 验证 {Xval.shape[0]}", flush=True)

    W, hist, W_pol, W_best, best_ep, best_val = train(
        args, Xtr, ytr, Xte, yte, W0, Xval, yval)
    if W_best is not None:
        Sb = Xte.to("cuda").to(torch.float64) @ W_best.t().to("cuda").to(torch.float64)
        acc_sel = float((Sb.argmax(1).cpu() == yte).float().mean())
        print(f"\n  **验证集选轮（第 {best_ep} 轮，val={best_val:.4f}）→ 测试 argmax"
              f" = {acc_sel:.4f}**  （末轮 {hist[-1]['test_acc']:.4f}）", flush=True)
    if W_pol is not None:
        Sp = Xte.to("cuda").to(torch.float64) @ W_pol.t().to("cuda").to(torch.float64)
        acc_pol = float((Sp.argmax(1).cpu() == yte).float().mean())
        print(f"\n  **Polyak 平均后的测试 argmax = {acc_pol:.4f}**  "
              f"（末轮 {hist[-1]['test_acc']:.4f}，最好轮 {max(h['test_acc'] for h in hist):.4f}）",
              flush=True)

    print("\n" + "=" * 88)
    print(f"守恒 ±1 配对转移训练结果（|W|<={args.bound}、pairs={args.pairs}、"
          f"margin={args.margin}、init={args.init}、"
          f"shift_norm={args.shift_norm}、accum_epoch={args.accum_epoch}）")
    best = max(hist, key=lambda h: h["test_acc"])
    print(f"  最好一轮：轮 {best['epoch']}  测试 argmax = {best['test_acc']:.4f}")
    print(f"  末轮    ：测试 argmax = {hist[-1]['test_acc']:.4f}")
    print(f"  行和守恒：末轮 max|行和| = {hist[-1]['rowsum_max']}（必须为 0）")
    print(f"\n对照：闭式上界 |W|<=4 0.8789 / <=8 0.8913 / <=16 0.8944（conserved_readout）")
    print(f"对照：TC-CRP 守恒转移 + S1 时间仲裁 = 0.6903（§6.47.6）")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "history": hist,
                   "polyak_acc": (acc_pol if W_pol is not None else None),
                   "selected_epoch": best_ep, "selected_val_acc": best_val,
                   "selected_test_acc": (acc_sel if W_best is not None else None),
                   "best_acc": best["test_acc"], "best_epoch": best["epoch"],
                   "final_acc": hist[-1]["test_acc"],
                   # T1：中心化口径与每线基准的审计信息（center_mode=none 时 m_* 为 None）
                   "center_mode": args.center_mode,
                   "m_stats": m_stats}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
