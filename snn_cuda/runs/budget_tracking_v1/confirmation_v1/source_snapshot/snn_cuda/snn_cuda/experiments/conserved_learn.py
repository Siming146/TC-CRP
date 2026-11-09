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


# T2：测试评估调用计数。正常流程下训练期间恒为 0，训练结束后恰好为 1。
TEST_EVAL_CALLS = 0


def reset_test_eval_calls() -> None:
    global TEST_EVAL_CALLS
    TEST_EVAL_CALLS = 0


def eval_test_once(W, Xte, yte) -> float:
    """训练结束后的**唯一一次**测试评估（T2）。每次调用都会计数。

    设备无关：沿用 ``Xte`` 自己的设备，因此该函数可在 CPU 上单测。
    """
    global TEST_EVAL_CALLS
    TEST_EVAL_CALLS += 1
    dev = Xte.device
    S = Xte.to(device=dev, dtype=torch.float64) @ W.t().to(device=dev, dtype=torch.float64)
    return float((S.argmax(1).cpu() == yte).float().mean())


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


def train(args, Xtr, ytr, W0=None, Xval=None, yval=None):
    """训练读出。**函数体内不存在测试集**——这是 T2 的结构性保证。

    测试集不在签名里、不在局部变量里，因此训练循环**不可能**读到它。
    训练结束后的唯一一次测试评估由 :func:`eval_test_once` 在 ``main`` 里做。
    """
    if Xval is None or yval is None:
        raise ValueError("T2 起必须提供验证集：选轮只允许依据验证指标")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)
    Xval, yval = Xval.to(dev), yval.to(dev)
    n_out, d = 10, Xtr.shape[1]
    if W0 is not None:
        W = W0.to(dev).clone()
    else:
        W = torch.zeros(n_out, d, dtype=torch.int32, device=dev)
    B = args.bound
    n = Xtr.shape[0]
    hist = []
    # T2：批次顺序由**独立的**生成器决定，只受 order_seed 影响，
    # 从而与隐藏层初始化（hidden_seed）和训练侧全局随机（train_seed）解耦。
    order_gen = torch.Generator(device=dev)
    order_gen.manual_seed(int(args.order_seed))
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
        perm = torch.randperm(n, generator=order_gen, device=dev)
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
        acc_va = accuracy(Xval, yval)
        if acc_va > best_val:
            best_val, best_ep = acc_va, ep
            best_state = W.clone()
        # T2：训练期**不**计算、不打印、不记录任何测试指标
        hist.append({"epoch": ep, "val_acc": acc_va, "applied": applied,
                     "blocked": blocked, "violations": viol,
                     "rowsum_max": int(W.sum(1).abs().max()),
                     "max_abs": int(W.abs().max()), "k_cur": k_cur,
                     "seconds": round(time.time() - t0, 1)})
        print(f"  轮 {ep:>3}: val_argmax={acc_va:.4f}  搬动={applied:<7} 越界={blocked:<7} "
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
    p.add_argument("--seed", type=int, default=None,
                   help="兼容旧命令的总种子：未显式给出下面四者时，它们都取该值（默认 2026）")
    p.add_argument("--hidden_seed", type=int, default=None, help="隐藏层初始化种子")
    p.add_argument("--order_seed", type=int, default=None, help="批次顺序种子")
    p.add_argument("--train_seed", type=int, default=None,
                   help="训练侧全局随机种子（与 order_seed 解耦）")
    p.add_argument("--split_seed", type=int, default=None, help="训练/验证划分种子")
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
    # T2：把"一个种子"拆成四个互不耦合的种子。给了 --seed 就让四者继承它（旧命令可复现），
    # 单独给某个 *seed 则只覆盖那一个。
    _base = 2026 if args.seed is None else int(args.seed)
    for _name in ("hidden_seed", "order_seed", "train_seed", "split_seed"):
        if getattr(args, _name) is None:
            setattr(args, _name, _base)
    print(f"  种子：hidden={args.hidden_seed} order={args.order_seed} "
          f"train={args.train_seed} split={args.split_seed}", flush=True)
    # build_cfg（ceiling.py）读的是 args.seed 作为**隐藏层**初始化种子；
    # 这里显式映射到 hidden_seed，使隐藏层初始化只受 hidden_seed 控制。
    args.seed = int(args.hidden_seed)
    torch.manual_seed(int(args.train_seed))
    reset_test_eval_calls()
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
        # T2：初值只是诊断，**只看训练集**（此前这里读了测试集，属于协议泄漏）
        S = Xtr.to("cuda").to(torch.float64) @ W0.t().to("cuda").to(torch.float64)
        print(f"初值（闭式解 + 精确零和量化，|W|<={args.bound}）："
              f"训练集 argmax={float((S.argmax(1).cpu()==ytr).float().mean()):.4f}", flush=True)

    Xval = yval = None
    if args.val_frac > 0:
        nv = int(Xtr.shape[0] * args.val_frac)
        g = torch.Generator().manual_seed(int(args.split_seed))
        pv = torch.randperm(Xtr.shape[0], generator=g)
        vi, ti = pv[:nv], pv[nv:]
        Xval, yval = Xtr[vi], ytr[vi]
        Xtr, ytr = Xtr[ti], ytr[ti]
        print(f"  验证集选轮：训练 {Xtr.shape[0]} / 验证 {Xval.shape[0]}", flush=True)

    if args.val_frac <= 0:
        raise ValueError("T2 起必须设置 --val_frac > 0：选轮只允许依据验证指标")
    W, hist, W_pol, W_best, best_ep, best_val = train(
        args, Xtr, ytr, W0, Xval, yval)

    # ---- 训练结束：恢复验证最佳权重，**只做这一次**测试评估（T2）----
    W_sel = W_best if W_best is not None else W
    acc_sel = eval_test_once(W_sel, Xte, yte)
    acc_pol = None
    if W_pol is not None:
        acc_pol = eval_test_once(W_pol, Xte, yte)

    print("\n" + "=" * 88)
    print(f"守恒 ±1 配对转移训练结果（|W|<={args.bound}、pairs={args.pairs}、"
          f"margin={args.margin}、init={args.init}、center_mode={args.center_mode}）")
    print(f"  验证选轮：第 {best_ep} 轮（val_argmax={best_val:.4f}）")
    print(f"  **测试 argmax（唯一一次）= {acc_sel:.4f}**")
    if acc_pol is not None:
        print(f"  Polyak 平均后测试 argmax = {acc_pol:.4f}")
    print(f"  末轮 val_argmax = {hist[-1]['val_acc']:.4f}")
    print(f"  测试评估调用次数 = {TEST_EVAL_CALLS}（训练期必须为 0，此处应为 1）")
    print(f"  行和守恒：末轮 max|行和| = {hist[-1]['rowsum_max']}（必须为 0）")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        import subprocess
        git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                    cwd=here, capture_output=True, text=True,
                                    timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        git_commit = None
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({
            # --- 协议与审计（T2 schema）---
            "schema_version": 2,
            "git_commit": git_commit,
            "args": vars(args),
            "seeds": {"hidden_seed": args.hidden_seed, "order_seed": args.order_seed,
                      "train_seed": args.train_seed, "split_seed": args.split_seed},
            "protocol": {"select_metric": "val_argmax",
                         "test_eval_calls": TEST_EVAL_CALLS,
                         "val_frac": args.val_frac,
                         "n_train": int(Xtr.shape[0]), "n_val": int(Xval.shape[0]),
                         "n_test": int(Xte.shape[0])},
            "center_mode": args.center_mode,
            "m_stats": m_stats,
            # --- 结果 ---
            "history": hist,
            "selected_epoch": best_ep,
            "selected_val_acc": best_val,
            "selected_test_acc": acc_sel,
            "polyak_test_acc": acc_pol,
        }, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
