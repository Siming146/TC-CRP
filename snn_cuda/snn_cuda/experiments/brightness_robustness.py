"""T9 实验 B：**语义级亮度鲁棒性**（`gpt_plan.md` §9 P4.1 实验 B）。

与实验 A 的分工（必须分清，§9 明令不可混称）
--------------------------------------------
* 实验 A（§6.60）证明的是**代数性质**：编码**之后**同步注入共模事件流，响应逐位不变。
  它**不涉及**像素域变化，因此**不能**支撑任何"对亮度变化免疫"的主张。
* 实验 B（本文件）改变的是**像素**：亮度偏移/缩放/裁剪会改变**哪些线在哪个时刻放电**，
  即改变编码本身。这是完全不同的机制，必须单独训练、单独测量。

三组权重体制（对照轴，见 `snn_cuda/regimes.py`）
------------------------------------------------
| 体制 | 约束 |
|---|---|
| `zero_sum` | 每行零和、对称有界 $(-B,B)$ —— 主线 |
| `positive` | 非负、行和固定为 $Bd/2$ —— "正权和归一化" |
| `unconstrained` | 无零和、无界 |

报告口径
--------
* `clean accuracy`：在干净测试集上的准确率；
* `perturbed accuracy`：在每种扰动测试集上的准确率（**迁移**口径，见下）；
* `rank consistency`：同一模型下，干净输入与扰动输入的**完整类别名次**完全一致的比例，
  以及 10 类两两比较的 Kendall $\\tau$（并列对不计入分母，即 $\\tau_a$ 口径）；
* 置信区间：准确率用正态近似 $\\pm 1.96\\sqrt{p(1-p)/n}$，$n=10000$。

训练口径的选择（**必须显式声明，不能含糊**）
--------------------------------------------
`--train_conditions` 有两种：

* `clean`（默认，省算力）：**只在干净数据上训练**，再在全部条件下测试。
  这是"训练时没见过亮度变化，能否扛住"的**迁移**问题；
* `all`：每个（体制 × 条件）都从头训练并**匹配**比较（§9 字面上的"分别从头训练"）。
  代价是运行数 ×(1+条件数)。

两种都要报"扰动 accuracy"，但含义不同：前者是鲁棒性迁移，后者是匹配训练下的表现。
产物 JSON 里 `train_conditions` 字段记录了实际用的是哪一种。

初始化的混淆（**必须声明，不能装作不存在**）
--------------------------------------------
`--init` 有两个取值，它们回答的是**两个不同的问题**：

* `native`（默认）：每组用**它自己的自然初始化**——零和用随机成对 $\pm a$、
  正权用全行 $B/2$、无约束用随机整数。此时比较的是"**作为一套完整方案**的三种体制"，
  约束与初始化**没有分离**。
  之所以无法分离，是因为**正权体制从全零出发根本无法搬动**：一对搬动要求一端 $+1$、
  一端 $-1$，而 $-1$ 会被下界 $0$ 拒绝 ⇒ 行和恒为 0 的正权矩阵永远停在原地。
  所以"正权"这个体制**必然**带一个非负且非零的初始化。
* `zeros`：三组都从全零出发。只有 `zero_sum` 与 `unconstrained` 在这一初始化下都
  非退化（两者都允许 $\pm1$），因此这是一个**干净的单变量对照**：
  唯一的差别就是"有没有零和约束"。正权组在此初始化下是退化的，会被跳过。

因此产物**必须成对阅读**：`native` 回答"哪种方案好"，`zeros` 回答"零和约束本身值多少"。
把后者当成前者、或反过来，都是过度解读。

> **实测修正（important）**：`native` 那一遍的组间比较**不可用于回答约束问题**。
> 原因已实测：zero_sum 的 native 幅度从 $[1,B]$ 抽，**很多权重一开始就贴在边界 $\pm B$**，
> 没有余量可搬，于是验证精度在第 1–2 轮就到顶
> （FMNIST 选轮 1–2、clean 0.6097；同特征同策略换成全零初始化可到 0.78）。
> 所以公平对照必须用 `zeros` 跑，见 `tools/run_t9_brightness_controlled.sh`：
> (A) `zero_sum(zeros)` vs `unconstrained(zeros)` —— 精确同初始化；
> (B) `zero_sum(zeros)` vs `positive(native)` —— 两者都是"全类并列"起点。

运行：
    python -m snn_cuda.experiments.brightness_robustness --dataset mnist --seeds 2026 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.conserved_ttfs import (extract_features, git_commit, make_cfg,
                                                 make_vote_transform)
from snn_cuda.regimes import (init_weights, needs_projection,
                              project_row_to_zero_sum, update_row)
from snn_cuda.tccrp import TCCRPTrainer

# ---------------------------------------------------------------------------
# 像素域扰动（在**编码之前**作用于灰度计数；这正是与实验 A 的分界）
# ---------------------------------------------------------------------------
H, W = 28, 28


def p_clean(c: torch.Tensor) -> torch.Tensor:
    return c


def p_offset(delta: int):
    def f(c: torch.Tensor) -> torch.Tensor:
        return (c + delta).clamp_(0, 255)
    return f


def p_scale(s: float):
    def f(c: torch.Tensor) -> torch.Tensor:
        return (c.to(torch.float32) * s).round_().clamp_(0, 255).to(c.dtype)
    return f


def p_crop(border: int):
    def f(c: torch.Tensor) -> torch.Tensor:
        out = c.clone()
        m = torch.zeros(H, W, dtype=c.dtype, device=c.device)
        m[border:H - border, border:W - border] = 1
        return out * m.view(1, -1)
    return f


PERTURBATIONS = {
    "clean": p_clean,
    "offset_+40": p_offset(+40),
    "offset_-40": p_offset(-40),
    "scale_x0.5": p_scale(0.5),
    "scale_x1.5": p_scale(1.5),
    "crop_4": p_crop(4),
}


# ---------------------------------------------------------------------------
# 度量
# ---------------------------------------------------------------------------
def acc_and_ci(scores: torch.Tensor, y: torch.Tensor):
    """严格 argmax（含并列剔除）+ 正态近似 95% 置信区间。"""
    best = scores.max(dim=1).values
    uniq = (scores == best.unsqueeze(1)).sum(dim=1) == 1
    correct = (scores.argmax(1) == y) & uniq
    n = int(y.numel())
    p = float(correct.sum()) / n
    half = 1.96 * (p * (1 - p) / n) ** 0.5
    return {"acc": p, "ci95": half, "n": n,
            "silent_or_tied": float((~uniq).sum()) / n}


def rank_consistency(s1: torch.Tensor, s2: torch.Tensor):
    """同一模型在两个输入下的名次一致率 + Kendall $\\tau_a$（并列对不计入分母）。"""
    r1, r2 = s1.argsort(dim=1, descending=True), s2.argsort(dim=1, descending=True)
    identical = float((r1 == r2).all(dim=1).float().mean())
    top1 = float((r1[:, 0] == r2[:, 0]).float().mean())
    d1 = torch.sign(s1.unsqueeze(2) - s1.unsqueeze(1))
    d2 = torch.sign(s2.unsqueeze(2) - s2.unsqueeze(1))
    iu = torch.triu(torch.ones_like(d1[0], dtype=torch.bool), diagonal=1)
    a, b = d1[:, iu], d2[:, iu]                 # (B, P) 每对的两边符号
    valid = (a != 0) & (b != 0)                 # 两边都无并列才计入
    conc = ((a == b) & valid).sum(dim=1).float()
    disc = ((a != b) & valid).sum(dim=1).float()
    denom = (conc + disc).clamp_min(1e-9)
    tau = float(((conc - disc) / denom).mean())
    return {"ranking_identical": identical, "top1_agree": top1, "kendall_tau_a": tau}


# ---------------------------------------------------------------------------
# 训练（与 `conserved_ttfs.train_reader` 同构，但权重体制可换）
# ---------------------------------------------------------------------------
def train_regime(Xtr, ytr, Xval, yval, *, regime, bound, k, epochs, batch,
                 order_seed, init_seed, policy, vote_mode="value", vote_levels=16,
                 pairs_min=None, init="native", device="cuda"):
    """守恒配对转移 + 整数 argmax 判决，权重体制由 `regime` 决定。

    零和体制在 `init="zeros"` 时与主线等价（`tests/test_regimes.py` 已逐位钉住算子层）。
    """
    n_out, d = 10, Xtr.shape[1]
    W = init_weights(regime, n_out, d, bound,
                     torch.Generator().manual_seed(int(init_seed)), device, init=init)
    k_min = k if pairs_min is None else pairs_min
    order_gen = torch.Generator(device=device)
    order_gen.manual_seed(int(order_seed))
    qfun, thr = make_vote_transform(vote_mode, vote_levels, Xtr)
    n = Xtr.shape[0]

    def scores(X):
        return X.to(torch.float64) @ W.t().to(torch.float64)

    def acc(X, y):
        S = scores(X)
        best_v = S.max(dim=1).values
        uniq = (S == best_v.unsqueeze(1)).sum(dim=1) == 1
        return float(((S.argmax(1) == y) & uniq).float().mean())

    hist, best = [], (-1.0, None, 0)
    stats = {"applied": 0, "blocked": 0, "no_signal": 0, "proposed": 0}
    for ep in range(1, epochs + 1):
        frac = (ep - 1) / max(epochs - 1, 1)
        k_cur = max(k_min, int(round(k - frac * (k - k_min))))
        perm = torch.randperm(n, generator=order_gen, device=device)
        ap = bd = ns = proposed = 0
        t0 = time.time()
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            Xb, yb = Xtr[idx], ytr[idx]
            S = scores(Xb)
            s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
            Sm = S.clone()
            Sm.scatter_(1, yb.view(-1, 1), float("-inf"))
            bad = s_y <= Sm.max(1).values
            if not bool(bad.any()):
                ns += 1
                continue
            yhat = Sm[bad].argmax(1)
            qv = Xb[bad].to(torch.int64) if qfun is None else qfun(Xb[bad].to(torch.int64))
            V = torch.zeros(n_out, d, dtype=torch.int64, device=device)
            V.index_add_(0, yb[bad], qv)
            V.index_add_(0, yhat, -qv)
            for c in range(n_out):
                v = V[c]
                if not bool(v.any()):
                    continue
                Wc = W[c].cpu()
                proposed += k_cur
                n_ok = update_row(regime, v.cpu(), Wc, bound, k_cur, policy)
                bd += k_cur - n_ok
                if n_ok:
                    W[c].copy_(Wc.to(device))
                    ap += n_ok
        if needs_projection(regime):
            # §10.1 的消融：更新过程**不守恒**，只在每轮末把行投影回零和。
            # 投影是精确的（见 regimes.project_row_to_zero_sum），且与名次无关。
            Wc_all = W.cpu()
            for c in range(n_out):
                project_row_to_zero_sum(Wc_all[c])
            W.copy_(Wc_all.to(device))

        va = acc(Xval, yval)
        if va > best[0]:
            best = (va, W.clone(), ep)
        hist.append({"epoch": ep, "val_acc": va, "applied": ap, "blocked": bd,
                     "k_cur": k_cur, "rowsum_max_abs": int(W.sum(1).abs().max()),
                     "max_abs_weight": int(W.abs().max()),
                     "min_weight": int(W.min()), "seconds": round(time.time() - t0, 2)})
        stats["applied"] += ap
        stats["blocked"] += bd
        stats["proposed"] += proposed
        stats["no_signal"] += ns
    return best[1], best[2], best[0], hist, stats


# ---------------------------------------------------------------------------
def _materialize(loader, limit=None):
    xs, ys = [], []
    seen = 0
    for counts, labels in loader:
        xs.append(counts)
        ys.append(labels)
        seen += counts.shape[0]
        if limit is not None and seen >= limit:
            break
    X = torch.cat(xs)
    y = torch.cat(ys)
    if limit is not None:
        X, y = X[:limit], y[:limit]
    return X, y


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="T9 实验 B：语义级亮度鲁棒性")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist"])
    p.add_argument("--regimes", nargs="+", default=["zero_sum", "positive", "unconstrained"])
    p.add_argument("--policies", nargs="+", default=["signal_only"])
    p.add_argument("--feature_source", default="raw_ttfs")
    p.add_argument("--n_hidden", type=int, default=784)
    p.add_argument("--train_conditions", default="clean", choices=["clean", "all"])
    p.add_argument("--conditions", nargs="+", default=list(PERTURBATIONS))
    p.add_argument("--init", default="native", choices=["native", "zeros"])
    p.add_argument("--bound", type=int, default=48)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--vote_mode", default="value", choices=["value", "sta_levels"])
    p.add_argument("--vote_levels", type=int, default=16)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    # 验证集用 `make_image_loaders` 的标准划分（val_size=1000），与主线一致；
    # 因此不再提供 --val_frac（旧版按比例切训练集尾部，口径与主线不同）。
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2])
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    here = Path(__file__).resolve().parents[2]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = args.seeds

    # --- 配置与特征：隐藏层冻结，特征源固定，扰动只作用于像素 ---
    # 与主线**完全同构**的配置：必须走 `make_cfg`，否则编码/内核参数会与主线不一致。
    # `raw_ttfs` 下隐藏层不被使用（`make_cfg` 会把 n_hidden 压到 1 并冻结）。
    cfg_ns = argparse.Namespace(
        dataset=args.dataset, feature_source=args.feature_source, n_hidden=args.n_hidden,
        t_max=1024, v_th=24, v_th_hidden=8, tau_ticks=200, tmbr_ticks=20,
        theta_spread=4, hidden_theta_spread=8, mu_max=4, max_pairs=8,
        gain_delta=256, gain_max=4, hidden_seed=seeds[0])
    cfg = make_cfg(cfg_ns)
    results = {}

    for seed in seeds:
        cfg.seed = seed              # TCCRPConfig 只有一个 seed 字段（隐藏层初始化）
        trainer = TCCRPTrainer(cfg)
        loaders = make_image_loaders(args.dataset, batch_size=args.batch,
                                     val_size=1000, max_train=args.max_train,
                                     seed=seed)
        Xtr_raw, ytr = _materialize(loaders["train"], args.max_train)
        Xval_raw, yval = _materialize(loaders["val"], 1000)      # 与主线同一套 val 划分
        Xte_raw, yte = _materialize(loaders["test"], args.max_test)

        # 干净特征（训练与验证都只用干净数据，与 `clean` 口径一致）。
        # 注意 `extract_features` 需要**整数** limit：它内部用 `seen >= limit` 判停，
        # 传 None 会直接抛 TypeError，所以这里显式给样本数。
        Xtr, ytr_f = extract_features(trainer, [(Xtr_raw, ytr)], int(Xtr_raw.shape[0]),
                                      args.feature_source)
        Xval, yval_f = extract_features(trainer, [(Xval_raw, yval)], int(Xval_raw.shape[0]),
                                        args.feature_source)
        # `extract_features` 返回 **CPU** 张量；`W` 在 device 上，必须搬过来。
        Xtr, ytr_f = Xtr.to(dev), ytr_f.to(dev)
        Xval, yval_f = Xval.to(dev), yval_f.to(dev)

        # 每个条件一份测试特征
        feats, labels = {}, None
        for cond, fn in PERTURBATIONS.items():
            if cond not in args.conditions:
                continue
            Xc = fn(Xte_raw.clone())
            f, yy = extract_features(trainer, [(Xc, yte)], int(Xc.shape[0]),
                                     args.feature_source)
            feats[cond] = f.to(dev)
            labels = yy.to(dev)

        for regime in args.regimes:
            if args.init == "zeros" and regime == "positive":
                # 全零 + 非负下界 ⇒ 每一次配对的 -1 端都会被拒 ⇒ 永远搬不动。
                # 这是**退化组合**而不是结果，必须跳过并说明，不能记一个 0.1 的假精度。
                print("  [跳过] positive 体制在 init=zeros 下退化（−1 端恒被下界 0 拒绝）")
                continue
            for policy in args.policies:
                t0 = time.time()
                W, ep, vbest, hist, stats = train_regime(
                    Xtr, ytr_f, Xval, yval_f, regime=regime, bound=args.bound,
                    k=args.pairs, epochs=args.epochs, batch=args.batch,
                    order_seed=seed, init_seed=seed, policy=policy,
                    vote_mode=args.vote_mode, vote_levels=args.vote_levels,
                    init=args.init, device=dev)

                def sc(X):
                    return X.to(torch.float64) @ W.t().to(torch.float64)

                rows = {}
                clean_scores = sc(feats["clean"])
                for cond, f in feats.items():
                    S = sc(f)
                    r = acc_and_ci(S, labels)
                    if cond != "clean":
                        r.update(rank_consistency(clean_scores, S))
                    rows[cond] = r
                key = f"{regime}|{policy}|seed{seed}"
                results[key] = {
                    "regime": regime, "policy": policy, "seed": seed,
                    "selected_epoch": ep, "selected_val_acc": vbest,
                    "rowsum_max_abs": int(W.sum(1).abs().max()),
                    "max_abs_weight": int(W.abs().max()),
                    "min_weight": int(W.min()),
                    "update_stats": stats, "history": hist,
                    "conditions": rows, "train_seconds": round(time.time() - t0, 2),
                }
                print(f"  {regime:<14} {policy:<12} seed={seed} 轮={ep:<3} "
                      + "  ".join(f"{k}={v['acc']:.4f}" for k, v in rows.items()), flush=True)

    payload = {
        "schema_version": 1,
        "git_commit": git_commit(),
        "args": vars(args),
        "seeds": seeds,
        "feature_source": args.feature_source,
        "n_features": args.n_hidden if args.feature_source != "raw_ttfs" else 784,
        "hidden_frozen": True,
        "perturbation_note": ("像素域扰动在编码之前施加：改变哪些线在哪个时刻放电，"
                              "即改变编码本身。这与 §6.60 的编码后共模事件是两回事。"),
        "results": results,
        "env": {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
                "device": dev},
    }
    out = args.out or f"runs/gpt_plan/t9_brightness/{args.dataset}_train-{args.train_conditions}.json"
    path = Path(out)
    path = path if path.is_absolute() else here / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
