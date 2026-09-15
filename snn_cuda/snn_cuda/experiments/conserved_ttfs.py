"""统一实验入口：守恒整数配对转移 + 整数 argmax 读出（T3）。

为什么要有这个入口
------------------
在此之前，"同一条路线"分散在 ``conserved_learn.py``、``ceiling.py``、``hidden_ceiling.py``
里，各自的数据划分、中心化口径、种子语义和评测协议**都不一样**。
§6.56 的三条路线就因此用了略不同的划分，隐藏层结论还被内核 ``k<=8`` 混淆。
本脚本把差异全部变成**显式参数**，让"结构差异"与"脚本差异"分离。

三种特征源
----------
| ``--feature_source`` | 特征 $f$ 是什么 | 维度 | 隐藏层 |
|---|---|---|---|
| ``raw_ttfs`` | 编码器输出的**每条输入线**首脉冲时刻 | 784 | **没有隐藏层** |
| ``frozen_lif`` | 冻结随机 LIF 隐藏层的首脉冲时刻 | ``--n_hidden`` | 冻结 |
| ``trained_lif`` | 先用**现有规则**训练隐藏层，再冻结取特征 | ``--n_hidden`` | 先训练后冻结 |

``raw_ttfs`` 是此前从未测过的一臂——仓库一直没有用**同一个守恒读出学习器**
直连像素级 TTFS 特征，所以"随机隐藏层是否其实丢掉了线性可分信息"始终没有答案。

两种投票
--------
* ``value``：$V \\mathrel{+}= q(f)$，$q$ 为恒等（即用时刻的数值本身累加）。
* ``sta_levels``：$V \\mathrel{+}= \\mathrm{bucketize}(f; \\tau_1..\\tau_{m-1})$，
  等价于 $m-1$ 个固定阈值的 $\\prec$ 比较器各驱动一个计数器再相加——
  全整数、无乘法，是 STA 词汇表内可实现的版本。

协议（硬约束）
--------------
* 训练/验证划分只由 ``--split_seed`` 决定，划分索引的哈希写进 JSON；
* **训练循环看不见测试集**（结构与 T2 相同：``train`` 不接受测试张量）；
* 训练结束、恢复验证最佳权重后，**只做一次**测试评估，调用被计数；
* 每个 JSON 记录：git commit、完整参数、划分哈希、三类种子、环境、
  逐轮训练/验证指标、唯一测试指标、行和最大误差、最大绝对权重、
  成功/阻塞/无信号计数、特征源与中心化方式、权重与预测的哈希。

用法：
    python -m snn_cuda.experiments.conserved_ttfs --feature_source raw_ttfs
    python -m snn_cuda.experiments.conserved_ttfs --feature_source frozen_lif --n_hidden 1024
    python -m snn_cuda.experiments.conserved_ttfs --feature_source trained_lif --hidden_train_epochs 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import torch

from snn_cuda.data import DATASET_FLAT_SIZE, make_image_loaders
from snn_cuda.features import CENTER_MODES, apply_center_mode
from snn_cuda.pairing import PAIRING_MODES, PAIR_FNS, apply_pairs
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

FEATURE_SOURCES = ("raw_ttfs", "frozen_lif", "trained_lif")
VOTE_MODES = ("value", "sta_levels")

# ---------------------------------------------------------------------------
# 审计工具
# ---------------------------------------------------------------------------
TEST_EVAL_CALLS = 0


def reset_test_eval_calls() -> None:
    global TEST_EVAL_CALLS
    TEST_EVAL_CALLS = 0


def sha256_of_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


# 进程**启动时**捕获一次并缓存。
# 此前是"写 JSON 时"才调用 `git rev-parse`，于是**跨越一次提交的长跑**会被贴上
# **后一个** commit 的标签——T5 就发生过：MNIST `A_seed2026`/`A_seed1` 实际跑的是
# T8 之前的代码，却被标成 T8 之后。启动时缓存可以消除这类误导。
_GIT_COMMIT: str | None = None
_PROCS_START = time.time()


def git_commit() -> str | None:
    """本**进程**启动时的 HEAD（不是写文件时的 HEAD）。"""
    global _GIT_COMMIT
    if _GIT_COMMIT is None:
        try:
            _GIT_COMMIT = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=os.path.dirname(os.path.abspath(__file__)),
                capture_output=True, text=True, timeout=10).stdout.strip() or None
        except Exception:  # noqa: BLE001
            _GIT_COMMIT = None
    return _GIT_COMMIT


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def make_cfg(args, trainer_needed: bool = True) -> TCCRPConfig:
    """按特征源决定 n_in 与是否冻结隐藏层。

    ``raw_ttfs`` 下隐藏层**不会被使用**（特征直接来自编码器），但仍构造一个
    trainer 以便复用编码与前向内核；此时 ``n_hidden`` 取 1 以省内存。
    """
    n_hidden = 1 if args.feature_source == "raw_ttfs" else args.n_hidden
    return TCCRPConfig(
        n_in=DATASET_FLAT_SIZE[args.dataset], n_hidden=n_hidden, n_out=10, k_per_class=1,
        t_max=args.t_max, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=args.max_pairs,
        gain_delta=args.gain_delta, gain_max=args.gain_max,
        # 只有 trained_lif 需要真正更新隐藏层权重；其余两种冻结
        freeze_hidden=(args.feature_source != "trained_lif"),
        neuron_model="bio", seed=int(args.hidden_seed), device="cuda")


# ---------------------------------------------------------------------------
# 特征提取
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_features(trainer, loader, limit, kind):
    """返回 ``(f (N,d) int32, y (N) int64)``。

    ``raw_ttfs`` 用编码器给出的**输入线**首脉冲时刻（``encode`` 的第三个返回值），
    另外两种用隐藏层内核给出的神经元首脉冲时刻（静默记 ``t_max``）。
    """
    cfg = trainer.cfg
    fs, ys = [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device)
        off, un, in_first = trainer.encode(counts)
        if kind == "raw_ttfs":
            f = in_first
        else:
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


# ---------------------------------------------------------------------------
# 学习器（守恒 ±1 配对转移）+ 整数 argmax 判决
# ---------------------------------------------------------------------------
def make_vote_transform(mode, levels, Xtr):
    """返回把特征映射成投票量的函数。``sta_levels`` 用固定分位阈值（不是学习参数）。"""
    if mode == "value":
        return None, None
    qs = torch.linspace(0, 1, levels + 1)[1:-1].to(Xtr.device)
    thr = torch.quantile(Xtr.float().flatten()[::64], qs)

    def q(x):
        return torch.bucketize(x, thr.to(x.device)).to(torch.int64)
    return q, [float(t) for t in thr.cpu()]


def train_reader(args, Xtr, ytr, Xval, yval, W0=None):
    """训练读出。**不接受测试张量**（协议硬约束）。"""
    if Xval is None or yval is None:
        raise ValueError("必须提供验证集：选轮只允许依据验证指标")
    dev = Xtr.device
    n_out, d = 10, Xtr.shape[1]
    W = (W0.to(dev).clone() if W0 is not None
         else torch.zeros(n_out, d, dtype=torch.int32, device=dev))
    B, k, T = args.bound, args.pairs, args.t_max
    n = Xtr.shape[0]
    order_gen = torch.Generator(device=dev)
    order_gen.manual_seed(int(args.order_seed))
    qfun, thr = make_vote_transform(args.vote_mode, args.vote_levels, Xtr)
    hist, best = [], (-1.0, None, 0)
    stats = {"applied": 0, "blocked": 0, "no_signal": 0, "violations": 0,
             "proposed": 0}

    def scores(X):
        X64 = X.to(dtype=torch.float64)
        return X64 @ W.t().to(torch.float64)

    def acc(X, y):
        S = scores(X)
        best_v = S.max(dim=1).values
        uniq = (S == best_v.unsqueeze(1)).sum(dim=1) == 1
        return float(((S.argmax(1) == y) & uniq).float().mean())

    for ep in range(1, args.epochs + 1):
        frac = (ep - 1) / max(args.epochs - 1, 1)
        k_cur = max(args.pairs_min, int(round(k - frac * (k - args.pairs_min))))
        perm = torch.randperm(n, generator=order_gen, device=dev)
        ap = bd = ns = vi = 0
        proposed = 0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            Xb, yb = Xtr[idx], ytr[idx]
            S = scores(Xb)
            s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
            Sm = S.clone()
            Sm.scatter_(1, yb.view(-1, 1), float("-inf"))
            bad = s_y <= Sm.max(1).values + (args.margin - 1)
            if not bool(bad.any()):
                ns += 1
                continue
            vi += int(bad.sum())
            yhat = Sm[bad].argmax(1)
            qv = Xb[bad].to(torch.int64) if qfun is None else qfun(Xb[bad].to(torch.int64))
            V = torch.zeros(n_out, d, dtype=torch.int64, device=dev)
            V.index_add_(0, yb[bad], qv)
            V.index_add_(0, yhat, -qv)
            pair_fn = PAIR_FNS[args.pairing]
            for c in range(n_out):
                v = V[c]
                if not bool(v.any()):
                    continue
                Wc = W[c].cpu()
                plus, minus = pair_fn(v.cpu(), Wc, B, k_cur)
                proposed += k_cur
                n_ok = apply_pairs(Wc, plus, minus, B)
                bd += k_cur - n_ok
                if n_ok:
                    W[c].copy_(Wc.to(dev))
                    ap += n_ok
        va = acc(Xval, yval)
        if va > best[0]:
            best = (va, W.clone(), ep)
        hist.append({"epoch": ep, "val_acc": va, "applied": ap, "blocked": bd,
                     "proposed": proposed,
                     "no_signal_batches": ns, "violations": vi, "k_cur": k_cur,
                     "rowsum_max_abs": int(W.sum(1).abs().max()),
                     "max_abs_weight": int(W.abs().max()),
                     "seconds": round(time.time() - t0, 2)})
        stats["applied"] += ap
        stats["blocked"] += bd
        stats["proposed"] += proposed
        stats["no_signal"] += ns
        stats["violations"] += vi
        print(f"  轮 {ep:>3}: val_argmax={va:.4f}  搬动={ap:<7} 阻塞={bd:<7} "
              f"违例={vi:<6} max|W|={int(W.abs().max()):<4} "
              f"行和={int(W.sum(1).abs().max())}  ({time.time()-t0:.1f}s)", flush=True)
    best_val, W_best, best_ep = best
    return W_best, hist, {"best_epoch": best_ep, "best_val": best_val, "thr": thr, **stats}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="统一入口：守恒整数配对转移 + 整数 argmax")
    # 特征源
    # 主线默认（T6 决策，§6.61）：无隐藏层。冻结/训练隐藏层保留为消融。
    p.add_argument("--feature_source", choices=FEATURE_SOURCES, default="raw_ttfs")
    p.add_argument("--dataset", default="mnist", choices=sorted(DATASET_FLAT_SIZE))
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--hidden_train_epochs", type=int, default=0,
                   help="feature_source=trained_lif 时先训练隐藏层的轮数")
    # 中心化与投票
    p.add_argument("--center_mode", choices=CENTER_MODES, default="train_line_mean")
    p.add_argument("--vote_mode", choices=VOTE_MODES, default="value")
    p.add_argument("--vote_levels", type=int, default=16,
                   help="sta_levels 的比较器级数（m 级 = m−1 个固定阈值比较器）")
    # 读出超参
    # 默认**无上界**（§6.64：`raw_ttfs` 下去上界在各数据集上 5/5 有益）。
    # 注意这不是新代码路径——上界比较器仍在，只是取极大值后永不触发。
    # 要复现 §6.61/§6.63 的有界对照，显式传 `--bound 48`。
    p.add_argument("--bound", type=int, default=1000000000)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--pairs_min", type=int, default=128)
    p.add_argument("--margin", type=int, default=1)
    # 主线默认（§6.64）：`topk` 的**显式 stable 并列裁决**版本。
    # 注意与造成 0.8819 的旧隐式 CUDA 裁决同名但**不是同一个东西**（§6.59）。
    # `signal_only` 保留为对照：它在 MNIST 上略优、在 FMNIST 上显著更差。
    p.add_argument("--pairing", choices=PAIRING_MODES, default="topk",
                   help="配对选择策略（T8/P2.3）：topk=现有行为（越界即丢该对）；"
                        "capacity_aware=跳过饱和线向后补齐候选")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    # 数据
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--val_frac", type=float, default=0.1)
    # 种子（T2 的四类）
    p.add_argument("--seed", type=int, default=None,
                   help="兼容总种子：未显式给出的下面四者都取该值（默认 2026）")
    p.add_argument("--hidden_seed", type=int, default=None)
    p.add_argument("--order_seed", type=int, default=None)
    p.add_argument("--train_seed", type=int, default=None)
    p.add_argument("--split_seed", type=int, default=None)
    # 神经元超参（须与既有配置一致才能比较）
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--t_max", type=int, default=1024)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--max_pairs", type=int, default=8)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    # 协议
    p.add_argument("--select_metric", choices=["val_acc"], default="val_acc")
    p.add_argument("--eval_test_once", action="store_true", default=True,
                   help="训练结束后只评估一次测试集（默认开启，不可关闭）")
    p.add_argument("--out", default="runs/gpt_plan/conserved_ttfs.json")
    args = p.parse_args(argv)

    base = 2026 if args.seed is None else int(args.seed)
    for name in ("hidden_seed", "order_seed", "train_seed", "split_seed"):
        if getattr(args, name) is None:
            setattr(args, name, base)
    torch.manual_seed(int(args.train_seed))
    reset_test_eval_calls()

    print(f"feature_source={args.feature_source}  dataset={args.dataset}  "
          f"vote={args.vote_mode}(levels={args.vote_levels})  center={args.center_mode}")
    print(f"种子：hidden={args.hidden_seed} order={args.order_seed} "
          f"train={args.train_seed} split={args.split_seed}", flush=True)

    t_start = time.time()
    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = make_cfg(args)
    tr = TCCRPTrainer(cfg)

    # ---- trained_lif：先用现有规则训练隐藏层（输出层一并训练，随后只取特征） ----
    hidden_train_info = None
    if args.feature_source == "trained_lif":
        if args.hidden_train_epochs <= 0:
            raise ValueError("feature_source=trained_lif 需要 --hidden_train_epochs > 0")
        t0 = time.time()
        for ep in range(1, args.hidden_train_epochs + 1):
            st = tr.train_epoch(loaders["train"])
            print(f"  [训练隐藏层] 轮 {ep:>3}: 搬动/批(out,hid)="
                  f"({st['applied_per_batch_out']:.1f},{st['applied_per_batch_hid']:.1f})  "
                  f"隐藏spread={st['first_hidden_spread']:.0f}  ({time.time()-t0:.0f}s)",
                  flush=True)
        hidden_train_info = {"epochs": args.hidden_train_epochs, "seconds": time.time() - t0}

    # ---- 提取特征（训练 + 测试各截一次；测试特征仅在最后评估时使用） ----
    t0 = time.time()
    n_all = args.max_train
    f_all, y_all = extract_features(tr, loaders["train"], n_all, args.feature_source)
    print(f"  训练特征 {tuple(f_all.shape)}（{time.time()-t0:.0f}s）", flush=True)

    # ---- 划分（只由 split_seed 决定） ----
    nv = int(f_all.shape[0] * args.val_frac)
    if nv <= 0:
        raise ValueError("--val_frac 必须 > 0")
    g = torch.Generator().manual_seed(int(args.split_seed))
    pv = torch.randperm(f_all.shape[0], generator=g)
    vi_idx, ti_idx = pv[:nv], pv[nv:]
    split_hash = sha256_of_tensor(pv.to(torch.int64))
    Xtr_r, ytr_r = f_all[ti_idx], y_all[ti_idx]
    Xva, yva = f_all[vi_idx], y_all[vi_idx]
    Xtr_c, Xva_c, m = apply_center_mode(Xtr_r, Xva, args.center_mode)
    m_stats = None if m is None else {"min": int(m.min()), "max": int(m.max()),
                                      "nonzero": int((m != 0).sum()), "n_line": int(m.numel())}
    print(f"  划分：train {Xtr_c.shape[0]} / val {Xva_c.shape[0]}  "
          f"split_hash={split_hash[:16]}…  center={args.center_mode}", flush=True)

    info = {"args": {k: v for k, v in vars(args).items()},
            "feature_source": args.feature_source,
            "n_features": int(Xtr_c.shape[1]),
            "center_mode": args.center_mode, "m_stats": m_stats,
            "hidden_train": hidden_train_info,
            "split_hash": split_hash,
            "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "platform": platform.platform(),
                    "cuda_available": bool(torch.cuda.is_available()),
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}

    # ---- 训练（看不见测试集） ----
    t0 = time.time()
    # 标签不参与中心化：训练标签用划分后的 ytr_r，验证标签用 yva
    W_best, hist, stats = train_reader(args, Xtr_c, ytr_r, Xva_c, yva)
    info["train_seconds"] = round(time.time() - t0, 1)

    # ---- 唯一一次测试评估 ----
    f_te, y_te = extract_features(tr, loaders["test"], args.max_test, args.feature_source)
    # 注意返回顺序是 (Xtr, Xte, m)：m 由第一个参数（训练特征）定标，
    # 测试特征用同一 m 平移，因此这里取**第二个**返回值。
    _, Xte_c, _ = apply_center_mode(Xtr_r, f_te, args.center_mode)
    global TEST_EVAL_CALLS
    TEST_EVAL_CALLS += 1
    S = Xte_c.to(dtype=torch.float64) @ W_best.t().to(dtype=torch.float64)
    best_v = S.max(dim=1).values
    uniq = (S == best_v.unsqueeze(1)).sum(dim=1) == 1
    pred = S.argmax(1)
    test_acc = float(((pred == y_te) & uniq).float().mean())

    print("\n" + "=" * 84)
    print(f"  验证选轮：第 {stats['best_epoch']} 轮（val_argmax={stats['best_val']:.4f}）")
    print(f"  **测试 argmax（唯一一次）= {test_acc:.4f}**")
    print(f"  测试评估调用次数 = {TEST_EVAL_CALLS}")
    print(f"  权重：行和 max|·|={int(W_best.sum(1).abs().max())}  "
          f"max|W|={int(W_best.abs().max())}")
    print(f"  更新统计：成功 {stats['applied']} 阻塞 {stats['blocked']} "
          f"无信号批 {stats['no_signal']} 违例 {stats['violations']}")

    info.update({
        "schema_version": 3, "git_commit": git_commit(),
        "process_started_at": _PROCS_START,
        "seeds": {"hidden_seed": args.hidden_seed, "order_seed": args.order_seed,
                  "train_seed": args.train_seed, "split_seed": args.split_seed},
        "protocol": {"select_metric": args.select_metric,
                     "test_eval_calls": TEST_EVAL_CALLS,
                     "val_frac": args.val_frac, "n_train": int(Xtr_c.shape[0]),
                     "n_val": int(Xva_c.shape[0]), "n_test": int(Xte_c.shape[0])},
        "history": hist,
        "selected_epoch": stats["best_epoch"], "selected_val_acc": stats["best_val"],
        "selected_test_acc": test_acc,
        "rowsum_max_abs": int(W_best.sum(1).abs().max()),
        "max_abs_weight": int(W_best.abs().max()),
        "update_stats": {k: stats[k] for k in ("applied", "blocked", "no_signal",
                                                "violations", "proposed")},
        "blocking_rate": (stats["blocked"] / stats["proposed"]) if stats["proposed"] else None,
        "pairing": args.pairing,
        "vote_thresholds": stats["thr"],
        "best_weight_sha256": sha256_of_tensor(W_best),
        "test_pred_sha256": sha256_of_tensor(pred.to(torch.int64)),
        "total_seconds": round(time.time() - t_start, 1),
    })

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
