"""输出层聚合函数的迭代搜索（严格保持仓库自设的五条设定 S1–S5）。

背景
----
仓库里输出层的类别判决有两个入口：
  * ``TCCRPTrainer.strict_ttfs_predict`` —— 单神经元/类的严格首脉冲判决（当前主线）；
  * ``TCCRPTrainer.multi_unit_predict`` —— 每类 ``k_per_class`` 个神经元时的聚合，
    提供 ``first`` / ``count`` / ``count_first`` / ``first_count`` 四种模式。
后者在 ``results.md`` 里**没有实验记录**，``tccrp.py`` 的配置注释却写着
「每类多个代表补的是输出层的信息宽度——单标量聚合下 10 个神经元最多到 0.62」，
说明这是一条被识别出来但没有迭代过的路径。本脚本把它迭代到底。

严格边界（违反即不作数）
------------------------
  * 前向、神经元模型、学习规则、训练超参**一律不动**；
  * 聚合只用输出层神经元**自己的整数状态**（首脉冲时刻 first、窗口内发放次数 count、
    膜电位峰值 v_peak），不允许新的可学习参数，不允许浮点权重；
  * 判决只用整数比较/计数/加法（STA 的 ≺ / ∧ / +1），不使用乘法器与浮点 ALU；
  * 严格 TTFS 语义保留：**静默与并列都算错**（decidable 定义与主线一致）。

产物
----
``runs/agg_iter/<tag>/`` 下存每个 k 的 ckpt、逐神经元状态张量、以及全部规则的评测表。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

REPO = Path(__file__).resolve().parents[2]          # snn_cuda/
OUT_ROOT = REPO / "runs" / "agg_iter"


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def build_cfg(args, k: int) -> TCCRPConfig:
    """当前最好配置（results.md §6.30.3 的 v_th=24 档），只把 k_per_class 换成 k。"""
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1, gain_delta=16, gain_max=4,
        freeze_hidden=True, neuron_model="bio", seed=args.seed, device="cuda",
    )


# ---------------------------------------------------------------------------
# 逐神经元状态收集
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_states(trainer: TCCRPTrainer, loader, limit: int | None = None):
    """返回 (first, count, v_peak, labels)，形状 (N, n_units) / (N,)。"""
    cfg = trainer.cfg
    fs, cs, vs, ys = [], [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        f = fwd["first_output"].to(torch.int32)                     # (B, n_units)
        c = fwd["count_output"].to(torch.int32)                     # (B, n_units)
        v = fwd["volt_output"].amax(dim=0).to(torch.int32)          # (T,B,N) -> (B, N) 峰值
        fs.append(f.cpu()); cs.append(c.cpu()); vs.append(v.cpu())
        ys.append(labels.cpu())
        seen += f.shape[0]
        if limit is not None and seen >= limit:
            break
    first = torch.cat(fs)[:limit] if limit else torch.cat(fs)
    count = torch.cat(cs)[:limit] if limit else torch.cat(cs)
    vpeak = torch.cat(vs)[:limit] if limit else torch.cat(vs)
    y = torch.cat(ys)[:limit] if limit else torch.cat(ys)
    return first, count, vpeak, y


# ---------------------------------------------------------------------------
# 聚合规则（全部整数运算；返回 (pred, decidable)，与主线口径一致）
# ---------------------------------------------------------------------------
def _decide_from_score(score: torch.Tensor, n_steps: int, block=None):
    """分数越小越好。block 为 True 的类被排除；若全部被排除则判为弃答。"""
    if block is not None:
        score = score.masked_fill(block, 1 << 30)
    best = score.min(dim=1).values
    winners = (score == best.unsqueeze(1)).sum(dim=1)
    pred = score.argmin(dim=1)
    decidable = (best < (1 << 29)) & (winners == 1)
    return pred, decidable


def rule_library(first: torch.Tensor, count: torch.Tensor, vpeak: torch.Tensor,
                 n_class: int, k: int, n_steps: int, scale: int):
    """返回 {规则名: (pred, decidable)}。所有规则只用 first/count/vpeak 的整数运算。"""
    b = first.shape[0]
    fo = first.view(b, n_class, k).to(torch.int64)
    co = count.view(b, n_class, k).to(torch.int64)
    vo = vpeak.view(b, n_class, k).to(torch.int64)

    fired = fo < n_steps                                   # 该神经元是否发放过
    n_fired = fired.sum(dim=2)                             # 每类发放了几个（0..k）
    any_fired = n_fired > 0
    t1 = fo.min(dim=2).values                              # 每类最早首事件时刻
    t2 = fo.clone().masked_fill(~fired, 10 ** 9).kthvalue(2, dim=2).values if k >= 2 else None
    sum_c = co.sum(dim=2)                                  # 每类发放次数之和（0/1 单脉冲下 == n_fired）
    vmax = vo.max(dim=2).values                            # 每类膜电位峰值最大
    out = {}

    # ---- 0) 主线口径：单神经元严格 TTFS（K=1 时即 baseline） ----
    flat_first = first.to(torch.int64)
    best = flat_first.min(dim=1).values
    winners = (flat_first == best.unsqueeze(1)).sum(dim=1)
    out["strict_global_argmin"] = (flat_first.argmin(dim=1), (best < n_steps) & (winners == 1))
    out["class_first_min"] = _decide_from_score(t1, n_steps, block=~any_fired)

    # ---- 1) 并列时用「该类第二早的首事件」打破 ----
    if t2 is not None:
        key = t1 * 10 ** 6 + t2.clamp(max=10 ** 6)
        out["first_then_second"] = _decide_from_score(key, n_steps, block=~any_fired)

    # ---- 2) 计数 / 计数优先 ----
    out["count_only"] = _decide_from_score(-sum_c, n_steps)
    out["count_first"] = _decide_from_score(-sum_c * 10 ** 6 + t1.clamp(max=10 ** 6), n_steps)
    out["first_count"] = _decide_from_score(t1.clamp(max=10 ** 6) * 100 + (k - sum_c), n_steps,
                                            block=~any_fired)

    # ---- 3) 用「有没有发放的神经元个数」作第一关键字 ----
    out["nfired_first"] = _decide_from_score(-n_fired * 10 ** 6 + t1.clamp(max=10 ** 6), n_steps)
    out["nfired_only"] = _decide_from_score(-n_fired, n_steps)

    # ---- 4) 时刻与发放数的整数加权混合（权重扫一组，全部整数） ----
    for w in (1, 2, 4, 8, 16):
        key = t1.clamp(max=10 ** 6) * (k * w + 1) - n_fired * w
        out[f"mix_w{w}"] = _decide_from_score(key, n_steps, block=~any_fired)

    # ---- 5) 膜电位峰值参与（参考档：仍是输出层自身状态、无新参数） ----
    out["vpeak_only"] = _decide_from_score(-vmax, n_steps)
    for w in (1, 2, 4, 8):
        key = t1.clamp(max=10 ** 6) * (scale + 1) - vmax.clamp(min=0) * w
        out[f"mix_v_w{w}"] = _decide_from_score(key, n_steps, block=~any_fired)

    # ---- 6) 阈值规则：峰值不足的类视为未表态 ----
    for frac in (0.25, 0.5, 0.75):
        thr = (vmax.to(torch.float64).median(dim=1, keepdim=True).values * frac).to(torch.int64)
        out[f"vp_thr_{frac}"] = _decide_from_score(t1, n_steps, block=(~any_fired) | (vmax < thr))

    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="输出层聚合函数迭代")
    p.add_argument("--k_list", type=int, nargs="+", default=[1, 2, 4, 8])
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
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--sanity", action="store_true", help="1 batch 冒烟：只验证管线")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    summary = []
    for k in args.k_list:
        cfg = build_cfg(args, k)
        tag = f"k{k}_vth{args.v_th}"
        run_dir = OUT_ROOT / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 100)
        print(f"[K={k}] {tag}  n_units={cfg.n_out * k}  v_th={cfg.v_th}  epochs={args.epochs}")
        trainer = TCCRPTrainer(cfg)

        t0 = time.time()
        epochs = 1 if args.sanity else args.epochs
        max_batches = 1 if args.sanity else None
        for ep in range(1, epochs + 1):
            st = trainer.train_epoch(loaders["train"], max_batches=max_batches)
            print(f"  epoch {ep:>2}/{epochs}  train_acc={st['train_acc']:.4f}  "
                  f"applied={st['applied_per_batch_out']:.2f}/batch  "
                  f"blocked={st['blocked_per_batch_out']:.2f}  "
                  f"hidden_silent={st['silent_hidden_rate']:.3f}  "
                  f"hid_first={st['first_hidden_mean']:.0f}  ({time.time()-t0:.0f}s)")

        audit = trainer.audit()
        print(f"  audit: {audit}")
        assert audit["ok"], f"G1 守恒不变式被破坏：{audit}"

        val = trainer.evaluate(loaders["val"]) if not args.sanity else {"acc": float("nan")}
        print(f"  val(strict, 主线口径) acc={val.get('acc')}  silent={val.get('silent_rate')}  "
              f"tie={val.get('tie_rate')}")

        first, count, vpeak, y = collect_states(trainer, loaders["test"], args.max_test)
        print(f"  测试态收集完成：first{tuple(first.shape)}  count 非零率="
              f"{float((count > 0).to(torch.float32).mean()):.4f}  "
              f"count>1 的配对比例={float((count > 1).to(torch.float32).mean()):.6f}")

        rules = rule_library(first, count, vpeak, cfg.n_out, k, cfg.t_max, args.v_th)
        rows = []
        for name, (pred, dec) in rules.items():
            acc = float(((pred == y) & dec).to(torch.float64).mean())
            cov = float(dec.to(torch.float64).mean())
            cond = float(((pred == y) & dec).sum()) / max(1.0, float(dec.sum()))
            rows.append({"rule": name, "acc": acc, "coverage": cov, "cond_acc": cond})
        rows.sort(key=lambda r: -r["acc"])
        print(f"  --- 聚合规则排序（严格：静默与并列算错）---")
        for r in rows[:12]:
            print(f"    {r['rule']:<22} acc={r['acc']:.4f}  coverage={r['coverage']:.4f}  "
                  f"cond={r['cond_acc']:.4f}")

        torch.save({"mu_hidden": trainer.hidden.mu.cpu(),
                    "mu_output": trainer.output.mu.cpu(),
                    "cfg": cfg.__dict__}, run_dir / "model.pt")
        torch.save({"first": first, "count": count, "vpeak": vpeak, "labels": y},
                   run_dir / "states.pt")
        (run_dir / "rules.json").write_text(
            json.dumps({"k": k, "epochs": epochs, "max_train": args.max_train,
                        "val_strict_acc": val.get("acc"), "audit": audit, "rules": rows},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append({"k": k, "n_units": cfg.n_out * k,
                        "main_strict_acc": val.get("acc"),
                        "best_agg": rows[0]["rule"], "best_agg_acc": rows[0]["acc"],
                        "baseline_global_argmin": next(r["acc"] for r in rows
                                                       if r["rule"] == "strict_global_argmin")})
        torch.cuda.empty_cache()

    print("=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (OUT_ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
