"""放弃守恒约束：逐突触独立的因果 Hebbian 隐藏层学习（可自由生长与消亡）。

动机有两条，都来自生物学：

1. 守恒（增强一个突触必须等量削弱另一个、行和恒定）违反突触生物学。新突触的形成不需要
   另一个突触凋亡，人脑的连接总数在发育期与成年期都在变。
2. 上一节实测的 50% 抑制预算同样是硬编码产物。

所以这个脚本把权重从「零和整数池」换成「非负、可独立增减的突触强度」：

    mu[h, j] ∈ [0, w_max]     上界由资源限制给出，下界 0 表示突触消失

学习规则只用到三个量，全部是整数时间戳：

* 前因子：输入线 j 在该样本上的首脉冲时刻 t_j；
* 后因子：隐藏神经元 h 在该样本上的首脉冲时刻 t_h（静默记作 +∞）；
* 调制因子：h 是否被选中参与这次更新（负责类别等于样本标签，并且它确实发放了）。

更新式（因果 Hebbian，逐个突触独立）：

    t_j < t_h  ->  mu[h, j] += 1     输入早于输出，是"因"，增强
    t_j > t_h  ->  mu[h, j] -= 1     输入晚于输出，是"果"，削弱
    再截断到 [0, w_max]

没有配对、没有转移、没有行和不变式，也没有任何梯度或损失函数。某条突触可以一路长到
w_max 而邻居纹丝不动，也可以在长期用不上之后掉到 0 消失。神经元负责的类别（support）
沿用原来的做法：先跑一轮统计每个神经元在各类样本上的发放次数，取最高的那一类。

输出层保持原来的守恒转移不变（`freeze_hidden=True` 让 `trainer.learn` 只动输出层），
这样比较的变量只有一个：隐藏层是冻结的随机特征，还是上面这条规则学出来的特征。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_unbounded.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_unbounded.py --epochs 0   # 对照：不学隐藏层
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def main() -> int:
    ap = argparse.ArgumentParser(description="非守恒因果 Hebbian 隐藏层学习")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--w_max", type=int, default=8, help="单突触强度上界（非负）")
    ap.add_argument("--v_th_hidden", type=int, default=0, help="0 表示自动标定")
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--no_hebb", action="store_true", help="只跑前向与输出层学习，隐藏层保持不动")
    ap.add_argument("--tag", default="probe_unbounded")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.w_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=8, tmbr_ticks=args.tmbr_ticks,
                      theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    T = cfg.t_max
    n_h = cfg.n_hidden
    n_cls = cfg.n_out
    th_h = trainer.theta_hidden_vec

    # 隐藏层改成非负：保留原零和初始化的正部，负部清零。于是每个突触从"只兴奋"开始，
    # 之后由因果 Hebbian 独立增减，不再有行和约束。
    trainer.hidden.mu.clamp_(min=0)
    trainer.hidden.invalidate()
    init_stats = {
        "nonzero_weights": int((trainer.hidden.mu > 0).sum()),
        "max_abs": int(trainer.hidden.mu.max()),
        "mean_positive": round(float(trainer.hidden.mu[trainer.hidden.mu > 0].float().mean()), 3),
    }

    def forward_hidden(offs, units):
        return trainer.ext.lif_bio_forward_csr(
            offs, units, trainer.hidden.weight_t(), th_h, cfg.v_th_hidden,
            cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)

    # ---------------- 标定隐藏层阈值：非负权重下注入远强于零和，阈值必须重设 ----------------
    if args.v_th_hidden > 0:
        cfg.v_th_hidden = args.v_th_hidden
        calib = [{"v_th_hidden": cfg.v_th_hidden, "silent_rate": None}]
    else:
        calib = []
        counts_c, _lab = next(iter(loaders["test"]))
        counts_c = counts_c.to(dev)
        offs_c, units_c, _f = trainer.encode(counts_c)
        for vth in (8, 16, 32, 64, 128, 256):
            cfg.v_th_hidden = vth
            _t, _v, first_c, _c = forward_hidden(offs_c, units_c)
            sil = float((first_c >= T).float().mean())
            calib.append({"v_th_hidden": vth, "silent_rate": round(sil, 4)})
            print(f"[标定] v_th_hidden={vth:>3d} 隐藏层静默率={sil:.4f}")
        target = min(calib, key=lambda r: abs(r["silent_rate"] - 0.35))
        cfg.v_th_hidden = int(target["v_th_hidden"])
        print(f"[标定] 选中 v_th_hidden={cfg.v_th_hidden}（静默率最接近 0.35）")

    # ---------------- 支持集：先跑一轮统计每个隐藏神经元在各类上的发放次数 ----------------
    def hebbian_update(mu, in_first, hid_first, support, labels, w_max, chunk=32):
        """逐突触独立增减：输入早于输出则 +1，晚于输出则 -1，随后截断到 [0, w_max]。"""
        B = in_first.shape[0]
        sel = (hid_first < T) & (support.view(1, n_h) == labels.view(B, 1))
        delta = torch.zeros_like(mu)
        for s in range(0, B, chunk):
            tj = in_first[s:s + chunk]                      # (b, F)
            th = hid_first[s:s + chunk]                     # (b, N)
            m = sel[s:s + chunk].to(torch.int32)            # (b, N)
            d = torch.sign(th.unsqueeze(2) - tj.unsqueeze(1)).to(torch.int32)
            delta += (d * m.unsqueeze(2)).sum(dim=0)
        mu.add_(delta)
        mu.clamp_(0, w_max)
        return delta

    support = torch.zeros(n_h, dtype=torch.long, device=dev)
    votes = torch.zeros(n_h, n_cls, device=dev)

    if args.epochs > 0 and not args.no_hebb:
        print("统计每个隐藏神经元的负责类别（support）...")
        with torch.no_grad():
            for bi, (counts, labels) in enumerate(loaders["train"]):
                if bi >= 16:
                    break
                counts = counts.to(dev)
                labels = labels.to(dev)
                offs, units, _f = trainer.encode(counts)
                _t, _v, first, _c = forward_hidden(offs, units)
                fired = first < T
                for c in range(n_cls):
                    votes[:, c] += (fired & (labels.view(-1, 1) == c)).sum(dim=0)
        support = votes.argmax(dim=1)
        print(f"  各类被负责的神经元数：{torch.bincount(support, minlength=n_cls).tolist()}")

    def evaluate():
        st = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
        return st

    baseline = evaluate()
    print(f"\n起点（非负随机权重、未学习隐藏层）：严格 TTFS = {baseline['acc']:.4f}  "
          f"静默 {baseline.get('silent_rate', float('nan')):.4f}")

    history = []
    for ep in range(1, args.epochs + 1):
        n_batch = 0
        grow = 0
        shrink = 0
        with torch.no_grad():
            for counts, labels in loaders["train"]:
                counts = counts.to(dev)
                labels = labels.to(dev)
                offs, units, in_first = trainer.encode(counts)
                fwd = trainer.forward(offs, units)          # 隐藏 + 输出（输出层由 learn 更新）
                trainer.learn(in_first, labels, fwd)        # freeze_hidden=True，只动输出层
                if not args.no_hebb:
                    delta = hebbian_update(trainer.hidden.mu, in_first, fwd["first_hidden"],
                                           support, labels, args.w_max)
                    grow += int((delta > 0).sum())
                    shrink += int((delta < 0).sum())
                    trainer.hidden.invalidate()
                    n_batch += 1
        st = evaluate()
        history.append({"epoch": ep, "acc": round(float(st["acc"]), 4),
                        "silent": round(float(st.get("silent_rate", 0.0)), 4),
                        "grow_ops": grow, "shrink_ops": shrink})
        print(f"[epoch {ep:>2}/{args.epochs}] 严格 TTFS={st['acc']:.4f} "
              f"静默={st.get('silent_rate', 0):.4f} 并列={st.get('tie_rate', 0):.4f} "
              f"增强操作={grow} 削弱操作={shrink}")

    mu = trainer.hidden.mu
    final_stats = {
        "max_abs": int(mu.max()),
        "mean_positive": round(float(mu[mu > 0].float().mean()), 3),
        "at_upper_bound": int((mu >= args.w_max).sum()),
        "at_zero": int((mu == 0).sum()),
        "total_strength": int(mu.sum()),
    }
    results = {
        "config": {"epochs": args.epochs, "w_max": args.w_max,
                   "v_th_hidden": cfg.v_th_hidden, "tau_ticks": args.tau_ticks,
                   "tmbr_ticks": args.tmbr_ticks, "no_hebb": args.no_hebb,
                   "max_train": args.max_train},
        "calibration": calib,
        "initial_weights": init_stats,
        "baseline_accuracy": round(float(baseline["acc"]), 4),
        "history": history,
        "final_weights": final_stats,
        "support_counts": torch.bincount(support, minlength=n_cls).tolist(),
    }

    print()
    print("=" * 84)
    print("非守恒因果 Hebbian（权重非负、逐突触独立增减）")
    print(f"  起点严格 TTFS = {results['baseline_accuracy']:.4f}，"
          f"训练后 = {history[-1]['acc']:.4f}" if history else "")
    print(f"  权重终态：上界 {final_stats['at_upper_bound']} 条、"
          f"归零 {final_stats['at_zero']} 条、总量 {final_stats['total_strength']}"
          f"（起点总量 {init_stats['nonzero_weights'] * init_stats['mean_positive']:.0f}）")
    print("  权重总量没有守恒约束，可以任意增长或衰减。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
