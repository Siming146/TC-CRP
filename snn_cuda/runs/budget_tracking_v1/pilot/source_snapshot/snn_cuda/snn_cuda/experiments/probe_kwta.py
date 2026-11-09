"""非守恒版本的第二次尝试：稀疏初始 + K-WTA 竞争 + 只增强 + 自适应阈值。

第一次尝试（`probe_unbounded.py`）坍缩了，两个已实测的病因是：
1. 非负随机权重没有选择性 —— 按发放频次统计的负责类别把 256 个神经元全分给了同一个类；
2. 逐突触对称削弱在「神经元早发」时把绝大多数输入判成「果」而一并削掉，权重掉到 0 后死锁。

这一版针对性地换掉四位：

* **稀疏初始**（`--sparse`，默认 64）：每个神经元只随机连上一小部分输入线。不同神经元看到
  不同的输入子集，这是选择性的来源。非零权重允许在训练中从 0 长出来，也允许掉回 0 消失，
  突触总数不受约束。
* **K-WTA 竞争**（`--k_win`，默认 16）：每个样本只有首发放最早的 k 个神经元参与更新，
  用竞争提供选择性，替代原来「行内配对」那种硬性分工。
* **只增强**（长时程增强单独成立）：$t_j < t_h$ 时 $\\mu_{hj} \\mathrel{+}= 1$，不再做对称削弱，
  增长由 $w_{\\max}$ 与自适应阈值共同限制。
* **自适应阈值**：每轮统计每个神经元的获胜率，高于目标就把它的阈值抬一格、低于目标就降一格。
  少数神经元想垄断全部样本时阈值会持续上调，把它推回去。这是替代削弱的核心机制。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_kwta.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_kwta.py --epochs 10 --no_hebb   # 对照
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def main() -> int:
    ap = argparse.ArgumentParser(description="稀疏非负 + K-WTA + 只增强 + 自适应阈值")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--sparse", type=int, default=64, help="每个神经元初始连接条数")
    ap.add_argument("--k_win", type=int, default=16, help="每个样本参与更新的神经元个数")
    ap.add_argument("--w_max", type=int, default=8)
    ap.add_argument("--v_th_hidden", type=int, default=0, help="0 表示自动标定")
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--no_hebb", action="store_true", help="只跑输出层学习，隐藏层保持不动")
    ap.add_argument("--no_adapt", action="store_true", help="关闭自适应阈值")
    ap.add_argument("--no_three_factor", action="store_true",
                    help="关闭第三因子：所有赢家都只增强，不看负责类别是否匹配标签")
    ap.add_argument("--tag", default="probe_kwta")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.w_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=64, tmbr_ticks=args.tmbr_ticks,
                      theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    T = cfg.t_max
    n_h = cfg.n_hidden
    n_in = cfg.n_in
    th_h = trainer.theta_hidden_vec

    # ---------------- 稀疏非负初始化 ----------------
    gen = torch.Generator(device=dev)
    gen.manual_seed(2026)
    mu = trainer.hidden.mu
    mu.zero_()
    cols = torch.rand((n_h, n_in), generator=gen, device=dev).argsort(dim=1)[:, :args.sparse]
    vals = torch.randint(1, args.w_max + 1, (n_h, args.sparse), generator=gen,
                         device=dev, dtype=torch.int32)
    mu.scatter_(1, cols, vals)
    trainer.hidden.invalidate()
    init_nonzero = int((mu > 0).sum())

    # ---------------- 逐神经元阈值（自适应阈值的载体） ----------------
    base_vth = args.v_th_hidden if args.v_th_hidden > 0 else 64
    trainer.theta_hidden_vec = torch.full((n_h,), base_vth, dtype=torch.int32, device=dev)
    th_vec = trainer.theta_hidden_vec

    def forward_hidden(offs, units):
        return trainer.ext.lif_bio_forward_csr(
            offs, units, trainer.hidden.weight_t(), th_vec, base_vth,
            cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)

    # ---------------- 标定：找一个让隐藏层不完全静默也不全发的阈值 ----------------
    calib = []
    counts_c, _lab = next(iter(loaders["test"]))
    counts_c = counts_c.to(dev)
    offs_c, units_c, _f = trainer.encode(counts_c)
    if args.v_th_hidden > 0:
        th_vec.fill_(args.v_th_hidden)
        calib.append({"v_th": args.v_th_hidden, "silent": None})
    else:
        best = None
        for vth in (16, 24, 32, 48, 64, 96, 128):
            th_vec.fill_(vth)
            _t, _v, first_c, _c = forward_hidden(offs_c, units_c)
            sil = float((first_c >= T).float().mean())
            calib.append({"v_th": vth, "silent": round(sil, 4)})
            print(f"[标定] 阈值={vth:>3d} 隐藏层静默率={sil:.4f}")
            if best is None or abs(sil - 0.35) < abs(best[1] - 0.35):
                best = (vth, sil)
        base_vth = best[0]
        th_vec.fill_(base_vth)
        print(f"[标定] 选中阈值={base_vth}（静默率 {best[1]:.4f}）")

    # ---------------- K-WTA 与只增强更新 ----------------
    def kwta_and_update(in_first, hid_first, labels, mode: str, chunk: int = 32):
        """返回 (赢家计数, delta 的正负操作数)。mode='select' 只选赢家不更新。"""
        B = in_first.shape[0]
        k = min(args.k_win, n_h)
        score = hid_first.float().clone()
        score[hid_first >= T] = float("inf")
        _v, idx = torch.topk(score, k, dim=1, largest=False)      # (B, k) 最早发放的 k 个
        valid = torch.gather(hid_first, 1, idx) < T               # 排除静默占位
        win_count = torch.zeros(n_h, device=dev)
        grow = 0
        delta = torch.zeros_like(mu)
        for s in range(0, B, chunk):
            widx = idx[s:s + chunk]                               # (b, k)
            wvalid = valid[s:s + chunk]                           # (b, k)
            wt = torch.gather(hid_first[s:s + chunk], 1, widx).float()   # (b, k)
            tjb = in_first[s:s + chunk]                           # (b, F)
            d = (wt.unsqueeze(2) > tjb.unsqueeze(1)).to(torch.int32)     # (b, k, F) t_j < t_h
            winsup = support[widx]                                        # (b, k) 赢家负责的类别
            if args.no_three_factor:
                direction = torch.ones_like(winsup, dtype=torch.int32)
            else:
                # 第三因子：负责类别与样本标签一致就按因果方向增强，否则按因果方向削弱。
                # 两个方向都只作用在被选中的神经元自己身上，彼此不构成零和关系。
                lb = labels[s:s + chunk]
                direction = (winsup == lb.view(-1, 1)).to(torch.int32) * 2 - 1
            d = d * direction.unsqueeze(2) * wvalid.unsqueeze(2).to(torch.int32)
            d = d.reshape(-1, n_in)
            sel_idx = widx.reshape(-1)
            keep = wvalid.reshape(-1)
            if mode == "update":
                delta.index_add_(0, sel_idx[keep], d[keep])
                grow += int(d[keep].sum())
            win_count.index_add_(0, sel_idx[keep],
                                 torch.ones(int(keep.sum()), device=dev))
        if mode == "update":
            mu.add_(delta)
            mu.clamp_(0, args.w_max)
            trainer.hidden.invalidate()
        return win_count, grow

    # ---------------- 负责类别：决定每个神经元该增强还是削弱 ----------------
    support = torch.zeros(n_h, dtype=torch.long, device=dev)
    if not args.no_three_factor:
        votes = torch.zeros(n_h, cfg.n_out, device=dev)
        with torch.no_grad():
            for bi, (counts, labels) in enumerate(loaders["train"]):
                if bi >= 16:
                    break
                counts = counts.to(dev)
                labels = labels.to(dev)
                offs, units, _f = trainer.encode(counts)
                _t, _v, first_s, _c = forward_hidden(offs, units)
                fired = first_s < T
                for c in range(cfg.n_out):
                    votes[:, c] += (fired & (labels.view(-1, 1) == c)).sum(dim=0)
        # 均衡指派：每个类分到差不多同等数量的神经元。直接用 argmax(发放次数) 会让
        # 最容易发放的那个类垄断（实测出现过 218/256 个神经元全分给同一个类），
        # 于是多数神经元只在那一个类上更新，其余类没有专职神经元。
        quota = max(1, n_h // cfg.n_out)
        share = (votes / votes.sum(dim=1, keepdim=True).clamp(min=1)).cpu()
        order = torch.argsort(share.flatten(), descending=True).tolist()
        support_cpu = [0] * n_h
        assigned = [False] * n_h
        cnt = [0] * cfg.n_out
        for idx in order:
            h, c = divmod(idx, cfg.n_out)
            if not assigned[h] and cnt[c] < quota:
                support_cpu[h] = c
                assigned[h] = True
                cnt[c] += 1
        for h in range(n_h):
            if not assigned[h]:
                support_cpu[h] = int(share[h].argmax())
        support = torch.tensor(support_cpu, dtype=torch.long, device=dev)
        print(f"负责类别分布：{torch.bincount(support, minlength=cfg.n_out).tolist()}")

    baseline = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
    print(f"\n起点（稀疏非负随机权重，连接 {init_nonzero} 条）："
          f"严格 TTFS = {baseline['acc']:.4f} 静默 {baseline.get('silent_rate', 0):.4f}")

    history = []
    n_train = 0
    for ep in range(1, args.epochs + 1):
        win_total = torch.zeros(n_h, device=dev)
        grow = 0
        with torch.no_grad():
            for counts, labels in loaders["train"]:
                counts = counts.to(dev)
                labels = labels.to(dev)
                offs, units, in_first = trainer.encode(counts)
                fwd = trainer.forward(offs, units)
                trainer.learn(in_first, labels, fwd)          # 输出层守恒转移
                mode = "select" if (args.no_hebb or args.epochs == 0) else "update"
                wc, g = kwta_and_update(in_first, fwd["first_hidden"], labels, mode)
                win_total += wc
                grow += g
                n_train += int(counts.shape[0])
        # 自适应阈值：获胜率高于目标就抬阈值，低于目标就降阈值
        adapt_op = 0
        if not (args.no_adapt or args.no_hebb):
            target = args.k_win / n_h
            rate = win_total / max(1, n_train)
            up = (rate > target * 1.5).to(torch.int32)
            down = (rate < target * 0.5).to(torch.int32)
            th_vec.add_(up - down)
            th_vec.clamp_(min=1, max=4096)
            adapt_op = int(up.sum()) - int(down.sum())
        st = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
        rate = win_total / max(1, n_train)
        nz = int((mu > 0).sum())
        history.append({"epoch": ep, "acc": round(float(st["acc"]), 4),
                        "silent": round(float(st.get("silent_rate", 0.0)), 4),
                        "tie": round(float(st.get("tie_rate", 0.0)), 4),
                        "grow_ops": grow, "adapt_delta": adapt_op,
                        "nonzero_weights": nz,
                        "win_rate_max": round(float(rate.max()), 5),
                        "win_rate_min": round(float(rate.min()), 5),
                        "theta_mean": round(float(th_vec.float().mean()), 2)})
        print(f"[epoch {ep:>2}/{args.epochs}] 严格 TTFS={st['acc']:.4f} "
              f"静默={st.get('silent_rate', 0):.4f} 并列={st.get('tie_rate', 0):.4f} "
              f"增强={grow} 阈值调整={adapt_op:+d} 连接数={nz} "
              f"获胜率 max={rate.max():.4f} min={rate.min():.4f}")

    final = {
        "nonzero_weights": int((mu > 0).sum()),
        "max_abs": int(mu.max()),
        "at_zero_share": round(float((mu == 0).float().mean()), 4),
        "total_strength": int(mu.sum()),
    }
    results = {
        "config": {"epochs": args.epochs, "sparse": args.sparse, "k_win": args.k_win,
                   "w_max": args.w_max, "v_th_hidden": base_vth,
                   "tau_ticks": args.tau_ticks, "tmbr_ticks": args.tmbr_ticks,
                   "no_hebb": args.no_hebb, "no_adapt": args.no_adapt},
        "calibration": calib,
        "init_nonzero": init_nonzero,
        "baseline_accuracy": round(float(baseline["acc"]), 4),
        "history": history,
        "final_weights": final,
    }

    print()
    print("=" * 88)
    print("稀疏非负 + K-WTA + 只增强 + 自适应阈值")
    print(f"  起点严格 TTFS = {results['baseline_accuracy']:.4f}，"
          + (f"训练后 = {history[-1]['acc']:.4f}" if history else "未训练"))
    print(f"  权重：连接数 {init_nonzero} -> {final['nonzero_weights']}，"
          f"总量 {final['total_strength']}，零权重占比 {final['at_zero_share']:.4f}")
    print("  突触可以自由长出（从 0 到 1）与消失（回落到 0），总数不受守恒约束。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
