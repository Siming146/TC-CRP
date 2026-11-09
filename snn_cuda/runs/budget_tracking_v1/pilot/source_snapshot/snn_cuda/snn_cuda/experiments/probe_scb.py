"""把硬守恒换成带偏置的随机生灭：突触数量按 Sigmoid 概率自动平衡在 gamma 附近。

用户提出的机制（下面称 SCB，Synaptic Count Balance）：

    设连接 (h, j) 上的突触数量为 n。
    判定为「该建立新突触」时，以概率 P_+(n) = sigmoid((gamma - n) / tau) 执行 n += 1；
    判定为「该清除突触」时，以概率 P_-(n) = sigmoid((n - gamma) / tau) = 1 - P_+(n) 执行 n -= 1。

两条曲线的偏置都是 gamma：n = gamma 时建立与清除各占一半。n 越大越难建立、越容易清除；
n 越小越容易建立、越难清除。两侧都是指数衰减。

为什么它能替代守恒（下面三个性质都不依赖「另一个突触必须反向变化」）：

1. **细致的平衡与稳态众数**。把 n 看成生灭链，n -> n+1 的速率是 P_+(n)，n -> n-1 的速率是
   P_-(n)，则 pi(n+1)/pi(n) = P_+(n) / P_-(n+1)。在 n = gamma 处这个比值是
   sigmoid(0) / sigmoid(1/tau) < 1，令它等于 1 解得众数 n* = gamma - 0.5。稳态分布因此集中在
   gamma 附近，宽度由 tau 控制。
2. **回弹力随偏离量指数增长**。净漂移是 2*P_+(n) - 1 = -tanh((n - gamma) / (2*tau))，
   小偏差时近似线性（-d / (2*tau)），大偏差时饱和到 ±1，把 n 强力拉回。
3. **每条连接独立演化**。没有配对、没有行和不变式、突触总数可以自由变化，只是在统计意义上
   被钉在 gamma 附近。这正是用户两条生物学批评要的东西：新突触的建立不需要另一个突触凋亡，
   而总量仍然稳定。

它接进网络的位置，正好是 6.22 里出问题的地方。6.22 的诊断是「富者愈富」：只增强 + 硬上界，
早期幸运的神经元一路变强再也停不下来。SCB 把硬上界换成一个**软平衡点**：n 一旦超过 gamma，
继续增强的概率指数衰减、被清除的概率指数上升，强连接自动回落、弱连接自动追上来。

请求方向沿用 6.22 的三因子：K-WTA 选出的赢家里，负责类别等于样本标签的按因果方向请求增强
（t_j < t_h），否则请求清除。请求只统计次数，是否真正执行由 SCB 概率决定。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_scb.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_scb.py --epochs 10 --gamma 8 --tau 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def main() -> int:
    ap = argparse.ArgumentParser(description="SCB：突触数量的随机生灭软平衡")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--sparse", type=int, default=64, help="每个神经元初始连接条数")
    ap.add_argument("--k_win", type=int, default=16)
    ap.add_argument("--n_max", type=int, default=32, help="单连接突触数量的硬上界（仅防溢出）")
    ap.add_argument("--gamma_plus", type=float, default=4.0, help="建立概率 Sigmoid 的偏置")
    ap.add_argument("--gamma_minus", type=float, default=4.0, help="清除概率 Sigmoid 的偏置")
    ap.add_argument("--tau_plus", type=float, default=1.0, help="建立曲线的陡度")
    ap.add_argument("--tau_minus", type=float, default=1.0, help="清除曲线的陡度")
    ap.add_argument("--v_th_hidden", type=int, default=0)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--no_scb", action="store_true", help="对照：概率全部置 1（等于 6.22 的硬规则）")
    ap.add_argument("--tag", default="probe_scb")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.n_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=64, tmbr_ticks=args.tmbr_ticks,
                      theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    T = cfg.t_max
    n_h = cfg.n_hidden
    n_in = cfg.n_in
    n_out = cfg.n_out

    gen = torch.Generator(device=dev)
    gen.manual_seed(2026)
    mu = trainer.hidden.mu
    mu.zero_()
    cols = torch.rand((n_h, n_in), generator=gen, device=dev).argsort(dim=1)[:, :args.sparse]
    vals = torch.randint(1, 5, (n_h, args.sparse), generator=gen, device=dev, dtype=torch.int32)
    mu.scatter_(1, cols, vals)
    trainer.hidden.invalidate()
    init_nonzero = int((mu > 0).sum())

    base_vth = args.v_th_hidden if args.v_th_hidden > 0 else 64
    trainer.theta_hidden_vec = torch.full((n_h,), base_vth, dtype=torch.int32, device=dev)
    th_vec = trainer.theta_hidden_vec

    def forward_hidden(offs, units):
        return trainer.ext.lif_bio_forward_csr(
            offs, units, trainer.hidden.weight_t(), th_vec, base_vth,
            cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)

    counts_c, _lab = next(iter(loaders["test"]))
    counts_c = counts_c.to(dev)
    offs_c, units_c, _f = trainer.encode(counts_c)
    calib = []
    if args.v_th_hidden > 0:
        th_vec.fill_(args.v_th_hidden)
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

    # ---------------- 均衡支持集 ----------------
    votes = torch.zeros(n_h, n_out, device=dev)
    with torch.no_grad():
        for bi, (counts, labels) in enumerate(loaders["train"]):
            if bi >= 16:
                break
            counts = counts.to(dev)
            labels = labels.to(dev)
            offs, units, _f = trainer.encode(counts)
            _t, _v, first_s, _c = forward_hidden(offs, units)
            fired = first_s < T
            for c in range(n_out):
                votes[:, c] += (fired & (labels.view(-1, 1) == c)).sum(dim=0)
    quota = max(1, n_h // n_out)
    share = (votes / votes.sum(dim=1, keepdim=True).clamp(min=1)).cpu()
    order = torch.argsort(share.flatten(), descending=True).tolist()
    support_cpu = [0] * n_h
    assigned = [False] * n_h
    cnt = [0] * n_out
    for idx in order:
        h, c = divmod(idx, n_out)
        if not assigned[h] and cnt[c] < quota:
            support_cpu[h] = c
            assigned[h] = True
            cnt[c] += 1
    for h in range(n_h):
        if not assigned[h]:
            support_cpu[h] = int(share[h].argmax())
    support = torch.tensor(support_cpu, dtype=torch.long, device=dev)
    print(f"负责类别分布：{torch.bincount(support, minlength=n_out).tolist()}")

    # ---------------- SCB 更新 ----------------
    def scb_step(in_first, hid_first, labels):
        """统计增强/清除请求次数，再按 Sigmoid 概率决定真正执行多少次。"""
        B = in_first.shape[0]
        k = min(args.k_win, n_h)
        score = hid_first.float().clone()
        score[hid_first >= T] = float("inf")
        _v, idx = torch.topk(score, k, dim=1, largest=False)
        valid = torch.gather(hid_first, 1, idx) < T
        a_req = torch.zeros_like(mu)                      # 请求建立的次数
        s_req = torch.zeros_like(mu)                      # 请求清除的次数
        win_total = torch.zeros(n_h, device=dev)
        chunk = 32
        for s in range(0, B, chunk):
            widx = idx[s:s + chunk]
            wvalid = valid[s:s + chunk]
            wt = torch.gather(hid_first[s:s + chunk], 1, widx).float()
            tjb = in_first[s:s + chunk]
            lb = labels[s:s + chunk]
            causal = (wt.unsqueeze(2) > tjb.unsqueeze(1))                    # (b,k,F) t_j < t_h
            causal = causal & wvalid.unsqueeze(2)
            is_own = (support[widx] == lb.view(-1, 1))                       # (b,k) 负责类别命中
            sel = widx.reshape(-1)
            a_req.index_add_(0, sel, (causal & is_own.unsqueeze(2)).reshape(-1, n_in).to(torch.int32))
            s_req.index_add_(0, sel, (causal & (~is_own).unsqueeze(2)).reshape(-1, n_in).to(torch.int32))
            win_total.index_add_(0, sel[wvalid.reshape(-1)],
                                 torch.ones(int(wvalid.sum()), device=dev))
        # 两条带偏置的 Sigmoid 曲线：n=gamma 时各 50%，两侧指数衰减
        n_f = mu.float()
        if args.no_scb:
            p_plus = (n_f < args.gamma_plus).float()     # 对照：退化成硬阈值
            p_minus = 1.0 - p_plus
        else:
            # 两条曲线各有自己的偏置与陡度，不互为镜像：gamma_plus 与 gamma_minus 的
            # 相对位置决定平衡点偏向建立还是清除（把平衡点拉长或缩短），
            # tau_plus 与 tau_minus 决定稳态分布的宽度，两者不必相等。
            p_plus = torch.sigmoid((args.gamma_plus - n_f) / args.tau_plus)
            p_minus = torch.sigmoid((n_f - args.gamma_minus) / args.tau_minus)
        # 二项分布的正态近似：均值 a*p，方差 a*p*(1-p)
        def sample(req, p):
            m = req.float() * p
            sd = torch.sqrt(req.float() * p * (1.0 - p) + 1e-6)
            return m + sd * torch.randn_like(m)
        gain = sample(a_req, p_plus)
        loss = sample(s_req, p_minus)
        mu.copy_((mu.float() + gain - loss).round().clamp_(0, args.n_max).to(torch.int32))
        trainer.hidden.invalidate()
        return int(gain.sum()), int(loss.sum()), win_total

    baseline = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
    print(f"\n起点：严格 TTFS = {baseline['acc']:.4f} 静默 {baseline.get('silent_rate', 0):.4f}")

    history = []
    n_train = 0
    for ep in range(1, args.epochs + 1):
        win_total = torch.zeros(n_h, device=dev)
        g_tot = l_tot = 0
        with torch.no_grad():
            for counts, labels in loaders["train"]:
                counts = counts.to(dev)
                labels = labels.to(dev)
                offs, units, in_first = trainer.encode(counts)
                fwd = trainer.forward(offs, units)
                trainer.learn(in_first, labels, fwd)      # 输出层仍用守恒转移
                g, l, wc = scb_step(in_first, fwd["first_hidden"], labels)
                g_tot += g
                l_tot += l
                win_total += wc
                n_train += int(counts.shape[0])
        st = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)
        nzf = mu[mu > 0].float()
        rate = win_total / max(1, n_train)
        history.append({"epoch": ep, "acc": round(float(st["acc"]), 4),
                        "silent": round(float(st.get("silent_rate", 0.0)), 4),
                        "tie": round(float(st.get("tie_rate", 0.0)), 4),
                        "built": g_tot, "pruned": l_tot,
                        "nonzero": int((mu > 0).sum()),
                        "mean_n": round(float(nzf.mean()), 3) if nzf.numel() else 0.0,
                        "std_n": round(float(nzf.std()), 3) if nzf.numel() else 0.0,
                        "win_rate_max": round(float(rate.max()), 5)})
        print(f"[epoch {ep:>2}/{args.epochs}] 严格 TTFS={st['acc']:.4f} "
              f"静默={st.get('silent_rate', 0):.4f} 并列={st.get('tie_rate', 0):.4f} "
              f"建立={g_tot} 清除={l_tot} 连接数={int((mu > 0).sum())} "
              f"平均突触数={history[-1]['mean_n']:.2f}±{history[-1]['std_n']:.2f} "
              f"获胜率max={rate.max():.4f}")

    nz = mu[mu > 0].float()
    # 两条独立 Sigmoid 的交点就是稳态众数：令 P_+(n*) = P_-(n*+1)，解出
    #   n* = (tau_minus * gamma_plus + tau_plus * gamma_minus - tau_plus) / (tau_plus + tau_minus)
    # 两者偏置相同时退化为 n* = gamma - 0.5；两者相对位置移动即可把平衡点拉长或缩短。
    mode = (args.tau_minus * args.gamma_plus + args.tau_plus * args.gamma_minus
            - args.tau_plus) / (args.tau_plus + args.tau_minus)
    final = {
        "nonzero": int((mu > 0).sum()),
        "mean_n": round(float(nz.mean()), 3) if nz.numel() else 0.0,
        "std_n": round(float(nz.std()), 3) if nz.numel() else 0.0,
        "predicted_mode": round(float(mode), 3),
        "share_near_mode": round(float(((nz >= mode - 1) &
                                        (nz <= mode + 1)).float().mean()), 4)
        if nz.numel() else 0.0,
        "max_n": int(mu.max()), "total_strength": int(mu.sum()),
    }
    results = {
        "config": {"epochs": args.epochs, "gamma_plus": args.gamma_plus,
                   "gamma_minus": args.gamma_minus, "tau_plus": args.tau_plus,
                   "tau_minus": args.tau_minus,
                   "n_max": args.n_max, "sparse": args.sparse, "k_win": args.k_win,
                   "v_th_hidden": base_vth, "no_scb": args.no_scb},
        "calibration": calib,
        "init_nonzero": init_nonzero,
        "baseline_accuracy": round(float(baseline["acc"]), 4),
        "history": history,
        "final": final,
        "support_counts": torch.bincount(support, minlength=n_out).tolist(),
    }

    print()
    print("=" * 88)
    print(f"SCB 随机生灭（建立 γ+={args.gamma_plus} τ+={args.tau_plus}，"
          f"清除 γ-={args.gamma_minus} τ-={args.tau_minus}，"
          f"{'对照：硬阈值' if args.no_scb else '两条独立 Sigmoid'}）")
    print(f"  起点严格 TTFS = {results['baseline_accuracy']:.4f}，"
          + (f"训练后 = {history[-1]['acc']:.4f}" if history else "未训练"))
    print(f"  突触数：非零连接 {init_nonzero} -> {final['nonzero']}，"
          f"平均 {final['mean_n']:.2f}±{final['std_n']:.2f}，"
          f"预测众数 {final['predicted_mode']:.2f}，落在众数±1 内的比例 {final['share_near_mode']:.4f}，"
          f"最大 {final['max_n']}")
    print("  每条连接独立演化，没有配对、没有行和不变式，突触总数自由变化。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
