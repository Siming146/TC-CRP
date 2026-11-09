"""逐样本观察：输入事件落在窗口的哪里、隐藏层电导与膜电位怎么演化、输出层怎么竞速。

`diagnose_silence.py` 回答的是「有多少神经元静默」，这一个脚本回答「它们差在哪一环」。
统计量会把时间信息压掉，而 TTFS 的失效恰恰是时间结构的失效，所以必须把轨迹摊开来看。

同时观测三件事：

1. **输入**：量化延迟编码把像素灰度映射成脉冲时刻（亮像素发得早、暗像素发得晚）。
   打印每个样本的事件时刻直方图，看事件是集中在一小段窗口里，还是铺满整个窗口。
2. **隐藏层**：每个神经元的突触电导 g(t) 与膜电位 v(t)。
   g(t) 用「把阈值设成 10^6、神经元永不发放」的探针读出——此时膜电位收敛到 g 本身。
   需要留意：v 以一阶低通（时间常数 tmbr_ticks）追踪 g，所以这条曲线比真实 g 滞后约
   tmbr_ticks 步，峰值也略被压低。对静默神经元来说，这条轨迹与真实轨迹完全一致
   （它本来就不发放，不会重置）；对活跃神经元则只在首次发放之前一致。
3. **输出层**：10 个类别的 g(t)/v(t)、首次发放时刻与 gap（正确类比最强错误类早多少步）。

每个样本还会打印「静默神经元里 g 峰值最高的 3 个」与「活跃神经元里 g 峰值最高的 3 个」，
两行并排，直接看静默到底输在幅度还是输在时间。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/trace_dynamics.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/trace_dynamics.py --epochs 0 --samples 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def trace_str(x: torch.Tensor, n_pts: int = 9) -> str:
    """把一条 (T,) 轨迹压成 n_pts 个等距采样点。"""
    idx = torch.linspace(0, x.numel() - 1, n_pts).long()
    return " ".join(f"{int(x[i]):4d}" for i in idx)


def hist_bins(x: torch.Tensor, n_bins: int = 8) -> list[int]:
    """把 (T,) 的逐步计数按等宽分箱求和。"""
    return [int(v) for v in x.reshape(n_bins, -1).sum(dim=1)]


def event_median_time(cnt: torch.Tensor) -> int:
    """事件数的一维分布 (T,) -> 事件时刻的中位数（第 50% 个事件发生在哪一步）。"""
    total = int(cnt.sum())
    if total == 0:
        return -1
    cum = cnt.cumsum(0)
    return int((cum >= (total + 1) // 2).nonzero()[0, 0])


def main() -> int:
    ap = argparse.ArgumentParser(description="逐样本时空过程追踪")
    ap.add_argument("--samples", type=int, default=4, help="展示几个样本的全过程")
    ap.add_argument("--epochs", type=int, default=10, help="训练轮数；0 表示直接用随机初始权重")
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--tag", default="trace")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    T = cfg.t_max
    n_h = cfg.n_hidden
    n_o = cfg.n_out
    dead_zone = args.tmbr_ticks // 2
    gate = args.v_th_hidden + dead_zone          # g 要超过它，电位才可能爬到阈值

    if args.epochs > 0:
        print(f"先训练 {args.epochs} 轮（训练样本 {args.max_train}，冻结隐藏层={cfg.freeze_hidden}）")
        for ep in range(1, args.epochs + 1):
            st = trainer.train_epoch(loaders["train"])
            print(f"  [epoch {ep:>2}/{args.epochs}] {st}")
        print()

    counts, labels = next(iter(loaders["test"]))
    counts = counts.to(dev)
    labels = labels.to(dev)
    offsets, units, in_first = trainer.encode(counts)

    w_h = trainer.hidden.weight_t()
    w_o = trainer.output.weight_t()
    ep_h = dict(v_th=args.v_th_hidden, tau_ticks=cfg.tau_ticks, tmbr_ticks=cfg.tmbr_ticks,
                refract_ticks=cfg.refract_ticks, theta=trainer.theta_hidden_vec)

    # 真实前向：拿到隐藏层脉冲磁带与真实膜电位
    hid_tape, hid_volt, hid_first, _ = trainer.ext.lif_bio_forward_csr(
        offsets, units, w_h, ep_h["theta"], ep_h["v_th"], ep_h["tau_ticks"],
        ep_h["tmbr_ticks"], ep_h["refract_ticks"])
    # 电导探针：阈值设成 10^6，神经元永不发放，膜电位于是收敛到 g
    _t, cur, _f, _c = trainer.ext.lif_bio_forward_csr(
        offsets, units, w_h, ep_h["theta"], 10 ** 6, ep_h["tau_ticks"],
        ep_h["tmbr_ticks"], ep_h["refract_ticks"])
    # 输出层
    out_tape, out_volt, out_first, _ = trainer.ext.lif_bio_forward_dense(
        hid_tape, w_o, trainer.theta_output_vec, cfg.v_th, cfg.tau_ticks,
        cfg.tmbr_ticks, cfg.refract_ticks)

    cnt_per_step = torch.diff(offsets, dim=1)                 # (B, T) 每步事件数

    # ------------------------- 汇总统计 -------------------------
    hid_fired = hid_first < T                                # (B, N)
    g_peak_all, g_arg_all = cur.max(dim=0)                   # (B, N)
    hid_silent_rate = float((~hid_fired).float().mean())

    def q(x: torch.Tensor, name: str) -> dict:
        x = x.flatten().float()
        if x.numel() == 0:
            return {"name": name, "n": 0}
        return {"name": name, "n": int(x.numel()),
                "median": round(float(x.median()), 1),
                "q25": round(float(torch.quantile(x, 0.25)), 1),
                "q75": round(float(torch.quantile(x, 0.75)), 1),
                "mean": round(float(x.mean()), 1)}

    summary = {
        "config": {"v_th_hidden": args.v_th_hidden, "tmbr_ticks": args.tmbr_ticks,
                   "tau_ticks": args.tau_ticks, "mu_max": args.mu_max,
                   "epochs": args.epochs, "n_samples": int(counts.shape[0])},
        "gate_g_needed": gate,
        "hidden_silent_rate": round(hid_silent_rate, 4),
        "g_peak_of_active_neurons": q(g_peak_all[hid_fired], "active"),
        "g_peak_of_silent_neurons": q(g_peak_all[~hid_fired], "silent"),
        "g_peak_time_of_active": q(g_arg_all[hid_fired], "active"),
        "g_peak_time_of_silent": q(g_arg_all[~hid_fired], "silent"),
        "input_event_time": q((cnt_per_step.cumsum(1) > 0).float().argmax(dim=1), "first_event"),
    }

    print("=" * 96)
    print(f"网络状态：训练 {args.epochs} 轮 | 隐藏层阈值 {args.v_th_hidden} | 死区 {dead_zone} | "
          f"g 要超过 {gate} 电位才可能爬到阈值 | 采样样本 {int(counts.shape[0])} 个")
    print(f"隐藏层静默率 = {hid_silent_rate:.4f}")
    print(f"  活跃神经元 g 峰值：{summary['g_peak_of_active_neurons']}")
    print(f"  静默神经元 g 峰值：{summary['g_peak_of_silent_neurons']}")
    print(f"  活跃神经元 g 峰时刻：{summary['g_peak_time_of_active']}")
    print(f"  静默神经元 g 峰时刻：{summary['g_peak_time_of_silent']}")
    g_min_all = cur.min(dim=0).values
    summary["g_min_of_silent_neurons"] = q(g_min_all[~hid_fired], "silent_min")
    print(f"  静默神经元 g 最低值：{summary['g_min_of_silent_neurons']}")
    gp_flat = g_peak_all.flatten()
    tot = int(gp_flat.numel())
    print(f"  g 峰值分布（全部 {tot} 个配对，门槛 = {gate}）：")
    bins_def = [("<=0", gp_flat <= 0), ("1-4", (gp_flat > 0) & (gp_flat < 5)),
                ("5-9", (gp_flat >= 5) & (gp_flat < 10)),
                ("10-17", (gp_flat >= 10) & (gp_flat < 18)),
                ("18-29", (gp_flat >= 18) & (gp_flat < 30)), (">=30", gp_flat >= 30)]
    summary["g_peak_histogram"] = {}
    for nm, m in bins_def:
        c = int(m.sum())
        summary["g_peak_histogram"][nm] = {"count": c, "rate": round(c / tot, 4)}
        print(f"      g 峰值 {nm:>6}：{c:>7d} 对（{c / tot:.4f}）")

    # ------------------------- 逐样本 -------------------------
    detail = []
    for b in range(min(args.samples, int(counts.shape[0]))):
        label = int(labels[b])
        cnt = cnt_per_step[b]
        bins = hist_bins(cnt)
        total_ev = int(cnt.sum())
        nz = (cnt > 0).nonzero().flatten()
        ev_lo = int(nz[0]) if nz.numel() else -1
        ev_hi = int(nz[-1]) if nz.numel() else -1
        med_t = event_median_time(cnt)

        print()
        print("=" * 96)
        print(f"样本 #{b}（标签 {label}）")
        print(f"【输入】非零像素 {total_ev}/{cfg.n_in} 个；事件最早 t={ev_lo}，最晚 t={ev_hi}，"
              f"时刻中位 t={med_t}（窗口长度 {T}）")
        print("        事件时刻分布（每档 128 步）："
              + "  ".join(f"[{i * T // 8:>4},{ (i + 1) * T // 8:>4})={bins[i]:>4}" for i in range(8)))

        g_s = cur[:, b, :].float()                            # (T, N)
        v_s = hid_volt[:, b, :].float()
        gp, ga = g_s.max(dim=0)
        vp = v_s.max(dim=0).values
        fired_b = hid_first[b] < T
        hs = int((~fired_b).sum())
        print(f"【隐藏层】静默 {hs}/{n_h} 个（{hs / n_h:.3f}）")
        if hs > 0 and hs < n_h:
            print(f"        活跃神经元 g 峰时刻中位 = {float(ga[fired_b].float().median()):.0f}，"
                  f"静默神经元 g 峰时刻中位 = {float(ga[~fired_b].float().median()):.0f}")
            print(f"        活跃神经元 g 峰值中位 = {float(gp[fired_b].median()):.1f}，"
                  f"静默神经元 g 峰值中位 = {float(gp[~fired_b].median()):.1f}")
        print("        ---- 每行：神经元 | g峰值 | g峰时刻 | v峰值 | 首发放 |  "
              "v(t) 采样 9 点 | g(t) 采样 9 点 ----")
        sil_idx = (~fired_b).nonzero().flatten()
        act_idx = fired_b.nonzero().flatten()
        show = []
        if sil_idx.numel():
            show += sil_idx[gp[sil_idx].argsort(descending=True)[:3]].tolist()
        if act_idx.numel():
            show += act_idx[gp[act_idx].argsort(descending=True)[:3]].tolist()
        rows = []
        for n in show:
            tag = "静默" if not bool(fired_b[n]) else "发放"
            ft = int(hid_first[b, n]) if bool(fired_b[n]) else -1
            ft_txt = "--" if ft < 0 else f"{ft:4d}"
            v_line = trace_str(v_s[:, n])
            g_line = trace_str(g_s[:, n])
            line = "        h%03d %s g峰=%6.1f @t=%4d v峰=%5.1f 首发放=%s | v:%s | g:%s" % (
                n, tag, float(gp[n]), int(ga[n]), float(vp[n]), ft_txt, v_line, g_line)
            print(line)
            rows.append({"neuron": n, "silent": not bool(fired_b[n]),
                         "g_peak": float(gp[n]), "g_peak_t": int(ga[n]),
                         "v_peak": float(vp[n]), "first": ft})

        print("【输出层】")
        ov = out_volt[:, b, :].float()
        oc = torch.zeros_like(ov)
        ofirst_b = out_first[b]
        o_fired = ofirst_b < T
        print("        类 | 首发放 | 最早类别的时间 |  v(t) 采样 9 点")
        for c in range(n_o):
            mark = " <-正确" if c == label else ""
            ft = int(ofirst_b[c]) if bool(o_fired[c]) else -1
            ft_txt = "--" if ft < 0 else f"{ft:4d}"
            o_line = trace_str(ov[:, c])
            print(f"        {c:>2} | {ft_txt}   | v:{o_line}{mark}")
        if o_fired.any():
            first_t = int(ofirst_b[o_fired].min())
            winners = (ofirst_b == first_t).nonzero().flatten().tolist()
            correct_t = int(ofirst_b[label]) if bool(o_fired[label]) else -1
            gap = (first_t - correct_t) if correct_t >= 0 else -999
            print(f"        最早发放 t={first_t}，并列类别 {winners}，"
                  f"正确类 t={correct_t if correct_t >= 0 else '静默'}，gap={gap}")
        else:
            print("        输出层整体静默（没有任何类别发放）")
            gap = -999

        detail.append({"sample": b, "label": label, "events": total_ev,
                       "event_bins": bins, "event_median_t": med_t,
                       "hidden_silent": hs, "hidden_rows": rows, "gap": gap})

    print()
    print("=" * 96)
    print("读法：")
    print("  * 若静默神经元的『g 峰时刻』普遍落在窗口很晚处，即输入到达太晚、来不及累积到阈值。")
    print("  * 若静默神经元的『g 峰值』低于门槛而峰时刻又不晚，即注入幅度本身不够。")
    print("  * 若输入事件铺满整个窗口，而突触时间常数远小于窗口长度，则每个神经元收到的")
    print("    注入被摊薄成一条长尾，这才是静默与低精度的共同上游。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace.json").write_text(
        json.dumps({"summary": summary, "samples": detail}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"结果已写入 {out / 'trace.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
