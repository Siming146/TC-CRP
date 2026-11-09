"""排查隐藏层静默的根因：电流不足？整数死区？还是别的？

第一版诊断有一个设计缺陷：它统计的是膜电位 v 的峰值，而 v 一旦达到阈值就会重置为 0，
所以峰值天然被截断在 v_th-1 上（实测 256 个神经元的最高电位清一色等于 7.0 = 8-1）。
这个量无法区分「离阈值差一点」和「离阈值差很多」，也就答不出电流到底够不够。

第二版用两个互相独立的探针把两件事分开量化。

A. **电流探针**：把阈值设成 10^6，神经元永不发放，此时膜电位会收敛到突触电导 g 本身。
   于是读到的峰值就是**未经阈值截断的净注入强度**，直接回答「电流够不够」。

B. **死区探针**：固定阈值，扫描膜时间常数 tmbr_ticks。
   膜电位更新式是 v += round_div(g - v, tmbr_ticks)，而 round_div 在 |g-v| < tmbr/2 时返回 0，
   所以 v 能爬到的上限约为 g - tmbr/2。当某个神经元的 g 落在 [v_th, v_th + tmbr/2) 区间里，
   它「电流够、但电位永远够不到阈值」，于是整段窗口一声不吭。
   tmbr 越小，死区越窄，电位越忠实于 g。若把 tmbr 降到 1 之后发放数暴涨，
   静默的主因就是整数死区；若发放数纹丝不动，主因才是电流不足。

两个探针都只读前向、不改权重（权重是随机初始化的，用于回答机制层面的问题）。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/diagnose_silence.py --batches 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def quantiles(x: torch.Tensor, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    """把一维张量压成一组分位数 + 极值，便于打印和存档。"""
    if x.numel() == 0:
        return {}
    v = x.flatten().float()
    out = {f"q{int(q * 100)}": round(float(torch.quantile(v, q)), 3) for q in qs}
    out.update(min=round(float(v.min()), 3), max=round(float(v.max()), 3),
               mean=round(float(v.mean()), 3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="隐藏层静默根因诊断 v2")
    ap.add_argument("--batches", type=int, default=8, help="用多少个测试 batch 统计")
    ap.add_argument("--max_train", type=int, default=1024, help="只用于构造 loader")
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20, help="电流探针使用的膜时间常数")
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--tmbr_list", default="20,10,4,2,1", help="死区探针扫描的 tmbr 取值")
    ap.add_argument("--tag", default="diag_silence_v2")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    n_h = cfg.n_hidden
    w_t = trainer.hidden.weight_t()

    batches = []
    for bi, (counts, _labels) in enumerate(loaders["test"]):
        if bi >= args.batches:
            break
        batches.append(counts.to(dev))
    n_samp_total = sum(int(c.shape[0]) for c in batches)

    def run(counts, v_th, tmbr):
        offs, units, _ = trainer.encode(counts)
        return trainer.ext.lif_bio_forward_csr(
            offs, units, w_t, trainer.theta_hidden_vec,
            v_th, cfg.tau_ticks, tmbr, cfg.refract_ticks)

    # ---------------- 探针 A：净注入强度（阈值关闭） ----------------
    cur_peaks = []
    for counts in batches:
        _tape, volt, _first, _n = run(counts, 10 ** 6, args.tmbr_ticks)
        cur_peaks.append(volt.amax(dim=0).float())          # (B, N) 每样本的电位峰值 = g 峰值
    cur_peaks = torch.cat(cur_peaks, dim=0)                 # (B_total, N)
    per_neuron_cur = cur_peaks.amax(dim=0)                  # (N,) 每个神经元见过的最高注入
    need = args.v_th_hidden + args.tmbr_ticks // 2 + 1      # 电位上限约 g - tmbr/2，需 ≥ v_th
    probe_a = {
        "v_th_disabled": True,
        "dead_zone_units": args.tmbr_ticks // 2,
        "need_g_to_fire": need,
        "n_neurons": n_h,
        "n_samples": n_samp_total,
        "per_neuron_peak": quantiles(per_neuron_cur),
        "all_sample_neuron_pairs_peak": quantiles(cur_peaks),
        "neurons_can_reach_vth": int((per_neuron_cur >= need).sum()),
        "neurons_can_reach_vth_rate": float((per_neuron_cur >= need).float().mean()),
        "neurons_can_reach_vth_without_deadzone": int((per_neuron_cur >= args.v_th_hidden).sum()),
    }

    # ---------------- 探针 B：死区扫描 ----------------
    rows = []
    for tmbr in [int(x) for x in args.tmbr_list.split(",") if x.strip()]:
        fire_cnt_n = torch.zeros(n_h, device=dev)           # 每个神经元在多少个样本上发放过
        fire_per_sample = []
        fire_total = 0
        for counts in batches:
            _tape, _volt, first, _n = run(counts, args.v_th_hidden, tmbr)
            fired = first < cfg.t_max                       # (B, N)
            fire_cnt_n += fired.sum(dim=0)
            fire_per_sample.append(fired.sum(dim=1).float())
            fire_total += int(fired.sum())
        fps = torch.cat(fire_per_sample)
        rows.append({
            "tmbr_ticks": tmbr,
            "dead_zone_units": tmbr // 2,
            "mean_fired_per_sample": round(float(fps.mean()), 2),
            "median_fired_per_sample": float(fps.median()),
            "min_fired_per_sample": float(fps.min()),
            "max_fired_per_sample": float(fps.max()),
            "all_silent_sample_rate": round(float((fps == 0).float().mean()), 4),
            "dead_neuron_rate": round(float((fire_cnt_n == 0).float().mean()), 4),
            "dead_neurons": int((fire_cnt_n == 0).sum()),
            "fire_rate_per_neuron": round(float(fire_cnt_n.mean()) / max(1, n_samp_total), 4),
            "global_fire_rate": round(fire_total / max(1, n_samp_total * n_h), 4),
        })
        print(f"[探针B] tmbr={tmbr:>2d} 死区={tmbr // 2:>2d} "
              f"平均发放/样本={rows[-1]['mean_fired_per_sample']:7.2f} "
              f"全静默神经元={rows[-1]['dead_neurons']:3d}/{n_h} "
              f"零发放样本率={rows[-1]['all_silent_sample_rate']:.4f}")

    report = {
        "config": {"v_th_hidden": args.v_th_hidden, "tau_ticks": args.tau_ticks,
                   "probe_tmbr_ticks": args.tmbr_ticks, "mu_max": args.mu_max,
                   "n_hidden": n_h, "t_max": cfg.t_max},
        "samples_used": n_samp_total,
        "probe_A_current": probe_a,
        "probe_B_deadzone": rows,
    }

    # ---------------- 打印 ----------------
    print("=" * 78)
    print("探针 A：净注入强度（阈值设为 10^6，神经元永不发放，读到的膜电位即突触电导 g）")
    print(f"  样本数={n_samp_total}  神经元数={n_h}  单位=1/16 mV")
    pa = probe_a["per_neuron_peak"]
    print(f"  每神经元 g 峰值（取该神经元在所有样本上的最大注入）："
          f"min={pa['min']:.1f} q10={pa['q10']:.1f} q25={pa['q25']:.1f} "
          f"中位={pa['q50']:.1f} q75={pa['q75']:.1f} q90={pa['q90']:.1f} max={pa['max']:.1f}")
    pb = probe_a["all_sample_neuron_pairs_peak"]
    print(f"  每个(样本,神经元)对的 g 峰值分布："
          f"min={pb['min']:.1f} q25={pb['q25']:.1f} 中位={pb['q50']:.1f} "
          f"q75={pb['q75']:.1f} q90={pb['q90']:.1f} max={pb['max']:.1f}")
    print(f"  在 v_th_hidden={args.v_th_hidden}、死区={args.tmbr_ticks // 2} 下需要 g ≥ {need}："
          f"满足的神经元 {probe_a['neurons_can_reach_vth']}/{n_h}"
          f"（{probe_a['neurons_can_reach_vth_rate']:.3f}）")
    print(f"  假如没有死区（电位可贴到 g），需要 g ≥ {args.v_th_hidden}："
          f"满足的神经元 {probe_a['neurons_can_reach_vth_without_deadzone']}/{n_h}"
          f"（{probe_a['neurons_can_reach_vth_without_deadzone'] / n_h:.3f}）")
    print("-" * 78)
    print("探针 B：死区扫描（v_th_hidden 固定，只改膜时间常数 tmbr_ticks）")
    print(f"{'tmbr':>5} {'死区':>5} {'发放/样本':>10} {'中位':>7} {'最小':>7} "
          f"{'零发放样本率':>13} {'全静默神经元':>13} {'神经元发放率':>12}")
    for r in rows:
        print(f"{r['tmbr_ticks']:>5} {r['dead_zone_units']:>5} "
              f"{r['mean_fired_per_sample']:>10.2f} {r['median_fired_per_sample']:>7.0f} "
              f"{r['min_fired_per_sample']:>7.0f} {r['all_silent_sample_rate']:>13.4f} "
              f"{r['dead_neurons']:>7d}/{n_h:<5d} {r['fire_rate_per_neuron']:>12.4f}")
    print("-" * 78)
    print("判读：")
    print("  * 探针 A 的『每神经元 g 峰值』中位若远低于 v_th + 死区 → 电流不足是主因（零和随机权重的净注入太弱）。")
    print("  * 探针 B 里把 tmbr 降到 1（死区消失）后『发放/样本』显著上升 → 整数死区是主因。")
    print("  * 两个探针都正常却仍然半静默 → 静默属于稀疏编码的正常代价，问题出在阈值与电流的相对大小上。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"结果已写入 {out / 'diagnosis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
