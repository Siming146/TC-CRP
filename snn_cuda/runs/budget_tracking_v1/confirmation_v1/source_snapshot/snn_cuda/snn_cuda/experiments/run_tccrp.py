"""TC-CRP 训练与验收入口（长时间步、全 CUDA）。

跑这一条命令就能看到 G1–G4 四关的结果：

    bash tests/run_tests.sh snn_cuda/experiments/run_tccrp.py --tag smoke --max_train 1024 --epochs 2

四关的含义（详见 `tc_crp.md` §10）：
    G1 结构不变式：每轮结束后两层都必须满足“每行权重和严格为 0”且所有 |mu| <= mu_max；
    G2 机制有效性：目标时刻平均绝对误差（target_mae）应当下降，正确类与最强错误类的
                   时间差（gap_mean）应当上升；
    G3 不塌陷：输出层的静默率与并列率都应当远低于 0.1；
    G4 分类：严格 TTFS 测试精度（静默与并列都算错）。

结果写到 `runs/tccrp/<tag>/seed_<seed>.json`，控制台同时打印每轮的机制统计。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from snn_cuda.data import DATASET_FLAT_SIZE, make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TC-CRP 训练入口（长时间步 / CUDA）")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist", "kmnist", "cifar10"])
    p.add_argument("--n_in", type=int, default=None,
                   help="输入维；默认按数据集：MNIST 系 784，CIFAR-10 灰度 1024")
    p.add_argument("--tag", default="smoke", help="结果目录名（runs/tccrp/<tag>/）")
    p.add_argument("--out_dir", default="runs/tccrp")

    # 时间与编码
    p.add_argument("--t_max", type=int, default=1024, help="仿真时间步（长时间步模拟）")
    p.add_argument("--v_max", type=int, default=255,
                   help="仅 rate_midpoint 用：每个像素最多发几个脉冲")

    # 结构
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--n_out", type=int, default=10)

    # 神经元动力学
    p.add_argument("--theta_hidden", type=int, default=32)
    p.add_argument("--theta_output", type=int, default=8)
    p.add_argument("--leak_period", type=int, default=4)
    p.add_argument("--reset_mode", type=int, default=0)

    # 守恒权重与转移
    p.add_argument("--mu_max", type=int, default=8,
                   help="每条正权重的幅度基准上界；少数抑制配线时负权重幅度按 k 倍放大")
    p.add_argument("--neg_per_row", type=int, default=0,
                   help="每行负权重的条数（抑制配线预算）。0 表示用旧的成对法，负权重占一半；"
                        "784 的因数如 196/112/98/56/28 表示抑制接线只占 1/(k+1)")
    p.add_argument("--transfer_mode", default="conserved",
                   help="conserved：成对守恒转移；否则填一个或多个稳定化机制，用逗号分隔："
                        "scb / multiplicative / divnorm / budget / tagging / branch")
    p.add_argument("--scb_gamma_plus", type=float, default=4.0, help="建立概率的偏置（平衡水平）")
    p.add_argument("--scb_gamma_minus", type=float, default=4.0, help="清除概率的偏置")
    p.add_argument("--scb_tau_plus", type=float, default=1.0, help="建立曲线的陡度（分布宽度）")
    p.add_argument("--scb_tau_minus", type=float, default=1.0, help="清除曲线的陡度")
    p.add_argument("--scb_k", type=int, default=1, help="每次参与增强 / 清除的候选连接条数")
    p.add_argument("--scb_n_max", type=int, default=24, help="单连接突触数量的硬上界")
    p.add_argument("--stab_lambda", type=float, default=3e-4, help="乘性泄漏率 lambda")
    p.add_argument("--stab_target", type=float, default=1568.0, help="归一化目标（每行 |w| 之和）")
    p.add_argument("--stab_budget", type=float, default=0.0, help="预算投影阈值，0 表示不限")
    p.add_argument("--stab_capture", type=int, default=1, help="标记捕获：每行每 batch 的增强总量")
    p.add_argument("--stab_branches", type=int, default=8, help="分支归一化的分支数")
    p.add_argument("--readout_mode", default="first_spike",
                   choices=["first_spike", "bipolar_latency"],
                   help="first_spike：越阈首事件读出；bipolar_latency：兴奋/抑制双极性到时编码")
    p.add_argument("--bipolar_cap", type=float, default=128.0,
                   help="幅度 -> 时刻线性映射的上限（1/16 mV）")
    p.add_argument("--bipolar_topk", type=int, default=0,
                   help="双极性编码每样本只保留幅度最大的 k 条线；0 表示全部编码")
    p.add_argument("--sub_threshold", type=float, default=0.0,
                   help="亚阈值补充脉冲的阈值比例；0 表示关闭")
    p.add_argument("--sub_late_start", type=float, default=0.5,
                   help="补充脉冲允许出现的最早位置（占窗口比例）")
    p.add_argument("--max_pairs", type=int, default=1, help="每个神经元每 batch 最多搬动几对")
    p.add_argument("--gain_delta", type=int, default=256,
                   help="分级转移的时间常数；256 是实测推荐值（16 会让分级退化，见 "
                        "results_mechanism.md §6.42.5）")
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--no_graded_transfer", action="store_true",
                   help="关闭分级转移，回到「每次固定搬 max_pairs 对」的旧行为；"
                        "复现 2026-09-13 之前的 runs/ 结果时使用")
    p.add_argument("--t_lo", type=int, default=None, help="正确类目标时刻（默认 T//8）")
    p.add_argument("--t_hi", type=int, default=None, help="错误类目标时刻（默认 T//2）")

    # 训练规模
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max_train", type=int, default=None, help="限制训练样本数（调试用）")
    p.add_argument("--max_eval_batches", type=int, default=None, help="限制评测批数（调试用）")
    p.add_argument("--seed", type=int, default=2026)

    # 模式
    p.add_argument("--calibrate", action="store_true",
                   help="只跑一个 batch 的前向，打印电流量级与首脉冲分布，用于选阈值")
    p.add_argument("--probe_every", type=int, default=0,
                   help="每多少轮打印一次投票/转移的详细统计（0 = 只打印汇总）")
    p.add_argument("--cal_thetas_h", type=int, nargs="+", default=[16, 32, 64, 128],
                   help="标定模式扫描的隐藏层阈值列表")
    p.add_argument("--cal_thetas_o", type=int, nargs="+", default=[4, 8, 16, 32],
                   help="标定模式扫描的输出层阈值列表")
    p.add_argument("--encode_mode", default="quantized_latency",
                   choices=["quantized_latency", "rate_midpoint"],
                   help="图像编码：值->时刻（单脉冲时间编码）或 值->脉冲数（中点式速率码）")
    p.add_argument("--n_levels", type=int, default=256,
                   help="quantized_latency 的量化级别数；256 级即直接使用灰度原值")
    p.add_argument("--dark_first", action="store_true",
                   help="默认越亮越早发；加这个开关改成越亮越晚发")
    p.add_argument("--freeze_hidden", action="store_true",
                   help="对照实验：冻结隐藏层，只训练输出层")
    p.add_argument("--theta_spread", type=int, default=0,
                   help="输出层逐神经元阈值的抖动幅度（bio 模型下零成本；用于打散并列）")
    p.add_argument("--neuron_model", default="bio", choices=["bio"],
                   help="只有 bio（Shiu 等 2024 的生物物理 LIF）；旧的 leak 模型已删除")
    p.add_argument("--v_th", type=int, default=112,
                   help="bio 的阈值（1/16 mV 单位）：论文 (V_th - V_rest) = 7 mV -> 112")
    p.add_argument("--tau_ticks", type=int, default=200,
                   help="bio 的突触衰减时间常数（步）：论文 tau = 5 ms；为适配稀疏输入需要放大")
    p.add_argument("--tmbr_ticks", type=int, default=20, help="bio 的膜时间常数（步）")
    p.add_argument("--refract_ticks", type=int, default=2, help="bio 的不应期（步）")
    p.add_argument("--v_th_hidden", type=int, default=16,
                   help="隐藏层阈值（1/16 mV 单位）；两层电流量级不同，需分别标定")
    p.add_argument("--hidden_theta_spread", type=int, default=8,
                   help="隐藏层逐神经元阈值的抖动幅度（救回静默的隐藏神经元）")
    p.add_argument("--stagger_levels", type=int, default=1,
                   help="隐藏层通道分档错位（1 = 关闭）；用于打散输出层的并列")
    p.add_argument("--stagger_step", type=int, default=16, help="相邻档之间的错位步数")
    p.add_argument("--n_hidden2", type=int, default=0,
                   help="第二隐藏层宽度（0 = 不启用）；恒冻结，只用来堆叠随机时间特征")
    p.add_argument("--local_window", type=int, default=0,
                   help="隐藏层局部感受野半径（0 = 全连接）；探针：随机特征是否需要空间结构")
    p.add_argument("--support_dynamic", action="store_true",
                   help="隐藏层负责类别每批重算（默认固定；重算会引入正反馈）")
    p.add_argument("--support_noise_permille", type=int, default=0,
                   help="以千分比把隐藏层负责类别随机化（E3 投票鲁棒性实验；0 = 关闭）")
    return p


def make_config(args) -> TCCRPConfig:
    n_in = args.n_in if args.n_in is not None else DATASET_FLAT_SIZE[args.dataset]
    return TCCRPConfig(
        n_in=n_in, n_hidden=args.n_hidden, n_out=args.n_out,
        t_max=args.t_max, v_max=args.v_max,
        theta_hidden=args.theta_hidden, theta_output=args.theta_output,
        leak_period=args.leak_period, reset_mode=args.reset_mode,
        mu_max=args.mu_max, neg_per_row=args.neg_per_row, max_pairs=args.max_pairs,
        transfer_mode=args.transfer_mode,
        scb_gamma_plus=args.scb_gamma_plus, scb_gamma_minus=args.scb_gamma_minus,
        scb_tau_plus=args.scb_tau_plus, scb_tau_minus=args.scb_tau_minus,
        scb_k=args.scb_k, scb_n_max=args.scb_n_max,
        stab_lambda=args.stab_lambda, stab_target=args.stab_target,
        stab_budget=args.stab_budget, stab_capture=args.stab_capture,
        stab_branches=args.stab_branches,
        readout_mode=args.readout_mode, bipolar_cap=args.bipolar_cap,
        bipolar_topk=args.bipolar_topk,
        sub_threshold=args.sub_threshold, sub_late_start=args.sub_late_start,
        encode_mode=args.encode_mode, n_levels=args.n_levels,
        bright_first=not args.dark_first,
        freeze_hidden=args.freeze_hidden,
        theta_spread=args.theta_spread,
        neuron_model=args.neuron_model, v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=args.refract_ticks,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        stagger_levels=args.stagger_levels, stagger_step=args.stagger_step,
        n_hidden2=args.n_hidden2,
        local_window=args.local_window,
        support_fixed=not args.support_dynamic,
        support_noise_permille=args.support_noise_permille,
        gain_delta=args.gain_delta, gain_max=args.gain_max,
        use_graded_transfer=not args.no_graded_transfer,
        t_lo=args.t_lo, t_hi=args.t_hi, seed=args.seed,
    )


# ---------------------------------------------------------------------------
# 阈值标定：先看清楚电流量级，再决定 theta
# ---------------------------------------------------------------------------
@torch.no_grad()
def calibrate(trainer: TCCRPTrainer, loader, theta_hiddens: list, theta_outputs: list,
              max_batches: int = 2) -> list:
    """阈值标定：扫隐藏层与输出层阈值，报告静默率、并列率与首脉冲时刻分布。

    零和权重下电流正负相消，量级与"非负权重 + 大阈值"完全不同，因此阈值必须重新标定，
    否则会出现"全部静默"（阈值过高）或"全部在同一步并列发放"（阈值过低）。本函数只做
    前向，不改动任何权重。
    """
    cfg = trainer.cfg
    batches = []
    for bi, (counts, _labels) in enumerate(loader):
        if bi >= max_batches:
            break
        counts = counts.to(trainer.device)
        offsets, units, _ = trainer.encode(counts)
        batches.append((offsets, units))

    rows = []
    for th in theta_hiddens:
        for to in theta_outputs:
            hidden_silent = hidden_volt = out_silent = tie = 0.0
            first_min, first_med, first_max, cells = cfg.t_max, 0.0, 0, 0
            for offsets, units in batches:
                t1, v1, f1, _n1, _ = trainer.ext.lif_fc_forward_csr(
                    offsets, units, trainer.hidden.weight_t(), th, cfg.leak_period,
                    cfg.leak_mode, 0.0, cfg.reset_mode, cfg.trace_leak_period, False)
                t2, v2, f2, _n2, _ = trainer.ext.lif_fc_forward_dense(
                    t1, trainer.output.weight_t(), to, cfg.leak_period, cfg.leak_mode,
                    0.0, cfg.reset_mode, cfg.trace_leak_period, False)
                hidden_silent += float((f1 >= cfg.t_max).to(torch.float32).mean().item())
                hidden_volt = max(hidden_volt, int(v1.max().item()) if v1.numel() else 0)
                out_silent += float((f2 >= cfg.t_max).to(torch.float32).mean().item())
                # 按 k_per_class 分派（K>1 时必须走类级判决，否则并列率与 min_t 都会失真）
                _pred, _dec, n_win, min_t = TCCRPTrainer.class_level_predict(
                    f2, cfg.n_out, cfg.k_per_class, cfg.t_max)
                tie += float((n_win > 1).to(torch.float32).mean().item())
                first_min = min(first_min, int(min_t.min().item()))
                first_max = max(first_max, int(min_t.max().item()))
                first_med += float(min_t.to(torch.float32).median().item())
                cells += 1
            n = max(1, cells)
            rows.append({
                "theta_hidden": th, "theta_output": to,
                "hidden_silent": hidden_silent / n, "hidden_volt_max": hidden_volt,
                "output_silent": out_silent / n, "output_tie": tie / n,
                "first_min": first_min, "first_median": first_med / n, "first_max": first_max,
            })
    return rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # 全局 RNG。注意：样本顺序由下面 make_image_loaders(seed=1701) 统一设定
    # （它内部会 torch.manual_seed(1701)），模型初始化走 TCCRPTrainer 自带的 Generator，
    # 因此本行现在不再影响任何已记录量，保留以维持调用顺序与原脚本一致。
    torch.manual_seed(args.seed)
    cfg = make_config(args)

    loaders = make_image_loaders(
        args.dataset, batch_size=args.batch, v_max=255,   # 始终用原始灰度；量化发生在编码阶段
        max_train=args.max_train, seed=1701)
    trainer = TCCRPTrainer(cfg)

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"TC-CRP  |  {args.dataset}  |  T={cfg.t_max}  v_max={cfg.v_max}  "
          f"结构 {cfg.n_in}-{cfg.n_hidden}-{cfg.n_out}")
    print(f"阈值 (hidden, output) = ({cfg.theta_hidden}, {cfg.theta_output})  "
          f"leak_period={cfg.leak_period}  mu_max={cfg.mu_max}  max_pairs={cfg.max_pairs}")
    print(f"目标时刻 (正确类, 错误类) = ({cfg.t_lo_eff}, {cfg.t_hi_eff})  "
          f"gain_delta={cfg.gain_delta}  gain_max={cfg.gain_max}")
    print(f"训练样本 = {args.max_train if args.max_train else '全量'}  轮数 = {args.epochs}")
    print("=" * 78)

    init_audit = trainer.audit()
    print(f"[G1] 初始化审计：{init_audit}")
    if not init_audit["ok"]:
        print("G1 失败：初始化就不满足守恒，停止。")
        return 1

    with torch.no_grad():
        if args.calibrate:
            rows = calibrate(trainer, loaders["train"], args.cal_thetas_h, args.cal_thetas_o)
            print(f"{'θ_h':>5} {'θ_o':>5} {'隐藏静默':>9} {'隐藏V峰':>8} {'输出静默':>9} "
                  f"{'并列':>7} {'首脉冲 min/中位/max':>22}")
            for r in rows:
                print(f"{r['theta_hidden']:>5} {r['theta_output']:>5} {r['hidden_silent']:>9.3f} "
                      f"{r['hidden_volt_max']:>8} {r['output_silent']:>9.3f} {r['output_tie']:>7.3f} "
                      f"{r['first_min']:>6}/{r['first_median']:>7.1f}/{r['first_max']:>6}")
            print("选参数的原则：隐藏层静默率不要接近 1（否则隐藏层不工作）；输出层静默率落在 "
                  "0.2–0.6、并列率越低越好（严格判决把并列算错）。")
            return 0

        history = []
        t_start = time.time()
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_stats = trainer.train_epoch(loaders["train"], max_batches=None)
            audit = trainer.audit()
            val_stats = trainer.evaluate(loaders["val"], max_batches=args.max_eval_batches)
            record = {"epoch": epoch, "train": train_stats, "val": val_stats,
                      "audit_ok": audit["ok"], "seconds": time.time() - t0}
            history.append(record)
            print(f"[epoch {epoch:>3}/{args.epochs}] "
                  f"train_acc={train_stats['train_acc']:.4f} "
                  f"val_acc={val_stats['acc']:.4f} "
                  f"val_早到argmax={val_stats['acc_early_argmax']:.4f} "
                  f"正确类首脉冲={val_stats['correct_first']:.1f} "
                  f"gap={val_stats['gap_mean']:.1f} "
                  f"silent={val_stats['silent_rate']:.3f} tie={val_stats['tie_rate']:.3f} "
                  f"div=({audit['hidden_div']:.3f},{audit['output_div']:.3f}) "
                  f"隐藏spread={train_stats['first_hidden_spread']:.0f} "
                  f"| 转移/批(out,hid)=({train_stats['applied_per_batch_out']:.1f},"
                  f"{train_stats['applied_per_batch_hid']:.1f}) "
                  f"隐藏首脉冲均值={train_stats['first_hidden_mean']:.1f} "
                  f"隐藏静默={train_stats['silent_hidden_rate']:.3f} "
                  f"| {record['seconds']:.1f}s")
            if args.probe_every and epoch % args.probe_every == 0:
                print(f"          投票非零数(out,hid)=({train_stats['vote_nonzero_out']},"
                      f"{train_stats['vote_nonzero_hid']})  "
                      f"无意见神经元/批(out,hid)=({train_stats['no_signal_out']:.1f},"
                      f"{train_stats['no_signal_hid']:.1f})")

        test_stats = trainer.evaluate(loaders["test"], max_batches=args.max_eval_batches)
        final_audit = trainer.audit()
        elapsed = time.time() - t_start

    print("-" * 78)
    print(f"[G4] 严格 TTFS 测试精度 = {test_stats['acc']:.4f}  "
          f"(静默 {test_stats['silent_rate']:.3f}，并列 {test_stats['tie_rate']:.3f}，"
          f"正确类首脉冲均值 {test_stats['correct_first']:.1f}，gap {test_stats['gap_mean']:.1f}")
    print(f"[诊断] 用 (首脉冲, 次脉冲) 词典序打破并列后的精度 = {test_stats['acc_lookahead']:.4f}"
          f"（严格口径 {test_stats['acc']:.4f}，并列率 {test_stats['tie_rate']:.3f}）")
    print(f"[§6.54] 早到得分 argmax 判决 = {test_stats['acc_early_argmax']:.4f}"
          f"（同一份权重；≺ 自指投票 + 时间竞争立场**均未改动**）")
    print(f"[G1] 最终审计：{final_audit}")
    print(f"总耗时 {elapsed:.1f}s（{elapsed / max(1, args.epochs):.1f}s / 轮）")

    result = {
        "tag": args.tag, "dataset": args.dataset, "seed": args.seed,
        "config": cfg.__dict__,
        "init_audit": init_audit, "final_audit": final_audit,
        "history": history, "test": test_stats, "elapsed_seconds": elapsed,
    }
    path = out_dir / f"seed_{args.seed}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
