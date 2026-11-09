"""把隐藏层脉冲表转成 CSR 事件表，用**真实内核**评估输出层——先验证与原前向逐位一致。

为什么这样做
------------
搜索「最早越阈仲裁」的上界需要**成千上万次**前向评估。原路（`lif_bio_forward_dense`）
要按 (T, B, n_out, n_in) 做密集循环；而隐藏层脉冲是**稀疏**的，
`lif_bio_forward_csr` 的代价是 `事件数 × n_out`，快几个数量级。

两者必须**逐位等价**，否则搜索结论不可信。本脚本先做这个等价性验证：
同一份隐藏脉冲表，分别走 `lif_bio_forward_dense`（原路）与
「转 CSR + `lif_bio_forward_csr`」（快路），比对输出层 `first` 数组。

CSR 格式（读 `csrc/lif_bio.cu` 得到）
------------------------------------
  * `offsets` : (batch, T+1) int32，第 b 行是**分桶累计计数**，
    ``offsets[b][t]..offsets[b][t+1]`` 给出第 t 步的事件在 `units` 中的区间；
  * `units`   : (batch, s_max) int32，按时间桶顺序排列的**输入线号**。

隐藏层脉冲表 ``t1`` 形状 (T, B, n_hidden)，取值 0/1。转置成 (B, T, N) 后
``nonzero()`` 按行主序返回，天然按 (b, t, j) 排好序，直接可用。

用法：
    python -m snn_cuda.experiments.csr_equiv --n_hidden 1024 --max_test 512
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg
from snn_cuda.tccrp import TCCRPTrainer


def tape_to_csr(tape: torch.Tensor, n_steps: int):
    """(T, B, N) 的 0/1 脉冲表 → (offsets (B,T+1), units (B,s_max), s_max)。

    **必须用仓库自带的 `encoding.events_to_csr`**：它的 ``pos`` 是**样本内**序号
    （``rank - sample_prefix[b]``），而不是桶内序号。两者在第一个桶之后就会分岔，
    用错会把事件写到错误的行号上——本脚本第一版正是踩了这个坑（offsets 一致但 units 错位）。
    """
    import snn_cuda.encoding as enc

    fire = tape.permute(1, 0, 2).contiguous()               # (B, T, N)
    B, T, N = fire.shape
    nz = fire.nonzero()                                     # (E, 3) = (b, t, j)，按 (b,t,j) 有序
    offsets, units = enc.events_to_csr(
        nz[:, 0], nz[:, 1], nz[:, 2], B, T, N) if nz.numel() else (
            torch.zeros(B, T + 1, dtype=torch.int32, device=fire.device),
            torch.zeros(B, 1, dtype=torch.int32, device=fire.device))
    return offsets, units, int(units.shape[1])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CSR 快路与 dense 原路的等价性验证")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--max_test", type=int, default=512)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/csr_equiv.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    cfg = build_cfg(args, args.n_hidden)
    tr = TCCRPTrainer(cfg)

    x, y = next(iter(loaders["test"]))
    x = x[:args.batch].to(tr.device)
    y = y[:args.batch]
    off_in, un_in, _ = tr.encode(x)
    t0 = time.time()
    tape, _v, _f, _n = tr.ext.lif_bio_forward_csr(
        off_in, un_in, tr.hidden.weight_t(), tr.theta_hidden_vec,
        cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    t_hid = time.time() - t0

    # 原路：dense 内核（与 trainer._output_forward 完全相同的调用）
    t0 = time.time()
    _t2, _v2, f_dense, _n2 = tr.ext.lif_bio_forward_dense(
        tape, tr.output.weight_t(), tr.theta_output_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    t_dense = time.time() - t0

    # 快路：隐藏脉冲 → CSR → csr 内核
    t0 = time.time()
    off, un, s_max = tape_to_csr(tape, cfg.t_max)
    t_csr_conv = time.time() - t0
    t0 = time.time()
    _t3, _v3, f_csr, _n3 = tr.ext.lif_bio_forward_csr(
        off, un, tr.output.weight_t(), tr.theta_output_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
    t_csr = time.time() - t0

    same = bool(torch.equal(f_dense.to(torch.int32), f_csr.to(torch.int32)))
    diff = int((f_dense.to(torch.int32) != f_csr.to(torch.int32)).sum())
    ev = int(off[:, -1].sum().item())
    print(f"隐藏脉冲表 {tuple(tape.shape)}  脉冲总数={int(tape.sum().item())}"
          f"  每样本 {tape.sum().item()/x.shape[0]:.0f} 个")
    print(f"CSR: offsets {tuple(off.shape)}  units {tuple(un.shape)}  s_max={s_max}"
          f"  事件总数={ev}")
    print(f"\n输出层 first 数组：")
    print(f"  原路 dense : {f_dense.flatten()[:10].tolist()}")
    print(f"  快路 csr   : {f_csr.flatten()[:10].tolist()}")
    print(f"  **逐位一致 : {same}**（不同元素 {diff}）")
    print(f"\n耗时：隐藏前向 {t_hid*1e3:.0f} ms | dense 输出 {t_dense*1e3:.0f} ms | "
          f"转 CSR {t_csr_conv*1e3:.0f} ms | csr 输出 {t_csr*1e3:.0f} ms")
    print(f"  → 输出层评估加速 {t_dense/max(t_csr,1e-9):.1f}×")

    rows = {"same": same, "n_diff": diff, "events": ev, "s_max": s_max,
            "t_hidden_ms": t_hid * 1e3, "t_dense_ms": t_dense * 1e3,
            "t_csr_conv_ms": t_csr_conv * 1e3, "t_csr_ms": t_csr * 1e3,
            "speedup": t_dense / max(t_csr, 1e-9),
            "spikes_per_sample": float(tape.sum().item() / x.shape[0])}
    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), **rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
