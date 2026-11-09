"""CSR（压缩稀疏行）事件表与稠密脉冲轨迹之间的转换工具。

CUDA 内核使用 CSR 表示“每个样本、每个时间桶发生了哪些输入线的事件”：

    offsets : (B, T+1) int32   第 b 个样本在时间桶 t 的事件区间为 [offsets[b,t], offsets[b,t+1])
    units   : (B, S)   int32   事件对应的输入线号，按时间桶分组存放

这些函数全部使用 PyTorch 向量化算子实现，不含 Python 逐元素循环。
"""

from __future__ import annotations

import torch


def dense_to_csr(spikes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """稠密 ``(T, B, F)`` 非负整数轨迹 -> ``(offsets, units)``。

    同一时间桶内**同一条线可以有多个事件**（计数型输入，例如某一时间步收到 k 个
    脉冲），此时该线号会在 ``units`` 中重复出现 k 次，因此电流仍是 ``k * mu``，
    与稠密路径逐位一致。
    """
    if spikes.ndim != 3:
        raise ValueError("spikes 必须是 (T, B, F)")
    time_steps, batch, n_feat = spikes.shape
    device = spikes.device

    hit = spikes > 0
    # 注意：per_step 统计的是“事件总数”（计数和），不是“非零单元个数”。
    # 计数型输入下同一单元的 k 个脉冲会展开成 k 个事件，若按非零单元计数会漏算。
    per_step = spikes.sum(dim=2).to(torch.int32)                    # (T, B)
    offsets = torch.zeros(batch, time_steps + 1, dtype=torch.int32, device=device)
    offsets[:, 1:] = per_step.t().cumsum(dim=1).to(torch.int32)

    t_idx, b_idx, f_idx = hit.nonzero(as_tuple=True)
    if t_idx.numel() == 0:
        return offsets, torch.zeros(batch, 0, dtype=torch.int32, device=device)

    # 把计数值 >1 的单元展开成重复事件（repeat_interleave 是纯 GPU 算子）
    multiplicities = spikes[t_idx, b_idx, f_idx].to(torch.int64)
    rep = torch.repeat_interleave(torch.arange(t_idx.numel(), device=device), multiplicities)
    t_ev, b_ev, f_ev = t_idx[rep], b_idx[rep], f_idx[rep]

    # 先按样本、再按时间桶稳定排序，保证同一时间桶的事件在 units 中连续
    key = b_ev.to(torch.int64) * time_steps + t_ev.to(torch.int64)
    order = torch.argsort(key, stable=True)
    t_ev, b_ev, f_ev = t_ev[order], b_ev[order], f_ev[order]

    rank = torch.arange(t_ev.numel(), device=device, dtype=torch.int64)
    # units 的第 b 行只装样本 b 的事件，因此组内偏移要把“前面样本的事件总数”扣掉。
    totals = offsets[:, -1].to(torch.int64)                     # (B,) 每个样本的事件总数
    sample_prefix = torch.zeros_like(totals)
    sample_prefix[1:] = totals.cumsum(dim=0)[:-1]               # exclusive prefix
    pos = rank - sample_prefix[b_ev]
    s_max = int(per_step.sum(dim=0).max().item())
    units = torch.zeros(batch, s_max, dtype=torch.int32, device=device)
    units[b_ev, pos] = f_ev.to(torch.int32)
    return offsets, units


def csr_to_dense(offsets: torch.Tensor, units: torch.Tensor, n_feat: int) -> torch.Tensor:
    """``(offsets, units)`` -> 稠密 ``(T, B, F)`` **计数型**轨迹（内核/测试用）。"""
    batch, time_steps_p1 = offsets.shape
    time_steps = time_steps_p1 - 1
    out = torch.zeros(time_steps, batch, n_feat, dtype=torch.int32, device=units.device)
    for b in range(batch):                      # 仅用于测试与调试的小规模转换
        off = offsets[b].tolist()
        for t in range(time_steps):
            row = units[b, off[t]:off[t + 1]]
            if row.numel():
                out[t, b].index_add_(0, row.long(), torch.ones_like(row, dtype=torch.int32))
    return out


def dense_counts_to_csr_sparse(spikes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """与 :func:`dense_to_csr` 相同，但仅在需要时返回（保留命名以表达意图）。"""
    return dense_to_csr(spikes)
