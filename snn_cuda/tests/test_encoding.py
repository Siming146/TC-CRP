"""编码单元测试：速率（中点）编码、事件重标定、CSR 构造与其它模态编码。

需求里对图像编码给了具体例子：T=1024、像素值 v=2 时，把整数时间轴切成 [0,511] 与
[512,1023] 两份，取两份中点（向下取整）得到 **255 与 767**。本测试把这个例子钉死。

运行：bash tests/run_tests.sh tests/test_encoding.py
"""

from __future__ import annotations

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from snn_cuda.csr import dense_to_csr  # noqa: E402
from snn_cuda.encoding import (  # noqa: E402
    continuous_encode_to_csr,
    events_to_csr,
    midpoint_times,
    rate_encode_to_csr,
    retime_events,
    rgb_to_gray,
    to_grayscale_counts,
)

RESULTS: list[bool] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(ok)
    print(f"  [{' ok ' if ok else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))


def main() -> int:
    t_max = 1024

    # ---- 1) 需求给定的例子：v=2 -> 255 / 767 ----
    counts = torch.tensor([[2]], dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255)
    got = times[0, 0][valid[0, 0]].tolist()
    report("T=1024, v=2 -> [255, 767]", got == [255, 767], f"got={got}")

    counts = torch.tensor([[1]], dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255)
    got = times[0, 0][valid[0, 0]].tolist()
    report("T=1024, v=1 -> [511]", got == [511], f"got={got}")

    counts = torch.tensor([[0]], dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255)
    report("v=0 不发脉冲", int(valid.sum().item()) == 0)

    # ---- 2) 通用性质：脉冲数 = v，严格递增，落在 [0, T) ----
    generator = torch.Generator().manual_seed(42)
    counts = torch.randint(0, 256, (4, 8), generator=generator, dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255)
    ok_count = torch.equal(valid.sum(dim=-1), counts.to(torch.int64))
    picked = [times[b, f][valid[b, f]].tolist() for b in range(4) for f in range(8)]
    ok_range = all(0 <= t < t_max for row in picked for t in row)
    ok_inc = all(all(row[i] < row[i + 1] for i in range(len(row) - 1)) for row in picked)
    report("每线脉冲数恰为像素值", ok_count)
    report("时刻落在 [0, T) 且严格递增", ok_range and ok_inc)

    # v=255 时相邻脉冲间隔应当约为 T/255 ≈ 4
    counts = torch.full((1, 1), 255, dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255)
    row = times[0, 0].tolist()
    gaps = [row[i + 1] - row[i] for i in range(len(row) - 1)]
    report("v=255 时脉冲间隔约为 T/255", max(gaps) <= 5 and min(gaps) >= 3, f"gaps∈[{min(gaps)},{max(gaps)}]")

    # ---- 3) 对照公式（spike_rt 的 half_open）----
    counts = torch.tensor([[2]], dtype=torch.int32)
    times, valid = midpoint_times(counts, t_max, v_max=255, formula="half_open")
    got = times[0, 0][valid[0, 0]].tolist()
    report("对照公式 half_open -> [256, 768]", got == [256, 768], f"got={got}")

    # ---- 4) 事件重标定 ----
    raw = torch.tensor([0, 50, 100, 199, 200], dtype=torch.int64)
    timed = retime_events(raw, t_ref=200.0, t_max=1024)
    want = torch.tensor([0, 256, 512, 1018, 1023], dtype=torch.int32)
    report("事件重标定 t'=min(floor(t/t_ref*T), T-1)", torch.equal(timed, want),
           f"got={timed.tolist()}")
    report("重标定后落在 [0, T-1]", int(timed.min()) >= 0 and int(timed.max()) <= 1023)

    # ---- 5) 图像速率编码 -> CSR，与稠密展开一致 ----
    counts = torch.tensor([[1, 2, 0]], dtype=torch.int32)
    offsets, units = rate_encode_to_csr(counts, 64, v_max=8)
    report("CSR 事件总数 = 像素值之和", int(offsets[0, -1].item()) == 3,
           f"total={int(offsets[0, -1].item())}")
    # 每行的事件线号按时间分组：t=31 时第 0 条线，t=15/47 时第 1 条线（T=64: v=1->31, v=2->15,47）
    filled = []
    for b in range(1):
        off = offsets[b].tolist()
        for t in range(64):
            row = units[b, off[t]:off[t + 1]].tolist()
            if row:
                filled.append((t, row))
    report("CSR 时间桶放置正确", filled == [(15, [1]), (31, [0]), (47, [1])], f"got={filled}")

    # ---- 6) 任意实值模态的三种编码 ----
    values = torch.tensor([[0.0, 4.0, 8.0]], dtype=torch.float32)
    offsets, units = continuous_encode_to_csr(values, 256, mode="rate", v_max=8,
                                              value_range=(0.0, 8.0))
    report("continuous/rate：脉冲数 ∝ 强度", int(offsets[0, -1].item()) == 12,
           f"total={int(offsets[0, -1].item())}")
    offsets, units = continuous_encode_to_csr(values, 256, mode="latency", value_range=(0.0, 8.0))
    report("continuous/latency：非零特征各一个脉冲", int(offsets[0, -1].item()) == 2)
    offsets, units = continuous_encode_to_csr(torch.tensor([[0.0, 1.0, 1.0]]), 256, mode="binary")
    report("continuous/binary：非零即发放", int(offsets[0, -1].item()) == 2)

    # ---- 7) 事件三元组 -> CSR（含同桶重复）----
    b_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int64)
    t_idx = torch.tensor([5, 5, 9, 3], dtype=torch.int64)
    u_idx = torch.tensor([1, 1, 2, 0], dtype=torch.int64)
    offsets, units = events_to_csr(b_idx, t_idx, u_idx, 2, 16, 4)
    dense = torch.zeros(16, 2, 4, dtype=torch.int32)
    for b, t, u in zip(b_idx.tolist(), t_idx.tolist(), u_idx.tolist()):
        dense[t, b, u] += 1
    rebuilt_offsets, rebuilt_units = dense_to_csr(dense)
    report("事件三元组 -> CSR 与稠密一致",
           torch.equal(offsets, rebuilt_offsets) and torch.equal(units, rebuilt_units))

    # ---- 8) RGB 灰度化 ----
    rgb = torch.zeros(1, 3, 1, 1, dtype=torch.float32)
    rgb[0, 0, 0, 0], rgb[0, 1, 0, 0], rgb[0, 2, 0, 0] = 1.0, 0.0, 0.0
    gray = rgb_to_gray(rgb)
    report("Rec.601 红通道权重 0.299", abs(float(gray.item()) - 0.299) < 1e-6)
    counts = to_grayscale_counts(torch.full((2, 3, 2, 2), 0.5), v_max=255)
    report("灰度 0.5 -> 计数 128", int(counts[0, 0].item()) == 128)

    passed = sum(1 for item in RESULTS if item)
    print(f"\n{passed}/{len(RESULTS)} 项通过")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
