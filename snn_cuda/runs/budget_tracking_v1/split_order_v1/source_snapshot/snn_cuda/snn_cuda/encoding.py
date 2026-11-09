"""多模态脉冲编码：把不同模态的原始数据变成 CSR 事件表。

三种模态，三种“合理”的编码方式（都由统一的“事件三元组 -> CSR”内核完成）：

1. **纯 RGB / 灰度图像（像素 0–255）——速率编码（midpoint / 速率码）**
       v = 0        -> 不发脉冲
       v > 0        -> 把 [0, T) 等分成 v 份，在第 k 份的中点放一个脉冲：
                       t_k = floor( (2k + 1) · T / (2v) ),  k = 0 … v-1
   性质：脉冲数恰好等于像素值；v 越大时间上越密（信息写在“发了几个脉冲”里）。
   例：T=1024, v=2 -> t = 256, 768（正是 [0,512) 与 [512,1024) 的中点）。

2. **事件相机 / 听觉事件（稀疏时间戳）——时间重标定（retiming）**
       t' = min( floor( t / t_ref · T ), T - 1 )
   ``t_ref`` 取训练集最大时间戳，于是整段录制被线性铺满仿真窗口；**保留全部事件**
   （同一通道同一时间桶允许多个事件），不做首事件折叠，避免丢掉速率信息。

3. **其它模态（任意实值特征向量）——可选的三种编码**
       * ``rate``    ：线性缩放到 [0, v_max] 后用与图像相同的中点规则（推荐默认）；
       * ``latency`` ：单脉冲延迟编码，值越大发放越早 t = round((1 - norm)(T-1))，
                       适合“数值本身是待判别的强度”的连续特征；
       * ``binary``  ：非零即发放（成对发放时刻 t=0），适合已经二值化的特征。

所有编码都只使用 PyTorch 向量化算子，Python 侧不出现逐像素循环。
"""

from __future__ import annotations

import torch

V_MAX = 255


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
    """Rec.601 亮度：``0.299R + 0.587G + 0.114B``。``x`` 的倒数第三维必须是 3。"""
    if x.ndim < 3 or x.shape[-3] != 3:
        raise ValueError("期望 RGB 通道维（倒数第 3 维）大小为 3")
    red, green, blue = x.unbind(dim=-3)
    return 0.299 * red + 0.587 * green + 0.114 * blue


def to_grayscale_counts(x: torch.Tensor, v_max: int = V_MAX) -> torch.Tensor:
    """把图像张量变成 ``(B, F)`` 的整数脉冲计数（0..v_max）。

    支持输入：
        * ``(B, C, H, W)`` C=3 的 RGB（float 0–1 或 uint8 0–255）——自动灰度化；
        * ``(B, H, W)`` / ``(B, F)`` 灰度图（float 0–1 或 uint8）。
    """
    if v_max <= 0 or v_max > 255:
        raise ValueError("v_max 必须在 (0, 255] 内")
    if x.dtype == torch.uint8:
        gray = x.to(torch.float32) / 255.0
    else:
        gray = x.to(torch.float32)
        if gray.numel() and float(gray.max()) > 1.5:
            gray = gray / 255.0
    if gray.ndim == 4 and gray.shape[1] == 3:
        gray = rgb_to_gray(gray)
    elif gray.ndim == 4:
        gray = gray[:, 0]                       # 已是灰度但保留了通道维
    if gray.ndim == 3:
        gray = gray.reshape(gray.shape[0], -1)
    elif gray.ndim != 2:
        raise ValueError("图像张量必须是 (B,C,H,W)、(B,H,W) 或 (B,F)")
    return (gray.clamp(0.0, 1.0) * v_max).round().to(torch.int32)


def events_to_csr(
    batch_index: torch.Tensor,
    time_index: torch.Tensor,
    unit_index: torch.Tensor,
    n_batch: int,
    t_max: int,
    n_feat: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """事件三元组 ``(b, t, u)`` -> ``(offsets (B,T+1), units (B,S_max))``。

    同一条线在同一时间桶内可以出现多次（计数型），内核会把它们累加，因此不会丢信息。
    """
    device = time_index.device
    key = batch_index.to(torch.int64) * t_max + time_index.to(torch.int64)

    per_bucket = torch.bincount(key, minlength=n_batch * t_max).view(n_batch, t_max)
    offsets = torch.zeros(n_batch, t_max + 1, dtype=torch.int32, device=device)
    offsets[:, 1:] = per_bucket.cumsum(dim=1).to(torch.int32)

    order = torch.argsort(key, stable=True)
    key_sorted = key[order]
    b_sorted = batch_index[order]
    u_sorted = unit_index[order]

    rank = torch.arange(key_sorted.numel(), device=device, dtype=torch.int64)
    totals = offsets[:, -1].to(torch.int64)
    sample_prefix = torch.zeros_like(totals)
    sample_prefix[1:] = totals.cumsum(dim=0)[:-1]
    pos = rank - sample_prefix[b_sorted]

    s_max = int(totals.max().item()) if totals.numel() else 0
    units = torch.zeros(n_batch, s_max, dtype=torch.int32, device=device)
    if s_max > 0:
        units[b_sorted, pos] = u_sorted.to(torch.int32)
    return offsets, units


# ---------------------------------------------------------------------------
# 1) 图像：速率（中点）编码
# ---------------------------------------------------------------------------
def midpoint_times(counts: torch.Tensor, t_max: int, v_max: int = V_MAX,
                   formula: str = "integer_midpoint") -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ``(times, valid)``，形状 ``(B, F, v_max)``：第 k 个脉冲的时刻与有效性掩码。

    两种公式都实现“等分 v 份、每份中点发一个脉冲”，区别在端点归属：

    ``formula="integer_midpoint"``（默认，需求指定的版本）
        把**整数时间轴** ``[0, T-1]`` 等分成 v 份，第 k 份占整数区间
        ``[floor(kT/v), floor((k+1)T/v) - 1]``，脉冲落在该区间中点（向下取整）：
            ``t_k = floor( (floor(kT/v) + floor((k+1)T/v) - 1) / 2 )``
        T=1024、v=2 时两份是 ``[0,511]`` 与 ``[512,1023]``，中点即 **255 与 767**。

    ``formula="half_open"``（与 ``spike_rt`` 的编码一致，用于对照）
        把连续区间 ``[0, T)`` 等分 v 份后取每份中点：``t_k = floor((2k+1)T/(2v))``，
        T=1024、v=2 时得到 256 与 768。
    """
    if t_max <= 0:
        raise ValueError("t_max 必须为正")
    if formula not in {"integer_midpoint", "half_open"}:
        raise ValueError(f"未知的编码公式：{formula}")
    k = torch.arange(v_max, device=counts.device, dtype=torch.int64).view(1, 1, -1)
    counts64 = counts.to(torch.int64).clamp(min=1)
    denom = counts64.unsqueeze(-1)
    if formula == "integer_midpoint":
        low = (k * t_max) // denom                      # 本份第一个整数时间点
        high = ((k + 1) * t_max) // denom - 1            # 本份最后一个整数时间点
        high = torch.maximum(high, low)                  # v > T 时的退化保护
        times = (low + high) // 2                        # 中点向下取整
    else:
        times = ((2 * k + 1) * t_max) // (2 * denom)
    # 有效性用**原始**计数：v=0 的线一个脉冲都不发（denom 才需要 clamp 防除零）
    valid = k < counts.to(torch.int64).unsqueeze(-1)
    times = times.clamp_(0, t_max - 1)
    return times.to(torch.int32), valid


def rate_encode_to_csr(
    counts: torch.Tensor,
    t_max: int,
    v_max: int = V_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, F)`` 整数计数 -> CSR。每线脉冲数恰为计数值，脉冲落在等分区间中点。"""
    if bool((counts < 0).any()) or bool((counts > v_max).any()):
        raise ValueError(f"计数值必须落在 [0, {v_max}]")
    b_size, n_feat = counts.shape
    times, valid = midpoint_times(counts, t_max, v_max)
    b_idx, f_idx, k_idx = valid.nonzero(as_tuple=True)
    t_ev = times[b_idx, f_idx, k_idx]
    return events_to_csr(b_idx, t_ev, f_idx, b_size, t_max, n_feat)


def encode_images(x: torch.Tensor, t_max: int, v_max: int = V_MAX):
    """图像张量（RGB 或灰度）-> CSR，一步到位（灰度化 + 速率编码）。"""
    counts = to_grayscale_counts(x, v_max=v_max)
    return rate_encode_to_csr(counts, t_max, v_max)

def quantized_latency_times(
    counts: torch.Tensor,
    t_max: int,
    n_levels: int = 256,
    bright_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把灰度值量化成 ``n_levels`` 个级别，每个像素**只发一个**脉冲。

    这是"把 [0, T) 等分成 v 份、在第 k 份的中点发一个脉冲"的字面实现：份号 k 由像素值
    决定，因此 v 就是量化级别数。``T=1024, n_levels=2`` 时两个级别落在 255 与 767；
    ``n_levels=256`` 时各级别的中点均匀铺满 [1, 1021]，于是**首脉冲时刻直接携带灰度**。

    ``bright_first=True`` 让亮的像素分到更早的份（越亮越早发），与时间编码的直觉一致。

    返回 ``(times, valid)``，形状同为 ``(B, F)``；灰度为 0 的线 ``valid=False``（不发脉冲）。
    """
    if n_levels < 2:
        raise ValueError("n_levels 至少为 2")
    norm = counts.to(torch.float32).clamp(0.0, 255.0) / 255.0
    level = (norm * (n_levels - 1)).round().to(torch.int64)          # 0 .. n_levels-1
    seg = (n_levels - 1) - level if bright_first else level
    low = (seg * t_max) // n_levels
    high = ((seg + 1) * t_max) // n_levels - 1
    high = torch.maximum(high, low)
    times = ((low + high) // 2).clamp_(0, t_max - 1).to(torch.int32)
    return times, counts > 0


def quantized_latency_to_csr(
    counts: torch.Tensor,
    t_max: int,
    n_levels: int = 256,
    bright_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, F)`` 灰度计数 -> CSR（每个像素一个脉冲，发放时刻由灰度级别决定）。"""
    times, valid = quantized_latency_times(counts, t_max, n_levels, bright_first)
    b_size, n_feat = counts.shape
    b_idx, f_idx = valid.nonzero(as_tuple=True)
    return events_to_csr(b_idx, times[b_idx, f_idx], f_idx, b_size, t_max, n_feat)


def quantized_latency_first(
    counts: torch.Tensor,
    t_max: int,
    n_levels: int = 256,
    bright_first: bool = True,
) -> torch.Tensor:
    """``(B, F)`` 灰度计数 -> 每条输入线的首脉冲时刻（没有脉冲的线记为 ``t_max``）。"""
    times, valid = quantized_latency_times(counts, t_max, n_levels, bright_first)
    first = torch.full(counts.shape, t_max, dtype=torch.int32, device=counts.device)
    first[valid] = times[valid]
    return first

# ---------------------------------------------------------------------------
# 2) 事件模态：时间重标定
# ---------------------------------------------------------------------------
def retime_events(times: torch.Tensor, t_ref: float, t_max: int) -> torch.Tensor:
    """``t' = min(floor(t / t_ref · T), T-1)``；保留全部事件（不做首事件折叠）。"""
    if t_ref <= 0:
        raise ValueError("t_ref 必须为正")
    scaled = torch.floor(times.to(torch.float64) / float(t_ref) * t_max).to(torch.int64)
    return scaled.clamp_(0, t_max - 1).to(torch.int32)


def encode_events_batch(
    batch_times: list[torch.Tensor],
    batch_units: list[torch.Tensor],
    t_ref: float,
    t_max: int,
    n_channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """变长事件样本列表 -> CSR。每个样本先重标定，再整体构造事件三元组。"""
    device = batch_times[0].device if batch_times else torch.device("cpu")
    all_b, all_t, all_u = [], [], []
    for b, (times, units) in enumerate(zip(batch_times, batch_units)):
        rescaled = retime_events(times.to(device), t_ref, t_max)
        all_b.append(torch.full_like(rescaled, b, dtype=torch.int64))
        all_t.append(rescaled.to(torch.int64))
        all_u.append(units.to(device).to(torch.int64))
    if not all_b:
        zeros = torch.zeros(len(batch_times), t_max + 1, dtype=torch.int32, device=device)
        return zeros, torch.zeros(len(batch_times), 0, dtype=torch.int32, device=device)
    return events_to_csr(
        torch.cat(all_b), torch.cat(all_t), torch.cat(all_u),
        len(batch_times), t_max, n_channels,
    )


# ---------------------------------------------------------------------------
# 3) 其它模态：连续/二值特征向量
# ---------------------------------------------------------------------------
def continuous_encode_to_csr(
    values: torch.Tensor,
    t_max: int,
    *,
    mode: str = "rate",
    v_max: int = V_MAX,
    value_range: tuple[float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """任意实值特征 ``(B, F)`` -> CSR。

    mode="rate"    : 线性缩放到 [0, v_max] 后按中点规则发放（脉冲数编码强度）；
    mode="latency" : 每个特征只发一个脉冲，值越大越早 t = round((1-norm)·(T-1))；
    mode="binary"  : 非零即发放一个脉冲（t=0）。
    """
    if values.ndim != 2:
        raise ValueError("values 必须是 (B, F)")
    b_size, n_feat = values.shape
    lo, hi = value_range if value_range is not None else (
        float(values.min().item()), float(values.max().item()))
    if hi <= lo:
        hi = lo + 1.0
    norm = ((values.to(torch.float32) - lo) / (hi - lo)).clamp(0.0, 1.0)

    if mode == "rate":
        counts = (norm * v_max).round().to(torch.int32)
        return rate_encode_to_csr(counts, t_max, v_max)

    if mode == "latency":
        times = ((1.0 - norm) * (t_max - 1)).round().to(torch.int64)
        active = norm > 0
        b_idx, f_idx = active.nonzero(as_tuple=True)
        t_ev = times[b_idx, f_idx]
        return events_to_csr(b_idx, t_ev, f_idx, b_size, t_max, n_feat)

    if mode == "binary":
        active = values.to(torch.float32) != 0
        b_idx, f_idx = active.nonzero(as_tuple=True)
        t_ev = torch.zeros_like(f_idx)
        return events_to_csr(b_idx, t_ev, f_idx, b_size, t_max, n_feat)

    raise ValueError(f"未知的连续编码模式：{mode}")


def encode_batch(x, t_max: int, *, modality: str, v_max: int = V_MAX, **kwargs):
    """统一编码入口：``modality ∈ {"image", "event", "continuous"}``。"""
    if modality == "image":
        return encode_images(x, t_max, v_max=v_max)
    if modality == "event":
        times, units, t_ref, n_channels = x
        return encode_events_batch(times, units, t_ref, t_max, n_channels)
    if modality == "continuous":
        return continuous_encode_to_csr(x, t_max, v_max=v_max, **kwargs)
    raise ValueError(f"未知模态：{modality}")


def counts_to_dense_tape(
    counts: torch.Tensor,
    t_max: int,
    v_max: int = V_MAX,
    height: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """``(B, F)`` 整数计数 -> 稠密二值磁带 ``(T, B, F)``（可选 reshape 成图像网格）。

    与内核使用的 CSR 表示等价，只是把“哪些线在第 t 步发放”写成 0/1 的稠密张量，
    便于卷积路径按空间网格索引。因为在 ``T ≥ v_max`` 时同一条线在同一时间桶至多发放
    一次，所以这张磁带天然是 0/1 的。
    """
    times, valid = midpoint_times(counts, t_max, v_max)
    b_size, n_feat = counts.shape
    b_idx, f_idx, k_idx = valid.nonzero(as_tuple=True)
    tape = torch.zeros(t_max, b_size, n_feat, dtype=torch.int32, device=counts.device)
    if b_idx.numel():
        tape[times[b_idx, f_idx, k_idx].long(), b_idx, f_idx] = 1
    if height is not None and width is not None:
        tape = tape.view(t_max, b_size, height, width)
    return tape
