"""TC-CRP：守恒受体池下的时间竞争学习（Temporal Competition under a Conserved Receptor Pool）。

这份实现对应方案文档 ``tc_crp.md``，是"第五代"学习机制。它与 RFC/此前几代的关键区别
只有一条，但影响全局：

    权重是**带符号整数**，并且每个神经元的输入权重之和恒为 **0**；
    学习不做任何"增减"，只做**成对的单位转移**（某条突触 -1、另一条 +1）。

为什么这条约束重要（结构性理由）
--------------------------------------------------------------------------
设神经元 i 的电流 I_i(t) = sum_j mu[i][j] * x_j(t)。因为 sum_j mu[i][j] = 0，

    I_i(t) = sum_j mu[i][j] * ( x_j(t) - mean_j x(t) )

也就是说这个神经元只看输入的"相对模式"，对输入整体一起变亮或一起变暗（共模）完全
不敏感。此前的诊断发现隐藏层活动与输入均值的余弦高达 0.994，网络被共模淹没；零和
约束正是它的结构性解药，同时它也从结构上禁止了"权重总量被整体推大或推小"这种塌陷
（此前的四代机制全部死于此）。

与后续步骤的边界
--------------------------------------------------------------------------
* 前向完全复用既有 CUDA 内核（``csrc/lif_fc.cu``）：权重张量的 dtype 仍是 int32，
  内核的整数累加天然支持负权重，因此**不需要修改前向内核**；Python 侧仍然没有任何
  逐时间步、逐样本的循环。
* 学习全部在 ``csrc/tccrp.cu`` 的两个内核里完成：投票聚合（vote）与守恒转移（transfer）。
  本文件只负责数据准备、阈值/超参、以及"每轮结束后检查守恒不变式"这类机械审计。

时间与编码约定
--------------------------------------------------------------------------
* 输入图像按"中点式速率编码"变成 CSR 事件表：像素值 v 表示在 [0, T) 的 v 个等分区间
  的中点各发一个脉冲（``T=1024, v=2`` 得到 255 与 767）。每条输入线的**首脉冲时刻**
  就是因果划分（放电前活跃 / 放电后活跃）的依据。
* 神经元每样本最多发一个脉冲是有意义的输出（strict TTFS 判决），但实现上并不禁止后续
  脉冲；判决只看首脉冲，因此"静默"与"并列"都算错。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import encoding
from .ext import get_ext


# ---------------------------------------------------------------------------
# 编码辅助
# ---------------------------------------------------------------------------
def input_first_times(counts: torch.Tensor, t_max: int, v_max: int) -> torch.Tensor:
    """返回每条输入线的首脉冲时刻 ``(B, F)``；没有脉冲的线记为 ``t_max``。

    在"中点式速率编码"下，像素值 v>0 的线一定在第 0 份的中点发出第一个脉冲，所以首
    脉冲时刻可以直接从编码公式读出，不需要扫描时间轴。
    """
    times, valid = encoding.midpoint_times(counts, t_max, v_max)
    first = torch.full(counts.shape, t_max, dtype=torch.int32, device=counts.device)
    if v_max >= 1:
        has_spike = valid[:, :, 0]
        first[has_spike] = times[:, :, 0][has_spike]
    return first


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class TCCRPConfig:
    """一整套 TC-CRP 超参。字段名与 CUDA 内核参数一一对应。"""

    n_in: int = 784
    n_hidden: int = 256
    n_out: int = 10
    k_per_class: int = 1              # 输出层每类几个神经元；神经元按「类外层」排列（第 i 个属于类 i//k）；
                                      # 训练规则不变，只是「正确类神经元」的判据从 i == c 变成 i/k == c。
                                      # 每类多个代表补的是输出层的信息宽度——单标量聚合下 10 个神经元最多到 0.62。

    # ---- 时间与编码 ----
    t_max: int = 1024               # 仿真时间步（"长时间步模拟"的 T）
    encode_mode: str = "quantized_latency"   # quantized_latency（值->时刻）或 rate_midpoint（值->脉冲数）
    n_levels: int = 256             # quantized_latency 的量化级别数；256 级即灰度原值
    bright_first: bool = True       # True = 越亮越早发；False = 越亮越晚发
    v_max: int = 255                # 仅 rate_midpoint 用：每个像素最多发几个脉冲
    freeze_hidden: bool = False     # 对照实验：True 时冻结隐藏层，只训练输出层
    theta_spread: int = 8           # 输出层逐神经元阈值的抖动幅度（0 = 关闭）；bio 模型下零成本
    v_th_hidden: int = 16           # 隐藏层阈值（1/16 mV 单位）；两层电流量级不同，需分别标定
    hidden_theta_spread: int = 0    # 隐藏层逐神经元阈值抖动；实测**有害**（0.5277 -> 0.4908/0.4119），默认关闭
    stagger_levels: int = 1         # 隐藏层通道分档错位（1 = 关闭）；把送进输出层的电流时间形状打散
    stagger_step: int = 16          # 相邻档之间的错位步数
    n_hidden2: int = 0              # 第二隐藏层宽度（0 = 不启用）；恒冻结，只用来堆叠随机时间特征
    local_window: int = 0           # 隐藏层局部感受野半径（0 = 全连接）；探针：随机特征是否需要空间结构
    support_fixed: bool = True      # 隐藏层“负责类别”是否固定（True 切断 support 与输出层权重之间的正反馈）
    support_noise_permille: int = 0 # 以千分比把“负责类别”随机化的比例（E3 投票鲁棒性实验；0 = 关闭）

    # ---- 神经元模型 ----
    # 只剩一种："bio" = 参考 Shiu 等 2024 的生物物理 LIF（膜电位朝 V_rest+g 指数衰减、
    # 电导以 tau 衰减、发放时 g += w 并进入不应期）。
    # 旧的 "leak"（整数周期泄漏）已删除：它在隐藏层实测把并列率推到 0.58–0.98、首脉冲全挤在
    # t≈54（results.md §6.5），在输出层遇到宽输入时直接退化为"靠最早几条线越阈"。
    # 它没有任何一次准确率有效的实验记录（155 个 run 全部是 bio），因此不作为对照保留。
    # 字段仍保留以便读取历史 JSON 里的 config，但只接受 "bio"。
    neuron_model: str = "bio"
    v_th: int = 112                 # 阈值（1/16 mV 单位）：论文 (V_th - V_rest) = 7 mV -> 112
    tau_ticks: int = 200            # 突触衰减时间常数（步）：论文 tau = 5 ms（1 步 = 1 ms）。
                                    # 直接照搬会让我们的隐藏层全静默——论文的输入是 100 Hz Poisson 突触流，
                                    # 我们的是“每条输入线一个脉冲”，瞬时注入密度低得多。放慢衰减让积分跨越多步
                                    # 之后，达标时刻就重新由“输入模式何时累积够”决定（见 docs/results.md）。
    tmbr_ticks: int = 20            # 膜时间常数（步）：论文 T_mbr = R_mbr * C_mbr = 20 ms
    refract_ticks: int = 2          # 不应期（步）：论文 T_refractory = 2.2 ms

    # ---- 神经元动力学 ----
    # 说明：以下字段中 theta_hidden / theta_output / leak_period / leak_mode / reset_mode
    # 原本供旧的"整数周期泄漏"内核（lif_fc_*）使用；该模型已删除（见 neuron_model 的注释），
    # 这几个字段现在**没有任何读取点**，仅为读取历史 JSON 里的 config 而保留。
    # 当前生效的阈值是 v_th / v_th_hidden（bio 内核，单位 1/16 mV），硬重置固定为 V <- 0。
    theta_hidden: int = 32          # [遗留·无读取点] 旧隐藏层阈值
    theta_output: int = 8           # [遗留·无读取点] 旧输出层阈值
    leak_period: int = 4            # [遗留·无读取点] 旧整数周期泄漏
    leak_mode: int = 0              # [遗留·无读取点] 0 = integer_periodic, 1 = float_exp
    reset_mode: int = 0             # [遗留·无读取点] 0 = hard, 1 = subtract_theta
    trace_leak_period: int = 4      # [遗留·无读取点] 资格迹泄漏周期（本机制不使用资格迹）

    # ---- 守恒权重 ----
    mu_max: int = 8                 # 每条正权重的幅度基准上界；每行权重和恒为 0
    neg_per_row: int = 0            # 每行负权重的条数（抑制配线预算）；0 表示用旧的成对法（n_in//2 条）
    # ---- 转移模式：守恒版 or SCB（按概率独立生灭）----
    transfer_mode: str = "conserved"   # "conserved"：成对守恒转移；"scb"：独立生灭
    scb_gamma_plus: float = 4.0        # 建立概率 Sigmoid 的偏置（决定平衡水平）
    scb_gamma_minus: float = 4.0       # 清除概率 Sigmoid 的偏置
    scb_tau_plus: float = 1.0          # 建立曲线的陡度（决定分布宽度）
    scb_tau_minus: float = 1.0         # 清除曲线的陡度
    scb_k: int = 1                     # 每次参与增强 / 清除的候选连接条数
    scb_n_max: int = 24                # 单连接突触数量的硬上界（仅防溢出）
    # ---- 其它稳定化候选（见 docs/results.md 6.26）----
    stab_lambda: float = 3e-4          # 乘性泄漏率：每个突触按 lambda*|w| 的概率减 1
    stab_target: float = 1568.0        # 归一化目标：把每行（或每个分支）的 |w| 之和缩放到它
    stab_budget: float = 0.0           # 预算投影阈值；0 表示不限
    stab_capture: int = 1              # 标记捕获：每行每 batch 允许的增强总量
    stab_branches: int = 8             # 分支归一化把输入线分成几组
    # ---- 读出方式（见 docs/results.md 6.19）----
    readout_mode: str = "first_spike"  # "first_spike"：越阈首事件；"bipolar_latency"：双极性到时
    bipolar_cap: float = 128.0         # 幅度 -> 时刻的线性映射上限（1/16 mV 单位）
    bipolar_topk: int = 0              # 每样本只编码幅度最大的 k 条线；0 表示全部编码
    sub_threshold: float = 0.0         # 亚阈值补充脉冲的阈值（占 v_th_hidden 的比例）；0 表示关闭
    sub_late_start: float = 0.5        # 补充脉冲允许出现的最早位置（占窗口比例）
    max_pairs: int = 1              # 每个神经元每个 batch 最多搬动多少对（1 = 最保守）
    # 输出层分级转移的时间常数（k = clamp(ceil(gap/Δ), 1, gain_max)）。
    # 256 而不是 16：Δ=16 时 clamp 上限只覆盖 gap∈[0,48]，而实测 gap 动辄数百步，
    # 导致 81% 的样本封顶、batch 内 max 聚合后 gain 恒为常数，分级彻底退化。
    # Δ 应落在 gap 分布的高分位——实测 Δ=256 让 k 取到 [1,3]、饱和率 1.2%（§6.42.5）。
    gain_delta: int = 256
    gain_max: int = 4               # 分级上限
    # 是否把分级转移量接到转移算子上（`tc_crp.md` §5.3 的设计）。
    # False = 旧行为：每次固定搬 max_pairs 对，k 只缩放票数幅度（不影响搬动对数）。
    # True  = 按 gap 分级：搬动对数 = min(本 batch 内该神经元的最大 k, max_pairs)。
    # 默认 True：实测（全量 15 轮 5 种子、严格 TTFS K=1）分级 Δ=256 得 0.6149，
    # 优于常量 max_pairs=4 的 0.5903，且搬动对数少 28%（§6.42.2）。
    # **既有结果的可复现性不受影响**：`runs/` 里的 config 都记录了当时的取值。
    # 注意：开启后 max_pairs 的含义从"固定值"变成"上限"，须 >= gain_max 才有分级空间。
    use_graded_transfer: bool = True

    # ---- 目标时刻 ----
    t_lo: int | None = None         # 正确类的目标时刻；None -> t_max // 8
    t_hi: int | None = None         # 错误类的目标时刻；None -> t_max // 2

    # ---- 其它 ----
    seed: int = 2026                # 全流程唯一随机种子
    device: str = "cuda"

    @property
    def t_lo_eff(self) -> int:
        return int(self.t_lo) if self.t_lo is not None else max(1, self.t_max // 8)

    @property
    def t_hi_eff(self) -> int:
        return int(self.t_hi) if self.t_hi is not None else max(2, self.t_max // 2)


# ---------------------------------------------------------------------------
# 守恒整数权重层
# ---------------------------------------------------------------------------
class ConservedIntegerLayer:
    """一个"每行权重和恒为零"的带符号整数权重层，形状 ``(n_out, n_in)``。

    行 = 本层的一个神经元，列 = 它的一条输入线。零和约束的含义是：这个神经元的突触
    预算总量固定，学习只能决定预算分配给哪些输入线。
    """

    def __init__(self, n_out: int, n_in: int, mu_max: int, generator: torch.Generator,
                 device: torch.device | str, local_window: int = 0, n_neg: int = 0):
        self.local_window = int(local_window)
        self.n_out = int(n_out)
        self.n_in = int(n_in)
        self.n_neg = int(n_neg)
        # 少数抑制配线时，每条负权重的幅度是正权重的 k 倍（k = n_in/n_neg - 1），
        # 实际权重上界要按 k 放大；守恒转移与审计都使用这个放大后的上界。
        self.mu_max_base = int(mu_max)
        self.neg_scale = (n_in // self.n_neg - 1) if 0 < self.n_neg <= n_in // 2 else 1
        self.mu_max = self.mu_max_base * self.neg_scale
        self.mu = self._init_conserved(generator, device)
        self._w_t: torch.Tensor | None = None

    # -- 初始化 ------------------------------------------------------------
    def _init_conserved(self, generator: torch.Generator, device) -> torch.Tensor:
        """零和且非零的随机初始化。

        做法是**成对构造**：把每行的列随机配对，给每一对抽一个非零整数 a，令其中一个
        等于 +a、另一个等于 -a。这样每一对的和恰为 0，因此整行和恒为 0；同时 |a| 不
        超过 mu_max，所以上下界天然满足。配对是随机排列，所以各列的边缘分布彼此相同。

        直接"随机取整数再整体减去行均值"的做法会残留一个 ~sqrt(F) 量级的余数，需要
        几百次单位修正才能凑平，这里用配对法一步到位。
        """
        n_out, n_in = self.n_out, self.n_in
        mu_max = self.mu_max_base          # 抽幅度用基准上界；实际权重上界见 self.mu_max
        if mu_max < 1:
            raise ValueError("mu_max 必须 >= 1")
        perm = torch.rand((n_out, n_in), generator=generator, device=device).argsort(dim=1)
        # 空间局部性选项：每行只在一个随机中心附近的窗口内建立突触，窗口外权重恒为 0。
        # 这是"随机特征是否需要空间结构"的探针：卷积相对全连接的核心优势之一就是局部感受野，
        # 如果连局部性都换不来判别力提升，那么完整卷积路径的预期收益也很低。
        window = int(getattr(self, "local_window", 0))
        if 0 < window < n_in:
            w = max(1, window)
            centers = torch.randint(0, n_in, (n_out,), generator=generator, device=device)
            cols = torch.arange(n_in, device=device).view(1, -1)
            dist = (cols - centers.view(-1, 1)).abs()
            dist = torch.minimum(dist, n_in - dist)            # 环形距离，避免边界偏好
            support = torch.argsort(dist, dim=1)[:, :2 * w]    # 每行的支撑列（最近的 2w 列）
            magnitude = torch.randint(1, mu_max + 1, (n_out, w), generator=generator,
                                      device=device, dtype=torch.int32)
            sign = torch.where(
                torch.rand((n_out, w), generator=generator, device=device) < 0.5,
                torch.tensor(-1, dtype=torch.int32, device=device),
                torch.tensor(1, dtype=torch.int32, device=device),
            )
            a = magnitude * sign
            mu = torch.zeros((n_out, n_in), dtype=torch.int32, device=device)
            mu.scatter_(1, support[:, :w], a)                  # 前 w 列 +a
            mu.scatter_(1, support[:, w:], -a)                 # 后 w 列 -a，行和恒为 0
            return mu

        n_neg = int(self.n_neg)
        if n_neg > 0:
            # 少数抑制配线：每条负权重配 k 条正权重，负权重取 -a*k、正权重取 +a，
            # 于是每行的正负总量仍然相等、行和严格为 0，但负权重的**条数**只占 1/(k+1)。
            # 这样做同时带来两件事：抑制的接线数降到生物更合理的量级，以及
            # 「亮像素命中私有负权重」的概率下降，静默率随之下降（见 probe_neg_budget.py）。
            # 这里复用上面已经抽好的 perm，使不同 neg_per_row 之间共享同一个随机排列，便于比较。
            if n_in % n_neg != 0:
                raise ValueError(f"neg_per_row={n_neg} 不能整除输入宽度 {n_in}")
            k = n_in // n_neg - 1
            if k < 1:
                raise ValueError("neg_per_row 必须小于输入宽度的一半")
            a = torch.randint(1, mu_max + 1, (n_out, n_neg), generator=generator,
                              device=device, dtype=torch.int32)
            mu = torch.zeros((n_out, n_in), dtype=torch.int32, device=device)
            mu.scatter_(1, perm[:, :n_neg], -(a * k))
            mu.scatter_(1, perm[:, n_neg:], a.repeat_interleave(k, dim=1))
            return mu

        n_pairs = n_in // 2
        mu = torch.zeros((n_out, n_in), dtype=torch.int32, device=device)
        if n_pairs > 0:
            magnitude = torch.randint(1, mu_max + 1, (n_out, n_pairs), generator=generator,
                                      device=device, dtype=torch.int32)
            sign = torch.where(
                torch.rand((n_out, n_pairs), generator=generator, device=device) < 0.5,
                torch.tensor(-1, dtype=torch.int32, device=device),
                torch.tensor(1, dtype=torch.int32, device=device),
            )
            a = magnitude * sign
            mu.scatter_(1, perm[:, 0::2][:, :n_pairs], a)
            mu.scatter_(1, perm[:, 1::2][:, :n_pairs], -a)
        return mu

    # -- 接口 --------------------------------------------------------------
    def invalidate(self) -> None:
        """权重被更新后必须调用，使缓存的前向转置权重失效。"""
        self._w_t = None

    def weight_t(self) -> torch.Tensor:
        """返回前向内核需要的转置权重 ``(n_in, n_out)`` int32（带缓存）。"""
        if self._w_t is None:
            self._w_t = self.mu.t().contiguous()
        return self._w_t

    def row_sum(self) -> torch.Tensor:
        return self.mu.sum(dim=1)

    def audit(self) -> dict:
        """机械审计：行和必须严格为 0，且所有元素在 [-mu_max, mu_max] 内。"""
        row = self.row_sum()
        return {
            "max_abs_rowsum": int(row.abs().max().item()) if row.numel() else 0,
            "violating_rows": int((row != 0).sum().item()),
            "max_abs_mu": int(self.mu.abs().max().item()) if self.mu.numel() else 0,
            "out_of_range": int((self.mu.abs() > self.mu_max).sum().item()),
            "zero_weights": int((self.mu == 0).sum().item()),
        }


# ---------------------------------------------------------------------------
# 训练器
# ---------------------------------------------------------------------------
class TCCRPTrainer:
    """两层的 TC-CRP 训练器：784 -> n_hidden -> n_out，全时间步在 CUDA 上运行。"""

    def __init__(self, cfg: TCCRPConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(cfg.seed))
        self.hidden = ConservedIntegerLayer(cfg.n_hidden, cfg.n_in, cfg.mu_max, generator,
                                           self.device, local_window=cfg.local_window,
                                           n_neg=cfg.neg_per_row)
        # 可选的第二隐藏层；它恒冻结（见 learn 的冻结条件），输出层的输入宽度随之改变。
        self.hidden2 = None
        # 双极性到时编码把每个隐藏神经元的两路（兴奋 / 抑制）脉冲都送给输出层，
        # 输入宽度因此翻倍。
        out_width = (2 * cfg.n_hidden if cfg.readout_mode == "bipolar_latency"
                     else cfg.n_hidden)
        if cfg.n_hidden2 > 0:
            self.hidden2 = ConservedIntegerLayer(cfg.n_hidden2, cfg.n_hidden, cfg.mu_max,
                                                 generator, self.device)
            out_width = cfg.n_hidden2
        self.n_units = cfg.n_out * cfg.k_per_class      # 输出层神经元总数（每类 k_per_class 个）
        self.output = ConservedIntegerLayer(self.n_units, out_width, cfg.mu_max, generator, self.device)
        # 逐神经元阈值：spread=0 时所有输出神经元共用同一个基准阈值。
        # 基准阈值随神经元模型变化：bio 模型用 v_th（1/16 mV 单位），旧模型用 theta_output。
        self.theta_output_vec = None
        if cfg.theta_spread > 0:
            base_theta = cfg.v_th          # 只有 bio 模型，阈值以 v_th（1/16 mV 单位）为基准
            off = torch.randint(-cfg.theta_spread, cfg.theta_spread + 1, (self.n_units,),
                                generator=generator, device=self.device)
            self.theta_output_vec = (base_theta + off).clamp(min=1).to(torch.int32)
        self._support_cache = None      # 隐藏层"负责类别"的缓存（见 learn）
        self._gen = generator           # 供投票鲁棒性实验使用
        # 隐藏层同样需要逐神经元阈值：统一阈值会让 60% 以上的隐藏神经元永远达不到阈值（静默），
        # 等于白白浪费大部分特征维度。抖动之后一部分神经元更容易发放，特征维度被真正用起来。
        self.theta_hidden_vec = None
        if cfg.hidden_theta_spread > 0:
            off_h = torch.randint(-cfg.hidden_theta_spread, cfg.hidden_theta_spread + 1,
                                  (cfg.n_hidden,), generator=generator, device=self.device)
            self.theta_hidden_vec = (cfg.v_th_hidden + off_h).clamp(min=1).to(torch.int32)
        if cfg.transfer_mode != "conserved":
            # 非守恒模式（乘性泄漏等）会让权重长到 scb_n_max，超过初始化时的幅度上界。
            # 审计与守恒转移都用 layer.mu_max 做边界检查，这里把它放宽到实际的硬上界，
            # 否则每轮审计都会报 out_of_range。初始化分布不受影响，历史结果保持可复现。
            bound = max(int(cfg.mu_max), int(cfg.scb_n_max))
            self.hidden.mu_max = bound
            self.output.mu_max = bound
            if self.hidden2 is not None:
                self.hidden2.mu_max = bound
        self.ext = get_ext()

    # -- 编码与前向 --------------------------------------------------------
    def encode(self, counts: torch.Tensor):
        """``(B, F)`` 灰度计数 -> (CSR offsets/units, 每条输入线的首脉冲时刻)。

        两种编码都在这里分派，它们的区别是本机制最关键的一环：

        * ``quantized_latency``（默认）：像素值决定它落在哪个时间段的**中点**，每个像素
          只发一个脉冲，于是**首脉冲时刻直接携带灰度**（越亮越早）。这是 TTFS 因果划分
          能够工作的前提。
        * ``rate_midpoint``：像素值等于脉冲数，每个像素在若干等分区间中点各发一个脉冲。
          这是密度（速率）编码，它的首脉冲时刻几乎与灰度无关（实测所有非零像素的首脉冲
          都落在第一份中点），因此因果划分会退化——保留它是为了做对照实验。
        """
        counts = counts.to(self.device)
        c = self.cfg
        if c.encode_mode == "quantized_latency":
            offsets, units = encoding.quantized_latency_to_csr(
                counts, c.t_max, c.n_levels, c.bright_first)
            in_first = encoding.quantized_latency_first(
                counts, c.t_max, c.n_levels, c.bright_first)
        elif c.encode_mode == "rate_midpoint":
            offsets, units = encoding.rate_encode_to_csr(counts, c.t_max, v_max=c.v_max)
            in_first = input_first_times(counts, c.t_max, c.v_max)
        else:
            raise ValueError(f"未知编码模式：{c.encode_mode}")
        return offsets, units, in_first

    def forward(self, offsets: torch.Tensor, units: torch.Tensor) -> dict:
        """两层前向。返回每层的 (脉冲磁带, 首脉冲时刻, 脉冲计数)。"""
        c = self.cfg
        if c.neuron_model != "bio":
            raise ValueError(
                f"neuron_model 只支持 'bio'（旧的 'leak' 整数周期泄漏模型已删除，"
                f"理由见 TCCRPConfig.neuron_model 的注释）；收到 {c.neuron_model!r}")
        # 参考 Shiu 等 2024 的三方程 LIF：阈值差 7 mV、单突触约 0.275 mV、突触按 tau 衰减。
        # 整数定点换算见 csrc/lif_bio.cu 顶部；权重仍然是整数守恒权重。
        t1, _v1, f1, n1 = self.ext.lif_bio_forward_csr(
            offsets, units, self.hidden.weight_t(), self.theta_hidden_vec,
            c.v_th, c.tau_ticks, c.tmbr_ticks, c.refract_ticks)
        if c.readout_mode == "bipolar_latency":
            # 再跑一次阈值关闭的隐藏前向：神经元永不发放，膜电位于是收敛到突触电导 g 本身。
            _t0, cur, _f0, _n0 = self.ext.lif_bio_forward_csr(
                offsets, units, self.hidden.weight_t(), self.theta_hidden_vec,
                10 ** 6, c.tau_ticks, c.tmbr_ticks, c.refract_ticks)
            # 兴奋幅度与抑制深度合在一起做归一化，两者的相对大小因此保留。
            amp_all = torch.cat([cur.amax(dim=0).float(),
                                 (-cur.amin(dim=0)).float()], dim=1)
            lat_all = _amp_to_latency(amp_all, c.bipolar_cap, c.t_max)
            if c.bipolar_topk > 0:
                # 只保留幅度最大的 k 条线参与竞争，其余统一推到窗口末端（等效于不发声）。
                # 不做这一步的话 2N 条线全部密集发放，输出层的零和权重会把它们整体抵消。
                kk = min(int(c.bipolar_topk), amp_all.shape[1])
                thr = amp_all.topk(kk, dim=1).values[:, -1:]
                keep = amp_all >= thr
                # t_max 表示「窗口内不发放」。放在 t_max-1 是不够的——那也是一个脉冲，
                # 512 条线全激活时零和权重的净注入恰好为零，输出层会整层瘫掉。
                lat_all = torch.where(keep, lat_all, torch.full_like(lat_all, c.t_max))
            n_hid = cur.shape[2]
            lat_p, lat_n = lat_all[:, :n_hid], lat_all[:, n_hid:]
            t1 = _latency_to_tape(lat_p, lat_n, c.t_max)
            f1 = torch.cat([lat_p, lat_n], dim=1)
            n1 = torch.ones_like(f1)
            del cur
        if c.sub_threshold > 0:
            # 亚阈值补充：没越阈、但峰值超过 sub_threshold * v_th_hidden 的神经元，在窗口
            # 后半段补一个脉冲，时刻与峰值成正比。越阈神经元的首发放时刻保持不变，
            # 所以补充脉冲抢不到首事件，只是把「我接近了」这份信息交给下游。
            v_peak = _v1.amax(dim=0).float()                     # (B, N)
            sub_th = float(c.sub_threshold) * float(c.v_th_hidden)
            late0 = int(float(c.sub_late_start) * c.t_max)
            span = max(1, c.t_max - late0 - 1)
            ratio = (v_peak / max(1.0, sub_th)).clamp(0.0, 1.0)
            lat = late0 + torch.round((1.0 - ratio) * span).to(torch.int32)
            need = (f1 >= c.t_max) & (v_peak > sub_th)
            lat = torch.where(need, lat, torch.full_like(lat, c.t_max))
            b_idx = torch.arange(t1.shape[1], device=t1.device).view(-1, 1).expand_as(lat)
            n_idx = torch.arange(t1.shape[2], device=t1.device).view(1, -1).expand_as(lat)
            t1[lat.clamp(max=c.t_max - 1).long()[need], b_idx[need], n_idx[need]] = 1
            del v_peak, lat, need, b_idx, n_idx
        if self.hidden2 is not None:
            # 第二隐藏层：恒冻结的随机时间特征堆叠，用来提高送进输出层的特征判别力。
            t2h, _v2h, f2h, n2h = self.ext.lif_bio_forward_dense(
                t1, self.hidden2.weight_t(), None,
                c.v_th_hidden, c.tau_ticks, c.tmbr_ticks, c.refract_ticks)
            t1, f1, n1 = t2h, f2h, n2h
        # 双极性到时编码已经把强度写进时刻，再叠一层通道错位只会打乱这个映射。
        t_fed = t1 if c.readout_mode == "bipolar_latency" else self._stagger_hidden(t1)
        t2, v2, f2, n2 = self._output_forward(t_fed)
        return {
            "tape_hidden": t1, "first_hidden": f1, "count_hidden": n1,
            "tape_output": t2, "first_output": f2, "count_output": n2, "volt_output": v2,
        }

    # -- 隐藏层通道错位 ---------------------------------------------------
    def _stagger_hidden(self, tape: torch.Tensor) -> torch.Tensor:
        """把隐藏层脉冲磁带按通道分组错开固定时间偏移，再送给输出层。

        动机（实测）：输出层多个神经元会在同一时刻一起达标，判决退化成大面积并列（严格 TTFS
        把并列算错，实测并列率 0.12 以上，是最大的失分项）。并列的根源不是阈值相同——抖动阈值
        实测无效——而是它们看到同一批事件、电流的时间形状完全相同，只是幅度不同。把隐藏层通道
        按 G 档错开之后，不同通道的事件在不同时间到达，电流时间形状就分开了，达标时刻随之错开。

        G 档共用一个偏移，因此只需要 G 次张量 roll，没有逐神经元循环。
        """
        c = self.cfg
        G = int(c.stagger_levels)
        if G <= 1:
            return tape
        step = max(1, int(c.stagger_step))
        T = tape.shape[0]
        group = torch.arange(tape.shape[2], device=tape.device) % G
        out = tape.clone()
        for g in range(1, G):
            cols = (group == g).nonzero(as_tuple=True)[0]
            shift = g * step
            if cols.numel() == 0 or shift >= T:
                continue
            rolled = torch.roll(tape[:, :, cols], shifts=shift, dims=0)
            rolled[:shift] = 0        # roll 会把末尾回卷到开头，必须清零
            out[:, :, cols] = rolled
        return out

    # -- 输出层前向（支持逐神经元阈值）-------------------------------------
    def _output_forward(self, tape_hidden: torch.Tensor):
        """输出层前向：生物物理 LIF，原生支持逐神经元阈值数组。

        为什么需要逐神经元阈值：所有输出神经元阈值相同时，它们会在同一时间步一起越过阈值，
        判决退化成大面积并列（严格 TTFS 把并列算错；实测并列率高达 0.6）。给每个神经元略微
        不同的阈值，就能让达标时刻自然错开，这是降低并列率最直接、且不需要额外学习的手段。
        bio 内核一次调用即可处理逐神经元阈值，不需要按阈值分组。

        注：这里曾有一条走旧"整数周期泄漏"内核（``lif_fc_forward_dense``）的回落分支，
        以及一段按阈值分组的兼容循环。两者都随 ``neuron_model="leak"`` 一并删除——
        该模型在隐藏层实测把并列率推到 0.58–0.98、首脉冲全挤在 t≈54（results.md §6.5），
        在输出层遇到宽输入时退化为"靠最早几条线越阈"（宽输入实验初始精度仅 0.0005）。
        """
        c = self.cfg
        thetas = self.theta_output_vec
        tape, volt, first, count = self.ext.lif_bio_forward_dense(
            tape_hidden, self.output.weight_t(), thetas,
            c.v_th, c.tau_ticks, c.tmbr_ticks, c.refract_ticks)
        return tape, volt, first, count

    # -- 学习 --------------------------------------------------------------
    def learn(self, in_first: torch.Tensor, labels: torch.Tensor, fwd: dict,
              max_pairs: int | None = None) -> dict:
        """一个 batch 的学习：先算两层的票数，再各做一次守恒转移。

        顺序说明：两层的票数都用**同一份**（更新前的）权重的首脉冲计算，然后才施加转移，
        这样隐藏层的立场不会因为输出层刚被改过而前后不一致。
        """
        c = self.cfg
        pairs = int(c.max_pairs if max_pairs is None else max_pairs)
        labels_i32 = labels.to(torch.int32)

        # 输出层的名次竞争信息：正确类的首脉冲，以及最早的错误类首脉冲（每样本一个数）。
        # 这一步只用张量运算，不引入任何误差幅度、导数或绝对目标时刻。
        first_out = fwd["first_output"]
        rows = torch.arange(labels.shape[0], device=first_out.device)
        if c.k_per_class > 1:
            # 每类 K 个神经元：正确类的得分取该类里最早的首事件，最早错误类取「其它类里最早的那个」
            fo = first_out.view(-1, c.n_out, c.k_per_class)
            t_correct = fo[rows, labels].min(dim=1).values
            masked = fo.clone()
            masked[rows, labels] = c.t_max + 1
            first_wrong = masked.min(dim=2).values.min(dim=1).values
        else:
            t_correct = first_out[rows, labels]
            masked = first_out.clone()
            masked[rows, labels] = c.t_max + 1
            first_wrong = masked.min(dim=1).values

        # 隐藏层立场的中心化阈值：d_h = 2*mu_out[c,h] - sum_o mu_out[o,h]，取每个样本上该层的中位数。
        # 这样恰好一半隐藏神经元被推早、一半被推晚，“整层时间漂移”这个自由度被结构性去掉
        # （实测教训见 snn_cuda/docs/results.md §6.4）。阈值只用到权重值与标签，仍然不含任何导数。
        w_out = self.output.mu
        d_h = 2 * w_out[labels] - w_out.sum(dim=0).unsqueeze(0)
        hid_threshold = d_h.median(dim=1).values.to(torch.int32)
        # 每个隐藏神经元“负责”的类别 = 它在输出层权重最大的那个类（两层自举耦合）。
        # 新立场只在“自己类”的样本上把它推早，因此既携带了“该对哪些输入模式敏感”的信息，
        # 又天然平衡（不会像旧规则那样整层同向漂移）。
        # support 固定（默认）还是每批重算。
        # 每批重算会造成正反馈：support 取自输出层权重，而输出层权重又由隐藏层送来的时间模式决定；
        # 一旦输出层权重趋同，support 就集中到少数类，隐藏层只对那几个类专门化，输入进一步退化
        # （实测：全量 40 轮下输出层权重多样性塌到 0.002）。固定 support（首次由随机输出层权重确定）
        # 就切断了这条回路，同时保证 10 个类被大致均衡地覆盖。
        if self._support_cache is None or not c.support_fixed:
            self._support_cache = w_out.argmax(dim=0).to(torch.int32)
        support = self._support_cache
        if c.support_noise_permille > 0:
            # 投票鲁棒性实验（E3 动态部分，也是 C3 的失败判定条款）：以一定概率把部分神经元的
            # "负责类别"随机化，检验立场信号被污染时还能不能训练。用计数器式可复现随机数。
            p_flip = c.support_noise_permille / 1000.0
            flip = torch.rand(support.shape, generator=self._gen, device=self.device) < p_flip
            rand = torch.randint(0, c.n_out, support.shape, generator=self._gen,
                                 device=self.device, dtype=torch.int32)
            support = torch.where(flip, rand, support)

        # tccrp_votes 返回 {vote, gain}：gain 是本 batch 内每个神经元的最大分级 k。
        # 它让「输得越惨一次搬得越多」这条设计真正生效——转移内核据此决定搬动多少对。
        vote_out, gain_out = self.ext.tccrp_votes(
            fwd["first_hidden"], first_out, labels_i32, None,
            t_correct, first_wrong, None, None, 0, c.t_max,
            c.gain_delta, c.gain_max, True, c.k_per_class)
        if c.freeze_hidden or self.hidden2 is not None:
            # 对照实验：完全冻结隐藏层，只训练输出层。
            # 用来判断“学不动”到底发生在输出层的学习规则上，还是隐藏层把特征破坏了。
            vote_hid = torch.zeros((c.n_hidden, c.n_in), dtype=torch.int32, device=self.device)
            gain_hid = None
        else:
            vote_hid, gain_hid = self.ext.tccrp_votes(
                in_first, fwd["first_hidden"], labels_i32, self.output.mu,
                None, None, hid_threshold, support, self.n_units, c.t_max,
                c.gain_delta, c.gain_max, False, 1)

        # 两层的票数都用“转移前”的权重算出来，再分别施加，避免施加顺序影响立场。
        if c.transfer_mode != "conserved":
            stats_out = stab_transfer(vote_out, self.output.mu, c, self._gen, self.device)
        else:
            # use_graded_transfer=True 时 max_pairs 成为**上限**，实际搬动对数由分级 k 决定；
            # 否则传 None，退化为常量 max_pairs（旧行为，可复现既有结果）。
            g_out = gain_out if c.use_graded_transfer else None
            stats_out = self.ext.tccrp_transfer(vote_out, self.output.mu, self.output.mu_max,
                                                c.max_pairs, g_out)
        if c.freeze_hidden:
            stats_hid = torch.zeros(4, dtype=torch.int32, device=self.device)
        elif c.transfer_mode != "conserved":
            stats_hid = stab_transfer(vote_hid, self.hidden.mu, c, self._gen, self.device)
        else:
            g_hid = gain_hid if c.use_graded_transfer else None
            stats_hid = self.ext.tccrp_transfer(vote_hid, self.hidden.mu, self.hidden.mu_max,
                                                c.max_pairs, g_hid)
        self.output.invalidate()
        self.hidden.invalidate()

        return {
            "vote_output": vote_out, "vote_hidden": vote_hid,
            "stats_output": stats_out, "stats_hidden": stats_hid,
        }

    # -- 评测 --------------------------------------------------------------
    @staticmethod
    def early_argmax_predict(first_hidden: torch.Tensor, mu: torch.Tensor, n_steps: int):
        """**早到得分 argmax 判决**（§6.54 选定的读出路线）。

        得分 $s_i=-\\sum_j \\mu_{ij} f_j$，$f_j$ 是隐藏层第 j 条线的首脉冲时刻
        （静默记为 ``n_steps``）；判决取 $\\arg\\max_i s_i$，**并列最高视为不可判**
        （与严格 TTFS 的"并列算错"一一对应）。

        为什么是**负号**：原版 `≺` 投票对「$\\hat t$ 之前活跃的线」+1、对「之后」−1，
        因此它对 $\\sum \\mu_{ij}f_j$ 的改变量为 $\\sum_C f_j-\\sum_{\\bar C}f_j<0$（反因果侧
        时刻更大）。只有取 $-f$ 口径才与训练方向一致——这是 §6.54.1 的符号对齐条件。

        **不改变训练**：立场仍来自时间竞争、投票仍是 `≺` 自指比较、转移仍是守恒配对。
        本函数只是额外提供一种判决口径，供与严格 TTFS 并排比较。

        返回 ``(预测类别, 是否可判, 整数得分)``。
        """
        # CUDA 无 int32/int64 matmul，故用 float64 承载：f<=1024、|mu|<=mu_max、d<=1024
        # ⇒ |S| <= 1024*mu_max*1024 << 2^53，**结果精确**（语义上仍是整数点积）。
        f = first_hidden.to(torch.float64).clamp(max=n_steps)
        S = -(f @ mu.t().to(torch.float64))
        best = S.max(dim=1).values
        uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
        return S.argmax(dim=1), uniq, S

    @staticmethod
    def strict_ttfs_predict(first_output: torch.Tensor, n_steps: int):
        """严格 TTFS 判决：取首脉冲最早的神经元；**静默或并列都算错**。

        返回 (预测类别, 该样本是否可判) —— 第二个返回值用来在统计里把"并列"和"静默"
        单独计出来，便于观察是否出现塌陷。
        """
        min_t = first_output.min(dim=1).values                    # (B,)
        winners = (first_output == min_t.unsqueeze(1))            # (B, N)
        n_win = winners.sum(dim=1)
        pred = winners.to(torch.int8).argmax(dim=1)               # 并列时取下标最小者（仅为占位）
        decidable = (min_t < n_steps) & (n_win == 1)
        return pred, decidable, n_win, min_t

    @staticmethod
    def class_level_predict(first_output: torch.Tensor, n_class: int, k_per_class: int,
                            n_steps: int):
        """**类级判决**：先取每类内部最早的首事件，再在 n_class 个类之间比。

        返回 (pred, decidable, n_win, min_t)，口径与 ``strict_ttfs_predict`` 一致：
        静默（该类没有任何神经元发放）与并列（多个类的最早时刻相同）都算弃答。

        为什么需要它：``strict_ttfs_predict`` 是在**全部** ``n_class*k_per_class`` 个神经元上
        取单个 argmin，这对「每类 K 个神经元」不是有效判决——它把 20/30/… 个神经元混在一起
        竞争，准确率会掉到随机水平（实测 K=2 时 0.0700 对真实的 0.6226）。
        ``k_per_class == 1`` 时两者等价。
        """
        if k_per_class <= 1:
            return TCCRPTrainer.strict_ttfs_predict(first_output, n_steps)
        b = first_output.shape[0]
        fo = first_output.view(b, n_class, k_per_class)
        min_t = fo.min(dim=2).values                       # (B, n_class) 每类最早首事件
        winners = (min_t == min_t.min(dim=1).values.unsqueeze(1))
        n_win = winners.sum(dim=1)
        pred = winners.to(torch.int8).argmax(dim=1)        # 并列时取下标最小者（仅为占位）
        decidable = (min_t.min(dim=1).values < n_steps) & (n_win == 1)
        return pred, decidable, n_win, min_t.min(dim=1).values

    @staticmethod
    def multi_unit_predict(first_output: torch.Tensor, count_output: torch.Tensor,
                           n_class: int, k_per_class: int, n_steps: int,
                           mode: str = "count_first"):
        """把输出层 n_class*k_per_class 个神经元的读数聚合成类别判决。

        神经元按「类外层」排列，所以第 i 个属于类 i // k_per_class。全部只用到输出层这些神经元
        自己的两个量（首事件时刻、窗口内发放次数），不引入任何新的可学习参数。

        mode:
            "first"       类得分 = 该类最早的首事件时刻（越小越好；并列/静默算错）
            "count"       类得分 = 该类发放次数之和（越大越好）
            "count_first" 先比发放次数之和，打平再比最早首事件
            "first_count" 先比最早首事件，打平再比发放次数之和
        """
        b = first_output.shape[0]
        fo = first_output.view(b, n_class, k_per_class)
        co = count_output.view(b, n_class, k_per_class)
        best_first = fo.min(dim=2).values                       # (B, n_class)
        sum_count = co.sum(dim=2)                               # (B, n_class)
        if mode == "first":
            pred = best_first.argmin(dim=1)
            decidable = (best_first.min(dim=1).values < n_steps) & \
                        ((best_first == best_first.min(dim=1).values.unsqueeze(1)).sum(dim=1) == 1)
            return pred, decidable
        if mode == "count":
            return sum_count.argmax(dim=1), torch.ones(b, dtype=torch.bool, device=first_output.device)
        if mode == "count_first":
            key = sum_count.to(torch.int64) * (n_steps + 1) + (n_steps - best_first.clamp(max=n_steps))
        else:
            key = (n_steps - best_first.clamp(max=n_steps)).to(torch.int64) * 100000 + sum_count
        pred = key.argmax(dim=1)
        return pred, torch.ones(b, dtype=torch.bool, device=first_output.device)

    @staticmethod
    def lookahead_ttfs_predict(first: torch.Tensor, second: torch.Tensor, n_steps: int):
        """先用首脉冲时刻比；完全并列时再用第二脉冲时刻比，即 $(\text{first},\text{second})$ 的词典序。

        这**不是**严格 TTFS（严格口径把并列算弃答），只用于诊断：量出并列样本里有多少
        其实"信息还在，只是首脉冲撞在同一时刻"。若比例高，说明改造读出方式值得做。
        """
        key = first.to(torch.int64) * (n_steps + 1) + second.clamp(max=n_steps).to(torch.int64)
        min_key = key.min(dim=1).values
        winners = (key == min_key.unsqueeze(1))
        n_win = winners.sum(dim=1)
        pred = winners.to(torch.int8).argmax(dim=1)
        decidable = (first.min(dim=1).values < n_steps) & (n_win == 1)
        return pred, decidable, n_win, min_key

    @torch.no_grad()
    def evaluate(self, loader, max_batches: int | None = None) -> dict:
        correct = 0
        correct2 = 0
        correct_ea = 0          # 早到得分 argmax 判决（§6.54 选定路线）的正确数
        total = 0
        silent = 0
        tie = 0
        target_mae = 0.0
        gap_sum = 0.0
        for bi, (counts, labels) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            counts = counts.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            offsets, units, _ = self.encode(counts)
            fwd = self.forward(offsets, units)
            first = fwd["first_output"]
            # 附加口径：早到得分 argmax（不改训练、不改上述任何指标，只多做一次判决）
            pred_ea, dec_ea, _S_ea = self.early_argmax_predict(
                fwd["first_hidden"], self.output.mu, self.cfg.t_max)
            correct_ea += int(((pred_ea == labels) & dec_ea).sum().item())
            # 按 k_per_class 分派：K>1 时必须走类级判决，否则指标失效（见 class_level_predict 的说明）
            pred, decidable, n_win, min_t = self.class_level_predict(
                first, self.cfg.n_out, self.cfg.k_per_class, self.cfg.t_max)
            # 诊断：再用 (首脉冲, 次脉冲) 的词典序判一次，量出并列样本里有多少"信息还在、
            # 只是首脉冲撞在同一时刻"。这个数字决定后续该投入读出改造还是特征改造。
            cum = fwd["tape_output"].cumsum(dim=0)
            has2 = cum.max(dim=0).values >= 2
            second = torch.where(has2,
                                 (cum >= 2).to(torch.int8).argmax(dim=0).to(torch.int32),
                                 torch.full_like(first, self.cfg.t_max))
            pred2, dec2, _nw2, _mk2 = self.lookahead_ttfs_predict(first, second, self.cfg.t_max)
            correct2 += int(((pred2 == labels) & dec2).sum().item())
            b = labels.shape[0]
            total += b
            correct += int(((pred == labels) & decidable).sum().item())
            silent += int((min_t >= self.cfg.t_max).sum().item())
            tie += int((n_win > 1).sum().item())
            # 立场是纯名次竞争，所以这里记录的是“正确类自己的首脉冲有多早”（越小越好）；
            # 与 gap（正确类比最强错误类早多少，越大越好）一起刻画 G2。
            # 立场是纯名次竞争，所以这里记录的是"正确类自己的最早首事件有多早"（越小越好）；
            # 与 gap（正确类比最强错误类早多少，越大越好）一起刻画 G2。
            # 注意：这里必须用**类级**时刻（K>1 时先取每类最早首事件），否则 gap 与 MAE 也会失效。
            rows_b = torch.arange(b, device=self.device)
            if self.cfg.k_per_class > 1:
                fo_cls = first.view(b, self.cfg.n_out, self.cfg.k_per_class).min(dim=2).values
            else:
                fo_cls = first
            t_own = fo_cls[rows_b, labels]
            target_mae += float(t_own.to(torch.float32).sum().item())
            # gap：正确类首事件与最强错误类首事件之差（越大越可分）
            masked = fo_cls.clone()
            masked[rows_b, labels] = self.cfg.t_max + 1
            gap_sum += float((masked.min(dim=1).values - t_own).to(torch.float32).sum().item())
        n_cells = max(1, total * self.cfg.n_out)
        return {
            "acc": correct / max(1, total),
            "silent_rate": silent / max(1, total),
            "tie_rate": tie / max(1, total),
            "acc_lookahead": correct2 / max(1, total),
            "acc_early_argmax": correct_ea / max(1, total),
            "correct_first": target_mae / max(1, total),
            "gap_mean": gap_sum / max(1, total),
            "n": total,
        }

    # -- 训练 --------------------------------------------------------------
    def train_epoch(self, loader, *, max_batches: int | None = None, max_pairs: int | None = None) -> dict:
        """跑一轮训练，返回本轮的机制统计（不返回准确率，准确率由 evaluate 给出）。"""
        totals = {
            "batches": 0, "applied_out": 0, "applied_hid": 0,
            "blocked_out": 0, "blocked_hid": 0, "no_signal_out": 0, "no_signal_hid": 0,
            "vote_pos_out": 0, "vote_nonzero_out": 0, "vote_nonzero_hid": 0,
            "first_hidden_sum": 0.0, "first_hidden_spread_sum": 0.0,
            "silent_hidden": 0, "cells_hidden": 0,
            "train_acc": 0.0, "decidable": 0, "total": 0,
        }
        for bi, (counts, labels) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            counts = counts.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            offsets, units, in_first = self.encode(counts)
            fwd = self.forward(offsets, units)
            out = self.learn(in_first, labels, fwd, max_pairs=max_pairs)

            so = out["stats_output"].to(torch.int64).tolist()
            sh = out["stats_hidden"].to(torch.int64).tolist()
            vo = out["vote_output"]
            vh = out["vote_hidden"]
            totals["applied_out"] += int(so[0])
            totals["blocked_out"] += int(so[1]) + int(so[2])
            totals["no_signal_out"] += int(so[3])
            totals["applied_hid"] += int(sh[0])
            totals["blocked_hid"] += int(sh[1]) + int(sh[2])
            totals["no_signal_hid"] += int(sh[3])
            totals["vote_pos_out"] += int((vo > 0).sum().item())
            totals["vote_nonzero_out"] += int((vo != 0).sum().item())
            totals["vote_nonzero_hid"] += int((vh != 0).sum().item())

            fh = fwd["first_hidden"]
            totals["first_hidden_sum"] += float(fh.to(torch.float32).mean().item())
            # 同一 batch 内隐藏层首脉冲时刻的极差：衡量隐藏层是否提供了“时间结构”。
            # 极差接近 0 时，输出层收到的只是同一次爆发，无法区分样本。
            totals["first_hidden_spread_sum"] += float(
                (fh.max(dim=1).values - fh.min(dim=1).values).to(torch.float32).mean().item())
            totals["silent_hidden"] += int((fh >= self.cfg.t_max).sum().item())
            totals["cells_hidden"] += int(fh.numel())

            # 同样按 k_per_class 分派，否则 K>1 时训练精度指标失效（见 class_level_predict）
            pred, decidable, _n_win, _min_t = self.class_level_predict(
                fwd["first_output"], self.cfg.n_out, self.cfg.k_per_class, self.cfg.t_max)
            totals["train_acc"] += int(((pred == labels) & decidable).sum().item())
            totals["decidable"] += int(decidable.sum().item())
            totals["total"] += int(labels.numel())
            totals["batches"] += 1

        n = max(1, totals["batches"])
        cells = max(1, totals["cells_hidden"])
        return {
            "batches": totals["batches"],
            "applied_per_batch_out": totals["applied_out"] / n,
            "applied_per_batch_hid": totals["applied_hid"] / n,
            "blocked_per_batch_out": totals["blocked_out"] / n,
            "blocked_per_batch_hid": totals["blocked_hid"] / n,
            "no_signal_out": totals["no_signal_out"] / n,
            "no_signal_hid": totals["no_signal_hid"] / n,
            "vote_nonzero_out": totals["vote_nonzero_out"],
            "vote_nonzero_hid": totals["vote_nonzero_hid"],
            "first_hidden_mean": totals["first_hidden_sum"] / n,
            "silent_hidden_rate": totals["silent_hidden"] / cells,
            "first_hidden_spread": totals["first_hidden_spread_sum"] / n,
            "train_acc": totals["train_acc"] / max(1, totals["total"]),
            "decidable_rate": totals["decidable"] / max(1, totals["total"]),
        }

    # -- 守恒审计 ----------------------------------------------------------
    @staticmethod
    def _diversity(mu: torch.Tensor) -> float:
        """权重行之间的平均余弦相似度：接近 0 说明各神经元模式不同，接近 1 说明趋同。

        这是判断“机制是否在学不同东西”的关键诊断量：一旦所有神经元趋同，TTFS 判决就会
        退化成大面积并列，严格精度随之崩掉。
        """
        x = mu.to(torch.float32)
        norm = x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        unit = x / norm
        sim = unit @ unit.t()
        n = sim.shape[0]
        if n < 2:
            return 0.0
        mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
        return float(sim[mask].mean().item())

    def audit(self) -> dict:
        """G1 关卡：两层都必须满足行和为零且元素有界；同时报告权重多样性。"""
        h = self.hidden.audit()
        o = self.output.audit()
        return {
            "hidden": h,
            "output": o,
            "hidden_div": self._diversity(self.hidden.mu),
            "output_div": self._diversity(self.output.mu),
            # 行和为零只在守恒模式下是要求；非守恒模式（乘性泄漏等）下它本来就不成立，
            # 那是设计意图而非失败，因此 ok 只在那里检查上界。
            "ok": (h["out_of_range"] == 0 and o["out_of_range"] == 0
                   and (self.cfg.transfer_mode != "conserved"
                        or (h["violating_rows"] == 0 and o["violating_rows"] == 0))),
        }


def scb_transfer(vote: torch.Tensor, mu: torch.Tensor, cfg: "TCCRPConfig",
                 generator: torch.Generator, device) -> torch.Tensor:
    """SCB：把守恒的成对 ±1 转移换成按概率独立生灭的突触数量平衡。

    与 `tccrp_transfer`（守恒版）的差别只有一处，但后果很大：

    * 守恒版把「票数最高的连接」与「票数最低的连接」配成一对，从一个身上取 1 加到另一个身上，
      于是每行权重和恒为 0、突触总强度不变；
    * 这里两条连接各自独立演化：票数高的那条以 $\\sigma((\\gamma_+ - |\\mu|)/\\tau_+)$ 的概率把
      幅度加 1，票数低的那条以 $\\sigma((|\\mu| - \\gamma_-)/\\tau_-)$ 的概率减 1。没有配对、
      没有行和不变式，突触总数可以自由增长或衰减。

    ``|mu|`` 就是「该连接上的突触数量」，符号是连接的极性（兴奋 / 抑制），在演化中保持不变；
    幅度掉到 0 表示突触消失，之后若再被判定增强，就以随机极性重新长出（突触新生）。
    两条概率曲线的偏置决定平衡水平、陡度决定分布宽度，推导与实测见
    `experiments/probe_scb.py` 与 `docs/results.md` 的 6.23 节。
    """
    n = mu.shape[0]
    k = max(1, int(cfg.scb_k))
    with torch.no_grad():
        idx_hi = vote.topk(k, dim=1).indices
        idx_lo = (-vote).topk(k, dim=1).indices
        rows = torch.arange(n, device=device).unsqueeze(1)
        active = vote.gather(1, idx_hi) > vote.gather(1, idx_lo)      # 票数有区分度才动作
        hi = torch.zeros_like(vote, dtype=torch.bool)
        lo = torch.zeros_like(vote, dtype=torch.bool)
        hi[rows, idx_hi] = active
        lo[rows, idx_lo] = active
        nabs = mu.abs().float()
        p_plus = torch.sigmoid((cfg.scb_gamma_plus - nabs) / cfg.scb_tau_plus)
        p_minus = torch.sigmoid((nabs - cfg.scb_gamma_minus) / cfg.scb_tau_minus)
        # 增强由学习信号驱动：只有票数最高的那几条候选连接才可能被加强。
        do_plus = hi & (torch.rand(mu.shape, generator=generator, device=device) < p_plus)
        # 清除候选同样限定为 k 条，取突触数量最大的那几条（最该回落到平衡点）。
        # 若让全连接各自按概率回落，每 batch 的清除次数（256 条 × P_-）会远远超过
        # 增强次数（k 条），权重被单方面清空——上一版就是这样把输出层 2511/2560 条清零的。
        idx_big = mu.abs().topk(k, dim=1).indices
        big = torch.zeros_like(vote, dtype=torch.bool)
        big[rows, idx_big] = True
        do_minus = big & (mu != 0) & (torch.rand(mu.shape, generator=generator, device=device) < p_minus)
        sign = torch.sign(mu)
        fresh = do_plus & (sign == 0)
        cnt_fresh = int(fresh.sum())
        if cnt_fresh > 0:
            sign = torch.where(
                fresh,
                torch.randint(0, 2, mu.shape, generator=generator,
                              device=device, dtype=torch.int32) * 2 - 1,
                sign)
        mu.add_(sign * do_plus.to(mu.dtype))
        mu.sub_(sign * do_minus.to(mu.dtype))
        mu.clamp_(-int(cfg.scb_n_max), int(cfg.scb_n_max))
        applied = int(do_plus.sum()) + int(do_minus.sum())
        requested = int(hi.sum()) + int(lo.sum())
        return torch.tensor([applied, requested - applied, cnt_fresh, 0],
                            dtype=torch.int32, device=device)


def stab_transfer(vote: torch.Tensor, mu: torch.Tensor, cfg: "TCCRPConfig",
                  generator: torch.Generator, device) -> torch.Tensor:
    """统一的稳定化转移：学习方向 + 可插拔的稳定机制（可逗号组合）。

    方向部分对所有模式一致：票数最高的 k 条请求增强、票数最低的 k 条请求清除，
    两者互不配对、不构成零和。稳定化由 cfg.transfer_mode 决定（可用逗号叠加）：

    * ``scb``            两条 Sigmoid 概率的随机生灭（偏置 gamma、陡度 tau）
    * ``multiplicative`` 乘性泄漏：每个突触按 lambda*|w| 的概率减 1。
                         稳态满足 增强率 = lambda*|w|，于是 |w| = 增强率/lambda，
                         不同连接因请求频率不同而有不同的稳态值，差异得以保留。
    * ``divnorm``        除法归一化：把每一行的 |w| 之和缩放到 stab_target（保序）
    * ``budget``         预算投影：只在行和超过 stab_budget 时整行等比缩回（不等式边界）
    * ``tagging``        标记捕获：每行每 batch 的增强总量上限为 stab_capture，按请求比例分配
    * ``branch``         分支归一化：输入线分成 stab_branches 组，组内缩放到目标的 1/g

    所有模式的共同点：稳定性来自每个突触自身的负反馈（乘性）或一条不等式边界（投影），
    学习信号只负责方向，因此不再需要「增强一个必须削弱另一个」。
    """
    n = mu.shape[0]
    k = max(1, int(cfg.scb_k))
    modes = [m.strip() for m in str(cfg.transfer_mode).split(",") if m.strip()]
    with torch.no_grad():
        idx_hi = vote.topk(k, dim=1).indices
        idx_lo = (-vote).topk(k, dim=1).indices
        rows = torch.arange(n, device=device).unsqueeze(1)
        active = vote.gather(1, idx_hi) > vote.gather(1, idx_lo)
        hi = torch.zeros_like(vote, dtype=torch.bool)
        lo = torch.zeros_like(vote, dtype=torch.bool)
        hi[rows, idx_hi] = active
        lo[rows, idx_lo] = active
        sign = torch.sign(mu)
        # 幅度为 0 的连接被增强时要先给它一个极性，否则 sign 恒为 0、永远长不出来
        zero_hi = hi & (sign == 0)
        if int(zero_hi.sum()) > 0:
            sign = torch.where(
                zero_hi,
                torch.randint(0, 2, mu.shape, generator=generator,
                              device=device, dtype=torch.int32) * 2 - 1,
                sign)

        # ---- 方向：请求 -> 实际增量 ----
        if "scb" in modes:
            nabs = mu.abs().float()
            p_plus = torch.sigmoid((cfg.scb_gamma_plus - nabs) / cfg.scb_tau_plus)
            p_minus = torch.sigmoid((nabs - cfg.scb_gamma_minus) / cfg.scb_tau_minus)
            do_plus = hi & (torch.rand(mu.shape, generator=generator, device=device) < p_plus)
            big = torch.zeros_like(vote, dtype=torch.bool)
            big[rows, mu.abs().topk(k, dim=1).indices] = True
            do_minus = big & (mu != 0) & (torch.rand(mu.shape, generator=generator,
                                                     device=device) < p_minus)
            delta = do_plus.to(mu.dtype) - do_minus.to(mu.dtype)
        elif "tagging" in modes:
            cap = max(1, int(cfg.stab_capture))
            req = hi.to(torch.int32)
            per_row = req.sum(dim=1, keepdim=True).clamp(min=1)
            grant = (req * cap) // per_row                 # 有限蛋白池按请求比例分配
            delta = grant.to(mu.dtype) - lo.to(mu.dtype)
        else:
            delta = hi.to(mu.dtype) - lo.to(mu.dtype)
        mu.add_(delta)

        # ---- 稳定化（按顺序叠加）----
        for m in modes:
            if m == "multiplicative":
                p_leak = (cfg.stab_lambda * mu.abs().float()).clamp(max=0.5)
                hit = (mu != 0) & (torch.rand(mu.shape, generator=generator,
                                              device=device) < p_leak)
                mu.sub_(hit.to(mu.dtype) * torch.sign(mu))
            elif m == "divnorm":
                tot = mu.abs().float().sum(dim=1, keepdim=True).clamp(min=1e-6)
                scale = (cfg.stab_target / tot)
                scaled = torch.round(mu.float() * scale).clamp(-1000, 1000)
                mu.copy_(scaled.to(mu.dtype))
            elif m == "budget" and cfg.stab_budget > 0:
                tot = mu.abs().float().sum(dim=1, keepdim=True).clamp(min=1e-6)
                over = (tot > cfg.stab_budget).float()
                scale = over * (cfg.stab_budget / tot) + (1.0 - over)
                scaled = torch.round(mu.float() * scale).clamp(-1000, 1000)
                mu.copy_(scaled.to(mu.dtype))
            elif m == "proj0":
                # 零和投影：把每行的权重和投影回 0。每条突触仍然各自独立增减，
                # 投影只对整行做一次轻微平移，突触条数与总强度都不受约束。
                rs = mu.sum(dim=1, keepdim=True).float()
                shift = torch.round(rs / mu.shape[1])
                mu.sub_(shift.to(mu.dtype))
            elif m == "branch":
                g = max(2, int(cfg.stab_branches))
                width = mu.shape[1] // g
                if width > 0:
                    head = mu[:, :g * width].view(n, g, width).float()
                    tot = head.abs().sum(dim=2, keepdim=True).clamp(min=1e-6)
                    tgt = float(cfg.stab_target) / g
                    head = torch.round(head * (tgt / tot)).clamp(-1000, 1000)
                    mu[:, :g * width] = head.view(n, g * width).to(mu.dtype)

        mu.clamp_(-int(cfg.scb_n_max), int(cfg.scb_n_max))
        changed = int((delta != 0).sum())
        return torch.tensor([changed, 0, 0, 0], dtype=torch.int32, device=device)


def _amp_to_latency(amp: torch.Tensor, cap: float, t_max: int) -> torch.Tensor:
    """把非负幅度线性映射成发放时刻：幅度越大、到时越早。

    这里用**逐样本 min-max 归一化**：一个样本内部所有线的幅度被拉到 [0, 1] 再映射，
    因此 2N 条线必然铺满整个窗口，样本之间的整体幅度差异不会让时刻一起偏移。
    第一版用固定上限做绝对映射，首脉冲均值落在 877、精度只有 0.0005，就是栽在这里。
    """
    lo = amp.amin(dim=1, keepdim=True)
    hi = amp.amax(dim=1, keepdim=True)
    norm = (amp - lo) / (hi - lo + 1e-6)
    lat = (t_max - 1) - torch.round(norm * (t_max - 1))
    return lat.clamp(min=1, max=t_max - 1).to(torch.int32)


def _latency_to_tape(lat_pos: torch.Tensor, lat_neg: torch.Tensor,
                     t_max: int) -> torch.Tensor:
    """把两路时刻各自展开成单脉冲磁带并按通道维拼接，得到 (T, B, 2N)。"""
    b, n = lat_pos.shape
    tape = torch.zeros((t_max, b, 2 * n), dtype=torch.int32, device=lat_pos.device)
    bidx = torch.arange(b, device=lat_pos.device).view(b, 1).expand(b, n)
    cidx = torch.arange(n, device=lat_pos.device).view(1, n).expand(b, n)
    # 时刻等于 t_max 的线表示窗口内不发放（被 top-k 筛掉），直接跳过。
    vp = lat_pos < t_max
    vn = lat_neg < t_max
    tape[lat_pos.clamp(max=t_max - 1).long()[vp], bidx[vp], cidx[vp]] = 1
    tape[lat_neg.clamp(max=t_max - 1).long()[vn], bidx[vn], (n + cidx)[vn]] = 1
    return tape
