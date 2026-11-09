"""读出头特征的纯函数工具（**不依赖 CUDA**，可在 CPU 上单测）。

本模块只放"给定特征数组 → 给定特征数组"的纯变换，方便 ``tests/test_center_mode.py``
在没有任何 GPU 的机器上跑。训练器与内核都不在这里。

中心的三种口径
--------------
``center_mode`` 决定读出看到的输入 $X$ 如何由隐藏层首脉冲时刻 $f$ 得到：

* ``none``：$X=f$。**完全不读取训练集统计量**——同一个 $f$ 永远得到同一个 $X$，
  与训练集内容无关。
* ``train_line_mean``：$X=f-m$，$m_j=\\mathrm{round}(\\mathrm{mean}_{\\text{训练集}} f_{\\cdot j})$。
  即"逐线减去训练集上该线的平均首脉冲时刻"。

为什么这个区分重要
------------------
零和行权重对**公共**标量偏移免疫（$\\sum_j \\mu_{ij}=0 \\Rightarrow
\\sum_j \\mu_{ij}(f_j+c)=\\sum_j \\mu_{ij}f_j$），但**逐线**偏移 $m_j$ 各不相同，
不会被行和抵消，会实质改变读出所见的几何。因此：

> 用了 ``train_line_mean`` 就不能声称"不使用任何训练集统计量"，
> 而应如实描述为"使用训练集上一次性标定的逐线偏置/校准"。

§6.50/§6.55/§6.56/§6.58 的历史训练数字（0.8812 / 0.8331 / 0.7581 / 0.7123）
**都是 ``train_line_mean`` 口径**；文档里"$m_j\\equiv0$、不用全局统计"的说法
只对 ``conserved_readout.py --no_ref`` 的**闭式上界**成立，不适用于被训练的 learner。
"""

from __future__ import annotations

import torch

__all__ = ["apply_center_mode", "CENTER_MODES"]

CENTER_MODES = ("none", "train_line_mean")


def apply_center_mode(f_tr: torch.Tensor, f_te: torch.Tensor, mode: str):
    """按 ``mode`` 变换特征。返回 ``(Xtr, Xte, m)``；``mode='none'`` 时 ``m`` 为 ``None``。

    参数
    ----
    f_tr, f_te : 训练 / 测试的隐藏层首脉冲时刻（整数；静默记为 ``t_max``）
    mode       : ``"none"`` 或 ``"train_line_mean"``

    返回值
    ------
    ``m`` 在 ``none`` 下恒为 ``None``，这样调用方能机械地断言"没有读过训练统计量"。
    """
    f_tr = f_tr.to(torch.int64)
    f_te = f_te.to(torch.int64)
    if mode == "none":
        return f_tr.to(torch.int32), f_te.to(torch.int32), None
    if mode != "train_line_mean":
        raise ValueError(f"未知 center_mode：{mode!r}（可选 {CENTER_MODES}）")
    m = f_tr.float().mean(0).round().to(torch.int64)
    return (f_tr - m).to(torch.int32), (f_te - m).to(torch.int32), m
