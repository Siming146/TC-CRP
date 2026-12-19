# TC-CRP · 写入预算约束下的整数学习

[**TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers**](draft.en2027/main_en.pdf) · 论文 PDF

[论文源码](draft.en2027/main_en.tex) · [核心实现](snn_cuda/snn_cuda/tc_crp_core.py) · [核心测试](snn_cuda/tests/test_tc_crp_core.py) · [实验记录](docs/budget_tracking_v1/equal_j_results_20260922.md)

如果只剩两次写入机会，脉冲时序分类器应该修改哪两个权重？TC-CRP 汇总每批误分类样本的投票，按优先级在同一行中选出两个权重，一个加一，另一个减一。**每对更新消耗两次写入，整行权重之和始终为零。**

论文、实现和实验记录都在 [`tc_crp_clean`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp_clean) 分支。`tc_crp` 保留了早期原型。

## 一次更新如何执行

核心模型是单层分类器。输入特征记录首脉冲或首事件的时刻，每一行整数权重对应一个类别。模型按点积得分分类，最高分并列时记为错误。

![TC-CRP 更新流程。先汇总投票，再按优先级配对，检查权重边界和剩余预算后执行整对更新。](draft.en2027/fig_pipeline.png)

只有两个权重都能在界内更新，且预算至少还剩两次写入时，才执行这一对。累计写入次数用 `J` 表示。三种规则共用这套约束，区别在于如何给候选位置排序。

| 规则 | 排序依据 |
| --- | --- |
| **A** | 只看当前批次的投票。 |
| **CUM** | 累加各批次按行中心化的投票信号。 |
| **H2** | 从累计信号中扣除已经执行的权重变化。 |

## 在 CPU 上试一次

仓库沿用原路径 `hebbevent`。首次克隆时可直接选择主线，并将本地目录命名为 `TC-CRP`。

```bash
git clone --branch tc_crp_clean --single-branch https://gitee.com/xjtu_iair_cag_drone/hebbevent.git TC-CRP
cd TC-CRP
```

在仓库根目录运行以下命令。测试和示例都使用合成输入，无需下载数据集或编译 CUDA 扩展。

```bash
python -m pip install torch pytest
cd snn_cuda
python -m pytest -q tests/test_tc_crp_core.py
```

在 `snn_cuda/` 目录中启动 Python，运行以下示例。这里有两个类别，每行四个权重，每批每行最多更新一对。

```python
import torch
from snn_cuda.tc_crp_core import TCCRPCore

core = TCCRPCore(method="A", classes=2, dim=4, k=1)
core.begin_batch(torch.tensor([[3, 1, 0, -2], [-3, -1, 0, 2]]))

for limit in (2, 4):
    core.advance(target_j=limit)
    core.check_invariants()
    print(core.J, core.W.tolist())
```

```text
2 [[1, 0, 0, -1], [0, 0, 0, 0]]
4 [[1, 0, 0, -1], [-1, 0, 0, 1]]
```

`advance` 的参数是累计写入上限。上限为 2 时，只更新第一行。上限提高到 4 后，模型继续处理同一批投票，更新第二行。每行的权重之和仍为零。

## 实验与结果

同一数据集上的三种规则使用相同的写入预算。表中为五个配对种子的平均测试准确率，点击数据集名可查看实验记录。

| 数据集 | 累计写入 J | A | CUM | H2 | 训练脚本 |
| --- | ---: | ---: | ---: | ---: | --- |
| [MNIST](docs/budget_tracking_v1/equal_j_results_20260922.md) | 12,748,800 | 88.112% | 88.454% | 88.876% | [图像分类](snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py) |
| [Fashion-MNIST](docs/budget_tracking_v1/equal_j_results_20260922.md) | 12,748,800 | 76.232% | 79.298% | 78.102% | [图像分类](snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py) |
| [N-MNIST](docs/budget_tracking_v1/nmnist_full_results_20260926.md) | 14,407,680 | 76.90% | 87.07% | 87.82% | [事件分类](snn_cuda/snn_cuda/experiments/run_nmnist_full.py) |

- 在[两项图像实验](docs/budget_tracking_v1/equal_j_protocol_v1_20260922.md)中，种子同时影响数据划分和训练顺序。CUM 和 H2 的平均准确率都高于 A，但四个差值的同时置信区间都包含零。
- [N-MNIST 十类实验](docs/budget_tracking_v1/nmnist_full_protocol_20260926.md)使用一秒内 34 × 34 个像素、两种极性的首事件延迟，共 2,312 维。所有权重均受整数、零和及成对更新约束。种子只改变训练顺序，区间未做多重比较校正。

写入次数只统计权重的单位改动，不能直接换算成训练时间或能耗。完整实验需要按对应协议另行准备数据、缓存和运行环境。

## 分支索引

| 分支 | 用途 |
| --- | --- |
| [`tc_crp_clean`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp_clean) | **当前主线** · 论文、整数零和更新、等写入预算实验 |
| [`tc_crp`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp) | 早期 TC-CRP 原型，按输出神经元的首脉冲先后判决 |
| [`hebbevent3`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/hebbevent3) | LTTL，研究局部时刻目标和多脉冲输入 |
| [`hebbevent2`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/hebbevent2) | HSTL，研究多层网络的首脉冲时刻学习 |
| [`master`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/master) | 早期 STA-HTSL 和 `spike_rt`，保留三因子 Hebb 学习与频率编码实验 |
