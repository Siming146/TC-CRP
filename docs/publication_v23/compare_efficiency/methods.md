# 各方法的判决口径、架构与时间步声明

> 冻结日：2026-09-17。与 `protocol.md` 一起读。
> 第一次出现的专有名词会在括号里用一句话解释。

本文件只声明「每个方法是什么、怎么判对错、有多少参数、时间窗多长」。数字等本地跑完再进 `results.md`。论文里的准确率只作文献背景，标 `not_matched`，不进同口径排名句。

---

## 1. 同特征家族（判决：唯一最大 argmax）

这些方法吃同一份量化首达时刻特征（每个像素一个整数时间，静默记为哨兵 1024），输出 10 类线性得分，取唯一最大者。得分用 float64 点积。参数量都是 \(10\times 784=7840\)。没有发放时间窗 \(T\) 上的逐步仿真，记 `time_steps=1`（特征已是静态向量）。

| 代码名 | 中文名 | 学习规则 | `metric_kind` | 架构 |
|---|---|---|---|---|
| `A` | TC-CRP 无记忆（主方法） | 对当前批的零和票 \(V\) 直接做守恒 \(\pm 1\) 配对 | `unique_max_argmax` | 单层整数线性 |
| `H2` | TC-CRP 残差记忆 | 记忆 \(R+=U\)，按 \(R\) 配对，再 \(R-=\Delta W\) | `unique_max_argmax` | 单层整数线性 + int64 记忆 |
| `CUM` | TC-CRP 累积记忆 | 与 H2 相同但不从记忆扣 \(\Delta W\) | `unique_max_argmax` | 单层整数线性 + int64 记忆 |
| `float_linear_free` | 无约束浮点线性（天花板） | 行中心化浮点权重，铰链损失 + SGD，学习率 0.001 | `unique_max_argmax` | 单层浮点线性 |
| `perceptron_multiclass` | 多类感知机（天花板） | 把投票 \(V\) 直接加到浮点权重 | `unique_max_argmax` | 单层浮点线性 |

实现入口：`snn_cuda/snn_cuda/experiments/run_accuracy_efficiency.py`，其中 A/H2/CUM 调用 `run_publication_v23.py` 的 `train_vote`。batch=128，`k=128`，`margin=1`，`bound=10^9`。

这五条可以出现在同一张 `unique_max_argmax` 表里。D 与 N1 是「同特征下更自由的线性读出能到多高」，用来自证诚实，不当作外部 SNN 对手。

---

## 2. 率编码深度脉冲网（判决：rate）

**率编码**：在固定时间步 \(T\) 里让神经元反复发放，用平均发放（或平均膜电位读出）当类别分数。

### TET（Temporal Efficient Training，时间高效训练）

- 论文：Deng, Li, Zhang, Gu, ICLR 2022。
- 代码：本地 `third_party/temporal_efficient_training` 的官方 `TET_loss` 与 LIF 层；静态图包装在 `snn_cuda/baselines/tet_static.py` 的 `StaticVGGSNN`。
- 结构：VGG 风格卷积脉冲网，输入 MNIST/Fashion-MNIST 为 1×28×28，时间步 \(T=6\)，读出对时间维做平均再 argmax。
- `metric_kind`：`rate`。
- 优化：Adam，学习率 0.001，余弦退火；损失为官方 TET 重加权交叉熵（`means=1.0`，`lamb=1e-3`）。
- 与 TC-CRP **架构不同**、**判决不同**、**特征不同**。只进 Pareto 图，标 `not_matched`。
- 本阶段 P1 按协议锁 \(N=20\)，不再沿用该脚本默认的 150 轮。旧 `runs/compare/tet/` 的 150 轮数字不复制。

### OTTT（Online Training Through Time，沿时间的在线训练）

- 论文：Xiao et al., NeurIPS 2022。
- 本地 `third_party/OTTT-SNN` 目录为空。Phase 0 **跳过**（`skip_log.json`）。拉取官方代码须计划 §10 批准。

---

## 3. 严格 TTFS（判决：strict_ttfs）

**严格 TTFS**：谁先发放谁赢；没有发放（静默）或多个单元同一最早时刻（并列）都算错。

### STiDi-BP

- 论文：Mirsadeghi et al., Neurocomputing 2021；卷积扩展见 2023 报告的 MNIST 99.2%、Fashion-MNIST 92.8%。
- 本地实现：`snn_cuda/baselines/stidi_bp.py`（无官方源码，按论文复现）。
- `metric_kind`：`strict_ttfs`，时间窗 \(T=100\)。
- 处理：先跑诊断脚本。验证准确率若远低于原文工作点，则移出主表。禁止把旧对比里的 0.3982 当作对手成绩。

### ETTFS

- 论文：Che et al., ICML 2026 spotlight。官方代码 `github.com/CheKaiWei/ETTFS`。
- Phase 0 **跳过**：克隆须计划 §10 批准。获准后按官方脚本的判决与 \(T\) 再填本表。

---

## 4. 明确不跑

| 方法 | 原因 | 标记 |
|---|---|---|
| SLTT / BP4SNN | 官方代码未确认；克隆须批准 | 跳过 |
| Spikformer / QKFormer / SpikingResformer | CIFAR/ImageNet 级，6 GB 显存不够 | `not_matched` |
| T-RevSNN | 原文在 6×A100 上报告，本地不可比 | `not_matched` |
| S2-STDP 家族 | 判决为官方延迟编码 + 卷积脉冲特征；本阶段名单未列入 P1 | 本阶段不跑 |
| 事件数据集 DVS128 Gesture | 下载须批准 | 跳过 |

---

## 5. 图上必须标注的四件事

Pareto 图每个点/每条曲线标注：

1. `metric_kind`（四种判决之一）
2. `architecture`（单层线性 / VGG-SNN / 其它）
3. `n_params`（可训练参数个数）
4. `time_steps`（脉冲仿真长度；TC-CRP 家族为 1）

缺一项不得进入正式图。
