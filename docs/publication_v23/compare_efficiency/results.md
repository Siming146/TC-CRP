# 准确率 × 训练时间：Phase 0 实验记录

> 日期：2026-09-17。状态：**只完成协议冻结、检查与 2 轮 × 200 样本通路**。P1 等轮数与 P2 等墙钟尚未开始。
> 本文件里的准确率数字来自 200 条训练样本、20 条验证样本，**不能当作正式成绩**。图 `accuracy_vs_time.png` 标题已写明这一点。

---

## 实验数据集 / 模拟环境

| 代号 | 一句话 |
|---|---|
| MNIST | 28×28 手写数字，10 类。Phase 0 smoke 用其中 200 条训练样本。 |
| Fashion-MNIST | 28×28 服装图像，10 类。本阶段未跑。 |
| KMNIST | 本地已有。本阶段未跑。 |
| DVS128 Gesture | 事件相机手势。下载须计划第 10 节批准，未取。 |

TC-CRP 家族把像素编成量化首达时刻（每个像素一个整数时间，静默记哨兵 1024）。TET 把灰度图沿时间维重复 6 步，走率编码卷积脉冲网。两套输入不同。

---

## 实验标准

| 名称 | 怎么算 | 哪里看 | 方向 |
|---|---|---|---|
| 验证准确率 | 验证划分上判对比例 | 各 JSON 的 `selected_val_acc`；曲线 y 轴 | 高更好 |
| 端到端墙钟 | 特征提取秒数 + 训练秒数 + 验证秒数 | `end_to_end_seconds`；曲线 x 轴 | 低更快 |
| 判决口径 `metric_kind` | 见 `protocol.md` 第 3 节四类 | 每条 JSON | 同类才可排名 |

**唯一最大 argmax**：线性得分取唯一最大，并列算错。TC-CRP 的 A/H2/CUM 与同特征天花板使用这一口径。

**率编码**：时间窗内平均发放再取最大。TET 使用这一口径，图上标 `not_matched`。

同口径才能排名。Phase 0 没有正式排名表。效率只接受本机实测，没有写入任何论文报告的训练时间。

开发期测试集调用次数必须为 0。smoke 六条产物的 `test_eval_calls` 均为 0。

---

## 实验环境

- GPU：NVIDIA GeForce RTX 4050 Laptop（显存约 6.4 GB）
- Python 3.8.5，torch 2.4.1+cu121
- batch=128
- TC-CRP 权重 int32、得分 float64；TET 为 fp32
- 种子：smoke 仅 2026

算子级补充：在 batch=128、特征维 784 上，一次「投票 + 方法 A 配对」的 CUDA event 中位数约为 **2.75 ms**。这只说明单步算子很快，不能代替端到端墙钟。

---

## 待对比工作

| 代号 | 论文 | 出处 | 代码 | 本阶段状态 |
|---|---|---|---|---|
| **A / H2 / CUM** | 本仓库现行身份 | — | `run_publication_v23.py` 的 `train_vote` | smoke 已通 |
| TET | Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting | ICLR 2022 | `third_party/temporal_efficient_training` | smoke 已通；`metric_kind=rate` |
| `float_linear_free` | 同特征无约束浮点线性 | 历史对照 D | 本入口内 SGD 铰链 | smoke 已通 |
| `perceptron_multiclass` | 同特征多类感知机 | 历史对照 N1 | 本入口内投票累加 | smoke 已通 |
| STiDi-BP | STiDi-BP: Spike time displacement based error backpropagation | Neurocomputing 2021 | 仓库复现 `stidi_bp.py` | 诊断后**移出主表** |
| ETTFS | Efficiently Training Time-to-First-Spike Spiking Neural Networks from Scratch | ICML 2026 | 须克隆官方仓库 | 跳过，待批准 |
| OTTT | Online Training Through Time for Spiking Neural Networks | NeurIPS 2022 | `third_party/OTTT-SNN` 为空 | 跳过，待批准 |
| SLTT | Towards Memory- and Time-Efficient Backpropagation for Training Spiking Neural Networks | ICCV 2023 | 官方代码未确认 | 跳过，待批准 |

旧目录 `snn_cuda/runs/compare/` 未改动（其中 `tccrp` 仍是 2026-09-13 的旧身份产物）。未从该目录搬数字。

---

## 对比实验（Phase 0 通路）

**目的**：确认新入口跑的是现行 A/H2/CUM，计时字段齐全，跨口径不会被写进同一张排名表。

**流程**：MNIST，2 轮，最多 200 条训练样本，验证比例 0.1（约 20 条）。同特征家族共享一次编码墙钟（约 6.16 s），避免后跑的方法把特征代价记成缓存加载的接近 0 秒。TET 单独加载 torchvision MNIST。

**检查**（`snn_cuda/runs/publication_v23/compare_efficiency/checks/summary.json`）全部通过：

1. TC-CRP 走 `train_vote`，一步更新与 v22 的 `apply_A` 一致；进程未加载旧 `run_tccrp` 模块
2. A/H2/CUM/两个天花板的 `feat_sha` 与 `split_hash` 相同
3. 计时十个字段齐全
4. 没有 `paper_train_seconds` 一类论文时间键
5. `metric_kind` 属于四类之一
6. smoke 无测试集准确率

**通路数字**（正式比较请等 P1/P2；本表不加粗「最优」）：

| 方法 | 判决 | 参数量 | T | 验证准确率 | 特征秒 | 训练秒 | 端到端秒 |
|---|---|---|---|---|---|---|---|
| **A** | unique_max_argmax | 7840 | 1 | 0.50 | 6.16 | 1.60 | 7.92 |
| **H2** | unique_max_argmax | 7840 | 1 | 0.60 | 6.16 | 0.53 | 6.70 |
| **CUM** | unique_max_argmax | 7840 | 1 | 0.55 | 6.16 | 0.48 | 6.65 |
| float_linear_free | unique_max_argmax | 7840 | 1 | 0.30 | 6.16 | 0.48 | 6.65 |
| perceptron_multiclass | unique_max_argmax | 7840 | 1 | 0.30 | 6.16 | 0.06 | 6.23 |
| tet | rate（not_matched） | 4549258 | 6 | 0.25 | 17.81 | 52.07 | 70.28 |

TET 峰值显存约 5.63 GB，接近 6 GB 上限。P1 全量时若 OOM，只许降 batch 并登记。

图：`snn_cuda/runs/publication_v23/compare_efficiency/accuracy_vs_time.png`。左簇是同特征家族，右簇是 TET。这是通路轨迹。

---

## 消融实验

未做。CUM 相对 H2 的 20 轮诊断属于 V2.3 Q0–Q4，不在本阶段重跑。

---

## 参数敏感性分析

未做。

---

## 其它实验

### STiDi-BP 复现诊断

2 轮 × 200 样本，严格 TTFS，时间窗 100。验证准确率 **0.101**（接近乱猜），静默率 0，并列率 0，输出层平均发放时刻约 43.5。文献背景中的卷积 MNIST 工作点是 0.992。判定：**移出主表**。旧对比里的 0.3982 仍不得当作对手。诊断 JSON 在 `checks/stidi_verdict_mnist.json`。

### 跳过清单

见 `snn_cuda/runs/publication_v23/compare_efficiency/skip_log.json`：ETTFS、SLTT、OTTT、事件数据、`publication_v24` 目录均未执行。

### P1/P2 入口锁

无 `--i_accept_gpu_budget` 时 P1/P2 直接退出（已实测退出码 2）。

---

## 哪条结论已验证 / 哪条只是猜想 / 哪条没做

**已验证**

- 既有 `runs/compare/` 不能作为现行身份的准确率或训练时间证据（旧身份 MNIST 0.6368、无有效训练时间、STiDi 复现失败）。本阶段未改那些文件。
- 新入口调用的是 `run_publication_v23.train_vote` 的 A/H2/CUM，一步权重与 v22 `apply_A` 一致。
- 同特征家族共享 `feat_sha` 与 `split_hash`。
- 效率 JSON 不含论文报告时间字段；字段齐全。
- TET 与 TC-CRP 判决不同，产物带 `not_matched=true`。
- STiDi-BP 在 smoke 预算内验证 0.101，不能当作原文工作点的对手。
- `third_party/OTTT-SNN` 为空。
- P1/P2 在未接受 GPU 预算时不会开跑。

**猜想（smoke 不能证实）**

- 全量数据、20 轮之后，单层 TC-CRP 仍会明显比 VGG-SNN 的 TET 更快。
- 全量之后 TET 准确率会远高于 TC-CRP（历史 150 轮本地 TET 约 0.9968，历史 A 约 0.8878；那些数字属于别的协议，本阶段尚未重测）。
- P1 锁 \(N=20\) 足够画出稳定的位置关系。

**没做**

- P1 等轮数（计划：MNIST + Fashion-MNIST，三种子，\(N=20\)）
- P2 等墙钟（计划：每方法每数据集 60 分钟）
- 拉取 ETTFS / SLTT / 填入 OTTT
- 下载事件数据集
- KMNIST、CIFAR-10、Transformer 类脉冲网
- 五种子区间与 Bonferroni 校正
- 正式测试集数字
- 能耗、器件、片上优势（协议禁止从本阶段数字推断）
- 新建 `docs/publication_v24/`
