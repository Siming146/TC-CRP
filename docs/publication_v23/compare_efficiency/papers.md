# 2020+ SNN 训练方法文献表（对比候选池）

> 创建：2026-09-17。用途：为 `PLAN.md` §2 的组 A/B/C 提供候选池。
> **本文不是查新结论，也不是完整综述。** 检索为定向覆盖，不等于穷尽。
> **执行 AI 必须重新核对每一个数字后才可写入正式对比表。**

---

## 0. 核实状态说明（三级）

| 标记 | 含义 |
|---|---|
| `[V1]` | 本轮已打开一手来源（OpenReview forum / arXiv 页面或 PDF / 官方 GitHub）核对元数据或数字 |
| `[V2]` | 仅元数据（标题/作者/年份/出处/标识）经一手来源核对，**数字未核对** |
| `[V3]` | 本轮**未**核对，仅有二手线索（检索摘要、综述引文表）。**禁止直接入正式表** |

**入正式表的硬性要求**：每个数字附 `URL + 原文英文引用片段`；无法核实标 `[UNVERIFIED]`。

---

## 1. 主候选：TTFS 专项与直接训练效率

| 方法 | 标题 / 作者 | 出处 | 标识 | 报告准确率 | 报告训练成本 | 本地可跑 | 核实 |
|---|---|---|---|---|---|---|---|
| **ETTFS** | *Efficiently Training Time-to-First-Spike Spiking Neural Networks from Scratch* / Kaiwei Che, Zhengyu Ma, Yifan Huang, Peng Xue, Li Yuan, Wei Fang, Yonghong Tian | **ICML 2026 spotlight**, PMLR 306 | OpenReview `3EcT46wsdc`；代码 `github.com/CheKaiWei/ETTFS` | MNIST **99.48** / F-MNIST **92.90** / CIFAR10 **90.56** / CIFAR100 **70.29** / DVS Gesture **95.83** | 声明"stabilizes and accelerates training"、"reduces latency"；**未核到具体墙钟数字** | ✅ 需拉代码 | `[V1]` 元数据+准确率 |
| **SLTT (BP4SNN)** | *Towards Memory- and Time-Efficient Backpropagation for Training Spiking Neural Networks* / Meng et al. | **ICCV 2023** | `arXiv:2302.14311`；DOI `10.1109/ICCV51070.2023.00567`；官方 PDF `zhouchenlin.github.io/Publications/2023-ICCV-BP4SNN.pdf` | 待核 | 声明 **内存降 >70%、训练时间降 >50%**（vs BPTT）；Table 3 为 per-epoch 训练内存与时间对比 | ❓ 需确认官方代码 | `[V2]` 元数据；成本声明为二手 |
| **Göltz first-spike** | *Fast and energy-efficient neuromorphic deep learning with first-spike times* / Julian Göltz et al. | **Nature Machine Intelligence** 3:823–835, **2021**（注意：**不是** Nature Communications） | `arXiv:1912.11443` | 待核 | 待核 | ❓ | `[V2]` 元数据（venue 经检索核对，**出版年份 2021 vs arXiv 2019 需再确认**） |
| **STiDi-BP** | *STiDi-BP: Spike time displacement based error backpropagation in multilayer spiking neural networks* / Mirsadeghi, Shalchian, Kheradpisheh, Masquelier | **Neurocomputing** 439:302–316, **2021** | `arXiv:2108.13621`；HAL `hal-04079767` | MNIST **99.2** / F-MNIST **92.8**（卷积 CSNN；**待原文复核**） | 待核 | ⚠️ **仓库内复现失败**：MNIST 0.3982 / F-MNIST 0.1432 / CIFAR 0.1159 | `[V3]` 数字仅来自仓库 `baseline.md` |

---

## 2. 直接训练 · 效率导向（2020+）

| 方法 | 标题 / 作者 | 出处 | 标识 | 报告准确率 | 报告训练成本 | 本地可跑 | 核实 |
|---|---|---|---|---|---|---|---|
| **TET** | *Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting* / Deng, Li, Zhang, Gu | **ICLR 2022** | — | 仓库已复现：MNIST **0.9968** / F-MNIST **0.9493** | 仓库实测 13585 s / 150 轮（MNIST）；12315 s / 150 轮（F-MNIST），T=6 | ✅ `third_party/temporal_efficient_training` | `[V1]` 仓库产物 |
| **OTTT** | *Online Training Through Time for Spiking Neural Networks* / Xiao, Yang, Yan et al. | **NeurIPS 2022** | — | 待核 | 待核（在线、低内存） | ⚠️ `third_party/OTTT-SNN` 已 vendored，**未跑** | `[V3]` |
| **FPTT** | *Accurate online training of dynamical spiking neural networks through forward propagation through time* / Yin, Corradi, Bohté | **Nature Machine Intelligence** 5(5):518–527, **2023** | DOI `10.1038/s42256-023-00650-4` | 待核 | 待核（在线训练） | ❓ 需确认官方代码 | `[V2]` 元数据（经 NeuroTrain 引文表） |
| **Rate-based BP** | *Advancing Training Efficiency of Deep Spiking Neural Networks through Rate-based Backpropagation* | **NeurIPS 2024** | `arXiv:2410.11488`；代码 `github.com/Tab-ct/rate-based-backpropagation` | 待核 | 待核（训练效率为主题） | ❓ | `[V2]` 元数据 |
| **STBP-tdBN** | *Going Deeper With Directly-Trained Larger Spiking Neural Networks* / Hanle Zheng, Yujie Wu, Lei Deng, Yifan Hu, Guoqi Li | **AAAI 2021** | `arXiv:2011.05280` | 待核 | 待核 | ❓ | `[V2]` 元数据 |
| **T-RevSNN** | *High-Performance Temporal Reversible Spiking Neural Networks with O(L) Training Memory and O(1) Inference Cost* | **ICML 2024** | `arXiv:2405.16466` | 待核 | 在 **6× NVIDIA A100-40GB** 上报内存与训练时间 | ❌ 硬件不可比 | `[V2]` 元数据 |
| **TSSL-BP** | *Temporal Spike Sequence Learning via Backpropagation for Deep Spiking Neural Networks* / Zhang, Li | **NeurIPS 33, 2020** | — | 待核 | 待核 | ❓ | `[V3]` |
| **SEW ResNet** | *Deep Residual Learning in Spiking Neural Networks* / Fang, Yu, Chen, Huang, Masquelier, Tian | **NeurIPS 34, 2021**, pp. 21056–21069 | — | 待核 | 待核 | ❓ | `[V2]` 元数据（经 NeuroTrain 引文表） |
| **Dspike** | *Differentiable Spike: Rethinking Gradient-Descent for Training Spiking Neural Networks* / Li et al. | **NeurIPS 2021** | — | 待核 | 待核 | ❓ | `[V3]` |

---

## 3. 非反向传播 / 本地学习规则（对判决口径差异最敏感的一类）

| 方法 | 标题 / 作者 | 出处 | 标识 | 报告准确率 | 报告训练成本 | 本地可跑 | 核实 |
|---|---|---|---|---|---|---|---|
| **Forward-Forward SNN** | *Backpropagation-free Spiking Neural Networks with the Forward-Forward Algorithm* | 2025 | `arXiv:2502.20411` | MNIST **98.69**（784-2000-2000）/ F-MNIST **90.27** / CIFAR-10 **54.04** / N-MNIST 96.13–97.26 / SHD 77.87 | 300 轮 / 500 轮；batch 4096；T=10；未报墙钟 | ❓ | `[V1]` 数字（经 arXiv HTML 结果表） |
| **NeuroTrain** | *NeuroTrain: Surveying Local Learning Rules for Spiking Neural Networks with an Open Benchmarking Framework* / Caviglia, Marostica, Bardini, Savino, Di Carlo | **Neurocomputing** | `arXiv:2605.15058v1`（14 May 2026） | 见其 §5 基准表（**本轮未提取**） | 见其 §5（**本轮未提取**） | ✅ snnTorch 框架，可复用 | `[V2]` 元数据；结果表未提取 |
| **EXODUS** | *EXODUS: Stable and efficient training of spiking neural networks* / Bauer, Lenz, Haghighatshoar, Sheik | **Frontiers in Neuroscience** 17, 2023 | DOI `10.3389/fnins.2023.1110444` | 待核 | 待核 | ❓ | `[V2]` 元数据（经 NeuroTrain 引文表） |
| **S2-STDP / S2-STDP+PCN / SS-TDP / R-STDP** | CSNN 家族（Goupy et al. 等） | — | 仓库 `third_party/snn-pcn` | 仓库已复现：CSNN-128 MNIST S2-STDP+PCN **0.9863** / F-MNIST **0.8708** / CIFAR R-STDP **0.6680** | 仓库实测 15337 s / 20008 s / 21373 s | ✅ 已跑 | `[V1]` 仓库产物 |
| **Synaptic balancing** | Stock et al. | 2022 | 仓库 `third_party/synaptic-balancing` | 仓库复现：MNIST 0.7425 / F-MNIST 0.5386 / CIFAR 0.2553 | 仓库实测 ~300–360 s / 20 轮 | ✅ 已跑 | `[V1]` 仓库产物 |

---

## 4. 2024–2026 其他检索命中（**未核实，仅备查**）

以下来自检索页面的会议清单，**元数据与数字均未核对**，列为 `[V3]`。除非 `PLAN.md` §2 明确纳入，否则**不入正式表**：

- *Adaptive Fission: Post-training Encoding for Low-latency Spike Neural Networks*（NeurIPS 2025）
- *Training High Performance Spiking Neural Networks by Temporal Model Calibration*（ICML 2025）
- *Time to Spike? Understanding the Representational Power of Spiking Neural Networks in Discrete Time*（ICML 2025, `arXiv:2505.18023`）
- *Temporal Flexibility in Spiking Neural Networks*（ICLR 2025）
- *Spatio-Temporal Approximation: A Training-Free SNN Conversion for Transformers*（ICLR 2024）
- *Q-SNNs: Quantized Spiking Neural Networks*（ACM MM 2024）
- *Integer-Valued Training and Spike-Driven Inference SNN for Object Detection*（ECCV 2024, `arXiv:2407.20708`, 代码 `BICLab/SpikeYOLO`）
- *Accuracy-efficiency trade-offs in spiking neural networks: A Lempel-Ziv perspective*（ScienceDirect 2026）— **主题与本计划高度相关，值得优先核实**
- *Temporal single spike coding for effective transfer learning (TS4TL)*（PMC12485146）

---

## 5. 明确排除（写进报告限制）

| 类别 | 代表 | 排除理由 |
|---|---|---|
| Transformer 类 SNN | Spikformer / Spikformer v2 / QKFormer / SpikingResformer / Meta-SpikeFormer | CIFAR-10/ImageNet 级，**6 GB 显存不够** |
| 多卡大规模训练 | T-RevSNN（6×A100） | 硬件不可比 |
| ANN→SNN 转换 | 各类 conversion 方法 | 训练范式不同（无直接训练），且转换本身不涉及单位修改预算 |

---

## 6. 覆盖遗漏（必须随报告披露）

- 专利、芯片白皮书、未开放附录
- 2026-09-17 之后出现的预印本
- NeuroTrain §5 的结果表本轮**未提取**（执行 AI 应优先补，它是最现成的同条件基准）
- SLTT 的官方代码是否存在本轮**未确认**
- Göltz et al. 的**出版年份**（arXiv 2019 vs Nature MI 2021）需再确认

**不能把"本轮没搜到"写成"前人没做过"。**

---

## 7. 检索日志

- 检索日期：**2026-09-17**
- 使用工具：`web_search`、`read_page`（web_fetch 对 openreview.net / nature.com 因 DNS 解析为内网地址被拒，改用 read_page）
- 检索词：`spiking neural network direct training survey 2024 2025 high citation accuracy latency`；`first-spike time spiking neural network training efficiency Goeltz Nature Communications 2021`；`SNN training benchmark comparison training time GPU efficiency 2023 2024 CIFAR-10 ImageNet`；`local learning spiking neural network training efficiency 2023 2024 highly cited`；`"Going Deeper With Directly-Trained Larger Spiking Neural Networks" STBP tdBN AAAI 2021 citations`；`spiking neural network training time comparison BPTT memory efficient backpropagation training cost 2023 2024`；`highly cited spiking neural network supervised training papers 2021 2022 2023 citation count`；`SNN training efficiency comparison wall-clock training time per epoch TET OTTT SLTT STBP reported GPU hours`
- 打开的一手来源：OpenReview `3EcT46wsdc`（forum + PDF）；`arXiv:2605.15058v1` HTML；`arXiv:2502.20411v1` HTML；`arXiv:2405.16466v1` HTML
- 仓库内已核实产物：`snn_cuda/runs/compare/{tet,stidi_bp,tccrp,synaptic_balancing, s2stdp*, sstdp*, rstdp*}/`
