# snn_cuda —— TC-CRP 的 CUDA 实现（长时间步 TTFS 脉冲网络）

本目录是仓库**唯一的主线**：TC-CRP（Temporal Competition under a Conserved Receptor Pool，守恒受体池下的时间竞争学习）。

> **现行身份（2026-09-15 V2）**：主实验对象是 `raw_ttfs` 上的单层零和整数读出 + 得分唯一最大 argmax。对照入口 `snn_cuda.experiments.run_novelty_v2`，产物 `runs/novelty_v2/`。证据：`../docs/novelty_evidence_v2.md` 与 `docs/results_mechanism.md` §6.65。下文表格里的严格 TTFS 解码、生物物理 LIF 前向与隐藏层冻结，是历史实现说明。

> 机制方案见 `../tc_crp.md`；创新点与证据边界见 `../insight.md` 文首；**机制对照数字以 `docs/results_mechanism.md` 为准**；外部工作对比见 `docs/results.md`（该文件含用户修改，本轮未覆盖）；历史诊断见 `docs/diagnosis.md`。

## 1. 这一线在做什么

| 环节 | 做法 |
|---|---|
| **神经元** | **生物物理 LIF**，参考 Shiu 等 2024《A Drosophila computational brain model reveals sensorimotor processing》的三方程：膜电位朝 $V_\text{resting}+g$ 指数衰减（膜时间常数 $T_\text{mbr}$）、突触电导 $g$ 以 $\tau$ 指数衰减、发放时 $g\leftarrow g+w$ 并进入不应期。整数定点适配：1 个时间步 = 1 ms、电位以 $V_\text{resting}$ 为基准且以 1/16 mV 为单位。旧的「整数周期泄漏」模型（`--neuron_model leak`）**已删除**：它在隐藏层把并列率推到 0.58–0.98、首脉冲全挤在 $t\approx54$（§6.5），在输出层遇到宽输入时退化为"靠最早几条线越阈"，且从未有过准确率有效的实验记录（155 个 run 全部是 bio）。现在 `neuron_model` 只接受 `bio`，传其它值会直接报错 |
| **编码** | 图像用**量化时间编码**：像素值决定它落在哪个时间段的中点、每个像素只发一个脉冲（越亮越早），因此**首脉冲时刻直接携带灰度**。中点式速率码（像素值 = 脉冲数）保留为对照，它在我们的机制下会让首脉冲退化 |
| **权重** | 带符号整数，**每个神经元的输入权重之和恒为 0**（零和守恒）。因此电流只依赖输入的相对模式 $I_i(t)=\sum_j\mu_{ij}(x_j-\bar x)$，对共模免疫，也不可能出现"权重总量被整体推大/推小"的塌陷 |
| **学习** | 票数聚合（整个 batch 的多数意见）→ **守恒的成对单位转移**（某条线 $+1$、另一条 $-1$，行和不变）。**不使用任何梯度、链式法则或损失导数** |
| **立场** | 输出层：**纯名次竞争**——正确类被抢就提前、错误类比正确类早才推迟、正确类一旦静默就无条件提前（静默保护，否则全体静默会成为吸收态）。隐藏层：权重值贡献差投票（**实测有害，当前一律冻结**，见 §5） |
| **解码** | 严格 TTFS：最先发放的输出神经元给出预测；**静默与并列都算错** |

## 2. 推荐主线与结果（§6.64）

| 项目 | 值 |
|---|---|
| 数据 | MNIST / Fashion-MNIST 全量（train 53100 / val 5900 / test 10000，验证选轮，测试只评一次） |
| 结构 | **784 → 10**（编码器逐输入线首脉冲时刻 → 守恒整数读出，**无隐藏层**） |
| 时间 | T = 1024（1 步 = 1 ms） |
| 超参 | $V_\text{th}=24$、$\tau_\text{ticks}=200$、$T_\text{mbr}=20$、$n_\text{refract}=2$、$k=128$ |
| 配对策略 | `topk`，**显式** stable 并列裁决（§6.59 的修复） |
| 权重上界 | **无**（`--bound 1e9`；比较器仍在，只是永不触发，§6.63） |
| 判决 | 整数 argmax（`tccrp_score_argmax`），全整数、无浮点承载 |
| 训练 | 100 轮，batch 128 |
| **测试精度（5 seed）** | **MNIST 0.8878 ± 0.0033**；**Fashion-MNIST 0.7831 ± 0.0057** |

两者都**高于**旧的任意并列裁决结果（0.8819 / 0.7610），且用的是显式、与硬件无关的裁决。
逐格详表见 `runs/gpt_plan/FINAL_TABLE.md`，完整机制记录见 `docs/results_mechanism.md` §6.64。
同配置在 `runs/novelty_v2/` 由方法 A 复核；相对适配多类感知机与无约束浮点线性读出的对照见 §6.65。novelty_v2 协议的点积用 float64 承载。

> **不要**再引用本节旧版里的 0.6265（严格 TTFS 判决、冻结 784 隐藏层、40 轮）——
> 那是换判决规则之前的口径，且受 §6.59 的并列裁决问题影响。

## 3. 目录结构

```text
snn_cuda/
  csrc/
    snn_common.cuh   旧前向的神经元语义（整数周期泄漏）与无状态 counter RNG
    lif_bio.cu       生物物理 LIF 前向（CSR 版 + 稠密版，支持逐神经元阈值）—— 当前默认
    lif_fc.cu        旧前向：事件驱动 CSR 版 + 稠密版（对照用）
    lif_conv.cu      卷积前向（直接卷积，权重常驻共享内存；学习未实现）
    tccrp.cu         TC-CRP 学习：票数聚合 + 守恒整数转移
    binding.cpp      pybind11 绑定（仅转发参数）
  snn_cuda/
    ext.py           libtorch 扩展的编译与加载
    encoding.py      量化时间编码 / 中点式速率码 / 事件重标定 / 连续特征
    tccrp.py         TCCRPConfig / ConservedIntegerLayer / TCCRPTrainer
    data.py          MNIST / Fashion-MNIST / KMNIST 与事件数据集加载
    visualize.py     自包含 HTML 播放页面（黑底、灰=无脉冲、白=脉冲、逐时间步）
    experiments/run_tccrp.py   训练、阈值扫描（--calibrate）与结果 JSON
  tests/             机制测试（守恒不变式、转移算子、逐位确定性、严格判决、两种编码）
  tools/             论文 PDF 文本提取、强制重建后跑实验
  docs/              design.md（设计）/ results.md（数字）/ diagnosis.md（历史诊断）
  runs/tccrp/        实验结果 JSON
```

## 4. 编译与运行（WSL / Linux）

前置：`python 3.8+`、`torch 2.4.1+cu118`、`nvcc 11.x`（本机 `/usr/local/cuda-11.7`）、`gcc 9`、`ninja`。

```bash
cd snn_cuda

# 强制重建扩展 + 跑机制测试（改了 .cu 或源文件清单之后必须重建）
bash tests/rebuild_tccrp.sh

# 强制重建后直接跑一个实验（不跑测试，避免测试失败阻塞实验）
bash tools/run_after_rebuild.sh --tag smoke --max_train 1024 --epochs 2

# 当前最好配置（全量 MNIST、40 轮、冻结隐藏层）
bash tests/run_tests.sh snn_cuda/experiments/run_tccrp.py \
    --tag best --max_train 60000 --epochs 40 --batch 128 \
    --mu_max 4 --tau_ticks 200 --v_th 16 --v_th_hidden 8 --theta_spread 4 --freeze_hidden

# 阈值扫描（只做前向，用于标定）
bash tests/run_tests.sh snn_cuda/experiments/run_tccrp.py --calibrate \
    --cal_thetas_h 8 16 32 --cal_thetas_o 4 8 16
```

## 5. 已知边界与未解决项（务必照实引用）

1. **隐藏层学习规则当前有害**：开启后全量配置的测试精度从 0.49 掉到 0.013，并把网络推向全静默（静默率 0.985）。因此当前一律用 `--freeze_hidden`（随机时间特征 + 只训输出层）。这是首要待解决问题，见 `docs/results.md` §6.6。
2. **精度 0.6265，尚未达到可用线 0.85**。静默（0.112）与并列（0.121）在严格判决下都算错，它们合计吃掉了 23% 的样本。
3. **卷积层只有前向**，学习未实现；多层（>2 层）的守恒转移未验证。
4. 每层输出神经元数上限 1024（block 维度）；共享内存上限 48 KB（CSR 路径）。
5. 论文 LIF 的 $T_\text{dly}$（1.8 ms 突触延迟）没有单独建模，折算进了突触衰减常数。
6. 不要把本文档里的任何数字当作对外结论：**一切数字以 `docs/results.md` 与 `runs/tccrp/*.json` 为准**。
