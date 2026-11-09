# TC-CRP：守恒受体池下的时间竞争学习

> **最新交接（2026-09-17 / V2.3）**：唯一新任务见 [gpt_plan.md 的 Q0–Q4](gpt_plan.md)：定向调研 → 历史累积与残差反馈诊断 → 最近邻有限对比 → 条件确认 → 贡献判断。V2 的 70 份对照、审计、V2.2 的 S0–S5 和 H1/H2 确认已有产物，不重跑。A 仍为稳定参照，H2 为候选。用户已确认借鉴/适配/消融不自动违反创新边界，但不能把前人结论直接当创新。本次仅更新计划，新 Q0–Q4 尚未执行；恢复入口为 [V2.3 NEXT](docs/publication_v23/NEXT.md)。

> **现行身份（2026-09-15 V2 收口）**：研究对象是输入线首脉冲时刻（`raw_ttfs`）上的单层分类器——每行权重和为零的带符号整数、按任务投票做的成对 ±1 转移、得分唯一最大 `argmax`。R0 关卡为 conditional-go。短周期对照见 [docs/novelty_evidence_v2.md](docs/novelty_evidence_v2.md) 与 `snn_cuda/docs/results_mechanism.md` §6.65：方法 A 复核了历史 MNIST / Fashion-MNIST 的 5-seed 数字；同特征下无约束浮点线性读出与适配多类感知机更高；随机配对接近乱猜；公共偏移抵消由零和行共享。当前不包装新学习规则、不恢复严格输出 TTFS / 隐藏层 / STA 全流程。具体创新硬边界仍待用户写入 `must.md`。执行入口：[gpt_plan.md](gpt_plan.md) V2；新实验只写 `snn_cuda/runs/novelty_v2/`。下文关于严格输出 TTFS、隐藏层信用、全程 CUDA 与亮度免疫的旧概述是历史叙述，不能当作现行主线。

本仓库现在只保留一条研究主线：**TC-CRP**（Temporal Competition under a Conserved Receptor Pool，守恒受体池下的时间竞争学习）。它是一个基于**首脉冲时刻**（TTFS，time-to-first-spike）的脉冲神经网络学习方法，全部前向与学习算子用 libtorch/C++/CUDA 实现，在 GPU 上一次内核跑完整个时间轴，Python 侧没有逐时间步、逐样本的循环。

三句话说明它是什么：

1. **判决**：每个神经元每个样本最多发一个脉冲是有意义的输出，**最早发放的神经元给出预测**；静默与并列都算错（严格 TTFS）。
2. **权重**：带符号整数，**每个神经元的输入权重之和恒为 0**。因此神经元电流只依赖输入的相对模式（$I_i(t)=\sum_j\mu_{ij}(x_j(t)-\bar x(t))$），对输入整体变亮/变暗（共模）结构上免疫，也不可能出现"权重总量被整体推大或推小"的塌陷。
3. **学习**：不做任何梯度、链式法则或损失求导，只做**成对的单位转移**（某条突触 $-1$、另一条 $+1$，每行之和不变）。转移方向由**时间竞争立场**决定：输出层比较首脉冲时刻与目标时刻的先后；隐藏层只用权重值与标签做"对正确类的支持 vs 对错误类的支持"投票。

它同时是**这一机制第五次迭代**的结果。前四代机制（非负整数三因子 Hebb、TET 时间误差、Dale 双通路、STCL 时间竞争）都已弃用，**它们的代码已从工作树删除**，以免与新实现互相污染；历史记录保留在 git 历史与 `experiment_result.md` / `snn_cuda/docs/diagnosis.md` 等文档中。

## 方法边界（当前主线的硬约束）

| 环节 | 做法 |
|---|---|
| 编码 | 图像用**中点式速率编码**：把整数时间轴 $[0,T-1]$ 等分成像素值 $v$ 份，第 $k$ 份取区间 $[\lfloor kT/v\rfloor,\lfloor(k+1)T/v\rfloor-1]$ 的中点发一个脉冲；$T=1024,v=2$ 时即 255 与 767。事件数据按训练集最大时刻线性重标定并保留全部事件。其它实值特征可选 `rate` / `latency` / `binary` |
| 前向 | 整数 LIF，全 $T$ 步："累积 → 周期泄漏 → 硬阈值 → 硬重置"；全连接层有**事件驱动 CSR 内核**（输入层）与**稠密共享内存内核**（隐藏层），卷积层有直接卷积内核 |
| 权重 | $\mu\in\mathbb{Z}$，$-\mu_{\max}\le\mu_{ij}\le\mu_{\max}$，且 $\sum_j\mu_{ij}=0$ |
| 学习 | 票数聚合（整个 batch 的多数意见）→ 守恒转移（票数最高的 $k$ 条线 $+1$、最低的 $k$ 条线 $-1$，每对成对执行） |
| 语言 | 时空代数的三个最小门：`+1`（延迟/分级）、`∧`（取最早）、`≺`（判先后） |
| 硬件语义 | 只需要计数器与比较器，不需要乘法器与浮点 ALU |
| 解码 | 严格 TTFS：最先发放者胜；静默与并列都算弃答 |

明确**不主张**的内容（详见 `insight.md` §5）：首脉冲裁决、单脉冲时间编码、整数权重、权重归一化、三因子规则、资格迹、受体池这些概念都不是本工作首次提出；本工作主张的是"零和守恒作为学习算子的结构约束 + 整数守恒转移 + 无导数隐藏层信用分配 + 时空代数门级描述"这一组合。

## 仓库地图（2026-09-10）

```text
snn_cuda/                    唯一主线：TC-CRP 的 CUDA 实现、实验与文档
  csrc/
    snn_common.cuh           旧前向的神经元语义（整数周期泄漏）与无状态 counter RNG
    lif_bio.cu               **生物物理 LIF 前向**（参考 Shiu 等 2024，CSR 版 + 稠密版，支持逐神经元阈值）—— 当前默认
    lif_fc.cu                旧前向：事件驱动 CSR 版 + 稠密版（对照用）
    lif_conv.cu              卷积前向（直接卷积，权重常驻共享内存）
    tccrp.cu                 TC-CRP 学习：票数聚合 + 守恒整数转移
    binding.cpp              pybind11 绑定（仅转发参数）
  snn_cuda/
    ext.py                   libtorch 扩展的编译与加载
    encoding.py              三种模态的编码（图像中点式速率码 / 事件重标定 / 连续特征）
    csr.py                   稠密轨迹 <-> CSR 事件表
    decode.py                TTFS 严格解码与指标
    tccrp.py                 TCCRPConfig / ConservedIntegerLayer / TCCRPTrainer
    data.py                  MNIST / Fashion-MNIST / KMNIST 与事件数据集加载
    visualize.py             自包含 HTML 播放页面（黑底、灰=无脉冲、白=脉冲、逐时间步）
    experiments/run_tccrp.py 训练与验收入口（G1–G4）
  tests/                     编码测试与 TC-CRP 机制测试
  docs/                      design.md（设计）/ results.md（数字）/ diagnosis.md（历史诊断）
data/                        仓库自带的小数据集片段
third_party/                 对照仓库的 gitlink（工作树里克隆目录为空）
iclr2027/                    投稿模板与样式（旧 iclr_paper/ 已于 2026-09-22 按用户要求删除）
.agents/                     本地 agent 配置
```

根目录还保留一批**历史文档**：`chapter_1.md`–`chapter_5.md`、`experiment_plan.md`、`experiment_result.md`、`docs/evidence_status.md`、`research.md`、`search.md`。它们描述的是**已弃用的前四代机制**，只作历史记录，不要当作现状；其中仍然有效的部分（形式命题、失败诊断）已被 `insight.md` 与 `snn_cuda/docs/diagnosis.md` 吸收。

新主线的三份纲领性文档：

- `tc_crp.md`：机制方案参考书（守恒受体池、时间竞争立场、转移算子、超参、验证关卡、风险与退路）。
- `baseline.md`：已有工作对比清单（按类别逐条给出相似点、差异点、对比可用性与威胁等级）。
- `insight.md`：任务身份、与已有工作的相似与差异、真正立得住脚的创新点与证据边界、禁止宣称清单。

## 以哪份文档为准

| 问题 | 现行文档 | 不要当作现状 |
|---|---|---|
| 机制方案与超参 | `tc_crp.md` | 历史文档里的旧机制描述 |
| 任务身份与禁止表述 | `insight.md` 文首「现行身份」及 `docs/novelty_evidence_v2.md` | 旧机制的身份陈述（非负 µ、受体池预算、三因子 E/A/C） |
| 与已有工作的关系 | `docs/novelty_review_v2.md`、`baseline.md`（旧身份线索） | 任何"我们首次提出某某"的说法 |
| 实验数字（**机制对照权威**） | `snn_cuda/docs/results_mechanism.md`（含 §6.65）与 `docs/novelty_evidence_v2.md` | 历史文档与旧 JSON 里的准确率 |
| 与外部工作的对比 | `snn_cuda/docs/results.md` | 把它的数字当作本方法的精度 |
| 历史失败诊断 | `snn_cuda/docs/diagnosis.md` | 把旧结论套用到新机制上 |
| 仓库结构与操作入口 | 本 README | 已删除的 `hts/`、`spike_rt/`、`fast_mech/`、`time_ttfs_ds/`、顶层 `tests/`、顶层 `experiments/`、顶层 `runs/` |

## 编译与快速验证（WSL / Linux）

前置：`python 3.8+`、`torch 2.4.1+cu118`、`nvcc 11.x`（本机 `/usr/local/cuda-11.7`）、`gcc 9`、`ninja`。首次导入会自动编译扩展（约 1–3 分钟），之后命中缓存；改了 `.cu` 或源文件清单必须用强制重建。

```bash
cd snn_cuda

# 强制重建扩展 + 跑 TC-CRP 机制测试（G1 不变式、转移算子、位级确定性、严格判决）
bash tests/rebuild_tccrp.sh

# 只跑测试（不重建）
bash tests/run_tests.sh tests/test_tccrp.py

# 全部测试（编码 + TC-CRP）
bash tests/run_all.sh
```

## 运行实验

```bash
cd snn_cuda

# 强制重建扩展 + 跑机制测试（改了 .cu 或源文件清单之后必须重建）
bash tests/rebuild_tccrp.sh

# 强制重建后直接跑一个实验（不跑测试，避免测试失败阻塞实验）
bash tools/run_after_rebuild.sh --tag smoke --max_train 1024 --epochs 2

# 推荐主线（§6.64）：无隐藏层 + topk（显式 stable 并列裁决）+ 无权重上界
#   --feature_source raw_ttfs  编码器逐输入线首脉冲时刻（d=784，无隐藏层）
#   --pairing topk             **显式**并列裁决（§6.59 的修复；与旧隐式 CUDA 裁决不是一回事）
#   --bound 1000000000         无上界：上界比较器仍在，只是永不触发（§6.63）
# 5 seed：MNIST 0.8878 ± 0.0033 / Fashion-MNIST 0.7831 ± 0.0057（详表见 runs/gpt_plan/FINAL_TABLE.md）
bash tests/run_tests.sh snn_cuda/experiments/conserved_ttfs.py \
    --dataset mnist --epochs 100 --max_train 60000 \
    --bound 1000000000 --vote_mode value --out runs/gpt_plan/example.json

# 阈值/静默率扫描（只做前向，用于标定）
bash tests/run_tests.sh snn_cuda/experiments/run_tccrp.py --calibrate \
    --cal_thetas_h 8 16 32 --cal_thetas_o 4 8 16
```

结果 JSON 写到 `snn_cuda/runs/tccrp/<tag>/seed_<seed>.json`，包含每一轮的机制统计（转移对数、阻塞数、隐藏层首脉冲均值与静默率、投票规模）与评测指标（严格 TTFS 精度、静默率、并列率、目标时刻 MAE、正确类与最强错误类的时间差）。

## 结果治理

- `snn_cuda/runs/tccrp/`：TC-CRP 的实验输出（唯一来源）。
- `snn_cuda/docs/results.md`：实验报告（数据集、实验标准、环境、对比工作、对比/消融/敏感性实验）。
- `snn_cuda/docs/design.md`：内核划分、学习规则落地方式、数值边界。
- `snn_cuda/docs/diagnosis.md`：历史诊断（前四代为什么失败），新机制动机的第一手证据。
