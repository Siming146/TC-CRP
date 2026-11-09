# TC-CRP claim 与英文替换稿

2026-09-23。以下是可审阅的写作产物；尚未写回 `english_draft_v1/main_en.tex`。当前核心与标定扩展明确分开。证据来源及创新边界见 [REPORT.md](REPORT.md)。

## 1. 当前核心的一句话 claim

We study learning with zero-sum integer weights and a finite budget of unit modifications, and separate the effects of vote-based coordinate selection, cumulative memory, and subtraction of executed updates through conditional analysis and fixed-budget experiments.

中文对应：我们研究零和整数权重在有限单位修改预算下的学习，并通过条件化分析与固定预算实验，分别考察投票选线、跨批累积和执行扣除的作用。

这句话定义研究内容，不预先宣布某个机制有效，也不把问题设定自称为全球首次。

## 2. 建议标题

**TC-CRP: Learning with Zero-Sum Unit Updates under a Modification Budget**

## 3. 当前核心摘要替换稿

Learning with discrete parameter modifications requires distinguishing the learning signal from the actions used to implement it. We study TC-CRP, a linear classifier with integer weights, zero row sums, bounded weight coordinates, and a finite budget of historical unit modifications. Its default rule, A, ranks class-discriminative votes and commits paired +1/−1 updates. We establish feasibility at committed states, a conditional local alignment property, and exact memory identities, and compare A with cumulative-demand memory (CUM) and execution-subtracted memory (H2). At a fixed modification budget, A substantially outperforms the specified uniform-random coordinate policy on MNIST and Fashion-MNIST. Evidence for memory is more qualified: the original simultaneous confidence intervals do not confirm an improvement over A, whereas a separate five-seed experiment yields positive CUM−A differences of 0.532 and 2.342 percentage points with descriptive 95% intervals excluding zero. Mean rankings reverse on CIFAR-10. Shared-vote replay establishes that subtraction changes execution, but classification experiments do not establish a consistent additional benefit of H2 over CUM. Experiments with binding weight bounds preserve feasibility without supporting the preregistered expectation that subtraction becomes more beneficial. These results characterize the behavior and limits of the tested learning rules under a unit-modification budget, without establishing a general accuracy or computational-efficiency advantage.

## 4. 正文贡献段：保持当前核心时可直接采用

Our contributions are threefold. First, we specify a learning framework in which committed updates preserve zero row sums and integer feasibility while consuming an explicit budget of unit modifications. We state the conditions under which ranked coordinate selection maximizes local linear alignment and distinguish this property from loss descent or convergence. Second, we compare memoryless, cumulative, and execution-subtracted selection using shared-vote replay and fixed-budget classification experiments. These protocols separate an effect on execution from evidence of an effect on predictive performance. Third, we document the scope of the observed memory gains across image and event representations, fresh seeds, and different weight bounds. The resulting evidence supports task-dependent gains from accumulation while leaving a consistent additional benefit from execution subtraction unestablished.

注意：这里的“贡献”包括形式化、实验设计和结果，不暗示局部排序或残差记账的通用思想原创。Related Work 必须保留误差反馈、误差扩散和单位脉冲学习来源。

## 5. 若把历史标定工作纳入正文：替换第三项贡献

Third, we analyze separately named calibrated variants to distinguish signal transformation, execution tracking, and classification performance. Analytic examples and saved-state diagnostics show that row- and batch-dependent calibration can change cumulative signal geometry despite preserving each row's instantaneous direction. Open-loop comparisons characterize execution error, while a separate fresh-seed confirmation fails to reproduce the calibrated method's development-stage classification gains. These analyses identify concrete limits of using tracking quality as evidence of learning quality in the studied setting.

这段只有在正文/附录同时纳入下面两段及对应来源后才使用。S-H2/S-CUM 继续作为扩展变体，不改成原始 H2/CUM 的定义。

## 6. 标定扩展：可直接使用的结果与分析段

**Signal calibration changes the target being tracked.** We additionally examine calibrated variants in which each centered demand row is mapped into the convex feasible-demand set before entering memory. This transformation preserves the direction of each nonzero row but need not preserve either class-pair margin increments or the direction of accumulated demand. For example, demands proportional to 100u, −u, and −u sum to 98u, whereas independent radial normalization reverses their accumulated direction. In 12 saved states, 461 of 7,108 positive class-pair increments become negative after row-dependent scaling, and 662 of 6,660 negative increments become positive. Subsequent fixed-point rounding introduces no further sign changes in these measurements. On a separately examined 32-batch Fashion-MNIST vote sequence, the cosine between the original and calibrated cumulative demand is 0.5401 after removing the component common to all classes. These measurements characterize a change in the proposed signal; they do not establish that the original magnitudes are optimal or that this change causes the observed classification differences.

**Tracking and classification require separate evidence.** For calibrated residual memory, let S denote accumulated demand in weight units and E=S−W the execution error. At a saved state, the class-pair margin decomposes exactly as (W_y−W_c)·x=(S_y−S_c)·x−(E_y−E_c)·x. This identity distinguishes the current discriminative content of the accumulated target from its execution error, although S remains endogenous to the observed training trajectory. Under fixed external vote streams, the final tracking error of S-CUM is 44.67 and 46.28 times that of S-H2 on the two image tasks. In a separate closed-loop confirmation with three fresh seeds, however, S-H2 falls below H2 by 2.2429 percentage points and below S-CUM by 2.5819 points on Fashion-MNIST, failing the predefined improvement gates. These results belong to different comparisons: the tracking ratios cannot be interpreted as a causal explanation of the accuracy differences. They instead delimit what the tracking analysis alone establishes about the learning system.

来源：[标定几何](../calibration_geometry_20260919.md)、[机制检查](../mechanism_checks.md)、[目标与执行分解](../demand_execution_analysis_20260919.md)、[复验](../confirmation_v1/results.md)。比值与均值已在本轮由原始 JSON 核对；没有新增真实数据评价。

## 7. 其他关键句的替换

| 用途 | 可用英文 |
|---|---|
| RAND | At the fixed modification budget, the vote-ranked policy substantially outperformed the specified uniform-random coordinate policy on both image tasks. Sample exposure was endogenous to each closed-loop policy and was not independently matched. |
| E1 方法身份 | The temperature experiment uses cumulative centered-demand memory without execution subtraction. It therefore measures stochastic coordinate selection within that memory-based rule, rather than a one-factor interpolation from the memoryless rule A to RAND. |
| E1 小温度限定 | Conditional on a fixed signal with no relevant ties, the selected endpoint sets approach the ranked sets as temperature decreases. This does not establish equality of full trajectories, pairing order, bound-induced dropping, or budget-truncated updates. |
| H2 与 CUM | Execution subtraction changes the update trajectory under shared votes; its additional classification benefit over cumulative memory is not consistently established in the tested regimes. |
| 紧边界 | The smaller weight bounds induce pair dropping while preserving zero row sums and state feasibility. The preregistered expectation of a larger benefit from subtraction under binding bounds is not supported. Results are reported separately for each bound; the bound of 256 produces no dropped pairs in these runs. |
| H1 | The less restricted H1 reference attains higher accuracy under a different seed and training protocol. This unpaired comparison locates the constrained rules relative to a nearby alternative but does not estimate the causal cost of the constraints. |
| 无反向传播 | The implementation forms error-driven votes and applies discrete unit updates without automatic differentiation. The vote signal nevertheless admits a subgradient interpretation. |
| 预算 | The modification count measures historical unit writes. It does not include the cost of vote formation, coordinate ranking, memory storage, or sample processing. |
| 适用范围 | The image and event experiments use fixed first-time feature representations and a linear readout. They do not establish a benefit from learned event dynamics or a hardware energy advantage. |

E3 的逐设置数值表应采用上一轮审计重算值；不要用一句“均不显著”覆盖所有格子。E5 的最终结果应与先前未达到预算的尝试分开记述。

## 8. 在现有英文稿中的落点

以下行号基于本轮未修改的 `main_en.tex`（SHA256 见 REPORT）：

- L19：整体替换摘要；删除错误的 A 温度插值、RAND 范围、约束价格和“三个独立数据集”含混表述。
- L25–27：保留信号/执行分离，贡献句改用第 4 节；若采纳标定分析，再用第 5 节替换第三项。
- L172、L178、L323：将“未测紧容量”收窄为原始宽边界实验，将 E3 单列，消除正文与附录冲突。
- L174：逐项修正 route-B 摘要，尤其 E1 身份和 E3 B=16 的差值符号。
- L370–383：将 TAU 的累计记忆写进定义、表题和解释，不把接近 A 的均值当作轨迹一致性检查。
- L444–457：把“Constraint cost/price”改为非配对 H1 reference。
- L459 及资源说明：披露 E5 预算修订和早期尝试；最终完成单元数与所有尝试数分开。

这些是可执行的修改落点，不表示本轮已完成 LaTeX 改稿或重新验收 PDF。
