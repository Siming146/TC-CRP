# TC-CRP 独立算法与 Claim–Evidence 审计

审计日期：2026-09-23。审计对象：[当前英文稿](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex)，SHA256 `91dace5416803097032ac3d01e0b58d5f8ba3a52c23278421894a891211ba587`。以下 L 表示该版本 LaTeX 源码行号，不是 PDF 行号。正文、摘要、贡献段、理论、实验、讨论与附录均纳入；旧 B/C/F 对照单独标为历史实现，不冒充当前等 J 对照。

**判断：当前稿件需要实质修正后再投稿。最严重的问题不是样本量不足，而是 E1 温度实验的实际方法与其摘要解释不一致。大部分缺口可由纠正定义、重算已有记录和缩小 claim 解决；没有一项新训练是保留下述最小贡献的必要条件。** 本审计不继承此前“0 CRITICAL / 0 MAJOR”的结论。

本轮没有新训练、真实数据投票、模型预测或 GPU 运算，没有改论文、算法和历史产物。运行了小型 CPU 合成反例，并从保存预测重算 route-B 的全部 144 个最终单元，准确率均与记录一致；没有把这称为完整训练复现。冻结 E1 源码、协议记录的核心哈希和当前核心哈希一致，并只读检查了一个真实 TAU 检查点的记忆状态。证据：[核查脚本](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/verify_audit.py)、[核查结果](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/verification.json)、[E3 描述性复算](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/e3_descriptive_reanalysis.json)。这些是新增审计产物，不替代历史记录。

证据定位索引（矩阵中简称均指下列本地证据，不以报告结论代替源码）：

- [原始核心：投票、记忆与预算提交](D:/works/tc_crp/snn_cuda/snn_cuda/tc_crp_core.py:72)；[稳定排序与整对边界过滤](D:/works/tc_crp/snn_cuda/snn_cuda/pairing.py:37)。
- [TAU分配记忆的代码](D:/works/tc_crp/snn_cuda/snn_cuda/route_b_core.py:103)；[冻结E1源码中的同一位置](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/e1_temperature_spectrum/source_snapshot/snn_cuda/snn_cuda/route_b_core.py:103)；[E1协议](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/e1_temperature_spectrum/protocol.json)。
- [P3 RAND实现](D:/works/tc_crp/snn_cuda/snn_cuda/random_pair_control_core.py)；[P3原始汇总](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/submission_optimization_v1_20260923/random_control/summary.json)。
- [等J主实验汇总](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/summary.json)；[等J固定协议](D:/works/tc_crp/docs/budget_tracking_v1/equal_j_protocol_v1_20260922.md)。
- [E3完整表](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/analysis/e3_tight_bound.csv)；[E4原始汇总](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/e4_new_seeds/summary.json)。
- [E5第一次停止与重建记录](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/analysis/e5_budget_ceiling.json)；[E5第二次七格尝试记录](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/analysis/e5_budget_ceiling_attempt2.json)；[最终账本](D:/works/tc_crp/snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/e5_longer_budget/ledger.json)。
- [历史非守恒B与投影C的实现](D:/works/tc_crp/snn_cuda/snn_cuda/experiments/run_novelty_v2.py:136)；[历史审计与成本口径更正](D:/works/tc_crp/docs/novelty_audit_20260916.md)。
- [共享V机制记录](D:/works/tc_crp/docs/publication_v23/mechanism_checks.md)；[同特征近邻结果](D:/works/tc_crp/docs/publication_v24/compare_efficiency/results.md)；[事件v2结果](D:/works/tc_crp/docs/budget_tracking_v1/events_minimal_v2_results_20260922.md)。

## 1. 用最中性的语言重新描述 TC-CRP 实际是什么

TC-CRP 是固定整数特征上的单层、无偏置线性分类器训练规则。它把当前模型的分类违例转换为批内监督投票，再在各活跃类别行中，用等量的 +1 与 −1 修改权重；每个坐标在一批内至多修改一次，并按累计修改次数停止。A 使用当前批投票，CUM 使用累计中心化投票，H2 使用累计中心化投票减去已执行权重变化。

当前推理没有输出脉冲竞速、膜电位动力学或隐藏层。图像 TTFS 是确定性首脉冲延迟特征；事件数据也只保留固定窗口内每通道的首次事件。它不是已验证的非负突触资源模型，不是完整事件流时序学习系统，也不是已证明优于一般线性学习器的新优化算法。

**最小、可靠的 scientific contribution：**精确定义并实现一个可恢复的、逐行零和整数单位动作执行器；证明它的可行性和受限条件下的局部线性选择性质；在固定累计修改预算下，实证区分当前投票、累计信号与执行扣除，并明确“轨迹改变”与“准确率获益”的证据边界。方向性选择胜过这里定义的均匀随机负控制；历史记忆的观察依赖任务；扣除的稳定额外收益未建立。这个贡献可以成立，但其新颖性和 ICLR 重要性仍需独立论证，不能由“定义清楚、证明正确、实验多”自动获得。

## 2. 算法真实执行流程

### 2.1 输入、预测与错误

输入是批次 \(\{(x_i,y_i)\}_{i\in I_t}\)，\(x_i\in\mathbb Z^d\)，标签为 C 个类别之一。模型权重 \(W\in\mathbb Z^{C\times d}\)，\(W_0=0\)，无偏置。分数为 \(s_{ic}=W_c^\top x_i\)。只有最高分唯一且其类别等于标签才算正确；推理并列返回 −1，始终计错。训练对手为最高分的错误类别；对手并列选最小类下标。

\[
r_i=\operatorname*{argmax}_{c\ne y_i}^{\text{最小下标破同分}}s_{ic},\qquad
a_i=\mathbf1[s_{iy_i}\le s_{ir_i}].
\]

配置称 margin=1，旧 runner 实际判断 `s_y <= rival + (margin-1)`，所以当前整数分数的触发条件是间隔 ≤0；并非间隔 ≤1。这与式 (1) 一致。训练触发不是脉冲阈值或独立的票数幅度阈值。

### 2.2 投票与记忆

批内 W 冻结，所有违例样本先合票：

\[
V_{t,c}=\sum_{i\in I_t}a_i(\mathbf1[y_i=c]-\mathbf1[r_i=c])x_i,
\quad U_{t,c}=dV_{t,c}-(\mathbf1^\top V_{t,c})\mathbf1.
\]

单样本的原始监督信号涉及真类和一个对手；一整个批次可以涉及全部 C 类。正票与负票可能抵消，因此有违例不保证每个相关行最终 V 非零。

- A：\(g_t=V_t\)，没有跨批记忆；V 每批重建。
- CUM：\(\widetilde M_t=M_{t-1}+U_t\)，\(g_t=\widetilde M_t\)，执行后不扣除。
- H2：同样先累积 U，按 \(\widetilde M_t\) 排序，再扣除实际执行的 \(\Delta W_t\)。

只有 \(V_{t,c}\ne0\) 的行可以行动。非零记忆不能绕过这个门控。非零常数 V 会使 U=0，但仍通过门控；因此可能在零排序信号下按索引规则执行配对。

### 2.3 坐标、幅度、边界与提交

对活跃行按 g 降序稳定排序，等值坐标按原下标升序，得到 \(\pi_c\)。

\[
(p_{c\ell},n_{c\ell})=(\pi_{c,\ell},\pi_{c,d-k+\ell}),\quad
\delta_{c\ell}=e_{p_{c\ell}}-e_{n_{c\ell}},\quad \ell=1,\ldots,k.
\]

注意负端是降序列表最后 k 个的原顺序，不是把最低坐标反向配给最高坐标。若 \(W_{cp}\ge B_w\) 或 \(W_{cn}\le-B_w\)，整对删除，不裁剪、不补选。按类下标、再按配对下标拼接；预算只允许前缀完整配对，每对计两次修改。

\[
W\leftarrow W+\Delta W,\quad J\leftarrow J+2n,
\quad M\leftarrow\widetilde M-\mathbf1[\mathrm{H2}]\Delta W.
\]

没有更新后的权重投影，没有权重归一化、随机舍入、动量、weight decay、学习率调度或按验证集选择主终点。U 的中心化是**信号变换**，不等于权重投影；核心 A/CUM/H2 没有温度归一化。CUM/H2 从零初始化后不按 epoch 清空记忆。历史支线中的标定、动态配额和其他 pairing 模式不属于这三臂。

### 2.4 真正完整的状态转移

训练并不只需要 W。令

\[
S=(W,M,J,n_b,L,q,e,\rho,h,\xi_{\rm order},\xi_{\rm pair},\mathcal C),
\]

其中 M 对 A/RAND 为无；\(n_b\) 是已开始批次数；L 是已冻结合法配对列表，q 是提交游标；e 为 epoch，\(\rho\) 为当前样本排列，h 为样本游标；\(\xi\) 是随机状态；\(\mathcal C\) 是方法、k、界、预算及停止规则。划分及数据身份固定为外部输入。若只重建当前权重预测，W 足够；若精确续训，以上状态不可省略。

\[
S\xrightarrow{\mathcal A}
\begin{cases}
\text{继续提交 }L[q:]\text{ 中预算允许的前缀},&L\ne\varnothing;\\
\text{读下一批、形成 V、只加一次 U、冻结 L，再提交},&L=\varnothing;\\
S\text{ 并返回停止状态},&\text{预算/epoch/运行窗口终止}.
\end{cases}
\]

部分提交时已经计入整批 U 和整批样本数；恢复不得再投票或再次加 U。理论的状态边界是完整配对提交后，不是两次物理写入之间的瞬时状态。核心 `advance(target_j)` 接收调用方给定的上限；固定全程预算是 runner 的职责，不能把核心描述成内部永远锁定一个不可更改的 B。

核心 A/CUM/H2 给定样本序列后确定性执行。实验 seed 决定划分和样本顺序，初始化始终为零；RAND/TAU 另有独立坐标采样 RNG。

### 2.5 代码与论文之间最重要的不一致：TAU

`RouteBCore.__init__` 仅对 A 和 RAND 设置 `memory=None`；TAU 被分配 int64 记忆。`begin_batch` 对所有非空记忆都累加 U，只有 H2 在执行后扣除。因此 E1 实际为：

\[
M_t=M_{t-1}+U_t,\qquad g_t=M_t,\qquad
\Delta W_t=\operatorname{TemperaturePairs}(g_t,W,\tau).
\]

这是 **CUM-memory temperature selector**。当前稿把它与无记忆 A 连接成同一条选择器插值，遗漏了记忆因素。冻结源码哈希和协议一致；MNIST/seed101/τ0.01 检查点的记忆最大绝对值为 121,900,405，不是空状态。这不是仅从注释推测的 bug。

两批合成反例：第一批一行 V=(10,0,0,−10)，第二批 V=(−1,0,0,1)，另一类行取相反值。k=1、无界阻塞时，第二批 A 反向执行、回到零权重；小温度 TAU 和 CUM 继续原方向，权重变为 (2,0,0,−2)。即使温度很小，完整方法也不等于 A。

此外，在固定同一个 g 的选择器层面，τ→0 也只在无票数并列等条件下恢复极端**端点集合**：负端 Gumbel 排序与原 rank 的配对顺序不同；并列时仍有随机破同分。边界删对与预算截断使这些差异可影响动作。已有小温度测试只检查连续随机信号上的端点集合，不能证明完整训练轨迹等价。

## 3. Definitions / Algorithmic Facts

1. 模型是一个线性得分层；输入是时间编码后的固定整数特征。
2. 更新由分类违例形成的监督批投票驱动；不是无监督 Hebbian 规则。
3. A 排当前 V，CUM 排累计 U，H2 排累计 U 减已执行权重变化；后两者的 g 一般不等于当前 V。
4. 单个合法配对改变一个类别行的两个不同坐标，分别 +1、−1。
5. 每行每批最多 k 对，边界过滤和预算前缀可以减少实际数量。
6. 当前核心不显式微分训练损失，不调用 autodiff，不执行普通的 W−η∇L 步骤；这不证明其信号与梯度毫无关系。
7. 主方法不执行更新后投影或 clipping；其合法性来自构造与整对拒绝。
8. 并列规则、非零 V 门控、样本排列、固定类顺序和部分提交语义均属于算法定义。
9. 记忆采用 int64，权重 int32，评分 float64；不能称整个执行栈 integer-only。
10. J 是历史单位权重修改次数，不是时间、能耗、最终范数、非零权重数或内存访问总数。
11. E1 的温度规则另有最大绝对值尺度归一化、Gumbel 随机数及累计记忆，不能嫁接成 A 原本就有的机制。

这些是定义或代码事实，不应靠准确率表“验证”。合成检查验证的是实现符合定义，不是增加一个经验学习结论。

## 4. Provable Mathematical Consequences

### 4.1 可行性与守恒

令 \(\mathcal F=\{W\in\mathbb Z^{C\times d}:W\mathbf1=0,\ |W_{cj}|\le B_w\}\)。零初始、\(2k\le d\)、安全算术、端点不重叠、整对界内提交、恢复不重复提交时：

\[
W_0\in\mathcal F\Longrightarrow W_t\in\mathcal F,\qquad 0\le J_t\le\mathcal B.
\]

每对 \(\mathbf1^\top(e_p-e_n)=0\)；整数相加保持整数；提交前过滤保持界；对提交次数归纳即可。证明不包含“训练一定耗尽预算”，也不包含“守恒提高准确率”。整数溢出和非原子外部写入不在纯数学证明的自动保护范围内。

### 4.2 精确的稀疏度

单对 \(\|\delta\|_0=\|\delta\|_1=\|\delta\|_2^2=2\)。若某行提交 \(m_c\) 个不重叠配对，则三者均为 \(2m_c\)。一批涉及 \(a_t\) 个活跃行，\(n_t=\sum_c m_c\)，有

\[
\|\Delta W_t\|_0=\|\Delta W_t\|_1=\|\Delta W_t\|_F^2
=2n_t\le \min(2ka_t,\mathcal B-J_{t-1})\le2kC.
\]

MNIST/Fashion-MNIST 每批最多 2560 个坐标（7840 个参数的 32.65%）；DVS 最多 2816 个（22528 的 12.5%）；CIFAR 最多 2560 个（10240 的 25%）。这不是“整个 multiclass update 只有两个非零”。上述相等式以同一批的非重叠提交为单位；跨批净更新会抵消，不能把累计 J 与最终 \(\|W\|_0\) 或 \(\|W-W_0\|_1\) 混同。

### 4.3 局部排序最优性

当前行过门控、候选均不触界、完整 k 对不被预算截断时，P_k(g) 解

\[
\max_{\delta\in\{-1,0,1\}^d,\ \mathbf1^\top\delta=0,\ \|\delta\|_0\le2k}g^\top\delta.
\]

证明：固定 m 对时，把正端移到最大的 m 个坐标、负端移到最小的 m 个坐标不减目标；令 \(F(m)\) 为相应最大值，则 \(F(m+1)-F(m)=g_{\pi_{m+1}}-g_{\pi_{d-m}}\ge0\)，故 k 对达到最大值。零收益配对允许存在。δ∈{−1,0,1} 时 L0 与 L1 约束等价。

这只优化当前线性化信号对齐。H2/CUM 优化的是记忆信号对齐，不是当批 V 对齐。界生效、预算截断、跨类预算竞争时，不能主张全体剩余合法动作上的 argmax。

### 4.4 记忆恒等式与它不包含的保证

同一轨迹上，以已开始批次的 U 累加为 D，则 \(M_{\rm CUM}=D\)，\(M_{\rm H2}=D-(W-W_0)\)，包括部分提交状态。不同闭环轨迹的 D 不同，不能跨运行写成 C−R=W。恒等式不是跟踪误差有界、残差最终归零或分类收敛证明。

\(\|W-W_0\|_1\le J\) 且 \(\|M_{\rm H2}\|_1\ge\|D\|_1-J\)。因此需求可持续超过写入能力，记忆不会创造行动容量。U 的维度因子影响 H2 的信号与扣除相对尺度，不能视为无关实现常数。

### 4.5 其它严格但有限的事实

零行和使 \(W_c^\top(x+\alpha\mathbf1)=W_c^\top x\)。这是对**特征空间公共加性偏移**的评分不变性，不是自然图像亮度变化、事件扰动或总体鲁棒性的保证。整数状态也不自动意味着低位宽或低能耗。

## 5. Empirical Observations

- 原始等 J 五种子：A/CUM/H2 测试均值 MNIST 88.112/88.454/88.876%，Fashion-MNIST 76.232/79.298/78.102%。四项记忆对 A 的预定同时区间全部跨零；H2−CUM 为 +0.422/−1.196 pp，区间也跨零。
- P3 RAND：MNIST 11.558%，Fashion-MNIST **9.612%**；A−RAND 为 +76.554/+66.620 pp，预定同时区间为 [72.654,80.454]/[57.375,75.865]。摘要的“10.8–11.6%”遗漏了 Fashion-MNIST，10.80% 实际来自 CIFAR-10。
- 共享 V 的 32 批重放：第一步相同，后续权重或配对列表出现差异；终态 L1 差 4008/604，双方 J=81664。终态 W 不同才是可靠的轨迹差异证据，配对列表顺序不同本身不必等于净动作不同。
- DVS Gesture：36.458/40.394/41.435%，三个描述区间均跨零；H2−CUM=+1.042 pp，[−0.452,+2.536]。种子只改变顺序，六个测试受试者固定，不能推断受试者总体不确定性。
- 新五种子 E4：CUM−A=+0.532/+2.342 pp，描述性 95% 区间 [0.061,1.003]/[1.114,3.570]。这两个区间不是旧六项同时区间，不能称旧主检验终于通过；新种子也不是新的独立数据集。
- CIFAR：A/CUM/H2/RAND=17.38/16.15/16.53/10.80%。可说观察到的均值次序反转，不能说记忆一般无用或 17% 是该表示的性能上界。
- E1 保存准确率真实可复算，但它们属于累计记忆温度规则。不能继续把这组数当作无记忆 A 的纯选择器插值证据。五个离散温度也不证明整个连续区间，更没有测量“方向信息量”。
- E3 全部 54 个最终单元到达 J=320000，行和为零；B=16/64 的部分配置触界，B=256 全部不触界。MNIST H2−CUM 实际为 **−0.0467/−0.9633/+0.7600 pp**；Fashion-MNIST 为 **−1.1333/+0.4667/+0.0433 pp**。原文第一项 +0.05 应为 −0.05，且只列 MNIST 不可泛称两任务结果。
- 对 E3 全六项做本轮明确标注的事后描述性复算，MNIST/B64 的差值为 −0.99/−1.00/−0.90 pp，95% 配对 t 区间 [−1.100,−0.827]，指向 H2 更低；其它五项跨零。不能笼统说“所有紧界差异 unresolved”，也不能把这个事后区间升级为预登记发现或一般性有害结论。
- 同特征浮点零和线性和感知机的最佳验证均值高于三种单位动作规则；历史 H1 测试也更高。比较协议和成本不同，它们是定位参照，不是可解释为约束因果代价的数值。
- E5 最终 18 格全达 J=16000000。正确的 20 轮绝对预算上界为 \(20\lceil53100/128\rceil\,2\cdot10\cdot128=21248000\)；第一次目标 25497600 确实超出上界。某个 A 运行的 19675904 是观察终点，不是 A 的理论上界。第二次只有一格 CUM 未达，不能推出所有记忆臂普遍具有相同可达上限。

## 6. Interpretations / Hypotheses

可作为假设讨论：方向对齐帮助有限写入形成判别权重；跨批累积保留被单批配额截断的信息；扣除可能改变对旧需求的追逐；零和约束可能改变归纳偏置；较紧权重界可能改变轨迹与有效正则化。

上述解释都不能由不变量或单张准确率表直接确定。尤其是“扣除减少饱和无效写入”：实现只扣**成功提交的动作**，不会扣未执行、被边界挡住的需求。因此 R=D−W 本身没有承诺自动降低被阻塞坐标的优先级，也没有承诺 H2 比 CUM 更少丢对。E3 的假设是可讨论的经验假设，不是被定理强制要求的行为。

RAND 支持一个具体的策略替换效应；不唯一识别“方向信息”这一抽象潜变量。E1 的温度也同时改变端点分布、随机方差、并列处理及后续闭环轨迹，未测量互信息、熵或有效对齐强度，不能把 τ 当成已标定的信息量轴。

## 7. 目前不成立或证据不足的 Claims

**当前稿实际出现并须修正：**E1 是从 A 到 RAND 的单因素插值；小温度的准确率接近即可验证排序语义；“随机性增加十倍但几乎无损”；H1 差距“bounds/price/cost of constraints”；一般必要性的 directional selection；“三个 independent data sets”的对象与独立性含义不清；紧界范围统一为 45–91%；第一项 H2−CUM 为 +0.05；全文尚未试紧界；144 是全部训练尝试且 2882 秒是包含重启的总资源。

**没有在当前摘要发现、但不应重新加入：**守恒提高准确率；局部 oracle 保证分类损失下降；H2 的扣除无效/等效；优于强基线；低能耗/低时延；全栈 integer-only；强时序计算；无需 backprop 因而构成重大创新。

尤其不能从未检出差异推出没有机制作用；也不能从轨迹分叉推出机制提高学习质量。当前的结果比较适合一个范围明确的受限动作研究，而不是“生物守恒加残差带来更有效学习”的统一故事。

## 8. 完整 Claim–Evidence Matrix

下表按原稿出现位置提取并拆分可独立判断的科学主张。相同主张在摘要、贡献与结论重复出现时合并列出位置；范围性否定也审计。每行按主张的主要逻辑类型标为Definition、Mathematical、Empirical、Mechanistic / causal或Interpretive；不支持的强推论在风险和Action中明确否决，事实层与机制层不互相替代。风险中的 CRITICAL 指必须先纠正的核心身份错误，MAJOR 指影响科学判断，MINOR 指局部表述或定位。

| Claim | Claim Type | Evidence | What Evidence Actually Shows | Risk | Action |
|---|---|---|---|---|---|
| C01 · [L19,23](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · Motivated by limited synaptic capacity | Interpretive | L23与BIO98；signed row-sum模型定义 | 可以作动机；生物现象不推出离散整数及signed守恒 | MAJOR：动机与模型验证混淆 | REPHRASE |
| C02 · [L19,37,68,190](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · weights are integers / integrality preservation | Mathematical | tc_crp_core.py:__init__,advance；Prop1 | 零初始化和±1完整配对保持整数，安全算术为条件 | 低 | KEEP |
| C03 · [L19,37,68,190](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · per-row algebraic sum is conserved | Mathematical | Prop1；topk_pairs端点互异；advance | 每类别行跨输入坐标之和为零，不是非负质量/列和 | 低，需注明对象 | KEEP |
| C04 · [L19,38,55,68](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · total number of unit modifications is bounded | Mathematical | advance(target_j)与runner固定终点 | 完整配对前缀使J≤B；不保证有限epoch达到B | 低 | KEEP |
| C05 · [L19,22,24,38](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · write budget differs from integer representation / quantisation / terminal norm | Mathematical | J=2N_pair定义；(+1,−1)后反向的反例 | 历史路径长度不等于终态差、位宽或量化误差 | 低 | KEEP |
| C06 · [L19,25,47,50](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · class-discriminative votes propose priority pairs | Definition | vote_batch；式1–3；topk_pairs | A排V；CUM/H2排各自记忆，不是所有方法都排当前V | MINOR：对象略写 | REPHRASE |
| C07 · [L19,53,57](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · each pair is committed as a +1/−1 unit modification | Definition | advance两端修改与J计数 | 一对两个坐标各一单位，J加2 | 低 | KEEP |
| C08 · [L19,27,68,70,76](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · prove feasibility, conditional optimality, memory identity | Mathematical | Prop1–3与附录证明；本审计第4/9节 | 这三项成立；不构成精度或收敛保证 | 低 | KEEP |
| C09 · [L19,26,50,63](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · CUM/H2 compared against memoryless A | Empirical | 原始核心与equal_j主表 | 主三臂身份一致；TAU不能归为无记忆A | 低，E1另列 | KEEP |
| C10 · [L19,27,146](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · keeping votes ... fixed in RAND comparison | Definition | P3核心相同vote公式；两条闭环轨迹 | 保持vote生成规则，不是每批V数值相同 | MAJOR：实验控制对象误写 | REPHRASE |
| C11 · [L19,27](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · random selection collapses to 10.8–11.6% | Empirical | P3表L157–158；CIFAR表L393 | MNIST11.558、FMNIST9.612、CIFAR10.80；原范围遗漏FMNIST | MAJOR：摘要数值 | REPHRASE |
| C12 · [L19,27,174,370,383](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · temperature interpolates ranked A to uniform | Definition | route_b_core.py:__init__,begin_batch；E1冻结哈希；保存checkpoint | TAU累计U且不扣除，实际是CUM-memory；并非A的单开关插值 | CRITICAL：headline方法身份不一致 | REPHRASE |
| C13 · [L19,27,174,383](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · tenfold increase in selection randomness costs almost nothing | Interpretive | E1五温度点；logits=g/(τ maxabs(g)+eps) | τ不是随机性度量；0.01到10为1000倍温度；1.5pp不是已证明无损 | MAJOR：机制轴与效果强度失真 | REMOVE CLAIM |
| C14 · [L19,174,383](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · near-uniform selection collapses to 38.3% | Interpretive | E1保存预测，MNISTτ100均值38.31 | 可报实际TAU方法在τ100的下降；未测与uniform距离、未达到RAND均值 | MAJOR：丢失累计记忆限定 | REPHRASE |
| C15 · [L19,27,174,431,434,440](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · CUM advantage excludes zero on fresh seeds | Empirical | E4 paired_difference六项；五seed描述性t区间 | 两项描述性95%区间排零；不替代原Bonferroni主判定 | MAJOR若写统计确认胜利 | REPHRASE |
| C16 · [L19,27,440](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · three independent data sets | Empirical | L19的three data sets与L440的third time；原图像、事件、新seed组 | 若指MNIST/FMNIST/DVS，应逐个命名；若指三轮实验，新seed复用任务/test，不能称三独立数据集 | MAJOR：独立性与证据单位含义不清 | REPHRASE |
| C17 · [L19,174,421](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · tight-bound regime drops 45–91% of pairs | Empirical | E3完整CSV；本审计18配置复算 | 该范围适用于MNIST/B16；FMNIST/A16约14%，B256全部0 | MAJOR：范围外推 | REPHRASE |
| C18 · [L19,174,397](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · memory advantage is task dependent | Interpretive | CIFAR三seed均值与图像表 | 观察均值次序依任务/表示/协议改变；不是一般无益证明 | 中 | REPHRASE |
| C19 · [L19,27,174,441,444,457](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · removing constraints raises accuracy / bounds or prices constraint cost | Mechanistic / causal | H1不同seed/epoch/执行规则；L442明确not paired | 2.9/6.6pp只是跨协议观察差；H1还保留整数/零和；无因果价格或界 | MAJOR | REMOVE CLAIM |
| C20 · [L22](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:22) · independent rounding/truncation/bounding alone cannot satisfy all requirements | Mathematical | 任意独立截断可破零和，权重界不约束历史J的反例 | 这些操作单独不保证三种约束；并非所有组合不可能满足 | MINOR：绝对cannot过宽 | REPHRASE |
| C21 · [L23](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23) · synaptic scaling motivates but does not imply this model | Interpretive | BIO98引用与文内明确限定 | 动机可以；不认证物理非负受体模型 | 低 | KEEP |
| C22 · [L24,127](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24) · equal J is not equal data exposure/time | Definition | 样本与vote_calls成本表L247起；P3样本记录 | 实际各臂读取不同样本数；计数相同不配平计算 | 低 | KEEP |
| C23 · [L25,70,74,75](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25) · local ranking explains a single unobstructed choice, not global optimizer | Mathematical | 交换论证与8对9反例；本审计hinge2→3反例 | 条件性局部oracle成立，无损失单调/收敛保证 | 低 | KEEP |
| C24 · [L26,31](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26) · H2 tracks accumulated demand minus committed actions; related to EF | Mathematical | Prop3；H2 memory更新；EF相关文献 | 账本差精确；概念关联不继承EF收敛定理 | 低 | KEEP |
| C25 · [L26,63,80](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26) · closed-loop vote histories differ; no cross-trajectory C−R=W | Mathematical | V依赖W；各轨迹D定义 | 恒等式逐轨迹成立，跨轨迹不可相减得同一W | 低 | KEEP |
| C26 · [L27](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:27) · three contributions mapped to Sections5.9–5.11 | Definition | 现稿仅5.1–5.8；后续为附录 | 硬编码小节引用失效；用label引用 | MINOR | REPHRASE |
| C27 · [L27,169](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:27) · no superiority over implemented float/perceptron neighbours | Empirical | 同特征最佳验证表L470–474 | 已有邻居均值更高；不能反向认证所有整数法永远更差 | 低 | KEEP |
| C28 · [L29](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:29) · max-score multiclass update shares +x/−x direction | Definition | run_publication_v22.vote_batch；Crammer–Singer一手论文 | 监督方向来源有依据；batch冻结/受限执行不等于完整在线算法 | 低 | KEEP |
| C29 · [L30](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:30) · sign representation differs from sparse balanced unit modifications | Definition | signSGD定义对比动作集合 | 符号压缩本身不保证行配平和支持预算 | 低 | KEEP |
| C30 · [L30,33](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:30) · integer training already exists | Empirical | NITRO-D一手摘要；文中整数SNN引用 | 整数训练不是未涉足领域；不能据此否定所有新问题 | 低，非穷尽查新 | KEEP |
| C31 · [L31](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31) · EF under constraints / dual averaging+EF not new combinations | Empirical | Safe-EF与Composite EF官方/作者页面 | 已有邻近问题；本执行器定理需独立证明 | 低 | KEEP |
| C32 · [L32](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32) · not continuous-time output dynamics; only first-event representation | Definition | 编码附录；scores_of；events_first_spike.py | 输出是线性argmax，只保留首事件；无完整流动力学评价 | 低 | KEEP |
| C33 · [L33](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33) · direct-training, supervised, spatially local executor | Interpretive | 跨类argmax+行排序+标签输入 | 写入在行内；不是仅突触局部可得信息的规则 | MAJOR：local含义过强 | REPHRASE |
| C34 · [L34,178,187](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:34) · J is not energy/time/hardware evidence | Definition | J计数定义，无器件测量 | 本稿没有能效证据；保留限定 | 低 | KEEP |
| C35 · [L37,42](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37) · single layer, no hidden layer, zero weights, linear scoring | Definition | TCCRPCore.__init__；scores_of；runner | 模型身份一致；‘neuron model’需避免暗示额外动力学 | 低 | KEEP |
| C36 · [L37,50](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37) · unique max; prediction ties incorrect; rival ties smallest index | Definition | unique_predictions；vote_batch.max；stable argsort | 两种tie规则不同且实现明确 | 低 | KEEP |
| C37 · [L40,44,47,84](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:40) · frozen-batch vote, margin threshold1 | Definition | legacy_vote:sy<=rival+(margin−1)，margin1 | 当前条件sy<=rival；不是sy<=rival+1 | MINOR：阈值解释应明确 | REPHRASE |
| C38 · [L48,63,64](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:48) · U=dV−sumV; A rank invariant to centring/scaling | Mathematical | centered_demand；正仿射变换保序 | A排序相同；H2相对扣除尺度改变则方法改变 | 低 | KEEP |
| C39 · [L50,65](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:50) · V nonzero gate, even when U zero or memory nonzero | Definition | TCCRPCore.begin_batch活跃行列表 | V0不执行；常数非零V仍执行；记忆不绕过门控 | 低 | KEEP |
| C40 · [L52,53,65](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:52) · stable top/bottom pairs, original tail ordering | Definition | pairing.topk_pairs | 端点集合与配对顺序都明确；截断/触界时顺序有作用 | 低 | KEEP |
| C41 · [L55](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:55) · drop whole pair, no replacement | Definition | topk_pairs:ok；无capacity_aware调用 | 是拒绝而非clip；不重解最优合法配对 | 低 | KEEP |
| C42 · [L55,65](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:55) · class-then-pair budget prefix; no global allocation | Definition | begin_batch pairs.extend；advance cursor | 全局J合法，但不是跨类最大化总alignment | 低 | KEEP |
| C43 · [L57,58,61](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:57) · incorporate U once, subtract actual commit, resume pending | Mathematical | begin_batch/advance/state_dict；runner恢复 | 部分提交恒等式成立，样本已计全批 | 低 | KEEP |
| C44 · [L64](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:64) · demand is not calibrated physical write amount | Interpretive | U定义与单位执行差异 | 未执行需求范数不能直接读作耗时/剩余批次 | 低 | KEEP |
| C45 · [L68,190](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:68) · at most one modification per coordinate, k pairs per row | Mathematical | 2k≤d，排序端点不重叠，恢复cursor | 批内确切L0=L1=2n≤2kC；不是整个多类只改2权重 | 低 | KEEP |
| C46 · [L69,213](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:69) · safe arithmetic and exact float64 integer scores | Mathematical | 核心范围guard；d maxabsX maxabsW≤2^53 | 在给定界内精确表示；不是任意参数的全栈整数执行 | 低 | KEEP |
| C47 · [L74,197](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:74) · Euclidean closest-action reading only for exactly k pairs | Mathematical | 平方展开，所有动作平方范数2k | 至多k可不动时不能同推，g0是反例 | 低 | KEEP |
| C48 · [L75,199,200,201](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:75) · bound drop and prefix can lose local optimality | Mathematical | 原稿明确8对9可行反例；本轮复核prefix | 反例有效；不损害feasibility | 低 | KEEP |
| C49 · [L76,78,80,203](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:76) · M_CUM=D, M_H2=D−(W−W0) | Mathematical | begin_batch/advance归纳 | 包括partial commit，逐轨迹精确，不保证精度 | 低 | KEEP |
| C50 · [L83](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:83) · four questions separated by evidence type | Definition | 主test/shared V/event/best-val四类协议 | 结构合理，但route-B增加的问题需要一致更新导航 | MINOR | REPHRASE |
| C51 · [L86,87,207](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:86) · same seed split/order; fixed endpoint;30tests | Definition | equal_j协议/结果/成本表 | 同规则不同读入前缀；主结果不按验证选最好 | 低 | KEEP |
| C52 · [L87,164](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:87) · test previously seen; add-on not first blind evaluation | Definition | 协议自披露与历史实验 | 应保留，不能凭新seed重新称untouched | 低 | KEEP |
| C53 · [L96,97,98,102](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:96) · both memory means higher;CUM−A all10 positive | Empirical | equal_j每seed表229–238 | 两任务当前主终点观察成立，非一般优势 | 低 | KEEP |
| C54 · [L104,111,112,113,114,115,116,126](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:104) · all four memory contrasts contain zero after simultaneous correction | Empirical | 预定6项配对t Bonferroni公式与表 | 主检验未确认记忆显著改善；小n模型条件 | 低 | KEEP |
| C55 · [L126](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126) · H2−CUM inconsistent; neither ≥0.5 benefit excluded nor equivalence | Empirical | 区间上界2.002/0.675，均非包含于±0.5 | 不等效、不无效；精度不足以排除目标收益 | 低 | KEEP |
| C56 · [L129](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:129) · same exogenous V removes different-vote input confound | Definition | publication_v23共享投票序列 | 控制输入序列，不控制各方法内部W；只作机械重放 | 低 | KEEP |
| C57 · [L131,139,140,144](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:131) · 31/32 differ;terminalL1 4008/604;J81664 | Empirical | 共享V表与mechanism_checks；终态W差 | pair list不同未必净delta不同；终态W差支持机械作用 | MINOR：保留定义而不升级每步净动作 | KEEP |
| C58 · [L144](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144) · subtraction not inert, but no denoising/bias correction/classification attribution | Interpretive | 共享V重放无分类评估 | 支持轨迹区别，不支持收益机制 | 低 | KEEP |
| C59 · [L146,147](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146) · RAND only selector replaced;dedicated RNG;weak negative control | Definition | random_pair_control_core.random_pairs；协议 | 直接改变选择规则及必要RNG；未来V/范数/暴露是后果 | 低 | KEEP |
| C60 · [L149,157,158](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:149) · A−RAND simultaneous intervals far above0 | Empirical | P3每seed预测与配对统计 | 两任务具体政策差异强；不是强基线竞争力 | 低 | KEEP |
| C61 · [L162,397](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:162) · directional choice is necessary | Mechanistic / causal | 仅A与一类uniform RAND对比 | 支持具体替换损害表现；未排除所有无此排序的有效策略 | MAJOR | REPHRASE |
| C62 · [L164](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164) · RAND fullquota,4980batches,637200samples | Empirical | J=4980×2560；P3记录 | 提交量与批数匹配；不能以此证明几乎所有样本都违例 | 中：原因是额外解释 | REPHRASE |
| C63 · [L164](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164) · below-chance accuracy reflects constant preference for a few classes | Mechanistic / causal | 当前仅准确率/预测保存，未给confusion证据 | 类偏好可能相关；恒定单类在平衡测试上恰10%，不解释2.18% | MAJOR：无直接机制证据 | REPHRASE |
| C64 · [L166,490,491,492,505,506,507](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:166) · DVS means higher;all3 intervals cross0 | Empirical | event_v2原值114/98/103等及描述t表 | 三order seeds和固定subject上的结果，无总体显著/等效 | 低 | KEEP |
| C65 · [L168,169,217,478](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:168) · same-feature neighbours share architecture/split, bestvalidation only | Definition | V24 P1记录；更新公式；表470–474 | 同特征定位有效；不与固定J测试混排行 | 低 | KEEP |
| C66 · [L169,217](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169) · float_linear_free actually row-centred;perceptron may have integer values | Definition | W=P−meanP；N1累加整数V | dtype不等于数值是否整数，名称不代表free rowsum | 低 | KEEP |
| C67 · [L171,172,323](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:171) · 99saved states belowbound;run-wide batches bound | Mathematical | 容量表315起；每批坐标至多±1 | 快照加批次上界可证明这些旧runs全程不触界 | 低 | KEEP |
| C68 · [L172,178,323](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172) · we did not retrain smaller bound / capacity regime not evaluated | Empirical | E3已完成B16/64/256 | 只能限定旧主实验；作为全稿断言过时 | MAJOR：正文与新增附录矛盾 | REPHRASE |
| C69 · [L173,341](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:173) · 90validation points recomputed;positive mean advantages shrink | Empirical | 保存预测曲线表；P1记录 | 离散点描述成立，不给连续曲线/显著性结论 | 低 | KEEP |
| C70 · [L174](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174) · four confirmation runs refine the picture | Definition | route-B实际5个有训练实验+1只读 | 应称四项结果或用实验ID；确认/描述性混称 | MINOR | REPHRASE |
| C71 · [L174,399,421](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174) · all54 tight-bound cells reach budget and zero rowsums | Empirical | E3summary与144预测核查；weight_summary | 真实最终54格合法且可达；不证明所有界/预算都可达 | 低 | KEEP |
| C72 · [L174,421](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174) · H2−CUM +0.05/−0.96/+0.76 at16/64/256 | Empirical | E3raw三seed差值，e3_descriptive_reanalysis | MNIST应−0.0467/−0.9633/+0.7600；另有FMNIST三值 | MAJOR：符号与范围 | REPHRASE |
| C73 · [L19,174,421](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19) · tight-bound difference stays unresolved / no consistent gain | Interpretive | E3全六差；MNISTB64三seed均负 | 可说未建立稳定额外正益；不能说所有差异未分辨，未做等效 | MAJOR | REPHRASE |
| C74 · [L174,421](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174) · pre-registered expectation helpsmore under saturation not supported | Interpretive | E3事前假设与当前六配置观察 | 假设未支持；非一般证伪，不证明扣除无效 | 中 | REPHRASE |
| C75 · [L176](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:176) · properties make algorithm definable/auditable, not accuracy guarantees | Interpretive | Prop1–3的对象；反例；代码 | 对三原始核心成立；E1遗漏需修复后才适用于全文 | 低 | KEEP |
| C76 · [L177](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:177) · Historical signal is worth keeping is empirical observation | Interpretive | 原均值、新seed描述区间、CIFAR反转 | worth是价值判断；改为这些图像设置记忆均值更高 | 中 | REPHRASE |
| C77 · [L177,179](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:177) · mean improvement did not pass pre-specified simultaneous test | Empirical | 旧equal_j六区间 | 仍成立；加入E4时必须同时交代不同统计口径 | 低 | KEEP |
| C78 · [L178](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:178) · signed sum not biological resource;linear first-time readout;limited subjects | Interpretive | 模型与event协议 | 三项范围限制有依据，紧界未测句除外 | 低 | KEEP |
| C79 · [L179](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:179) · bounded but complete argument | Interpretive | 当前E1不一致与剩余novelty问题 | 目前不complete；修改后仅称证据范围明确，不宣称研究充分 | MAJOR | REPHRASE |
| C80 · [L183](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183) · AI executes/implements but not used to generate any measurement or figure | Definition | 同一句声明及项目工作记录 | 实验数值来自执行程序不等于AI未参与生成分析/图；作者验证须真实确认 | MAJOR | REPHRASE |
| C81 · [L185](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:185) · algorithm fully defined by1–4 | Definition | A/CUM/H2核心；TAU实际memory遗漏 | 对三核心基本正确；含E1的全部方法尚未完整定义 | MAJOR若泛指全部 | REPHRASE |
| C82 · [L187](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187) · training rule for spiking neural networks | Interpretive | 固定first-time输入+线性argmax | 建议称spike-time features上的约束线性学习，不暗示动态SNN训练 | 中 | REPHRASE |
| C83 · [L206](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:206) · image encoding midpoint and silent sentinel, no hidden centring | Definition | quantized_latency_first；固定参数 | x=1021−4v+3I[v=0]；表征几乎仿射，不自动提供时序动力学 | 低 | KEEP |
| C84 · [L209,210,480](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:209) · DVS firstsecond,pooled32×32,polarity channels,officialsplit | Definition | events_first_spike代码与event协议 | 仅首事件2048维输入；不能说保留完整事件流 | 低 | KEEP |
| C85 · [L211,518](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:211) · ridge centred features/rows,λ1,no bias | Definition | event ridge实现与附录公式 | 同表示实数零和参考；不是best possible线性模型 | 低 | KEEP |
| C86 · [L214](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:214) · saved pending/data/RNG enables resumption;fullbatch samplescount | Definition | state_dict/runner字段 | 实现语义合理；历史文件实际是否保留需单独查 | 低 | KEEP |
| C87 · [L215](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:215) · resource windows not comparable speedratios | Interpretive | 记录窗口边界不同与exactreuse | 报告单项窗口合法，不推出算法速度优势 | 低 | KEEP |
| C88 · [L242,247](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:242) · n5 t-model assumptions;reused test;not distributionfree | Definition | paired t公式及样本设计 | 必须保留；seed SD不是subject或population uncertainty | 低 | KEEP |
| C89 · [L366](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366) · P3 artifactaudit no problems | Empirical | 已有artifact_audit与原始预测范围 | 可准确报告该审计范围；不证明新route-B的机制解释正确 | 低 | KEEP |
| C90 · [L368](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368) · all routeB rules unchanged/frozen executor | Definition | 核心rank仍同，TAU有额外记忆且选择器改变 | 只共同提交/门控语义未变；完整方法不能说均与A相同 | MAJOR | REPHRASE |
| C91 · [L368](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368) · total144trainingcells,2882seconds | Empirical | status只加最终stage窗口；E5两次异常记录 | 144最终完成；至少152尝试；第一次额外31.179s加第二次需计入 | MAJOR：资源记录缺失 | ADD ANALYSIS |
| C92 · [L368](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368) · no historical record modified | Empirical | e5_budget_ceiling.json写stale protocol/ledger removed；refreeze记录 | 旧阶段不动与本阶段重建要分开；失败原始记录是否完整尚不能认证 | MAJOR | REPHRASE |
| C93 · [L370](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:370) · τ→0 recovers ranked rule | Mathematical | Gumbel-topk、ties、负端顺序、TAU累计U | 同g无ties的端点集合趋近；不是完整A或prefix/bound路径严格复现 | MAJOR | REPHRASE |
| C94 · [L372](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:372) · temperature table lastcolumn A | Definition | 实际tabular只有五τ列 | 表题无对应A列；另注明3vs5seed不匹配 | MINOR | REPHRASE |
| C95 · [L383](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:383) · smalltau accuracyagreement serves as consistency check | Interpretive | 真实CUM-memory反例；FMNIST79.21vsA76.23 | accuracy接近不证明算法等价；测试只检查无ties端点集合 | MAJOR | REMOVE CLAIM |
| C96 · [L383](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:383) · wide sufficient regime rather than narrow optimum | Interpretive | 仅五个τ点，无信息量指标，TAU身份差异 | 只能说该实际方法四个离散温度点分数相近，未给充分条件 | MAJOR | REPHRASE |
| C97 · [L385,393](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:385) · CIFAR4arm3seed endpointmeans | Empirical | E2summary与保存预测独立重算 | 数值吻合，属于灰度firstspike线性设置 | 低 | KEEP |
| C98 · [L397](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:397) · memory rules no longer help | Mechanistic / causal | A均值高于CUM/H2,n3 | 可写当前三seed均值更低，不能概括一般无益 | 中 | REPHRASE |
| C99 · [L397](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:397) · low performance because linear readout farfromSOTA | Mechanistic / causal | 当前单一配置结果 | 表示/架构是合理解释，不是已隔离的原因或性能上界 | 中 | REPHRASE |
| C100 · [L399,401](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:399) · table reports boundary counts/full bothdatasets | Definition | paper表缺触界数量且只列FMNIST2行；完整CSV可用 | 补完整表/链接，不伪称表内已有全部字段 | MINOR | REPHRASE |
| C101 · [L423](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:423) · five seeds not previouslyused;settingsmatch | Definition | E4protocol与对应新seed | 新随机划分/顺序，零初始化；不改变数据集身份 | 低 | KEEP |
| C102 · [L425,440](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:425) · descriptive95 not pre-registered family;thirdtime acrosszero | Empirical | E4与历史区间不同范围、不同重复来源 | 保持分组，不把重复跨零当成无效或等效的证据累加 | 中 | REPHRASE |
| C103 · [L442](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:442) · H1 differentprotocol/seeds;readonly capabilityreference | Definition | H1记录与L442 | 此限定准确，应让摘要/表题也遵循，而非后文抵消强断言 | 低 | KEEP |
| C104 · [L459](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459) · 20epoch maximum about2.12e7,originalrequestaboveit | Mathematical | 20×ceil53100/128×2×10×128=21248000 | 正确硬上界；单次实际终点不能当全方法上界 | 低 | KEEP |
| C105 · [L459](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459) · secondstop shows memoryarms reachceilingearlier | Mechanistic / causal | 仅CUM/mnist101未达，A6格到达 | 当前这个CUM运行行动更少；未验证所有H2与所有seed的上限 | MAJOR：以单格泛化 | REPHRASE |
| C106 · [L459](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459) · memoryadvantage positive,no newcrossing over budgetinterval | Interpretive | E5四离散验证点 | 仅四点相对A均值正；不能保证点间无交叉，CUM/H2另有换序 | 中 | REPHRASE |
| C107 · [L459](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459) · both last readings below their12.75M peak | Empirical | E5表：FMNIST H2在6.37M为80.19，高于12.75M79.15 | 可说终点低于12.75M；不能称所有方法12.75M为自身峰值 | MINOR | REPHRASE |
| C108 · [L460](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:460) · no training/evaluation beyond recordedcells | Empirical | E5early1+7attempts与删除旧ledger记录 | 需重建全部尝试和testreceipt，不可只列最终144格 | MAJOR | ADD ANALYSIS |
| C109 · [L481](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481) · eventbudget revised after reachability before eventaccuracy | Definition | eventsv1/v2协议、not_reached与复用记录 | 披露真实修订，不能称原协议确认通过 | 低 | KEEP |
| C110 · [L514,517](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:514) · event H2−CUM all3 positive butallCIcrosszero | Empirical | eventraw9格与interval表 | 正方向观察成立，不能推额外benefit已确认 | 低 | KEEP |
| C111 · [L518](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:518) · ridge92/288 not bestlinear;no complex temporal advantage | Interpretive | ridge单fit与模型范围 | 结论克制合理；不存在复杂流处理证据 | 低 | KEEP |
| C112 · 审计扩展：旧B · nonconserved isolates conservation | Mechanistic / causal | run_novelty_v2.py:136–145,188–196 | 同时改变符号门控、数量、界、几何和代价，当前稿不作此claim | 若恢复则MAJOR | REMOVE CLAIM |
| C113 · 审计扩展：旧C · projected tests only need for projection | Mechanistic / causal | run_novelty_v2.py:197–206；u=(1,0,0,0)反例 | 浮点密集步与错误L1记账，不是同可行集的单因素比较 | 若恢复则MAJOR | REMOVE CLAIM |
| C114 · 审计扩展：措辞 · without backpropagation/gradient-based optimization is a contribution | Interpretive | 无autodiff但−V属于单位hinge次梯度；线性模型 | 无自动微分是实现事实，梯度无关及重大创新不成立；当前摘要未写 | 包装风险 | REPHRASE |
| C115 · 审计扩展：损失 · local alignment guarantees lossdescent | Mathematical | 本轮synthetic x=(2,0),(0,1)，hinge2→3 | 存在正alignment而损失上升的有限步反例；当前稿已否认此推论 | 若恢复则错误 | REMOVE CLAIM |
| C116 · 审计扩展：性能 · conservation improves learning | Mechanistic / causal | Prop1仅结构；历史B/C多因素 | 没有隔离的性能证据；最小贡献不需要它 | 缺直接因果证据 | REMOVE CLAIM |
| C117 · 未来争点 · strong reasonable feasible-selector comparison | Interpretive | 当前只用均匀弱负控制定位选择器 | 若评审关心竞争力，可另立协议；不属于现有claim必修 | 不阻断窄结论 | CAN DEFER TO REBUTTAL |
| C118 · 未来争点 · more seeds and sensitivity for generality | Interpretive | 已有主5seed+新5seed+多个任务 | 不改变当前方法身份错误，非无限追加理由 | 可选 | NICE-TO-HAVE |

可检索表：[claim_matrix.tsv](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/claim_matrix.tsv)。逐句原文索引：[sentence_inventory.md](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/sentence_inventory.md)。C112–C118是用户特别要求审计的历史/潜在/未来主张，不冒充当前稿原文；C01–C111为当前稿已出现的去重主张。

## 9. Local vote-alignment audit

对 A，论文的条件性 argmax 陈述成立；对 CUM/H2，应将目标向量明确写成 g，而不是当批 vote V。固定恰好 k 对时 \(\|\delta\|_2^2=2k\)，最大化 \(g^\top\delta\) 等价于最小化 \(\|g-\delta\|_2^2\)。允许少于 k 对时范数不固定，二者不再等价。特别是 g=0 时零动作是最近点，但强制 k 对仍是线性目标的一个最优解。

原稿给出的反例正确：g=(10,9,8,3,2,1)，k=2，冻结对为 (1,5)、(2,6)，各增益 8；只剩一对预算时提交 (1,5)，而可行 (1,6) 增益 9。边界丢弃第一对后，留下增益 8 的第二对也未重解全体合法候选。算法在这些情形保持合法，却不再最优。

**优化了什么？**它在上述条件下求解每行的瞬时线性动作选择问题；并未求解一个全程固定的全局分类优化问题。CUM/H2 的目标向量依赖状态与历史，记忆恒等式不补足长期收敛证明。

同时，不应过度反向断言“vote 和梯度无关”。对批次的单位间隔多类 hinge

\[
L_t(W)=\sum_{i\in I_t}[1+\max_{c\ne y_i}W_c^\top x_i-W_{y_i}^\top x_i]_+,
\]

在整数分数状态上，margin≤0 的样本 hinge 严格为正；margin≥2 时为零；margin=1 的折点可取零次梯度；对手并列选一个最大者。因此 \(-V_t\in\partial L_t(W)\) 是可直接推导的关系。A 的局部 oracle 也可以描述成对这个选定负次梯度的受限离散对齐；它不是普通梯度下降。

**真实有限步不必下降。**CPU 合成反例 C=d=2、k=1、W=0，两样本 x1=(2,0)、x2=(0,1)，标签都为第一类。V 的两行为 (2,1) 和 (−2,−1)，A 写入 W=((1,−1),(−1,1))；对齐内积为正，然而单位间隔 hinge 总和从 2 增到 3。无界阻塞、无预算截断，仍会发生。这直接排除了“局部对齐最优 ⇒ 每批分类 surrogate 下降”，不只是未观察到证明。

无需为保留局部选择定理增加分类收敛实验；应把 claim 精确限制在已证明的对象上。

## 10. Conservation audit

数学事实是每个**类别行内跨输入坐标**的 signed sum 保持初值零。不是同一输入坐标上所有类别权重和的守恒；原始 V 跨类别求和为零，但非线性逐行选择一般不会保持该列和。也不是非负突触总数、L1 权重质量、固定能量或有限硬件容量守恒。

证明所需假设已在第 4 节列出。边界过滤在更新前完成，保证完整配对后的可行性；不需要训练精度支持它。

**性能作用尚未识别。**当前没有一个同时保持方向、动作数、幅度、参数尺度、停止规则而只开关行和约束的端到端对照。可以保留“这是研究设定的约束”，不必宣称它是改善学习的原因。若坚持“守恒带来收益”，则这个独立机制 claim 需要新的控制设计，不能用 A 对 RAND 或 H2 对 CUM 代替。

## 11. Random-transfer audit

当前 RAND 是 P3 的独立模块，不等于旧 V2 的 F。两者不能混表。P3 的直接干预只更换坐标选择器并加入专用 RNG；其余初始条件与规则相同。

| 因素 | A 与 P3 RAND 的实际关系 |
|---|---|
| 输入、划分、零初始化 | 同 seed 匹配；初始化不是随机的 |
| 对手选择、投票公式、活跃门规则 | 相同规则；闭环运行后 V 的数值、错误样本、活跃类不保证相同 |
| 坐标位置与方向 | A 按 V 排序；RAND 用均匀随机排列的首 k 与末 k，正负端不看 V 值 |
| 更新幅度与支持上限 | 每对 ±1，每行最多 k 对；相同 |
| 权重界 | 同 10^9，本实验不会触界 |
| 累计修改与停止 | 同 J=12748800，预算前缀与最多20轮相同；提交配对总数相同 |
| 更新频率与每批动作 | 不同；RAND 每批满额，A 可有不活跃行 |
| 数据暴露 | RAND 每格637200；A 均值685507.2/659702.4，所以 RAND 实际**更少**，旧 RAND 结果文档写“更大”算反了 |
| 权重范数、有效轨迹、类别占优 | 未匹配，是选择器变化的后续结果；不能假定相同 |
| 随机性 | A 条件确定；RAND 有专用动作 RNG；五 seed 不能分离划分、顺序、动作采样方差 |

需区分因果审计的两层：这不是“直接同时改了很多独立开关”的坏对照。闭环轨迹、样本暴露和范数是选择器干预后的中介结果，因此可以估计**固定 J 停止策略下替换选择规则的总效应**。但它不能识别固定状态下的局部效应，也不能把总效应唯一归因为某个信息量指标、独立于样本暴露的方向质量或所有可行选择器的共同性质。

五级 claim 判定：

1. “两种规则的观察性能不同”：支持。
2. “按投票选择相对该均匀随机替代方案改善了所测固定 J 策略表现”：支持，注明配对 t 模型与设置。
3. “task-dependent selection is necessary”：只能作为这个特定 removal ablation 的口语摘要；正式文建议降级，未排除所有其它有效选择器。
4. “它解释了 TC-CRP 为什么有效”：不支持完整机制解释。
5. “选择器替换造成该实验协议下的总体性能变化”：作为程序性干预的有限总效应可讨论；“方向信息本身造成全部提升”的排他性中介归因不成立。

建议原文：**At the fixed modification budget, the vote-ranked policy substantially outperformed the specified uniform-random coordinate policy on both image tasks.** 后接样本暴露不同。没有必要为了维持这个较窄结论重跑一个同样本实验。

## 12. Nonconserved audit

当前稿主面板没有一个名为 nonconserved、等 J 的独立机制对照。历史 B 的实际代码位于 `run_novelty_v2.py`：从正票坐标取最多 k 个做 +1，从负票坐标取最多 k 个做 −1，正负个数不要求相等；该分支不执行 A 的配对界检查。

令正负选集分别 P(v),N(v)，则 \(\delta_B=\sum_{p\in P}e_p-\sum_{n\in N}e_n\)，行和变化为 \(|P|-|N|\)。这同时改变：可行集、符号门控、正负配额、实际非零数、每批 J、方向、范数、闭环信号与边界保护。A 可在全部 v 为正时仍选低票坐标做 −1；B 不会。这是具体可定位的直接设计差异，不只训练后自然分叉。

所以 A 对 B 回答的是“这两套执行器的整体表现如何”，不能回答纯粹守恒的性能收益。历史 N1 感知机也同时放松幅度、支持数和行零和，不能用作单因素 conservation switch。H1 保留整数与行零和，根本不是 nonconserved 对照。

最便宜修复：只报告历史 B 的真实定义和局限；如果当前稿不声称守恒提高精度，不必为这个问题补新实验。

## 13. Projected baseline audit

历史 C 先形成 B 的独立正负单位提议 u，再做 \(W'=(W+u)-\operatorname{mean}(W+u)\mathbf1\)。若 W 原来行零和，则实际 \(\delta_C=u-\operatorname{mean}(u)\mathbf1\)。这是投影到实数行零和超平面，不是投影到 TC-CRP 的整数、单位幅度、稀疏支持与历史预算联合可行集。

例 u=(1,0,0,0)，投影后为 (0.75,−0.25,−0.25,−0.25)：四个非零，非整数，真实 L1=1.5，而历史计数只记原始提议的1。代码无此阶段精确等 J，也不由该投影保证权重界。历史 C 的更新代价口径不能与 A 的 J 直接比较。

当前同特征浮点 D 则是 \(W=P-\operatorname{mean}(P)\) 的参数化加 hinge SGD，不是历史 C；这两个“零和浮点”参照应分开。

TC-CRP 更新后天然可行，是结构事实。它是否比投影更快、准确率更高、更稀疏或更稳定，需要定义 metric 和公平比较。当前证据不支持这些 superiority claims。不要为了证明“不需要 projection”而补精度实验；代码即可说明这一点。

## 14. 其它 baseline 的科学问题

| Baseline | Scientific Question | 当前最多能写的 Claim |
|---|---|---|
| P3 RAND | 同合法动作规则、固定 J 下，替换投票排序为均匀坐标选择会怎样？ | 指定 rank 策略显著优于指定弱随机策略；不能推出最优或普遍必要 |
| CUM vs A | 引入累计中心化信号的完整策略差异？ | 当前任务/预算上的记忆策略观察；不是守恒收益 |
| H2 vs CUM | 在同一框架中加入实际执行扣除的影响？ | 同外生 V 下改变轨迹；闭环精度效果不稳定、未建立普遍正益 |
| 共享 V 重放 | 去掉未来投票变化后，扣除是否机械上无作用？ | 不是无作用；不评价分类收益 |
| 历史 B | 独立符号坐标步与配平步的整体差异？ | 多因素执行器对比，不是纯 conservation effect |
| 历史 C | 浮点减均值修复后的整体行为？ | 放松整数/单位/支持约束的投影参照，旧成本记账不匹配 |
| N1 多类感知机 | 相同特征与读出下，一个直接加票近邻能达到什么水平？ | 已实现的近邻较高；float dtype 不代表数值非整数 |
| 浮点零和 hinge SGD | 放松单位与累计写入限制的线性优化参照？ | 最佳验证表现高于三臂；不是“去掉守恒”的参照 |
| H1：ΔW=U | 保留整数和零和，但放松单位幅度/支持限制后的方向性参照？ | 跨协议观察差 2.9/6.6 pp，不能称约束价格、上下界 |
| DVS ridge λ=1 | 同首事件表示上的一个实数线性可达点？ | 单次未调参参照31.944%；不是最强线性基线 |
| E1 TAU | **实际**累计记忆规则对温度采样参数的敏感性？ | 五个温度点的描述性结果；不能继续回答 A→RAND 的单因素插值 |
| E3 bound sweep | 界确实生效时，可行性、可达性和记忆策略如何变化？ | 部分配置触界且仍合法；无一般扣除收益或容量最优结论 |
| E4 fresh seeds | 原设置换五个拆分/顺序 seed 的表现？ | 新组描述性区间；不是新任务泛化，也不替换旧主判定 |
| E5 longer J | 修订后的可达范围内曲线怎样？ | 观察点的趋势；不证明收敛、饱和、连续区间不交叉 |
| 更强线性/SNN学习器 | 若主张竞争力，应与合理调参方法比较什么？ | 当前没有全域最强认证；不作 SOTA claim 时不必为数量补齐 |

已有对照大多有明确问题，问题不在“baseline 不够多”，而在被错误赋予超出设计的任务。RAND 不回答性能竞争力；H1 不隔离约束代价；投影 C 不公平匹配动作成本。若未来把论文重新定位为高性能方法，则需另立最强合理可行近邻的协议，这属于新的主张，不是当前最小版本不可缺少的补丁。

近期一手文献定向核查显示，多类竞争更新、约束下 EF、dual averaging+EF 及 integer-only training 均已有明确工作；当前 related work 已引用这些邻近方向。本轮没有做穷尽查新，不能认证首创：[Crammer & Singer](https://jmlr.org/papers/v3/crammer03a.html)、[Safe-EF](https://proceedings.mlr.press/v267/islamov25a.html)、[Dual Averaging + EControl](https://arxiv.org/abs/2510.03507)、[NITRO-D](https://arxiv.org/abs/2407.11698)。这些来源支持“宽泛组件已存在”，不直接证明 TC-CRP 完全等价于它们或毫无新颖性。

## 15. Alternative explanations

| 观察/机制叙述 | 未被排除的解释或因素 | 最便宜处理 |
|---|---|---|
| A远高于RAND，故方向解释全部学习 | 随机动作扩散、范数/间隔结构、训练数据暴露、活跃类别与闭环轨迹均变化 | 改为固定J完整策略差异；不要求全部中介逐一排除 |
| CUM优于A是保留有效需求 | 样本暴露、时间平均、历史信号尺度、类别偏置、隐式正则化均可能参与 | 保留策略观察，将具体机制标假设 |
| H2/CUM差小，说明扣除无用 | U尺度大、扣除弱；排序间隙/并列；门控阻止残差行动；有限预算与种子精度 | 不能等效；不为找显著性追加seed |
| 紧界下扣除应更有效 | 扣除仅减实际动作，未执行阻塞需求仍累计；界同时改变每批动作与读样本量 | 承认预期未支持，删除“证伪所有反馈价值” |
| E1温度谱证明方向信息的充分阈值 | 实际CUM记忆、采样方差、并列、归一化、信号分布随训练变动 | 重命名E1、去掉A端点等价和信息量机制推论 |
| 守恒正则化改善学习 | 去约束时幅度、支持、范数、可行集都变 | 无机制claim则停止；坚持因果claim才需新对照 |
| H1较高说明约束代价约3pp | 不同seed、epoch/选模、动作尺度、支持数、预算与轨迹 | 只保留跨协议参照差值 |
| CIFAR结果说明记忆在困难任务失效 | 灰度化、表示信息丢失、线性读出、预算不适配、统计波动 | 限定本表示和配置的均值，不写表示天花板 |
| RAND低于chance由常数类别偏好解释 | 真正恒定预测单一类别在平衡十类测试上恰为10%；2.18%需特征相关错误/偏好等解释 | 删除确定因果说法；需要时从现有预测做混淆分析，无需训练 |
| 新seed“更有证据” | 原95%与Bonferroni同时区间宽度不同，多组重复查看，测试集重复使用 | 同时呈现主判定及新增描述区间，不跨体系宣布成功 |

“Without backpropagation” 在无隐藏层线性模型中技术上可以成立，但贡献信息很弱。推荐 **error-driven, vote-ranked discrete unit updates, implemented without automatic differentiation**。不建议 “without gradient-based optimization”：−V 可以是 hinge 的一个次梯度。 “Without gradient descent” 若仅指没有普通 W−η∇L，可限定为 “does not take conventional gradient-descent steps”，仍不应拿它代替贡献。“Without differentiating a training loss” 是实现说明，不是数学信号没有损失解释的证明。原稿当前摘要并没有这组否定短语，勿为了审计问题凭空指控其已作此 claim。

“Spatially local executor”（L33）也须限定：写入发生在一行内，但 vote 需要监督标签、跨类别竞争，选坐标需要整行排序；这不满足仅凭单突触邻域信息的强局部性。

## 16. Abstract sentence-by-sentence audit

摘要全部在 L19。按标点拆为七句，并进一步拆开多重 claim。

| 句子 | 拆分后的主张 | 直接证据锚 | 判断与最便宜修复 |
|---|---|---|---|
| S1：动机与模型 | 有限突触容量作动机；整数；行代数和守恒；累计单位修改有界 | L23明示模型假设；Prop1；核心提交代码 | 三项数学结构可保留；“neuron model”换成约束线性读出，生物动机不得冒充器件事实 |
| S2：提出TC-CRP | 类判别票数形成优先级；每对+1/−1；预算约束 | vote_batch、topk_pairs、advance；式1–4 | 可保留。无projection来自执行代码；无需以精度佐证 |
| S3：理论与三臂 | 可行性；有条件逐行最优；memory identity；比较A/CUM/H2 | Prop1/2/3及代码、主表 | 分别成立，必须保留conditional；不蕴含分类损失下降 |
| S4a：RAND范围 | “keeping votes ... fixed”；准确率10.8–11.6% | P3表：11.558/9.612%；CIFAR RAND10.80% | 改为keeping the vote-generation rule；改正确任务数值，不能说逐步V数值相同 |
| S4b：温度 | A到uniform插值；十倍randomness几乎无代价；38.3% | 实际TAU=CUM-memory；E1仅五点 | 核心证据身份不符；从摘要删除该机制句，或重写为累计记忆温度采样的描述，不用“almost nothing” |
| S5a：新seed | CUM两任务优势区间排除零 | E4六项表、五种子、描述性95% | 数值保留，紧邻写未做同时校正、不替换旧主检验 |
| S5b：H2 | 三个independent data sets未决 | L19未命名三者，L440另用原图像、事件、新seed计三次 | 若指MNIST/FMNIST/DVS，请逐个命名；若指三轮实验，应写separate experiment/seed groups，复用test不构成三个独立数据集 |
| S5c：紧界 | 45–91%丢对且反馈未决 | E3完整18配置表；MNIST/B16约45–91%，FMNIST A约14%；B256无丢对 | 指明MNIST/B16或给完整范围；“无稳定正益”比“全部unresolved”准确 |
| S6：CIFAR | 记忆优势task dependent，A领先两记忆 | 三种子均值17.38/16.15/16.53 | 改为观察到的均值次序随任务改变；不推普遍无益 |
| S7：H1 | 去掉单位预算使88.1→91.0；因此bounds constraint cost | H1独立协议/seed/停止口径 | 删除因果动词与bounds；可写历史放松参照更高、不能隔离约束代价 |

摘要不能靠附录后面的限定来抵消前面的错误强断言。优先保留三项结构保证、准确描述的 A/RAND、主检验未确认稳定记忆收益及H2/CUM的未决边界；E1和H1不必承担摘要贡献。

可供后续改稿采用的窄版本内容骨架（本轮未替换原稿）：研究固定整数特征线性分类中的逐行零和单位写入预算；定义A/CUM/H2并证明可行性、条件性局部选择及记忆恒等式；固定J下排序策略显著优于指定均匀随机策略；原图像同时区间未确认记忆改善，新seed给出更正向的描述性观察但CIFAR均值次序反转；执行扣除能改变轨迹，其稳定附加精度收益未建立。不要再加入约束价格、随机性倍数或独立新数据集表述。

## 17. Top 5 highest-risk claims

1. **CRITICAL：E1是A到RAND的选择器插值。** L19/27/174/370/383；冻结代码和检查点证明TAU实际有CUM记忆。最小修复是明确实际算法并撤掉A端点等价/机制推断；不能把核心改成无记忆后仍保留旧数值标签。
2. **MAJOR：H1差距“bounds / price of the constraint”。** L19/174/441/444/457；跨协议参照不能界定或量化因果约束代价，且H1仍保留整数与零和。重写为定位参照。
3. **MAJOR：directional selection is necessary。** L162/397；对一个弱均匀替代方案的强优势不是对所有替代策略的必要性证明。限定为具体策略替换结果，连同样本暴露说明。
4. **MAJOR：记忆与紧界证据被过度合并。** L19/27/174/421/440；three independent data sets须说明究竟指哪三项；新seed组不是独立新数据集，95%描述区间不是旧同时确认，E3首差值符号错、FMNIST缺行、B256不触界。完整逐任务报告，不作普遍正益/无益判断。
5. **MAJOR：route-B“总共144训练、2882秒、历史不改”。** L368及状态记录；144是最终完成单元，异常记录另有1+7次E5尝试，至少152次；最终窗口不包含已明确记录的第一次31.179秒及第二次消耗。早期protocol/ledger被删除重建的记录与“no historical record modified”冲突。补足可追溯账本和范围说明，不能以最终success覆盖失败历史。

第5项目前不能推定超过164格或14400秒：已知至少152格仍低于上限，但缺失完整窗口阻止认证总资源。应分别写已知下界、可核对最终窗口、尚不能重建的部分。不得反向补造旧时间或把当前修订日期当事前冻结证明。

其它投稿前需修正的 MAJOR：L178/L323 的“紧容量未测”与E3矛盾；L33强空间局部性；摘要RAND数值；E1温度“充分区间”过度解释。定位性MINOR包括L27硬编码5.9–5.11小节引用实际不存在、E1表题声称有A最后一列但表内没有，以及E3正文说列出了触界坐标数但表列没有。

## 18. 投稿前必须完成的事情

**建议先做全部不需要新训练的修复。**

1. 为E1补正实际定义、冻结源码证据和checkpoint字段；重命名为CUM-memory temperature sampling。删掉A端点复现、连续信息量充分阈值和随机性倍数推断。保留旧原始数值和错误版本记录；若不愿在正文解释，撤下E1 headline并将其作为明确标注的探索性附录。
2. 逐处统一摘要/贡献/正文/附录：RAND为11.558/9.612%；H1仅作非配对参照；E4是新seed组描述区间；CIFAR只报均值次序；E3补全两任务、改−0.05并限定真实触界范围；主实验松界与E3紧界分开。
3. 对E5补资源与流程审计：最终144格与至少8次早期尝试分开，重建可得窗口和测试收据，披露两次目标调整与protocol/ledger重建，注明哪些验证已经看过；保留失败，不宣称全部由原初停止规则执行。现有报告不证明原始失败快照完整，缺失项需如实注明。
4. 补清楚 local oracle 作用于g、不是全局训练目标；写精确稀疏度；说明零和是signed row sum。保留当前已正确的条件和反例，不需要换核心方法。
5. 把AI使用声明改为可核实的事实：AI执行脚本、生成分析/图稿与“not used to generate any measurement or figure”目前范围冲突；“authors reviewed all...”由作者真实确认，不能由AI审计代为认证。区分实验测量来自执行程序与语言模型编造数据。
6. 完成这些修订后再做一次稿件—代码—数值交叉检查。当前匿名包打包自同一有记忆TAU核心，修正文稿不能忘记包内方法说明；如果只纠正标签，不应改写冻结历史源码或假装旧结果来自新代码。

**MUST RUN EXPERIMENT BEFORE SUBMISSION：对本报告提出的最小贡献，为零项。** 若坚持保留“无记忆A的温度纯插值”，必须先修正隔离实现与验证其身份，再依据新协议运行匹配端点的实验；若坚持“守恒因果收益”或“约束代价正好2.9pp”，也需要相应控制实验。推荐撤掉这些更强claim，而非为保住它们追加训练。

本轮已经完成证据发现、合成反例及保存预测复算；上述列表是改稿/记录修复建议，不表示本轮已改动历史材料。数学可行性正确并不使带错误实验身份的摘要可直接投稿。

## 19. 可以留给 rebuttal 的事情

- 审稿人针对明确争点要求的一个匹配动作预算、同样本暴露或合理近邻比较；先声明要隔离的是总策略效应还是某个中介机制。
- 若扣除的最小有意义效果仍被质疑，可前瞻设计等效或排除效应的统计方案；不要简单追加seed直到显著。
- 少量k、界或门控敏感性，但只回答具体范围问题，不把每个参数都扫一遍。
- 对现有预测做混淆矩阵、类别结构、同seed配对读数；多数可仅用旧产物，不必新推理。
- 更细的成本分解、动作存储开销，前提是明确不宣称硬件能效。

**不可留到rebuttal：**已知E1方法身份错误、摘要数值错误、H1因果误读、资源账本不一致和旧新结论冲突。这些是初稿正确性问题，不是审稿后可选增强。

## 20. 现在应该停止继续做的实验

- 不为增加数量再做类似图像数据集或更多seed；已有多个任务和重复组足够暴露当前结论边界。
- 不为证明H2有用而继续找更紧界、温度、预算、k或特殊seed；目前无需把它维护成默认赢家。
- 不为把曲线写成“饱和/收敛”继续延长J；有限观察点不能自动给理论解释。
- 不重开S-*标定、自适应配额和已关闭的失败候选；它们不是当前原始A/CUM/H2论文的投稿前依赖。
- 不增加没有对应主claim的生物真实性、能效、器件或深层SNN比较。
- 不跑“证明约束保持”的更多数据集实验：保持性由定义、归纳证明和实现检查支持。
- 不把改稿后的最小贡献再次扩张成“更复杂才值得投稿”；应该先解决贡献的重要性与直接近邻的差异。

## 21. 如果我是 ICLR reviewer，最可能提出的 critical questions

1. 这种signed row-sum与逐单位写入预算有什么独立于本算法的实际或理论需求？为何值得专门研究，而不是人为限制？
2. 与受约束的离散最陡方向、稀疏坐标选择、多类感知机和已有EF相比，新增的是哪一个非平凡问题或结果？
3. TAU为何保存并累计U？既然A无记忆，你们如何将E1解释成只改变A的选择随机性？
4. 局部oracle只在无阻塞、无截断时成立，它对真实紧界学习究竟提供了什么保证？是否有分类损失下降或长期性能结论？
5. H2为何用d倍中心化需求减单位动作？这个相对尺度如何影响扣除，为什么应预期在触界时更有益？
6. RAND是一种丢失坐标监督信息的弱控制；结果为什么证明你们的具体排序比其它合理可行选择器更有价值，而不只是比随机好？
7. 同J但不同样本数时，记忆或排序收益如何解释？你们估计的是完整停止策略的总效应，还是固定数据暴露的单因素效应？
8. 新seed的未校正区间、原来的同时区间以及重复使用测试集，应如何共同解释？“独立”到底是随机seed、数据集还是测试样本独立？
9. H1来自不同协议，为什么可以叫约束代价？单层同特征近邻已经更高，你们的贡献是否主要是一个约束问题刻画？
10. E5两次重启、早期记录重建与“144格、2882秒、历史未动”的说法如何相容？所有尝试、评价与协议修订是否都可审计？

**最终审稿判断：可行性、条件性局部选择和记忆恒等式是可信的窄结构结果；固定J策略差异提供了有限但有用的实证。当前E1身份错误和若干机制/成本强叙述必须先纠正。缩小claim后可以停止扩实验，但不能把证据完整等同于创新充分或ICLR录用有保障。**

审查范围补记：全文完成科学claim审读及禁词/破折号扫描，扫描记录在verification.json。未重新做PDF逐页视觉验收，未完整复现历史训练，也未认证所有外部文献的每条具体实现细节。写作偏好类词汇不用于掩盖或夸大上述科学风险。
