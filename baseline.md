# baseline.md —— TC-CRP 的已有工作对比清单

> 版本 v0.1（2026-09-10）。配套文档：方案参考书 `tc_crp.md`、诊断证据 `snn_cuda/docs/diagnosis.md`、既有结果 `snn_cuda/docs/results.md`。
> 这份文档的用途是：把"和时间竞争学习 / 守恒受体池"沾边的已发表工作尽可能找全，逐条说明**它像在哪、不像在哪、能不能当我们的对比工作**，最后给出 TC-CRP 的差异化定位与"被判增量"的风险清单。

## 0. 先交代 TC-CRP 是什么（方便本文档独立阅读）

TC-CRP（Temporal Competition under a Conserved Receptor Pool，守恒受体池下的时间竞争学习）是本项目正在设计的第五代学习机制。它面向"时间编码脉冲神经网络"（TTFS SNN，全称 time-to-first-spike spiking neural network：每个神经元在每个样本上最多发一个脉冲，用首个脉冲出现的时刻表示它对输入的响应强度，越早表示越强）：神经元权重是**带符号整数**，每个神经元的输入权重之和恒为 **0**（守恒约束，"受体池"是生物学比喻：突触可占用的受体总量有限）；学习时不使用任何梯度与链式法则，只做**守恒的一对单位转移**（某条突触 −1、另一条突触 +1，行和不变）；转移的方向由**时间竞争立场**决定——输出层比"实际首脉冲时刻"与"目标时刻"的先后（用时空代数里表示"先后"的原语 `≺` 判断），隐藏层用"该神经元对正确类的权重支持是否大于对错误类的支持"这一只用权重值与标签就能算出的投票。

一句话概括它与众不同的地方：**把学习从"权重的增减"改成"守恒预算下的资源重新分配"**。

## 1. 本文档怎么读

- 每个条目的字段固定为：**代号**（便于后文引用）、**论文**（标题、作者、发表处、年份）、**代码**（若有公开实现则给网址）、**机制一句话**、**像在哪**、**不像在哪**、**用途**（能否作为对比工作）、**增量风险**（高/中/低）。
- "增量风险"的判据是四个维度的重合度：**I** 用首脉冲时刻（TTFS）做裁决；**II** 权重总量守恒或归一化；**III** 不使用梯度、更新是局部的；**IV** 整数/离散权重与守恒式转移。同时命中 **II + IV**（也就是说，守恒和整数转移这两件我们认为最核心的事已经被人做过）判为**高**；命中 I + III 但不含 II/IV 判为**中**；只命中其中之一判为**低**。
- 元数据（尤其卷号、页码、文章号）凡是我没有当场核对到的，统一在 §12 的"待核实清单"里列出，正文里不再逐条加问号。**不要引用未核对的卷号**，以 §12 为准。
- 检索方式：见 §13 的检索日志。

---

## 2. 类别 A：TTFS 监督学习——梯度类（把首脉冲时刻当作可微的输出）

这一类是 TTFS 方向的主流，共同套路是：把"首脉冲时刻"写成膜电位、膜电位写成权重、权重写成输入的连续函数，然后用代理梯度（surrogate gradient，用一个光滑函数顶替"膜电位过阈值就发脉冲"这个不可导的阶跃）绕过不可导，最后照搬反向传播。

**A1 SpikeProp（最早的脉冲时刻反向传播）**
- 论文：Bohte, Kok, La Poutré, *Error-backpropagation in temporally encoded networks of spiking neurons*, Neurocomputing 48(1–4):17–37, 2002。
- 机制一句话：假设每个神经元恰好发一次，用"首个脉冲时刻对权重的偏导"做梯度下降。
- 像在哪：TTFS 裁决（维度 I）；多层监督。
- 不像在哪：重量级梯度（维度 II、III、IV 都不命中）；只处理单脉冲、单层里程碑式的工作。
- 用途：作为这一脉的"起点引用"，说明我们的问题设定有历史。
- 增量风险：低。

**A2 STBP（时空反向传播）**
- 论文：Wu, Deng, Li, Zhu, Shi, *Spatio-temporal backpropagation for training high-performance spiking neural networks*, Frontiers in Neuroscience 12:331, 2018。
- 机制一句话：把整个时间维度展开成计算图，沿时间与层双向反传，用代理梯度处理脉冲发放。
- 像在哪：监督、多层、时间域训练。
- 不像在哪：它是**多脉冲率编码**的主流范式，判决看输出层最大值；守恒、整数、局部性都没有。
- 用途：作为"梯度范式"的代表工作出现在相关工作里。
- 增量风险：低。

**A3 SLAYER**
- 论文：Shrestha, Orchard, *SLAYER: Spike layer error reassignment in time*, NeurIPS 31, 2018。
- 机制一句话：用脉冲响应核把误差在时间轴上反分配到每个脉冲，避免逐时刻 BPTT。
- 像在哪：直接优化脉冲时刻的分布。
- 不像在哪：仍是梯度方法，权重浮点无约束。
- 用途：相关工作。
- 增量风险：低。

**A4 SuperSpike**
- 论文：Zenke, Ganguli, *SuperSpike: supervised learning in multilayer spiking neural networks*, Neural Computation 30(6):1514–1541, 2018。
- 机制一句话：用一个近似脉冲导数的核函数做在线梯度下降。
- 像在哪：监督多层。
- 不像在哪：梯度、浮点、无守恒。
- 用途：相关工作；也是"代理梯度"的标准引用。
- 增量风险：低。

**A5 TSSL-BP（时间脉冲序列反向传播）**
- 论文：Zhang, Li, *Temporal spike sequence learning via backpropagation for deep spiking neural networks*, NeurIPS 33, 2020。
- 机制一句话：把误差分解为"层内时空依赖"与"层间时空依赖"两部分，按脉冲序列而不是按发放率计算误差。
- 像在哪：以**脉冲序列时刻**为学习目标（维度 I + III 的一半）。
- 不像在哪：本质仍是 BPTT 的近似，含全部梯度项；守恒与整数无关。
- 用途：相关工作与"梯度类天花板"的参照。
- 增量风险：低。

**A6 STiDi-BP（目前离我们最近的梯度类工作）**
- 论文：Mirsadeghi, Shalchian, Kheradpisheh, Masquelier, *STiDi-BP: Spike time displacement based error backpropagation in multilayer spiking neural networks*, Neurocomputing 439:302–316, 2021（HAL 全文与代码：https://hal.science/hal-04079767/document ，arXiv:2108.13621）。
- 公开数值：在卷积脉冲网络（CSNN）上 MNIST **99.2%**、Fashion-MNIST **92.8%**。
- 机制一句话：不反传脉冲发放那一刻的不可导项，而是直接反传"希望把首脉冲**移动多少**"这个位移量，逐层给每个神经元算一个期望发放时刻，再用膜电位对该时刻的线性近似把期望时刻转成权重更新。
- 像在哪：TTFS（I）；多层监督；**逐层期望发放时刻**这个思路我们在 TC-CRP 里也用到了（隐藏层要有自己的时间目标）；强调避免梯度链式爆炸（III 的一半）。
- 不像在哪：它终究要算 $\partial \hat t/\partial V$ 之类的**敏感度**，且权重是浮点、无任何约束；我们的隐藏层立场只用**权重值与标签**，一次导数都不出现；我们的更新是整数守恒转移。
- 用途：**核心对比工作**（`tc_crp.md` §7 已列出初步对照表）。它在 MNIST 上 99.2% 是我们必须面对的天花板参照。
- 增量风险：**中**（命中 I + III 的一半；不含 II 与 IV，因此不构成"机制被吃掉"）。

**A7 EventProp**
- 论文：Wunderlich, Pehle, *Event-based backpropagation can compute exact gradients for spiking neural networks*, Frontiers in Neuroscience, 2021（另见后续 EventProp 系列工作）。
- 机制一句话：把梯度写成脉冲事件的累加，得到与"脉冲事件数"成正比、与时间步数无关的精确梯度。
- 像在哪：事件驱动、时间域。
- 不像在哪：精确梯度本身；无守恒；浮点。
- 用途：相关工作（说明"事件驱动"不是我们独有的卖点）。
- 增量风险：低。

**A8 OTTT（在线贯穿时间训练）**
- 论文：Xiao, Yang, Yan, et al., *Online training through time for spiking neural networks*, NeurIPS 35, 2022。
- 机制一句话：只保留前向的即时状态，用"每时刻即时梯度"近似 BPTT，从而做到在线、低内存。
- 像在哪：在线更新、避免整条时间带的反传。
- 不像在哪：仍来自损失对权重的导数；守恒无关。
- 用途：相关工作。
- 增量风险：低。

**A9 TET（时间高效训练 / 时间误差重加权）**
- 论文：Deng, Li, Zhang, Gu, *Temporal efficient training of spiking neural network via gradient reweighting*, ICLR, 2022。
- 机制一句话：把每个时刻的损失加权累加，用"时间误差"（实际发放率与目标的差）驱动更新，避免逐时刻反传。
- 像在哪：这正是我们**第四代**已经实现过的"时间误差 × 资格迹"路线；它说明"用时间误差"本身不新。
- 不像在哪：它是损失重加权，仍属梯度训练；我们的第四代实测只有 0.2485（见 `snn_cuda/docs/results.md`），说明"时间误差"要生效必须解决总量失控问题。
- 用途：内部基线 + 外部对比工作（我们自己已实现，跑起来最省力）。
- 增量风险：低（但**必须引用**：否则会被质疑"时间误差"是旧酒）。

**A10 期望值驱动 STDP / Desire Backpropagation（轻量多层训练）**
- 论文：Gerlinghoff, et al., *A lightweight training algorithm for multi-layer spiking neural networks*, Neurocomputing, 2023（arXiv:2211.05412）；原文报告 MNIST 98.41%。
- 机制一句话：先用一路轻量反向通路算出每层每个神经元的"期望值 / 期望发放时刻"，再用这些期望值去调制 STDP 的权重更新，从而让局部规则也能训练多层。
- 像在哪：**非常像**——"逐层时间目标 + 局部权重更新"；这是我们隐藏层时间的同类设计。
- 不像在哪：期望值来自一路反向计算（隐含了梯度或至少是损失信息），且权重浮点、无守恒；没有整数转移。
- 用途：对比工作；同时是"我们隐藏层时间目标若有反向通路就落回旧范式"的警示。
- 增量风险：中。

**A11 DLTC（时间编码下的延迟学习）**
- 论文：Sun, et al., *Delay learning based on temporal coding in spiking neural networks*, Neural Networks, 2024。
- 机制一句话：不仅学权重，还学突触**延迟**，让首脉冲时刻更可控。
- 像在哪：时间域的直接操控；TTFS。
- 不像在哪：梯度类，浮点，无守恒。
- 用途：相关工作（提醒：时间域可操控的自由度不止权重）。
- 增量风险：低。

---

## 3. 类别 B：TTFS 监督学习——非梯度 / 局部（教师信号、时间差、奖励）

这一类不使用损失对权重的导数，靠"期望发放时刻与实际发放时刻之差"或"奖励/惩罚"来调制局部可塑性。它是我们最需要划清界限的一类。

**B1 Tempotron**
- 论文：Gütig, Sompolinsky, *The tempotron: a neuron that learns spike timing-based decisions*, Nature Neuroscience 9(3):420–428, 2006。
- 机制一句话：单神经元，膜电位是否越过阈值决定"发/不发"，用电压差而不是发放时刻直接做梯度下降。
- 像在哪：阈值事件裁决、只看相对早晚。
- 不像在哪：单神经元、无多层信用分配、无守恒、浮点。
- 用途：相关工作（"阈值裁决"的源头引用）。
- 增量风险：低。

**B2 ReSuMe（远程监督学习）**
- 论文：Ponulak, Kasiński, *Supervised learning in spiking neural networks with ReSuMe*, Neural Computation 22(2):467–509, 2010。
- 机制一句话：把"期望脉冲序列"与"实际脉冲序列"的差，通过一个 STDP 核 + 一个反 STDP 核作用到每条突触上。
- 像在哪：**期望时刻与实际时刻之差调制局部可塑性**（这是 TC-CRP 的立场 $s_o$ 的同类思想）；不使用链式法则。
- 不像在哪：需要教师给出完整期望脉冲序列、权重浮点、无守恒、主要面向单层；对隐藏层没有信用分配方案。
- 用途：对比工作（非梯度 TTFS 的代表）。
- 增量风险：中（命中 I + III）。

**B3 Chronotron**
- 论文：Florian, *The chronotron: a neuron that learns to fire temporally precise spike patterns*, PLoS ONE 7(8):e40233, 2012。
- 机制一句话：把"Victor–Purpura 距离"当作目标函数，用可在线计算的梯度让实际脉冲序列逼近目标序列。
- 像在哪：目标就是"时刻序列对齐"。
- 不像在哪：距离函数的梯度仍在；浮点；单层为主。
- 用途：相关工作。
- 增量风险：低。

**B4 SPAN / PSD（脉冲模式关联与精确脉冲驱动可塑性）**
- 论文：Mohemmed, et al., *SPAN: spike pattern association neuron for learning spatio-temporal spike patterns*, International Journal of Neural Systems 22(4), 2012；Yu, Tang, Tan, Li, *Precise-spike-driven synaptic plasticity*, IEEE TNNLS 24(9):1477–1490, 2013。
- 机制一句话：把脉冲序列卷积成连续信号，用类似 Widrow–Hoff（最小均方）的规则对齐目标。
- 像在哪：目标时刻驱动、局部。
- 不像在哪：浮点、无守恒、需要目标序列。
- 用途：相关工作。
- 增量风险：低。

**B5 Gütig 的聚合标签学习（aggregate-label learning）**
- 论文：Gütig, *Spiking neurons can discover predictive features by aggregate-label learning*, Science 351(6279):aab1657, 2016。
- 机制一句话：只告诉神经元"应该多发几个脉冲"（聚合标签），神经元自己反推出要提前/推迟多少。
- 像在哪：**反馈是粗粒度的（只有一个方向/一个数），细节由神经元内部机制补齐**——这正是 TC-CRP 的立场设计哲学。
- 不像在哪：单神经元、浮点、无守恒、无多层方案。
- 用途：对比工作（粗粒度反馈的经典引用，用来支撑"粗反馈也能学"的合理性）。
- 增量风险：中。

**B6 R-STDP（奖励调制 STDP）**
- 论文：Izhikevich 2007（见 F1）、Florian 2007（见 F2）、Mozafari, et al., *Bio-inspired digit recognition using reward-modulated spike-timing-dependent plasticity in deep convolutional networks*, Pattern Recognition 94:87–95, 2019。
- 机制一句话：先按 STDP 算出"资格"（eligibility，突触上留下的可塑性痕迹），再用奖励/惩罚的符号去调制它。
- 像在哪：三因子结构（痕迹 × 调制）；首脉冲 WTA。
- 不像在哪：调制只有 ±符号，更新量精度低；浮点权重；不做守恒；分类层通常要多个神经元配合。
- 用途：对比工作。
- 增量风险：低到中。

**B7 SSTDP（监督 STDP）**
- 论文：Liu, et al., *SSTDP: supervised spike timing dependent plasticity for efficient spiking neural network training*, Frontiers in Neuroscience, 2021（卷号/文章号见 §12）。
- 机制一句话：为每个输出神经元动态算出"期望时间区间"（由层内平均发放时刻 $T_\text{mean}$ 推得），用区间边界与实际时刻之差同时调制 STDP 的**符号与强度**。
- 像在哪：**期望时刻由层内平均发放时刻动态给出**（TC-CRP 隐藏层的 $t^*_i$ 采用"该层平均首脉冲"这一退路）；时刻差调制局部规则。
- 不像在哪：期望是"区间"而非"点"；只有输出层被监督（特征提取是另一套无监督 STDP）；浮点、无守恒；原文还依赖 BP 做非局部优化。
- 用途：**核心对比工作**；也是 TC-CRP 必须超过的"启发式时间目标"基线。
- 增量风险：中。

**B8 S2-STDP + PCN（稳定化监督 STDP + 成对竞争神经元）——本文档里最危险的对手**
- 澄清：**这是一篇论文（Goupy, Tirilly, Bilasco, Front. Neurosci. 18:1401690, 2024）里的两个贡献**，不是两个工作。S2-STDP 是一条**学习规则**（第一个贡献），PCN 是一个**训练架构**（第二个贡献，挂在 S2-STDP 之上再提升精度），因此下文拆成 B8a 与 B8b 两条。该文复现并用于比较的 R-STDP、SSTDP 是**别人的工作**（见 B6、B7）；它使用的卷积特征提取网络（CSNN，Falez et al. 2019）、单脉冲神经元模型（SSIF，Kheradpisheh & Masquelier 2020）、延迟编码（latency coding，Thorpe et al. 2001）以及**权重和归一化**（式 10，引自 Ferré et al. 2018 的异突触可塑性归一化）全部是**借用的**，不属于该文的创新。
- 论文：Goupy, Tirilly, Bilasco, *Paired competing neurons improving STDP supervised local learning in spiking neural networks*, Frontiers in Neuroscience 18:1401690, 2024（代码：https://gitlab.univ-lille.fr/fox/snn-pcn ；DOI: 10.3389/fnins.2024.1401690）。
- 该文宣称的四个贡献：（1）初步实验指出 SSTDP 用在“无监督 STDP 特征提取 + 监督分类层”上时有两个问题——每个 epoch 的 STDP 更新次数太少（更新率从约 50% 掉到 9%）、发放时刻饱和到最大发放时刻 $T_\text{max}$（平均发放时刻 0.98–0.99）；（2）提出 **S2-STDP** 修复这两点：把“期望时间区间”改成由层内平均发放时刻算出的**期望时刻点**，并允许“非目标神经元也接受正更新从而更早发放”；（3）提出 **PCN**：每个类别配一对神经元、类内横向抑制，让它们分别特化到目标/非目标样本，且**不引入任何额外超参数**；（4）在 MNIST / Fashion-MNIST / CIFAR-10 上超过同架构同神经元数下的 SOTA 监督 STDP 规则。
- 公开数值（摘要级，绝对精度见 §12）：在 CSNN-128 上，PCN 相对 S2-STDP 再提升 **0.78 pp（MNIST）/ 1.24 pp（Fashion-MNIST）/ 1.28 pp（CIFAR-10）**。
- **关键认识（对我们的意义）**：该文自己观察到的“发放时刻饱和到 $T_\text{max}$”与我们诊断出的“权重总量单向漂移”是**同一现象的两个侧面**（总量被单向推小，于是所有神经元越来越晚，而 TTFS 只看相对名次，所以名次反而变平）。他们的修法是“允许非目标神经元也被提前”（用双向更新缓解），我们的修法是**用守恒约束从结构上禁止总量变化**。同一个问题，他们缓解，我们禁止——这一段应当写进论文的动机。

**B8a S2-STDP（学习规则）**
- 机制一句话：每个神经元每样本最多发一个脉冲，第一个发放的神经元给出预测；训练时给**每一个**输出神经元算出期望时刻——正确类神经元 $T_j=T_\text{mean}-\frac{N-1}{N}g$（落在层平均**之前**），错误类神经元 $T_j=T_\text{mean}+\frac{1}{N}g$（落在层平均**之后**），其中 $T_\text{mean}$ 是该层平均发放时刻、$g$ 是时间间隔超参、$N$ 是类别数（两个偏移量互相配平，所以不额外引入超参）；误差 $e_j=(t_j-T_j)/T_\text{max}$ 同时调制乘性 STDP 的**符号与幅度**（$\Delta w_{ij}=e_j\,A_\pm\exp(-\beta(\cdot))$）；静默神经元在 $T_\text{max}$ 强制补一个假脉冲，保证每个神经元每样本都得到更新。
- 像在哪：**首脉冲裁决（I）**、**每样本单脉冲**、**局部更新、不含链式法则（III）**、**权重总量被约束（II，但形式是“正权和归一化”而不是“带符号零和”）**、时间目标由层内平均发放时刻动态给出（与我们隐藏层 $t^*$ 的退路设定一致）。
- 不像在哪：（a）误差是**连续浮点数值** $e_j$ 直接进入更新幅度，我们的输出层立场只有符号（由两个 `≺` 门决定），幅度是整数分级 $k$；（b）守恒是**乘性正权归一化**，只约束总量、不改变相对结构，神经元对共模（整体明暗）没有抵抗力，我们的**减性带符号零和**给出 $I_i=\sum_j\mu_{ij}(x_j-\bar x)$，共模免疫；（c）权重浮点且更新含指数饱和项，我们是有界整数之间的成对单位转移；（d）**它只训练分类层**，卷积/隐藏层完全是无监督 STDP，因此**没有解决多层信用分配**，我们的隐藏层有只用权重值与标签算出的立场；（e）它仍需 $g$、$A_\pm$、$\beta$ 等超参，并依赖“权重和归一化”这一借来的技术。
- 用途：**头号对比工作**（规则层面）。
- 增量风险：**高**。如果最终差异只停留在“把浮点换成整数、把归一化改成零和”，评委会说这是实现层面的改动，因此 §11.2 的四项差异化证据必须做出来。

**B8b PCN（训练架构）**
- 机制一句话：每个类别配一对神经元，同一对内互相横向抑制；每个样本只有先发放的那个（winner）抑制另一个（loser）并接受权重更新；文中不预设哪一个神经元负责目标、哪一个负责非目标，而是让这种分工在类内竞争里自发涌现；目的是降低每个神经元的训练要求（每个神经元主要只接受一种更新），同时让“非目标神经元”也提前发放以压低整体发放时刻。
- 像在哪：功能上与 TC-CRP 隐藏层立场的“对正确类的支持 vs 对错误类的支持”这一比较**同构**（都是让一部分单元偏向“支持本类”、一部分偏向“反对本类”）。
- 不像在哪：PCN 靠**增加神经元数量 + 横向抑制**在架构层实现竞争，我们用**权重值求和比较**在同一个神经元内实现，不增加神经元、不需要横向抑制连接；PCN 只作用于输出层，我们的立场机制层内通用。
- 用途：对比工作（架构层面）；也是“我们不加神经元就能得到配对竞争效果”这一主张的对照物。
- 增量风险：中。

**B9 Gardner 的首脉冲解码监督学习**
- 论文：Gardner, Grüning, *Supervised learning with first-to-spike decoding in multilayer spiking neural networks*, Frontiers in Computational Neuroscience 15:617862, 2021（同组更早工作：Gardner, Sporea, Grüning, PLoS ONE, 2015；Sporea, Grüning, PLoS ONE 8(5), 2013）。
- 机制一句话：网络按"谁先发谁赢"判决，学习规则直接用首脉冲时刻的误差逐层修正权重。
- 像在哪：**首脉冲解码 + 多层监督**，和我们的判决口径几乎一致。
- 不像在哪：梯度/敏感度风格，浮点，无守恒，整数无关。
- 用途：对比工作（TTFS 多层监督的"另一种走法"）。
- 增量风险：中。

**B10 单脉冲时间编码的迁移学习（较新）**
- 论文：Moqadasi, et al., *Temporal single spike coding for effective transfer learning in spiking neural networks*, 2025（Frontiers 系列，见 §12）。
- 机制一句话：把"正确输出神经元的发放时刻"直接当作目标时刻，其余神经元不设脉冲目标，配合迁移学习减少训练量。
- 像在哪：**目标时刻只给正确类**，这与我们输出层 $t^*_o$ 的设定一模一样。
- 不像在哪：不是守恒机制；依赖预训练与迁移；浮点。
- 用途：相关工作（说明"给正确类设目标时刻"本身不新）。
- 增量风险：低到中。

---

## 4. 类别 C：守恒 / 资源约束的突触学习（**我们必须逐条划清的一类**）

这一类的共同点是"权重不能自由增长，必须有某种总量约束"。TC-CRP 的第一支柱就落在这里，所以这一节是**被判增量的最大风险区**。

**C1 协方差规则与减性归一化（数学祖先）**
- 论文：Sejnowski, *Storing covariance with nonlinearly interacting neurons*, Journal of Mathematical Biology 4:303–321, 1977；Oja, *Simplified neuron model as a principal component analyzer*, Journal of Mathematical Biology 15:267–273, 1982；Miller, MacKay, *The role of constraints in Hebbian learning*, Neural Computation 6(1):100–126, 1994。
- 机制一句话：若把输入先减去其均值再乘权重（协方差规则），并在学习时施加"权重和不变"的**减性归一化**（一条突触 +Δ 就必须有另一条 −Δ），那么突触之间就产生竞争、权重不会无限增长。
- 像在哪：**数学上与 TC-CRP 的守恒内核同源**：$\sum_j \mu_{ij}=0$ 使电流只依赖 $x_j-\bar x$；"一处 +Δ、一处 −Δ"就是减性归一化。
- 不像在哪：这些是**率编码**（rate coding，用发放频率表示强度）的 Hebbian 学习，没有首脉冲时刻、没有任务误差、没有多层信用分配、也没有整数与硬件语义。
- 用途：**必须引用**。这是"守恒 = 竞争"的最早出处，不引用会被认为不了解文献；引用了则可以把 TC-CRP 定位成"把减性归一化搬进 TTFS 监督学习，并给出离散转移算子"。
- 增量风险：**中**（保守说中偏高）。它不含维度 I、IV，因此不足以吃掉我们，但它决定了我们对"守恒"这一点的表述不能再宣称是新思想。

**C2 突触缩放（synaptic scaling）**
- 论文：Turrigiano, Leslie, Desai, Rutherford, Nelson, *Activity-dependent scaling of quantal amplitude in neocortical neurons*, Nature 391:892–896, 1998；Turrigiano, Nelson, *Homeostatic plasticity in the developing nervous system*, Nature Reviews Neuroscience 5:97–107, 2004。
- 机制一句话：神经元用**乘性**方式整体缩放自己的所有输入突触，使自身发放率回到目标区间。
- 像在哪：总量约束、神经元层面的自稳态。
- 不像在哪：乘性缩放只改总量、不改**相对**结构（对 TTFS 的名次没有任何作用）；无任务信息。
- 用途：相关工作（说明"总量约束"在生物上是常态）。
- 增量风险：低。**但它提示我们一个真实的危险**：乘性守恒对 TTFS 名次无用，只有**减性/零和**守恒才改变相对结构——这恰好是我们相对 S2-STDP 式归一化的核心差异，应当在论文里正面写出来。

**C3 异突触可塑性（heterosynaptic plasticity）**
- 论文：Chistiakova, Bannon, Bazhenov, Volgushev, *Homeostatic role of heterosynaptic plasticity: models and experiments*, Frontiers in Computational Neuroscience 9:89, 2015（综述）。
- 机制一句话：某条突触被强化时，同一神经元上未被激活的突触会被削弱（"补偿性"变化），总权重因此稳定。
- 像在哪：**"一处 +1、另一处 −1"在生物学上就叫异突触可塑性**。
- 不像在哪：现象与模型综述，无 TTFS、无监督任务、无整数。
- 用途：**必须引用**，作为 TC-CRP 守恒转移的生物学依据（这是一个加分点，不是减分点）。
- 增量风险：低。

**C4 突触为受体而竞争（受体池）**
- 论文：Triesch, Vo, Hafner, *Competition for synaptic building blocks shapes synaptic plasticity*, eLife 7:e37836, 2018；Hafner, Triesch, *Synaptic logistics: competing over shared resources*, Molecular and Cellular Neuroscience, 2023。
- 机制一句话：树突局部有一个**神经递质受体池**（AMPA 受体在突触与树突池之间往返），突触要变强必须从池里抢受体，抢不到就会被"剥夺"（deprivation）而变弱。
- 像在哪：**"受体池"这个词和这个比喻就是从这里来的**；局部竞争、资源有限、总量守恒。
- 不像在哪：是**无监督**的 Hebbian/自稳态模型，目的是解释生物现象（突触竞争、剥夺效应）；没有分类任务、没有脉冲时刻、池子挂在树突而不是"每个神经元一行权重之和为零"这种严格的代数约束。
- 用途：**必须引用**，并且要在论文里明确我们的池与它的差别：我们的池给出的是**零和代数约束**（可导出共模免疫），不是生物学的比例竞争。
- 增量风险：中。

**C5 Synaptic balancing（突触平衡：守恒量的现代版本）**
- 论文：Stock, Harvey, Ocko, Ganguli, *Synaptic balancing: a biologically plausible local learning rule that provably increases neural network noise robustness without sacrificing task performance*, PLoS Computational Biology 18(9):e1010418, 2022（代码：https://github.com/chris-stock/synaptic-balancing ）。
- 机制一句话：找到一类"任务保持变换"（对每个神经元的输入侧与输出侧做互为倒数的正缩放），在这条流形上做梯度下降，得到的局部规则使每个神经元**输入侧总代价等于输出侧总代价**；过程保持若干守恒量（包括整个"输入→输出轨迹"映射）。
- 像在哪：**"守恒量 + 局部规则 + 不改任务"的现代权威版本**；结论也是"局部规则可以只在守恒流形上移动"这一思维方式。
- 不像在哪：它**不学习任务**，只是在既有权重上做鲁棒性重整（任务性能不变）；针对的是率编码循环网络（有齐次非线性假设）；守恒的对象是入/出代价的平衡而非行和为零；权重浮点连续。
- 用途：**必须引用**，并且要在"相关工作"里说明：TC-CRP 用守恒约束去**承担学习本身**（转移方向由时间竞争立场决定），而 synaptic balancing 用守恒去**约束一个正则化过程**。
- 增量风险：中（若我们把机制写成"守恒 + 局部 = 新"，会被这篇直接打回）。

**C6 自稳态归一化优化神经群体编码**
- 论文：Mayzel, Schneidman, *Homeostatic synaptic normalization optimizes learning in network models of neural population codes*, eLife（reviewed preprint 96566）, 2024。
- 机制一句话：在学习规则里加入突触归一化（保持权重和/或范数），可以同时维持发放自稳态并提高编码学习的质量。
- 像在哪：**用归一化提升学习质量**这一结论与我们"守恒防塌陷"的动机直接对应。
- 不像在哪：率编码群体模型，无 TTFS，无整数，无监督任务的时刻对齐。
- 用途：对比工作（支撑"归一化有益"这一动机，同时提醒我们动机不新）。
- 增量风险：中。

**C7 抑制性可塑性与 E/I 平衡**
- 论文：Vogels, Sprekeler, Zenke, Clopath, Gerstner, *Inhibitory plasticity balances excitation and inhibition in sensory pathways and memory networks*, Science 334:1569–1573, 2011；Miehl, et al., *Stability and learning in excitatory synapses by nonlinear inhibitory plasticity*, PLoS Computational Biology, 2022；Trapp, Echeveste, Gros, *E-I balance emerges naturally from continuous Hebbian self-limitation*, 2018；Perthame, et al., *Distributed synaptic weights in a LIF neural network and learning rules*, 2017。
- 机制一句话：抑制性突触根据兴奋性神经元的发放率调整自己，使网络自动维持"兴奋—抑制平衡"，从而既有稳定性又有可塑性。
- 像在哪：**负权重（抑制性）在稳定学习中的作用**——这正是我们解除"权重必须非负"这一人为约束后获得的自由度；"平衡"与我们的零和约束在直觉上同族。
- 不像在哪：平衡是动态反馈（抑制跟随兴奋），不是每行零和的静态代数约束；率编码为主；浮点。
- 用途：**必须引用**（尤其 Vogels 2011），用来支持"带符号权重是必要的"这一设计判断。
- 增量风险：低到中。

**C8 无监督 STDP 中的权值和归一化（就在我们头号对比工作里）**
- 论文：Ferré, Mamalet, Thorpe, *Unsupervised feature learning with winner-takes-all based STDP*, Frontiers in Computational Neuroscience 12:24, 2018；以及 B8 的式 10。
- 机制一句话：WTA-STDP 学完之后把每个神经元的权重和重新归一化到初始值，防止少数突触吃掉全部权重。
- 像在哪：**正权和守恒 + 首脉冲 WTA**，与 TC-CRP 表面结构高度重合。
- 不像在哪：只有正权重（因此没有共模免疫）；无监督；无时间目标；浮点。
- 用途：对比工作；**同时是"我们若只做到正权和守恒就毫无新意"的直接证据**。
- 增量风险：**高**（但可通过"带符号零和 + 整数转移 + 共模免疫实验"撇清，见 §10）。

**C9 离散突触状态（整数权重的生物学依据）**
- 论文：Amit, Fusi, *Learning in neural networks with material synapses*, Neural Computation 6(5):957–982, 1994；Fusi, Drew, Abbott, *Cascade models of synaptically stored memories*, Neuron 45(4):599–611, 2005；Benna, Fusi, *Computational principles of synaptic memory consolidation*, Nature Neuroscience 19(12):1697–1706, 2016。
- 机制一句话：真实突触的可塑性是有限个离散状态之间的随机跳转，记忆容量与稳定性由此而来。
- 像在哪：**整数权重、离散单位跳转、随机性**这三个设定都有坚实的理论与实验依据；我们的整数转移不是权宜之计。
- 不像在哪：讨论记忆与巩固，不涉及 TTFS 监督任务。
- 用途：相关工作（为"整数权重"提供合法性引用，顺便回应"为什么不用浮点"的提问）。
- 增量风险：低。

---

## 5. 类别 D：整数 / 离散 / 量化权重的脉冲网络

这一类解决的是"能不能用整数算"的工程问题，通常仍然沿用梯度训练，只在推理或训练中把数值量化。

**D1 全整数脉冲网络 + 动态阈值**
- 论文：Zou, et al., *An all integer-based spiking neural network with dynamic threshold*, 2024（PMC11685137，发表处见 §12）。
- 机制一句话：把突触权重与发放阈值同时量化成整数，并用动态阈值补偿量化误差。
- 像在哪：**整数权重 + 整数阈值**，与我们的权重表示一致。
- 不像在哪：学习仍来自 BP 类方法；没有守恒约束；没有"单位转移"这种离散可塑性算子。
- 用途：相关工作（证明整数 SNN 可训练，同时说明"整数"本身不是创新点）。
- 增量风险：低。

**D2 三元 / 二值权重 SNN**
- 论文：Gupta, et al., *Unsupervised learning in a ternary SNN using STDP*, IEEE, 2024（MNIST 82%）；*A low-power, high-accuracy with fully on-chip ternary …*, Microprocessors and Microsystems, 2022（MNIST 97%，三层全连接）；HardF-SNN, Liu, et al., AAAI, 2026。
- 机制一句话：权重限制在 {−1, 0, +1} 或若干离散档位上，用 STDP 或量化感知训练学习。
- 像在哪：**离散权重 + 局部 STDP 可训练**；三元权重甚至自带"±1 单位"的味道。
- 不像在哪：没有守恒（三元权重照样可以整体漂移）；大多没有多层的时刻信用分配；精度参照（82%/97%）与本任务口径不一。
- 用途：对比工作（"离散权重能学到什么程度"的参照）。
- 增量风险：低到中。

**D3 全整数在线训练 / 整数训练算法**
- 论文：*Full integer arithmetic online training for spiking neural networks*, arXiv:2509.06636, 2025。
- 机制一句话：整套在线训练（含前向与更新）只用整数混合精度算术，目标是省内存与功耗。
- 像在哪：**整数算术的训练流程**与我们的硬件语义目标一致。
- 不像在哪：它关心数值精度与效率，不关心更新算子的因果结构；没有守恒、没有 TTFS 立场。
- 用途：相关工作（说明"整数训练"已有先例；也提示我们可以把"整数 + 事件驱动 + 守恒"写成硬件叙事）。
- 增量风险：低。

---

## 6. 类别 E：时空代数 / race logic / 时域计算

TC-CRP 用时空代数的 `+1`（延迟）、`∧`（取最早）、`≺`（先后）三个原语描述整个机制。这一节的工作提供这套语言的出处与硬件落点。

**E1 时空计算书（STA 的源头）**
- 文献：Smith, *Space-Time Computing with Temporal Neural Networks*, Morgan & Claypool（Synthesis Lectures on Computer Architecture）, 2018；同作者的 ISCA 2019 主题报告 "A roadmap for reverse architecting the brain's neocortex"。
- 机制一句话：把"时间"当作信号本身，用延迟线、取最早（OR/AND 的时序对应）等基本原语构建神经计算，主张时间域计算在能耗上有先天优势。
- 像在哪：**这就是 `+1 / ∧ / ≺` 这套最小门库的来源**；我们借用它描述学习规则，是本项目的既定路线（约束 A13）。
- 不像在哪：书里讲的是**计算架构**，没有学习规则、没有监督任务、没有守恒。
- 用途：方法学依据；必须在论文里引用以证明"用 STA 描述"不是自造术语。
- 增量风险：低。**同时这也是我们的机会**：把监督学习规则完整地翻译成 STA 门级过程的工作，我们没有找到。

**E2 Race logic（竞速逻辑）**
- 文献：Madhavan, Sherwood, Strukov 等关于 race logic 的系列工作（2019 起；综述性入口：https://arxiv.org/html/2009.14243v1 ；NIST 项目页：https://www.nist.gov/programs-projects/temporal-computing ）。
- 机制一句话：让信号在同一时刻出发、靠传播延迟不同来"竞速"，先到者胜；用这一机制在硬件上直接实现动态规划、排序、比对等算法。
- 像在哪：**"先到者胜"就是我们的 TTFS 裁决**；延迟编码 = `+1` 原语；our "求和比较" 用 arbiter 实现的说法也来自这里。
- 不像在哪：硬件与算法层，不涉及可塑性、不涉及分类训练。
- 用途：硬件叙事与 STA 依据。
- 增量风险：低。

**E3 脉冲 WTA 的计算理论**
- 论文：Oster, Douglas, Liu, *Computation with spikes in a winner-take-all network*, Neural Computation 21(9):2437–2465, 2009。
- 机制一句话：用横向抑制让网络在若干个脉冲时间之内决出"谁最先"，并证明它能实现任意复杂的决策。
- 像在哪：**严格的 TTFS 竞争裁决**——"静默/并列算错"这一严厉口径在这里有理论支撑。
- 不像在哪：纯计算理论，没有学习规则。
- 用途：裁决口径的理论依据。
- 增量风险：低。

---

## 7. 类别 F：三因子规则与资格迹（我们"资格迹 × 调制"的祖先）

**F1 三因子学习的综述与实验基础**
- 文献：Izhikevich, *Solving the distal reward problem through linkage of STDP and dopamine signaling*, Cerebral Cortex 17(10):2443–2452, 2007；Florian, *Reinforcement learning through modulation of spike-timing-dependent synaptic plasticity*, Neural Computation 19(6):1468–1502, 2007；Legenstein, Pecevski, Maass, *A learning theory for reward-modulated spike-timing-dependent plasticity with application to biofeedback*, PLoS Computational Biology, 2008；Frémaux, Gerstner, *Neuromodulated spike-timing-dependent plasticity and theory of three-factor learning rules*, Frontiers in Neural Circuits 9:85, 2016；Gerstner, Lehmann, Liakoni, Corneil, Brea, *Eligibility traces and plasticity on behavioral time scales*, Frontiers in Neural Circuits 12:53, 2018。
- 机制一句话：突触上留下随时间衰减的"资格迹"（eligibility trace，记录最近"前—后"脉冲配对），再由一个全局的第三因子（奖励、误差、神经调质）决定这些痕迹是否被固化。
- 像在哪：**我们的资格迹 $E_j(\hat t_i)$（前脉冲是否早于本神经元首个脉冲）以及"第三因子=竞争立场"的结构，都属于这一族**。
- 不像在哪：第三因子通常是全局标量（奖励/损失），我们用的是**逐神经元、由权重的贡献差投票**；且我们额外要求整数守恒转移。
- 用途：**必须引用**。引用之后我们才能把创新点准确地落在"第三因子的构造方式"和"守恒转移算子"上，而不是落在"三因子"这个框架上。
- 增量风险：中（框架层）。

**F2 e-prop（脉冲网络中的局部三因子）**
- 论文：Bellec, Scherr, Subramoney, Hajek, Salaj, Legenstein, Maass, *A solution to the learning dilemma for recurrent networks of spiking neurons*, Nature Communications 11:3625, 2020；同组 LSNN 工作见 NeurIPS 2018。
- 机制一句话：把 BPTT 的梯度分解成"局部资格迹 × 自上而下的学习信号"，得到与 BPTT 性能接近但完全在线的局部规则。
- 像在哪：**局部资格迹 × 自上而下的调制信号**，这正是 TC-CRP 隐藏层的结构（资格迹来自本层因果划分，调制来自上层/标签）。
- 不像在哪：学习信号仍是梯度的近似（$L_j$ 由损失导数推得），浮点、无守恒、无整数。
- 用途：**核心对比工作**（"局部规则也能学"的最强论点与最强对手）。
- 增量风险：中。

**F3 树突误差分配一脉**
- 论文：Urbanczik, Senn, *Learning by the dendritic prediction principle*, Neuron 81(3):521–528, 2014；Guerguiev, Lillicrap, Richards, *Towards deep learning with segregated dendrites*, eLife 6:e22901, 2017；Sacramento, Costa, Bengio, Senn, *Dendritic cortical microcircuits approximate the backpropagation algorithm*, NeurIPS 31, 2018；Payeur, Guerguiev, Zenke, Richards, Naud, *Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits*, Nature Neuroscience 24:1010–1019, 2021。
- 机制一句话：把"自上而下的误差"和"自下而上的输入"分别接到树突的不同隔间，用隔间的电压差或爆发（burst）作为局部学习信号，从而在生物上实现近似反传的信用分配。
- 像在哪：关心"隐藏层如何拿到有用的学习信号"这个我们同样要解决的问题。
- 不像在哪：本质上是反传的生物近似（仍依赖误差的数值大小与符号的连续组合）；浮点；无守恒。
- 用途：相关工作（说明"隐藏层信用分配"的解法家族，并界定我们走的是另一条：只用权重值与标签投票）。
- 增量风险：低到中。

---

## 8. 类别 G：无权重传输 / 局部信用分配

**G1 反馈对齐家族**
- 论文：Kolen, Pollack, *Backpropagation without weight transport*, 1994；Lillicrap, Cownden, Tweed, Akerman, *Random synaptic feedback weights support error backpropagation for deep learning*, Nature Communications 7:13276, 2016；Nøkland, *Direct feedback alignment provides learning in deep neural networks*, NeurIPS 29, 2016；Samadi, Lillicrap, Tweed, *Deep learning with dynamic spiking neurons and fixed feedback weights*, Neural Computation 29(2):473–493, 2017。
- 机制一句话：反向通路不需要与正向权重互为转置，用**固定随机**的反馈矩阵也能把误差送回隐藏层。
- 像在哪：**隐藏层不需要"精确的"自上而下信号**这一结论，为 TC-CRP 用"权重值投票"这种粗糙代理提供了合法性。
- 不像在哪：它们仍在传播**误差向量**（损失导数），而我们连损失导数都没有；浮点、无守恒。
- 用途：相关工作；**重要**——它能使"我们隐藏层的投票信号很粗糙"这一质疑失效。
- 增量风险：低。

**G2 脉冲对齐学习（SAL，很新）**
- 论文：Gierlich, et al., *Spike-based alignment learning solves the weight transport problem*, Nature Communications, 2026（arXiv:2503.02642）。
- 机制一句话：用突触局部的噪声相关结构自动对齐正反向通路，解决"权重传输问题"。
- 像在哪：目标同样是**完全局部、无权重传输**的学习。
- 不像在哪：仍是 BP 类目标；浮点；无守恒、无 TTFS 裁决。
- 用途：相关工作（最新进展，说明该赛道很热；引用它可以把我们与"另一条局部化路线"区分开）。
- 增量风险：低。

---

## 9. 类别 H：无监督 STDP + 首脉冲 WTA 特征学习（判决口径的邻居）

- **H1** Thorpe, Fize, Marlot, *Speed of processing in the human visual system*, Nature 381:520–522, 1996；Van Rullen, Thorpe, *Rate coding versus temporal order coding*, Neural Computation 13(6):1255–1283, 2001；Guo, Fouda, Eltawil, Salama, *Neural coding in spiking neural networks: a comparative study*, Frontiers in Neuroscience, 2021。→ 支撑"用首脉冲时刻编码信息"的合理性（**我们的中点式率编码（把 T 等分成 v 段、在每段中点发放）与他们的 latency coding 属于同一思想**，必须引用以免被当成新编码）。
- **H2** Masquelier, Guyonneau, Thorpe, *Competitive STDP-based spike pattern learning*, Neural Computation 21(5):1259–1276, 2009。→ 首脉冲 WTA + 横向抑制的经典；我们的"严格 TTFS 裁决"与它同源。
- **H3** Diehl, Cook, *Unsupervised learning of digit recognition using spike-timing-dependent plasticity*, Frontiers in Computational Neuroscience 9:99, 2015（MNIST 无监督 95%）；Kheradpisheh, Ganjtabesh, Thorpe, Masquelier, *STDP-based spiking deep convolutional neural networks for object recognition*, Neural Networks 99:56–67, 2018；Falez, et al., CSNN 系列（2019–2020）；Tavanaei, Maida, *Multi-layer spiking neural networks trained with BP-STDP*, 2019。
  - 像在哪：**首脉冲 WTA + 权重归一化 + 无监督卷积特征**，是 B8/S2-STDP 的前置模块，也是我们卷积层前向（约束 A2）的邻居。
  - 不像在哪：无监督、需要外部分类器、浮点。
  - 用途：对比工作（我们的卷积层若只做前向特征提取，就必须解释与这套无监督方案的关系）。

---

## 10. 与我们自己前四代的关系（内部基线）

按 `snn_cuda/docs/results.md` 与 `snn_cuda/docs/diagnosis.md` 记录，本项目此前的四代机制与最好成绩是：

| 代次 | 机制 | 最好成绩 | 失败模式 |
|---|---|---|---|
| 第一代 | 非负整数 µ + 三因子 Hebb（资格迹 × 活动温度计 × 首脉冲冻结的巧合项），受体池预算守恒 | MNIST 0.0872 → 0.1562（T=4096、漏电周期 16、稀疏连接、门控关闭） | 隐藏层 µ 被单向侵蚀，池子被抽干 |
| 第二代 | TET 式"时间误差 × 资格迹"（浮点权重 + 整数层混合） | MNIST 0.2485（架构 784-256-10，40 轮） | 时间误差的更新量会整体推大/推小权重，名次反而变平 |
| 第三代 | Dale 双通路（正/负权重分别持池） | 0.0716 → 0.0590，静默率 0.45–0.66 | 减速有两条通路（削弱兴奋 + 增强抑制），加速只有一条，吸收进静默 |
| 第四代 | STCL 时间竞争（≺ 门计数 + 符号调制） | 训练并列率 0.95，精度 0.004 | 调制行稀疏导致整行等幅更新，tanh 压缩后失去区分度 |

合成数据上，2 类问题可达 1.0000、10 类可达 0.8906，说明**机制在小规模上是能工作的**，瓶颈在真实图像与全量规模。

这四代的价值在于：它们给出了"总量失控是共同死因"这一诊断，而这正是 TC-CRP 第一支柱（守恒）的直接来源。**在论文里应当把这段写成"我们从失败中得到的诊断"，它是本文动机的第一手证据，也是与所有对比工作不同的地方（他们不需要面对这个问题，因为他们用梯度或浮点）。**

---

## 11. 汇总：TC-CRP 的差异化定位与增量风险

**11.1 三个最接近的对手（必须同台比较）**

1. **B8 S2-STDP + PCN（Goupy 2024）**：TTFS + 每样本单脉冲 + 首脉冲判决 + 局部更新 + 权重和守恒。这是"组合上最接近我们"的已发表工作。
2. **A6 STiDi-BP（Mirsadeghi 2021）**：多层 TTFS 监督 + 逐层期望发放时刻，MNIST 99.2% / F-MNIST 92.8%，是精度上的参照。
3. **C5 Synaptic balancing（Stock 2022）**：守恒量 + 局部规则 + 不牺牲任务性能的现代理论版本。

**11.2 我们的四条差异化主张（每条都要有可执行的实验证据）**

- **D1 守恒的形式不同，效果也不同**：S2-STDP 与 WTA-STDP 保持的是**正权和**（乘性归一化），它只约束总量、不改变相对结构，神经元对输入的共模（整体明暗）毫无抵抗力；TC-CRP 保持**带符号零和**，于是 $I_i(t)=\sum_j \mu_{ij}(x_j(t)-\bar x(t))$，**结构上免疫共模**。
  - 需要的证据：**共模扰动实验**——给所有输入加一个随时间缓慢变化的公共偏置，比较两种守恒下的 strict TTFS 精度。这是只有零和约束才能拿出的结果，也是把我们从"工程改动"里救出来的关键实验。
- **D2 更新算子是整数守恒转移，而非乘性 STDP 或梯度步**：一条突触 +1 必然伴随另一条 −1，行和恒为 0，且权重是有界整数。
  - 需要的证据：**位级可复现与确定性**（同一随机种子在 GPU 上两次运行结果完全一致）、**整数溢出/饱和审计**、**守恒误差恒为 0 的不变式检查**（对应 `tc_crp.md` 的 G1 关卡）。
- **D3 隐藏层信用分配不含任何导数**：输出层立场来自两个 `≺` 门的比较；隐藏层立场来自 $\operatorname{sign}(\sum_{o=c}\mu_{oh}-\sum_{o\neq c}\mu_{oh})$，只用权重值与标签。
  - 需要的证据：**无导数审计**——把实现里所有梯度相关的 API 调用清点出来（应当为零），并证明"投票信号即使被随机替换成 ±1 噪声，训练仍能收敛到相近精度"（对应 G1/G2 关卡）。G1 家族（§8）是这条的文献支撑。
- **D4 全流程可用 STA 最小门库表达，硬件代价是计数器加比较器**：`∧` 取最早、`≺` 判先后、`+1` 级联做分级转移量。
  - 需要的证据：**门级代价表**（每个样本、每个神经元需要多少次比较、多少次计数），并与浮点 STDP / 梯度方法的运算量做量级比较。
  - **这是我们在文献里没有找到对手的地方**：把监督学习规则完整翻译成 STA 门级过程，目前未见已发表工作。

**11.3 被判增量的红线（写论文时自行检查）**

- 如果最终叙述是"我们用整数权重、保权重和不变、用时间误差更新、在 MNIST 上比 STiDi-BP 略好"→ **是增量工作**，因为每一块都能在 A6/B8/C1/C5 里找到对应。
- 如果最终叙述是"我们把减性归一化（守恒）从率编码搬到 TTFS 监督学习，用**零和**给出共模免疫，用**整数守恒转移**给出确定性硬件语义，用**权重值投票**取代导数，并用 **STA 门库**给出可解释描述"→ 每一块都有明确的对照与独占性。
- 如果 MNIST 精度达不到 0.98 一带，则**不要去和 STiDi-BP/S2-STDP 比绝对精度**，而是把"共模鲁棒性—确定性—门级代价"作为主要指标，并明确写清精度差距。

---

## 12. 待核实的元数据清单

以下条目的卷号、页码、文章号或发表处我尚未逐一到原文核对，**引用前必须核实**：

| 编号 | 条目 | 待核实字段 |
|---|---|---|
| A7 | EventProp (Wunderlich & Pehle 2021) | 文章号（推测 15:624030） |
| A2/A4 | eRBP（Neftci et al. 2017）/ SuperSpike | eRBP 的文章号（推测 Front. Neurosci. 11:324） |
| B7 | SSTDP (Liu et al. 2021) | 卷号与文章号（推测 15:756876） |
| B8 | S2-STDP+PCN | 三张结果表的**绝对精度数值**（本文只核实了相对增益 0.78/1.24/1.28 pp） |
| B10 | Moqadasi et al. 2025 | 发表处与年份（PMC12485146） |
| B5 | Gütig 2016 aggregate-label | 页码形式（aab1657） |
| C4 | Hafner & Triesch 2023 | 期刊名与卷号（ScienceDirect S1044743123000520） |
| C6 | Mayzel & Schneidman 2024 | 是 reviewed preprint 96566 还是正式 eLife 卷号 |
| C7 | Miehl et al. 2022 / Trapp 2018 / Perthame 2017 | 期刊卷号与文章号 |
| D1 | Zou et al. 2024 all-integer SNN | 期刊名、卷号、年份（PMC11685137） |
| D2 | Gupta et al. 2024 三元 SNN / 2022 全片上三元 | 期刊名（IEEE 具体刊物）与作者全名 |
| D3 | Full integer arithmetic online training | 作者列表（arXiv:2509.06636） |
| E2 | Race logic (Madhavan et al.) | 具体会议/期刊与年份 |
| F1 | Legenstein et al. 2008 | 卷号与文章号 |
| F3 | Urbanczik & Senn 2014 / Payeur 2021 | 页码 |

## 13. 检索日志

- 检索日期：2026-09-10。
- 使用的检索词（分五批）：`TTFS supervised learning spiking neural network review`、`STiDi-BP spike time displacement error backpropagation`、`TSSL-BP temporal spike sequence learning backpropagation`、`supervised learning first-to-spike decoding multilayer`、`efficiently training time-to-first-spike SNN`；`synaptic normalization weight constraint spiking neural network`、`receptor pool synaptic resource competition AMPA receptor slot`、`homeostatic synaptic scaling conserved total weight`、`excitatory inhibitory balance conserved total synaptic weight learning rule`、`synaptic balancing biologically plausible local learning rule conservation`；`integer weight spiking neural network on-chip learning quantization`、`winner-take-all spike timing dependent plasticity competitive learning`、`stochastic rounding quantized training integer weights`、`ternary weight binary weight SNN supervised training MNIST`；`race logic space-time computing temporal primitives`、`three-factor learning rule eligibility trace neuromodulation`、`spike-based alignment weight transport problem`；以及针对性的 `S2-STDP PCN accuracy table`、`STiDi-BP MNIST 99.2 Fashion-MNIST 92.8`。
- 直接抓取全文/摘要的页面：PLoS Comput Biol 10.1371/journal.pcbi.1010418（Synaptic balancing 全文）、PMC11307446（S2-STDP+PCN 全文主体）。
- 检索到但**未纳入**本文档的方向（与本任务关系较远，若审稿人追问再补）：忆阻器/存内计算的器件级学习、神经形态芯片上的在线学习部署（Loihi、SpiNNaker）、脉冲网络的对抗鲁棒性与量化压缩。
