# ICLR 2027 投稿评审与冲稿策略（针对 english_draft_v1/main_en.tex）

日期：2026-09-23。评审对象：`docs/budget_tracking_v1/english_draft_v1/main_en.tex` 与其 PDF（SHA256 前 16 位 `d891e2a88b87edfc`）。
评审身份：外部审稿人视角；本轮**没有新增实验**，所有数字来自已冻结记录。

术语说明（先解释再使用）：**venue** 指投稿去处（会议或期刊）。**null result** 指"没有检出差异"的结果，不等于"证明了没有差异"。**rebuttal** 指审稿意见公开后的作者答复期。**TMLR** 指 Transactions on Machine Learning Research，一个滚动投稿的机器学习期刊，明确接受机制研究与严格的负结果。**desk reject** 指不送外审直接拒稿。

---

## 第一部分：检索结果

### 1.1 ICLR 2027 官方要求（逐条与我们稿件的对照）

来源：[Author Guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)、[Call for Papers](https://iclr.cc/Conferences/2027/CallForPapers)、[AI Policy for Authors](https://iclr.cc/Conferences/2027/AIPolicyForAuthors)、[ICLR 博客：2027 投稿政策](https://blog.iclr.cc/2026/09/02/submission-policies-for-iclr-2027/)。

| 要求 | 原文要点 | 我们稿件现状 |
| --- | --- | --- |
| 正文页数 | "the main text should be 9 pages or fewer"，rebuttal 与 camera-ready 增到 10 页；超出直接 desk reject | 正文 9 页 ✓ |
| 参考文献 | 不计页数，页数不限 | ✓ |
| 附录 | 页数不限，但"reviewers are not required to read the appendix" | 附录 6 页 ✓，但重要结论不能只放附录（见 §5.7 问题） |
| 双盲 | 正文或补充材料泄露身份即 desk reject；arXiv 允许，引用自己工作须第三人称 | ✓ 匿名完整 |
| **AI use statement** | **必须**，不计页数；分 Required / Recommended 两类任务；模板给出 boilerplate 示例句 | 有，但未按模板写明"哪些没用 AI""已审阅全部 AI 辅助产物"（MINOR） |
| Ethics statement | 推荐，≤1 页，不计页数 | **没有**（建议补） |
| Reproducibility statement | 推荐，不计页数，应指向代码/证明/数据 | 有 ✓ |
| 代码 | "We encourage all authors to submit code"，需匿名 zip 或匿名仓库 | **没有提交**（可提升项） |
| 作者配额与互审 | 每作者 ≤20 篇；若全部作者都无合格发表则每人只能投 1 篇；每篇至少一位作者注册审 ≥3 篇且需有指定会议的 accepted paper；否则 desk reject | **硬门槛，需作者自行确认**（若不满足，稿子质量再高也无法送审） |
| 时间线 | 摘要 2026-09-18；**全文 2026-09-25 23:59 AOE**；评审 11-05；公开讨论 11-05 至 11-18；决定 12-16 | **距全文截止仅约 2 天，无法补实验** |
| 双投 | 与已发表或在投的实质相似版本冲突；arXiv 与无 proceedings 的 workshop 不算 | ✓ 需确认未投他处 |

### 1.2 最近刊出的 SNN 学习"评论/综述/重估"文章（已阅读）

1. **NeuroTrain: Surveying Local Learning Rules for Spiking Neural Networks with an Open Benchmarking Framework**（[arXiv:2605.15058v1](https://arxiv.org/html/2605.15058v1)，2026-05-14，Neurocomputing）。这是距离我们主题最近的新综述 + 开源基准（基于 snnTorch）。它给出的核心判断是：SNN 训练算法数量激增，但**"fair comparison remains hard"**，现有综述"primarily descriptive"，无法在统一条件下分辨算法贡献与实验选择；它用三条轴组织文献：训练策略、监督形式、**locality（时间局部性与空间局部性）**。对我们的含义：审稿人很可能用它的分类轴来衡量我们论文的位置，而我们目前没有在任何一条轴上标明自己的归属。
2. **Reconsidering the Energy Efficiency of Spiking Neural Networks Inference from Analytical Perspectives**（[arXiv:2409.08290v3](https://arxiv.org/html/2409.08290v3)，2026-03-09）。这是一篇"重估"性质的评论文章：指出主流 SNN 能效评估只看加法/乘法计数而忽略数据搬运与内存访问，因而结论可能误导；它给出真正占优的条件（例如典型神经形态硬件下时间窗 T∈[5,10] 时脉冲率需低于约 6.4%）。对我们的含义：我们不宣称能耗优势（这点正确），但**必须主动说明"J 不是能耗"并引用该文**，否则审稿人会怀疑我们在暗示硬件收益。
3. 相关补充检索（未逐篇精读全文，仅从摘要/元数据判断）：
   - [Rethinking the Energy Efficiency of SNNs and ANNs](https://dl.acm.org/doi/10.1145/3822176)（ACM，同主题的独立重估）。
   - [Integer-Valued Training and Spike-Driven Inference SNN（SpikeYOLO / I-LIF）](https://arxiv.org/abs/2407.20708)（ECCV 2024 Oral）：整数训练 + 脉冲驱动推理，目的是减少量化误差。
   - [Full Integer Arithmetic Online Training for Spiking Neural Networks](https://arxiv.org/html/2509.06636v1)（arXiv 2025）：全整数算术 + 在线训练。
   - [HardF-SNN: Hardware-Friendly Quantization for SNN](https://ojs.aaai.org/index.php/AAAI/article/view/37174/41136)（AAAI）：共享尺度量化。
   - [Cannistraci-Hebb Training on Ultra-Sparse SNNs](https://iclr.cc/virtual/2026/poster/10007264)（ICLR 2026）：超稀疏 SNN 训练。
   - [Three-factor learning in SNNs: an overview](https://www.sciencedirect.com/science/article/pii/S2666389925002624) 与 [Modulated STDP-based learning for SNN: a review](https://www.sciencedirect.com/science/article/abs/pii/S0925231224019416)：局域/三因子学习规则的综述。
   - [Budgeted Training: Rethinking Deep Neural Network Training](https://www.ri.cmu.edu/app/uploads/2022/05/Budgeted-Training.pdf)（CMU 2022）：名字里也有 "budget"，但指的是训练步数预算，与我们的"权重修改次数预算"不同，需在文中一句话区分以免混淆。

**检索得出的最关键判断**：我们论文的参考文献只有 11 条，其中与 SNN 相关的仅 2 条（EventProp 与 DVS Gesture），**完全没有引用上述任何一篇 SNN 训练/整数训练/能效重估工作**。而我们的 Related Work 第二段已经自己承认"integer training is not an empty area"（引用 NITRO-D，一篇 CNN 工作）。这构成本次评审最严重的可修复缺陷：一篇自称受生物突触启发的学习方法论文，却未与 SNN 学习文献对话。

---

## 第二部分：逐 Section 评分

评分尺度：10 = 达到 ICLR 主会接受水平；8 = 有明显贡献、少量可修问题；6 = 方法或证据有实质缺口，borderline；4 = 会让审稿人给出 weak reject；2 = reject 级。

| # | Section | 分数 | 一句话理由 |
| --- | --- | --- | --- |
| 1 | Abstract | 7.0 | 信息完整、限定诚实，但偏长、无关键数字、未点出与整数训练文献的区别 |
| 2 | §1 Introduction | 6.5 | 动机与"成本≠范数"的论证清楚，但缺最小示例、缺与近期工作的对话、贡献是"做了什么"而非"发现了什么" |
| 3 | §2 Related Work | **4.5** | 只有 4 篇方法引用、零篇 SNN 学习文献；审稿人会直接判定"定位不足" |
| 4 | §3 Problem Setup and TC-CRP | 8.0 | 定义紧凑完整，但未解释 d 倍中心化的来源与超参取值的依据 |
| 5 | §4 Theoretical Properties | 8.0 | 三条命题条件清晰、反例到位，但没有说明这些性质对"学习"的后果，理论贡献显薄 |
| 6 | §5 Experiments | **5.0** | 协议严谨、消融诚实，但主结果全部不显著、无同协议强基线、数据规模过小、事件任务接近玩具 |
| 7 | §6 Discussion and Conclusion | 7.5 | 机械作用与任务收益分离得很好，但缺可检验的下一步预测与用途说明 |
| 8 | AI / Reproducibility statements | 7.0 | 覆盖了必需项，但未按模板写明"哪些没用 AI"，且缺 Ethics statement 与代码 |
| 9 | Appendix A–D | 8.0 | 证明、反例、编码、算术、原值、复现入口齐全；但重要结论（容量未生效）只在附录会被忽略 |
| 10 | References | **3.5** | 11 条且无 SNN 学习文献，与本刊同类论文的引用密度差距过大 |
| — | **总分（算术平均）** | **6.7 / 10** | 写作合规分（技能口径）为 8，但学术竞争力分只有 6.7 |

**为什么两个分数不同**：技能口径的 8 分衡量的是"这份稿子作为一份文稿是否规范、可读、无低级错误"；6.7 分衡量的是"它作为 ICLR 投稿的科学贡献与证据强度"。前者已经修好，后者是当前的真实瓶颈。

按 ICLR 常见评分习惯（1–10，6 分是 borderline）：**当前稿件预计落在 4–5 分区间**（weak reject 偏多），主要扣分点是 Related Work 缺失、主结果不显著、无强基线、数据规模小。

---

## 第三部分：逐 Section 详细分析与改进

### 3.1 Abstract（7.0）

问题：

1. 258 词偏长，前两句（"Motivated by limited synaptic capacity and discrete plasticity, we study a neuron model whose weights are integers..."）用了大量篇幅铺垫模型设定，却没有一句话回答"我们发现了什么别人不知道的事"。
2. 完全没有数字。摘要里最有力的证据是随机配对对照的差距（A 相对 RAND 平均领先 76.554 与 66.62 个百分点），却没有写出来。
3. 没有区分"整数表示"与"有限单位修改预算"。审稿人读到 "weights are integers" 会立刻想到 SpikeYOLO/I-LIF 与全整数在线训练那一类工作，而摘要没有任何一句话把它们区分开。

改进：

- 压缩到 200–230 词：删掉 "A native training update usually cannot satisfy this combination directly." 这类可推断句。
- 加一句带数字的发现："Removing the ranking step while keeping votes, gating, unit actions, bound and budget drives accuracy to 11.6\% and 9.6\% on the two image tasks, against 88.1\% and 76.2\% for the ranked rule."
- 加一句定位："Our constraint is a bounded number of unit modifications with a conserved signed row sum, not integer representation or quantisation error."

### 3.2 §1 Introduction（6.5）

问题：

1. **缺最小示例**。第三段用一般化论证说明"写入成本不等于参数范数"（The cost here differs from a parameter norm...），但没有任何具体数字，读者需要自己构造例子。ICLR 审稿人通常希望第一页就能看到一个可核对的例子。
2. **RAND 结果没有被写进引言**。引言末段（(i)(ii)(iii)）只说"run a random-pairing control"，没有说结果。最强的证据没有前置。
3. **贡献是动作型而非发现型**。"(i) We give a compact definition... (ii) We compare A/CUM/H2... (iii) We delimit the scope..."，读起来是"我们做了三件事"。ICLR 偏好的写法是"我们确立了什么"。
4. **与最近工作的对话为零**。引言没有出现任何 SNN 训练工作。

改进：

- 在第四段前插入 3–5 行最小示例（例如把需求向量 (100, −30) 拆成单位动作需要 130 次写入并改变行和 70，而统一缩放不能同时把它变成 (1, −1)），全部为算术事实，不需要新实验。
- 把 (iii) 改成发现型，并前置数字："(iii) We show that the ranking step is necessary: with everything else held fixed, randomising it collapses accuracy to near chance on both image tasks, while the extra benefit of residual subtraction over pure accumulation is not established at the tested budgets."
- 在引言末段补两句与相关工作的差异（整数表示 vs 预算约束；误差反馈 vs 我们执行器的门控/删对/前缀）。

### 3.3 §2 Related Work（4.5，最严重）

问题：

1. 全文只有 11 条引用，Related Work 只用了 4 条方法引用（Crammer & Singer、signSGD、NITRO-D、以及误差反馈三篇）。对一篇 SNN 学习论文，这个密度会被直接判为"literature 不足"。
2. 已自我承认"integer training is not an empty area"，但只引了 CNN 的 NITRO-D，没有引 SNN 的整数训练工作（SpikeYOLO/I-LIF、Full Integer Arithmetic Online Training）。
3. 没有引用任何 SNN 训练综述（NeuroTrain 2026 是最新的），因此无法说明自己的分类位置（locality 轴、监督形式轴）。
4. 没有引用能效重估评论（arXiv 2409.08290 等）。由于论文以"生物突触限制"为动机，审稿人自然会问"你在暗示能耗收益吗"，需要用这些文献主动划清界限。
5. 没有局域/三因子学习规则的文献，而这正是我们"记忆 + 门控 + 单位动作"的最近邻家族。

改进（纯写作，不需要新实验）：

- 扩到 1–1.5 页，分四类：
  (a) SNN 训练范式与最新综述：NeuroTrain（2026）、常见直接训练/转换方法；
  (b) 整数与量化训练：SpikeYOLO/I-LIF（ECCV 2024）、Full Integer Arithmetic Online Training（2025）、HardF-SNN（AAAI），并明确我们约束的是"写入次数与行和"，不是数值表示精度；
  (c) 误差反馈与约束优化：保留现有 EF19/SAFE25/DA26，补一句我们的执行器与它们的差异（离散单位动作 + 门控 + 删对 + 前缀）；
  (d) 局域与生物合理学习：STDP/三因子综述，说明我们属于"人工设计的局域执行器"而非生物模型；
  另加一句区分 Budgeted Training（训练步数预算）与我们的修改次数预算。
- 引用密度目标：Related Work 25–35 条，全文 30–45 条。

### 3.4 §3 Problem Setup and TC-CRP（8.0）

问题：

1. 中心化需求的 d 倍缩放（U = dV − (1ᵀV)1）没有解释来源。审稿人会问：为什么是 d 倍？它是"减去行均值再乘 d"，这个代数来源应写清楚，否则看起来像任意缩放，而缩放又直接影响 H2 中累积与扣除的相对尺度（作者自己在 §3.3 已承认 the factor d ... fixes the relative scale）。
2. k = 128、B_w = 10⁹、batch = 128 的取值没有说明依据（是沿用既有协议还是别处调参）。审稿人会怀疑 k 是否被挑选过。
3. 没有说明 A/CUM/H2 三个变体的选择逻辑（为什么恰好是这三个，而不是 h 步截断或衰减记忆）。这对"消融是否穷尽"的质疑很关键。

改进：

- 加 2–3 句：U 的定义等价于"先减去行均值（消除公共分量）再乘 d（使坐标量纲回到整数单位）"，并说明 d 不改变 A 的排序但对 H2 的尺度有影响，因此本文不改这个定义。
- 加 1 句：k、B_w、batch 沿用项目既有冻结协议（给出协议哈希），未在本工作中调参。
- 加 1 句：选择 CUM/H2 是因为它们分别对应"只累积"与"累积并扣除已执行"两个最小对照，更复杂的记忆形式留待后续。

### 3.5 §4 Theoretical Properties（8.0）

问题：

1. 命题 2 是关于"排序端点最大化线性目标"的初等交换论证，作者已诚实说明它不是收敛性/泛化结果。但正文没有回答一个审稿人必问的问题：**这个性质的用途是什么？** 如果它只是"显然最优"，理论贡献就接近零。
2. 命题 3（记忆恒等式）同样只有账本含义，正文没有把它与实验观测连接（例如：H2 的扣除在共享 V 下确实改变了 31/32 步）。
3. 三个命题与 §5 的实验之间缺少显式的"理论→预测→检验"链路。

改进：

- 在 §4 末尾加一段"这些性质给出什么预测"：命题 1 保证任何已提交状态都合法（这解释了容量审计中上限从未生效）；命题 2 说明当门控与预算允许时，选择器是给定信号下的最优单位动作（这解释了为什么随机化选择会崩溃）；命题 3 说明扣除改变的是"下一步看什么"，而不是"学到多少"（这与 §5.3、§5.4 的观察一致）。
- 明确写一句"因此本文的理论贡献是**刻画**约束下的动作选择，而不是给出新的收敛保证"——主动降低预期好过被审稿人指出。

### 3.6 §5 Experiments（5.0，第二大短板）

问题（按严重程度）：

1. **主结果全部不显著**。"All four simultaneous intervals for the memory-versus-A contrasts contain zero, so the primary test does not confirm a significant improvement."（§5.2）ICLR 审稿人看到这句话的第一反应是"这篇论文的正面结果是什么"。
2. **没有同协议的强基线**。唯一的近邻比较（表 7）用的是不同协议、不同种子、验证而非测试，而且它显示我们的三种规则**低于**零和浮点线性与多类感知机（"90.2203 / 82.7966"、"90.4520 / 84.2599"）。作者诚实写明"does not support a general accuracy advantage"，但审稿人仍会写"your method is worse than a perceptron"。
3. **数据规模过小**。MNIST 与 Fashion-MNIST（784 维、10 类、线性读出）在 ICLR 上通常需要非常强的理论或机制理由才能接受。
4. **事件任务接近玩具**。三个顺序种子、一次预算修订、绝对精度 36–41%、ridge 31.9%，并且作者自己声明"cannot be generalised to full event dynamics or to the subject population"。
5. **RAND 消融虽然有巨大差距，但它是弱负控制**（"a deliberately weak negative control"）。它能证明"随机不行"，但不能证明"我们的选择器好"——缺少一个"合理但不同的选择器"作为中间参照（例如按梯度对齐选坐标，或按历史频率选坐标）。
6. **容量审计（上限未生效）只在附录**（表 12）。这是一个对论文范围有实质影响的结论，审稿人不读附录就会误以为方法在紧容量下有优势。

改进（区分"纯写作可做"与"需要新实验"）：

- 纯写作（两天内可做）：
  (a) 把 §5 的叙事主轴从"记忆更好"改为"方向选择必需 + 记忆收益有限"：把 §5.4 与命题 2 放在一起讲，让 RAND 成为主结果，把 §5.2 的 null result 作为"我们如实报告记忆的边界"。
  (b) 在正文加一句话点明容量未生效（"we also audited the activated bound: no coordinate approaches B_w, so these experiments study the budget constraint rather than tight capacity"），并把附录表 12 提到正文一句。
  (c) 在 §5.2 明确写出"这份稿件的主张不是精度优势，而是约束下动作选择的作用"。
  (d) 把表 7 的解释再强化：明确写出"这些参照放松了不同的执行限制，因此不是单因素消融"，并给出"若要做同预算比较需要什么协议"。
- 需要新实验（本轮时间上来不及）：
  (e) 一个同预算、同协议的强参照选择器（梯度对齐或历史频率），用于回答"我们的选择器是否接近该约束下的上界"；
  (f) 至少一个更难的数据集（CIFAR-10 的 TTFS 编码，或 DVS128 的完整时间窗），用于降低"玩具设置"的印象；
  (g) k 与预算的敏感性曲线（k ∈ {32,64,128}、多个预算点），用于说明结论不是单一配置的产物。

### 3.7 §6 Discussion and Conclusion（7.5）

问题：

1. 没有给出可检验的下一步预测（ICLR 审稿人喜欢"这篇文章让什么问题变得可回答"）。
2. 没有说明这个框架的实际用途（谁会在什么场景下需要"有限次单位写入"？目前的动机停留在生物隐喻）。
3. 三项限制写得很好，但没有把限制与"贡献仍然成立"连接起来（例如：即使容量未生效、即使记忆收益未确认，命题 1–3 与 RAND 结果仍然成立）。

改进：

- 加一段"可检验预测"：若"选择器质量→精度"的因果链成立，则在同预算下用一个更强的选择器应当单调提升精度；这可以在下一轮实验直接检验（明确标注为未做的实验）。
- 加一句用途候选：片上学习/在线适应中每次写入都有固定代价的场景（但必须说明我们没有能耗测量，且引用能效重估文献）。

### 3.8 Statements（7.0）

问题：

1. AI statement 没有按 ICLR 模板写明"哪些任务**没有**使用 AI"，也没有明确写"所有 AI 辅助产物已由作者审阅"。
2. 缺 Ethics statement（推荐项，≤1 页，不计页数）。
3. 没有代码提交（ICLR 鼓励；匿名 zip 或匿名仓库）。

改进：按模板改写 AI statement（三句式：用了什么 / 没用什麼 / 审阅与责任）；补 1 段 Ethics statement（数据为公开数据集、无人类受试者、无隐私问题、无利益冲突）；准备匿名代码 zip（需去除路径中的用户名与仓库历史）。

### 3.9 Appendix A–D（8.0）

问题：内容完整，但 §5.7 的关键结论（上限未生效）与附录 C.5 的重复度高，且正文没有足够醒目的指向。审稿人不读附录，所以正文必须自足。

改进：正文 §5.7 用 2–3 句把结论说完整（含数字 5467 / 10⁹ 与 5554 批上界），附录只留字段与表。

### 3.10 References（3.5）

问题：11 条，SNN 学习文献缺失（详见 1.2 与 3.3）。ICLR 同类论文通常 30–50 条。

改进：按 3.3 的四类补齐；每条引用都要落到文中具体差异句，不做"装饰性引用"。

---

## 第四部分：五维度评审（技能口径）

### Summary

- CRITICAL：0（写作与格式层面没有阻塞项；页数、匿名、公式、图表均合规）
- MAJOR：2
- MINOR：5
- 优先处理的三项：补全 Related Work 与 SNN 学习文献的对话；把主叙事改为"方向选择必需 + 记忆收益有限"并在摘要/引言写进 RAND 数字；正文自足地写出容量审计结论。

### Dimension 1: Macro logic

| # | Finding | Severity | Suggested fix |
| --- | --- | --- | --- |
| 1 | 贡献 (i)(ii)(iii) 已映射到 Sections 3–4 / 5 / 5.5–5.7，链路完整 | 无 | 保持 |
| 2 | 最强证据（RAND 的 76.6 / 66.6 个百分点）没有进入摘要与引言的结论句 | MAJOR | 在摘要与引言 (iii) 写入数字 |
| 3 | Related Work 未覆盖 SNN 训练文献，导致 novelty 无法定位（"integer training is not an empty area" 只引了 CNN 工作 \citep{NITRO25}） | MAJOR | 按四类扩写并逐条给出差异 |
| 4 | 归因隔离成立：RAND 是把"选择器"单独去掉的对照 | 无 | 保持 |
| 5 | 没有独立的动机示例 | MINOR | 补 3–5 行算术示例 |

### Dimension 2: Writing details

| # | Finding | Severity | Suggested fix |
| --- | --- | --- | --- |
| 1 | 段落均有主题句，正文无超过 10 行的段落 | 无 | 保持 |
| 2 | 摘要 258 词偏长 | MINOR | 压到 200–230 词 |
| 3 | 表 3、表 4 表头用 "Mean diff."，caption 未展开 | MINOR | 首次出现处写全 |

### Dimension 3: English grammar

按 G1（冠词）、G2（主谓一致）、G3（时态）抽查全稿，未发现系统性错误：方法用现在时（"The executor then selects..."），实验用过去时（"All 30 training cells reached that endpoint"），冠词使用正确（"a compact definition"）。本维度无 finding。

### Dimension 4: LaTeX format

| # | Finding | Severity | Suggested fix |
| --- | --- | --- | --- |
| 1 | 公式 (1)–(6) 连续且全部被引用；16 个表/图标签全部被 `\ref` | 无 | 保持 |
| 2 | 编译日志：0 overfull、0 underfull、0 未定义引用、0 缺字 | 无 | 保持 |
| 3 | 正文 9 页，符合 ICLR 2027 提交上限 | 无 | 保持 |
| 4 | 两幅图为矢量 PDF；匿名与行号保留 | 无 | 保持 |
| 5 | 缺 Ethics statement（ICLR 推荐，不计页数） | MINOR | 补 1 段 |

### Dimension 5: Figure quality

| # | Finding | Severity | Suggested fix |
| --- | --- | --- | --- |
| 1 | 图 1 与图 2 为矢量、色盲友好、caption 首句给结论 | 无 | 保持 |
| 2 | 缺少一幅"方法示意/动机示例"图 | MINOR | 用 1 幅示意图替代纯文字解释门控与配对 |

### Banned-vocabulary and em-dash scan

全文扫描：破折号连接句 0 处；AI 腔词表命中 0 处；过度声明词 0 处（"prove" 仅用于本文自证的命题）。本维度无 finding。

### Final score (1-10)

写作合规分 **8**；ICLR 竞争力分 **6.7**（逐节平均）。

### Submission recommendation

- **Needs major revision before submission**（若要按 ICLR 主会标准竞争）。若只做写作层面的补强（约 1–2 天工作量），可以达到"可投但大概率 borderline"的状态；要显著提高命中率，需要新的实验（同预算强参照、更难数据集、敏感性曲线），而 ICLR 2027 全文截止只剩约 2 天，**本轮来不及**。

---

## 第五部分：怎么才能有较高概率冲进 ICLR

### 5.1 先解决"是否具备投稿资格"（硬门槛）

按 [Author Guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)：每篇投稿必须有至少一位作者注册为审稿人并审 ≥3 篇，且该作者需在指定会议/期刊有 accepted paper；若全部作者都不满足，则每人只能投 1 篇。**这一条不满足会直接 desk reject，与稿件质量无关**，必须先确认。

### 5.2 三条可选路线（按推荐度排序）

**路线 A（最推荐，下一轮会议/期刊）：把论文重新定位为"约束下动作选择的机制研究"，并补三类实验。**

目标 venue 优先级：TMLR（滚动投稿、明确接受机制研究与严格负结果、无页数限制）→ 下一轮 ICLR/NeurIPS（2027 年中，有 3–6 个月补实验）。

需要补的实验（每项都要按项目规则单独申请预算）：

1. **同预算强参照选择器**：在完全相同的门控、单位动作、界与预算下，比较"按投票排序（A）"、"随机（RAND）"与"按梯度/误差对齐选坐标"。若强参照显著优于 A，说明我们的选择器有改进空间；若接近，则说明 A 已接近该约束下的实用上界。这是把 RAND 的"弱负控制"升级为"完整选择器谱"的关键一步。
2. **更难的任务**：CIFAR-10 的 TTFS 编码（或 CIFAR-10N）与 DVS128 的完整时间窗版本，用于摆脱"MNIST 玩具"印象。
3. **敏感性**：k ∈ {32, 64, 128} 与多个预算点，用于证明结论不是单一配置的产物。

同时把 §2 与 §5 按第三部分改写，摘要加入 RAND 数字。

**路线 B（本轮投 ICLR，接受高风险）：只做写作补强，把它作为"诚实报告"型投稿。**

1–2 天内可完成：Related Work 扩写（引用 NeuroTrain、SpikeYOLO/I-LIF、全整数在线训练、能效重估、三因子/STDP 综述、ICLR 2026 超稀疏训练）；摘要压缩并加数字；引言改为发现型贡献并前置 RAND；§5 叙事改为"方向选择必需 + 记忆收益有限"；正文写明容量未生效；补 Ethics statement、按模板改写 AI statement、准备匿名代码 zip。

预期结果：**borderline 偏拒（我估计 15–25% 接受概率）**。但即使被拒，由于 ICLR 的公开评审机制，这些意见会直接成为下一轮改进的输入，且被拒稿件可修改后另投（非 archival）。

**路线 C（若坚持要"新算法"型贡献）：补理论。**

为命题 2 加上一个"在固定单位动作集上的遗憾界或跟踪界"，把本文从"定义 + 性质"升级为"有收敛性/遗憾分析的受限学习规则"。这是最有说服力但工作量最大的路线，且需要认真的理论推导与验证，不适合两天内完成。

### 5.3 无论走哪条路线都必须做的六件事

1. Related Work 补齐并把差异写成"约束轴"的对照（表示精度 vs 写入预算；全局误差 vs 局部门控；连续更新 vs 单位动作）。
2. 摘要与引言写进 RAND 的数字，让第一页就有可核查的强证据。
3. 把"容量未生效"从附录提到正文（一句话 + 数字）。
4. 明确声明"不宣称能耗优势"，并引用能效重估文献（我们只有写入次数，没有能耗测量）。
5. 补 Ethics statement、按模板改写 AI statement、提交匿名代码。
6. 保持现有的诚实限定（不显著就写不显著）——这是本文最可信的部分，不要在冲稿时被删掉。

### 5.4 现实判断

以当前证据（主结果不显著、数据规模小、无强基线、理论为初等性质），即使写作补强到位，ICLR 主会的接受概率仍然偏低；把目标调整为 TMLR 或下一轮会议、并用 3–6 个月补做 5.2 路线 A 的三类实验，是提高命中率最可靠的路径。**如果本轮必须投 ICLR，建议同时准备下一轮的实验计划，把这次投稿当作获取公开评审意见的一次机会，而不是唯一机会。**
