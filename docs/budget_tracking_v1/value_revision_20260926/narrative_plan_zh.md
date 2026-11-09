# 当前稿件的价值叙述与结构修订方案

## 1. 结论与检查范围

当前稿件存在自我低估与工程报告化倾向，主要来自内容的层级与顺序：执行正确性占据实验开场，分类表现与机制发现靠后；若干标题把真实实验预先降格为“最小补充”；引言和结论重复提交、检查、记账过程。上一轮已增强的物理动机与方法价值应保留。

本次检查对象为 `draft.en2027/main_en.tex` 全文 644 行及对应中文关键段落，包括摘要、正文、声明和全部附录。英文源 SHA256：`3ff3b8adf5c1fe3552d025254f2855036e43804f5bc58638623000627df82ac4`。下列行号均指该版本。此次交付为方案，未改论文源码、PDF、算法或数据；不是新的查新、统计复核或全面投稿合规审查。

“通篇充斥未达阈值停止”不完全符合当前版：`stopping` 正文为 0 次，附录为 4 次；真正直接写改善门槛失败的是附录第 616、634 行。摘要加正文中 `audit*` 4 次、`ledger*` 4 次、`commit*` 38 次、`executor*` 11 次。数字仅用于定位；算法的活跃行 gate、完整配对 commit 都有精确定义，不能机械删除。完整扫描见 `narrative_scan.json`。

本次优先问题：3 项 MAJOR（实验主次、引言层级、结论重复操作过程），3 项 MINOR（自我降格标题、项目历史语气、局部术语）。未据此给出整篇投稿评分。

## 2. 建议的科学定位

建议贯穿全文的主张：**面向有限写入资源的学习，将监督信号转化为保持行和的整数转移，并在给定参数修改额度内选择更新方向与跨批优先级。**

可用的一句话：

> TC-CRP 将有限的参数修改能力纳入学习规则，使更新方向、写入分配与历史记忆在同一受约束过程内协同作用。

英文对应：

> TC-CRP incorporates a finite allowance for parameter modification into the learning rule, coupling update direction, write allocation and historical priorities within one constrained process.

“类脑端侧学习”适合作为动机与应用方向。当前稿件支持受写入约束的学习机制及其条件性理论性质，尚不能仅靠措辞升级为已经验证的“突破性类脑端侧学习范式”。最有力量的写法是让读者清楚复述解决的问题与证据。低成本主张具体落在有限、可控的逻辑参数写入上；用该量展示学习结果，不把它替换成未经测量的低能耗或普遍提速。

## 3. 摘要：保留作者叙述顺序，只调整信息密度

第 19 行按用户最新更正：直接从生物突触的容量与组成单元特征起笔 → 实际可编程器件的对应问题 → 学习问题 → 方法 → 性质及结果 → 研究意义。此偏好已写入 AGENTS.md 和长期记忆，不采用模板替换它。不使用“物理世界的限制”“物理世界中的学习”等泛化开场。本方案原检查行号仍适用；摘要首句此后按用户更正作了这一处局部修改。

中部 `a batch quota and a cumulative ledger control parameter modification throughout training` 可改为：

> Batchwise allocation and a cumulative write budget make the cost of parameter adaptation directly controllable.

中文：批次分配与累计写入预算使参数适应的修改成本可以直接控制。

只压缩工具性名词，不移除完整配对的状态边界或排序最优的成立条件。摘要最后一句从“提供研究框架”再向实际用途靠一步：

> The resulting rule supports supervised adaptation under an explicit write allowance and exposes how present and historical signals compete for that allowance.

这里的竞争指有限额度的分配，不新增生物竞争机制。

## 4. 引言：先建立科学问题，再展示执行细节

### MAJOR：第 24、26 行过早进入实现

原文：`Saving and resuming a partially completed batch continues from the next uncommitted pair.`

处理：从引言移入实现附录。引言保留六坐标例子，突出四次写入如何同时表达学习方向与保持行和；保存、恢复与游标留给可复现性说明。算法正文仍保留使部分提交语义明确的简短定义。

建议引言顺序：

1. 物理与器件动机：为什么参数修改本身是有限资源。
2. 学习问题：如何把连续到来的监督需求分配到有限的离散动作。
3. 结构选择：成对整数转移如何保持行和，以及零行和对编码输入共同加性平移的得分不变性。
4. 核心机制：排序分配当前动作；A/CUM/H2 分别使用当批、累计、扣除执行量的优先级。
5. 简短例子：说明一次预算分配的作用。
6. 三项贡献：问题刻画、机制与性质、实验发现。

### 第 34 行：贡献由“完成了哪些工作”改成“建立了什么认识”

现有第三项：`Mechanism-level evidence`。

建议三项标题及内容：

- **Learning under finite parameter writes.** 把累计参数修改额度明确纳入训练，而非只约束最终权重状态。
- **Conservation-preserving update selection.** 成对转移保持整数、行和及边界；在完整无阻塞执行时，排序给出规定动作集上的逐行线性最优。
- **Disentangling direction and memory.** 同一写入次数下检验方向选择；通过共享投票和自由训练，分别观察扣除对轨迹和分类的作用。

不把“做了大量实验”作为独立科学贡献，也不把共享投票轨迹不同写成扣除带来额外准确率提升。

## 5. 方法与理论：保留定义，改变解释层级

### 第 54 行：Figure 1 图注先说学习作用

当前开头：`The TC-CRP execution pipeline turns discriminative votes into legal unit updates.`

建议：

> TC-CRP allocates a finite write budget using current or accumulated learning signals while preserving row sums through paired integer transfers.

后续继续交代排序、边界丢对、预算前缀与记忆旁路。示意图的失败分支保持可见，主路径用学习信号、动作分配、权重适应来组织视觉层级。

### 第 85、91、97 行：定义与实现细节分开

- 保留活跃行规则、确定性并列、配对次序、越界整对丢弃不补配、类顺序预算前缀、H2 只扣已执行量。这些决定真实算法，不能润色成另一个最优选择器。
- int32/int64/float64、安全范围、保存游标及恢复流程的展开移入附录 B.3；正文保留定义所需的精简说明。

### 第 95、99、107 行：命题后的解释回答“有什么用”

- 命题 1：全过程的状态约束与累计写入上限可以同时落实。
- 命题 2：给定批次额度如何选择坐标有明确的局部优化依据。
- 命题 3：历史信号与已执行变化之间的差异可以精确表达。

第 111 行原文 `Thus subtraction has an exact ledger interpretation; its classification effect is measured separately.` 建议改为：

> H2 therefore ranks coordinates using accumulated demand corrected by the parameter changes already executed along its own trajectory.

中文：H2 据此用本轨迹上已执行的参数变化修正累计需求，再确定坐标优先级。

这样凸显数学恒等式的机制意义；不新增已满足需求识别、消除重复学习或收敛保证。命题条件继续紧邻命题。

## 6. 实验：由科学问题组织，分类对比与消融都进入正文

### MAJOR：第 114、123 行以审计开场，主要准确率表在附录

原文开场：`We audit committed states and the conditions of Proposition 2 ...`；首个结果小节：`Budget validity and capacity audit`。A/CUM/H2 的主准确率表在第 240–253 行，预算曲线也在附录。

建议正文顺序：

1. **Experimental setup.** 清楚定义 J、划分、终点、种子及指标；必要评估口径放表注和设置段。
2. **Classification under finite write budgets.** 将已有主准确率表与对应不确定性搬入正文。先给读者看到受限更新达成了怎样的学习结果。
3. **Directional selection at matched write counts.** RAND 为方向消融；报告 76.554/66.620 pp 差值及其现有区间，不把随机策略叫强基线。
4. **Accumulation and execution feedback.** 先给 A/CUM/H2 分类消融，再用共享投票解释“改变轨迹”与“改变分类表现”的关系。
5. **Budget and capacity dependence.** 预算曲线与小边界试验解释不同资源条件下的行为；原始 99 状态核对表进入附录。

同特征浮点线性／感知机保留为独立对比表，明确其 best-validation 口径；不与固定 J 测试结果混排成同一排名。这样正文同时具备对比实验和消融实验。

### 第 123–130 行：拆开混合主题

原小节混放了约束核对、验证曲线、CIFAR-10、温度与新种子。应按上面的研究问题分别归位。正文保留一条已测事实：所有保存状态行和为零，原大边界未激活；小边界实验展示边界生效时的实际行为。检查点数量、重算记录和防重复提交说明放附录。

### 第 150 行：用效果及条件替代验收语气

当前强调：`Both simultaneous lower bounds exceed zero and the pre-set 0.5 pp interpretation threshold.`

建议段首：

> At the same committed write count, A exceeds RAND by 76.554 pp on MNIST and 66.620 pp on Fashion-MNIST, showing the value of directing updates with the learning signal in this comparison.

原区间仍在邻接表中；0.5 pp 的预定阈值保留于统计方法，不把该阈值句作为科学结论的主语。

### 第 153、156、169 行：从“机械比较”转向机制解释

小节名建议改为 **How execution feedback changes the update trajectory**。

图表说明改为正面定义：

> A differing step is a step at which either the pair list or the weight state differs between CUM and H2.

保持 31/32 的真实含义，不能写成每个状态所有坐标都改变。段首强调“相同输入信号和相同写入次数仍得到不同终态”，其后接自由训练的分类消融。

### 第 171、275、278 行：结果先行，不确定性紧邻结果

主句可以是“两种记忆规则在两个图像任务上均提高平均准确率，其中 Fashion-MNIST 的 CUM−A 为 +3.066 pp”。紧接一句保留四项主同时区间跨零、H2−CUM 的任务方向差异。详细统计推导仅保留一份，避免图注、正文、结论重复完整解释。

Figure 2 图注首句建议：

> Memory variants have higher mean accuracy than A on both image tasks, while the additional effect of execution subtraction changes sign across tasks.

后续仍写区间类型及跨零情况。只换叙述顺序，不把均值趋势改成已确认的普遍增益。

### MINOR：第 173、175 行标题先降格

- `Real events: a minimal supplement on DVS128 Gesture` → **Learning from real event streams**；中文“真实事件流上的学习”。具体三种子规模与描述性区间留在实验设置和表注。
- `Same-feature nearest neighbours: a separate best-validation panel` → **Comparison with linear learning rules on shared features**；中文“相同特征下的线性学习规则对比”。避免 nearest neighbours 被误读成 kNN。
- 第 178 行代码旧名 `float_linear_free` 移到实现附录，保留该参照实际也是零行和的事实。

### 当前尚未并入稿件的数据

本 PDF 仍未包含先前准备的 N-MNIST/CIFAR10-DVS 统一表。后续若按既有委托并入，使用 `main_results_table_20260926` 的已核验材料，保留不同 J、种子与协议分组。70.13% 对应监督前端加受限 A 头，架构在方法或表注中交代；不能用统一显示名掩盖架构差异，也不能填出尚无数据的 CUM/H2。此项是已有数据的稿件整合，不需要新训练。

## 7. 附录：将管理过程改写成科学观察，完整历史仍可追溯

### 第 616 行

原文：`Both predefined improvement gates fail, stopping further resources for this extension.`

科学段落建议改为：

> On Fashion-MNIST, the calibrated S-H2 rule has lower validation accuracy than both H2 and S-CUM across all three seeds, with mean differences of −2.2429 and −2.5819 pp, respectively.

该句与本段现有数据合并，避免重复；预定门槛与停止规则移到同附录的协议说明。研究含义是校准扩展在这一确认面板上没有改善分类，不能写成原 H2 普遍无效。

### 第 634 行

以“自适应配额在等 J 下的 Fashion-MNIST 平均验证准确率降低 2.1525 pp”开头，再解释局部跟踪改善与分类收益的差异。预登记门槛保留在协议记录，不用“未过门槛”代替结果。

### 第 425、427、525、549 行

- `approval record`、artifact audit、具体重算次数：集中到可复现性资料索引，不在科学段落重复。
- Route-B/E5 这类内部阶段名：正文及附录标题改为所研究的因素，协议索引中保留名称映射。
- 预算可达性失败、终点更改、早期尝试与缺失时间记录：必须继续披露，集中放“协议形成与运行记录”；不能删除后把结果重新称为完全事前固定。
- 数据集曾被本项目使用、评价终点如何确定、跨设备特征与架构差异等影响解释的事实，仍需在对应实验设置可见。

## 8. 结论：回答学到了什么，避免再次复述执行器

### MAJOR：第 181–187 行

现有结论三次回到提交、记账、预算，重复方法章节。建议改成两段科学总结、一段短展望：

> 本文研究有限参数写入条件下的监督学习。TC-CRP 以保持行和的整数转移为基本动作，将修改额度与学习方向共同纳入更新规则。在相同写入次数下，方向选择相对随机坐标对照产生明确的分类优势；历史累积与执行扣除进一步改变跨批优先级，并呈现随任务变化的学习效果。这些结果说明，有限的参数修改可以被组织为有方向、可计量的学习过程。

> 这一机制为写入受限的学习器提供了明确的设计对象：哪些变化值得执行、每批分配多少动作，以及历史信息如何影响后续分配。未来可将该机制与更丰富的输入表示及实际器件实现结合，研究学习表现、写入开销与硬件成本之间的关系。

用两句话保留关键范围：成本量为逻辑单位写入，硬件收益仍需实测；记忆的额外精度作用依赖任务与当前统计证据。命题的数学条件已经在理论节保留，不在结论重新列清单。

## 9. 术语使用规则

- “记账／账本”：正式 J 定义、实现与复现记录中保留；摘要、引言与结论更多使用“累计写入预算”“参数修改成本”“写入分配”。
- “合法性”：定义中保留；价值解释写“每次完整更新保持参数约束”“训练过程中落实写入上限”。
- “审计”：记录中保留；科学小节写“约束保持”“边界是否生效”及对应观察。
- “未达阈值”：协议处保留；结果段先写准确率差值、区间和任务条件。
- “诊断”：确为诊断实验时可以用；有明确研究问题的小节以该问题命名。
- 不把零和行守恒替换为未经证明的突触资源总量守恒，不把 A/CUM/H2 直接命名为稳态调节机制，不把单位写入次数直接称为能耗。

## 10. 实施次序与验收

优先完成实验顺序和主表版位，再修改贡献段与结论，最后统一标题和局部措辞。摘要仅做与主线一致的小幅压缩，保留作者指定的开头与递进。

所有零和整数转移、行和约束、J 的累计定义、A/CUM/H2 公式、活跃行规则、并列和配对次序、边界处理、预算前缀保持不变；所有结果数字、原始协议及统计区间保持不变。表格移动后用原数值逐项核对；中文译文表与英文同改；重新检查正文页数、引用及图表显示。中英文当前正文仍分别止于第 9／7 页，结构调整应以编译后实际页数验收。

目标读后印象：读者能复述“用有限的整数权重转移完成有方向的学习”，并找到对应理论与实验；项目运行记录完整留在它应在的位置。
