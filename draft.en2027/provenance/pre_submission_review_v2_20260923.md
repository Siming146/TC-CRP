# 投稿前核查报告 v2（对象：当前英文稿 91dace54 / PDF 7d2cedfe）

核查日期：2026-09-23。核查方式：五维度人工审查 + 全文机械扫描（禁用词、破折号、标签引用、浮动体引用、编译日志、PDF 逐页结构）+ 关键数字回原始记录复算。**本轮没有新增训练、投票、模型评价或 GPU 运算，没有改动任何原始结果或稿子。**

## 0. 对象身份（先钉死，否则会审错版本）

- 稿件：`docs/budget_tracking_v1/english_draft_v1/main_en.tex`，SHA256 `91dace5416803097032ac3d01e0b58d5f8ba3a52c23278421894a891211ba587`，519 行，73,390 字节。
- PDF：`main_en.pdf` 与 `output/pdf/tc_crp_iclr2027_en.pdf`，两者 SHA256 均为 `7d2cedfed60f24ee8f8830b96a3430efeeb166a3186e4682b92afa35396bee58`，**20 页**（编译日志："Output written on main_en.pdf (20 pages, 501300 bytes)"）。
- 正文结束于第 9 页（Discussion and Conclusion 在第 9 页，参考文献起于第 9 页末至第 10 页，AI 使用/可复现性/伦理三类声明与附录从第 11 页开始），仍在 ICLR 初投稿 9 页上限内，但**是贴边通过**，改稿后必须重测。
- **重要**：同目录 `pre_submission_review.md` 是**两轮**记录，必须分开看。
  - 第一轮：对象是同一路径英文稿的 PDF `d891e2a88b87edfc`（16 页，正文 9 页），即 route-B 补强实验并入之前的版本（据项目记录，该版含 RAND 对照表、容量审计表与既有验证曲线表）。结论 0 CRITICAL / 0 MAJOR / 5 MINOR，写作合规性评分 8。
  - 第二轮（该文件后半，标题为「第二轮核查（route-B 补强实验并入后）」）：对象是**更新后的 PDF `7d2cedfed60f24ee`、20 页、正文 9 页，也就是当前磁盘上的这一版**。它记录的是并入 route-B 后的版位调整（正文一度涨到 10 页，处理方式是把同特征近邻表与真实事件补充整节移入附录、并把三类声明移到参考文献之后），结论仍是 0 CRITICAL / 0 MAJOR，并写明「可以投稿」；同时自评写作合规性 8/10、ICLR 竞争力约 6.7/10（自估接收概率 15–25%）。
  - 因此本报告与该文件的冲突**不是版本不同造成的**，而是审查范围不同：该文件两轮都属**合规性核查**（页数、编译错误、禁用词、逐页渲染、声明模板），没有做「稿中描述的方法是否就是算法实际执行的方法」这一层，也没有把摘要与正文逐句对回原始记录，所以未能发现 E1 方法身份错误、E3 符号错误与 H1 归属问题。
  - 该目录未被 git 跟踪（`git status` 显示为未跟踪路径），第一轮的 16 页 PDF 已随同一路径被覆盖，无法从版本历史恢复。
- `claim_reframing_20260923/` 的 `claim_draft.md` 与 `REPORT.md` 自述"本轮未修改现有英文稿，其 SHA256 为 `91dace54…`"。它们是**尚未落地的改稿方案**，不是稿子本身。

## Summary

- CRITICAL：1
- MAJOR：12
- MINOR：9
- 优先处理的三项：
  1. 修正温度实验（E1）的方法身份：稿中把它写成"从排序到均匀选择的插值"，实际是**累计记忆内部的随机坐标选择**。
  2. 修正紧边界实验（E3）的数字与范围：首项符号错误，且只列 MNIST 却概括两个任务；同时修正摘要里 RAND 的百分比范围。
  3. 把 H1 参照与"方向选择是必要的"这两类因果化措辞降级为方向性、本配置内的表述。

## Dimension 1: Macro logic（宏观逻辑与主张—证据一致性）

这是本稿最吃重的维度。整体结构没有断裂：引言六步链完整，三项贡献与理论/实验/附录的对应关系清楚，头条结论（方向选择有效）由独立的随机配对对照（RAND）支撑，条款式限定（不得声称优于强基线、无能耗证据、J 不等于时间）在多数位置写得到位。问题集中在**若干句子的主张强度超过证据允许的强度，以及一处方法身份错误**。

1. **【CRITICAL】温度实验的方法身份与稿中解释不一致。**
   摘要（L19）写 "interpolating from ranked to uniform selection with a temperature parameter"，贡献段（L27）写 "a temperature interpolation shows that this signal survives…"，正文（L174）写 "interpolating the coordinate rule from ranked to uniform with a temperature parameter"，附录（L370）写 "so $\tau\to0$ recovers the ranked rule"，L383 又用"最小温度复现排序端点（88.03 对 88.11）"当作一致性检查。
   实际实现：`snn_cuda/snn_cuda/route_b_core.py` 第 101–103 行规定 `method` 不是 A 或 RAND 时才有记忆；第 134–138 行把中心化需求 `U` 累加进记忆并**用记忆作为排序信号**；第 169–171 行只有 `method == "H2"` 才从记忆中扣除已提交动作。E1 的 `protocol.json` 中全部 30 个格的 `method` 都是 `"TAU"`。因此温度选择器作用在**累计中心需求记忆（等同 CUM 的记忆，无执行扣除）**上，τ→0 恢复的是**该记忆规则的排序**，不是无记忆规则 A；这组数据也不能充当"A 到 RAND 的单因子插值"证据。
   修法：把 E1 明确定义为"累计中心需求记忆 + 温度化随机坐标选择"，删除"interpolating from ranked to uniform selection"这类表述；L383 的"与 A 一致"改为"与该记忆规则的排序端点一致"；附录小节标题同步（不要写成对 A 的插值）。

2. **【MAJOR】把非配对的历史参照写成约束的"代价/上界"。**
   摘要（L19）写 "Removing the unit and budget constraints raises MNIST test accuracy from 88.1\% to 91.0\%, which bounds the cost of the constraints we study"，贡献段（L27）写 "removing the constraint altogether raises MNIST accuracy by 2.9 pp"，附录（L457）写 "is the price of the constraint we study"；但同一张表的表题（L444）自己写着 "Different seeds and protocols; not paired"。
   原始记录 `analysis/e6_h1_reference.csv` 显示：H1 用种子 2026/1/2/3/4，A 用 101/211/307/401/503；H1 的最大权重约 2.1–2.8×10^8，累计修改量约 1.0×10^14，而 A 的预算是 1.27×10^7。两者不在同一预算轴，也不是同一算法加/减一个约束。
   修法：退为"另一个未配对的方向性参照，只说明宽松执行下可达到更高准确率，不估计约束的因果代价"。

3. **【MAJOR】紧边界实验首项差值符号错误。**
   L174 与 L421 都写 "H2 minus CUM is $+0.05$, $-0.96$ and $+0.76$ pp at $B_w=16,64,256$"。原始表 `analysis/e3_tight_bound.csv`：MNIST 在 B=16 时 CUM 86.44、H2 86.39333，差值为 **−0.0467**；B=64 为 −0.9633；B=256 为 +0.7600。首项应为 −0.05。
   修法：改为 −0.05 / −0.96 / +0.76，并注明这仍是四舍五入后的读数。

4. **【MAJOR】紧边界结果只列 MNIST 却概括两个任务，且"未决"概括过宽。**
   同处（L174、L421）只给 MNIST 三个数，却让读者以为覆盖 E3 的两个数据集。CSV 中 Fashion-MNIST 三值为 **−1.1333 / +0.4667 / +0.0433**。另外独立审计对 MNIST/B=64 做描述性复算得到三个种子差 −0.99/−1.00/−0.90，95% 配对区间 [−1.100, −0.827]，指向 H2 更低，因此"所有紧界差异都未分辨"不准确。
   修法：补 Fashion-MNIST 三值；把结论写成"未建立稳定的额外正收益"（这既不说无效，也不说等效）。

5. **【MAJOR】丢对率范围外推。**
   摘要（L19）与正文（L174）写 "45--91\% of proposed pairs are dropped"，读起来像紧边界下的普遍范围。CSV 显示：MNIST/B=16 为 0.451（A）到 0.907（H2）；Fashion-MNIST/B=16 的 A 只有 0.144；B=256 两个任务全部为 0.000。
   修法：限定为"MNIST 且 $B_w=16$ 时"，或给出完整范围并说明 B=256 未触界。

6. **【MAJOR】"three independent data sets" 的证据单位不清。**
   摘要（L19）写 "remains unresolved in three independent data sets"，贡献段（L27）写 "across three independent data sets"。按本文记录，这三次是：原始图像等预算对比、事件补充、以及新种子组。新种子组复用了同样的任务与同样的测试集，只是换了划分与顺序种子，不是新的独立数据集。
   修法：逐个点名（MNIST/Fashion-MNIST 的等预算对比、DVS128 Gesture 补充、五个新种子的图像复验），并说明新种子组与首轮预登记检验的口径不同。

7. **【MAJOR】正文与新增附录互相矛盾。**
   L172 写 "The snapshot alone does not prove that the bound never bound… We did not retrain with a smaller bound"，L178 写 "the current $B_w$ is also loose, so the experiments do not test learning under strong saturation"，L323 写 "the capacity-limited regime was not evaluated, and no smaller bound was chosen"。可是附录 E3（L399–L421）已经做了 $B_w\in\{16,64,256\}$ 的紧边界实验，且 54 格全部达到预算、行和为零。
   修法：把这三处限定为"旧主实验在 $B_w=10^9$ 下边界未生效"，并指向附录 E3；不要在全稿层面断言"未测紧容量"。

8. **【MAJOR】RAND 的控制对象被误写。**
   摘要（L19）写 "keeping votes, gating, unit actions, bound and budget fixed"。RAND 保持的是**投票生成规则与门控/动作/界/预算**，不是每批投票数值；稿子自己在 L147 说明 "Because RAND changes its own weights and therefore its future votes, the comparison is between two complete policies"。
   修法：改为"保持投票生成规则、门控、单位动作、权重界与预算不变"，并保留"这是两个完整策略的比较"这层限定。

9. **【MAJOR】"方向选择是必要的"必要性过强。**
   L162 写 "under this task and configuration the directional choice is necessary"，L397 写 "Directional selection is still necessary"。证据只有 A 与一种特定均匀随机策略（RAND）的对比。
   修法：改为"在该设置中，替换坐标选择规则会显著损害表现"，或明确写成"在本协议指定的随机对照下"。

10. **【MAJOR】低于随机水平的准确率被给出了无证据的机制解释。**
    L164 写 "Some RAND test accuracies fall below the 10\% chance level, which reflects a constant preference for a few classes under random weights rather than an ability to learn less than chance."。稿中只报告了准确率，没有给出类别偏好（混淆矩阵或预测分布）证据。
    修法：删去机制断言，或明确标为推测；也可以只陈述"个别格低于 10%"这一事实。

11. **【MAJOR】"spatially local" 的含义过强。**
    L33 写 "our rule is a direct-training, supervised, spatially local executor whose update magnitude is fixed rather than free"。执行器需要跨类取最大分、按行排序并使用标签，写入虽在行内稀疏，但不是"仅凭突触局部可得信息"的规则。
    修法：改为"行内稀疏、按坐标排序、更新幅度固定的执行器"，并说明它需要哪些全局量（类间比较、标签）。

12. **【MAJOR】生物动机与模型混同。**
    摘要首句（L19）写 "Motivated by limited synaptic capacity and discrete plasticity, we study a neuron model whose weights are integers, whose per-row algebraic sum is conserved…"。正文 L23 已正确限定"生物现象不推出等间距整数权重与符号行和守恒"，但摘要没有这层限定，"neuron model" 也容易让读者以为本文训练了膜电位或脉冲动力学。
    修法：摘要改为"受突触容量受限与离散可塑性**启发**"，并明确"模型是整数、零和的线性读出，不含脉冲动力学"。

## Dimension 2: Writing details（写作细节）

1. **【MINOR】L174 是 211 词的单段，一段里塞进四项结果与三条结论**，超过"段落不超过 10 行"的经验阈值，而且这段正是需要大改的位置。
   修法：拆成"温度 → 紧边界 → 新种子 → CIFAR 与只读参照"四小段；顺带修掉其中三条 MAJOR。
2. **【MINOR】L33 是 163 词的单段**（Related Work 的整数训练段），列举了四项工作与三处限定。
   修法：拆成"表示量化路线"与"本文的动作预算路线"两段。
3. **【MINOR】摘要 251 词**，略高于常见的 250 词上限；一旦按上面第 1、2、6、8 条改写，会更容易压到 245 词以内。
4. 段落主题句与过渡总体规范；未发现孤立段或整段重复；图 1 与图 2 的 caption 首句都是结论句（L100、L495 附近），这一点做得好。

## Dimension 3: English grammar（英文语法）

按参考规则的 G1–G8 逐项检查，**未发现系统性语法错误**：冠词用法正确（G1，抽查 "a compact definition"、"the fixed endpoint"）；主谓一致正确（G2，"the rule maximises"、"Results show"）；时态分工正确（G3，方法用现在时、实验用过去时）；引号标点全部使用逻辑标点（G8，`''` 后接标点的情况为 0）。发现两处可改进：

1. **【MINOR·G4 句长】** L27 第三项贡献是一句 60 词的长句（"We delimit how far the memory rules travel: on five fresh seeds…"），L33 也有一句 56 词。
   修法：在冒号处断成两句，或把并列项改成短句列表。
2. **【MINOR·G6 被动语态】** 全文被动结构约 99 处，最集中的是三类声明段（L183–L187）与执行语义定义段（L55–L61）。实验描述里的被动是可接受的，声明段里连用被动会显得回避主体。
   修法：声明段把"were used to…"改为"We used…"等主动表述各 1–2 处。

## Dimension 4: LaTeX format（排版）

1. 公式编号 (1)–(6) 连续，且都被正文引用；未发现悬空公式。
2. 编译日志（`main_en.log`）：Overfull \hbox 0、未定义引用 0、未定义 citation 0、缺字 0、重复标签 0。**Underfull \hbox 4 处**（轻微）。
3. **【MINOR】6 个表格从未在正文被 `\ref` 引用**：`tab:app-temp`、`tab:app-cifar`、`tab:app-bound`、`tab:app-seeds`、`tab:app-h1`、`tab:nn`。正文只引用了图 1、图 2 与其余表格。
   修法：在对应段落首句加 `Table~\ref{...}`。
4. **【MINOR】E1 表题与表内容不符。** L372 的 caption 写 "The last column is the ranked endpoint A from the equal-$J$ protocol (five seeds)"，但表头（L376）只有 $\tau=0.01,0.1,1,10,100$ 五列，没有 A 列。
   修法：删除该句，或在表内补 A 列并注明是历史五种子结果。
5. **【MINOR】E3 正文与表列不符。** L399 声称表格给出 "the number of coordinates sitting exactly at the bound (means over seeds)"，而表头（L402 附近）只有 Task / Arm / $B_w$ / Drop / Test / max $|W|$ 六列；该数据只存在于 CSV（`coordinates_at_bound`）。
   修法：补列，或删去这句声称。
6. **【MINOR】L27 引用了不存在的小节编号。** 贡献段写 "(Sections 5.4 and 5.8)" 与 "(Sections 5.2 and 5.9 to 5.11)"，而正文第 5 节只有 5.1–5.7（Comparison questions、Images、Shared votes、Random-pairing、Real events、Same-feature NN、Budget validity）；温度、CIFAR、紧边界、新种子都在附录。
   修法：改用 `\ref` 指向真实标签（如 `Appendix~\ref{app:temp}`），不要硬编码编号。
7. **[已核] 两幅图均为矢量 PDF**（`fig_primary.pdf`、`fig_event.pdf`）；用 PyMuPDF 检查第 6–8 页，位图数量为 0。
8. **[已核] 页数**：全文 20 页，正文结束于第 9 页，符合初投稿上限；参考文献与三类声明不计页数的排位也正确。改稿后需重新编译确认仍然 9 页。

## Dimension 5: Figure quality（图质量）

无 finding。两幅图都是矢量；灰/蓝/黑三色加形状区分，灰度打印仍可辨；caption 首句给结论并说明区间类型与随机性来源；图内字号可读；无可归为 chartjunk 的装饰元素。

## Banned-vocabulary and em-dash scan（全量，未抽样）

扫描范围：`main_en.tex` 全部 519 行，词表为技能规定的禁用词加常用 AI 腔词。

- **禁用 AI 腔词命中 2 处，且都在否定语境，不构成违规**：`superior` 出现在 L147（"cannot… establish superiority over a strong baseline"），`novelty`/`novel` 出现在 L31（"cannot by itself constitute novelty"）。
- 其余词（innovative、pioneering、revolutionary、transformative、surpass、excel、remarkable、unprecedented、breakthrough、notably、yielding、encompass、reveal、underscore、pave the way、profound、stems from、rigid、impede、seamless、leverage、crucial、delve 等）**出现 0 次**。
- **破折号/连接号**：`--` 共 6 处，全部是数字范围或公式范围（如 L19 "10.8--11.6\%"、L185 "(1)--(4)"、L102 "task--seed"、L174 "45--91"），**没有一处把破折号用作句子连接符**，符合本项目禁则。

结论：本维度 0 违规。这是全量扫描结论，不是抽样。

## 已独立复算的数值（数字层面基本干净）

为避免只依赖既有审计，本轮直接回到原始记录复算了以下项目，结果如下。

- RAND 随机对照：`random_control/summary.json` 的 A−RAND 均值为 76.554（MNIST）、66.62（Fashion-MNIST），同时区间 [72.654, 80.454] 与 [57.375, 75.865]；用稿中逐种子表（L350–L360）重算 RAND 均值得 11.558 与 9.612，与表格一致。**摘要 L19 的 "10.8--11.6\%" 遗漏了 9.612**（10.80 实为 CIFAR-10 的值）。
- E3 紧边界：`analysis/e3_tight_bound.csv` 的 18 行与稿中表格（L403–L413）逐格一致（丢对率、准确率、最大权重、触界坐标数）；**唯一不一致的是 L174/L421 的 H2−CUM 首项符号**（见 MAJOR 3）。
- H1 参照：`analysis/e6_h1_reference.csv` 得 MNIST 91.036 对 88.112（差 2.924 pp）、Fashion-MNIST 82.818 对 76.232（差 6.586 pp），与稿中 2.9/6.6 pp 一致；但种子集合与修改量量级完全不同（见 MAJOR 2）。
- E5 预算轴：`analysis/e5_budget_ceiling.json`（第一次请求 25,497,600，A/mnist/seed_101 停在 19,675,904，窗口 31.179 秒）与 `e5_budget_ceiling_attempt2.json`（第二次 19,123,200 时 A 六格完成、CUM 停在 18,964,736）与附录 L459 的描述一致。
- 等预算主表、共享投票表、CIFAR 表、新种子表、事件表：数值与记录一致。
- 检索级抽样（联网一次）：没有检索到与"零和整数权重 + 单位修改预算 + 执行扣除"同构的一手工作；最接近的近期工作是 SNN 整数/量化训练路线（例如 [HardF-SNN, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/37174)、[ReverB-SNN, ICML 2025](https://icml.cc/virtual/2025/poster/43640)），属于"表示量化"，与本文"动作预算"不同类。这只是抽样，不构成全球首创证明，故稿中不应出现 "first" 类表述（当前稿未出现，正确）。

**【MINOR·资源披露】** L368 写 "The total is 144 training cells and a recorded wall-clock window of 2882 seconds"。144 是**最终完成**的格数，不含 E5 两次中断的尝试（第一次 1 格、第二次 7 格，其中第一次中断窗口 31.179 秒）；按项目要求，最终完成单元数与全部尝试数应分开记述。

## Final score (1-10)

**3 / 10**。

理由：存在 1 项 CRITICAL（方法身份与摘要解释不一致，且贯穿摘要、贡献、正文、附录四处）与 12 项 MAJOR（数值符号、范围外推、因果化归属、正文与附录矛盾等）。按本技能规则，评分 9–10 要求 0 CRITICAL 且至多 2 MAJOR；当前差距明显。需要说明的是，本稿的数据记录本身相当扎实（逐格复算基本一致、编译干净、图为矢量、禁用词为零），扣分主要来自**措辞强度与证据强度不匹配**，而不是实验质量。

## Submission recommendation

**Needs major revision before submission（需实质修正后再投稿）。**

不建议按当前状态投入 2026-09-25 的投稿窗口。修正所需的工作是整理与改写，不是新实验：`REPORT.md` 已确认现有数据足够，无需为凑显著性追加种子。建议顺序：

1. 先修 CRITICAL（E1 方法身份）与四项数值/范围问题（E3 符号与范围、RAND 摘要范围、丢对率范围）。
2. 再修因果化归属（H1、必要性、"低于随机的机制解释"）与正文—附录矛盾。
3. 然后才做版式收尾：补表格引用、修 E1 表题与 E3 表列、改硬编码小节号、重测 9 页上限、重新生成 PDF 与匿名包。
4. 修完后重跑本核查（对象应为新的 tex 哈希），不要沿用本轮结论。
