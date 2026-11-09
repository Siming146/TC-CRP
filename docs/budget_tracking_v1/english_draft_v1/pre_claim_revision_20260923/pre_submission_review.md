# 投稿前核查报告（pre-submission review）

对象：`docs/budget_tracking_v1/english_draft_v1/main_en.tex` 与其 PDF（SHA256 前 16 位 `d891e2a88b87edfc`，共 16 页，正文 9 页）。
日期：2026-09-23。核查方式：五维度人工审查 + 机械化全文扫描（禁用词、破折号、引用一致性、浮动体引用覆盖率、排版日志、逐页渲染目视）。**本次核查没有新增实验，也没有改动任何原始结果。**

## Summary

- CRITICAL：0
- MAJOR：0（核查过程中发现并已当场修复两项：图和表的 caption 首句缺少结论、引言贡献未编号）
- MINOR：5
- 优先处理的三项：把摘要从 258 词压到 250 词以内；为引言补一个最小动机示例；在表头缩写 `Mean diff.` 首次出现处给出全称。

## 已修复的两项（核查中发现的真实缺陷）

1. **图 caption 首句没有结论**（原 Figure 1 caption 首句为 "The three paired differences at the fixed image endpoints."；原 Figure 2 caption 首句为 "Per-seed test accuracy on the real event endpoint for the three integer rules, with a mean line for each method."）。已改为先给结论："The four memory-versus-A simultaneous intervals all contain zero, and H2$-$CUM points in opposite directions on the two tasks." 与 "Both memory rules lie above A on the real event endpoint, while all three intervals cross zero."
2. **引言贡献未编号**（原末段以 "First ... Second ... Third ..." 叙述，未映射到章节）。已改为 (i)(ii)(iii) 并显式标注 "Sections 3 and 4"、"Section 5"、"Sections 5.5 to 5.7"。

## Dimension 1: Macro logic

| # | Finding | Severity | Suggested fix |
|---|---|---|---|
| 1 | 引言逻辑链完整：受限写入→现有更新不满足组合→信号与执行器分离→三条命题→三组实验→(i)-(iii) 贡献，逐段承接。 | 无 | 无需处理 |
| 2 | 归因隔离成立：headline 结论不依赖单一相关因素，方向选择的作用由独立随机配对对照分离（"RAND is a deliberately weak negative control"），而非由记忆方法的均值差推断。 | 无 | 无需处理 |
| 3 | 主张与证据匹配：全文无 "state-of-the-art"、"solves"、"first" 类越界表述；记忆对比明确写为 "does not confirm a significant improvement"，残差收益写为 "is not established"。 | 无 | 无需处理 |
| 4 | 没有独立的动机示例（running example）；引言用一般化的成本论证（"If a coordinate is incremented and later decremented, the final parameter can be unchanged while both writes have occurred."）替代具体最小示例。 | MINOR | 可补一个 2-3 行的最小数值示例（例如把需求向量拆成单位动作），不改变任何结果 |

## Dimension 2: Writing details

| # | Finding | Severity | Suggested fix |
|---|---|---|---|
| 1 | 每个段落有主题句；拆分后正文无超过 10 行的段落（原 RAND 段已拆为两段）。 | 无 | 无需处理 |
| 2 | §5.7 的容量审计段落约 10 行，处于阈值附近（"The snapshot alone does not prove that the bound never bound during training, because per-step drop counts were not recorded." 起）。 | MINOR | 可在 "A run-wide argument closes that gap." 处另起一段 |
| 3 | 摘要 258 词，略长于常见 250 词上限；信息完整但可压缩。 | MINOR | 压缩 "A native training update usually cannot satisfy this combination directly." 等冗余句 |
| 4 | 事件实验的推广限制在正文第 6 节与附录 B.2 各出现一次；同一结论重复两次，未超过三处上限。 | MINOR | 可保留；若需瘦身，删除附录中的重复句 |

## Dimension 3: English grammar

按参考规则的 G1（冠词）、G2（主谓一致）、G3（时态）逐项抽查，未发现系统性错误。抽查示例：G2 满足（"the rule maximises alignment"、"Results show"）；G3 满足（方法用现在时 "The executor then selects high- and low-priority coordinates"，实验用过去时 "All 30 training cells reached that endpoint"）；G1 满足（"a compact definition"、"the fixed endpoint"）。全稿统一使用英式拼写（maximises、centred、randomising、generalise）。本维度无 finding。

## Dimension 4: LaTeX format

| # | Finding | Severity | Suggested fix |
|---|---|---|---|
| 1 | 公式编号 (1)-(6) 连续，全部被正文引用（`defined by (1)--(4)` 等）。 | 无 | 无需处理 |
| 2 | 16 个表/图标签全部被 `\ref` 引用，无悬空浮动体。 | 无 | 无需处理 |
| 3 | 编译日志：`Overfull \hbox` 0、`Underfull \hbox` 0、未定义引用 0、缺字 0、标签重排警告 0。 | 无 | 无需处理 |
| 4 | 正文 9 页，符合初投稿 9 页上限；参考文献与附录另计（第 10-16 页）。 | 无 | 无需处理 |
| 5 | 标签使用下划线；引用使用 natbib 的 `\citep`；官方样式文件哈希与来源包一致。 | 无 | 无需处理 |
| 6 | 表 3、表 4 的表头使用缩写 "Mean diff."（caption 展开了 SD，未展开 diff.）。 | MINOR | 首次出现处写全 "mean difference" |

## Dimension 5: Figure quality

| # | Finding | Severity | Suggested fix |
|---|---|---|---|
| 1 | 核查开始时两幅图为位图 PNG（原 `primary_contrasts.png`、`fixed_endpoint.png`），属技能定义的 CRITICAL（final draft 中的栅格图）。已用冻结汇总数据重绘为矢量 PDF（`fig_primary.pdf`、`fig_event.pdf`），正文改为引用矢量版本，PDF 中第 6 页的位图数量降为 0。 | 已修复 | 已完成 |
| 2 | 色彩：灰/蓝/黑三色并以形状区分（灰点=逐种子差，蓝点+误差棒=均值与同时区间），灰度打印仍可辨识；无 chartjunk。 | 无 | 无需处理 |
| 3 | caption 自包含、首句给结论（已修复），并说明单位、区间类型与随机性来源。 | 无 | 无需处理 |
| 4 | 图内字号 7.5-10 pt，缩放后仍可读。 | 无 | 无需处理 |

## Banned-vocabulary and em-dash scan

全文（正文 + 附录）机械扫描结果：

- 破折号作句子连接：0 处（`---` 计数为 0，Unicode em-dash 为 0）；`--` 仅用于数字区间（如 `1--23`）。
- AI 腔词表（innovative, pioneering, revolutionary, transformative, superior, surpass, excel, remarkable, unprecedented, breakthrough, general-purpose, notably, yet, yielding, encompass, differentiate, reveal, underscore, pave the way, highlight the potential, profound, stems from, rigid, impede, state-of-the-art, novel, paradigm, seamless, robust, leverage, delve, crucial）：正文命中 0 处。核查开始时 "yet" 作为连接词出现 2 处（摘要与 §5.6），已分别改为 "however" 与 "but"；余下 3 处均为 "not yet" 的正常用法。
- 过度声明词（prove, conclusively, first, best, always）：0 处；`prove` 只用于论文自身证明的命题（Proposition 1-3）。

## Section-by-section check

- Abstract：包含问题、方法、两条主要结果与限定，符合五句结构。
- Introduction：背景→限制→关键思想→机制选择→贡献 (i)-(iii)，链路完整。
- Problem Setup：定义 (1)-(4) 与门控、删对、前缀提交、恢复语义齐备。
- Theoretical Properties：三条命题均写明适用条件与反例边界。
- Experiments：五个面板（图像等 J、共享投票、随机配对、真实事件、同特征近邻）各自独立，互不拼表。
- Discussion and Conclusion：把机械作用与任务收益分开，列出三项适用范围限制。
- Appendix：证明、反例、编码、算术条件、原值与可追溯入口齐全。

## Final score (1-10)

8

## Submission recommendation

- **Ready to submit**（在作者补全作者信息并处理上述 MINOR 项之后）。

## 风险提示（不是写作问题，但评审可能提出）

论文的预定主检验（记忆方法相对 A 的六项同时区间）**没有确认显著改善**，残差扣除的额外精度收益**尚未建立**。当前最强的正向证据是随机配对对照（移除方向选择后准确率降到接近随机水平）与三条数学性质。这与项目内部既有判断一致（"方法论文仍不足"），核查不应把它包装成写作瑕疵。若评审以"正结果偏弱"质疑贡献强度，可用的回应是：可行性、条件性逐行最优与记忆恒等式提供的是可核对的机制保证，随机配对对照提供方向选择必要性的直接消融，而记忆的精度优势如实标为未决，不夸大为已确认。

---

# 第二轮核查（route-B 补强实验并入后）

对象：同一 `main_en.tex` 与更新后的 PDF（SHA256 前 16 位 `7d2cedfed60f24ee`，共 20 页，正文 9 页）。
日期：2026-09-23。触发原因：本轮并入六组新实验（route-B），改写摘要、引言与相关工作，并因页数上限调整版位。核查方式与第一轮相同：五维度人工审查 + 机械化全文扫描 + 逐页渲染目视。**本次核查没有新增实验，也没有改动任何原始结果。**

## Summary

- CRITICAL：0
- MAJOR：1（已修复：正文一度涨到 10 页，超出 ICLR 初投稿 9 页上限）
- MINOR：3（均已修复）

## 已修复的问题

1. **正文超出页数上限**（MAJOR）。并入 route-B 摘要、相关工作两段与三类声明后，正文从 9 页涨到 10 页，且第 10 页整页排满。处理方式：把同特征近邻表、真实事件补充整节移入附录，并把三类声明移到参考文献之后（ICLR 规则下 AI 使用声明、可复现性声明与伦理声明不计页数）。修复后结论结束于第 9 页。**移动只改版位：所有数值、限定与结论文字未变**，被移入附录的两节在正文中保留引用与含关键数字的摘要。
2. **未定义控制序列 `\logits`**（MINOR，编译错误）。附录温度插值小节把 logits 误写成数学命令。已改为普通写法 "the scaled logits $g/(\tau\max|g|+10^{-12})$"。
3. **缺 Ethics statement**（MINOR）。已按 ICLR 推荐补一段：只用公开数据集、无人类受试者、无个人或敏感数据、无已部署模型、无利益冲突，并明确预算 `J` 不是能耗或时延测量、本稿不作能效主张。
4. **AI 使用声明未按模板三句式**（MINOR）。已改写为：用于哪些任务（方法实现、实验脚本、设计比较、定义与证明整理、文献检索、记录核对、结果解释、写作与排版、以及执行已获批准且哈希冻结的实验脚本）；未用于哪些任务（未生成、挑选或修改任何测量、图或数据集，没有任何数字由语言模型产生或调整，不以 AI 署名）；作者已审阅全部 AI 辅助产物并承担全部责任。

## 机械化复核（更新后的 PDF）

- 正文页数：结论结束于第 9 页；参考文献从第 9 页末开始；三类声明在第 11 页；附录从第 11 页起（证明 11、编码 12、原值与成本 13、可追溯条目 15、route-B 16、同特征面板 18、真实事件补充 19–20）。
- `Overfull \hbox` 0、未定义控制序列 0、未定义引用 0、PDF 文本中 `??` 0。
- `references.bib` 15 条与 `main_en.bbl` 15 条 `\bibitem` 一致；本轮新增 4 条文献（整数激活训练 I-LIF、全整数在线训练、SNN 训练综述、SNN 能效重估）已逐条核对元数据。
- 逐页渲染 20 张（`qa/page-01.png` … `qa/page-20.png`），目视检查无重叠、无溢出、无孤立标题、无跨页断表。

## 与第一轮结论的关系

第一轮的 5 项 MINOR 中，摘要词数与表头缩写两项在本轮改稿中自然消解；引言最小动机示例仍缺（保留为 MINOR）。本轮新证据只加强既有结论的边界，不改变第一轮对竞争力的判断：写作合规性 8/10，ICLR 竞争力约 6.7/10（估算主会接收概率 15–25%）。

## 仍然存在的 MINOR（不阻塞投稿）

1. 引言缺少一个最小可运行示例（第一轮已提出，仍未补）。
2. 相关工作仍偏短（第一轮评分 4.5/10 的维度未实质改善）。
3. 代码尚未随稿提交（匿名仓库未准备），复现性声明目前指向项目内部路径。

## 结论

可以投稿：0 CRITICAL、0 MAJOR，正文 9 页合规，三类声明齐备，数值与限定可逐项追溯到冻结记录。本报告不改变一个事实：本稿的核心经验结论仍是"方向选择必需 + 记忆收益有限且任务相关"，不应在投稿信或摘要里拔高。

---

# 补充（2026-09-23 同日）：匿名代码包与讨论期方案已准备

第二轮列出的三项剩余 MINOR 中，"代码未随稿提交"这一项现已解决，另两项保持。

- 匿名代码包：`anonymous_code/tc_crp_route_b_code.zip`，47 个条目，SHA256 前 16 位 `13a4e0a9781415fe`。内容是算法核心、route-B 训练驱动及其导入闭包、10 项合成 CPU 检查、缓存构建与分析工具、冻结协议与逐格记录（protocol / pre-flight / ledger / summary），外加 `MANIFEST.sha256`。
- 身份核查：打包前对每个文本文件扫描绝对路径、家目录、用户名片段、邮箱样串与本地端点，结果 0 命中；解压后又独立复查一次，仍为 0 命中。
- 一处已披露的移植化改写：包内 `snn_cuda/data.py` 删除两行本机数据集路径；原文件与发布文件的 SHA256 均记录在 `build_report.json` 与包内 `README.md`。运行器的冻结源码校验会因此在发布副本上报 `source changed after protocol freeze`，这是设计中的完整性闸门，恢复原文件即可通过。
- 独立验证：新增 `snn_cuda/tools/verify_anonymous_code_package.py`，把 zip 解压到临时目录，逐文件核对 `MANIFEST.sha256`（0 不一致）、重跑身份扫描（0 命中）、并在解压副本中执行合成检查（10/10 通过）。结果见 `anonymous_code/verify_report.json`。
- 讨论期方案：`discussion_revision_plan.md`。要点是 ICLR 2027 在讨论/rebuttal 阶段把正文上限提高到 10 页，因此初稿为守 9 页而移入附录的真实事件补充与紧容量表可以回到正文，且不需要任何新实验；文件内含可直接粘贴的 pdfdiff 说明文本与"评审追问→证据"对照表。

## 更新后的剩余 MINOR

1. 引言仍缺一个最小可运行示例（第一轮提出，未补）。
2. 相关工作仍偏短（第一轮评分 4.5/10 的维度未实质改善）。
3. ~~代码未随稿提交~~ 已解决（见上）。
