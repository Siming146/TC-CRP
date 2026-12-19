# 英文稿（ICLR 2027 终稿 camera-ready 版，投稿 #26866 已录用）

**2026-12-20 终稿排版美化（最新）：**未改 `iclr2027_conference.sty` 格式参数，未改正文/附录文字、公式、数值与引用。仅做合规版式优化：加载 `microtype` 优化字距与行末对齐；加载 `caption`（`tableposition=top,figureposition=bottom,skip=6pt`）规范表题与表格顶线间距；加载 `enumitem` 收紧引言贡献列表缩进与间距；三项文末声明标题由 `\section*` 改为模板规定的 `\subsection*`；在 `\appendix` 前加 `\clearpage` 使附录独立起页，同时移除附录内部 J/K/L 前三处多余 `\clearpage` 消除两个近空页（I.5 与 Table 26 孤页）；全部 15 处 `[h]` 改为 `[htbp]` 消除浮动警告；附录 J–L 中 11 处表格内 `\begin{center}` 改为 `\centering` 并移除冗余 `\small`；附录 D 路径改用 `\path{}` 避免断行留白。重新编译：US Letter，全文由 32 页优化为 **31 页**，正文仍结束于第 10 页（≤10 页），0 个 `Overfull \hbox`、0 个浮动警告、0 个未定义引用。

**2026-12-20 终稿形式修改：**仅做形式修改，正文与附录内容未改：启用 `\iclrfinalcopy`（页眉改为 “Published as a conference paper at ICLR 2027”，去掉审稿行号）；按 OpenReview 投稿 #26866 的作者顺序与单位填写作者栏（Siming Wu, Siyang Wang, Aoyang Liu, Zhiyi Gao, Pengju Ren；Xi'an Jiaotong University）；`\rev{}` 改为不着色（551 处 rebuttal 蓝色标记仅去色，文字不变）；PDF 元数据去匿名；声明标题按模板改为 “AI use statement”。MiKTeX pdflatex→bibtex→pdflatex×2 编译：US Letter，全文 32 页，正文结束于第 10 页（≤10 页终稿上限），0 个未定义引用、0 个溢出框。未加入邮箱、致谢、公开代码链接；AI use statement 中审稿阶段措辞（“this revision”“submitted content”）待作者决定。

**2026-09-26 标题排版修正（最新）：**中英文标题按语义显式分为两行，修复中文“学习”被拆开、末字孤立，以及英文首行词间距过大的问题。题目文字、字号和官方模板样式保持原样。英文 22 页，中文 19 页；第二页起逐页渲染与上一版完全一致。[修订记录](../docs/budget_tracking_v1/title_layout_20260926/README.md)。

**2026-09-26 语言润色（此前版本）：**按用户要求，只调整引言四段中的八处措辞，保留七部分结构、因果链和起承转合。减少自我辩护式措辞，直接表达机制价值与实验观察；摘要、全部数学表达、数字、引用和科学结论保持原样。中英文 PDF 与阅读版同步。英文全文 22 页／正文 9 页；中文全文 19 页／正文 7 页。[修订记录](../docs/budget_tracking_v1/introduction_language_20260926/README.md)。

**2026-09-26 引言结构修订（此前版本）：**按用户批准的节奏同步重写中英文引言：前两段各三句，随后三段展开方法（约 500 英文词），倒数第二部分概述实验，最后列出三条贡献。摘要、核心公式、实验表格及引言之后的正文与附录保持原样。英文全文 23 页／正文 9 页；中文全文 19 页／正文 7 页。PDF 与阅读版同步。[修订记录](../docs/budget_tracking_v1/introduction_rhythm_20260926/README.md)。

**2026-09-26 全文段首修订（此前版本）：**检查全部 121 段、54 个结构标题及 24 条图表说明，修改 14 个双语段落中的泛化开场，直接说明具体器件、方法、研究因素或实验观察。摘要未改，公式、表格与引用未改。英文 22 页／正文 9 页；中文 18 页／正文 7 页，PDF 与阅读版已同步。[检查记录](../docs/budget_tracking_v1/value_revision_20260926/concrete_openings/README.md)。

**2026-09-26 摘要风格更正：**按用户要求恢复“生物突触的具体特征 → 实际器件的对应问题 → 学习问题与方法价值”的原版叙述顺序。其余正文沿用本日价值修订版。该偏好已写入根 AGENTS.md 与长期研究记忆。

**2026-09-26 当前版：**按用户要求重写摘要、引言贡献段与结论等 13 个双语段落，以前置的方法价值组织叙述：控制累计参数写入成本、在每次提交前落实约束、依据监督信号分配有限写入。详细适用范围集中到结论末尾“适用范围与展望”。成本指逻辑单位写入次数；实验数字、公式、表格、引用和结论保持不变。中英文 PDF 与阅读版已同步。当前权威源码位于交付目录 `draft.en2027`／`draft.cn2027`，`docs` 下的旧稿保持历史状态。[修订及核查记录](../docs/budget_tracking_v1/value_revision_20260926/README.md)。

**2026-09-25 历史版：**摘要、引言、正文和附录中带有防御性转折的论述已改为直接陈述研究问题、动作机制与实验发现；数值、公式、引用和实验协议保持原样。写作参照 NeurIPS 的清晰、证据对应风格，排版仍使用 ICLR 2027 模板。Figure 1 已重绘为全矢量流水线图，提供 Draw.io 可编辑源。下方旧“撤回”记录是历史状态。当前 PDF 共 22 页，正文结束于第 9 页。

这个目录是英文稿的一套自包含文件，可以直接编译、阅读和送审。2026-09-23 从
`docs/budget_tracking_v1/english_draft_v1/` 复制而来，**原目录和原文件一律没有改动**。

## 里面有什么

- `main_en.tex`：唯一的源文件，全文在这里改。
- `main_en.pdf`：成品 PDF，22 页，正文在第 8 页结束、参考文献起于第 9 页。
- `references.bib`：20 条当前引用的参考文献，与中文稿共用同一份。
- `fig_primary.pdf`、`fig_event.pdf`：两幅矢量插图（主对比图、事件补充图）。
- `fig_pipeline.pdf`：第 3 节开头的执行流水线示意图（Figure 1）；同目录另附可编辑源
  `fig_pipeline.drawio` 与位图预览 `fig_pipeline.png`。绘制脚本见 `provenance/make_fig_pipeline_v2.py`；
  两幅数据图的绘制脚本见 `provenance/make_fig_contrasts_v1.py`（按最终打印尺寸出图）。
- `iclr2027_conference.sty`、`iclr2027_conference.bst`、`natbib.sty`、`fancyhdr.sty`
  ICLR 官方模板文件，原样保留、没有改过。
- `reading_copy_en.md`：纯文本阅读版，去掉左边距行号与图内文字、按页切分，方便检索和
  通读；公式会退化成线性写法，正式阅读请用 PDF。
- `provenance/pre_submission_review_v2_20260923.md`：投稿前核查记录。
- `../draft.cn2027/provenance/intro_revision_validation_20260924.md`：第六批双语修订的历史回执。
- `provenance/make_reading_copy_en.py`：重新生成上面那份阅读版的脚本
  （读 `main_en.pdf`，按字体剔除图内标签与行号）。

## 怎么编译

在 WSL 或 Linux 下、本目录里依次执行：

```bash
pdflatex -interaction=nonstopmode main_en.tex
bibtex main_en
pdflatex -interaction=nonstopmode main_en.tex
pdflatex -interaction=nonstopmode main_en.tex
```

第一次编译生成的引用编号还不完整，所以必须编译三遍、中间跑一次 bibtex。

2026-09-25 当前版在独立编译副本中运行 BibTeX 与多轮 LaTeX，结果是：
**22 页**，正文结束于第 8 页，**0 个溢出框、0 个未定义引用、20 条当前引用的参考文献**。
编译成品已复制为本目录的 `main_en.pdf`。

## 当前状态（SHA256 前 16 位）

| 文件 | 哈希 |
|---|---|
| `main_en.tex` | `7c655d637d7828ba` |
| `main_en.pdf` | `6ad8e7fba3f67f9f` |
| `reading_copy_en.md` | `58b4512baa28ac6e` |
| `fig_pipeline.pdf` | `95deb3b696e63a7f` |
| `fig_pipeline.drawio` | `a0a3548a3d36217d` |
| `fig_primary.pdf` | `5a1887af1eb8fa61` |
| `fig_event.pdf` | `db8b013c104a5e37` |
| `references.bib` | `aabb02a3597055d9` |
正文结束在第 8 页，参考文献起于第 9 页，符合 ICLR 初投稿 9 页上限。
2026-09-26 起 AI 使用、伦理、可复现性三个声明按 ICLR 组织方式移到参考文献之前。
投稿前还需要作者补全作者信息。（2026-12-20：终稿已按 OpenReview 补全作者信息。）

## 这一版改了什么
**2026-09-26 加入 N-MNIST（最新）：**按用户要求撤回 CIFAR10-DVS 的全部内容（含浮点前端表示诊断），只保留 N-MNIST。N-MNIST 的三方法结果已并入 MNIST、Fashion-MNIST 的汇总表，并且该表已从附录 A.1 移到正文 5.5 节（现为 Table 3，第 8 页），正文即可直接看到；因三任务终点不同，表题分别注明各任务终点。正文 5.5 节报告其五种子结果与三个描述性区间（$+10.17$、$+10.92$、$+0.75$ pp，全部不跨零，附顺序随机性与无多重比较校正的限定）。附录保留 N-MNIST 的编码、划分、预算与种子。新增引用只有 Orchard 2015（N-MNIST），参考文献 20 条。

**2026-09-26 ICLR 2027 投稿格式审计：**按官方模板要求启用 Times 字体（此前正文渲染为 Computer Modern）；三个声明按 ICLR 组织方式移到参考文献之前；两幅数据图按最终打印尺寸重绘，图内字由约 4–6pt 提升到 8–9pt；Figure 1 放大标签与下标并加深灰色记忆区文字，新增 `provenance/make_fig_contrasts_v1.py`。

**2026-09-25 当前修订：**全文以直接的因果链陈述场景、执行规则与实验证据，清理“not X but Y”、自我辩护和重复限定。Figure 1 改成可编辑的全矢量流程图。该修订只调整叙述和绘图，保留原始数字、公式、引用、实验协议与统计结果。

**2026-09-25 历史撤回：** 当时撤回第七批全文改写，并把中英文摘要恢复至第六批改写之前的版本。当时仅保留第六批引言、相关工作及图 1 图注的工程问题链修订；实验、方法、公式和数据未动。

**2026-09-24 第六批（部分保留）：引言及相关工作按工程问题链修订。** 从可编程权重的逐次写入出发，说明终态权重与历史写入次数为何不同，再由整数首脉冲读出的共同时间平移不变性引出零行和，继而推出最小零和单位转移动作及执行账本。相关工作说明已有方法与本文执行对象的关系。新增 Boybat 等（2018）与 Rasch 等（2024）两篇器件论文作为写入场景的来源；零行和及原子成对提交是本文选定的执行规则。图 1 图注也已修订。该批摘要改写现已撤回。

**2026-09-24 第五批：摘要按用户风格定稿，正文删去对摘要旧限定表述的引用。** 摘要保留原来的起承转合，但最后一段不再写「当权重边界不阻塞、运行也未被预算前缀截断时」这种突兀的条件句，改成从训练现实出发：预算是一批一批花出去的、坐标又有上下界，所以一批信号不一定能一次执行完；离开这两种情形，按排序的选择最大化与学习信号的对齐，而正是这两种情形把一次选择变成一串跨批决策，记忆问题由此产生。记忆变体只留一句机制陈述（它们改变动作被选择的先后，不改变哪些动作合法），摘要中不再出现「确认/未确认」这类统计判定，也不再出现数据集名与对照策略。正文第 5 节删去「这正是摘要中限定表述的依据」这类指向摘要旧写法的句子。正文仍结束在第 9 页（全文 24 页），只改措辞，未动任何数值、公式、引用或科学结论。

**2026-09-23 第四批：摘要按用户给定原摘要的风格重写。** 摘要恢复这样的写法：先立研究对象自身的结构约束，再指出现有训练方式与这些约束不兼容，然后引出方法（先说方法解决什么、再说怎么做），接着给出条件性性质及其意义，最后用关系性表达报告实验并回到研究问题。首句回到“生物突触容量有界、存在最小离散单元”这一动机（写成 motivates，不写成由此必然推出约束）；原来摘要里的具体准确率数字与审计式限定移回正文（数字留在正文与表格）；记忆变体只写“主要同时分析未确认相对无记忆规则的改善”，不写“没有额外收益”或“等效”；结尾回到“可行更新选择与历史记忆在受约束的参数修改下如何相互作用”。摘要 246 词，正文仍结束在第 9 页。

**2026-09-23 第三批：加入执行流水线图，并把标定扩展一节压成一句话。** 第 3 节开头新增
Figure 1（投票 → 中心化需求 → 排序选择 → 执行条件 → 预测，含两条失效分支与灰色的记忆
旁路），并在图后补一句指向它的话；原文的“标定扩展”小节（标题加两段）压缩为一句，指向
附录里早已存在的完整分析。腾出的版面正好放下这张图，所以正文仍结束在第 9 页。这次改动
只动版位与一处小节归并，**没有动任何数字、公式、引用键或科学结论**；中文稿同步做了同样
的改动。

**2026-09-23 rewrite, passes 1-2.** Pass 1 rewrote the abstract, introduction and contributions around one causal chain and removed the two lingering overclaims. Pass 2 added a six-coordinate running example that shows where a conventional update becomes illegal, what the executor commits instead, and what that costs; added a closing paragraph to Related Work that separates the three borrowed elements from what is new here; reordered the experiment questions as legality, then ranking, then execution mechanics, then classification; tightened the abstract so the capacity audit removes only the bound-blocking condition while budget-prefix truncation is stated as an explicit condition; rewrote the reproducibility paragraph to claim only what the artefact supports; and split 54 paragraphs with blank lines, because the source previously merged the introduction and the conclusion into single blocks in the PDF.

## 写作边界（不能越过）

这份稿子的结论已经收得很窄，改稿时不要放松：

- 可以写：在明确的整数、零行和、有限单位修改预算之下，把学习信号、执行动作和
  历史记忆分开定义；按投票排序的选择在所测设置下大幅优于所指定的均匀随机策略；记忆带来的收益依赖任务；
  扣除确实改变执行轨迹，但没有一致确立的额外精度收益。
- 不可以写：显著改善、扣除无效或两者等效、优于强基线、能效优势、饱和。
- 规则 A 仍是默认方法；标定扩展（S-CUM / S-H2）单独命名、单独讨论，其完整分析在附录里。
- 中文稿与本稿的科学表述完全一致，改任何一边都要同步。
