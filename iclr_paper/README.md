# iclr_paper — STA-HTSL ICLR 2027 中文投稿草稿

本文件夹存放面向 ICLR 2027 的中文投稿草稿。按作者要求，**草稿只包含正文（摘要 → 结论）**：不含参考文献列表、复现性/伦理/AI 使用声明等文末材料。

草稿依据本仓库（STA-HTSL v0.4.0）的方法章节 `chapter_1.md`–`chapter_5.md`、创新边界 `insight3.md`、证据状态 `docs/evidence_status.md` 与实验预注册 `experiment_plan.md` 撰写，并遵循 `../iclr2027/` 官方模板要求。实验结果以 `../experiment_result.md` 为准。

## 文件清单

| 文件 | 说明 |
|---|---|
| `paper_zh.md` | **主交付物**：中文正文草稿（摘要、引言、相关工作、预备知识、方法、实验设计占位、讨论与开放问题、结论）；引用以 natbib 命令书写（`\citep`/`\citet`） |
| `main_zh.tex` | 可编译的 LaTeX 版本：ICLR 2027 官方样式 + `xeCJK` 中文支持；摘要在官方 `abstract` 环境内（不编号），正文由 pandoc 生成，参考文献由官方 `.bst` 生成 |
| `references.bib` | BibTeX 文献库（25 条，实际渲染仅含被引用的 21 条，按字母序） |
| `abstract_zh.tex` | 摘要片段（由 `paper_zh.md` 自动提取） |
| `body_zh.tex` | LaTeX 正文片段（pandoc 生成，节标题已剥离手工编号，由 LaTeX 自动编号） |
| `body_zh_src.md` | pandoc 转换用的中间文件 |
| `main_zh.pdf` | 当前编译产物（正文 8 页 + 参考文献 2 页；文献表不计入 9 页正文上限） |
| `iclr2027_conference.sty` / `iclr2027_conference.bst` / `natbib.sty` / `fancyhdr.sty` | 从 `../iclr2027/` 复制的官方样式文件，使本文件夹自包含 |

## 重新编译

```bash
cd iclr_paper
bash build.sh
```

依赖：`xelatex` + `xeCJK` + 字体 `AR PL SungtiL GB` / `AR PL KaitiM GB`（本机已验证；其他机器可改 `\setCJKmainfont`）。

## build.sh 做什么（md → tex 同步）

1. 从 `paper_zh.md` 提取摘要到 `abstract_zh.tex`（进入官方 `abstract` 环境，不编号）；
2. 正文从"## 1 引言"开始，剥离节标题中的手工编号（如 `## 1 引言` → `## 引言`、`### 4.2 …` → `### …`），避免与 LaTeX 自动编号叠加成"2 1 引言"式双重编号；
3. 符号替换（µ/δ/λ/→ → 数学模式）后经 pandoc 生成 `body_zh.tex`；
4. 编译链为 `xelatex → bibtex → xelatex ×2`（与 `../iclr2027/compile.sh` 一致），参考文献由官方 `iclr2027_conference.bst` 生成。

## 引用规范（ICLR 2027 natbib 规则）

- `paper_zh.md` 中引用直接写 natbib 命令：作者在句中用 `\citet{key}`，括号引用用 `\citep{key}`，多引用按第一作者字母序排键（`\citep{a2020,b2019}`）；
- 渲染结果为官方 author-year 圆括号风格，如 `（Thorpe et al., 2001）`、`Mostafa（2017）证明`；
- 文献表由 `iclr2027_conference.bst` 自动生成，无编号、按字母序、不计入正文页数；
- 新增引用：在 `references.bib` 加条目后在正文用 `\citep/\citet` 引用，重跑 `build.sh` 即可。

## 写作风格约定（与用户逐轮确认的标准，修改时保持）

- 一句一事，避免长句多责；句间用契合的逻辑连接词（由于/因此/进而/由此/进一步/随之）推进；
- 禁用"不是…而是…/而非"类对比修辞与评判性词汇（几乎完全/与其/不如/相反等）；
- 无防御性、叠甲式表述（"本文不声称……"）；范围与开放问题以正面陈述放在第 6 节；
- 减少分号并列，文献列举也以独立句呈现；
- 不用"第一/第二/第三/其一"等序号列举，贡献与开放问题以连贯段落展开；
- 摘要无括号、仅保留 $\{+1,\wedge,\prec\}$ 与 $\mu$ 两个量符号、无数学过程展示；
- markdown 节标题保留手工编号便于阅读，转换时自动剥离，PDF 编号以 LaTeX 为准。

## 与 ICLR 2027 官方要求的对照

| 官方要求（见 `../iclr2027/secs/A_format.tex`） | 本稿处理 |
|---|---|
| 正文严格上限 9 页（初投稿） | 中文正文共 8 页（含摘要） |
| 使用官方样式文件、10pt Times、US Letter | `main_zh.tex` 使用官方 `.sty`（中文版以 xeCJK 字体替代 Times，翻译成英文时删去 xeCJK 即恢复 Times） |
| 摘要环境 | 使用官方 `abstract` 环境，无节编号 |
| natbib author-year 引用 | 已按官方规则实现：正文 24 处引用全部为 `\citep/\citet`，文献表由官方 `.bst` 生成（21 条，按字母序，不计页数） |
| AI 使用声明（必需）/ 复现性与伦理声明（推荐） | 未含（按"只有正文"要求移除；正式投稿时补写） |
| 双盲匿名 | 标题页为匿名作者 |

## 内容要点

- **主张边界**：全文措辞与 `docs/evidence_status.md` 的写作规则对齐；范围与开放问题集中在第 6 节，以正面陈述表达。
- **实验结果**：第 5 节已填入合成机制基准、matched SG-BPTT 成本对照，以及真实事件上的适用边界（SHD/SSC 整数网络 test acc=0；DVS k=4 上 RF 约 0.107，低于多数类）。数字以 `../experiment_result.md` 与 `runs/sta_htsl/` 为准。
- **默认超参数**（与代码一致）：舍入尺度 N/D=1/64、µ_max=8、泄漏周期 4、受体预算每输入 2、init_mu_max=1。

## 待办（翻译成英文投稿前）

1. 把第 5/6 节真实事件口径与 `experiment_result.md` 保持同步（SHD/SSC 失败、DVS 弱信号）。
2. 补写 AI 使用声明（必需）、复现性/伦理声明（推荐）。
3. 全文翻译为英文，删除 `xeCJK`，恢复 `times` 字体；确认英文版正文 ≤ 9 页（引用体系无需改动，直接复用 `references.bib`）。
4. 按 OpenReview 要求准备 supplementary（代码匿名仓库 + `experiment_plan.md`）。
5. 核对 `references.bib` 中 Göltz et al. 2021 的完整作者列表（当前为保守的前三作者 + others）。
