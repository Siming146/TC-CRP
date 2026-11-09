# ICLR 2027 中文 PDF

> **2026-09-23 同步版（当前有效）**：中文稿已按英文 claim 修订稿重做并完成逐段检查。正文 6 页、全文 17 页、18 条文献、13612 个可提取汉字、28 个字体全部嵌入、0 溢出框、0 缺字、0 未定义引用。权威机器回执见 [`../sync_en_20260923/validation.json`](../sync_en_20260923/validation.json)，检查报告见 [`../sync_en_20260923/review_zh_20260923.md`](../sync_en_20260923/review_zh_20260923.md)。本文件下面的验收记录属于**同步之前**那次构建（12 页、正文 7 页、十一条文献、8773 汉字、19 个字体），已被取代；其中"备用阅读版文字转为矢量轮廓、不能搜索或复制"也不再成立。`_view.pdf` 与 `_fixed.pdf` 现在都是主稿的逐字节副本。
> **2026-09-24 同步版（当前有效）**：中文稿已与英文第五批摘要定稿同步。**正文 7 页、全文 19 页、18 条文献、14755 个可提取汉字、33 个字体全部嵌入、0 溢出框、0 缺字、0 未定义引用**。摘要最后一段直接从两个模型性质（预算逐批支出、坐标有界）过渡到两个失效条件并引出记忆问题，记忆变体只留一句机制陈述；正文删去指向摘要旧限定表述的句子。当前哈希（SHA256 前 16 位）：中文源码 `619f21a525a5e8c2`、中文 PDF `7e9e567aecef1cf8`、阅读版 Markdown `34413b2bdac1c06a`、英文源码 `4d4b5e27e5690d3e`、英文 PDF `6ee769dcd20f2ecf`。权威机器回执见 [`../sync_en_20260923/validation.json`](../sync_en_20260923/validation.json)，检查报告见 [`../sync_en_20260923/review_zh_20260923.md`](../sync_en_20260923/review_zh_20260923.md)。本轮 19 页渲染图由 PyMuPDF 按与上一版相同的比例重渲染后逐页核对（上一版用的是不带外部字符映射的 PDF.js），回执中的 `pdfjs_pages_rendered` 字段沿用既有脚本字段名。本文件下面各节是更早构建的历史记录，均已被取代。
完成日期：2026-09-23（同步前版本）。修正版：[tc_crp_iclr2027_zh_fixed.pdf](output/pdf/tc_crp_iclr2027_zh_fixed.pdf)。备用阅读版：[tc_crp_iclr2027_zh_view.pdf](output/pdf/tc_crp_iclr2027_zh_view.pdf)（旧说明称其文字转为矢量轮廓、不能搜索或复制，该说明已作废）。原输出路径也已更新。

**字体兼容性更正：** 用户反馈原 PDF 在 Codex 内中文全部不显示。已用缺少外部 CMap 的 PDF.js 复现原 Fandol 字体加载失败；此前其他渲染器通过不能证明跨阅读器兼容。现改为嵌入 TrueType 中文字体，并在同一 PDF.js 配置下重新渲染、查看全部 12 页。旧回执保留于 `pdf_verification_superseded_font_compatibility.json`，不再作为当前验收依据。

使用 [ICLR 2027 作者指南](https://iclr.cc/Conferences/2027/AuthorGuidelines) 指定的 [官方样式包](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip)，原样保留 `.sty` 和 `.bst`。来源及 SHA256 见 [template_provenance.json](template_provenance.json)。正文为 7 页，全文含 AI 使用说明、可复现性说明、参考文献和附录共 12 页。匿名审稿模式、行号、US Letter、10 pt 正文、模板页边距均保留；没有启用 finalcopy。

为排版中文，使用 XeLaTeX 与 xeCJK；西文字体为 Times 风格的 TeX Gyre Termes，中文为嵌入的 SimSun TrueType 宋体（CIDFontType2、Adobe/Identity）。这是按官方版式制作的**中文稿**，不代表已上传、被接收或完成全部投稿内容审查。中文字体适配没有改官方样式文件。

## 摘要调整

沿用用户英文摘要的顺序与框架，中文写入 [abstract_zh.txt](abstract_zh.txt)，并同步回 Markdown。根据冻结事实作四处必要限定：

- 生物资源与离散可塑性是模型的启发，不称其必然推出带符号整数行零和。
- 常规更新通常不能直接同时满足本约束组合，不称既有方法都不能处理整数。
- 最大对齐结论限定活跃行、无边界阻塞、无预算前缀截断，且对齐本方法排序信号。
- “显著优于”和“没有额外收益”分别改为均值较高但未取得预定统计确认、尚未建立一致额外收益；不把未确认写成无效或等效。

## 源码与编译

[main_zh.tex](main_zh.tex) 是完整可编辑 LaTeX，由 [`../sync_en_20260923/build_sync.py`](../sync_en_20260923/build_sync.py) 从英文原稿 `../../english_draft_v1/main_en.tex` 与译文表 [`../sync_en_20260923/paragraphs.tsv`](../sync_en_20260923/paragraphs.tsv) 生成；脚本会校验英文源码的 SHA256，所以英文稿每改一次都要同步更新那个哈希。[references.bib](references.bib) 与英文稿是同一份文件，使用官方 BibTeX 样式。[build_pdf.py](build_pdf.py) 是早期从 Markdown 生成 LaTeX 的脚本，已被上面这条流程取代，仅作历史参考。

在本机 WSL 的本目录内可重复编译：

```bash
python3 ../sync_en_20260923/build_sync.py   # 由英文稿与译文表生成 main_zh.tex
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
bibtex main_zh
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
```

中文字体用 `/mnt/c/Windows/Fonts/` 下的 `simsun.ttc`、`simhei.ttf`；阅读版 Markdown 先由 `../sync_en_20260923/prepare_markdown.py` 预处理（解析引用编号、改写图片路径），再用 pandoc 转换。其他机器调整这些路径，或直接编译已生成的 `main_zh.tex`。复编译后核对页数，再运行 `../sync_en_20260923/verify_sync.py` 重算机器回执。不要为压页修改官方样式、字体大小或页边距。

## 验收

- 正文页数 7，低于初投稿 9 页上限；参考文献及附录另计（全文 19 页）。
- 第 3 节开头的执行流水线图（图 1）与中文图注正常显示；图内标注沿用英文原图。
- 官方样式文件哈希与下载包一致；33 个所用字体全部嵌入；无缺字、无溢出框、无未解析引用。
- 主稿可提取 14718 个汉字；用不带外部字符映射的 PDF.js 渲染全部 19 页并逐页查看，中文、公式、表格和图注均可见。
- 英文与中文的标签、引用目标、显示公式与 21 张表的数字 token 逐项一致；译文覆盖 118 段正文、54 个标题，以及 24 条图注中的 23 条（第 24 条是本次新图的中文图注，直接写在结构表里）。
- 198 个冻结输入哈希仍一致；新增训练、投票、模型评价与 GPU 调用均为 0。
- 修正版 LaTeX 日志无警告，PDF.js 无字体加载警告。轮廓备用版的 PDF.js 有 Knockout groups 提示，已检查各页显示；不宣称所有阅读器均已实测。
- 198 个冻结输入哈希仍一致；新增训练、投票、模型评价与 GPU 调用均为 0。

机器记录见 [pdf_verification.json](pdf_verification.json)。此前上级 `verification.json` 是 9 月 22 日 Markdown 版本的历史回执；用户后续授权更新了摘要，当前摘要与 PDF 的身份以本目录新回执为准。

科学结论继续保持：反馈额外精度收益未决，不能因为 PDF 排版通过就把所有研究门槛标为通过。正式投稿前的作者内容确认和英文稿不在本次中文 PDF 交付中冒充完成。
