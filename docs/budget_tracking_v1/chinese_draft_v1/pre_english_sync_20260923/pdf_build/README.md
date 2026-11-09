# ICLR 2027 中文 PDF

完成日期：2026-09-23。修正版：[tc_crp_iclr2027_zh_fixed.pdf](output/pdf/tc_crp_iclr2027_zh_fixed.pdf)。备用阅读版：[tc_crp_iclr2027_zh_view.pdf](output/pdf/tc_crp_iclr2027_zh_view.pdf)，文字转为矢量轮廓，不能搜索或复制。原输出路径也已更新。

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

[main_zh.tex](main_zh.tex) 是完整可编辑 LaTeX，[references.bib](references.bib) 由已核查的十一条文献构建，使用官方 BibTeX 样式。相邻两张 PNG 是现有实验图的原样副本。[build_pdf.py](build_pdf.py) 从上一级 Markdown 生成 LaTeX；论文 PDF 将本地相对链接转为可读的复现入口，避免交付无效机器路径。

在本机 WSL 的本目录内可重复编译：

```bash
python3 build_pdf.py
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
bibtex main_zh
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
```

生成器当前使用 `/home/fail/.local/bin/pandoc` 和 `/mnt/c/Windows/Fonts/` 下的 `simsun.ttc`、`simhei.ttf`；其他机器调整此工具路径，或直接编译已生成的 `main_zh.tex`。复编译后核对页数再将 PDF 复制到 `output/pdf/`。不要为压页修改官方样式、字体大小或页边距。

## 验收

- 正文页数 7，低于初投稿 9 页上限；参考文献及附录另计。
- 核心定义（第 3.2 节，含门控、排序、删对、预算及恢复）完整位于第 3 页；LaTeX 测得高度 219.95558 pt，约正文页高的 33.8%，半页内完成。
- 官方样式文件哈希与下载包一致；19 个所用字体均嵌入；无缺字、无溢出框、无未解析引用。
- 修正版和轮廓备用版各 12 页均通过 PDF.js 无外部 CMap 渲染并逐页查看；中文、公式、表格和图注可见。主稿可提取 8773 个汉字；备用版零字体资源。
- 修正版 LaTeX 日志无警告，PDF.js 无字体加载警告。轮廓备用版的 PDF.js 有 Knockout groups 提示，已检查各页显示；不宣称所有阅读器均已实测。
- 198 个冻结输入哈希仍一致；新增训练、投票、模型评价与 GPU 调用均为 0。

机器记录见 [pdf_verification.json](pdf_verification.json)。此前上级 `verification.json` 是 9 月 22 日 Markdown 版本的历史回执；用户后续授权更新了摘要，当前摘要与 PDF 的身份以本目录新回执为准。

科学结论继续保持：反馈额外精度收益未决，不能因为 PDF 排版通过就把所有研究门槛标为通过。正式投稿前的作者内容确认和英文稿不在本次中文 PDF 交付中冒充完成。
