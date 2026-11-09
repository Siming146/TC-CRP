# TC-CRP 英文匿名稿：审计后的 claim 修订版

2026-09-23。当前版本以 `main_en.tex` 与 `output/pdf/tc_crp_iclr2027_en.pdf` 为准。原 route-B 版保存在 `pre_claim_revision_20260923/`，原匿名包保留于 `anonymous_code/`；这些旧版本不能作为当前结论入口。

标题：**TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers**。

正文仍为 9 页，全文 24 页，18 条引用。PDF SHA256：`6ee769dcd20f2ecf03b84cfa6f7022cff1c00a12f875f5f0cebc24be7519eef2`。源码 SHA256：`4d4b5e27e5690d3e38185bba27900f566f7f2ca2bcc3a3a68f5b0ba58ca02c1d`。官方样式哈希一致，未缩改模板、边距或字体来压页数。第 3 节新增执行流水线图（Figure 1）；原 §5.8 标定扩展小节压缩为一句，指向附录 H 里早已存在的完整分析；摘要按用户给定原摘要的写法重写（生物动机开篇、单一因果链、概念先于机制、结尾回到研究问题），2026-09-24 定稿：最后一段从训练现实（预算逐批支出、坐标有界）自然过渡到两个失效条件并引出记忆问题，记忆变体只留一句机制陈述，摘要中不含实验描述与统计判定。正文仍结束在第 9 页。

## 当前贡献与界限

- 定义并核实合法单位动作、条件性排序最优与记忆恒等式；不宣称分类收敛。
- 固定 J 与共享投票分别检验预测结果和执行差异；原始同时区间未确认记忆改善，单独新种子结果和 CIFAR-10 排序反转各自保留。
- 单列 S-CUM/S-H2 标定扩展：行方向保留不保证跨类间隔或时间累积方向保留；固定流跟踪优势不代替闭环分类证据，负向确认完整呈现。
- RAND 仅为指定随机策略；E1 采用累计记忆；E3 完整网格纠错；H1 非配对比较不支持约束因果代价；E5 预算修改与早期尝试披露完整已知范围。

详见 [改动与交接](../claim_reframing_20260923/revision_handoff.md)、[完整贡献挖掘](../claim_reframing_20260923/REPORT.md)、[复核结果](pre_submission_review.md)。本次新增训练、投票、模型评价与 GPU 为 0；十份标定原始输入哈希复核一致。

## 文件与复现范围

`qa_claim_revision/` 保存全部 22 页渲染与文本。`pre_submission_review.md` 为当前核查，`discussion_revision_plan.md` 为未来可选计划。

当前匿名补充：`anonymous_code_claim_revision/tc_crp_evidence.zip`，63 个条目，SHA256 `d408c2ddc81e2cc936a8e49890c9181a0d617fbaeb5ff9229426ff730df212d5`。逐文件清单核对与已知身份路径扫描通过；独立解压副本上 10/10 合成 CPU 检查通过，见该目录 `verify_report.json`。

**该包不是完整训练复现包。** 原冻结训练驱动会拒绝匿名移植后的数据加载器哈希；本次保留闸门，未以绕过校验修饰复现状态。数据、检查点和预测未打包，汇总只能支持数值汇总核对，不能单独重新计算精度。此限制已写入论文可复现性声明与包内 README。完整便携复现仍是待办，不应把旧审稿记录的“0 MAJOR”当作当前结论。

中文稿已同步本轮科学纠错并完成逐段检查，见 [中文稿检查报告](../chinese_draft_v1/sync_en_20260923/review_zh_20260923.md)。没有进行投稿、公开上传或作者署名补全。

## 编译

在本目录用已有 TeX Live 执行 `pdflatex main_en.tex`、`bibtex main_en`、再执行两次 `pdflatex main_en.tex`。核对日志、页数和渲染后复制到 `output/pdf/tc_crp_iclr2027_en.pdf`。构建脚本与检查记录在 `../claim_reframing_20260923/`；不要重复运行一次性归档脚本 `revise_manuscript.py`。
