# ICLR 2027 英文匿名投稿稿（english_draft_v1）

日期：2026-09-23（第二轮：route-B 补强实验并入）。本目录是 TC-CRP 的英文匿名投稿稿及其 PDF 构建产物。第一轮内容依据中文稿与 P0–P4 冻结证据；第二轮并入本轮新完成的六组确认实验（下称 route-B）。两轮都没有覆盖或改写任何历史运行记录。

## 文件

- `main_en.tex`：完整可编辑 LaTeX 源文件（正文 9 页 + 三类声明 + 参考文献 + 附录）。
- `main_en.pdf`：编译产物，共 20 页，SHA256 前 16 位 `7d2cedfed60f24ee`，501,300 字节；源文件 `main_en.tex` 的 SHA256 前 16 位为 `91dace5416803097`，`references.bib` 为 `ddd2a181b7592693`。
- `output/pdf/tc_crp_iclr2027_en.pdf`：同一 PDF 的交付副本。
- `fig_primary.pdf`、`fig_event.pdf`：从冻结汇总数据重新生成的**矢量**图。旧位图 `primary_contrasts.png`、`fixed_endpoint.png` 保留作对照，正文不再引用位图。
- `references.bib`：15 条已核查文献（第一轮 11 条，本轮新增 4 条：整数激活训练 I-LIF、全整数在线训练、SNN 训练综述、SNN 能效重估），与 `main_en.bbl` 的 15 条 `\bibitem` 双向一致。
- `iclr2027_conference.sty`、`iclr2027_conference.bst`、`natbib.sty`、`fancyhdr.sty`：ICLR 2027 官方样式包原件，未作任何修改，哈希与 `template_provenance.json` 一致。
- `qa/page-01.png` … `qa/page-20.png`：逐页渲染图，用于视觉核对。
- `pre_submission_review.md`：投稿前核查报告（含第二轮）。
- `discussion_revision_plan.md`：公开讨论期（11-05…11-18）的修订方案与可直接粘贴的 pdfdiff 说明文本。
- `anonymous_code/`：匿名代码包。`tc_crp_route_b_code.zip` 共 47 个条目，SHA256 前 16 位 `13a4e0a9781415fe`；内容含算法核心、route-B 训练驱动及其依赖、10 项合成 CPU 检查、冻结协议与逐格记录、`MANIFEST.sha256`，以及构建报告 `build_report.json` 与独立验证报告 `verify_report.json`（在解压副本中重跑检查得到 10/10）。
- `iclr2027_review_and_strategy.md`：会议要求调研与逐节评分。

## 构建方式（在 WSL 的 Ubuntu-20.04 内）

```bash
cd /mnt/d/works/tc_crp/docs/budget_tracking_v1/english_draft_v1
pdflatex -interaction=nonstopmode main_en.tex
bibtex main_en
pdflatex -interaction=nonstopmode main_en.tex
pdflatex -interaction=nonstopmode main_en.tex
cp main_en.pdf output/pdf/tc_crp_iclr2027_en.pdf
```

使用 TeX Live 2019（pdfTeX 3.14159265-2.6-1.40.20）。英文稿不需要 XeLaTeX 或中文字体，不存在中文 PDF 遇到的字体兼容问题；全部字体已嵌入。

## 验收结果

- **页数**：全文 20 页。**正文（第 1 节到第 6 节结论）结束于第 9 页**，符合 ICLR 初投稿 9 页上限（rebuttal 与 camera-ready 放宽到 10 页）。参考文献从第 9 页末尾开始，AI 使用声明、可复现性声明与伦理声明排在参考文献之后（第 11 页）；按 ICLR 规则这三类声明不计页数，附录也不计页数。
- **排版**：`Overfull \hbox` 0 个、未定义控制序列 0 个、未定义引用 0 个、PDF 文本中 `??` 0 个、缺字 0 个。
- **浮动体**：所有表图标签都被正文或附录的 `\ref` 引用，没有悬空表图。
- **公式**：编号连续，全部被引用。
- **匿名**：作者栏为 `Anonymous authors`，无机构、无邮箱、无致谢、无 `\thanks`，未启用 `\iclrfinalcopy`；模板行号与 "Under review as a conference paper at ICLR 2027" 页眉保留。
- **图**：两幅图均为矢量 PDF；图内字号 7.5–10 pt，采用灰/蓝/黑三色并配合形状区分，灰度打印仍可辨。
- **声明**：AI 使用声明（按模板写明用于哪些任务、未用于哪些任务、作者已审阅全部 AI 辅助产物并承担责任）、可复现性声明、伦理声明（本轮新增）齐备。

## 本轮（第二轮）新增内容

- 摘要、引言与相关工作改写为"发现型"叙述，并加入本轮的量化结论；相关工作新增两段（脉冲网络中的整数训练、成本主张的边界）。
- §5.7 之后新增一段四点结果摘要，对应附录 `Route-B Confirmation Experiments`（第 16–18 页）。
- 附录新增五个小节：温度插值、CIFAR-10 上的排序反转、权重上限真正生效、五个新种子、约束代价参照，以及预算轴的**可达性上限**说明。
- 同特征近邻表移入附录 `Same-feature best-validation panel`（第 18 页），正文保留全部数值与"该面板不支持普遍精度优势"的限定。
- 真实事件补充整节移入附录 `Real-event supplement`（第 19–20 页），正文 §5.5 保留一段摘要，其中写明三个种子均值、ridge 参照值与"三个描述性区间全部跨零"的限定。
- 把两处次要面板与事件补充移入附录、并把三类声明移到参考文献之后的唯一目的是把正文压回 9 页上限；**移动的只是版位，数值、限定与结论文字没有改动**。

## 内容来源（逐项可追溯）

- 定义、保证与反例：`docs/budget_tracking_v1/core_freeze_v1_20260922.md` 与 `snn_cuda/snn_cuda/tc_crp_core.py`。
- 图像等 J 主对照（正文表 1、表 2、图 1）：`snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/`（协议哈希 `5d79f95f…`）。
- 共享投票机械对照（正文表 3）：`snn_cuda/runs/publication_v23/frozen_sequence/summary.json`。
- 随机配对对照（正文表 4）：`snn_cuda/runs/budget_tracking_v1/submission_optimization_v1_20260923/random_control/`（协议哈希 `d3eb3253…`）。
- 容量审计与既有验证曲线（附录表）：`submission_optimization_v1_20260923/existing_analysis/` 的两份 payload。
- route-B 六组确认实验（附录表与正文四点摘要）：`docs/budget_tracking_v1/route_b_experiments_20260923/{protocol.md,results.md}` 与 `snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/`（各组 protocol、ledger、summary 与 `analysis/`）。合计 144 个训练单元、2,882 秒 GPU 墙钟。
- 同特征近邻（附录表）：`snn_cuda/runs/publication_v24/compare_efficiency/P1/`。
- 真实事件补充（附录两表与图 2）：`snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/`（协议哈希 `305189c6…`）。

图 1 与图 2 由上述冻结汇总文件重新绘制为矢量格式，数值与节点身份未改动；绘图使用 matplotlib 的 PDF 后端，字体类型设为 42（TrueType 嵌入）。

## 与中文稿的关系

中文稿（`../chinese_draft_v1/`）与本英文稿的科学内容一致，都保留全部证据限定。英文稿额外纳入 P1–P3 的冻结结果与 route-B 六组实验，因此表格数量多于中文稿。两份稿件都不改动任何原始实验记录；本目录不覆盖中文稿。

## 两阶段投稿计划

- 第一阶段：2026-09-25（AOE）投稿本稿，即"写作强化版"。它不依赖 route-B 的**新**结论就能自洽：route-B 结果只放在附录与一段摘要中，作为对既有结论的加强而非替代。
- 第二阶段：2026-11-05 起进入公开讨论期（11-05 至 11-18）。届时用 route-B 的结果准备一份 revision（投稿系统会给出与初稿的 pdfdiff），把温度插值、紧容量与新种子证据推到更显眼的位置。

## 明确的边界

- 本稿没有被上传到任何投稿系统，也没有收到同行评审意见。
- 作者信息尚未填写（当前为匿名占位），正式投稿前需由作者补全。
- 记忆方法相对 A 的预定同时区间仍未确认显著改善；残差扣除（H2 相对 CUM）的额外精度收益在本项目三次独立数据上都没有稳定方向。
- 随机配对对照只支持"方向选择在所测设置中是必需的"，不能写成优于强竞争方法。
- route-B 结果只支持以下有限表述：温度参数存在很宽的充分区间（τ 从 0.01 到 10 精度几乎不降，接近均匀采样才崩溃）；权重上限真正生效时可行性仍然保持，但"饱和时扣除更有用"的预登记预期未被支持；五个新种子上 CUM 相对 A 的区间排除零，而 H2 相对 CUM 第三次跨零；CIFAR-10 上排序反转，说明记忆优势依赖任务；放开单位与预算约束的参照高出约 2.9（MNIST）与 6.6（Fashion-MNIST）个百分点，但那是非配对的方向性参照。
- 权重上限在既有图像/事件运行中未生效；紧容量条件下的精度是 route-B 新测的，且未超过 20 轮训练的可达上限。
- `J` 计数的是写事件，不是时间、不是能耗、也不是硬件测量；本稿不作任何能效主张。
- 匿名代码包与 `main_en.tex` 并非逐字节同源：为了让数据加载器可移植，包内的 `snn_cuda/data.py` 删除了两行本机数据集路径（原文件与发布文件的两个 SHA256 都记在 `build_report.json` 与包内 `README.md` 里）。由于运行器在训练前校验冻结源码哈希，在发布副本上它会报 `source changed after protocol freeze: snn_cuda/data.py`；这是设计中的完整性闸门，恢复原文件即可通过。
