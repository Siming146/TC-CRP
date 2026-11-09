# 论文稿交接（2026-09-22）

> **已失效的历史交接：** 用户随后要求“先做重要的对齐工作，论文草稿先删除”。当前草稿、重复备份及 paper_build 已删除，以下路径与构建命令不再有效，不据此恢复草稿。仅保留此交接作为历史记录；当前入口为 [算法—保证—证据对齐](budget_tracking_v1/alignment_contract_20260922.md)。本记录的“已统一”不能作为方法、统计或排版已验收的证明。

## 交付物

**中文稿**：`docs/paper_draft_v0_1_20260921.md`（6 节 + 附录 A–D + 参考文献 35 条）
**中文 PDF**：`paper_build/main_zh.pdf`（16 页，0 个硬错误、0 个未定义命令）
**构建脚本**：`paper_build/build_zh.sh`（读中文稿 → LaTeX → PDF；只写 `paper_build/`，不覆盖 `iclr_paper/` 的旧 STA-HTSL 稿）

重编命令：

```bash
wsl -d Ubuntu-20.04 -- env PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/home/fail/.local/bin bash /mnt/d/works/tc_crp/paper_build/build_zh.sh
```

本机 Windows 侧无 TeX 工具链（无 pandoc/xelatex/MiKTeX）；仓库自带的 `tectonic.exe` 因无法联网取宏包而不可用。可用链路在 WSL 内：`/usr/bin/xelatex`、`/home/fail/.local/bin/pandoc`、`/usr/bin/bibtex`。

## 本轮完成的工作

**第一，摘要按用户定稿版本替换，并据此统一全文文风**（2026-09-22）。摘要采用 TC-CRP 框架叙事，实验范围限定为 MNIST 与 Fashion-MNIST；全文（§1–§6 与附录说明文字）按该摘要的文风改写：书面化、凝练，以“陈述—条件—边界”层级组织，去除口语化表达，并完整保留全部数据、公式与引用编号。

**第二，补齐第 5 节实验**：主表为原始三臂（A/CUM/H2），含等修改量确认（两图像，J=12,748,800，五种子，Bonferroni 同时区间）与真实 DVS128 Gesture 事件（J=168,960，三种子，描述性区间，含 ridge 诊断与预算修订披露）；§5.4 机制证据区分已证与假设；§5.5 外部参考标注四种判决口径、不作排名，并说明 STiDi-BP 复现失败。

**第三，补齐第 6 节**：三句结论、限制（生物动机是建模选择、J 是历史写入次数、同 J 不等于同成本、事件精度有限、测试集历史已用）、四条开放问题。

**第四，按 Codex 收尾审阅更正四处过强表述**：降噪与"扣除被淹没"降为解释假设（§1.4）；§3.6 补行动门（V 非零）与两个反例；§4 记忆恒等式改用核心三臂的 U，新增机器算术前提，明确跟踪界不能迁移到核心两臂。

**第五，补齐附录与参考文献**：命题证明、配对算子伪代码、检查清单（44 项测试）、数字→JSON 路径对照表、35 条参考文献（不引未核实的页码）。

**第六，动机数字来源可回溯**：需求/容量比 3.3×10⁶ 由冻结序列 `aggr.H2.u_l1 = 2.72×10¹¹` ÷ 319 活跃行步 ÷ 256 直接算出。

## 已回退（用户要求）

用户明确只要中文稿，因此**英文稿、英文 PDF 与英文构建脚本已删除**：`docs/paper_draft_en_v1_20260922.md`、`paper_build/main_en.pdf`、`paper_build/build_en.sh` 及其 LaTeX 中间产物。

**旧 `iclr_paper/` 目录已按用户要求删除（2026-09-22）**，共 13 个文件：STA-HTSL 中文草稿（`paper_zh.md`、`abstract_zh.tex`、`body_zh.tex`、`body_zh_src.md`、`main_zh.tex`、`main_zh.pdf`）、`build.sh`、`README.md`、`references.bib`，以及 4 个样式文件。删除前已逐文件记录 SHA-256 前缀。

**更正（2026-09-22）**：该目录的 13 个文件**均被 git 跟踪**（`docs/README.md` 中“工作树未跟踪”的描述有误，不可采信）。当前删除仅为工作树状态、尚未提交，因此可用 `git restore iclr_paper/` **完整恢复**。必要样式仍保留于 `iclr2027/`；`README.md` 与 `docs/README.md` 的指向已同步。

## 已知未完成 / 待用户裁决

1. ~~摘要正文一致性~~ **已解决**（2026-09-22）：摘要改为“在包含事件与图像等典型数据集、采用首脉冲时刻（TTFS）编码的实验中”，不再列出具体数据集名，与正文含真实事件实验一致。
2. ~~摘要中的一处重复句~~ **已由用户修正**（2026-09-22）：定稿摘要已删除重复的“常规训练方式难以应用在具体的类脑学习中”。
3. **摘要措辞与正文统计边界的张力**：摘要写"引入记忆显著优于无记忆规则"，而正文 §5.2 的同时区间下界均未排除零（CUM−A 为 +0.342，区间 [−0.340, +1.024]）。摘要为作者定稿、未擅自改动；若审稿人对照 §5.2，此处需要一句限定或改用"平均更优"。
4. **标题**：现标题为"零和整数单位修改预算下的学习信号可执行性"，摘要以 TC-CRP 框架命名；是否在标题中体现 TC-CRP 待定。
5. **正文页数**：LaTeX 中未插 `\appendix`，附录目前计入正文页数；如需符合 ICLR 页数限制，应加 `\appendix` 或压缩正文。

## 证据入口

- 等修改量确认：`snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/`（`summary.json`、`primary_contrasts.png`、`artifact_audit.json`）
- 真实事件：`snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/`（`summary.json`、`fixed_endpoint.png/.pdf`）
- 核心定义与命题：`docs/budget_tracking_v1/core_freeze_v1_20260922.md`
- 投稿边界审阅（Codex）：`docs/budget_tracking_v1/submission_scope_review_20260922.md`
- 判决口径与对比现状：`docs/baseline_comparison_status_20260921.md`、`docs/strict_ttfs_gap_analysis_20260921.md`
