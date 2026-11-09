# 文档目录

结构以仓库根目录 `README.md` 为准。主线数字以 `experiment_result.md` 为准。全时步数字以 `spike_rt/docs/results.md` 为准。CUDA 全时步数字以 `snn_cuda/docs/results.md` 为准。

## 现行

| 文档 | 管什么 |
|---|---|
| `gpt_plan.md` | 现行计划 V2（2026-09-15） |
| `docs/novelty_review_v2.md` | R0 创新竞争力调研与关卡（conditional-go） |
| `docs/novelty_evidence_v2.md` | R4 证据矩阵（A–F / N1 短周期对照） |
| `README.md` | 仓库地图、方法边界、验证与运行入口 |
| `chapter_1.md`–`chapter_4.md` | 主线方法规范 |
| `chapter_5.md` | 生物启发 / 硬件主张的成立边界 |
| `insight.md` | 任务身份、与已有工作的相似/差异、真正立得住脚的创新点与证据边界（v1.0，已覆盖旧 `insight3.md` 的对外主张） |
| `baseline.md` | 已有工作对比清单：按类别逐条给出相似点、差异点、对比可用性与威胁等级 |
| `tc_crp.md` | 第五代机制 TC-CRP 的方案参考书（守恒受体池 + 时间竞争学习，TTFS） |
| `experiment_plan.md` | 主线预注册 v3.0（§1–§21 锁定；结果不在本文件维护） |
| `experiment_result.md` | 主线实验报告 |
| `docs/evidence_status.md` | 主线主张–证据矩阵 |
| `spike_rt/experiment_plan.md` | 全时步线独立预注册 |
| `spike_rt/docs/design.md` | 全时步线设计契约 |
| `spike_rt/docs/results.md` | 全时步线实验报告 |
| `snn_cuda/README.md` | CUDA 全时步线的用法与目录说明 |
| `snn_cuda/docs/design.md` | CUDA 全时步线设计（内核划分、学习规则落地、数值边界） |
| `snn_cuda/docs/results.md` | CUDA 全时步线实验报告 |
| `snn_cuda/docs/diagnosis.md` | MNIST 学不动的逐项诊断与修复记录（H1–H6 取证、F1–F6 改进） |
| `fast_mech/docs/preregistration*.md` | 机制承重实验的预注册 |
| `iclr2027/` | ICLR 2027 模板与样式；旧 `iclr_paper/`（STA-HTSL 中文草稿）已于 2026-09-22 按用户要求删除 |

## 文献与诊断

| 文档 | 管什么 |
|---|---|
| `research.md` / `search.md` | 文献调研 |
| `docs/user_requirements.md` | 约束；「不改 `iclr2027/`」针对官方模板 |
| `docs/rq6_shd_output_zero_analysis.md` | 主线 SHD 静默死锁的机制分析 |

仓库中没有可运行的 `time_ttfs/` 或 `time_ttfs_glm/`；`iclr2027/hts_paper.tex` 已删除。旧浮点结果文档已移除，不要再引用。
