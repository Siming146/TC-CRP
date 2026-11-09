# publication_v24 当前交接

> **2026-09-19 02:08 队列结束**：P1 31 份、P2 14 份 JSON 已齐；`p1p2.log` 记录 02:08:05 P2 done、02:08:07 plot done。最终报告已按原始记录重写：[results.md](compare_efficiency/results.md)、[readiness.md](compare_efficiency/readiness.md)。图与汇总：`snn_cuda/runs/publication_v24/compare_efficiency/accuracy_vs_time.png`、`summary_p1p2.csv`。本执行者不再安排该对比的 GPU 作业。BT3 空档交接：`snn_cuda/runs/budget_tracking_v1/v24_release.json`。

> **2026-09-18 16:16–16:19 接续（过时）**：当时的阶段性汇总仍见 [partial_summary_20260918.md](compare_efficiency/partial_summary_20260918.md)，只作历史快照。

> **2026-09-18 导航补充**：根计划 V2.5 的 BT0–BT4 是独立模型优化线，不替代本阶段外部对比。BT3 不得与本阶段效率测量并发；本阶段现已结束。

> 创建：2026-09-17。用户批准 `PLAN.md` §10 四项之后，准确率 × 训练时间产物写到本目录与 `snn_cuda/runs/publication_v24/`。
> Phase 0 仍留在 `docs/publication_v23/compare_efficiency/`。

- **本阶段任务**：Phase 1–4 已执行完毕：官方代码 smoke → P1 等轮数 \(N=20\) → P2 等墙钟 60 分钟（名义预算、轮末停止）→ Pareto 与报告。
- **主方法仍为 A**。不覆盖 `novelty_v2/`、`publication_v22/`、既有 `runs/compare/`。
- **判决口径**：同 `docs/publication_v23/compare_efficiency/protocol.md`。跨口径只进 Pareto，标 `not_matched`。
- **证据路径**：`docs/publication_v24/compare_efficiency/` 与 `snn_cuda/runs/publication_v24/compare_efficiency/`。
