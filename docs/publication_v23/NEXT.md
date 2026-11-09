# publication_v23 当前交接

> **[2026-09-19 根计划更新]** Q0–Q4 是已结束的历史阶段；原 V2.3 根计划已归档。V2.4 外部对比已结束，BT3 已按独立批准完成 12/12，BT0–BT4 已交付；见 `../budget_tracking_v1/NEXT.md`。现行根计划 V2.5 §10 的已有检查点分析与复验方案已交付，新方案已并入根计划 §10，用户已批准 18 次/单卡 2 小时，C3 已完成 18/18、54 点复核，主/反馈门槛失败，停止自动扩量；当前见 BT NEXT，不重复启动。以下 2026-09-17 的运行记录仅为历史，不是当前后台存活证明；不重开旧阶段训练。

> **[2026-09-17 新阶段]** V2.3 的 Q0–Q4 已收口；用户另批准了一个**独立新阶段**：准确率 × 训练时间的外部对比重做，执行计划见 [`compare_efficiency/PLAN.md`](compare_efficiency/PLAN.md)，既有对比失效的证据见 [`compare_efficiency/diagnosis_existing.md`](compare_efficiency/diagnosis_existing.md)。该阶段的产物写入 `docs/publication_v23/compare_efficiency/` 与 `snn_cuda/runs/publication_v23/compare_efficiency/`，**不改变**下列 V2.3 结论与主方法 A 的身份。

> **Phase 1–4 已按 §10 批准启动（2026-09-17）**：ETTFS/SLTT/OTTT 已克隆；DVS 官方 Box 404；后续产物写 `docs/publication_v24/` 与 `snn_cuda/runs/publication_v24/`。P1+P2 后台脚本 `run_p1p2.sh` 正在跑。Phase 0 仍留在本目录。

历史阶段更新：2026-09-17。当时执行计划为 V2.3 Q0–Q4（已按关卡跑完）；全文见 `../archive/gpt_plan_2026-09-17_v2_3_superseded.md`。当前跨阶段入口为根计划 V2.5。

- **本轮完成**：Q0 定向调研与复用核对；Q1 协议、检查、32 批共享投票诊断；Q2 排错 1 + CUM 开发 4；门槛失败，Q3 跳过；Q4 贡献判断。
- **已有阶段**：V2 70 份对照及审计；V2.2 S0–S5、H1 诊断、H2 两任务 × 五种子 × 100 轮确认（未覆盖）。
- **已有结果（本轮新）**：共享 \(V\) 上 H2 与 CUM 从第 1 步起坐标分叉，恒等式成立。20 轮验证 H2−CUM 平均绝对差 < 0.0003，种子异号。CUM 与 H2 相对 A 的验证提升仍接近。门槛未通过。
- **用户确认**：借鉴与本计划内残差/累计消融不自动越界；不能把前人结论直接当创新。
- **新阶段状态**：Q0–Q4 清单完成。本轮新增训练 5（smoke 1 + pilot 4），确认 0，失败 0。调研已做。
- **证据路径**：`docs/publication_v23/` 下 related_work.md、comparison.csv、reuse_manifest.json、decision.md、protocol.md、mechanism_checks.md、pilot.md、confirmation.md、evidence_matrix.md、readiness.md、paper_outline.md；运行在 `snn_cuda/runs/publication_v23/`。
- **预算**：排错 1/3；开发新训 4 格（H2 4 格 reused，合计占用 8/12）；确认 0/20。
- **下一步**：无本计划内训练。若继续，须另交方案（例如专门的等效检验、新任务或改主方法）。不要把旧「采用 H2 或停止扩量」当现行二选一；现行科学判断是停止扩量、主方法保持 A。
- **需用户判断**：改默认主方法、新数据、扩预算或投稿。当前建议都不做。
- **已知限制**：独立新任务和规范成本未做；H1 只是诊断对照，未证明为上界；同转移次数不等于同总成本；20 轮未达门槛不能外推 100 轮等价。
