# TC-CRP 当前执行入口

- 开始任务前读取 `/home/fail/must.md`、本目录 `gpt_plan.md`（2026-09-16 V2.2）、`docs/novelty_audit_20260916.md` 与 `docs/publication_v22/NEXT.md`。§10 的 S0–S5 已执行；H2 已完成 20 轮开发与 10×100 确认（规则通过，未改主方法）。不要从更旧文档推导待办。
- 用户已选择 `raw_ttfs` → 无隐藏层零和整数守恒学习 → 得分 `argmax`。不要恢复旧严格输出 TTFS、隐藏层 v2 或双轨受体路线。
- V2 的 R0/R1/R2 与 2026-09-16 审计保持历史产物。publication_v22：S0 diagnostic-only；S2 H1 门槛通过并完成 10×100；H2 开发与确认均按锁定规则通过，主方法仍是 A；S5 方法论文仍不足。
- 新产物已在 docs/publication_v22/ 与 snn_cuda/runs/publication_v22/。不得覆盖 `snn_cuda/runs/novelty_v2/`。改主方法、新数据、扩预算须先交方案。
- 不将监督方向同源写成整算法等价；H1 精度高于 A 不能包装成新算法；H2 相对 A 的确认通过不能自动写成已替换主方法。
- 旧 P0–P6、T0–T10 均已失效；`docs/archive/gpt_plan_2026-09-14_superseded.md` 仅供历史引用，禁止作为执行清单。
- README、insight.md、tc_crp.md 及历史论文存在过时身份表述；执行方向以当前用户指令及 V2 为准，事实必须核对代码和原始记录。
- 保留用户未提交修改与旧结果。新阶段产物使用 V2 指定路径，不能覆盖历史运行。不得受远程其他分支影响。
