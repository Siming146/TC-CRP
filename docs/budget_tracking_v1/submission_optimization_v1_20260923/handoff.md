# P4 证据整合与写稿交接（submission_optimization_v1_20260923）

日期：2026-09-23（P3 执行后更新）。执行依据：根目录 `gpt_plan.md`（V2.6）§8。

## 一句话状态

P0（身份核对）、P1（已有预算曲线）、P2（权重容量审计）、P3（随机配对消融 RAND，含隔离实现、12 项合成 CPU 检查、协议冻结、10 个正式训练单元与 10 次终点测试）与 P4（交付）全部完成。RAND 结果：A 相对 RAND 在 MNIST 平均领先 76.554 pp、在 Fashion-MNIST 平均领先 66.62 pp，两项预定 Bonferroni 同时区间下界都远大于 0，也远大于 0.5 pp 解释阈值；独立产物审计通过，`problems` 为空。本阶段新增训练 10 次（全部在本轮批准的额度内）、新增验证评价 30 次、新增终点测试 10 次，没有额外的模型评价或尝试。

## 逐项状态

| 项目 | 状态 | 证据 | 缺失或停止原因 |
| --- | --- | --- | --- |
| P0 输入身份与复用清单 | complete | `inventory/input_audit.json`、`artifact_inventory.json`、`reuse_manifest.json`、`docs/inventory.md` | 无 |
| P1 已有验证预算曲线 | complete | 90 点全部重算一致；`existing_analysis/validation_budget_*.csv`、`paired_budget_differences.csv`、`adjacent_segment_slopes.csv`、两幅图、`docs/budget_curve_results.md` | 无 |
| P2 权重容量与成本审计 | complete | 99 个状态；`existing_analysis/weight_capacity.csv`、`cost_fields.csv`、一幅图、`docs/capacity_results.md` | 逐步轨迹字段缺失，只能给上界论证 |
| P3 实现与检查 | complete | `random_pair_control_core.py`、`run_random_pair_control_v1.py`、12 项检查通过、44 项冻结核心回归通过、`checks/summary.json` | 无 |
| P3 协议与批准 | complete | `random_control/protocol.json`（`d3eb3253a15d72ea…`）、`approval.json`（用户批准选项与资源数字，来源见 `approval_correction.json`） | 无 |
| P3 正式队列与测试 | complete | 10/10 单元达到 J = 12,748,800，30 条验证记录、10 条测试记录；`ledger.json`（198.95 秒 / 3600 秒）、`summary.json`、`artifact_audit.json`、`docs/random_control_results.md` | 无 |
| P4 交付 | complete | 本文件、`claim_updates.md`、`paper_edit_notes.md` | 无 |
| O1 / O2 | 保持关闭 | 计划默认关闭 | 无对应授权 |

## 新增训练与评价的精确次数

- 新增训练尝试：**10 次**（RAND × 2 个数据集 × 5 个种子），全部完成且达到固定终点，无失败重跑。
- 新增验证评价：**30 次**（每格三个固定预算点），全部在训练过程中完成。
- 新增终点测试评价：**10 次**（每格一次固定终点测试），全部在训练全部完成之后进行。
- GPU 使用：**1 个连续窗口，198.95 秒 / 3600 秒**，单张 RTX 4050。
- 只读核对：198 个冻结输入（两次）、90 个图像检查点、30 组图像测试预测、9 个事件终点、99 个权重状态、10 个 A 参考终点。

## 输入与输出哈希

- 冻结输入基准：`alignment_20260922/evidence_audit.json`，SHA256 `e5a1a2557a1e352c32a06eaa5c293c7b102b30ef38eb3b68a713e5878b585b15`。
- 开始核对（P0）：198 项全部一致（`inventory/input_audit.json`，前 16 位 `e05d726a9555fd1d`）。
- 第二次核对（P4 交付前）：198 项仍然全部一致（`checks/final_input_audit.json`，前 16 位 `2bf7a12f8d5af932`）。
- 第三次核对（P3 训练结束后）：198 项仍然全部一致（`checks/final_input_audit_after_p3.json`，前 16 位 `394018072fe5ab7f`）。
- P3 冻结协议：`random_control/protocol.json`，`d3eb3253a15d72ea…`；批准记录 `approval.json` `f70ff4b606169e94…`（修正后；修正说明 `approval_correction.json` `7dd0d063b480bd3e…`）；账本 `ledger.json` `3d3683e32219c9e3…`；预检 `preflight.json` `2d5be3496cc8c513…`；汇总 `summary.json` `10e47584bcc971cd…`；产物审计 `artifact_audit.json` `35f7479c91fdfa41…`；结果报告 `random_control_results.md` `f6541eb475e759e3…`。
- 本轮修正（不涉及任何实验数据）：批准记录改为如实标注“用户在结构化问答中选择的选项”；`status.json` 的 P3 条目补回检查计数与资源请求，P4 条目去掉过时的待批准标记并改为阶段总计（10 次训练、30 次验证、10 次测试、1 个 198.95 秒 GPU 窗口）；开发期间 P1/P2 六个 CSV 的删除重建事件记入 `rewrite_log`；`result.json` 的 `pair_rng_sha256` 语义（终点 RNG 状态哈希，非初始种子）已写明。详见 `status.json` 的 `record_corrections` 与 `rewrite_log`。
- 检查记录：`checks/summary.json`（`46bc3bd154bea53b…`）、`checks/pytest_random_control.xml`（12 项 0 失败）、`checks/pytest_frozen_core_regression.xml`（44 项 0 失败）。
- 其余主要结果文件与图的哈希见前一版清单，本阶段未改动它们。

（以上均为 SHA256 前 16 位十六进制；完整值可由文件重新计算。）

## 可以写进论文的结论

1. **移除按投票排序的坐标选择会使分类退化到接近随机水平。** 在相同投票、门控、单位动作、权重界与累计预算下，A 相对 RAND 的配对差为 MNIST 均值 +76.554 pp（同时区间 [72.654, 80.454] pp）、Fashion-MNIST 均值 +66.62 pp（同时区间 [57.375, 75.865] pp）。这支持"该选择机制在所测设置中承载主要学习信号"。
2. **已有验证预算曲线是描述性的，且相对次序并不稳定。** 记忆方法相对 A 的均值优势存在但收缩；H2 与 CUM 谁更高，在两个任务的最后预算点上方向相反。
3. **权重上限在本次实验中没有生效。** 99 个状态中没有任何坐标逼近 10^9；结合"每批每坐标至多 ±1"的不变量与终点记录的实际批次数（图像最大 5554、事件最大 66），可论证整轮运行不可能触界。
4. **论文的实验范围应写成"在整数、零和与有限单位修改预算下的学习"**；紧容量条件下的性能尚未评估。
5. **冻结输入身份不变。**

## 不能写的结论

- 不能把 RAND 结果写成"我们的方法优于强竞争方法"：RAND 是弱负控制，它把方向完全破坏，只能回答"方向选择有没有用"。
- 不能由 RAND 结果推出 H2 相对 CUM 的残差价值，或记忆机制的独立精度收益。
- 不能写"记忆方法相对 A 有统计显著改善"，也不能写"扣除无效"或"两者等效"：旧的六项预定同时区间结论不变，本阶段没有重算它们。
- 不能写"我们的方法在有容量压力时表现如何"：实验里没有容量压力。
- 不能把验证曲线与固定测试终点混排；不能用验证点替换主终点。
- 不能把"等 J"写成"等样本、等轮数或等计算成本"：RAND 的样本量恰好是 12 轮满额（637,200），比 A 大。
- 不能把"累计写入中被抵消的比例"说成浪费、有害动作或可省成本。
- 不能把运行时间（198.95 秒）与 A 的 729.15 秒相比得出"加速"结论。

## 交付给写稿的素材

- 两个任务的验证预算曲线（固定横轴为累计单位修改次数、五条种子细线、均值粗线、样本标准差误差带）与相邻区间斜率图。
- 每任务、每方法、每预算的均值与样本标准差；每种子在固定终点的配对差原值。
- 容量审计：每状态的权重规模、非零比例、分位数、与上限的比值、存储与记忆字节数，以及"快照未触界 / 上界证明全程不触界 / 缺少轨迹记录"三者的明确区分。
- A 与 RAND 的固定 J 测试面板（10 个种子的原值、均值、样本标准差、两项预定同时区间）；必须与原始三臂面板、事件面板、同特征近邻面板分开呈现，不能拼成一张表。

## 未决与下一步

- P3 已完成，无待批准项；O1（固定配额 k 后续开发）与 O2（紧权重边界压力实验）保持关闭，除非另有对应授权。
- 本阶段没有生成英文投稿稿，也没有覆盖中文稿或 PDF；写稿建议见 `paper_edit_notes.md`。
