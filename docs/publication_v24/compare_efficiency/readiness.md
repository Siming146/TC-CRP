# 就绪判断（publication_v24）

日期：2026-09-19。P1 31 份、P2 14 份原始 JSON 已齐，准确率–时间图已按 P1/P2 重画（不含通路测试）。**主方法仍为 A。贡献未升级为“可替换主方法”或“已优于 2020+ 深度脉冲方法”。**

## 已核实

- 对比入口跑的是现行 A / H2 / CUM（量化首达时刻、无隐藏层、零和整数对、唯一最大 argmax）。旧的隐藏层 + 严格输出 TTFS 路径未使用。
- 同特征五方法在同一 `dataset/seed` 上 `feat_sha` 与 `split_hash` 一致。
- 效率数字全部来自本机 RTX 4050 Laptop 墙钟；表中没有论文报告时间。
- 判决口径分列：唯一最大 argmax 一张表；TET（发放率）与 ETTFS（严格 TTFS）另表，并标 `not_matched`。
- P2 名义 60 分钟、轮末停止。TET 两格端到端约 93.3 与 93.8 分钟；预算内检查点与终点分开写。见 [时间预算核对](time_budget_audit_20260918.md)。
- 开发期测试集调用计数为 0；`selected_test_acc` 为空。
- 裁剪已发生：TET 的 P1 只留 MNIST seed 2026；ETTFS 不进 P1；OTTT / SLTT 未改编进表；DVS128 Gesture 未下载；STiDi-BP 不进主表。

## 猜想（尚未被本阶段证明）

- H2 的小幅验证增益能否在锁定规则下稳定到可以讨论换主方法：需要另批确认，本阶段禁止据此改 A。
- CUM 与 H2 接近，是否说明扣除步骤对精度贡献很小：轨迹不同，本阶段没有等价性或无效性证明。
- 若把 TET 改成严格按秒截断、或把官方 ETTFS 时间解码换成更快实现，Pareto 位置会如何移动：未做。

## 未做 / 不能声称

- 完整测试集成绩。
- KMNIST、CIFAR、事件相机、Transformer 类脉冲网络。
- OTTT / SLTT 的正式 MNIST 成绩。
- 多种子的 TET P1、ETTFS P1。
- 能耗、芯片、与论文报告时间的对比。
- 把 Pareto 位置写成受控消融（单层整数线性 vs 数百万参数卷积脉冲网，架构不同）。
- 零和浮点线性是“无约束天花板”：当前实现每行减去行均值，JSON 里的 ceiling 标记不是上界证明。

## 对后续工作的交接

GPU 训练队列已结束，本执行者不再安排该对比的后台作业。BT3 仍须独立预算与空档预检，见 `docs/budget_tracking_v1/bt3_preparation.md` 与 `snn_cuda/runs/budget_tracking_v1/v24_release.json`。
