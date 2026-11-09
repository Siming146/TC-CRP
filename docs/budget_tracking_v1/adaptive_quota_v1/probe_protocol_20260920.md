# 自适应配额试探阶段：事先锁定的范围

2026-09-20。用户对 [独立方案](../adaptive_quota_proposal_20260920.md) §11 的回复是「先批更小范围试探」并选择「只跑 S-H2-ada，对照复用」。本轮按该范围执行，**不是**原方案 §7 的 6 次 / 3600 秒。

## 1. 本轮目标

只回答三个可行性问题，不判定准确率门槛：

1. 自适应配额在**闭环**训练中的真实支出率（`kept_pairs / proposed_pairs`）是多少？CPU 侧的 0.766 是固定 `k` 轨迹上的同一步测量，闭环值可能不同。
2. 达到共同 `B` 需要多少批、多少轮？是否在既定 10 轮上限内。
3. 每批 `j*/k` 分布、被清零行数、零和与记账不变量在整段训练中是否持续成立。

## 2. 锁定范围

| 项目 | 内容 |
| --- | --- |
| 设备 | 本机 RTX 4050 单卡，开跑前 `gates()` 现场核实空闲且无外部队列进程 |
| 臂 | 仅 **S-H2-ada**（`ΔW = P_{≤k}(m)`，保留 `gap > Q` 的前缀） |
| 数据 | 现有 MNIST、Fashion-MNIST 缓存；划分/顺序与 `confirmation_v1` 完全相同 |
| 种子 | **仅 17**（原方案为 17/29/43） |
| 正式尝试 | **最多 2 次**（seed 17 × {mnist, fmnist}） |
| 总墙钟 | **最多 900 秒**，含冻结、单批 sanity、训练、验证、落盘与汇总 |
| 每次运行 | 固定共同 `B = 2·128·10·ceil(N_train/128)·3`，达到即停；最多 10 轮；检查点 `B/4`、`B/2`、`B` |
| 小检查 | 1 个训练批次的 sanity，比对引擎路径与 `apply_S_adaptive` 参考实现 |
| 单元检查 | `test_budget_tracking_*.py` 全部通过后才允许开跑 |

## 3. 与前序产物隔离

- 不改 `budget_tracking.py`、`budget_tracking_pilot.py`、`pairing.py`、任何既有 runner 与任何旧原始运行：它们都在已交付证据的 source manifest 里，改动会使哈希失效。
- 新代码：`snn_cuda/snn_cuda/budget_tracking_adaptive.py`、`snn_cuda/snn_cuda/experiments/run_budget_tracking_adaptive.py`、`snn_cuda/tests/test_budget_tracking_adaptive.py`；算子唯一来源是 `snn_cuda/tools/adaptive_quota_core.py`。
- 新产物只写入 `snn_cuda/runs/budget_tracking_v1/adaptive_quota_v1/` 与本目录。

## 4. 判定与停止

- 支出率、批数、轮数达标与否只作**可行性**结论：若 10 轮内未达 `B` 则记 `not_reached` 并报告实际 `J`，不续跑、不追加种子。
- **不评估准确率门槛**：本阶段单臂，没有本轮内的对照臂。任何准确率数字都只是顺带记录，不作判定，也不与 `confirmation_v1` 的 S-H2 做结论性比较。
- 试探结束后由用户决定是否扩到方案 §7 的 6 次 / 3600 秒，或先补无记忆对照。
- 不重用旧 12/18/6 次批准；不改 `k`、`Q`、记忆与扣除规则；不评估测试集。

## 5. 事先记录的局限

- 只有 1 个种子、2 个任务，不含种子间变异，不能用于任何优势或劣势结论。
- 对照臂（`confirmation_v1` 的 S-H2）本轮只做协议可比性核对，正式比较留到下一阶段。
- `j*/k` 的闭环值与 CPU 侧 0.766 不一定相同：闭环中 `V` 随 `W` 变化，这是本阶段要测的量之一。
