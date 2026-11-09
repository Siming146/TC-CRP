# BT1 实现说明：隔离候选算子与冻结协议草案

日期：2026-09-18。对应 `gpt_plan.md` V2.5 §4（BT1）与 §6（BT3 开跑前批准门）。

## 1. 文件与隔离

| 文件 | 角色 | 是否新增 |
| --- | --- | --- |
| `snn_cuda/snn_cuda/budget_tracking.py` | 候选算子（标定 + S-A/S-CUM/S-H2） | **新增** |
| `snn_cuda/snn_cuda/experiments/run_budget_tracking_v1.py` | BT1 确定性 CPU 检查 | **新增** |
| `snn_cuda/snn_cuda/experiments/run_budget_tracking_v2_frozen.py` | BT2 冻结投票重放 | **新增** |
| `snn_cuda/snn_cuda/pairing.py` | 只读复用 `topk_pairs` / `apply_pairs` | 未修改 |
| `snn_cuda/snn_cuda/experiments/run_publication_v22.py` | 只读复用 `apply_A`/`apply_H2`/`h1_update_from_V`/`empty_budget` | 未修改 |
| `run_publication_v23.py`、V2.4 入口（`run_accuracy_efficiency.py`） | 未触碰 | 未修改 |

源码快照（sha256，2026-09-18 最终修订后；与 `checks.json` 的 `source_manifest` 一致）：

```
c70663080482ce3c5e8e3e9bc6e3fa099d4aa7b10952a3edbcb03b16f81532c8  snn_cuda/snn_cuda/budget_tracking.py
3a9743455ed508e9f270b2ad33b3dc683400cacc4c0b975593923024293a75ff  snn_cuda/snn_cuda/experiments/run_budget_tracking_v1.py
619de90cca0812113ccd436775c75b34cfc7c7408daec977d12855f30f4f520e  snn_cuda/snn_cuda/experiments/run_budget_tracking_v2_frozen.py
5c8ea1e3d5dd4380831bcdca2b6e299d84bb307e830287def5ed3c9c3571aa59  snn_cuda/snn_cuda/pairing.py
42515cbf6ab9657cfb976c29183b9c6227d48e9ea920e3e0ca6415469e9f677e  snn_cuda/snn_cuda/experiments/run_publication_v22.py
```

**只读复用而非复制**：`pairing.topk_pairs` / `apply_pairs` 与 `run_publication_v22` 的四个函数被直接 import，保证候选与主方法使用**同一套排序与越界语义**；本阶段没有修改这些共享函数的任何一行（V2.4 队列仍可安全导入）。

## 2. 算子定义（逐行、每批）

`budget_tracking.calibrate_q(U, k, Q=2^16)`：

```
m = Σ_j max(U_j, 0)            # = ‖U‖₁/2
M = max_j |U_j|
D = max(k·M, m)
n_j = Q·k·|U_j|;  b_j = n_j div D;  r_j = n_j mod D
h   = (Q·k·m) div D
正侧：把 h − Σ_{U_j>0} b_j 个 1 补给余数最大的坐标（余数并列取小下标）
负侧：同理
q   = ±(b_j + 补位)            # 恢复符号
U = 0 ⇒ q = 0（不计算零分母）
```

全部为 int64 整数运算，**不经过浮点**。位宽：`Q·k·|U| ≤ 2^16 · 128 · 10^9 ≈ 2^42`，距 int64 上界还有 21 bit 余量（BT1 `edge_cases` 记录）。

三臂更新（`apply_S(method, W, mem, V, k, bound, Q)`，只对 `V≠0` 的行行动）：

| 方法 | 记忆与执行 |
| --- | --- |
| `S-A` | `ΔW = P_k(q)`，无记忆（仅排序诊断） |
| `S-CUM` | `C ← C + q`；`ΔW = P_k(C)`；**不**扣除 |
| `S-H2` | `R ← R + q`；`ΔW = P_k(R)`；`W ← W + ΔW`；**`R ← R − Q·ΔW`（实际执行量）**；精确记账为 `R = Σq − Q·(W − W_0)`（`W_0=0` 时退化为 `R = Σq − Q·W`） |

`P_k` 固定为 `pairing.topk_pairs`：稳定降序、前 k/后 k、`plus != minus` 过滤、逐对越界丢弃。

## 3. BT3 冻结协议草案（`protocol.json` 内容，待批准后写入）

```json
{
  "protocol_version": "budget_tracking_v1-BT3-draft1",
  "plan": "gpt_plan.md-2026-09-18-V2.5",
  "identity": {"feature": "raw_ttfs", "hidden": false, "decision": "unique_argmax_ties_wrong"},
  "fixed": {"d": 784, "classes": 10, "batch": 128, "k": 128, "margin": 1,
            "bound": 1000000000, "Q": 65536, "dtype_W": "int32",
            "dtype_memory": "int64", "init": "zero"},
  "arms": ["H2", "S-CUM", "S-H2"],
  "datasets": ["mnist", "fmnist"],
  "seeds": [2026, 1],
  "epochs_max": 10,
  "budget": {"formula": "B = 2*k*C*ceil(N_train/128)*3",
             "unit": "successful_unit_modifications (J = sum ||dW||_1 = 2 * successful_pairs)",
             "checkpoints": ["B/4", "B/2", "B"],
             "note": "N_train read from the actual split; checkpoints rounded down to even"},
  "commit": {"granularity": "complete pair",
             "order": "rows ascending, pairs in deterministic order",
             "resume_state": ["sample_cursor", "perm_rng_state", "batch_vote_frozen",
                              "row_cursor", "pending_pair_cursor", "W", "memory"]},
  "primary_metric": "validation accuracy at B (not best-epoch)",
  "secondary_metrics": ["validation accuracy at B/4, B/2", "hinge/margin on fixed train probe",
                        "actual J", "samples seen", "batches seen", "active rows",
                        "row-sum max abs", "weight range", "memory L1", "extra state bytes",
                        "wall-clock split: encode/train/val/diagnostics/IO"],
  "accounting": {"MUST_report": ["demand/capacity ratio ||sum q||_1/(2*k*Q*n_active_steps)",
                                 "||U||_1/(2k)", "dropped pairs", "bound hits",
                                 "rounding-induced rank changes vs V"]},
  "stopping": {"B_reached": "stop at B (no further pairs in that batch)",
               "not_reached_within_10_epochs": "report not_reached with actual J",
               "wallclock_cap": "save at next safe pair boundary and stop"},
  "test_isolation": {"test_accuracy": "NOT computed during development",
                     "test_features": "must not enter training or model selection",
                     "check": "CallCounter + actual call path inspection"},
  "gate": {"S-H2 - H2 at B": "both seeds positive on >=1 dataset, mean >= 0.005",
           "other dataset": "mean >= -0.005",
           "note": "resource-allocation rule, not significance; 2 seeds cannot support general claims"},
  "forbidden": ["new datasets", "Q/k/lr sweeps", "extra seeds", "extra baselines",
                "100-epoch confirmation", "tuning on test"],
  "source_hashes": {"budget_tracking.py": "d2787dfb...", "pairing.py": "5c8ea1e3..."}
}
```

预算点示例（`N_train = 60000`，即现行划分）：`n_b = 469`、`B = 3 601 920` 单位修改、检查点 `900 480 / 1 800 960 / 3 601 920`。若实际训练划分的 `N_train` 不同，按公式重算并记录，**不得**沿用本示例。

## 4. 与既有 runner 的接口差异（避免误用）

| 项 | 既有 `run_publication_v22/v23` | 本阶段 |
| --- | --- | --- |
| 记忆单位 | H2 存 `U`（int64，量级 10⁷） | S-H2/S-CUM 存 `q = Qz*`（量级 10⁵–10⁶ per element） |
| 扣除量 | `ΔW` | `Q·ΔW` |
| 追踪量 | `ΣU − W` | `(Σq)/Q − W` |
| 运行目录 | `runs/publication_v22|v23` | `runs/budget_tracking_v1` |
| 方法标识 | A/H1/H2/CUM | A/H2/CUM（历史）+ S-A/S-CUM/S-H2（本阶段候选） |

**不得**把 S-H2 当作"原 H2 加了标定"直接继承 H2 的实验结论：输入归一化改变了跨批需求，因此使用新 ID 与新运行记录（与方案 §3.3 一致）。
