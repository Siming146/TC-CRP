# BT1 检查记录（确定性 CPU，全部通过）

运行时间：2026-09-18 13:56:46（耗时 34.5 s）；环境：Python 3.8.5 / PyTorch 2.4.1+cu121 / Linux WSL2；**device=cpu，未使用 GPU**。
原始输出：`snn_cuda/runs/budget_tracking_v1/checks/checks.json`。
复现命令：

```
cd /home/fail/tc_crp/snn_cuda && python -m snn_cuda.experiments.run_budget_tracking_v1 --mode checks
```

源码哈希（`source_manifest`，本次运行实际使用）：

```
c70663080482ce3c5e8e3e9bc6e3fa099d4aa7b10952a3edbcb03b16f81532c8  snn_cuda/snn_cuda/budget_tracking.py
3a9743455ed508e9f270b2ad33b3dc683400cacc4c0b975593923024293a75ff  snn_cuda/snn_cuda/experiments/run_budget_tracking_v1.py
5c8ea1e3d5dd4380831bcdca2b6e299d84bb307e830287def5ed3c9c3571aa59  snn_cuda/snn_cuda/pairing.py
42515cbf6ab9657cfb976c29183b9c6227d48e9ea920e3e0ca6415469e9f677e  snn_cuda/snn_cuda/experiments/run_publication_v22.py
```

## 逐项结果

| # | 检查 | 内容 | 结果 |
| --- | --- | --- | --- |
| 1 | `small_domain` | d∈{2,4,6}、全部合法 k、各 400 个**零和**随机需求：`Σq=0`、`‖q‖_∞≤Q`、`‖q‖_1≤2kQ`、单步精确记账、固定配额动作最优性（与精确枚举的 `max_a q·a` 比较） | **通过**：全部违规计数为 0（`sum_q/sup_q/l1_q/not_optimal/identity/tie_arbitrary` 均 0） |
| 2 | `convex_hull_gale` | `C_k` 的整格点正负两部可由 ≤k 个单位对分解（`k≤d/2` 时 `Σz⁺≤k`） | **通过**：d=4, k=1: 13 点；k=2: 19 点；`max_units_used ≤ k`，超限 0，质量不匹配 0 |
| 3 | `convex_hull_membership` | `C_k` 的 1/2 格点落在 `conv(A_k)` 内：用**精确有理数** Hall–Gale 可行性判定（等价于运输多面体存在性），不可行时给出 `(I,J)` 反例证书 | **通过**：d=4,6 全部 k，候选点数 55/85/271/1551/1751，`n_not_representable = 0`，无证书 |
| 4 | `calibration` | d=784、k=128、2000 个零和需求：q 的符号、行和、`L∞/L1` 限制、逐坐标舍入误差、是否落在 `C_k`；零需求；位宽 | **通过**：全部违规 0；`max_round_err = 8.5e-6 < 1/Q = 1.526e-5`；`U=0 ⇒ q=0`；`Q·k·|U|_max` 需 53 bit（int64 余量 10 bit） |
| 5 | `tracking` | 64 步 S-H2：恒等式 `R_n = Σq − Q·(W_n − W_0)`（**按实际执行量**）、`‖r_n‖ ≤ sqrt(Σ(2k−‖z_t‖²)) ≤ sqrt(2kn)` | **通过**：`max_identity_violation = 0`；`‖r‖=2.20 ≤ 紧界 20.64 ≤ 退化界 22.63`（比值 0.106，说明 `sqrt(2kn)` 明显松） |
| 6 | `hand_example` | 方案 §4 命题 4 的 d=4/k=1 手算例（共享外生 V） | **通过**：S-CUM 的 `W_n=(n,0,0,−n)`；S-H2 在 {0,3} 与 {1,2} 间交替（逐步动作已记录） |
| 7 | `h2_interface_identity` | 把记忆预置为 `U`（等价于标定恒等、Q=1）后，S-H2 路径与原 `apply_H2` 逐步相同 | **通过**：32 步，`n_W_diff = n_mem_diff = 0`。（附注：真实投票下 `D = max(kM,m) >> 1`，`q` 与 `U` **按设计不同**，本项只证接口一致，**不得**读成 S-H2 = H2） |
| 8 | `drop_then_subtract_actual` | 丢对情形：恒等式是否只在扣实际执行量时成立；扣拟议量是否被检出 | **通过**：`plus_saturated` 场景丢 1 对、执行 1 对、`ΔW` 行和为 0、恒等式成立；扣拟议量时恒等式**被检出失败** |
| 9 | `segmented_commit` | 整批一次提交 vs 按行分段提交（**标定只做一次**）：批末 W 与记忆逐位一致 | **通过**（S-CUM 与 S-H2 均一致，行和守恒） |
| 10 | `resume` | 保存 → 恢复 → 续跑，与不中断路径一致（含累计需求）；并覆盖行内分段 | **通过**（W / 记忆 / 累计需求 / 行内分段四项全一致） |
| 11 | `no_test_data` | 静态检查候选算子模块不含测试数据通道 | **通过**：`Xte/yte/test_acc/test_loader/compute_test` 均未出现 |
| 12 | `edge_cases` | U=0、稀疏尖峰、重尾、非活跃行、权重边界丢对（部分执行）、位宽 | **通过**：全部为真；`bits_needed_QkUmax = 48` |

## 检查过程中修正的问题（记录在案，避免下一位执行者重复踩坑）

| 编号 | 问题 | 性质 | 处理 |
| --- | --- | --- | --- |
| F1 | 早期用例用**非零和**的随机 U 检验 `Σq=0`，必然失败 | 检查口径错误（`calibrate_q` 的值域是 `h1_update_from_V` 的零和输出） | 用例改用零和 U；并在文档中写明值域前提 |
| F2 | 恒等式比对误用 `P_k` 的**提议量**当真值（应比对**实际执行量**） | 检查口径错误 | 改为按实际 `ΔW` 比对；并新增 #8 专门检验"扣拟议量会被检出" |
| F3 | 段提交一致性检查按行重算 `U` 与 `q`，改变了标定尺度 `D`，导致"分段 ≠ 整批" | 检查口径错误（实现并未要求行级标定） | 改为「标定一次、分段执行」；并新增 `_apply_S_rows` |
| F4 | 「提议 vs 执行」计数用 `int32` 张量与 `1e18` 比较，**溢出**导致参考实现返回空集 | 真实实现缺陷（诊断量错误） | 参考行改用 `torch.zeros_like` + `int32` 上界；`budget_tracking.apply_S` 增加 `n_pairs_proposed_free` 字段 |
| F5 | 恒等式的通用形式应为 `R = Σq − Q·(W − W_0)`；`W_0=0` 时才退化为 `R = Σq − Q·W` | 推导口径 | 已在检查与 `theory_review.md` 中写明 |
| F6 | 边界丢对用例把权重设成 `±10^9`（恰在界外），造成 `int32` 增量溢出与"从非零初值开始"的混乱 | 用例构造错误 | 改用 `B=5` 的小界构造饱和，在 `int64` 安全范围内触发丢对 |
| F7 | 嵌套检查的聚合判据名不一致（`pass` vs `all_pass`），导致顶层 `all_pass` 误报失败 | 报告层缺陷 | 统一为二者同时写出 |

## 结论与关卡

**BT1 全部 12 项通过**，实现语义与公式一致：标定满足 `Σq=0`、`L∞/L1` 界与 `<1/Q` 舍入误差；S-H2 精确记账成立；无边界时固定配额动作达到枚举最优；边界丢对时恒等式只在扣实际执行量下成立；分段提交与断点恢复逐位一致；候选模块不接触测试数据。

**未通过则不得进入 BT2** —— 本项已满足，BT2 已完成（见 `mechanism_checks.md`）。

**不是本检查能证明的**：任务学习效果、优越性、收敛性。这些都不在 BT1 的范围内，BT1 只证明"实现 = 公式"。
