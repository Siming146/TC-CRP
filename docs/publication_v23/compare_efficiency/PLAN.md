# 准确率 × 训练时间 对比实验计划（重做，替换既有失效对比）

> 版本：v1.0 / 2026-09-17。状态：**用户已批准的待执行计划**，尚未执行任何训练。
> 本文是给**执行 AI** 的自包含交接文档；执行者不需要读对话记录，但必须先读本文 §12 的必读清单。
> 新产物只写入 `docs/publication_v23/compare_efficiency/` 与 `snn_cuda/runs/publication_v23/compare_efficiency/`。

---

## 0. 为什么重做：既有对比已失效（先看证据）

用户要的两件事——**准确率**与**效率（训练时间）**——在仓库里**都没有可用的对比数据**：

| 事实 | 证据位置 |
|---|---|
| 对比表里的"TC-CRP"是**旧身份**（隐藏层 + 严格 TTFS + 受体池）：MNIST 0.6368，而现行 A 是 0.8878、H2 是 0.8948 | `snn_cuda/runs/compare/tccrp/mnist/seed_2026.json` |
| TC-CRP 对比产物**无 `elapsed_seconds`**（`note`: "复用已有全量结果，不重占 GPU"）→ **训练时间轴为空** | 同上 |
| **STiDi-BP 复现失败**：本地 MNIST 0.3982 vs 原文 99.2%；F-MNIST 0.1432 vs 92.8%；CIFAR 0.1159 | `snn_cuda/docs/results.md` §8.4 自承"原文 99.2% / 92.8% 没有被这次复现碰到" |
| **无任何 2023–2026 方法**；`third_party/OTTT-SNN` 已 vendored 但未跑 | `third_party/` |
| 判决口径混杂（TET 用发放率、S2-STDP 用官方延迟编码、STiDi-BP 用单脉冲 T=100、TC-CRP 用严格 TTFS），既有对比**从未被当作有效排名** | `snn_cuda/docs/results_mechanism.md:3027`「只作外部参考，不进入本节排名」 |
| epochs 各异（stidi 100 / tet 150 / synaptic 20），时间未归一化 | `snn_cuda/runs/compare/*/*/seed_*.json` |

**结论：准确率与训练时间这两条轴都要从零建立，不是在既有表上加几行。**

---

## 1. 要修的三件事

**修复 1 — TC-CRP 侧换成现行身份**
对比入口必须跑 `A`（无记忆）、`H2`（残差）、`CUM`（累积），即 `run_publication_v23.py` 的现行实现。
**不是** `run_compare_baselines.py` 里那条旧的 `tccrp` 路径。旧产物保留不动，只标为历史。

**修复 2 — 基线换成可跑通的 2020+ 方法**
见 §2。STiDi-BP 要么修好要么剔除，**不得保留 0.3982 这个数当对手**。

**修复 3 — 训练时间轴从零建立**
统一硬件、统一数据、统一协议、统一计时字段，见 §3。

---

## 2. 和谁对比（最终名单）

按"本地能否跑通"分组，**不按论文引用数决定去留**。

### 组 A · 有官方代码且本地可跑（主名单）

| 方法 | 出处 | 现状 |
|---|---|---|
| **TET** | Deng et al., ICLR 2022 | ✅ 已跑通（MNIST 0.9968 / 150 轮 / 13585 s）；`third_party/temporal_efficient_training` |
| **OTTT** | Xiao et al., NeurIPS 2022 | ⚠️ 已 vendored（`third_party/OTTT-SNN`），**未跑** |
| **ETTFS** | Che et al., ICML 2026 spotlight, PMLR 306, `openreview 3EcT46wsdc` | ❌ 需拉取 `github.com/CheKaiWei/ETTFS`；**TTFS 专项，与本工作最对口** |
| **SLTT** | Meng et al., ICCV 2023, `arXiv:2302.14311` | ❓ 需确认是否有官方代码 |

### 组 B · 需按原文复现（谨慎）

| 方法 | 出处 | 处理 |
|---|---|---|
| STiDi-BP | Neurocomputing 2021, `arXiv:2108.13621` | 现有复现 0.3982 ≠ 原文 99.2%。**先做复现率诊断**（`diagnose_reimpl.py`）：若限定预算内能接近原文则纳入，否则**移出主表**并在报告写明"复现未达原文工作点" |

### 组 C · 明确不跑（写进报告限制）

- Transformer 类 SNN（Spikformer / QKFormer / SpikingResformer）：CIFAR-10/ImageNet 级，**6 GB 显存不够**
- T-RevSNN（`arXiv:2405.16466`）：原文在 6×A100 上报告，本地不可比
- 以上只作文献背景，标 `not_matched`

### 组 D · 同架构必须报出的天花板（自证诚实，不是"对手"）

- `float_linear_free`：无约束浮点线性（历史 D：MNIST 90.708 / F-MNIST 82.258）
- `perceptron_multiclass`：适配多类感知机（历史 N1：91.856 / 83.570）

> 来源：`gpt_plan.md` §1.2；README 亦记录「同特征下无约束浮点线性读出与适配多类感知机更高」。

---

## 3. 比什么：准确率 + 效率的确切定义

### 3.1 准确率——**判决口径必须分列，不得混表排名**

这是既有对比最大的问题。四类判决互不可比：

| 判决口径 | 使用者 |
|---|---|
| 唯一最大 `argmax`（线性整数得分） | **TC-CRP（现行 A/H2/CUM）** |
| 严格 TTFS（最早发放者胜，静默/并列算错） | STiDi-BP |
| 率编码（发放率判决） | TET、OTTT |
| 官方延迟编码 + CSNN 特征 | S2-STDP / R-STDP / SS-TDP |

**规则**：
- **同口径内**可排名并报配对差区间（5 种子，Bonferroni 校正）
- **跨口径**只进 §3.3 的 Pareto 图，**不得**写"我们比 X 高/低 N 个点"
- 每张表标注 `metric_kind` 与 `not_matched` 标记

### 3.2 效率（训练时间）——统一口径，六项分列

| 字段 | 说明 |
|---|---|
| `hardware` | GPU 型号/显存、torch/CUDA 版本、batch size、精度（fp32/fp64） |
| `feature_seconds` | 特征提取/编码，**必须单列**（TC-CRP 用缓存特征，不单列会系统性低估它） |
| `train_seconds` / `seconds_per_epoch` | 训练主体 |
| `epochs_to_best_val` + **该轮累计时间** | 避免只报总轮数解释早期模型 |
| `validation_seconds` / `test_seconds` | 评估 |
| `end_to_end_seconds` | 含特征提取的端到端 |
| `peak_memory_bytes` | 训练峰值显存 |

### 3.3 **主图：准确率 vs 训练时间（Pareto）** ← 本计划主交付

- x 轴：端到端训练墙钟（**同一硬件实测**）
- y 轴：验证/测试准确率
- 每条曲线是训练过程轨迹（每轮或每若干轮落一个点）
- 标注：判决口径 + 架构 + 参数量 + 时间步 `T`

这张图同时回答用户问的两件事，且不强迫统一判决口径——读者自己看曲线位置。

### 3.4 两个协议（都要做，回答不同问题）

- **P1 等轮数**：固定 `N` 轮，报最终准确率 + 所耗时间 → 答"同样训练量下谁准"
- **P2 等墙钟**：固定 `T` 分钟墙钟预算，报该预算内达到的最佳准确率 → 答"同样时间预算下谁准"

**P2 是核心**，因为它是唯一对**架构深度差异免疫**的效率口径。

### 3.5 明确禁止

- **不得**拿**原文报告的训练时间**与**本地实测时间**相比（不同硬件）
- **不得**从这些数字推出能耗、器件、片上优势（无器件验证）
- **不得**把"整数状态"说成"整数硬件执行"（现行评分用 float64 点积）
- 计时字段的已知限制保留（`novelty_audit_20260916.md` §4）

---

## 4. 要哪些数据

| 用途 | 数据集 | 现状 |
|---|---|---|
| 主实验 | MNIST、Fashion-MNIST | ✅ 本地，且与历史结果可比 |
| 第三图像集 | KMNIST | ✅ 本地已有 |
| 事件（摘要要求 "events"） | DVS128 Gesture | ❌ 缺；`EventNumpyDataset`（`data.py:153-212`）格式已支持，≈1.5 GB |
| 文献背景 | 无 | 只需原文报告值 |

`data/cifar-10-python.tar.gz` **本轮未验证可用**，且组 A 方法在 CIFAR 上本地跑不动，暂不纳入。

---

## 5. 数据怎么来才可靠

**一级 · 本地已有**：记录文件 sha256、来源、许可；**所有对比臂断言同一 `feat_sha` 与 `split_hash`**（v23 runner 已落盘这两个哈希，直接断言即可）。

**二级 · 官方源代码与数据下载（须用户批准）**：ETTFS/SLTT 代码从官方 GitHub 取；事件数据从官方发布源取。记录下载 URL、日期、官方校验和、许可、落地 sha256。**禁止**第三方镜像、Kaggle 转载、作者私有预处理版本。

**三级 · 文献报告值**：只接受一手来源（arXiv 页面/PDF、OpenReview、会议 proceedings、官方 GitHub），每个数字附 `URL + 原文英文引用片段`；核不到标 `[UNVERIFIED]`；二手综述只能作线索，**不得作数字来源**。

**四条纪律**：
1. 开发期 `counter.test_acc == 0`（测试集隔离）
2. 事件编码是新口径 → 独立 sanity check（哨兵值、`t_ref` 重标定、每 `(像素,极性)` 单元单事件假设），单独文档化
3. 跨臂断言同 `feat_sha` + 同 `split_hash`
4. 文献值一律标 `not_matched`，禁止进同架构排名句

---

## 6. 实现改动（按子系统）

### 6.1 新建统一对比入口
**`snn_cuda/snn_cuda/experiments/run_accuracy_efficiency.py`**

- **TC-CRP 侧**：直接复用 `run_publication_v23.py` 的 `train_vote` / `cache_features` / `split_features` / `acc_of` / `CallCounter`，方法 `A` / `H2` / `CUM`（**现行身份**）
- **外部侧**：复用 `run_compare_baselines.py` 的 `run_tet` / `run_stidi` / `run_pcn_official`，新增 `run_ott` / `run_ettfs`
- **新增**：P2 等墙钟协议（按墙钟中断训练并落盘当前最佳）
- **计时**：复用 `bench_wallclock.py` 的 CUDA-event + warmup 中位数逻辑做算子级计时；端到端用 `time.time()` 包裹并**单列** `feature_seconds`

**复用的既有函数**（不要重写）：
`snn_cuda/snn_cuda/data.py` — `make_image_loaders` / `make_event_loaders`
`snn_cuda/snn_cuda/experiments/run_publication_v23.py` — `cache_features` / `split_features` / `acc_of` / `scores_of` / `CallCounter` / `common_mode_probe` / `write_json` / `snapshot_sources` / `empty_budget` / `run_checks`
`snn_cuda/snn_cuda/pairing.py` — `topk_pairs`
`snn_cuda/snn_cuda/experiments/bench_wallclock.py` — `timeit`（CUDA event 计时）

### 6.2 新增 Pareto 汇总
**`snn_cuda/snn_cuda/experiments/plot_pareto.py`**：读 `runs/publication_v23/compare_efficiency/**/*.json`，出 `accuracy_vs_time.png` 与 `summary.csv`。

### 6.3 新增复现率诊断
**`snn_cuda/snn_cuda/experiments/diagnose_reimpl.py`**：对"复现远低于原文"的方法输出诊断（静默率、并列率、输出层发放时刻分布、更新量级），判定能否在限定预算内修好。

### 6.4 输出路径
```
snn_cuda/runs/publication_v23/compare_efficiency/
    P1/<method>/<dataset>/seed_*.json
    P2/<method>/<dataset>/budget_<minutes>/seed_*.json
    curves/<method>_<dataset>.json     每轮 (epoch, seconds, val_acc)
    checks/ , summary.csv , accuracy_vs_time.png
```
**不改** `snn_cuda/runs/novelty_v2/`、`publication_v22/`、既有 `runs/compare/` 的任何产物。
旧对比表在 `snn_cuda/docs/results.md` **只加一条更晚的更正说明**指向新目录，**不改旧数字**。

### 6.5 文档
`docs/publication_v23/compare_efficiency/`：本文 `PLAN.md`、`protocol.md`（冻结协议）、`methods.md`（判决口径与架构声明）、`papers.md`（2020+ 文献表）、`results.md`、`readiness.md`。

**公式锁定**（不得顺带改动，见 `research_context.md` §3）：
`U = d·V − (Σ_j V_j)·1`、`d=784`、`k=128`、`bound=10^9`、`int32 W` / `int64 记忆`、稳定排序并列取小下标、只在本批 `V≠0` 的类行行动。

---

## 7. 边界情况与失败模式

| 风险 | 处理 |
|---|---|
| **判决口径混杂**（既有对比的原罪） | 仅同口径可排名；跨口径只进 Pareto 图 |
| 拿原文报告时间比本地实测 | **禁止**；效率必须同硬件实测 |
| STiDi-BP 复现坏被当对手 | 先诊断，不达标则移出主表并写明原因 |
| 特征时间被隐藏 | 强制 `feature_seconds` + `end_to_end_seconds` |
| 架构差异被当成受控比较 | Pareto 图标 `architecture` / `params` / `T`；正文写"positioning，不是受控实验" |
| 6 GB 显存不够 | 组 A 方法在 MNIST/F-MNIST 规模跑；OOM 记失败降 batch，**不擅自换设备** |
| 组 A 方法跑不完 | P2 按墙钟截断并落盘当前最佳，**不**用"没跑完"当借口 |
| 结果支持"TC-CRP 更慢/更差" | **有效交付**。如实写，不得改判据或挑种子找正向结果 |
| 复述已被修正的宽泛主张 | 不得复活"误差反馈只处理无约束光滑问题""整数训练是未解决痛点"等（`research_context.md` §6） |

---

## 8. 测试与检查（开正式跑之前）

1. `_check_tccrp_identity`：对比入口跑的 TC-CRP 与 `publication_v22` 现行实现数值一致（**必须是 A/H2/CUM，不是旧 tccrp**）
2. `_check_same_features`：所有臂同 `feat_sha` + 同 `split_hash`
3. `_check_timing_complete`：每条产物都有 `hardware`、`feature_seconds`、`train_seconds`、`end_to_end_seconds`；缺失即 fail
4. `_check_no_reported_time`：断言效率表里**没有**任何来自论文报告的时间值
5. `_check_metric_kind`：每条产物带 `metric_kind` 且属于四类判决之一
6. `_check_test_isolation`：开发期 `counter.test_acc == 0`
7. Smoke：每组方法 2 轮 × 200 样本，确认 `elapsed_seconds` 与每轮曲线都落盘

---

## 9. 预算估算

| 阶段 | 内容 | 估算 |
|---|---|---|
| Phase 0 | 协议冻结 + 检查 + smoke | GPU ~15 min |
| Phase 1 | 拉取官方代码（ETTFS/OTTT）、确认许可、跑通 smoke | 无 GPU 为主 |
| Phase 2 | P1 等轮数：组 A + TC-CRP(A/H2/CUM) + D 类 × 2 数据集 × 3 种子 | **GPU ~10–15 h**（TET 单次 MNIST 已需 3.8 h，须限轮数） |
| Phase 3 | P2 等墙钟：每方法每数据集 60 min 预算 | **GPU ~8 h** |
| Phase 4 | Pareto 汇总 + 诊断 + 报告 | GPU < 30 min |
| **合计** | | **GPU 约 20–25 h，须放后台 job 跨夜跑** |

**降本选项**（预算不够时按此顺序砍，**任何裁剪必须登记在报告里**）：
1. P1 只留 TET + TC-CRP，砍 OTTT/ETTFS/STiDi-BP
2. P1 只跑 MNIST
3. P2 墙钟预算从 60 min 降到 30 min

**不做**：CIFAR-10/ImageNet 级实验、Transformer 类 SNN、任何能耗/器件基准。

---

## 10. 授权边界与假设

**本计划内可直接执行**：在 `docs/publication_v23/` 与 `snn_cuda/runs/publication_v23/` 下新建产物；复用既有实现；新增对比/绘图/诊断脚本；在 MNIST / F-MNIST / KMNIST 上跑。

**需用户明确批准**
- **拉取 ETTFS / SLTT 官方代码**（外部代码引入）
- **下载事件数据集**（摘要 "events" 的前提）
- **约 20–25 h 的 GPU 后台预算**
- 新建 `docs/publication_v24/` 阶段目录
- 改主方法 A、改默认入口、对外投稿

**明确假设**
1. 旧 `runs/compare/` 产物**保持不动**，只加更正说明；不覆盖用户已有工作。
2. 判决口径无法统一，因此**跨架构只做 Pareto，不做排名**；这是本计划的核心限制。
3. TC-CRP 是单层线性分类器、基线是深度 SNN，二者**架构不同**；Pareto 图是 positioning 证据，**不是受控实验**。
4. 执行环境 RTX 4050 Laptop（6 GB）+ torch 2.4.1+cu121；所有时间数字绑定该硬件。
5. 结论上限：**"在同一硬件、同一数据、同一时间预算下，各方法的准确率—训练时间权衡"**；不得据此断言优于 2020+ 深度 SNN 方法，也不得断言硬件/能耗优势。

---

## 11. 交付物清单

```
docs/publication_v23/compare_efficiency/
    PLAN.md          本文（执行计划）
    diagnosis_existing.md  既有对比失效的证据
    protocol.md      冻结协议（含判决口径分列规则）
    methods.md       各方法判决口径、架构、参数、T 声明
    papers.md        2020+ 文献表（含 verified / not_matched 列）
    results.md       准确率表（同口径内）+ Pareto 图说明 + 限制
    readiness.md     贡献判断
snn_cuda/snn_cuda/experiments/
    run_accuracy_efficiency.py   P1/P2 统一入口（TC-CRP 现行身份 + 外部方法）
    plot_pareto.py               准确率 vs 训练时间
    diagnose_reimpl.py           复现率诊断
snn_cuda/runs/publication_v23/compare_efficiency/
    P1/ P2/ curves/ checks/ summary.csv accuracy_vs_time.png
snn_cuda/docs/results.md   仅加更正说明指向新目录，不改旧数字
```

---

## 12. 给执行 AI 的指令

> 在 `/home/fail/tc_crp/` 执行本计划。先读 `/home/fail/must.md`、`AGENTS.md`、`docs/research_context.md`、`gpt_plan.md`（V2.3，Q0–Q4 已完成，不要重跑）、`docs/publication_v23/NEXT.md`、本文、以及 `comparison/papers.md`。
>
> 核心任务：建立**准确率 × 训练时间**的对比，并修掉既有失效对比。
>
> 三条硬规则：
> 1. **TC-CRP 侧必须跑现行身份 A/H2/CUM**（`run_publication_v23.py`），不是旧的 `tccrp` 路径。
> 2. **判决口径不同的方法不得同表排名**；跨架构只进 Pareto 图，并标注 `not_matched`。
> 3. **效率必须同硬件本地实测**，不得引用论文报告的训练时间。
>
> 顺序：Phase 0 冻结协议与检查 → Phase 1 拉代码与 smoke（**先申请批准**）→ Phase 2 P1 → Phase 3 P2 → Phase 4 汇总。
> 长跑放后台 job，先做 1-batch/小规模 sanity check。
> 任何裁剪、失败、重跑都要登记；结果即使支持"TC-CRP 更慢/更差"也是有效交付，如实报告。
> 需要批准的四项见 §10。不要覆盖 `novelty_v2/`、`publication_v22/`、既有 `runs/compare/`。
