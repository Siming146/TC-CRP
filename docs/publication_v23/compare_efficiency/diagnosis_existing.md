# 既有外部对比为何失效：证据快照

> 创建：2026-09-17。用途：为 `PLAN.md` §0 提供可复核的原始证据。
> **本文只记录事实与出处，不改动任何历史数字。** 旧产物一律保留在 `snn_cuda/runs/compare/` 原地不动。

---

## 1. 结论

用户要的**准确率**与**效率（训练时间）**两条对比轴，在仓库既有材料中**都不可用**。下面三件事同时成立：

1. 表里的 TC-CRP 是**旧方法身份**
2. TC-CRP 侧**没有训练时间字段**
3. 至少一个外部基线（STiDi-BP）**复现远低于原文**

---

## 2. 证据逐条

### 2.1 对比表里的 "TC-CRP" 是旧身份

`snn_cuda/runs/compare/tccrp/mnist/seed_2026.json`：

```
method    = tccrp
acc       = 0.6368
protocol  = best_config_reused
note      = 复用已有全量 MNIST 结果，不重占 GPU
source    = seed_2026.json
```

对照现行身份（`gpt_plan.md` §1.2，五种子验证选轮后的测试均值）：

| 方法 | MNIST | Fashion-MNIST |
|---|---:|---:|
| **A（现行主方法）** | **88.784%** | **78.310%** |
| H2 | 89.482% | 80.272% |
| H1 | 91.036% | 82.818% |

**差距**：对比表用 0.6368，现行 A 是 0.8878。两者相隔约 **25 个百分点**，且对应两套完全不同的机制身份：

- 旧的 `tccrp` 路径：隐藏层 + 严格 TTFS 判决 + 受体池 + `n_hidden` 隐藏层配置（`run_compare_baselines.py` 的 `run_tccrp`、`bench_wallclock.py` 的 `build_cfg` 均为该口径）
- 现行身份：`raw_ttfs` 首脉冲特征 → **无隐藏层**、行零和整数权重 → 唯一最大 `argmax`（`research_context.md` §3、`must.md` §3）

**结论**：既有对比表里的 "TC-CRP" 不能代表当前方法，任何引用它的比较结论都失效。

### 2.2 TC-CRP 对比产物没有训练时间

同上 JSON 的字段全集：

```
['acc', 'dataset', 'elapsed_seconds', 'method', 'metric_kind', 'protocol', 'seed', 'silent_rate', 'source', 'tie_rate']
```

**等等**——`elapsed_seconds` 在字段列表里，但实际读取为 `None`：

```
mnist      tccrp       0.6368       None
```

而 `note` 明确写着"复用已有全量 MNIST 结果，不重占 GPU"。也就是说：**TC-CRP 的训练时间是空的**，因为它复用了别处的产物，没有在本轮重新计时。

对照其它方法（`elapsed_seconds` 均为实数）：

| 方法 | 数据集 | acc | elapsed_seconds | epochs |
|---|---|---:|---:|---:|
| tet | mnist | 0.9968 | 13585 | 150 |
| tet | fmnist | 0.9493 | 12315 | 150 |
| stidi_bp | mnist | 0.3982 | 372 | 100 |
| synaptic_balancing | mnist | 0.7425 | 299 | 20 |
| s2stdp_pcn | mnist | 0.9863 | 15337 | — |
| rstdp | cifar10 | 0.6680 | 21373 | — |
| **tccrp** | **mnist** | **0.6368** | **None** | **—** |

**结论**：效率轴在 TC-CRP 一侧是缺失的；且各方法 `epochs` 从 20 到 150 不等，时间未归一化，横向也不可比。

### 2.3 STiDi-BP 复现失败

`snn_cuda/runs/compare/stidi_bp/mnist/seed_2026.json`：

```
method        = stidi_bp
acc           = 0.3982
best_val_acc  = 0.397
epochs        = 100
elapsed_seconds = 371.7
t_max         = 100
architecture  = 40C5-P2-1000-10
paper         = Mirsadeghi et al. 2021 / 2023 CSNN extension
protocol      = reimpl
forward_note  = 分段线性 PSP 亚时间步首达插值；隐层 k-WTA（k=150）；只更新输出层、batch 取平均并保持行 L1；测试取验证集最佳轮
```

与原文报告值对照：

| 数据集 | 原文报告 | 仓库复现 |
|---|---:|---:|
| MNIST | 99.2% | **39.82%** |
| Fashion-MNIST | 92.8% | **14.32%** |
| CIFAR-10 | 未报告 | 11.59% |

`snn_cuda/docs/results.md` §8.4 自承：

> 加上亚时间步插值和隐层 k-WTA 之后，MNIST 验证集最高到 0.397，测试 0.3982；继续训练则输出层集体变晚、静默上升，所以取验证集最佳轮。Fashion-MNIST 与 CIFAR-10 的峰值分别只有 0.139 与 0.126。**原文 99.2% / 92.8% 没有被这次复现碰到。**

同文档 §8 的主表也把它标成「对照复现」而非「对手」。

**结论**：0.3982 不能当 STiDi-BP 的代表成绩。要么按 `PLAN.md` §6.3 做复现率诊断并修好，要么移出主表。

### 2.4 判决口径混杂，既有对比从未被当作排名

`snn_cuda/docs/results_mechanism.md:3027`：

> S2-STDP、TET、STiDi-BP 使用不同特征或判决，只作外部参考，**不进入本节排名**。

`snn_cuda/docs/results.md` 记录的各方法输入与判决：

| 方法 | 输入 / 判决 |
|---|---|
| S2-STDP 族 | 官方延迟编码 + 无监督卷积特征（CSNN） |
| TET | 静态图沿时间维重复 6 步，用发放**率**判决 |
| STiDi-BP | 单脉冲时间编码，仿真长度 T=100，严格 TTFS 判决 |
| TC-CRP | `raw_ttfs` 首脉冲特征 + 唯一最大 `argmax` |

**结论**：这四类判决在数学上互不可比。任何跨口径的"谁高谁低"都是无效陈述。`PLAN.md` §3.1 因此规定：**同口径内可排名，跨口径只进 Pareto 图**。

### 2.5 方法覆盖停在 2022

实际跑过的外部方法与其年份：

| 方法 | 年份 |
|---|---|
| STiDi-BP | 2021 |
| TET | 2022 |
| S2-STDP / S2-STDP+PCN / SS-TDP / R-STDP | CSNN 家族 |
| Synaptic balancing | 2022 |

`third_party/` 下已有但**未跑**：

```
OTTT-SNN                    ← NeurIPS 2022，已 vendored
S4NN
snn-pcn
spikingjelly
synaptic-balancing
temporal_efficient_training  ← TET，已跑
```

**2023–2026 一个都没有**。而这一时段正是 TTFS 训练效率工作最集中的区间（ETTFS ICML 2026、SLTT ICCV 2023、FPTT Nature MI 2023、Rate-based BP NeurIPS 2024 等，见 `papers.md`）。

---

## 3. 如何复核本文所有数字

```bash
cd /home/fail/tc_crp

# 既有对比产物全表
python3 -c "
import json,glob
for f in sorted(glob.glob('snn_cuda/runs/compare/*/*/seed_*.json')):
    p=f.split('/'); d=json.load(open(f))
    print(p[3], p[4], d.get('acc'), d.get('elapsed_seconds'), d.get('epochs'))
"

# 单条细看
python3 -m json.tool snn_cuda/runs/compare/tccrp/mnist/seed_2026.json
python3 -m json.tool snn_cuda/runs/compare/stidi_bp/mnist/seed_2026.json

# 自承复现失败的原文
sed -n '240,260p' snn_cuda/docs/results.md

# 判决口径不可比的原文
sed -n '3025,3030p' snn_cuda/docs/results_mechanism.md
```

---

## 4. 处置原则

| 对象 | 处置 |
|---|---|
| `snn_cuda/runs/compare/**` 全部原始产物 | **保留原地不动**，不覆盖、不改写 |
| `snn_cuda/docs/results.md` 的旧数字 | **不改**；只在文件顶部加一条更晚的更正/导航说明指向 `compare_efficiency/`（仓库规则允许"加更晚的更正/导航"） |
| `snn_cuda/docs/results_mechanism.md` | 不改 |
| `baseline.md` | 不改正文；如需导航说明另议 |
| 新对比 | 一律写入 `docs/publication_v23/compare_efficiency/` 与 `snn_cuda/runs/publication_v23/compare_efficiency/` |
