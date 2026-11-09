# 准确率 × 训练时间对比：冻结协议

> 冻结日：2026-09-17。对应执行计划 `PLAN.md` v1.0。
> 本文件在开正式长跑之前锁定口径。改 N、改预算、改数据集、改主方法，都要另交方案。

本文回答一件事：在**同一台机器、同一批图像、同一套计时字段**下，现行 TC-CRP 与若干 2020 年以后的可跑方法，准确率和训练墙钟分别是多少。墙钟指墙上的真实经过时间，不是论文里写的小时数。

既有目录 `snn_cuda/runs/compare/` 里的表已经失效（旧方法身份、TC-CRP 无训练时间、STiDi-BP 复现未达原文工作点）。本阶段**不搬那些数字**，从零记新账。证据见同目录 `diagnosis_existing.md`。

---

## 1. 本阶段要回答的两个问题

- **P1 等轮数**：每个方法训练固定的 \(N\) 轮，报告验证准确率，以及这 \(N\) 轮加上特征提取一共花了多少秒。回答「同样轮数下谁更准、花了多少时间」。
- **P2 等墙钟**：每个方法有固定的 \(T\) 分钟真实时间，时间一到就停，报告这段时间内验证集上见过的最高准确率。回答「同样时间预算下谁更准」。P2 是核心，因为它不受「一轮对深度网络和对单层分类器含义完全不同」的干扰。

两问都要做。跨架构的位置关系只画在准确率–时间图上，**不在混用判决口径的总表里排名**。

---

## 2. TC-CRP 现行身份（冻结）

TC-CRP 是本仓库的学习规则。本阶段只跑下面这条已经锁定的身份，名称是 **A / H2 / CUM**：

| 项目 | 锁定值 |
|---|---|
| 输入特征 | 量化首达时刻（代码名 `raw_ttfs` / `quantized_latency_first`）：时间窗 `t_max=1024`，量化档位 256，亮像素先发放，静默哨兵值 1024，仿射 \(f=1021-4x+3\cdot 1[x=0]\) |
| 隐藏层 | 无 |
| 权重 | 每类一行，长度 784，`int32`，行和保持 0；每次只在本批投票非零的类行上做 \(k=128\) 对 \(\pm 1\) 守恒转移，幅度上界 `bound=10^9` |
| 记忆 | A 无记忆；H2 与 CUM 用 `int64` 矩阵。H2：先把零和票 \(U\) 加进记忆 \(R\)，再按 \(R\) 配对，把实际 \(\Delta W\) 从 \(R\) 扣掉。CUM：同样累加，**不**扣 \(\Delta W\) |
| 零和票 | \(U = d\cdot V - (\sum_j V_j)\cdot\mathbf{1}\)，\(d=784\)。\(V\) 是间隔违反时的整数投票 |
| 判决 | 线性得分（`float64` 点积）上的**唯一最大 argmax**：并列或无法唯一取最大记为错 |
| 间隔 | `margin=1` |
| 主方法 | **A**。H2 是已确认的候选，CUM 是去掉扣减的累积对照。本阶段不改主方法 |

实现必须走 `run_publication_v23.py` 的 `train_vote` / `cache_features` / `split_features` / `acc_of` / `CallCounter`。禁止走 `run_compare_baselines.py` 里那条旧的 `tccrp` 路径（隐藏层 + 严格最早发放者胜 + 受体池）。

并列时稳定排序取较小下标；只在本批 \(V\neq 0\) 的类行更新。

---

## 3. 判决口径：四类分列

**判决口径**指「模型输出怎样变成一个类别」。下面四类互不可比，同表不能排名：

| 代码名 `metric_kind` | 含义 | 本阶段使用者 |
|---|---|---|
| `unique_max_argmax` | 线性得分取唯一最大；并列算错 | TC-CRP 的 A、H2、CUM；同特征天花板 D、N1 |
| `strict_ttfs` | 最早发放的输出单元胜；静默或并列算错 | STiDi-BP（仅诊断，达标才进主表） |
| `rate` | 在时间窗内把发放次数（或膜电位代理）平均后再 argmax | TET、OTTT（若代码可用） |
| `official_latency_csnn` | 官方延迟编码加上卷积脉冲网络特征 | S2-STDP 等；本阶段不跑 |

规则：

- **同一 `metric_kind` 内**：可以排名，可以报多种子配对差。P1 全量若跑满五种子，再按两任务 Bonferroni 校正；本阶段 P1 先按三种子描述，未满五种子不得写「统计显著」。
- **不同 `metric_kind`**：只进入 Pareto 图（准确率对端到端秒数），点旁边标 `not_matched`。正文禁止写「我们比某方法高/低 N 个百分点」这类跨口径句子。
- 每一条运行产物必须带 `metric_kind`，且只能是上表四类之一。

---

## 4. 效率字段（每一条产物都必须有）

效率只接受**本机实测**。字段如下：

| 字段 | 含义 |
|---|---|
| `hardware` | GPU 名称、显存字节、Python / torch / CUDA 版本、batch、数值精度 |
| `feature_seconds` | 特征提取或数据编码的墙钟。TC-CRP 先把图像编成首达时刻再训练，这一段必须单列，否则会系统性低估它的端到端代价 |
| `train_seconds` | 训练循环本身（不含特征提取） |
| `seconds_per_epoch` | `train_seconds / 实际完成轮数` |
| `epochs_to_best_val` | 验证准确率首次达到该次运行最佳值的轮次 |
| `seconds_to_best_val` | 从训练循环开始，到该最佳轮结束的累计训练+验证秒数（仍不含特征；端到端另加 `feature_seconds`） |
| `validation_seconds` | 验证累计 |
| `test_seconds` | 测试累计；开发与 smoke 必须为 0 |
| `end_to_end_seconds` | 特征 + 训练 + 验证（+ 若已批准的一次测试） |
| `peak_memory_bytes` | `torch.cuda.max_memory_allocated()` 峰值 |

算子级微基准可以额外调用 `bench_wallclock.py` 的 `timeit`（CUDA event + warmup 中位数），写入 `checks/`，**不代替**上表端到端墙钟。禁止调用该文件里的旧 `build_cfg`（那是隐藏层旧身份）。

禁止出现的键：`paper_train_seconds`、`paper_elapsed`、`reported_hours`、`paper_gpu_hours`，以及任何从论文表格抄来的训练时间。禁止用这些数字推断能耗、器件或片上优势。禁止把「整数权重状态」说成「整数硬件执行」：现行得分是 float64 点积。

---

## 5. 两个协议的数字冻结

| 协议 | 冻结值 | 种子 | 数据集 |
|---|---|---|---|
| P1 等轮数 | **\(N=20\)** | 2026, 1, 2（三种子） | MNIST、Fashion-MNIST |
| P2 等墙钟 | **\(T=60\) 分钟** / 方法 / 数据集 | 仅 2026 | MNIST、Fashion-MNIST |
| Phase 0 smoke | 2 轮 × 200 训练样本 | 仅 2026 | 仅 MNIST |

P1 取 \(N=20\) 的原因写在计划里：TET 按原文 150 轮、单次 MNIST 已约 3.8 小时；三种子 × 两数据集 × 150 轮会单独超过 Phase 2 的 10–15 小时预算。等轮数比较必须大家用同一个 \(N\)，因此锁 20。这与历史 100 轮确认、TET 历史 150 轮产物都不同；那些旧数字不进入本阶段效率表。

预算不够时按计划 §9 顺序砍，并在 `skip_log.json` 与报告里登记：先砍 OTTT/ETTFS/STiDi-BP，再砍 Fashion-MNIST，再把 P2 从 60 分钟降到 30 分钟。

KMNIST 本地已有，本阶段**不**自动开第三图像集。CIFAR-10 与事件数据集（DVS128 Gesture）未获批准前不跑。

---

## 6. 数据、划分、哈希

- 图像来自本地 torchvision 缓存。特征身份与 `run_publication_v22.py` 的 `cache_key` 一致（编码、`t_max`、量化档位、亮像素优先）。
- 训练池划出 `val_frac=0.1` 作验证，划分种子等于运行种子。产物记录 `feat_sha` 与 `split_hash`。
- **同特征家族**（A、H2、CUM、D、N1）在同一 `dataset + max_train` 上必须 `feat_sha` 相同、同一种子上 `split_hash` 相同。
- TET / OTTT / ETTFS 用各自论文流程的预处理，**没有**这份首达时刻特征；它们的 JSON 里 `feat_sha` 标 `not_applicable`，并带 `not_matched=true`。不得假装跨家族共享特征。
- 开发期与 smoke：`CallCounter.test_acc == 0`，训练函数不接收测试集。P1/P2 全量若要报测试准确率，只在验证选好检查点之后测一次，并登记 `test_eval_calls`。

---

## 7. 方法分组（本阶段）

**组 A（计划主名单，代码条件如下）**

- TET：官方损失 + 静态图 VGG 脉冲网，`third_party/temporal_efficient_training` 已在本地。判决 `rate`，时间步 \(T=6\)。
- OTTT：目录 `third_party/OTTT-SNN` 目前为空。在用户批准拉取官方代码之前，登记跳过。
- ETTFS：官方仓库需新克隆。在用户批准之前，登记跳过。
- SLTT：官方代码未确认。在用户批准之前，登记跳过。

**组 B**

- STiDi-BP：先跑 `diagnose_reimpl.py`。若在限定预算内验证准确率不能接近原文工作点（卷积版 MNIST 报告 99.2%），则**移出主表**，诊断 JSON 保留，禁止把历史 0.3982 当对手。

**组 C**：Transformer 类脉冲网、T-RevSNN，本地 6 GB 显存或硬件不可比，标 `not_matched`，不跑。

**组 D（同特征天花板，不是外部对手）**

- `float_linear_free`（历史代号 D）：无约束浮点线性，行中心化，铰链损失 + SGD，学习率沿用 `novelty_v2` 已锁的 0.001。
- `perceptron_multiclass`（历史代号 N1）：多类感知机，把投票 \(V\) 直接加到浮点权重上。

组 D 与 TC-CRP 同特征、同判决口径，可以进 `unique_max_argmax` 表。它们的历史全量数字（MNIST 约 0.907 / 0.919）是 100 轮结果，本阶段 P1 是 20 轮，不得把历史全量数字填进新表。

---

## 8. 硬件绑定

执行环境绑定为：**NVIDIA GeForce RTX 4050 Laptop GPU**（约 6 GB）+ Python 3.8.5 + torch 2.4.1+cu121。所有时间数字只对这台机器有效。显存不够时只许降 batch 并登记，不换设备。

---

## 9. 产物路径

只写：

- `docs/publication_v23/compare_efficiency/`
- `snn_cuda/runs/publication_v23/compare_efficiency/`

禁止覆盖：`snn_cuda/runs/novelty_v2/`、`snn_cuda/runs/publication_v22/`、既有 `snn_cuda/runs/compare/`。

运行布局：

```
P1/<method>/<dataset>/seed_*.json
P2/<method>/<dataset>/budget_<minutes>/seed_*.json
smoke/<method>/<dataset>/seed_*.json
curves/<protocol>_<method>_<dataset>_seed_*.json
checks/
skip_log.json
summary.csv
accuracy_vs_time.png
```

---

## 10. 批准门（Phase 0 之后必须停下）

下列四项未获用户书面批准前不得执行：

1. 拉取 ETTFS / SLTT 官方代码
2. 约 20–25 小时 GPU 后台长跑（P1+P2）
3. 下载事件数据集
4. 新建 `docs/publication_v24/` 阶段目录

P1/P2 入口必须带 `--i_accept_gpu_budget`，否则直接退出。

---

## 11. 结论上限

本阶段能支持的句子只有这一类：

> 在同一硬件、同一数据、同一时间预算下，各方法的准确率与训练时间权衡如下（并注明判决口径与架构）。

不能支持的句子：优于 2020 年以后的深度脉冲网络；能耗或器件优势；整数芯片上的执行优势。Pareto 图是**位置关系**，TC-CRP 是单层线性分类器，TET 是带时间展开的卷积脉冲网，二者架构不同。

不得复活 `docs/research_context.md` 第 6 节已经收回的宽泛主张。

结果若显示 TC-CRP 更慢或更差，仍是有效交付；不得改判据、加种子或挑检查点寻找正向结果。
