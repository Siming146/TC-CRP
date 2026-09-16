# STA-HTSL 顶会/顶刊级详细实验计划

> 版本：v3.0 | 预注册日期：2026-08-07 | 正文门槛按该日锁定，不回溯改。
> 进度注（2026-09-09）：合成主表与关键消融 10-seed、E6 SHD 10-seed、E7 DVS k=4 10-seed、SSC 规模阶梯、matched SG-BPTT 均已跑完。SHD/SSC 整数网络 test acc=0；DVS k=4 上 RF 约 0.107。完整数字以 `experiment_result.md` 为准。下文若仍写「E7 未完成 / 17 个测试」，视为 8 月预注册当时的句子。
>
> **并行预注册**：全时步频率编码路线见 `spike_rt/experiment_plan.md`，不覆盖本文件。
>
> 本计划只把 v0.4.0 的非负整数 µ、整数 LLIF、离散三因子规则与守恒局部受体池称为 STA-HTSL。旧浮点 HTSL 和无池整数结果一律属于历史探索或消融，不进入新方法主表。
>
> **原生事件数据优先备注：**正式实验不能只依赖合成任务和静态图像的延迟编码。应优先在 DVS128 Gesture、SHD、SSC、N-CARS、ST-MNIST 等公开事件/脉冲数据上训练和测试，因为事件随时间异步产生，能直接检验事件保留、首脉冲判决、时移鲁棒性、静默率和训练稳定性。N-MNIST、CIFAR10-DVS 仅作为“静态图像经运动/扫描转为事件”的对照，不能单独支撑真实动态时序主张。

## 1. 研究问题、主张与最低证据

| RQ | 问题 | 主要证据 | 最低通过标准 |
|---|---|---|---|
| RQ1 | 三因子整数更新是否在方向上控制首脉冲？ | E1 单突触/小网络因果干预 | 晚发增 µ 后中位时刻不变晚；早发减 µ 后不变早，且跨 ≥10 seeds |
| RQ2 | 时域重用 `E×A` 是否是必要机制？ | E2 主任务；A1–A4 | 至少两个非平凡任务上 full 相对关键删减有稳定效应，paired CI 不跨 0 |
| RQ3 | 随机舍入是否实现可用的期望线性更新？ | E3 Monte Carlo；A5；S1 | 经验概率/均值符合理论容差，且方差不使训练不可复现 |
| RQ4 | 二值反馈能否支持多层信用？ | E4 深度与反馈对照；A6 | 二层以上优于 output-only，且不依赖连续 weight transport |
| RQ5 | 整数 STA 约束带来怎样的性能—成本前沿？ | E5 主比较；E8 成本分析；S2–S6 | 至少在状态位宽、通信或硬件代理中出现可量化优势 |
| RQ6 | 方法能否离开人工合成任务？ | E6/E7 单事件化真实数据 | 至少一个原生事件模态稳定优于简单首事件基线；否则限定适用域 |
| RQ7 | 有限受体池是否带来非平凡的资源重分配与稳态作用？ | E9 资源竞争；A15–A17；S7 | 守恒恒成立；适中预算相对近似无约束池降低饱和或提升鲁棒性，且沉默率不过度恶化 |

只有 RQ1–RQ4 完成，才能把论文称为“新的学习机制”；只有 RQ5 或 RQ6 至少一项成立，才足以支撑顶会/顶刊完整故事。

## 2. 方法冻结与实现审计

### 2.1 主方法冻结

主方法记为 `STA-HTSL-RF`：

- 前向：`STALIFNetwork`，非负整数 µ，周期单位泄漏，硬阈值与硬重置；
- 资格：泄漏计数器 `E`；
- 后活性：chapter 3 温度计并集 `A=1{V>=theta-r}`；
- 重合：累积到并包含首脉冲拍，之后冻结；
- 第三因子：整数 timing/class score 取 sign；
- 舍入：整数随机舍入；
- 隐层信用：固定随机 0/1 feedback，票数取 sign；
- µ 语义：已表达的有效受体占用单位，不等同于真实 AMPAR 分子数；
- 资源：每个后突触神经元共享整数局部池，`Σµ+R=B`；内吞先回收，插入后竞争；
- 默认 `receptor_budget_per_input=2`；每个样本、每突触每次实际动作仅 `-1/0/+1`。

任何改变上述定义的实验必须标成 ablation 或 extension，不能仍叫 full。

### 2.2 运行前强制审计

每次正式 release 先执行：

```bash
pytest -q
python -m compileall -q hts experiments tests
python experiments/sanity_check.py
```

并额外保存以下机器审计字段：git commit、dirty status、Python/PyTorch/CUDA 版本、device、data/model/feedback/rounding/trafficking seed、所有 µ/状态 dtype、是否存在 `requires_grad=True` 参数、峰值 µ、边界饱和率、资源阻塞率、池占比、守恒误差和配置哈希。

### 2.3 形式测试组 F

| ID | 检查 | 方法 | 通过条件 |
|---|---|---|---|
| F1 | P1–P8 真值表 | 穷举 `{0,1,3,INF}²` | 与 chapter 1 完全一致 |
| F2 | 平移等变 | 随机有限事件 + 联合 clock shift | 有限输出同移，INF 不变 |
| F3 | LLIF 顺序 | 手工轨迹 | 累积→泄漏→阈值→清零逐拍一致 |
| F4 | 整数闭包 | dtype/范围 property test | 全部状态 int64、非负 |
| F5 | 学习原子 | 随机 action/property test | 每次仅 -1/0/+1，µ 有界 |
| F6 | 因果性 | 改写未来输入 | 过去 E/A/C 不变 |
| F7 | 首脉冲冻结 | 首发后注入高活动 | full 的 C 不再变化 |
| F8 | 受体守恒 | 随机 ±1 候选与资源冲突 | 每神经元 `Σµ+R=B`、池非负、单突触不越界 |

F 组任何失败都阻断正式实验。

## 3. 数据与任务

### 3.1 合成任务族

现有四个任务作为 plumbing 与初步机制任务：

| Task | 机制 | 必须击败的 shortcut | 局限 |
|---|---|---|---|
| `block_swap` | 通道组早晚互换 | group mean、linear | 很可能过易，只作 sanity |
| `temporal_xor` | 两个早晚 motif 的 XOR | raw-time linear | MLP 可能饱和 |
| `relative_order` | A/B 相对顺序 | absolute-time classifier | 需联合/非联合 shift 分开 |
| `interval` | 事件间隔 | 单通道绝对时刻 | 需控制 anchor 分布 |

新增投稿级机制任务：

1. `delayed_credit`：信息事件与阈值接近期相隔可控距离，直接扫描 eligibility 记忆长度。
2. `distractor_after_first`：首脉冲后加入强干扰，专门识别 cutoff。
3. `coincidence_threshold`：单独的 pre 或 post 统计均不含类别信息，只有时间重合可判别。
4. `multi_hop_order`：标签取决于三组事件的相对顺序，测试二层信用。
5. `translation_family`：训练/测试具有不相交绝对时间偏移，但相对结构一致。

每个生成器必须提供 Bayes rule、类别平衡、每线至多一个事件的断言，以及 group/linear/MLP shortcut 审计。

### 3.2 Latency-MNIST

仅作高维静态 TTFS 压力测试。像素 0 映射为无事件，非零像素每线一个首事件。不得用该数据支持“原生时序学习”或“事件流通用性”。

### 3.3 原生事件数据的章节合规转换

chapter 2 要求外部每条输入线至多一个事件，因此公开数据采用两条预注册路线：

- `first-event`：每个原始通道仅保留窗口内首事件；简单、损失多脉冲信息。
- `expanded-lines(K)`：每个原始通道扩成 K 条次序线，第 k 条承载第 k 个事件；超过 K 的事件截断。它保持单线单事件，但增加扇入。

数据不再限于两个候选集。按证据强度分层如下：

- **Tier 1，主文必做：**DVS128 Gesture（真实事件视觉）与 SHD（听觉脉冲）；
- **Tier 2，主文至少完成两个：**SSC（更大规模听觉脉冲）、N-CARS（真实道路事件视觉）、ST-MNIST（事件触觉）；
- **Tier 3，诊断/补充材料：**CIFAR10-DVS、N-MNIST；它们由静态图像转录为事件，不能被称为具有原生语义运动；
- **扩展项：**DVS-Lip 等更大规模事件序列，只有在 Tier 1/2 协议完成且输入适配器经审计后才启动。

每个数据集都先用 train/validation 比较 `first-event` 和 `expanded-lines(K)`，K∈{2,4,8}；冻结表示后只允许测官方 test 一次。必须报告原始事件数、保留事件数、保留率、展开维数、截断率、时间碰撞率、空通道率和预处理耗时。若转换后信息损失严重或简单 MLP 已饱和，该数据集只能用于效率/适用域分析。

### 3.4 划分与泄漏控制

- 合成：train/validation/test 独立生成 seed；所有方法共享样本文件或哈希。
- MNIST：官方 train 内固定划 validation；官方 test 最后一次使用。
- SHD：官方 test 不动；由于存在说话人结构，train 内按 speaker 分组产生 validation，禁止普通的逐样本随机分层。
- SSC：严格使用官方 train/validation/test，不重划 test。
- DVS128 Gesture：使用官方 subject-disjoint train/test；validation 只能从 training subjects 中按 subject 分组产生，禁止同 subject 跨 split。
- N-CARS：优先使用发布方的官方划分；若原始发布不提供可复现划分，则按完整 recording/drive 分组划分，禁止把同一连续录制的窗口放入不同 split。
- ST-MNIST：按 participant 分组划分，禁止同一参与者跨 split。
- CIFAR10-DVS：没有公认官方 train/test 时，使用一次性生成并固化的 class-stratified 80/10/10 manifest；所有方法共享该 manifest。
- N-MNIST：保留官方 train/test；validation 只从官方 train 内生成。
- 归一化、通道展开 K、窗口 T、目标时刻只在 train/validation 上确定。
- OOD test 不参与超参数或 epoch 选择。

## 4. 对比方法与公平性层级

### 4.1 主表 A：完全相同整数 LLIF 前向

| 方法 | 更新 | 作用 |
|---|---|---|
| STA-HTSL-RF | full + random binary feedback | 主方法 |
| STA-HTSL-BT | `µ>0` 二值转置反馈 | 利用前向拓扑的上界型版本 |
| STA-HTSL-OL | output-only | 多层信用下界 |
| Integer coincidence Hebb | 无 δ，只在 pre/post 重合时增 µ | 无监督局部对照 |
| Integer signed STDP | 事件先后决定 ±1，输出层加教师极性 | 离散时序局部基线 |
| Integer ReSuMe-style | 目标/实际首事件差与资格计数结合 | 监督 spike-time 基线，必须标 style |
| Coordinate finite difference | 对单个 µ±1 重放并选减损方向 | 小网络离散 oracle，衡量局部规则差距 |
| Evolutionary integer search | 相同 µ 空间、相同评估预算 | 无梯度黑盒对照 |
| Random/frozen µ | 不学习 | sanity floor |

上述方法已在合成任务上实现。真实事件加载仍为 `[TO-IMPLEMENT]`。未跑过的数据集上主对比状态为“缺失”，不能用旧浮点基线填补。

### 4.2 主表 B：不同前向的外部性能参照

连续 LIF + SG-BPTT、SuperSpike、e-prop、OTTT、DECOLLE、EventProp、S4NN 可作为外部参照，但必须单独成表，报告其有符号浮点权重、乘性泄漏或多脉冲接口差异。不能称为“只换学习规则”的 matched comparison。

### 4.3 非 SNN shortcut 基线

- group mean / hand-designed order rule；
- nearest centroid on event-time vectors；
- linear classifier；
- parameter-matched MLP；
- decision tree / gradient boosting（检查简单规则捷径）。

如果非 SNN 基线饱和，相关任务只用于机制可运行性，不进入创新主证据。

### 4.4 调参公平性

- 主表 A 各学习方法获得相同 validation trial 数、epoch 上限与 forward-evaluation 预算。
- finite difference/evolutionary 方法按前向调用次数匹配，而非按 epoch 匹配。
- 外部表同时报告作者推荐配置和相同 wall-clock/能耗代理预算配置。
- 每个方法先用 3 个 tuning seeds；冻结配置后用独立 10 个 reporting seeds。

## 5. 核心对比实验

### E1：单突触方向干预

构造 1-input/1-output、无饱和边界的所有可枚举轨迹，分别设置早发、准时、晚发、沉默目标。记录更新前后 µ、下一次首脉冲、C、δ。

分析：方向正确率；时刻改善/不变/恶化比例；按是否跨阈值分层；沉默到发放成功率。此实验是“期望方向一致”主张的最小证据。

### E2：合成任务主比较

任务：五个投稿级任务 + 三个现有非平凡候选；10 seeds；默认 4k/1k/1k，T=32。比较主表 A 全部可运行方法与 shortcut 基线。

主要终点：validation-selected strict test accuracy。共同主要终点：correct-class timing MAE。次要终点：coverage、silent/tie、wrong suppression、spikes/sample、更新次数、饱和率。

成功规则：至少两个非平凡任务上 STA-HTSL-RF 相对 Integer signed STDP 和 frozen µ 的 paired 95% CI 排除 0；且 MLP shortcut 未使结论失去意义。

### E3：随机舍入校准

对 C∈{0,1,2,4,8,16,32,64}、N/D∈{1/128,1/64,1/32,1/16}、µ∈{0,1,µmax-1,µmax} 各采样 ≥100,000 次。

报告：经验 `P(update)`、理论概率、绝对校准误差、均值/方差、上下界截断偏差。训练实验再比较 stochastic 与相同期望频率的 deterministic threshold。

### E4：多层二值信用

网络深度 1/2/3/4，固定总 µ 数量或分别报告容量。比较 RF、BT、output-only、layer-wise local target（待实现）和 discrete oracle（小规模）。

诊断：每层 δ 的正/负/零比例，反馈矩阵连接度，隐藏层更新密度，层间 credit agreement，梯度参照仅用于分析且不进入主方法。

### E5：整数前向主比较

在合成主任务与 Latency-MNIST 上完成主表 A。除性能外按相同样本数报告：训练前向次数、整数加法/比较/随机数次数、状态位宽、峰值 host/GPU memory 与 wall-clock。

### E6：SHD 单事件化实验

先比较 first-event 与 expanded-lines K；然后固定转换，用相同整数 LLIF 比较 RF/BT/OL/整数基线。连续方法只放外部表。主要报告 accuracy + retained-event ratio；若信息保留率过低，结论限定为首事件子任务。

### E7：DVS Gesture 单事件化实验

保持 subject split。空间位置×极性为通道；比较首事件与 K-line 展开。若全连接扇入过大，允许固定、无学习的事件聚合前端，但所有主表 A 方法必须共享。

### E8：复杂度与硬件代理

扫描 T∈{16,32,64,128}、深度∈{1,2,4}、宽度∈{64,128,256}。理论计数与实测分别报告：

- 前向整数加法/比较；
- E/A/C 状态位数及是否流式释放；
- feedback 广播 bit 数；
- RNG 调用与 µ 写次数；
- 峰值内存、吞吐、能耗代理（如可得则测硬件功耗，否则只报操作计数）。

当前参考实现已提供 `stream_state` trainer：隐层 T 长磁带可释放，活体 E/V/C 不随 T 增长。重合张量仍为 `batch × n_out × n_in`。不得把“对 T 不增长”写成对宽度也成立的 O(1)。宽度 256 的格子未扫。

### E9：受体资源竞争与异突触重分配

构造单个后突触神经元、至少 8 条入突触的受控任务。固定 chapter 3 产生的候选动作序列：一组突触持续收到增强候选，另一组先减弱并释放资源。比较 tight/default/loose/unconstrained 四种预算。

逐步记录 `µ`、局部池、候选增强数、实际增强数和被资源阻塞数，并验证三个结果：

1. 每一步 `Σµ+R=B` 严格成立；
2. 池耗尽后，有效增强概率下降，但在其他突触内吞后恢复；
3. 在相同总预算下，增强表现为突触间重分配，而非总兴奋量无界增长。

训练级实验在 E2 的非平凡任务上比较 A15–A17，报告 accuracy/MAE 与资源诊断的 Pareto 前沿。若默认池只增加随机方差或沉默而没有稳定性、鲁棒性或成本收益，则把 A17 设为主实现，并将受体池报告为失败的生物启发扩展。

## 6. 机制消融

| ID | 变体 | 与 full 的唯一差异 | 回答问题 |
|---|---|---|---|
| A1 | `short_trace` / `long_trace` | trace leak 1/8 | 近期历史长度 |
| A2 | window eligibility | 用 K 步二值延迟窗替代泄漏计数 | 计数幅度是否必要 |
| A3 | `point_activity` | radius=0 | 阈值邻域宽度 |
| A4 | no activity gate | A 恒为 1 | 后突触状态是否必要 |
| A5 | `include_post_spike` | 不冻结 C | 首脉冲截断作用 |
| A6 | deterministic rounding | 阈值舍入 | 随机期望线性作用 |
| A7 | binary transpose | 反馈拓扑改变 | 固定随机反馈代价 |
| A8 | output-only | 隐层不更新 | 多层信用贡献 |
| A9 | timing-only | class_gain=0 | 时刻误差独立作用 |
| A10 | class-only | timing_gain=0 | 分类符号是否主导 |
| A11 | zero third factor | 两 gain=0 | 无监督 sanity |
| A12 | small µ | µmax=2 | 权重量化分辨率 |
| A13 | fast/slow membrane leak | leak=1/8 | LLIF 动力学边界 |
| A14 | no leak | 有限窗口内禁用 leak | 泄漏必要性（用 period>T） |
| A15 | `tight_receptor_pool` | budget/input=1 | 资源稀缺是否阻断学习 |
| A16 | `loose_receptor_pool` | budget/input=4 | 中等资源约束的性能—稳态折中 |
| A17 | `unconstrained_receptor_pool` | budget/input=µmax=8 | 去除共享资源瓶颈，恢复独立槽位边界 |

消融至少 5 seeds；进入主文的关键 A2/A4/A5/A6/A8/A9 使用 10 seeds。一次只改变一个因素；组合交互另做二因素实验，不混进单因素表。

## 7. 参数敏感性

### S1：舍入尺度

- numerator ∈ {1,2,4}
- denominator ∈ {16,32,64,128,256}
- 报告有效更新概率、attempted/applied、饱和率和 seed 方差。

### S2：µ 分辨率与初始化

- µmax ∈ {1,2,4,8,16,32}
- init_mu_max ∈ {0,1,2,min(4,µmax)}
- 同时报告位宽 `ceil(log2(µmax+1))` 和初始发放覆盖率。

### S3：膜动力学

- theta_hidden/output ∈ 合法整数网格，按 fan-in 归一化选择；
- leak_period ∈ {1,2,4,8,16,>T}；
- T ∈ {16,32,64,128}；
- 目标是找稳定区域，不只报单个最优点。

### S4：局部迹与活性

- trace_leak_period ∈ {1,2,4,8,16}；
- activity_radius ∈ {0,1,2,3} 且 `<theta`；
- 画二维热图，并报告 coincidence density，避免把“无更新”误判成机制差。

### S5：第三因子整数比例

- timing_gain:class_gain ∈ {0:1,1:4,1:2,1:1,2:1,4:1,1:0}；
- 报告 δ=0/+/- 频率和正确/错误类分层更新。

### S6：反馈稀疏度

当前 random feedback 为 Bernoulli(0.5)。扩展扫描 p∈{0.05,0.1,0.25,0.5,0.75,1.0}，确保每个隐藏神经元至少一条反馈边；报告 bit 数与性能前沿。

### S7：受体预算与槽位的二维敏感性

- µmax ∈ {2,4,8,16}；
- `receptor_budget_per_input` ∈ {init_mu_max,2,4,µmax}，过滤掉大于 µmax 的组合；
- 固定相同初始化分布，报告 strict accuracy、timing MAE、silent rate、`resource_block_rate`、`receptor_pool_fraction`、µ 边界占比和逐神经元 `Σµ`；
- 绘制预算—槽位二维热图，区分“池约束导致的阻塞”和“单突触槽位导致的饱和”。

参数搜索只使用 validation。主文报告预注册默认值及敏感性区域，不能只展示事后最优组合。

## 8. OOD、鲁棒性与边界

| ID | 扰动 | 网格 | 关键区分 |
|---|---|---|---|
| O1 | 联合时钟平移 | c={1,4,8,16} | 形式等变，应精确不变（相对输出） |
| O2 | 仅数据平移 | ±{1,2,4,8} | 测分布鲁棒，不是形式定理 |
| O3 | jitter | 0–4 step | 局部时刻噪声 |
| O4 | missing event | 0–40% | INF 与静默鲁棒性 |
| O5 | distractor | 首脉冲前/后分别注入 | 检验 cutoff 的选择性 |
| O6 | clock/leak mismatch | train leak 与 test leak 偏差 | 硬件时钟漂移代理 |
| O7 | bit upset | 随机 µ/E 位翻转 | 整数状态容错边界 |

所有 OOD 条件使用同一 ID validation-selected checkpoint，不重新调参。平移导致边界裁剪的样本需单独统计，不能与无裁剪等变测试混合。

## 9. 指标与诊断

### 9.1 行为指标

- strict accuracy（沉默与最早并列均错）；
- all/correct/wrong/emitted timing MAE；
- coverage、conditional accuracy、silent rate、tie rate；
- correct missing、wrong suppression、spikes/sample。

### 9.2 学习机制指标

- coincidence density；
- attempted/applied updates；
- saturation rate；
- resource block rate、receptor pool fraction、receptor conservation error；
- 每个后突触神经元的 `Σµ` 分布及受体从哪些突触迁移到哪些突触的净流量；
- 每层 δ 三值分布；
- µ 直方图、边界占比、每 epoch Hamming distance；
- 随机舍入校准与跨 seed 方差；
- 首脉冲前后候选贡献分解。

### 9.3 资源指标

- wall-clock、samples/s、峰值 RAM/VRAM；
- 前向调用数；
- 整数加法、比较、counter bit、feedback bit、RNG 和 µ 写次数；
- checkpoint 大小；
- 如有硬件，补充能量/样本与面积代理。

## 10. 统计与报告

- smoke test 固定 `master_seed=0`；调参固定使用 `101,202,303`；正式主表与关键消融固定使用 `1000,1001,...,1009`；其余消融固定使用 `1000,...,1004`。不得在看到结果后替换“表现差的种子”。
- 数据划分只使用 `split_seed=1701`，预处理中的随机选择只使用 `preprocess_seed=1702`。它们与训练 seed 解耦；同一数据集的所有方法必须读取同一份 split/preprocess manifest，禁止各自重新随机划分。
- 对每个 `master_seed=s`，子种子固定为：`model=s+11`、`feedback=s+23`、`rounding=s+37`、`trafficking=s+53`、`dataloader=s+71`、`ood=s+89`。统计 bootstrap 固定 `424242`。实际实现若对整数做模运算，必须把变换公式和最终值写入 `seeds.json`。
- 配对比较必须共享 master、split、preprocess 与样本顺序种子；只有被消融的随机机制允许改变相应子种子或开关。
- 调参 seed 与 reporting seed 完全隔离；正式 test 不得参与超参数、epoch、空间分辨率、K 或 T 的选择。
- validation 选择：strict accuracy 最大 → timing MAE 最小 → coverage 最大 → 更早 epoch。
- 恢复该整数 checkpoint 后 test 仅运行一次。
- 报 mean±std、median[IQR]、bootstrap 95% CI。
- 方法差异使用 paired bootstrap CI；辅助 Wilcoxon 做 Holm 校正。
- 同时报实际等价区间：accuracy ±1 percentage point、timing ±0.5 step（再按 T 归一化核验）。
- 失败 seed 不删除；OOM/静默崩溃/零更新均作为结果。
- 多任务结论需层级汇总，不能挑单个显著任务。

## 11. 执行顺序与停止门槛

### Stage 0：形式与 plumbing

完成 F1–F8、seed 分离、配置哈希和 smoke。当前 17 个自动测试与一个受体池版本 smoke 已通过，但 property test/配置哈希仍待补。

### Stage 1：最小机制

运行 E1、E3。若方向干预失败或舍入不校准，停止大规模训练并修正规则。

### Stage 2：任务有效性

构建新增合成任务并运行 shortcut。若所有任务被 linear/MLP 饱和，只保留机制验证，转向复杂度/硬件论文。

### Stage 3：主比较与消融

补齐主表 A 基线，运行 E2、A1–A17、S1–S7。若 full 与删除 E/A/cutoff 无稳定差异，不能主张“时域 Hebb 重用”为必要机制；若适中受体预算相对 A17 没有稳定收益或可解释的资源前沿，则受体池只能作为生物启发的负结果/可选扩展。

### Stage 4：真实数据与效率

实现合规事件展开、streaming trainer 与操作计数；先完成 DVS128 Gesture、SHD，再从 SSC、N-CARS、ST-MNIST 中至少完成两个，随后运行 E6–E8、OOD。至少真实适用性或成本前沿一项必须成立。

### Stage 5：冻结与复核

冻结 commit/config，独立重跑 10 seeds；自动生成表格；逐项更新 `docs/evidence_status.md`。禁止在看到 test 后改默认参数。

## 12. 当前可执行命令

以下入口为 `[NOW]`。正式多种子请使用 reporting seeds `1000–1009`（本会话 E2 主表已填这 10 个 seed；消融仍为 `1000–1004`）。

```bash
pytest -q
python -m compileall -q hts experiments tests
python experiments/sanity_check.py

python experiments/run_e1_direction.py
python experiments/run_e3_rounding.py

python -m experiments.run_timing_baselines --task all --seeds 101,202,303 \
  --out runs/sta_htsl/shortcuts/timing_baselines.json

python -m experiments.run_compare \
  --dataset synthetic --task temporal_xor \
  --methods sta-htsl-rf,frozen,integer-stdp,integer-hebb \
  --seeds 1000,1001,1002,1003,1004 --epochs 20 \
  --receptor_budget_per_input 2 --device cpu \
  --out_dir runs/sta_htsl/e2

python experiments/run_e2_main.py
python experiments/run_e2_credit.py
python experiments/run_e2_resume.py
python experiments/run_oracle.py
python experiments/run_evo.py
python experiments/run_e4_depth.py
python experiments/run_e8_ops.py
python experiments/run_e8_stream.py
python experiments/run_e9_receptors.py
python experiments/run_ood.py
python experiments/run_s1_rounding.py
python experiments/run_s4_trace.py
python experiments/run_s5_gains.py
python experiments/run_s7_budget.py
python experiments/run_ood.py
python experiments/run_ood_ext.py

python -m experiments.run_ablation \
  --tasks temporal_xor,delayed_credit,multi_hop_order \
  --seeds 1000,1001,1002,1003,1004 --epochs 20 --hidden 64 --workers 8 \
  --out_dir runs/sta_htsl/ablations
python experiments/run_ablation_10seed.py

`run_compare.py` 已支持 `sta-htsl-rf/bt/ol`、`frozen`、`integer-hebb`、`integer-stdp`、`integer-resume`、`integer-fd-oracle`、`integer-evolutionary`，以及 `--stream_state`。`hts/events.py`、`hts/shd.py`、`hts/dvs.py`、`hts/ssc.py` 已提供加载、分组划分与首事件量化。E6/E7/SSC 数字见 `experiment_result.md`。

## 13. 预注册结果表

本节原为预注册空表。填入后的数字与 `experiment_result.md` 重复，不再在本文件维护。查阅 `experiment_result.md` 与 `docs/evidence_status.md`。原始 JSON 在 `runs/sta_htsl/`。

## 14. 跨机器执行约定

本节是交给任意实验机器执行的规范。尖括号表示必须由执行者替换的占位符；任何配置、日志或论文表格都不得写入某位用户的 home 目录或依赖当前仓库的绝对路径。

### 14.1 统一路径占位符

| 占位符 | 含义 | 要求 |
|---|---|---|
| `<REPO_ROOT>` | 本仓库根目录 | 必须包含 `hts/`、`experiments/`、`tests/` |
| `<DATA_ROOT>` | 数据持久化目录 | 容量足够；不放进 Git；不同代码 checkout 可只读共享 |
| `<RUN_ROOT>` | 实验产物目录 | 每次运行只新建子目录，不覆盖既有结果 |
| `<CACHE_ROOT>` | 可删除的预处理缓存 | 与 raw data、manifest 分离 |
| `<ENV_NAME>` | Python 环境名 | venv/conda/container 均可，不作平台绑定 |
| `<DEVICE>` | `cpu`、`cuda` 或其他已验证后端 | 正式实验优先统一后端；跨后端结果分表 |
| `<NUM_WORKERS>` | DataLoader worker 数 | 按机器能力设置，并写入 resolved config |

所有脚本都应从 `<REPO_ROOT>` 启动，并通过 `--data-root`、`--run-root`、`--cache-root` 接收路径。配置文件只能存相对路径或上述命令行覆盖值。若集群使用调度器，只把同一条 Python 命令包在 Slurm/PBS/Kubernetes 作业中；研究协议不依赖调度器。

### 14.2 接口状态标记

- `[NOW]`：当前仓库已有入口，可立即执行；
- `[TO-IMPLEMENT]`：本计划规定的统一接口，当前尚不存在或尚未覆盖该数据集；必须先实现并通过第 18 节验收，不能把示例命令当成已有功能；
- `[OPTIONAL]`：只在所有必做实验完成后执行。

当前 `experiments.run_compare` 与 `experiments.run_ablation` 只覆盖已有合成/MNIST 路径。下面的 `prepare_event_data`、`run_protocol`、`aggregate_protocol` 是需实现的目标接口。实现时可以使用不同模块名，但参数、manifest 和输出契约必须等价，并在此文档登记映射。

### 14.3 新机器一次性准备步骤

1. 把仓库复制或 clone 到 `<REPO_ROOT>`，执行 `git rev-parse HEAD`，保存 commit；如果工作树非 clean，保存 `git diff --stat` 和 patch，正式报告不得只写“latest”。
2. 建立独立 Python 环境。环境工具不限，但必须记录 Python、PyTorch、CUDA/ROCm、驱动和关键依赖版本；PyTorch 按目标机器加速后端的官方安装方式安装，不能把某台机器的 CUDA wheel 写死为通用命令。
3. 在 `<REPO_ROOT>` 安装本项目依赖。若事件适配器新增 `h5py`、AEDAT reader 或数据工具，必须先锁定到项目依赖文件；禁止操作者临时安装后不记录。
4. 依次运行以下 `[NOW]` 审计：

   ```bash
   cd <REPO_ROOT>
   pytest -q
   python -m compileall -q hts experiments tests
   python experiments/sanity_check.py
   ```

5. 运行一个 `master_seed=0` 的 CPU smoke 和一个目标 `<DEVICE>` smoke；逐字段比较输出结构、样本数、整数状态约束和守恒误差。浮点 wall-clock 可不同；相同随机算法和后端条件下，离散预测与更新计数应一致。
6. 生成 `<RUN_ROOT>/machine_manifest.json`，至少记录：主机/调度节点匿名 ID、OS、CPU、RAM、GPU 型号与数量、VRAM、驱动、Python、PyTorch、加速库、Git commit、dirty patch hash、时区、启动时间、数据盘类型和环境锁文件 hash。
7. 检查 `<DATA_ROOT>` 与 `<RUN_ROOT>` 可写、空间足够；检查点写入必须先写临时文件再原子改名，防止抢占后留下伪完整文件。

### 14.4 可移植配置原则

每个实验由一个不可变配置文件定义，建议目录为 `configs/experiments/<protocol>/<dataset>/<method>.yaml`。配置至少含：

```yaml
protocol_version: 3.0
dataset: dvs128gesture
representation: expanded_lines
k_events_per_channel: 4
time_steps: 64
spatial_grid: [32, 32]
preserve_polarity: true
model: sta_htsl_rf
epochs: 100
batch_size: 64
early_stopping_metric: val_strict_accuracy
early_stopping_patience: 15
master_seed: 1000
split_manifest: manifests/dvs128gesture/split_seed1701.json
preprocess_manifest: manifests/dvs128gesture/preprocess_<HASH>.json
device: <DEVICE>
num_workers: <NUM_WORKERS>
```

尖括号值必须在启动时解析，最终写入 `config_resolved.yaml`。配置哈希由规范化后的 resolved config、Git commit、split manifest hash 和 preprocess manifest hash共同产生。仅改变输出路径不得改变研究配置哈希。

## 15. 公开事件数据集矩阵与逐项协议

### 15.1 数据集总表

| 数据集 | 模态与时间来源 | 证据等级 | 划分单位 | 本工作测什么 | 必记分层指标 |
|---|---|---|---|---|---|
| DVS128 Gesture | 真实 DVS 视觉事件；动作随时间产生 | Tier 1 必做 | subject，沿用官方 test | 动态手势、首事件学习、时移/照明鲁棒性 | subject、gesture、lighting、事件保留率 |
| SHD | 音频经仿生耳蜗产生的 700 通道脉冲 | Tier 1 必做 | speaker | 语音时序、首脉冲分类、多语言迁移 | speaker、language、class、静默率 |
| SSC | Speech Commands 经相同耳蜗产生的脉冲 | Tier 2 | 官方 split | 更大样本/类别下的可扩展性 | class、duration、事件密度、资源成本 |
| N-CARS | 真实道路 ATIS 事件流 | Tier 2 | recording/drive | 自然背景下二分类与稀疏事件鲁棒性 | class、recording、event-rate bin、balanced accuracy |
| ST-MNIST | 人在事件触觉阵列上书写 | Tier 2 | participant | 跨模态时序学习与参与者泛化 | participant、digit、duration、event density |
| CIFAR10-DVS | 静态 CIFAR-10 图像通过运动转为事件 | Tier 3 control | 固化 sample manifest | 高维事件输入与静态内容对照 | class、保留率、空间压缩损失 |
| N-MNIST | 静态 MNIST 图像经眼跳扫描转为事件 | Tier 3 control | 官方 train/test | 与 Latency-MNIST 的编码差异 | digit、saccade、保留率 |
| DVS-Lip | 真实事件唇读长序列 | Optional | speaker | 长程信用与高类别数 | speaker、word、duration、截断率 |

最低投稿组合为 DVS128 Gesture + SHD +（SSC、N-CARS、ST-MNIST 中至少两个）+ 至少一个 Tier 3 静态事件化对照。只完成 N-MNIST/CIFAR10-DVS 不满足 RQ6。

### 15.2 DVS128 Gesture：必做视觉主实验

1. **测量目标：**检验模型能否从真实异步视觉事件中学习动态手势，`E×A`、首脉冲 cutoff 和受体池是否在跨受试者测试中有贡献。
2. **原始数据：**只从发布方或长期维护镜像取得 AEDAT 与标签文件；保存下载 URL、下载日期、文件大小、SHA-256、许可信息和原始文件清单。不得使用已经切成随机帧、可能混合受试者的第三方版本作为主数据。
3. **切分：**严格沿用官方 subject-disjoint test。用 `split_seed=1701` 从官方 training subjects 中产生 group-stratified validation；先按 subject 分组，再尽量平衡 gesture 和 lighting。保存具体 subject ID，不依赖库的默认划分。
4. **分段：**使用官方 gesture label/timestamp 切出完整手势。禁止把同一手势重叠滑窗后分散到不同 split；若补充材料测试滑窗，所有同源窗口继承同一 recording/subject split。
5. **事件清洗：**检查时间戳单调性、x/y 范围、polarity、空片段、重复事件和标签区间。默认保留 polarity 为独立通道；丢弃事件必须按原因计数。
6. **空间候选：**只在 tuning seeds 上比较 `16×16` 与 `32×32` 固定池化网格；同一网格内按 `(cell, polarity)` 建通道。所有主表 A 方法共享前端。原始 `128×128×2` 只在资源允许时做补充，不因某方法单独降低分辨率。
7. **时间候选：**T∈{32,64,128}，表示为 `first-event` 或 K∈{2,4,8}。以 validation strict accuracy、事件保留率和资源成本的预注册排序选一个主配置，其余作敏感性。
8. **训练：**先运行 frozen/random、shortcut MLP、STA-HTSL-OL、BT、RF；再运行可用整数基线。调参 seeds 为 101/202/303；冻结后 1000–1009 配对运行。
9. **必记数据：**每 split 的 subject/gesture/lighting 数；每样本原始与保留事件数、duration、空通道、截断、碰撞；每 subject/lighting 的 strict accuracy、coverage、timing MAE；训练资源和第 9 节机制指标。
10. **泄漏否决项：**subject 交集非空、从 test 选择 T/K/grid、对不同方法使用不同切段或前端，任一发生则整张表作废。

### 15.3 SHD：必做听觉主实验

1. **测量目标：**检验 700 路稀疏脉冲上的首脉冲分类、说话人泛化、相对时序和 eligibility 长度。
2. **数据来源：**使用 Zenke Lab 发布的 HDF5 与官方校验信息；保存 `times`、`units`、`labels` 的 shape/dtype/范围审计。
3. **切分：**官方 test 永不参与选择。SHD 没有官方 validation；按 speaker 对官方 train 做 group split，`split_seed=1701`。若现有文件未直接携带 speaker metadata，必须从官方 metadata/文件索引恢复；恢复前不得退化为逐样本随机划分并称为主实验。
4. **表示：**原始 700 个 cochlear channels；比较 first-event 和 K∈{2,4,8}。时间单位先保留原值，窗口归一化参数只由 train 决定。不得针对 test duration 单独缩放。
5. **训练和记录：**方法/种子与 DVS128 Gesture 相同；额外记录 English/German、speaker、digit 的混淆矩阵，以及每个通道事件数、样本 duration、事件保留/截断率。
6. **专项实验：**`translation_family` 式全局时间平移、事件 jitter、随机丢事件和 trace leak 扫描；所有扰动由 `ood_seed=s+89` 预生成并由方法共享。
7. **否决项：**speaker 泄漏、使用 test 选择 K/T/epoch、不同方法重算时间归一化，任一发生则主结果无效。

### 15.4 SSC：规模扩展听觉实验

1. 使用官方 train/validation/test，不自行合并后重划。
2. 复用 SHD 完全相同的 HDF5 审计和 700-channel 转换接口；表示超参数可以在 SSC validation 上选择，但不能读取 SSC test。
3. 至少运行 frozen、RF、OL、最佳整数局部基线和一个外部浮点参照；正式 RF/关键对照使用 10 seeds，其余昂贵参照可用 5 seeds但必须标明。
4. 记录 35 类宏平均 F1、strict accuracy、timing MAE、coverage、每类召回、训练吞吐、峰值内存、整数操作/样本、总前向次数和失败/抢占次数。
5. 用相同容量做 SHD→SSC 的规模曲线；样本子集为 train 的 10/25/50/100%，分层且嵌套，子集 manifest 固定，禁止每个比例重新随机抽样。

### 15.5 N-CARS：真实道路事件实验

1. **目标：**检验真实自然背景、可变事件率与类别可能不均衡时的学习质量，不把二分类高 accuracy 当作充分证据。
2. **切分：**优先官方 split；否则按完整 recording/drive 分组生成 manifest。同源连续窗口不得跨 split。
3. **前处理：**保留 polarity；空间网格候选与 DVS128 共用；裁剪/ROI 若由数据发布方提供则沿用，否则固定几何规则并让所有方法共享。
4. **指标：**除 strict accuracy 外必须报告 balanced accuracy、macro-F1、AUROC、每类 coverage、按原始事件率四分位数的性能以及 false-positive/false-negative。
5. **鲁棒性：**按 10/20/40% missing events、jitter 和 polarity flip 扫描；扰动 manifest 固化。
6. **证据限制：**若官方来源、许可或划分无法验证，N-CARS 降为补充结果，不能替代 Tier 1 数据。

### 15.6 ST-MNIST：事件触觉跨模态实验

1. **目标：**检验机制是否不依赖视觉/听觉专用前端，并评估跨参与者手写动作的时间结构。
2. **切分：**participant-disjoint；用固定 participant manifest 创建 train/validation/test。若发布方提供官方 split则优先沿用并记录。
3. **通道：**每个 taxel/事件极性按发布格式映射；绝不先积成静态图再作为 STA-HTSL 主输入。
4. **表示：**first-event 与 K∈{2,4,8}；T∈{32,64,128}。记录笔画 duration、每 taxel 事件分布、事件保留率和 participant-specific 性能。
5. **训练：**与 Tier 1 同种子协议；若数据量较小，所有超参数搜索 trial 数必须在方法间相同，并报告 bootstrap participant-level CI。
6. **分析：**比较 participant-seen 的补充随机划分与 participant-unseen 主划分，但前者只能作为泄漏难度对照。

### 15.7 CIFAR10-DVS 与 N-MNIST：静态内容事件化对照

1. 该对照测量高维输入、事件压缩和首事件表示相对 frame/latency 编码的代价；表题必须写成 event-converted static-image controls。
2. CIFAR10-DVS 使用 `split_seed=1701` 固化 80/10/10 class-stratified sample manifest；同一原始录制的所有派生样本绑定在一起。
3. N-MNIST 保留官方 train/test，train 内固定 validation；记录不同 saccade phase，禁止切分后造成同源样本泄漏。
4. 两者均运行 event-time MLP、frame-accumulation MLP/CNN 和 STA-HTSL。若 frame baseline 显著更优，应如实报告单事件约束的信息损失。
5. 论文表题必须写“event-converted static-image controls”，不得与 DVS128/N-CARS 的 native event camera 结果合并平均。

## 16. 原始数据到单事件输入的通用 SOP

以下步骤对每个数据集、每个表示候选都必须执行；中途任何统计异常先停下审计，不能直接训练。

### 16.1 下载与完整性

1. 在 `<DATA_ROOT>/raw/<dataset>/<release>/` 保存发布方原始压缩包，不改名覆盖旧 release。
2. 在 `raw_manifest.json` 记录 dataset/release、官方页面、直接下载地址、访问日期、许可、引用、文件名、字节数、SHA-256；发布方提供 MD5/SHA 时同时记录。
3. 下载完成后逐文件校验；解压到只读 raw 目录。失败文件移到单独 quarantine，不得让 loader 静默跳过。
4. 统计实际可解析/损坏/空/缺标签样本数。文献中的样本总数只作预期值，实验以 manifest 中实际解析数为准并解释差异。

### 16.2 样本身份与划分冻结

1. 为原始样本建立稳定 `sample_id`，由 dataset release + 原始文件相对路径 + segment index 组成，不能使用遍历顺序。
2. 收集 `label`、`subject/speaker/participant`、`recording/drive`、lighting/language 等 group metadata。
3. 依据第 15 节先分组再分层；执行以下断言：sample ID 无交集、group ID 无不允许的交集、class 非空、派生窗口不跨 split。
4. 输出 `split_seed1701.json`，包含算法名与版本、seed、每 split 的 sample/group/class 清单及 SHA-256。提交小型 manifest 到版本控制；包含隐私或许可受限路径时提交去标识 ID/hash。
5. 后续所有 loader 只读取 manifest，禁止在训练入口调用随机 `train_test_split`。

### 16.3 时间与通道标准化

1. 将每个样本的事件规范为 `(channel, timestamp, optional polarity)`；保留原时间单位和原始排序副本。
2. 检查负时间、非有限值、逆序、越界 channel、重复事件。稳定排序时以原始 index 作为 tie-breaker，并记录修复数。
3. 时间离散化默认采用：对训练期冻结的窗口 `[t_start,t_end)`，`bin=floor((t-t_start)*T/(t_end-t_start))`，裁到 `[0,T-1]`；更改公式属于新 preprocess hash。
4. 对变长完整片段可采用样本内 duration normalization，但必须额外运行保留真实 duration 的对照，确认标签不是由 duration shortcut 单独决定。
5. 视觉/触觉空间池化只能是固定无学习映射；记录从原通道到目标通道的映射表。polarity 默认不合并。

### 16.4 chapter 合规表示

对每个原始通道排序后的事件时刻 `t1≤t2≤...`：

- `first-event`：输出一条线，值为 `t1`；无事件为 `INF`。
- `expanded-lines(K)`：输出 K 条线，第 k 条为 `tk`；不足 K 个用 `INF`，超过 K 的事件计入 truncated，不输入网络。

转换后必须断言每条外部输入线最多一个有限事件。每个 split 记录：

- `raw_events`、`retained_events`、`retained_ratio`；
- `truncated_events`、`truncation_ratio`；
- 多个原始事件落入同一时间 bin 的 `collision_count/rate`；
- `empty_sample_count`、每样本 finite-line density；
- 输入维数、T、K、空间网格、polarity 处理；
- 转换耗时、缓存大小和 preprocess code/hash。

若某 split 的空样本率 >1%、总体事件保留率 <10%，或 test 保留率相对 train 偏移 >10 percentage points，先做表示审计；允许继续，但必须在结果中突出该限制，不能只报 accuracy。

### 16.5 表示选择规则

1. 用 tuning seeds 101/202/303 且只看 train/validation。
2. 候选按以下词典序选择：validation strict accuracy 最大；在差异 ≤1 percentage point 时 retained ratio 更高；再选输入线更少；再选 T/K 更小。
3. 空间 grid、T、K、duration normalization 联合搜索的 trial 总数预先固定并对所有方法一致。推荐先用 frozen/shortcut 做表示筛选，再对选定的少量表示公平调方法；不得为 RF 单独寻找更优前端。
4. 选择后把唯一主表示写入 `representation_lock.json`；test 解锁前检查文件 hash。其余表示只作预注册敏感性分析。

## 17. 每项实验的逐步执行清单

### 17.1 P0：形式正确性与数据管线

1. 运行 F1–F8；保存完整测试日志、耗时和 commit。
2. 对每个数据集读取各 split 的前 32 个、中间 32 个和最后 32 个 sample ID，确认稳定。
3. 对每个表示随机抽取 100 个样本，保存转换前后统计与可读事件摘要；视觉/触觉可另存稀疏事件图，但训练不依赖可视化。
4. 在 CPU 上分别跑 16 train/16 validation 样本、2 epochs；检查 loss/指标为有限值、µ 整数、每步动作范围、受体守恒和 checkpoint 恢复一致。
5. 在目标 device 重复；若预测不一致，记录具体 tensor/step，解决前不得扩展。

### 17.2 P1：shortcut 与任务质量

对每个数据集/主表示按 `master_seed=0` 先运行：majority class、nearest centroid、event-count/duration linear classifier、event-time linear classifier、parameter-matched MLP。记录 train/validation/test 只在锁定后运行的 accuracy、balanced accuracy、duration-only accuracy、event-count-only accuracy。

若 duration-only 或 count-only validation accuracy 接近完整 MLP（差≤1 point），加入匹配 duration/event-count 的控制或在论文中明确 shortcut；若简单模型已饱和，STA-HTSL 的该数据集只作效率/约束代价证据。

### 17.3 P2：调参

1. 冻结每方法相同 trial 数、epoch 上限和 forward-call 预算；将 search space 和 trial 列表写入 `tuning_registry.json`。
2. 每 trial 使用 101/202/303 三个 seeds，依次保存每 epoch validation 指标；不得只保存最佳 seed。
3. 按第 10 节规则选 epoch/config；输出 `selection.json`，含所有候选排序而非只含赢家。
4. 任何人工终止、OOM、NaN、全静默、零更新均写入 registry 并计入预算；修复代码后产生新 protocol revision，不能覆盖失败 trial。

### 17.4 P3：正式主比较

对每个锁定 dataset/representation/method/config：

1. 创建 10 个运行目录，seeds 固定 1000–1009；先检查目录不存在或状态不是 complete，禁止覆盖。
2. 每个 seed 从相同初始样本 manifest 和相同数据顺序子种子启动；在 `status.json` 写 `running`。
3. 每 epoch 记录 train/validation 的第 9 节全部可计算指标、学习率/离散更新尺度、耗时、峰值内存、attempted/applied/blocked updates 和 checkpoint hash。
4. 只按 validation 规则选择 checkpoint；恢复后验证一次 validation 指标与保存时一致。
5. representation 与配置全部锁定后才运行 test 一次；保存逐样本 `sample_id,true_label,prediction,first_spike,tie,silent`，以便配对统计。
6. 写 `status=complete`。若退出异常，写 `failed`、退出码和最后成功 epoch；失败 seed 不删除、不替补。
7. 完成 10 seeds 后运行配对聚合；统计脚本必须按 sample ID 与 seed 对齐，发现缺失立即报错。

### 17.5 P4：消融

1. 关键 A2/A4/A5/A6/A8/A9 和受体池 A15–A17 在 Tier 1 两个数据集及至少一个合成机制任务上用 10 seeds。
2. 其余 A1–A17 在一个非平凡合成任务 + DVS128 或 SHD 上用 seeds 1000–1004。
3. 每个消融从 full 配置复制，只修改登记字段；自动输出 config diff，若 diff 多于预期字段则拒绝启动。
4. 对每个消融记录性能差、机制指标差、资源差与 paired CI；“没有显著差异”不能写成“组件有效”。

### 17.6 P5：参数敏感性

1. S1–S7 使用固定嵌套网格，不以早期好看结果扩展某一方向。
2. 大网格先用 seeds 1000–1002；稳定区边界、默认点和失效点再补到 1000–1004。进入主张的点补到 10 seeds。
3. 每个图同时画 performance、silent/tie、update density、saturation/resource block 和成本，禁止只画 accuracy 最佳区域。
4. 对 DVS128/SHD 至少扫描 T、K、trace leak、µmax、receptor budget；空间 grid 只适用于有空间结构的数据。

### 17.7 P6：OOD 与鲁棒性

1. 从同一锁定 checkpoint 出发，不再训练。
2. 对每个 seed 用 `ood_seed=s+89` 生成 O1–O7 扰动 manifest；所有方法读取完全相同的被扰动 sample IDs 和事件修改清单。
3. 每种强度记录被裁剪/删除/移动/翻转事件数；分别报告无边界裁剪样本和全部样本。
4. 输出性能相对 ID 的绝对值与下降值、participant/subject/event-rate 分层结果，以及 10-seed paired CI。

### 17.8 P7：复杂度和硬件代理

1. 固定 batch、样本、T、输入维数和 device；预热后至少测 5 次，报告 median/IQR。
2. 同时报 wall-clock 与平台无关的操作计数：整数加法、比较、状态读写、RNG、feedback bit、µ 写、峰值 live state bits。
3. CPU/GPU/真实神经形态硬件结果分别成表。GPU 快慢不能直接推导芯片能耗优势。
4. 如在真实硬件部署，另记录量化映射、溢出策略、时钟、功率测量方法、空闲功耗扣除与映射失败率；未部署前只称 hardware-deployable proxy。

## 18. 目标命令接口与验收门

以下均为 `[TO-IMPLEMENT]` 规范接口，不代表当前文件已经存在：

```bash
# 1. 建立/校验 raw manifest，不自动改变 split
python -m experiments.prepare_event_data \
  --dataset dvs128gesture \
  --data-root <DATA_ROOT> \
  --cache-root <CACHE_ROOT> \
  --split-seed 1701 \
  --preprocess-seed 1702 \
  --representation expanded-lines \
  --events-per-channel 4 \
  --time-steps 64 \
  --spatial-grid 32,32 \
  --verify-only false

# 2. 单个锁定配置/种子
python -m experiments.run_protocol \
  --config configs/experiments/main/dvs128gesture/sta_htsl_rf.yaml \
  --data-root <DATA_ROOT> \
  --cache-root <CACHE_ROOT> \
  --run-root <RUN_ROOT> \
  --master-seed 1000 \
  --device <DEVICE> \
  --num-workers <NUM_WORKERS>

# 3. 聚合；只读运行目录，不重新测试模型
python -m experiments.aggregate_protocol \
  --protocol main \
  --run-root <RUN_ROOT> \
  --seeds 1000,1001,1002,1003,1004,1005,1006,1007,1008,1009 \
  --bootstrap-seed 424242 \
  --require-complete true
```

实现上述接口后，必须新增自动测试：

- 同一 manifest 在 Linux/macOS、不同路径下产生相同 sample IDs 与 split hash；
- raw 文件遍历顺序变化不改变 manifest；
- first-event/expanded-lines 的手算小例完全一致；
- 每线最多一个有限事件；INF、碰撞、截断和 polarity 行为有边界测试；
- subject/speaker/recording 泄漏检测能主动失败；
- 断点恢复的最终离散状态与不中断运行一致；
- 同配置哈希不允许覆盖 complete run；
- aggregate 缺任一 seed、逐样本 ID 不对齐或混入不同 config hash 时主动失败。

只有这些测试通过，相关真实事件命令才从 `[TO-IMPLEMENT]` 改为 `[NOW]`。

## 19. 每次运行必须记录的产物

推荐目录契约：

```text
<RUN_ROOT>/<protocol>/<dataset>/<method>/<config_hash>/seed_<master_seed>/
  status.json
  config_resolved.yaml
  command.txt
  environment.json
  git.json
  seeds.json
  raw_manifest_ref.json
  split_manifest_ref.json
  preprocess_manifest_ref.json
  stdout.log
  stderr.log
  history.csv
  checkpoint_best.pt
  checkpoint_best.sha256
  val_metrics.json
  test_metrics.json
  predictions_test.csv
  mechanism_metrics.json
  resource_metrics.json
  failure.json              # 仅失败时
```

字段最低要求：

- `status.json`：created/running/complete/failed、开始/结束时间、退出码、最后 epoch；
- `seeds.json`：master、split、preprocess、model、feedback、rounding、trafficking、dataloader、ood、bootstrap；
- `history.csv`：epoch、split、样本数、strict accuracy、各 timing MAE、coverage、silent/tie、loss 或 score、attempted/applied/blocked、saturation、守恒误差、wall-clock、峰值内存；
- `predictions_test.csv`：sample_id、group_id、label、prediction、所有输出首脉冲、tie/silent、原始/保留事件数；
- `mechanism_metrics.json`：coincidence、E/A/C、δ 分布、µ 分布/迁移、受体池、随机舍入校准；
- `resource_metrics.json`：样本/秒、前向调用、整数操作、比较、RNG、状态/feedback bits、checkpoint bytes、RAM/VRAM；
- `failure.json`：异常类型、traceback、OOM/NaN/全静默/零更新标记、最后可恢复 checkpoint。不得删除失败记录。

所有 JSON/CSV 写入必须带 schema version。聚合表必须能从这些原始产物重新生成，手工复制到 spreadsheet 的数字不能成为唯一记录。

## 20. 完整实验矩阵与数量预算

### 20.1 必做矩阵

| 阶段 | 数据集 | 方法/变体 | seeds | test 使用 |
|---|---|---|---:|---|
| 表示筛选 | 每个 Tier 1/2 | first/K2/K4/K8 + shortcut | 101,202,303 | 否 |
| 主比较 | DVS128, SHD | RF/BT/OL/frozen/整数基线 | 1000–1009 | 锁定后一次 |
| 扩展主比较 | SSC + N-CARS/ST-MNIST 至少其一，且 Tier 2 共至少两个 | RF/OL/frozen/最佳整数基线 | 1000–1009 | 锁定后一次 |
| 静态事件化对照 | CIFAR10-DVS 或 N-MNIST | RF + event/frame shortcut | 1000–1004；关键项补 10 | 锁定后一次 |
| 关键消融 | DVS128, SHD, 一个合成任务 | A2/A4/A5/A6/A8/A9/A15–A17 | 1000–1009 | 同一锁定协议 |
| 其余消融 | DVS128 或 SHD + 一个合成任务 | 其余 A | 1000–1004 | 同一锁定协议 |
| 敏感性 | DVS128, SHD | T/K/trace/µ/budget | 1000–1002，关键点补 5/10 | 默认只 validation；锁定代表点后 test |
| OOD | DVS128, SHD, 至少一个 Tier 2 | O1–O7 | 1000–1009 | 是，不重训 |
| 成本 | 全部主数据 | full + matched baselines | 1000–1004 | 与主测试同样本 |

### 20.2 启动前估算

每批实验先计算并写入 `budget_estimate.json`：配置数 × seeds × epoch 上限 × train 样本数、预计 forward calls、单 run 时间/显存/磁盘、总 GPU-hours/CPU-hours。先用 smoke 的实测时间外推，再加 20% 失败/调度余量。预算不足时按 Tier 1 主比较→关键消融→Tier 2→OOD→大网格顺序缩减；不能减少 seed 后仍把 CI 写成原计划精度。

## 21. 最终审计清单与公开数据来源

提交结果前逐项回答“是/否”，任一“否”都必须在论文局限中出现：

1. 是否至少完成两个 Tier 1 和两个 Tier 2 数据集？
2. 是否把真实事件、耳蜗生成脉冲、静态图像事件化明确分表？
3. 是否所有 subject/speaker/recording split 都无泄漏且有 manifest？
4. 是否 test 只在配置、表示和 epoch 锁定后使用一次？
5. 是否 10 个预注册 reporting seeds 全部保留，包括失败 seed？
6. 是否所有 paired 方法共享样本、split、preprocess 和种子流？
7. 是否报告事件保留/截断/碰撞/空样本，而不只报 accuracy？
8. 是否报告 strict accuracy、timing、coverage、静默/并列、机制和资源指标？
9. 是否 shortcut 基线排除了 duration/event-count 等伪时序线索？
10. 是否每个表格数字都能追溯到 commit、config hash、manifest 和逐样本预测？
11. 是否硬件结论与实际证据等级一致，未用 GPU wall-clock 冒充芯片能效？
12. 是否所有未实现接口仍标记 `[TO-IMPLEMENT]`，没有虚构已运行结果？

优先使用并在论文中引用以下发布页/原论文；执行下载时仍须把当日真实 URL 与校验值写入 raw manifest：

- [DVS128 Gesture 数据与原论文索引](https://neuromorphicsystems.github.io/land/dvs-gesture)
- [Spiking Heidelberg Digits / Spiking Speech Commands 发布页](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)
- [N-CARS 发布页](https://www.prophesee.ai/2018/03/13/dataset-n-cars/)
- [ST-MNIST 原论文](https://arxiv.org/abs/2005.04319)
- [CIFAR10-DVS 发布数据](https://figshare.com/articles/dataset/CIFAR10-DVS_New/4724671)
- [N-MNIST 发布页](https://www.csc.lsu.edu/~saikat/n-mnist/)
- [DVS-Lip 项目页](https://sites.google.com/view/event-based-lipreading)

## 22. 执行记录

预注册正文（§1–§21）按 2026-08-07 锁定。跑完后的数字、分析与未完成项写在 `experiment_result.md`；主张状态写在 `docs/evidence_status.md`。不要在本文件续写结果表。
