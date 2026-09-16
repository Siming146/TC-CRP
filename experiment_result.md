# STA-HTSL 实验报告

> 重写日期：2026-09-09。数字来自 `runs/sta_htsl/` 里已有 JSON，没有重跑。
>
> 本报告只覆盖**事件基整数 STA-HTSL**（每条输入线一个首事件，整数 LLIF，离散三因子更新）。全时步频率编码见 `spike_rt/docs/results.md`。机制承重见 `fast_mech/results/report.md`。闭式 TTFS 解析梯度见 `time_ttfs_ds/results/`。四条线的数字互不覆盖。

## 0. 实验编号对照

预注册把「要回答的科学问题」叫做 RQ，把「具体跑的那一批」叫做 E / A / S / O。同一 RQ 可以对应好几批产物。

| RQ | 实验代号 | 问什么 | 产物目录 | 本报告章节 |
|---|---|---|---|---|
| RQ1 | E1 | 更新会不会把下一次首脉冲推错方向 | `runs/sta_htsl/e1/` | 其它实验 1 |
| RQ2 | E2 主比较；A2/A4/A5 消融 | 资格×活性的时域重合是否必要 | `e2/`、`ablations_10seed/` | 对比实验 2、消融实验 1 |
| RQ3 | E3 校准；A6；S1 | 随机舍入是否按理论概率写入 | `e3/`、`s1/` | 其它实验 2、消融 2、敏感 1 |
| RQ4 | E4 深度；E2 信用变体 | 二值反馈能否支持隐层 | `e4/`、`e2_credit/` | 对比实验 3–4 |
| RQ5 | E8 整窗/流式；E5 真实数据画像；matched SG-BPTT | 整数路径相对连续方法的成本 | `e8/`、`e8_stream/`、`e5_profile/`、`rq5_sgbptt/` | 对比实验 7、其它实验 6–8 |
| RQ6 | E6 SHD；E7 DVS；SSC；Latency-MNIST | 离开合成任务后还能不能学 | `e6_*/`、`e7_*/`、`ssc/`、`mnist_int/` | 对比实验 8–12 |
| RQ7 | E9 受控池；S7；A15–A17 | 有限受体池是否守恒并起作用 | `e9/`、`s7/` | 其它实验 3、消融 2、敏感 2 |

同前向离散基线（frozen、Hebb、STDP、ReSuMe-style、有限差分 oracle、进化搜索）挂在 E2 协议上，产物在 `e2/`、`e2_resume/`、`oracle/`、`evo/`、`evo_e2/`。

相对预注册的缩减（见 `runs/sta_htsl/e2/budget_estimate.json`）：合成主表训练/验证/测试样本 2000/500/500，隐层 64，20 个 epoch。E2 主表与关键消融 reporting seeds 为 `1000–1009`。其余消融、分布外与小网络对照为 `1000–1004` 或 `1000–1002`。旧浮点协议的数字不进入下表。

## 1. 实验数据集

| 名称 | 一句话简介 |
|---|---|
| `temporal_xor` | 两条通道组各自可早可晚，标签等于两组早晚关系的异或；单看一组猜不出类别。 |
| `delayed_credit` | 先出现提示事件，隔一段可控时间再出现配对事件；短间隔与长间隔对应两类。 |
| `multi_hop_order` | 三组事件的先后顺序决定标签（甲-乙-丙 对 丙-乙-甲）。 |
| `coincidence_threshold` | 两组事件要么同时发生、要么错开固定间隔；单独看一组时刻分布几乎一样。 |
| `distractor_after_first` / `translation_family` | 已实现生成器；只做了捷径审计，未做多种子主比较。 |
| `block_swap` / `relative_order` / `interval` | 早期管线任务；捷径显示它们很容易被线性分类器解开。 |
| SHD first-event | Zenke Lab 官方 HDF5；700 路耳蜗通道，每通道只保留最早脉冲并量化到 T=32；20 类口语数字（英/德）。 |
| DVS128 Gesture | 事件相机手势；128×128 降到 32×32×2 极性。主表用每通道 4 条展开线（K=4）。 |
| SSC first-event | 35 类口语词，官方划分；本报告用 first-event、T=32。 |
| Latency-MNIST | 静态图像压力测试：非零像素写成一条延迟事件。不得用来主张「原生时序学习」。 |

合成任务共用设定：64 条输入线、每线最多一个有限事件、两类各约一半样本、窗口 T=32。划分用 `split_seed=1701`，全体 reporting seed 共用同一份 train/validation/test。

SHD：官方 train 8156 / test 2264；validation 由官方 train 按说话人分组得到 6920/1236。MD5 见 `data/raw/shd/zenkelab-2022-12-05/`。ST-MNIST 因数据源登录墙取消。N-CARS 未跑。

## 2. 实验标准

| 名称 | 如何计算 | 如何看最优 |
|---|---|---|
| 严格准确率（strict accuracy） | 输出层谁最先放电就判成哪一类；全静默或两个输出同时最早，一律算错 | 越大越好，1 表示全部判对 |
| 正确类时刻 MAE | 只在判对的样本上，正确类首脉冲时刻与目标时刻的平均绝对误差；单位是仿真步 | 越小越好 |
| coverage | 至少有一个输出放电的样本比例 | 过低说明网络几乎不说话 |
| silent rate | 全部输出都不放电的比例 | 越接近 0 越好 |
| tie rate | 两个输出同时给出最早脉冲的样本比例 | 过高时严格准确率会被压到接近 0 |
| paired bootstrap 95% CI | 同一 master seed 上方法 A 减方法 B，再对差值做 bootstrap | 区间不含 0 才能说稳定更好或更差 |
| 选模规则 | 只看 validation：严格准确率最大，再比时刻 MAE 最小，再比 coverage；恢复该 checkpoint 后 test 只跑一次 | 禁止用 test 选 epoch |

随机舍入校准（E3）：经验更新概率与理论值 `min(1, N·C/D)` 的绝对误差，内点最大误差小于 0.02 视为通过。

方向干预（E1）：晚发且 δ=+1 之后，下次首脉冲时刻不得更晚；早发且 δ=−1 之后，不得更早。10 个 master `1000–1009` 上两条通过率都等于 1 视为通过。

## 3. 实验环境

| 批次 | 机器 | 设备 | 软件 |
|---|---|---|---|
| 合成 E1–E4、消融、S1–S7、OOD、E8、小网络 oracle/进化 | 登记时本机/CPU | CPU | PyTorch；整数状态 int64 |
| SHD / DVS / SSC / Latency-MNIST / E5 画像 | 远端 `snn-dell`，conda 环境 `sta-htsl` | CUDA | Python 3.10 |
| E6 破局探针 | 本机 | RTX 4050 | 工作树含未提交的静默扩容活性门 |
| matched SG-BPTT | 本机 | CPU | Python 3.8.5，PyTorch 2.4.1 |

受体守恒误差在下列已断言的训练 run 上全部为 0：E2 族、消融、敏感性、E6/E7/SSC 主表与消融。E1/E3/E9 为受控脚本，不走完整训练循环。

## 4. 待对比工作

| 代号 | 原论文 / 来源 | 会议或出处 | 代码 | 本工作中的角色 |
|---|---|---|---|---|
| **STA-HTSL-RF** | 本仓库 v0.4.0 主方法 | — | `hts/learning.py` | 整数资格×活性×三因子，随机二值反馈 |
| STA-HTSL-BT | 本仓库转置反馈 | — | 同上 | 用 µ>0 的转置作反馈 |
| STA-HTSL-OL | 本仓库只更新输出层 | — | 同上 | 隐层冻结，检验多层信用 |
| frozen µ | 无学习下界 | — | 同上 | 同一整数前向，µ 初始化后冻结 |
| Integer coincidence Hebb | Hebb, *The Organization of Behavior*, 1949 | 书 | — | 无第三因子，重合则只增强 |
| Integer signed STDP | Bi & Poo, *J. Neurosci.* 1998 | J. Neurosci. 1998 | — | 先后顺序决定 ±1 |
| Integer ReSuMe-style | Ponulak & Kasiński, *Neural Computation* 2010 | Neural Computation 2010 | — | 监督首事件差 × 资格；必须标 style |
| Coordinate FD oracle | 预注册离散 oracle | — | `runs/sta_htsl/oracle/` | 小网络上对单个 µ±1 重放 |
| Integer evolutionary | 预注册 (1+λ) 整数搜索 | — | `runs/sta_htsl/evo/`、`evo_e2/` | 随机合法 ±1，时刻 L1 下降则留下 |
| linear / MLP on times | 非脉冲捷径 | — | `experiments/run_timing_baselines.py` | 检验任务能否被原始时刻向量直接解开 |
| SG-BPTT（匹配前向） | 代理梯度 BPTT 对照 | — | `hts/sgbptt.py` | 与 E2 同数据、同读出；RQ5 成本对照 |

## 5. 对比实验

### 对比实验 1：捷径审计（任务是否过易）

**实验目的：** 在训练整数规则之前，先看「只看事件时刻向量」的简单分类器能拿到多高准确率。如果线性分类器已经接近满分，该任务不能单独支撑「学到了脉冲时序信用」的主张。

**实验流程：** 九个合成任务；seeds `101,202,303`；T=32；majority、group-mean、最近质心、事件数线性、时长线性、时刻线性、两层 MLP。产物：`runs/sta_htsl/shortcuts/timing_baselines.json`。下表是三 seed 平均 test accuracy。

**实验结果：**

| 任务 | majority | 事件数线性 | 时长线性 | group-mean | 时刻线性 | MLP |
|---|---:|---:|---:|---:|---:|---:|
| temporal_xor | 0.500 | 0.500 | 0.500 | 0.505 | 0.518 | **1.000** |
| coincidence_threshold | 0.500 | 0.500 | 0.599 | 0.785 | 0.540 | **1.000** |
| delayed_credit | 0.500 | 0.500 | 0.998 | 0.500 | **1.000** | **1.000** |
| multi_hop_order | 0.500 | 0.500 | 0.500 | **1.000** | **1.000** | **1.000** |
| block_swap | 0.500 | 0.500 | 0.501 | **1.000** | **1.000** | **1.000** |
| relative_order | 0.500 | 0.500 | 0.496 | **1.000** | **1.000** | **1.000** |
| interval | 0.500 | 0.500 | 0.557 | 0.500 | **1.000** | **1.000** |
| distractor_after_first | 0.500 | 0.500 | 0.500 | **1.000** | **1.000** | **1.000** |
| translation_family | 0.500 | 0.500 | 0.501 | **1.000** | **1.000** | **1.000** |

**分析：** 事件数线性都在 0.50，标签不靠「谁脉冲更多」。`temporal_xor` 与 `coincidence_threshold` 的时刻线性分类器接近随机（0.52 / 0.54），适合作为机制任务。`delayed_credit` 的时长线性已达 0.998，间隔本身就能泄露标签。`multi_hop_order` 与多数旧任务可被 group-mean 或线性分类器解到 1.0。九个任务上 MLP 都是 1.0。因此合成主比较只回答「同整数前向下哪种局部规则更好」。

### 对比实验 2：E2 同整数前向主比较

**实验目的：** 在相同整数 LLIF 前向、相同数据划分和相同选模规则下，比较 **STA-HTSL-RF**、frozen µ、Integer signed STDP、Integer coincidence Hebb。预注册成功规则：至少两个非平凡任务上，RF 相对 STDP 与 frozen 的 paired 95% CI 不含 0。

**实验流程：** 任务 `coincidence_threshold`、`delayed_credit`、`multi_hop_order`、`temporal_xor`；master seeds `1000–1009`；T=32，hidden=64，batch=64，20 epochs，CPU。产物：`runs/sta_htsl/e2/e2_results.json`。160 个 run 全部 complete。

**实验结果（test 严格准确率，mean±std，median）：**

| 任务 | **STA-HTSL-RF** | frozen | integer-hebb | integer-stdp |
|---|---|---|---|---|
| temporal_xor | **0.528±0.049，0.521** | 0.043±0.027 | 0.000 | 0.000（silent=1） |
| delayed_credit | **0.988±0.020，1.000** | 0.081±0.041 | 0.000 | 0.000（silent=1） |
| multi_hop_order | **1.000±0.001，1.000** | 0.123±0.089 | 0.000 | 0.000（silent=1） |
| coincidence_threshold | 0.036±0.008，0.037 | 0.036±0.006 | 0.020±0.009 | 0.000（silent=1） |

RF 相对对照的 paired 差（RF − 对照）与 10-seed bootstrap 95% CI：

| 任务 | RF − frozen | RF − STDP | RF − Hebb |
|---|---|---|---|
| temporal_xor | 0.485 [0.444, 0.523] | 0.528 [0.499, 0.557] | 0.528 [0.499, 0.557] |
| delayed_credit | 0.907 [0.875, 0.936] | 0.988 [0.975, 1.000] | 0.988 [0.975, 1.000] |
| multi_hop_order | 0.876 [0.823, 0.927] | 1.000 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| coincidence_threshold | 0.001 [−0.005, 0.006] | 0.036 [0.032, 0.041] | 0.016 [0.007, 0.024] |

**STA-HTSL-RF** 的 test 时刻 MAE / coverage / 并列率 / 末 epoch 平均写入次数：

| 任务 | Correct MAE | Coverage | Tie rate | Updates |
|---|---:|---:|---:|---:|
| temporal_xor | 0.488 | 0.608 | 0.392 | 169.9 |
| delayed_credit | 1.546 | 0.988 | 0.012 | 140.3 |
| multi_hop_order | 0.448 | 1.000 | 0.000 | 91.5 |
| coincidence_threshold | 2.591 | 0.067 | 0.933 | 335.4 |

Integer STDP 四个任务 silent rate=1.0，末 epoch 写入=0。Integer Hebb 在 xor / delayed 上 tie_rate=1.0。

**分析：** 在 `temporal_xor`、`delayed_credit`、`multi_hop_order` 上，RF 相对 frozen 与 STDP 的配对区间都不含 0，满足预注册「至少两个任务」的字面门槛。`temporal_xor` 的时刻线性分类器接近随机（0.518），RF 约 0.53、frozen 约 0.04，这是本报告最干净的同前向增益。`coincidence_threshold` 上 RF 与 frozen 分不开，两者 coverage 都低于 0.08、并列率都高于 0.92。样本数与隐层宽度仍小于预注册全文。

### 对比实验 3：E4 深度 × 二值反馈

**实验目的：** 比较 1–4 层 LLIF 上 **STA-HTSL-RF** 与只更新输出层（OL）。RQ4 的字面门槛：二层以上 RF 相对 OL 有稳定准确率差。

**实验流程：** 任务 `temporal_xor`、`delayed_credit`；L∈{1,2,3,4}；seeds `1000–1004`。产物：`runs/sta_htsl/e4/e4_results.json`。80 个 run complete。µ 槽位数随深度增加：128 / 4224 / 8320 / 12416。

**实验结果（test 严格准确率 mean±std，n=5）：**

| 任务 | 方法 | L=1 | L=2 | L=3 | L=4 |
|---|---|---|---|---|---|
| temporal_xor | **RF** | 0.488±0.027 | **0.539±0.050** | 0.277±0.081 | 0.076±0.058 |
| temporal_xor | OL | 0.488±0.027 | 0.136±0.050 | 0.011±0.002 | 0.003±0.004 |
| delayed_credit | **RF** | **1.000±0.000** | 0.985±0.023 | **1.000±0.001** | 0.398±0.418 |
| delayed_credit | OL | **1.000±0.000** | 0.500±0.000 | 0.400±0.224 | 0.500±0.000 |

RF − OL 的 paired 95% CI：xor 的 L=2/3/4 分别为 0.404 [0.338, 0.451]、0.266 [0.211, 0.338]、0.073 [0.038, 0.126]；delayed 的 L=2/3 不含 0，L=4 为 −0.102 [−0.402, 0.200] 跨 0。

**分析：** 没有隐层时 RF 与 OL 逐 seed 相同。xor 上 L=2 是 RF 最高点；再加深后并列率上升（0.366 / 0.670 / 0.889）。本网格没有把总 µ 数量配平，更深的网络容量更大。

### 对比实验 4：E2 信用变体 BT / OL（10 seeds）

**实验目的：** 把随机反馈换成转置反馈（BT）或只更新输出层（OL）。

**实验流程：** 四个合成任务；seeds `1000–1009`。产物：`runs/sta_htsl/e2_credit/e2_credit_results.json`。RF 数字引用对比实验 2。

**实验结果（test 严格准确率 mean±std）：**

| 任务 | **RF** | BT | OL |
|---|---|---|---|
| temporal_xor | 0.528±0.049 | **0.534±0.060** | 0.166±0.072 |
| delayed_credit | 0.988±0.020 | **1.000±0.000** | 0.410±0.190 |
| multi_hop_order | **1.000±0.001** | **1.000±0.001** | 0.908±0.144 |
| coincidence_threshold | 0.036±0.008 | 0.097±0.037 | **0.118±0.033** |

paired：xor 上 RF−BT 跨 0，RF−OL 为 0.362 [0.291, 0.414]。coincidence 上 BT 与 OL 都高于 RF，coverage 仍约 0.16。

**分析：** xor 上 BT 与 RF 分不开，两者都稳定好于 OL。反馈矩阵的具体形式（随机或转置）在合成主任务上不敏感；「要不要更新隐层」敏感。

### 对比实验 5：Integer ReSuMe-style（E2 协议，10 seeds）

**实验目的：** 加入一条「监督首事件差」局部规则，只改输出层，看它能不能达到 RF。

**实验流程：** 产物 `runs/sta_htsl/e2_resume/e2_resume_results.json`。正确类目标时刻 T/4=8，错误类 3T/4=24。

**实验结果（test 严格准确率 mean±std）：**

| 任务 | ReSuMe-style | **STA-HTSL-RF** | OL | frozen |
|---|---|---|---|---|
| temporal_xor | 0.165±0.064 | **0.528±0.049** | 0.166±0.072 | 0.043±0.027 |
| delayed_credit | 0.500±0.000 | **0.988±0.020** | 0.410±0.190 | 0.081±0.041 |
| multi_hop_order | 0.908±0.144 | **1.000±0.001** | 0.908±0.144 | 0.123±0.089 |
| coincidence_threshold | **0.132±0.036** | 0.036±0.008 | 0.118±0.033 | 0.036±0.006 |

RF − ReSuMe：xor 0.363 [0.306, 0.411]；delayed 0.488 [0.475, 0.500]；multi-hop 0.092 [0.010, 0.178]；coincidence −0.096 [−0.117, −0.075]。

**分析：** 两层网上这条只改输出层的规则和 OL 非常接近。RF 在 xor / delayed / multi-hop 上相对 ReSuMe 的区间不含 0，说明随机二值反馈带来的隐层更新仍然有用。coincidence 上 ReSuMe 点估计更高，并列率 0.821，两条规则都没有真正解开同时性。

### 对比实验 6：小网络坐标有限差分 oracle 与进化搜索

**实验目的：** 在没有隐层的 [64,2] 网络上，用坐标贪心（FD oracle）和随机合法 ±1（进化搜索）衡量局部规则与黑盒搜索的差距。预注册按前向调用次数记账。

**实验流程：** 任务 xor / delayed；seeds `1000–1004`。oracle 产物 `runs/sta_htsl/oracle/oracle_results.json`（约 4.0×10⁴ 次前向/run）。进化产物 `runs/sta_htsl/evo/evo_results.json`（预算约 39680）。局部规则每个 run 只有 620 次前向。

**实验结果（test 严格准确率 mean±std，n=5）：**

| 任务 | **STA-HTSL-RF** | ReSuMe-style | FD oracle | evolutionary | frozen |
|---|---|---|---|---|---|
| temporal_xor | 0.488±0.027 | **0.579±0.109** | 0.412±0.092 | 0.554±0.021 | 0.269±0.082 |
| delayed_credit | **1.000±0.000** | **1.000±0.000** | 0.800±0.274 | 0.500±0.000 | 0.238±0.078 |

把同一进化规则放到 E2 的两层 [64,64,2] 上（`runs/sta_htsl/evo_e2/evo_e2_results.json`）：xor 0.203±0.078，delayed 0.378±0.180，都低于两层 RF（0.528 / 0.988）。`evo_e2/` 与小网络 `evo/` **都没有** multi-hop / coincidence 的产物。

**分析：** 没有隐层时，xor 上 ReSuMe 与随机搜索都高于 RF；delayed 上 RF/ReSuMe 顶满，进化搜索停在 0.500。两层网上随机 ±1 搜不到 RF 的隐层结构。这张表不能外推成「进化搜索全面更强」。

### 对比实验 7：matched SG-BPTT（RQ5 精度对照）

**实验目的：** 在与 E2 **相同数据划分、相同读出、相同预算** 下，跑一条浮点代理梯度 BPTT，作为成本前沿的精度坐标。主张是成本对照，精度上 SG 可以更高。

**实验流程：** `hts/sgbptt.py` 上的匹配对照；seeds `1000–1009`。产物 `runs/sta_htsl/rq5_sgbptt/`。调参仅用 seed 1000 的 lr×τ 网格，选定 lr=0.01、τ=2.0。

**实验结果（test 严格准确率）：**

| 任务 | **STA-HTSL-RF**（E2） | SG-BPTT | paired Δ（RF−SG）95% CI |
|---|---|---|---|
| temporal_xor | 0.528±0.049 | **1.000±0.000** | [−0.501, −0.443] |
| delayed_credit | **0.988±0.020** | 0.902±0.206 | [−0.019, 0.233] |
| multi_hop_order | **1.000±0.001** | **1.000±0.000** | [−0.001, 0.000] |
| coincidence_threshold | 0.036±0.008 | **0.752±0.079** | [−0.761, −0.671] |

能耗代理（Horowitz ISSCC 2014，45 nm，**代理不得写成实测**；数字取自 `sgbptt_matched_results.json` 的 `energy_proxy`）：整数侧 13833.6 pJ/sample（13.8 nJ），SG 1890189 pJ/sample（1.89 μJ），比值 136.6。整数前向是 135696 次加法 + 2640 次比较；SG 合计约 4.11×10⁵ MAC/sample（含前向与反向）。

**分析：** xor 与 coincidence 上 SG 精度明显更高。delayed 上 RF 点估计更高但区间跨 0。RQ5 只能写成「运算类型 / 位宽 / 稀疏 ±1 写入 / 能耗代理」的前沿，不能写成精度优于 BPTT。

### 对比实验 8：E6 SHD first-event（10 seeds）

**实验目的：** 官方 Spiking Heidelberg Digits 上，用与合成主表相同的整数前向，检查 RF 能否超过简单时刻分类器。

**实验流程：** 700 通道 first-event，T=32；网络 [700,64,20]；θ=(8,4)；方法 RF / OL / frozen 以及后补的 BT / Hebb / STDP / ReSuMe；seeds `1000–1009`。产物 `runs/sta_htsl/e6_shd/e6_shd_results.json`、`e6_methods/e6_methods_results.json`。表示筛选 K∈{1,2,4,8} 在 `e6_repr/`。

**实验结果：**

同一 first-event 时刻向量上的捷径（test）：majority 0.049；时长线性 0.078；最近质心 0.277；时刻线性 0.394；**时刻 MLP 0.475**。

整数 LLIF（10 seeds，test）：**七个方法严格准确率全部 0.000**。RF / OL / ReSuMe / STDP 的 silent rate=1.0；frozen / Hebb 的 tie rate=1.0。BT 是唯一非全零点估计（约 0.010，coverage 0.2）。四种表示（K=1/2/4/8）validation 与 test 全部 0、全部静默。

**分析：** 时刻 MLP 0.475 说明类别信息还在 700 维时刻向量里。整数网络提出了更新候选，实际写入为 0，输出要么全静默要么全并列。换 K 线展开救不活。RQ6 在 SHD first-event 上未达到「优于简单首事件基线」的门槛。

### 对比实验 9：E7 DVS128 Gesture

**实验目的：** 真实事件相机手势数据上检验同一套整数规则。

**实验流程：** 按录制者划分 912/264/288；32×32×2 极性。first-event 主表在 `e7_dvs/`（5 seeds，RF/OL/frozen）。表示筛选锁定 **expanded-lines K=4**（`e7_repr/representation_lock.json`）。锁定表示上 7 方法 × 10 seeds 在 `e7_methods/`。

**实验结果：**

first-event 捷径全部贴多数类 0.167（时刻 MLP 也是 0.167）。first-event 上 RF test 0.032±0.044，coverage 0.38。

expanded k=4、10 seeds、test 严格准确率：

| **BT** | **STA-HTSL-RF** | OL | ReSuMe | frozen / hebb / stdp |
|---:|---:|---:|---:|---:|
| **0.123±0.043**（cov 0.970） | 0.107±0.060（cov 0.789） | 0.022±0.028 | 0.015±0.021 | 0.000 |

RF − frozen +0.107 [0.070, 0.140]；RF − ReSuMe +0.092 [0.058, 0.124]；RF − OL +0.085 [0.038, 0.124]；RF − BT −0.016 [−0.050, 0.021]（跨 0）。

**分析：** K=4 让 DVS 从近乎静默变成高覆盖学习。RF 显著高于 frozen / Hebb / STDP / ReSuMe / OL；BT 与 RF 分不开。全体仍低于多数类 0.167：学习循环健康，表示层信息不够。与 SHD「换表示也不放电」形成对照。

### 对比实验 10：SSC first-event 规模阶梯

**实验目的：** 35 类口语词上检查「是不是数据量不够」。

**实验流程：** `runs/sta_htsl/ssc/`；嵌套子集 10/25/50/100%（n_train 7424–75264）；RF / OL / frozen；seeds `1000–1004`。表示筛选 `ssc_repr/`：K=1/2/4/8 的 val 准确率全部 0，锁定 first-event。

**实验结果：** 四个规模 × 三个方法 **全部 0.000**。frozen：coverage 0.001、tie 0.999；RF/OL：silent=1.0。p100 捷径：**时刻 MLP 0.132**，majority 0.038，35 类随机约 0.029。

**分析：** 样本扩大十倍不改变全静默。与 SHD 同型：捷径证明表示里有类别信息，整数网络不放电。

### 对比实验 11：Latency-MNIST 压力测试（5 seeds）

**实验目的：** 高维静态图像写成延迟事件，检验扇入压力。预注册规定：不得用于支持原生时序学习。

**实验流程：** 8000/1000/2000；网络 [784,64,10]；`runs/sta_htsl/mnist_int/`。

**实验结果（test，5 seeds）：**

| 方法 | 严格准确率 | coverage |
|---|---:|---:|
| STA-HTSL-OL | **0.0968±0.008** | 0.996 |
| **STA-HTSL-RF** | 0.0007±0.002 | 0.016 |
| frozen | 0.0003±0.000 | 0.002 |

**分析：** OL 高覆盖放电，准确率等于 10 类随机（0.10）。RF 进入近全静默。与 700 路扇入的 SHD 同模式。`fast_mech` 上同表示的线性/MLP 读出为 0.856 / 0.883，信息在时刻向量里，整数时间码没有神经元间分辨。

### 对比实验 12：SHD 破局探针（1 seed，本地）

**实验目的：** 判别「降低隐层阈值或放大受体预算」能否打破 SHD 全静默。

**实验流程：** `runs/sta_htsl/e6_breaklock/`；θ∈{2,8} × budget∈{2,8}；seed 1000；6 epochs。判别规则预先写死。代码版本是本地工作树（含静默扩容活性门），与远端 E6 历史产物不完全相同。

**实验结果：** 四组全部 LOCKED。第 1 个 epoch 有发放和写入，第 2 个 epoch 起全静默、写入 0、池空闲约 0.999。放大池不改变形态。

**分析：** 包线超参破不了死锁。本探针与远端旧版「池被写空」的形态不同，归因不能直接接到论文第 6 节，只能作为机制观察。

## 6. 消融实验

### 消融实验 1：关键机制开关（合成，10 seeds）

**实验目的：** 一次只改一个开关。RQ2 字面门槛：至少两个非平凡任务上，full 相对关键删减的 paired 95% CI 不含 0。

**实验流程：** 任务 xor / delayed / multi-hop；变体 full、window、no-A、include-post、det-round、output-only、timing-only、zero-3rd；seeds `1000–1009`。产物 `runs/sta_htsl/ablations_10seed/ablation_10seed_results.json`。full 与 E2 RF 逐 seed 一致。

**实验结果（test 严格准确率 mean±std，n=10）：**

| 任务 | **full** | window | no-A | include-post | det-round | output-only | timing-only | zero-3rd |
|---|---|---|---|---|---|---|---|---|
| temporal_xor | 0.528±0.049 | 0.353 | 0.211 | 0.470 | 0.050 | 0.166 | **0.658±0.087** | 0.043 |
| delayed_credit | 0.988±0.020 | 0.874 | 0.506 | 0.000（全静默） | 0.081 | 0.410 | **0.994±0.017** | 0.081 |
| multi_hop_order | **1.000±0.001** | **1.000** | **1.000** | 0.667 | 0.253 | 0.908 | **1.000** | 0.123 |

full − 变体（xor）：window +0.175 [0.112, 0.236]；no-A +0.318 [0.272, 0.361]；include-post +0.058 [0.013, 0.105]；output-only +0.362；zero-3rd +0.485；timing-only **−0.130** [−0.191, −0.065]（关掉类别项后 xor 更高）。

**分析：** xor 与 delayed 上，活性门、泄漏资格、首脉冲冻结、隐层更新、第三因子都必要。multi-hop 上若干删减仍满分，该任务不能单独证明开关必要。timing_only 在 xor 上反超，说明默认 1:1 的类别项在这个任务上偏强。

### 消融实验 2：舍入、受体预算、µmax、泄漏（5 seeds）

**实验流程：** `runs/sta_htsl/ablations/`。A12：µmax=2。A14：leak_period=64（窗口内不泄漏）。

**实验结果（test 严格准确率，n=5）：**

| 任务 | **full** | det-t1 | tight 池 | unconstrained | A12 µmax=2 | A14 关泄漏 |
|---|---|---|---|---|---|---|
| temporal_xor | 0.539±0.050 | 0.540 | 0.578 | 0.545 | **0.618±0.052** | 0.501 |
| delayed_credit | 0.985±0.023 | 0.500 | **1.000** | 0.953 | 0.993 | 0.819 |
| multi_hop_order | **0.999±0.002** | 0.200 | **1.000** | **1.000** | 0.804±0.363 | **1.000** |

**分析：** 保持 coincidence_threshold=1 时，确定舍入在 delayed / multi-hop 上弱于随机舍入，xor 上分不开。tight 相对 unconstrained 只在 delayed 上稳定更好（+0.047）。xor 上 µmax=2 稳定高于默认 8。delayed 上关掉泄漏会掉点。

### 消融实验 3：真实数据关键开关（10 seeds）

**实验流程：** SHD 用 first-event，DVS 用锁定的 k=4；seeds `1000–1009`。产物 `e6_ablations/`、`e7_ablations/`。

**SHD：** full 与 9 个变体严格准确率全部 0.000、silent=1.0。唯一例外：`no_activity_gate` 逃离全静默（silent 1→0，coverage 0→0.225），acc 仅 0.014，仍低于 20 类随机 0.05。

**DVS k=4**（full = 0.107±0.060）：

| 变体 | acc | ΔAcc（full−变体） | CI95 |
|---|---:|---:|---|
| timing_only | **0.120** | −0.014 | [−0.064, 0.034] |
| window | 0.097 | +0.010 | 跨 0 |
| include-post | 0.088 | +0.018 | 跨 0 |
| no-A | 0.015 | **+0.092** | [0.043, 0.132] |
| output-only | 0.022 | **+0.085** | [0.038, 0.124] |
| det-round | 0.000 | **+0.107** | [0.069, 0.141] |
| 三档受体预算 | 0.107 | 0 | 逐 seed 与 full 相同 |

**分析：** DVS 上随机舍入、活性门、多层信用是强必要组件。SHD 上几乎所有开关都锁在全静默，去掉活性门反而逃逸——与 DVS「A 必要」相反。合并解读：SHD 的死锁是 E×A 门控与守恒仲裁在静默输出下的耦合；DVS 上 A 在过滤噪声事件。

## 7. 参数敏感性分析

敏感性网格用 **validation** 看地形，test 只核对默认点（µmax=8，budget=2，N/D=1/64，trace=4，radius=1，θ=(8,4)，T=32）。默认点 test：xor 0.538±0.052，delayed 0.993±0.013。seeds `1000–1002`，3 个 seed **不够用来改默认超参**。

### 参数敏感性 1：S1 舍入尺度

产物 `runs/sta_htsl/s1/s1_results.json`。xor 上 N=1、D=64 的 val 0.563，是 N=1 这一行最高；N=4、D=16 均值更高但标准差 0.108。更新次数随 D 增大而减少（N=1 时 502 / 327 / 167 / 98 / 51）。delayed 在多数格子接近满分；更新过密（N=4、D=16）掉到 0.763±0.236。

### 参数敏感性 2：S7 µmax × 受体预算

产物 `s7/s7_results.json`。xor 网格最高 val 在 µmax=2、budget=2（0.629），方向与 A12 一致。delayed 上最松的 (16,16) 落到 0.931。阻塞率为 0 后再加大预算，三个 seed 的数字与较小未阻塞预算逐 seed 相同。

### 参数敏感性 3：S5 时序增益与类别增益

产物 `s5/s5_results.json`。只保留类别项（0:1）时两个任务都接近全并列。xor 上时序权重大于类别（2:1 / 4:1）给出本网格最高 val 0.617。sign 饱和后，再加大已占优的一侧，δ 不再改变，会出现逐 seed 完全相同的格子。

### 参数敏感性 4：S4 资格泄漏与活性半径

产物 `s4/s4_results.json`。xor 最高格就是默认 (4,1)。trace=16 时 xor 仍大量更新但准确率掉到约 0.20；delayed 几乎不再更新，停在 0.500。radius=3 在 delayed 上会让个别 seed 落到机会水平。

### 参数敏感性 5：S2 µ 分辨率与初始化

产物 `s2/s2_results.json`。init=0 时两个任务 silent_rate=1.0，20 个 epoch 回不来。init=1 是本网格里两个任务都可用的初始化。init=2 或 4 时 delayed 贴近机会水平。

### 参数敏感性 6：S6 反馈稀疏度

产物 `s6/s6_results.json`。delayed 从 p=0.05 到 0.75 接近满分，全连接（p=1）掉到 0.559。xor 在 p=0.10–0.75 之间 val 停在 0.56–0.61。S6 使用 Bernoulli 并补边；E2 默认使用 randint(0,2) 且不补边，两套抽样不完全相同。

### 参数敏感性 7：S3 膜泄漏、窗口与阈值

产物 `s3/s3_results.json`。xor 在 T=32、θ=(8,4) 给出窗口轴和阈值轴的最高点；leak=1 的 val（0.603）略高于默认 4。T=16 对 delayed 停在 0.500。隐层阈值收到 4 时 xor 约 0.22；放到 16 时三个 seed 里有一个接近全并列。

## 8. 其它实验

### 其它实验 1：E1 单突触方向干预

产物 `runs/sta_htsl/e1/e1_summary.json`。10 个 master，每 seed 1920 条轨迹。`passed=true`。晚发增强后「不变晚」通过率 1.0；早发减弱后「不变早」通过率 1.0。中位时刻：晚发前 16.0、增强后 7.0；早发前 4.5、减弱后 7.0。RQ1 的最小证据成立。

### 其它实验 2：E3 随机舍入校准

产物 `e3/e3_summary.json`。128 格 × 100,000 次抽样。内点平均绝对误差 0.00091，最大 0.00474，`passed=true`（阈值 0.02）。RQ3 的校准门通过。

### 其它实验 3：E9 受控受体池竞争

产物 `e9/e9_summary.json`。单个后神经元、8 条入突触、三相（增强 A → 减弱 B → 再增强 A）。全部预算守恒误差=0，无一次 Σµ 超过总预算。tight（总预算 8）在池空时完全插不进；组 B 内吞 4 个单位后转给组 A。unconstrained 先顶到单突触 µmax，多出的预算留在池里。

### 其它实验 4：合成任务 O1–O7 分布外

产物 `ood/ood_results.json`、`ood_ext/ood_ext_results.json`；同一份 RF checkpoint；seeds `1000–1004`。

- **O1** 联合时钟平移：准确率逐 seed 不变。
- **O2** 输入平移 s=8：xor 落到 0.492。
- **O3/O4** jitter / 丢事件：xor 准确率上升，同时并列率下降（扰动把并列拆开）。
- **O5** 干扰事件插在已有事件之前：xor 准确率 0、并列率 1；插在之后与干净测试相同。
- **O6** 评估时改泄漏：leak=1 时 xor 升到 0.609；leak=16 与 64 在 T=32 窗口内准确率逐 seed 相同。
- **O7** µ 位翻转 p=0.01：破坏守恒（平均误差约 12），xor/delayed 明显掉点。

真实事件上的 OOD 跑数已落在 `runs/sta_htsl/ood_real/`（SHD/SSC 各 10 seeds 的 RF checkpoint），尚未聚合成与合成 O1–O7 同格式的总表，本报告不引用未聚合数字。

### 其它实验 5：形式测试组 F

`pytest` 覆盖最小门、LLIF 顺序、整数闭包、原子更新、因果资格、首脉冲冻结和受体守恒。条数随测试模块增加，以当次运行为准，不要引用历史上的 17 / 50 / 64。

### 其它实验 6：E8 整窗操作计数

产物 `e8/e8_results.json`。默认 E2 结构（T=32、L=2、W=64）单样本：整数加法 135696，比较 2640，整窗轨迹 8320 个 int64（约 65 KiB）。加法随 T 线性增长、随层宽近似平方增长。宽度 256、T=32、L=2：加法 542736。

### 其它实验 7：E8 流式活体

产物 `e8_stream/e8_stream_results.json`。打开 `stream_state` 后，峰值活体 int64 在 T=16/32/64/128 上完全相同。默认结构 batch=64 时活体 299392，对整窗轨迹 532480。T=16 且 L≥2 时活体可以大于整窗磁带，因为重合张量仍是 `batch × n_out × n_in`。禁止把「对 T 不增长」写成绝对 O(1) 内存。

### 其它实验 8：E5 真实数据成本画像

产物 `e5_profile/e5_profile_results.json`。1 epoch、batch=32、seed 1000：

| 数据集 | 网络 | wall/epoch | 峰值 GPU | 整数加法/前向 |
|---|---|---:|---:|---:|
| mnist [784,64,10] | 15,560 µ | 78.6s | 43MB | 51.9M |
| shd [700,64,20] | 46,080 µ | 62.5s | 39MB | 47.1M |
| dvs k4 [8192,64,11] | 532,672 µ | 25.2s | 428MB | 528.8M |
| ssc [700,64,35] | 46,620 µ | 685.7s | 39MB | 48.2M |

扇入越大加法越多；DVS k=4 的 8192 路把单次前向加法推到 5.29×10⁸。部署画像是「低显存、算力瓶颈」。

## 9. 本报告未覆盖或未完成的项

- N-CARS 未下载未跑。
- ST-MNIST 因官方下载源变成登录页而取消。
- 真实芯片功耗 / RTL 未做。
- 合成 OOD 与多数敏感性仍是 3–5 seeds。
- `ood_real/` 有 checkpoint，缺与合成协议对齐的聚合表。
- spike_rt、fast_mech、time_ttfs_ds 见各自报告，禁止把它们的准确率写进上表当作 STA-HTSL 主方法数字。
