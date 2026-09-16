# Chapter 5. STA-HTSL 的生物启发、生物合理性与竞争逻辑硬件部署

本章回答三个彼此独立的问题：

1. STA-HTSL 是否受生物机制启发？
2. STA-HTSL 是否可以被视为具有生物合理性的学习系统？
3. 离线训练完成后，STA-HTSL 是否可以部署到基于空间—时间原语和竞争逻辑设计的推理硬件？

三个问题的判定标准不同。生物启发关注机制的来源，生物合理性关注这些机制能否由真实神经系统获得和执行，硬件可部署性关注训练后的推理网络能否被构造性映射为有限硬件。一个结论不能替代另一个结论。

本章使用以下硬件定义：

> **Hardware-deployable** 指能够利用空间—时间原语设计一套基于竞争/竞速逻辑的硬件，并把离线训练后冻结的网络至少在推理层面部署到该硬件。该定义不要求学习过程已经片上实现，也不等于硬件已经制造或已经证明能效优势。

---

## 1. 网络与分析边界

### 1.1 推理网络

STA-HTSL 的推理网络是一个前馈整数首脉冲网络。外部输入由事件时刻表示，每条输入线在一个推理窗口内至多产生一个事件。第 $l$ 层第 $c$ 个神经元接收上一层事件 $u_j^{(l)}(t)$，通过非负整数突触状态 $\mu_{c,j}^{(l)}$ 积累膜状态：

$$
V_c^+(t)=V_c(t-1)+\sum_j\mu_{c,j}u_j(t).
$$

其中，$V_c(t)$ 是非负整数膜状态，$u_j(t)\in\{0,1\}$ 表示输入线 $j$ 在时刻 $t$ 是否产生事件，$\mu_{c,j}\in\{0,\ldots,\mu_{\max}\}$ 是训练后冻结的突触效能单位数。

膜状态在指定泄漏拍执行单位泄漏：

$$
V_c^-(t)=
\begin{cases}
\max(V_c^+(t)-1,0),&(t+1)\bmod \ell_c=0,\\
V_c^+(t),&\text{otherwise},
\end{cases}
$$

其中，$\ell_c$ 是整数泄漏周期。随后进行阈值发放和硬重置：

$$
s_c(t)=\mathbf 1[V_c^-(t)\ge\theta_c],
\qquad
V_c(t)=
\begin{cases}
0,&s_c(t)=1,\\
V_c^-(t),&s_c(t)=0.
\end{cases}
$$

其中，$\theta_c$ 是整数阈值，$s_c(t)$ 是二值输出事件。执行顺序固定为：

```text
accumulate → leak → threshold → hard reset
```

分类由输出层的唯一首脉冲决定。若所有输出均沉默，或多个输出在最早时刻并列，则模型拒绝预测并将该样本计为错误。

### 1.2 学习机制

训练时，每个突触维护前突触资格计数 $E_j(t)$，每个后突触神经元产生近阈值活动门 $A_c(t)$：

$$
E_j(t)=\max(E_j(t-1)-L_E(t),0)+u_j(t),
$$

$$
A_c(t)=\mathbf 1[V_c^-(t)\ge\theta_c-r_c].
$$

其中，$L_E(t)\in\{0,1\}$ 表示该时刻是否发生资格泄漏，$r_c$ 是近阈值活动半径。二者在突触处形成局部重合：

$$
C_{c,j}=\sum_{t\le \hat t_c}E_j(t)A_c(t),
$$

其中，$\hat t_c$ 是神经元 $c$ 的首脉冲时刻；首脉冲产生后，$C_{c,j}$ 停止累积。

输出层第三因子为三值信号：

$$
\delta_c=\operatorname{sign}
\left[
\alpha_t(\hat t_c-t_c^*)+\alpha_c q_c
\right]
\in\{-1,0,+1\},
$$

其中，$t_c^*$ 是目标时刻，$q_c$ 是类别相关的增强或抑制符号，$\alpha_t$ 和 $\alpha_c$ 是整数增益。隐藏层通过固定二值反馈获得三值信用信号。

随机舍入将 $C_{c,j}$ 转换为原子更新候选。增强候选从局部受体池中取得一个单位，减弱候选向池中释放一个单位：

$$
\mu_{c,j}\leftarrow\mu_{c,j}+d_{c,j},
\qquad d_{c,j}\in\{-1,0,+1\},
$$

$$
R_c+\sum_j\mu_{c,j}=B_c.
$$

其中，$R_c$ 是后突触神经元 $c$ 的空闲受体池，$B_c$ 是短时固定资源预算。

### 1.3 推理部署边界

训练结束后，$\mu$、$\theta$、$\ell$ 和网络连接全部冻结。推理硬件只需要执行第 1.1 节的前向过程，不需要执行训练规则。

| 状态或参数 | 推理硬件是否需要 |
|---|---:|
| 冻结后的 $\mu$ | 是 |
| 阈值 $\theta$、泄漏周期 $\ell$ | 是 |
| 网络拓扑和推理窗口 $T$ | 是 |
| 膜状态 $V$ | 是 |
| 首脉冲状态和输出竞争 | 是 |
| 资格 $E$、活动门 $A$、重合 $C$ | 否 |
| 第三因子 $\delta$ 和反馈矩阵 | 否 |
| 随机舍入和受体池仲裁 | 否 |
| 标签、目标时刻和 validation 协议 | 否 |

因此，学习规则是否已经片上实现与冻结网络是否能在硬件上推理是两个不同问题。

---

## 2. Bio-inspired：成立

Bio-inspired 的判定标准是：模型的关键机制是否来自明确的生物现象，并且这种对应关系是否实际影响了模型设计。

### 2.1 事件通信与首脉冲

生物神经元以动作电位事件通信，刺激强度和输入结构能够影响首脉冲潜伏期。STA-HTSL 用事件时刻传递信息，并以输出首脉冲完成决策，属于明确的神经时间编码启发。

这种启发不意味着真实神经系统只使用首脉冲。频率、burst、相位和群体时序可以与首脉冲编码共存。因此，首脉冲是本文选择的计算抽象，而不是对全部神经编码的排他性主张。

### 2.2 积分、泄漏、阈值和复位

LLIF 保留了神经元的四个功能结构：输入积分、状态泄漏、阈值发放和发放后恢复。整数周期泄漏和硬清零是为了满足离散状态与硬件构造要求，不是对离子通道和动作电位形状的复现。

### 2.3 Hebbian coincidence 与三因子学习

前突触资格 $E$ 保存近期输入痕迹，后突触活动 $A$ 表示神经元接近发放的局部状态，$E\times A$ 表示该突触与后神经元发放准备状态的时间重合。第三因子再决定增强或减弱方向。这一结构对应 neo-Hebbian 三因子学习的一般思想：局部 pre/post 活动先留下资格，随后由调制信号决定是否固化变化。

### 2.4 有效受体占用与局部资源竞争

$\mu$ 不是抽象实数权重，而是离散的有效突触占用单位。增强消耗局部池中的一个单位，减弱释放一个单位。该解释进一步导出了守恒、资源阻塞和异突触竞争，而不仅是对变量重新命名。

局部受体池借鉴了突触间竞争有限受体或突触构件的生物学思想。真实 AMPAR 动力学包含扩散、结合、内吞、外排、受体亚型和树突空间结构，本文只保留有限资源重分配这一计算机制。

### 2.5 生物启发映射

| 生物现象 | STA-HTSL 机制 | 对模型设计的实际影响 |
|---|---|---|
| 动作电位事件 | 离散事件线 | 通信值由事件时刻而非连续激活表示 |
| 首脉冲潜伏期 | TTFS 读出 | 分类由最早输出决定 |
| 膜积分与泄漏 | 整数 LLIF | 前向只保留有界整数状态 |
| Hebbian pre/post 相关 | $E\times A$ | 只有具有时间重合的突触获得更新资格 |
| 神经调制 | 三值 $\delta$ | 局部资格与任务方向分离 |
| 突触受体变化 | µ 的 $-1/0/+1$ | 权重更新离散且有界 |
| 局部构件竞争 | $R+\sum\mu=B$ | 一个突触增强会占用其他突触可用资源 |
| 侧抑制的功能抽象 | 严格首脉冲竞争 | 唯一早到事件获胜，并列被抑制；当前未显式建模抑制神经元 |

这些机制共同决定了前向状态、学习变量和更新约束，因此 STA-HTSL 可以被准确称为 biologically inspired。

---

## 3. Biological plausibility：组件级部分成立

Biological plausibility 比 bio-inspired 要求更高。需要判断真实神经系统是否可能在正确的位置和时间获得更新所需信号，以及模型是否依赖明显的外部算法过程。

### 3.1 局部可塑性核具有合理性

资格 $E_j$ 只依赖突触 $j$ 的过去输入，活动门 $A_c$ 只依赖后神经元 $c$ 的膜状态。二者可以在突触 $(c,j)$ 附近结合，不需要读取其他突触的精确权重，也不需要实值梯度。

µ 的原子变化和局部资源守恒同样具有明确的空间局部性。一个后突触神经元只需要维护自身受体池以及所属突触的占用，不需要访问全网络总资源。

因此，`eligibility × postsynaptic state × modulatory sign` 可以被视为具有生物合理性的粗粒化局部 plasticity kernel。

### 3.2 监督第三因子缺少直接生物对应

当前 $\delta_c$ 依赖数据集标签、每类目标时刻和输出类别索引。模型没有说明真实生物回路如何为每个类别神经元计算“早了或晚了几拍”，也没有说明如何把精确的目标类别信号送到正确输出单元。

三因子学习的形式具有生物依据，但当前监督第三因子的具体来源仍是算法设计。不能因为局部资格合理，就把整个监督学习系统称为端到端 biologically plausible。

### 3.3 隐层信用仍是工程抽象

固定二值反馈避免了实值权重对称，但仍需要一套反馈拓扑，把输出层三值信号传播到隐藏层。固定随机反馈比精确梯度传输更弱，却不等于已经发现对应的生物信用分配通路。

`binary_transpose` 还需要读取前向连接是否非零；`binary_random` 则需要解释随机反馈连接如何形成并稳定存在。两者目前都是需要实验验证的计算假设。

### 3.4 当前软件执行不是在线生物过程

当前代码先保存完整窗口的输入、电位和脉冲轨迹，再回放轨迹计算 $E$、$A$ 和 $C$。这些量在数学依赖上是因果的，但执行方式不是突触随事件在线更新的生物过程。

此外，同一 batch 的全部轨迹由更新前的 µ 产生，随后却按样本顺序修改共享 µ。后处理样本因此使用 stale trajectory，最终状态还可能依赖 batch 内顺序。这是软件训练协议，不是生物在线学习模型。

### 3.5 生物合理性判定表

| 组件 | 判定 | 主要依据或缺口 |
|---|---|---|
| 事件与首脉冲 | 部分合理 | 生物系统存在时序编码，但不限于单首脉冲 |
| 整数 LLIF | 功能级合理 | 保留积分—阈值结构，动力学并非生物物理模型 |
| $E\times A$ | 相对合理 | 所需变量在突触前后局部可获得 |
| 首脉冲后冻结 $C$ | 启发性较弱 | 缺少发放后资格瞬时停止的直接机制 |
| 三值调制形式 | 部分合理 | 增强/减弱调制方向可解释 |
| 标签化 $\delta_c$ | 不充分 | 精确类别和目标时刻来自外部监督器 |
| 二值隐藏层反馈 | 假设性 | 缓解 weight transport，但生物通路未建立 |
| µ 原子更新 | 粗粒化合理 | 可对应离散受体/槽位变化，不是一分子一单位 |
| 局部受体池 | 部分合理 | 有有限资源竞争依据，但空间与分子动力学过度简化 |
| 完整训练系统 | 不足以称端到端 plausible | 包含轨迹回放、batch、标签和算法化反馈 |

综上，最准确的表述是：

> STA-HTSL contains partially biologically plausible local plasticity components, but its end-to-end supervised credit-assignment system remains an algorithmic abstraction.

---

## 4. Hardware-deployable：推理层面成立

### 4.1 部署对象

硬件部署对象是训练后冻结的推理制品：

$$
\mathcal M=
\left(
T,
\{n_l\},
\{\mu^{(l)}\},
\{\theta^{(l)}\},
\{\ell^{(l)}\},
\text{topology},
\text{input contract},
\text{readout contract}
\right).
$$

其中，$T$ 是有限推理窗口，$n_l$ 是各层规模，$\mu^{(l)}$ 是冻结的非负整数突触配置，$\theta^{(l)}$ 和 $\ell^{(l)}$ 分别是阈值和泄漏周期。所有维度、参数和运行时间均有限。

### 4.2 空间—时间原语与竞争逻辑基础

[(Newtonian) Space-Time Algebra](<(Newtonian) Space-Time Algebra.pdf>) 把事件值定义为 $\mathbb N_0\cup\{\infty\}$，其中 $\infty$ 表示事件不发生。其最小实现基包含：

| 原语 | 语义 | 硬件解释 |
|---|---|---|
| $+1$ | 事件延迟一个单位 | 延迟单元 |
| $a\wedge b$ | 输出更早事件 | first-arrival/min 竞争单元 |
| $a\prec b$ | $a$ 严格早于 $b$ 时放行 $a$ | strict-before 门或先到抑制单元 |

论文证明这三个原语可以构造其余二元空间—时间原语。[Smith, *Space-Time Computing with Temporal Neural Networks*](<Smith - Space-Time Computing with Temporal Neural Networks.pdf>) §2.9 进一步说明 Race Logic 可以用常规 CMOS 实现，并用逻辑跳变的到达时刻编码和处理信息。书中 §7.5.2 的 lateral inhibition 则直接给出 k-WTA/tk-WTA：早到事件继续传播，晚到事件被抑制。

这些结果提供了推理硬件的事件、先后比较和竞争基础。LLIF 还含有膜状态，因此完整硬件使用的是：

```text
space-time primitives
    + bounded counter/thermometer state
    + reset and phase-control state
    + static event routing
```

本文不把有状态 LLIF 错误地称为只由三个无状态门组成。

### 4.3 输入事件映射

每个外部输入 $x_j\in\{0,\ldots,T-1,\infty\}$ 对应一条事件线。有限值由相对 `START` 信号的事件到达时刻表示，$\infty$ 表示窗口结束前没有事件。

原生事件传感器可以直接产生事件。若输入来自普通帧，编码器需要先把数值转换为事件时刻。编码器是否集成到同一芯片是系统边界问题，不改变冻结神经网络核心的映射。

### 4.4 µ 映射为单位事件路径

软件中的 $\mu_{c,j}$ 表示输入事件对神经元 $c$ 贡献多少个单位膜状态。硬件可以为每个突触预留 $\mu_{\max}$ 条 unit-token 路径，只启用前 $\mu_{c,j}$ 条：

```text
input event j
    ├── gate 1 ── unit token
    ├── gate 2 ── unit token
    ├── ...
    └── gate mu_max ── unit token

enabled gates = mu[c,j]
```

这样，$\mu=k$ 不需要执行一般整数乘法，而是让同一输入事件产生 $k$ 个单位贡献。训练后 µ 固定，因此启用门可以由配置位控制，也可以在固定模型 ASIC 中被常量折叠。

### 4.5 LLIF 映射为有界状态宏单元

每个神经元维护有界膜状态 $V_c$。在状态提交后，未发放神经元满足 $0\le V_c<\theta_c$；单拍临时工作范围最多为：

$$
0\le V_c^{\mathrm{work}}
\le \theta_c-1+n_{\mathrm{in}}\mu_{\max}.
$$

因此膜状态和单拍工作状态都可以使用有限位宽。

硬件严格执行：

```text
for logical tick t:
    q = count all enabled unit tokens arriving at t
    V_work = V + q

    if leak_tick(t) and V_work > 0:
        V_work = V_work - 1

    if V_work >= theta:
        emit spike at logical time t
        V = 0
    else:
        V = V_work
```

其中，unit-token 归并实现累积，有限相位计数器产生泄漏拍，温度计阈值线实现 `V>=theta`，发放事件控制复位。

### 4.6 层间时序映射

当前软件在每个逻辑 `step` 内依次计算所有层，使上一层在时刻 $t$ 产生的事件能够在同一逻辑时刻进入下一层。物理门存在传播延迟，因此硬件将一个逻辑拍划分为固定微相位：

```text
logical tick t
    phase 0: accept input events
    phase 1: evaluate layer 1
    phase 2: evaluate layer 2
    ...
    phase L: evaluate output layer
    commit: advance to tick t+1
```

物理执行时间与逻辑时间的关系可写为：

$$
\tau(t,l)=tP+p_l,
$$

其中，$P$ 是一个逻辑拍包含的物理微相位数，$p_l$ 是第 $l$ 层的固定相位。逻辑解码器只输出宏拍编号 $t$，从而保持软件的离散时刻语义。

### 4.7 内部重复发放

外部输入线每窗口至多一个事件，但内部 LLIF 神经元硬重置后可能再次发放。硬件可以把这些事件视为同一物理线上的连续 volleys，或为第 $k$ 次发放使用独立 spike-order rail。

因为推理窗口有限，单神经元最多产生有限次事件，最坏上界不超过 $T$。因此内部重复发放增加资源，但不破坏构造的有限性。

### 4.8 严格首脉冲竞争

硬件首先为每个输出类别锁存第一次事件：

```text
if output_event[c] and not first_valid[c]:
    first_valid[c] = 1
    first_time[c] = current_logical_tick
```

令无事件输出的时刻为 $\infty$。对类别 $c$ 定义：

$$
m_{-c}=\bigwedge_{d\ne c}z_d,
\qquad
w_c=z_c\prec m_{-c},
$$

其中，$z_c$ 是类别 $c$ 的首脉冲，$m_{-c}$ 是其他类别中的最早事件，$w_c$ 是获胜输出。

- 若 $c$ 唯一最早，则 $w_c=z_c$；
- 若多个类别最早并列，则所有相关 $w_c=\infty$；
- 若全部沉默，则所有 $w_c=\infty$。

因此，$\wedge$ 树和 $\prec$ 门可以精确实现当前 strict TTFS 读出，不需要在外部处理器上执行普通 `argmin`。

### 4.9 推理硬件结构

```text
event input + START
          │
          ▼
static routing and µ-gates
          │
          ▼
bounded LLIF layer 1
          │
          ▼
bounded LLIF layer 2 ... L
          │
          ▼
per-class first-event latches
          │
          ▼
MIN tree + STRICT_BEFORE competition
          │
      ┌───┴────┐
      ▼        ▼
   class id  abstain
```

该结构就是训练网络在竞争逻辑硬件上的推理形态。

---

## 5. 构造性等价与成立条件

### 5.1 可部署命题

对任意满足以下条件的训练后网络：

1. $T$、层数、神经元数和连接数有限；
2. $0\le\mu\le\mu_{\max}<\infty$；
3. 阈值、泄漏周期和所有状态范围有限；
4. 网络是前馈结构；
5. 单拍操作顺序固定；
6. 输入满足单事件线契约；

存在一个有限的“空间—时间竞争原语 + 有界状态宏单元”硬件，使其对每个合法输入产生与软件相同的内部脉冲、输出首脉冲、沉默/并列状态和分类结果。

### 5.2 等价理由

µ-gate 为每个输入事件产生与软件 $\mu$ 完全相同的单位贡献数。LLIF 宏单元按相同顺序执行累积、泄漏、阈值和复位，因此在相同初始状态下，每一逻辑拍的膜状态和输出事件均与软件一致。

对时间步归纳可以得到单层完整脉冲序列一致；对网络层归纳可以得到所有层脉冲序列一致。最后，first-event latch 和 $\wedge/\prec$ 竞争网络产生与 `strict_first_spike_predictions` 相同的分类、沉默和并列结果。

所有维度和状态均有有限上界，因此所需事件线、配置位、状态位和竞争单元数量有限。这构成推理层面的 hardware-deployability。

### 5.3 必须固定的部署语义

模型导出文件必须明确记录：

```text
T and logical tick definition
layer sizes and connectivity
mu, mu_max, theta and leak_period
initial membrane state
within-tick operation order
inter-layer microphase order
counter overflow behavior
window reset behavior
silence encoding
earliest-tie policy
input line and output class mapping
```

硬件不得自行改变累积与泄漏次序、阈值边界、复位时机、层间同拍传播或并列策略。否则部署的是另一个模型。

### 5.4 当前证据边界

构造性映射证明的是网络在定义上可以部署，不证明：

- 当前仓库已经包含自动硬件编译器；
- 已经生成 RTL 或微码；
- 已经在 FPGA/ASIC 上运行；
- 该实现一定比 CPU/GPU 更快；
- 该实现一定更省面积或能量；
- 学习规则也可以在同一硬件上执行。

因此当前可以使用 `hardware-deployable at inference`，不能使用 `hardware-deployed`、`on-chip learning demonstrated` 或 `energy-efficient hardware`。

---

## 6. 从可部署设计到真实硬件的验证路径

### 6.1 模型导出

实现机器无关的 inference manifest，只导出冻结的 µ、阈值、泄漏、拓扑、窗口和读出规则。导出器同时计算状态位宽、单位事件路径数和 fan-in/fan-out，并拒绝无界或不符合输入契约的配置。

### 6.2 竞争逻辑中间表示

建议使用以下中间表示节点：

```text
EVENT_INPUT
DELAY
MIN
STRICT_BEFORE
MU_GATE
TOKEN_MERGE_COUNT
BOUNDED_COUNTER
PHASE_COUNTER
THRESHOLD_EVENT
RESET
FIRST_EVENT_LATCH
WINDOW_END
```

`DELAY`、`MIN` 和 `STRICT_BEFORE` 对应 $+1$、$\wedge$ 和 $\prec$。计数、阈值和复位节点构成 LLIF 的有限状态宏单元。

### 6.3 Bit-accurate 等价验证

在 RTL 之前先实现逐事件竞争逻辑模拟器，并与当前 PyTorch 前向逐拍比较：

- 同拍多个输入；
- 恰好达到阈值；
- 泄漏拍同时有输入；
- 发放后重新积累；
- 多层同逻辑拍传播；
- $\mu=0$ 和 $\mu=\mu_{\max}$；
- 全部输出沉默；
- 两类或多类最早并列。

只有当所有神经元的脉冲、首脉冲、valid、silent、tie 和分类逐样本完全一致时，才能称 lowering 已被实现验证。

### 6.4 RTL/FPGA 与资源测量

完成等价模拟后，再实现参数存储、µ-gate、LLIF 状态、微相位控制和 strict-WTA。FPGA/ASIC 实验至少记录：

- LUT/FF/BRAM 或门数/面积；
- 最高时钟频率；
- 事件吞吐与样本延迟；
- fan-in/fan-out 和路由占用；
- 静态/动态功耗与能量/样本；
- 硬件分类结果与软件结果的一致性。

这些测量用于回答硬件是否高效，不用于定义网络是否可部署。

---

## 7. 统一结论与论文措辞

### 7.1 三个问题的最终回答

| 问题 | 回答 | 边界 |
|---|---|---|
| 是否 bio-inspired？ | **是** | 生物机制提供设计动机，但模型不是生物物理复现 |
| 是否 biologically plausible？ | **组件级部分成立** | 局部 plasticity kernel 较合理；监督第三因子和隐藏层信用仍是算法抽象 |
| 是否 hardware-deployable？ | **推理层面成立** | 存在有限构造性竞争逻辑映射；尚未完成真实硬件部署和能效测量 |

### 7.2 推荐表述

当前可以写：

- “STA-HTSL is biologically inspired by first-spike computation, local eligibility, three-factor modulation, and finite receptor competition.”
- “Its local plasticity kernel is partially biologically plausible, whereas supervised credit assignment remains algorithmic.”
- “The frozen inference network is constructively hardware-deployable onto a bounded-state space-time competition-logic architecture.”
- “The strict TTFS decoder is exactly realizable with min and strict-before competition primitives.”
- “Training is performed offline; hardware deployability refers to inference.”

当前不能写：

- “The complete system is biologically plausible.”
- “The learning rule has been deployed on chip.”
- “The network has already been deployed on FPGA/ASIC.”
- “The design is energy-efficient or low-power.”
- “The stateful LLIF network consists only of three stateless STA gates.”

---

## 参考资料

1. J. E. Smith, [(Newtonian) Space-Time Algebra](<(Newtonian) Space-Time Algebra.pdf>), 2020：空间—时间函数、原语、最小实现基和前馈组合框架。
2. J. E. Smith, [*Space-Time Computing with Temporal Neural Networks*](<Smith - Space-Time Computing with Temporal Neural Networks.pdf>)：Race Logic、事件 volley、TNN 神经元与 k-WTA/tk-WTA 竞争。
3. W. Gerstner et al., [“Eligibility Traces and Plasticity on Behavioral Time Scales: Experimental Support of NeoHebbian Three-Factor Learning Rules”](https://pubmed.ncbi.nlm.nih.gov/30108488/), *Frontiers in Neural Circuits*, 2018。
4. J. Frémaux and W. Gerstner, [“Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules”](https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/), *Frontiers in Neural Circuits*, 2016。
5. V. Anggono and R. L. Huganir, [“Regulation of AMPA Receptor Trafficking and Synaptic Plasticity”](https://pmc.ncbi.nlm.nih.gov/articles/PMC3392447/), *Current Opinion in Neurobiology*, 2012。
6. J. Triesch, A. D. Vo, and A.-S. Hafner, [“Competition for Synaptic Building Blocks Shapes Synaptic Plasticity”](https://elifesciences.org/articles/37836), *eLife*, 2018。
