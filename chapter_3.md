# Chapter 3. 基于时空代数原语的 LIF 学习机制：µ-权重的因果更新

承接 [chapter_1.md](chapter_1.md) 的原语体系与 [chapter_2.md](chapter_2.md) 的 s-t LIF 构造。本章目标：

> **仅用 s-t 代数原语与整数状态**，设计一套能对每个突触权重 $\mu\in\mathbb{N}_0$ 进行有效更新的学习机制。该机制不依赖浮点梯度，不违反 LIF 前向的因果与平移不变约束，并与 HTSL 的第三因子语义对齐。

核心策略：**把 HTSL 的连续更新量 $G$ 转化为对 $\mu$ 的离散计数调整**（$\mu \leftarrow \mu \pm 1$），通过**局部因果资格迹**与**随机舍入**实现。所有逻辑由 $\{+1,\wedge,\prec\}$、`COUNTER`、`THERM` 与 µ-gate 构成。

---

## 0. 学习问题的纯原语表述

### 0.1 前向回顾（chapter_2 §1）

对突触 $j$，输入事件 $x_j\in S$ 经 $\mu_j$ 份扇出注入电位总线；LIF 体在时钟节拍 $t=0,\ldots,T-1$ 下运行：

$$
V_t = \text{hard-reset}\bigl(\max(V_{t-1} + I_t - \mathbb{1}_{L_t},\,0)\bigr),\qquad
I_t = \sum_j \mu_j u_{j,t}.
$$

输出 $z=\min\{t:V_t\ge\theta\}$（或 $\infty$）。

### 0.2 训练目标（第三因子）

对每个输出神经元 $c$，目标时刻 $t^\star_c\in S$，定义时刻误差

$$
e_c = \frac{\hat t_c - t^\star_c}{T},\qquad
\delta_c = \alpha_t\, e_c + \alpha_c\, s^{\mathrm{cls}}_c,
$$

其中 $s^{\mathrm{cls}}_c\in\{+1,-1\}$ 为类符号（正确类 $+1$）。  
**任务**：更新突触 $\mu_{j,c}$ 使得未来同一输入下 $\hat t_c$ 更接近 $t^\star_c$。

### 0.3 纯原语约束

| 约束 | 含义 |
|------|------|
| **无浮点** | 不能存储或传播 $\eta G$ 等实数；只能对 $\mu$ 做整数加减 |
| **局部因果** | 突触 $j$ 的更新只能依赖 $x_j$ 的历史、LIF 体的电位/发放历史、以及标量 $\delta$ |
| **µ 非负** | $\mu\in\mathbb{N}_0$，不能为负；兴奋路径 $\mu>0$ |
| **可配置** | 更新后须能重新映射到 chapter_2 §3 的扇出份数 |
| **$\infty$ 哨兵** | 沉默（$\hat t=\infty$）与未发放目标须能处理 |

---

## 1. 学习机制总览：离散三因子 Hebb

```text
全局误差信号 δ_c (标量, {+1,-1,0})
        │
        ▼
[局部资格迹 E_j(t)] ◄── x_j 事件历史 (延迟线 + 衰减计数)
        │
        ▼
[后突触活性 A(t)] ◄── V_t 温度计码 h_{θ-k..} (接近阈值)
        │
        ▼
[重合检测 C_j] = BEFORE/AND(E_j, A) 的累积
        │
        ▼
[更新方向 D_j] = sign(δ_c) × C_j
        │
        ▼
[随机/确定性舍入] ──► µ_{j,c} ← µ_{j,c} ± 1 (或保持)
```

---

## 2. 局部资格迹：因果事件历史

### 2.1 定义

对突触 $j$，维护一个**整数资格计数** $E_j\in\mathbb{N}_0$：

$$
E_j(t) = \max\bigl(E_j(t-1) - \mathbb{1}_{L^{\mathrm{tr}}_t},\ 0\bigr) + u_{j,t},
$$

其中 $L^{\mathrm{tr}}$ 是资格泄漏节拍（周期 $\ell_{\mathrm{tr}}$），与电位泄漏节拍独立。

- $u_{j,t}=1$ 时 $E_j$ 增加；
- 每 $\ell_{\mathrm{tr}}$ 步 $E_j$ 减 1（不低于 0）；
- $E_j$ 越大，表示突触 $j$ 近期越活跃。

**s-t 实现**：`COUNTER(K_tr)` + 事件注入 + 泄漏节拍门控。泄漏条件 $E_j>0$ 由温度计码译码 $h^{\mathrm{tr}}_1$ 给出。

### 2.2 时间对齐的替代实现

若不允许泄漏计数器（简化硬件），可用**延迟线窗**：

$$
E_j^{\mathrm{win}}(t) = \bigvee_{k=0}^{K-1} (x_j + k \equiv t),
$$

即“突触 $j$ 在过去 $K$ 步内是否发放过”。  
本章默认使用**泄漏计数器**版本，因其更接近 HTSL 的指数迹语义。

---

## 3. 后突触活性：电位接近阈值的温度计区间

HTSL 的后因子 $\sigma'(V)$ 在 $V$ 接近 $\theta$ 时最大。纯原语下：

$$
A(t) = \bigvee_{k=\theta-r}^{\theta} h_k(t),
$$

其中 $r$ 为活性半径（常取 1 或 2），$h_k$ 为电位温度计码（chapter_2 §1.4）。

- $A(t)=1$ 当且仅当电位处于“即将发放”区间；
- 发放后硬重置 $V\leftarrow0$，故 $A(t)$ 在发放瞬间之后立即变 0，天然实现 **first-spike truncation**（见 §4.2）。

---

## 4. 重合检测与更新方向

### 4.1 局部重合累积

对突触 $j$、输出神经元 $c$，定义**重合计数** $C_{j,c}\in\mathbb{N}_0$：

$$
C_{j,c} = \sum_{t=0}^{\hat t_c} E_j(t)\cdot A_c(t),
$$

其中求和在硬件中由**时钟驱动**：每步若 $E_j>0$ 且 $A_c=1$，则 `COUNTER` 加 1。

- 求和上限 $\hat t_c$ 由首个发放事件截断；
- 若 $\hat t_c=\infty$，则累积整个窗口 $T$。

### 4.2 首脉冲截断（first_spike_only）

发放事件 $s_c=1$ 触发：

1. 硬重置 $V\leftarrow0$（chapter_2 §1.3）；
2. 冻结 $C_{j,c}$ 的进一步累积（门控时钟）；
3. 记录 $\hat t_c = t$。

这与 HTSL 实现中 `active = (ti <= first_t)` 的掩码语义一致。

### 4.3 更新方向

$$
D_{j,c} =
\begin{cases}
+1 & \delta_c > 0 \ \text{且}\ C_{j,c} > 0,\\
-1 & \delta_c < 0 \ \text{且}\ C_{j,c} > 0,\\
0 & \text{否则}.
\end{cases}
$$

- $\delta_c>0$：预测过晚，需**增强**近期对发放有贡献的突触；
- $\delta_c<0$：预测过早，需**减弱**；
- $C_{j,c}=0$：突触未参与本次发放，不更新。

---

## 5. 离散舍入：从重合计数到 µ 的整数调整

### 5.1 为什么需要舍入

经典 HTSL 更新 $W \leftarrow W + \eta G$ 中，$G$ 为实数。纯原语下 $\mu\in\mathbb{N}_0$，必须将 $C_{j,c}$ 转化为 **0/±1** 的离散动作。

### 5.2 方案 A：确定性阈值

$$
\Delta\mu_{j,c} =
\begin{cases}
+1, & C_{j,c} \ge C_{\mathrm{th}},\\
-1, & C_{j,c} \ge C_{\mathrm{th}} \ \text{且}\ \delta_c<0,\\
0, & C_{j,c} < C_{\mathrm{th}}.
\end{cases}
$$

- 简单、可复现；
- 学习率由 $C_{\mathrm{th}}$ 与 batch 大小隐式控制；
- 风险：对 $C$ 的尺度敏感，需归一化 $C_{\mathrm{th}}$。

### 5.3 方案 B：随机舍入（推荐）

用伪随机数生成器（经典状态机侧允许）产生 $r\in[0,1)$，更新概率

$$
p_{j,c} = \min\Bigl(1,\ \eta\cdot \frac{C_{j,c}}{C_{\max}}\Bigr).
$$

$$
\mu_{j,c} \leftarrow
\begin{cases}
\mu_{j,c}+1, & \text{w.p. } p_{j,c} \ \text{且}\ \delta_c>0,\\
\mu_{j,c}-1, & \text{w.p. } p_{j,c} \ \text{且}\ \delta_c<0 \ \text{且}\ \mu_{j,c}>0,\\
\mu_{j,c}, & \text{otherwise}.
\end{cases}
$$

- 期望更新 $\mathbb{E}[\Delta\mu] \propto \eta C_{j,c}$，恢复 HTSL 的线性语义；
- 硬件友好：随机舍入可用线性反馈移位寄存器（LFSR）实现；
- 支持 batch 平均：多样本累积 $C$ 后再舍入，或每样本独立舍入。

### 5.4 批量累积（可选）

若 batch 大小 $B>1$，可在状态机侧维护**批累积计数** $C^{\mathrm{batch}}_{j,c}=\sum_b C^{(b)}_{j,c}$，然后：

- 确定性：$\Delta\mu = \mathrm{round}(\eta C^{\mathrm{batch}} / B)$；
- 随机：以 $p=\min(1,\eta C^{\mathrm{batch}}/B)$ 执行 ±1。

纯原语下推荐**每样本随机舍入**，避免大整数除法。

---

## 6. 空间信用分配（多层网络）

### 6.1 输出层

输出神经元 $c$ 的 $\delta_c$ 直接由时刻误差给出（§0.2）。

### 6.2 隐层信用

隐层无直接目标时刻，需从输出层传播学习信号。纯原语下：

**方案：离散化误差反向传播**

1. 输出层更新后，计算**离散化误差信号** $\tilde\delta^{(L)}_c = \mathrm{sign}(\delta_c)\in\{+1,-1,0\}$；
2. 通过固定反馈连接（或转置权重，见下）传播到隐层神经元 $k$：

$$
\tilde\delta^{(L-1)}_k = \bigoplus_c \tilde\delta^{(L)}_c \cdot F_{c,k},
$$

其中 $F_{c,k}\in\{0,1\}$ 为二值反馈连接，$\bigoplus$ 为**饱和加法**（多个 +1 或 -1 抵消，结果限幅在 $\{-1,0,+1\}$）。

- **实现**：用 `COUNTER` 收集 +1/-1 事件，再用 `THERM` 在 $\pm1$ 处检出；
- **反馈矩阵**：$F$ 可为 $W^T$ 的二值化（`credit_mode=exact` 的离散版），或固定随机二值矩阵（`credit_mode=random`）。

### 6.3 二值化说明

将连续 $\delta$ 二值化为 sign 会丢失幅度信息，但：

- 保留方向（早/晚）；
- 与随机舍入结合后期望更新仍近似线性；
- 大幅降低硬件复杂度。

若需保留幅度，可用**多电平 $\delta$**（如 $\{-2,-1,0,1,2\}$），代价是更多状态位。

---

## 7. 完整学习循环（一个 batch）

```mermaid
flowchart TB
  subgraph FORWARD["前向：chapter_2 s-t LIF"]
    X["输入事件 x_j∈S"] --> FANOUT["µ_j 份扇出"]
    FANOUT --> LIF["LIF 体: V 计数/泄漏/硬重置"]
    LIF --> Z["输出 z∈S"]
  end

  subgraph TRACE["局部资格迹"]
    X --> ECOUNT["E_j: 泄漏计数器"]
    LIF --> A["A(t): 温度计码 θ-r..θ"]
  end

  subgraph COINCIDENCE["重合检测"]
    ECOUNT --> C["C_j,c = Σ E_j·A_c"]
    A --> C
  end

  subgraph ERROR["第三因子"]
    Z --> ERR["e = (z - t★)/T"]
    ERR --> DELTA["δ_c = α_t·e + α_c·s_cls"]
  end

  subgraph UPDATE["离散更新"]
    C --> ROUND["随机/确定性舍入"]
    DELTA --> ROUND
    ROUND --> MU["µ_{j,c} ← µ ± 1"]
  end

  MU -.->|重新配置| FANOUT
```

### 伪代码（状态机侧）

```text
# 前向（纯原语，chapter_2）
run_LIF_forward(u_t) -> z, V_history, fire_times

# 局部迹与活性（纯原语，与前向并行）
for t in 0..T-1:
    for each synapse j:
        E_j = leak_decay(E_j) + u_j[t]
    for each neuron c:
        A_c[t] = any(h_k[t] for k in theta-r..theta)
        if fire_c[t]:
            truncate C_j,c accumulation at t

# 误差与第三因子（状态机）
e = (z - t_star) / T
delta = alpha_t * e + alpha_c * s_cls

# 更新（状态机）
for each synapse j, neuron c:
    if C_j,c > 0:
        if delta > 0:
            mu_j,c = min(mu_max, mu_j,c + stochastic_round(eta * C_j,c))
        elif delta < 0:
            mu_j,c = max(0, mu_j,c - stochastic_round(eta * C_j,c))
```

---

## 8. 与仓库 HTSL 实现的映射

| 本章纯原语机制 | 仓库 `HTSLTrainer` 对应 |
|----------------|-------------------------|
| $\mu_{j,c}$ | `layer.fc.weight[j,c]`（浮点，可量化为整数） |
| $E_j(t)$ | `pre_e`（指数衰减资格迹，`trace_mode=causal`） |
| $A_c(t)$ | `post = beta * clamp(1-beta*|v_pre - v_th|)`（三角 surrogate） |
| $C_{j,c}$ | `grad_acc` 中的 `einsum("bo,bi->oi", local_post, pre_e)` |
| 随机舍入 | 未实现；仓库用浮点 `lr * grad_acc` |
| $\delta_c$ | `delta = timing_scale * err + class_sign_alpha * cls_term` |
| 首脉冲截断 | `active = (ti <= first_t)` |
| 空间信用 | `credit_mode=exact/random/output_only` |

**关键差异**：仓库用浮点连续更新；本章将其离散化为对 $\mu$ 的整数调整。两者在期望更新量上可对齐。

---

## 9. 纯原语学习的性质与保证

### 9.1 因果性

- $E_j(t)$ 只依赖 $x_j$ 的过去；
- $A_c(t)$ 只依赖当前 $V$（局部）；
- $\delta_c$ 是全局标量（误差广播），不携带未来信息；
- 因此 $\mu$ 更新是**时间局部**的。

### 9.2 平移不变性

全体输入 $+c$ ⇒ 所有事件时刻 $+c$ ⇒ $\hat t + c$ ⇒ $e$ 不变 ⇒ $\Delta\mu$ 不变。  
权重更新规则本身满足平移不变。

### 9.3 与 HTSL 的期望等价

在随机舍入下，

$$
\mathbb{E}[\Delta\mu_{j,c}] = \eta\cdot C_{j,c}\cdot\mathrm{sign}(\delta_c).
$$

若 $C_{j,c}$ 近似正比于 HTSL 的 $G_{j,c}$（当 $\sigma'$ 峰值为 1、迹归一化时），则

$$
\mathbb{E}[\Delta\mu] \approx \eta\cdot G_{j,c}\cdot\mathrm{sign}(\delta),
$$

即**方向一致、幅度线性**。

### 9.4 局限

1. **量化误差**：整数 $\mu$ 的分辨率限制；
2. **随机舍入方差**：需足够 batch 或多次重复以稳定；
3. **二值信用**：隐层 $\tilde\delta$ 丢失幅度，可能慢于连续 BP；
4. **无抑制性突触**：负权重仍需网络级处理（chapter_2 §1.6）。

---

## 10. 设计检查清单

- [ ] $\mu$ 更新仅为整数 ±1 或保持；
- [ ] $E_j$ 为局部泄漏计数器，因果；
- [ ] $A_c$ 为温度计码区间，局部；
- [ ] 重合 $C_{j,c}$ 由时钟累积，首脉冲截断；
- [ ] $\delta_c$ 为标量广播，可二值化；
- [ ] 随机舍入在期望上线性；
- [ ] 隐层信用用二值反馈，饱和限幅；
- [ ] 更新后 $\mu$ 重新映射到扇出份数。

---

## 11. 一句话结论

基于时空代数原语的 LIF 学习机制可定义为：

> 用泄漏计数器实现突触资格迹，用电位温度计码实现后突触活性，用时刻误差的符号作为第三因子，通过随机舍入把重合计数转化为对 $\mu$ 的整数增减；多层信用用二值反馈饱和传播。该机制在期望更新方向与 HTSL 一致，且完全满足因果、平移不变与纯原语约束。
