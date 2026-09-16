# Chapter 1. Space-Time Algebra 原语总结

来源：J. E. Smith, *(Newtonian) Space-Time Algebra* (2020)。

本章只整理 **s-t 代数中的函数原语**：有哪些、最小完备集是什么、其余原语如何用最小集表示。代数载体与 s-t 函数约束只作必要背景。

---

## 0. 代数背景（非运算符，但支撑一切原语）

s-t 代数是有界分配格

$$
S = \bigl(\mathbb{N}_0^\infty,\ <,\ \wedge,\ \vee,\ 0,\ \infty\bigr).
$$

| 元素 | 含义 |
|------|------|
| $0$ | 格底；最早事件时刻 |
| $\mathbb{N}_0 = \{0,1,2,\ldots\}$ | 离散牛顿时间 |
| $\infty$ | 格顶；事件永不发生（记号 $\infty$，非数学无穷） |

要点：

- $\wedge,\vee$ 满足交换、结合、分配、吸收律；
- **无补、无减、无负**：时间不可倒流；
- 运算闭于非负加法。

空间-时间函数 $z = F(x_1,\ldots,x_q)$ 还需满足 **可实现性、因果性、平移不变性**；下列原语均是满足这三条的基本算子。

---

## 1. 全部原语一览

论文 §2.1 先给出全部 1-ary / 2-ary 原语；§4.2–4.5 再讨论完备性。

### 1.1 一元原语（2 个）

| 名称 | 记号 / 定义 | 说明 |
|------|-------------|------|
| Identity | $a = a$ | 恒等；网络中即导线 |
| Increment | $a = b+1$ | $b\neq\infty$ 时：$b<a$ 且不存在 $c$ 使 $b<c<a$；$\infty=\infty+1$ |

Increment 自然扩展为任意常数延迟 $+c$（$c\in\mathbb{N}_0$）。

### 1.2 二元原语（10 个）

对两输入的三种互斥序关系 $a<b$、$a=b$、$b<a$，各选输出 $\{a,b,\infty\}$，共 $3^3=27$ 种；去重与对称后得 **10 个唯一 2-ary 函数**（Table 1）。

约定：关系式 $a \bowtie b$ 一律读作

> 若 $a \bowtie b$ 为真，则输出 $a$；否则输出 $\infty$。

#### 交换（Commutative）

| 名称 | 符号 | 语义（论文 Table 1） |
|------|------|----------------------|
| min | $\wedge$ | $a<b \Rightarrow a$；$a=b \Rightarrow a$ 或 $b$；$b<a \Rightarrow b$ |
| max | $\vee$ | $a<b \Rightarrow b$；$a=b \Rightarrow a$ 或 $b$；$b<a \Rightarrow a$ |
| exclusive min | $x\wedge$ | $a<b \Rightarrow a$；$a=b \Rightarrow \infty$；$b<a \Rightarrow b$ |
| exclusive max | $x\vee$ | $a<b \Rightarrow b$；$a=b \Rightarrow \infty$；$b<a \Rightarrow a$ |
| equal | $\equiv$ | 仅当 $a=b$ 时输出 $a$，否则 $\infty$ |

#### 非交换关系（Non-commutative relational）

| 名称 | 符号 | 语义 |
|------|------|------|
| less than | $\prec$ | $a<b$ 则 $a$，否则 $\infty$ |
| less or equal | $\preceq$ | $a\le b$ 则 $a$，否则 $\infty$ |
| greater than | $\succ$ | $a>b$ 则 $a$，否则 $\infty$ |
| greater or equal | $\succeq$ | $a\ge b$ 则 $a$，否则 $\infty$ |
| not equal | $\neq$ | $a\neq b$ 则 $a$，否则 $\infty$ |

> 注意：$a\prec b$ 与 $b\succ a$ **不是**同一函数（输出约定总偏向左侧输入 $a$）。

### 1.3 全部原语清单（共 12）

$$
\underbrace{\mathrm{id},\ +1}_{\text{1-ary}}
\cup
\underbrace{\wedge,\ \vee,\ x\wedge,\ x\vee,\ \equiv,\ \prec,\ \preceq,\ \succ,\ \succeq,\ \neq}_{\text{2-ary}}.
$$

设计/标准形中常用的“设计算子”常取 $\{\wedge,\vee,\prec,\equiv,\preceq,+1\}$（§4.4），但那是工程便利集，不是最小完备集。

---

## 2. 最小原语集合

### 2.1 功能完备最小集（论文结论）

$$
\boxed{\{\,+1,\ \wedge,\ \prec\,\}}
$$

依据：

1. **对全部 2-ary Table 1 算子完备**（§4.2 Theorem）：可用 $+1,\wedge,\prec$ 构造 Table 1 中每一个；
2. **对任意前馈 s-t 网络完备**（§4.5）：任意由 s-t 原语前馈组成的网络，可化到标准形 / 延迟自由典范形，而该形只用到可由这三者生成的算子。

说明：

- **Identity** 不进入最小集：它是平凡连线，不增加表达力。
- $+c$ 由 $+1$ 迭代得到，故最小集写 $+1$ 即可。
- 论文证明 Table 1 完备性是 **构造性** 的（对应本章 **(P1)–(P8)**）；对“全体 s-t 函数、且延迟不强制显式实现”的更强完备性，文中仍标为待严格化，但不影响“最小算子集 = $\{+1,\wedge,\prec\}$”这一结论在算子层级上的成立。

### 2.2 三个最小原语的定义（作为定义基）

| 原语 | 定义 |
|------|------|
| $+1$ | $b\neq\infty$：$a=b+1$ 当且仅当 $b<a$ 且无严格居中元；$\infty+1=\infty$ |
| $\wedge$（min） | $\min(a,b)$：更早（更小）的那个时刻；相等时可取任一方 |
| $\prec$ | 若 $a<b$ 则 $a\prec b=a$，否则 $a\prec b=\infty$ |

---

## 3. 其余原语用最小集的表示

下列恒等式对应论文 §3 的 Primitive Completeness（原文编号 20–27）。本章改用本地标号 **(P1)–(P8)**。构造顺序：先由 $\prec$ 得到 $\succeq,\preceq$，再引入 $\wedge$ 得到 $\vee$ 等。

### 3.1 仅用 $\prec$

**(P1)**　（原文 20）

$$
a \succeq b = a \prec (a \prec b)
$$

**(P2)**　（原文 21）

$$
a \preceq b = a \prec (b \prec a)
$$

直观（文中 Figure 3 的 case 分析）：

- $a\succeq b$：先算 $c=a\prec b$；再算 $a\prec c$。仅当 $a\ge b$ 时结果为 $a$。
- $a\preceq b$：先算 $c=b\prec a$；再算 $a\prec c$。仅当 $a\le b$ 时结果为 $a$。

### 3.2 引入 $\wedge$ 之后

**(P3)**　（原文 22）

$$
a \vee b = (a \succeq b) \wedge (b \succeq a)
$$

**(P4)**　（原文 23）

$$
a \succ b = (b \prec a) \vee a
$$

**(P5)**　（原文 24）

$$
a \equiv b = (a \preceq b) \vee (b \preceq a)
$$

**(P6)**　（原文 25）

$$
a \neq b = (a \prec b) \wedge (a \succ b)
$$

**(P7)**　（原文 26）

$$
a\, x\wedge\, b = (a \prec b) \wedge (b \prec a)
$$

**(P8)**　（原文 27）

$$
a\, x\vee\, b = (a \succ b) \wedge (b \succ a)
$$

### 3.3 展开到只含 $\{\wedge,\prec\}$ 的完全代换（消中间符号）

把 **(P1)–(P5)** 代回，可得纯 $\{\wedge,\prec\}$ 表达式（$+1$ 不出现在这些关系算子本身中；它用于延迟与不变性）。

**(P1′)**

$$
a \succeq b = a \prec (a \prec b)
$$

**(P2′)**

$$
a \preceq b = a \prec (b \prec a)
$$

**(P3′)**

$$
a \vee b
=
\bigl(a \prec (a \prec b)\bigr)
\wedge
\bigl(b \prec (b \prec a)\bigr)
$$

**(P4′)**　令 $u = b \prec a$，则 $a \succ b = u \vee a$；再按 **(P3′)**：

$$
a \succ b
=
\bigl(u \prec (u \prec a)\bigr)
\wedge
\bigl(a \prec (a \prec u)\bigr)
$$

**(P5′)**　令 $p = a \prec (b \prec a)$，$q = b \prec (a \prec b)$，则 $a \equiv b = p \vee q$；再按 **(P3′)**：

$$
a \equiv b
=
\bigl(p \prec (p \prec q)\bigr)
\wedge
\bigl(q \prec (q \prec p)\bigr)
$$

**(P6′)–(P8′)**　直接沿用 **(P6)–(P8)**，其中出现的 $\succ$ 用 **(P4′)** 代换即可。

**Identity**：$a\mapsto a$（无额外算子）。

**常数延迟**：$a+c$ 表示对 $a$ 连续施加 $c$ 次 $+1$。不变性：

$$
(a\wedge b)+1=(a+1)\wedge(b+1),\quad
(a\vee b)+1=(a+1)\vee(b+1),\quad
(a\prec b)+1=(a+1)\prec(b+1).
$$

### 3.4 依赖关系简图

```text
                +1
                 |
                 v
   ≺  ------------------>  ≽ ,  ≼
   |                         |
   |         ∧               |
   +------> min <------------+
              |
              v
             ∨  ------>  ≻ ,  ≡
              |
              v
         ≠ ,  x∧ ,  x∨
```

---

## 4. 与“设计算子集 / 实现算子集”的区分

论文类比布尔设计框架：

| 角色 | 集合 | 用途 |
|------|------|------|
| **最小完备集（实现基）** | $\{+1,\wedge,\prec\}$ | 证明完备、硬件/仿真最小门库 |
| **设计常用集（标准形）** | $\{\wedge,\vee,\prec,\equiv,\preceq,+1\}$ | Sequence table、implicant、标准形书写更直观 |
| **全体 Table 1 算子** | 10 个 2-ary + 2 个 1-ary | 任意前馈网络的“门级”词表 |

标准形结构（§4.4）：主输入扇出 → 延迟 $+c$ → 一层 $\{\prec,\equiv,\preceq\}$ → 两级 $\vee$–$\wedge$（implicant 的 max，再对全部 implicant 取 min）。

---

## 5. 一句话结论

- **全部原语**：恒等、$+1$，以及 10 个 2-ary（$\wedge,\vee,x\wedge,x\vee,\equiv,\prec,\preceq,\succ,\succeq,\neq$）。
- **最小原语集**：$\{+1,\ \wedge,\ \prec\}$。
- **其余原语**：一律可由 **(P1)–(P8)** 归约到该最小集；设计时可用更大的标准形算子集，再映射回最小集。
