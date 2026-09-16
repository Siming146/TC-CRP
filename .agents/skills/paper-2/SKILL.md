---
name: paper-2
description: >-
  Academic paper drafting, LaTeX generation, theoretical argumentation, and boundary defense for ICLR 2027 publication. ONLY activate this skill when the user explicitly requests or mentions "paper-2".
---

# STA-HTSL Academic Writing, LaTeX & Reviewer Defense Suite ()

This skill standardizes academic writing, LaTeX compilation, theoretical argumentation, and scientific boundary defense for the STA-HTSL project targeting top-tier neuromorphic / machine learning venues (e.g., ICLR 2027).

## 1. Core Mathematical Notation & Formalization Standards

When writing text, proofs, or LaTeX tables under , use these unified notations:

- **Carrier Lattice**:  = \mathbb{N}_0^\infty = \mathbb{N}_0 \cup \{\infty\}$, where events are discrete arrival timestamps. $\text{STA\_INF} = \infty$.
- **Minimal Event Gate Set**: $\mathcal{G}_{min} = \{+1, \wedge, \prec\}$ (Delay $+1$, Coincidence/Min $\wedge$, Precedence/Before $\prec$). Derived operators P1–P8 are defined purely through combinations of $\mathcal{G}_{min}$.
- **Synaptic Micro-weights**: $\mu_{c,j} \in [0, \mu_{\max}] \cap \mathbb{N}_0$, representing discrete receptor units / event fanout multiplicity.
- **LLIF Dynamics**:
  30495V_c^+(t) = V_c(t-1) + \sum_j \mu_{c,j} u_j(t), \quad V_c(t) = \begin{cases} 0, & \text{if } z_c(t) = 1 \ \max(0, V_c^+(t) - \Delta V), & \text{otherwise} \end{cases}30495
- **Discrete 3-Factor Hebbian Rule**:
  30495C_{j,c} = \sum_{t \le \hat{t}_c} E_j(t) A_c(t), \quad \Delta \mu_{c,j} \sim \text{Round}\left(\operatorname{sign}(\delta_c) \frac{N \cdot C_{j,c}}{D}\right)30495
- **Receptor Resource Conservation**:
  30495\sum_{j=1}^{M} \mu_{c,j}(t) + \text{receptor\_pool}_c(t) = \text{receptor\_budget}_c, \quad \forall c, \forall t30495

---

## 2. Research Questions (RQ1–RQ7) & Innovation Mapping (I1–I3)

Ensure every section in the paper or documentation maps cleanly to the pre-registered framework:

| Identifier | Focus | Key Claim / Evidence Standard |
|---|---|---|
| **I1** | Closed-loop Primitive–Neuron–Learning | Minimal STA algebra $\to$ integer LLIF $\to$ local discrete Hebb. No floating-point disconnect. |
| **I2** | Discrete Coincidence State Machine | Reusing temporal eligibility  \times A$ up to first spike as a discrete sufficient statistic. |
| **I3** | Expectation-Linear Integer Rounding | Unbiased stochastic rounding $\mathbb{E}[\Delta \mu] = \operatorname{sign}(\delta) \frac{NC}{D}$ without storing float gradients. |
| **RQ1–RQ4** | Core Learning Mechanism | Directional intervention (E1),  \times A$ necessity ablation (E2/A1-A4), stochastic rounding linearity (E3), binary credit (E4). |
| **RQ5–RQ7** | Benchmark, Real-world & Hardware | Latency-MNIST / DVS (E5-E7), bit-width/energy proxy (E8), receptor competition & stability (E9). |

---

## 3. LaTeX Workspace & Compilation ()

The paper source is located in :
- Document sections: 
- Style & bibliography: , , 
- Compilation script:
  错误：请指定主文件名（不含扩展名）
示例：compile.sh main

---

## 4. Reviewer Pushback Defense Playbook ( Boundaries)

Always adhere to these defense strategies when writing discussions or rebuttals:

1. **Surrogate Gradient vs. Discrete Hebb**:
   - *Defense*: We do not claim higher accuracy than 32-bit floating-point BPTT on large continuous datasets. We demonstrate that pure integer, discrete event-driven 3-factor Hebb achieves competitive TTFS accuracy without storing forward trajectories for backprop or evaluating non-physical surrogate derivatives.
2. **Biological Plausibility Claims**:
   - *Defense*: Explicitly follow Chapter 5: Receptor conservation is a functional resource competition model, not an exact single-molecule claim. Multilayer binary feedback uses fixed random matrices, avoiding the weight-transport problem, but third-factor signs still require global/modulatory broadcast.
3. **Hardware Deployability vs. Silicon Claim**:
   - *Defense*: Frame claims strictly as *constructively mappable to race/competition event logic and LUTs*, substantiated by state bit-width and synaptic operation (SOP) counters, without falsely claiming fabricated ASIC tapeouts.
