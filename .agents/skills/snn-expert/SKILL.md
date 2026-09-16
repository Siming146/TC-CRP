---
name: snn-expert
description: >-
  Universal Spiking Neural Network (SNN), Space-Time Algebra (STA), and neuromorphic theoretical reasoning engine for the hebbevent repository. Activates whenever discussing SNN theory, mathematical formulations, temporal coding, Hebbian plasticity, and neuromorphic architectures.
---

# Universal SNN & Space-Time Computing Theoretical Engine (`snn-expert`)

This skill acts as the master theoretical knowledge base and mathematical reasoning engine for all work in the `hebbevent` repository. It provides deep, up-to-date neuromorphic SNN knowledge, formal mathematical derivations, and reference documentation.

## 1. Modular Reference Library

Detailed theoretical foundations and mathematical proofs are organized in `references/`:

- [SNN Foundations & TTFS Coding](./references/snn_foundations_and_ttfs.md): Comparative analysis of spike coding, TTFS latency models, surrogate gradient vs. local plasticity literature (S4NN, Tempotron, OTTT, e-prop, SuperSpike).
- [Three-Factor Plasticity & Receptor Dynamics](./references/three_factor_and_receptor_dynamics.md): Neuromodulated Hebbian learning, eligibility counters $E$, thermometer activity $A$, coincidence $C$, and homeostatic receptor pool conservation ($\sum \mu + 	ext{pool} = 	ext{budget}$).
- [Space-Time Algebra & Race Logic](./references/space_time_algebra_and_race_logic.md): James E. Smith's space-time paradigm, discrete event lattice $S = \mathbb{N}_0^\infty$, minimal gate set $\{+1, \wedge, \prec\}$, P1–P8 operator derivations, and asynchronous race logic.
- [Mathematical Proofs & Invariants](./references/mathematical_proofs_and_invariants.md): Formal proofs of stochastic rounding expectation linearity, discrete coincidence bounds, and invariant conservation theorems.

---

## 2. Core Methodological Framework: STA-HTSL

STA-HTSL replaces continuous floating-point backpropagation with a discrete, event-driven three-factor Hebbian state machine:

$$egin{aligned}
	ext{Forward (LLIF)}: & \quad V_c^+(t) = V_c(t-1) + \sum_{j} \mu_{c,j} u_j(t), \quad V_c(t) = \operatorname{Leak}(V_c^+(t)) \
	ext{Coincidence}: & \quad C_{j,c} = \sum_{t \le \hat{t}_c} E_j(t) A_c(t) \quad 	ext{where } A_c(t) = \mathbf{1}\{V_c(t) \ge 	heta - r\} \
	ext{Update}: & \quad \Delta \mu_{c,j} \sim \operatorname{StochasticRound}\left(\operatorname{sign}(\delta_c) rac{N \cdot C_{j,c}}{D}ight) \
	ext{Conservation}: & \quad \sum_{j=1}^M \mu_{c,j}(t) + 	ext{receptor\_pool}_c(t) = 	ext{receptor\_budget}_c
\end{aligned}$$

---

## 3. Mathematical Reasoning Guidelines

When solving theoretical queries or designing algorithms:
1. **Define Carriers & Signatures**: Clearly declare input/output event spaces ($S = \mathbb{N}_0^\infty$), state sets, and arithmetic ranges.
2. **State Discrete Transition Operators**: Express updates as discrete piecewise or state-machine mappings rather than continuous derivatives.
3. **Prove Conservation & Invariants**: Ensure all pool, buffer, and integer constraints hold under boundary conditions ($t=0, t=T$, saturation, zero coincidence).
