# Reference: Three-Factor Hebbian Plasticity & Receptor Pool Dynamics

## 1. Three-Factor Hebbian Plasticity Formulation

Standard two-factor Hebbian learning ($\Delta w = \eta \cdot x_{pre} \cdot y_{post}$) cannot perform goal-directed reinforcement or supervised error correction without a global guiding signal.

**The Three-Factor Framework (Frémaux & Gerstner, 2016)**:
$$\Delta w_{j,c} = F(\text{Factor 1: Pre}, \text{Factor 2: Post}) \times \text{Factor 3: Modulator}$$

In discrete STA-HTSL:
1. **Factor 1 (Pre-synaptic Eligibility $E_j(t)$)**:
   Integer leaky accumulator counting recent incoming events:
   $$E_j(t) = \max(0, E_j(t-1) - 1) + u_j(t) \cdot K_{boost}$$
2. **Factor 2 (Post-synaptic Proximity $A_c(t)$)**:
   Thermometer code sensing if subthreshold membrane potential $V_c(t)$ is in the threshold vicinity $[\theta - r, \theta)$:
   $$A_c(t) = \mathbf{1}\{V_c(t) \ge \theta - r\}$$
3. **Coincidence Sufficient Statistic ($C_{j,c}$)**:
   $$C_{j,c} = \sum_{t=0}^{\hat{t}_c} E_j(t) A_c(t)$$
   Crucially, accumulation freezes at first spike $\hat{t}_c = \min\{t \mid z_c(t)=1\}$.
4. **Factor 3 (Ternary Feedback $\delta_c$)**:
   $$\delta_c = \operatorname{sign}(\text{target\_time} - \hat{t}_c) \quad \text{or} \quad \operatorname{sign}(y_c^* - \hat{y}_c) \in \{-1, 0, +1\}$$

---

## 2. Biological Receptor Trafficking & Homeostatic Pool Conservation

### Biological Substrate (AMPA/NMDA Receptor Dynamics)
In biological glutamatergic synapses (Turrigiano, 2008; Malinow & Malenka, 2002):
- Synaptic efficacy is physically determined by the number of active AMPA receptors ($N_{AMPA}$) clustered at the Post-Synaptic Density (PSD).
- **LTP (Long-Term Potentiation)**: Exocytosis of AMPA receptors from intracellular endosomal pools to the PSD surface.
- **LTD (Long-Term Depression)**: Clathrin-mediated endocytosis of AMPA receptors from the PSD back into the intracellular pool.
- **Homeostatic Synaptic Scaling**: Total post-synaptic receptor capacity is subject to structural and energetic constraints within the dendritic spine.

### Discrete STA-HTSL Mathematical Conservation Model
For each post-synaptic neuron $c$, the total allocated synaptic efficacy units $\mu_{c,j}$ plus unallocated reserve `receptor_pool` strictly equals a constant budget:

$$\sum_{j=1}^M \mu_{c,j}(t) + \text{receptor\_pool}_c(t) = \text{receptor\_budget}_c = M \cdot B_{input}$$

### Atomic Transition State Machine:
- **Depression ($\Delta \mu_{c,j} = -1$)**:
  $$\mu_{c,j} \leftarrow \mu_{c,j} - 1, \quad \text{receptor\_pool}_c \leftarrow \text{receptor\_pool}_c + 1$$
- **Potentiation ($\Delta \mu_{c,j} = +1$)**:
  $$\text{If } \text{receptor\_pool}_c > 0: \quad \mu_{c,j} \leftarrow \mu_{c,j} + 1, \quad \text{receptor\_pool}_c \leftarrow \text{receptor\_pool}_c - 1$$
  $$\text{If } \text{receptor\_pool}_c = 0: \quad \text{Update suppressed (Resource Saturation)}$$
