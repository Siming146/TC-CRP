# Reference: Formal Mathematical Proofs & Invariant Theorems

## Theorem 1: Unbiased Expectation of Integer Stochastic Rounding

### Statement:
Let coincidence $C \in \mathbb{N}_0$, numerator scale $N \in \mathbb{N}_1$, denominator $D \in \mathbb{N}_1$, and sign $\operatorname{sign}(\delta) \in \{-1, 0, +1\}$.
Let integer random variable $r \sim \operatorname{Uniform}\{0, 1, \ldots, D-1\}$.
Define the stochastic atomic step:
$$\Delta \mu = \operatorname{sign}(\delta) \cdot \mathbf{1}\{r < \min(D, N \cdot C)\}$$

In the non-saturated regime ($N \cdot C \le D$):
$$\mathbb{E}[\Delta \mu \mid C, \delta] = \operatorname{sign}(\delta) \frac{N \cdot C}{D}$$

### Proof:
Since $r$ is uniformly distributed over the discrete set $\{0, 1, \ldots, D-1\}$, for any integer $k \in [0, D]$, the cardinality of $\{r \mid r < k\}$ is exactly $k$.
Thus:
$$\mathbb{P}(r < k) = \frac{k}{D}$$
Setting $k = \min(D, N \cdot C) = N \cdot C$:
$$\mathbb{E}[\Delta \mu \mid C, \delta] = \operatorname{sign}(\delta) \cdot \mathbb{P}(r < N \cdot C) = \operatorname{sign}(\delta) \cdot \frac{N \cdot C}{D} \quad \blacksquare$$

---

## Theorem 2: Invariance of Post-Synaptic Receptor Budget

### Statement:
For any post-synaptic neuron $c$, initialize $\sum_{j=1}^M \mu_{c,j}(0) + \text{receptor\_pool}_c(0) = \text{budget}_c$.
Under all possible atomic transitions $\Delta \mu_{c,j} \in \{-1, 0, +1\}$ with bounded pool updates, the conservation identity holds for all discrete steps $k \in \mathbb{N}_0$:
$$\sum_{j=1}^M \mu_{c,j}(k) + \text{receptor\_pool}_c(k) = \text{budget}_c$$

### Proof by Mathematical Induction:
1. **Base Case**: At $k=0$, the identity holds by initialization.
2. **Inductive Step**: Assume true at step $k$. At step $k+1$, let synapse $j^*$ undergo update $\Delta \mu_{c, j^*}$:
   - **Case $\Delta \mu = 0$**: No changes to $\mu$ or `receptor_pool`. Sum remains constant.
   - **Case $\Delta \mu = -1$ (Depression)**:
     $$\mu_{c, j^*}(k+1) = \mu_{c, j^*}(k) - 1, \quad \text{receptor\_pool}_c(k+1) = \text{receptor\_pool}_c(k) + 1$$
     $$\Delta \text{Sum} = (-1) + (+1) = 0$$
   - **Case $\Delta \mu = +1$ (Potentiation)**:
     - If $\text{receptor\_pool}_c(k) > 0$:
       $$\mu_{c, j^*}(k+1) = \mu_{c, j^*}(k) + 1, \quad \text{receptor\_pool}_c(k+1) = \text{receptor\_pool}_c(k) - 1$$
       $$\Delta \text{Sum} = (+1) + (-1) = 0$$
     - If $\text{receptor\_pool}_c(k) = 0$: Update is suppressed, $\Delta \mu = 0, \Delta \text{pool} = 0 \implies \Delta \text{Sum} = 0$.
Thus, by induction, the conservation holds $\forall k \ge 0$. $\blacksquare$
