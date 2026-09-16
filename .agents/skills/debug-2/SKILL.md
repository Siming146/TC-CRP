---
name: debug-2
description: >-
  Auditing, invariant verification, bug debugging, and theoretical boundary checking for STA-HTSL. ONLY activate this skill when the user explicitly requests or mentions "debug-2".
---

# STA-HTSL Code Audit, Invariant Verification & Debugging Protocol ()

This skill provides a rigorous checklist and debugging protocol to ensure any modifications to  strictly conform to the theoretical specifications in – and .

## 1. The 7 Non-Negotiable Architectural Invariants

Every code inspection or debug session must audit against these 7 invariants:

1. **Integer & State Purity**:
   - Weights $\mu \in [0, \mu_{\max}] \cap \mathbb{N}_0$ are non-negative integer event-replication counts.
   - Strictly NO floating-point weights, continuous leak coefficients $\tau \in (0,1)$, continuous bias, or continuous surrogate gradients in the forward/backward path.
2. **Integer LLIF Dynamics ()**:
   - Integer membrane potential: ^+(t) = V_c(t-1) + \sum_j \mu_{c,j} u_j(t)$.
   - Integer periodic leakage: (t) = \max(0, V_c^+(t) - 1)$ when  \equiv 0 \pmod{L_{period}}$.
   - Hard threshold $\theta$ and hard reset: (t) \leftarrow 0$ upon firing (t) = 1$.
3. **Discrete 3-Factor Hebbian State Machine ()**:
   - **Factor 1 (Pre-eligibility)**: (t)$ is an integer counter tracking recent pre-synaptic events.
   - **Factor 2 (Post-activity)**: (t) = \mathbf{1}\{V_c(t) \ge \theta - r\}$ (thermometer code of subthreshold proximity).
   - **Coincidence Accumulation**: {j,c} = \sum_{t \le \hat{t}_c} E_j(t) A_c(t)$ accumulated strictly up to and including the first spike $\hat{t}_c$, then frozen.
   - **Factor 3 (Ternary Feedback)**: $\delta \in \{-1, 0, +1\}$ derived from timing error or class score sign.
4. **Local Receptor Pool Conservation**:
   - Short-term resource conservation identity must hold identically for every post-neuron $:
     30475\sum_j \mu_{c,j} + \text{receptor\_pool}[c] = \text{receptor\_budget}[c]30475
   - Atomic update transitions $\Delta \mu \in \{-1, 0, +1\}$:
     - Endocytosis (depression, $\Delta \mu = -1$): Releases 1 unit back to .
     - Insertion (potentiation, $\Delta \mu = +1$): Consumes 1 unit from  if $\text{receptor\_pool}[c] > 0$; otherwise update is suppressed (resource saturation).
5. **Stochastic Rounding Linearity**:
   - Non-negative integer RNG comparison:  \sim \text{Uniform}\{0, \ldots, D-1\}$, trigger update if  < \min(D, N \cdot C)$.
   - Ensures unbiased expectation: $\mathbb{E}[\Delta \mu \mid C, \delta] = \operatorname{sign}(\delta) \frac{N \cdot C}{D}$ in the unsaturated regime.
6. **First-Spike TTFS Decision & Silent State**:
   - Target is earliest firing timestamp $\hat{t} = \min \{t \mid z(t) = 1\}$. If no spike occurs, output is .
   - Post-first-spike events do NOT contribute to first-spike credit assignment.
7. **Bio-Plausibility & Hardware Deployability Guardrails ()**:
   - Multilayer credit uses fixed binary random feedback or topology transpose, not continuous weight transport.
   - Do NOT claim literal single-molecule biological fidelity.
   - Do NOT claim tape-out/silicon fabrication unless benchmarking hardware emulator/RTL proxies.

---

## 2. Automated Diagnostic & Regression Checklist

When debugging or validating code changes:

Can't list 'hts'
Can't list 'experiments'
Can't list 'tests'

---

## 3. Common Failure Modes & Troubleshooting Guide

| Symptom | Root Cause Candidates | Diagnostic / Fix |
|---|---|---|
| **Receptor pool mismatch error** | Atomic $\pm 1$ update did not update  simultaneously with $\mu$. | Check  and assert . |
| **All outputs silent ()** | Initial $\mu$ too low, threshold $\theta$ too high, or leak rate too aggressive. | Inspect initial budget distribution and test with synthetic deterministic spike trains. |
| **Silent gradient / No weight changes** | {j,c} = 0$ (no overlap between $ and $) or  \cdot C / D \approx 0$. | Verify thermometer radius  \ge 1$ and check numerator scaling $. |
| **Float leakage in network state** | Tensor cast to  inadvertently introducing fractional values. | Ensure all state buffers remain  or . |
