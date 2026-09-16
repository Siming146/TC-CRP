---
name: experiment-1
description: >-
  Specific workflow for running, orchestrating, and analyzing STA-HTSL experiments in the hebbevent repository. ONLY activate this skill when the user explicitly requests or mentions "experiment-1".
---

# STA-HTSL Experiment Execution & Validation Pipeline ()

This skill defines the standardized protocol for executing, managing, validating, and recording experiments within the  (STA-HTSL v0.4.0) research repository.

## 1. Core Principles & Verification Standards

When running any experiments under :
1. **Model Version**: Always use STA-HTSL v0.4.0 (integer LLIF, non-negative integer $\mu$, discrete 3-factor Hebbian learning, conserved receptor pool). Never invoke legacy float models or unconstrained pool checkpoints.
2. **Multi-Seed Protocol**: Formal scientific conclusions require $\ge 5$ seeds (e.g.,  or ). Single seed runs are strictly designated as smoke/sanity checks.
3. **Primary Evaluation Metrics**:
   - **First-Spike Accuracy**: Strict TTFS classification performance evaluated at the earliest valid spike timestamp ( \le T$).
   - **Silence Rate (%)**: Proportion of samples where no output neuron fired ( = \text{STA\_INF}$).
   - **Receptor Pool Invariant**: Verification that $\sum_j \mu_{c,j} + \text{receptor\_pool}[c] = \text{receptor\_budget}[c]$ holds for all output/hidden channels at every step.
   - **Timing Jitter / Latency**: Distribution of first-spike timestamps ( \in \mathbb{N}_0$).

---

## 2. Standard Execution Command Reference

### A. Quick Sanity & Pipeline Check
Run before launching full sweeps to ensure data loading, forward pass, Hebb update, and metric collection run without errors:
Can't list 'hts'
Can't list 'experiments'
Can't list 'tests'

### B. Core Research Question (RQ) Experiments

| Experiment Target | Script / Command | Target RQ | Key Arguments |
|---|---|---|---|
| **E1: Directional Causal Intervention** |  | RQ1 |  |
| **E2: Main Benchmark** |  | RQ2 |  |
| **E3: Stochastic Rounding MC** |  | RQ3 |  |
| **Ablation Studies (A1–A17)** |  | RQ2, RQ4, RQ7 |  |
| **Comparative Suite** |  | RQ5 |  |
| **Timing Baselines (S4NN, OTTT, SJ)** |  | RQ5, RQ6 |  |

---

## 3. Standard Experiment Execution Procedure

Whenever tasked with running an experiment:

### Step 1: Pre-flight Checks
- Verify dataset availability in  or via synthetic generation in .
- Ensure git working tree is clean or relevant branch/commit is recorded.
- Confirm parameters (, , , , ).

### Step 2: Execution & Monitoring
- Run the experiment command asynchronously if long-running, or monitor output logs in .
- Ensure no GPU/CPU memory leaks or unexpected tensor device mismatches.

### Step 3: Statistical Aggregation & Result Formatting
Aggregate multi-seed metrics into formatted tables with:
- **Mean ± Std** and **Median / IQR** for skewed distributions.
- **Paired Confidence Intervals (95% CI)** when comparing full vs. ablated models.
- **Conservation Confirmation**: Explicitly report that receptor budget conservation remained 100% strictly enforced throughout training.

### Step 4: Results Archiving
- Append or update the experiment records in  or .
- Include exact CLI command, git hash, execution timestamp, and dataset config.
