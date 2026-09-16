# Reference: SNN Foundations, Temporal Coding & TTFS Literature

## 1. Information Encoding Schemes in SNNs

| Encoding Paradigm | Carrier / Signal | Information Metric | Energy Cost / Latency | Key Literature |
|---|---|---|---|---|
| **Rate Coding** | Mean spike count $\frac{k}{T}$ | Firing frequency | High energy, high latency ($T \gg 10$) | Adrian (1926), Hubel & Wiesel |
| **TTFS (Latency)** | First spike timestamp $\hat{t} \in \mathbb{N}_0$ | Exact arrival time (Earliest = Strongest) | **Ultra-low energy ($\le 1$ spike/neuron), minimal latency** | Thorpe et al. (2001), Mostafa (2017), Göltz et al. (2021) |
| **Phase / Rank Order** | Order of arrival sequence | Permutation index $\pi(j)$ | Sparse, invariant to monotonic intensity scaling | Thorpe & Gautrais (1998) |
| **Burst / Synchrony** | Inter-spike interval $\Delta t$ | High-frequency doublet | High local signal-to-noise | Izhikevich (2003) |

## 2. Learning Paradigms in Spiking Neural Networks

### A. Surrogate Gradient & BPTT (Continuous Relaxation)
- **Mechanism**: Replaces non-differentiable threshold $\Theta(V-\theta)$ with smooth surrogate derivative $\sigma'(V)$ (e.g. fast sigmoid, ATan, rectangular).
- **Representative Works**:
  - *SuperSpike* (Zenke & Ganguli, 2018): Analytic surrogate gradients for temporal credit assignment.
  - *SLAYER* (Shrestha & Orchard, 2018): Spike layer error reassignment.
- **Limitations**: High memory footprint (requires storing unrolled forward membrane trajectory over $T$ steps), floating-point matrix multiplies, incompatible with ultra-low-power edge integer hardware.

### B. Forward-Only & Online Gradient Approximations
- **Mechanism**: Propagates local forward eligibility traces without unrolling backwards through time.
- **Representative Works**:
  - *e-prop* (Bellec et al., 2020, *Nature Communications*): Real-time online learning via factorized forward gradients $\frac{d L}{d W} = \sum_t L(t) e_j^c(t)$.
  - *OTTT* (Online Training Through Time, Xiao et al., 2022): Forward tracking of spike momentum.
- **Distinction from STA-HTSL**: Still fundamentally optimizes continuous float weights via analytical gradient descent, whereas STA-HTSL operates entirely on discrete integer event gates and Hebbian counters.

### C. Direct TTFS & Temporal Spike-Time Learning
- **Representative Works**:
  - *S4NN* (Kheradpisheh & Masquelier, 2020): Non-iterative or single-spike exact backpropagation in TTFS SNNs.
  - *Mostafa* (2017): Supervised learning in feedforward networks using exact spike-time derivatives $\frac{\partial t_{out}}{\partial w} = -\frac{t_{in}}{\sum w}$.
  - *Göltz et al.* (2021, *Nature Physics*): Fast and energy-efficient neuromorphic learning with first-spike times on BrainScaleS-2.
