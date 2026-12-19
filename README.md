# TC-CRP

[**TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers**](draft.en2027/main_en.pdf) (PDF)

[Paper source](draft.en2027/main_en.tex) · [Core implementation](snn_cuda/snn_cuda/tc_crp_core.py) · [Tests](snn_cuda/tests/test_tc_crp_core.py) · [Experiment records](docs/budget_tracking_v1/equal_j_results_20260922.md)

With just two writes left, which two weights should a spike-timing classifier change? TC-CRP uses votes from misclassified examples to rank weights within each class. It then transfers one unit from a lower-ranked weight to a higher-ranked weight in the same row. **Each pair costs two writes and keeps the row sum at zero.**

The default branch, [`tc_crp_clean`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp_clean), contains the paper, code, and experiment records. The `tc_crp` branch preserves an earlier prototype.

## How an update works

The core model is a single-layer classifier. Each input feature records the time of the first spike or event. Each row of the integer weight matrix represents one class. The classifier scores each class by taking the dot product of its weight row with the input. A tie for the highest score counts as an error.

![TC-CRP aggregates votes, ranks and pairs weights, then checks the weight bounds and remaining write budget before applying each pair.](draft.en2027/fig_pipeline.png)

TC-CRP applies a pair only if both weights will stay within bounds and at least two writes remain. `J` counts the writes used so far. All three rules enforce the same constraints. They differ in how they rank weights for the next update.

| Rule | Ranking signal |
| --- | --- |
| **A** | Votes from the current batch alone. |
| **CUM** | The running sum of row-centered votes across batches. |
| **H2** | The CUM signal minus the weight changes already applied. |

## Quick start on CPU

The repository URL retains the original name, `hebbevent`. This command clones the default branch into a local directory named `TC-CRP`.

```bash
git clone --branch tc_crp_clean --single-branch https://gitee.com/xjtu_iair_cag_drone/hebbevent.git TC-CRP
cd TC-CRP
```

From the repository root, install PyTorch and pytest, then run the core tests. The tests and example use synthetic inputs, so you can run both without downloading a dataset or compiling CUDA extensions.

```bash
python -m pip install torch pytest
cd snn_cuda
python -m pytest -q tests/test_tc_crp_core.py
```

Start Python in `snn_cuda/` and run the example below. Each of the two classes has four weights. Setting `k=1` allows at most one pair per row in each batch.

```python
import torch
from snn_cuda.tc_crp_core import TCCRPCore

core = TCCRPCore(method="A", classes=2, dim=4, k=1)
core.begin_batch(torch.tensor([[3, 1, 0, -2], [-3, -1, 0, 2]]))

for limit in (2, 4):
    core.advance(target_j=limit)
    core.check_invariants()
    print(core.J, core.W.tolist())
```

```text
2 [[1, 0, 0, -1], [0, 0, 0, 0]]
4 [[1, 0, 0, -1], [-1, 0, 0, 1]]
```

`advance` takes a cumulative write limit. With a limit of 2, the model updates only the first row. Raising the limit to 4 lets it finish the second row using the same batch of votes. Both rows still sum to zero.

## Results at matched write budgets

Each row compares the three rules at the same write count. The table reports mean test accuracy over five paired seeds. The dataset links lead to the experiment records and paired comparisons.

| Dataset | Writes (J) | A | CUM | H2 | Script |
| --- | ---: | ---: | ---: | ---: | --- |
| [MNIST](docs/budget_tracking_v1/equal_j_results_20260922.md) | 12,748,800 | 88.112% | 88.454% | 88.876% | [Images](snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py) |
| [Fashion-MNIST](docs/budget_tracking_v1/equal_j_results_20260922.md) | 12,748,800 | 76.232% | 79.298% | 78.102% | [Images](snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py) |
| [N-MNIST](docs/budget_tracking_v1/nmnist_full_results_20260926.md) | 14,407,680 | 76.90% | 87.07% | 87.82% | [Events](snn_cuda/snn_cuda/experiments/run_nmnist_full.py) |

- On [MNIST and Fashion-MNIST](docs/budget_tracking_v1/equal_j_protocol_v1_20260922.md), each seed changes both the training/validation split and the order of training examples. CUM and H2 achieved higher mean accuracy than A on both tasks, but all four simultaneous confidence intervals for the differences included zero.
- The ten-class [N-MNIST experiment](docs/budget_tracking_v1/nmnist_full_protocol_20260926.md) uses the first event time for each pixel and polarity in a one-second window. The 34 × 34 sensor and two polarities yield 2,312 features. All weights are integers, all rows sum to zero, and every update consists of paired unit changes. Seeds vary only the training order. The reported intervals are unadjusted for multiple comparisons.

`J` counts unit changes to weights. It does not measure training time or energy consumption. See the linked protocols for the data, caches, and environment each experiment requires.

## Branch guide

| Branch | Contents |
| --- | --- |
| [`tc_crp_clean`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp_clean) | **Default branch** · Paper, zero-sum integer updates, and experiments at matched write budgets. |
| [`tc_crp`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/tc_crp) | Early TC-CRP prototype that predicts the class of the first output neuron to spike. |
| [`hebbevent3`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/hebbevent3) | LTTL experiments with local timing targets and multiple spikes per input. |
| [`hebbevent2`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/hebbevent2) | HSTL experiments on first-spike timing in multilayer networks. |
| [`master`](https://gitee.com/xjtu_iair_cag_drone/hebbevent/tree/master) | Early STA-HTSL and `spike_rt` experiments on three-factor Hebbian learning and rate coding. |
