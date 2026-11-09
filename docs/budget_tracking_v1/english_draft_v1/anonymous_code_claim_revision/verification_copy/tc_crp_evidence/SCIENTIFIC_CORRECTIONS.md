# Scientific corrections for the claim revision

The archived protocols and results are historical records. Where their prose conflicts
with this notice and the revised manuscript, do not use it as the current claim.

- E1 TAU uses accumulated memory. Its small-temperature endpoint is CUM-like, not A.
- RAND is one specified random policy. A beating it does not prove that ranking is universally necessary.
- E3 all 18 endpoint rows are retained in the revised paper. MNIST H2 minus CUM at bounds 16/64/256 is -0.047/-0.963/+0.760 percentage points; Fashion-MNIST is -1.133/+0.467/+0.043. Bound 256 did not drop pairs.
- H1 retains integer weights and zero row sums. Its nonpaired comparison cannot estimate a causal price of the constraints.
- E5 budgets changed after reachability observations. The 144 final cells and 2882 seconds exclude at least eight early attempts; one earlier window is 31.179 seconds, another cannot be reconstructed. Historical protocol/ledger replacements prevent a blanket untouched-record claim.
- Calibrated S-CUM/S-H2 are separate extensions. Better tracking is not better classification; the negative fresh-seed confirmation is retained.

## Release scope

This is an evidence and synthetic-check supplement, not a turnkey training reproduction.
Run `python tools/run_route_b_synthetic_checks.py` from this package root with Python and PyTorch.
The expected result is 10/10 synthetic checks. The historical training driver retains
its source-identity and authorization gates. The portable data loader differs from its
historical hash, so the frozen training command intentionally refuses that copy.
Do not bypass that gate or restore author-specific paths. A portable, newly frozen
training protocol would be separate work. Datasets, checkpoints, predictions and caches
are not included: summary records can check reported arithmetic, but cannot independently
recompute accuracy or reproduce the saved-state analyses without those inputs.

The original package README is superseded by this file. Supplemental JSON paths are
anonymized where necessary; original and released hashes are in SUPPLEMENT_PROVENANCE.json.
No scientific numeric measurements are changed by packaging.
