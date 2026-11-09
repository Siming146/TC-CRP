# TC-CRP route-B code release (anonymous)

This package accompanies an anonymous ICLR 2027 submission. It contains the frozen
algorithm core, the driver for the six confirmation experiments (route-B), the synthetic
CPU checks, the cache builder and the read-only analysis tool, together with the frozen
protocol and the per-experiment protocol / pre-flight / ledger / summary records. The
values printed in the paper's route-B appendix are the values in these records.

## Layout

- `snn_cuda/snn_cuda/`: algorithm core (`tc_crp_core.py`, `pairing.py`,
  `random_pair_control_core.py`, `route_b_core.py`), the encoding and dataset helpers and
  the training driver (`experiments/run_publication_v22.py`).
- `snn_cuda/snn_cuda/experiments/run_route_b_confirmation.py`: configuration-driven driver
  for the route-B experiments (`--experiment e1..e5`, `--prepare` / `--run` / `--summarize`).
- `snn_cuda/tools/`: `run_route_b_synthetic_checks.py`, `prepare_route_b_caches.py`,
  `analyze_route_b.py` (read-only analysis) and the packaging script.
- `snn_cuda/tests/test_route_b_core.py`: the ten synthetic checks.
- `protocols/`: the frozen pre-registration and the results record.
- `records/`: per-experiment protocol, pre-flight, ledger and summary, including the
  per-cell endpoints; the analysis payload; the synthetic-check record; the host-state file
  that the pre-flight gate reads; and an approval template.
- `MANIFEST.sha256`: SHA256 digest of every file in this package.

## Requirements

Python 3.8 and PyTorch 2.4.1 with CUDA 12.1. No other third-party dependency.

## Quick check (no data, no GPU)

```bash
python tools/run_route_b_synthetic_checks.py
```

Expected output: `checks passed: 10 / 10`. The runner supplies a minimal `pytest.raises`
shim because pytest is not installed everywhere; with pytest present,
`python -m pytest tests/test_route_b_core.py -q` runs the same ten checks.

## Rebuilding the CIFAR-10 first-spike cache

The public archive `cifar-10-python.tar.gz` (md5 `c58f30108f718f92721af3b95e74349a`) is
placed under `data/`; `python tools/prepare_route_b_caches.py` then builds the
1024-dimensional first-spike cache and writes its identity file, which the driver verifies
before training.

## Reproducing a training cell

```bash
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --prepare
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --run
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --summarize
```

The driver refuses to start without two recorded host conditions. They are part of the
frozen protocol rather than conveniences: an approval record whose cell and wall-clock
limits match the frozen budget, and the executor-release file that certifies that no other
GPU job was running. `records/APPROVAL.example.json` shows the shape of the first file; it
is a template, not a record of approval.

## Disclosed release edit

One file differs from its frozen source digest in this release: `snn_cuda/data.py`, where
two machine-specific dataset roots under `/mnt/` were removed, so the loader falls back to
the repository-local `data/` directory or to the `DATA_ROOT` environment variable.
Original digest `9441521eaefba56289bd69495bdaa11a76805a85c1f050a52975916258db3a94`, released digest `e5190083f66e5e888d8ddc2f911e5d73845fbb235cfa2c083e8bbc85d9a1cc5e`. Because the driver verifies source
digests before every run, it will report `source changed after protocol freeze:
snn_cuda/data.py` on the released copy; restoring the original file satisfies that check.
No other file differs.

## What is not included

Model checkpoints, dataset caches, the paper sources and the figures. The route-B runs
produced 144 training cells; the checkpoints occupy hundreds of megabytes per experiment
and are not needed to check any published number, because `records/` keeps the per-cell
endpoints and the accounting. The analysis tool expects the original run-directory layout
(`snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/<experiment>/`), which can be
reconstituted from `records/<experiment>/`.

## Anonymity

Absolute paths, user names, e-mail addresses and local endpoints were removed before
packaging, and the build report that accompanies this package records the scan and the
single disclosed edit above. Please do not attempt to identify the authors.
