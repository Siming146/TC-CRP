"""CPU-only checks for the CIFAR10DVS AEDAT2 adapter and first-event encoder.

The address decoding is cross-checked event by event against the published
spikingjelly loader vendored under third_party. No download, no model fitting,
no accuracy evaluation.
"""
import struct
import time
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / 'snn_cuda', ROOT / 'third_party/spikingjelly'):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

# The vendored reference loader predates the NumPy 1.20 removal of np.bool.
if not hasattr(np, 'bool'):
    np.bool = np.bool_

from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS as ReferenceLoader

from snn_cuda.cifar10dvs_first_spike import (
    DIM, LEVELS, WINDOW_US, encode_clip, encode_file, load_aedat2)

PASSED = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    PASSED.append(name)


def write_clip(path, t, x, y, p):
    """Serialize synthetic events in the archive's AEDAT2 layout."""
    raw_x = 127 - np.asarray(y)
    raw_y = 127 - np.asarray(x)
    polarity = 1 - np.asarray(p)
    address = ((raw_x & 0x7F) << 1) | ((raw_y & 0x7F) << 8) | (polarity & 0x1)
    payload = b''.join(struct.pack('>II', int(a), int(tt))
                       for a, tt in zip(address, np.asarray(t)))
    path.write_bytes(b'#!AEDAT 2.0\n# synthetic clip for CPU checks\n' + payload)


def test_reference_agreement(tmp):
    rng = np.random.default_rng(20260925)
    count = 4096
    t = np.sort(rng.integers(0, WINDOW_US, size=count)).astype(np.int64)
    x = rng.integers(0, 128, size=count).astype(np.int64)
    y = rng.integers(0, 128, size=count).astype(np.int64)
    p = rng.integers(0, 2, size=count).astype(np.int64)
    path = tmp / 'synthetic.aedat'
    write_clip(path, t, x, y, p)
    t_us, x_us, y_us, p_us = load_aedat2(path)
    reference = ReferenceLoader.load_origin_data(str(path))
    check('reference timestamps agree', np.array_equal(t_us, reference['t'].astype(np.int64)))
    check('reference x agrees', np.array_equal(x_us, reference['x'].astype(np.int64)))
    check('reference y agrees', np.array_equal(y_us, reference['y'].astype(np.int64)))
    check('reference polarity agrees', np.array_equal(p_us, reference['p'].astype(np.int64)))
    check('sensor coordinates inside 128',
          int(x_us.min()) >= 0 and int(x_us.max()) < 128
          and int(y_us.min()) >= 0 and int(y_us.max()) < 128)


def test_encoding_semantics(tmp):
    t = np.array([1_000, 1_500, 2_000, 1_501_000], dtype=np.int64)
    x = np.array([0, 3, 100, 10], dtype=np.int64)
    y = np.array([0, 3, 50, 10], dtype=np.int64)
    p = np.array([0, 0, 1, 0], dtype=np.int64)
    path = tmp / 'semantics.aedat'
    write_clip(path, t, x, y, p)
    latency, events, span = encode_file(path)
    check('encoded row has the fixed shape', latency.shape == (DIM,) and latency.dtype == np.int32)
    check('events outside the one-second window are dropped', events == 3)
    check('span uses first-to-last event', span == 1_500_000)
    pooled_early = (3 // 4) * 32 + (3 // 4)
    check('earliest event wins inside one pooled coordinate', int(latency[pooled_early]) == 0)
    pooled_late = 1024 + (50 // 4) * 32 + (100 // 4)
    check('an event at 1000 us maps to latency 1', int(latency[pooled_late]) == 1)
    untouched = [i for i in range(DIM) if i not in (pooled_early, pooled_late)]
    check('coordinates that never fired keep the sentinel 1024',
          bool((latency[untouched] == LEVELS).all()))
    check('exactly two coordinates fired', int((latency < LEVELS).sum()) == 2)


def test_latency_buckets(tmp):
    def bucket(relative_us):
        t = np.array([0, relative_us], dtype=np.int64)
        x = np.array([100, 4], dtype=np.int64)
        y = np.array([100, 4], dtype=np.int64)
        p = np.zeros(2, dtype=np.int64)
        latency, _ = encode_clip(t, x, y, p)
        return int(latency[(4 // 4) * 32 + (4 // 4)])
    check('relative 0 us maps to latency 0', bucket(0) == 0)
    check('relative 500000 us maps to latency 512', bucket(500_000) == 512)
    check('the last microsecond inside the window maps to latency 1023',
          bucket(WINDOW_US - 1) == 1023)
    check('an event exactly at the window edge is outside', bucket(WINDOW_US) == LEVELS)


def test_pooling_merges_neighbours(tmp):
    xs = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    ys = np.array([7, 7, 7, 7, 7], dtype=np.int64)
    t = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.zeros(5, dtype=np.int64)
    latency, events = encode_clip(t, xs, ys, p)
    check('five events all land inside the window', events == 5)
    check('x in 0..3 share one pooled coordinate', int(latency[(7 // 4) * 32 + 0]) == 0)
    check('x = 4 opens the next pooled coordinate', int(latency[(7 // 4) * 32 + 1]) == 0)
    check('the two polarities are separate planes',
          int(latency[1024 + (7 // 4) * 32 + 0]) == LEVELS)


def test_prepared_cache(tmp):
    sys.path.insert(0, str(ROOT))
    from snn_cuda.experiments.run_cifar10dvs_smoke import capacity_of
    check('capacity rule matches the event protocol formula', capacity_of(1800, 2) == 7680)
    check('capacity rule for the full ten-class split', capacity_of(9000, 10) == 181760)
def test_fit_stream(tmp):
    """Drive the frozen core through the smoke driver on synthetic features."""
    from snn_cuda.experiments.run_cifar10dvs_smoke import fit_arm
    from snn_cuda.experiments.run_equal_j_confirmation import evaluate
    from snn_cuda.tc_crp_core import TCCRPCore

    generator = torch.Generator().manual_seed(11)
    rows, dim, classes = 256, 2048, 2
    x = torch.randint(0, LEVELS + 1, (rows, dim), generator=generator, dtype=torch.int32)
    y = (torch.arange(rows) % classes).to(torch.int64)
    points = [1024, 2048]
    config = dict(classes=classes, dim=dim, k=128, bound=10 ** 9, batch=128,
                  epochs_max=20, points=points)
    state = fit_arm(101, x, y, config, tmp / 'cell', 'dry-run-hash', time.time() + 600)
    check('synthetic stream reaches every budget endpoint', state['status'] == 'complete')
    check('saved endpoints are recorded in order', state['saved_points'] == points)
    core = TCCRPCore.from_state_dict(state['core'])
    check('the restored core sits exactly on the last endpoint', core.J == points[-1])
    check('weight row sums stay zero after the stream',
          bool((core.W.to(torch.int64).sum(1) == 0).all()))
    metrics, pred = evaluate(x, y, core.W)
    check('evaluation returns one prediction per row', len(pred) == rows)
    check('evaluation accuracy is a probability', 0.0 <= metrics['accuracy'] <= 1.0)


def test_full_fit_stream(tmp):
    """Drive all three arms through the full-run driver on synthetic features."""
    from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
    from snn_cuda.experiments.run_equal_j_confirmation import evaluate
    from snn_cuda.tc_crp_core import TCCRPCore

    generator = torch.Generator().manual_seed(23)
    rows, dim, classes = 384, 2048, 10
    x = torch.randint(0, LEVELS + 1, (rows, dim), generator=generator, dtype=torch.int32)
    y = (torch.arange(rows) % classes).to(torch.int64)
    points = [2048, 4096]
    config = dict(classes=classes, dim=dim, k=128, bound=10 ** 9, batch=128,
                  epochs_max=20, points=points)
    for offset, method in enumerate(('A', 'CUM', 'H2')):
        destination = tmp / ('full_cell_' + method)
        state = fit_arm(method, 101 + offset, x, y, config, destination, 'dry-run-hash',
                        time.time() + 600)
        check(method + ' reaches every budget endpoint', state['status'] == 'complete')
        check(method + ' records its endpoints in order', state['saved_points'] == points)
        core = TCCRPCore.from_state_dict(state['core'])
        check(method + ' stops exactly on the last endpoint', core.J == points[-1])
        check(method + ' keeps zero weight row sums',
              bool((core.W.to(torch.int64).sum(1) == 0).all()))
        if method == 'A':
            check('A carries no historical memory', state['demand'] is None)
        else:
            expected = state['demand'] - core.W if method == 'H2' else state['demand']
            check(method + ' memory equals cumulative demand minus actual writes',
                  torch.equal(core.memory, expected))
        metrics, pred = evaluate(x, y, core.W)
        check(method + ' evaluates one prediction per row', len(pred) == rows)

def main():
    import shutil
    tmp = ROOT / 'snn_cuda/runs/budget_tracking_v1/_cifar10dvs_checks'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        test_reference_agreement(tmp)
        test_encoding_semantics(tmp)
        test_latency_buckets(tmp)
        test_pooling_merges_neighbours(tmp)
        test_prepared_cache(tmp)
        test_fit_stream(tmp)
        test_full_fit_stream(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('checks passed: %d' % len(PASSED))
    for name in PASSED:
        print('  ok  ' + name)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
