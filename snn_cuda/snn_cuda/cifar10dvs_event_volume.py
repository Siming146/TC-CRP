"""Deterministic full-clip CIFAR10-DVS event-count volume.

This is a separate candidate representation. It does not change the frozen
first-event encoder or the A/CUM/H2 learning rules.
"""
from __future__ import annotations

import numpy as np

from snn_cuda.cifar10dvs_first_spike import SENSOR

TIME_BINS = 10
GRID = 64
POOL = SENSOR // GRID
CHANNELS = 2
COUNT_LIMIT = np.iinfo(np.uint16).max


def encode_events(t, x, y, polarity, *, time_bins=TIME_BINS, grid=GRID):
    """Return [T, 2, H, W] uint16 counts in equal-event temporal slices.

    Slices follow temporal order. The inputs are the arrays from load_aedat2;
    every source event contributes exactly once unless a voxel overflows uint16.
    No labels, test data, or fitted statistics enter this transformation.
    """
    if time_bins < 1 or grid < 1 or SENSOR % grid:
        raise ValueError("Invalid time-bin count or sensor grid")
    n = len(t)
    if not all(len(v) == n for v in (x, y, polarity)):
        raise ValueError("Event array lengths differ")
    volume = np.zeros((time_bins, CHANNELS, grid, grid), dtype=np.uint16)
    if n == 0:
        return volume, 0
    if (np.any(x < 0) or np.any(x >= SENSOR) or np.any(y < 0) or
            np.any(y >= SENSOR) or np.any((polarity != 0) & (polarity != 1))):
        raise ValueError("Event coordinate or polarity outside sensor")
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Events must be ordered by timestamp")
    pool = SENSOR // grid
    slot = (np.arange(n, dtype=np.int64) * time_bins) // n
    index = (((slot * CHANNELS + polarity) * grid + y // pool) * grid + x // pool)
    counts = np.bincount(index, minlength=time_bins * CHANNELS * grid * grid)
    clipped = int((counts > COUNT_LIMIT).sum())
    volume = np.minimum(counts, COUNT_LIMIT).astype(np.uint16).reshape(
        time_bins, CHANNELS, grid, grid
    )
    return volume, clipped


def encode_file(path, *, time_bins=TIME_BINS, grid=GRID):
    from snn_cuda.cifar10dvs_first_spike import load_aedat2

    t, x, y, polarity = load_aedat2(path)
    volume, clipped = encode_events(t, x, y, polarity,
                                    time_bins=time_bins, grid=grid)
    return volume, dict(events=len(t), span_us=int(t[-1] - t[0]),
                        clipped_voxels=clipped)
