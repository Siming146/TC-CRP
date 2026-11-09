"""Fixed first-event representation of original CIFAR10-DVS AEDAT2 clips.

The encoding contract is deliberately identical to the DVS128 Gesture adapter:
a one-second window measured from each clip's first event, 4x4 pooling on the
128x128 sensor, both polarities, and 2048 integer latencies in [0, 1024], where
1024 means the pooled coordinate produced no event inside the window.

Address decoding and the (x, y, p) convention follow the published spikingjelly
CIFAR10DVS loader, which is the community reference for this archive.

This adapter performs no model fitting and no accuracy evaluation.
"""
import numpy as np

WINDOW_US = 1_000_000
LEVELS = 1024
DIM = 2048
SENSOR = 128
POOL = 4
GRID = SENSOR // POOL       # 32
PLANE = GRID * GRID         # 1024


def load_aedat2(path):
    """Return (t, x, y, p) int64 arrays for one AEDAT2 clip."""
    with open(path, 'rb') as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.startswith(b'#'):
                stream.seek(position)
                break
        payload = stream.read()
    if len(payload) % 8:
        raise ValueError('Odd AEDAT2 payload length in ' + str(path))
    words = np.frombuffer(payload, dtype='>u4').reshape(-1, 2)
    address, timestamp = words[:, 0], words[:, 1]
    if not len(timestamp):
        raise ValueError('Clip has no events: ' + str(path))
    raw_x = (address & 0xFE) >> 1
    raw_y = (address & 0x7F00) >> 8
    polarity = address & 0x1
    if int(raw_x.max()) >= SENSOR or int(raw_y.max()) >= SENSOR:
        raise ValueError('Event outside the 128x128 CIFAR10-DVS sensor')
    t = timestamp.astype(np.int64)
    x = (SENSOR - 1 - raw_y).astype(np.int64)
    y = (SENSOR - 1 - raw_x).astype(np.int64)
    p = (1 - polarity).astype(np.int64)
    return t, x, y, p


def encode_clip(t, x, y, p, window_us=WINDOW_US):
    """Return (latency[2048] int32, events_inside_window).

    The latency of a pooled coordinate is the earliest event that landed there
    inside the window; coordinates that never fired keep the sentinel 1024.
    """
    first = np.full(DIM, LEVELS, dtype=np.int32)
    if not len(t):
        return first, 0
    relative = t - int(t.min())
    inside = relative < window_us
    count = int(inside.sum())
    if not count:
        return first, 0
    index = p[inside] * PLANE + (y[inside] // POOL) * GRID + x[inside] // POOL
    if int(index.min()) < 0 or int(index.max()) >= DIM:
        raise ValueError('Pooled coordinate index outside the fixed feature map')
    latency = (relative[inside] * LEVELS) // window_us
    np.minimum.at(first, index, latency)
    return first, count


def encode_file(path, window_us=WINDOW_US):
    """Return (latency[2048] int32, events_inside_window, span_us)."""
    t, x, y, p = load_aedat2(path)
    latency, count = encode_clip(t, x, y, p, window_us=window_us)
    return latency, count, int(t.max() - t.min())
