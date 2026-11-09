"""Fixed first-event representation of original N-MNIST ATIS clips.

The encoding contract mirrors the CIFAR10-DVS and DVS128 Gesture adapters: a
fixed window measured from each clip's first event, both polarities kept apart,
and one integer latency per sensor coordinate in [0, 1024], where 1024 means the
coordinate never fired inside the window.

N-MNIST uses a 34x34 ATIS sensor and packs every event into five bytes:
byte 0 is x, byte 1 is y, bit 7 of byte 2 is the polarity and bits 6..0 of byte 2
plus bytes 3 and 4 form a 23-bit microsecond timestamp.

Address decoding follows the published spikingjelly ATIS loader, which is the
community reference for this archive.

This adapter performs no model fitting and no accuracy evaluation.
"""
import numpy as np

WINDOW_US = 1_000_000
LEVELS = 1024
SENSOR = 34
PLANE = SENSOR * SENSOR
DIM = PLANE * 2


def load_atis_bin(path):
    """Return (t, x, y, p) int64 arrays for one ATIS clip."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError('Clip has no bytes: ' + str(path))
    if raw.size % 5:
        raise ValueError('ATIS payload is not a whole number of 5-byte events: ' + str(path))
    data = raw.astype(np.uint32)
    x = data[0::5]
    y = data[1::5]
    head = data[2::5]
    p = (head & 128) >> 7
    t = ((head & 127) << 16) | (data[3::5] << 8) | data[4::5]
    if int(x.max()) >= SENSOR or int(y.max()) >= SENSOR:
        raise ValueError('Event outside the 34x34 N-MNIST sensor: ' + str(path))
    return t.astype(np.int64), x.astype(np.int64), y.astype(np.int64), p.astype(np.int64)


def encode_clip(t, x, y, p, window_us=WINDOW_US):
    """Return (latency[DIM] int32, events_inside_window)."""
    first = np.full(DIM, LEVELS, dtype=np.int32)
    if not len(t):
        return first, 0
    relative = t - int(t.min())
    inside = relative < window_us
    count = int(inside.sum())
    if not count:
        return first, 0
    index = p[inside] * PLANE + y[inside] * SENSOR + x[inside]
    if int(index.min()) < 0 or int(index.max()) >= DIM:
        raise ValueError('Coordinate index outside the fixed feature map')
    latency = (relative[inside] * LEVELS) // window_us
    np.minimum.at(first, index, latency)
    return first, count


def encode_file(path, window_us=WINDOW_US):
    """Return (latency[DIM] int32, events_inside_window, span_us)."""
    t, x, y, p = load_atis_bin(path)
    latency, count = encode_clip(t, x, y, p, window_us=window_us)
    return latency, count, int(t.max() - t.min())
