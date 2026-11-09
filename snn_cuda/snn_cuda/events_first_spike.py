"""Fixed first-event representation of original DVS128 Gesture AEDAT3 clips.

Format reference: https://docs.inivation.com/software/software-advanced-usage/file-formats/aedat-3.1.html
This adapter performs no model fitting or accuracy evaluation.
"""
import csv
import io
import re
import struct
import numpy as np

WINDOW_US = 1_000_000
LEVELS = 1024
DIM = 2048


def annotations(text):
    result = []
    rows = csv.reader(io.StringIO(text.strip()))
    header = next(rows)
    if [s.strip() for s in header] != ['class', 'startTime_usec', 'endTime_usec']:
        raise ValueError('Unexpected original annotation header: ' + str(header))
    for index, row in enumerate(rows):
        if not row:
            continue
        label, start, end = map(int, row)
        if not 1 <= label <= 11 or not 0 <= start < end:
            raise ValueError('Invalid label or time interval')
        result.append(dict(annotation_row=index, label=label-1, start_us=start, end_us=end))
    if not result:
        raise ValueError('Empty annotation file')
    return result


def subject(recording):
    match = re.fullmatch(r'user(\d{2})_[A-Za-z0-9_]+\.aedat', recording)
    if not match:
        raise ValueError('Unexpected recording name: ' + recording)
    return int(match.group(1))


def polarity_packets(stream, stats):
    first = stream.readline(4096)
    if not first.startswith(b'#!AER-DAT3.'):
        raise ValueError('Expected AEDAT3 header')
    for _ in range(1000):
        line = stream.readline(4096)
        if line.rstrip(b'\r\n') == b'#!END-HEADER':
            break
        if not line.startswith(b'#'):
            raise ValueError('Missing AEDAT header terminator')
    else:
        raise ValueError('Oversized AEDAT header')
    stats.update(packets=0, polarity_events=0, invalid_polarity_events=0,
                 other_packets=0, timestamp_min=None, timestamp_max=None,
                 timestamp_regressions=0, regression_examples=[])
    last_t = None
    sources = set()
    while True:
        head = stream.read(28)
        if not head:
            return
        if len(head) != 28:
            raise ValueError('Truncated AEDAT packet header')
        kind, source, size, offset, overflow, capacity, number, valid = struct.unpack('<hhiiiiii', head)
        if not (0 <= valid <= number == capacity and 4 <= size <= 100_000_000
                and 0 <= capacity and size*capacity <= 100_000_000 and overflow >= 0):
            raise ValueError('Invalid AEDAT packet dimensions/counts')
        data = stream.read(size * capacity)
        if len(data) != size * capacity:
            raise ValueError('Truncated AEDAT packet payload')
        stats['packets'] += 1
        if kind != 1:
            stats['other_packets'] += 1
            continue
        if size != 8 or offset != 4:
            raise ValueError('Unexpected polarity event layout')
        sources.add(source)
        if len(sources) != 1:
            raise ValueError('Multiple polarity sources require a new protocol')
        words = np.frombuffer(data, dtype='<u4').reshape(-1, 2)
        mask = (words[:, 0] & 1) != 0
        if int(mask.sum()) != valid:
            raise ValueError('Packet valid count disagrees with validity bits')
        stats['invalid_polarity_events'] += number - valid
        addr = words[mask, 0]
        low_t = words[mask, 1].astype(np.int64)
        if np.any(low_t >= 2**31):
            raise ValueError('Invalid signed timestamp')
        t = low_t | (overflow << 31)
        x, y, p = (addr >> 17) & 32767, (addr >> 2) & 32767, (addr >> 1) & 1
        if np.any(x >= 128) or np.any(y >= 128):
            raise ValueError('Event outside DVS128 sensor')
        if not len(t):
            continue
        # The official archive's edited user08_led contains a timestamp regression.
        # Keep the raw timestamps, audit every regression, and reduce by time minima.
        backwards=np.flatnonzero(t[1:] < t[:-1])
        examples=[(int(t[i]),int(t[i+1])) for i in backwards[:5]]
        count=len(backwards)
        if last_t is not None and t[0] < last_t:
            count+=1
            examples.insert(0,(last_t,int(t[0])))
        stats['timestamp_regressions']+=count
        stats['regression_examples']=(stats['regression_examples']+examples)[:10]
        last_t = int(t[-1])
        stats['polarity_events'] += len(t)
        stats['timestamp_min'] = int(t.min()) if stats['timestamp_min'] is None else min(stats['timestamp_min'],int(t.min()))
        stats['timestamp_max'] = int(t.max()) if stats['timestamp_max'] is None else max(stats['timestamp_max'],int(t.max()))
        yield t, x.astype(np.int64), y.astype(np.int64), p.astype(np.int64)


def update_first(first, clip, packet):
    t, x, y, p = packet
    start, stop = clip['start_us'], min(clip['end_us'], clip['start_us']+WINDOW_US)
    mask = (t >= start) & (t < stop)
    if not mask.any():
        return 0
    index = p[mask]*1024 + (y[mask]//4)*32 + x[mask]//4
    latency = (t[mask]-start)*LEVELS//WINDOW_US
    np.minimum.at(first, index, latency)
    return int(mask.sum())


def encode_recording(stream, clips):
    first = np.full((len(clips), DIM), LEVELS, dtype=np.int32)
    counts = np.zeros(len(clips), dtype=np.int64)
    stats = {}
    for packet in polarity_packets(stream, stats):
        lo, hi = int(packet[0].min()), int(packet[0].max())
        for i, clip in enumerate(clips):
            if hi >= clip['start_us'] and lo < min(clip['end_us'], clip['start_us']+WINDOW_US):
                counts[i] += update_first(first[i], clip, packet)
    if stats['polarity_events'] == 0:
        raise ValueError('Recording has no valid polarity events')
    return first, counts.tolist(), stats
