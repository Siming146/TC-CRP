"""Encode the original N-MNIST ATIS clips into frozen first-event features.

N-MNIST ships its own official Train/ and Test/ trees, so the published split is
used as-is: 60000 training clips and 10000 test clips, ten classes each.

The encoder is the one shared with the CIFAR10-DVS and DVS128 Gesture adapters,
so an N-MNIST row and a CIFAR10-DVS row come from the same contract.

Nothing already prepared is overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / 'snn_cuda'):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.nmnist_first_spike import DIM, LEVELS, SENSOR, WINDOW_US, encode_file

DATA = ROOT / 'data/NMNIST'
BLOCK = 1024 * 1024
CLASS_NAMES = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def clip_files(directory):
    files = sorted(directory.glob('*.bin'))
    if not files:
        raise RuntimeError('No .bin clips under ' + str(directory))
    return files


def encode_split(entries, started):
    latencies, labels, names, audit = [], [], [], []
    for label, class_dir, path in entries:
        if time.time() - started > 7200:
            raise TimeoutError('Preparation exceeded the fixed wall-clock cap')
        latency, events, span = encode_file(path)
        if latency.dtype != np.int32 or latency.shape != (DIM,):
            raise ArithmeticError('Unexpected encoded row structure')
        if int(latency.min()) < 0 or int(latency.max()) > LEVELS:
            raise ArithmeticError('Latency outside the fixed integer range')
        latencies.append(latency)
        labels.append(label)
        names.append(class_dir + '/' + path.name)
        audit.append(dict(split=class_dir, clip=path.name, label=label,
                          events_in_window=events, span_us=span))
    x = torch.from_numpy(np.stack(latencies))
    y = torch.tensor(labels, dtype=torch.int64)
    if x.dtype != torch.int32 or tuple(x.shape) != (len(y), DIM):
        raise ArithmeticError('Encoded split has an invalid structure')
    return x, y, names, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='snn_cuda/runs/budget_tracking_v1/nmnist_full_20260926')
    args = parser.parse_args()
    out = ROOT / args.out
    raw = DATA / 'raw'
    started = time.time()
    if (out / 'data_manifest.json').exists():
        raise RuntimeError('Prepared data already exists; do not overwrite: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    splits = {'train': [], 'test': []}
    for label, name in enumerate(CLASS_NAMES):
        for split, folder in (('train', 'Train'), ('test', 'Test')):
            directory = raw / folder / str(label)
            if not directory.is_dir():
                raise RuntimeError('Missing class directory: ' + str(directory))
            for path in clip_files(directory):
                splits[split].append((label, folder, path))
    manifest = dict(schema='tc-crp-nmnist-features-v1',
                    classes=list(CLASS_NAMES), sensor=SENSOR,
                    encoding=dict(window_us=WINDOW_US, levels=LEVELS, dim=DIM,
                                  polarity='both', pooling='none',
                                  rule='earliest event per 2x34x34 coordinate; 1024 = never fired'),
                    split=dict(rule='published N-MNIST Train/Test trees, used as-is; class counts unequal by design'),
                    source='data/NMNIST/raw', splits={})
    for split in ('train', 'test'):
        x, y, names, audit = encode_split(splits[split], started)
        pack = dict(x=x, y=y, row_ids=torch.arange(len(y)),
                    clip_names=names, classes=list(CLASS_NAMES))
        path = out / (split + '.pt')
        temporary = path.with_name(path.name + '.tmp')
        torch.save(pack, temporary)
        temporary.replace(path)
        (out / ('clip_audit_' + split + '.json')).write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        counts = {name: int((y == label).sum()) for label, name in enumerate(CLASS_NAMES)}
        manifest['splits'][split] = dict(
            n=len(y), sha256=sha256(path), per_class=counts,
            never_fired=float((x == LEVELS).double().mean()),
            mean_latency=float(x[x < LEVELS].double().mean()) if bool((x < LEVELS).any()) else None)
        print(json.dumps(dict(split=split, n=len(y), per_class=counts,
                              seconds=round(time.time() - started, 1))), flush=True)
    (out / 'data_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(manifest=str(out / 'data_manifest.json'),
                          seconds=round(time.time() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
