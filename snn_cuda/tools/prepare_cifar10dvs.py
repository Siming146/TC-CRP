"""Encode original CIFAR10-DVS clips into frozen first-event features.

Within each class directory the clips are ordered by their numeric file name and
split the way the published convention does: the first `--train-per-class` clips
go to training, the next `--test-per-class` clips go to testing. The encoder is
the one shared with the DVS128 Gesture adapter, so a CIFAR10-DVS row and a
Gesture row are produced by exactly the same contract.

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

from snn_cuda.cifar10dvs_first_spike import DIM, LEVELS, POOL, SENSOR, WINDOW_US, encode_file

DATA = ROOT / 'data/CIFAR10DVS'
BLOCK = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def clip_files(directory):
    files = [p for p in directory.iterdir() if p.suffix == '.aedat']
    if not files:
        raise RuntimeError('No .aedat clips under ' + str(directory))
    index = {}
    for path in files:
        tail = path.stem.rsplit('_', 1)[-1]
        if not tail.isdigit() or int(tail) in index:
            raise RuntimeError('Clip name has no unique numeric suffix: ' + path.name)
        index[int(tail)] = path
    return [index[key] for key in sorted(index)]


def encode_split(entries, started):
    latencies, labels, names, audit = [], [], [], []
    for label, name, path in entries:
        if time.time() - started > 3600:
            raise TimeoutError('Preparation exceeded the fixed wall-clock cap')
        latency, events, span = encode_file(path)
        if latency.dtype != np.int32 or latency.shape != (DIM,):
            raise ArithmeticError('Unexpected encoded row structure')
        if int(latency.min()) < 0 or int(latency.max()) > LEVELS:
            raise ArithmeticError('Latency outside the fixed integer range')
        latencies.append(latency)
        labels.append(label)
        names.append(name + '/' + path.name)
        audit.append(dict(name=name, clip=path.name, label=label,
                          events_in_window=events, span_us=span))
        print(json.dumps(dict(encoded=str(path), events=events, span_us=span,
                              seconds=round(time.time() - started, 1))), flush=True)
    x = torch.from_numpy(np.stack(latencies))
    y = torch.tensor(labels, dtype=torch.int64)
    if x.dtype != torch.int32 or tuple(x.shape) != (len(y), DIM):
        raise ArithmeticError('Encoded split has an invalid structure')
    return x, y, names, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', nargs='+', default=['airplane', 'automobile'])
    parser.add_argument('--train-per-class', type=int, default=900)
    parser.add_argument('--test-per-class', type=int, default=100)
    parser.add_argument('--out', default='snn_cuda/runs/budget_tracking_v1/cifar10dvs_smoke_20260925')
    args = parser.parse_args()
    out = ROOT / args.out
    raw = DATA / 'raw'
    started = time.time()
    if (out / 'data_manifest.json').exists():
        raise RuntimeError('Prepared data already exists; do not overwrite: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    splits = {'train': [], 'test': []}
    for label, name in enumerate(args.classes):
        files = clip_files(raw / name)
        need = args.train_per_class + args.test_per_class
        if len(files) < need:
            raise RuntimeError('%s has only %d clips, need %d' % (name, len(files), need))
        if len(files) != need:
            print(json.dumps(dict(note='extra clips ignored beyond the fixed split',
                                  name=name, available=len(files), used=need)), flush=True)
        for path in files[:args.train_per_class]:
            splits['train'].append((label, name, path))
        for path in files[args.train_per_class:need]:
            splits['test'].append((label, name, path))
    manifest = dict(schema='tc-crp-cifar10dvs-features-v1', classes=list(args.classes),
                    encoding=dict(window_us=WINDOW_US, levels=LEVELS, dim=DIM, pool=POOL,
                                  sensor=SENSOR, polarity='both',
                                  rule='earliest event per 4x4x2 pooled coordinate; 1024 = never fired'),
                    split=dict(rule='per class, numeric clip order, first train then test',
                               train_per_class=args.train_per_class,
                               test_per_class=args.test_per_class,
                               standard_cifar10_convention=(args.train_per_class == 900
                                                            and args.test_per_class == 100)),
                    source='data/CIFAR10DVS/raw', splits={})
    for split in ('train', 'test'):
        x, y, names, audit = encode_split(splits[split], started)
        pack = dict(x=x, y=y, row_ids=torch.arange(len(y)),
                    clip_names=names, classes=list(args.classes))
        path = out / (split + '.pt')
        temporary = path.with_name(path.name + '.tmp')
        torch.save(pack, temporary)
        temporary.replace(path)
        (out / ('clip_audit_' + split + '.json')).write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        counts = {name: int((y == label).sum()) for label, name in enumerate(args.classes)}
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
