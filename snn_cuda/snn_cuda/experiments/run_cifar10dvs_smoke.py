"""Two-class CIFAR10-DVS smoke run of the frozen publication method A.

This is a pipeline check on a reduced subset, not a scientific comparison. It
exists to confirm that original CIFAR10-DVS clips pass through the same
first-event encoding contract as the DVS128 Gesture work and that the frozen
publication core still trains, saves, restores and evaluates unchanged on them.

Everything is fixed before training: the feature caches, the action-budget
endpoints, the seeds and the test rule. Nothing already written is overwritten.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / 'snn_cuda'):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.tc_crp_core import TCCRPCore
from snn_cuda.experiments.run_publication_v22 import vote_batch
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha, write_json)

OUT = REPO / 'snn_cuda/runs/budget_tracking_v1/cifar10dvs_smoke_20260925'
METHODS = ('A',)
SEEDS = (101, 211, 307)
DIM = 2048
K = 128
BOUND = 10 ** 9
BATCH = 128
EPOCHS_MAX = 20
MAX_WALL_SECONDS = 1800
SOURCES = (
    'snn_cuda/snn_cuda/tc_crp_core.py',
    'snn_cuda/snn_cuda/pairing.py',
    'snn_cuda/snn_cuda/experiments/run_publication_v22.py',
    'snn_cuda/snn_cuda/cifar10dvs_first_spike.py',
    'snn_cuda/snn_cuda/experiments/run_cifar10dvs_smoke.py',
    'snn_cuda/tools/download_cifar10dvs.py',
    'snn_cuda/tools/prepare_cifar10dvs.py',
)


def capacity_of(n_train, classes):
    """Largest action count one full epoch can produce, as used by the event protocol."""
    return 2 * K * classes * math.ceil(n_train / BATCH)


def freeze():
    manifest = read_json(OUT / 'data_manifest.json')
    for split in ('train', 'test'):
        if sha(OUT / (split + '.pt')) != manifest['splits'][split]['sha256']:
            raise RuntimeError('Prepared feature cache changed: ' + split)
        if int(manifest['encoding']['dim']) != DIM or int(manifest['encoding']['levels']) != 1024:
            raise RuntimeError('Prepared feature contract differs from the frozen encoding')
    classes = len(manifest['classes'])
    n_train = manifest['splits']['train']['n']
    capacity = capacity_of(n_train, classes)
    protocol = dict(
        schema='tc-crp-cifar10dvs-smoke-v1',
        kind='pipeline smoke check on a reduced CIFAR10-DVS subset; not a scientific comparison',
        authorization='User: 我当前论文里的模型跑一下CIFAR10DVS; two-class smoke scope chosen by the user',
        methods=list(METHODS), seeds=list(SEEDS), classes=classes, dim=DIM, k=K, bound=BOUND,
        batch=BATCH, margin=1, epochs_max=EPOCHS_MAX,
        points=[capacity * i for i in (3, 6, 12)],
        capacity_rule='2 * k * classes * ceil(n_train / batch): one full epoch of maximal action supply',
        primary='largest fixed J test accuracy for A at three training-order seeds',
        epochs_note='J is an absolute even cap on cumulative coordinate writes, not a per-epoch quota',
        test_evaluations=len(SEEDS), validation_evaluations=0,
        max_wall_seconds=MAX_WALL_SECONDS,
        data_manifest_sha256=sha(OUT / 'data_manifest.json'),
        data_sha256={s: manifest['splits'][s]['sha256'] for s in ('train', 'test')},
        source_sha256={p: sha(REPO / p) for p in SOURCES},
    )
    path = OUT / 'protocol.json'
    if path.exists():
        if read_json(path) != protocol:
            raise RuntimeError('Frozen protocol differs; no silent revision')
    else:
        write_json(path, protocol)
    return protocol


def gpu_gate():
    """Check the fixed device through torch only; no external process is needed.

    The footprint torch reports already includes this process's own CUDA context
    and the desktop compositor, so the idle test is a generous ceiling: a real
    competing training job on this 6 GB laptop part would exceed it.
    """
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for this run')
    name = torch.cuda.get_device_name(0)
    if '4050' not in name:
        raise RuntimeError('Expected the fixed RTX 4050, found: ' + name)
    free, total = torch.cuda.mem_get_info(0)
    used_mb = (total - free) / 1024 ** 2
    if used_mb > 2048:
        raise RuntimeError('Expected an otherwise idle GPU; %.1f MB already in use' % used_mb)
    return dict(gpu=name, memory_used_mb=round(used_mb, 1),
                memory_total_mb=round(total / 1024 ** 2, 1), idle_ceiling_mb=2048,
                checked_at_unix=time.time())


def fit_arm(seed, x, y, config, dest, protocol_hash, deadline):
    """Deterministic unit-transfer stream; test tensors never enter this function."""
    core = TCCRPCore('A', config['classes'], config['dim'], config['k'], config['bound'])
    rng = torch.Generator().manual_seed(seed)
    state = dict(method='A', seed=seed, protocol_sha256=protocol_hash, epochs=0, cursor=0,
                 samples_seen=0, vote_calls=0, order_hashes=[], saved_points=[], config=config)
    started = time.time()
    perm = None

    def persist(path):
        core.check_invariants()
        payload = dict(state, core=core.state_dict(), rng=rng.get_state(), perm=perm,
                       elapsed_seconds=time.time() - started)
        save_tensor(path, payload)
        return payload

    status = 'complete'
    for target in config['points']:
        while core.J < target:
            if time.time() >= deadline - 30:
                status = 'wallclock_stop'
                break
            if core.pending is None:
                if perm is None or state['cursor'] == len(y):
                    if state['epochs'] >= config['epochs_max']:
                        status = 'not_reached'
                        break
                    perm = torch.randperm(len(y), generator=rng)
                    state['order_hashes'].append(tensor_sha(perm))
                    state['epochs'] += 1
                    state['cursor'] = 0
                idx = perm[state['cursor']:state['cursor'] + config['batch']].to(x.device)
                votes = vote_batch(x[idx], y[idx], core.W.to(x.device), margin=1)[0].cpu()
                core.begin_batch(votes)
                state['cursor'] += len(idx)
                state['samples_seen'] += len(idx)
                state['vote_calls'] += 1
            previous = core.J
            before = core.W.clone()
            spent = core.advance(target)
            if spent != core.J - previous or spent != int((core.W.long() - before.long()).abs().sum()):
                raise ArithmeticError('Actual write count mismatch')
            core.check_invariants()
            if core.J > target:
                raise ArithmeticError('Budget overshoot')
        if status != 'complete':
            break
        state['saved_points'].append(target)
        persist(Path(dest) / ('budget_' + str(target) + '.pt'))
    state['status'] = status
    return persist(Path(dest) / 'final.pt')


def summarize():
    from scipy.stats import t
    protocol = read_json(OUT / 'protocol.json')
    protocol_hash = sha(OUT / 'protocol.json')
    cells = {}
    for seed in SEEDS:
        key = 'A/seed_' + str(seed)
        dest = OUT / key
        receipt = read_json(dest / 'test.json')
        saved = load_tensor(dest / 'test_predictions.pt')
        pred, y = saved['predictions'], saved['labels']
        if (receipt['protocol_sha256'] != protocol_hash
                or receipt['metrics']['prediction_sha256'] != tensor_sha(pred)
                or receipt['metrics']['correct'] != int((pred == y).sum())
                or receipt['metrics']['ties'] != int((pred == -1).sum())
                or receipt['checkpoint_sha256'] != sha(dest / 'final.pt')):
            raise ArithmeticError('Saved prediction/receipt audit failed for ' + key)
        cells[key] = receipt['metrics']
    accuracies = [cells['A/seed_' + str(s)]['accuracy'] for s in SEEDS]
    values = torch.tensor(accuracies, dtype=torch.float64)
    mean, sd = float(values.mean()), float(values.std())
    half = float(t.ppf(.975, len(SEEDS) - 1)) * sd / math.sqrt(len(SEEDS))
    result = dict(schema=protocol['schema'], complete=True, protocol_sha256=protocol_hash,
                  J=protocol['points'][-1], classes=protocol['classes'],
                  accuracies=accuracies, mean=mean, sample_sd=sd,
                  descriptive_ci95=[mean - half, mean + half], cells=cells,
                  inference=('Three training-order seeds on a two-class reduced subset; the interval '
                             'is descriptive only and this run is not a scientific comparison'))
    write_json(OUT / 'summary.json', result)
    return result


def run():
    protocol = freeze()
    protocol_hash = sha(OUT / 'protocol.json')
    with stage_lock(OUT / 'stage.lock'):
        ledger_path = OUT / 'ledger.json'
        if ledger_path.exists():
            raise RuntimeError('Stage has already started; do not automatically rerun or extend')
        ledger = dict(status='running', started_at_unix=time.time(), cells={}, test_receipts={})
        deadline = ledger['started_at_unix'] + protocol['max_wall_seconds']
        write_json(ledger_path, ledger)
        try:
            gate = gpu_gate()
            torch.set_num_threads(1)
            gate['environment'] = dict(torch=str(torch.__version__), python=sys.version,
                                       platform=platform.platform(), cuda=torch.version.cuda)
            write_json(OUT / 'preflight.json', gate)
            config = {k: protocol[k] for k in ('classes', 'dim', 'k', 'bound', 'batch',
                                               'epochs_max', 'points')}
            train = load_tensor(OUT / 'train.pt')
            x, y = train['x'].to('cuda'), train['y'].to('cuda')
            del train
            for seed in SEEDS:
                key = 'A/seed_' + str(seed)
                ledger['cells'][key] = {'status': 'started'}
                write_json(ledger_path, ledger)
                state = fit_arm(seed, x, y, config, OUT / key, protocol_hash, deadline)
                torch.cuda.synchronize()
                result = {k: state[k] for k in ('status', 'method', 'seed', 'samples_seen',
                                                'vote_calls', 'epochs', 'order_hashes',
                                                'saved_points', 'elapsed_seconds')}
                result.update(J=state['core']['J'], protocol_sha256=protocol_hash,
                              test_calls=0, validation_calls=0,
                              integer_rowsum_bound_checks=True)
                write_json(OUT / key / 'result.json', result)
                ledger['cells'][key] = result
                write_json(ledger_path, ledger)
                print(json.dumps(dict(cell=key, status=result['status'], J=result['J'])), flush=True)
                if result['status'] != 'complete':
                    ledger['status'] = result['status']
                    return
            if time.time() >= deadline - 30:
                raise TimeoutError('Training window exhausted before test')
            del x, y
            ledger['all_fitting_finished_at_unix'] = time.time()
            write_json(ledger_path, ledger)
            test = load_tensor(OUT / 'test.pt')
            xt, yt = test['x'].to('cuda'), test['y'].to('cuda')
            for seed in SEEDS:
                if time.time() >= deadline - 30:
                    raise TimeoutError('Window exhausted before test')
                key = 'A/seed_' + str(seed)
                dest = OUT / key
                ledger['test_receipts'][key] = 'started'
                write_json(ledger_path, ledger)
                checkpoint = dest / 'final.pt'
                state = load_tensor(checkpoint)
                if state['protocol_sha256'] != protocol_hash:
                    raise RuntimeError('Test checkpoint identity mismatch')
                core = TCCRPCore.from_state_dict(state['core'])
                if core.J != protocol['points'][-1] or state['status'] != 'complete':
                    raise RuntimeError('Test requires the fixed complete budget endpoint')
                metrics, pred = evaluate(xt, yt, core.W)
                per_class = {name: dict(n=int((test['y'] == index).sum()),
                                        correct=int(((pred == test['y']) & (test['y'] == index)).sum()))
                             for index, name in enumerate(test['classes'])}
                metrics['per_class'] = per_class
                save_tensor(dest / 'test_predictions.pt',
                            dict(predictions=pred, labels=test['y'], row_ids=test['row_ids']))
                write_json(dest / 'test.json', dict(metrics=metrics, protocol_sha256=protocol_hash,
                                                    checkpoint_sha256=sha(checkpoint),
                                                    test_sha256=protocol['data_sha256']['test']))
                ledger['test_receipts'][key] = 'complete'
                write_json(ledger_path, ledger)
            result = summarize()
            print(json.dumps(dict(mean=result['mean'], accuracies=result['accuracies'])), flush=True)
            ledger['status'] = 'complete'
        except Exception as exc:
            ledger['status'] = 'failed'
            ledger['failure'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            ledger['elapsed_window_seconds'] = time.time() - ledger['started_at_unix']
            write_json(ledger_path, ledger)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'run', 'summarize'])
    args = parser.parse_args()
    if args.mode == 'freeze':
        print(json.dumps(freeze(), ensure_ascii=False))
    elif args.mode == 'run':
        run()
    else:
        print(json.dumps(summarize()))
