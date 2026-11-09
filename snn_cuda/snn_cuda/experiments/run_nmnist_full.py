"""Full N-MNIST event run of the frozen A/CUM/H2 learning core.

N-MNIST is used here precisely because no earlier experiment in this project has
ever loaded it: the official Train/Test trees are untouched by the CIFAR10-DVS,
DVS128 Gesture, MNIST or Fashion-MNIST work, so this run is a genuine held-out
evaluation rather than a re-reading of an already used test split.

The action budget J counts cumulative coordinate writes, exactly as in the other
event protocols: one full epoch supplies at most 2 * k * classes * batches
actions. A reachability probe runs first and never loads the test split. Its only
output is how many unit modifications each arm can spend inside the fixed epoch
limit.

Nothing already written is overwritten.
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

from snn_cuda.tc_crp_core import TCCRPCore, centered_demand
from snn_cuda.experiments.run_publication_v22 import vote_batch
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha, write_json)

OUT = REPO / 'snn_cuda/runs/budget_tracking_v1/nmnist_full_20260926'
METHODS = ('A', 'CUM', 'H2')
SEEDS = (101, 211, 307, 401, 503)
PROBE_SEED = 101
DIM = 2312
K = 128
BOUND = 10 ** 9
BATCH = 128
EPOCHS_MAX = 20
MULTIPLES = (3, 6, 12)
PROBE_TARGET = 2 ** 62
MAX_WALL_SECONDS = 7200
PROBE_WALL_SECONDS = 1800
GPU_IDLE_CEILING_MB = 2048
SOURCES = (
    'snn_cuda/snn_cuda/tc_crp_core.py',
    'snn_cuda/snn_cuda/pairing.py',
    'snn_cuda/snn_cuda/experiments/run_publication_v22.py',
    'snn_cuda/snn_cuda/nmnist_first_spike.py',
    'snn_cuda/snn_cuda/experiments/run_nmnist_full.py',
    'snn_cuda/tools/download_nmnist.py',
    'snn_cuda/tools/prepare_nmnist.py',
)


def capacity_of(n_train, classes):
    """Largest action count one full epoch can produce, as fixed in the event protocol."""
    return 2 * K * classes * math.ceil(n_train / BATCH)


def grid():
    """Rotate arm order by seed so no arm always runs first."""
    return [(method, seed) for index, seed in enumerate(SEEDS)
            for method in METHODS[index % 3:] + METHODS[:index % 3]]


def prepared_manifest():
    manifest = read_json(OUT / 'data_manifest.json')
    for split in ('train', 'test'):
        if sha(OUT / (split + '.pt')) != manifest['splits'][split]['sha256']:
            raise RuntimeError('Prepared feature cache changed: ' + split)
    if int(manifest['encoding']['dim']) != DIM or int(manifest['encoding']['levels']) != 1024:
        raise RuntimeError('Prepared feature contract differs from the frozen encoding')
    return manifest


def gpu_gate():
    """Check the fixed device through torch only; no external process is needed.

    The footprint torch reports already includes this process's own CUDA context
    and the desktop compositor, so the idle test is a generous ceiling.
    """
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for this run')
    name = torch.cuda.get_device_name(0)
    if '4050' not in name:
        raise RuntimeError('Expected the fixed RTX 4050, found: ' + name)
    free, total = torch.cuda.mem_get_info(0)
    used_mb = (total - free) / 1024 ** 2
    if used_mb > GPU_IDLE_CEILING_MB:
        raise RuntimeError('Expected an otherwise idle GPU; %.1f MB already in use' % used_mb)
    return dict(gpu=name, memory_used_mb=round(used_mb, 1),
                memory_total_mb=round(total / 1024 ** 2, 1),
                idle_ceiling_mb=GPU_IDLE_CEILING_MB, checked_at_unix=time.time())


def fit_arm(method, seed, x, y, config, dest, protocol_hash, deadline):
    """Deterministic unit-transfer stream; test tensors never enter this function."""
    core = TCCRPCore(method, config['classes'], config['dim'], config['k'], config['bound'])
    rng = torch.Generator().manual_seed(seed)
    demand = None if method == 'A' else torch.zeros_like(core.memory)
    state = dict(method=method, seed=seed, protocol_sha256=protocol_hash, epochs=0, cursor=0,
                 samples_seen=0, vote_calls=0, order_hashes=[], saved_points=[], config=config)
    started = time.time()
    perm = None

    def memory_ok():
        if method == 'A':
            return True
        return torch.equal(core.memory, demand - core.W if method == 'H2' else demand)

    def persist(path):
        core.check_invariants()
        if not memory_ok():
            raise ArithmeticError('Memory must equal cumulative demand minus actual writes for H2')
        payload = dict(state, core=core.state_dict(), demand=demand, rng=rng.get_state(),
                       perm=perm, elapsed_seconds=time.time() - started)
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
                if demand is not None:
                    demand += centered_demand(votes)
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
            if not memory_ok():
                raise ArithmeticError('Per-batch memory identity failed')
        if status != 'complete':
            break
        state['saved_points'].append(target)
        persist(Path(dest) / ('budget_' + str(target) + '.pt'))
    state['status'] = status
    return persist(Path(dest) / 'final.pt')


def probe():
    """Record how many unit modifications each arm can spend inside the epoch limit."""
    manifest = prepared_manifest()
    path = OUT / 'probe' / 'probe.json'
    if path.exists():
        raise RuntimeError('A probe is already recorded; do not silently rerun it')
    classes = len(manifest['classes'])
    n_train = manifest['splits']['train']['n']
    capacity = capacity_of(n_train, classes)
    gate = gpu_gate()
    torch.set_num_threads(1)
    train = load_tensor(OUT / 'train.pt')
    x, y = train['x'].to('cuda'), train['y'].to('cuda')
    del train
    config = dict(classes=classes, dim=DIM, k=K, bound=BOUND, batch=BATCH,
                  epochs_max=EPOCHS_MAX, points=[PROBE_TARGET])
    record = dict(schema='tc-crp-nmnist-probe-v1', seed=PROBE_SEED,
                  capacity_per_epoch=capacity, epochs_max=EPOCHS_MAX, arms={}, gpu=gate,
                  note=('reachability only: the test split is never loaded and no accuracy '
                        'number is computed'))
    deadline = time.time() + PROBE_WALL_SECONDS
    for method in METHODS:
        destination = OUT / 'probe' / method / ('seed_' + str(PROBE_SEED))
        state = fit_arm(method, PROBE_SEED, x, y, config, destination, 'probe', deadline)
        reached = int(state['core']['J'])
        record['arms'][method] = dict(status=state['status'], J=reached, epochs=state['epochs'],
                                      samples_seen=state['samples_seen'],
                                      multiples_of_capacity=round(reached / capacity, 4),
                                      elapsed_seconds=round(state['elapsed_seconds'], 2))
        print(json.dumps(dict(arm=method, J=reached, epochs=state['epochs'],
                              status=state['status'])), flush=True)
    record['min_reachable_J'] = min(int(v['J']) for v in record['arms'].values())
    record['approved_multiples'] = [m for m in MULTIPLES if capacity * m <= record['min_reachable_J']]
    if not record['approved_multiples']:
        raise RuntimeError('No frozen capacity multiple is reachable by every arm')
    write_json(path, record)
    return record


def freeze():
    manifest = prepared_manifest()
    probe_path = OUT / 'probe' / 'probe.json'
    if not probe_path.exists():
        raise RuntimeError('The reachability probe must run before the protocol is frozen')
    probe_record = read_json(probe_path)
    classes = len(manifest['classes'])
    n_train = manifest['splits']['train']['n']
    capacity = capacity_of(n_train, classes)
    if int(probe_record['capacity_per_epoch']) != capacity:
        raise RuntimeError('The probe used a different per-epoch capacity')
    multiples = [int(m) for m in probe_record['approved_multiples']]
    protocol = dict(
        schema='tc-crp-nmnist-full-v1',
        kind='full ten-class N-MNIST event run of the frozen publication core',
        authorization=('User: 换一份从没被这些实验看过的数据重测; N-MNIST chosen because no '
                       'earlier project experiment ever loaded it'),
        held_out_note=('the official N-MNIST Train/Test trees were never used by any earlier '
                       'run in this project, unlike the CIFAR10-DVS test split'),
        methods=list(METHODS), seeds=list(SEEDS), classes=classes, dim=DIM, k=K, bound=BOUND,
        batch=BATCH, margin=1, epochs_max=EPOCHS_MAX,
        points=[capacity * m for m in multiples],
        capacity_per_epoch=capacity, capacity_multiples=multiples,
        capacity_rule='2 * k * classes * ceil(n_train / batch): one full epoch of maximal action supply',
        endpoint_rule=('endpoints are capacity multiples reachable by every arm in the frozen '
                       'reachability probe, which never used the test split or any accuracy number'),
        probe_sha256=sha(probe_path), probe_seed=PROBE_SEED,
        probe_arms={m: probe_record['arms'][m] for m in METHODS},
        train_size=n_train, test_size=manifest['splits']['test']['n'],
        split=manifest['split']['rule'], source='data/NMNIST/raw',
        primary='largest fixed J test accuracy, three arms at five training-order seeds',
        test_rule=('test tensors are first loaded only after every training cell reaches the '
                   'largest endpoint'),
        test_evaluations=len(METHODS) * len(SEEDS), validation_evaluations=0,
        max_wall_seconds=MAX_WALL_SECONDS,
        statistics=dict(contrasts=['CUM-A', 'H2-A', 'H2-CUM'],
                        interval='paired Student t, descriptive 95% over five seeds',
                        inference=('training-order seeds only; descriptive, not a population or '
                                   'multiplicity-adjusted claim')),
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


def summarize():
    from scipy.stats import t
    protocol = read_json(OUT / 'protocol.json')
    protocol_hash = sha(OUT / 'protocol.json')
    cells = {}
    for method, seed in grid():
        key = method + '/seed_' + str(seed)
        destination = OUT / key
        receipt = read_json(destination / 'test.json')
        saved = load_tensor(destination / 'test_predictions.pt')
        pred, y = saved['predictions'], saved['labels']
        if (receipt['protocol_sha256'] != protocol_hash
                or receipt['metrics']['prediction_sha256'] != tensor_sha(pred)
                or receipt['metrics']['correct'] != int((pred == y).sum())
                or receipt['metrics']['ties'] != int((pred == -1).sum())
                or receipt['checkpoint_sha256'] != sha(destination / 'final.pt')):
            raise ArithmeticError('Saved prediction/receipt audit failed for ' + key)
        cells[key] = receipt['metrics']
    methods = {}
    for method in METHODS:
        values = torch.tensor([cells[method + '/seed_' + str(s)]['accuracy'] for s in SEEDS],
                              dtype=torch.float64)
        methods[method] = dict(accuracies=values.tolist(), mean=float(values.mean()),
                               sample_sd=float(values.std()))
    contrasts = {}
    for a, b in (('CUM', 'A'), ('H2', 'A'), ('H2', 'CUM')):
        delta = (torch.tensor(methods[a]['accuracies'], dtype=torch.float64)
                 - torch.tensor(methods[b]['accuracies'], dtype=torch.float64))
        mean, sd = float(delta.mean()), float(delta.std())
        half = float(t.ppf(.975, len(SEEDS) - 1)) * sd / math.sqrt(len(SEEDS))
        contrasts[a + '-' + b] = dict(differences=delta.tolist(), mean=mean, sample_sd=sd,
                                      descriptive_ci95=[mean - half, mean + half])
    result = dict(schema=protocol['schema'], complete=True, protocol_sha256=protocol_hash,
                  J=protocol['points'][-1], capacity_multiples=protocol['capacity_multiples'],
                  classes=protocol['classes'], methods=methods, contrasts=contrasts, cells=cells,
                  inference=('Five training-order seeds on the published N-MNIST split; intervals '
                             'are descriptive and are not corrected for multiplicity'))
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
            for method, seed in grid():
                key = method + '/seed_' + str(seed)
                ledger['cells'][key] = {'status': 'started'}
                write_json(ledger_path, ledger)
                state = fit_arm(method, seed, x, y, config, OUT / key, protocol_hash, deadline)
                torch.cuda.synchronize()
                result = {k: state[k] for k in ('status', 'method', 'seed', 'samples_seen',
                                                'vote_calls', 'epochs', 'order_hashes',
                                                'saved_points', 'elapsed_seconds')}
                result.update(J=state['core']['J'], protocol_sha256=protocol_hash,
                              test_calls=0, validation_calls=0,
                              integer_rowsum_bound_memory_checks=True)
                write_json(OUT / key / 'result.json', result)
                ledger['cells'][key] = result
                write_json(ledger_path, ledger)
                print(json.dumps(dict(cell=key, status=result['status'], J=result['J'],
                                      epochs=result['epochs'])), flush=True)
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
            for method, seed in grid():
                if time.time() >= deadline - 30:
                    raise TimeoutError('Window exhausted before test')
                key = method + '/seed_' + str(seed)
                destination = OUT / key
                ledger['test_receipts'][key] = 'started'
                write_json(ledger_path, ledger)
                checkpoint = destination / 'final.pt'
                state = load_tensor(checkpoint)
                if state['protocol_sha256'] != protocol_hash:
                    raise RuntimeError('Test checkpoint identity mismatch')
                core = TCCRPCore.from_state_dict(state['core'])
                if core.J != protocol['points'][-1] or state['status'] != 'complete':
                    raise RuntimeError('Test requires the fixed complete budget endpoint')
                metrics, pred = evaluate(xt, yt, core.W)
                per_class = {name: dict(n=int((test['y'] == index).sum()),
                                        correct=int(((pred == test['y'])
                                                     & (test['y'] == index)).sum()))
                             for index, name in enumerate(test['classes'])}
                metrics['per_class'] = per_class
                save_tensor(destination / 'test_predictions.pt',
                            dict(predictions=pred, labels=test['y'], row_ids=test['row_ids']))
                write_json(destination / 'test.json',
                           dict(metrics=metrics, protocol_sha256=protocol_hash,
                                checkpoint_sha256=sha(checkpoint),
                                test_sha256=protocol['data_sha256']['test']))
                ledger['test_receipts'][key] = 'complete'
                write_json(ledger_path, ledger)
                print(json.dumps(dict(test=key, accuracy=metrics['accuracy'])), flush=True)
            result = summarize()
            print(json.dumps(dict(mean={m: result['methods'][m]['mean'] for m in METHODS})),
                  flush=True)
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
    parser.add_argument('mode', choices=['probe', 'freeze', 'run', 'summarize'])
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(), ensure_ascii=False))
    elif args.mode == 'freeze':
        print(json.dumps(freeze(), ensure_ascii=False))
    elif args.mode == 'run':
        run()
    else:
        print(json.dumps(summarize()))
