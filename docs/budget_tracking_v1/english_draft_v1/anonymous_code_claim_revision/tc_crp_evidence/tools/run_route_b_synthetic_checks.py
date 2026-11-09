"""Run the route-B synthetic CPU checks and record them.

The check module is written for pytest, but pytest is not installed in this
WSL environment. This runner supplies a minimal ``pytest.raises`` shim, imports
the check module directly and runs every ``test_*`` callable.

No dataset, no training run, no GPU and no model evaluation is involved.
The result is written to
``snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/checks/synthetic_checks.json``.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(ROOT, 'runs', 'budget_tracking_v1', 'route_b_experiments_20260923')
sys.path.insert(0, ROOT)


class _Raises(object):
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        if exc_type is None:
            raise AssertionError('DID NOT RAISE %r' % (self.exc,))
        return issubclass(exc_type, self.exc)


shim = types.ModuleType('pytest')
shim.raises = lambda exc, *a, **k: _Raises(exc)
sys.modules.setdefault('pytest', shim)

TEST_PATH = os.path.join(ROOT, 'tests', 'test_route_b_core.py')
CORE_PATH = os.path.join(ROOT, 'snn_cuda', 'route_b_core.py')

spec = importlib.util.spec_from_file_location('route_b_checks', TEST_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

names = sorted(n for n in dir(module) if n.startswith('test_') and callable(getattr(module, n)))
results = []
for name in names:
    started = time.time()
    try:
        getattr(module, name)()
        results.append({'name': name, 'passed': True, 'seconds': round(time.time() - started, 4)})
    except Exception as exc:  # noqa: BLE001 - the runner records any failure
        results.append({
            'name': name,
            'passed': False,
            'error': '%s: %s' % (type(exc).__name__, exc),
            'traceback': traceback.format_exc(),
        })


def sha256(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


payload = {
    'script': 'snn_cuda/tools/run_route_b_synthetic_checks.py',
    'pytest_available': False,
    'shim': 'minimal pytest.raises, provided by this runner',
    'test_file': 'snn_cuda/tests/test_route_b_core.py',
    'test_file_sha256': sha256(TEST_PATH),
    'core_file': 'snn_cuda/snn_cuda/route_b_core.py',
    'core_file_sha256': sha256(CORE_PATH),
    'checks_total': len(results),
    'checks_passed': sum(1 for item in results if item['passed']),
    'checks': results,
    'involves_dataset': False,
    'involves_training': False,
    'involves_gpu': False,
    'involves_model_evaluation': False,
}

checks_dir = os.path.join(RUN_DIR, 'checks')
if not os.path.isdir(checks_dir):
    os.makedirs(checks_dir)
out_path = os.path.join(checks_dir, 'synthetic_checks.json')
with open(out_path, 'w') as handle:
    json.dump(payload, handle, indent=2, ensure_ascii=False)

print('checks passed: %d / %d' % (payload['checks_passed'], payload['checks_total']))
for item in results:
    if not item['passed']:
        print('FAILED:', item['name'], item['error'])
print('written:', out_path)
