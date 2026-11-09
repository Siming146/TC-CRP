"""Build the anonymised code package for the ICLR 2027 submission.

Contents: the frozen algorithm core, the route-B training driver and its import
closure, the synthetic CPU checks, the cache builder and the read-only analysis
tool, plus the frozen protocols and the per-experiment summaries/ledgers. Model
checkpoints, dataset caches and figures are excluded; the README says how they
are rebuilt.

Every text file is scanned for absolute paths, home directories, usernames,
email addresses and local endpoints before it is copied. A manifest of SHA256
digests is written next to the package, and the package is zipped.
"""
import hashlib
import json
import os
import re
import shutil
import zipfile

ROOT = '/mnt/d/works/tc_crp'
SNN = os.path.join(ROOT, 'snn_cuda')
OUT = os.path.join(ROOT, 'docs', 'budget_tracking_v1', 'english_draft_v1', 'anonymous_code')
PKG = os.path.join(OUT, 'tc_crp_route_b_code')
RUNS = os.path.join(SNN, 'runs', 'budget_tracking_v1', 'route_b_experiments_20260923')

SEEDS = [
    'snn_cuda/route_b_core.py',
    'snn_cuda/tc_crp_core.py',
    'snn_cuda/random_pair_control_core.py',
    'snn_cuda/pairing.py',
    'snn_cuda/experiments/run_route_b_confirmation.py',
    'snn_cuda/experiments/run_publication_v22.py',
]
EXTRA_CODE = [
    'snn_cuda/__init__.py',
    'snn_cuda/experiments/__init__.py',
    'snn_cuda/ext.py',
    'tools/analyze_route_b.py',
    'tools/prepare_route_b_caches.py',
    'tools/run_route_b_synthetic_checks.py',
    'tests/test_route_b_core.py',
]
DOCS = [
    'docs/budget_tracking_v1/route_b_experiments_20260923/protocol.md',
    'docs/budget_tracking_v1/route_b_experiments_20260923/results.md',
]

PATTERNS = [
    (re.compile(r'/mnt/[a-zA-Z]/'), 'absolute WSL path'),
    (re.compile(r'[A-Za-z]:\\\\|[A-Za-z]:\\'), 'absolute Windows path'),
    (re.compile(r'/home/[a-z]'), 'home directory path'),
    (re.compile(r'25390'), 'local username fragment'),
    (re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'), 'email-like string'),
    (re.compile(r'127\.0\.0\.1'), 'local endpoint'),
    (re.compile(r'deepseek', re.I), 'tool vendor name'),
    (re.compile(r'anaconda', re.I), 'local interpreter path'),
]


def import_closure(rel_paths):
    """Follow `from snn_cuda.x import` / `import snn_cuda.x` inside the package."""
    seen, queue = set(), list(rel_paths)
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = os.path.join(SNN, rel)
        if not os.path.isfile(path):
            continue
        with open(path, encoding='utf-8', errors='replace') as handle:
            text = handle.read()
        for match in re.finditer(r'from\s+(snn_cuda[\w.]*)\s+import|import\s+(snn_cuda[\w.]*)', text):
            module = match.group(1) or match.group(2)
            parts = module.split('.')[1:]
            if not parts:
                continue
            candidate = 'snn_cuda/' + '/'.join(parts) + '.py'
            if os.path.isfile(os.path.join(SNN, candidate)):
                queue.append(candidate)
            else:
                pkg_init = 'snn_cuda/' + '/'.join(parts) + '/__init__.py'
                if os.path.isfile(os.path.join(SNN, pkg_init)):
                    queue.append(pkg_init)
    return sorted(seen)

def scan_text(text, rel):
    findings = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for pattern, label in PATTERNS:
            if pattern.search(line):
                findings.append({'file': rel, 'line': line_no, 'kind': label, 'text': line.strip()[:120]})
    return findings


def scan(path, rel):
    try:
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
    except (UnicodeDecodeError, OSError):
        return []
    return scan_text(text, rel)


# Disclosed, mechanical edits that make a file portable for the release. Every
# one of them is recorded in the build report with the original and released
# digests and the exact removed lines.
SANITIZE = {
    'snn_cuda/data.py': [
        ('    Path("/mnt/f/Datasets"),\n    Path("/mnt/e/Datasets"),\n', ''),
    ],
}


def sanitize(rel, text):
    edits = SANITIZE.get(rel)
    if not edits:
        return None
    for old, new in edits:
        if old not in text:
            return None
        text = text.replace(old, new)
    if scan_text(text, rel):
        return None
    return text


def sha256_file(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(PKG)

code = sorted(set(import_closure(SEEDS)) | set(EXTRA_CODE))
copied, skipped, findings = [], [], []

sanitized = []
for rel in code:
    src = os.path.join(SNN, rel)
    if not os.path.isfile(src):
        skipped.append({'path': rel, 'reason': 'not found'})
        continue
    hits = scan(src, rel)
    dst = os.path.join(PKG, rel)
    if hits:
        with open(src, encoding='utf-8') as handle:
            original = handle.read()
        cleaned = sanitize(rel, original)
        if cleaned is None:
            findings.extend(hits)
            skipped.append({'path': rel, 'reason': 'identity pattern', 'hits': len(hits)})
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, 'w', encoding='utf-8', newline='') as handle:
            handle.write(cleaned)
        sanitized.append({
            'path': rel,
            'reason': 'local dataset roots removed; the release uses the repo-local data/ directory or the DATA_ROOT environment variable',
            'original_sha256': sha256_file(src),
            'released_sha256': hashlib.sha256(cleaned.encode('utf-8')).hexdigest(),
            'removed_lines': [hit['text'] for hit in hits],
        })
        copied.append(rel)
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(rel)

# frozen protocol and per-experiment records
records = []
for rel in DOCS:
    src = os.path.join(ROOT, rel)
    hits = scan(src, rel)
    if hits:
        findings.extend(hits)
        skipped.append({'path': rel, 'reason': 'identity pattern', 'hits': len(hits)})
        continue
    name = 'protocols/' + os.path.basename(rel)
    dst = os.path.join(PKG, name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    records.append(name)

for entry in sorted(os.listdir(RUNS)):
    exp_dir = os.path.join(RUNS, entry)
    if not os.path.isdir(exp_dir) or entry in ('analysis', 'checks', 'figures', 'inventory'):
        continue
    for fname in ('protocol.json', 'preflight.json', 'summary.json', 'ledger.json'):
        src = os.path.join(exp_dir, fname)
        if not os.path.isfile(src) or os.path.getsize(src) > 2_000_000:
            continue
        rel = 'records/%s/%s' % (entry, fname)
        hits = scan(src, rel)
        if hits:
            findings.extend(hits)
            skipped.append({'path': rel, 'reason': 'identity pattern', 'hits': len(hits)})
            continue
        dst = os.path.join(PKG, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        records.append(rel)

# status.json is deliberately not packaged: it records the package digest itself,
# which would make the archive depend on its own hash.
for rel in ('analysis/route_b_analysis.json', 'checks/synthetic_checks.json'):
    src = os.path.join(RUNS, rel)
    if not os.path.isfile(src):
        continue
    name = 'records/' + os.path.basename(rel)
    hits = scan(src, name)
    if hits:
        findings.extend(hits)
        skipped.append({'path': name, 'reason': 'identity pattern', 'hits': len(hits)})
        continue
    shutil.copy2(src, os.path.join(PKG, name))
    records.append(name)

# host-state file read by the driver's pre-flight gate
release_src = os.path.join(SNN, 'runs', 'budget_tracking_v1', 'v24_release.json')
if os.path.isfile(release_src):
    rel = 'snn_cuda/runs/budget_tracking_v1/v24_release.json'
    dst = os.path.join(PKG, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(release_src, dst)
    records.append(rel)

# approval template: shows the shape required by the driver, is not an approval
e1_protocol = os.path.join(PKG, 'records', 'e1_temperature_spectrum', 'protocol.json')
window = 1800
if os.path.isfile(e1_protocol):
    with open(e1_protocol) as handle:
        window = json.load(handle).get('max_wall_seconds', window)
template = {
    'approved': True,
    'total_wall_seconds': 14400,
    'total_cells': 164,
    'experiments': {'e1': {'max_wall_seconds': window}},
    'note': ('TEMPLATE ONLY - not a record of approval. The driver compares these limits '
             'with the frozen protocol, and it also verifies the source digests, before it '
             'will start a cell.'),
}
with open(os.path.join(PKG, 'records', 'APPROVAL.example.json'), 'w') as handle:
    json.dump(template, handle, indent=2)

readme = '''# TC-CRP route-B code release (anonymous)

This package accompanies an anonymous ICLR 2027 submission. It contains the frozen
algorithm core, the driver for the six confirmation experiments (route-B), the synthetic
CPU checks, the cache builder and the read-only analysis tool, together with the frozen
protocol and the per-experiment protocol / pre-flight / ledger / summary records. The
values printed in the paper's route-B appendix are the values in these records.

## Layout

- `snn_cuda/snn_cuda/`: algorithm core (`tc_crp_core.py`, `pairing.py`,
  `random_pair_control_core.py`, `route_b_core.py`), the encoding and dataset helpers and
  the training driver (`experiments/run_publication_v22.py`).
- `snn_cuda/snn_cuda/experiments/run_route_b_confirmation.py`: configuration-driven driver
  for the route-B experiments (`--experiment e1..e5`, `--prepare` / `--run` / `--summarize`).
- `snn_cuda/tools/`: `run_route_b_synthetic_checks.py`, `prepare_route_b_caches.py`,
  `analyze_route_b.py` (read-only analysis) and the packaging script.
- `snn_cuda/tests/test_route_b_core.py`: the ten synthetic checks.
- `protocols/`: the frozen pre-registration and the results record.
- `records/`: per-experiment protocol, pre-flight, ledger and summary, including the
  per-cell endpoints; the analysis payload; the synthetic-check record; the host-state file
  that the pre-flight gate reads; and an approval template.
- `MANIFEST.sha256`: SHA256 digest of every file in this package.

## Requirements

Python 3.8 and PyTorch 2.4.1 with CUDA 12.1. No other third-party dependency.

## Quick check (no data, no GPU)

```bash
python tools/run_route_b_synthetic_checks.py
```

Expected output: `checks passed: 10 / 10`. The runner supplies a minimal `pytest.raises`
shim because pytest is not installed everywhere; with pytest present,
`python -m pytest tests/test_route_b_core.py -q` runs the same ten checks.

## Rebuilding the CIFAR-10 first-spike cache

The public archive `cifar-10-python.tar.gz` (md5 `c58f30108f718f92721af3b95e74349a`) is
placed under `data/`; `python tools/prepare_route_b_caches.py` then builds the
1024-dimensional first-spike cache and writes its identity file, which the driver verifies
before training.

## Reproducing a training cell

```bash
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --prepare
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --run
python -m snn_cuda.experiments.run_route_b_confirmation --experiment e1 --summarize
```

The driver refuses to start without two recorded host conditions. They are part of the
frozen protocol rather than conveniences: an approval record whose cell and wall-clock
limits match the frozen budget, and the executor-release file that certifies that no other
GPU job was running. `records/APPROVAL.example.json` shows the shape of the first file; it
is a template, not a record of approval.

## Disclosed release edit

One file differs from its frozen source digest in this release: `snn_cuda/data.py`, where
two machine-specific dataset roots under `/mnt/` were removed, so the loader falls back to
the repository-local `data/` directory or to the `DATA_ROOT` environment variable.
Original digest `__ORIG__`, released digest `__NEW__`. Because the driver verifies source
digests before every run, it will report `source changed after protocol freeze:
snn_cuda/data.py` on the released copy; restoring the original file satisfies that check.
No other file differs.

## What is not included

Model checkpoints, dataset caches, the paper sources and the figures. The route-B runs
produced 144 training cells; the checkpoints occupy hundreds of megabytes per experiment
and are not needed to check any published number, because `records/` keeps the per-cell
endpoints and the accounting. The analysis tool expects the original run-directory layout
(`snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/<experiment>/`), which can be
reconstituted from `records/<experiment>/`.

## Anonymity

Absolute paths, user names, e-mail addresses and local endpoints were removed before
packaging, and the build report that accompanies this package records the scan and the
single disclosed edit above. Please do not attempt to identify the authors.
'''
orig = released = 'n/a'
for item in sanitized:
    orig, released = item['original_sha256'], item['released_sha256']
readme = readme.replace('__ORIG__', orig).replace('__NEW__', released)
with open(os.path.join(PKG, 'README.md'), 'w') as handle:
    handle.write(readme)

# manifest
manifest = {}
for dirpath, _dirnames, filenames in os.walk(PKG):
    for fname in sorted(filenames):
        path = os.path.join(dirpath, fname)
        rel = os.path.relpath(path, PKG).replace(os.sep, '/')
        with open(path, 'rb') as handle:
            manifest[rel] = hashlib.sha256(handle.read()).hexdigest()

with open(os.path.join(PKG, 'MANIFEST.sha256'), 'w') as handle:
    for rel in sorted(manifest):
        handle.write('%s  %s\n' % (manifest[rel], rel))

# zip with fixed timestamps
zip_path = os.path.join(OUT, 'tc_crp_route_b_code.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for rel in sorted(manifest) + ['MANIFEST.sha256']:
        path = os.path.join(PKG, rel)
        info = zipfile.ZipInfo('tc_crp_route_b_code/' + rel, date_time=(2026, 9, 23, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        with open(path, 'rb') as handle:
            archive.writestr(info, handle.read())

with open(zip_path, 'rb') as handle:
    zip_sha = hashlib.sha256(handle.read()).hexdigest()

report = {
    'copied_code': copied,
    'records': records,
    'sanitized': sanitized,
    'skipped': skipped,
    'identity_findings': findings,
    'files_in_package': len(manifest) + 1,
    'zip_bytes': os.path.getsize(zip_path),
    'zip_sha256': zip_sha,
}
with open(os.path.join(OUT, 'build_report.json'), 'w') as handle:
    json.dump(report, handle, indent=2)

print('code files:', len(copied))
print('records:', len(records))
print('sanitized:', [(s['path'], s['removed_lines']) for s in sanitized])
print('skipped:', [(s['path'], s['reason']) for s in skipped])
print('identity findings:', len(findings))
for item in findings[:20]:
    print('  ', item)
print('files:', report['files_in_package'], 'zip bytes:', report['zip_bytes'])
print('zip sha256:', zip_sha)
