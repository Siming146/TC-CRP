"""Verify the anonymised code package: manifest, identity scan and a live check run."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = '/mnt/d/works/tc_crp'
OUT = os.path.join(ROOT, 'docs', 'budget_tracking_v1', 'english_draft_v1', 'anonymous_code')
ZIP = os.path.join(OUT, 'tc_crp_route_b_code.zip')
EXTRACT = '/tmp/anoncode_verify'
PY = '/home/fail/anaconda3/bin/python'

PATTERNS = [
    (re.compile(r'/mnt/[a-zA-Z]/'), 'absolute WSL path'),
    (re.compile(r'/home/[a-z]'), 'home directory path'),
    (re.compile(r'25390'), 'local username fragment'),
    (re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'), 'email-like string'),
    (re.compile(r'deepseek', re.I), 'tool vendor name'),
    (re.compile(r'anaconda', re.I), 'local interpreter path'),
]

if os.path.isdir(EXTRACT):
    shutil.rmtree(EXTRACT)
with zipfile.ZipFile(ZIP) as archive:
    names = archive.namelist()
    archive.extractall(EXTRACT)

base = os.path.join(EXTRACT, 'tc_crp_route_b_code')
manifest = {}
with open(os.path.join(base, 'MANIFEST.sha256')) as handle:
    for line in handle:
        digest, rel = line.strip().split('  ', 1)
        manifest[rel] = digest

mismatch = []
for rel, digest in manifest.items():
    path = os.path.join(base, rel)
    if not os.path.isfile(path):
        mismatch.append((rel, 'missing'))
        continue
    with open(path, 'rb') as handle:
        if hashlib.sha256(handle.read()).hexdigest() != digest:
            mismatch.append((rel, 'digest'))

findings = []
for dirpath, _dirnames, filenames in os.walk(base):
    for fname in filenames:
        path = os.path.join(dirpath, fname)
        rel = os.path.relpath(path, base)
        try:
            with open(path, encoding='utf-8') as handle:
                text = handle.read()
        except (UnicodeDecodeError, OSError):
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            for pattern, label in PATTERNS:
                if pattern.search(line):
                    findings.append('%s:%d [%s] %s' % (rel, line_no, label, line.strip()[:110]))

proc = subprocess.run(
    [PY, 'tools/run_route_b_synthetic_checks.py'],
    cwd=base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
print('zip entries:', len(names))
print('manifest files:', len(manifest))
print('manifest mismatches:', mismatch)
print('identity findings:', len(findings))
for item in findings:
    print('   ', item)
print('--- synthetic checks inside the extracted package ---')
print(proc.stdout.strip())
print('exit code:', proc.returncode)

with open(os.path.join(OUT, 'verify_report.json'), 'w') as handle:
    json.dump({
        'zip_entries': len(names),
        'manifest_files': len(manifest),
        'manifest_mismatches': mismatch,
        'identity_findings': findings,
        'checks_stdout': proc.stdout.strip(),
        'checks_exit_code': proc.returncode,
    }, handle, indent=2)
