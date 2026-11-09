"""Bounded, checksummed acquisition of the original CIFAR10-DVS event archive.

Only the explicitly requested classes are fetched. Every archive is checked
against the publisher MD5 before extraction, an already complete archive is
reused instead of overwritten, and a partial download is retained for
inspection rather than silently restarted.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/CIFAR10DVS'

# CIFAR-10 canonical class order; (name, figshare file id, publisher MD5).
CATALOG = (
    ('airplane', 7712788, '0afd5c4bf9ae06af762a77b180354fdd'),
    ('automobile', 7712791, '8438dfeba3bc970c94962d995b1b9bdd'),
    ('bird', 7712794, 'a9c207c91c55b9dc2002dc21c684d785'),
    ('cat', 7712812, '52c63c677c2b15fa5146a8daf4d56687'),
    ('deer', 7712815, 'b6bf21f6c04d21ba4e23fc3e36c8a4a3'),
    ('dog', 7712818, 'f379ebdf6703d16e0a690782e62639c3'),
    ('frog', 7712842, 'cad6ed91214b1c7388a5f6ee56d08803'),
    ('horse', 7712851, 'e7cbbf77bec584ffbf913f00e682782a'),
    ('ship', 7712836, '41c7bd7d6b251be82557c6cce9a7d5c9'),
    ('truck', 7712839, '89f3922fd147d9aeff89e76a2b0b70a7'),
)
BY_NAME = {name: (fid, md5) for name, fid, md5 in CATALOG}

PER_CLASS_CAP_BYTES = 1_200_000_000
PER_CLASS_CAP_SECONDS = 3600
BLOCK = 4 * 1024 * 1024


def file_md5(path):
    digest = hashlib.md5()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(name, download_dir):
    fid, expected_md5 = BY_NAME[name]
    target = download_dir / (name + '.zip')
    if target.exists():
        digest = file_md5(target)
        if digest != expected_md5:
            raise RuntimeError('Existing archive has an unexpected MD5; not overwriting: ' + str(target))
        return dict(name=name, bytes=target.stat().st_size, md5=digest, reused=True)
    part = target.with_name(target.name + '.part')
    if part.exists():
        raise RuntimeError('Partial download retained; inspect or remove it first: ' + str(part))
    url = 'https://ndownloader.figshare.com/files/' + str(fid)
    md5, sha = hashlib.md5(), hashlib.sha256()
    count, started, last = 0, time.time(), time.time()
    with urllib.request.urlopen(url, timeout=60) as response, part.open('xb') as stream:
        expected = int(response.headers.get('Content-Length', '0'))
        if expected > PER_CLASS_CAP_BYTES:
            raise RuntimeError('Archive exceeds the frozen per-class byte cap')
        while True:
            if time.time() - started > PER_CLASS_CAP_SECONDS:
                raise TimeoutError('Download window exhausted for ' + name)
            block = response.read(BLOCK)
            if not block:
                break
            count += len(block)
            if count > PER_CLASS_CAP_BYTES:
                raise RuntimeError('Archive exceeds the frozen per-class byte cap')
            stream.write(block)
            md5.update(block)
            sha.update(block)
            if time.time() - last > 30:
                print(json.dumps(dict(name=name, bytes=count, expected=expected,
                                      seconds=round(time.time() - started, 1))), flush=True)
                last = time.time()
    if (expected and expected != count) or md5.hexdigest() != expected_md5:
        raise RuntimeError('Length/checksum mismatch; the partial file is retained for inspection')
    os.replace(part, target)
    return dict(name=name, bytes=count, md5=md5.hexdigest(), sha256=sha.hexdigest(),
                reused=False, seconds=round(time.time() - started, 1))


def extract(name, download_dir, raw_dir):
    target = download_dir / (name + '.zip')
    destination = raw_dir / name
    if destination.exists() and any(destination.iterdir()):
        return dict(name=name, extracted_to=str(destination), reused=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target) as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError('Unsafe archive member path: ' + member.filename)
        archive.extractall(raw_dir)
    files = sorted(p.name for p in destination.glob('*'))
    if not files:
        raise RuntimeError('Extraction produced no files under ' + str(destination))
    return dict(name=name, extracted_to=str(destination), files=len(files), reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', nargs='+', default=['airplane', 'automobile'],
                        help='class names to acquire; default is the two-class smoke subset')
    parser.add_argument('--no-extract', action='store_true')
    args = parser.parse_args()
    unknown = [c for c in args.classes if c not in BY_NAME]
    if unknown:
        raise SystemExit('Unknown classes: ' + ', '.join(unknown))
    download_dir, raw_dir = DATA / 'download', DATA / 'raw'
    download_dir.mkdir(parents=True, exist_ok=True)
    receipt = dict(schema='tc-crp-cifar10dvs-download-v1', classes=list(args.classes),
                   archives=[], extractions=[])
    for name in args.classes:
        record = fetch(name, download_dir)
        receipt['archives'].append(record)
        print(json.dumps(dict(fetched=record)), flush=True)
        if not args.no_extract:
            extraction = extract(name, download_dir, raw_dir)
            receipt['extractions'].append(extraction)
            print(json.dumps(dict(extracted=extraction)), flush=True)
    (DATA / 'download_receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(schema=receipt['schema'], classes=receipt['classes'],
                          total_bytes=sum(a['bytes'] for a in receipt['archives']))), flush=True)


if __name__ == '__main__':
    main()
