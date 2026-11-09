"""Acquire the original N-MNIST event dataset from its official Dropbox share.

spikingjelly marks N-MNIST as not auto-downloadable, and the per-file share links
no longer serve the archives. The folder share still does: appending dl=1 to the
folder URL returns one zip of the whole folder, which already contains the
extracted Train/ and Test/ trees.

Only the byte length is checked. The publisher states that the repacked archive
MD5 changes between downloads, so no MD5 is asserted here.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/NMNIST'
URL = 'https://www.dropbox.com/sh/tg2ljlbmtzygrag/AABrCc6FewNZSNsoObWJqY74a?dl=1'
EXPECTED_BYTES = 1_181_573_087
BLOCK = 4 * 1024 * 1024
CAP_SECONDS = 9_000
BYTE_TOLERANCE = 1_000_000


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / 'nmnist_folder.zip'
    if target.exists():
        size = target.stat().st_size
        if abs(size - EXPECTED_BYTES) <= BYTE_TOLERANCE:
            return dict(reused=True, bytes=size)
        raise RuntimeError('Existing archive has an unexpected size; not overwriting: %d' % size)
    part = target.with_name(target.name + '.part')
    if part.exists():
        raise RuntimeError('Partial download retained; inspect or remove it first: ' + str(part))
    started, last, count = time.time(), time.time(), 0
    digest = hashlib.sha256()
    request = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    with urllib.request.urlopen(request, timeout=90) as response, part.open('xb') as stream:
        header = response.headers.get('Content-Length')
        expected = int(header) if header else 0
        while True:
            if time.time() - started > CAP_SECONDS:
                raise TimeoutError('Download window exhausted')
            block = response.read(BLOCK)
            if not block:
                break
            count += len(block)
            stream.write(block)
            digest.update(block)
            if time.time() - last > 30:
                print(json.dumps(dict(bytes=count, expected=expected,
                                      seconds=round(time.time() - started, 1))), flush=True)
                last = time.time()
    if expected and abs(count - expected) > BYTE_TOLERANCE:
        raise RuntimeError('Length mismatch; the partial file is retained for inspection')
    os.replace(part, target)
    return dict(reused=False, bytes=count, expected=expected, sha256=digest.hexdigest(),
                seconds=round(time.time() - started, 1))


def extract():
    target = DATA / 'nmnist_folder.zip'
    raw = DATA / 'raw'
    if not ((raw / 'Train').is_dir() and (raw / 'Test').is_dir()):
        raw.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target) as archive:
            for member in archive.infolist():
                name = Path(member.filename)
                if name.is_absolute() or '..' in name.parts:
                    raise RuntimeError('Unsafe archive member path: ' + member.filename)
            archive.extractall(raw)
        # The folder archive carries nested per-split zips, not the trees themselves.
        for name in ('Train.zip', 'Test.zip'):
            nested = raw / name
            if nested.exists():
                with zipfile.ZipFile(nested) as archive:
                    archive.extractall(raw)
    train, test = raw / 'Train', raw / 'Test'
    return dict(train_classes=len(list(train.iterdir())),
                test_classes=len(list(test.iterdir())),
                train_clips=sum(1 for _ in train.rglob('*.bin')),
                test_clips=sum(1 for _ in test.rglob('*.bin')))


def main():
    receipt = dict(schema='tc-crp-nmnist-download-v1', url=URL,
                   expected_bytes=EXPECTED_BYTES, source='official Dropbox folder share')
    receipt['archive'] = fetch()
    print(json.dumps(dict(fetched=receipt['archive'])), flush=True)
    receipt['extraction'] = extract()
    print(json.dumps(dict(extracted=receipt['extraction'])), flush=True)
    (DATA / 'download_receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
