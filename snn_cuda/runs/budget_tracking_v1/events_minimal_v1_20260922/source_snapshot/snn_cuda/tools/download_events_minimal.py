"""Bounded, checksummed public original DVS Gesture archive acquisition."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'snn_cuda/runs/budget_tracking_v1/events_minimal_v1_20260922'
URL = 'https://www.dropbox.com/s/cct5kyilhtsliup/DvsGesture.tar.gz?dl=1'
MD5 = '8a5c71fb11e24e5ca5b11866ca6c00a1'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'DvsGesture.tar.gz'
    if target.exists():
        raise RuntimeError('Archive already exists; verify/reuse explicitly, do not overwrite')
    part = target.with_suffix('.gz.part')
    started = time.time()
    md5, sha = hashlib.md5(), hashlib.sha256()
    count, last = 0, started
    with urllib.request.urlopen(URL, timeout=60) as response, part.open('xb') as stream:
        final_url = response.url
        expected = int(response.headers.get('Content-Length', '0'))
        if expected > 4_000_000_000:
            raise RuntimeError('Download exceeds frozen cap')
        while True:
            if time.time() - started > 3600:
                raise TimeoutError('Data download window exhausted')
            block = response.read(4 * 1024 * 1024)
            if not block:
                break
            count += len(block)
            if count > 4_000_000_000:
                raise RuntimeError('Download exceeds frozen cap')
            stream.write(block)
            md5.update(block)
            sha.update(block)
            if time.time() - last > 30:
                print(json.dumps({'bytes': count, 'expected': expected, 'seconds': time.time()-started}), flush=True)
                last = time.time()
    if (expected and expected != count) or md5.hexdigest() != MD5:
        raise RuntimeError('Archive length/checksum mismatch; retain partial file for inspection')
    os.replace(part, target)
    receipt = dict(url=URL, resolved_url=final_url, bytes=count, md5=md5.hexdigest(),
                   sha256=sha.hexdigest(), started_at_unix=started, seconds=time.time()-started)
    (OUT / 'download.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt), flush=True)

if __name__ == '__main__':
    main()
