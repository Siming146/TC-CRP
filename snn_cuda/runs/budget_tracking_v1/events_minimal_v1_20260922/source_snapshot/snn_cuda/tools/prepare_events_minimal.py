"""Stream a verified archive twice: metadata, then fixed encoding; never extract paths."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tarfile
import time
import torch
from snn_cuda.events_first_spike import annotations, encode_recording, subject
from snn_cuda.experiments.run_equal_j_confirmation import sha, tensor_sha, save_tensor, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'snn_cuda/runs/budget_tracking_v1/events_minimal_v1_20260922'

def main():
    started = time.time()
    archive = OUT / 'DvsGesture.tar.gz'
    receipt = json.loads((OUT/'download.json').read_text(encoding='utf-8'))
    if receipt['md5'] != '8a5c71fb11e24e5ca5b11866ca6c00a1' or sha(archive) != receipt['sha256']:
        raise RuntimeError('Original archive identity failed')
    if (OUT/'data_manifest.json').exists():
        raise RuntimeError('Prepared data exists; do not overwrite')
    metadata, recordings = {}, set()
    def deadline():
        if time.time()-started > 3600:
            raise TimeoutError('Preparation exceeded fixed wallclock cap')
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            deadline()
            name = PurePosixPath(member.name).name
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError('Unexpected archive link/nonregular member')
            if name.endswith('.aedat'):
                if name in recordings:
                    raise ValueError('Duplicate recording')
                recordings.add(name)
            elif name.endswith(('.csv', '.txt')):
                if name in metadata or member.size > 10_000_000:
                    raise ValueError('Duplicate or oversized metadata')
                metadata[name] = tar.extractfile(member).read().decode('utf-8-sig')
    splits = {}
    for split in ('train', 'test'):
        key = 'trials_to_' + split + '.txt'
        names = [line.strip() for line in metadata[key].splitlines() if line.strip()]
        if len(names) != len(set(names)) or not set(names) <= recordings:
            raise ValueError('Invalid official split')
        splits[split] = names
    if set(splits['train']) & set(splits['test']) or set(sum(splits.values(), [])) != recordings:
        raise ValueError('Official split overlap or unassigned recordings')
    if {subject(n) for n in splits['train']} != set(range(1, 24)) or {subject(n) for n in splits['test']} != set(range(24, 30)):
        raise ValueError('Official subject partition differs from protocol')
    for name, content in metadata.items():
        path = OUT/'source_metadata'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    print(json.dumps({'metadata_complete':True,'recordings':len(recordings),'train_recordings':len(splits['train']),'test_recordings':len(splits['test'])}), flush=True)
    encoded = {}
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            deadline()
            name = PurePosixPath(member.name).name
            if not name.endswith('.aedat'):
                continue
            clips = annotations(metadata[name[:-6]+'_labels.csv'])
            features, counts, stats = encode_recording(tar.extractfile(member), clips)
            encoded[name] = (features, [dict(c, events_in_window=n, recording=name, subject=subject(name)) for c,n in zip(clips,counts)])
            write_json(OUT/'recording_audits'/(name+'.json'), stats)
            print(json.dumps({'recording':name,'clips':len(clips),'events':stats['polarity_events'],'seconds':round(time.time()-started,1)}), flush=True)
    result = dict(schema='dvs-original-first-event-v1', archive_sha256=receipt['sha256'],
                  metadata_sha256={k:hashlib.sha256(v.encode('utf-8')).hexdigest() for k,v in metadata.items()}, splits={})
    for split,names in splits.items():
        x = torch.cat([torch.from_numpy(encoded[n][0]) for n in names])
        rows = sum([encoded[n][1] for n in names], [])
        y = torch.tensor([r['label'] for r in rows], dtype=torch.int64)
        if x.dtype != torch.int32 or x.shape != (len(y),2048) or int(x.min()) < 0 or int(x.max()) > 1024 or set(y.tolist()) != set(range(11)):
            raise ArithmeticError('Encoded feature structure invalid')
        pack = dict(x=x,y=y,subjects=torch.tensor([r['subject'] for r in rows]),row_ids=torch.arange(len(y)))
        path = OUT/(split+'.pt')
        save_tensor(path,pack)
        write_json(OUT/(split+'_rows.json'),rows)
        result['splits'][split] = dict(n=len(y), recordings=len(names), subjects=sorted({r['subject'] for r in rows}),
            class_counts=torch.bincount(y,minlength=11).tolist(), empty_clips=sum(r['events_in_window']==0 for r in rows),
            absent_fraction=float((x==1024).double().mean()),sha256=sha(path),feature_sha256=tensor_sha(x),label_sha256=tensor_sha(y),
            rows_sha256=sha(OUT/(split+'_rows.json')))
    result['seconds']=time.time()-started
    write_json(OUT/'data_manifest.json',result)
    print(json.dumps(result),flush=True)

if __name__ == '__main__':
    main()
