"""Prospective J=168960 amendment: two exact reuses, seven new fits, one ridge."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import shutil
import torch
from snn_cuda.tc_crp_core import TCCRPCore, centered_demand
from snn_cuda.experiments.run_publication_v22 import vote_batch
from snn_cuda.experiments.run_equal_j_confirmation import (
    REPO, read_json, write_json, sha, tensor_sha, save_tensor, load_tensor,
    evaluate, host_gpu_gate, stage_lock)

OLD = REPO/'snn_cuda/runs/budget_tracking_v1/events_minimal_v1_20260922'
OUT = REPO/'snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922'
METHODS = ('A','CUM','H2')
SEEDS = (101,211,307)
SOURCES = (
    'snn_cuda/snn_cuda/tc_crp_core.py', 'snn_cuda/snn_cuda/pairing.py',
    'snn_cuda/snn_cuda/pairing2.py', 'snn_cuda/snn_cuda/experiments/run_publication_v22.py',
    'snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py',
    'snn_cuda/snn_cuda/events_first_spike.py',
    'snn_cuda/snn_cuda/experiments/run_events_minimal.py',
    'snn_cuda/snn_cuda/experiments/run_events_minimal_v2.py',
    'snn_cuda/tools/download_events_minimal.py', 'snn_cuda/tools/prepare_events_minimal.py',
    'snn_cuda/tests/test_events_minimal.py',
    'docs/budget_tracking_v1/events_minimal_protocol_20260922.md',
    'snn_cuda/tests/test_events_minimal_v2.py',
    'docs/budget_tracking_v1/events_minimal_v2_protocol_20260922.md')


def grid():
    return [(m,s) for i,s in enumerate(SEEDS) for m in METHODS[i:]+METHODS[:i]]


def freeze():
    old=read_json(OLD/'protocol.json')
    ledger=read_json(OLD/'ledger.json')
    if ledger['status']!='not_reached' or ledger['test_receipts']:
        raise RuntimeError('Prior stage must remain closed with no test evaluation')
    if sha(OLD/'data_manifest.json')!=old['manifest_sha256'] or list(OLD.glob('*/seed_*/test_predictions.pt')):
        raise RuntimeError('Original data identity or unviewed-test condition changed')
    for split,digest in old['data_sha256'].items():
        if sha(OLD/(split+'.pt'))!=digest:
            raise RuntimeError('Original feature cache changed')
    for name,digest in old['source_sha256'].items():
        if sha(REPO/name)!=digest:
            raise RuntimeError('Old frozen source changed: '+name)
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('train.pt','test.pt','data_manifest.json'):
        src,dst=OLD/name,OUT/name
        if not dst.exists():
            shutil.copyfile(src,dst)
        if sha(src)!=sha(dst):
            raise RuntimeError('Amendment must reuse byte-identical data')
    manifest = read_json(OUT/'data_manifest.json')
    if (manifest['splits']['train']['n'],manifest['splits']['test']['n']) != (1176,288):
        raise RuntimeError('Original clip count differs: inspect before final protocol freeze')
    for split in ('train','test'):
        if sha(OUT/(split+'.pt')) != manifest['splits'][split]['sha256']:
            raise RuntimeError('Feature cache changed')
    # Frozen existing image/core sources must remain exactly the accepted versions.
    image = read_json(REPO/'snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/protocol.json')
    for path,digest in image['source_sha256'].items():
        if sha(REPO/path) != digest:
            raise RuntimeError('Previously frozen source changed: '+path)
    reuse={m+'/seed_101':dict(path=str((OLD/m/'seed_101/budget_168960.pt').relative_to(REPO)),
                            sha256=sha(OLD/m/'seed_101/budget_168960.pt')) for m in ('A','CUM')}
    protocol = dict(schema='tc-crp-events-minimal-v2', methods=list(METHODS), seeds=list(SEEDS),
        authorization='User: 那就执行下一步吧; authorizes the disclosed lower-budget event amendment',
        amendment='J selected after v1 training-budget reachability, before any event accuracy evaluation; v1 remains not_reached',
        old_protocol_sha256=sha(OLD/'protocol.json'), old_ledger_sha256=sha(OLD/'ledger.json'),
        reuse=reuse, new_tc_crp_fits=7, reused_tc_crp_endpoints=2,
        max_wall_seconds=1800, primary='fixed largest J test accuracy, descriptive three-seed supplement',
        classes=11,dim=2048,k=128,bound=10**9,batch=128,margin=1,epochs_max=20,
        points=[168960], ridge_lambda=1.0, ridge_fits=1,
        test_evaluations=10, validation_evaluations=0,
        manifest_sha256=sha(OUT/'data_manifest.json'),
        source_sha256={p:sha(REPO/p) for p in SOURCES},
        data_sha256={s:manifest['splits'][s]['sha256'] for s in ('train','test')})
    config={k:protocol[k] for k in ('classes','dim','k','bound','batch','epochs_max','points')}
    for key,record in reuse.items():
        validate_reuse(load_tensor(REPO/record['path']),key.split('/')[0],101,config,protocol['old_protocol_sha256'])
    target=OUT/'protocol.json'
    if target.exists():
        if read_json(target) != protocol:
            raise RuntimeError('Frozen protocol differs; no silent revision')
    else:
        write_json(target,protocol)
    return protocol


from snn_cuda.experiments.run_events_minimal import fit_arm, ridge_fit


def validate_reuse(state,method,seed,config,old_hash):
    if state['protocol_sha256']!=old_hash or state['method']!=method or state['seed']!=seed:
        raise RuntimeError('Reuse identity differs')
    for key,value in config.items():
        if key!='points' and state['config'][key]!=value:
            raise RuntimeError('Reuse configuration differs: '+key)
    target=config['points'][-1]
    core=TCCRPCore.from_state_dict(state['core'])
    if any(core.config[k]!=config[k] for k in ('classes','dim','k','bound')):
        raise RuntimeError('Reused core configuration differs')
    if core.config['method']!=method or core.J!=target or state['saved_points'][-1]!=target:
        raise RuntimeError('Reuse is not the exact requested endpoint')
    if method!='A' and not torch.equal(core.memory,state['demand']-core.W if method=='H2' else state['demand']):
        raise ArithmeticError('Reused memory identity failed')
    generator=torch.Generator().manual_seed(seed)
    for expected in state['order_hashes']:
        perm=torch.randperm(1176,generator=generator)
        if tensor_sha(perm)!=expected:
            raise RuntimeError('Reused order differs from frozen seed schedule')
    if not torch.equal(perm,state['perm']) or not torch.equal(generator.get_state(),state['rng']):
        raise RuntimeError('Reused RNG/cursor stream identity failed')
    return core


def reuse_endpoint(method,seed,config,protocol,ph,dest):
    record=protocol['reuse'][method+'/seed_'+str(seed)]
    src=REPO/record['path']
    if sha(src)!=record['sha256']:
        raise RuntimeError('Reused checkpoint bytes changed')
    state=load_tensor(src)
    validate_reuse(state,method,seed,config,protocol['old_protocol_sha256'])
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest/'reused_original.pt')
    # Only the new-stage wrapper changes; core/pending/demand/order/RNG remain exact.
    state['origin']=dict(record,protocol_sha256=state['protocol_sha256'],config=state['config'],
                        saved_points=state['saved_points'],elapsed_seconds=state['elapsed_seconds'])
    state.update(protocol_sha256=ph,config=config,saved_points=list(config['points']),status='complete',elapsed_seconds=0.0)
    save_tensor(dest/('budget_'+str(config['points'][-1])+'.pt'),state)
    save_tensor(dest/'final.pt',state)
    return state


def summarize():
    from scipy.stats import t
    protocol=read_json(OUT/'protocol.json')
    ph=sha(OUT/'protocol.json')
    cells={}
    for method,seed in grid()+[('RIDGE',0)]:
        key=method+'/seed_'+str(seed)
        dest=OUT/key
        receipt=read_json(dest/'test.json')
        saved=load_tensor(dest/'test_predictions.pt')
        pred,y=saved['predictions'],saved['labels']
        if (receipt['protocol_sha256']!=ph or receipt['metrics']['prediction_sha256']!=tensor_sha(pred)
                or receipt['metrics']['correct']!=int((pred==y).sum())
                or receipt['metrics']['ties']!=int((pred==-1).sum())
                or receipt['checkpoint_sha256']!=sha(dest/'final.pt')):
            raise ArithmeticError('Saved prediction/receipt audit failed')
        cells[key]=receipt['metrics']
    methods={}
    for method in METHODS:
        acc=torch.tensor([cells[method+'/seed_'+str(s)]['accuracy'] for s in SEEDS],dtype=torch.float64)
        methods[method]=dict(accuracies=acc.tolist(),mean=float(acc.mean()),sample_sd=float(acc.std()))
    contrasts={}
    for a,b in (('CUM','A'),('H2','A'),('H2','CUM')):
        delta=torch.tensor(methods[a]['accuracies'],dtype=torch.float64)-torch.tensor(methods[b]['accuracies'],dtype=torch.float64)
        mean,sd=float(delta.mean()),float(delta.std())
        half=float(t.ppf(.975,2))*sd/math.sqrt(3)
        contrasts[a+'-'+b]=dict(differences=delta.tolist(),mean=mean,sample_sd=sd,descriptive_ci95=[mean-half,mean+half])
    result=dict(complete=True,protocol_sha256=ph,J=protocol['points'][-1],methods=methods,contrasts=contrasts,
                ridge=cells['RIDGE/seed_0'],cells=cells,
                inference='Three training-order seeds only; descriptive intervals are not subject-population or multiplicity-adjusted evidence')
    write_json(OUT/'summary.json',result)
    return result


def run():
    protocol=freeze()
    ph=sha(OUT/'protocol.json')
    with stage_lock(OUT/'stage.lock'):
        ledger_path=OUT/'ledger.json'
        if ledger_path.exists():
            raise RuntimeError('Stage has already started; do not automatically rerun or extend')
        ledger=dict(status='running',started_at_unix=time.time(),cells={},test_receipts={})
        deadline=ledger['started_at_unix']+protocol['max_wall_seconds']
        write_json(ledger_path,ledger)
        try:
            gate=host_gpu_gate()
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):
                raise RuntimeError('Fixed GPU unavailable')
            gate['environment']=dict(torch=str(torch.__version__),python=sys.version,platform=platform.platform(),cuda=torch.version.cuda)
            if gate['environment']!=read_json(OLD/'preflight.json')['environment']:
                raise RuntimeError('Runtime differs from reused endpoints')
            write_json(OUT/'preflight.json',gate)
            config={k:protocol[k] for k in ('classes','dim','k','bound','batch','epochs_max','points')}
            train=load_tensor(OUT/'train.pt')
            x,y=train['x'].to('cuda'),train['y'].to('cuda')
            del train
            for method,seed in grid():
                key=method+'/seed_'+str(seed)
                ledger['cells'][key]={'status':'started'}
                write_json(ledger_path,ledger)
                if key in protocol['reuse']:
                    state=reuse_endpoint(method,seed,config,protocol,ph,OUT/key)
                else:
                    state=fit_arm(method,seed,x,y,config,OUT/key,ph,deadline)
                torch.cuda.synchronize()
                result={k:state[k] for k in ('status','method','seed','samples_seen','vote_calls','epochs','order_hashes','saved_points','elapsed_seconds')}
                result.update(J=state['core']['J'],protocol_sha256=ph,test_calls=0,validation_calls=0,
                              integer_rowsum_bound_budget_memory_checks=True,
                              reused=key in protocol['reuse'],new_training_fits=0 if key in protocol['reuse'] else 1)
                write_json(OUT/key/'result.json',result)
                ledger['cells'][key]=result
                write_json(ledger_path,ledger)
                print(json.dumps(dict(cell=key,status=result['status'],J=result['J'])),flush=True)
                if result['status']!='complete':
                    ledger['status']=result['status']
                    return
            if time.time()>=deadline-30:
                raise TimeoutError('Training/evaluation window exhausted before ridge')
            ledger['cells']['RIDGE/seed_0']={'status':'started'}
            write_json(ledger_path,ledger)
            w=ridge_fit(x,y,11)
            save_tensor(OUT/'RIDGE/seed_0/final.pt',dict(W=w,protocol_sha256=ph,lambda_value=1.0))
            ledger['cells']['RIDGE/seed_0']={'status':'complete','fits':1}
            ledger['all_fitting_finished_at_unix']=time.time()
            write_json(ledger_path,ledger)
            del x,y,w
            # Test data is first loaded for prediction only after all ten fits are frozen.
            test=load_tensor(OUT/'test.pt')
            x,y=test['x'].to('cuda'),test['y'].to('cuda')
            for method,seed in grid()+[('RIDGE',0)]:
                if time.time()>=deadline-30:
                    raise TimeoutError('Window exhausted before test')
                key=method+'/seed_'+str(seed)
                dest=OUT/key
                ledger['test_receipts'][key]='started'
                write_json(ledger_path,ledger)
                cp=dest/'final.pt'
                state=load_tensor(cp)
                if state['protocol_sha256']!=ph:
                    raise RuntimeError('Test checkpoint identity mismatch')
                if method=='RIDGE':
                    w=state['W']
                else:
                    core=TCCRPCore.from_state_dict(state['core'])
                    if core.J!=protocol['points'][-1] or state['status']!='complete':
                        raise RuntimeError('Test requires fixed complete budget endpoint')
                    w=core.W
                metrics,pred=evaluate(x,y,w)
                per_subject={str(s):dict(n=int((test['subjects']==s).sum()),correct=int(((pred==test['y'])&(test['subjects']==s)).sum())) for s in test['subjects'].unique().tolist()}
                metrics['per_subject']=per_subject
                save_tensor(dest/'test_predictions.pt',dict(predictions=pred,labels=test['y'],subjects=test['subjects'],row_ids=test['row_ids']))
                write_json(dest/'test.json',dict(metrics=metrics,protocol_sha256=ph,checkpoint_sha256=sha(cp),test_sha256=protocol['data_sha256']['test']))
                ledger['test_receipts'][key]='complete'
                write_json(ledger_path,ledger)
            summarize()
            ledger['status']='complete'
        except Exception as exc:
            ledger['status']='failed'
            ledger['failure']=type(exc).__name__+': '+str(exc)
            raise
        finally:
            ledger['elapsed_window_seconds']=time.time()-ledger['started_at_unix']
            write_json(ledger_path,ledger)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','run','summarize'])
    args=parser.parse_args()
    if args.mode=='freeze':
        print(json.dumps(freeze(),ensure_ascii=False))
    elif args.mode=='run':
        run()
    else:
        print(json.dumps(summarize()))
