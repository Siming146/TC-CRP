"""Audit saved artifacts and plot the fixed endpoint, with zero model evaluations."""
from pathlib import Path
import itertools
import json
import math
import torch
from snn_cuda.tc_crp_core import TCCRPCore
from snn_cuda.experiments.run_equal_j_confirmation import sha,read_json,write_json,load_tensor,tensor_sha
from snn_cuda.experiments.run_events_minimal_v2 import OUT,OLD,REPO,METHODS,SEEDS

def main():
    protocol=read_json(OUT/'protocol.json')
    ph=sha(OUT/'protocol.json')
    ledger=read_json(OUT/'ledger.json')
    assert ledger['status']=='complete' and ledger['elapsed_window_seconds']<=protocol['max_wall_seconds']
    assert len(ledger['cells'])==10 and len(ledger['test_receipts'])==10
    assert set(ledger['test_receipts'].values())=={'complete'}
    assert sum(v.get('new_training_fits',0) for v in ledger['cells'].values())==7
    assert sum(v.get('reused',False) for v in ledger['cells'].values())==2
    assert sha(OLD/'ledger.json')==protocol['old_ledger_sha256']
    assert sha(OLD/'protocol.json')==protocol['old_protocol_sha256']
    for key,record in protocol['reuse'].items():
        assert sha(REPO/record['path'])==record['sha256']==sha(OUT/key/'reused_original.pt')
        original=load_tensor(REPO/record['path'])
        reused=load_tensor(OUT/key/'final.pt')
        for field in ('W','memory'):
            a,b=original['core'][field],reused['core'][field]
            assert (a is b is None) or torch.equal(a,b)
        assert original['core']['pending']['cursor']==reused['core']['pending']['cursor']
        assert torch.equal(original['core']['pending']['pairs'],reused['core']['pending']['pairs'])
        assert torch.equal(original['rng'],reused['rng']) and torch.equal(original['perm'],reused['perm'])
        assert original['order_hashes']==reused['order_hashes']
    for name,digest in protocol['source_sha256'].items():
        assert sha(REPO/name)==digest,name
    assert sha(OUT/'data_manifest.json')==protocol['manifest_sha256']
    for split in ('train','test'):
        assert sha(OUT/(split+'.pt'))==protocol['data_sha256'][split]
    test=load_tensor(OUT/'test.pt')
    audit=[]
    states={}
    for method,seed in itertools.product(METHODS,SEEDS):
        dest=OUT/method/('seed_'+str(seed))
        for target in protocol['points']:
            state=load_tensor(dest/('budget_'+str(target)+'.pt'))
            assert state['protocol_sha256']==ph and state['method']==method and state['seed']==seed
            core=TCCRPCore.from_state_dict(state['core'])
            core.check_invariants()
            assert core.J==target
            assert int(core.W.long().abs().sum())<=target
            if method!='A':
                assert torch.equal(core.memory,state['demand']-core.W if method=='H2' else state['demand'])
            audit.append(dict(method=method,seed=seed,J=target,W_l1=int(core.W.long().abs().sum()),
                              max_abs_W=int(core.W.abs().max()),samples_seen=state['samples_seen'],vote_calls=state['vote_calls']))
        final=load_tensor(dest/'final.pt')
        final_core=TCCRPCore.from_state_dict(final['core'])
        final_core.check_invariants()
        if method!='A':
            assert torch.equal(final_core.memory,final['demand']-final_core.W if method=='H2' else final['demand'])
        states[method,seed]=final
        assert final['status']=='complete' and final['core']['J']==protocol['points'][-1]
        assert torch.equal(final['core']['W'],core.W)
    for seed in SEEDS:
        orders=[states[m,seed]['order_hashes'] for m in METHODS]
        prefix=min(map(len,orders))
        assert all(o[:prefix]==orders[0][:prefix] for o in orders)
    verified=0
    for method,seed in list(itertools.product(METHODS,SEEDS))+[('RIDGE',0)]:
        dest=OUT/method/('seed_'+str(seed))
        receipt=read_json(dest/'test.json')
        saved=load_tensor(dest/'test_predictions.pt')
        p,y=saved['predictions'],saved['labels']
        assert torch.equal(y,test['y']) and torch.equal(saved['subjects'],test['subjects'])
        assert torch.equal(saved['row_ids'],test['row_ids']) and len(p)==288
        assert tensor_sha(p)==receipt['metrics']['prediction_sha256']
        assert sha(dest/'final.pt')==receipt['checkpoint_sha256']
        assert receipt['test_sha256']==protocol['data_sha256']['test']
        assert receipt['protocol_sha256']==ph
        assert int((p==y).sum())==receipt['metrics']['correct']
        assert math.isclose(float((p==y).double().mean()),receipt['metrics']['accuracy'],abs_tol=1e-12)
        assert int((p==-1).sum())==receipt['metrics']['ties']
        for s,v in receipt['metrics']['per_subject'].items():
            ids=test['subjects']==int(s)
            assert int(ids.sum())==v['n'] and int((p[ids]==y[ids]).sum())==v['correct']
        verified+=1
    ridge=load_tensor(OUT/'RIDGE/seed_0/final.pt')['W']
    assert float(ridge.sum(1).abs().max())<1e-10
    differences=[]
    for seed in SEEDS:
        h,c=states['H2',seed],states['CUM',seed]
        delta=h['core']['W'].long()-c['core']['W'].long()
        differences.append(dict(seed=seed,H2_CUM_weight_different_coordinates=int((delta!=0).sum()),H2_CUM_weight_l1=int(delta.abs().sum())))
    result=dict(passed=True,protocol_sha256=ph,checkpoints_checked=len(audit),prediction_sets_checked=verified,
        new_model_evaluations=0,source_and_data_hashes_unchanged=True,shared_order_prefixes=True,
        exact_reuses=2,new_tc_crp_fits=7,original_stage_unchanged=True,
        states=audit,endpoint_differences=differences,elapsed_window_seconds=ledger['elapsed_window_seconds'])
    write_json(OUT/'artifact_audit.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=read_json(OUT/'summary.json')
    for method in METHODS:
        values=[]
        for seed in SEEDS:
            saved=load_tensor(OUT/method/('seed_'+str(seed))/'test_predictions.pt')
            values.append(float((saved['predictions']==saved['labels']).double().mean()))
        values=torch.tensor(values,dtype=torch.float64)
        assert values.tolist()==summary['methods'][method]['accuracies']
        assert math.isclose(float(values.mean()),summary['methods'][method]['mean'],abs_tol=1e-12)
        assert math.isclose(float(values.std()),summary['methods'][method]['sample_sd'],abs_tol=1e-12)
    fig,ax=plt.subplots(figsize=(6.0,3.6),layout='constrained')
    colors=['#536575','#117466','#9c5543']
    for i,method in enumerate(METHODS):
        values=[100*a for a in summary['methods'][method]['accuracies']]
        ax.scatter([i-.08,i,i+.08],values,c=colors[i],s=38,zorder=3)
        ax.hlines(sum(values)/3,i-.22,i+.22,color=colors[i],linewidth=2)
    ax.axhline(100*summary['ridge']['accuracy'],color='#888888',linestyle='--',label='Fixed real-valued ridge (unmatched budget)')
    ax.set(xticks=range(3),xticklabels=METHODS,ylabel='Official test accuracy (%)',
           title='DVS Gesture: fixed first-event features\nThree order seeds; J = '+format(summary['J'],','))
    ax.grid(axis='y',alpha=.2)
    ax.legend(fontsize=8,loc='best')
    fig.savefig(OUT/'fixed_endpoint.png',dpi=180)
    fig.savefig(OUT/'fixed_endpoint.pdf')
    plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='states'}),flush=True)

if __name__=='__main__':
    main()
