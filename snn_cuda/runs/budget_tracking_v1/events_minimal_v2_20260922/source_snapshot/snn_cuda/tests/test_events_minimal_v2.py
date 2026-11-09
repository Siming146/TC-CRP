"""Synthetic reuse/prospective-endpoint checks; no real features or CUDA."""
from copy import deepcopy
import time
import pytest
import torch
from snn_cuda.experiments import run_events_minimal_v2 as runner


@pytest.mark.parametrize('method',['A','CUM'])
def test_reuse_is_exact_and_single_endpoint_is_same_stream(method,tmp_path,monkeypatch):
    torch.set_num_threads(1)
    x=torch.arange(8,dtype=torch.int32).repeat(1176,1)
    y=torch.arange(1176)%3
    config=dict(classes=3,dim=8,k=3,bound=100,batch=128,epochs_max=20,points=[2,20,54])
    runner.fit_arm(method,101,x,y,config,tmp_path/'old','old-hash',time.time()+60)
    source=tmp_path/'old/budget_20.pt'
    state=runner.load_tensor(source)
    amended=dict(config,points=[20])
    runner.validate_reuse(state,method,101,amended,'old-hash')
    direct=runner.fit_arm(method,101,x,y,amended,tmp_path/'direct','new-hash',time.time()+60)
    assert torch.equal(state['core']['W'],direct['core']['W'])
    assert state['core']['J']==direct['core']['J']==20
    if method!='A':assert torch.equal(state['core']['memory'],direct['core']['memory'])
    monkeypatch.setattr(runner,'REPO',tmp_path)
    protocol={'old_protocol_sha256':'old-hash','reuse':{method+'/seed_101':{'path':'old/budget_20.pt','sha256':runner.sha(source)}}}
    original=source.read_bytes()
    reused=runner.reuse_endpoint(method,101,amended,protocol,'new-hash',tmp_path/'reused')
    assert source.read_bytes()==original==(tmp_path/'reused/reused_original.pt').read_bytes()
    assert reused['status']=='complete' and reused['origin']['protocol_sha256']=='old-hash'
    for key in ('W','memory'):
        a,b=reused['core'][key],state['core'][key]
        assert (a is b is None) or torch.equal(a,b)
    assert reused['core']['pending']['cursor']==state['core']['pending']['cursor']
    assert torch.equal(reused['core']['pending']['pairs'],state['core']['pending']['pairs'])
    assert torch.equal(reused['rng'],state['rng'])
    with pytest.raises(RuntimeError):runner.validate_reuse(state,method,211,amended,'old-hash')
    with pytest.raises(RuntimeError):runner.validate_reuse(state,method,101,amended,'wrong')
    with pytest.raises(RuntimeError):runner.validate_reuse(state,method,101,dict(amended,k=2),'old-hash')
    broken=deepcopy(state);broken['order_hashes'][0]='changed'
    with pytest.raises(RuntimeError):runner.validate_reuse(broken,method,101,amended,'old-hash')


def test_new_training_calls_frozen_v1_implementation():
    from snn_cuda.experiments import run_events_minimal as original
    assert runner.fit_arm is original.fit_arm and runner.ridge_fit is original.ridge_fit
    assert len(runner.grid())==9
