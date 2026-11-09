import io
import struct
import numpy as np
import pytest
from snn_cuda.events_first_spike import annotations, polarity_packets, update_first, encode_recording

HEADER = b'#!AER-DAT3.1\r\n#Format: RAW\r\n#!END-HEADER\r\n'

def packet(events, overflow=0, valid=None):
    data = b''.join(struct.pack('<II', (x<<17)|(y<<2)|(p<<1)|v,t) for x,y,p,t,v in events)
    n=len(events)
    return struct.pack('<hhiiiiii',1,0,8,4,overflow,n,n,sum(e[4] for e in events) if valid is None else valid)+data

def test_aedat_polarity_validity_and_overflow():
    raw=HEADER+packet([(127,126,1,10,1),(0,0,0,11,0)],overflow=2)
    stats={}
    t,x,y,p=list(polarity_packets(io.BytesIO(raw),stats))[0]
    assert (t.tolist(),x.tolist(),y.tolist(),p.tolist())==([2*(1<<31)+10],[127],[126],[1])
    assert stats['invalid_polarity_events']==1

@pytest.mark.parametrize('raw', [HEADER+b'abc',HEADER+packet([(1,1,0,0,1)])[:-1],HEADER+packet([(128,0,0,0,1)]),HEADER+packet([(0,0,0,0,1)],valid=0)])
def test_malformed_aedat_rejected(raw):
    with pytest.raises(ValueError): list(polarity_packets(io.BytesIO(raw),{}))

def test_half_open_window_polarity_pooling_and_absence():
    first=np.full(2048,1024,dtype=np.int32)
    clip=dict(start_us=100,end_us=2_000_000)
    t=np.array([99,100,500_100,1_000_099,1_000_100])
    x=np.array([0,0,3,4,8]); y=np.zeros(5,dtype=np.int64); p=np.array([0,0,0,1,0])
    assert update_first(first,clip,(t,x,y,p))==3
    assert first[0]==0 and first[1025]==1023 and first[2]==1024
    assert np.count_nonzero(first<1024)==2

def test_original_overlapping_annotations_remain_separate():
    clips=annotations('class,startTime_usec,endTime_usec\n1,100,300\n1,200,400\n')
    raw=HEADER+packet([(0,0,0,250,1),(4,0,0,300,1)])
    features,counts,stats=encode_recording(io.BytesIO(raw),clips)
    assert counts==[1,2] and len(clips)==2
    assert features[0,1]==1024 and features[1,1]<1024


def test_timestamp_regression_is_audited_and_minimum_does_not_depend_on_storage_order():
    clips=[dict(start_us=0,end_us=1_000_000)]
    raw=HEADER+packet([(0,0,0,500_000,1),(0,0,0,200_000,1)])+packet([(0,0,0,100_000,1)])
    first,counts,stats=encode_recording(io.BytesIO(raw),clips)
    assert first[0,0]==102 and counts==[3]
    assert stats['timestamp_regressions']==2
    assert stats['timestamp_min']==100_000 and stats['timestamp_max']==500_000


@pytest.mark.parametrize('method',['A','CUM','H2'])
def test_event_driver_matches_frozen_full_stream_without_evaluation(method,tmp_path,monkeypatch):
    import torch
    import time
    from snn_cuda.experiments import run_events_minimal as runner
    from snn_cuda.experiments.run_equal_j_confirmation import one_run
    monkeypatch.setattr(runner,'evaluate',lambda *args: pytest.fail('Training must not evaluate'))
    torch.set_num_threads(1)
    x=torch.arange(1,9,dtype=torch.int32).repeat(17,1)
    y=torch.arange(17)%3
    config=dict(classes=3,dim=8,k=3,bound=100,batch=5,epochs_max=20,points=[2,20,54])
    state=runner.fit_arm(method,101,x,y,config,tmp_path/'event','synthetic',time.time()+60)
    status,reference=one_run(method,x,y,x[:6],y[:6],{'seed':101},config,tmp_path/'reference','synthetic',time.time()+60)
    assert state['status']==status=='complete'
    assert state['core']['J']==reference['core']['J']==54
    assert torch.equal(state['core']['W'],reference['core']['W'])
    assert state['order_hashes']==reference['order_hashes']
    if method!='A':
        assert torch.equal(state['core']['memory'],reference['core']['memory'])
    assert runner.load_tensor(tmp_path/'event/budget_2.pt')['core']['pending'] is not None


def test_event_driver_stops_without_relaxing_budget(tmp_path):
    import torch
    import time
    from snn_cuda.experiments.run_events_minimal import fit_arm
    torch.set_num_threads(1)
    x=torch.arange(8,dtype=torch.int32).repeat(9,1)
    y=torch.arange(9)%3
    config=dict(classes=3,dim=8,k=2,bound=100,batch=5,epochs_max=1,points=[100000])
    state=fit_arm('CUM',101,x,y,config,tmp_path/'cap','s',time.time()+60)
    assert state['status']=='not_reached' and state['saved_points']==[] and state['samples_seen']==9
    state=fit_arm('A',101,x,y,config,tmp_path/'expired','s',time.time()-1)
    assert state['status']=='wallclock_stop' and state['vote_calls']==0


def test_ridge_diagnostic_is_fixed_zero_sum_and_shift_invariant():
    import torch
    from snn_cuda.experiments.run_events_minimal import ridge_fit
    torch.set_num_threads(1)
    x=torch.tensor([[0,1024,300],[1024,0,400],[100,800,0],[900,100,100]],dtype=torch.int32)
    y=torch.tensor([0,1,0,1])
    w=ridge_fit(x,y,2)
    assert float(w.sum(1).abs().max())<1e-10
    assert torch.allclose(x.double()@w.t(),(x.double()+123)@w.t(),atol=1e-10,rtol=0)
