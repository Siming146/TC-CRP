"""Read-only evidence audit and synthetic CPU counterexamples; no dataset scoring."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, hashlib, math, statistics, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'snn_cuda'))
sys.dont_write_bytecode = True
import torch
from snn_cuda.route_b_core import RouteBCore
from snn_cuda.tc_crp_core import TCCRPCore, centered_demand, vote_batch, scores_of
torch.set_num_threads(1)
OUT = Path(__file__).resolve().parent
RB = ROOT/'snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
result = {'scope':'CPU synthetic checks; read saved states and predictions only; no training or new dataset predictions', 'python':sys.version, 'torch':torch.__version__}
core_path = ROOT/'snn_cuda/snn_cuda/route_b_core.py'
snapshot = RB/'e1_temperature_spectrum/source_snapshot/snn_cuda/snn_cuda/route_b_core.py'
result['e1_source_identity'] = {'current':sha(core_path),'frozen_snapshot':sha(snapshot),'protocol':read(RB/'e1_temperature_spectrum/protocol.json')['source_sha256']['snn_cuda/snn_cuda/route_b_core.py']}
v1=torch.tensor([[10,0,0,-10],[-10,0,0,10]],dtype=torch.int64)
v2=torch.tensor([[-1,0,0,1],[1,0,0,-1]],dtype=torch.int64)
cores={m:RouteBCore(m,2,4,1,tau=1e-8 if m=='TAU' else None,pair_seed=7 if m=='TAU' else None) for m in ['A','CUM','TAU']}
synthetic={}
for m,c in cores.items():
    c.begin_batch(v1);c.advance(4)
    c.begin_batch(v2)
    synthetic[m]={'second_pairs':c.pending['pairs'].tolist(),'memory':None if c.memory is None else c.memory.tolist()}
    c.advance(8)
    synthetic[m]['final_W']=c.W.tolist()
assert cores['TAU'].memory is not None
assert torch.equal(cores['TAU'].memory,centered_demand(v1)+centered_demand(v2))
assert torch.equal(cores['TAU'].W,cores['CUM'].W)
assert not torch.equal(cores['TAU'].W,cores['A'].W)
result['tau_has_cum_memory_counterexample']=synthetic
saved=RB/'e1_temperature_spectrum/TAU/tau_0.01/mnist/seed_101/budget_12748800.pt'
pack=torch.load(saved,map_location='cpu',weights_only=False)
sc=pack['core']
result['saved_tau_checkpoint']={'path':str(saved.relative_to(ROOT)),'keys':list(pack),'config':sc['config'],'J':sc['J'],'memory_is_none':sc['memory'] is None,'memory_max_abs':int(sc['memory'].abs().max()),'memory_dtype':str(sc['memory'].dtype)}
assert sc['memory'] is not None
x=torch.tensor([[2,0],[0,1]],dtype=torch.int32);y=torch.tensor([0,0])
c=TCCRPCore('A',2,2,1)
def losses(w):
    s=scores_of(x,w);margin=s[:,0]-s[:,1]
    return {'sum_hinge_margin_1':float(torch.relu(1-margin).sum()),'sum_hinge_margin_0':float(torch.relu(-margin).sum()),'margins':margin.tolist()}
before=losses(c.W);v,_,_=vote_batch(x,y,c.W);c.begin_batch(v);c.advance(4);after=losses(c.W)
assert after['sum_hinge_margin_1']>before['sum_hinge_margin_1']
result['local_alignment_not_loss_descent']={'x':x.tolist(),'labels':y.tolist(),'votes':v.tolist(),'before':before,'after':after,'W_after':c.W.tolist(),'vote_alignment':int((v*c.W).sum())}
g=torch.tensor([[10,9,8,3,2,1],[-10,-9,-8,-3,-2,-1]])
c=TCCRPCore('A',2,6,2);c.begin_batch(g);first=c.pending['pairs'][0].tolist()
result['prefix_counterexample']={'first_pair':first,'gain':int(g[0,first[1]]-g[0,first[2]]),'feasible_better_pair':[0,0,5],'better_gain':9}
result['correct_e5_ceiling']={'batches_per_epoch':math.ceil(53100/128),'pairs_per_batch_max':10*128,'unit_writes_per_batch_max':2*10*128,'epochs_max':20,'J_upper_bound':20*math.ceil(53100/128)*2*10*128,'claimed_in_manuscript_approx':21200000}
stage_summaries={}
for name in ['e1_temperature_spectrum','e2_cifar10','e3_tight_bound','e4_new_seeds','e5_longer_budget']:
    summary=read(RB/name/'summary.json');rows=summary['cells']
    groups={}
    for r in rows:
        key=f"{r['dataset']}/{r['method']}/tau={r.get('tau')}/B={r.get('bound')}"
        groups.setdefault(key,[]).append(r)
    stage_summaries[name]={key:{'n':len(rr),'mean_test_percent':100*statistics.mean(r['test_accuracy'] for r in rr),'sd_test_pp':100*statistics.stdev(r['test_accuracy'] for r in rr) if len(rr)>1 else None,'seeds':[r['seed'] for r in rr],'mean_drop':statistics.mean(r['weight_summary']['stats']['dropped_pairs']/max(1,r['weight_summary']['stats']['proposed_pairs']) for r in rr),'max_abs_W':max(r['weight_summary']['max_abs_W'] for r in rr)} for key,rr in groups.items()}
result['recomputed_summary_groups']=stage_summaries
# Recount correctness from saved predictions only; no W @ X or model call.
prediction_checks=[]
for name in stage_summaries:
    for r in read(RB/name/'summary.json')['cells']:
        p=RB/name/r['cell']/'test_predictions.pt'
        a=torch.load(p,map_location='cpu',weights_only=False)
        if 'predictions' in a: pred=a['predictions']
        else: pred=a['pred']
        labels=a['labels'];accuracy=float((pred==labels).sum())/len(labels)
        prediction_checks.append({'cell':name+'/'+r['cell'],'accuracy':accuracy,'recorded':r['test_accuracy'],'match':abs(accuracy-r['test_accuracy'])<1e-12})
result['saved_prediction_checks']={'n':len(prediction_checks),'all_match':all(r['match'] for r in prediction_checks),'mismatches':[r for r in prediction_checks if not r['match']]}
result['e5_attempt_records']={p.name:read(p) for p in [RB/'analysis/e5_budget_ceiling.json',RB/'analysis/e5_budget_ceiling_attempt2.json']}
result['known_attempt_count_lower_bound']=144+1+7
result['e5_final_ledger']=read(RB/'e5_longer_budget/ledger.json')
paper=ROOT/'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
result['manuscript_sha256']=sha(paper)
patterns=['innovative','pioneering','revolutionary paradigm','transformative framework','superior','surpass','excel','remarkable','unprecedented','breakthrough performance','general-purpose','is capable of','notably','yet','yielding','at its essence','encompass','differentiate','reveal','underscore','pave the way for','highlight the potential of','profound challenges','stems from','rigid','impede']
result['full_vocabulary_scan']=[{'line':i,'term':word,'text':line} for i,line in enumerate(paper.read_text(encoding='utf-8').splitlines(),1) for word in patterns+['—'] if re.search(r'\b'+re.escape(word)+r'\b',line,re.I)]
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k in ['e1_source_identity','tau_has_cum_memory_counterexample','saved_tau_checkpoint','local_alignment_not_loss_descent','correct_e5_ceiling','saved_prediction_checks','known_attempt_count_lower_bound','manuscript_sha256']},ensure_ascii=False,indent=2))
