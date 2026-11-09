"""Read-only inventory and arithmetic checks for claim reframing. No torch/data evaluation."""
from pathlib import Path
from collections import Counter
from itertools import product
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / 'snn_cuda/runs/budget_tracking_v1'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(rel):
    return json.loads((BASE / rel).read_text(encoding='utf-8-sig'))

def endpoints(x, k=1):
    order = sorted(range(len(x)), key=lambda j: (-x[j], j))
    return set(order[:k]), set(order[-k:])

def unit(x):
    pos, neg = endpoints(x)
    return [int(j in pos) - int(j in neg) for j in range(len(x))]

def main():
    listed = subprocess.check_output(['rg', '--files', '--hidden', '-g', '!.git/**',
        '-g', '!third_party/**', '-g', '!data/**', '-g', '!snn_cuda/data/**',
        '-g', '!.agents/**', '-g', '!.pytest_cache/**', '-g', '!**/__pycache__/**',
        '-g', '!docs/_codex_session_import/**'], cwd=ROOT, text=True, encoding='utf-8').splitlines()
    eligible = []
    for name in listed:
        p = ROOT / name
        rel = p.relative_to(ROOT).as_posix()
        if ('source_snapshot' in rel or '/anonymous_code/' in rel or
                '/claim_reframing_20260923/' in rel):
            continue
        if p.suffix.lower() not in {'.md', '.tex', '.py', '.cu', '.cpp', '.h', '.json', '.csv', '.tsv', '.sh'}:
            continue
        group = '/'.join(rel.split('/')[:3]) if rel.startswith('snn_cuda/runs/') else '/'.join(rel.split('/')[:2])
        item = {'path': rel, 'bytes': p.stat().st_size, 'group': group}
        if p.suffix.lower() in {'.md', '.tex'}:
            s = p.read_text(encoding='utf-8-sig', errors='replace')
            item['headings'] = [line for line in s.splitlines() if line.startswith('#') or line.startswith('\\section')][:100]
        eligible.append(item)
    inventory = {'scope': 'First-party text/code/result metadata, excluding data, third-party, imported sessions, source snapshots and anonymous-package copies. Enumeration is not a claim to have read every file or revalidated every run.',
                 'files': sorted(eligible, key=lambda z:z['path']),
                 'group_counts': dict(sorted(Counter(z['group'] for z in eligible).items())),
                 'file_count': len(eligible)}
    (OUT/'inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')

    paths = ['posthoc_calibration_geometry_20260919_v2/analysis.json',
             'posthoc_fixed_shared_scale_20260920/analysis.json',
             'posthoc_execution_quota_20260920/analysis.json',
             'posthoc_control_replay_a2_20260920/analysis.json',
             'posthoc_control_replay_b_20260920/analysis.json',
             'posthoc_demand_execution_20260919/analysis.json',
             'confirmation_v1/summary.json', 'adaptive_quota_stage1/summary.json',
             'frozen_sequence/mnist_replay.json', 'frozen_sequence/fmnist_replay.json']
    hashes = {p:digest(BASE/p) for p in paths}
    geom, shared, quota, ca, cb, de, conf, ada, mn, fm = [read(p) for p in paths]
    snap = geom['snapshot_totals']
    evidence = {
        'input_sha256': hashes,
        'geometry': {'snapshot_totals': snap,
                     'positive_to_negative_fraction':snap['positive_to_negative_after_row_scaling']/snap['raw_positive'],
                     'negative_to_positive_fraction':snap['negative_to_positive_after_row_scaling']/snap['raw_negative'],
                     'historical_sequence':geom['historical_sequence']},
        'fixed_shared': {'suffix_batches':shared['suffix_batches'],
                        'clipped_suffix_batches':shared['clipped_suffix_batches'],
                        'comparisons':shared['comparisons']},
        'fixed_quota': {k:v['summary'] for k,v in quota['rules'].items()},
        'same_state_comparison': {'window':ca['window'], 'totals':ca['totals'], 'checks':ca['checks']},
        'policy_replay': {'final_J':cb['final_J'], 'checks':cb['checks']},
        'demand_execution': {'checks':de['checks']},
        'confirmation': {'deltas':conf['deltas'], 'resource_gate_passed':conf['resource_gate_passed'], 'feedback_gate_passed':conf['feedback_gate_passed']},
        'adaptive_quota': {'resource_gate_passed':ada['resource_gate_passed'],
            'equal_batch_gate_passed':ada['equal_batch_gate_passed'],
            'mean_delta_pp':{d:100*sum(r['delta_at_B'] for r in rs)/len(rs) for d,rs in ada['deltas'].items()}},
        'frozen_tracking': {d:{k:x[k] for k in ['n_batches','n_active_row_steps','final_dev_l2_SCUM','final_dev_l2_SH2','sqrt_2kn_bound']} for d,x in [('mnist',mn),('fmnist',fm)]}}
    for d in evidence['frozen_tracking'].values():
        d['SCUM_over_SH2'] = d['final_dev_l2_SCUM']/d['final_dev_l2_SH2']

    # Existing repository analytic example: normalization reverses cumulative demand.
    u = [1,1,-1,-1]
    seq = [[a*v for v in u] for a in [100,-1,-1]]
    raw = [sum(row[j] for row in seq) for j in range(4)]
    normalized = []
    for row in seq:
        den = max(max(abs(v) for v in row),sum(abs(v) for v in row)/2)
        normalized.append([v/den for v in row])
    net = [sum(row[j] for row in normalized) for j in range(4)]
    assert sum(a*b for a,b in zip(raw,net)) < 0

    # Existing d=4, k=1 tracking example, stable ties included explicitly.
    z = [.5,.5,-.5,-.5]
    c = [0.]*4; r = [0.]*4; wc=[0]*4; wh=[0]*4; trace=[]
    for t in range(1,9):
        c=[a+b for a,b in zip(c,z)]; r=[a+b for a,b in zip(r,z)]
        ac=unit(c); ah=unit(r)
        wc=[a+b for a,b in zip(wc,ac)]; wh=[a+b for a,b in zip(wh,ah)]
        r=[a-b for a,b in zip(r,ah)]
        ec=sum((t*z[j]-wc[j])**2 for j in range(4))
        eh=sum((t*z[j]-wh[j])**2 for j in range(4))
        assert ec == t*t and eh == t%2
        trace.append({'t':t,'CUM_W':wc[:],'H2_W':wh[:],'CUM_error_squared':ec,'H2_error_squared':eh})

    # New elementary sufficient-condition check, not an empirical mechanism estimate.
    examined=0; certified=0
    for c in product(range(-3,4),repeat=4):
        order=sorted(c,reverse=True)
        for w in product(range(-1,2),repeat=4):
            if sum(w): continue
            examined += 1
            eps=max(abs(v) for v in w)
            if min(order[0]-order[1],order[2]-order[3]) > 2*eps:
                certified+=1
                assert endpoints(c)==endpoints([a-b for a,b in zip(c,w)])
    assert certified>0
    math_checks={'normalization_reversal':{'raw_sum':raw,'normalized_sum':net},
                 'tracking_counterexample':trace,
                 'rank_gap_sufficient_condition':{'examined':examined,'certified':certified,'all_certified_endpoint_sets_equal':True},
                 'meaning':'Synthetic arithmetic only; no dataset scoring, training, vote generation or GPU use.'}
    evidence['inputs_unchanged'] = all(digest(BASE/p)==h for p,h in hashes.items())
    evidence['manuscript_sha256'] = digest(ROOT/'docs/budget_tracking_v1/english_draft_v1/main_en.tex')
    (OUT/'evidence_checks.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'math_checks.json').write_text(json.dumps(math_checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'inventory_files':len(eligible),'source_checks':len(paths),'inputs_unchanged':evidence['inputs_unchanged'],
        'tracking_ratios':{d:v['SCUM_over_SH2'] for d,v in evidence['frozen_tracking'].items()},
        'adaptive_delta_pp':evidence['adaptive_quota']['mean_delta_pp'],
        'rank_gap_check':math_checks['rank_gap_sufficient_condition'],
        'manuscript_sha256':evidence['manuscript_sha256']},ensure_ascii=False))

if __name__ == '__main__':
    main()
