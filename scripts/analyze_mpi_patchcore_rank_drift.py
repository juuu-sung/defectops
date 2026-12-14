"""Saved-score factorial diagnosis; no fitted candidate or deployable threshold."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts import compare_mpi_patchcore_threshold as parent

shared, fit, p = parent.shared, parent.fit, parent.p
NAME = 'mpi-patchcore-rank-drift-v1'
PARENT_SHA = 'e70106546f0e4794f4ab754cd6ac4114673eb52d194efd0d3ccf1e23ce21eb0c'
POLICY = {'diagnostic_only': True, 'new_threshold': False, 'training': False,
          'service_changed': False, 'automatic_pass_allowed': False,
          'factors': ['center', 'width'], 'factor_order': 'average both orders',
          'winner_switch': 'full max minus full score at original winning region',
          'interpretation': 'label-aware observed regression; not causal or independent validation'}

def decompose(x, c0, w0, c1, w1):
    """Exact accounting: two-factor symmetric effects at fixed winner + switch."""
    x = np.asarray(x, dtype=float)
    vectors = [np.asarray(a, dtype=float) for a in (c0,w0,c1,w1)]
    if (x.ndim != 2 or any(a.shape != (x.shape[1],) for a in vectors)
            or not all(np.isfinite(a).all() for a in [x,*vectors])
            or any(np.any(a <= 0) for a in (vectors[1],vectors[3]))):
        raise ValueError('Finite matrix and positive region widths required')
    c0,w0,c1,w1 = vectors
    z = {'00': (x-c0)/w0, '10': (x-c1)/w0,
         '01': (x-c0)/w1, '11': (x-c1)/w1}
    winner = z['00'].argmax(axis=1)
    fixed = {k: a[np.arange(len(a)),winner] for k,a in z.items()}
    maximum = {k: a.max(axis=1) for k,a in z.items()}
    center = .5*((fixed['10']-fixed['00'])+(fixed['11']-fixed['01']))
    width = .5*((fixed['01']-fixed['00'])+(fixed['11']-fixed['10']))
    switch = maximum['11']-fixed['11']
    np.testing.assert_allclose(center+width+switch, maximum['11']-maximum['00'], atol=1e-12, rtol=1e-12)
    return fixed, maximum, np.column_stack([center,width,switch]), winner, z['11'].argmax(axis=1)

def boundary(scores, labels, test_count):
    test, validation = scores[:test_count], scores[test_count:]
    normal_ids = np.flatnonzero(~labels)
    defect_ids = np.flatnonzero(labels)
    # Stable sort makes tied diagnostic owners reproducible; numerical bounds unchanged.
    i54 = normal_ids[np.argsort(test[normal_ids], kind='stable')[-3]]
    i256 = test_count + np.argsort(validation, kind='stable')[-13]
    lower_id = int(i54 if scores[i54] >= scores[i256] else i256)
    upper_id = int(defect_ids[np.argmin(test[defect_ids])])
    lower, upper = float(scores[lower_id]), float(scores[upper_id])
    return {'gap': upper-lower, 'feasible': bool(np.nextafter(lower,np.inf) <= upper),
            'lower': lower, 'upper': upper, 'normal_index': lower_id, 'defect_index': upper_id}

def scalar_effects(v):
    return {'center': .5*((v['10']-v['00'])+(v['11']-v['01'])),
            'width': .5*((v['01']-v['00'])+(v['11']-v['10']))}

def summarize(rows):
    bad = [r for r in rows if not r['max']['11']['feasible']]
    return {'draws': len(rows), 'infeasible': {k: sum(not r['max'][k]['feasible'] for r in rows) for k in ('00','10','01','11')},
        'frozen_winner_infeasible': sum(not r['fixed']['11']['feasible'] for r in rows),
        'bad_draws': len(bad), 'bad_gap_effect_mean': {k: float(np.mean([r['gap_effect'][k] for r in bad])) if bad else None for k in ('center','width','switch')},
        'bad_dominant_negative_effect': dict(Counter(min(r['gap_effect'], key=r['gap_effect'].get) for r in bad)),
        'bad_normal_owners': dict(Counter(r['normal_key'] for r in bad)),
        'bad_defect_owners': dict(Counter(r['defect_key'] for r in bad)),
        'all_gap_quantiles': np.quantile([r['max']['11']['gap'] for r in rows], [.025,.5,.975]).tolist()}

def analyze(data, raw, audit):
    values = shared.comparison.matrix(raw)
    n = len(raw['test']); labels = np.array([r['label'] for r in raw['test']],dtype=bool)
    x = np.concatenate([values['test'],values['validation']])
    keys = [r['key'] for group in ('test','validation') for r in raw[group]]
    base = data['contract.json']
    regions = [r['region'] for r in base['regions']]
    c0,w0 = (np.array([r[k] for r in base['regions']]) for k in ('center','scale'))
    allrows, photos, region_stats = {}, {}, {}
    for scope, source_rows in audit['stability.json']['trials'].items():
        rows=[]; accum=np.zeros((len(x),3)); switches=np.zeros(len(x),int); widthratios=[]; centers=[]
        for source in source_rows:
            i=source['iteration']; method=source['baseline']['contract']
            # Refit independently from saved draw indices and match the frozen contract.
            replay = shared.comparison.fit_method(values['development'][source['development_indices']], values['calibration'][source['calibration_indices']])
            if replay != method: raise ValueError('Saved resampling contract differs')
            c1,w1=(np.array([r[k] for r in method['regions']]) for k in ('center','scale'))
            fixed, maximum, effects, before, after = decompose(x,c0,w0,c1,w1)
            f={k:boundary(v,labels,n) for k,v in fixed.items()}
            m={k:boundary(v,labels,n) for k,v in maximum.items()}
            if m['11']['feasible'] != source['feasibility']['feasible']: raise ValueError('Feasibility replay differs')
            ge=scalar_effects({k:v['gap'] for k,v in f.items()})
            ge['switch']=m['11']['gap']-f['11']['gap']
            assert abs(sum(ge.values())-(m['11']['gap']-m['00']['gap'])) < 1e-10
            normal,defect=m['11']['normal_index'],m['11']['defect_index']
            witnesses=[]
            for index in (defect,normal):
                witnesses.append({'key':keys[index], 'original_score':float(maximum['00'][index]),
                    'new_score':float(maximum['11'][index]), 'original_region':regions[before[index]],
                    'new_region':regions[after[index]], 'effects':dict(zip(('center','width','switch'),effects[index].tolist()))})
            rows.append({'iteration':i,'fixed':f,'max':m,'gap_effect':ge,
                'normal_key':keys[normal],'defect_key':keys[defect], 'witnesses':witnesses,
                'switch_count':int(sum(before!=after))})
            accum += np.abs(effects); switches += before!=after
            widthratios.append(w1/w0); centers.append((c1-c0)/w0)
        allrows[scope]=rows
        photos[scope]=[{'key':key,'mean_abs_effect':dict(zip(('center','width','switch'),a.tolist())),
                        'winner_switches':int(s)} for key,a,s in zip(keys,accum/len(rows),switches)]
        region_stats[scope]=[{'region':r,'width_ratio_q025_q50_q975':np.quantile(np.array(widthratios)[:,j],[.025,.5,.975]).tolist(),
                             'normalized_center_shift_q025_q50_q975':np.quantile(np.array(centers)[:,j],[.025,.5,.975]).tolist()} for j,r in enumerate(regions)]
    return {'policy':POLICY, 'summaries':{s:summarize(r) for s,r in allrows.items()},
            'trials':allrows,'photo_effects':photos,'region_changes':region_stats,
            'note':'Factorial frozen-winner accounting is order-dependent for switch placement; not independent causal effects or a candidate model.'}

def run(project, source, parent_zip, root):
    data,raw=shared.checked_input(source,project)
    audit=shared.raw_bank.development.evidence.checked_bundle(parent_zip,PARENT_SHA)
    for name,sha in audit['plan.json']['sources_lf_sha256'].items():
        if hashlib.sha256((project/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=sha: raise ValueError('Parent source changed: '+name)
    paths=['scripts/analyze_mpi_patchcore_rank_drift.py','tests/test_mpi_patchcore_rank_drift.py']
    plan={'name':NAME,'policy':POLICY,'parent_sha256':PARENT_SHA,'input_sha256':shared.INPUT_SHA,
          'sources':{n:hashlib.sha256((project/n).read_bytes()).hexdigest() for n in paths}}
    sig=fit.digest(plan)
    with fit.locked_run(root):
        p.publish(root,'plan',sig,plan)
        if (root/'diagnostic').exists(): result=p.value(root,'diagnostic',sig)
        else:
            result=analyze(data,raw,audit); p.publish(root,'diagnostic',sig,result)
        shared.write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),{'plan.json':fit.canonical(plan),'diagnostic.json':fit.canonical(result)})
    return result['summaries']

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--parent',type=Path,default=ROOT/'artifacts/handoff/mpi-patchcore-threshold-hd-v1.zip')
    a=ap.parse_args()
    print(json.dumps(run(ROOT,a.input,a.parent,ROOT/'artifacts/analyses'/NAME),indent=2))
if __name__=='__main__': main()
