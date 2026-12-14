"""Photo aggregation design audit; no new decision rule or threshold fitted."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts import compare_mpi_patchcore_scale_shrinkage as shared
fit,p,comparison=shared.fit,shared.p,shared.comparison
NAME='mpi-patchcore-aggregation-design-v1'
POLICY={'diagnostic_only':True,'candidate_search':False,'new_threshold':False,
 'training_updates':0,'new_inference':0,'service_changed':False,'automatic_pass_allowed':False,
 'reference':'original raw bank Q90 widths and Q95higher threshold; no rejected calibration candidate',
 'single_region':'exactly one normalized region >= unchanged reference threshold',
 'dominance':'all12 normal scores >= a defect vector; sorted and region-aligned separately',
 'scope':'fixed all photos plus same600 normal resamples; label-aware exploratory diagnosis'}

def features(z,threshold):
    z=np.asarray(z,dtype=float)
    if z.ndim!=2 or z.shape[1]!=12 or not np.isfinite(z).all() or not np.isfinite(threshold):
        raise ValueError('Finite12-region matrix and threshold required')
    order=np.argsort(-z,axis=1,kind='stable'); sorted_z=np.take_along_axis(z,order,axis=1)
    return [{'score':float(s[0]),'second_score':float(s[1]),'top_gap':float(s[0]-s[1]),
             'above_threshold_regions':int(sum(row>=threshold)),
             'top_region':fit.REGIONS[int(o[0])],'second_region':fit.REGIONS[int(o[1])],
             'region_scores':row.tolist(),'sorted_region_scores':s.tolist()} for row,s,o in zip(z,sorted_z,order,strict=True)]

def dominance(normal,defect,sorted_regions):
    n,d=np.asarray(normal,dtype=float),np.asarray(defect,dtype=float)
    if n.ndim!=2 or d.ndim!=2 or n.shape[1]!=12 or d.shape[1]!=12 or not np.isfinite(n).all() or not np.isfinite(d).all():
        raise ValueError('Finite12-region normal and defect matrices required')
    if sorted_regions: n,d=np.sort(n,axis=1),np.sort(d,axis=1)
    return np.all(n[:,None,:]>=d[None,:,:],axis=2)

def distribution(rows):
    return {'count':len(rows),'active_region_histogram':dict(sorted(Counter(r['above_threshold_regions'] for r in rows).items())),
            'top_gap_quantiles':np.quantile([r['top_gap'] for r in rows],[.025,.5,.975]).tolist() if rows else None,
            'single_region_keys':[r['key'] for r in rows if r['above_threshold_regions']==1]}

def snapshot(raw,values,method,include_rows=True):
    c=np.array([r['center'] for r in method['regions']]);w=np.array([r['scale'] for r in method['regions']])
    if np.any(w<=0) or not np.isfinite(w).all(): raise ValueError('Positive widths required')
    z={k:(v-c)/w for k,v in values.items()}; rows={}
    for group,a in z.items():
        rows[group]=[{**f,'key':r['key'],'label':r['label']} for r,f in zip(raw[group],features(a,method['threshold']),strict=True)]
    labels=np.array([r['label'] for r in raw['test']],dtype=bool)
    defects=[r for r in rows['test'] if r['label']]
    tn=[r for r in rows['test'] if not r['label']]
    groups={'defects':defects,'test_normals':tn,'validation_normals':rows['validation'],
            'test_false_positives':[r for r in tn if r['above_threshold_regions']>0],
            'validation_false_positives':[r for r in rows['validation'] if r['above_threshold_regions']>0]}
    result={'threshold':method['threshold'],'groups':{k:distribution(v) for k,v in groups.items()},'dominance':{}}
    dz=z['test'][labels];dk=[r['key'] for r in defects]
    for name,sort in [('symmetric_monotone',True),('region_aware_monotone',False)]:
        summary={}
        for group,normals,keys in [('test',z['test'][~labels],[r['key'] for r in tn]),('validation',z['validation'],[r['key'] for r in rows['validation']])]:
            pairs=dominance(normals,dz,sort)
            summary[group]={'unavoidable_fp_lower_bound_if_all55_detected':int(sum(pairs.any(axis=1))),
               'witnesses':[{'normal_key':key,'dominated_defect_keys':[dk[j] for j in np.flatnonzero(pairs[i])]} for i,key in enumerate(keys) if pairs[i].any()]}
        result['dominance'][name]=summary
    if include_rows: result['photos']=rows
    return result

def analyze(data,raw):
    values=comparison.matrix(raw); fixed=snapshot(raw,values,data['contract.json']);trials={}
    labels=[r['label'] for r in raw['test']]
    expected=data['evaluation/comparison.json']['counts']['candidate']
    if comparison.counts(values,data['contract.json'],labels)!=expected: raise ValueError('Fixed reference differs')
    old_trials=data['evaluation/stability.json']['trials']
    for scope,i,_,di,ci in shared.raw_bank.development.draws():
        old=old_trials[scope][i]
        if old['iteration']!=i or old['development_indices']!=di.tolist() or old['calibration_indices']!=ci.tolist(): raise ValueError('Draw indices changed')
        method=comparison.fit_method(values['development'][di],values['calibration'][ci])
        if comparison.counts(values,method,labels)!=old['candidate']['counts'] or method['threshold']!=old['candidate']['threshold']:
            raise ValueError('Parent replay differs')
        value=snapshot(raw,values,method,False)
        trials.setdefault(scope,[]).append({'iteration':i,**value})
    if set(trials)!=set(old_trials) or any(len(r)!=200 for r in old_trials.values()):raise ValueError('Expected600 draws')
    summaries={}
    for scope,rows in trials.items():
        summaries[scope]={}
        for name in ('symmetric_monotone','region_aware_monotone'):
            bounds=np.array([[r['dominance'][name][g]['unavoidable_fp_lower_bound_if_all55_detected'] for g in ('test','validation')] for r in rows])
            summaries[scope][name]={'target_impossible_draws':int(sum((bounds[:,0]>2)|(bounds[:,1]>12))),
                'fp54_bound_quantiles':np.quantile(bounds[:,0],[.025,.5,.975]).tolist(),
                'fp256_bound_quantiles':np.quantile(bounds[:,1],[.025,.5,.975]).tolist()}
    return {'policy':POLICY,'fixed':fixed,'trials':trials,'summaries':summaries,
            'limitations':['Score-active regions are not GT defect regions',
            'Dominance is a sufficient obstruction; absence does not establish learnability or a passing rule',
            'Symmetric monotone bound does not constrain region-aware or nonmonotone classifiers',
            'No two-region veto or mean rule was fitted/calibrated or adopted']}

def run(project,source,root):
    data,raw=shared.checked_input(source,project)
    paths=['scripts/analyze_mpi_patchcore_aggregation.py','tests/test_mpi_patchcore_aggregation.py']
    plan={**shared.make_plan(project,data),'name':NAME,'policy':POLICY,
          'analysis_sources':{n:hashlib.sha256((project/n).read_bytes()).hexdigest() for n in paths}}
    sig=fit.digest(plan)
    with fit.locked_run(root):
        p.publish(root,'plan',sig,plan)
        if (root/'diagnostic').exists():out=p.value(root,'diagnostic',sig)
        else: out=analyze(data,raw);p.publish(root,'diagnostic',sig,out)
        shared.write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),{'plan.json':fit.canonical(plan),'diagnostic.json':fit.canonical(out)})
    return {'groups':out['fixed']['groups'],'dominance':out['fixed']['dominance'],'summaries':out['summaries']}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);a=ap.parse_args()
    print(json.dumps(run(ROOT,a.input,ROOT/'artifacts/analyses'/NAME),indent=2))
if __name__=='__main__': main()
