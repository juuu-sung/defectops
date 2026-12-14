"""One normal-only regional HD90 width candidate; original median and Q95 rule."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts import compare_mpi_patchcore_threshold as prior
shared, comparison, fit, p = prior.shared, prior.comparison, prior.fit, prior.p
NAME='mpi-patchcore-width-hd-v1'
POLICY={'single_change':'region HD90 minus unchanged sample median; no cross-region pooling',
 'candidate_count':1,'quantile_probability':.9,'center':'sample median unchanged',
 'photo_score':'max12','threshold':'calibration Q95 higher; >=; value refitted',
 'no_clipping_or_epsilon_repair':True,'training_updates':0,'new_inference':0,
 'service_changed':False,'automatic_pass_allowed':False,
 'accuracy_targets':shared.POLICY['accuracy_targets'],'stability':shared.POLICY['stability'],
 'interpretation':'Observed exploratory regression; no independent performance claim'}

def fit_method(development,calibration):
    from scipy.stats.mstats import hdquantiles
    for x in (development,calibration):
        if x.ndim!=2 or x.shape[1]!=12 or len(x)<2 or not np.isfinite(x).all():
            raise ValueError('Expected finite normal matrices with12 regions')
    center=np.median(development,axis=0)
    q90=np.asarray(hdquantiles(development,prob=[.9],axis=0),dtype=np.float64)[0]
    width=q90-center
    if not np.isfinite(width).all() or np.any(width<=1e-6):
        raise ValueError('Invalid HD90 width; do not clip or repair')
    threshold=float(np.quantile(np.max((calibration-center)/width,axis=1),.95,method='higher'))
    if not np.isfinite(threshold): raise ValueError('Nonfinite threshold')
    return {'field':'top1','scale_kind':'HD90_minus_sample_median','threshold':threshold,
        'regions':[{'region':r,'center':float(c),'scale':float(w)} for r,c,w in zip(fit.REGIONS,center,width,strict=True)]}

def make_plan(project,data):
    import scipy
    if scipy.__version__!='1.16.2' or np.__version__!='2.3.3': raise ValueError('Frozen audit versions required')
    plan=prior.make_plan(project,data)
    paths=['scripts/compare_mpi_patchcore_width_hd.py','tests/test_mpi_patchcore_width_hd.py','docs/mpi-patchcore-width-hd-v1.md']
    return {**plan,'name':NAME,'policy':POLICY,'sources_lf_sha256':{**plan['sources_lf_sha256'],
        **{n:hashlib.sha256((project/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in paths}}}

def stability(raw,old_trials,base,candidate):
    values=comparison.matrix(raw); labels=[r['label'] for r in raw['test']]
    trials={}
    for scope,i,_,di,ci in shared.raw_bank.development.draws():
        old=old_trials[scope][i]
        if old['iteration']!=i or old['development_indices']!=di.tolist() or old['calibration_indices']!=ci.tolist():
            raise ValueError('Parent indices changed')
        row={'iteration':i,'development_indices':di.tolist(),'calibration_indices':ci.tolist()}
        for name,factory in [('baseline',comparison.fit_method),('candidate',fit_method)]:
            try:
                m=factory(values['development'][di],values['calibration'][ci])
                row[name]={'valid':True,'contract':m,'threshold':m['threshold'],'counts':comparison.counts(values,m,labels)}
            except ValueError as exc: row[name]={'valid':False,'error':str(exc)}
        if {k:v for k,v in row['baseline'].items() if k!='contract'} != old['candidate']:
            raise ValueError('Baseline sensitivity replay differs')
        row['valid']=all(row[k]['valid'] for k in ('baseline','candidate'))
        if row['valid']:
            a,b=(row[k]['contract'] for k in ('baseline','candidate'))
            if [r['center'] for r in a['regions']]!=[r['center'] for r in b['regions']]: raise ValueError('Center changed')
            row['feasibility']={k:prior.diagnostic(values,labels,row[k]['contract']) for k in ('baseline','candidate')}
        trials.setdefault(scope,[]).append(row)
    if set(trials)!=set(old_trials) or any(len(v)!=200 for v in old_trials.values()): raise ValueError('Expected600 parent draws')
    report=shared.summarize_trials(trials)
    report['width_variability']={}
    report['infeasible_draws']={}
    for scope,rows in trials.items():
        report['width_variability'][scope]={}
        report['infeasible_draws'][scope]={}
        for key,fixed in [('baseline',base),('candidate',candidate)]:
            good=[r for r in rows if r['valid']]
            w=np.array([[a['scale'] for a in r[key]['contract']['regions']] for r in good])
            w0=np.array([a['scale'] for a in fixed['regions']])
            report['width_variability'][scope][key]=[
                {'region':name,'valid_paired_draws':len(good),'fixed_width':float(w0[j]),
                 'ratio_quantiles':np.quantile(w[:,j]/w0[j],[.025,.5,.975]).tolist() if len(good) else None}
                for j,name in enumerate(fit.REGIONS)]
            report['infeasible_draws'][scope][key]=sum(not r['feasibility'][key]['feasible'] for r in good)
    return report

def analyze(data,raw):
    values=comparison.matrix(raw)
    base=data['contract.json']; candidate=fit_method(values['development'],values['calibration'])
    if [r['center'] for r in base['regions']]!=[r['center'] for r in candidate['regions']]: raise ValueError('Fixed centers changed')
    result=shared.compare(raw,base,candidate)
    result['comparison']='Same raw bank and maps; original Q90 width versus HD90 width; original Q95higher final threshold'
    if result['counts']['baseline']!=data['evaluation/comparison.json']['counts']['candidate']: raise ValueError('Fixed baseline differs')
    return {'contract':candidate,'comparison':result,'boundaries':shared.boundaries(base,candidate),
            'stability':stability(raw,data['evaluation/stability.json']['trials'],base,candidate)}

def run(project,path,root,phase):
    data,raw=shared.checked_input(path,project)
    plan=make_plan(project,data); sig=fit.digest(plan)
    with fit.locked_run(root):
        if phase=='plan':
            p.publish(root,'plan',sig,plan)
            return {'status':'regional_HD90_plan_frozen','plan_sha256':sig,'evaluation_performed':False}
        if not (root/'plan').exists() or p.value(root,'plan',sig)!=plan: raise ValueError('Matching plan required')
        if (root/'result').exists(): result=p.value(root,'result',sig)
        else:
            out=analyze(data,raw)
            for k,v in out.items(): p.publish(root,k,sig,v)
            result={'status':'regional_width_comparison_completed','counts':out['comparison']['counts'],
                'accuracy_targets_passed':out['comparison']['passed_accuracy_targets'],
                'stability_targets_passed':out['stability']['passed'],'policy':POLICY,'plan_sha256':sig}
            p.publish(root,'result',sig,result)
        names=['plan','contract','comparison','boundaries','stability','result']
        shared.write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),{n+'.json':fit.canonical(p.value(root,n,sig)) for n in names})
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True); ap.add_argument('--phase',choices=['plan','evaluate'],required=True)
    a=ap.parse_args()
    print(json.dumps(run(ROOT,a.input,ROOT/'artifacts/analyses'/NAME,a.phase),indent=2))
if __name__=='__main__': main()
