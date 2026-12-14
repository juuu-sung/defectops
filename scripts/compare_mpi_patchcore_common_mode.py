"""One frozen max-minus-other11-median candidate, saved scores only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts import compare_mpi_patchcore_scale_shrinkage as shared
from defectops.evaluation_metrics import binary_auroc

fit, p, comparison = shared.fit, shared.p, shared.comparison
NAME = 'mpi-patchcore-common-mode-v1'
POLICY = {'single_change': 'max12 minus median of remaining11 normalized regional scores',
    'candidate_count': 1, 'center_width': 'unchanged regional median and Q90higher-minus-median',
    'threshold': 'normal calibration Q95higher; >=; numeric value refitted',
    'no_clipping_weights_or_search': True, 'training_updates': 0, 'new_inference': 0,
    'service_changed': False, 'automatic_pass_allowed': False, 'time_limit_seconds': None,
    'accuracy_targets': shared.POLICY['accuracy_targets'], 'stability': shared.POLICY['stability'],
    'interpretation': 'Observed exploratory regression; no independent generalization claim'}


def aggregate(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 12 or not np.isfinite(z).all():
        raise ValueError('Finite matrix with12 regions required')
    # Remove one maximum: the remaining11 median is ascending index5, not12-value median.
    ordered = np.sort(z, axis=1)
    return ordered[:, -1] - ordered[:, 5]


def scores(values, method):
    center = np.array([r['center'] for r in method['regions']])
    width = np.array([r['scale'] for r in method['regions']])
    if not np.isfinite(width).all() or np.any(width <= 1e-6):
        raise ValueError('Invalid width; no repair')
    return aggregate((values-center)/width)


def fit_method(development, calibration):
    for x in (development, calibration):
        if x.ndim != 2 or x.shape[1] != 12 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('Finite normal matrices with12 regions required')
    method = comparison.fit_method(development, calibration)
    method['aggregation'] = POLICY['single_change']
    method['threshold'] = float(np.quantile(scores(calibration, method), .95, method='higher'))
    if not np.isfinite(method['threshold']):
        raise ValueError('Nonfinite threshold')
    return method


def counts(values, method, labels):
    decisions = scores(values['test'], method) >= method['threshold']
    labels = np.asarray(labels, dtype=bool)
    return {'tp': int(sum(decisions & labels)), 'fn': int(sum(~decisions & labels)),
            'fp54': int(sum(decisions & ~labels)), 'tn54': int(sum(~decisions & ~labels)),
            'fp256': int(sum(scores(values['validation'], method) >= method['threshold']))}


def compare(raw, base, candidate):
    values = comparison.matrix(raw)
    labels = [r['label'] for r in raw['test']]
    predictions = {}
    for name, method, scorer in [('baseline', base, comparison.scores), ('candidate', candidate, scores)]:
        predictions[name] = {g: [{k: r[k] for k in ('key', 'photo_id', 'label')} |
            {'score': float(s), 'alert': bool(s >= method['threshold'])}
            for r,s in zip(raw[g], scorer(v, method), strict=True)] for g,v in values.items()}
    result = {'counts': {'baseline': comparison.counts(values, base, labels),
                         'candidate': counts(values, candidate, labels)}, 'predictions': predictions}
    pairs = list(zip(predictions['baseline']['test'], predictions['candidate']['test'], strict=True))
    result['lost_baseline_detections'] = [b['key'] for a,b in pairs if a['label'] and a['alert'] and not b['alert']]
    result['gained_detections'] = [b['key'] for a,b in pairs if a['label'] and not a['alert'] and b['alert']]
    keys = p.evaluation.POLICY['acceptance']['regression_keys']
    result['prior12'] = {n: {'retained': sum(r['alert'] for r in pr['test'] if r['key'] in keys),
        'missed_keys': [r['key'] for r in pr['test'] if r['key'] in keys and not r['alert']]} for n,pr in predictions.items()}
    result['image_auroc'] = {n: binary_auroc(labels,[r['score'] for r in pr['test']]) for n,pr in predictions.items()}
    for field,new in [('new_false_positives',True),('resolved_false_positives',False)]:
        result[field] = {g: [b['key'] for a,b in zip(predictions['baseline'][g],predictions['candidate'][g],strict=True)
            if not b['label'] and b['alert']==new and a['alert']!=b['alert']] for g in ('test','validation')}
    c = np.array([r['center'] for r in base['regions']]); w = np.array([r['scale'] for r in base['regions']])
    active = np.sum((values['test']-c)/w >= base['threshold'],axis=1)
    result['baseline_active_region_subgroups'] = {}
    for name,mask in [('single',active==1),('multiple',active>=2),('none',active==0)]:
        indices = np.flatnonzero(mask & np.asarray(labels,bool))
        result['baseline_active_region_subgroups'][name] = {'count':len(indices),
            'candidate_detected':sum(predictions['candidate']['test'][i]['alert'] for i in indices),
            'missed_keys':[raw['test'][i]['key'] for i in indices if not predictions['candidate']['test'][i]['alert']]}
    n = result['counts']['candidate']
    result['gates'] = {'all55':n['tp']==55 and not result['lost_baseline_detections'],
        'prior12':result['prior12']['candidate']['retained']==12,
        'fp54_at_most2':n['fp54']<=2,'fp256_at_most12':n['fp256']<=12}
    result['passed_accuracy_targets'] = all(result['gates'].values())
    return result


def stability(raw, old_trials):
    values = comparison.matrix(raw); labels = [r['label'] for r in raw['test']]; trials = {}
    for scope,i,_,di,ci in shared.raw_bank.development.draws():
        old = old_trials[scope][i]
        if old['iteration'] != i or old['development_indices'] != di.tolist() or old['calibration_indices'] != ci.tolist():
            raise ValueError('Parent resampling indices changed')
        row = {'iteration':i,'development_indices':di.tolist(),'calibration_indices':ci.tolist()}
        for name,factory,counter in [('baseline',comparison.fit_method,comparison.counts),('candidate',fit_method,counts)]:
            try:
                method = factory(values['development'][di],values['calibration'][ci])
                row[name] = {'valid':True,'contract':method,'threshold':method['threshold'],'counts':counter(values,method,labels)}
            except ValueError as exc:
                row[name] = {'valid':False,'error':str(exc)}
        if {k:v for k,v in row['baseline'].items() if k!='contract'} != old['candidate']:
            raise ValueError('Baseline replay differs')
        row['valid'] = all(row[n]['valid'] for n in ('baseline','candidate'))
        if row['valid'] and row['baseline']['contract']['regions'] != row['candidate']['contract']['regions']:
            raise ValueError('Regional normalization changed')
        trials.setdefault(scope,[]).append(row)
    if set(trials)!=set(old_trials) or any(len(v)!=200 for v in old_trials.values()):
        raise ValueError('Expected600 unchanged trials')
    return shared.summarize_trials(trials)


def aggregation_cost(values, method):
    c = np.array([r['center'] for r in method['regions']]);w=np.array([r['scale'] for r in method['regions']])
    z=(values[:20]-c)/w
    elapsed={'baseline':[],'candidate':[]}
    for i in range(65):
        a=z[i%20:i%20+1]
        for name in (('baseline','candidate') if i%2==0 else ('candidate','baseline')):
            start=time.perf_counter_ns()
            if name=='baseline': np.max(a,axis=1)
            else: aggregate(a)
            if i>=5: elapsed[name].append((time.perf_counter_ns()-start)/1000)
    return {'scope':'CPU aggregation of pre-normalized12 scores only; no inference, IO, normalization or HTTP',
        'unit':'microseconds','warmup_per_method':5,'measurements_per_method':60,
        'results':{n:{'mean':float(np.mean(a)),'p95_higher':float(np.quantile(a,.95,method='higher'))} for n,a in elapsed.items()},
        'warning':'Small local timing includes Python/validation overhead; not end-to-end GPU latency'}


def make_plan(project,data):
    plan=shared.make_plan(project,data)
    paths=['scripts/compare_mpi_patchcore_common_mode.py','tests/test_mpi_patchcore_common_mode.py','docs/mpi-patchcore-common-mode-v1.md']
    return {**plan,'name':NAME,'policy':POLICY,'sources_lf_sha256':{**plan['sources_lf_sha256'],
        **{n:hashlib.sha256((project/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in paths}}}


def run(project,path,root,phase):
    data,raw=shared.checked_input(path,project); plan=make_plan(project,data); sig=fit.digest(plan)
    with fit.locked_run(root):
        if phase=='plan':
            p.publish(root,'plan',sig,plan)
            return {'status':'common_mode_plan_frozen','plan_sha256':sig,'evaluation_performed':False}
        if not (root/'plan').exists() or p.value(root,'plan',sig)!=plan: raise ValueError('Matching plan required')
        if (root/'result').exists(): result=p.value(root,'result',sig)
        else:
            started=time.perf_counter(); values=comparison.matrix(raw)
            candidate=fit_method(values['development'],values['calibration'])
            if candidate['regions']!=data['contract.json']['regions']:raise ValueError('Fixed regions changed')
            p.publish(root,'contract',sig,candidate)
            compared=compare(raw,data['contract.json'],candidate)
            if compared['counts']['baseline']!=data['evaluation/comparison.json']['counts']['candidate']:raise ValueError('Fixed replay differs')
            stable=stability(raw,data['evaluation/stability.json']['trials'])
            for n,v in [('comparison',compared),('stability',stable),('cost',aggregation_cost(values['validation'],candidate))]:p.publish(root,n,sig,v)
            result={'status':'common_mode_comparison_completed','counts':compared['counts'],
                'accuracy_targets_passed':compared['passed_accuracy_targets'],'stability_targets_passed':stable['passed'],
                'policy':POLICY,'plan_sha256':sig,'cpu_analysis_seconds':time.perf_counter()-started,
                'maps_changed':False,'gpu_latency_remeasured':False}
            p.publish(root,'result',sig,result)
        names=['plan','contract','comparison','stability','cost','result']
        shared.write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),{n+'.json':fit.canonical(p.value(root,n,sig)) for n in names})
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--phase',choices=['plan','evaluate'],required=True);a=ap.parse_args()
    print(json.dumps(run(ROOT,a.input,ROOT/'artifacts/analyses'/NAME,a.phase),indent=2))
if __name__=='__main__':main()
