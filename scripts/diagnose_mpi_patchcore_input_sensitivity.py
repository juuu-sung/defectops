"""Frozen normal-only input stress audit. No fitting, recalibration or test decoding."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import mpi_patchcore_raw_bank as bank
from scripts import run_mpi_patchcore_scaling as engine
from scripts.diagnose_mpi_patchcore_candidate_coverage import capture
from scripts.mpi_patchcore_scaling_runtime import Runtime as BaseRuntime
from scripts.export_mpi_patchcore_scaling_review import write_bundle

fit, p = bank.fit, bank.p
NAME = 'mpi-patchcore-input-sensitivity-v1'
INPUT_SHA = 'be102c68fe55468f472966701663d7787b3b8001c3d463cf33c722bbfee67b17'
PARENT_SHA = '53f546546dae7ae2713381b9f84d38f2b4e455abdc010db6e7bb79dd115b7b43'
VARIANTS = [{'name': 'identity', 'gain': 1., 'dx': 0, 'dy': 0}] + [
    {'name': name, 'gain': gain, 'dx': 0, 'dy': 0}
    for name, gain in [('gain090', .9), ('gain095', .95), ('gain105', 1.05), ('gain110', 1.1)]
] + [{'name': name, 'gain': 1., 'dx': dx, 'dy': dy}
     for name, dx, dy in [('left4', -4, 0), ('right4', 4, 0), ('up4', 0, -4), ('down4', 0, 4)]]
POLICY = {
    'groups': {'training': 16, 'development': 16}, 'variants': VARIANTS,
    'selection': 'SHA256(name + NUL + group + NUL + photo_id), ascending; no score selection',
    'repeats': 2, 'repeat_atol': 1e-4, 'interior_margin_pixels': 32,
    'padding': 'reflect, integer tile translations; not reconstructed whole-board movement',
    'brightness': 'sRGB uint8 channel gain, rint then clip; not physical relighting',
    'flag': {'score_increase': .5, 'interior_map_mae_widths': .25,
             'feature_drift_over_repeat': 10., 'minimum_photos': 4},
    'interpretation': 'Synthetic sensitivity only; operational input tolerances unverified',
    'training_updates': 0, 'threshold_changed': False, 'test_images_decoded': 0,
    'automatic_pass_allowed': False, 'service_model_changed': False,
    'time_limit_seconds': None, 'resource_plan': p.POLICY['resource_plan'],
}
SOURCE_FILES = [
    'scripts/diagnose_mpi_patchcore_input_sensitivity.py',
    'scripts/run_mpi_patchcore_input_sensitivity.ps1',
    'tests/test_mpi_patchcore_input_sensitivity.py',
    'docs/mpi-patchcore-input-sensitivity-v1.md',
    'scripts/diagnose_mpi_patchcore_candidate_coverage.py',
    'scripts/mpi_patchcore_scaling_runtime.py',
    'scripts/run_mpi_patchcore_scaling.py',
    'scripts/export_mpi_patchcore_scaling_review.py',
]


def select(parent):
    train = parent['training']
    training = [{'key': 'training/' + pid, 'photo_id': pid, 'label': 0,
                 'regions': train['rows'][i*12:(i+1)*12]} for i, pid in enumerate(train['photo_ids'])]
    result, seen_ids, seen_rgb = [], set(), set()
    for group, photos in [('training', training), ('development', parent['cohorts']['development'])]:
        if len(photos) != 256 or len({x['photo_id'] for x in photos}) != 256:
            raise ValueError('Expected256 distinct normal photos per source group')
        for photo in photos:
            pid = photo['photo_id']
            prefixes = ('training',) if group=='training' else ('development','development-added')
            if photo['label'] != 0 or pid in seen_ids or photo['key'] not in [g+'/'+pid for g in prefixes]:
                raise ValueError('Normal role or photo overlap changed')
            seen_ids.add(pid)
            if [r['region'] for r in photo['regions']] != list(fit.REGIONS):
                raise ValueError('Exactly12 ordered regions required')
            for r in photo['regions']:
                if (r['photo_id'] != pid or r['member'] != f"extracted/{r['region']}/train/good/{pid}.png"
                        or r['decoded_rgb_sha256'] in seen_rgb):
                    raise ValueError('Normal membership or RGB duplicate')
                seen_rgb.add(r['decoded_rgb_sha256'])
        ranked = sorted(photos, key=lambda x: hashlib.sha256(
            (NAME+'\0'+group+'\0'+x['photo_id']).encode()).hexdigest())
        result.extend({'group': group, **x} for x in ranked[:POLICY['groups'][group]])
    return result


def prepare(project, path):
    data = bank.development.evidence.checked_bundle(path, INPUT_SHA)
    parent = data['plan.json']
    if fit.digest(parent) != PARENT_SHA:
        raise ValueError('Reviewed parent plan changed')
    bank.prior.validate_roles(parent['training'], parent['cohorts'])
    files = {**parent['sources_lf_sha256']}
    for n, sha in files.items():
        if hashlib.sha256((project/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != sha:
            raise ValueError('Frozen parent source changed: '+n)
    files.update({n: hashlib.sha256((project/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                  for n in SOURCE_FILES})
    report = data['fit-report.json']
    if report['contract'] != data['contract.json'] or report['memory_bank_shape'] != [78643, 768]:
        raise ValueError('Reviewed model contract differs')
    return data, {'name': NAME, 'policy': POLICY, 'input_sha256': INPUT_SHA,
        'parent_plan_sha256': PARENT_SHA, 'checkpoint_sha256': report['checkpoint_sha256'],
        'archive_sha256': parent['archive_sha256'], 'environment': parent['environment'],
        'config': parent['config'], 'context': report['context'], 'contract': report['contract'],
        'selected': select(parent), 'sources_lf_sha256': files}


def transform(rgb, variant):
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or variant not in VARIANTS:
        raise ValueError('Fixed RGB256 and registered transform required')
    scaled = rgb.astype(np.float64)*variant['gain']
    clipped = float(np.mean((scaled > 255) | (scaled < 0)))
    value = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    dx, dy = variant['dx'], variant['dy']
    if dx or dy:
        padded = np.pad(value, ((4, 4), (4, 4), (0, 0)), mode='reflect')
        value = padded[4-dy:260-dy, 4-dx:260-dx].copy()
    return value, clipped


def align(values, variant, stride=1):
    """Map translated content back to source coordinates; crop beyond artificial fill."""
    m = POLICY['interior_margin_pixels']//stride
    dx, dy = variant['dx']//stride, variant['dy']//stride
    n = 256//stride
    return values[m+dy:n-m+dy, m+dx:n-m+dx]


def validate_trace(trace):
    native, amap, features, distances = trace
    for value, shape in [(amap, (256, 256)), (features, (4096, 768)), (distances, (4096,))]:
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('Invalid public-forward trace')
    if not np.isfinite(native) or np.any(amap < 0) or np.any(distances < 0):
        raise ValueError('Nonfinite/negative prediction')


def repeat_check(first, second):
    for t in (first, second): validate_trace(t)
    diffs = [float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(first, second, strict=True)]
    if max(diffs) > POLICY['repeat_atol']:
        raise ValueError('Identical-input repeat exceeds frozen tolerance; '
                         f'native/map/feature/distance differences={diffs}; preserve outputs')
    return {'native': diffs[0], 'map': diffs[1], 'feature': diffs[2], 'distance': diffs[3]}


def tile_metrics(base, changed, variant, width, repeat):
    if not np.isfinite(width) or width <= 1e-6:
        raise ValueError('Invalid fixed normal width')
    _, bm, bf, bd = base
    native, cm, cf, cd = changed
    fm = bf.reshape(64,64,768)[8:-8,8:-8]
    fc = align(cf.reshape(64,64,768), variant, 4)
    drift = float(np.mean(np.linalg.norm(fc-fm, axis=2)))
    ma = align(cm, variant)
    # Stable sorting fixes ties; these indices describe the unchanged official full-map score.
    top = np.argsort(cm.ravel(), kind='stable')[-656:]
    yy, xx = np.divmod(top,256)
    interior = (yy>=32)&(yy<224)&(xx>=32)&(xx<224)
    return {'native':float(native), 'top1':float(fit.candidate_image_score(native,cm,fit.CANDIDATE)),
        'feature_aligned_mean_l2':drift,
        'feature_drift_over_repeat':drift/max(1e-6, np.sqrt(768)*repeat['feature']),
        'distance_aligned_mean_delta':float(np.mean(align(cd.reshape(64,64),variant,4)-bd.reshape(64,64)[8:-8,8:-8])),
        'interior_map_mae_widths':float(np.mean(np.abs(ma-bm[32:-32,32:-32]))/width),
        'interior_map_mean_delta_widths':float(np.mean(ma-bm[32:-32,32:-32])/width),
        'top656_outer32_fraction':float(1-np.mean(interior)), 'repeat_max_abs':repeat}


class Runtime(BaseRuntime):
    def trace(self, image):
        with capture(self.model.model) as captured:
            native, amap = self.predict(image)
        if len(captured) != 1:
            raise ValueError('Expected one native4096x768 feature capture')
        features, distances, _ = captured[0]
        result = native, np.asarray(amap, dtype=np.float32), features, distances
        validate_trace(result)
        return result


def measure_photo(photo, archive, runtime, method, check):
    by_variant = {v['name']: [] for v in VARIANTS}
    maps = np.empty((9,12,256,256),np.float32)
    for j,row in enumerate(photo['regions']):
        check()
        with fit.checked_image(archive,row) as image:
            rgb = np.asarray(image).copy()
            # Observe public forward without changing its computation, then verify instrumentation.
            plain_native, plain_map = runtime.predict(image)
            base = runtime.trace(image)
        parity = max(abs(plain_native-base[0]),float(np.max(np.abs(plain_map-base[1]))))
        if parity > POLICY['repeat_atol']:
            raise ValueError(f"Instrumented public forward differs: {photo['key']} {row['region']} max_abs={parity}")
        for k,v in enumerate(VARIANTS):
            check()
            pixels, clipped = transform(rgb,v)
            with Image.fromarray(pixels) as image:
                first = base if k == 0 else runtime.trace(image)
                second = runtime.trace(image)
            try:
                rep = repeat_check(first,second)
            except ValueError as exc:
                raise ValueError(f"{photo['key']} {row['region']} {v['name']}: {exc}") from exc
            metrics = tile_metrics(base,first,v,method['regions'][j]['scale'],rep)
            by_variant[v['name']].append({'region':row['region'], 'clipped_channel_fraction':clipped,
                'input_rgb_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(), **metrics})
            maps[k,j] = first[1]
        print(f"{photo['key']} regions {j+1}/12",flush=True)
    variants = []
    centers = np.array([r['center'] for r in method['regions']])
    widths = np.array([r['scale'] for r in method['regions']])
    for v in VARIANTS:
        tiles = by_variant[v['name']]
        z = (np.array([t['top1'] for t in tiles])-centers)/widths
        winner = int(np.argmax(z))
        variants.append({'name':v['name'],'score':float(z[winner]),'alert':bool(z[winner]>=method['threshold']),
                         'winning_region':fit.REGIONS[winner], 'winning_index':winner, 'tiles':tiles})
    return {'key':photo['key'],'group':photo['group'],'photo_id':photo['photo_id'],'variants':variants},maps


def summarize(rows):
    output = {}
    for group in POLICY['groups']:
        photos = [r for r in rows if r['group']==group]
        if len(photos) != POLICY['groups'][group] or len({r['key'] for r in photos}) != len(photos):
            raise ValueError('Incomplete diagnostic cohort')
        output[group] = {}
        for i,v in enumerate(VARIANTS[1:],1):
            deltas, flagged, new_alerts, resolved = [], [], [], []
            for r in photos:
                base, current = r['variants'][0],r['variants'][i]
                if base['name']!='identity' or current['name']!=v['name']:
                    raise ValueError('Variant order changed')
                delta = current['score']-base['score']; deltas.append(delta)
                t = current['tiles'][current['winning_index']]
                f = POLICY['flag']
                if (delta>=f['score_increase'] and t['interior_map_mae_widths']>=f['interior_map_mae_widths']
                        and t['feature_drift_over_repeat']>=f['feature_drift_over_repeat']):
                    flagged.append(r['key'])
                if current['alert'] and not base['alert']:new_alerts.append(r['key'])
                if base['alert'] and not current['alert']:resolved.append(r['key'])
            output[group][v['name']] = {'photo_count':len(photos), 'median_score_delta':float(np.median(deltas)),
                'max_score_delta':float(max(deltas)), 'new_alerts':new_alerts,'resolved_alerts':resolved,
                'joint_sensitivity_keys':flagged,
                'synthetic_signal_flag':len(flagged)>=POLICY['flag']['minimum_photos']}
    return {'by_group':output,
        'development_signal_observed':any(r['synthetic_signal_flag'] for r in output['development'].values()),
        'operational_cause_confirmed':False, 'automatic_candidate_authorized':False,
        'interpretation':'Predefined descriptive flag, not a hypothesis-test p-value or defect performance. Review actual input tolerances before any candidate.'}


def run(project, path, archive_path, plan_only=False, runtime_factory=Runtime):
    data, plan = prepare(project,path)
    root = project/'artifacts/analyses'/NAME
    with fit.locked_run(root):
        sig = engine.initialize(root,plan)
        if plan_only:return {'status':'normal_input_sensitivity_plan_frozen','plan_sha256':sig,
                            'selected_ids':{g:[p['photo_id'] for p in plan['selected'] if p['group']==g] for g in POLICY['groups']},'gpu_executed':False}
        parent_root = project/'artifacts'/bank.NAME
        model = parent_root/'model/model.pt'
        receipt = fit.read_phase(parent_root,'model',PARENT_SHA,['model.pt','context.json'])
        if receipt != data['model-receipt.json'] or fit.sha256_file(model)!=plan['checkpoint_sha256']:
            raise ValueError('Frozen model changed')
        if engine.environment()!=plan['environment']:
            raise ValueError('Reviewed lab environment differs')
        if archive_path is None or fit.sha256_file(archive_path)!=plan['archive_sha256']:
            raise ValueError('Reviewed archive required')
        if shutil.disk_usage(project).free<3*1024**3:
            raise RuntimeError('Need3 GiB free output disk; no automatic deletion')
        records, receipts = [], {}
        if (root/'result').exists():
            # Completed replay still verifies every saved map and statistic, without GPU construction.
            for i,photo in enumerate(plan['selected']):
                name=f'photo-{i:03d}'
                receipts[name]=fit.read_phase(root,name,sig,['summary.json','maps.npy'])
                row=json.loads((root/name/'summary.json').read_bytes())
                if row['key']!=photo['key']:raise ValueError('Saved photo identity differs')
                records.append(row)
        else:
            with engine.attempt(root,sig,POLICY) as monitor,zipfile.ZipFile(archive_path) as archive:
                names=archive.namelist()
                if len(names)!=len(set(names)):raise ValueError('Duplicate archive members')
                runtime=runtime_factory(plan['config']);monitor.runtime=runtime
                runtime.load(model,plan['context'])
                for i,photo in enumerate(plan['selected']):
                    name=f'photo-{i:03d}'
                    if not (root/name).exists():
                        row,maps=measure_photo(photo,archive,runtime,plan['contract'],monitor.check)
                        # Only held-out-from-fit development identity scores have recorded parent predictions.
                        if photo['group']=='development':
                            old=next(x for x in data['normal-scores.json']['development'] if x['key']==photo['key'])
                            if max(abs(a['top1']-b['top1']) for a,b in zip(row['variants'][0]['tiles'],old['regions'],strict=True))>1e-4:
                                raise ValueError('Original development score replay differs')
                        with fit.phase_stage(root,name) as stage:
                            fit.write_json(stage/'summary.json',row);np.save(stage/'maps.npy',maps,allow_pickle=False)
                            fit.seal_phase(stage,name,sig,{'key':photo['key']},['summary.json','maps.npy'])
                    receipts[name]=fit.read_phase(root,name,sig,['summary.json','maps.npy'])
                    row=json.loads((root/name/'summary.json').read_bytes())
                    if row['key']!=photo['key']:raise ValueError('Saved photo identity differs')
                    records.append(row)
                if fit.sha256_file(model)!=plan['checkpoint_sha256']:
                    raise ValueError('Source model changed during audit')
        summary=summarize(records)
        p.publish(root,'summary',sig,summary)
        count=len(plan['selected'])
        result={'status':'normal_input_sensitivity_completed','plan_sha256':sig,'photos':count,
                'unique_input_conditions':count*12*9,'trace_forward_calls_planned':count*12*9*2,
                'uninstrumented_identity_calls_planned':count*12,'policy':POLICY,
                'development_signal_observed':summary['development_signal_observed']}
        p.publish(root,'result',sig,result)
        payload={'plan.json':plan,'summary.json':summary,'photos.json':records,'receipts.json':receipts,
                 'attempts.json':p.attempts(root),'result.json':result}
        write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),{k:fit.canonical(v) for k,v in payload.items()})
        return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT)
    ap.add_argument('--input',type=Path)
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args(argv);project=args.project.resolve()
    path=args.input or project/'artifacts/handoff/mpi-patchcore-raw-bank-v1.zip'
    try:
        print(json.dumps(run(project,path,args.archive,args.plan_only),indent=2));return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}. Preserve outputs; no retraining or threshold changes.',file=sys.stderr)
        return 1


if __name__=='__main__':raise SystemExit(main())
