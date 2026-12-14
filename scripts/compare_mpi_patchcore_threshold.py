"""Normal-only HD95 threshold; preserve region normalization and every raw score."""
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

p, fit, comparison = shared.p, shared.fit, shared.comparison
NAME = 'mpi-patchcore-threshold-hd-v1'
POLICY = {
    'candidate': 'SciPy1.16.2 Harrell-Davis p=.95; normal calibration photo scores only',
    'normalization': 'original region median and Q90-higher-minus-median; no pooling',
    'decision': 'photo max >= threshold', 'threshold_candidates': 1,
    'clip_to_oracle_interval': False, 'level_search': False, 'training': False,
    'new_inference': False, 'model_changed': False, 'maps_changed': False,
    'automatic_pass_allowed': False, 'service_model_changed': False,
    'accuracy_targets': {'tp': 55, 'fp54_max': 2, 'fp256_max': 12},
    'stability': shared.POLICY['stability'], 'time_limit_seconds': None,
    'interpretation': 'Observed exploratory regression, including label-aware feasibility diagnostic; not independent validation',
}


def hd95(normals):
    from scipy.stats.mstats import hdquantiles
    x = np.asarray(normals, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Finite one-dimensional normal scores required')
    value = float(hdquantiles(x, prob=[.95])[0])
    if not np.isfinite(value):
        raise ValueError('Nonfinite HD threshold')
    return value


def fit_method(development, calibration):
    for x in (development, calibration):
        if x.ndim != 2 or x.shape[1] != 12 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('Expected finite normal matrices with12 regions')
    base = comparison.fit_method(development, calibration)
    return {**base, 'threshold': hd95(comparison.scores(calibration, base)),
            'threshold_kind': 'Harrell-Davis95', 'probability': .95}


def feasible_interval(test_scores, labels, normal_scores):
    """Label-aware ORACLE diagnosis only. Never a calibration input or threshold."""
    test = np.asarray(test_scores, dtype=float)
    normal = np.asarray(normal_scores, dtype=float)
    labels = np.asarray(labels)
    if (test.ndim != 1 or normal.ndim != 1 or labels.shape != test.shape
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(test).all()
            or not np.isfinite(normal).all()):
        raise ValueError('Invalid score/label vectors')
    labels = labels.astype(bool)
    defects, good = test[labels], test[~labels]
    if not len(defects) or len(good) < 3 or len(normal) < 13:
        raise ValueError('Insufficient cases for fixed false-positive constraints')
    lower = float(max(np.sort(good)[-3], np.sort(normal)[-13]))
    upper = float(min(defects))
    return {'lower_exclusive': lower, 'upper_inclusive': upper,
            'feasible': bool(np.nextafter(lower, np.inf) <= upper),
            'minimum_fp54_preserving_all_defects': int(sum(good >= upper)),
            'minimum_fp256_preserving_all_defects': int(sum(normal >= upper)),
            'use': 'diagnostic only; never selected as threshold'}


def diagnostic(values, labels, method):
    return feasible_interval(comparison.scores(values['test'], method), labels,
                             comparison.scores(values['validation'], method))


def make_plan(project, data):
    import scipy
    if scipy.__version__ != '1.16.2' or np.__version__ != '2.3.3':
        raise ValueError('Use frozen optional requirements/mpi-threshold-audit.txt')
    previous = shared.make_plan(project, data)
    paths = ['scripts/compare_mpi_patchcore_threshold.py',
             'tests/test_mpi_patchcore_threshold.py',
             'docs/mpi-patchcore-threshold-hd-v1.md', 'requirements/mpi-threshold-audit.txt']
    return {**previous, 'name': NAME, 'policy': POLICY, 'scipy': scipy.__version__,
        'sources_lf_sha256': {**previous['sources_lf_sha256'], **{n: hashlib.sha256(
            (project/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for n in paths}}}


def stability(raw, old_trials):
    values = comparison.matrix(raw)
    labels = [s['label'] for s in raw['test']]
    trials = {}
    for scope, i, _, di, ci in shared.raw_bank.development.draws():
        old = old_trials[scope][i]
        if (old['iteration'] != i or old['development_indices'] != di.tolist()
                or old['calibration_indices'] != ci.tolist()):
            raise ValueError('Parent draws changed')
        row = {'scope': scope, 'iteration': i, 'development_indices': di.tolist(),
               'calibration_indices': ci.tolist()}
        for name, factory in [('baseline', comparison.fit_method), ('candidate', fit_method)]:
            try:
                method = factory(values['development'][di], values['calibration'][ci])
                row[name] = {'valid': True, 'counts': comparison.counts(values, method, labels),
                             'threshold': method['threshold'], 'contract': method}
            except ValueError as exc:
                row[name] = {'valid': False, 'error': str(exc)}
        if {k:v for k,v in row['baseline'].items() if k != 'contract'} != old['candidate']:
            raise ValueError('Original raw-bank sensitivity replay differs')
        row['valid'] = all(row[k]['valid'] for k in ('baseline', 'candidate'))
        if row['valid']:
            if row['baseline']['contract']['regions'] != row['candidate']['contract']['regions']:
                raise ValueError('Region normalization must be shared exactly')
            row['feasibility'] = diagnostic(values, labels, row['baseline']['contract'])
        trials.setdefault(scope, []).append(row)
    if set(old_trials) != set(trials) or any(len(old_trials[s]) != 200 for s in trials):
        raise ValueError('Exactly600 unchanged parent draws required')
    result = shared.summarize_trials(trials)
    result['oracle_diagnostic'] = {scope: {
        'valid_draws': sum(r['valid'] for r in rows),
        'feasible_draws': sum(r['valid'] and r['feasibility']['feasible'] for r in rows),
        'infeasible_draws': sum(r['valid'] and not r['feasibility']['feasible'] for r in rows),
        'caveat': 'Per-draw all-detections+FP targets differ from quantile-based stability gates',
    } for scope, rows in trials.items()}
    return result


def analyze(data, raw):
    values = comparison.matrix(raw)
    labels = [s['label'] for s in raw['test']]
    base = data['contract.json']
    candidate = fit_method(values['development'], values['calibration'])
    if candidate['regions'] != base['regions']:
        raise ValueError('Fixed region normalization differs')
    result = shared.compare(raw, base, candidate)
    result['comparison'] = 'Same raw-bank scores and region normalization; Q95higher versus HD95'
    if result['counts']['baseline'] != data['evaluation/comparison.json']['counts']['candidate']:
        raise ValueError('Baseline fixed counts differ')
    for group in raw:
        for a,b in zip(result['predictions']['baseline'][group], result['predictions']['candidate'][group], strict=True):
            if a['score'] != b['score'] or a['winning_region'] != b['winning_region']:
                raise ValueError('Only threshold may change; scores/ranks must not')
    return {'contract': candidate, 'comparison': result,
            'stability': stability(raw, data['evaluation/stability.json']['trials']),
            'feasibility': diagnostic(values, labels, base)}


def run(project, path, root, phase):
    data, raw = shared.checked_input(path, project)
    identity = make_plan(project, data)
    signature = fit.digest(identity)
    with fit.locked_run(root):
        if phase == 'plan':
            p.publish(root, 'plan', signature, identity)
            return {'status': 'hd95_plan_frozen', 'plan_sha256': signature, 'evaluation_performed': False}
        if not (root/'plan').exists() or p.value(root, 'plan', signature) != identity:
            raise ValueError('Matching plan required before evaluation')
        if (root/'result').exists():
            result = p.value(root, 'result', signature)
        else:
            started = time.perf_counter()
            outputs = analyze(data, raw)
            for key, payload in outputs.items(): p.publish(root, key, signature, payload)
            result = {'status': 'threshold_observed_comparison_completed',
                'counts': outputs['comparison']['counts'],
                'accuracy_targets_passed': outputs['comparison']['passed_accuracy_targets'],
                'stability_targets_passed': outputs['stability']['passed'],
                'model_changed': False, 'normalization_rule_changed': False,
                'maps_changed': False, 'new_inference': 0, 'training_updates': 0,
                'automatic_pass_allowed': False, 'service_model_changed': False,
                'oracle_used_to_select_threshold': False,
                'cpu_analysis_seconds': time.perf_counter()-started, 'plan_sha256': signature}
            p.publish(root, 'result', signature, result)
        names = ('plan', 'contract', 'comparison', 'stability', 'feasibility', 'result')
        shared.write_bundle(project/'artifacts/handoff'/(NAME+'.zip'),
                            {n+'.json': fit.canonical(p.value(root, n, signature)) for n in names})
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--phase', choices=('plan', 'evaluate'), required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(ROOT, args.input, ROOT/'artifacts/analyses'/NAME, args.phase), indent=2))
        return 0
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}. Preserve all outputs; no model changes.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
