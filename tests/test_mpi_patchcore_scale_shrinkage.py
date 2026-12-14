"""Saved-score CPU comparison; no model loading or changes to frozen scripts."""
import copy

import numpy as np
import pytest

from scripts import compare_mpi_patchcore_scale_shrinkage as s
from tests.test_mpi_patchcore_balanced_bank import expanded


def arrays():
    rng = np.random.default_rng(41)
    widths = np.arange(1., 13.)
    return rng.normal(size=(256, 12))*widths+30, rng.normal(size=(169, 12))*widths+30


def test_single_change_and_formula_exact():
    d, c = arrays()
    before_d, before_c = d.copy(), c.copy()
    method = s.fit_method(d, c)
    old = s.comparison.fit_method(d, c)
    center = np.median(d, axis=0)
    width = np.quantile(d, .9, axis=0, method='higher')-center
    expected = .5*width+.5*np.median(width)
    np.testing.assert_array_equal([r['center'] for r in method['regions']], center)
    np.testing.assert_array_equal([r['scale'] for r in method['regions']], expected)
    assert method['threshold'] == float(np.quantile(np.max((c-center)/expected, axis=1), .95, method='higher'))
    assert method['weight_local'] == .5 and s.POLICY['weight_pooled'] == .5
    assert [r['region'] for r in old['regions']] == [r['region'] for r in method['regions']]
    np.testing.assert_array_equal(d, before_d)
    np.testing.assert_array_equal(c, before_c)


def test_equal_scales_are_identity_and_boundaries_match():
    d = np.tile(np.arange(256.)[:, None], (1, 12))
    c = d[:169]
    old, new = s.comparison.fit_method(d, c), s.fit_method(d, c)
    assert old['regions'] == new['regions'] and old['threshold'] == new['threshold']
    assert all(r['raw_boundary_before'] == r['raw_boundary_after'] for r in s.boundaries(old, new))


@pytest.mark.parametrize('fault', ['nan', 'inf', 'zero', 'columns', 'empty', 'vector'])
def test_bad_normals_fail_without_repair(fault):
    d, c = arrays()
    if fault == 'nan': d[0, 0] = np.nan
    if fault == 'inf': c[0, 0] = np.inf
    if fault == 'zero': d[:, 0] = 1.
    if fault == 'columns': d = d[:, :11]
    if fault == 'empty': c = c[:0]
    if fault == 'vector': d = d[0]
    with pytest.raises(ValueError): s.fit_method(d, c)


def test_no_test_or_validation_input_to_fit_and_full_failed_comparison():
    raw = expanded()
    values = s.comparison.matrix(raw)
    method = s.fit_method(values['development'], values['calibration'])
    old = s.comparison.fit_method(values['development'], values['calibration'])
    before = copy.deepcopy(raw)
    for photo in raw['test']+raw['validation']:
        for row in photo['regions']: row['top1'] = 0.
    changed = s.comparison.matrix(raw)
    assert s.fit_method(changed['development'], changed['calibration']) == method
    result = s.compare(raw, old, method)
    assert not result['passed_accuracy_targets']
    assert result['counts']['candidate']['tp'] == 0
    assert len(result['predictions']['candidate']['test']) == 109
    assert len(result['predictions']['candidate']['validation']) == 256
    assert raw['development'] == before['development']


def test_600_draw_replay_and_independent_pooled_refit():
    raw = expanded()
    # Heterogeneous widths make recomputing the pooled target observable.
    for group in ('development', 'calibration'):
        for i, photo in enumerate(raw[group]):
            for j, row in enumerate(photo['regions']):
                row['top1'] = 30.+(j+1)*(1.+np.sin(i*.37)+i/1000)
    parent = s.raw_bank.stability(raw, raw)
    actual = s.stability(raw, parent['trials'])
    assert sum(map(len, actual['trials'].values())) == 600
    assert all(r['valid'] for rows in actual['trials'].values() for r in rows)
    row = actual['trials']['both'][3]
    values = s.comparison.matrix(raw)
    expected = s.fit_method(values['development'][row['development_indices']],
                            values['calibration'][row['calibration_indices']])
    assert expected == row['candidate']['contract']
    wrong = copy.deepcopy(parent['trials'])
    wrong['both'][0]['candidate']['threshold'] += .001
    with pytest.raises(ValueError, match='baseline'): s.stability(raw, wrong)
    wrong = copy.deepcopy(parent['trials'])
    wrong['development_only'][0]['development_indices'][0] = -1
    with pytest.raises(ValueError, match='indices'): s.stability(raw, wrong)


def test_invalid_and_missing_draws_are_not_dropped():
    record = {'valid': False, 'baseline': {'valid': False, 'error': 'bad scale'},
              'candidate': {'valid': False, 'error': 'bad scale'}}
    result = s.summarize_trials({'both': [record]*200})
    assert not result['passed'] and result['summaries']['both']['invalid'] == 200
    assert result['descriptive']['both']['candidate']['minimum_tp'] is None


def test_plan_required_resume_and_tamper_preserved(tmp_path, monkeypatch):
    raw = expanded()
    values = s.comparison.matrix(raw)
    original = s.comparison.fit_method(values['development'], values['calibration'])
    parent = s.raw_bank.stability(raw, raw)
    data = {'contract.json': original, 'evaluation/stability.json': parent,
            'evaluation/comparison.json': {'counts': {'candidate': s.comparison.counts(values, original, [r['label'] for r in raw['test']])}}}
    monkeypatch.setattr(s, 'checked_input', lambda *a: (data, copy.deepcopy(raw)))
    monkeypatch.setattr(s, 'make_plan', lambda *a: {'name': s.NAME, 'policy': s.POLICY})
    root = tmp_path/'analysis'
    with pytest.raises(ValueError, match='plan required'): s.run(tmp_path, None, root, 'evaluate')
    assert s.run(tmp_path, None, root, 'plan')['evaluation_performed'] is False
    first = s.run(tmp_path, None, root, 'evaluate')
    assert first['new_inference'] == 0 and first['training_updates'] == 0
    bundle = tmp_path/'artifacts/handoff'/(s.NAME+'.zip')
    snapshot = bundle.read_bytes()
    monkeypatch.setattr(s, 'stability', lambda *a: pytest.fail('Completed run must not recompute'))
    assert s.run(tmp_path, None, root, 'evaluate') == first
    assert bundle.read_bytes() == snapshot
    monkeypatch.setattr(s, 'make_plan', lambda *a: {'name': 'changed'})
    with pytest.raises(ValueError): s.run(tmp_path, None, root, 'evaluate')
    assert bundle.read_bytes() == snapshot


def test_wrong_input_zip_refused_before_scoring(tmp_path):
    path = tmp_path/'wrong.zip'; path.write_bytes(b'not the reviewed input')
    with pytest.raises(ValueError, match='fingerprint'): s.checked_input(path, tmp_path)
