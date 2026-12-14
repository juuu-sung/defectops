"""Threshold-only audit; oracle intervals cannot select the candidate contract."""
import copy

import numpy as np
import pytest

scipy = pytest.importorskip('scipy', reason='Optional CPU threshold audit requirements')
from scipy.special import betainc
from scripts import compare_mpi_patchcore_threshold as s
from tests.test_mpi_patchcore_balanced_bank import expanded


@pytest.mark.parametrize('n', [9, 169, 256])
def test_public_hd_matches_beta_cdf_order_weights(n):
    x = np.random.default_rng(7).normal(size=n)
    weights = np.diff(betainc((n+1)*.95, (n+1)*.05, np.arange(n+1)/n))
    assert abs(s.hd95(x)-float(np.dot(np.sort(x), weights))) < 1e-12
    assert abs(sum(weights)-1.) < 1e-12 and min(weights) >= 0
    assert s.hd95(np.full(n, 3.)) == pytest.approx(3.)


@pytest.mark.parametrize('values', [[1.], [1., np.nan], [1., np.inf], [[1., 2.]]])
def test_bad_hd_inputs_refused(values):
    with pytest.raises(ValueError): s.hd95(values)


def test_fit_preserves_region_scores_and_uses_only_normals():
    raw = expanded(); x = s.comparison.matrix(raw)
    old = s.comparison.fit_method(x['development'], x['calibration'])
    new = s.fit_method(x['development'], x['calibration'])
    assert old['regions'] == new['regions']
    np.testing.assert_array_equal(s.comparison.scores(x['test'], old), s.comparison.scores(x['test'], new))
    assert new['threshold'] == s.hd95(s.comparison.scores(x['calibration'], old))
    assert not s.POLICY['clip_to_oracle_interval'] and s.POLICY['threshold_candidates'] == 1


def test_oracle_interval_strict_lower_and_inclusive_upper_with_ties():
    test = [3., 4., 1., 1.5, 2.]; labels = [1, 1, 0, 0, 0]
    normal = [2.]*13
    result = s.feasible_interval(test, labels, normal)
    assert result['feasible'] and result['lower_exclusive'] == 2.
    assert result['upper_inclusive'] == 3.
    # Threshold2 alerts all13 normals, any higher threshold through3 satisfies targets.
    assert sum(np.array(normal)>=2) == 13
    assert sum(np.array(normal)>=np.nextafter(2., np.inf)) == 0
    result = s.feasible_interval([2., 4., 1., 1.5, 2.], labels, normal)
    assert not result['feasible'] and result['minimum_fp256_preserving_all_defects'] == 13
    with pytest.raises(ValueError): s.feasible_interval(test, labels, [np.nan]*13)


def source():
    raw = expanded(); x = s.comparison.matrix(raw)
    method = s.comparison.fit_method(x['development'], x['calibration'])
    parent = s.shared.raw_bank.stability(raw, raw)
    data = {'contract.json': method, 'evaluation/stability.json': parent,
            'evaluation/comparison.json': {'counts': {'candidate': s.comparison.counts(x, method, [p['label'] for p in raw['test']])}}}
    return data, raw


def test_600_shared_normalizations_replay_and_no_oracle_feedback(monkeypatch):
    data, raw = source()
    actual = s.analyze(data, raw)
    assert sum(map(len, actual['stability']['trials'].values())) == 600
    for rows in actual['stability']['trials'].values():
        for r in rows:
            assert r['baseline']['contract']['regions'] == r['candidate']['contract']['regions']
    method = actual['contract']
    # Corrupt diagnostic answers must not affect candidate fitting or prediction.
    monkeypatch.setattr(s, 'diagnostic', lambda *a: {'feasible': False, 'lower_exclusive': 1e9})
    again = s.analyze(data, raw)
    assert again['contract'] == method and again['comparison'] == actual['comparison']
    wrong = copy.deepcopy(data['evaluation/stability.json']['trials'])
    wrong['both'][0]['candidate']['threshold'] += .01
    with pytest.raises(ValueError, match='replay'): s.stability(raw, wrong)


def test_plan_and_finished_rerun_preserve_result(tmp_path, monkeypatch):
    data, raw = source()
    monkeypatch.setattr(s.shared, 'checked_input', lambda *a: (data, raw))
    monkeypatch.setattr(s, 'make_plan', lambda *a: {'name': s.NAME, 'policy': s.POLICY})
    root = tmp_path/'run'
    with pytest.raises(ValueError, match='plan required'): s.run(tmp_path, None, root, 'evaluate')
    assert not s.run(tmp_path, None, root, 'plan')['evaluation_performed']
    result = s.run(tmp_path, None, root, 'evaluate')
    assert result['model_changed'] is False and result['oracle_used_to_select_threshold'] is False
    output = tmp_path/'artifacts/handoff'/(s.NAME+'.zip'); before = output.read_bytes()
    monkeypatch.setattr(s, 'analyze', lambda *a: pytest.fail('No repeated completed computation'))
    assert s.run(tmp_path, None, root, 'evaluate') == result
    assert output.read_bytes() == before
    monkeypatch.setattr(s, 'make_plan', lambda *a: {'changed': True})
    with pytest.raises(ValueError): s.run(tmp_path, None, root, 'evaluate')
    assert output.read_bytes() == before
