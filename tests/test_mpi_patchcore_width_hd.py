import numpy as np
import pytest
pytest.importorskip('scipy')
from scipy.special import betainc
from scripts import compare_mpi_patchcore_width_hd as s
from tests.test_mpi_patchcore_threshold import source

def test_width_weights_match_independent_formula_and_final_threshold_unchanged_rule():
    rng=np.random.default_rng(12); d=rng.lognormal(size=(256,12)); c=rng.lognormal(size=(169,12))
    m=s.fit_method(d,c)
    weights=np.diff(betainc(257*.9,257*.1,np.arange(257)/256))
    med=np.median(d,axis=0); width=weights@np.sort(d,axis=0)-med
    np.testing.assert_allclose([r['scale'] for r in m['regions']],width,atol=1e-12)
    np.testing.assert_array_equal([r['center'] for r in m['regions']],med)
    expected=np.sort(np.max((c-med)/width,axis=1))[160]
    assert abs(m['threshold']-expected)<1e-12

def test_region_independence_no_pooling():
    rng=np.random.default_rng(1);d=rng.lognormal(size=(256,12));c=rng.lognormal(size=(169,12))
    first=s.fit_method(d,c);d[:,0]*=20;c[:,0]*=20
    second=s.fit_method(d,c)
    assert first['regions'][1:]==second['regions'][1:]
    assert second['regions'][0]['scale']==pytest.approx(first['regions'][0]['scale']*20)

@pytest.mark.parametrize('value',[0.,np.nan,np.inf])
def test_bad_or_constant_width_refused(value):
    with pytest.raises(ValueError): s.fit_method(np.full((256,12),value),np.ones((169,12)))

def test_full_synthetic_comparison_and_replay_guard():
    data,raw=source(); out=s.analyze(data,raw)
    assert sum(map(len,out['stability']['trials'].values()))==600
    assert out['contract']['regions'][0]['center']==data['contract.json']['regions'][0]['center']
    data['evaluation/stability.json']['trials']['both'][0]['candidate']['threshold']+=1
    with pytest.raises(ValueError,match='replay'): s.analyze(data,raw)

def test_plan_required_and_completed_result_preserved(tmp_path,monkeypatch):
    data,raw=source()
    monkeypatch.setattr(s.shared,'checked_input',lambda *a:(data,raw))
    monkeypatch.setattr(s,'make_plan',lambda *a:{'policy':s.POLICY})
    root=tmp_path/'run'
    with pytest.raises(ValueError,match='plan required'): s.run(tmp_path,None,root,'evaluate')
    s.run(tmp_path,None,root,'plan'); result=s.run(tmp_path,None,root,'evaluate')
    zipfile=tmp_path/'artifacts/handoff'/(s.NAME+'.zip'); before=zipfile.read_bytes()
    monkeypatch.setattr(s,'analyze',lambda *a:pytest.fail('Completed output recomputed'))
    assert s.run(tmp_path,None,root,'evaluate')==result and zipfile.read_bytes()==before
