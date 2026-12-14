import copy
import numpy as np
import pytest
from scripts import compare_mpi_patchcore_common_mode as s
from tests.test_mpi_patchcore_scale_shrinkage import arrays
from tests.test_mpi_patchcore_balanced_bank import expanded


def test_exact_remaining11_median_negative_and_ties():
    z=np.array([np.arange(12),[-5]*10+[8,8],[-5]*11+[0]],float)
    expected=[r.max()-np.median(np.delete(r,np.argmax(r))) for r in z]
    np.testing.assert_array_equal(s.aggregate(z),expected)
    assert s.aggregate(z)[0]==6 and s.aggregate(z)[0]!=z[0].max()-np.median(z[0])
    np.testing.assert_array_equal(s.aggregate(z+3),expected)
    np.testing.assert_array_equal(s.aggregate(z[:,::-1]),expected)


def test_one_peak_retained_broad_response_not_guaranteed():
    assert s.aggregate(np.array([[0]*11+[9.]]))[0]==9
    assert s.aggregate(np.ones((1,12))*9)[0]==0


@pytest.mark.parametrize('bad',[np.zeros(12),np.zeros((2,11)),np.full((2,12),np.nan),np.full((2,12),np.inf)])
def test_bad_input(bad):
    with pytest.raises(ValueError):s.aggregate(bad)


def test_normal_only_fit_and_unchanged_regions():
    d,c=arrays();old=s.comparison.fit_method(d,c);new=s.fit_method(d,c)
    assert new['regions']==old['regions']
    center=np.median(d,axis=0);w=np.quantile(d,.9,axis=0,method='higher')-center
    z=(c-center)/w
    expected=[r.max()-np.median(np.delete(r,np.argmax(r))) for r in z]
    assert new['threshold']==np.quantile(expected,.95,method='higher')
    d[:,0]=1
    with pytest.raises(ValueError):s.fit_method(d,c)


def test_decision_tie_is_alert():
    m={'regions':[{'center':0.,'scale':1.} for _ in range(12)],'threshold':3.}
    a=np.array([[0]*11+[3.],[0]*11+[2.9]])
    assert s.counts({'test':a,'validation':a},m,[1,0])=={'tp':1,'fn':0,'fp54':0,'tn54':1,'fp256':1}


def test_full_comparison_even_if_all_missed_and_fit_label_isolation():
    raw=expanded()
    for group,a in zip(('development','calibration'),arrays()):
        for photo,values in zip(raw[group],a):
            for row,x in zip(photo['regions'],values):row['top1']=float(x)
    v=s.comparison.matrix(raw)
    old=s.comparison.fit_method(v['development'],v['calibration']);new=s.fit_method(v['development'],v['calibration'])
    for r in raw['test']+raw['validation']:
        for j,a in enumerate(r['regions']):a['top1']=new['regions'][j]['center']
    v=s.comparison.matrix(raw)
    assert s.fit_method(v['development'],v['calibration'])==new
    result=s.compare(raw,old,new)
    assert not result['passed_accuracy_targets'] and result['counts']['candidate']['tp']==0
    assert len(result['predictions']['candidate']['test'])==109
    assert len(result['predictions']['candidate']['validation'])==256


def test_600_refits_and_baseline_tamper_detection():
    raw=expanded();parent=s.shared.raw_bank.stability(raw,raw)
    out=s.stability(raw,parent['trials'])
    assert sum(len(v) for v in out['trials'].values())==600
    row=out['trials']['both'][2];v=s.comparison.matrix(raw)
    assert row['candidate']['contract']==s.fit_method(v['development'][row['development_indices']],v['calibration'][row['calibration_indices']])
    changed=copy.deepcopy(parent['trials']);changed['both'][0]['candidate']['threshold']+=1
    with pytest.raises(ValueError,match='replay'):s.stability(raw,changed)


def test_plan_guard_completed_resume_and_immutability(tmp_path,monkeypatch):
    raw=expanded();v=s.comparison.matrix(raw);old=s.comparison.fit_method(v['development'],v['calibration'])
    data={'contract.json':old,'evaluation/stability.json':s.shared.raw_bank.stability(raw,raw),
        'evaluation/comparison.json':{'counts':{'candidate':s.comparison.counts(v,old,[r['label'] for r in raw['test']])}}}
    monkeypatch.setattr(s.shared,'checked_input',lambda *args:(data,copy.deepcopy(raw)))
    monkeypatch.setattr(s,'make_plan',lambda *args:{'name':s.NAME,'policy':s.POLICY})
    root=tmp_path/'analysis'
    with pytest.raises(ValueError,match='plan required'):s.run(tmp_path,None,root,'evaluate')
    assert not s.run(tmp_path,None,root,'plan')['evaluation_performed']
    first=s.run(tmp_path,None,root,'evaluate');bundle=tmp_path/'artifacts/handoff'/(s.NAME+'.zip');before=bundle.read_bytes()
    monkeypatch.setattr(s,'stability',lambda *args:pytest.fail('Should reuse completed result'))
    assert s.run(tmp_path,None,root,'evaluate')==first and bundle.read_bytes()==before
    monkeypatch.setattr(s,'make_plan',lambda *args:{'changed':True})
    with pytest.raises(ValueError):s.run(tmp_path,None,root,'evaluate')
    assert bundle.read_bytes()==before
