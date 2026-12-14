"""CPU checks only; fake-runtime tests do not establish CUDA or model sensitivity."""
import copy
import hashlib
import json
import zipfile

import numpy as np
import pytest

from scripts import diagnose_mpi_patchcore_input_sensitivity as a


def source():
    def photo(i,g):
        pid=f'{i:04d}'
        return {'key':g+'/'+pid,'photo_id':pid,'label':0,'regions':[
            {'photo_id':pid,'region':r,'member':f'extracted/{r}/train/good/{pid}.png',
             'decoded_rgb_sha256':f'{i}-{r}','member_sha256':'unused'} for r in a.fit.REGIONS]}
    train=[photo(i,'training') for i in range(256)]
    return {'training':{'photo_ids':[r['photo_id'] for r in train],
                        'rows':[x for r in train for x in r['regions']]},
            'cohorts':{'development':[photo(i,'development') for i in range(256,512)]}}


def test_selection_is_normal_only_hash_ranked_and_disjoint():
    p=source();chosen=a.select(p)
    assert len(chosen)==32 and len({x['photo_id'] for x in chosen})==32
    for g in ('training','development'):
        ids=[x['photo_id'] for x in chosen if x['group']==g]
        candidates=p['training']['photo_ids'] if g=='training' else [x['photo_id'] for x in p['cohorts'][g]]
        expected=sorted(candidates,key=lambda pid:hashlib.sha256((a.NAME+'\0'+g+'\0'+pid).encode()).hexdigest())[:16]
        assert ids==expected
    p['cohorts']['test']=[{'label':1,'score':1e10}]
    assert a.select(p)==chosen


def test_added_development_keeps_its_original_key():
    p=source()
    for photo in p['cohorts']['development'][128:]:
        photo['key']='development-added/'+photo['photo_id']
    chosen=a.select(p)
    assert any(x['key'].startswith('development-added/') and x['group']=='development' for x in chosen)
    p['cohorts']['development'].reverse()
    assert a.select(p)==chosen


@pytest.mark.parametrize('kind',['label','member','rgb','id','region'])
def test_selection_rejects_invalid_normals(kind):
    p=source();x=p['cohorts']['development'][0]
    if kind=='label':x['label']=1
    if kind=='member':x['regions'][0]['member']='test/defect.png'
    if kind=='rgb':x['regions'][0]['decoded_rgb_sha256']=p['training']['rows'][0]['decoded_rgb_sha256']
    if kind=='id':x['photo_id']='0000'
    if kind=='region':x['regions'].reverse()
    with pytest.raises(ValueError):a.select(p)


@pytest.mark.parametrize('v',a.VARIANTS)
def test_transform_identity_clipping_and_geometric_inverse(v):
    x=np.random.default_rng(42).integers(0,256,(256,256,3),dtype=np.uint8)
    before=x.copy();y,clip=a.transform(x,v)
    np.testing.assert_array_equal(x,before)
    expected=np.clip(np.rint(x.astype(float)*v['gain']),0,255).astype(np.uint8)
    np.testing.assert_array_equal(a.align(y,v),expected[32:-32,32:-32])
    assert clip==np.mean(x.astype(float)*v['gain']>255)
    if v['name']=='identity':np.testing.assert_array_equal(x,y)


def test_no_unregistered_transform():
    with pytest.raises(ValueError):a.transform(np.zeros((256,256,3),np.uint8),{'name':'tune','gain':1.3,'dx':0,'dy':0})


def trace(value=0.):
    return (float(value),np.full((256,256),value,np.float32),
            np.broadcast_to(np.float32(value),(4096,768)),np.full(4096,value,np.float32))


def test_repeat_guards_and_finite_validation():
    assert max(a.repeat_check(trace(),trace()).values())==0
    with pytest.raises(ValueError,match='repeat'):a.repeat_check(trace(),trace(.001))
    with pytest.raises(ValueError):a.repeat_check(trace(),trace(float('nan')))
    with pytest.raises(ValueError):a.repeat_check(trace(),trace(-1))


def test_metrics_zero_identity_and_known_feature_change():
    base=trace(1.);changed=trace(2.);rep={k:0. for k in ('native','map','feature','distance')}
    m=a.tile_metrics(base,base,a.VARIANTS[0],2.,rep)
    assert m['feature_aligned_mean_l2']==m['interior_map_mae_widths']==0
    m=a.tile_metrics(base,changed,a.VARIANTS[1],2.,rep)
    assert m['top1']==2. and m['interior_map_mae_widths']==.5
    assert m['distance_aligned_mean_delta']==1.
    assert m['feature_aligned_mean_l2']==pytest.approx(np.sqrt(768),rel=1e-5)


def record(group,i,flag=False):
    variants=[]
    for j,v in enumerate(a.VARIANTS):
        variants.append({'name':v['name'],'score':2.+(1. if flag and j else 0.),
            'alert':bool(flag and j),'winning_region':a.fit.REGIONS[0],'winning_index':0,
            'tiles':[{'top1':1.,'interior_map_mae_widths':.5,'feature_drift_over_repeat':20.} for _ in range(12)]})
    return {'key':f'{group}/{i:04d}','group':group,'photo_id':f'{i:04d}','variants':variants}


def test_descriptive_gate_uses_development_not_training_and_all_conditions():
    rows=[record(g,i,g=='training' or i<3) for g in a.POLICY['groups'] for i in range(16)]
    assert not a.summarize(rows)['development_signal_observed']
    rows[-13]=record('development',3,True)
    s=a.summarize(rows)
    assert s['development_signal_observed']
    assert not s['operational_cause_confirmed'] and not s['automatic_candidate_authorized']
    assert len(s['by_group']['development'])==8
    with pytest.raises(ValueError):a.summarize(rows[:-1])


def test_completed_photo_resume_and_manifest_tamper(tmp_path,monkeypatch):
    from tests.test_mpi_patchcore_scaling import Monitor
    project=tmp_path;photos=[{'key':'training/0001','group':'training','photo_id':'0001','regions':[]}]
    policy=copy.deepcopy(a.POLICY);policy['groups']={'training':1,'development':1}
    monkeypatch.setattr(a,'POLICY',policy)
    photos.append({'key':'development/0002','group':'development','photo_id':'0002','regions':[]})
    modelroot=project/'artifacts'/a.bank.NAME
    modelroot.mkdir(parents=True)
    with a.fit.phase_stage(modelroot,'model') as stage:
        (stage/'model.pt').write_bytes(b'fake');a.fit.write_json(stage/'context.json',{})
        receipt=a.fit.seal_phase(stage,'model',a.PARENT_SHA,{},['model.pt','context.json'])
    archive=project/'a.zip'
    with zipfile.ZipFile(archive,'w'):pass
    plan={'selected':photos,'checkpoint_sha256':a.fit.sha256_file(modelroot/'model/model.pt'),
          'archive_sha256':a.fit.sha256_file(archive),'environment':{},'config':{},'context':{},'contract':{}}
    data={'model-receipt.json':receipt,'normal-scores.json':{'development':[
        {'key':'development/0002','regions':[{'top1':1.} for _ in range(12)]}]}}
    monkeypatch.setattr(a,'prepare',lambda *args:(data,plan))
    monkeypatch.setattr(a.engine,'environment',lambda:{})
    monkeypatch.setattr(a.engine,'Monitor',Monitor)
    called=[]
    class Fake:
        def __init__(self,*args):pass
        def load(self,*args):pass
        def release(self):pass
    stop=[True]
    def measure(photo,*args):
        called.append(photo['key'])
        if photo['group']=='development' and stop[0]:raise KeyboardInterrupt()
        return record(photo['group'],int(photo['photo_id'])),np.zeros((9,12,256,256),np.float32)
    monkeypatch.setattr(a,'measure_photo',measure)
    with pytest.raises(KeyboardInterrupt):a.run(project,None,archive,runtime_factory=Fake)
    stop[0]=False
    result=a.run(project,None,archive,runtime_factory=Fake)
    assert called.count('training/0001')==1 and called.count('development/0002')==2
    output=project/'artifacts/handoff'/f'{a.NAME}.zip';sha=a.fit.sha256_file(output)
    assert a.run(project,None,archive,runtime_factory=lambda *x:pytest.fail('No new inference'))==result
    assert a.fit.sha256_file(output)==sha
    root=project/'artifacts/analyses'/a.NAME
    (root/'photo-000/summary.json').write_bytes(b'changed')
    with pytest.raises(ValueError):a.run(project,None,archive,runtime_factory=Fake)


def test_main_passes_explicit_arguments(monkeypatch,tmp_path):
    received=[]
    monkeypatch.setattr(a,'run',lambda *args:received.append(args) or {'ok':True})
    assert a.main(['--project',str(tmp_path),'--input','x.zip','--plan-only'])==0
    assert received[0][0]==tmp_path and received[0][1].name=='x.zip' and received[0][3]


def test_whole_photo_measures_all_regions_and_variants_without_fitting(monkeypatch):
    from PIL import Image
    photo=source()['cohorts']['development'][0] | {'group':'development'}
    calls=[]
    class Fake:
        def predict(self,image):
            calls.append('plain');v=float(np.asarray(image).mean()/100)
            return v,np.full((256,256),v,np.float32)
        def trace(self,image):
            calls.append('trace');return trace(float(np.asarray(image).mean()/100))
    monkeypatch.setattr(a.fit,'checked_image',lambda *x:Image.fromarray(np.full((256,256,3),100,np.uint8)))
    method={'threshold':1.025,'regions':[{'center':0.,'scale':1.} for _ in range(12)]}
    row,maps=a.measure_photo(photo,None,Fake(),method,lambda:None)
    assert calls.count('plain')==12 and calls.count('trace')==216
    assert maps.shape==(9,12,256,256)
    assert [x['name'] for x in row['variants']]==[x['name'] for x in a.VARIANTS]
    assert row['variants'][0]['score']==1. and not row['variants'][0]['alert']
    assert row['variants'][3]['score']==pytest.approx(1.05)
    assert row['variants'][3]['alert']
    assert all(len(x['tiles'])==12 for x in row['variants'])
