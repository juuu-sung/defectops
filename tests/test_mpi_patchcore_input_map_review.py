import copy
import hashlib
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from scripts import export_mpi_patchcore_input_review as a


def fixture():
    maps=np.ones((9,12,256,256),np.float32)
    maps[:,:,0:32,:]=3.
    contract={'threshold':4.,'regions':[{'center':0.,'scale':2.} for _ in range(12)]}
    variants=[]
    for k,v in enumerate(a.parent.VARIANTS):
        tiles=[]
        for j in range(12):
            m=maps[k,j];idx=np.argsort(m.ravel(),kind='stable')[-656:];y,x=np.divmod(idx,256)
            diff=a.parent.align(m,v)-maps[0,j,32:-32,32:-32]
            tiles.append({'region':a.fit.REGIONS[j],'top1':3.,
                'top656_outer32_fraction':float(1-np.mean((x>=32)&(x<224)&(y>=32)&(y<224))),
                'interior_map_mae_widths':float(np.mean(abs(diff))/2),
                'interior_map_mean_delta_widths':float(np.mean(diff)/2)})
        variants.append({'name':v['name'],'tiles':tiles,'score':1.5,'winning_index':0,
                         'winning_region':a.fit.REGIONS[0],'alert':False})
    return maps,{'key':'development/0367','photo_id':'0367','variants':variants},contract


def test_saved_statistics_and_decision_recompute():
    maps,record,contract=fixture();a.validate_maps(maps,record,contract)


@pytest.mark.parametrize('kind',['shape','dtype','nan','negative','top1','outer','mae','signed','score','winner','alert'])
def test_saved_map_or_statistic_changes_are_rejected(kind):
    maps,record,contract=fixture()
    if kind=='shape':maps=maps[:2]
    elif kind=='dtype':maps=maps.astype(np.float64)
    elif kind=='nan':maps[0,0,0,0]=np.nan
    elif kind=='negative':maps[0,0,0,0]=-1
    elif kind in ('score','alert'):record['variants'][0][kind]=100
    elif kind=='winner':record['variants'][0]['winning_index']=1
    else:
        key={'top1':'top1','outer':'top656_outer32_fraction','mae':'interior_map_mae_widths','signed':'interior_map_mean_delta_widths'}[kind]
        record['variants'][0]['tiles'][0][key]+=1
    with pytest.raises(ValueError):a.validate_maps(maps,record,contract)


def test_colors_shared_range_top656_and_guides():
    x=np.full((256,256),2.,np.float32)
    np.testing.assert_array_equal(np.asarray(a.heat(x,4.))[0,0],np.asarray(a.heat(np.array([[2.]],np.float32),4.))[0,0])
    assert np.count_nonzero(np.asarray(a.top_panel(x)).any(axis=2))==656
    g=np.asarray(a.guides(Image.new('RGB',(256,256)),a.parent.VARIANTS[-1]))
    assert tuple(g[0,10])==(0,255,255) and tuple(g[32,32])==(255,255,0)
    delta=np.asarray(a.signed_heat(np.array([[-1.,0.,1.]]),1.))
    assert (delta[0,1]==255).all() and delta[0,0,2]>delta[0,0,0] and delta[0,2,0]>delta[0,2,2]


def test_render_layout(tmp_path):
    maps,record,contract=fixture()
    rgb=[np.full((256,256,3),120,np.uint8) for _ in range(12)]
    focus,overview,display=a.cards('0367',rgb,rgb,maps,record,7,contract)
    assert focus.size==(1120,1100) and overview.size==(816,770)
    assert display['raw_map_range']==[0.,3.]
    focus.save(tmp_path/'focus.png')


def test_export_roundtrip_cpu_only_and_tamper(tmp_path,monkeypatch):
    maps,record,contract=fixture();rows=[];pixels=np.full((256,256,3),120,np.uint8)
    b=io.BytesIO();Image.fromarray(pixels).save(b,format='PNG');raw=b.getvalue()
    for region in a.fit.REGIONS:rows.append({'region':region,'photo_id':'0367',
        'member':f'extracted/{region}/train/good/0367.png','member_sha256':hashlib.sha256(raw).hexdigest(),
        'decoded_rgb_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()})
    for v in record['variants']:
        for t in v['tiles']:t['input_rgb_sha256']=hashlib.sha256(pixels.tobytes()).hexdigest()
    photo={'key':'development/0367','photo_id':'0367','group':'development','label':0,'regions':rows}
    source=tmp_path/'artifacts/analyses'/a.parent.NAME;source.mkdir(parents=True)
    with a.fit.phase_stage(source,'photo-000') as stage:
        np.save(stage/'maps.npy',maps,allow_pickle=False);a.fit.write_json(stage/'summary.json',record)
        receipt=a.fit.seal_phase(stage,'photo-000',a.PLAN_SHA,{'key':record['key']},['summary.json','maps.npy'])
    archive=tmp_path/'source.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for row in rows:z.writestr(row['member'],raw)
    data={'plan.json':{'archive_sha256':a.fit.sha256_file(archive),'contract':contract},'receipts.json':{'photo-000':receipt}}
    monkeypatch.setattr(a,'prepare',lambda *args:(data,[(0,photo,record,7)],{'frozen':'test'}))
    monkeypatch.setattr(a.parent,'Runtime',lambda *args:pytest.fail('No model/GPU construction'))
    result=a.run(tmp_path,None,archive)
    output=tmp_path/'artifacts/handoff'/f'{a.NAME}.zip';sha=a.fit.sha256_file(output)
    assert result['model_inference_calls']==0
    assert a.run(tmp_path,None,archive)==result and a.fit.sha256_file(output)==sha
    with zipfile.ZipFile(output) as z:
        assert '0367/focus.png' in z.namelist()
        pairs=np.load(io.BytesIO(z.read('0367/maps.npy')),allow_pickle=False)
        assert pairs.shape==(2,12,256,256)
        for name,h in json.loads(z.read('handoff-manifest.json')).items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    (source/'photo-000/summary.json').write_bytes(b'changed')
    with pytest.raises(ValueError):a.run(tmp_path,None,archive)


def test_cli_argument_mapping(monkeypatch,tmp_path):
    seen=[];monkeypatch.setattr(a,'run',lambda *args:seen.append(args) or {'ok':True})
    assert a.main(['--project',str(tmp_path),'--input','input.zip','--archive','original.zip'])==0
    assert seen[0][1].name=='input.zip' and seen[0][2].name=='original.zip'
