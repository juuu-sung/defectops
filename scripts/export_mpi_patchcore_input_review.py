"""Export three frozen normal cases from saved maps. CPU only; no inference."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts import diagnose_mpi_patchcore_input_sensitivity as parent
from scripts.export_mpi_patchcore_scaling_review import checked_png, write_bundle

fit = parent.fit
NAME = 'mpi-patchcore-input-map-review-v1'
INPUT_SHA = '0c5cba5f3fb96ee9a176c56caf8bfc8e4569054834c79eb7148c020293cd5fb5'
PLAN_SHA = '046917a0319e154fdd3a4a2e4cf00d57e8e367046a3bac3fc32bcb22cd0434f5'
CASES = [('0367', 'up4'), ('1186', 'down4'), ('1484', 'down4')]
SOURCES = ['scripts/export_mpi_patchcore_input_review.py',
           'scripts/run_mpi_patchcore_input_map_review.ps1',
           'tests/test_mpi_patchcore_input_map_review.py',
           'docs/mpi-patchcore-input-map-review-v1.md']


def prepare(project, path):
    data = parent.bank.development.evidence.checked_bundle(path, INPUT_SHA)
    plan = data['plan.json']
    if fit.digest(plan) != PLAN_SHA or data['result.json']['status'] != 'normal_input_sensitivity_completed':
        raise ValueError('Reviewed sensitivity execution differs')
    for n,h in plan['sources_lf_sha256'].items():
        if hashlib.sha256((project/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != h:
            raise ValueError('Frozen sensitivity source changed: '+n)
    if parent.summarize(data['photos.json']) != data['summary.json']:
        raise ValueError('Sensitivity summary differs')
    selected = []
    for pid, name in CASES:
        matches = [(i,p) for i,p in enumerate(plan['selected']) if p['photo_id']==pid and p['group']=='development']
        if len(matches)!=1: raise ValueError('Expected one frozen development normal')
        i, photo = matches[0]
        if photo['label']!=0 or any(r['member']!=f"extracted/{r['region']}/train/good/{pid}.png" for r in photo['regions']):
            raise ValueError('Normal-only membership changed')
        record = data['photos.json'][i]
        k = next(j for j,v in enumerate(parent.VARIANTS) if v['name']==name)
        if record['key']!=photo['key'] or record['variants'][0]['alert'] or not record['variants'][k]['alert']:
            raise ValueError('Frozen new-alert case differs')
        selected.append((i,photo,record,k))
    identity = {'name':NAME, 'input_sha256':INPUT_SHA, 'parent_plan_sha256':PLAN_SHA,
        'cases':CASES, 'sources_lf_sha256':{n:hashlib.sha256((project/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in SOURCES},
        'model_inference_calls':0, 'training_updates':0, 'threshold_changed':False,
        'test_images_decoded':0, 'automatic_pass_allowed':False,
        'display':'raw distance 0..maximum across both conditions and all12 regions per photo; not per-panel normalization',
        'limits':'post-hoc visual interpretation only; no candidate selection, no boundary exclusion policy'}
    return data,selected,identity


def validate_maps(maps, record, contract):
    if maps.shape!=(9,12,256,256) or maps.dtype!=np.float32 or not np.isfinite(maps).all() or np.any(maps<0):
        raise ValueError('Invalid saved sensitivity maps')
    for k,v in enumerate(record['variants']):
        scores=[]
        for j,t in enumerate(v['tiles']):
            m=maps[k,j]
            top=float(np.mean(np.partition(m.ravel().astype(np.float64),-656)[-656:]))
            ids=np.argsort(m.ravel(),kind='stable')[-656:];y,x=np.divmod(ids,256)
            outer=float(1-np.mean((x>=32)&(x<224)&(y>=32)&(y<224)))
            width=contract['regions'][j]['scale']
            aligned=parent.align(m,parent.VARIANTS[k])
            mae=float(np.mean(np.abs(aligned-maps[0,j,32:-32,32:-32]))/width)
            signed=float(np.mean(aligned-maps[0,j,32:-32,32:-32])/width)
            for calculated,saved in [(top,t['top1']),(outer,t['top656_outer32_fraction']),
                                      (mae,t['interior_map_mae_widths']),(signed,t['interior_map_mean_delta_widths'])]:
                if not np.isclose(calculated,saved,rtol=0,atol=1e-5):
                    raise ValueError('Saved map/statistic mismatch')
            scores.append((top-contract['regions'][j]['center'])/width)
        j=int(np.argmax(scores))
        if (abs(scores[j]-v['score'])>1e-5 or j!=v['winning_index'] or
                v['alert']!=bool(scores[j]>=contract['threshold'])):
            raise ValueError('Saved map/photo decision mismatch')


def heat(values, maximum):
    x=np.clip(values/max(maximum,1e-12),0,1)
    stops=np.array([[20,30,100],[25,150,205],[255,225,50],[220,35,20]],float)
    rgb=np.stack([np.interp(x,np.linspace(0,1,4),stops[:,c]) for c in range(3)],axis=-1)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def signed_heat(values, maximum):
    x=np.clip(values/max(maximum,1e-12),-1,1)[...,None]
    colors=np.where(x>=0,np.array([210,35,25]),np.array([30,85,215]))
    return Image.fromarray(np.rint(255*(1-np.abs(x))+colors*np.abs(x)).astype(np.uint8))


def overlay(rgb, values, maximum):
    return Image.blend(Image.fromarray(rgb),heat(values,maximum),.45)


def top_panel(values):
    ids=np.argsort(values.ravel(),kind='stable')[-656:]
    pixels=np.zeros((256*256,3),np.uint8);pixels[ids]=[255,100,30]
    return Image.fromarray(pixels.reshape(256,256,3))


def guides(image, variant=None):
    image=image.copy();draw=ImageDraw.Draw(image)
    draw.rectangle((32,32,223,223),outline=(255,255,0),width=2)
    if variant:
        dx,dy=variant['dx'],variant['dy']
        if dx>0:box=(0,0,dx-1,255)
        elif dx<0:box=(256+dx,0,255,255)
        elif dy>0:box=(0,0,255,dy-1)
        else:box=(0,256+dy,255,255)
        draw.rectangle(box,outline=(0,255,255),width=1)
    return image


def cards(pid, rgb, changed, maps, record, k, contract):
    before,after=record['variants'][0],record['variants'][k]
    j=after['winning_index'];variant=parent.VARIANTS[k]
    pair=maps[[0,k]];vmax=float(pair.max())
    font=ImageFont.load_default(size=16)
    small=ImageFont.load_default(size=13)
    focus=Image.new('RGB',(1120,1100),'white');draw=ImageDraw.Draw(focus)
    draw.text((16,12),f"NORMAL {pid} | {variant['name']} | fixed region: {fit.REGIONS[j]}",fill='black',font=font)
    draw.text((16,36),f"Photo score {before['score']:.6f} -> {after['score']:.6f} | threshold {contract['threshold']:.6f}",fill='black',font=font)
    draw.text((16,60),f"Winner {before['winning_region']} -> {after['winning_region']} | raw map scale 0 .. {vmax:.3f}",fill='black',font=small)
    for r,(pixels,values,label) in enumerate([(rgb[j],pair[0,j],'ORIGINAL'),(changed[j],pair[1,j],'SHIFTED')]):
        panels=[Image.fromarray(pixels),heat(values,vmax),overlay(pixels,values,vmax),top_panel(values)]
        for c,(im,title) in enumerate(zip(panels,['RGB','raw anomaly map','overlay alpha .45','top656 pixels (not GT)'])):
            x=16+c*276;y=108+r*294
            draw.text((x,y-22),label+' '+title,fill='black',font=small)
            focus.paste(guides(im,variant if r else None),(x,y))
    original=pair[0,j,32:-32,32:-32]
    aligned=parent.align(pair[1,j],variant)
    delta=aligned-original;dmax=float(np.max(np.abs(delta)))
    for c,(im,title) in enumerate([(heat(original,vmax),'original common interior'),(heat(aligned,vmax),'shifted interior realigned'),(signed_heat(delta,dmax),'signed change blue(-) red(+)')]):
        x=16+c*276
        draw.text((x,677),title,fill='black',font=small)
        focus.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,700))
    t=after['tiles'][j]
    for n,line in enumerate([f"Interior delta range +/-{dmax:.3f}",f"Interior MAE/width {t['interior_map_mae_widths']:.4f}",f"Top656 outer32 {100*t['top656_outer32_fraction']:.1f}%",'No model/threshold changes','Synthetic tile shift only','Not a defect ground truth']):
        draw.text((844,712+n*25),line,fill='black',font=small)
    draw.text((16,978),'Yellow: native outer32 boundary. Bottom row: realigned common interior.',fill='black',font=font)
    draw.text((16,1003),'Cyan: reflected fill strip, 4 pixels. The outer32 band is NOT the same as this strip.',fill='black',font=small)
    gradient=np.tile(np.linspace(0,vmax,512),(16,1));focus.paste(heat(gradient,vmax),(16,1034))
    draw.text((16,1055),f'Raw map legend: 0 (blue) -> {vmax:.3f} (red). Shared across this photo, not other photos.',fill='black',font=small)
    overview=Image.new('RGB',(816,770),'white');draw=ImageDraw.Draw(overview)
    draw.text((12,10),f'{pid} | 12 regions | left original / right {variant["name"]}',fill='black',font=font)
    draw.text((12,35),f'Common raw map scale 0 .. {vmax:.3f}. Yellow line = outer32 boundary.',fill='black',font=small)
    for n,region in enumerate(fit.REGIONS):
        x=12+(n%3)*268;y=90+(n//3)*166
        draw.text((x,y-22),region,fill='black',font=small)
        for side,pixels in enumerate((rgb[n],changed[n])):
            im=guides(overlay(pixels,pair[side,n],vmax),variant if side else None)
            overview.paste(im.resize((128,128)),(x+side*128,y))
    return focus,overview,{'raw_map_range':[0.,vmax],'interior_signed_delta_range':[-dmax,dmax]}


def run(project, path, archive_path):
    data,selected,identity=prepare(project,path)
    plan=data['plan.json'];sig=fit.digest(identity)
    if fit.sha256_file(archive_path)!=plan['archive_sha256']:raise ValueError('Source archive changed')
    root=project/'artifacts/analyses'/NAME
    source=project/'artifacts/analyses'/parent.NAME
    with fit.locked_run(root),zipfile.ZipFile(archive_path) as archive:
        if len(archive.namelist())!=len(set(archive.namelist())):raise ValueError('Duplicate archive entries')
        payload={'plan.json':fit.canonical(identity)};entries=[]
        for i,photo,record,k in selected:
            phase=f'photo-{i:03d}'
            receipt=fit.read_phase(source,phase,PLAN_SHA,['summary.json','maps.npy'])
            if receipt!=data['receipts.json'][phase] or json.loads((source/phase/'summary.json').read_bytes())!=record:
                raise ValueError('Saved photo receipt or summary differs')
            maps=np.load(source/phase/'maps.npy',allow_pickle=False)
            validate_maps(maps,record,plan['contract'])
            rgb=[];changed=[];prefix=photo['photo_id']
            for j,row in enumerate(photo['regions']):
                raw=checked_png(archive,row)
                with Image.open(io.BytesIO(raw)) as image:pixels=np.asarray(image).copy()
                shifted,_=parent.transform(pixels,parent.VARIANTS[k])
                if hashlib.sha256(shifted.tobytes()).hexdigest()!=record['variants'][k]['tiles'][j]['input_rgb_sha256']:
                    raise ValueError('Reconstructed shifted pixels differ')
                rgb.append(pixels);changed.append(shifted)
                payload[f'{prefix}/original/{j:02d}.png']=raw
                b=io.BytesIO();Image.fromarray(shifted).save(b,format='PNG');payload[f'{prefix}/shifted/{j:02d}.png']=b.getvalue()
            focus,overview,scale=cards(prefix,rgb,changed,maps,record,k,plan['contract'])
            for name,image in [('focus',focus),('overview',overview)]:
                b=io.BytesIO();image.save(b,format='PNG');payload[f'{prefix}/{name}.png']=b.getvalue()
            b=io.BytesIO();np.save(b,maps[[0,k]],allow_pickle=False);payload[f'{prefix}/maps.npy']=b.getvalue()
            entries.append({'key':photo['key'],'variant':parent.VARIANTS[k], 'regions':photo['regions'],
                            'record':record,'source_receipt':receipt,'display':scale})
            print(f'Exported {prefix}: original and {parent.VARIANTS[k]["name"]},12 regions; no inference',flush=True)
        payload['review.json']=fit.canonical({'status':'saved_normal_maps_exported_no_inference',
            'execution_sha256':sig,'identity':identity,'contract':plan['contract'],'cases':entries,
            'rights':'Private project review only. Do not publish source images or masks.'})
        if not (root/'review').exists():
            with fit.phase_stage(root,'review') as stage:
                for n,raw in payload.items():
                    target=stage/n;target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open('xb') as f:f.write(raw)
                fit.seal_phase(stage,'review',sig,{},list(payload))
        receipt=fit.read_phase(root,'review',sig,list(payload))
        if receipt['files']!={n:hashlib.sha256(raw).hexdigest() for n,raw in payload.items()}:
            raise ValueError('Existing visual export differs; preserve outputs')
        out=project/'artifacts/handoff'/(NAME+'.zip');write_bundle(out,payload)
        return {'status':'saved_normal_maps_exported_no_inference','cases':len(selected),'source_normal_tiles':12*len(selected),
                'model_inference_calls':0,'output':str(out),'local_cards':str(root/'review')}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT)
    ap.add_argument('--input',type=Path)
    ap.add_argument('--archive',type=Path,required=True)
    args=ap.parse_args(argv);project=args.project.resolve()
    try:
        print(json.dumps(run(project,args.input or project/'artifacts/handoff'/f'{parent.NAME}.zip',args.archive),indent=2));return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}. Preserve originals and saved maps; no inference or retraining.',file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
