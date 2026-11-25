"""Manual-coordinate, person-separated IR eye-crop localization experiment.

python -m ir_eeg_poc.tools.eye_crop_localizer_20261115 freeze|prepare|train|evaluate|benchmark
Never trains the eye-state classifier or changes historical labels.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch import nn

from . import run_pfld_eye_20261113 as legacy
from .run_pfld_fix_20261114 import classifier

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT/'outputs/crop_adapter_20261115_run01'
OUT=Path(os.environ.get('EYE_CROP_LOCALIZER_OUT',str(ROOT/'outputs/eye_crop_localizer_20261115_run01')))
WIDTH,HEIGHT=80,48
EYES=[(1,(42,45),False),(0,(39,36),True)]  # image-right then image-left, canonical inner->outer


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(n,x):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def eye_patch(gray,face,eye,points=None,jitter=None):
    """Image and target share the same invertible affine, including W-1 mirroring."""
    p=np.asarray(face,dtype=float)[4:14].reshape(5,2);d=float(np.linalg.norm(p[1]-p[0]))
    if not np.isfinite(p).all() or d<4:raise ValueError('invalid_face_eye_distance')
    index,group,flip=EYES[eye]
    dx,dy,scale,angle=(0.,0.,1.,0.) if jitter is None else jitter
    roll=math.atan2(p[1,1]-p[0,1],p[1,0]-p[0,0]);theta=roll+angle
    rotation=np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
    center=p[index]+rotation.T@np.array([dx*d,dy*d])
    a=np.diag([WIDTH/(1.25*d*scale),HEIGHT/(.75*d*scale)])@rotation
    m=np.eye(3);m[:2,:2]=a;m[:2,2]=np.array([(WIDTH-1)/2,(HEIGHT-1)/2])-a@center
    if flip:m=np.array([[-1,0,WIDTH-1],[0,1,0],[0,0,1]],dtype=float)@m
    patch=cv2.warpAffine(gray,m[:2],(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    patch=cv2.equalizeHist(patch)
    target=None
    if points is not None:
        corners=np.asarray(points,dtype=float)[list(group)]
        q=(np.c_[corners,np.ones(2)]@m.T)[:,:2]
        target=(q-np.array([(WIDTH-1)/2,(HEIGHT-1)/2]))/np.array([WIDTH,HEIGHT])
    return patch,target,np.linalg.inv(m)


def decode_corners(normalized,inverse):
    q=np.asarray(normalized,dtype=float).reshape(2,2)*[WIDTH,HEIGHT]+[(WIDTH-1)/2,(HEIGHT-1)/2]
    return (np.c_[q,np.ones(2)]@np.asarray(inverse).T)[:,:2]


def make_box(corners):
    p=np.asarray(corners,dtype=float);span=float(np.linalg.norm(p[1]-p[0]));center=p.mean(axis=0)
    h=max(4,int(np.ceil(span)));x=int(np.floor(center[0]-h));y=int(np.floor(center[1]-h/2))
    return [x,y,x+2*h,y+h],span


def pair_crops(gray,corners,face):
    p=np.asarray(face)[4:14].reshape(5,2);d=np.linalg.norm(p[1]-p[0]);boxes=[];patches=[]
    for q in corners:
        if not np.isfinite(q).all():return None,boxes,'nonfinite_prediction'
        box,span=make_box(q);boxes.append(box);x0,y0,x1,y1=box
        if span<2 or not .10<=span/d<=.90:return None,boxes,'span_outside_fixed_bounds'
        if x0<0 or y0<0 or x1>gray.shape[1] or y1>gray.shape[0]:return None,boxes,'box_outside_frame'
        patches.append(cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR))
    return np.asarray(patches),boxes,'ok'


class EyeCropNet(nn.Module):
    def __init__(self,mean):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,8,3,2,1),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),
            nn.Conv2d(16,24,3,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(24*6*10,64),nn.ReLU(),nn.Dropout(.1))
        self.head=nn.Linear(64,4);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32).reshape(4))
    def forward(self,x):return self.head(self.features(x))+self.mean


def freeze():
    OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'protocol.json').exists(),'Use a fresh output directory.'
    protocol=dict(task='Localize two eye-crop regions from IR appearance, using manual corner coordinates. Not eyelid contour or categorical state training.',
        fit_people=[5,6,7,8,9,12,13,14],selection_people=[3,10],evaluation_people=[2,4,11],excluded_people=[1],
        expected_manual_counts=dict(fit=397,selection=103,evaluation=159),
        detector='Unchanged YuNet,640x360,.90score,.30NMS,exactly1face. Reuse exact cached detections for159 evaluation frames and81 historical/context frames.',
        labels='DROZY annotations-manual only: corners42,45 on image-right,39,36 on image-left. No automatic landmark training targets or eye-state labels.',
        inputs='Per eye80x48, width1.25*YuNet intereye distance,height.75*distance; rotate global eye line horizontal,mirror image-left W-1; equalizeHist then[-1,1].',
        architecture='Shared EyeCropNet: Conv8/16/24,stride2,flatten,FC64,dropout.1,FC4; predict inner/outer corner normalized patch coordinates as residual to training-only mean.',
        baseline='Person-balanced mean manual corner coordinates in exactly the same canonical patch; no appearance learning.',
        seeds=[11,29,47],updates=2000,batch_frames=16,eyes_per_batch=32,optimizer='AdamW',learning_rate=.0003,weight_decay=.0001,
        loss='SmoothL1 beta.03 in normalized patch coordinates; gradient norm clipped1.',
        augmentation='Training only: translations+-0.08 intereye distance,scale0.9..1.1,rotation+-5degrees; same affine on labels; brightness gain.8..1.2,bias+-.08,Gaussian noise sigma.02 after normalization.',
        sampling='Uniform fit person,uniform valid frame within person; both eyes per draw.',
        checkpoint_selection='Evaluate source-pixel mean corner error at0 and every100updates,average equally across selection people3,10; keep lowest. All3seeds averaged; no best-seed selection.',
        downstream='Unchanged original A EyePair models,old subject-disjoint folds,seeds11/29/47,threshold.5; source-gray E4A ceil/floor32x16 linear crop. No classifier retraining.',
        missing='Retain all source frames and denominators. No face stays missing; no reference/dlib fallback.',
        geometry_metrics='4 predicted eye corners per frame vs manual labels: corner error,midpoint error,absolute span error,crop IoU. Not comparable to prior12-lid-point error.',
        end_to_end='Same48 historical manual eye-pair state frames,plus81 total with33 context-only. Compare CNN ensemble,manual-mean baseline,old PFLD/YuNet/ELG/dlib and offline E4A reference.',
        success='On same valid159coordinate frames reduce mean corner error vs manual-mean baseline; on48state frames improve over old YuNet1/5 closed without raising false alarms4/43 or missing6/48. Report comparison to ELG3/5,3/43,7/48 even if worse.',
        independence='159and48evaluation sets were already viewed in earlier work; diagnostic only. Never use their metrics for checkpoint/hyperparameter selection. No extra trials after seeing results.')
    save('protocol.json',protocol)
    samples=[];protected={}
    for person in range(2,15):
        folder=ROOT/f'data/DROZY/annotations-manual/{person}'
        p=folder/'annot-s2.txt';t=folder/'annot-timestamps.txt';pts=np.loadtxt(p).reshape(-1,68,2);times=np.loadtxt(t).astype(int);assert len(pts)==len(times)
        protected[str(p)]=sha(p);protected[str(t)]=sha(t)
        split='fit' if person in protocol['fit_people'] else 'selection' if person in protocol['selection_people'] else 'evaluation'
        for j,(points,stamp) in enumerate(zip(pts,times)):
            samples.append(dict(id=f'manual_{person}_{j}',subject_id=person,split=split,source_id=f'{person}-{stamp[0]}',
                manual_index=j,manual_timestamp=stamp[1:].tolist(),manual_points=points.tolist(),label_scope='manual_coordinates_only_no_eye_state'))
    assert dict(Counter(r['split'] for r in samples))==protocol['expected_manual_counts']
    save('manual_inventory.json',samples)
    for folder in [PREV,PREV/'dlib68',PREV/'dlib68/classifier_adaptation',ROOT/'outputs/elg_eye_20261115_run01',ROOT/'outputs/pfld_fix_20261114_run01']:
        for p in folder.iterdir():
            if p.is_file() and p.suffix in ['.json','.csv','.md','.html']:protected[str(p)]=sha(p)
    for m in read(legacy.OUT/'model_manifest.json')['historical_eye_models']:
        if m['arm']=='A':protected[m['source']]=sha(m['source']);assert protected[m['source']]==m['sha256']
    protected[str(legacy.DETECTOR)]=sha(legacy.DETECTOR)
    save('protected_before.json',protected)
    save('frozen_inputs.json',{n:sha(OUT/n) for n in ['protocol.json','manual_inventory.json']})
    print('FROZEN',dict(Counter(r['split'] for r in samples)),flush=True)


def prepare():
    assert not (OUT/'samples.json').exists()
    inventory=read(OUT/'manual_inventory.json');detector=legacy.detector();rows=[];provenance=[]
    old_manual={(r['source_id'],r['manual_index']):r for r in read(PREV/'dlib68/manual_samples.json')}
    old_faces={(r['source_id'],r['frame_index']):r for r in read(PREV/'dlib68/manual_pfld68_baseline.json')}
    for sid in sorted({r['source_id'] for r in inventory}):
        requested=[dict(r) for r in inventory if r['source_id']==sid]
        video=ROOT/f'data/DROZY/videos_i8/{sid}.mp4';tp=ROOT/f'data/DROZY/timestamps/{sid}.txt'
        if not video.exists() or not tp.exists():
            for r in requested:r.update(status='missing_source_video_or_timestamps',face=None);rows.append(r)
            print('MISSING SOURCE',sid,len(requested),flush=True);continue
        times=np.loadtxt(tp);mapping={tuple(map(int,t[:7])):i for i,t in enumerate(times)};assert len(mapping)==len(times)
        with av.open(str(video)) as container:
            stream=container.streams.video[0];assert stream.frames==len(times)
            tick=1/(stream.average_rate*stream.time_base);assert tick.denominator==1
            for r in requested:
                idx=mapping.get(tuple(r['manual_timestamp']))
                if idx is None:r.update(status='no_exact_timestamp',face=None);rows.append(r);continue
                r.update(frame_index=idx,source_seconds=float(times[idx,-1]/1000),pts_ticks=idx*int(tick),time_base=str(stream.time_base),
                    image=f'source/{sid}_{idx}.png')
                dest=OUT/r['image'];dest.parent.mkdir(exist_ok=True)
                if r['split']=='evaluation':
                    old=old_manual[sid,r['manual_index']];assert old['frame_index']==idx
                    assert old['manual_points']==r['manual_points'];assert sha(PREV/old['image'])==old['image_sha256']
                    shutil.copyfile(PREV/old['image'],dest);bgr=cv2.imread(str(dest))
                    cached=old_faces[sid,idx];face=cached['face'];count=cached['face_count'];origin='cached_exact_earlier_YuNet'
                else:
                    container.seek(r['pts_ticks'],stream=stream,backward=True)
                    f=next(f for f in container.decode(stream) if f.pts>=r['pts_ticks']);assert f.pts==r['pts_ticks']
                    bgr=f.to_ndarray(format='bgr24');assert cv2.imwrite(str(dest),bgr)
                    face,count=legacy.detect(detector,bgr)
                    face=face.tolist() if face is not None else None;origin='fresh_same_YuNet_contract'
                assert bgr.shape==(424,512,3)
                r.update(image_sha256=sha(dest),face=face,face_count=count,detection_origin=origin,status='ok' if face is not None else 'not_exactly_one_face')
                if face is not None:
                    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                    for e in range(2):eye_patch(gray,face,e,r['manual_points'])
                rows.append(r)
        provenance.append(dict(source_id=sid,video=str(video),video_sha256=sha(video),timestamps=str(tp),timestamps_sha256=sha(tp),frames=len(times)))
        save('preparation_progress.json',dict(last_source=sid,frames=len(rows),counts=dict(Counter(r['status'] for r in rows))))
        print('PREPARED',sid,len(requested),dict(Counter(r['status'] for r in rows if r['source_id']==sid)),flush=True)
    rows.sort(key=lambda r:(r['subject_id'],r['manual_index']))
    pixels=[];targets=[];inverses=[]
    for r in rows:
        if r['status']=='ok':
            gray=cv2.imread(str(OUT/r['image']),cv2.IMREAD_GRAYSCALE);items=[eye_patch(gray,r['face'],e,r['manual_points']) for e in range(2)]
            pixels.append([a[0] for a in items]);targets.append([a[1] for a in items]);inverses.append([a[2] for a in items])
        else:
            pixels.append(np.zeros((2,HEIGHT,WIDTH),dtype=np.uint8));targets.append(np.zeros((2,2,2)));inverses.append(np.tile(np.eye(3),(2,1,1)))
    np.save(OUT/'base_pairs_uint8.npy',np.asarray(pixels,dtype=np.uint8));np.save(OUT/'targets_patch_xy.npy',np.asarray(targets));np.save(OUT/'patch_to_source.npy',np.asarray(inverses))
    save('samples.json',rows);save('source_provenance.json',provenance)
    save('preparation_summary.json',dict(total=len(rows),by_split={s:dict(Counter(r['status'] for r in rows if r['split']==s)) for s in ['fit','selection','evaluation']},
        eye_state_labels_created=0,person1_included=False,approximate_time_matches=0))
    save('data_hashes.json',{n:sha(OUT/n) for n in ['samples.json','base_pairs_uint8.npy','targets_patch_xy.npy','patch_to_source.npy','source_provenance.json']})


def to_source_batch(pred,inverse):
    p=np.asarray(pred).reshape(-1,2,2,2);result=np.zeros_like(p,dtype=float)
    for j in range(len(p)):
        for e in range(2):result[j,e]=decode_corners(p[j,e],inverse[j,e])
    return result


def predict_array(model,pixels,batch=128):
    output=[];model.eval()
    flat=pixels.reshape(-1,HEIGHT,WIDTH)
    with torch.inference_mode():
        for start in range(0,len(flat),batch):
            x=torch.from_numpy(flat[start:start+batch].astype(np.float32)[:,None]/127.5-1)
            output.append(model(x).numpy())
    return np.concatenate(output).reshape(-1,2,2,2)


def train():
    assert not (OUT/'training_complete.json').exists()
    protocol=read(OUT/'protocol.json');rows=read(OUT/'samples.json');torch.set_num_threads(2);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    indices={s:np.array([i for i,r in enumerate(rows) if r['split']==s and r['status']=='ok']) for s in ['fit','selection','evaluation']}
    assert len(indices['fit'])>100 and len(indices['selection'])>30
    target=np.load(OUT/'targets_patch_xy.npy');inverse=np.load(OUT/'patch_to_source.npy');pixels=np.load(OUT/'base_pairs_uint8.npy',mmap_mode='r')
    people=protocol['fit_people'];groups={p:[i for i in indices['fit'] if rows[i]['subject_id']==p] for p in people};assert all(groups.values())
    mean=np.mean([target[groups[p]].mean(axis=(0,1)) for p in people],axis=0).reshape(4)
    save('manual_mean_baseline.json',dict(mean_patch_corners=mean.tolist(),fit_people=people,scope='training manual corners only,person balanced'))
    gray={i:cv2.imread(str(OUT/rows[i]['image']),cv2.IMREAD_GRAYSCALE) for i in indices['fit']}
    val=indices['selection'];val_pixels=np.array(pixels[val]);val_inverse=inverse[val]
    val_truth=np.array([[np.asarray(rows[i]['manual_points'])[list(group)] for _,group,_ in EYES] for i in val])
    def selection_metric(pred):
        errors=np.linalg.norm(to_source_batch(pred,val_inverse)-val_truth,axis=-1).mean(axis=(1,2))
        return float(np.mean([errors[[j for j,i in enumerate(val) if rows[i]['subject_id']==p]].mean() for p in protocol['selection_people']]))
    all_history=[];infos=[];(OUT/'models').mkdir(exist_ok=True)
    for seed in protocol['seeds']:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);model=EyeCropNet(mean)
        optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['learning_rate'],weight_decay=protocol['weight_decay'])
        best=selection_metric(predict_array(model,val_pixels));best_step=0;t=time.perf_counter();history=[dict(seed=seed,update=0,selection_corner_error_px=best)]
        checkpoint=OUT/f'models/seed{seed}.pt'
        def snapshot(step,score):
            torch.save(dict(state_dict=model.state_dict(),mean=mean.tolist(),seed=seed,step=step,selection_corner_error_px=score,
                protocol_sha256=sha(OUT/'protocol.json'),data_sha256=sha(OUT/'samples.json')),checkpoint)
        snapshot(0,best)
        for step in range(1,protocol['updates']+1):
            x=[];y=[]
            for person in rng.choice(people,protocol['batch_frames'],replace=True):
                i=int(rng.choice(groups[int(person)]));r=rows[i]
                for e in range(2):
                    jitter=(rng.uniform(-.08,.08),rng.uniform(-.08,.08),rng.uniform(.9,1.1),rng.uniform(-math.pi/36,math.pi/36))
                    patch,label,_=eye_patch(gray[i],r['face'],e,r['manual_points'],jitter)
                    v=patch.astype(np.float32)/127.5-1
                    v=np.clip(v*rng.uniform(.8,1.2)+rng.uniform(-.08,.08)+rng.normal(0,.02,v.shape),-1,1).astype(np.float32)
                    x.append(v);y.append(label.reshape(4))
            model.train();optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.smooth_l1_loss(model(torch.from_numpy(np.asarray(x)[:,None])),torch.from_numpy(np.asarray(y,dtype=np.float32)),beta=.03)
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            if step%100==0:
                metric=selection_metric(predict_array(model,val_pixels));history.append(dict(seed=seed,update=step,selection_corner_error_px=metric,training_loss=float(loss.detach())))
                if metric<best:best=metric;best_step=step;snapshot(step,best)
                save(f'training_history_seed{seed}.json',history)
                print('TRAIN',seed,step,'selection_px',round(metric,4),'best',round(best,4),'at',best_step,flush=True)
        info=dict(seed=seed,selected_update=best_step,selected_selection_corner_error_px=best,seconds=time.perf_counter()-t,
            parameters=sum(p.numel() for p in model.parameters()),checkpoint=str(checkpoint.relative_to(OUT)),checkpoint_sha256=sha(checkpoint),
            fit_people=people,selection_people=protocol['selection_people'],fit_frames=len(indices['fit']),selection_frames=len(val))
        infos.append(info);all_history+=history;save('training_progress.json',infos)
    save('training_complete.json',dict(models=infos,history=all_history,mean_baseline_selection_corner_error_px=all_history[0]['selection_corner_error_px'],
        no_evaluation_images_used=True,no_eye_state_labels_used=True,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version()))
    save('models_locked_before_evaluation.json',dict(protocol_sha256=sha(OUT/'protocol.json'),models={r['checkpoint']:r['checkpoint_sha256'] for r in infos},baseline_sha256=sha(OUT/'manual_mean_baseline.json')))


def load_models():
    lock=read(OUT/'models_locked_before_evaluation.json');assert sha(OUT/'protocol.json')==lock['protocol_sha256'];models=[]
    torch.set_num_threads(2)
    for p,h in lock['models'].items():
        assert sha(OUT/p)==h;c=torch.load(OUT/p,map_location='cpu',weights_only=False);m=EyeCropNet(c['mean']);m.load_state_dict(c['state_dict']);m.eval();models.append(m)
    return models


def iou(a,b):
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]);inter=max(0,x1-x0)*max(0,y1-y0)
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def geometry_record(corners,truth):
    center=np.linalg.norm(corners.mean(axis=1)-truth.mean(axis=1),axis=1)
    span=np.linalg.norm(corners[:,1]-corners[:,0],axis=1);gt_span=np.linalg.norm(truth[:,1]-truth[:,0],axis=1)
    return dict(corner_error_px=float(np.linalg.norm(corners-truth,axis=-1).mean()),center_error_px=float(center.mean()),span_abs_error_px=float(abs(span-gt_span).mean()),
        crop_iou=float(np.mean([iou(make_box(p)[0],make_box(q)[0]) for p,q in zip(corners,truth)])),
        corners=corners.tolist(),reference_corners=truth.tolist())


def summarize_geometry(rows,split,arm):
    selected=[r for r in rows if r['split']==split and r['arm']==arm];valid=[r for r in selected if r['geometry'] is not None]
    result=dict(total=len(selected),valid=len(valid),missing=len(selected)-len(valid))
    for key in ['corner_error_px','center_error_px','span_abs_error_px','crop_iou']:
        values=[r['geometry'][key] for r in valid];result[key]=dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95)))
    return result


def state_metrics(rows,score_key):
    c=[r for r in rows if r['label']=='closed'];o=[r for r in rows if r['label']=='open']
    return dict(frames=len(rows),closed_total=len(c),closed_correct=sum(r.get(score_key) is not None and r[score_key]>=.5 for r in c),
        closed_missing=sum(r.get(score_key) is None for r in c),open_total=len(o),open_false_alarm=sum(r.get(score_key) is not None and r[score_key]>=.5 for r in o),
        open_missing=sum(r.get(score_key) is None for r in o))


def evaluate():
    assert not (OUT/'evaluation_complete.json').exists()
    models=load_models();rows=read(OUT/'samples.json');pixels=np.load(OUT/'base_pairs_uint8.npy');inverse=np.load(OUT/'patch_to_source.npy')
    pred=[predict_array(m,pixels) for m in models];ensemble=np.mean(pred,axis=0)
    mean=np.asarray(read(OUT/'manual_mean_baseline.json')['mean_patch_corners']).reshape(2,2)
    const=np.broadcast_to(mean,ensemble.shape);geometry=[]
    for arm,values in [('manual_mean',const),('cnn_ensemble',ensemble)]+[(f'cnn_seed{s}',p) for s,p in zip([11,29,47],pred)]:
        source=to_source_batch(values,inverse)
        for i,r in enumerate(rows):
            truth=np.array([np.asarray(r['manual_points'])[list(g)] for _,g,_ in EYES])
            geometry.append(dict(id=r['id'],source_id=r['source_id'],frame_index=r.get('frame_index'),subject_id=r['subject_id'],split=r['split'],arm=arm,status=r['status'],
                geometry=geometry_record(source[i],truth) if r['status']=='ok' else None))
    old_pfld={(r['source_id'],r['frame_index']):r for r in read(PREV/'dlib68/manual_pfld68_baseline.json')}
    old_dlib={(r['source_id'],r['frame_index']):r for r in read(PREV/'dlib68/comparison.json') if r['kind']=='manual_coordinates'}
    for r in rows:
        if r['split']!='evaluation':continue
        key=r['source_id'],r['frame_index'];truth=np.array([np.asarray(r['manual_points'])[list(g)] for _,g,_ in EYES])
        for arm,previous in [('PFLD68_YuNet',old_pfld[key]),('dlib68_HOG',old_dlib[key])]:
            p=previous['points'];corners=np.array([np.asarray(p)[list(g)] for _,g,_ in EYES]) if p is not None else None
            geometry.append(dict(id=r['id'],source_id=key[0],frame_index=key[1],subject_id=r['subject_id'],split='evaluation',arm=arm,
                status='ok' if p is not None else 'missing_face',geometry=geometry_record(corners,truth) if p is not None else None))
    save('manual_geometry_predictions.json',geometry)
    gm={s:{arm:summarize_geometry(geometry,s,arm) for arm in ['manual_mean','cnn_ensemble','cnn_seed11','cnn_seed29','cnn_seed47']} for s in ['fit','selection','evaluation']}
    for arm in ['PFLD68_YuNet','dlib68_HOG']:gm['evaluation'][arm]=summarize_geometry(geometry,'evaluation',arm)
    common={r['id'] for r in rows if r['split']=='evaluation' and r['status']=='ok'}
    gm['evaluation_common_yunet_frames']={arm:summarize_geometry([r for r in geometry if r['id'] in common],'evaluation',arm) for arm in ['manual_mean','cnn_ensemble','PFLD68_YuNet','dlib68_HOG']}
    save('manual_geometry_metrics.json',gm)
    old=read(PREV/'comparison.json');eye_models=legacy.load_eye_models();results=[]
    for r0 in old:
        r={k:v for k,v in r0.items() if k not in ['manual_points']};source=PREV/r['image'];assert sha(source)==r['image_sha256']
        dest=OUT/f'historical_source/{r["source_id"]}_{r["frame_index"]}.png';dest.parent.mkdir(exist_ok=True);shutil.copyfile(source,dest)
        r['image']=str(dest.relative_to(OUT));bgr=cv2.imread(str(dest));gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);face=r['face']
        r['localizer']={}
        if face is None:
            for arm in ['manual_mean','cnn_ensemble']:r['localizer'][arm]=dict(score=None,status='missing_face',corners=None,boxes=[])
        else:
            items=[eye_patch(gray,face,e) for e in range(2)];px=np.asarray([a[0] for a in items])[None];inv=np.asarray([a[2] for a in items])[None]
            pr=np.mean([predict_array(m,px) for m in models],axis=0);cn=np.broadcast_to(mean,pr.shape)
            for arm,prediction in [('manual_mean',cn),('cnn_ensemble',pr)]:
                corners=to_source_batch(prediction,inv)[0];patches,boxes,status=pair_crops(gray,corners,face)
                score=classifier(eye_models,patches,r['subject_id']);r['localizer'][arm]=dict(score=score,status=status,corners=corners.tolist(),boxes=boxes)
                if patches is not None:
                    p=OUT/f'crops/{r["source_id"]}_{r["frame_index"]}_{arm}.png';p.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(p),np.concatenate(patches,axis=1))
        results.append(r)
    save('state_predictions.json',results)
    hist=[r for r in results if r['historical_exact_label']];state={}
    for scope,rs in [('historical_48',hist),('focus_people_24',[r for r in hist if int(r['subject_id']) in [2,4,11]])]:
        state[scope]={arm:state_metrics([dict(r,score=r['localizer'][arm]['score']) for r in rs],'score') for arm in ['manual_mean','cnn_ensemble']}
    save('state_metrics.json',state)
    save('evaluation_complete.json',dict(geometry_file_sha256=sha(OUT/'manual_geometry_metrics.json'),state_file_sha256=sha(OUT/'state_metrics.json'),evaluation_persons=[2,4,11],
        historical48_note='Only24frames from2,4,11 are person-separated from localizer fitting/selection. Remaining24 belong to fit people; report as diagnostic,not independent.',
        no_new_eye_state_labels=True,classifier_unchanged=True))
    print('GEOMETRY EVALUATION',json.dumps(gm['evaluation'],ensure_ascii=False),flush=True)
    print('STATE',json.dumps(state,ensure_ascii=False),flush=True)


def benchmark():
    models=load_models();r=next(r for r in read(OUT/'state_predictions.json') if r['role']=='focus');bgr=cv2.imread(str(OUT/r['image']));gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    for _ in range(10):
        px=np.asarray([eye_patch(gray,r['face'],e)[0] for e in range(2)])[None]
        for m in models:predict_array(m,px)
    times=[]
    for _ in range(100):
        t=time.perf_counter();items=[eye_patch(gray,r['face'],e) for e in range(2)];px=np.asarray([x[0] for x in items])[None]
        y=np.mean([predict_array(m,px) for m in models],axis=0);p=to_source_batch(y,np.asarray([x[2] for x in items])[None])[0];pair_crops(gray,p,r['face'])
        times.append((time.perf_counter()-t)*1000)
    save('benchmark.json',dict(warmups=10,repetitions=100,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
        model_parameters_each=sum(p.numel() for p in models[0].parameters()),checkpoint_bytes=[(OUT/f'models/seed{s}.pt').stat().st_size for s in [11,29,47]],
        scope='Prepare2eyes,3-model ensemble,decode corners,crop classifier inputs. Excludes YuNet,video decode,eye-state classifier and camera. Desktop CPU2threads,not board benchmark.'))


def export():
    import onnx
    import onnxruntime as ort
    assert not (OUT/'eye_crop_ensemble.onnx').exists()
    models=load_models()
    class Ensemble(nn.Module):
        def __init__(self):super().__init__();self.members=nn.ModuleList(models)
        def forward(self,x):return torch.stack([m(x) for m in self.members],dim=0).mean(dim=0)
    wrapper=Ensemble().eval();example=torch.zeros(2,1,HEIGHT,WIDTH)
    path=OUT/'eye_crop_ensemble.onnx'
    torch.onnx.export(wrapper,example,str(path),input_names=['eye_images'],output_names=['corner_xy_normalized'],
        opset_version=13,dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    pixels=np.load(OUT/'base_pairs_uint8.npy');rows=read(OUT/'samples.json');inverse=np.load(OUT/'patch_to_source.npy');max_delta=0.;max_source=0.;compared=0
    for i,r in enumerate(rows):
        if r['status']!='ok':continue
        x=pixels[i].astype(np.float32)[:,None]/127.5-1
        with torch.inference_mode():reference=wrapper(torch.from_numpy(x)).numpy()
        output=session.run(None,{'eye_images':x})[0];delta=float(abs(output-reference).max());max_delta=max(max_delta,delta)
        a=to_source_batch(output.reshape(1,2,2,2),inverse[i:i+1]);b=to_source_batch(reference.reshape(1,2,2,2),inverse[i:i+1]);max_source=max(max_source,float(abs(a-b).max()));compared+=1
    assert max_delta<1e-5 and max_source<.001
    state=read(OUT/'state_predictions.json');different_boxes=[];historical_max=0.
    for r in state:
        if r['face'] is None:continue
        gray=cv2.cvtColor(cv2.imread(str(OUT/r['image'])),cv2.COLOR_BGR2GRAY)
        items=[eye_patch(gray,r['face'],e) for e in range(2)];x=np.asarray([a[0] for a in items]).astype(np.float32)[:,None]/127.5-1
        output=session.run(None,{'eye_images':x})[0];corners=to_source_batch(output.reshape(1,2,2,2),np.asarray([a[2] for a in items])[None])[0]
        _,boxes,status=pair_crops(gray,corners,r['face']);previous=r['localizer']['cnn_ensemble']
        historical_max=max(historical_max,float(abs(corners-np.asarray(previous['corners'])).max()))
        if boxes!=previous['boxes'] or status!=previous['status']:different_boxes.append(dict(source_id=r['source_id'],frame_index=r['frame_index']))
    assert not different_boxes
    save('onnx_export.json',dict(path=path.name,sha256=sha(path),bytes=path.stat().st_size,opset=13,onnx=onnx.__version__,onnxruntime=ort.__version__,
        input_name='eye_images',input_shape=[2,1,HEIGHT,WIDTH],input_dtype='float32',input_preprocessing='Same canonical affine and equalizeHist as eye_patch;pixel/127.5-1.',
        output_name='corner_xy_normalized',output_shape=[2,4],output_order='image-right eye then image-left,each inner_x,inner_y,outer_x,outer_y in normalized canonical patch coordinates.',
        output_decode='xy* [80,48]+[39.5,23.5],then patch_to_source affine; image-left mirroring already in affine.',
        compared_manual_frames=compared,max_normalized_coordinate_error=max_delta,max_source_coordinate_error_px=max_source,
        historical_or_context_max_source_error_px=historical_max,historical_or_context_crop_box_changes=different_boxes,
        models_locked_sha256=sha(OUT/'models_locked_before_evaluation.json'),no_classifier_inside=True))
    print('EXPORTED ONNX',path.stat().st_size,'bytes; max source error',max_source,'px; crop changes',len(different_boxes),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','prepare','train','evaluate','benchmark','export']);a=p.parse_args();globals()[a.stage]()
