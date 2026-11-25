"""Locked desktop diagnosis; never changes historical outputs or human labels.

Run from D:/test_cam with ir_eeg_poc/.venv/Scripts/python.exe -m
ir_eeg_poc.tools.run_pfld_fix_20261114 freeze|models|run|benchmark.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

from .synthetic_video_workbench.pfld_reference import prepare_face, eye_ratios

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/pfld_eye_20261113_run01'
OUT = Path(os.environ.get('PFLD_FIX_OUT',str(ROOT / 'outputs/pfld_fix_20261114_run01')))
COMMIT = 'b00750c37deaf5d133933d080d4b7a6421826812'
FOCUS = [('11-1',8502),('2-1',2),('2-1',16997),('4-2',0),('4-2',4146)]
VARIANTS = dict(base=(0,0,1), left=(-.02,0,1), right=(.02,0,1),
                up=(0,-.02,1), down=(0,.02,1), smaller=(0,0,.95), larger=(0,0,1.05))


def fetch():
    """Download only public candidate code/weights, pinned to the selected commit."""
    import urllib.request
    OUT.mkdir(parents=True,exist_ok=True)
    files=['README.md','models/pfld.py','camera.py','test.py','train.py','data/SetPreparation.py',
           'data/Mirror98.txt','dataset/datasets.py','checkpoint/snapshot/checkpoint.pth.tar']
    for name in files:
        path=OUT/'reference'/name;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            url=f'https://raw.githubusercontent.com/polarisZhao/PFLD-pytorch/{COMMIT}/{name}'
            path.write_bytes(urllib.request.urlopen(url,timeout=60).read())
        print('SOURCE',name,sha(path),flush=True)
    write(OUT/'reference/commit.json',dict(repository='https://github.com/polarisZhao/PFLD-pytorch',commit=COMMIT,
        license='test.py header says MIT; no full LICENSE or checkpoint-specific license found.'))


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, data):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()


def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def csvwrite(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def session(p):
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
    return ort.InferenceSession(str(p),sess_options=o,providers=['CPUExecutionProvider'])


def freeze():
    assert not (OUT/'run_config.json').exists(), 'Already locked; do not overwrite.'
    prior=read(OLD/'frame_results.json');bykey={(r['source_id'],r['frame_index']):r for r in prior}
    sources=read(OLD/'sources.json');labels=csvread(OLD/'historical_labels.csv')
    selected={}
    for l in labels:
        key=l['source_id'],int(l['frame_index']);r=bykey[key]
        assert r['historical_pair'] and r['label']==('closed' if l['old_pair_label']=='1' else 'open')
        assert float(l['source_seconds'])==r['source_seconds']
        selected[key]=dict(r,role='focus' if key in FOCUS else 'labelled_control',label_record=l)
    for sid,i in FOCUS:
        assert selected[sid,i]['label']=='closed'
        for j in range(max(0,i-2),i+3):
            key=sid,j
            if key in selected:continue
            if key in bykey:
                r=dict(bykey[key]);box_origin='cached_exact_frame_yunet'
            else:
                anchor=bykey[sid,i]
                r=dict(source_id=sid,frame_index=j,source_seconds=None,capture_seconds=None,
                       pts_ticks=None,time_base=None,label=None,label_origin=None,label_scope=None,
                       face_box_xywh=anchor['face_box_xywh'],shared_yunet=anchor['shared_yunet'],
                       source_sha256=anchor['source_sha256'],subject_id=anchor['subject_id'],visibility='unknown')
                box_origin=f'fixed_focus_box_{sid}_{i}_context_only'
            r.update(role='unlabelled_neighbour',box_origin=box_origin,label_record=None)
            selected[key]=r
    # Existing accepted event is contextual positive evidence, not independent testing.
    for i in (4192,4206,4217,4228,4240):
        r=dict(bykey['4-2',i]);r.update(role='accepted_event_context',label_record=None)
        selected.setdefault(('4-2',i),r)
    # Predeclared downward/turned synthetic controls; no inferred eye/pose labels.
    for sid in ('clip_2f66fa5e07d7','clip_b87436e82d6a'):
        for i in (0,48,96,144,191):
            if (sid,i) in bykey:
                r=dict(bykey[sid,i]);r.update(role='unlabelled_pose_context',label_record=None)
                selected[sid,i]=r
    samples=[]
    for key,r in sorted(selected.items()):
        sid,i=key;s=sources[sid]
        samples.append(dict(source_id=sid,frame_index=i,source_path=s['path'],source_sha256=s['sha256'],
            subject_id=s.get('subject_id'),role=r['role'],label=r.get('label'),label_origin=r.get('label_origin'),
            label_scope=r.get('label_scope'),label_record=r.get('label_record'),visibility=r.get('visibility','unknown'),
            source_seconds=r.get('source_seconds'),capture_seconds=r.get('capture_seconds'),
            pts_ticks=r.get('pts_ticks'),time_base=r.get('time_base'),face_box_xywh=r.get('face_box_xywh'),
            box_origin=r.get('box_origin','cached_exact_frame_yunet'),
            shared_detection_id=r.get('shared_detection_id'),image=f'source/{sid}_{i}.png',
            human_pose=r.get('human_pose','unknown'),human_confirmed_new=False))
    protected=[p for p in OLD.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.md')]
    write(OUT/'protected_hashes.json',{str(p):sha(p) for p in protected})
    write(OUT/'sample_manifest.json',samples)
    write(OUT/'run_config.json',dict(version='pfld_fix_diagnostic_v1',frozen_before_new_predictions=True,
        sample_manifest_sha256=sha(OUT/'sample_manifest.json'),focus=FOCUS,variants=VARIANTS,
        model_trials=1,ear_threshold=None,ear_threshold_trials=0,image_classifier_threshold=.5,
        image_classifier='unchanged historical arm A, matching held-out-person fold, seeds 11/29/47',
        eye_crop='same E4A eye_box/crop; new 98 uses corresponding corners 68/72 then 60/64, all 8 contour points containment',
        runtime=dict(device='CPU',batch=1,ort_intra_threads=2,ort_inter_threads=1,opencv_threads=2),
        selection='48 historical pairs + +/-2 source frames per focus + 5 event frames + 10 pose-context frames. No result-based selection.',
        independent_test=False,independence_reason='Existing historical development samples already inspected; no new untouched labelled closed subjects. Subject 1 stays excluded.',
        context_labels='Neighbours remain unknown except exact existing labels/event; synthetic pose descriptions are selection context, not human pose labels.',
        paid_calls=0,training=False,firmware=False))
    print('FROZEN',len(samples),dict(Counter(r['role'] for r in samples)),flush=True)


def load_candidate():
    p=OUT/'reference/models/pfld.py'
    spec=importlib.util.spec_from_file_location('polaris_pfld_locked',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    checkpoint=torch.load(OUT/'reference/checkpoint/snapshot/checkpoint.pth.tar',map_location='cpu',weights_only=True)
    model=module.PFLDInference()
    model.load_state_dict(checkpoint['pfld_backbone'],strict=True)
    return model.eval(),checkpoint


def models():
    target=OUT/'models';target.mkdir(exist_ok=True)
    assert not (OUT/'model_manifest.json').exists()
    torch.set_num_threads(2)
    model,checkpoint=load_candidate()
    class Wrapper(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x):return self.m(x)[1]
    x=torch.linspace(0,1,3*112*112).reshape(1,3,112,112)
    with torch.inference_mode():
        ref=model(x)[1].numpy()
        if not (target/'pfld98.onnx').exists():
            torch.onnx.export(Wrapper(model).eval(),x,str(target/'pfld98.onnx'),input_names=['input'],output_names=['landmarks'],
                              opset_version=13,dynamo=False)
    s=session(target/'pfld98.onnx');pred=s.run(None,{'input':x.numpy()})[0]
    assert pred.shape==(1,196) and np.max(np.abs(pred-ref))<2e-5
    old=read(OLD/'model_manifest.json')['pfld']
    assert sha(OLD/'models/pfld.onnx')==old['sha256']
    refdir=OUT/'reference'
    write(OUT/'model_manifest.json',dict(old68=dict(old,origin_status='received file; original training provenance unverified',preprocessing='RGB /256; 112x112 NCHW, square 1.1'),
        candidate98=dict(repository='https://github.com/polarisZhao/PFLD-pytorch',commit=COMMIT,
            checkpoint_url=f'https://raw.githubusercontent.com/polarisZhao/PFLD-pytorch/{COMMIT}/checkpoint/snapshot/checkpoint.pth.tar',
            checkpoint_sha256=sha(refdir/'checkpoint/snapshot/checkpoint.pth.tar'),checkpoint_bytes=(refdir/'checkpoint/snapshot/checkpoint.pth.tar').stat().st_size,
            epoch=checkpoint['epoch'],state_dict_match='strict, zero missing/unexpected keys',
            dataset_claim='repository WFLW; exact training sample membership and IR exposure unavailable',
            license_evidence='test.py header says MIT; no full LICENSE file in repository tree; checkpoint-specific grant absent; deployment rights unresolved',
            inputs=['float32',1,3,112,112],outputs=['float32',1,196],preprocessing='OpenCV BGR /255, as camera.py and cv2.imread dataset + ToTensor; square 1.1',
            adaptation='Same cached YuNet box and corrected square padding as old reference; original camera uses MTCNN and has border-clamp defect. No new detector.',
            export=dict(path=str(target/'pfld98.onnx'),sha256=sha(target/'pfld98.onnx'),bytes=(target/'pfld98.onnx').stat().st_size,
                        opset=13,max_abs_test_difference=float(np.max(np.abs(pred-ref))))),
        sources={p.relative_to(refdir).as_posix():sha(p) for p in refdir.rglob('*') if p.is_file() and '__pycache__' not in str(p)},
        schema=dict(index_base=0,eye_contours=[list(range(60,68)),list(range(68,76))],corners=[[60,64],[68,72]],
            upper_lower_pairs=[[[61,67],[62,66],[63,65]],[[69,75],[70,74],[71,73]]],
            native_ratio='sum of three upper/lower Euclidean distances / (3 * corner distance)',
            comparable_6point='68-style interpolation from existing get68psFrom98psWFLW.py; same six-point EAR formula; native 8pt ratio is not directly ranked against 68 EAR',
            evidence=['reference/data/Mirror98.txt',str(OLD/'reference/get68psFrom98psWFLW.py'),'numbered eye overlay visual review'],
            anatomical_laterality='unverified; index groups only'),confidence_output=None))
    print('EXPORTED',float(np.max(np.abs(pred-ref))),flush=True)


def square_crop(bgr,meta,variant='base'):
    dx,dy,scale=VARIANTS[variant];base=meta['size'];size=max(1,round(base*scale))
    ox,oy=meta['square_xyxy'][:2]
    ox=round(ox+base/2+dx*base-size/2);oy=round(oy+base/2+dy*base-size/2)
    ih,iw=bgr.shape[:2];x1,y1,x2,y2=max(0,ox),max(0,oy),min(iw,ox+size),min(ih,oy+size)
    assert x1<x2 and y1<y2
    patch=cv2.copyMakeBorder(bgr[y1:y2,x1:x2],max(0,-oy),max(0,oy+size-ih),max(0,-ox),max(0,ox+size-iw),cv2.BORDER_CONSTANT,value=0)
    assert patch.shape[:2]==(size,size)
    face=cv2.resize(patch,(112,112),interpolation=cv2.INTER_LINEAR)
    return face,dict(size=size,square_xyxy=[ox,oy,ox+size,oy+size],padding_ltrb=[max(0,-ox),max(0,-oy),max(0,ox+size-iw),max(0,oy+size-ih)])


def tensor(face,kind):
    a=cv2.cvtColor(face,cv2.COLOR_BGR2RGB) if kind=='old68' else face
    return np.ascontiguousarray((a.astype(np.float32)/(256. if kind=='old68' else 255.)).transpose(2,0,1)[None])


def common98(points):
    p=np.asarray(points);out=np.zeros((68,2))
    for a,b in ((60,36),(68,42)):
        out[b:b+6]=[p[a],(p[a]+p[a+2])/2,(p[a+2]+p[a+4])/2,p[a+4],(p[a+4]+p[a+6])/2,(p[a]+p[a+6])/2]
    return out


def geometry(points,kind,meta):
    p=np.asarray(points);groups=[list(range(36,42)),list(range(42,48))] if kind=='old68' else [list(range(60,68)),list(range(68,76))]
    native=[];gap=[];width=[];perp=[]
    for idx in groups:
        q=p[idx];b=3 if len(idx)==6 else 4;w=float(np.linalg.norm(q[0]-q[b]))
        pairs=[(1,5),(2,4)] if len(idx)==6 else [(1,7),(2,6),(3,5)]
        diffs=np.array([q[i]-q[j] for i,j in pairs]);g=float(np.linalg.norm(diffs,axis=1).mean())
        n=np.array([-(q[b]-q[0])[1],(q[b]-q[0])[0]])/w
        native.append(g/w);gap.append(g);width.append(w);perp.append(float(np.abs(diffs@n).mean()))
    return dict(native_ratio=native,ear_common6=eye_ratios(p if kind=='old68' else common98(p)),
                gap_source_px=gap,gap_input_px=(np.array(gap)*112/meta['size']).tolist(),
                width_input_px=(np.array(width)*112/meta['size']).tolist(),perpendicular_gap_source_px=perp)


def eye_patches(bgr,points,kind):
    # Preserve E4A's order, interpolation, corner-based center and box width.
    specs=[(42,45,range(42,48)),(36,39,range(36,42))] if kind=='old68' else [(68,72,range(68,76)),(60,64,range(60,68))]
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);boxes=[];patches=[];p=np.asarray(points)
    for a,b,idx in specs:
        w=float(np.linalg.norm(p[a]-p[b]));c=(p[a]+p[b])/2
        if w<2:return None,boxes,'eye_span_below_2px'
        h=max(4,int(np.ceil(w)));x0=int(np.floor(c[0]-h));y0=int(np.floor(c[1]-h/2));box=[x0,y0,x0+2*h,y0+h]
        q=p[list(idx)]
        if x0<0 or y0<0 or box[2]>bgr.shape[1] or box[3]>bgr.shape[0]:return None,boxes,'box_outside_frame'
        if not ((q[:,0]>=x0)&(q[:,0]<box[2])&(q[:,1]>=y0)&(q[:,1]<box[3])).all():return None,boxes,'eye_points_outside_box'
        patches.append(cv2.resize(gray[y0:box[3],x0:box[2]],(32,16),interpolation=cv2.INTER_LINEAR));boxes.append(box)
    return np.asarray(patches),boxes,'ok'


def classifier(models,patches,subject):
    if patches is None or subject is None:return None
    folds={m['fold'] for _,m in models.values() if int(subject) in m['evaluation_subjects']}
    assert len(folds)==1
    fold=folds.pop();scores=[]
    for seed in (11,29,47):
        model,m=models[fold,seed];norm=m['normalizer']
        x=(patches.astype(np.float32)[None]/255-norm['mean'])/norm['std']
        with torch.inference_mode():scores.append(float(torch.softmax(model(torch.from_numpy(x)),dim=1)[0,1]))
    return float(np.mean(scores))


def decode(samples):
    bysource=defaultdict(dict)
    for r in samples:bysource[r['source_id']][r['frame_index']]=r
    sources=read(OLD/'sources.json');evidence=[]
    for sid,wanted in bysource.items():
        source=sources[sid];assert sha(source['path'])==source['sha256']
        times=np.loadtxt(source['time_file'])[:,-1]/1000 if source.get('time_file') else None
        if times is not None:assert sha(source['time_file'])==source['time_file_sha256']
        found=0
        with av.open(source['path']) as video:
            for i,frame in enumerate(video.decode(video=0)):
                if i>max(wanted):break
                if i not in wanted:continue
                r=wanted[i];t=float(frame.pts*frame.time_base);st=float(times[i]) if times is not None else t
                if r['source_seconds'] is not None:assert abs(r['source_seconds']-st)<1e-8
                if r['pts_ticks'] is not None:assert r['pts_ticks']==frame.pts and r['time_base']==str(frame.time_base)
                r.update(source_seconds=st,capture_seconds=t,pts_ticks=frame.pts,time_base=str(frame.time_base))
                bgr=frame.to_ndarray(format='bgr24');p=OUT/r['image'];p.parent.mkdir(exist_ok=True)
                assert cv2.imwrite(str(p),bgr)
                r.update(image_sha256=sha(p),shape=list(bgr.shape))
                found+=1
        assert found==len(wanted)
        evidence.append(dict(source_id=sid,source_sha256=source['sha256'],timestamp_sha256=source.get('time_file_sha256'),frames=found))
        print('DECODED',sid,found,flush=True)
    write(OUT/'decoded_sample_manifest.json',samples);write(OUT/'time_verification.json',evidence)


def run():
    assert not (OUT/'predictions.json').exists(), 'Keep completed evidence immutable.'
    assert sha(OUT/'sample_manifest.json')==read(OUT/'run_config.json')['sample_manifest_sha256']
    cv2.setNumThreads(2);torch.set_num_threads(2)
    samples=read(OUT/'sample_manifest.json')
    if (OUT/'decoded_sample_manifest.json').exists():samples=read(OUT/'decoded_sample_manifest.json')
    else:decode(samples)
    from .run_pfld_eye_20261113 import load_eye_models
    cls=load_eye_models()
    sessions={'old68':session(OLD/'models/pfld.onnx'),'new98':session(OUT/'models/pfld98.onnx')}
    native_model,_=load_candidate()
    prior={(r['source_id'],r['frame_index']):r for r in read(OLD/'frame_results.json')}
    oldcrop={(r['source_id'],r['frame_index']):r for r in read(OLD/'crop_sensitivity.json')['frames']}
    results=[];comparisons=[];repro=[];parity=[];sensitivity=[]
    (OUT/'assets').mkdir(exist_ok=True)
    for r in samples:
        key=r['source_id'],r['frame_index'];bgr=cv2.imread(str(OUT/r['image']));assert bgr is not None
        rec=dict(r,models={});c={k:r[k] for k in ['source_id','frame_index','source_seconds','capture_seconds','role','label','label_origin','label_scope','visibility','box_origin','image']}
        if r['face_box_xywh'] is None:
            for kind in sessions:rec['models'][kind]=dict(status='missing_face');c[kind+'_status']='missing_face';c[kind+'_state']='unknown'
            results.append(rec);comparisons.append(c);continue
        oldtensor,_,meta=prepare_face(bgr,r['face_box_xywh'])
        baseface,basemeta=square_crop(bgr,meta)
        assert np.array_equal(oldtensor,tensor(baseface,'old68'))
        for kind,s in sessions.items():
            vv={}
            for name in VARIANTS:
                t0=time.perf_counter();face,m=square_crop(bgr,meta,name);x=tensor(face,kind);t1=time.perf_counter()
                raw=s.run(None,{s.get_inputs()[0].name:x})[0].reshape(-1,2);t2=time.perf_counter()
                assert raw.shape==((68 if kind=='old68' else 98),2) and np.isfinite(raw).all()
                points=raw.astype(np.float64)*m['size']+np.array(m['square_xyxy'][:2])
                vv[name]=dict(raw_points=raw.tolist(),points=points.tolist(),preprocessing=m,geometry=geometry(points,kind,m),
                              preprocess_ms=1000*(t1-t0),inference_ms=1000*(t2-t1))
                if name=='base':
                    fp=OUT/f'assets/{key[0]}_{key[1]}_{kind}_input.png';cv2.imwrite(str(fp),face)
                    vv[name]['face_input']=fp.relative_to(OUT).as_posix()
                    patches,boxes,reason=eye_patches(bgr,points,kind)
                    score=classifier(cls,patches,r['subject_id']) if r.get('label_record') else None
                    paths=[]
                    if patches is not None:
                        for e,patch in enumerate(patches):
                            p=OUT/f'assets/{key[0]}_{key[1]}_{kind}_eye{e}.png';cv2.imwrite(str(p),patch);paths.append(p.relative_to(OUT).as_posix())
                    vv[name].update(eye_boxes=boxes,eye_images=paths,crop_status=reason,image_classifier_score=score,
                                    image_classifier_state='unknown' if score is None else ('closed' if score>=.5 else 'open'))
                    if kind=='old68' and key in prior and prior[key]['coordinates_status']=='ok':
                        delta=float(np.max(np.abs(points-np.array(prior[key]['points']))))
                        rd=dict(source_id=key[0],frame_index=key[1],max_abs_source_coordinate_difference=delta)
                        if key in oldcrop and score is not None and oldcrop[key]['PFLD_E4A_rule_score'] is not None:
                            rd['classifier_abs_score_difference']=abs(score-oldcrop[key]['PFLD_E4A_rule_score'])
                        repro.append(rd)
                    if kind=='new98':
                        with torch.inference_mode():native=native_model(torch.from_numpy(x))[1].numpy().reshape(98,2)
                        parity.append(dict(source_id=key[0],frame_index=key[1],max_abs_raw_difference=float(np.max(np.abs(native-raw)))))
            base=np.array(vv['base']['points']);indices=list(range(36,48)) if kind=='old68' else list(range(60,76))
            shifts=[float(np.linalg.norm(np.array(v['points'])[indices]-base[indices],axis=1).mean()) for k,v in vv.items() if k!='base']
            ears=[max(v['geometry']['ear_common6']) for v in vv.values()]
            sens=dict(source_id=key[0],frame_index=key[1],model=kind,mean_eye_point_shift_source_px=float(np.mean(shifts)),max_variant_mean_shift_source_px=max(shifts),
                      common_ear_min=min(ears),common_ear_max=max(ears),common_ear_range=max(ears)-min(ears))
            sensitivity.append(sens)
            rec['models'][kind]=dict(status='ok',variants=vv,sensitivity=sens)
            base=vv['base'];c.update({kind+'_status':'ok',kind+'_state':base['image_classifier_state'],kind+'_score':base['image_classifier_score'],
                kind+'_native_ratio':base['geometry']['native_ratio'],kind+'_ear_common6_max':max(base['geometry']['ear_common6']),
                kind+'_gap_input_px':base['geometry']['gap_input_px'],kind+'_width_input_px':base['geometry']['width_input_px'],
                kind+'_sensitivity_ear_range':sens['common_ear_range'],kind+'_preprocess_ms':base['preprocess_ms'],kind+'_inference_ms':base['inference_ms']})
        results.append(rec);comparisons.append(c)
        print('PREDICTED',*key,flush=True)
    write(OUT/'predictions.json',results);csvwrite(OUT/'comparison.csv',comparisons);csvwrite(OUT/'box_sensitivity.csv',sensitivity)
    write(OUT/'baseline_reproduction.json',dict(frames=repro,max_coordinate_difference=max(x['max_abs_source_coordinate_difference'] for x in repro),
        max_classifier_score_difference=max(x.get('classifier_abs_score_difference',0) for x in repro),
        pass_coordinate_tolerance_px=.001,pass_score_tolerance=1e-5))
    write(OUT/'pytorch_onnx_parity.json',dict(frames=parity,max_raw_difference=max(x['max_abs_raw_difference'] for x in parity)))
    assert max(x['max_abs_source_coordinate_difference'] for x in repro)<.001, 'Baseline not reproduced; investigate before conclusions.'
    assert max(x['max_abs_raw_difference'] for x in parity)<2e-5
    metrics=[]
    for kind in sessions:
        labelled=[r for r in comparisons if r['label'] in ('open','closed') and r['role'] in ('focus','labelled_control')]
        closed=[r for r in labelled if r['label']=='closed'];opened=[r for r in labelled if r['label']=='open']
        metrics.append(dict(model=kind,branch='fixed image classifier, PFLD-derived E4A crops',threshold=.5,
            labelled=len(labelled),closed_total=len(closed),closed_correct=sum(r[kind+'_state']=='closed' for r in closed),
            open_total=len(opened),open_false_closed=sum(r[kind+'_state']=='closed' for r in opened),
            missing=sum(r[kind+'_state']=='unknown' for r in labelled),closed_missing=sum(r[kind+'_state']=='unknown' for r in closed),
            open_missing=sum(r[kind+'_state']=='unknown' for r in opened)))
    write(OUT/'metrics.json',dict(image_classifier=metrics,ear_binary_metrics=None,ear_reason='No threshold fitted: only 5 known closed focus frames, no independent threshold/evaluation closed groups.',
        all_samples=len(samples),unlabelled=sum(r.get('label_record') is None and r.get('label') is None for r in samples),
        accepted_event_frames=sum(r['role']=='accepted_event_context' and r.get('label')=='closed' for r in samples),
        all_image_missing={k:sum(r['models'][k]['status']!='ok' for r in results) for k in sessions},independent_validation=False))
    print('METRICS',metrics,flush=True)


def memory_info():
    # Windows GetProcessMemoryInfo: process working set and its lifetime peak.
    import ctypes
    from ctypes import wintypes
    class PMC(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    c=PMC();c.cb=ctypes.sizeof(c)
    get=ctypes.windll.kernel32.GetCurrentProcess;get.restype=wintypes.HANDLE
    info=ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
    info.restype=wintypes.BOOL
    assert info(get(),ctypes.byref(c),c.cb)
    return dict(working_set_bytes=c.WorkingSetSize,peak_working_set_bytes=c.PeakWorkingSetSize)


def supplement():
    from .run_pfld_eye_20261113 import load_eye_models
    models=load_eye_models();output=[]
    for r in read(OUT/'predictions.json'):
        if r['role']!='accepted_event_context' or r['label']!='closed':continue
        im=cv2.imread(str(OUT/r['image']))
        item={k:r[k] for k in ['source_id','frame_index','label','label_scope','source_seconds']}
        for kind in ('old68','new98'):
            patches,_,reason=eye_patches(im,r['models'][kind]['variants']['base']['points'],kind)
            score=classifier(models,patches,r['subject_id'])
            item[kind]=dict(score=score,state='unknown' if score is None else ('closed' if score>=.5 else 'open'),crop_status=reason)
        output.append(item)
    write(OUT/'accepted_event_supplement.json',dict(scope='Two sampled frames from one previously accepted positive event, same person as focus; no independent temporal validation or reviewed negatives.',frames=output))


def benchmark(kind):
    # Each kind runs in a fresh process to avoid attributing the other session's memory.
    cv2.setNumThreads(2);torch.set_num_threads(2)
    before=memory_info();s=session(OLD/'models/pfld.onnx' if kind=='old68' else OUT/'models/pfld98.onnx');after=memory_info()
    rows=[r for r in read(OUT/'decoded_sample_manifest.json') if r['face_box_xywh'] is not None]
    # Preload only 12 fixed images; disk/video decoding is outside this face-stage benchmark.
    rows=rows[:12];images=[cv2.imread(str(OUT/r['image'])) for r in rows]
    prep=[];infer=[];total=[]
    def one(j):
        r=rows[j];im=images[j];t0=time.perf_counter()
        # prepare_face does redundant RGB/256 conversion for new98; avoid it in the timed path.
        x,y,w,h=map(float,r['face_box_xywh']);x1,y1,x2,y2=(np.array([x,y,x+w-1,y+h-1])+.5).astype(np.int32)
        ww,hh=x2-x1+1,y2-y1+1;size=int(max(ww,hh)*1.1);ox=int(x1+ww//2-size//2);oy=int(y1+hh//2-size//2)
        face,_=square_crop(im,dict(size=size,square_xyxy=[ox,oy,ox+size,oy+size]));inp=tensor(face,kind);t1=time.perf_counter()
        s.run(None,{s.get_inputs()[0].name:inp});t2=time.perf_counter()
        return 1000*(t1-t0),1000*(t2-t1),1000*(t2-t0)
    for j in range(24):one(j%len(rows))
    for j in range(120):
        a,b,c=one(j%len(rows));prep.append(a);infer.append(b);total.append(c)
    def stats(v):return dict(median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95)),n=len(v))
    result=dict(model=kind,preparation=stats(prep),inference=stats(infer),face_stage_total=stats(total),
        memory_before=before,memory_after_session=after,memory_after_measurement=memory_info(),
        memory_scope='fresh process working set including Python, torch import, ORT, OpenCV, 12 source images; lifetime peak is not model-only allocation',
        warmups=24,iterations=120,sample_ids=[[r['source_id'],r['frame_index']] for r in rows],
        environment=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),onnxruntime=ort.__version__,opencv=cv2.__version__,torch=torch.__version__),
        includes='face square crop + resize + color + normalization + model inference',
        excludes='camera, video decode, YuNet, classifier, rendering; not end-to-end; no ESP/target-board measurement')
    write(OUT/f'benchmark_{kind}.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fetch','freeze','models','run','benchmark','supplement']);p.add_argument('--kind',choices=['old68','new98'])
    a=p.parse_args()
    if a.phase=='benchmark':benchmark(a.kind)
    else:globals()[a.phase]()


if __name__=='__main__':main()
