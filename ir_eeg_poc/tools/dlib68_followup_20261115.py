"""Pretrained dlib68 follow-up and exact-time manual coordinate audit.

prepare/evaluate use main environment; infer uses .venv_elg (dlib installed).
"""
import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PARENT=Path(os.environ.get('CROP_ADAPTER_OUT',str(ROOT/'outputs/crop_adapter_20261115_run01')))
OUT=PARENT/'dlib68'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(n,x):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def prepare():
    import av
    assert not (OUT/'manual_samples.json').exists()
    manual=[];unmatched=[];provenance=[]
    for person in [2,4,11]:
        folder=ROOT/f'data/DROZY/annotations-manual/{person}'
        pts=np.loadtxt(folder/'annot-s2.txt').reshape(-1,68,2)
        ts=np.loadtxt(folder/'annot-timestamps.txt').astype(int)
        assert len(pts)==len(ts)
        for session in sorted(set(ts[:,0])):
            sid=f'{person}-{session}';vp=ROOT/f'data/DROZY/videos_i8/{sid}.mp4';tp=ROOT/f'data/DROZY/timestamps/{sid}.txt'
            times=np.loadtxt(tp);mapping={tuple(map(int,row[:7])):i for i,row in enumerate(times)}
            assert len(mapping)==len(times)
            with av.open(str(vp)) as c:
                stream=c.streams.video[0];tick=1/(stream.average_rate*stream.time_base);assert tick.denominator==1
                for j in np.flatnonzero(ts[:,0]==session):
                    key=tuple(map(int,ts[j,1:]));i=mapping.get(key)
                    if i is None:
                        unmatched.append(dict(subject_id=person,manual_index=int(j),source_id=sid,manual_timestamp=list(key),reason='no_exact_timestamp_match'));continue
                    target=i*int(tick);c.seek(target,stream=stream,backward=True)
                    f=next(f for f in c.decode(stream) if f.pts>=target);assert f.pts==target
                    bgr=f.to_ndarray(format='bgr24');assert bgr.shape==(424,512,3)
                    p=OUT/f'manual_source/{sid}_{i}.png';p.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(p),bgr)
                    manual.append(dict(source_id=sid,subject_id=person,frame_index=i,manual_index=int(j),manual_timestamp=list(key),
                        source_seconds=float(times[i,-1]/1000),capture_seconds=float(f.pts*f.time_base),pts_ticks=f.pts,time_base=str(f.time_base),
                        image=str(p.relative_to(PARENT)),image_sha256=sha(p),manual_points=pts[j].tolist(),
                        label=None,label_scope='manual_coordinates_only_no_eye_state',coordinate_system='source 512x424 pixels; x column,y row',
                        nir16_reference=str(folder/f'nir/{j}.png')))
            provenance.append(dict(source_id=sid,video=str(vp),video_sha256=sha(vp),timestamps=str(tp),timestamps_sha256=sha(tp),
                manual_annotation=str(folder/'annot-s2.txt'),manual_annotation_sha256=sha(folder/'annot-s2.txt'),
                manual_timestamps=str(folder/'annot-timestamps.txt'),manual_timestamps_sha256=sha(folder/'annot-timestamps.txt')))
            print('MANUAL MATCHED',sid,len([r for r in manual if r['source_id']==sid]),flush=True)
    hist=read(PARENT/'comparison.json')
    intersection=[dict(source_id=r['source_id'],frame_index=r['frame_index'],manual_index=r['manual_index']) for r in manual if any(x['source_id']==r['source_id'] and x['frame_index']==r['frame_index'] and x['historical_exact_label'] for x in hist)]
    save('manual_samples.json',manual);save('manual_unmatched.json',unmatched);save('manual_provenance.json',provenance)
    save('manual_mapping_summary.json',dict(exact_matches=len(manual),unmatched=len(unmatched),historical_48_overlap=intersection,
        manual_closed_open_labels_created=0,coordinate_labels_available=True,used_for_training=False,
        note='Different frames from historical manual open/closed set. Coordinate labels do not establish categorical eye state.'))
    save('pre_inference_input_hashes.json',{n:sha(OUT/n) for n in ['protocol.json','manual_samples.json','manual_provenance.json']})


def infer():
    import dlib
    assert not (OUT/'landmarks.json').exists()
    model=OUT/'shape_predictor_68_face_landmarks.dat';assert sha(model)==read(OUT/'model_manifest.json')['sha256']
    predictor=dlib.shape_predictor(str(model));detector=dlib.get_frontal_face_detector();result=[]
    inputs=[dict(r,kind='historical_or_context') for r in read(PARENT/'comparison.json')]+[dict(r,kind='manual_coordinates') for r in read(OUT/'manual_samples.json')]
    for k,r in enumerate(inputs):
        bgr=cv2.imread(str(PARENT/r['image']));assert sha(PARENT/r['image'])==r['image_sha256']
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);t=time.perf_counter();rects=detector(gray,1);dt=(time.perf_counter()-t)*1000
        rec=dict(kind=r['kind'],source_id=r['source_id'],frame_index=r['frame_index'],hog_faces=len(rects),hog_detector_ms=dt,arms={})
        for arm in ['hog_primary','yunet_box_diagnostic']:
            if arm=='hog_primary':
                rect=rects[0] if len(rects)==1 else None
            else:
                face=r.get('face')
                rect=dlib.rectangle(math.floor(face[0]),math.floor(face[1]),math.ceil(face[0]+face[2])-1,math.ceil(face[1]+face[3])-1) if face is not None else None
            if rect is None:
                rec['arms'][arm]=dict(status='not_exactly_one_face' if arm=='hog_primary' else 'no_cached_yunet_face',points=None);continue
            t=time.perf_counter();shape=predictor(gray,rect);ms=(time.perf_counter()-t)*1000
            rec['arms'][arm]=dict(status='ok',points=[[shape.part(i).x,shape.part(i).y] for i in range(68)],
                face_box=[rect.left(),rect.top(),rect.right()+1,rect.bottom()+1],landmark_ms=ms)
        result.append(rec)
        if (k+1)%40==0:print('DLIB INFER',k+1,'/',len(inputs),flush=True)
    save('landmarks.json',result)
    save('runtime_environment.json',dict(dlib=dlib.__version__,opencv=cv2.__version__,numpy=np.__version__,upsample=1))


def infer_classifier():
    import dlib
    assert not (OUT/'classifier_landmarks.json').exists()
    rows=read(PARENT/'classifier_adaptation/collected.json')
    predictor=dlib.shape_predictor(str(OUT/'shape_predictor_68_face_landmarks.dat'));detector=dlib.get_frontal_face_detector();output=[]
    for r in rows:
        p=PARENT/'classifier_adaptation'/r['image'];assert sha(p)==r['image_sha256']
        gray=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2GRAY);rects=detector(gray,1)
        points=None
        if len(rects)==1:
            shape=predictor(gray,rects[0]);points=[[shape.part(i).x,shape.part(i).y] for i in range(68)]
        output.append(dict(source_id=r['key'],frame_index=r['frame_index'],face_count=len(rects),points=points))
    save('classifier_landmarks.json',output)
    print('DLIB CLASSIFIER LANDMARKS',len(output),'faces',sum(r['points'] is not None for r in output),flush=True)


def baseline():
    from . import run_pfld_eye_20261113 as legacy
    from .run_pfld_fix_20261114 import session
    from .synthetic_video_workbench.pfld_reference import prepare_face,source_points
    detector=legacy.detector();model=session(legacy.OUT/'models/pfld.onnx');results=[]
    for r in read(OUT/'manual_samples.json'):
        bgr=cv2.imread(str(PARENT/r['image']));face,count=legacy.detect(detector,bgr)
        v=dict(source_id=r['source_id'],frame_index=r['frame_index'],subject_id=r['subject_id'],face_count=count,points=None,face=None)
        if face is not None:
            x,_,m=prepare_face(bgr,face[:4]);raw=model.run(None,{model.get_inputs()[0].name:x})[0]
            v.update(points=source_points(raw,m).tolist(),face=face.tolist())
        results.append(v)
    save('manual_pfld68_baseline.json',results)
    print('MANUAL PFLD BASELINE',len(results),'detected',sum(r['points'] is not None for r in results),flush=True)


def runtime():
    hist={(r['source_id'],r['frame_index']) for r in read(PARENT/'comparison.json') if r['historical_exact_label']}
    rows=[r for r in read(OUT/'landmarks.json') if r['kind']=='historical_or_context' and (r['source_id'],r['frame_index']) in hist]
    times=[r['hog_detector_ms']+r['arms']['hog_primary']['landmark_ms'] for r in rows if r['arms']['hog_primary']['points'] is not None]
    save('runtime_summary.json',dict(model_file_bytes=(OUT/'shape_predictor_68_face_landmarks.dat').stat().st_size,
        historical_48_hog_plus_landmark_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),frames=len(times),source_shape=[424,512]),
        notes='Exploratory CPU timings from inference, excludes image decoding,classifier,camera. Not a target-board benchmark.'))


def evaluate():
    from . import crop_adapter_20261115 as base
    from . import run_pfld_eye_20261113 as legacy
    from .run_pfld_fix_20261114 import classifier
    models=legacy.load_eye_models();hist={(r['source_id'],r['frame_index']):r for r in read(PARENT/'comparison.json')}
    manual={(r['source_id'],r['frame_index']):r for r in read(OUT/'manual_samples.json')}
    output=[];errors=[]
    for pred in read(OUT/'landmarks.json'):
        key=pred['source_id'],pred['frame_index'];is_manual=pred['kind']=='manual_coordinates';r=manual[key] if is_manual else hist[key]
        bgr=cv2.imread(str(PARENT/r['image']));gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        for arm,v in pred['arms'].items():
            if is_manual and arm!='hog_primary':continue
            result=dict(source_id=key[0],frame_index=key[1],kind=pred['kind'],arm=arm,status=v['status'],score=None,boxes=[],
                label=r['label'],historical_exact_label=r.get('historical_exact_label',False),subject_id=r.get('subject_id'),points=v['points'])
            if v['points'] is not None:
                p=np.asarray(v['points'],dtype=float);patches=[];boxes=[];status='ok'
                for a,z in [(42,45),(36,39)]:
                    box=base.make_box((p[a]+p[z])/2,np.linalg.norm(p[a]-p[z]));x0,y0,x1,y1=box;boxes.append(box)
                    if x0<0 or y0<0 or x1>gray.shape[1] or y1>gray.shape[0]:status='box_outside_frame';break
                    q=p[a:a+6]
                    if not ((q[:,0]>=x0)&(q[:,0]<x1)&(q[:,1]>=y0)&(q[:,1]<y1)).all():status='eye_points_outside_box';break
                    patches.append(cv2.resize(gray[y0:y1,x0:x1],(32,16),interpolation=cv2.INTER_LINEAR))
                result.update(status=status,boxes=boxes)
                if not is_manual and status=='ok':
                    array=np.asarray(patches);result['score']=classifier(models,array,r['subject_id'])
                    path=PARENT/f'crops/{key[0]}_{key[1]}_dlib_{arm}.png';path.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(path),np.concatenate(array,axis=1))
                if is_manual:
                    gt=np.asarray(r['manual_points']);eye_err=np.linalg.norm(p[36:48]-gt[36:48],axis=1)
                    intereye=np.linalg.norm(gt[36:42].mean(axis=0)-gt[42:48].mean(axis=0))
                    errors.append(dict(source_id=key[0],frame_index=key[1],subject_id=r['subject_id'],arm=arm,
                        eye_mean_error_px=float(eye_err.mean()),eye_point_errors_px=eye_err.tolist(),
                        eye_mean_error_over_intereye=float(eye_err.mean()/intereye),manual_intereye_px=float(intereye)))
            output.append(result)
    save('comparison.json',output);save('manual_coordinate_errors.json',errors)
    metrics={}
    for split in ['held_out_people','all_historical']:
        metrics[split]={}
        for arm in ['hog_primary','yunet_box_diagnostic']:
            rows=[r for r in output if r['kind']=='historical_or_context' and r['arm']==arm and r['historical_exact_label'] and (split=='all_historical' or int(r['subject_id']) in [2,4,11])]
            metrics[split][arm]=base.metrics(rows,'score')
    values=[r['eye_mean_error_px'] for r in errors]
    metrics['manual_coordinates']=dict(manual_frames=len(manual),detected_frames=len(errors),missing=len(manual)-len(errors),
        mean_eye_point_error_px=float(np.mean(values)),median_frame_mean_eye_error_px=float(np.median(values)),p95_frame_mean_eye_error_px=float(np.percentile(values,95)),
        mean_normalized_eye_error=float(np.mean([r['eye_mean_error_over_intereye'] for r in errors])),
        unit='12 eye points per frame (indices36..47), Euclidean error in source pixels; frame means equally weighted. Conditional on exactly one HOG face.',
        no_open_closed_metrics=True)
    baseline=read(OUT/'manual_pfld68_baseline.json');berrors=[]
    dlib_errors={(r['source_id'],r['frame_index']):r for r in errors}
    common=[]
    for r in baseline:
        key=r['source_id'],r['frame_index']
        if r['points'] is None:continue
        p=np.asarray(r['points']);gt=np.asarray(manual[key]['manual_points']);e=float(np.linalg.norm(p[36:48]-gt[36:48],axis=1).mean())
        berrors.append(dict(source_id=key[0],frame_index=key[1],eye_mean_error_px=e))
        if key in dlib_errors:common.append(dict(source_id=key[0],frame_index=key[1],pfld68_error_px=e,dlib68_error_px=dlib_errors[key]['eye_mean_error_px']))
    save('manual_pfld68_errors.json',berrors);save('manual_common_frame_errors.json',common)
    metrics['manual_coordinates']['pfld68']=dict(frames=len(berrors),missing=len(manual)-len(berrors),mean_eye_point_error_px=float(np.mean([r['eye_mean_error_px'] for r in berrors])))
    metrics['manual_coordinates']['common_detected_frames']=dict(frames=len(common),pfld68_mean_eye_error_px=float(np.mean([r['pfld68_error_px'] for r in common])),dlib68_mean_eye_error_px=float(np.mean([r['dlib68_error_px'] for r in common])))
    gt_spans=[float(np.linalg.norm(np.asarray(r['manual_points'])[a]-np.asarray(r['manual_points'])[z])) for r in manual.values() for a,z in [(36,39),(42,45)]]
    metrics['manual_coordinates']['manual_corner_span_px']=dict(eyes=len(gt_spans),median=float(np.median(gt_spans)),p10=float(np.percentile(gt_spans,10)),p90=float(np.percentile(gt_spans,90)))
    save('metrics.json',metrics)
    print('DLIB METRICS',json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','infer_classifier','baseline','evaluate','runtime']);a=p.parse_args();globals()[a.stage]()
