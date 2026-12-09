"""Local, past-only hand/visibility diagnostics and mouth-image sequence features.

Flags mean a possible visibility problem, never a verified hand/eye/yawn label.
The face and hand models are fixed public MediaPipe assets, not fit on P001.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import av
import cv2
import mediapipe as mp
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
OLD=PROJECT/'outputs/webcam_review_20261207_run01/baseline'
SESSIONS=PROJECT/'outputs/webcam_technical_20261208'
PREFIXES={'camera_check':'P001_20261207T063657_815679Z_camera_check',
          'practice':'P001_20261207T063938_379064Z_practice',
          'pvt':'P001_20261207T064144_286113Z_pvt'}
RECIPE=dict(hand_overlap_fraction=.10,hand_margin_iod=.04,
    eye_saturated_fraction=.20,saturated_gray=245,saturated_max_saturation=70,
    min_eye_width_px=20,min_mouth_width_px=30,window_s=4.,
    max_sample_age_s=.30,min_supported_fraction=.80,max_missing_gap_s=.60,
    mouth_open_mar=.18,range_for_changing=.08,min_open_fraction=.70)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,data):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def box_for(points,kind,w,h):
    center=points.mean(axis=0)
    width=float(np.linalg.norm(points[0]-points[3])) if kind=='eye' else float(np.linalg.norm(points[0]-points[6]))
    half=np.array([width*.65,width*(.36 if kind=='eye' else .55)])
    lo=np.floor(center-half).astype(int);hi=np.ceil(center+half).astype(int)
    return (int(max(0,lo[0])),int(max(0,lo[1])),int(min(w,hi[0])),int(min(h,hi[1]))),width


def region_features(bgr,hand_mask,points,kind):
    h,w=bgr.shape[:2];box,width=box_for(points,kind,w,h);x1,y1,x2,y2=box
    if x2<=x1 or y2<=y1:
        return dict(box=list(box),width_px=width,unknown=True,reasons=['invalid_region'],
                    overlap=0.,saturated_fraction=0.,laplacian_var=0.)
    crop=bgr[y1:y2,x1:x2];gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    overlap=float((hand_mask[y1:y2,x1:x2]>0).mean())
    saturated=float(((gray>=RECIPE['saturated_gray'])&(hsv[:,:,1]<=RECIPE['saturated_max_saturation'])).mean())
    reasons=[]
    if overlap>=RECIPE['hand_overlap_fraction']: reasons.append('possible_hand_overlap')
    if kind=='eye' and saturated>=RECIPE['eye_saturated_fraction']: reasons.append('possible_saturated_reflection')
    if width<RECIPE['min_eye_width_px' if kind=='eye' else 'min_mouth_width_px']: reasons.append('small_region')
    return dict(box=list(box),width_px=width,unknown=bool(reasons),reasons=reasons,overlap=overlap,
        saturated_fraction=saturated,laplacian_var=float(cv2.Laplacian(gray,cv2.CV_64F).var()))


def supported_seconds(t,valid,a,b):
    # Carry a sample forward at most 0.30 s. Never backfill the initial gap.
    t=np.asarray(t);end=np.minimum(np.r_[t[1:],b],t+RECIPE['max_sample_age_s'])
    weights=np.maximum(0,np.minimum(end,b)-np.maximum(t,a))
    weights=np.where(np.asarray(valid,bool),weights,0.)
    return weights


def summarize_windows(t,mar,valid,duration):
    t=np.asarray(t,float);mar=np.asarray(mar,float);valid=np.asarray(valid,bool)
    if t.ndim!=1 or t.shape!=mar.shape or t.shape!=valid.shape or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Strict increasing finite times and aligned vectors required')
    windows=[]
    for end in np.arange(RECIPE['window_s'],duration+1e-8,RECIPE['window_s']):
        # Publish only when the source stream has actually reached this time.
        if not len(t) or t[-1]<end: break
        start=end-RECIPE['window_s'];ix=(t>=start)&(t<end);tt=t[ix];mm=mar[ix];vv=valid[ix]&np.isfinite(mm)
        weights=supported_seconds(tt,vv,start,end) if len(tt) else np.array([])
        support=float(weights.sum());covered=weights>0
        intervals=[(max(start,float(a)),min(end,float(a+w))) for a,w in zip(tt,weights) if w>0]
        cursor=start;gap=0.
        for a,b in intervals: gap=max(gap,a-cursor);cursor=max(cursor,b)
        gap=max(gap,end-cursor)
        row=dict(start_s=float(start),end_s=float(end),available_s=float(t[np.searchsorted(t,end)]),
                 supported_s=support,coverage=support/RECIPE['window_s'],max_gap_s=gap,
                 behavior='unlabeled',descriptor='unknown_observation',mar_p10=None,mar_p90=None,open_fraction=None)
        if support>=RECIPE['min_supported_fraction']*RECIPE['window_s'] and gap<=RECIPE['max_missing_gap_s']+1e-8:
            q10,q90=np.quantile(mm[covered],[.1,.9])
            op=float(weights[mm>=RECIPE['mouth_open_mar']].sum()/support)
            row.update(mar_p10=float(q10),mar_p90=float(q90),open_fraction=op)
            row['descriptor']='changing_mouth_shape' if q90-q10>=RECIPE['range_for_changing'] else (
                'sustained_open_shape' if op>=RECIPE['min_open_fraction'] else 'little_mouth_motion')
        windows.append(row)
    return windows


def extract(mode,out,assets,use_dense=True):
    target=out/mode;target.mkdir(parents=True,exist_ok=True)
    if (target/'summary.json').exists(): raise FileExistsError('Use a new run instead of replacing existing results')
    faces=dict(np.load(OLD/f'{mode}_face.npz',allow_pickle=False))
    eyes=dict(np.load(OLD/f'{mode}_eyes.npz',allow_pickle=False))
    by_frame={int(x):i for i,x in enumerate(eyes['frame_index'])}
    face_index={int(x):i for i,x in enumerate(faces['frame_index'])}
    cv2.setNumThreads(1)
    opts=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(assets/'hand_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5)
    hand=mp.tasks.vision.HandLandmarker.create_from_options(opts)
    dense=None
    if use_dense:
        dense=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(assets/'face_landmarker.task')),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=True))
    samples=[];mouth_crops=[];dense_points=[];started=time.perf_counter();last_ms=-1
    with av.open(str(SESSIONS/PREFIXES[mode]/'face.mp4')) as video:
        for fi,frame in enumerate(video.decode(video=0)):
            if fi not in by_frame:continue
            j=by_frame[fi];i=face_index[fi];t=float(eyes['t'][j]);bgr=frame.to_ndarray(format='bgr24');h,w=bgr.shape[:2]
            rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            stamp=int(round(t*1000))
            if stamp<=last_ms: raise ValueError('Cannot round host time to unique MediaPipe milliseconds')
            last_ms=stamp;im=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            result=hand.detect_for_video(im,stamp)
            lm=faces['landmarks_68'][i].astype(float)
            iod=float(faces['iod'][i]);geometry_ok=faces['status_code'][i] in (0,1) and np.isfinite(lm).all()
            hand_mask=np.zeros((h,w),np.uint8);hulls=[]
            for points in result.hand_landmarks:
                p=np.array([[point.x*w,point.y*h] for point in points],np.float32)
                hull=cv2.convexHull(p).astype(np.int32);cv2.fillConvexPoly(hand_mask,hull,255);hulls.append(hull[:,0].tolist())
            if hulls:
                radius=max(2,int(round((iod if np.isfinite(iod) else 60)*RECIPE['hand_margin_iod'])))
                hand_mask=cv2.dilate(hand_mask,np.ones((radius*2+1,radius*2+1),np.uint8))
            regions={}
            for name,indices,kind in [('eye36',slice(36,42),'eye'),('eye42',slice(42,48),'eye'),('mouth',slice(48,68),'mouth')]:
                if geometry_ok:
                    reg=region_features(bgr,hand_mask,lm[indices],kind)
                else:
                    reg=dict(box=[0,0,0,0],width_px=0.,unknown=True,reasons=['face_geometry_unavailable'],overlap=0.,saturated_fraction=0.,laplacian_var=0.)
                regions[name]=reg
            row=dict(t=t,frame_index=int(fi),hand_count=len(hulls),hand_hulls=hulls,regions=regions,
                dense_face_found=False,mar_dense=None,blendshapes={},pair_quality_unknown=regions['eye36']['unknown'] or regions['eye42']['unknown'],
                p_closed_original=float(eyes['p_pair'][j]) if np.isfinite(eyes['p_pair'][j]) else None)
            crop=np.zeros((48,64),np.uint8);dense_lm=np.full((20,2),np.nan,np.float32)
            if dense:
                face=dense.detect_for_video(im,stamp)
                if face.face_landmarks:
                    pts=np.array([[p.x*w,p.y*h] for p in face.face_landmarks[0]],np.float32)
                    width=float(np.linalg.norm(pts[61]-pts[291]))
                    row['dense_face_found']=True
                    row['mar_dense']=float(np.linalg.norm(pts[13]-pts[14])/width) if width>=2 else None
                    row['blendshapes']={c.category_name:float(c.score) for c in face.face_blendshapes[0]
                        if c.category_name.startswith('mouth') or c.category_name=='jawOpen'}
                    mids=[61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185]
                    dense_lm=pts[mids];center=(pts[61]+pts[291])*.5
                    src=np.float32([[center[0]-width*.7,center[1]-width*.5],
                                    [center[0]+width*.7,center[1]-width*.5],
                                    [center[0]-width*.7,center[1]+width*.5]])
                    warp=cv2.getAffineTransform(src,np.float32([[0,0],[64,0],[0,48]]))
                    crop=cv2.warpAffine(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),warp,(64,48))
            samples.append(row);mouth_crops.append(crop);dense_points.append(dense_lm)
            if len(samples)%300==0:print(mode,len(samples),'/',len(by_frame),'samples',round(time.perf_counter()-started,1),'s',flush=True)
    hand.close()
    if dense:dense.close()
    assert len(samples)==len(by_frame)
    ts=np.array([x['t'] for x in samples]);mar=np.array([x['mar_dense'] if x['mar_dense'] is not None else np.nan for x in samples])
    mouth_valid=np.array([x['dense_face_found'] and not x['regions']['mouth']['unknown'] for x in samples])
    duration={'camera_check':120,'practice':60,'pvt':600}[mode]
    windows=summarize_windows(ts,mar,mouth_valid,duration)
    # Rebuild physically truncated streams, including arbitrary interior checkpoints.
    prefix_count=0
    for end in np.arange(8,duration,12):
        mask=ts<=end
        prefix=summarize_windows(ts[mask],mar[mask],mouth_valid[mask],end)
        expected=[r for r in windows if r['available_s']<=ts[mask][-1]]
        assert prefix==expected
        prefix_count+=1
    weights=supported_seconds(ts,np.ones(len(ts),bool),0,duration)
    totals={}
    for name in ('eye36','eye42','mouth'):
        unknown=np.array([x['regions'][name]['unknown'] for x in samples])
        totals[name]=dict(unknown_samples=int(unknown.sum()),samples=len(samples),
            observed_unknown_s=float(weights[unknown].sum()),unknown_fraction_of_task=float(weights[unknown].sum()/duration),
            hand_samples=sum('possible_hand_overlap' in x['regions'][name]['reasons'] for x in samples),
            saturated_samples=sum('possible_saturated_reflection' in x['regions'][name]['reasons'] for x in samples),
            small_samples=sum('small_region' in x['regions'][name]['reasons'] for x in samples))
    tmask=(ts>=164.65)&(ts<=165.35) if mode=='pvt' else np.zeros(len(ts),bool)
    save(target/'samples.json',samples)
    save(target/'mouth_windows.json',windows)
    np.savez_compressed(target/'mouth_image_sequence.npz',t=ts,frame_index=eyes['frame_index'],mar=mar,
        mouth_valid=mouth_valid,mouth_gray48x64=np.stack(mouth_crops),outer_lip_points=np.stack(dense_points))
    summary=dict(mode=mode,recipe=RECIPE,rows=len(samples),duration_s=duration,regions=totals,
        recorded_support_s=float(weights.sum()),unobserved_s=float(duration-weights.sum()),
        dense_faces=int(sum(x['dense_face_found'] for x in samples)),prefix_checks=prefix_count,
        windows_by_descriptor={key:sum(r['descriptor']==key for r in windows) for key in sorted({r['descriptor'] for r in windows})},
        known_exposed_hand_clip=[samples[i] for i in np.flatnonzero(tmask)],
        runtime_s=time.perf_counter()-started,scope='development visibility risk flags, NOT validated visibility or behavior labels',
        original_predictions_changed=False,source_hashes={str(p):sha(p) for p in (OLD/f'{mode}_face.npz',OLD/f'{mode}_eyes.npz',SESSIONS/PREFIXES[mode]/'face.mp4')})
    save(target/'summary.json',summary)
    print(mode,json.dumps(totals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=list(PREFIXES),default=list(PREFIXES));p.add_argument('--hands-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    lock=a.output/'quality_protocol.json'
    if not lock.exists():
        save(lock,dict(recipe=RECIPE,code_sha256=sha(__file__),models={x.name:sha(x) for x in a.assets.glob('*.task')},
            labels_used=False,notes='Fixed engineering flags before new extraction. No claim that a missed hand or low saturation proves visibility. No yawn classifier.'))
    for mode in a.modes:extract(mode,a.output,a.assets,not a.hands_only)
