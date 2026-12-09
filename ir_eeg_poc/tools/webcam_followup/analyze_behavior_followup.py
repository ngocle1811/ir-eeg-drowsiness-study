"""Frozen diagnostic extraction for a behavioral recording, without PVT labels.

MediaPipe landmarks replace the previous 68-point geometry. This is a new
diagnostic variant, not a validated or directly matched improvement comparison.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import av
import cv2
import mediapipe as mp
import numpy as np
from behavior_visual_audit import timing, past_indices, sha
from quality_sequence import RECIPE, region_features, summarize_windows, supported_seconds

EYE_A=[33,160,158,133,153,144]
EYE_B=[362,385,387,263,373,380]
MOUTH=[61,40,37,0,267,270,291,321,314,17,84,91]


def write_new(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def quantiles(values):
    a=np.asarray([x for x in values if x is not None],float)
    a=a[np.isfinite(a)]
    return dict(zip(['min','p10','median','p90','max'],map(float,np.quantile(a,[0,.1,.5,.9,1])))) if len(a) else None


def eye_ratio(points):
    width=float(np.linalg.norm(points[0]-points[3]))
    return float((np.linalg.norm(points[1]-points[5])+np.linalg.norm(points[2]-points[4]))/(2*width)) if width>=2 else None


def prepare_regions(points):
    eyes=sorted([points[EYE_A],points[EYE_B]],key=lambda x:float(x[:,0].mean()))
    return {'image_left_eye':eyes[0],'image_right_eye':eyes[1],'mouth':points[MOUTH]}


def risk_intervals(rows,name):
    result=[];current=[]
    for row in rows:
        flagged='possible_hand_overlap' in row['regions'][name]['reasons']
        if current and (not flagged or row['t']-current[-1]['t']>.31):
            result.append(current);current=[]
        if flagged: current.append(row)
    if current:result.append(current)
    return [dict(first_t_s=g[0]['t'],last_t_s=g[-1]['t'],sample_count=len(g),frame_indices=[x['frame_index'] for x in g],meaning='flagged samples only; not verified event boundaries') for g in result]


def extract(session,out,assets):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise FileExistsError('Protocol already exists; use another output directory')
    times,origin=timing(session)
    events=[json.loads(x) for x in (session/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    stops=[e for e in events if e['kind']=='camera_recording_stopped']
    if len(stops)!=1:raise ValueError('One stop required')
    duration=(stops[0]['monotonic_ns']-origin)/1e9
    grid=np.arange(.1,min(240.,duration),.2)
    idx,good=past_indices(times,grid)
    mapping={int(i):float(t) for i,t,ok in zip(idx,grid,good) if ok}
    if len(mapping)!=int(good.sum()):raise ValueError('Duplicate selected frame')
    protocol=dict(executor='primary_agent_direct; no independent subagent',source=str(session),clock='read_end_ns minus task_started.monotonic_ns',sample_grid='0.1 + 0.2*k seconds, most recent frame at/before grid, maximum age 0.1s',duration_s=duration,recipe=RECIPE,mapping={'eye_a':EYE_A,'eye_b':EYE_B,'mouth':MOUTH,'inner_lip_gap':[13,14],'mouth_width':[61,291]},diagnostic_variant='MediaPipe dense geometry; previous visibility method used 68-point geometry',labels_used=False,training=False,source_sha256={p.name:sha(p) for p in [session/'face.mp4',session/'frame_times.jsonl',session/'events.jsonl']},code_sha256=sha(__file__),shared_code_sha256={p.name:sha(p) for p in [Path(__file__).with_name('quality_sequence.py'),Path(__file__).with_name('behavior_visual_audit.py')]},model_sha256={p.name:sha(p) for p in assets.glob('*.task')},face_options=dict(running_mode='VIDEO',num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5,min_tracking_confidence=.5),hand_options=dict(running_mode='VIDEO',num_hands=2,min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    write_new(out/'protocol.json',protocol)
    cv2.setNumThreads(1)
    hand=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(assets/'hand_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    face=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(assets/'face_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5,min_tracking_confidence=.5,output_face_blendshapes=True))
    rows=[];landmarks=[];mouth_crops=[];started=time.perf_counter();last_stamp=-1
    with av.open(str(session/'face.mp4')) as video:
        for fi,frame in enumerate(video.decode(video=0)):
            if fi not in mapping:continue
            bgr=frame.to_ndarray(format='bgr24');h,w=bgr.shape[:2];t=float(times[fi]);stamp=int(round(t*1000))
            if stamp<=last_stamp:raise ValueError('Non-increasing MediaPipe clock')
            last_stamp=stamp
            im=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
            f=face.detect_for_video(im,stamp);hands=hand.detect_for_video(im,stamp)
            pts=np.full((478,2),np.nan,np.float32);iod=60.;reg_points=None
            if f.face_landmarks:
                pts=np.array([[p.x*w,p.y*h] for p in f.face_landmarks[0]],np.float32)
                reg_points=prepare_regions(pts)
                iod=float(np.linalg.norm(reg_points['image_left_eye'].mean(axis=0)-reg_points['image_right_eye'].mean(axis=0)))
            mask=np.zeros((h,w),np.uint8);hulls=[]
            for hand_pts in hands.hand_landmarks:
                hp=np.array([[p.x*w,p.y*h] for p in hand_pts],np.float32)
                hull=cv2.convexHull(hp).astype(np.int32);cv2.fillConvexPoly(mask,hull,255);hulls.append(hull[:,0].tolist())
            if hulls:
                radius=max(2,int(round(iod*RECIPE['hand_margin_iod'])))
                mask=cv2.dilate(mask,np.ones((radius*2+1,radius*2+1),np.uint8))
            row=dict(t=t,grid_t_s=mapping[fi],frame_index=fi,frame_size=[w,h],face_found=bool(f.face_landmarks),hand_count=len(hulls),hand_hulls=hulls,regions={},mar_dense=None,ear={},face_width_px=None,face_height_px=None,interocular_px=iod if reg_points is not None else None,assistant_proposal=True,human_label=None)
            crop=np.zeros((48,64),np.uint8)
            for name in ['image_left_eye','image_right_eye','mouth']:
                if reg_points is None:
                    reg=dict(box=[0,0,0,0],width_px=0.,unknown=True,reasons=['face_geometry_unavailable'],overlap=0.,saturated_fraction=0.,laplacian_var=0.)
                else:
                    reg=region_features(bgr,mask,reg_points[name],'mouth' if name=='mouth' else 'eye')
                    if name!='mouth':row['ear'][name]=eye_ratio(reg_points[name])
                row['regions'][name]=reg
            if reg_points is not None:
                width=float(np.linalg.norm(pts[61]-pts[291]))
                row['mar_dense']=float(np.linalg.norm(pts[13]-pts[14])/width) if width>=2 else None
                row['face_width_px']=float(np.ptp(pts[:,0]));row['face_height_px']=float(np.ptp(pts[:,1]))
                row['jawOpen']=next((float(c.score) for c in f.face_blendshapes[0] if c.category_name=='jawOpen'),None)
                center=(pts[61]+pts[291])*.5
                src=np.float32([[center[0]-width*.7,center[1]-width*.5],[center[0]+width*.7,center[1]-width*.5],[center[0]-width*.7,center[1]+width*.5]])
                warp=cv2.getAffineTransform(src,np.float32([[0,0],[64,0],[0,48]]))
                crop=cv2.warpAffine(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),warp,(64,48))
            rows.append(row);landmarks.append(pts);mouth_crops.append(crop)
            if len(rows)%300==0:print(json.dumps(dict(samples=len(rows),expected=len(mapping),runtime_s=round(time.perf_counter()-started,1))),flush=True)
    hand.close();face.close()
    if len(rows)!=len(mapping):raise ValueError('Selected frames not fully decoded')
    ts=np.array([r['t'] for r in rows]);mar=np.array([r['mar_dense'] if r['mar_dense'] is not None else np.nan for r in rows]);valid=np.array([r['face_found'] and not r['regions']['mouth']['unknown'] for r in rows])
    windows=summarize_windows(ts,mar,valid,min(240.,duration))
    prefixes=[]
    for end in np.arange(8,240,12):
        m=ts<=end
        expected=[x for x in windows if x['available_s']<=ts[m][-1]]
        if summarize_windows(ts[m],mar[m],valid[m],float(end))!=expected:raise AssertionError('Future dependency')
        prefixes.append(float(end))
    weights=supported_seconds(ts,np.ones(len(ts),bool),0,duration)
    regions={}
    for name in ['image_left_eye','image_right_eye','mouth']:
        unknown=np.array([r['regions'][name]['unknown'] for r in rows])
        regions[name]=dict(width_px=quantiles([r['regions'][name]['width_px'] for r in rows]),flagged_unknown_samples=int(unknown.sum()),flagged_unknown_s=float(weights[unknown].sum()),flagged_unknown_fraction=float(weights[unknown].sum()/duration),flag_reasons=dict(Counter(reason for r in rows for reason in r['regions'][name]['reasons'])),saturation_fraction=quantiles([r['regions'][name]['saturated_fraction'] for r in rows]),ear=quantiles([r['ear'].get(name) for r in rows]) if name!='mouth' else None,hand_intervals=risk_intervals(rows,name))
    blocks=[]
    for a in range(0,240,30):
        chosen=[r for r in rows if a<=r['t']<a+30]
        ww=[x for x in windows if x['start_s']>=a and x['end_s']<=a+30]
        blocks.append(dict(start_s=a,end_s=a+30,n_samples=len(chosen),prompt_label=None,prompt_is_ground_truth=False,mar=quantiles([r['mar_dense'] for r in chosen if not r['regions']['mouth']['unknown']]),mouth_descriptors=dict(Counter(x['descriptor'] for x in ww)),unknown_counts={name:sum(r['regions'][name]['unknown'] for r in chosen) for name in regions}))
    summary=dict(status='diagnostic_complete_no_behavior_accuracy',executor='primary_agent_direct',independent_review=False,source_session=session.name,samples=len(rows),grid_targets=len(grid),grid_missing=int((~good).sum()),duration_s=duration,face_found_samples=sum(r['face_found'] for r in rows),face_width_px=quantiles([r['face_width_px'] for r in rows]),face_height_px=quantiles([r['face_height_px'] for r in rows]),regions=regions,mar=quantiles([r['mar_dense'] for r in rows]),supported_time_s=float(weights.sum()),unobserved_time_s=float(duration-weights.sum()),mouth_windows=len(windows),descriptor_counts=dict(Counter(x['descriptor'] for x in windows)),prefix_checks=len(prefixes),blocks=blocks,runtime_s=time.perf_counter()-started,no_pvt_labels=True,no_yawn_labels=True,limitations=['Unknown flags are model proposals, not validated visibility.','Landmark validity does not prove actual eye or mouth visibility.','No PVT or verified yawns; no BA, sleep accuracy, or yawn recall can be computed.','Dense MediaPipe geometry differs from previous 68-point method.','Final incomplete observation window is not published early.'])
    write_new(out/'samples.json',rows);write_new(out/'mouth_windows.json',windows);write_new(out/'summary.json',summary)
    np.savez_compressed(out/'signals.npz',t=ts,frame_index=np.array([r['frame_index'] for r in rows]),mar=mar,mouth_valid=valid,landmarks=np.stack(landmarks),mouth_gray48x64=np.stack(mouth_crops))
    print(json.dumps({k:summary[k] for k in ['samples','duration_s','face_found_samples','descriptor_counts','prefix_checks','runtime_s']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    a=p.parse_args();extract(a.session,a.output,a.assets)
