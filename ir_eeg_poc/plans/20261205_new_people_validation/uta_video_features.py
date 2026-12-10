"""UTA full-face video -> frozen Phong camera features. No target labels used.

Video PTS from OpenCV are sampled at 12 Hz; RGB frames fit within a 640px
canvas preserving aspect ratio. Dynamic features reuse the exact V2 formulas.
Eye classifier is omitted: none of M0--M3 uses eye-classifier outputs.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import argparse, hashlib, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from uta_gpu_runtime import pfld_session,run_batch,sha,batch_model_bytes

V2=Path(__file__).resolve().parent.parent/'20261203_phong_kaggle_full_v2'
sys.path.insert(0,str(V2/'original'))
import extract as original
import features as f


def extract(video,out,max_seconds=600,device='cpu',batch_size=32,device_id=0):
    video=Path(video);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    start=time.time();cv2.setNumThreads(1)
    if not 1<=batch_size<=128:raise ValueError('batch_size must be1..128')
    if device=='cpu':batch_size=1
    pfld_path=V2/'models/pfld_pruned16.onnx'
    pfld=pfld_session(pfld_path,device,device_id)
    det=cv2.FaceDetectorYN.create(str(V2/'models/face_detection_yunet_2023mar.onnx'),'',(640,640),.6,.3,50)
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened():raise ValueError('Cannot decode video')
    rows=[];pending=[];box=None;next_tick=0.;last_pts=-1.;origin=None;index=-1
    timings=dict(detector_seconds=0.,landmark_seconds=0.)
    def flush():
        if not pending:return
        tick=time.perf_counter();pred=run_batch(pfld,[item[1] for item in pending])
        timings['landmark_seconds']+=time.perf_counter()-tick
        for (row_index,_,rect),points in zip(pending,pred):
            x1,y1,x2,y2=rect
            points=points*[x2-x1,y2-y1]+[x1,y1]
            rows[row_index][3]=points;rows[row_index][5]=original.aspect8(points,60)
        pending.clear()
    canvas=np.zeros((640,640,3),np.uint8)
    while cap.grab():
        index+=1;pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if not np.isfinite(pts) or (index>0 and pts<=last_pts):raise ValueError('Missing/nonmonotone decoded PTS')
        last_pts=pts
        if origin is None:origin=pts
        t=pts-origin
        if t>=max_seconds:break
        if t+1e-9<next_tick:continue
        next_tick=(np.floor(t*12)+1)/12
        ok,image=cap.retrieve()
        if not ok:raise ValueError('Frame decode failed')
        h,w=image.shape[:2];scale=min(1.,640/max(h,w))
        if scale<1:image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        h,w=image.shape[:2]
        if len(rows)%2==0:
            canvas[:]=0;canvas[:h,:w]=image
            tick=time.perf_counter();_,faces=det.detect(canvas)
            timings['detector_seconds']+=time.perf_counter()-tick
            if faces is not None and len(faces):
                face=max(faces,key=lambda a:a[2]*a[3]);box=tuple(map(float,[face[0],face[1],face[0]+face[2],face[1]+face[3]]))
            else:box=None
        points=np.full((68,2),np.nan);saved_box=np.full(4,np.nan);mar=np.nan
        if box is not None:
            x1,y1,x2,y2=original.make_crop(box,w,h)
            if x2-x1>8 and y2-y1>8:
                crop=cv2.resize(image[y1:y2,x1:x2],(112,112),interpolation=cv2.INTER_LINEAR)
                x=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)/255
                pending.append((len(rows),x.transpose(2,0,1),(x1,y1,x2,y2)))
                saved_box=np.asarray(box)
        rows.append([t,index,box is not None,points,saved_box,mar])
        if len(pending)>=batch_size:flush()
    cap.release()
    flush()
    if len(rows)<10:raise ValueError('Insufficient decoded samples')
    # f.session_series reuses its unmodified geometry and EMA. Eye placeholders
    # are explicitly marked unused and are never exported as measured features.
    arrays=dict(t=np.array([r[0] for r in rows]),frame=np.array([r[1] for r in rows]),
                face=np.array([r[2] for r in rows]),pts=np.array([r[3] for r in rows]),
                box=np.array([r[4] for r in rows]),mar_pfld=np.array([r[5] for r in rows]),
                p_closed_l=np.zeros(len(rows)),p_closed_r=np.zeros(len(rows)))
    raw_path=out.with_name(out.stem+'.landmarks.npz');np.savez_compressed(raw_path,**arrays)
    f.FEAT_DIR=str(raw_path.parent);series=f.session_series(raw_path.stem)
    names=f.FEATURE_SETS['dynamic']
    valid_mar=series['mar'][series['valid']][:720]
    if not len(valid_mar):raise ValueError('No valid mouth baseline')
    mar_base=np.nanmedian(valid_mar)
    edges=[];vectors=[]
    observed_end=min(max_seconds,float(arrays['t'][-1])+1/12)
    for a in np.arange(0,max(0,observed_end-60)+1e-6,30):
        if a+60>observed_end+1e-6:continue
        vector=f.window_features(series,a,a+60,mar_base)
        if vector is not None:
            edges.append([a,a+60]);vectors.append([vector[n] for n in names])
    if not vectors:raise ValueError('No windows meet original face coverage rule')
    x=np.array(vectors)
    if not np.isfinite(x).all():raise ValueError('Nonfinite camera features')
    np.savez_compressed(out,X=x,feature_names=np.array(names),edges=np.array(edges))
    meta=dict(video=str(video),video_sha256=sha(video),
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              runtime_code_sha256=sha(Path(__file__).with_name('uta_gpu_runtime.py')),
              device=device,device_id=device_id,batch_size=batch_size,
              pfld_providers=pfld.get_providers(),yunet_backend='OpenCV_CPU',
              pfld_execution_model_sha256=sha(pfld_path) if device=='cpu' else hashlib.sha256(batch_model_bytes(pfld_path)).hexdigest(),
              video_decode='CPU; original timestamps and sampling retained',precision='FP32; CUDA TF32 disabled',timings=timings,
              model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (V2/'models').glob('*.onnx')},
              sample_hz=12,detector_every_samples=2,decoder_timestamp='OpenCV CAP_PROP_POS_MSEC; strictly increasing',
              initial_video_pts=origin,nominal_fps=fps,observed_seconds=observed_end,
              sampled_frames=len(rows),face_coverage=float(series['valid'].mean()),valid_windows=len(x),
              eye_features_computed=False,features_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
              resize='fit max side <=640 preserving aspect ratio, top-left zero canvas',
              opencv=cv2.__version__,onnxruntime=ort.__version__,seconds=time.time()-start)
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('FEATURES',video.parent.name,video.name,len(x),'windows',round(meta['seconds'],1),'sec',flush=True)
    return meta


def task(args):return extract(*args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=600);p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--device',choices=['cpu','cpu-batch','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--device-id',type=int,default=0)
    a=p.parse_args();files=sorted(v for v in a.videos.rglob('*') if v.suffix.lower() in ['.mp4','.mov'])
    tasks=[(v,a.out/str(int(v.parent.name))/(v.stem+'.npz'),a.seconds,a.device,a.batch_size,a.device_id) for v in files]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(task,tasks))
