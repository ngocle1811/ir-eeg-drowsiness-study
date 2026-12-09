"""Re-extract only the first180s with the pinned Phong camera models; no eye inference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import hashlib
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/kss_causal_prefix_20261208_run02'
ORIGINAL=POC/'plans/20261203_phong_kaggle_full_v2/original'
DROZY=POC/'data/DROZY'
PFLD=Path('C:/Users/ADMIN/Downloads/pfld_pruned16.onnx')
YUNET=POC/'outputs/phong_extract_rebuild_20261203/models/face_detection_yunet_2023mar.onnx'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def original_module():
    spec=importlib.util.spec_from_file_location('phong_original_extract',ORIGINAL/'extract.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.DROZY=str(DROZY)
    return mod

def extract(name,cutoff,probe=False):
    start=time.monotonic();mod=original_module();cv2.setNumThreads(1)
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
    pfld=ort.InferenceSession(str(PFLD),so,providers=['CPUExecutionProvider'])
    detector=cv2.FaceDetectorYN.create(str(YUNET),'',(640,640),.6,.3,50)
    ts=np.loadtxt(DROZY/'timestamps'/f'{name}.txt');t0=mod.pvt_t0(name)
    ft=np.array([(mod.ts_to_dt(row)-t0).total_seconds() for row in ts])
    assert np.all(np.diff(ft)>0)
    grid=np.arange(max(ft[0],0),min(ft[-1],cutoff),1/12)
    want=np.unique(np.searchsorted(ft,grid).clip(0,len(ft)-1));want=want[ft[want]<cutoff]
    wanted=set(want.tolist());last=int(want[-1])
    cols={k:[] for k in ['t','frame','det_run','face','score','box','pts','mar_pfld']}
    cap=cv2.VideoCapture(str(DROZY/'videos_i8'/f'{name}.mp4'))
    if not cap.isOpened():raise RuntimeError('Cannot open '+name)
    canvas=np.zeros((640,640,3),np.uint8);box=None;score=0.;index=-1;sample=0
    try:
        while index<last:
            ok=cap.grab()
            if not ok:raise RuntimeError('Unexpected end of video '+name)
            index+=1
            if index not in wanted:continue
            ok,frame=cap.retrieve()
            if not ok:raise RuntimeError('Decode failed '+name)
            h,w=frame.shape[:2];det_run=sample%2==0
            if det_run:
                canvas[:]=0;canvas[:h,:w]=frame;_,faces=detector.detect(canvas)
                if faces is not None and len(faces):
                    f=max(faces,key=lambda row:row[2]*row[3]);box=(f[0],f[1],f[0]+f[2],f[1]+f[3]);score=float(f[14])
                else:box=None;score=0.
            sample+=1
            row=dict(t=ft[index],frame=index,det_run=det_run,face=box is not None,score=score,
                     box=np.full(4,np.nan),pts=np.full((68,2),np.nan),mar_pfld=np.nan)
            if box is not None:
                x1,y1,x2,y2=mod.make_crop(box,w,h)
                if x2-x1>8 and y2-y1>8:
                    crop=cv2.resize(frame[y1:y2,x1:x2],(112,112),interpolation=cv2.INTER_LINEAR)
                    x=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)/255
                    points=pfld.run(None,{'input':x.transpose(2,0,1)[None]})[0].reshape(68,2)
                    points=points*[x2-x1,y2-y1]+[x1,y1]
                    row.update(box=np.array(box,float),pts=points,mar_pfld=mod.aspect8(points,60))
            for k in cols:cols[k].append(row[k])
    finally:cap.release()
    arrays={k:np.asarray(v) for k,v in cols.items()}
    assert np.array_equal(arrays['frame'],want) and np.all(arrays['t']<cutoff)
    dest=OUT/('probe_1-1.npz' if probe else f'raw/{name}.npz')
    np.savez_compressed(dest,**arrays,sample_hz=12.,cutoff_s=cutoff,eye_inference_enabled=False)
    return dict(key=name,cutoff=cutoff,elapsed_s=time.monotonic()-start,samples=len(want),
                valid_landmark_fraction=float(np.isfinite(arrays['pts'][:,30,0]).mean()),
                last_source_s=float(arrays['t'][-1]),output_sha=sha(dest))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'raw').mkdir(exist_ok=True)
    assert sha(PFLD)=='a392fc03fbdbef4cf9a77d3a8bc90a166baa2cba83b968494b38dcfefb5330af'
    assert sha(YUNET)=='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
    if args.probe:
        result=extract('1-1',10,True);dump(OUT/'probe.json',result);print(json.dumps(result),flush=True);return
    if not (OUT/'protocol.json').exists():raise RuntimeError('Register protocol before extraction')
    if (OUT/'extraction_manifest.json').exists() or any((OUT/'raw').glob('*.npz')):
        raise RuntimeError('Existing extraction outputs; refusing to overwrite')
    mod=original_module();files=[PFLD,YUNET,ORIGINAL/'extract.py',ORIGINAL/'features.py',DROZY/'KSS.txt']
    files.extend([Path(__file__),OUT/'protocol.json'])
    old=POC/'outputs/kss_future_combination_20261208_run01'
    files.extend(p for p in old.iterdir() if p.is_file())
    files.extend(POC/'outputs/phong_fair_comparison_v3_20261205/input'/n for n in ['study_bags.pkl','study_bags.provenance.json'])
    for key in mod.SESSIONS:files.extend([DROZY/'timestamps'/f'{key}.txt',DROZY/'pvt-rt'/f'{key}.csv',DROZY/'videos_i8'/f'{key}.mp4'])
    dump(OUT/'protected_manifest_before.json',{str(p):sha(p) for p in files})
    metadata=dict(status='running',cutoff_s=180,sessions=mod.SESSIONS,
        models={str(PFLD):sha(PFLD),str(YUNET):sha(YUNET)},
        runtime=dict(opencv=cv2.__version__,onnxruntime=ort.__version__,numpy=np.__version__),
        caveat='Camera model hashes match Kaggle manifest; library versions differ. No claim of bit-identical extraction.',
        modification='Original sampling/crop/detector/landmark formulas, truncated before180s; eye model omitted because not used by10camera features')
    dump(OUT/'extraction_manifest.json',metadata)
    results=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(extract,key,180):key for key in mod.SESSIONS}
        for job in as_completed(jobs):
            result=job.result();results.append(result)
            print('EXTRACT',len(results),'/36',json.dumps(result),flush=True)
            dump(OUT/'extraction_progress.json',dict(done=len(results),total=36,results=results))
    metadata.update(status='complete',results=sorted(results,key=lambda r:tuple(map(int,r['key'].split('-')))))
    dump(OUT/'extraction_manifest.json',metadata)

if __name__=='__main__':main()
