"""YuNet ONNX decode follows OpenCV 4.10 face_detect.cpp; video decode stays CPU."""
import os,time,json
from pathlib import Path
import numpy as np
import cv2,onnxruntime as ort
ORT_SESSION=ort.InferenceSession
HOME=Path(__file__).parent

def session(path,gpu=True,options=None):
    options=options or ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    requested=['CUDAExecutionProvider','CPUExecutionProvider'] if gpu and 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
    try:s=ORT_SESSION(str(path),options,providers=requested)
    except Exception as exc:
        print('GPU_INIT_FALLBACK',Path(path).name,str(exc)[:250],flush=True)
        s=ORT_SESSION(str(path),options,providers=['CPUExecutionProvider'])
    print('MODEL',Path(path).name,s.get_providers(),flush=True)
    return s

class YuNet:
    def __init__(self,path,gpu=True):self.s=session(path,gpu);self.input=self.s.get_inputs()[0].name
    def detect(self,image):
        out=dict(zip([x.name for x in self.s.get_outputs()],self.s.run(None,{self.input:cv2.dnn.blobFromImage(image)})))
        faces=[]
        for stride in [8,16,32]:
            score=np.sqrt(np.clip(out[f'cls_{stride}'].reshape(-1),0,1)*np.clip(out[f'obj_{stride}'].reshape(-1),0,1))
            ids=np.flatnonzero(score>=.60)
            if not len(ids):continue
            bbox=out[f'bbox_{stride}'].reshape(-1,4)[ids];kps=out[f'kps_{stride}'].reshape(-1,10)[ids]
            cols=image.shape[1]//stride;r,c=np.divmod(ids,cols)
            wh=np.exp(bbox[:,2:])*stride;ctr=(bbox[:,:2]+np.c_[c,r])*stride
            points=(kps.reshape(-1,5,2)+np.c_[c,r][:,None,:])*stride
            faces.append(np.c_[ctr-wh/2,wh,points.reshape(-1,10),score[ids]].astype(np.float32))
        if not faces:return 1,None
        faces=np.concatenate(faces)
        if len(faces)>1:
            keep=np.asarray(cv2.dnn.NMSBoxes(faces[:,:4].astype(int).tolist(),faces[:,14].tolist(),.60,.30,eta=1.,top_k=50)).reshape(-1)
            faces=faces[keep]
        return 1,faces if len(faces) else None

def validate_detector(det,reference,frame):
    _,a=det.detect(frame);_,b=reference.detect(frame)
    if (a is None)!=(b is None):return False,None
    if a is None:return True,0.
    a=max(a,key=lambda x:x[2]*x[3]);b=max(b,key=lambda x:x[2]*x[3])
    error=float(np.max(abs(a[:4]-b[:4])))
    return error<=.5,error

class Capture:
    def __init__(self,path):self.cap=cv2.VideoCapture(str(path));self.n=0;self.start=time.time()
    def grab(self):
        ok=self.cap.grab();self.n+=int(ok)
        if ok and self.n%1800==0:print('VIDEO_PROGRESS',self.n,'frames',round(time.time()-self.start),'s',flush=True)
        return ok
    def __getattr__(self,n):return getattr(self.cap,n)

def smoke(out,gpu=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pf=session(HOME/'models/pfld_pruned16.onnx',gpu)
    y=pf.run(None,{pf.get_inputs()[0].name:np.zeros((1,3,112,112),np.float32)})[0]
    assert y.shape==(1,136) and np.isfinite(y).all()
    eye=session(HOME/'models/open_closed_eye_logits.onnx',False)
    e=eye.run(None,{eye.get_inputs()[0].name:np.zeros((1,3,32,32),np.float32)})[0];assert e.size==2 and np.isfinite(e).all()
    det=YuNet(HOME/'models/face_detection_yunet_2023mar.onnx',gpu);det.detect(np.zeros((640,640,3),np.uint8))
    result=dict(pfld=pf.get_providers(),yunet=det.s.get_providers(),eye=eye.get_providers(),pfld_shape=list(y.shape),finite=True,video_decode='CPU',gpu_fallback_to_cpu_allowed=True)
    (out/'startup_check.json').write_text(json.dumps(result,indent=2));return result

def extract_one(task):
    data,out,key,gpu=task
    import legacy_runner as r
    r.setup(data,out)
    import extract as e
    e.DROZY=str(data);e.OUT=str(Path(out)/'features');e.PFLD_ONNX=str(HOME/'models/pfld_pruned16.onnx');e.EYE_ONNX=str(HOME/'models/open_closed_eye_logits.onnx');e.YUNET_ONNX=str(HOME/'models/face_detection_yunet_2023mar.onnx')
    source_detector=cv2.FaceDetectorYN.create(e.YUNET_ONNX,'',(640,640),.6,.3,50)
    detector=YuNet(e.YUNET_ONNX,gpu)
    # Check actual initial frames against original detector before switching detector implementation.
    cap=cv2.VideoCapture(str(Path(data)/'videos_i8'/f'{key}.mp4'));checks=[]
    for frame_index in [0,300,900]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index);ok,frame=cap.read()
        if not ok:continue
        canvas=np.zeros((640,640,3),np.uint8);canvas[:frame.shape[0],:frame.shape[1]]=frame
        passed,error=validate_detector(detector,source_detector,canvas);checks.append(dict(frame=frame_index,passed=passed,max_box_error_px=error))
    cap.release()
    if not checks or not all(q['passed'] for q in checks):
        print('YUNET_REFERENCE_FALLBACK',key,checks,flush=True);detector=source_detector
    original_detector=e.cv2.FaceDetectorYN;original_cap=e.cv2.VideoCapture;original_ort=e.ort.InferenceSession
    class Factory:
        @staticmethod
        def create(*a,**kw):return detector
    class ProgressCapture:
        def __init__(self,path):self.cap=original_cap(path);self.n=0;self.start=time.time()
        def grab(self):
            ok=self.cap.grab();self.n+=int(ok)
            if ok and self.n%1800==0:print('VIDEO_PROGRESS',key,self.n,round(time.time()-self.start),'s',flush=True)
            return ok
        def __getattr__(self,n):return getattr(self.cap,n)
    providers=[]
    def ort_factory(path,options=None,**kw):
        s=session(path,gpu and Path(path).name=='pfld_pruned16.onnx',options);providers.append(dict(model=Path(path).name,providers=s.get_providers()));return s
    e.cv2.FaceDetectorYN=Factory;e.cv2.VideoCapture=ProgressCapture;e.ort.InferenceSession=ort_factory
    start=time.time()
    try:result=e.process(key)
    finally:e.cv2.FaceDetectorYN=original_detector;e.cv2.VideoCapture=original_cap;e.ort.InferenceSession=original_ort
    path=Path(e.OUT)/f'{key}.npz';assert r.valid_feature(path),f'Invalid features {path}'
    with np.load(path) as z:record=dict(key=key,seconds=time.time()-start,n_samples=len(z['t']),face_fraction=float(z['face'].mean()),providers=providers,detector_checks=checks,yunet_runtime='ORT' if isinstance(detector,YuNet) else 'OpenCV_CPU',sha256=r.sha(path),result=result)
    r.dump(Path(out)/'extract_records'/f'{key}.json',record);return record
