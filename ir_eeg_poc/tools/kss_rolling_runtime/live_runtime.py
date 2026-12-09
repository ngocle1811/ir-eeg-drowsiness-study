"""Opt-in webcam research demo. Camera opens only after an explicit start request."""
from feature_engine import *
import threading
import cv2
import onnxruntime as ort
from datetime import datetime


class FrameExtractor:
    def __init__(self):
        cv2.setNumThreads(1)
        so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
        self.pfld=ort.InferenceSession(str(E.PFLD),so,providers=['CPUExecutionProvider'])
        self.det=cv2.FaceDetectorYN.create(str(E.YUNET),'',(640,640),.6,.3,50)
        self.original=E.original_module();self.box=None;self.confidence=0.

    def sample(self,frame,t,index):
        h,w=frame.shape[:2]
        if max(h,w)>640:
            ratio=640/max(h,w);frame=cv2.resize(frame,(round(w*ratio),round(h*ratio)))
            h,w=frame.shape[:2]
        detector_run=index%2==0
        if detector_run:
            canvas=np.zeros((640,640,3),np.uint8);canvas[:h,:w]=frame
            _,faces=self.det.detect(canvas)
            if faces is not None and len(faces):
                f=max(faces,key=lambda row:row[2]*row[3]);self.box=(f[0],f[1],f[0]+f[2],f[1]+f[3]);self.confidence=float(f[14])
            else:self.box=None;self.confidence=0.
        row=dict(t=t,frame=index,det_run=detector_run,face=self.box is not None,score=self.confidence,
                 box=np.full(4,np.nan),pts=np.full((68,2),np.nan),mar_pfld=np.nan)
        if self.box is not None:
            x1,y1,x2,y2=self.original.make_crop(self.box,w,h)
            if x2-x1>8 and y2-y1>8:
                crop=cv2.resize(frame[y1:y2,x1:x2],(112,112),interpolation=cv2.INTER_LINEAR)
                x=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)/255
                pts=self.pfld.run(None,{'input':x.transpose(2,0,1)[None]})[0].reshape(68,2)
                pts=pts*[x2-x1,y2-y1]+[x1,y1]
                row.update(box=np.array(self.box,float),pts=pts,mar_pfld=self.original.aspect8(pts,60))
        return row,frame


class LiveSession:
    def __init__(self):
        self.lock=threading.RLock();self.thread=None;self.stop_event=threading.Event()
        self.jpeg=None;self.state=dict(running=False,status='idle',elapsed_s=0,decisions=[])

    def start(self,device=0,retained=False):
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError('Camera đang chạy.')
            self.stop_event.clear();self.jpeg=None
            self.state=dict(running=True,status='starting',elapsed_s=0,decisions=[])
            self.thread=threading.Thread(target=self._run,args=(device,retained),daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=4)

    def snapshot(self):
        with self.lock:return json.loads(json.dumps(self.state))

    def _run(self,device,retained):
        cap=None;columns={k:[] for k in ('t','frame','det_run','face','score','box','pts','mar_pfld')}
        run=OUT/'webcam_sessions'/datetime.now().strftime('%Y%m%dT%H%M%S_%f')
        run.mkdir(parents=True);profile=OUT/'webcam_sessions'/'personal_reference.json'
        decisions=[];timing=[];reference=None;using_retained=False
        try:
            export=read(OUT/'exports/frozen120.json')
            model=export['model'];threshold=export['threshold']
            if retained and profile.exists():
                saved=read(profile)
                if saved['device']!=device:raise ValueError('Mốc đã lưu thuộc camera khác. Hãy bỏ chọn dùng lại mốc.')
                if saved['model_sha']!=sha(OUT/'exports/frozen120.json'):raise ValueError('Mốc đã lưu thuộc phiên bản mô hình khác. Hãy bỏ chọn dùng lại mốc.')
                reference=saved['reference'];using_retained=True
            extractor=FrameExtractor();cap=cv2.VideoCapture(device,cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            if not cap.isOpened():raise RuntimeError('Không mở được camera đã chọn. Hãy kiểm tra số camera và ứng dụng khác đang dùng nó.')
            origin=time.perf_counter();next_sample=0.;next_decision=120.;index=0
            while not self.stop_event.is_set():
                now=time.perf_counter()-origin
                if now<next_sample:
                    self.stop_event.wait(min(next_sample-now,.05));continue
                ok,frame=cap.read();captured=time.perf_counter()-origin
                if not ok:raise RuntimeError('Camera ngừng gửi hình. Phiên đã dừng và nhật ký được lưu.')
                row,display=extractor.sample(frame,captured,index)
                for k in columns:columns[k].append(row[k])
                index+=1
                published=time.perf_counter()-origin
                # Keep a wall-clock sampling grid instead of adding capture delay each cycle.
                next_sample=(np.floor(published*12)+1)/12
                timing.append(dict(t=captured,processing_ms=(published-captured)*1000))
                ok,jpg=cv2.imencode('.jpg',display,[cv2.IMWRITE_JPEG_QUALITY,75])
                with self.lock:
                    if ok:self.jpeg=jpg.tobytes()
                    self.state.update(status='observing',elapsed_s=published,samples=index,
                        reference='retained' if using_retained else 'current_session',
                        processing_ms=timing[-1]['processing_ms'],next_decision_s=next_decision,
                        mean_sample_hz=index/max(published,1e-6))
                if published>=next_decision:
                    raw={k:np.asarray(v) for k,v in columns.items()}
                    # Never let a frame after the decision influence its personal reference.
                    if reference is None:
                        reference=reference_from(raw,next_decision)
                        if reference is not None:
                            dump(profile,dict(device=device,reference=reference,run=str(run),
                                model_sha=sha(OUT/'exports/frozen120.json'),
                                note='Observed personal reference; not assumed alert. Reuse only for same person and setup.'))
                    result=rolling_vector(raw,next_decision,reference,using_retained)
                    decision=dict(t=next_decision,published_s=time.perf_counter()-origin,
                        available=result['available'],reason=result['reason'],quality=result.get('quality',[]))
                    if result['available']:
                        p=float(score(model,result['x']))
                        decision.update(score=p,threshold=threshold,high=bool(p>=threshold),x=result['x'].tolist())
                    decisions.append(decision);dump(run/'decisions.json',decisions)
                    next_decision+=30
                    with self.lock:self.state['decisions']=decisions[-20:].copy()
                # Research capture bounds memory; long-term deployment requires a bounded streaming feature buffer.
                if published>=3600:break
            with self.lock:self.state.update(running=False,status='stopped')
        except Exception as exc:
            with self.lock:self.state.update(running=False,status='error',error=str(exc))
        finally:
            if cap is not None:cap.release()
            dump(run/'status.json',self.snapshot())
            dump(run/'timing.json',timing)
            if columns['t']:np.savez_compressed(run/'landmarks.npz',**{k:np.asarray(v) for k,v in columns.items()})
