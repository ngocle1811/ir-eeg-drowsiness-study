"""Exercise the webcam scheduler with a simulated clock/device; never opens hardware."""
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import live_runtime as L
from common_runtime import *


def main():
    source=load(PREFIX/'raw/1-1.npz')
    clock=SimpleNamespace(now=0.)
    live=L.LiveSession()
    class Event:
        stopped=False
        def clear(self):self.stopped=False
        def set(self):self.stopped=True
        def is_set(self):return self.stopped
        def wait(self,seconds):clock.now+=seconds
    live.stop_event=Event()
    class FakeCamera:
        released=False
        def __init__(self,*args):pass
        def set(self,*args):pass
        def isOpened(self):return True
        def read(self):
            clock.now+=1/30
            if clock.now>=181:live.stop_event.set()
            return True,np.zeros((32,32,3),np.uint8)
        def release(self):self.released=True
    class FakeExtractor:
        def sample(self,frame,t,index):
            i=min(len(source['t'])-1,int(np.searchsorted(source['t'],t)))
            row={k:source[k][i] for k in ('frame','det_run','face','score','box','pts','mar_pfld')}
            row['t']=t
            clock.now+=.002
            return row,frame
    original_read=L.read
    def fake_read(path):
        if str(path).endswith('frozen120.json'):
            return dict(model=dict(beta=[0.]*10,intercept=0.),threshold=.5)
        return original_read(path)
    with tempfile.TemporaryDirectory(prefix='kss_scheduler_') as td:
        with patch.object(L,'OUT',Path(td)),patch.object(L,'FrameExtractor',FakeExtractor),\
             patch.object(L.cv2,'VideoCapture',FakeCamera),patch.object(L,'read',fake_read),\
             patch.object(L,'sha',lambda p:'simulated_model'),\
             patch.object(L,'time',SimpleNamespace(perf_counter=lambda:clock.now)):
            live._run(0,False)
        state=live.snapshot()
        assert state['status']=='stopped',state
        assert [r['t'] for r in state['decisions']]==[120,150,180]
        assert all(r['available'] for r in state['decisions'])
        assert all(r['published_s']>=r['t'] for r in state['decisions'])
        profile=read(Path(td)/'webcam_sessions/personal_reference.json')
        assert profile['reference']['ready_s']<=120
        dirs=[p for p in (Path(td)/'webcam_sessions').iterdir() if p.is_dir()]
        assert len(dirs)==1 and (dirs[0]/'landmarks.npz').exists()
    dump(OUT/'scheduler_verification.json',dict(status='passed',simulated_device=True,
        physical_camera_opened=False,decision_times=[120,150,180],profile_saved=True,
        publication_after_decision=True,logs_saved=True,
        limitation='Verifies scheduling/control only; not real camera quality or latency.'))
    print('SCHEDULER PASSED: 120/150/180; no hardware opened',flush=True)


if __name__=='__main__':main()
