"""Fresh-process two-eye ELG desktop latency, with frozen input samples."""
import ctypes
import platform
import sys
import time
from ctypes import wintypes

import cv2
import dlib
import numpy as np
import tensorflow as tf

from .run_elg_eye_20261115 import OUT,read,write
from .elg_tf_runner import Runner
from .elg_eye_reference import prepare_eye,to_source


def memory():
    class PMC(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    c=PMC();c.cb=ctypes.sizeof(c);get=ctypes.windll.kernel32.GetCurrentProcess;get.restype=wintypes.HANDLE
    fn=ctypes.windll.psapi.GetProcessMemoryInfo;fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
    assert fn(get(),ctypes.byref(c),c.cb)
    return dict(working_set_bytes=c.WorkingSetSize,peak_working_set_bytes=c.PeakWorkingSetSize)


def main():
    cv2.setNumThreads(2);before=memory();runner=Runner();after=memory()
    predictor=dlib.shape_predictor(str(OUT/'models/shape_predictor_5_face_landmarks.dat'))
    samples=[r for r in read(OUT/'sample_manifest.json') if r['face_box_xywh'] is not None][:12]
    grays=[cv2.cvtColor(cv2.imread(str(OUT/r['image'])),cv2.COLOR_BGR2GRAY) for r in samples]
    values=[]
    def one(j):
        r=samples[j];gray=grays[j];x,y,w,h=r['face_box_xywh']
        rect=dlib.rectangle(int(np.floor(x)),int(np.floor(y)),int(np.ceil(x+w-1)),int(np.ceil(y+h-1)))
        t0=time.perf_counter();shape=predictor(gray,rect);pts=np.array([[shape.part(i).x,shape.part(i).y] for i in range(5)])
        t1=time.perf_counter();prepared=[prepare_eye(gray,pts[[2,3]],True),prepare_eye(gray,pts[[0,1]],False)]
        inputs=np.stack([x[0] for x in prepared]);t2=time.perf_counter();p,_=runner.infer(inputs);t3=time.perf_counter()
        for j,v in enumerate(prepared):to_source(p[j],v[2])
        t4=time.perf_counter()
        return dict(dlib5_ms=1000*(t1-t0),prepare_two_eyes_ms=1000*(t2-t1),model_two_eyes_ms=1000*(t3-t2),reproject_ms=1000*(t4-t3),total_ms=1000*(t4-t0))
    for j in range(24):one(j%len(samples))
    for j in range(120):values.append(one(j%len(samples)))
    result=dict(warmups=24,iterations=120,unit='milliseconds per source frame / pair of two eyes',
        stats={k:dict(median_ms=float(np.median([v[k] for v in values])),p95_ms=float(np.percentile([v[k] for v in values],95))) for k in values[0]},
        raw_iterations=values,memory_before_session=before,memory_after_session=after,memory_after_measurement=memory(),
        memory_scope='Whole isolated Python/TensorFlow process, graph, Dlib5 predictor, 12 grayscale frames. Not model-only allocations.',
        includes='Dlib5 corners on supplied YuNet rectangle, two-eye crop/equalization, pair inference returning heatmaps and points, source reprojection.',
        excludes='camera, decode, YuNet face detection, eye-image classifier, rendering; not full system or target board',
        environment=dict(python=sys.version,tensorflow=tf.__version__,opencv=cv2.__version__,dlib=dlib.__version__,processor=platform.processor(),platform=platform.platform(),tf_threads=[2,1]),
        sample_ids=[[r['source_id'],r['frame_index']] for r in samples],board_measured=False)
    write(OUT/'benchmark.json',result);print('BENCHMARK',result['stats'],result['memory_after_measurement'],flush=True);runner.close()


if __name__=='__main__':main()
