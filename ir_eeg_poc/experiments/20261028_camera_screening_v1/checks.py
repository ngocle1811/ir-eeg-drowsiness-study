import time

import cv2
import numpy as np
import torch

from data import Dataset
from networks import CameraScreening
from utils import ROOT,CFG,read,save


def preflight(out):
    start=time.perf_counter();d=Dataset(out);splits=read(out/'splits.json')
    checked=0;raw_values=0
    for s in read(out/'session_inventory.json'):
        if not s['camera_eligible']:
            continue
        ts=np.loadtxt(ROOT/s['timestamp'])[:,-1]/1000
        pts=np.loadtxt(ROOT/s['landmarks']).reshape(-1,68,2)
        for r in [r for r in d.master if r['key']==s['key']]:
            ix=np.array(r['frame_indices_30']);target=np.array(r['targets_30_s']);actual=ts[ix]
            assert np.allclose(actual,r['actual_frame_times_30_s'],atol=0,rtol=0)
            assert np.all(actual<=target) and np.all(actual<r['score_time_s'])
            assert np.array_equal(ix[-25:],r['frame_indices_5'])
            assert np.allclose(target[-25:],r['targets_5_s'],atol=0,rtol=0)
            assert np.all(np.diff(ix)>=0)
            # Confirm latest-past selection independently by checking the next frame.
            nxt=np.minimum(ix+1,len(ts)-1)
            assert np.all((nxt==ix)|(ts[nxt]>target))
            p=pts[ix];cache=r['cache_index'];a=np.load(out/'camera_arrays.npz')['geometry'][cache]
            for j,(h,v) in enumerate([((42,45),((43,47),(44,46))),((36,39),((37,41),(38,40)))]):
                width=np.sqrt(np.square(p[:,h[0]]-p[:,h[1]]).sum(1))
                numer=sum(np.sqrt(np.square(p[:,b]-p[:,c]).sum(1)) for b,c in v)
                expected=numer/(2*width)
                good=np.isfinite(a[:,j])
                assert np.allclose(a[good,j],expected[good],atol=1e-7,rtol=0)
                raw_values+=int(good.sum())
            checked+=150
    for fold in splits:
        te=set(fold['test_subjects']);dev=set(fold['development_subjects'])
        assert not te&dev and te|dev==set(range(1,15))
        for inner in fold['inner']:
            tr=set(inner['train_subjects']);va=set(inner['validation_subjects'])
            assert not tr&va and tr|va==dev and not (tr|va)&te
            assert all(len(np.unique(d.y[ix]))==2 for ix in [inner['train'],inner['validation'],fold['test']])
    # Re-decode a frame from representative sessions; compare pixels with saved cache.
    cropchecks=[]
    for key in ['1-1','4-2','14-3']:
        r=next(r for r in d.rows if r['key']==key and r['image_valid_fraction_30']==1.)
        j=75;i=r['frame_indices_30'][j];pts=np.loadtxt(ROOT/r['source_landmarks']).reshape(-1,68,2)[i]
        cap=cv2.VideoCapture(str(ROOT/r['source_video']));assert cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,img=cap.read();cap.release();assert ok
        mn=pts.min(0);mx=pts.max(0);c=(mn+mx)/2;side=max(mx-mn)*1.25
        x0,y0=(c-side/2).astype(int);x1,y1=(c+side/2).astype(int)
        expected=cv2.resize(cv2.cvtColor(img[max(y0,0):min(y1,424),max(x0,0):min(x1,512)],cv2.COLOR_BGR2GRAY),(64,64),interpolation=cv2.INTER_AREA)
        assert np.array_equal(expected,d.images[r['cache_index'],j])
        cropchecks.append(dict(window_id=r['window_id'],frame_index=i,exact_pixel_match=True))
    tr=np.array(splits[0]['inner'][0]['train']);batch=tr[:2]
    shapes={}
    for mode in ['I5','G5','I30','G30']:
        norm=d.fit_normalizer(tr,mode)
        assert set(norm['fit_subjects'])==set(d.groups[tr])
        x,m=d.batch(batch,mode,norm);assert torch.isfinite(x).all()
        net=CameraScreening(mode);z=net(x,m);assert z.shape==(2,2) and torch.isfinite(z).all()
        shapes[mode]=dict(shape=list(x.shape),mask_shape=list(m.shape) if m is not None else None,
                          parameters=sum(p.numel() for p in net.parameters()))
    result=dict(passed=True,checked_frame_targets=checked,checked_EAR_values=raw_values,crop_checks=cropchecks,
        subject_disjoint=True,both_classes_every_required_partition=True,no_future_frames=True,
        image_and_geometry_same_original_frame=True,finite_model_inputs=True,input_shapes=shapes,seconds=time.perf_counter()-start)
    save(out/'preflight.json',result);print('preflight',result,flush=True)


if __name__=='__main__':
    from utils import HERE
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HERE/'artifacts')
    preflight(parser.parse_args().out.resolve())
