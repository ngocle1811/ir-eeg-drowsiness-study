import csv
import importlib.util
import time

import cv2
import numpy as np
import torch

from data import Dataset,eye_box,crop,EYES
from networks import CameraScreening
from utils import ROOT,HERE,OLD,SOURCE,CFG,read,save,sha,now

def load_old(name):
    spec=importlib.util.spec_from_file_location('e0e2_'+name,OLD/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def preflight(out):
    start=time.perf_counter();torch.set_num_threads(CFG['cpu_threads']);d=Dataset(out)
    assert read(out/'prepare_summary.json')['additional_old_common_lost']==[]
    assert read(out/'splits.json')==read(SOURCE/'splits.json')
    assert read(out/'master_windows.json')==read(SOURCE/'master_windows.json')
    assert len(d.rows)==558 and set(d.groups)==set(range(1,15))
    assert read(SOURCE/'verification.json')['passed']
    raw=np.load(SOURCE/'camera_arrays.npz');checked=ears=0;pixelchecks=[];frameinfo={}
    for key in dict.fromkeys(r['key'] for r in d.master if r['label']>=0):
        local=[r for r in d.master if r['key']==key and r['label']>=0];r0=local[0]
        pts=np.loadtxt(ROOT/r0['source_landmarks']).reshape(-1,68,2);ts=np.loadtxt(ROOT/r0['source_timestamp'])[:,-1]/1000
        frameinfo[key]=(pts,ts)
        for r in local:
            ix=np.array(r['frame_indices_30']);target=np.array(r['targets_30_s']);actual=ts[ix];c=r['cache_index']
            assert np.array_equal(actual,np.array(r['actual_frame_times_30_s']))
            assert np.array_equal(ix,np.searchsorted(ts,target,side='right')-1)
            assert (actual<=target).all() and (actual<r['score_time_s']).all()
            valid=np.load(out/'eye_valid.npy',mmap_mode='r')[c]
            assert (actual[valid.any(1)]>=r['history_start_30_s']).all()
            assert ((target-actual)[valid.any(1)]<=.1+1e-9).all()
            for e,(name,a,b) in enumerate(EYES):
                p=pts[ix];v=np.linalg.norm(p[:,a+1]-p[:,a+5],axis=1)+np.linalg.norm(p[:,a+2]-p[:,a+4],axis=1)
                expected=v/(2*np.linalg.norm(p[:,a]-p[:,b],axis=1));old=raw['geometry'][c,:,e];good=np.isfinite(old)
                assert np.allclose(old[good],expected[good],atol=1e-7,rtol=0);ears+=int(good.sum())
            checked+=150
        # Independent seek/re-decode and pixel comparison for every eligible session.
        r=next((r for r in local if r['common_valid']),local[0]);j=75;i=r['frame_indices_30'][j]
        cap=cv2.VideoCapture(str(ROOT/r['source_video']));cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read();cap.release();assert ok
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        for e,(name,a,b) in enumerate(EYES):
            box,reason=eye_box(pts[i],a,b)
            if box and raw['image_valid'][r['cache_index'],j]:assert np.array_equal(crop(gray,box),d.images[r['cache_index'],j,e])
        pixelchecks.append(dict(key=key,window_id=r['window_id'],frame_index=i,exact_pixel_match=True))
    for fold in read(out/'splits.json'):
        te=set(d.groups[fold['test']]);dev=set(d.groups[fold['development']]);assert not te&dev
        assert te==set(fold['test_subjects']) and dev==set(fold['development_subjects'])
        for inner in fold['inner']:
            tr=set(d.groups[inner['train']]);va=set(d.groups[inner['validation']]);assert not tr&va and tr|va==dev and not (tr|va)&te
            assert tr==set(inner['train_subjects']) and va==set(inner['validation_subjects'])
            assert all(set(d.y[i])=={0,1} for i in [inner['train'],inner['validation'],fold['test']])
    tracecount=0
    # Verify the entire per-eye trace against the original annotations, not only example images.
    with (out/'eye_frame_trace.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            pts,ts=frameinfo[r['key']];i=int(r['frame_index']);e=0 if r['eye']=='left' else 1;_,a,b=EYES[e]
            box,reason=eye_box(pts[i],a,b)
            assert __import__('json').loads(r['box_xyxy'])==box
            assert float(r['actual_time_s'])==ts[i]
            assert int(r['landmark_line_1based'])==i+1==int(r['timestamp_line_1based'])
            if r['technical_valid']=='True':assert reason=='ok' and raw['image_valid'][int(r['cache_index']),int(r['sample_index'])]
            tracecount+=1
    assert tracecount==591*150*2
    tr=np.array(read(out/'splits.json')[0]['inner'][0]['train']);norm=d.fit_normalizer(tr,'E30');x,m=d.batch(tr[:2],'E30',norm)
    assert x.shape==(2,150,2,16,32) and m.shape==(2,150,2)
    assert torch.isfinite(x).all();net=CameraScreening();z=net(x,m);assert z.shape==(2,2) and torch.isfinite(z).all()
    # A missing image must not enter the encoder as an apparent black/closed eye signal.
    fake=x.clone();missing=torch.ones_like(m);fake[:]=0
    with torch.inference_mode():
        a=net(fake,missing);fake[:]=123.;b=net(fake,missing)
    assert torch.equal(a,b),'Masked encoder features must be identical regardless of missing pixel values'
    assert d.images.dtype==np.uint8 and 0<=int(d.images.min())<=int(d.images.max())<=255
    assert ((np.asarray(d.images[d.cache])[~d.eye_valid])==0).all()
    # Audit every reused baseline training population, epochs, thresholds, normalization provenance.
    baseline=[];selected=read(SOURCE/'selected_configurations.json')
    for fold in read(out/'splits.json'):
        fid=fold['fold']
        for mode in ['G30','I30','logistic']:
            conf=next(r for r in selected if r['fold']==fid and r['model']==mode)
            for seed in ([0] if mode=='logistic' else CFG['evaluation_seeds']):
                prefix=SOURCE/'evaluation'/f'fold{fid}_{mode}_seed{seed}';done=read(prefix.with_suffix('.done.json'));info=done['resources']
                assert set(info['fit_subjects'])==set(fold['development_subjects'])
                assert done['threshold']==conf['threshold']
                if mode!='logistic':
                    assert info['fit_indices']==fold['development'] and info['epoch']==conf['refit_epochs']
                    assert info['normalizer']['fit_subjects']==fold['development_subjects']
                pred=read(prefix.with_suffix('.predictions.json'))
                assert {r['window_id'] for r in pred}=={d.rows[i]['window_id'] for i in fold['test']}
                for r in pred:
                    original=next(q for q in d.rows if q['window_id']==r['window_id'])
                    assert all(r[k]==original[k] for k in ['subject','session','key','kss','label','score_time_s'])
                weights=prefix.with_suffix('.joblib' if mode=='logistic' else '.pt')
                baseline.append(dict(fold=fid,model=mode,seed=seed,windows=len(pred),threshold=done['threshold'],
                    weights=weights.relative_to(ROOT).as_posix(),weights_sha256=sha(weights),
                    predictions_sha256=sha(prefix.with_suffix('.predictions.json')),fit_subjects=info['fit_subjects'],reuse_allowed=True))
    save(out/'baseline_reuse_audit.json',dict(time_utc=now(),runs=baseline,same_558=True,same_master=True,same_splits=True,
        old_verification_passed=True,source_protocol_sha256=sha(OLD/'protocol.json'),source_verification_sha256=sha(SOURCE/'verification.json'),
        reason='No new old558 windows lost; unchanged populations, frame indices, EAR, training preprocessing and selection. Reuse without retraining; replay in final verify.'))
    result=dict(passed=True,frame_targets=checked,source_EAR_values=ears,eye_trace_rows=tracecount,source_sessions=len(pixelchecks),
        pixel_checks=pixelchecks,input_shape=list(x.shape),mask_shape=list(m.shape),parameters=sum(p.numel() for p in net.parameters()),
        no_subject_overlap=True,both_classes=True,no_future_frames=True,same_source_frames=True,explicit_missing_flags=True,
        missing_pixels_do_not_change_score=True,same_558=True,baseline_audited_runs=len(baseline),seconds=time.perf_counter()-start)
    save(out/'preflight.json',result);print('preflight_passed',result,flush=True)
