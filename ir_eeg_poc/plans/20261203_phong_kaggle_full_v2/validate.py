"""Local CPU validation; synthetic fixtures are never reported as research results."""
import os,sys,ast,json,pickle,tempfile,shutil,zipfile,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).parent
sys.path.insert(0,str(P/'original'))
import legacy_runner as r
O=Path('D:/test_cam/ir_eeg_poc/outputs/phong_full_v2_validation_20261203');O.mkdir(exist_ok=True)
DATA=Path('D:/test_cam/ir_eeg_poc/data/DROZY')
f,p=r.setup(DATA,O);r.verify_source();r.check_grid()
assert 'torch' not in sys.modules
import accelerated as accel
smoke=accel.smoke(O,False)
import cv2,extract as ex
cap=cv2.VideoCapture(str(DATA/'videos_i8/1-1.mp4'));ok,image=cap.read();cap.release();assert ok
canvas=np.zeros((640,640,3),np.uint8);canvas[:image.shape[0],:image.shape[1]]=image
ref=cv2.FaceDetectorYN.create(str(P/'models/face_detection_yunet_2023mar.onnx'),'',(640,640),.6,.3,50)
det=accel.YuNet(P/'models/face_detection_yunet_2023mar.onnx',False)
passed,box_error=accel.validate_detector(det,ref,canvas);assert passed,box_error
# Actual EDF/PVT calculation with the new dependency environment.
edges,priv=p.session_priv('1-1');assert edges.shape==(19,2) and priv.shape==(19,14) and np.isfinite(priv).all()

with tempfile.TemporaryDirectory(prefix='phong_v2_') as tmp:
    tmp=Path(tmp)
    for d in ['videos_i8','timestamps','annotations-auto','pvt-rt']:(tmp/d).mkdir()
    n=121;h,w=image.shape[:2]
    writer=cv2.VideoWriter(str(tmp/'videos_i8/1-1.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30.,(w,h));assert writer.isOpened()
    for _ in range(n):writer.write(image)
    writer.release()
    import datetime as dt
    t0=dt.datetime(2014,1,1);rows=[]
    for second in np.linspace(0,600,n):
        t=t0+dt.timedelta(seconds=float(second));rows.append([t.year,t.month,t.day,t.hour,t.minute,t.second,t.microsecond//1000,second*1000])
    np.savetxt(tmp/'timestamps/1-1.txt',rows)
    np.savetxt(tmp/'annotations-auto/1-1-s2.txt',np.zeros((n,136)))
    (tmp/'pvt-rt/1-1.csv').write_text('2014-01-01_00.00.00.000000\n')
    # Run original formulas once, and accelerated detector wrapper once, on the same bounded fixture.
    ex.DROZY=str(tmp);ex.OUT=str(tmp/'reference');ex.PFLD_ONNX=str(P/'models/pfld_pruned16.onnx');ex.EYE_ONNX=str(P/'models/open_closed_eye_logits.onnx');ex.YUNET_ONNX=str(P/'models/face_detection_yunet_2023mar.onnx')
    ex.process('1-1')
    result=accel.extract_one((str(tmp),str(tmp/'accelerated'),'1-1',False))
    a=np.load(tmp/'reference/1-1.npz');b=np.load(tmp/'accelerated/features/1-1.npz')
    assert np.array_equal(a['t'],b['t']) and np.array_equal(a['frame'],b['frame']) and np.array_equal(a['face'],b['face'])
    diff={k:float(np.nanmax(abs(a[k]-b[k]))) for k in ['box','pts','p_closed_l','p_closed_r']}
    a.close();b.close()
    assert diff['box']<.5 and diff['pts']<1. and max(diff['p_closed_l'],diff['p_closed_r'])<.01,diff

    # Synthetic normalized bags test algorithms, not accuracy claims.
    r.setup(DATA,O)
    import study,distill2 as d2,verify as v
    rng=np.random.default_rng(18);bags=[]
    for subject in range(1,9):
        for y,kss in [(0,5),(1,6)]:
            X=rng.normal(0,2,(19,33));X[:,0]+=y*.8
            bags.append(dict(subject=subject,test=y+1,kss=kss,y=y,X=X,edges=np.array([(x,x+60) for x in range(0,541,30)])))
    path=tmp/'study_bags.pkl';path.write_bytes(pickle.dumps(bags));study.init(path)
    train=tuple(range(2,len(bags)));model=study.fit(train,'dynamic','both',.3)
    original=d2.fit_student([dict(bags[i]) for i in train],('F_pvtface_eeg','kss_split',4,.5,'dynamic',.3),2)
    err=max(float(np.max(abs(study.predict(model,i)-original(bags[i]['X'].mean(0)[None])[0]))) for i in [0,1]);assert err<1e-12,err
    v._fold((bags,[(None,'session',0,1.,'dynamic',.3)],1))
    for fam,sig in [('dynamic','both'),('with_eye','pvt'),('nn4','both'),('nn16','none'),('no_head','none')]:
        z=study.fold((str(path),str(tmp/'fold_test'),f'{fam}__{sig}',1))
        assert len(z['predictions'])==2 and all(np.isfinite(q).all() and np.isclose(sum(q),1) for q in z['predictions'].values())

r.setup(DATA,O)
r.preflight(DATA,O,'')
nb=json.loads((P/'PHONG_FULL_V2.ipynb').read_text(encoding='utf-8'))
assert (P/'PHONG_FULL_V2.ipynb').stat().st_size<900000
for c in nb['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<cell>','exec')
with zipfile.ZipFile(P/'PHONG_FULL_V2.zip') as z:
    for name in z.namelist():assert z.read(name)==(P/name).read_bytes()
assert 'torch' not in sys.modules
report=dict(python=sys.version,smoke=smoke,yunet_cpu_reference_max_box_error_px=box_error,extract_fixture_differences=diff,controlled_linear_both_matches_original_max_error=err,original_one_fold=True,five_representative_study_folds=True,edf_pvt_actual_1_1_finite=True,all_36_inputs_preflight=True,no_torch_import=True,original_source_hashes=True,small_notebook_valid_syntax=True,payload_all_members_match=True,linux_dependencies_resolved=(P/'linux-py311-resolved.txt').exists(),kaggle_gpu_tested=False)
(P/'VALIDATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
