"""Kaggle wrapper. Original training files in original/ are never patched."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,csv,hashlib,json,sys,time,traceback,platform,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'original'))

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def setup(data,out):
    os.environ['DROZY']=str(data)
    import features as f,privileged as p
    f.DROZY=str(data);f.FEAT_DIR=str(Path(out)/'features');p.DROZY=str(data);p.FEAT_DIR=f.FEAT_DIR
    Path(f.FEAT_DIR).mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(1)
    return f,p

def valid_feature(path):
    try:
        with np.load(path,allow_pickle=False) as z:
            required=['t','pts','face','box','p_closed_l','p_closed_r','mar_pfld','ear_kinect']
            return all(k in z for k in required) and len(z['t'])>100 and z['pts'].shape==(len(z['t']),68,2) and float(np.ptp(z['t']))>550
    except Exception:return False

def extract_one(task):
    data,out,key,gpu=task
    setup(data,out)
    import torch,onnxruntime as ort
    import extract as e
    e.DROZY=str(data);e.OUT=str(Path(out)/'features')
    e.PFLD_ONNX=str(HERE/'models/pfld_supplied.onnx')
    e.YUNET_ONNX=str(HERE/'models/face_detection_yunet_2023mar.onnx')
    e.EYE_ONNX=str(HERE/'models/open_closed_eye_logits.onnx')
    original=ort.InferenceSession;providers=[]
    def session(path,options=None,**kwargs):
        use_gpu=gpu and Path(path).name=='pfld_supplied.onnx'
        kwargs['providers']=['CUDAExecutionProvider','CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        instance=original(path,options,**kwargs)
        if use_gpu and 'CUDAExecutionProvider' not in instance.get_providers():
            raise RuntimeError('PFLD không khởi tạo được CUDA. Xem lỗi CUDA/cuDNN ở trên; chưa chạy lại toàn bộ video.')
        providers.append(dict(model=Path(path).name,providers=instance.get_providers()))
        return instance
    e.ort.InferenceSession=session
    start=time.time()
    try:result=e.process(key)
    finally:e.ort.InferenceSession=original
    path=Path(e.OUT)/f'{key}.npz'
    if not valid_feature(path):raise RuntimeError(f'Tệp đặc trưng không hợp lệ hoặc chưa đủ phiên: {path}')
    with np.load(path) as z:
        record=dict(key=key,seconds=time.time()-start,n_samples=len(z['t']),face_fraction=float(z['face'].mean()),providers=providers,sha256=sha(path),result=result)
    dump(Path(out)/'extract_records'/f'{key}.json',record)
    return record

def verify_source():
    expected=json.loads((HERE/'source_manifest.json').read_text())
    for name,digest in expected['files_sha256'].items():
        if sha(HERE/'original'/name)!=digest:raise RuntimeError(f'Mã nguồn đã đổi: {name}')
    for name,digest in expected['models_sha256'].items():
        if sha(HERE/'models'/name)!=digest:raise RuntimeError(f'Model đã đổi: {name}')
    return expected

def preflight(data,out,external):
    f,p=setup(data,out);source=verify_source();data=Path(data);out=Path(out)
    source_features=Path(external) if external else None
    if not (data/'KSS.txt').exists():raise RuntimeError(f'Không tìm thấy KSS.txt tại {data}')
    kss=np.loadtxt(data/'KSS.txt',dtype=int)
    if kss.shape!=(14,3):raise RuntimeError(f'KSS phải có 14 người x 3 phiên, nhận được {kss.shape}')
    missing=[];copied=[]
    for s,t in f.SESSIONS:
        key=f'{s}-{t}';dest=out/'features'/f'{key}.npz'
        if source_features and (source_features/f'{key}.npz').exists() and not dest.exists():
            if not valid_feature(source_features/f'{key}.npz'):raise RuntimeError(f'Đặc trưng đầu vào lỗi: {key}')
            shutil.copyfile(source_features/f'{key}.npz',dest);copied.append(key)
        cached=valid_feature(dest)
        if dest.exists() and not cached:raise RuntimeError(f'Cache hỏng/chưa đủ phiên: {dest}; chuyển tệp này ra khỏi features rồi chạy lại.')
        required=[f'pvt-rt/{key}.csv']
        if not cached:required += [f'videos_i8/{key}.mp4',f'timestamps/{key}.txt',f'annotations-auto/{key}-s2.txt']
        priv=out/'features'/f'priv_{key}_60_30.npz'
        if source_features and (source_features/priv.name).exists() and not priv.exists():shutil.copyfile(source_features/priv.name,priv)
        if not priv.exists():required += [f'psg/{key}.edf']
        for rel in required:
            if not (data/rel).exists():missing.append(rel)
    if missing:raise RuntimeError('Thiếu dữ liệu DROZY (ví dụ): '+', '.join(missing[:12])+f'; tổng {len(missing)} tệp. Notebook cần gắn dataset DROZY đã giải nén đúng cấu trúc.')
    import importlib.metadata as md
    packages={}
    for n in ['numpy','scipy','scikit-learn','opencv-python-headless','onnxruntime-gpu','pyedflib','torch']:
        try:packages[n]=md.version(n)
        except md.PackageNotFoundError:packages[n]='not-installed'
    manifest=dict(source=source,data_path=str(data),external_feature_path=external,imported_feature_keys=copied,python=platform.python_version(),packages=packages,expected_sessions=36,expected_subjects=14,expected_classes=[16,20],replication_caveat='Original source and training protocol; supplied PFLD and eye model identity versus Phong original files unverified. Library versions of original run unknown. GPU arithmetic may differ slightly.')
    dump(out/'run_manifest.json',manifest)
    return f

def check_grid():
    import verify as v,distill2 as d2
    assert len(v.T_CFGS)==18 and len(v.NT_CFGS)==3
    common=dict(student='dynamic',teachers='F_pvt,F_pvtface_eeg,F_nooeye',modes='session,kss_split',K='2,4',alphas='0.5,0.0',C=.3,Cs='0.1,0.3,1')
    tt=list(d2.grid(argparse.Namespace(**common,teacher_only=True,no_teacher_only=False)))
    nt=list(d2.grid(argparse.Namespace(**common,teacher_only=False,no_teacher_only=True)))
    assert tt==v.T_CFGS and nt==v.NT_CFGS,'Lưới không khớp README/verify.py'

def fit_fold(task):
    data,out,branch,s=task;setup(data,out)
    import distill as d,verify as v
    bags=d.load(2);cfgs=v.T_CFGS if branch=='student_teacher' else v.NT_CFGS
    start=time.time();subject,best,pred=v._fold((bags,cfgs,s))
    result=dict(branch=branch,subject=subject,config=list(best),predictions={str(k):np.asarray(p).tolist() for k,p in pred.items()},seconds=time.time()-start)
    dump(Path(out)/'folds'/f'{branch}_{s}.json',result)
    return result

def csv_write(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate(data,out,jobs):
    setup(data,out);check_grid();out=Path(out)
    import distill as d,distill2 as d2
    from sklearn.metrics import balanced_accuracy_score,roc_auc_score,log_loss,confusion_matrix
    bags=d.load(2);y=np.array([b['y'] for b in bags]);subjects=np.array([b['subject'] for b in bags])
    if len(bags)!=36 or len(set(subjects))!=14 or np.bincount(y).tolist()!=[16,20]:
        raise RuntimeError('Không khớp 36 phiên, 14 người, 16 thấp/20 cao; không chấm như thí nghiệm nguồn.')
    signature=hashlib.sha256()
    signature.update(json.dumps(verify_source(),sort_keys=True).encode())
    import sklearn,scipy
    signature.update(f'{np.__version__}|{sklearn.__version__}|{scipy.__version__}'.encode())
    for b in bags:
        signature.update(f"{b['subject']}|{b['test']}|{b['kss']}|{b['y']}".encode());signature.update(np.ascontiguousarray(b['X']).tobytes())
    fingerprint=signature.hexdigest();sig_path=out/'evaluation_signature.json'
    if sig_path.exists() and json.loads(sig_path.read_text())['sha256']!=fingerprint:
        raise RuntimeError('Đầu vào/mã/thư viện đã đổi so với các fold lưu trước. Chọn OUT mới; không trộn kết quả cũ và mới.')
    dump(sig_path,dict(sha256=fingerprint))
    dump(out/'session_manifest.json',[dict(index=i,subject=b['subject'],session=b['test'],kss=b['kss'],y=b['y'],n_windows=len(b['X'])) for i,b in enumerate(bags)])
    tasks=[(str(data),str(out),branch,int(s)) for branch in ['student_teacher','student_no_teacher'] for s in sorted(set(subjects)) if not (out/'folds'/f'{branch}_{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(fit_fold,t) for t in tasks]
        for future in as_completed(futures):
            r=future.result();print(f"FOLD {r['branch']} người {r['subject']}: xong ({r['seconds']:.0f}s)",flush=True)
    predictions={};records=[];selected=[]
    for branch in ['student_teacher','student_no_teacher']:
        P=np.full((36,2),np.nan)
        for s in sorted(set(subjects)):
            r=json.loads((out/'folds'/f'{branch}_{s}.json').read_text());selected.append(dict(branch=branch,subject=int(s),config=r['config']))
            for i,p in r['predictions'].items():
                assert bags[int(i)]['subject']==s
                P[int(i)]=p
        if not np.isfinite(P).all() or not np.allclose(P.sum(1),1):raise RuntimeError('Dự đoán thiếu hoặc không hợp lệ')
        predictions[branch]=P
    predictions['teacher']=d2.teacher_loso(bags,'F_pvtface_eeg',2)
    metrics=[];targets=dict(student_teacher=.894,student_no_teacher=.844,teacher=.925)
    for branch,P in predictions.items():
        bacc=float(balanced_accuracy_score(y,P.argmax(1)));target=targets[branch]
        row=dict(branch=branch,balanced_accuracy=bacc,reported_value=target,matches_reported_3_decimals=round(bacc,3)==target,difference_percentage_points=100*(bacc-target),auc=float(roc_auc_score(y,P[:,1])),log_loss=float(log_loss(y,P.clip(1e-6))),confusion_matrix=confusion_matrix(y,P.argmax(1)).tolist())
        metrics.append(row)
        print(f"RESULT {branch}: balanced accuracy={bacc:.6f}; báo cáo={target:.3f}; khớp làm tròn={row['matches_reported_3_decimals']}",flush=True)
        for i,b in enumerate(bags):records.append(dict(branch=branch,key=f"{b['subject']}-{b['test']}",subject=b['subject'],kss=b['kss'],y=int(y[i]),p_high=float(P[i,1]),prediction=int(P[i].argmax()),correct=bool(P[i].argmax()==y[i])))
    csv_write(out/'predictions.csv',records);dump(out/'metrics.json',metrics);dump(out/'selected_configs.json',selected)
    # Paired bootstrap by people; fixed out-of-person predictions, no refitting.
    rng=np.random.default_rng(0);delta=[]
    for _ in range(2000):
        ix=np.concatenate([np.flatnonzero(subjects==s) for s in rng.choice(np.unique(subjects),14)])
        if len(np.unique(y[ix]))<2:continue
        delta.append(float(balanced_accuracy_score(y[ix],predictions['student_teacher'][ix].argmax(1))-balanced_accuracy_score(y[ix],predictions['student_no_teacher'][ix].argmax(1))))
    ci=np.percentile(delta,[2.5,97.5]).tolist();dump(out/'paired_bootstrap.json',dict(iterations=len(delta),delta_bacc_95=ci,method='paired subject bootstrap on fixed predictions; no model refit; not permutation test'))
    matched=all(r['matches_reported_3_decimals'] for r in metrics if r['branch']!='teacher')
    text=['KẾT QUẢ KIỂM TRA HAI SỐ PHONG BÁO CÁO','',f'Hai điểm trò có khớp khi làm tròn 3 chữ số: {matched}','']
    for r in metrics:text.append(f"{r['branch']}: đúng cân bằng {r['balanced_accuracy']*100:.3f}%; nguồn {r['reported_value']*100:.1f}%; khớp={r['matches_reported_3_decimals']}")
    text+=['',f'Khoảng chênh lệch có thầy − không thầy (lấy mẫu lại theo người): {100*ci[0]:.2f} đến {100*ci[1]:.2f} điểm phần trăm.','Điểm đúng cân bằng là trung bình tỷ lệ nhận đúng nhóm KSS<=5 và KSS>=6; đơn vị chấm là phiên.','Giữ nguyên mã học và quy trình nguồn, gồm cả hiệu chỉnh nền và trọng số. Chưa xác nhận trọng số PFLD/mắt trùng máy Phong; phiên bản thư viện gốc chưa biết.','Khớp số chưa tự chứng minh tái hiện hoàn toàn hoặc EEG/PVT là nguyên nhân giúp tăng. Không khớp chưa đủ bác bỏ số gốc.','Không chạy hoán vị 20 lần vì mục tiêu lượt này chỉ kiểm tra hai điểm; không tuyên bố tái hiện p=0.048.']
    (out/'KET_QUA.txt').write_text('\n'.join(text),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);ap.add_argument('--features',default='');ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--extract-jobs',type=int,default=1);ap.add_argument('--cpu',action='store_true');ap.add_argument('--stage',choices=['all','preflight','extract','evaluate'],default='all');a=ap.parse_args()
    data=Path(a.data).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    f=preflight(data,out,a.features)
    if a.stage=='preflight':print('PREFLIGHT OK: đủ đầu vào cho 36 phiên',flush=True);return
    if a.stage in ('all','extract'):
        todo=[(str(data),str(out),f'{s}-{t}',not a.cpu) for s,t in f.SESSIONS if not valid_feature(out/'features'/f'{s}-{t}.npz')]
        print(f'Cần trích {len(todo)}/36 phiên; mỗi phiên in kết quả khi hoàn tất. GPU PFLD={not a.cpu}',flush=True)
        with ProcessPoolExecutor(max_workers=a.extract_jobs) as pool:
            futures=[pool.submit(extract_one,t) for t in todo]
            for future in as_completed(futures):
                r=future.result();print(f"EXTRACT {r['key']}: {r['n_samples']} mẫu, mặt {r['face_fraction']:.1%}, {r['seconds']:.0f}s",flush=True)
    if a.stage in ('all','evaluate'):evaluate(str(data),str(out),a.jobs)
    print('DONE',out,flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
