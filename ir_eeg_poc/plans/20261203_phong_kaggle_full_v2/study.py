"""Controlled signal and student-capacity study, separate from original replication."""
import os,pickle,time,json
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,log_loss
import legacy_runner as r

B=None;C_GRID=[.1,.3,1.];K=4
SIGNALS=dict(camera=['face','face'],pvt=['pvt+face','face'],eeg=['face','eeg+face'],both=['pvt+face','eeg+face'])
BRANCHES={f'{fam}__{sig}':(fam,sig) for fam in ['dynamic','all','with_eye'] for sig in ['none','smooth','camera','pvt','eeg','both']}
BRANCHES.update({f'{fam}__{sig}':(fam,sig) for fam in ['nn4','nn16'] for sig in ['none','smooth','both']})
BRANCHES.update({f'no_head__{sig}':('no_head',sig) for sig in ['none','both']})

def init(path):
    global B
    r.setup(os.environ.get('DROZY',str(Path(path).parent)),Path(path).parent)
    with Path(path).open('rb') as h:B=pickle.load(h)
    teacher.cache_clear();targets.cache_clear()

def columns(fam):
    import features as f,distill as d
    if fam.startswith('nn'):fam='dynamic'
    names=[n for n in f.FEATURE_SETS['dynamic'] if n in ['mar_p95','yawn_frac','brow_std','brow_p95']] if fam=='no_head' else (f.STUDENT_FEATURES+f.EYE_FEATURES if fam=='with_eye' else f.FEATURE_SETS[fam])
    return d.cols(names)

@lru_cache(None)
def teacher(train,sig):
    import distill2 as d2
    return d2.Teacher([B[i] for i in train],SIGNALS[sig],2)

@lru_cache(None)
def targets(train,i,sig):
    import distill2 as d2
    b=dict(B[i]);b['chunks']=np.array(d2.chunks(b['X'],K))
    if sig in ['none','smooth']:
        y=np.full(len(b['chunks']),float(b['y']))
        return y*.8+.1 if sig=='smooth' else y
    tt=tuple(j for j in train if B[j]['subject']!=b['subject'])
    assert all(B[j]['subject']!=b['subject'] for j in tt)
    return d2.make_labels(b,teacher(tt,sig),'kss_split',.5,2)[:,1]

def nn_fit(X,y,w,C,hidden,seed):
    rng=np.random.default_rng(seed);p=X.shape[1];size=p*hidden
    theta=np.r_[rng.normal(0,1/np.sqrt(p),(p,hidden)).ravel(),np.zeros(hidden),rng.normal(0,1/np.sqrt(hidden),hidden),0.]
    def unpack(t):return t[:size].reshape(p,hidden),t[size:size+hidden],t[size+hidden:size+2*hidden],t[-1]
    def fun(t):
        W,b,v,c=unpack(t);h=np.tanh(X@W+b);z=h@v+c;e=w*(expit(z)-y)
        loss=np.sum(w*(np.logaddexp(0,z)-y*z))+(np.sum(W*W)+np.sum(v*v))/(2*C)
        dh=e[:,None]*v*(1-h*h)
        grad=np.r_[(X.T@dh+W/C).ravel(),dh.sum(0),h.T@e+v/C,e.sum()]
        return float(loss),grad
    result=minimize(fun,theta,jac=True,method='L-BFGS-B',options=dict(maxiter=250,ftol=1e-9,gtol=1e-6))
    W,b,v,c=unpack(result.x)
    return (W,b,v,c),dict(seed=seed,success=bool(result.success),iterations=int(result.nit),message=str(result.message))

def fit(train,fam,sig,C):
    import distill2 as d2
    cols=columns(fam);tr=[];labels=[]
    for i in train:
        b=dict(B[i]);b['chunks']=np.array(d2.chunks(b['X'],K));tr.append(b)
        y=targets(tuple(train),i,sig);labels.append(np.c_[1-y,y])
    if not fam.startswith('nn'):
        import distill as d
        names=[d.ALL[c] for c in cols]
        return ('lr',d2.student_fit(tr,labels,names,2,C),[])
    X=np.concatenate([b['chunks'][:,cols] for b in tr]);mu=X.mean(0);sd=X.std(0)+1e-6;X=(X-mu)/sd;y=np.concatenate(labels)[:,1]
    cls=np.bincount([b['y'] for b in tr],minlength=2);cw=len(tr)/(2*cls)
    w=np.concatenate([np.full(len(b['chunks']),cw[b['y']]/len(b['chunks'])) for b in tr])*len(tr)
    models=[];notes=[]
    for seed in [11,29,47]:
        model,note=nn_fit(X,y,w,C,int(fam[2:]),seed);models.append(model);notes.append(note)
    return ('nn',(cols,mu,sd,models),notes)

def predict(model,i):
    if model[0]=='lr':return model[1](B[i]['X'].mean(0)[None])[0]
    cols,mu,sd,models=model[1];x=(B[i]['X'].mean(0)[cols]-mu)/sd
    p=float(np.mean([expit(np.tanh(x@W+b)@v+c) for W,b,v,c in models]));return np.array([1-p,p])

def fold(task):
    path,out,name,s=task;init(path);fam,sig=BRANCHES[name]
    train=tuple(i for i,b in enumerate(B) if b['subject']!=s);test=[i for i,b in enumerate(B) if b['subject']==s]
    inner=list(GroupKFold(3).split(train,groups=[B[i]['subject'] for i in train]));scores=[];notes=[];start=time.time()
    for C in C_GRID:
        yy=[];pp=[]
        for a,v in inner:
            tt=tuple(train[j] for j in a);vv=[train[j] for j in v];m=fit(tt,fam,sig,C);notes.extend(m[2])
            yy.extend(B[i]['y'] for i in vv);pp.extend(predict(m,i) for i in vv)
        scores.append(float(balanced_accuracy_score(yy,np.asarray(pp).argmax(1))))
    C=C_GRID[int(np.argmax(scores))];m=fit(train,fam,sig,C);notes.extend(m[2])
    result=dict(branch=name,subject=s,C=C,inner_scores=scores,predictions={str(i):predict(m,i).tolist() for i in test},seconds=time.time()-start,neural_fit_notes=notes)
    r.dump(Path(out)/'study_folds'/f'{name}_{s}.json',result);return result

def export(out):
    from sklearn.metrics import confusion_matrix
    out=Path(out);pred={};rows=[];metrics=[];nn_notes=[]
    y=np.array([b['y'] for b in B]);subjects=np.array([b['subject'] for b in B]);us=np.unique(subjects)
    for name in BRANCHES:
        P=np.full((len(B),2),np.nan)
        for s in us:
            z=json.loads((out/'study_folds'/f'{name}_{s}.json').read_text())
            for i,p in z['predictions'].items():assert B[int(i)]['subject']==s;P[int(i)]=p
            nn_notes += [dict(branch=name,subject=int(s),**n) for n in z['neural_fit_notes']]
        assert np.isfinite(P).all() and np.allclose(P.sum(1),1)
        pred[name]=P
        metrics.append(dict(branch=name,bacc=float(balanced_accuracy_score(y,P.argmax(1))),auc=float(roc_auc_score(y,P[:,1])),log_loss=float(log_loss(y,P.clip(1e-6))),wrong_sessions=int(np.sum(P.argmax(1)!=y)),confusion=confusion_matrix(y,P.argmax(1)).tolist()))
        rows += [dict(branch=name,key=f"{b['subject']}-{b['test']}",subject=b['subject'],kss=b['kss'],y=int(y[i]),p_high=float(P[i,1]),pred=int(P[i].argmax()),correct=bool(P[i].argmax()==y[i])) for i,b in enumerate(B)]
    r.csv_write(out/'study_predictions.csv',rows);r.dump(out/'study_metrics.json',metrics);r.dump(out/'neural_convergence.json',nn_notes)
    # Same person draws for all branches: paired confidence intervals, including differences in gains.
    rng=np.random.default_rng(0);draws=rng.choice(us,(2000,len(us)));weights=(draws[:,:,None]==subjects[None,None,:]).sum(1)
    denom0=weights[:,y==0].sum(1);denom1=weights[:,y==1].sum(1);ok=(denom0>0)&(denom1>0);weights=weights[ok];denom0=denom0[ok];denom1=denom1[ok]
    boot={name:((weights[:,y==0]@(P[y==0].argmax(1)==0))/denom0+(weights[:,y==1]@(P[y==1].argmax(1)==1))/denom1)/2 for name,P in pred.items()}
    point={q['branch']:q['bacc'] for q in metrics};comparisons=[]
    def compare(a,b,label=None,other=None):
        z=boot[a]-boot[b];v=point[a]-point[b]
        if other:z-=boot[other[0]]-boot[other[1]];v-=point[other[0]]-point[other[1]]
        comparisons.append(dict(comparison=label or f'{a} minus {b}',delta_percentage_points=100*v,ci95_percentage_points=(100*np.percentile(z,[2.5,97.5])).tolist()))
    for fam in ['dynamic','all','with_eye','nn4','nn16','no_head']:
        for sig in ['smooth','camera','pvt','eeg','both']:
            if f'{fam}__{sig}' in pred:compare(f'{fam}__{sig}',f'{fam}__none')
        if f'{fam}__camera' in pred:
            compare(f'{fam}__both',f'{fam}__pvt');compare(f'{fam}__both',f'{fam}__eeg');compare(f'{fam}__pvt',f'{fam}__camera');compare(f'{fam}__eeg',f'{fam}__camera')
        if fam!='dynamic':compare('dynamic__both','dynamic__none',f'Gain(dynamic) minus Gain({fam})',(f'{fam}__both',f'{fam}__none'))
    r.dump(out/'study_comparisons.json',comparisons)
    # Diagnostic only: label changes when the teacher is trained without the recipient person.
    changed=[];alltrain=tuple(range(len(B)))
    for sig in SIGNALS:
        for i,b in enumerate(B):
            yy=targets(alltrain,i,sig)
            changed.append(dict(signal=sig,key=f"{b['subject']}-{b['test']}",chunks=len(yy),changed_chunks=int(np.sum(abs(yy-b['y'])>1e-8))))
    r.csv_write(out/'teacher_label_changes.csv',changed)
    text=['NGHIÊN CỨU VAI TRÒ TÍN HIỆU VÀ CẤU HÌNH TRÒ','', 'Các kết quả thăm dò trên 36 phiên, không phải người mới. KSS là nhãn cả phiên, không phải từng lần gật.','']
    for q in sorted(metrics,key=lambda q:-q['bacc']):text.append(f"{q['branch']}: đúng cân bằng {100*q['bacc']:.2f}%, AUC {q['auc']:.4f}, log-loss {q['log_loss']:.4f}")
    text+=['','Tín hiệu: camera = hai nhánh thầy chỉ mặt; pvt = mặt+PVT và mặt; eeg = mặt và mặt+EEG; both = mặt+PVT và mặt+EEG. Giữ số nhánh ghép và trọng số 1/2 để bớt lẫn ảnh hưởng kiến trúc với nguồn tín hiệu.','Mọi phép đối chứng chia K=4, alpha=0.5 cho thầy; none dùng KSS thật, smooth làm mềm nhãn 0.1 không dùng thầy. Chọn C trong 0.1/0.3/1 bằng ba nhóm người bên trong; người kiểm ngoài không xuất hiện trong thầy hoặc trò.','Trò dynamic/all/with_eye: hồi quy logistic 10/13/19 đặc trưng. nn4/nn16: cùng 10 đầu vào, một tầng tanh 4/16 nút, trung bình ba khởi tạo 11/29/47; đây là kiểm tra độ phức tạp, không phải chạy lại CNN/ResNet ảnh MRL hay mạng chuỗi lịch sử. no_head bỏ sáu đặc trưng đầu của dynamic.','Đọc study_comparisons.json để xem mức tăng và khoảng lấy mẫu lại theo người; khoảng chứa 0 chưa xác nhận cải thiện. Nhiều phép so sánh chưa hiệu chỉnh, chỉ dùng thăm dò.','Gain(dynamic) minus Gain(nn4/nn16) kiểm tra mức tăng của trò đơn giản hơn so với mạng phi tuyến cùng đầu vào; không tự chứng minh một quy luật mọi trò đơn giản đều được thầy giúp.','Các nhánh này khác lưới gốc: không dùng điểm nghiên cứu để thay thế hai điểm tái hiện trong metrics.json.','teacher_label_changes.csv chỉ đếm nhãn do thầy thay đổi, không có đáp án thật từng đoạn.','Kiểm tra neural_convergence.json nếu mạng chạm giới hạn tối ưu; chưa hội tụ thì không dùng điểm đó để kết luận về độ phức tạp.']
    (out/'NGHIEN_CUU.txt').write_text('\n'.join(text),encoding='utf-8')

def run(data,out,jobs):
    r.setup(data,out);import distill as d
    out=Path(out);bags=d.load(2);assert len(bags)==36
    path=out/'study_bags.pkl';path.write_bytes(pickle.dumps(bags));init(path)
    # Original evaluation signature already covers the same normalized bags and source/model identities.
    signature=(out/'evaluation_signature.json').read_text();sig=out/'study_signature.json'
    if sig.exists() and sig.read_text()!=signature:raise RuntimeError('Study cache differs: choose a new OUT')
    sig.write_text(signature)
    tasks=[(str(path),str(out),name,int(s)) for name in BRANCHES for s in sorted({b['subject'] for b in bags}) if not (out/'study_folds'/f'{name}_{s}.json').exists()]
    print('STUDY',len(BRANCHES),'branches;',len(tasks),'folds to run',flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in as_completed([pool.submit(fold,t) for t in tasks]):
            z=f.result();print('STUDY_FOLD',z['branch'],z['subject'],round(z['seconds']),'s',flush=True)
    init(path);export(out)
