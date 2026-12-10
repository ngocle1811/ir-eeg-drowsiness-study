"""Fixed recipes and nested person-held-out fitting for exploratory forecasts."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import json, hashlib, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

POC=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('FORECAST120_RUN_OUT',str(POC/'outputs/forecast120_research_20261209_run01')))
SEED=20261209
ALPHA=.25

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    def cv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=cv,allow_nan=False),encoding='utf-8')

def weights(y,s):
    w=np.zeros(len(y))
    for c in np.unique(y):
        pp=np.unique(s[y==c])
        for person in pp:
            m=(y==c)&(s==person);w[m]=len(y)/(len(np.unique(y))*len(pp)*m.sum())
    return w

def fit_predict(x,y,s,xe,soft=None,tree=False):
    if len(np.unique(y))<2:
        return np.full(len(xe),float(np.mean(y)) if len(y) else .5)
    w=weights(y,s)
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
    x=np.where(np.isfinite(x),x,median);xe=np.where(np.isfinite(xe),xe,median)
    scale=StandardScaler().fit(x,sample_weight=w)
    z,ze=scale.transform(x),scale.transform(xe)
    if tree:
        assert soft is None
        model=ExtraTreesClassifier(n_estimators=256,max_depth=4,min_samples_leaf=6,max_features=1.,random_state=2026,n_jobs=1)
    else:
        model=LogisticRegression(C=.3,max_iter=2500,tol=1e-9)
        if soft is not None:
            assert soft.shape==y.shape and np.isfinite(soft).all() and ((soft>=0)&(soft<=1)).all()
            z=np.r_[z,z];w=np.r_[w*(1-soft),w*soft];y=np.r_[np.zeros(len(y),int),np.ones(len(y),int)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(z,y,sample_weight=w)
    if any(issubclass(q.category,ConvergenceWarning) for q in caught):raise RuntimeError('Convergence failure')
    return model.predict_proba(ze)[:,1]

def groups(people):
    people=np.sort(np.unique(people))
    return [people[i::3] for i in range(3) if len(people[i::3])]

def metric(y,p,d,s):
    y=np.asarray(y);d=np.asarray(d,dtype=bool)
    if not len(y):return dict(n=0)
    tp=int((d&(y==1)).sum());fp=int((d&(y==0)).sum())
    fn=int((~d&(y==1)).sum());tn=int((~d&(y==0)).sum())
    tpr=tp/(tp+fn) if tp+fn else None;fpr=fp/(fp+tn) if fp+tn else None
    by={str(u):metric(y[s==u],p[s==u],d[s==u],np.zeros((s==u).sum(),int)) for u in np.unique(s)} if len(np.unique(s))>1 else {}
    # Class-specific mean over people with that class; all-negative people count in specificity.
    sens=[d[(s==u)&(y==1)].mean() for u in np.unique(s) if ((s==u)&(y==1)).any()]
    spec=[1-d[(s==u)&(y==0)].mean() for u in np.unique(s) if ((s==u)&(y==0)).any()]
    return dict(n=len(y),people=len(np.unique(s)),tp=tp,fn=fn,fp=fp,tn=tn,recall=tpr,fpr=fpr,
        ba=(tpr+1-fpr)/2 if tpr is not None and fpr is not None else None,
        person_ba=(float(np.mean(sens))+float(np.mean(spec)))/2 if sens and spec else None,
        auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        average_precision=float(average_precision_score(y,p)) if y.sum() else None,
        brier=float(brier_score_loss(y,p)) if np.all((p>=0)&(p<=1)) else None,by_person=by)

def threshold(y,p,budget=.2):
    best=None
    for cut in np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]:
        d=p>=cut;fp=int(d[y==0].sum());tp=int(d[y==1].sum())
        fpr=fp/max(1,int((y==0).sum()));recall=tp/max(1,int((y==1).sum()))
        if fpr<=budget+1e-12:
            rank=(recall,-fpr,float(cut))
            if best is None or rank>best[0]:best=(rank,float(cut))
    return best[1]

def fit_tree_student(x,y,s,xe,soft=None):
    if len(np.unique(y))<2:return np.full(len(xe),float(np.mean(y)) if len(y) else .5)
    model=ExtraTreesRegressor(n_estimators=256,max_depth=4,min_samples_leaf=6,max_features=1.,random_state=2026,n_jobs=1)
    model.fit(x,y if soft is None else soft,sample_weight=weights(y,s))
    return np.clip(model.predict(xe),0,1)

class Nested:
    """Teacher targets reconstructed INSIDE every student training scope."""
    def __init__(self,d,teachers,student='logistic'):
        self.d=d;self.y=d['y'];self.s=d['subjects'];self.teachers=teachers
        self.cache={};self.audit=[];self.scope_audit=[]
        self.student_fit=fit_tree_student if student=='trees' else fit_predict
        self.arms=['CAM10','SMOOTH']+[prefix+name for name in teachers for prefix in ('T_','S_','SH_')]
    def teacher(self,name,train,ev):
        allowed=tuple(np.unique(self.s[train]).tolist())
        assert not set(allowed)&set(self.s[ev])
        key=(name,allowed)
        if key not in self.cache:
            tr=train[self.y[train]>=0];valid=np.flatnonzero(~np.isin(self.s,allowed))
            if name=='CAMERA':
                a=fit_predict(self.d['cam_base'][tr],self.y[tr],self.s[tr],self.d['cam_base'][valid])
                b=fit_predict(self.d['cam_context'][tr],self.y[tr],self.s[tr],self.d['cam_context'][valid],tree=True)
                pred=(a+b)/2
            else:
                x=self.d[name];pred=fit_predict(x[tr],self.y[tr],self.s[tr],x[valid])
            stored=np.full(len(self.y),np.nan);stored[valid]=pred;self.cache[key]=stored
            self.audit.append(dict(teacher=name,training_people=allowed,predicted_people=np.unique(self.s[valid]),training_rows=len(tr)))
        result=self.cache[key][ev];assert np.isfinite(result).all()
        return result
    def scope(self,train,ev,tag):
        assert not set(self.s[train])&set(self.s[ev])
        tr=train[self.y[train]>=0];x=self.d['X'];y=self.y[tr];s=self.s[tr]
        result={'CAM10':self.student_fit(x[tr],y,s,x[ev]),'SMOOTH':self.student_fit(x[tr],y,s,x[ev],soft=(1-ALPHA)*y+ALPHA*.5)}
        split=[]
        for g in groups(self.s[train]):
            learn=train[~np.isin(self.s[train],g)];recipient=tr[np.isin(s,g)]
            if len(recipient):split.append((learn,recipient))
        self.scope_audit.append(dict(tag=tag,train_people=np.unique(self.s[train]),eval_people=np.unique(self.s[ev]),
            teacher_crossfit=[dict(train=np.unique(self.s[a]),recipient=np.unique(self.s[b])) for a,b in split]))
        lookup={int(i):j for j,i in enumerate(tr)}
        rng=np.random.default_rng(np.random.SeedSequence([SEED,*np.unique(self.s[train]).tolist()]))
        permutation=rng.permutation(len(tr))
        for name in self.teachers:
            target=np.full(len(tr),np.nan)
            for learn,recipient in split:
                target[[lookup[int(i)] for i in recipient]]=self.teacher(name,learn,recipient)
            assert np.isfinite(target).all()
            result['T_'+name]=self.teacher(name,train,ev)
            result['S_'+name]=self.student_fit(x[tr],y,s,x[ev],soft=(1-ALPHA)*y+ALPHA*target)
            result['SH_'+name]=self.student_fit(x[tr],y,s,x[ev],soft=(1-ALPHA)*y+ALPHA*target[permutation])
        return result
