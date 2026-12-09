import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/kss_future_combination_20261208_run01'
R1=POC/'outputs/brow_mouth_eye_forecast_20261206_run01'
R2=POC/'outputs/recall_ba_20261206_run02'
PHONG=POC/'outputs/phong_fair_comparison_v3_20261205/input'
TRACES=POC/'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'
sys.path.insert(0,str(R2/'code'))
from run_new_candidates import fit_predict as old_fit
from threshold_rules import choose_threshold

def jsonable(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=jsonable,allow_nan=False),encoding='utf-8')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def loadz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def rates(y,p,s):
    y,p,s=map(np.asarray,(y,p,s))
    tp=int(((y==1)&p).sum());fn=int(((y==1)&~p).sum())
    fp=int(((y==0)&p).sum());tn=int(((y==0)&~p).sum())
    rec=[p[(s==u)&(y==1)].mean() for u in np.unique(s[y==1])]
    fpr=[p[(s==u)&(y==0)].mean() for u in np.unique(s[y==0])]
    r=float(np.mean(rec)) if rec else None;f=float(np.mean(fpr)) if fpr else None
    return dict(n=len(y),positive=tp+fn,negative=fp+tn,tp=tp,fn=fn,fp=fp,tn=tn,
                person_recall=r,person_fpr=f,person_ba=(r+1-f)/2 if r is not None and f is not None else None,
                pooled_ba=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None)

def session_weights(y,s,keys):
    w=np.zeros(len(y))
    for c in (0,1):
        people=np.unique(s[y==c])
        for u in people:
            sessions=np.unique(keys[(s==u)&(y==c)])
            for key in sessions:
                m=(keys==key)&(y==c)
                w[m]=len(y)/(2*len(people)*len(sessions)*m.sum())
    return w

def fit_kss(x,y,s,keys,xe,C=.3):
    if len(np.unique(y))<2:return np.full(len(xe),float(y[0]))
    assert np.isfinite(x).all() and np.isfinite(xe).all()
    w=session_weights(y,s,keys);sc=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=C,max_iter=2500,tol=1e-10)
    model.fit(sc.transform(x),y,sample_weight=w)
    return model.predict_proba(sc.transform(xe))[:,1]

def split_groups(s):
    return list(GroupKFold(n_splits=min(3,len(np.unique(s)))).split(np.zeros(len(s)),groups=s))

def fit_future(xbase,xcontext,y,s,xe,ce):
    if len(np.unique(y))<2:return np.full(len(xe),float(y[0]))
    a,_=old_fit(xbase,y,s,xe,'C_weighted')
    b,_=old_fit(xcontext,y,s,ce,'C_tree')
    return (a+b)/2

def summarize(y,p,s,current):
    names={'newly_slow':(~current)&(y==1),'persistent_slow':current&(y==1),
           'recoveries':current&(y==0),'stable_negatives':(~current)&(y==0)}
    return dict(metrics=rates(y,p,s),groups={k:rates(y[m],p[m],s[m]) for k,m in names.items()},
                per_person=[dict(person=int(u),**rates(y[s==u],p[s==u],s[s==u])) for u in np.unique(s)])
