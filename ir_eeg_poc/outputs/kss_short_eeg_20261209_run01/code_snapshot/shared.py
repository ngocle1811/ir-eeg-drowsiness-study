import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[name]='1'
import sys,json,hashlib,importlib.util,warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/kss_short_eeg_20261209_run01'
CAM=POC/'outputs/kss_causal_prefix_20261208_run02'
EEG=POC/'outputs/eeg_teacher_external_20261206_run04'
sys.path[:0]=[str(POC/'tools/kss_causal_prefix'),str(POC/'tools/kss_future_combination')]
import build_data as K
import common as C
from threshold_rules import choose_threshold
spec=importlib.util.spec_from_file_location('legacy_b_short',EEG/'past_distill/run_family_b.py')
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
TEACHERS=['CAM','CAM_EEG3','CAM_SHUFFLE3','CAM_EOG3','EEG3']
STUDENTS=['HARD','SMOOTH','CAM','CAM_EEG3','CAM_SHUFFLE3','CAM_EOG3']
TIMES=[60,120,180]
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def load(p):
    with np.load(p,allow_pickle=False) as z: return dict(z)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v): C.dump(p,v)
def fit(x,y,s,keys,xe,soft=None):
    x=np.asarray(x,dtype=float); xe=np.asarray(xe,dtype=float)
    assert np.isfinite(x).all() and np.isfinite(xe).all() and set(y)=={0,1}
    w=C.session_weights(y,s,keys); sc=StandardScaler().fit(x,sample_weight=w)
    z=sc.transform(x)
    if soft is None: xx,yy,ww=z,y,w
    else:
        assert np.isfinite(soft).all() and np.all((soft>=0)&(soft<=1))
        xx=np.r_[z,z]; yy=np.r_[np.zeros(len(y)),np.ones(len(y))]
        ww=np.r_[w*(1-soft),w*soft]
    model=LogisticRegression(C=.3,max_iter=2500,tol=1e-10,solver='lbfgs')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(xx,yy,sample_weight=ww)
    assert not any(issubclass(a.category,ConvergenceWarning) for a in captured)
    p=model.predict_proba(sc.transform(xe))[:,1]
    rec=dict(mean=sc.mean_,scale=sc.scale_,coef=model.coef_[0],
             intercept=float(model.intercept_[0]),train_people=np.unique(s),n=len(y))
    np.testing.assert_allclose(p,replay(rec,xe),atol=1e-12,rtol=0)
    return p,rec
def replay(m,x):
    return expit(((np.asarray(x,dtype=float)-np.asarray(m['mean']))/np.asarray(m['scale']))@
                 np.asarray(m['coef'])+m['intercept'])
def counts(y,p,s): return C.rates(y,np.asarray(p,dtype=bool),s)
def folds_for(s):
    folds=[]
    for j,u in enumerate(np.unique(s)):
        pool=np.unique(s[s!=u]); idx=np.flatnonzero(s!=u); inner=[]
        for k,(a,b) in enumerate(C.split_groups(s[idx])):
            inner.append(dict(inner_fold=k,inner_train_subjects=np.unique(s[idx[a]]).tolist(),
                inner_val_subjects=np.unique(s[idx[b]]).tolist()))
        folds.append(dict(outer_fold=j,heldout_subject=int(u),dev_pool_subjects=pool.tolist(),inner_val_folds=inner))
    return folds
