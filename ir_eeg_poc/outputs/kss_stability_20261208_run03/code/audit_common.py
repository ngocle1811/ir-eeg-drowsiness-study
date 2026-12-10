"""Shared helpers for an exploratory frozen-model timing audit."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import hashlib
import json
import sys
import warnings
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

POC=Path(__file__).resolve().parents[2]
OUT=POC/'outputs/kss_stability_20261208_run03'
OLD=POC/'outputs/kss_causal_prefix_20261208_run02'
sys.path.insert(0,str(POC/'tools/kss_future_combination'))
from common import dump,loadz,rates,session_weights

ARMS=['enrolled9_without_yawn','enrolled10','absolute_plus_enrolled20']
TIMES=[120,180]

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def fit(x,y,s,keys):
    w=session_weights(y,s,keys);scale=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=.3,max_iter=2500,tol=1e-10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(scale.transform(x),y,sample_weight=w)
    if any(issubclass(v.category,ConvergenceWarning) for v in caught):
        raise RuntimeError('Numerical convergence requires an explicit audit')
    beta=model.coef_[0]/scale.scale_;intercept=float(model.intercept_[0]-beta@scale.mean_)
    return dict(beta=beta,intercept=intercept,scaled_coef=model.coef_[0],scale_mean=scale.mean_,scale_sd=scale.scale_,weights=w)

def score(model,x):return expit(x@model['beta']+model['intercept'])

def choose_budget(y,p,budget=.20):
    y=np.asarray(y);p=np.asarray(p)
    if not np.array_equal(np.unique(y),[0,1]):raise ValueError('Need both label classes')
    if not np.isfinite(p).all():raise ValueError('Scores must be finite')
    candidates=np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]
    choices=[]
    for cut in candidates:
        pred=p>=cut;fp=int(np.sum(pred&(y==0)));tp=int(np.sum(pred&(y==1)))
        fpr=fp/int(np.sum(y==0));recall=tp/int(np.sum(y==1))
        if fpr<=budget+1e-12:choices.append((recall,-fpr,float(cut),tp,fp))
    best=max(choices)
    return dict(threshold=best[2],inner_recall=best[0],inner_fpr=-best[1],inner_tp=best[3],inner_fp=best[4],budget=budget)

def paired_interval(y,a,b,s,seed=20261208,n=5000):
    rng=np.random.default_rng(seed);people=np.unique(s);diffs=[]
    def ba(yy,p):return (p[yy==1].mean()+1-p[yy==0].mean())/2
    for _ in range(n):
        ix=np.concatenate([np.flatnonzero(s==u) for u in rng.choice(people,len(people),replace=True)])
        if len(np.unique(y[ix]))<2:continue
        diffs.append(ba(y[ix],a[ix])-ba(y[ix],b[ix]))
    return dict(delta_session_ba=float(ba(y,a)-ba(y,b)),ci95=np.percentile(diffs,[2.5,97.5]),resamples=len(diffs),
        limitation='Conditional person-cluster bootstrap of fixed predictions; no model refits or multiplicity correction')
