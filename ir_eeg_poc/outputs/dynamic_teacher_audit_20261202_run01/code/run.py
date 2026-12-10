import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import sys,json,pickle,time,warnings,argparse,hashlib
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,log_loss
warnings.filterwarnings('ignore',category=RuntimeWarning)
O=Path(__file__).resolve().parents[1]
sys.path.insert(0,'D:/test_cam/tmp_kss_audit_20261202/training/kss')
from features import STUDENT_FEATURES,FEATURE_SETS
CS=[.003,.03,.3,3.,30.]
B=None
CFG={
 'D0':('dynamic',0,None,0),'D1':('dynamic',2,None,0),'D2':('dynamic',2,None,.1),
 'T10':('dynamic',2,'10',0),'T13':('dynamic',2,'13',0),'TP':('dynamic',2,'P',0),
 'TE':('dynamic',2,'E',0),'TPE':('dynamic',2,'PE',0),
 'C13':('all',0,None,0),'CE':('eye',0,None,0),'C24':('seqtab',0,None,0),
 'D1_no_nod':('no_nod',2,None,0),'TPE_no_nod':('no_nod',2,'PE',0),
 'D1_no_head':('no_head',2,None,0),'TPE_no_head':('no_head',2,'PE',0),
 'C13_pair_base':('all',2,None,0),'C13_pair_T':('all',2,'PE',0),
 'CI':('image',0,None,0),'CI_pair_base':('image',2,None,0),'CI_pair_T':('image',2,'PE',0)}

def init(image=False):
 global B
 with (O/'bags.pkl').open('rb') as h:B=pickle.load(h)
 if image:
  for b in B:
   z=np.load(O/'image_cache'/f"{b['key']}.npz")
   b['image']=np.array([z['E'][(z['t']>=a)&(z['t']<e)].mean(0) for a,e in b['edges']])

def chunks(n,K):
 if K==0:return [np.arange(n)]
 st=list(range(0,n-K+1,K));out=[np.arange(s,s+K) for s in st]
 if st[-1]+K<n:out[-1]=np.arange(st[-1],n)
 return out

def columns(kind):
 names=FEATURE_SETS['dynamic']
 if kind=='all':names=STUDENT_FEATURES
 if kind=='no_nod':names=[n for n in names if n!='nod_rate']
 if kind=='no_head':names=[n for n in names if n in ['mar_p95','yawn_frac','brow_std','brow_p95']]
 if kind=='eye':return list(range(13,19))
 return [STUDENT_FEATURES.index(n) for n in names]

def data(b,kind):
 if kind=='image':return b['image']
 if kind=='seqtab':return np.concatenate([np.nanmean(b['seq'],1),np.nanstd(b['seq'],1)],1)
 return b['X'][:,columns(kind)]

@lru_cache(None)
def teacher(train,typ):
 assert len(train)>0
 cols=columns('dynamic') if typ=='10' else list(range(13))
 groups=[(cols,[])]
 if typ=='P':groups=[(cols,list(range(11,14)))]
 if typ=='E':groups=[(cols,list(range(6,11)))]
 if typ=='PE':groups=[(cols,list(range(11,14))),(cols,list(range(6,11)))]
 out=[]
 for cc,pp in groups:
  xs=[np.c_[B[i]['X'][:,cc],B[i]['P'][:,pp]] for i in train]
  z=np.concatenate(xs);mu=z.mean(0);sd=z.std(0)+1e-6
  r=Ridge(alpha=1/.3).fit(np.array([((x-mu)/sd).mean(0) for x in xs]),[B[i]['kss'] for i in train])
  out.append((cc,pp,mu,sd,r))
 return out

@lru_cache(None)
def labels(train,i,K,typ,smooth):
 b=B[i];ch=chunks(len(b['X']),K);y=np.full(len(ch),float(b['y']))
 if typ:
  fit=tuple(j for j in train if B[j]['subject']!=b['subject']);assert all(B[j]['subject']!=b['subject'] for j in fit)
  rr=[]
  for cc,pp,mu,sd,r in teacher(fit,typ):
   z=np.c_[b['X'][:,cc],b['P'][:,pp]];rr.append(r.predict((np.array([z[c].mean(0) for c in ch])-mu)/sd))
  rr=np.mean(rr,0);kc=b['kss']+rr-rr.mean();hard=np.clip(np.rint(kc),1,9)>=6
  y=.5*y+.5*hard
 return y*(1-2*smooth)+smooth

def fit(train,cfg,C):
 kind,K,typ,smooth=cfg;xx=[];yy=[];ww=[]
 cls=np.bincount([B[i]['y'] for i in train],minlength=2);cw=len(train)/(2*cls)
 for i in train:
  b=B[i];d=data(b,kind);ch=chunks(len(d),K)
  xx.extend([d[c].mean(0) for c in ch]);yy.extend(labels(tuple(train),i,K,typ,smooth));ww.extend([cw[b['y']]/len(ch)]*len(ch))
 X=np.nan_to_num(np.array(xx));mu=X.mean(0);sd=X.std(0)+1e-6;X=(X-mu)/sd
 pca=None
 if kind=='image':pca=PCA(n_components=min(8,len(X)-1,X.shape[1])).fit(X);X=pca.transform(X)
 yy=np.array(yy);w=np.array(ww);assert abs(w.sum()-len(train))<1e-6
 xd=np.r_[X,X];yd=np.r_[np.zeros(len(X)),np.ones(len(X))];wd=np.r_[w*(1-yy),w*yy];keep=wd>1e-9
 m=LogisticRegression(C=C,max_iter=1500).fit(xd[keep],yd[keep],sample_weight=wd[keep])
 return (kind,mu,sd,pca,m)

def pred(model,i,pair=False):
 kind,mu,sd,pca,m=model;d=data(B[i],kind)
 # Pair protocols always aggregate chunk logits; session protocols use session means.
 ch=chunks(len(d),2 if pair else 0);x=np.array([d[c].mean(0) for c in ch]);x=(np.nan_to_num(x)-mu)/sd
 if pca is not None:x=pca.transform(x)
 v=float(m.decision_function(x).mean());return float(1/(1+np.exp(-np.clip(v,-40,40))))

def fold(task):
 s,names,image=task;init(image);tr=tuple(i for i,b in enumerate(B) if b['subject']!=s);te=[i for i,b in enumerate(B) if b['subject']==s]
 groups=[B[i]['subject'] for i in tr];splits=list(GroupKFold(3).split(tr,groups=groups));rows=[]
 for name in names:
  cfg=CFG[name];scores=[];pair=cfg[1]>0
  for C in CS:
   yy=[];pp=[]
   for a,v in splits:
    tt=tuple(tr[j] for j in a);vv=[tr[j] for j in v];m=fit(tt,cfg,C)
    yy.extend([B[i]['y'] for i in vv]);pp.extend([pred(m,i,pair) for i in vv])
   scores.append(balanced_accuracy_score(yy,np.array(pp)>=.5))
  C=CS[int(np.argmax(scores))];m=fit(tr,cfg,C)
  for i in te:rows.append(dict(branch=name,key=B[i]['key'],subject=s,y=B[i]['y'],p=pred(m,i,pair),C=C,inner_bacc=max(scores)))
 print('finished',s,len(names),flush=True);return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--image',action='store_true');ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args();init(args.image)
 names=['CI','CI_pair_base','CI_pair_T'] if args.image else [n for n in CFG if not n.startswith('CI')]
 out=O/('image_predictions.csv' if args.image else 'tabular_predictions.csv')
 subjects=sorted({b['subject'] for b in B});rows=[]
 with ProcessPoolExecutor(args.jobs) as ex:
  for rr in ex.map(fold,[(s,names,args.image) for s in subjects]):
   rows.extend(rr);pd.DataFrame(rows).to_csv(out,index=False)
 print('DONE',out,flush=True)
if __name__=='__main__':main()
