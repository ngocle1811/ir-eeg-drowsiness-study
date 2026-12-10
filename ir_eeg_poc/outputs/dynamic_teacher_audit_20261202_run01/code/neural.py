import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
import run as r
from sequence_model import FullfaceTCNGRUCausal
torch.set_num_threads(1)
O=r.O;(O/'neural_folds').mkdir(exist_ok=True)

def train(tr,mode,seed,wd,epochs,tests,savepath=None):
 torch.manual_seed(seed);xs=[];ys=[];ws=[];spans=[];at=0
 cls=np.bincount([r.B[i]['y'] for i in tr],minlength=2);cw=len(tr)/(2*cls)
 for i in tr:
  b=r.B[i];x=b['seq'];ch=r.chunks(len(x),0 if mode=='CS' else 2)
  labels=r.labels(tuple(tr),i,0 if mode=='CS' else 2,'PE' if mode=='CS_pair_T' else None,0)
  xs.extend(x);spans.extend([at+c for c in ch]);at+=len(x)
  ys.extend(labels);ws.extend([cw[b['y']]/len(ch)]*len(ch))
 x=np.array(xs);mu=np.nanmean(x,axis=(0,1));sd=np.nanstd(x,axis=(0,1))+1e-6
 def tensor(xx):return torch.tensor(np.nan_to_num((xx-mu)/sd).reshape(-1,2,15,24),dtype=torch.float32)
 xx=tensor(x);yy=torch.tensor(ys,dtype=torch.float32);ww=torch.tensor(ws,dtype=torch.float32)
 M=FullfaceTCNGRUCausal(dropout=.15 if wd==.001 else .30);opt=torch.optim.Adam(M.parameters(),lr=.0015,weight_decay=wd)
 tx=[tensor(r.B[i]['seq']) for i in tests];result={}
 for ep in range(1,epochs+1):
  M.train();p=M(xx).clamp(1e-5,1-1e-5);logit=torch.logit(p)
  z=torch.stack([logit[s].mean() for s in spans]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(z,yy,reduction='none')*ww).sum()/ww.sum()
  opt.zero_grad();loss.backward();opt.step()
  if ep in [15,30] or ep==epochs:
   M.eval();pp=[]
   with torch.no_grad():
    for i,x in zip(tests,tx):
     v=torch.logit(M(x).clamp(1e-5,1-1e-5)).numpy();ch=r.chunks(len(v),0 if mode=='CS' else 2)
     pp.append(float(1/(1+np.exp(-np.mean([v[c].mean() for c in ch])))))
   result[ep]=pp
 if savepath is not None:torch.save(dict(state_dict=M.state_dict(),mu=mu,sd=sd,mode=mode,seed=seed,wd=wd,epochs=epochs,subjects=sorted({r.B[i]['subject'] for i in tr})),savepath)
 return result

def fold(task):
 s,seed,mode=task;path=O/'neural_folds'/f'{mode}_{s}_{seed}.json'
 if path.exists():return json.loads(path.read_text())
 r.init();start=time.time();tr=tuple(i for i,b in enumerate(r.B) if b['subject']!=s);te=[i for i,b in enumerate(r.B) if b['subject']==s]
 split=list(GroupKFold(3).split(tr,groups=[r.B[i]['subject'] for i in tr]));scores={}
 for wd in [.001,.005]:
  ys=[];pred={15:[],30:[]}
  for a,v in split:
   tt=tuple(tr[j] for j in a);vv=[tr[j] for j in v];out=train(tt,mode,seed,wd,30,vv)
   ys.extend([r.B[i]['y'] for i in vv])
   for ep in pred:pred[ep].extend(out[ep])
  for ep in pred:scores[(wd,ep)]=balanced_accuracy_score(ys,np.array(pred[ep])>=.5)
 wd,ep=max(scores,key=scores.get);p=train(tr,mode,seed,wd,ep,te)[ep]
 rows=[dict(branch=mode,key=r.B[i]['key'],subject=s,y=r.B[i]['y'],p=q,seed=seed,wd=wd,epoch=ep,inner_bacc=scores[(wd,ep)]) for i,q in zip(te,p)]
 path.write_text(json.dumps(rows));print('neural',mode,s,seed,round(time.time()-start,1),flush=True);return rows

if __name__=='__main__':
 r.init();tasks=[(s,seed,mode) for mode in ['CS','CS_pair_base','CS_pair_T'] for s in sorted({b['subject'] for b in r.B}) for seed in [11,29,47]]
 rows=[]
 with ProcessPoolExecutor(4) as ex:
  for rr in ex.map(fold,tasks):
   rows.extend(rr);pd.DataFrame(rows).to_csv(O/'neural_predictions.csv',index=False)
 print('NEURAL DONE',flush=True)
