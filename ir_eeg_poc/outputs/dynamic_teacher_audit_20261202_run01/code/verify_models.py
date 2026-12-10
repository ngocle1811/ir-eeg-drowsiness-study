import json,pickle,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
import run as r,neural as n
O=r.O;(O/'models').mkdir(exist_ok=True);r.init(True);tr=tuple(range(len(r.B)))
with (O/'holdout_bags.pkl').open('rb') as h:hh=pickle.load(h)
for b in hh:
 z=np.load(O/'image_cache'/f"{b['key']}.npz");b['image']=np.array([z['E'][(z['t']>=a)&(z['t']<e)].mean(0) for a,e in b['edges']])
te=list(range(len(r.B),len(r.B)+3));r.B.extend(hh);lock=json.loads((O/'final_lock.json').read_text())['configs'];ref=pd.read_csv(O/'holdout_predictions_by_seed.csv');rows=[]
for name,c in lock.items():
 if name.startswith('CS'):
  for seed,config in c.items():
   out=n.train(tr,name,int(float(seed)),config['wd'],config['epoch'],te,O/'models'/f'{name}_{seed}.pt')[config['epoch']]
   a=ref[(ref.branch==name)&(ref.seed==float(seed))].sort_values('key')
   err=float(np.max(abs(a.p.to_numpy()-np.array(out))));assert err<1e-6
   ck=torch.load(O/'models'/f'{name}_{seed}.pt',weights_only=False);m=n.FullfaceTCNGRUCausal(dropout=.15 if ck['wd']==.001 else .30);m.load_state_dict(ck['state_dict']);m.eval()
   # Independent reload reproduces single-session inference without labels/EEG inputs.
   pp=[];start=time.perf_counter()
   for i in te:
    b=r.B[i];x=torch.tensor(np.nan_to_num((b['seq']-ck['mu'])/ck['sd']).reshape(-1,2,15,24),dtype=torch.float32)
    with torch.no_grad():v=torch.logit(m(x).clamp(1e-5,1-1e-5)).numpy()
    ch=r.chunks(len(v),0 if name=='CS' else 2);pp.append(float(1/(1+np.exp(-np.mean([v[q].mean() for q in ch])))))
   reloaderr=float(np.max(abs(np.array(out)-pp)));assert reloaderr<1e-6
   rows.append(dict(branch=name,seed=seed,retrain_max_error=err,reload_max_error=reloaderr,ms_per_session=(time.perf_counter()-start)*1000/3))
 else:
  m=r.fit(tr,r.CFG[name],c['C']);path=O/'models'/f'{name}.pkl';path.write_bytes(pickle.dumps(m));m2=pickle.loads(path.read_bytes());start=time.perf_counter()
  pp=[r.pred(m2,i,r.CFG[name][1]>0) for i in te];elapsed=(time.perf_counter()-start)*1000/3
  a=ref[ref.branch==name].sort_values('key');err=float(np.max(abs(a.p.to_numpy()-pp)));assert err<1e-9
  rows.append(dict(branch=name,seed=None,retrain_max_error=err,reload_max_error=err,ms_per_session=elapsed))
pd.DataFrame(rows).to_csv(O/'model_reload_and_timing.csv',index=False)
print('verified',len(rows),'models; timing is classifier-only, excludes extraction',flush=True)
