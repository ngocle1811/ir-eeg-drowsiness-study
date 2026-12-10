import pickle,json
import pandas as pd,numpy as np
import run as r,neural as n
O=r.O
raw=pd.concat([pd.read_csv(O/f) for f in ['tabular_predictions.csv','image_predictions.csv','neural_predictions.csv']],ignore_index=True)
lock={}
for name,a in raw.groupby('branch'):
 if name.startswith('CS'):
  lock[name]={str(seed):dict(wd=float(g.wd.mode().iloc[0]),epoch=int(g.epoch.mode().iloc[0])) for seed,g in a.groupby('seed')}
 else:lock[name]=dict(C=float(a.C.mode().iloc[0]))
(O/'final_lock.json').write_text(json.dumps(dict(rule='modal inner-selected hyperparameters across development folds; no holdout outcome used',configs=lock),indent=2))
r.init(True);tr=tuple(range(len(r.B)))
with (O/'holdout_bags.pkl').open('rb') as h:hh=pickle.load(h)
for b in hh:
 z=np.load(O/'image_cache'/f"{b['key']}.npz");b['image']=np.array([z['E'][(z['t']>=a)&(z['t']<e)].mean(0) for a,e in b['edges']])
te=list(range(len(r.B),len(r.B)+len(hh)));r.B.extend(hh);rows=[]
for name,config in lock.items():
 if name.startswith('CS'):
  for seed,cc in config.items():
   pp=n.train(tr,name,int(float(seed)),cc['wd'],cc['epoch'],te)[cc['epoch']]
   for i,p in zip(te,pp):rows.append(dict(branch=name,key=r.B[i]['key'],subject=1,y=r.B[i]['y'],p=p,seed=seed))
 else:
  model=r.fit(tr,r.CFG[name],config['C'])
  for i in te:rows.append(dict(branch=name,key=r.B[i]['key'],subject=1,y=r.B[i]['y'],p=r.pred(model,i,r.CFG[name][1]>0)))
 print('holdout',name,flush=True)
pd.DataFrame(rows).to_csv(O/'holdout_predictions_by_seed.csv',index=False)
pd.DataFrame(rows).groupby(['branch','key','subject','y'],as_index=False).p.mean().to_csv(O/'holdout_predictions.csv',index=False)
