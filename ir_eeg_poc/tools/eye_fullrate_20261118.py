"""Fixed source-rate audit and four-arm LOPO; no parameter search."""
import json,csv,hashlib
from pathlib import Path
import numpy as np,joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .prepare_eye_learning_20261116 import bounds,measure,sha,table,write
from .eye_current_O_train_20261116 import statistics,metric
from .alarm_decision_sol_20261117 import weights
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'outputs/eye_learning_20261117_run02/current_O_final'
OUT=ROOT/'outputs/eye_fullrate_20261118_run02'

def descriptors(t,x,start,end):
 """Low EAR is a numeric proxy, not a confirmed blink or drowsiness label."""
 z=[];ev=[]
 dt=np.diff(t); med=float(np.median(dt)); gap=dt>2.5*med
 for e in range(2):
  v=x[:,e];valid=np.isfinite(v);ref=float(np.nanquantile(v,.9));rel=v/max(ref,1e-4)
  low=valid&(rel<.6);runs=[];j=0
  while j<len(t):
   if not low[j]:j+=1;continue
   k=j
   while k+1<len(t) and low[k+1] and not gap[k]:k+=1
   # Bracket a complete low episode by measured above-threshold valid samples.
   if j>0 and k+1<len(t) and valid[j-1] and valid[k+1] and not low[j-1] and not low[k+1] and not gap[j-1] and not gap[k]:
    onset=(t[j-1]+t[j])/2;offset=(t[k]+t[k+1])/2
    runs.append(offset-onset)
    ev.append(dict(eye=e,start=float(onset),end=float(offset),duration_proxy=float(offset-onset),first_low=float(t[j]),last_low=float(t[k]),sample_count=k-j+1,min_relative=float(np.min(rel[j:k+1]))))
   j=k+1
  pair=valid[:-1]&valid[1:]&~gap
  speed=np.diff(rel)[pair]/dt[pair]
  down=-speed[speed<0];up=speed[speed>0]
  z.extend([float(low.sum()/valid.sum()) if valid.any() else np.nan,len(runs)*60/(end-start),float(np.median(runs)) if runs else 0.,float(np.quantile(runs,.9)) if runs else 0.,float(np.quantile(down,.9)) if len(down) else 0.,float(np.quantile(up,.9)) if len(up) else 0.])
 return z,ev

def main():
 OUT.mkdir(exist_ok=False);(OUT/'models').mkdir()
 write(OUT/'protocol.json',dict(arms=['old16','source16','old16_shape5','old16_shape_source'],fits=24,people=[2,4,6,7,9,11],classifier='weighted logistic C1 lbfgs max_iter2000 random_state0',weights='equal person then class; train only median and weighted scaler',shape='per eye: low occupancy, complete low episodes/minute, median and q90 complete duration, q90 down/up relative velocity',low_threshold=.6,reference='within current30s q90 per eye; known at decision end; not realtime per-frame reference',no_search=True,missing='no interpolation; invalid points NaN; gaps>2.5 median step break episode and derivative',duration='midpoint crossing proxy; endpoints censored excluded; not physiological closure or confirmed blink',old16_control='expected CM [[71,25,4],[26,27,12],[0,20,62]]',source_sha256=sha(DATA/'data.npz'),limitations='reused development data; overlapping windows; unequal source rate retained; hypothesis-generating',research_source='https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf'))
 a=dict(np.load(DATA/'data.npz'));meta=json.loads((DATA/'windows.json').read_text());manifest=json.loads((DATA/'coordinate_source_manifest.json').read_text())
 src={};audit=[]
 for r in manifest:
  assert r['subject']!=1
  p=ROOT/r['coordinate_source'];q=ROOT/r['timestamp_source'];assert sha(p)==r['coordinate_sha256'] and sha(q)==r['timestamp_sha256']
  points=np.loadtxt(p).reshape(-1,68,2);t=np.loadtxt(q)[:,-1]/1000
  assert len(t)==len(points) and np.all(np.diff(t)>0)
  x=np.array([measure(p) if bounds(p) else [np.nan,np.nan] for p in points])
  src[r['key']]=(t,x)
  audit.append(dict(key=r['key'],source_rate_median_hz=float(1/np.median(np.diff(t))),points_sha256=sha(p),timestamps_sha256=sha(q)))
 old,names=statistics(a['raw'],a['source_missing']);full=[];s5=[];sf=[];events=[];comparisons=[]
 selected={int(r['index']) for r in json.loads((ROOT/'outputs/eye_eight_review_20261117_run01/selection_before_view.json').read_text())['rows']}
 signals={}
 for i,m in enumerate(meta):
  t,x=src[m['key']];fi=a['frame_indices'][i];valid=~a['source_missing'][i];assert np.allclose(x[fi][valid],a['raw'][i][valid],atol=1e-7,equal_nan=True)
  ix=(t>=m['history_start'])&(t<m['end']);tt=t[ix];xx=x[ix]
  assert np.all(tt<m['end'])
  f,_=statistics(xx[None],(~np.isfinite(xx))[None]);full.append(f[0])
  d,ee=descriptors(tt,xx,m['history_start'],m['end']);sf.append(d)
  d5,e5=descriptors(a['actual_times'][i],a['raw'][i],m['history_start'],m['end']);s5.append(d5)
  if i in selected:
   # Compare events using SAME threshold/reference: above function reference differs slightly at5Hz.
   # Record source episodes with no selected source frame inside observed low interval.
   for e in ee:
    hit=(a['actual_times'][i]>=e['first_low']-1e-9)&(a['actual_times'][i]<=e['last_low']+1e-9)
    events.append(dict(index=i,source=m['key'],**e,hit_by_5hz=bool(hit.any()),inside_target=bool(e['first_low']>=m['start'])))
   comparisons.append(dict(index=i,label=m['label'],subject=m['subject'],target_start=m['start'],source_frames=len(tt),source_episodes=len(ee),grid_episodes=len(e5),source_episodes_no_grid_hit=sum(not ((a['actual_times'][i]>=e['first_low']-1e-9)&(a['actual_times'][i]<=e['last_low']+1e-9)).any() for e in ee)))
   signals[f't_{i}']=tt;signals[f'ear_{i}']=xx
 features={'old16':old,'source16':np.array(full),'old16_shape5':np.c_[old,s5],'old16_shape_source':np.c_[old,sf]}
 np.savez_compressed(OUT/'features.npz',**features);np.savez_compressed(OUT/'eight_source_signals.npz',**signals)
 write(OUT/'source_audit.json',audit);table(OUT/'eight_events.csv',events);table(OUT/'eight_sampling.csv',comparisons)
 y=a['labels'];g=a['subjects'];rows=[];models=[]
 for person in np.unique(g):
  tr=np.flatnonzero(g!=person);te=np.flatnonzero(g==person);w=weights(y[tr],g[tr])
  for arm,z in features.items():
   im=SimpleImputer(strategy='median').fit(z[tr]);sc=StandardScaler().fit(im.transform(z[tr]),sample_weight=w)
   mo=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=0).fit(sc.transform(im.transform(z[tr])),y[tr],sample_weight=w)
   assert mo.n_iter_.max()<2000
   pb=mo.predict_proba(sc.transform(im.transform(z[te])));path=OUT/'models'/f'{arm}_hold{person}.joblib';joblib.dump((im,sc,mo),path)
   ii,ss,mm=joblib.load(path);assert np.array_equal(pb,mm.predict_proba(ss.transform(ii.transform(z[te]))))
   models.append(dict(arm=arm,heldout=int(person),train_indices=tr.tolist(),test_indices=te.tolist(),file=path.name,sha256=sha(path),reload_exact=True))
   for idx,p in zip(te,pb):rows.append(dict(arm=arm,index=int(idx),subject=int(g[idx]),label=int(y[idx]),prediction=int(p.argmax()),p_O0=float(p[0]),p_O1=float(p[1]),p_O2=float(p[2])))
 results=[];per=[]
 for arm in features:
  rr=sorted([r for r in rows if r['arm']==arm],key=lambda r:r['index']);assert [r['index'] for r in rr]==list(range(247))
  met=metric([r['label'] for r in rr],[r['prediction'] for r in rr]);cm=np.array(met['confusion_matrix'])
  results.append(dict(arm=arm,**met,O1_missed=int(cm[1,0]),O2_missed=int(cm[2,0]),O0_false=int(cm[0,1:].sum())))
  for p in np.unique(g):
   sub=[r for r in rr if r['subject']==p];per.append(dict(arm=arm,person=int(p),**metric([r['label'] for r in sub],[r['prediction'] for r in sub])))
 assert results[0]['confusion_matrix']==[[71,25,4],[26,27,12],[0,20,62]]
 table(OUT/'predictions.csv',rows);write(OUT/'results.json',results);write(OUT/'per_person.json',per);write(OUT/'model_manifest.json',models)
 assert sha(DATA/'data.npz')==json.loads((OUT/'protocol.json').read_text())['source_sha256']
 write(OUT/'verification.json',dict(status='passed',fits=24,model_reloads_exact=24,same247_allarms=True,train_only_transforms=True,no_future=True,original_data_unchanged=True,control_CM_matches=True))
 print(json.dumps(results),flush=True)
if __name__=='__main__':main()
