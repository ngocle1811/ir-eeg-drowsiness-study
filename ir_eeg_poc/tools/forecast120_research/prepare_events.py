from common import *
from camera import Cached
from collections import Counter
import csv
TEACHERS=['EYE','EEG','EOG','EMG','ECG','PVT','PHYSIO']

def label_rows(keys,times,observed,events,minimum=1.):
    y=np.full(len(times),-2,int);negative=np.zeros(len(times),bool)
    for key in np.unique(keys):
        es=[e for e in events if e['session']==key]
        long=[e for e in es if e['complete'] and e['duration_s']>=minimum-1e-9]
        for i in np.flatnonzero(keys==key):
            if not observed[i]:continue
            t=times[i]
            if any(not e['complete'] and e['start_s']-10<=t<=e['end_s'] for e in es):continue
            if any(e['start_s']<=t<=e['end_s'] for e in long):y[i]=-1;continue
            if any(5<=e['start_s']-t<=10 for e in long):y[i]=1;continue
            if any(e['start_s']-10<=t<=e['end_s']+10 for e in long):y[i]=-3;continue
            y[i]=0;negative[i]=True
    return y,negative

def main():
    out=OUT/'events';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'dataset.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',target='machine complete closure >=1s onset5-10s after forecast',history='exact enrolled10 trailing120s with retained causal reference',
        grid_s=1,teachers=TEACHERS,student='same10 logistic C=.3, alpha=.25',
        thresholds='inner3 subject folds; false episodes<=5 per proxy-negative hour, active<=20%; maximize mean-person event recall',
        split='outer whole-person heldout; teacher crossfit3 inside every inner/final student scope',
        min_opportunity_points=4,merge_gap_s=3,negative_guard_s=10,proxy_only=True,human_negative_hours=None,
        uncertainty='person clustered fixed predictions; exploratory, no independent confirmation'))
    old=POC/'outputs/machine_event_forecast_20261207_run01';later=POC/'outputs/machine_event_forecast_20261207_run02'
    rows=read(old/'rows.json');ev=read(old/'machine_events.json');a=load(old/'features.npz');phys=load(later/'features_ecg_v2.npz')
    roll=POC/'outputs/kss_rolling_runtime_20261209_run01';refs=read(roll/'references.json')
    keep=[];vectors=[];checks=[];source_hashes={}
    for key in np.unique(a['session']):
        path=roll/'raw'/f'{key}.npz'
        if not path.exists():continue
        raw=load(path);ref=refs[str(int(key.split('-')[0]))];cache=Cached(raw,ref,key!=ref['key']);source_hashes[str(path)]=sha(path)
        for t in (120,240,480):cache.verify(t);checks.append(dict(key=str(key),t=t,exact=True,truncation=True,future_poison=True))
        count=0
        for i in np.flatnonzero((a['session']==key)&(a['time']>=120)):
            x=cache.vector(float(a['time'][i]))
            if x is not None:keep.append(i);vectors.append(x);count+=1
        print('event features',key,count,flush=True)
    ix=np.asarray(keep);d=dict(X=np.asarray(vectors),keys=a['session'][ix],t=a['time'][ix],subjects=a['subject'][ix],source_index=ix)
    observed=np.array([rows[i]['future_observed'] for i in ix]);d['y'],d['negative']=label_rows(d['keys'],d['t'],observed,ev);d['future_observed']=observed
    d['EYE']=a['camera'][ix];d['EEG']=phys['eeg'][ix,:24];d['EOG']=phys['eog'][ix,:6];d['EMG']=phys['emg'][ix,:5];d['ECG']=phys['ecg'][ix,:7]
    rt={}
    with (POC/'outputs/camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):rt.setdefault(r['key'],[]).append([float(r[k]) for k in ('stim_s','resp_s','local_rt')])
    pv=[]
    for key,t in zip(d['keys'],d['t']):
        v=np.array(rt[str(key)]);m=(v[:,0]>=t-60)&(v[:,1]<t)&(v[:,2]>=.1);q=v[m,2]
        pv.append([q.mean(),np.mean(q>=.5),q.std(),np.log1p(len(q))] if len(q)>=3 else [np.nan]*4)
    d['PVT']=np.asarray(pv);d['PHYSIO']=np.c_[d['EEG'],d['EOG'],d['EMG']]
    np.savez_compressed(out/'dataset.npz',**d);dump(out/'machine_events.json',ev)
    for p in [old/'features.npz',old/'rows.json',old/'machine_events.json',later/'features_ecg_v2.npz',roll/'references.json',Path(__file__)]:source_hashes[str(p)]=sha(p)
    dump(out/'data_audit.json',dict(n=len(ix),people=np.unique(d['subjects']),counts=dict(Counter(map(str,d['y']))),
        causal_checks=checks,proxy_negative_hours=float(d['negative'].sum()/3600),source_hashes=source_hashes,dataset_sha=sha(out/'dataset.npz'),
        notes='Exact cached feature functions checked against prefix and poisoned future; EEG no Fz. ECG remains heuristic. Human unobserved regions are never promoted to human negatives.'))
if __name__=='__main__':main()
