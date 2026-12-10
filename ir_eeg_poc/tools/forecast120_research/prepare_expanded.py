"""Remove inherited EEG/eye-cohort filters when only camera/PVT/KSS are needed."""
from common import *
import csv
from collections import Counter

def main():
    out=OUT/'expanded';out.mkdir(parents=True,exist_ok=True);assert not (out/'dataset.npz').exists()
    dump(out/'protocol.json',dict(status='locked_before_fit',reason='Original217 inherits eye/EEG availability; count and use all valid camera10 and timed PVT responses',
        grid_s=30,range_s=[120,540],target='same mean future RT>=450ms in [t+30,t+60); >=3 responses RT>=100ms',
        selection='camera120 quality + existing sync criteria + >=3 past PVT responses; no EEG/eye feature gate',
        teachers=['PVT','KSS','NUISANCE'],learners=['same10 LR','same10 ExtraTreesRegressor'],
        limitation='Overlapping inputs and same13 people; extra rows are not new independent subjects. Teacher matrix uses original217 for cross-sensor comparability.'))
    rollpath=POC/'outputs/kss_rolling_runtime_20261209_run01/rolling_dataset.npz';roll=load(rollpath)
    source=POC/'outputs/camera_eeg_target_study_20261125_run01';rtpath=source/'s0_dev_rt_events.csv';syncpath=source/'sync_audit.csv'
    rows=list(csv.DictReader(rtpath.open(encoding='utf-8-sig')))
    rt={k:np.array([[float(r[x]) for x in ('stim_s','resp_s','local_rt')] for r in rows if r['key']==k]) for k in {r['key'] for r in rows}}
    sync={r['key']:r for r in csv.DictReader(syncpath.open(encoding='utf-8-sig'))};kept=[];excluded=[]
    for i,(key,t) in enumerate(zip(roll['key'],roll['t'])):
        if roll['subject'][i]==1 or t>540:continue
        reason=[]
        if not roll['available'][i]:reason.append('camera120_quality')
        if key not in rt:excluded.append(dict(key=str(key),t=int(t),reason=['no_raw_PVT']));continue
        sy=sync[str(key)]
        if not(sy['cam_ok']=='True' and float(sy['resp_p95_ms'])<=30 and float(sy['resp_uniq'])>=.95):reason.append('sync')
        v=rt[str(key)];f=(v[:,0]>=t+30)&(v[:,1]<t+60)&(v[:,2]>=.1);p=(v[:,0]>=t-60)&(v[:,1]<t)&(v[:,2]>=.1)
        if f.sum()<3:reason.append('future_responses_lt3')
        if p.sum()<3:reason.append('past_responses_lt3')
        if reason:excluded.append(dict(key=str(key),t=int(t),reason=reason));continue
        q=v[p,2]
        kept.append(dict(roll_index=i,y=int(v[f,2].mean()>=.45),future_rt=float(v[f,2].mean()),
            past=[float(q.mean()),float(np.mean(q>=.5)),float(q.std()),float(np.log1p(len(q)))],past_max_response=float(v[p,1].max())))
    ix=np.array([r['roll_index'] for r in kept]);d=dict(X=roll['x'][ix],y=np.array([r['y'] for r in kept]),subjects=roll['subject'][ix],keys=roll['key'][ix],t=roll['t'][ix],KSS=roll['kss'][ix,None],PVT=np.array([r['past'] for r in kept]))
    d['sample_ids']=np.array([f'F30_{k}_t{t:03}' for k,t in zip(d['keys'],d['t'])]);d['current_y']=(d['PVT'][:,0]>=.45).astype(int)
    d['NUISANCE']=np.c_[d['t'],[int(k.split('-')[1]) for k in d['keys']]]
    assert all(r['past_max_response']<t for r,t in zip(kept,d['t']))
    old=load(OUT/'pvt/dataset.npz');lookup={sid:i for i,sid in enumerate(d['sample_ids'])}
    for i,sid in enumerate(old['sample_ids']):
        j=lookup[sid];assert old['y'][i]==d['y'][j];np.testing.assert_array_equal(old['X'][i],d['X'][j]);np.testing.assert_array_equal(old['PVT'][i],d['PVT'][j])
    np.savez_compressed(out/'dataset.npz',**d)
    def count(mask):return dict(n=int(mask.sum()),positive=int(d['y'][mask].sum()),people=len(np.unique(d['subjects'][mask])),positive_people=len(np.unique(d['subjects'][mask&(d['y']==1)])))
    audit=dict(all30=count(np.ones(len(ix),bool)),grid60=count(d['t']%60==0),t120=count(d['t']==120),new_slow=int(((d['current_y']==0)&(d['y']==1)).sum()),
        prior217_exact_matches=len(old['y']),excluded=excluded,sources={str(p):sha(p) for p in (rollpath,rtpath,syncpath,Path(__file__))})
    dump(out/'data_audit.json',audit);print(json.dumps({k:v for k,v in audit.items() if k not in ('excluded','sources')}))
    labels_path=POC/'outputs/early_warning_01_20261111_run01/expression_labels.json'
    labels=[r for r in read(labels_path) if r['type']=='eye_closed' and r['status']=='confirmed']
    durations=np.array([r['end']-r['start'] for r in labels])
    dump(OUT/'human_duration_audit.json',dict(confirmed= len(labels),duration_ge1=int((durations>=1).sum()),duration_ge1p2=int((durations>=1.2).sum()),
        below1=int((durations<1).sum()),sessions=sorted({r['session_id'] for r in labels}),sides=dict(Counter(r.get('side','missing') for r in labels)),
        source_sha=sha(labels_path),source=str(labels_path),negative_hours=None,meaning='Durations from saved source-time marks, no new visual confirmation; side unknown cannot claim independent bilateral validation'))
if __name__=='__main__':main()
