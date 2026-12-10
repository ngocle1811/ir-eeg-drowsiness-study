"""Remove inherited EEG/EOG requirements from camera forecasting eligibility."""
from base import *
from prepare_events import make_labels
from collections import Counter

def main():
    out=OUT/'events_cameraonly';out.mkdir(exist_ok=True)
    assert not (out/'features.npz').exists()
    f=Features();rows=[];vectors=[];spans={};skips=[];machine=[]
    for path in sorted((f.roll/'raw').glob('*.npz')):
        key=path.stem
        if int(key.split('-')[0])==1:continue
        c=f.cache(key);tr=f.trace(key)
        if c is None or tr is None:
            skips.append(dict(key=key,reason='no_raw_camera_or_eye_trace'));continue
        blocks=MC.blocks(tr)
        spans[key]=[(float(tr['source_s'][b[0]]),float(tr['source_s'][b[-1]])) for b in blocks]
        machine.extend(MC.events_from_trace(key,tr))
        count=0
        for t in range(120,int(np.floor(c.raw['t'][-1]))+1):
            v=f.vector(key,float(t))
            if v is None:continue
            rows.append(dict(keys=key,t=float(t),subjects=int(key.split('-')[0]),y=-2,negative=False));vectors.append(v);count+=1
        f.verify(key,240);print('camera_only',key,count,flush=True)
    d={k:np.array([r[k] for r in rows]) for k in rows[0]}
    d.update({k:np.stack([v[k] for v in vectors]) for k in vectors[0]})
    np.savez_compressed(out/'features.npz',**d)
    human=read(OUT/'events/human_events.json')
    hybrid=[e for e in machine if not any(e['session']==h['session'] and e['end_s']>=h['start_s'] and h['end_s']>=e['start_s'] for h in human)]+human
    for name,data in [('machine',machine),('human',human),('hybrid',hybrid)]:dump(out/f'{name}_events.json',data)
    for name,lead,hor in [('hybrid5_10',5,10),('hybrid5_30',5,30)]:
        y=make_labels(d,hybrid,spans,lead,hor)
        np.savez_compressed(out/f'{name}_labels.npz',y=y,negative=y==0)
        dump(out/f'{name}_protocol.json',dict(status='locked_before_fit',lead=lead,horizon=hor,human_augmented=True,
            target='complete closure>=1s; automatic reference augmented with confirmed human positives',
            removed_requirement='No EEG/EOG/PVT needed for row eligibility; missing eye input imputed inside training',
            counts=dict(Counter(map(str,y))),alert_budgets_per_proxy_negative_hour=[5,10],max_active_fraction=.2,
            human_evaluation='known-positive recall, never assume unreviewed intervals human-negative',independent_confirmation=False))
    dump(out/'feature_audit.json',dict(rows=len(rows),people=np.unique(d['subjects']),sessions=np.unique(d['keys']),
        missing_eye_rows=int((~np.isfinite(d['EYE']).all(axis=1)).sum()),skips=skips,causal_checks=f.audit,source_hashes=f.hashes))
if __name__=='__main__':main()
