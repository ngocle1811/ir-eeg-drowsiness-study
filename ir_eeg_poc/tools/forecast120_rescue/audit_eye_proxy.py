"""Compare cached detector scores to existing human labels, without inventing negatives."""
from base import *
import csv
from collections import Counter

def main():
    f=Features();out=OUT/'eye_proxy_audit';out.mkdir(exist_ok=True)
    events=[];machine=read(OUT/'events/machine_events.json')
    for r in read(OUT/'human_eye_events.json'):
        tr=f.trace(r['key']);m=(tr['source_s']>=r['start'])&(tr['source_s']<r['end'])
        valid=m&(tr['status_code']==0)&np.isfinite(tr['p_closed_pair'])
        p=tr['p_closed_pair'][valid]
        overlap=[e for e in machine if e['session']==r['key'] and e['complete'] and e['duration_s']>=1-1e-9
            and min(e['end_s'],r['end'])>max(e['start_s'],r['start'])]
        events.append(dict(id=r['id'],key=r['key'],person=r['person'],duration=r['end']-r['start'],
            points=int(m.sum()),valid_points=int(valid.sum()),mean_score=float(p.mean()) if len(p) else None,
            fraction_ge02=float((p>=.2).mean()) if len(p) else None,machine_long_overlaps=[e['id'] for e in overlap]))
    frames=[];file=POC/'outputs/eye_learning_20261116_run01/inventory/eye_frame_pairs.csv'
    with file.open(encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            tr=f.trace(r['source_key']);idx=int(r['frame_index'])
            if tr is None:continue
            ii=np.flatnonzero(tr['frame_index']==idx)
            if len(ii)!=1:continue
            i=int(ii[0]);p=float(tr['p_closed_pair'][i])
            if tr['status_code'][i]!=0 or not np.isfinite(p):continue
            frames.append(dict(**r,score=p,y=int(r['state']=='closed')))
    result={}
    if frames:
        y=np.array([r['y'] for r in frames]);p=np.array([r['score'] for r in frames]);s=np.array([int(r['subject_id']) for r in frames])
        for cut in [.2,.35,.5]:result[str(cut)]=metric(y,p,p>=cut,s)
    dump(out/'results.json',dict(events=events,frame_pairs_exact_trace_match=frames,threshold_diagnostics=result,
        human_long_events=sum(e['duration']>=1-1e-9 for e in events),
        human_long_with_any_machine_overlap=sum(e['duration']>=1-1e-9 and bool(e['machine_long_overlaps']) for e in events),
        source_sha=sha(file),limitation='Targeted existing labels, unknown side kept. Overlap is detector coverage, not correct onset or forecasting. Unreviewed time is never human-negative.'))
    print('eye audit',len(events),'events,',len(frames),'exact frame pairs',flush=True)
if __name__=='__main__':main()
