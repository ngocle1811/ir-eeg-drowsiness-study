from common import *
from collections import Counter
from sklearn.metrics import roc_auc_score,average_precision_score

def main():
    rows,events,d=dataset(); ids=np.arange(len(rows))
    c=make_context(rows,events,ids); y=c['y']
    pred=np.load(PREV/'predictions.npz',allow_pickle=False)
    old_results=read(PREV/'results.json')
    results={}
    for method in old_results['methods']:
        s=pred[method]; th=pred[method+'_threshold_5']
        missed=[]; per=[]
        hits=set(old_results['methods'][method]['operating_points']['5']['hit_event_ids'])
        for e in c['events']:
            m=(d['session']==e['session'])&(d['time']<e['start_s'])&(d['time']>=e['start_s']-10)
            crossing=m&(s>=th)
            kind='hit' if e['id'] in hits else ('no_threshold_crossing' if not crossing.any() else 'episode_start_or_one_to_one')
            missed.append(dict(event_id=e['id'],subject=e['subject'],reason=kind,
                maximum_score=float(s[m].max()),threshold=float(th[m][0]),
                maximum_margin=float((s-th)[m].max())))
        for p in np.unique(d['subject']):
            m=(d['subject']==p)&(y>=0)
            pos=m&(y==1); neg=m&(y==0)
            per.append(dict(subject=int(p),positive_points=int(pos.sum()),negative_points=int(neg.sum()),
                auc=float(roc_auc_score(y[m],s[m])) if pos.any() and neg.any() else None,
                positive_median=float(np.median(s[pos])) if pos.any() else None,
                negative_median=float(np.median(s[neg])) if neg.any() else None,
                threshold=float(th[m][0]),max_score=float(s[m].max())))
        # Diagnostic only: thresholds applied to old held-out predictions, never deployment selection.
        curve={str(q):alarm_metrics(c,s,q) for q in (.1,.3,.5,.7,.9,.95,.99)}
        results[method]=dict(missed_reason_counts=dict(Counter(x['reason'] for x in missed)),
            events=missed,by_person=per,diagnostic_fixed_threshold_curve=curve,
            impossible_threshold_people=[int(p) for p in np.unique(d['subject']) if np.all(th[d['subject']==p]>1)],
            note='Threshold sweep is post-hoc diagnosis, not a validated operating point.')
    excluded=[]
    for e in events:
        if not e['complete'] or e['duration_s']<1-1e-9: continue
        m=(d['session']==e['session'])&(d['time']<e['start_s'])&(d['time']>=e['start_s']-10)
        n=int((m&(y==1)).sum())
        if n<8:
            excluded.append(dict(event_id=e['id'],session=e['session'],pre_input_points=int(m.sum()),
                eligible_pre_points=n,unknown_points=int((m&(y==-2)).sum()),ongoing_points=int((m&(y==-1)).sum()),
                reason='insufficient_input' if m.sum()<8 else 'future_observation_or_ongoing_guard'))
    out=dict(methods=results,excluded_long_events=excluded,
        exclusions=dict(Counter(x['reason'] for x in excluded)),
        candidate_duration_histogram={str(v):sum(e['complete'] and e['duration_s']>=v-1e-9 for e in events) for v in (.12,.5,1,1.2,2,3)},
        human_targets=False)
    write(RUN/'root_cause_audit.json',out)
    # Include all old run artifacts and human-review/source files in a frozen manifest.
    paths={str(p) for p in PREV.rglob('*') if p.is_file()}
    paths.update(read(PREV/'source_manifest.json').keys())
    write(RUN/'protected_manifest_before.json',{p:digest(p) for p in sorted(paths)})
    print(json.dumps(dict(exclusions=out['exclusions'],methods={k:v['missed_reason_counts'] for k,v in results.items()})))

if __name__=='__main__': main()
