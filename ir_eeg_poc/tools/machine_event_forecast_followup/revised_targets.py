from common import *
from collections import Counter

def revised_target_rows(rows,events,minimum=1.):
    by={}
    for e in events:by.setdefault(e['session'],[]).append(e)
    y=np.full(len(rows),-2,int);negative=np.zeros(len(rows),bool)
    for i,r in enumerate(rows):
        es=by.get(r['session'],[]);t=r['t_s']
        long=[e for e in es if e['complete'] and e['duration_s']>=minimum-1e-9]
        if any(e['start_s']<=t<=e['end_s'] for e in long):
            y[i]=-1;continue
        if any(not e['complete'] and e['start_s']<=t<=e['end_s'] for e in es):
            continue
        # One fully observed future positive proves the existential target,
        # even when another part of the future horizon is missing.
        if any(0<e['start_s']-t<=10 for e in long):
            y[i]=1;continue
        if not r['future_observed']:continue
        if any(not e['complete'] and e['start_s']-10<=t<=e['end_s'] for e in es):continue
        y[i]=0
        negative[i]=not any(e['start_s']-10<=t<=e['end_s']+10 for e in long)
    return y,negative

def revised_context(rows,events,ids,minimum=1.):
    c=make_context(rows,events,ids,minimum)
    c['y'],c['negative']=revised_target_rows([rows[i] for i in ids],events,minimum)
    c['events']=[]
    for e in events:
        if not e['complete'] or e['duration_s']<minimum-1e-9:continue
        m=(c['session']==e['session'])&(c['time']<e['start_s'])&(c['time']>=e['start_s']-10)&(c['y']==1)
        if m.sum()>=8:c['events'].append(e)
    return c

def audit():
    rows,events,d=dataset();ids=np.arange(len(rows))
    c=revised_context(rows,events,ids)
    a=make_context(rows,events,ids)
    restored=[e['id'] for e in c['events'] if e['id'] not in {q['id'] for q in a['events']}]
    assert np.array_equal(c['negative'],a['negative'])
    info=dict(old_events=len(a['events']),revised_events=len(c['events']),restored_ids=restored,
        revised_events_by_person=dict(Counter(e['subject'] for e in c['events'])),
        transitions=dict(Counter(f'{x}->{z}' for x,z in zip(a['y'],c['y']))),
        negative_mask_unchanged=True,
        explanation='Conservative old rule required the entire future horizon even for an observed positive. Revised rule relaxes only positive ascertainment and classifies observed ongoing events before future coverage.',
        training_methods_fixed_before_results=['camera10_lr','camera_long_lr','camera_long_hgb','eeg_teacher','fusion_lr'])
    write(RUN/'revised_target_audit.json',info);print(json.dumps(info))

if __name__=='__main__':audit()
