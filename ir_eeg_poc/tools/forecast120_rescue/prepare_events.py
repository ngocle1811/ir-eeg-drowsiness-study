"""Extend the same 120-second inputs and audit full future observation coverage."""
from base import *
from collections import Counter

def make_labels(d,events,spans,lead,horizon,minimum=1.,guard=10.):
    y=np.full(len(d['t']),-2,int)
    for key in np.unique(d['keys']):
        ix=np.flatnonzero(d['keys']==key);tt=d['t'][ix]
        observed=np.zeros(len(ix),bool)
        for a,b in spans[str(key)]:
            observed|=(tt>=a)&(tt+horizon+1.2<=b)
        yy=np.where(observed,0,-2)
        es=[e for e in events if e['session']==key]
        for e in es:
            if not e['complete']:
                yy[(tt>=e['start_s']-horizon)&(tt<=e['end_s'])]=-2
            elif e['duration_s']>=minimum-1e-9:
                yy[(tt>=e['start_s']-horizon)&(tt<=e['end_s']+guard)&(yy>=0)]=-3
        for e in es:
            if e['complete'] and e['duration_s']>=minimum-1e-9:
                delta=e['start_s']-tt
                yy[(delta>=lead)&(delta<=horizon)&observed&(yy!=-2)]=1
        for e in es:
            if e['complete'] and e['duration_s']>=minimum-1e-9:
                yy[(tt>=e['start_s'])&(tt<=e['end_s'])]=-1
        y[ix]=yy
    return y

def main():
    out=OUT/'events';out.mkdir(exist_ok=True)
    assert not (out/'features.npz').exists()
    d=load(OLD/'events/dataset.npz');f=Features();ordered=np.zeros((len(d['t']),30));spans={}
    for key in np.unique(d['keys']):
        c=f.cache(str(key));tr=f.trace(str(key));clean=MC.blocks(tr)
        spans[str(key)]=[(float(tr['source_s'][b[0]]),float(tr['source_s'][b[-1]])) for b in clean]
        for i in np.flatnonzero(d['keys']==key):
            t=float(d['t'][i]);np.testing.assert_array_equal(c.vector(t),d['X'][i])
            ordered[i]=np.concatenate([c.windows[z]-np.asarray(c.ref['baseline']) for z in (t-60,t-30,t)])
        f.verify(str(key),240)
        print('ordered',key,flush=True)
    d['CAM43']=np.c_[ordered,d['EYE']];d['NUISANCE']=np.c_[d['t'],[int(k.split('-')[1]) for k in d['keys']]]
    np.savez_compressed(out/'features.npz',**d)
    machine=read(OLD/'events/machine_events.json')
    human=[dict(id='HUMAN-'+r['id'],session=r['key'],subject=r['person'],start_s=r['start'],end_s=r['end'],
        duration_s=r['end']-r['start'],complete=True,source='human_accepted_machine_boundaries',side=r.get('side','unknown'))
        for r in read(OUT/'human_eye_events.json') if r['end']-r['start']>=1-1e-9]
    hybrid=[e for e in machine if not any(e['session']==h['session'] and e['end_s']>=h['start_s'] and h['end_s']>=e['start_s'] for h in human)]+human
    dump(out/'machine_events.json',machine);dump(out/'human_events.json',human);dump(out/'hybrid_events.json',hybrid)
    for name,lead,hor,use_human in [('machine5_10',5,10,False),('hybrid5_10',5,10,True),('hybrid5_30',5,30,True),('hybrid30_60',30,60,True)]:
        ev=hybrid if use_human else machine;y=make_labels(d,ev,spans,lead,hor)
        np.savez_compressed(out/f'{name}_labels.npz',y=y,negative=y==0)
        dump(out/f'{name}_protocol.json',dict(status='locked_before_fit',lead=lead,horizon=hor,human_augmented=use_human,
            target='complete closure>=1s; machine or human-augmented reference',counts=dict(Counter(map(str,y))),
            alert_budgets_per_proxy_negative_hour=[5,10],max_active_fraction=.2,
            human_evaluation='known-positive recall only; no unreviewed interval is a human negative',
            no_independent_confirmation=True))
    dump(out/'feature_audit.json',dict(causal_checks=f.audit,source_hashes=f.hashes,
        all_original10_equal=True,dimensions43='ordered30 plus causal last10s eye13',human_long_events=len(human),
        human_by_person=dict(Counter(e['subject'] for e in human))))

if __name__=='__main__':main()
