from base import *
from event_metrics import alarms,choose,uncertainty
from collections import Counter
import argparse

def context(d,events,ids,lead,horizon,human=False):
    key=d['keys'][ids];t=d['t'][ids];s=d['subjects'][ids];y=d['y'][ids]
    eligible=[];matches={}
    human_available=np.ones(len(ids),bool)
    if human:
        for e in events:
            human_available&=~((key==e['session'])&(t>=e['start_s'])&(t<=e['end_s']))
    for e in events:
        if not e['complete'] or e['duration_s']<float(d.get('minimum_s',1.))-1e-9:continue
        m=(key==e['session'])&(e['start_s']-t>=lead)&(e['start_s']-t<=horizon)
        if not human:m&=y==1
        else:m&=human_available
        if m.sum()<4:continue
        j=len(eligible);eligible.append(e)
        for i in np.flatnonzero(m):matches.setdefault(int(i),[]).append(j)
    group=np.cumsum(np.r_[True,(key[1:]!=key[:-1])|(np.diff(t)>1.001)])
    return dict(keys=key,t=t,s=s,y=y,negative=np.zeros(len(ids),bool) if human else d['negative'][ids],
        events=eligible,matches=matches,group=group)

def run(name,base_name='events'):
    base=OUT/base_name;out=base/name;out.mkdir(exist_ok=True)
    assert not (out/'predictions.npz').exists()
    d=load(base/'features.npz');d.update(load(base/f'{name}_labels.npz'));proto=read(base/f'{name}_protocol.json')
    lead,hor=proto['lead'],proto['horizon']
    events=read(base/proto.get('reference_event_file','hybrid_events.json' if proto['human_augmented'] else 'machine_events.json'))
    human=read(base/proto.get('human_event_file','human_events.json'))
    ex=Nested(d,['EYE'] if base_name=='events_cameraonly' else ['EYE','EEG','PHYSIO'],student='trees')
    arms=ex.arms+['CAM10_LR','CAM43_LR','CAM43_TREE','TIME_LR']
    n=len(d['y']);ids=np.arange(n);s=d['subjects'];y=d['y'];people=np.unique(s);selection=[]
    ps={a:np.full(n,np.nan) for a in arms}
    th={b:{a:np.full(n,np.nan) for a in arms} for b in [5,10]}
    def scope(tr,ev,tag):
        q=ex.scope(tr,ev,tag);tr=tr[y[tr]>=0]
        for arm,field,fit in [('CAM10_LR','X',fit_predict),('CAM43_LR','CAM43',fit_predict),
            ('CAM43_TREE','CAM43',fit_tree_student),('TIME_LR','NUISANCE',fit_predict)]:
            x=d[field]
            med=np.array([np.nanmedian(v) if np.isfinite(v).any() else 0 for v in x[tr].T])
            q[arm]=fit(np.where(np.isfinite(x[tr]),x[tr],med),y[tr],s[tr],np.where(np.isfinite(x[ev]),x[ev],med))
        return q
    for fi,u in enumerate(people):
        tr=ids[s!=u];ev=ids[s==u];inner={a:np.full(n,np.nan) for a in arms}
        for j,g in enumerate(groups(s[tr])):
            learn=tr[~np.isin(s[tr],g)];val=tr[np.isin(s[tr],g)]
            for a,v in scope(learn,val,f'outer{u}_inner{j}').items():inner[a][val]=v
        q=scope(tr,ev,f'outer{u}_final');c=context(d,events,tr,lead,hor)
        for a in arms:
            ps[a][ev]=q[a]
            for budget in [5,10]:
                cut,m=choose(c,inner[a][tr],budget)
                th[budget][a][ev]=cut
                selection.append(dict(person=int(u),arm=a,budget=budget,threshold=cut,inner=m))
        dump(out/'status.json',dict(stage='fitting',outer_done=fi+1,outer_total=len(people)))
        print(name,'person',int(u),'done',flush=True)
    c=context(d,events,ids,lead,hor);h=context(d,human,ids,lead,hor,True)
    results={};payload={k:d[k] for k in ['y','subjects','keys','t','negative']}
    for a in arms:
        payload[a+'_p']=ps[a]
        for budget in [5,10]:
            cut=th[budget][a];payload[a+f'_threshold_b{budget}']=cut
            m=alarms(c,ps[a]-cut,0,True)
            m['interval']=uncertainty(m)
            hm=alarms(h,ps[a]-cut,0,True)
            results[a+f'_b{budget}']=dict(reference=m,human_known_positive=hm)
    np.savez_compressed(out/'predictions.npz',**payload)
    dump(out/'results.json',dict(methods=results,protocol=proto,reference_events=c['events'],
        eligible_known_human_events=h['events'],limitation='Mixed/proxy reference; human recall has no validated negative hours. Adaptive development, not confirmation.'))
    dump(out/'teacher_fit_audit.json',ex.audit);dump(out/'nested_scope_audit.json',ex.scope_audit);dump(out/'thresholds.json',selection)
    dump(out/'status.json',dict(stage='complete',rows=n,arms=len(results)))
    for a in arms:
        m=results[a+'_b5'];r=m['reference'];h=m['human_known_positive']
        print(name,a,'reference',r['hits'],'/',r['events'],'false/h',round(r['false_per_hour'],3),'human',h['hits'],'/',h['events'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');p.add_argument('--base',default='events');a=p.parse_args()
    for name in a.names:run(name,a.base)
