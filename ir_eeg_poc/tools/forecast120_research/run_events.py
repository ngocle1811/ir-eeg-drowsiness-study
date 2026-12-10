from common import *
from prepare_events import TEACHERS
from event_metrics import context,alarms,choose,uncertainty
from collections import Counter

def main(lead=5):
    base=OUT/'events';out=base if lead==5 else OUT/'events_lead1';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'predictions.npz').exists()
    d=load(base/'dataset.npz');events=read(base/'machine_events.json')
    if lead==1:
        protocol=read(base/'protocol.json');protocol.update(status='locked_before_followup_fit',target='machine complete closure>=1s onset1-10s after forecast',
            exploratory_followup=True,reason='Test a shorter usable lead; do not relabel it as5s advance',parent_feature_source=str(base/'dataset.npz'))
        dump(out/'protocol.json',protocol);d['lead_s']=np.array(1.)
        for e in events:
            if not e['complete'] or e['duration_s']<1-1e-9:continue
            m=(d['keys']==e['session'])&(e['start_s']-d['t']>=1)&(e['start_s']-d['t']<=10)&(d['y']==-3)
            d['y'][m]=1
        np.savez_compressed(out/'dataset.npz',**d);dump(out/'machine_events.json',events)
    ex=Nested(d,TEACHERS)
    n=len(ex.y);ids=np.arange(n);ps={a:np.full(n,np.nan) for a in ex.arms};ths={a:np.full(n,np.nan) for a in ex.arms};selection=[]
    for fold,person in enumerate(np.unique(ex.s)):
        train=ids[ex.s!=person];test=ids[ex.s==person];inner={a:np.full(n,np.nan) for a in ex.arms}
        for j,g in enumerate(groups(ex.s[train])):
            tr=train[~np.isin(ex.s[train],g)];val=train[np.isin(ex.s[train],g)]
            scores=ex.scope(tr,val,f'outer{person}_inner{j}')
            for a in ex.arms:inner[a][val]=scores[a]
        scores=ex.scope(train,test,f'outer{person}_final');c=context(d,events,train)
        for a in ex.arms:
            cut,m=choose(c,inner[a][train]);ps[a][test]=scores[a];ths[a][test]=cut
            selection.append(dict(person=int(person),arm=a,threshold=cut,inner=m))
        np.savez_compressed(out/f'checkpoint_{person}.npz',**{a+'_p':v for a,v in ps.items()},**{a+'_threshold':v for a,v in ths.items()})
        dump(out/'status.json',dict(stage='fitting',outer_done=fold+1,outer_total=13,teacher_fits=len(ex.audit)))
        print('EVENT outer',person,'completed',flush=True)
    payload={k:d[k] for k in ('y','subjects','keys','t','negative')}
    for a in ex.arms:payload.update({a+'_p':ps[a],a+'_threshold':ths[a]})
    np.savez_compressed(out/'predictions.npz',**payload)
    c=context(d,events,ids);results={};base=alarms(c,ps['CAM10']-ths['CAM10'],0)
    counts=Counter(e['subject'] for e in c['events']);dominant=counts.most_common(1)[0][0]
    for a in ex.arms:
        m=alarms(c,ps[a]-ths[a],0,True);m['interval']=uncertainty(m);m['versus_camera']=uncertainty(m,base)
        if a.startswith('S_'):
            sh='SH_'+a[2:];m['versus_shuffle']=uncertainty(m,alarms(c,ps[sh]-ths[sh],0))
        remaining=ids[ex.s!=dominant];cc=context(d,events,remaining)
        m['without_dominant']=dict(person=int(dominant),refit=False,metrics=alarms(cc,ps[a][remaining]-ths[a][remaining],0))
        results[a]=m
    dump(out/'results.json',dict(methods=results,minimum_lead_s=lead,eligible_events=c['events'],events_by_person=counts,
        limits='Machine proxy only; negative hours not human-confirmed; intervals conditional fixed predictions; repeated-development cohorts'))
    dump(out/'teacher_fit_audit.json',ex.audit);dump(out/'nested_scope_audit.json',ex.scope_audit);dump(out/'thresholds.json',selection)
    dump(out/'status.json',dict(stage='complete',rows=n,arms=len(ex.arms),teacher_fits=len(ex.audit)))
    for a,m in results.items():print(a,'hits',m['hits'],'/',m['events'],'false/h',round(m['false_per_hour'],3),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lead',type=int,choices=[1,5],default=5);main(p.parse_args().lead)
