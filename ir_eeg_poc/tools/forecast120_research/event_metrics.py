from common import *

def context(d,events,ids,minimum=1.):
    lead=float(d.get('lead_s',5.))
    key=d['keys'][ids];t=d['t'][ids];s=d['subjects'][ids]
    y=d['y'][ids];neg=d['negative'][ids]
    eligible=[]
    for e in events:
        if not e['complete'] or e['duration_s']<minimum-1e-9:continue
        m=(key==e['session'])&(e['start_s']-t>=lead)&(e['start_s']-t<=10)&(y==1)
        if m.sum()>=4:eligible.append(e)
    matches={}
    for j,e in enumerate(eligible):
        for i in np.flatnonzero((key==e['session'])&(e['start_s']-t>=lead)&(e['start_s']-t<=10)):
            matches.setdefault(int(i),[]).append(j)
    group=np.cumsum(np.r_[True,(key[1:]!=key[:-1])|(np.diff(t)>1.001)])
    return dict(keys=key,t=t,s=s,y=y,negative=neg,events=eligible,matches=matches,group=group)

def alarms(c,p,cut,details=False):
    positive=np.flatnonzero(p>=cut)
    starts=positive[np.r_[True,(c['group'][positive[1:]]!=c['group'][positive[:-1]])|(np.diff(c['t'][positive])>3.000001)]] if len(positive) else np.array([],int)
    by={int(u):dict(events=0,hits=0,false=0,hours=float(c['negative'][c['s']==u].sum()/3600),leads=[]) for u in np.unique(c['s'])}
    for e in c['events']:by[e['subject']]['events']+=1
    hit=set();records=[];unscored=0
    for i in starts:
        u=int(c['s'][i]);eligible=c['matches'].get(int(i),[])
        free=[j for j in eligible if j not in hit];kind='unscored';event=None
        if free:
            j=min(free,key=lambda j:c['events'][j]['start_s']);hit.add(j);e=c['events'][j]
            by[u]['hits']+=1;by[u]['leads'].append(float(e['start_s']-c['t'][i]));kind='hit';event=e['id']
        elif eligible:kind='duplicate'
        elif c['negative'][i]:by[u]['false']+=1;kind='proxy_false'
        else:unscored+=1
        if details:records.append(dict(key=str(c['keys'][i]),t=float(c['t'][i]),kind=kind,event=event))
    total=len(c['events']);hours=sum(v['hours'] for v in by.values());fa=sum(v['false'] for v in by.values())
    recalls=[v['hits']/v['events'] for v in by.values() if v['events']];leads=[x for v in by.values() for x in v['leads']]
    result=dict(events=total,hits=len(hit),recall=len(hit)/total if total else 0.,mean_person_recall=float(np.mean(recalls)) if recalls else 0.,
        false_alarms=fa,proxy_negative_hours=hours,false_per_hour=fa/hours if hours else None,lead_median=float(np.median(leads)) if leads else None,
        active_fraction=len(positive)/len(p),episodes=len(starts),unscored_episodes=unscored,by_person=by)
    if details:result.update(alarms=records,hit_events=[c['events'][j]['id'] for j in sorted(hit)])
    return result

def choose(c,p,budget=5.):
    best=None
    for cut in np.unique(np.r_[np.nextafter(p.max(),np.inf),np.quantile(p,np.linspace(0,1,81))]):
        m=alarms(c,p,cut)
        if m['false_per_hour'] is None or m['false_per_hour']>budget+1e-9 or m['active_fraction']>.2:continue
        rank=(m['mean_person_recall'],m['recall'],-m['false_per_hour'],float(cut))
        if best is None or rank>best[0]:best=(rank,float(cut),m)
    assert best is not None
    return best[1],best[2]

def uncertainty(a,b=None,draws=3000):
    people=sorted(a['by_person']);rng=np.random.default_rng(SEED);values=[]
    for _ in range(draws):
        us=rng.choice(people,len(people),replace=True);aa=[a['by_person'][u] for u in us]
        n=sum(q['events'] for q in aa);hours=sum(q['hours'] for q in aa)
        if not n or not hours:continue
        hit=sum(q['hits'] for q in aa);fa=sum(q['false'] for q in aa)
        if b:
            bb=[b['by_person'][u] for u in us];hit-=sum(q['hits'] for q in bb);fa-=sum(q['false'] for q in bb)
        values.append([hit/n,fa/hours])
    return dict(recall_ci95=np.quantile(values,[.025,.975],axis=0)[:,0],false_rate_ci95=np.quantile(values,[.025,.975],axis=0)[:,1],draws=len(values))
