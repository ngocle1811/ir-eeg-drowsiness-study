import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from core import *
from collections import defaultdict,Counter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits

METHODS=['camera','camera_eog','camera_eeg_all','camera_eeg_no_fz','camera_eeg_no_fz_shuffled']

def make_context(rows,events,ids,minimum=1.0):
    subset=[rows[i] for i in ids]
    y,negative=target_rows(subset,events,minimum)
    session=np.array([r['session'] for r in subset])
    subject=np.array([r['subject'] for r in subset])
    times=np.array([r['t_s'] for r in subset])
    new=np.r_[True,(session[1:]!=session[:-1])|(np.diff(times)>1.001)]
    group=np.cumsum(new)
    eligible=[]
    for e in events:
        if not e['complete'] or e['duration_s']<minimum-1e-9:
            continue
        idx=(session==e['session'])&(times<e['start_s'])&(times>=e['start_s']-10)&(y==1)
        if idx.sum()>=8:
            eligible.append(e)
    return dict(y=y,negative=negative,session=session,subject=subject,time=times,group=group,events=eligible)

def alarm_metrics(context,scores,threshold,details=False):
    c=context
    positive=np.flatnonzero(scores>=threshold)
    if len(positive):
        new=np.r_[True,(c['group'][positive[1:]]!=c['group'][positive[:-1]])|
            (np.diff(c['time'][positive])>3.000001)]
        starts=positive[new]
    else:
        starts=np.array([],dtype=int)
    by={int(s):dict(subject=int(s),events=0,hits=0,false_alarms=0,negative_hours=float(c['negative'][c['subject']==s].sum()/3600),
        leads_s=[],duplicate_alarms=0,unscored_alarms=0,ongoing_alarms=0,
        unknown_observation_alarms=0,excluded_event_or_guard_alarms=0) for s in np.unique(c['subject'])}
    candidates=defaultdict(list)
    for e in c['events']:
        candidates[e['session']].append(e)
        by[e['subject']]['events']+=1
    hits=set(); alarms=[]
    for i in starts:
        key=c['session'][i]; t=float(c['time'][i]); s=int(c['subject'][i])
        future=sorted([e for e in candidates[key] if 0<e['start_s']-t<=10],key=lambda e:e['start_s'])
        unmatched=[e for e in future if e['id'] not in hits]
        label='unscored'; eid=None
        if unmatched:
            e=unmatched[0]; eid=e['id']; hits.add(eid); label='hit'
            by[s]['hits']+=1; by[s]['leads_s'].append(e['start_s']-t)
        elif future:
            by[s]['duplicate_alarms']+=1; label='duplicate'
        elif c['negative'][i]:
            by[s]['false_alarms']+=1; label='proxy_false_alarm'
        else:
            by[s]['unscored_alarms']+=1
            if c['y'][i]==-1:
                label='ongoing_event'
                by[s]['ongoing_alarms']+=1
            elif c['y'][i]==-2:
                label='unknown_observation'
                by[s]['unknown_observation_alarms']+=1
            else:
                label='excluded_event_or_guard'
                by[s]['excluded_event_or_guard_alarms']+=1
        if details:
            alarms.append(dict(session=str(key),t_s=t,kind=label,event_id=eid))
    total=sum(v['events'] for v in by.values()); nhit=len(hits)
    hours=sum(v['negative_hours'] for v in by.values()); fa=sum(v['false_alarms'] for v in by.values())
    per=[v['hits']/v['events'] for v in by.values() if v['events']]
    leads=[x for v in by.values() for x in v['leads_s']]
    out=dict(events=total,hits=nhit,misses=total-nhit,event_recall=nhit/total if total else None,
        mean_person_event_recall=float(np.mean(per)) if per else None,
        false_alarms=fa,proxy_negative_hours=hours,false_alarms_per_proxy_hour=fa/hours if hours else None,
        lead_median_s=float(np.median(leads)) if leads else None,
        hits_at_least_5s=sum(x>=5 for x in leads),alarm_episodes=len(starts),
        ongoing_alarms=sum(v['ongoing_alarms'] for v in by.values()),
        unknown_observation_alarms=sum(v['unknown_observation_alarms'] for v in by.values()),
        excluded_event_or_guard_alarms=sum(v['excluded_event_or_guard_alarms'] for v in by.values()),
        active_fraction=float(len(positive)/len(scores)),by_person=list(by.values()))
    if details:
        out.update(alarms=alarms,hit_event_ids=sorted(hits))
    return out

def choose_threshold(context,scores,budget):
    grid=np.unique(np.r_[1.000001,np.quantile(scores,np.linspace(0,1,201))])
    best=None
    for th in grid:
        m=alarm_metrics(context,scores,float(th))
        rate=m['false_alarms_per_proxy_hour']
        if rate is None or rate>budget+1e-9:
            continue
        rank=(m['mean_person_event_recall'] or 0,m['event_recall'] or 0,-rate,float(th))
        if best is None or rank>best[0]:
            best=(rank,float(th),m)
    return best[1],best[2]

class Experiment:
    def __init__(self):
        self.rows=read(RUN/'rows.json'); self.events=read(RUN/'machine_events.json')
        with np.load(RUN/'features.npz',allow_pickle=False) as z:
            self.c=z['camera']; self.e=z['eeg']; self.o=z['eog']
            self.y=z['y']; self.s=z['subject']; self.t=z['time']; self.key=z['session']
        self.look={(str(k),int(t)):i for i,(k,t) in enumerate(zip(self.key,self.t))}
        self.audit=[]; self.shuffle_audit=[]
        (RUN/'shuffle_mappings').mkdir(exist_ok=True)
        (RUN/'fold_models').mkdir(exist_ok=True)

    def features(self,ids,method,pool,tag):
        if method=='camera':
            return self.c[ids]
        if method=='camera_eog':
            return np.c_[self.c[ids],self.o[ids]]
        if method=='camera_eeg_all':
            return np.c_[self.c[ids],self.e[ids]]
        if method=='camera_eeg_no_fz':
            return np.c_[self.c[ids],self.e[ids,6:]]
        allowed=set(pool.tolist())
        pool_keys=sorted(set(self.key[pool]))
        choices={}
        for key in set(self.key[ids]):
            candidates=[str(k) for k in pool_keys if k.split('-')[1]==key.split('-')[1] and k.split('-')[0]!=key.split('-')[0]]
            choices[key]=sorted(candidates,key=lambda k:hashlib.sha256(f'{SEED}:{key}:{k}'.encode()).hexdigest())
        donor=np.full(len(ids),-1,int)
        for j,i in enumerate(ids):
            for key in choices[self.key[i]]:
                q=self.look.get((key,int(self.t[i])))
                if q is not None and q in allowed:
                    donor[j]=q
                    break
        x=np.tile(np.median(self.e[pool,6:],axis=0),(len(ids),1))
        found=donor>=0; x[found]=self.e[donor[found],6:]
        assert all(int(d) in allowed and self.s[d]!=self.s[i] for i,d in zip(ids[found],donor[found]))
        assert np.array_equal(self.t[ids[found]],self.t[donor[found]])
        np.savez_compressed(RUN/'shuffle_mappings'/f'{tag}.npz',receiver=ids,donor=donor,training_pool=pool)
        self.shuffle_audit.append(dict(tag=tag,rows=len(ids),unmatched=int((~found).sum()),
            donor_subjects=sorted(set(map(int,self.s[donor[found]]))),pool_subjects=sorted(set(map(int,self.s[pool])))))
        return np.c_[self.c[ids],x]

    def fit_predict(self,train_pool,test,method,tag):
        train=train_pool[self.y[train_pool]>=0]
        assert not set(self.s[train_pool]) & set(self.s[test])
        X=self.features(train,method,train_pool,tag+'_train') if method.endswith('shuffled') else self.features(train,method,train_pool,tag)
        V=self.features(test,method,train_pool,tag+'_test') if method.endswith('shuffled') else self.features(test,method,train_pool,tag)
        y=self.y[train]
        labels=sorted(set(y))
        audit=dict(tag=tag,method=method,training_subjects=sorted(set(map(int,self.s[train_pool]))),
            test_subjects=sorted(set(map(int,self.s[test]))),training_rows=len(train),positive_rows=int(y.sum()),
            test_rows=len(test),single_class=len(labels)<2)
        if len(labels)<2:
            pred=np.full(len(test),float(y.mean()) if len(y) else 0.0)
        else:
            weights=np.empty(len(train))
            for label in labels:
                people=sorted(set(self.s[train][y==label]))
                for person in people:
                    mask=(y==label)&(self.s[train]==person)
                    weights[mask]=1/(len(people)*mask.sum())
            weights *= len(weights)/weights.sum()
            scaler=StandardScaler().fit(X)
            clf=LogisticRegression(C=1.0,max_iter=1000,random_state=SEED,solver='lbfgs')
            clf.fit(scaler.transform(X),y,sample_weight=weights)
            assert clf.n_iter_[0]<1000
            pred=clf.predict_proba(scaler.transform(V))[:,1]
            if tag.endswith('_outer'):
                np.savez_compressed(RUN/'fold_models'/f'{tag}_{method}.npz',
                    mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,intercept=clf.intercept_,
                    train_ids=train,test_ids=test)
        self.audit.append(audit)
        return pred

def bootstrap(by_person):
    rng=np.random.default_rng(SEED)
    values=[]
    for _ in range(1000):
        chosen=[by_person[j] for j in rng.integers(0,len(by_person),len(by_person))]
        n=sum(x['events'] for x in chosen); h=sum(x['hits'] for x in chosen)
        hours=sum(x['negative_hours'] for x in chosen); fa=sum(x['false_alarms'] for x in chosen)
        if n and hours:
            values.append([h/n,fa/hours])
    return dict(event_recall_95=np.quantile(np.array(values)[:,0],[.025,.975]).tolist(),
        false_alarms_per_proxy_hour_95=np.quantile(np.array(values)[:,1],[.025,.975]).tolist(),
        method='Resample whole people, fixed held-out predictions; no refitting; machine labels remain assumed.')

def main():
    ex=Experiment(); all_ids=np.arange(len(ex.y)); people=np.unique(ex.s)
    write(RUN/'status.json',dict(state='running',phase='nested subject-held-out forecasts',human_labels_created=0))
    scores={m:np.full(len(all_ids),np.nan) for m in METHODS}
    thresholds={m:{b:np.full(len(all_ids),np.nan) for b in (1,5)} for m in METHODS}
    selection=[]
    for person in people:
        train=all_ids[ex.s!=person]; test=all_ids[ex.s==person]
        others=np.unique(ex.s[train]); inner=[others[j::3] for j in range(3)]
        context=make_context(ex.rows,ex.events,train)
        for method in METHODS:
            oof=np.full(len(all_ids),np.nan)
            for j,val_people in enumerate(inner):
                validation=train[np.isin(ex.s[train],val_people)]
                learning=train[~np.isin(ex.s[train],val_people)]
                oof[validation]=ex.fit_predict(learning,validation,method,f'p{person}_{method}_inner{j}')
            assert np.isfinite(oof[train]).all()
            for budget in (1,5):
                th,stats=choose_threshold(context,oof[train],budget)
                thresholds[method][budget][test]=th
                selection.append(dict(held_out_person=int(person),method=method,budget=budget,threshold=th,
                    inner_events=stats['events'],inner_hits=stats['hits'],inner_false_alarms=stats['false_alarms'],
                    inner_proxy_negative_hours=stats['proxy_negative_hours']))
            scores[method][test]=ex.fit_predict(train,test,method,f'p{person}_outer')
            print('PERSON',int(person),method,'done',flush=True)
        write(RUN/'fit_audit.json',ex.audit)
        write(RUN/'threshold_selection.json',selection)
    np.savez_compressed(RUN/'predictions.npz',**{m:s for m,s in scores.items()},
        **{f'{m}_threshold_{b}':a for m,bs in thresholds.items() for b,a in bs.items()})
    write(RUN/'shuffle_audit.json',ex.shuffle_audit)
    primary_context=make_context(ex.rows,ex.events,all_ids)
    count=Counter(e['subject'] for e in primary_context['events'])
    dominant=count.most_common(1)[0][0] if count else None
    results=dict(label_provenance='machine_proxy_user_assumption',human_validation=False,
        independent_new_people_validation=False,forecast_target='machine event >=1s starting within next 10s',
        scoring_people=list(map(int,people)),eligible_events_by_person=dict(count),dominant_event_person=dominant,
        methods={},sensitivity={},all_thresholds_selected_without_test_person=True)
    for method in METHODS:
        assert np.isfinite(scores[method]).all()
        yy=primary_context['y']; known=yy>=0
        entry=dict(row_auc=float(roc_auc_score(yy[known],scores[method][known])),
            row_average_precision=float(average_precision_score(yy[known],scores[method][known])),operating_points={})
        for budget in (1,5):
            metric=alarm_metrics(primary_context,scores[method]-thresholds[method][budget],0,True)
            metric['cluster_uncertainty']=bootstrap(metric['by_person'])
            entry['operating_points'][str(budget)]=metric
        results['methods'][method]=entry
        sensitivity={}
        specifications=[('min_duration_1_2',all_ids,1.2),('exclude_person_4',all_ids[ex.s!=4],1.0)]
        if dominant is not None:
            specifications.append(('exclude_dominant_person',all_ids[ex.s!=dominant],1.0))
        for name,ids,duration in specifications:
            cc=make_context(ex.rows,ex.events,ids,duration)
            sensitivity[name]={str(b):alarm_metrics(cc,scores[method][ids]-thresholds[method][b][ids],0) for b in (1,5)}
        results['sensitivity'][method]=sensitivity
    results['sensitivity_note']='Same fitted models and thresholds, rescored; excluding a person here does not refit training folds.'
    write(RUN/'results.json',results)
    write(RUN/'eligible_events.json',primary_context['events'])
    write(RUN/'status.json',dict(state='analysis_complete_verification_pending',phase='all forecasts scored',human_labels_created=0))
    print('FINISHED',json.dumps({m:{b:{k:v for k,v in q.items() if k in ('events','hits','false_alarms','false_alarms_per_proxy_hour','lead_median_s')} for b,q in x['operating_points'].items()} for m,x in results['methods'].items()}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
