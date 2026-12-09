from run_experiment import *
from revised_targets import revised_context,revised_target_rows

def main():
    st=Study();st.y,_=revised_target_rows(st.rows,st.events)
    ids=np.arange(len(st.y));people=np.unique(st.s)
    methods=['camera10_lr','camera_long_lr','camera_long_hgb','eeg_teacher','fusion_lr']
    write(RUN/'revised_protocol.json',dict(methods=methods,reason='Positive ascertainment audit restores 7 eligible events; negatives unchanged',
        no_old_labels_changed=True,split='same nested subject-held-out split',budgets=[1,5],
        note='Separate target sensitivity; compare both 77-event revised and original 70-event common scoring. Not independent validation.'))
    scores={m:np.full(len(ids),np.nan) for m in methods}
    th={m:{b:np.full(len(ids),np.nan) for b in (1,5)} for m in methods};selection=[]
    for p in people:
        pool=ids[st.s!=p];test=ids[st.s==p];others=np.unique(st.s[pool])
        c=revised_context(st.rows,st.events,pool)
        for m in methods:
            oof=np.full(len(ids),np.nan)
            for j in range(3):
                val=pool[np.isin(st.s[pool],others[j::3])]
                train=pool[~np.isin(st.s[pool],others[j::3])]
                oof[val]=st.fit(train,val,m,f'revised_p{p}_inner{j}')
            for b in (1,5):
                q,stat=choose_threshold(c,oof[pool],b);th[m][b][test]=q
                selection.append(dict(person=int(p),method=m,budget=b,threshold=q,inner_hits=stat['hits'],
                                       inner_false=stat['false_alarms'],inner_events=stat['events']))
            scores[m][test]=st.fit(pool,test,m,f'revised_p{p}_outer')
        print('REVISED PERSON',int(p),flush=True)
    np.savez_compressed(RUN/'revised_predictions.npz',**scores,
        **{f'{m}_threshold_{b}':a for m,bs in th.items() for b,a in bs.items()})
    write(RUN/'revised_fit_audit.json',st.audit);write(RUN/'revised_threshold_selection.json',selection)
    c=revised_context(st.rows,st.events,ids);orig=make_context(st.rows,st.events,ids)
    without=ids[st.s!=14];cc=revised_context(st.rows,st.events,without)
    results={}
    for m in methods:
        results[m]=dict(revised={str(b):alarm_metrics(c,scores[m]-th[m][b],0,True) for b in (1,5)},
             original70={str(b):alarm_metrics(orig,scores[m]-th[m][b],0,True) for b in (1,5)},
             without14=alarm_metrics(cc,scores[m][without]-th[m][5][without],0))
    write(RUN/'revised_results.json',results)
    print('REVISED RESULTS',json.dumps({m:{k:v['revised']['5'][k] for k in ('hits','events','false_alarms_per_proxy_hour','hits_at_least_5s')} for m,v in results.items()}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
