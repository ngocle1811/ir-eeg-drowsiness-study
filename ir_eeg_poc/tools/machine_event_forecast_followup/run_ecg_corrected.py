import run_experiment as rr
from run_experiment import *
from revised_targets import revised_target_rows,revised_context

def main():
    no_ecg='--no-ecg' in sys.argv
    prefix='no_ecg' if no_ecg else 'corrected'
    rr.BASE={k:v for k,v in rr.BASE.items() if k not in ('camera10_lr','camera_long_hgb')}
    st=Study(RUN/'features_ecg_v2.npz');ids=np.arange(len(st.y));people=np.unique(st.s)
    methods=['ecg_teacher','fusion_lr','late_fusion','camera_student','camera_student_shuffled']
    if no_ecg:
        rr.BASE.pop('ecg_teacher')
        rr.TEACHERS=['eeg_teacher','eog_teacher','emg_teacher']
        methods.remove('ecg_teacher')
        st.X['fusion']=np.column_stack([st.X[k] for k in ('camera_long','eeg','eog','emg')])
        write(RUN/'no_ecg_protocol.json',dict(reason='V2 removes obvious secondary ECG peaks in 2-2/14-3 but 4-1,4-3,12-1 remain ambiguous; keep ECG exploratory and compare a physiology ensemble without it.',
            teachers=rr.TEACHERS,decision='quality-driven, before full comparative results',feature_cols=st.X['fusion'].shape[1]))
    ranks=['fusion_lr','camera_student'];allmethods=methods+[m+'_rank' for m in ranks]
    scores={m:np.full(len(ids),np.nan) for m in allmethods}
    th={m:{b:np.full(len(ids),np.nan) for b in (1,5)} for m in allmethods}
    revised_score=np.full(len(ids),np.nan);revised_th={b:np.full(len(ids),np.nan) for b in (1,5)}
    selection=[];revised_selection=[]
    write(RUN/(prefix+'_protocol_detail.json'),dict(reason='Feature-quality follow-up after waveform inspection; no result-driven parameter change',
        feature='features_ecg_v2.npz',recomputed_methods=allmethods,revised_recomputed=['fusion_lr'],
        original_attempt_retained=True,primary_split_and_threshold_recipe_unchanged=True))
    for p in people:
        pool=ids[st.s!=p];test=ids[st.s==p];others=np.unique(st.s[pool])
        oof={m:np.full(len(ids),np.nan) for m in allmethods}
        for j in range(3):
            val=pool[np.isin(st.s[pool],others[j::3])];train=pool[~np.isin(st.s[pool],others[j::3])]
            out=st.bundle(train,val,f'{prefix}_p{p}_inner{j}')
            for m in methods:oof[m][val]=out[m]
            for m in ranks:oof[m+'_rank'][val]=causal_rank(out[m],st.d['session'][val],st.d['time'][val])
        out=st.bundle(pool,test,f'{prefix}_p{p}_outer')
        for m in methods:scores[m][test]=out[m]
        for m in ranks:scores[m+'_rank'][test]=causal_rank(out[m],st.d['session'][test],st.d['time'][test])
        c=make_context(st.rows,st.events,pool)
        for m in allmethods:
            for b in (1,5):
                q,metric=choose_threshold(c,oof[m][pool],b);th[m][b][test]=q
                selection.append(dict(person=int(p),method=m,budget=b,threshold=q,inner_hits=metric['hits'],inner_false=metric['false_alarms']))
        oldy=st.y.copy();st.y,_=revised_target_rows(st.rows,st.events)
        oofr=np.full(len(ids),np.nan)
        for j in range(3):
            val=pool[np.isin(st.s[pool],others[j::3])];train=pool[~np.isin(st.s[pool],others[j::3])]
            oofr[val]=st.fit(train,val,'fusion_lr',f'revised_{prefix}_p{p}_inner{j}')
        rc=revised_context(st.rows,st.events,pool)
        for b in (1,5):
            q,metric=choose_threshold(rc,oofr[pool],b);revised_th[b][test]=q
            revised_selection.append(dict(person=int(p),method='fusion_lr',budget=b,threshold=q,inner_hits=metric['hits'],inner_false=metric['false_alarms']))
        revised_score[test]=st.fit(pool,test,'fusion_lr',f'revised_{prefix}_p{p}_outer')
        st.y=oldy
        write(RUN/(prefix+'_fit_audit.json'),st.audit);write(RUN/(prefix+'_threshold_selection.json'),selection)
        print(prefix,'PERSON',int(p),'fits',len(st.audit),flush=True)
    np.savez_compressed(RUN/(prefix+'_predictions.npz'),**scores,
        **{f'{m}_threshold_{b}':a for m,bs in th.items() for b,a in bs.items()})
    np.savez_compressed(RUN/('revised_'+prefix+'_fusion.npz'),fusion_lr=revised_score,
        **{f'fusion_lr_threshold_{b}':a for b,a in revised_th.items()})
    write(RUN/('revised_'+prefix+'_thresholds.json'),revised_selection)
    write(RUN/(prefix+'_shuffle_audit.json'),st.shuffle)
    print(prefix,'COMPLETE',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
