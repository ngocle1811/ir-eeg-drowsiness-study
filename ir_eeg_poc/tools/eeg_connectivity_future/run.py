from shared import *

def matrices(d,z):
    e=d['eeg24']; c=z['IC36']
    return dict(POWER24=e,POWER_IC36=np.c_[e,c],
        POWER_IC36_SHUFFLE=np.c_[e,c],POWER_EOG17=np.c_[e,d['EOG']])

def main():
    if (OUT/'results.json').exists() or (OUT/'scores.npz').exists():
        raise RuntimeError('Refuse overwrite')
    protocol=read(OUT/'protocol.json')
    assert read(OUT/'feature_audit.json')['status']=='passed'
    for p,h in read(OUT/'protected_before.json').items(): assert sha(p)==h,p
    dump(OUT/'code_before.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    d,folds,camera,followup=B.load_inputs(); z=load(OUT/'features.npz')
    for k in B.IDENTITY: np.testing.assert_array_equal(z[k],d[k])
    x=matrices(d,z); y,s=d['y'],d['subjects']; n=len(y)
    scopes,requested=B.make_scopes(folds); requested=list(requested.items())
    ids={allowed:i for i,(allowed,_) in enumerate(requested)}
    mappings=np.stack([B.make_mapping(s,d['session_order'],allowed) for allowed,_ in requested])
    cache={a:np.full((len(requested),n),np.nan) for a in ARMS}
    teacher_fits=[]
    for fit_id,(allowed,recipients) in enumerate(requested):
        tr=np.flatnonzero(np.isin(s,allowed)); te=np.flatnonzero(np.isin(s,sorted(recipients)))
        assert not set(s[tr])&set(s[te])
        B.check_mapping(mappings[fit_id],s,d['session_order'],allowed)
        for arm in ARMS:
            xx=x[arm][tr]
            if arm=='POWER_IC36_SHUFFLE':
                xx=np.c_[d['eeg24'][tr],z['IC36'][mappings[fit_id,tr]]]
            p,probe=fit(xx,y[tr],s[tr],x[arm][te])
            np.testing.assert_allclose(replay(probe,x[arm][te]),p,atol=1e-12,rtol=0)
            cache[arm][fit_id,te]=p
            teacher_fits.append(dict(fit_id=fit_id,arm=arm,train=tr,evaluate=te,model=probe))
        if (fit_id+1)%40==0: print('TEACHERS',fit_id+1,'/',len(requested),flush=True)
    payload={k:d[k] for k in B.IDENTITY}
    targets={a:np.full((len(scopes),n),np.nan) for a in ARMS}
    scores={prefix+a:(np.full(n,np.nan),np.full((len(folds),n),np.nan))
            for prefix in ['T_','S_'] for a in ARMS}
    student_fits=[]
    for scope_id,scope in enumerate(scopes):
        train_people=scope['train']; tr=np.flatnonzero(np.isin(s,train_people))
        te=np.flatnonzero(np.isin(s,scope['evaluate'])); donor_ids={}
        assert not set(train_people)&(set(scope['evaluate'])|{scope['outer_person']})
        for u in train_people:
            allowed=tuple(p for p in train_people if p!=u); j=ids[allowed]
            assert not set(allowed)&(set(scope['evaluate'])|{scope['outer_person'],u})
            donor_ids[str(u)]=j
            for a in ARMS: targets[a][scope_id,s==u]=cache[a][j,s==u]
        for arm in ARMS:
            teach=targets[arm][scope_id,tr]
            assert np.isfinite(teach).all() and np.isnan(targets[arm][scope_id,te]).all()
            soft=.7*y[tr]+.3*teach
            p,probe=fit(d['Xbase'][tr],y[tr],s[tr],d['Xbase'][te],soft)
            np.testing.assert_allclose(replay(probe,d['Xbase'][te]),p,atol=1e-12,rtol=0)
            for prefix,values in [('S_',p),('T_',cache[arm][ids[train_people],te])]:
                outer,inner=scores[prefix+arm]
                arr=outer if scope['inner_fold'] is None else inner[scope['outer_index']]
                assert np.isnan(arr[te]).all()
                arr[te]=values
            student_fits.append(dict(scope_id=scope_id,arm=arm,train=tr,evaluate=te,
                model=probe,target_fit_ids=donor_ids,direct_teacher_fit=ids[train_people]))
        if (scope_id+1)%13==0: print('STUDENTS',scope_id+1,'/',len(scopes),flush=True)
    finish(d,folds,camera,followup,scopes,requested,mappings,cache,targets,
           scores,payload,teacher_fits,student_fits,protocol)

def finish(d,folds,camera,followup,scopes,requested,mappings,cache,targets,
           scores,payload,teacher_fits,student_fits,protocol):
    assert len(teacher_fits)==protocol['expected_teacher_fits']
    assert len(student_fits)==protocol['expected_student_fits']
    old=load(PREV/'past_distill/scores.npz')
    for k in B.IDENTITY: np.testing.assert_array_equal(d[k],old[k])
    for a in ['C_weighted','C_tree']:
        scores[a]=tuple(camera[k] for k in B.names_for(a))
    scores['F_MEAN']=tuple(followup[k] for k in B.names_for('F_MEAN'))
    scores['S_SMOOTH']=tuple(old[k] for k in B.names_for(B.SMOOTH))
    for a in [*ARMS,'SMOOTH']:
        scores['F_'+a]=tuple((p+q)/2 for p,q in zip(scores['S_'+a],scores['C_tree']))
    aliases={'T_POWER24':'T_EEG24','S_POWER24':'B_EEG24',
             'F_POWER24':'B_EEG24_FUSED','S_SMOOTH':B.SMOOTH,
             'F_SMOOTH':B.SMOOTH+'_FUSED'}
    max_error=0.
    for a,ref in aliases.items():
        for v,k in zip(scores[a],B.names_for(ref)):
            np.testing.assert_allclose(v,old[k],rtol=0,atol=1e-12,equal_nan=True)
            max_error=max(max_error,float(np.nanmax(np.abs(v-old[k]))))
    old_targets=load(PREV/'past_distill/teacher_targets.npz')
    np.testing.assert_allclose(targets['POWER24'],old_targets['EEG24'],rtol=0,atol=1e-12,equal_nan=True)
    results={}; direct={}
    for a,(outer,inner) in scores.items():
        assert np.isfinite(outer).all() and np.all((outer>=0)&(outer<=1))
        payload.update(zip(B.names_for(a),(outer,inner)))
        results[a]={}
        for policy in ['ba','recall_near_ba']:
            result,pred,threshold=policy_result(d['y'],d['subjects'],outer,inner,folds,policy)
            result['metrics']=B.with_ba(result['metrics'])
            results[a][policy]=result
            for suffix,value in [('prediction',pred),('threshold',threshold)]:
                payload[f'{a}_{policy}_{suffix}']=value
                ref=aliases.get(a,a)
                source=followup if a=='F_MEAN' else camera if a in ['C_weighted','C_tree'] else old
                if f'{ref}_{policy}_{suffix}' in source:
                    np.testing.assert_array_equal(value,source[f'{ref}_{policy}_{suffix}'])
        if a.startswith('T_'):
            direct[a]=B.audit_teacher(d['y'],d['subjects'],outer,inner,folds)
    draws=np.random.default_rng(2026).integers(0,13,(2000,13))
    comparisons={}; screens={}
    for policy in ['ba','recall_near_ba']:
        comparisons[policy]={}
        for prefix,refs in [('F_',['F_MEAN','F_POWER24','F_POWER_IC36_SHUFFLE','F_SMOOTH','F_POWER_EOG17']),
                            ('S_',['C_weighted','S_POWER24','S_POWER_IC36_SHUFFLE','S_SMOOTH','S_POWER_EOG17']),
                            ('T_',['T_POWER24','T_POWER_IC36_SHUFFLE','T_POWER_EOG17'])]:
            a=prefix+'POWER_IC36'
            for ref in refs:
                comparisons[policy][a+'_vs_'+ref]=B.paired_comparison(
                    results[a][policy]['metrics'],results[ref][policy]['metrics'],draws)
        m=results['F_POWER_IC36'][policy]['metrics']; base=results['F_MEAN'][policy]['metrics']
        db=m['person_ba']-base['person_ba']; df=m['pooled']['fn']-base['pooled']['fn']
        conditions=dict(improvement=(db>=.02 and df<=0) or (df<=-3 and db>=0),
                        no_extra_fp=m['pooled']['fp']<=base['pooled']['fp'])
        for ref in ['F_POWER24','F_POWER_IC36_SHUFFLE','F_SMOOTH']:
            c=results[ref][policy]['metrics']
            conditions['no_loss_vs_'+ref]=(m['person_ba']>=c['person_ba'] and m['pooled']['fn']<=c['pooled']['fn'])
        screens[policy]=dict(conditions=conditions,passed=all(conditions.values()),
                             status='primary' if policy=='ba' else 'secondary_not_selection')
    np.savez_compressed(OUT/'scores.npz',**payload)
    np.savez_compressed(OUT/'teacher_cache.npz',**cache)
    np.savez_compressed(OUT/'teacher_targets.npz',**targets)
    np.savez_compressed(OUT/'shuffle_mapping.npz',mapping=mappings)
    dump(OUT/'models.json',dict(teachers=teacher_fits,students=student_fits))
    dump(OUT/'provenance.json',dict(scopes=scopes,requested=[dict(train=a,evaluate=sorted(e)) for a,e in requested],
        code_before_sha=sha(OUT/'code_before.json'),protocol_sha=sha(OUT/'protocol.json')))
    dump(OUT/'results.json',dict(status='fitted_pending_verification',evaluations=results,
        teacher_audit=direct,paired_comparisons=comparisons,screens=screens,
        historical_replay_max_error=max_error,teacher_fits=len(teacher_fits),student_fits=len(student_fits)))
    dump(OUT/'status.json',dict(status='running',stage='fits_complete_pending_verification'))
    for a in ['F_MEAN','F_SMOOTH',*['F_'+a for a in ARMS],*['T_'+a for a in ARMS]]:
        m=results[a]['ba']['metrics']; q=m['pooled']
        print(a,'BA',round(m['person_ba'],6),'TP',q['tp'],'FN',q['fn'],'FP',q['fp'],flush=True)

if __name__=='__main__': main()

