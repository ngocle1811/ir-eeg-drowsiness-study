from shared import *

def primary_matrices(d):
    ix=d['paired_index']; x=d['camera'][0,ix]; e=d['eeg3']; o=d['eog3']
    return dict(CAM=x,CAM_EEG3=np.c_[x,e],CAM_SHUFFLE3=np.c_[x,e],CAM_EOG3=np.c_[x,o],EEG3=e)

def evaluate(y,s,outer,inner,folds):
    thresholds=np.full(len(y),np.nan); choices=[]
    for i,f in enumerate(folds):
        tr=np.isin(s,f['dev_pool_subjects']);te=s==f['heldout_subject']
        assert np.isfinite(inner[i,tr]).all() and np.isnan(inner[i,te]).all()
        choice=choose_threshold(y[tr],inner[i,tr],np.arange(tr.sum()),'ba')
        thresholds[te]=choice['threshold'];choices.append(choice)
    pred=outer>=thresholds
    return dict(thresholds=thresholds,choices=choices,prediction=pred,
        rolling=[counts(y,p,s) for p in pred],fixed_half=[counts(y,p>=.5,s) for p in outer])

def main():
    assert not (OUT/'results.json').exists() and not (OUT/'scores.npz').exists()
    audit=read(OUT/'data_audit.json');assert audit['status']=='passed' and audit['data_sha']==sha(OUT/'data.npz')
    for p,h in read(OUT/'protected_before.json').items():assert sha(p)==h,p
    dump(OUT/'fit_code_before.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    d=load(OUT/'data.npz'); ix=d['paired_index']; s=d['subjects'][ix]; y=d['y'][ix]; keys=d['keys'][ix]
    x=primary_matrices(d); cam=d['camera'][:,ix];folds=read(OUT/'folds.json')['paired']
    scopes,requested=B.make_scopes(folds); requested=list(requested.items());ids={a:i for i,(a,_) in enumerate(requested)}
    mappings=np.stack([B.make_mapping(s,d['session_order'][ix],a) for a,_ in requested])
    cache={a:np.full((len(requested),len(y)),np.nan) for a in TEACHERS}
    teacher_models=[];student_models=[];targets={a:np.full((len(scopes),len(y)),np.nan) for a in TEACHERS}
    for j,(allowed,recipients) in enumerate(requested):
        tr=np.flatnonzero(np.isin(s,allowed));te=np.flatnonzero(np.isin(s,sorted(recipients)))
        for a in TEACHERS:
            xx=x[a][tr]
            if a=='CAM_SHUFFLE3':xx=np.c_[x['CAM'][tr],d['eeg3'][mappings[j,tr]]]
            p,model=fit(xx,y[tr],s[tr],keys[tr],x[a][te]);cache[a][j,te]=p
            teacher_models.append(dict(fit_id=j,arm=a,train=tr,evaluate=te,model=model))
        if (j+1)%50==0:print('TEACHERS',j+1,'/',len(requested),flush=True)
    outer={a:np.full((3,len(y)),np.nan) for a in STUDENTS}
    inner={a:np.full((len(folds),len(y)),np.nan) for a in STUDENTS}
    direct={a:np.full((1,len(y)),np.nan) for a in TEACHERS}
    direct_inner={a:np.full((len(folds),len(y)),np.nan) for a in TEACHERS}
    for j,scope in enumerate(scopes):
        tr=np.flatnonzero(np.isin(s,scope['train']));te=np.flatnonzero(np.isin(s,scope['evaluate']));donors={}
        assert not set(s[tr])&(set(s[te])|{scope['outer_person']})
        for u in scope['train']:
            allowed=tuple(v for v in scope['train'] if v!=u);fit_id=ids[allowed];donors[str(u)]=fit_id
            assert not set(allowed)&(set(s[te])|{scope['outer_person'],u})
            for a in TEACHERS:targets[a][j,s==u]=cache[a][fit_id,s==u]
        for a in STUDENTS:
            soft=None if a=='HARD' else .7*y[tr]+.15 if a=='SMOOTH' else .7*y[tr]+.3*targets[a][j,tr]
            p,model=fit(cam[0,tr],y[tr],s[tr],keys[tr],cam[0,te],soft)
            if scope['inner_fold'] is None:
                for k in range(3):outer[a][k,te]=replay(model,cam[k,te])
            else:inner[a][scope['outer_index'],te]=p
            student_models.append(dict(scope_id=j,arm=a,train=tr,evaluate=te,donors=donors,model=model))
        for a in TEACHERS:
            p=cache[a][ids[scope['train']],te]
            if scope['inner_fold'] is None:direct[a][0,te]=p
            else:direct_inner[a][scope['outer_index'],te]=p
    all_s=d['subjects'];all_y=d['y'];all_k=d['keys'];all_x=d['camera'];all_folds=folds_for(all_s)
    all_outer=np.full((3,len(all_y)),np.nan);all_inner=np.full((len(all_folds),len(all_y)),np.nan);all_models=[]
    for j,f in enumerate(all_folds):
        tr=np.flatnonzero(all_s!=f['heldout_subject']);te=np.flatnonzero(all_s==f['heldout_subject'])
        for part in [*f['inner_val_folds'],None]:
            a=tr if part is None else np.flatnonzero(np.isin(all_s,part['inner_train_subjects']))
            b=te if part is None else np.flatnonzero(np.isin(all_s,part['inner_val_subjects']))
            p,m=fit(all_x[0,a],all_y[a],all_s[a],all_k[a],all_x[0,b])
            if part is None:
                for k in range(3):all_outer[k,b]=replay(m,all_x[k,b])
            else:all_inner[j,b]=p
            all_models.append(dict(outer_index=j,heldout_person=f['heldout_subject'],is_outer=part is None,train=a,evaluate=b,model=m))
    payload={}; results={};direct_results={}
    for a in STUDENTS:
        assert np.isfinite(outer[a]).all()
        r=evaluate(y,s,outer[a],inner[a],folds);results[a]=r
        payload[a+'_outer']=outer[a];payload[a+'_inner']=inner[a]
        payload[a+'_prediction']=r['prediction'];payload[a+'_threshold']=r['thresholds']
    for a in TEACHERS:
        r=evaluate(y,s,direct[a],direct_inner[a],folds);direct_results[a]=r
        payload['T_'+a+'_outer']=direct[a];payload['T_'+a+'_inner']=direct_inner[a]
        payload['T_'+a+'_prediction']=r['prediction'];payload['T_'+a+'_threshold']=r['thresholds']
    all_result=evaluate(all_y,all_s,all_outer,all_inner,all_folds)
    payload.update(ALL36_outer=all_outer,ALL36_inner=all_inner,ALL36_prediction=all_result['prediction'],ALL36_threshold=all_result['thresholds'])
    candidate=results['CAM_EEG3']['rolling'][0];hard=results['HARD']['rolling'][0]
    checks=dict(gain_5pp=candidate['pooled_ba']-hard['pooled_ba']>=.05,
        no_extra_fn=candidate['fn']<=hard['fn'],no_extra_fp=candidate['fp']<=hard['fp'])
    for a in ['CAM','SMOOTH','CAM_SHUFFLE3']:
        ref=results[a]['rolling'][0]
        checks['no_loss_vs_'+a]=candidate['pooled_ba']>=ref['pooled_ba'] and candidate['fn']<=ref['fn']
    leave=[]
    for u in np.unique(s):
        keep=s!=u;c=counts(y[keep],results['CAM_EEG3']['prediction'][0,keep],s[keep])
        h=counts(y[keep],results['HARD']['prediction'][0,keep],s[keep])
        leave.append(dict(removed_person=int(u),delta_ba=c['pooled_ba']-h['pooled_ba']))
    checks['gain_after_removing_each_person']=all(v['delta_ba']>0 for v in leave)
    checks['rolling_no_extra_fp']=all(results['CAM_EEG3']['rolling'][k]['fp']<=results['HARD']['rolling'][k]['fp'] for k in [1,2])
    budget=read(OUT/'protocol.json')['fit_budget']
    assert len(teacher_models)==budget['teachers'] and len(student_models)==budget['students'] and len(all_models)==budget['all36_camera_only']
    np.savez_compressed(OUT/'scores.npz',**payload)
    np.savez_compressed(OUT/'teacher_cache.npz',**cache)
    np.savez_compressed(OUT/'teacher_targets.npz',**targets)
    np.savez_compressed(OUT/'shuffle_mapping.npz',mapping=mappings)
    dump(OUT/'models.json',dict(teachers=teacher_models,students=student_models,all36=all_models))
    dump(OUT/'provenance.json',dict(scopes=scopes,requested=[dict(train=a,evaluate=sorted(e)) for a,e in requested],all36_folds=all_folds))
    dump(OUT/'results.json',dict(status='fitted_pending_verification',primary=results,direct_teachers=direct_results,
        all36_camera_only=all_result,advancement=dict(passed=all(checks.values()),checks=checks,leave_one_person=leave),
        fit_counts=dict(teachers=len(teacher_models),students=len(student_models),all36=len(all_models))))
    dump(OUT/'status.json',dict(status='running',stage='fitted_pending_verification'))
    for a,r in results.items():print('PRIMARY',a,r['rolling'],flush=True)
    print('ALL36',all_result['rolling'],flush=True);print('ADVANCE',checks,flush=True)

if __name__=='__main__':main()
