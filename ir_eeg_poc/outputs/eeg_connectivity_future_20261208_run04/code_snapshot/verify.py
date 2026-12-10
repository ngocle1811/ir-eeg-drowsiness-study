from shared import *
from run import matrices
from features import ic_features
from sklearn.preprocessing import StandardScaler
from run_new_candidates import group_class_weights

def independent_counts(y,pred,s):
    y=np.asarray(y); pred=np.asarray(pred,dtype=bool)
    tp=int(np.sum((y==1)&pred)); fn=int(np.sum((y==1)&~pred))
    fp=int(np.sum((y==0)&pred)); tn=int(np.sum((y==0)&~pred))
    recalls=[]; fprs=[]
    for u in np.unique(s):
        pos=(s==u)&(y==1); neg=(s==u)&(y==0)
        if pos.any(): recalls.append(float(pred[pos].mean()))
        if neg.any(): fprs.append(float(pred[neg].mean()))
    return dict(n=len(y),tp=tp,fn=fn,fp=fp,tn=tn,
        person_ba=(np.mean(recalls)+1-np.mean(fprs))/2 if recalls and fprs else None)

def independent_threshold(y,p,s,policy):
    # Exhaustively enumerate decisions with a separately constructed weighting.
    thresholds=np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]
    decisions=p[:,None]>=thresholds[None,:]
    rates=[]
    for label in [1,0]:
        a=[]
        for person in np.unique(s):
            rows=(s==person)&(y==label)
            if rows.any(): a.append(decisions[rows].mean(axis=0))
        rates.append(np.mean(a,axis=0))
    recall,fpr=rates; ba=(recall+1-fpr)/2
    keep=np.arange(len(thresholds)) if policy=='ba' else np.flatnonzero(ba>=ba.max()-.02-1e-12)
    if policy=='ba':
        best=min(keep,key=lambda i:(-round(float(ba[i]),12),-round(float(recall[i]),12),thresholds[i]))
    else:
        best=min(keep,key=lambda i:(-round(float(recall[i]),12),-round(float(ba[i]),12),thresholds[i]))
    return thresholds[best]

def verify_model(model,x,y,s,xe,expected,soft=None):
    w=group_class_weights(y,s)
    med=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
    np.testing.assert_array_equal(med,model['impute_median'])
    xx=np.where(np.isfinite(x),x,med)
    scaler=StandardScaler().fit(xx,sample_weight=w)
    np.testing.assert_allclose(scaler.mean_,model['scaler_mean'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(scaler.scale_,model['scaler_scale'],atol=1e-12,rtol=0)
    assert model['train_subjects']==np.unique(s).tolist() and model['train_n']==len(y)
    for u in np.unique(s):
        for c in [0,1]:
            assert abs(model['person_class_weight_sums'][str(u)][str(c)]-w[(s==u)&(y==c)].sum())<1e-10
    pred=replay(model,xe)
    np.testing.assert_allclose(pred,expected,atol=1e-12,rtol=0)
    z=scaler.transform(xx).astype(float)
    coef=np.asarray(model['coef_standardized']); p=expit(z@coef+model['intercept'])
    residual=(p-(y if soft is None else soft))*w
    grad=np.r_[z.T@residual+coef/.3,residual.sum()]/w.sum()
    norm=float(np.max(np.abs(grad)))
    # Diagnostic only: the historical implementation fits float32 matrices.
    # Its solver can stop by relative-loss change above a 1e-5 gradient target.
    # Preserve that implementation for exact historical replay; do not loosen
    # the target or call this an exact-optimality pass after seeing residuals.
    return norm,float(np.max(np.abs(pred-expected)))

def synthetic_checks():
    rng=np.random.default_rng(987); x=rng.normal(size=3840)
    duplicate=np.tile(x,(4,1)); zero=np.zeros((4,3840))
    np.testing.assert_allclose(ic_features(duplicate),0,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(ic_features(zero),np.zeros(36))
    t=np.arange(3840)/128
    a=np.sin(2*np.pi*9*t)+.01*rng.normal(size=len(t))
    b=np.cos(2*np.pi*9*t)+.01*rng.normal(size=len(t))
    waves=np.stack([a,b,a,b]); ic=ic_features(waves)
    assert ic[2]>.65,(ic[2],'quarter cycle phase difference in 8-10Hz')
    np.testing.assert_allclose(ic_features(waves*np.array([2,3,4,5])[:,None]),ic,atol=1e-12,rtol=0)
    np.testing.assert_allclose(ic_features(-waves),ic,atol=1e-12,rtol=0)
    np.testing.assert_allclose(ic_features(waves[[1,0,2,3]])[:6],ic[:6],atol=1e-12,rtol=0)
    failed=0
    for bad in [np.zeros((4,100)),np.full((4,3840),np.nan)]:
        try: ic_features(bad)
        except AssertionError: failed+=1
    assert failed==2
    return dict(passed=8,phase_shift_band_value=float(ic[2]),cases=[
        'identical_signals_zero','constant_signals_zero','quarter_phase_positive',
        'amplitude_invariant','global_sign_invariant','pair_swap_invariant',
        'wrong_length_rejected','nonfinite_rejected'])

def main():
    d,folds,camera,old=B.load_inputs(); z=load(OUT/'features.npz')
    for k in B.IDENTITY: np.testing.assert_array_equal(d[k],z[k])
    audit=read(OUT/'feature_audit.json')
    assert audit['feature_sha']==sha(OUT/'features.npz')
    assert audit['code_sha']==sha(Path(__file__).with_name('features.py'))
    assert audit['max_power_error']==0 and len(audit['causal_checks'])==58
    assert all(c['truncation'] and c['future_poison'] for c in audit['causal_checks'])
    for p,h in read(OUT/'code_before.json').items(): assert sha(p)==h,p
    x=matrices(d,z); models=read(OUT/'models.json'); prov=read(OUT/'provenance.json')
    cache=load(OUT/'teacher_cache.npz'); targets=load(OUT/'teacher_targets.npz')
    mapping=load(OUT/'shuffle_mapping.npz')['mapping']; scores=load(OUT/'scores.npz')
    results=read(OUT/'results.json'); s=d['subjects']; y=d['y']
    scope_expected,requested=B.make_scopes(folds)
    assert json.loads(json.dumps(scope_expected))==prov['scopes']
    assert prov['requested']==[dict(train=list(a),evaluate=sorted(e)) for a,e in requested.items()]
    assert prov['protocol_sha']==sha(OUT/'protocol.json')
    assert prov['code_before_sha']==sha(OUT/'code_before.json')
    teacher_seen=set(); student_seen=set(); objective=[]; replay_error=[]; boundaries=0
    for j,req in enumerate(prov['requested']): B.check_mapping(mapping[j],s,d['session_order'],req['train'])
    for rec in models['teachers']:
        j,a=rec['fit_id'],rec['arm']; assert (j,a) not in teacher_seen; teacher_seen.add((j,a))
        tr=np.asarray(rec['train']); te=np.asarray(rec['evaluate']); req=prov['requested'][j]
        np.testing.assert_array_equal(tr,np.flatnonzero(np.isin(s,req['train'])))
        np.testing.assert_array_equal(te,np.flatnonzero(np.isin(s,req['evaluate'])))
        assert not set(s[tr])&set(s[te])
        other=np.ones(len(y),bool); other[te]=False; assert np.isnan(cache[a][j,other]).all()
        xx=x[a][tr]
        if a=='POWER_IC36_SHUFFLE': xx=np.c_[d['eeg24'][tr],z['IC36'][mapping[j,tr]]]
        norm,err=verify_model(rec['model'],xx,y[tr],s[tr],x[a][te],cache[a][j,te])
        objective.append(norm); replay_error.append(err)
    for rec in models['students']:
        j,a=rec['scope_id'],rec['arm']; assert (j,a) not in student_seen; student_seen.add((j,a))
        scope=prov['scopes'][j]; tr=np.asarray(rec['train']); te=np.asarray(rec['evaluate'])
        np.testing.assert_array_equal(tr,np.flatnonzero(np.isin(s,scope['train'])))
        np.testing.assert_array_equal(te,np.flatnonzero(np.isin(s,scope['evaluate'])))
        other=np.ones(len(y),bool); other[tr]=False; assert np.isnan(targets[a][j,other]).all()
        for u in scope['train']:
            fit_id=rec['target_fit_ids'][str(u)]; req=prov['requested'][fit_id]
            assert req['train']==[v for v in scope['train'] if v!=u]
            assert not set(req['train'])&(set(scope['evaluate'])|{scope['outer_person'],u})
            np.testing.assert_array_equal(targets[a][j,s==u],cache[a][fit_id,s==u]); boundaries+=1
        direct_id=rec['direct_teacher_fit']; assert prov['requested'][direct_id]['train']==scope['train']
        postfix='_probability' if scope['inner_fold'] is None else '_inner_probability'
        current=scores['S_'+a+postfix]; direct=scores['T_'+a+postfix]
        if scope['inner_fold'] is not None:
            current=current[scope['outer_index']]; direct=direct[scope['outer_index']]
        np.testing.assert_array_equal(direct[te],cache[a][direct_id,te])
        soft=.7*y[tr]+.3*targets[a][j,tr]
        norm,err=verify_model(rec['model'],d['Xbase'][tr],y[tr],s[tr],d['Xbase'][te],current[te],soft)
        objective.append(norm); replay_error.append(err)
    assert len(teacher_seen)==1148 and len(student_seen)==208
    for a in [*ARMS,'SMOOTH']:
        for suffix in ['_probability','_inner_probability']:
            np.testing.assert_array_equal(scores['F_'+a+suffix],(scores['S_'+a+suffix]+scores['C_tree'+suffix])/2)
    old_teacher=load(PREV/'past_distill/scores.npz'); old_targets=load(PREV/'past_distill/teacher_targets.npz')
    np.testing.assert_array_equal(targets['POWER24'],old_targets['EEG24'])
    for a,ref in [('T_POWER24','T_EEG24'),('S_POWER24','B_EEG24'),('F_POWER24','B_EEG24_FUSED'),
                  ('S_SMOOTH',B.SMOOTH),('F_SMOOTH',B.SMOOTH+'_FUSED'),('F_MEAN','F_MEAN'),
                  ('C_weighted','C_weighted'),('C_tree','C_tree')]:
        source=old if a=='F_MEAN' else camera if a.startswith('C_') else old_teacher
        for suffix in ['_probability','_inner_probability','_ba_prediction','_ba_threshold',
                       '_recall_near_ba_prediction','_recall_near_ba_threshold']:
            np.testing.assert_array_equal(scores[a+suffix],source[ref+suffix])
    thresholds=0; cells=0
    for a,policies in results['evaluations'].items():
        for policy,result in policies.items():
            pred=scores[f'{a}_{policy}_prediction']; cut=scores[f'{a}_{policy}_threshold']
            np.testing.assert_array_equal(pred,scores[a+'_probability']>=cut)
            counts=independent_counts(y,pred,s); m=result['metrics']
            for k in ['tp','fn','fp','tn','n']: assert counts[k]==m['pooled'][k]
            assert abs(counts['person_ba']-m['person_ba'])<1e-12
            for j,fold in enumerate(folds):
                tr=np.isin(s,fold['dev_pool_subjects']); te=s==fold['heldout_subject']
                inner=scores[a+'_inner_probability'][j]
                assert np.isnan(inner[te]).all() and np.isfinite(inner[tr]).all()
                threshold=independent_threshold(y[tr],inner[tr],s[tr],policy)
                np.testing.assert_array_equal(cut[te],np.full(te.sum(),threshold)); thresholds+=1
            cells+=1
    protected={p:sha(p)==h for p,h in read(OUT/'protected_before.json').items()}
    assert all(protected.values())
    report=dict(status='passed',synthetic=synthetic_checks(),teachers=len(teacher_seen),students=len(student_seen),
        saved_model_replays=len(objective),scaler_checks=len(objective),soft_target_ancestor_checks=boundaries,
        shuffle_scopes=len(mapping),thresholds_independently_enumerated=thresholds,metric_cells=cells,
        max_objective_gradient=max(objective),max_replay_error=max(replay_error),
        strict_objective_gradient_1e5_passed=bool(max(objective)<1e-5),
        strict_objective_gradient_failures=int(np.sum(np.asarray(objective)>=1e-5)),
        objective_note='Diagnostic target not met by some historical float32 fits; no objective-optimality claim, no score change or refit.',
        original_power_feature_replays=248,feature_future_invariance_checks=116,
        protected=protected,code_snapshot_checks=len(read(OUT/'code_before.json')),
        historical_power_teacher_student_fusion_and_controls='exact',independent_agent=False)
    dump(OUT/'verification.json',report)
    print({k:v for k,v in report.items() if k!='protected'},flush=True)

if __name__=='__main__': main()
