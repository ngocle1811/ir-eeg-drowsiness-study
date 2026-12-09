"""One registered rolling candidate; no tuning on outer evaluation labels."""
from common_runtime import *
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

FIT_COUNT=0


def fit(d, ix):
    global FIT_COUNT
    x,y,s,keys=(d[k][ix] for k in ('x','y','subject','key'))
    w=session_weights(y,s,keys)*len(np.unique(keys))/len(ix)
    assert abs(w.sum()-len(np.unique(keys)))<1e-10
    scale=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=.3,max_iter=2500,tol=1e-10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(scale.transform(x),y,sample_weight=w)
    assert not any(issubclass(v.category,ConvergenceWarning) for v in caught)
    beta=model.coef_[0]/scale.scale_
    FIT_COUNT+=1
    result=dict(beta=beta,intercept=float(model.intercept_[0]-beta@scale.mean_),
                scaled_coef=model.coef_[0],scale_mean=scale.mean_,scale_sd=scale.scale_,
                weight_sum=float(w.sum()),sessions=len(np.unique(keys)),train_indices=ix,
                train_people=np.unique(s),iterations=int(model.n_iter_[0]))
    np.testing.assert_allclose(score(result,x),model.predict_proba(scale.transform(x))[:,1],atol=1e-13,rtol=1e-13)
    return result


def session_maxima(d, ix, probabilities):
    keys=np.unique(d['key'][ix]);rows=[]
    for key in keys:
        m=ix[d['key'][ix]==key]
        assert len(np.unique(d['y'][m]))==1
        rows.append(dict(key=key,y=int(d['y'][m[0]]),p=float(np.max(probabilities[m])),n=len(m)))
    return rows


def nested_fit(d, tr):
    inner=np.full(len(d['y']),np.nan);models=[]
    for a,b in split_groups(d['subject'][tr]):
        a,b=tr[a],tr[b]
        assert not set(d['subject'][a])&set(d['subject'][b])
        m=fit(d,a);inner[b]=score(m,d['x'][b])
        models.append(dict(model=m,validation_indices=b,probabilities=inner[b]))
    assert np.isfinite(inner[tr]).all()
    maxima=session_maxima(d,tr,inner)
    choice=A.choose_budget([r['y'] for r in maxima],[r['p'] for r in maxima],.20)
    return dict(model=fit(d,tr),inner_models=models,inner_session_maxima=maxima,budget_choice=choice)


def metric(d,p,cut,mask):
    valid=mask&d['available'];pred=p[valid]>=cut[valid]
    return dict(**rates(d['y'][valid],pred,d['subject'][valid]),
                expected=int(mask.sum()),unknown=int((mask&~d['available']).sum()))


def summarize(d,p,cut):
    per_time={str(t):metric(d,p,cut,d['t']==t) for t in np.unique(d['t'])}
    sessions=[]
    for key in np.unique(d['key']):
        ix=np.flatnonzero(d['key']==key);valid=ix[d['available'][ix]]
        pred=p[valid]>=cut[valid]
        changes=sum(bool(p[a]>=cut[a])!=bool(p[b]>=cut[b])
                    for a,b in zip(ix[:-1],ix[1:]) if d['available'][a] and d['available'][b])
        sessions.append(dict(key=key,subject=int(d['subject'][ix[0]]),y=int(d['y'][ix[0]]),
            retained_reference=bool(d['retained_reference'][ix[0]]),available=len(valid),expected=len(ix),
            any_high=bool(pred.any()) if len(valid) else None,
            fraction_high=float(pred.mean()) if len(valid) else None,
            first_high_s=int(d['t'][valid[np.flatnonzero(pred)[0]]]) if pred.any() else None,
            flips=changes))
    def aggregate(rows):
        valid=[r for r in rows if r['any_high'] is not None]
        return dict(**rates([r['y'] for r in valid],np.array([r['any_high'] for r in valid],bool),[r['subject'] for r in valid]),
                    unknown_sessions=len(rows)-len(valid))
    return dict(per_time=per_time,any_high=aggregate(sessions),sessions=sessions,
        reference_strata={name:aggregate([r for r in sessions if r['retained_reference']==retained])
                          for name,retained in [('first_session',False),('retained_reference',True)]},
        availability=float(d['available'].mean()),flips_total=sum(r['flips'] for r in sessions),
        interpretation='Any-high is disagreement with a single pre-session KSS label, not time-local false-alarm truth.')


def main():
    assert not (OUT/'scores.npz').exists(), 'Refuse result overwrite'
    d=load(OUT/'rolling_dataset.npz');frozen=frozen_models();n=len(d['y'])
    pf,pr,cf,cr=[np.full(n,np.nan) for _ in range(4)];folds=[]
    for u in np.unique(d['subject']):
        tr=np.flatnonzero((d['subject']!=u)&d['available'])
        te=np.flatnonzero((d['subject']==u)&d['available'])
        m=frozen[int(u)];pf[te]=score(m['model'],d['x'][te]);cf[te]=m['budget_choice']['threshold']
        f=nested_fit(d,tr)
        assert int(u) not in f['model']['train_people']
        pr[te]=score(f['model'],d['x'][te]);cr[te]=f['budget_choice']['threshold']
        folds.append(dict(heldout_person=int(u),test_indices=te,**f))
        print('FOLD',int(u),'fits',FIT_COUNT,flush=True)
    assert FIT_COUNT==56
    old=load(BASE/'scores.npz')
    for i,key in enumerate(old['key']):
        ix=np.flatnonzero((d['key']==key)&(d['t']==120)&d['available'])
        if len(ix):
            np.testing.assert_allclose(pf[ix[0]],old['p_enrolled10_120_120'][i],atol=1e-14,rtol=0)
            assert cf[ix[0]]==old['cut_enrolled10_120_budget20'][i]
    np.savez_compressed(OUT/'scores.npz',frozen_p=pf,frozen_cut=cf,rolling_p=pr,rolling_cut=cr)
    dump(OUT/'models_and_folds.json',folds)
    frozen_summary=summarize(d,pf,cf);rolling_summary=summarize(d,pr,cr)
    a=rolling_summary['any_high'];b=rolling_summary['per_time']['120']
    gate=dict(any_tp=a['tp']>=14,any_fp=a['fp']<=3,first_tp=b['tp']>=12,
              first_fp=b['fp']<=3,availability=rolling_summary['availability']>=.95)
    rows=rolling_summary['sessions'];other=frozen_summary['sessions']
    good=[i for i in range(len(rows)) if rows[i]['any_high'] is not None and other[i]['any_high'] is not None]
    uncertainty=A.paired_interval(np.array([rows[i]['y'] for i in good]),
        np.array([rows[i]['any_high'] for i in good]),np.array([other[i]['any_high'] for i in good]),
        np.array([rows[i]['subject'] for i in good]),seed=20261209)
    # Final all-person exports are for research use only, never for evaluation above.
    for name,ix in [('frozen120',np.flatnonzero(d['available']&(d['t']==120))),
                    ('rolling120',np.flatnonzero(d['available']))]:
        result=nested_fit(d,ix)
        dump(OUT/'exports'/f'{name}.json',dict(format_version=1,arm=name,
            usage='research_only_all_person_fit_do_not_score_training_cohort',
            features=K.NAMES,window_s=120,update_s=30,first_s=120,
            label='pre-session KSS>=6',candidate_gate_passed=all(gate.values()),
            model=result['model'],threshold=result['budget_choice']['threshold'],
            provenance=dict(dataset_sha=sha(OUT/'rolling_dataset.npz'),protocol_sha=sha(OUT/'protocol.json'))))
        dump(OUT/'exports'/f'{name}_training_audit.json',result)
    assert FIT_COUNT==64
    dump(OUT/'results.json',dict(frozen=frozen_summary,rolling=rolling_summary,
        gate=gate,gate_passed=all(gate.values()),paired_any_high_uncertainty=uncertainty,
        first120_complete=b['unknown']==0,
        completed_fits=FIT_COUNT,decision='research_replay_only; no validated driving-warning claim',
        source_hashes={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}))
    dump(OUT/'status.json',dict(status='running',stage='evaluation_complete'))
    print('RESULT',json.dumps(dict(frozen=frozen_summary['any_high'],rolling=a,first120=b,gate=gate)),flush=True)


if __name__=='__main__':main()
