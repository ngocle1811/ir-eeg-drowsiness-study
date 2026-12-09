"""Audit L-BFGS precision warnings with the same objective and a second solver."""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from run_evaluation import OUT,loadz,dump,fit_kss,split_groups,choose_threshold,inputs
from common import session_weights

def newton(x,y,s,keys,xe):
    w=session_weights(y,s,keys);scale=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=.3,solver='newton-cholesky',max_iter=2500,tol=1e-10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(scale.transform(x),y,sample_weight=w)
    assert not [v for v in caught if issubclass(v.category,ConvergenceWarning)]
    return model.predict_proba(scale.transform(xe))[:,1]

def main():
    d=loadz(OUT/'state_dataset.npz');scores=loadz(OUT/'scores.npz');m=d['t']==120
    y=d['label'][m];s=d['subject'][m];keys=d['key'][m];x=inputs(d,m)['schedule_only']
    out=np.full(len(y),np.nan);cuts=np.full(len(y),np.nan);events=[];diffs=[];nfits=0
    for u in np.unique(s):
        tr=np.flatnonzero(s!=u);te=np.flatnonzero(s==u);inner=np.full(len(tr),np.nan)
        pairs=[(tr[a],tr[b],b) for a,b in split_groups(s[tr])]+[(tr,te,None)]
        for a,b,inner_ix in pairs:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                p=fit_kss(x[a],y[a],s[a],keys[a],x[b])
            q=newton(x[a],y[a],s[a],keys[a],x[b]);nfits+=2;diff=float(np.max(np.abs(p-q)));diffs.append(diff)
            if caught:events.append(dict(heldout_person=int(u),inner=inner_ix is not None,
                train_keys=keys[a],max_score_difference=diff,warnings=[str(v.message) for v in caught]))
            if inner_ix is None:out[b]=q
            else:inner[inner_ix]=q
        cut=choose_threshold(y[tr],inner,np.arange(len(tr)))['threshold'];cuts[te]=cut
    original=scores['120_schedule_only_score']>=scores['120_schedule_only_threshold']
    assert np.array_equal(original,out>=cuts)
    assert max(diffs)<1e-6
    for t in (120,180):
        np.testing.assert_array_equal(scores[f'{t}_schedule_only_score'],scores['120_schedule_only_score'])
        np.testing.assert_array_equal(scores[f'{t}_schedule_only_threshold'],scores['120_schedule_only_threshold'])
    dump(OUT/'solver_audit.json',dict(status='passed',unique_original_warning_fits=len(events),warning_events=events,
        maximum_probability_difference=max(diffs),changed_outer_decisions=0,
        extra_numerical_fits=nfits,all_newton_fits_converged=True,
        scope='Schedule-only input identical at120/180; warning fits independently resolved numerically, same C, scaling, weights, loss and thresholds policy. Original outputs retained.'))
    print('Solver audit passed:',len(events),'unique warning fits; max score delta',max(diffs),'extra fits',nfits,flush=True)

if __name__=='__main__':main()
