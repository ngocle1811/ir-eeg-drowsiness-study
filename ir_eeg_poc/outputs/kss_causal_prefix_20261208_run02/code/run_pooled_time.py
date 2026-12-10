"""One registered follow-up: shared two-prefix estimator, one session's total weight."""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from run_evaluation import OUT,sha,loadz,dump,split_groups,choose_threshold,metrics,paired_bootstrap
from common import session_weights

def fit(x,y,s,keys,xe):
    # Original helper normalizes weights to row count; undo duplicated-view weight.
    w=session_weights(y,s,keys)*len(np.unique(keys))/len(keys)
    assert np.isclose(w.sum(),len(np.unique(keys)))
    scale=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=.3,max_iter=2500,tol=1e-10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(scale.transform(x),y,sample_weight=w)
    assert not [v for v in caught if issubclass(v.category,ConvergenceWarning)]
    return model.predict_proba(scale.transform(xe))[:,1]

def main():
    if (OUT/'pooled_time_protocol.json').exists():raise RuntimeError('Follow-up already registered')
    dump(OUT/'pooled_time_protocol.json',dict(status='locked_before_followup_fit',date='2026-12-08',
        reason='Absolute+enrolled20 caught15/20 at120s but12/20 with6false positives at180s; one shared classifier may reduce sensitivity to prefix duration',
        candidate='One logistic C=.3 on absolute_plus_enrolled20; train using both120s and180s views of other people',
        unit='36 independent session labels on14 historically exposed people;72 correlated views, not72 independent sessions',
        weights='Equal total weight per session within class/person weighting; sum weights=number of unique training sessions, not views',
        threshold='One threshold per heldout person, maximize inner session/view balanced accuracy,3person folds; two views per session get equal weight',
        test='Separate results at120 and180s, same outer heldout person excluded from both views and all training/threshold steps',
        contrasts='Paired comparison versus checkpoint-specific absolute_plus_enrolled20; no model selection on outer outputs',
        interpretability='Both prefixes describe the same pre-session self-report; this does not create a time-varying KSS label or prove physiological state stays constant',
        decision='Only one follow-up family; report both checkpoints and all changes, no further model sweep or automatic promotion'))
    before={str(p):sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='pooled_time_protocol.json'}
    dump(OUT/'pooled_time_protected_before.json',before)
    d=loadz(OUT/'state_dataset.npz');x=d['absolute_plus_enrolled20'];y=d['label'];s=d['subject'];keys=d['key']
    scores=np.full(len(y),np.nan);cuts=np.full(len(y),np.nan);folds=[]
    assert all(np.sum(keys==k)==2 for k in np.unique(keys))
    for u in np.unique(s):
        tr=np.flatnonzero(s!=u);te=np.flatnonzero(s==u);inner=np.full(len(tr),np.nan);splits=[]
        for a,b in split_groups(s[tr]):
            inner[b]=fit(x[tr[a]],y[tr[a]],s[tr[a]],keys[tr[a]],x[tr[b]])
            assert not set(s[tr[a]])&set(s[tr[b]])
            splits.append(dict(train=tr[a],validation=tr[b]))
        threshold=choose_threshold(y[tr],inner,np.arange(len(tr)))['threshold']
        scores[te]=fit(x[tr],y[tr],s[tr],keys[tr],x[te]);cuts[te]=threshold
        folds.append(dict(heldout_person=int(u),train=tr,test=te,inner_splits=splits,inner_scores=inner,threshold=threshold))
    old=loadz(OUT/'scores.npz');result={}
    for t in (120,180):
        m=d['t']==t;np.testing.assert_array_equal(keys[m],old[f'{t}_keys']);pred=scores[m]>=cuts[m]
        prior=old[f'{t}_absolute_plus_enrolled20_score']>=old[f'{t}_absolute_plus_enrolled20_threshold']
        result[str(t)]=dict(optimized=metrics(y[m],pred,s[m],scores[m]),fixed_05=metrics(y[m],scores[m]>=.5,s[m],scores[m]),
            versus_checkpoint_specific20=paired_bootstrap(y[m],pred,prior,s[m]),
            fixed_errors=keys[m][(prior!=y[m])&(pred==y[m])],new_errors=keys[m][(prior==y[m])&(pred!=y[m])],
            sessions=[dict(key=k,label=int(yy),score=float(pp),threshold=float(c),prediction=int(pr)) for k,yy,pp,c,pr in zip(keys[m],y[m],scores[m],cuts[m],pred)])
        print('POOLED_TIME',t,result[str(t)]['optimized'],flush=True)
    np.savez_compressed(OUT/'pooled_time_scores.npz',score=scores,threshold=cuts,key=keys,t=d['t'],subject=s,label=y)
    dump(OUT/'pooled_time_results.json',dict(status='complete',fits=56,checkpoints=result,
        protocol_sha=sha(OUT/'pooled_time_protocol.json'),code_sha=sha(__file__),all_fits_converged=True,folds=folds))
    for path,digest in before.items():assert sha(path)==digest,path

if __name__=='__main__':main()
