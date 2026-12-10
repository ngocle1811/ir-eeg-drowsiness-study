"""Paired comparisons of completed, person-separated predictions."""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from data import ROOT,OLD,POC,read,dump,table
sys.path.insert(0,str(POC/"tools/forecast36_diagnosis"))
from engine import metrics

ARMS=("CAM36","GEOMETRIC","AUTHORSEQ")

def report_metric(d,score,cut,mask):
    q=mask;pred=score>=cut
    m=metrics(d["y"][q],score[q],pred[q],d["subjects"][q])
    new=q&(d["current_y"]==0)&(d["y"]==1)
    m.update(new_slow_tp=int(pred[new].sum()),new_slow_n=int(new.sum()),
             new_slow_recall=float(pred[new].mean()) if new.any() else None)
    return m

def bootstrap_values(d,score,cut,mask,draws):
    y=d["y"];p=d["subjects"];new=(d["current_y"]==0)&(y==1)
    pred=score>=cut;people=np.unique(p[mask])
    count=np.array([[((p==v)&mask&(y==1)&pred).sum(),
                     ((p==v)&mask&(y==0)&pred).sum(),
                     ((p==v)&mask&(y==1)).sum(),((p==v)&mask&(y==0)).sum(),
                     ((p==v)&mask&new&pred).sum(),((p==v)&mask&new).sum()] for v in people],float)
    out=draws@count
    with np.errstate(divide="ignore",invalid="ignore"):
        recall=out[:,0]/out[:,2];fpr=out[:,1]/out[:,3]
        nr=out[:,4]/out[:,5]
    pair=np.zeros((len(people),len(people)))
    for i,a in enumerate(people):
        positive=score[mask&(p==a)&(y==1)]
        for j,b in enumerate(people):
            negative=score[mask&(p==b)&(y==0)]
            if len(positive) and len(negative):
                delta=positive[:,None]-negative[None,:]
                pair[i,j]=(delta>0).sum()+.5*(delta==0).sum()
    with np.errstate(divide="ignore",invalid="ignore"):
        auc=np.einsum("bi,ij,bj->b",draws,pair,draws)/(out[:,2]*out[:,3])
    return dict(recall=recall,fpr=fpr,ba=(recall+1-fpr)/2,auc=auc,new_slow_recall=nr)

def main():
    assert read(ROOT/"training_completion.json")["state"]=="completed"
    d=dict(np.load(ROOT/"dataset.npz",allow_pickle=False))
    people=np.unique(d["subjects"]);n=len(d["y"])
    output={k:d[k] for k in ("sample_ids","subjects","keys","t","y","current_y","eligible","strict_sync")}
    scores={};cuts={};strict_cuts={}
    for arm in ARMS:
        scores[arm]=np.full(n,np.nan);cuts[arm]=np.full(n,np.nan);strict_cuts[arm]=np.full(n,np.nan)
        for person in people:
            f=np.load(ROOT/"folds"/f"{arm}_{person}.npz",allow_pickle=False)
            scores[arm][f["ev"]]=f["score"]
            cuts[arm][f["ev"]]=f["threshold"]
            strict_cuts[arm][f["ev"]]=f["strict_threshold"]
        assert np.isfinite(scores[arm][d["eligible"]]).all()
        output[arm+"_p"]=scores[arm];output[arm+"_threshold"]=cuts[arm]
        output[arm+"_strict_threshold"]=strict_cuts[arm]
    np.savez_compressed(ROOT/"predictions.npz",**output)
    main_rows=[];person_rows=[];sensitivity=[];transitions=[]
    for arm in ARMS:
        main_rows.append(dict(method=arm,**report_metric(d,scores[arm],cuts[arm],d["eligible"])))
        for person in people:
            q=d["eligible"]&(d["subjects"]==person)
            person_rows.append(dict(method=arm,person=int(person),**report_metric(d,scores[arm],cuts[arm],q)))
        strict=d["eligible"]&d["strict_sync"]
        sensitivity.append(dict(method=arm,**report_metric(d,scores[arm],strict_cuts[arm],strict)))
        for name,q in {"past_nonslow":d["current_y"]==0,
                       "past_slow":d["current_y"]==1,
                       "first_anchor":d["t"]==120}.items():
            transitions.append(dict(method=arm,subset=name,**report_metric(d,scores[arm],cuts[arm],q&d["eligible"])))
    table(ROOT/"results.csv",main_rows)
    table(ROOT/"by_person.csv",person_rows)
    table(ROOT/"strict_sensitivity.csv",sensitivity)
    table(ROOT/"transitions.csv",transitions)
    session_rows=[]
    for arm in ARMS:
        values=[]
        for key in np.unique(d["keys"]):
            q=d["eligible"]&(d["keys"]==key)
            if len(np.unique(d["y"][q]))==2:
                value=float(roc_auc_score(d["y"][q],scores[arm][q]))
                values.append(value)
                session_rows.append(dict(method=arm,session=str(key),n=int(q.sum()),auc=value))
        session_rows.append(dict(method=arm,session="UNWEIGHTED_MEAN",n=len(values),auc=float(np.mean(values))))
    table(ROOT/"within_session.csv",session_rows)
    # Describe the locked compute budget; never use these values to launch a new fit.
    budget_rows=[]
    maximum=read(ROOT/"protocol.json")["training"]["maximum_epochs"]
    for arm in ARMS[1:]:
        metadata=[read(ROOT/"folds"/f"{arm}_{person}.json") for person in people]
        inner=[fold for item in metadata for fold in item["inner"]]
        outer=[item["outer"]["best_epoch"] for item in metadata]
        budget_rows.append(dict(method=arm,inner_fits=len(inner),maximum_epochs=maximum,
            inner_fits_reached_cap=sum(m["epochs_run"]==maximum for m in inner),
            inner_best_at_cap=sum(m["best_epoch"]==maximum for m in inner),
            final_epochs_min=int(min(outer)),final_epochs_median=float(np.median(outer)),
            final_epochs_max=int(max(outer))))
    table(ROOT/"training_budget.csv",budget_rows)
    # Fixed-model person bootstrap: preserve pairing and within-person dependence.
    rng=np.random.default_rng(20261210)
    draws=rng.multinomial(len(people),np.ones(len(people))/len(people),size=10000)
    boot={a:bootstrap_values(d,scores[a],cuts[a],d["eligible"],draws) for a in ARMS}
    intervals=[];lookup={r["method"]:r for r in main_rows}
    for arm in ARMS:
        for metric,values in boot[arm].items():
            ok=np.isfinite(values);lo,hi=np.quantile(values[ok],[.025,.975])
            intervals.append(dict(method=arm,metric=metric,estimate=lookup[arm][metric],
                                   low=float(lo),high=float(hi),valid_resamples=int(ok.sum())))
    differences=[]
    for arm in ARMS[1:]:
        for metric in boot[arm]:
            delta=boot[arm][metric]-boot["CAM36"][metric]
            ok=np.isfinite(delta);lo,hi=np.quantile(delta[ok],[.025,.975])
            differences.append(dict(method=arm,reference="CAM36",metric=metric,
                difference=lookup[arm][metric]-lookup["CAM36"][metric],
                low=float(lo),high=float(hi),valid_resamples=int(ok.sum())))
    table(ROOT/"metric_intervals.csv",intervals)
    table(ROOT/"paired_differences.csv",differences)
    old=np.load(OLD/"main/predictions.npz",allow_pickle=False)
    np.testing.assert_array_equal(d["sample_ids"],old["sample_ids"])
    old_matched=report_metric(d,old["CAM36_LR_p"],old["CAM36_LR_threshold"],d["eligible"])
    dump(ROOT/"analysis.json",dict(results=main_rows,paired_differences=differences,
        old_camera_restricted_without_refit=old_matched,strict_sensitivity=sensitivity,
        comparison_scope="One fixed configuration, one initialization rule, 13 repeatedly used development people",
        confidence_interval_scope="Fixed predictions; paired whole-person resampling, not retraining or seed uncertainty"))
    print({"results":main_rows,"paired_differences":differences},flush=True)

if __name__=="__main__":
    main()
