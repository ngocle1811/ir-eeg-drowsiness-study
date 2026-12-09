"""One fixed C_lapse_fraction experiment; at most 39 inner + 13 outer fits.

The score estimates a future lapse fraction, NOT P(mean-RT label=1).
Only the original mean-RT>=450ms endpoint is thresholded and scored.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parent
R1 = OUT / "brow_mouth_eye_forecast_20261206_run01"
R2 = OUT / "recall_ba_20261206_run02"
REG = ROOT / "regression"
EVENTS = OUT / "camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv"
sys.path[:0] = [str(R2/"code"), str(R1/"code")]
from evaluate_tabular import load_splits, score_predictions
from run_new_candidates import group_class_weights
from threshold_rules import choose_threshold

RECIPE = "C_lapse_fraction"
POLICIES = ("ba","recall_near_ba")
IDENTITY = ("sample_ids","subjects","keys","t","y")
PARAMETERS = dict(n_estimators=256,max_depth=4,min_samples_leaf=6,
                  max_features=1.0,random_state=2026,n_jobs=4,bootstrap=False)
INPUTS = [
    ROOT/"stage3_protocol.json", REG/"protocol.json", REG/"results.json", REG/"scores.npz",
    R1/"dataset.npz", R1/"sample_manifest.json", R1/"split.json",
    R2/"context_dataset.npz", R2/"followup_scores.npz",
    R2/"code/run_new_candidates.py", R2/"code/threshold_rules.py",
    R1/"code/evaluate_tabular.py", EVENTS, Path(__file__),
]
FIT_STARTED = 0
FIT_COMPLETED = 0
FIT_AUDIT = []

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def utc():
    return datetime.now(timezone.utc).isoformat()

def readj(p):
    return json.loads(p.read_text(encoding="utf-8"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def hashes():
    return {p.relative_to(OUT).as_posix():sha(p) for p in INPUTS}

def atomic_json(p, value):
    tmp=p.with_name("."+p.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)

def atomic_npz(p, arrays):
    tmp=p.with_name("."+p.name+".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(p)

def loadz(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def status(state, **extra):
    atomic_json(HERE/"status.json",dict(status=state,at_utc=utc(),recipe=RECIPE,
        fits_started=FIT_STARTED,fits_completed=FIT_COMPLETED,max_fits=52,**extra))

def metric(y, score, pred, people):
    m=score_predictions(y,score,pred,people)
    for r in [m["pooled"],*m["per_person"]]:
        r["ba"]=(r["recall"]+1-r["fpr"])/2 if r["recall"] is not None and r["fpr"] is not None else None
    m["pooled_ba"]=m["pooled"]["ba"]
    return m

def load_inputs():
    registered=readj(ROOT/"stage3_protocol.json")
    require(RECIPE in registered and "ExtraTreesRegressor" in registered[RECIPE],
            "Missing registered lapse-fraction arm.")
    old_protocol=readj(REG/"protocol.json")
    require(old_protocol["parameters"]==PARAMETERS,"Changed regression parameters.")
    old_result=readj(REG/"results.json")
    require(sha(REG/"protocol.json")==old_result["protocol_sha256"],"Regression protocol hash.")
    require(sha(REG/"scores.npz")==old_result["scores_sha256"],"Regression score hash.")
    data=loadz(R2/"context_dataset.npz")
    original=loadz(R1/"dataset.npz")
    old_scores=loadz(REG/"scores.npz")
    fm=loadz(R2/"followup_scores.npz")
    for k in IDENTITY:
        for source in (original,old_scores,fm):
            np.testing.assert_array_equal(data[k],source[k],err_msg=k)
    x,y,people=data["Xcontext40"],data["y"],data["subjects"]
    require(x.shape==(248,40) and np.isfinite(x).all(),"Context features.")
    require(int(y.sum())==51 and np.array_equal(np.unique(people),np.arange(2,15)),"Cohort.")
    require(len(np.unique(data["sample_ids"]))==248,"Duplicate samples.")
    manifest=readj(R1/"sample_manifest.json")
    for k,mk in zip(IDENTITY,("sample_id","subject","key","t","y")):
        np.testing.assert_array_equal(data[k],[row[mk] for row in manifest],err_msg=mk)

    with EVENTS.open(encoding="utf-8-sig",newline="") as f:
        events=list(csv.DictReader(f))
    by={}
    for csv_index,r in enumerate(events,2):
        if r["key"] in set(data["keys"]):
            values=[float(r[k]) for k in ("stim_s","resp_s","local_rt")]
            require(np.isfinite(values).all(),"Nonfinite RT event.")
            require(int(r["subject"])==int(r["key"].split("-")[0]),"Event person.")
            by.setdefault(r["key"],[]).append((values,csv_index,int(r["stim_idx"])))
    target_rows=[]
    for i,row in enumerate(manifest):
        key,t=row["key"],row["t"]
        require(row["label_start"]==t+30 and row["label_end"]==t+60,"Target timing.")
        entries=by[key]
        selected=[e for e in entries if e[0][0]>=t+30 and e[0][1]<t+60 and e[0][2]>=.1]
        rt=np.array([e[0][2] for e in selected])
        require(len(rt)>=3 and len(rt)==row["n_label_responses"],"Response-count mismatch: "+row["sample_id"])
        require(abs(float(rt.mean())-row["mean_future_rt_s"])<=1e-12,"RT-mean mismatch: "+row["sample_id"])
        require(int(rt.mean()>=.450)==row["y"],"Original binary label changed.")
        n_lapse=int((rt>=.5).sum())
        target_rows.append(dict(sample_id=row["sample_id"],subject=row["subject"],key=key,t=t,
            future_start=t+30,future_end=t+60,n_responses=len(rt),n_lapses=n_lapse,
            target_lapse_fraction=n_lapse/len(rt),any_lapse=int(n_lapse>0),
            original_mean_rt_label=int(y[i]),mean_future_rt_s=float(rt.mean()),
            mean_manifest_difference_s=float(rt.mean()-row["mean_future_rt_s"]),
            selected_csv_lines=[e[1] for e in selected],selected_stim_indices=[e[2] for e in selected]))
    target=np.array([r["target_lapse_fraction"] for r in target_rows])
    data["target_lapse_fraction"]=target
    data["n_future_responses"]=np.array([r["n_responses"] for r in target_rows])
    data["n_future_lapses"]=np.array([r["n_lapses"] for r in target_rows])
    data["any_lapse_label"]=data["n_future_lapses"]>0
    data["mean_future_rt_ms"]=np.array([r["mean_future_rt_s"] for r in target_rows])*1000
    np.testing.assert_array_equal(data["mean_future_rt_ms"],old_scores["mean_future_rt_ms"])
    require(np.all((0<=target)&(target<=1)),"Invalid target fraction.")
    folds=load_splits(R1/"split.json",people)
    require(folds==old_protocol["folds"],"Different folds from regression stage.")
    fold_map={f["heldout_subject"]:f["outer_fold"] for f in folds}
    data["outer_fold"]=np.array([fold_map[s] for s in people])
    np.testing.assert_array_equal(data["outer_fold"],old_scores["outer_fold"])
    np.testing.assert_array_equal(data["outer_fold"],fm["outer_fold"])
    previous_fits={f["outer_fold"]:f for f in old_result["fit_metadata"]}
    return data,folds,target_rows,previous_fits,old_scores,fm

def target_histograms(data):
    y,target,people=data["y"],data["target_lapse_fraction"],data["subjects"]
    bins=np.linspace(0,1,11)
    any_lapse=data["any_lapse_label"]
    overlap=[[int(((y==a)&(any_lapse==b)).sum()) for b in (0,1)] for a in (0,1)]
    h=dict(n=len(y),fraction_bin_edges=bins.tolist(),
        fraction_bin_convention="[left,right), final bin includes 1; zero counted separately",
        fraction_counts=np.histogram(target,bins)[0].tolist(),
        fraction_counts_by_original_y={str(c):np.histogram(target[y==c],bins)[0].tolist() for c in (0,1)},
        zero_fraction_count=int((target==0).sum()),
        exact_fraction_counts=[dict(fraction=float(v),n=int((target==v).sum()),
            original_y0=int(((target==v)&(y==0)).sum()),
            original_y1=int(((target==v)&(y==1)).sum())) for v in np.unique(target)],
        response_count_histogram={str(v):int((data["n_future_responses"]==v).sum()) for v in np.unique(data["n_future_responses"])},
        lapse_count_histogram={str(v):int((data["n_future_lapses"]==v).sum()) for v in np.unique(data["n_future_lapses"])},
        original_y_vs_any_lapse=dict(matrix=overlap,rows="original meanRT>=450ms: 0,1",
            columns="any future RT>=500ms: 0,1",same_label_count=int((y==any_lapse).sum()),
            any_lapse_n=int(any_lapse.sum()),original_positive_n=int(y.sum()),
            no_any_lapse_classifier_evaluated=True),
        by_person=[dict(subject=int(s),n=int((people==s).sum()),
            original_positive_n=int(y[people==s].sum()),
            any_lapse_n=int(any_lapse[people==s].sum()),
            zero_fraction_n=int((target[people==s]==0).sum()),
            mean_fraction=float(target[people==s].mean())) for s in np.unique(people)])
    return h

def plot_histograms(data):
    os.environ["MPLCONFIGDIR"]=str(HERE/"matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for c,color in [(0,"#2b6cb0"),(1,"#c05621")]:
        sel=data["y"]==c
        axes[0].hist(data["target_lapse_fraction"][sel],bins=np.linspace(0,1,11),
                     histtype="step",linewidth=2,color=color,label=f"Original y={c}")
        xs,ns=np.unique(data["n_future_lapses"][sel],return_counts=True)
        axes[1].plot(xs,ns,"o-",color=color,label=f"Original y={c}")
    axes[0].set(xlabel="Future lapse fraction (RT >= 500 ms)",ylabel="Windows",
                title="Training-target distribution")
    axes[1].set(xlabel="Number of future lapses",ylabel="Windows",title="Lapse counts per window")
    for ax in axes:
        ax.legend();ax.grid(alpha=.2)
    fig.suptitle("248 frozen windows; original evaluation label remains mean RT >= 450 ms")
    fig.tight_layout()
    fig.savefig(HERE/"histograms.png",dpi=160)
    plt.close(fig)

def fit_once(data,train,evaluate,reference,fold_id,held,kind,inner_id=None):
    global FIT_STARTED,FIT_COMPLETED
    x,y,people,target=data["Xcontext40"],data["y"],data["subjects"],data["target_lapse_fraction"]
    require(not np.intersect1d(people[train],people[evaluate]).size,"Training/evaluation overlap.")
    require(held not in people[train],"Outer held-out person in training.")
    w=group_class_weights(y[train],people[train])
    xt,xe=x[train],x[evaluate]
    med=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in xt.T])
    xt=np.where(np.isfinite(xt),xt,med)
    xe=np.where(np.isfinite(xe),xe,med)
    scaler=StandardScaler().fit(xt,sample_weight=w)
    require(set(reference["train_subjects"])==set(people[train]),"Changed fit people.")
    require(set(reference["evaluation_subjects"])==set(people[evaluate]),"Changed evaluation people.")
    require(reference["train_n"]==int(train.sum()),"Changed training count.")
    for actual,name in [(med,"train_medians"),(scaler.mean_,"scaler_mean"),(scaler.scale_,"scaler_scale")]:
        np.testing.assert_allclose(actual,reference[name],rtol=0,atol=1e-12,err_msg="Regression preprocessing: "+name)
    np.testing.assert_allclose(w.sum(),reference["train_weight_sum"],rtol=0,atol=1e-12)
    ws={str(s):{str(c):float(w[(people[train]==s)&(y[train]==c)].sum()) for c in (0,1)}
        for s in np.unique(people[train])}
    for s in ws:
        for c in ws[s]:
            np.testing.assert_allclose(ws[s][c],reference["person_class_weight_sums"][s][c],rtol=0,atol=1e-12)
    require(FIT_STARTED<52,"Maximum of 52 model fits reached.")
    FIT_STARTED+=1
    status("running",outer_fold=int(fold_id),heldout_subject=int(held),fit_kind=kind,inner_fold=inner_id)
    model=ExtraTreesRegressor(**PARAMETERS)
    started=time.perf_counter()
    model.fit(scaler.transform(xt),target[train],sample_weight=w)
    prediction=model.predict(scaler.transform(xe))
    FIT_COMPLETED+=1
    require(np.isfinite(prediction).all() and np.all((prediction>=0)&(prediction<=1)),"Invalid fraction score.")
    audit=dict(fit_number=FIT_STARTED,outer_fold=int(fold_id),heldout_subject=int(held),fit_kind=kind,
        inner_fold=inner_id,train_n=int(train.sum()),evaluation_n=int(evaluate.sum()),
        train_subjects=np.unique(people[train]).tolist(),evaluation_subjects=np.unique(people[evaluate]).tolist(),
        train_original_label_positive_n=int(y[train].sum()),train_target_mean=float(target[train].mean()),
        train_target_range=[float(target[train].min()),float(target[train].max())],
        train_weight_sum=float(w.sum()),person_class_weight_sums=ws,
        train_medians=med.tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        feature_importance=model.feature_importances_.tolist(),
        seconds=time.perf_counter()-started,preprocessing_matches_regression_stage=True)
    FIT_AUDIT.append(audit)
    atomic_json(HERE/"fit_audit.json",FIT_AUDIT)
    return prediction

def main():
    require(HERE.name=="lapse" and ROOT.name=="early_warning_recall_20261206_run03","Output scope.")
    require(not any((HERE/n).exists() for n in ["protocol.json","scores.npz","results.json","status.json"]),
            "Existing artifacts: do not refit or overwrite.")
    started=time.perf_counter()
    before=hashes()
    # Policy files are preserved byte-for-byte; neither their contents nor their
    # predictions enter the new learner.
    policy_paths=[ROOT/"policy"/n for n in ("verify_transitions.py","transition_review.json","DIEN_GIAI_CHUYEN_TRANG_THAI.txt")]
    policy_hashes={str(p):sha(p) for p in policy_paths}
    data,folds,target_rows,previous_fits,old_scores,fm=load_inputs()
    require(hashes()==before,"Inputs changed during preflight.")
    y,people=data["y"],data["subjects"]
    protocol=dict(status="locked_before_first_fit",at_utc=utc(),recipe=RECIPE,
        registered_protocol_sha256=sha(ROOT/"stage3_protocol.json"),learner="ExtraTreesRegressor",
        parameters=PARAMETERS,features="Xcontext40",feature_names=data["context_feature_names"].tolist(),
        training_target="fraction of selected completed future responses with local_rt>=.5 seconds",
        event_selection="same key; stim_s>=t+30; resp_s<t+60; local_rt>=.1",
        evaluation_target_unchanged="original y: mean future RT>=.450 seconds",
        target_window_seconds=30,nominal_gap_seconds=30,
        score_semantics="Estimated lapse fraction; not a class probability. No fusion with probability scores.",
        weighting="Original y person-class weights, identical to regression stage.",
        preprocessing="Training-only median fill and weighted StandardScaler; verified against stage1 each fit.",
        policies=list(POLICIES),folds=folds,maximum_fits=52,expected_fits=dict(inner=39,outer=13),
        cohort=dict(n=248,positive=51,negative=197,subjects=np.unique(people).tolist()),
        source_sha256=before,versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version.split()[0]),
        limitations=["Adaptive development on reused people.","30-second lapse fraction is not a validated clinical PVT test.",
                     "Interval performance is not sleep onset.","No classifier evaluated against any-lapse labels."])
    atomic_json(HERE/"protocol.json",protocol)
    atomic_json(HERE/"target_checks.json",dict(status="PASS",all_248_event_counts_exact=True,
        all_248_means_match_manifest=True,max_mean_error_seconds=max(abs(r["mean_manifest_difference_s"]) for r in target_rows),
        original_y_unchanged=True,rows=target_rows))
    histogram=target_histograms(data)
    atomic_json(HERE/"histograms.json",histogram)
    plot_histograms(data)
    status("preflight_pass",event_windows_verified=len(target_rows))
    print("Preflight PASS: 248 rows, identical event counts/means; any-lapse overlap",
          histogram["original_y_vs_any_lapse"]["matrix"],flush=True)
    arrays={k:data[k] for k in (*IDENTITY,"outer_fold","mean_future_rt_ms","target_lapse_fraction",
                               "n_future_responses","n_future_lapses","any_lapse_label")}
    arrays["outer_score"]=np.full(len(y),np.nan)
    arrays["inner_score"]=np.full((len(folds),len(y)),np.nan)
    arrays["inner_fold"]=np.full((len(folds),len(y)),-1,dtype=np.int64)
    arrays["fold_ids"]=np.array([f["outer_fold"] for f in folds])
    arrays["heldout_subjects"]=np.array([f["heldout_subject"] for f in folds])
    selections={policy:[] for policy in POLICIES}
    for policy in POLICIES:
        arrays[f"{policy}_threshold"]=np.full(len(y),np.nan)
        arrays[f"{policy}_inner_threshold"]=np.full(len(folds),np.nan)
        arrays[f"{policy}_inner_prediction"]=np.full((len(folds),len(y)),-1,dtype=np.int8)
    for i,fold in enumerate(folds):
        held,fid=fold["heldout_subject"],fold["outer_fold"]
        test,dev=people==held,people!=held
        refs=previous_fits[fid]
        inner_refs={r["inner_fold"]:r for r in refs["inner_fits"]}
        for insplit in fold["inner_val_folds"]:
            train=np.isin(people,insplit["inner_train_subjects"])
            val=np.isin(people,insplit["inner_val_subjects"])
            require(not np.any(test&(train|val)) and not np.any(train&val),"Fold leakage.")
            np.testing.assert_array_equal(train|val,dev)
            require(np.isnan(arrays["inner_score"][i,val]).all(),"Repeated validation row.")
            arrays["inner_score"][i,val]=fit_once(data,train,val,inner_refs[insplit["inner_fold"]],
                fid,held,"inner",insplit["inner_fold"])
            arrays["inner_fold"][i,val]=insplit["inner_fold"]
        np.testing.assert_array_equal(np.isfinite(arrays["inner_score"][i]),dev)
        for policy in POLICIES:
            point=choose_threshold(y[dev],arrays["inner_score"][i,dev],people[dev],policy)
            selections[policy].append(dict(outer_fold=int(fid),heldout_subject=int(held),inner_point=point))
            arrays[f"{policy}_threshold"][test]=point["threshold"]
            arrays[f"{policy}_inner_threshold"][i]=point["threshold"]
            arrays[f"{policy}_inner_prediction"][i,dev]=(arrays["inner_score"][i,dev]>=point["threshold"])
        arrays["outer_score"][test]=fit_once(data,dev,test,refs["outer_fit"],fid,held,"outer")
        atomic_npz(HERE/"partial_scores.npz",arrays)
        print(f"Outer {i+1}/13; held person {held}; completed fits {FIT_COMPLETED}/52",flush=True)
    require(FIT_STARTED==FIT_COMPLETED==52,"Unexpected fit count.")
    require(np.isfinite(arrays["outer_score"]).all(),"Incomplete outer scores.")
    require(int(np.isfinite(arrays["inner_score"]).sum())==12*len(y),"Incomplete inner scores.")
    evaluations={}
    for policy in POLICIES:
        pred=(arrays["outer_score"]>=arrays[f"{policy}_threshold"]).astype(np.int8)
        arrays[f"{policy}_prediction"]=pred
        evaluations[policy]=dict(metrics=metric(y,arrays["outer_score"],pred,people),folds=selections[policy])
    comparators={}
    for policy in POLICIES:
        for arm,source,prefix in [("F_MEAN",fm,"F_MEAN_"),("stage1_regression",old_scores,"")]:
            pred=source[f"{prefix}{policy}_prediction"]
            score=source["F_MEAN_probability"] if arm=="F_MEAN" else source["outer_score"]
            threshold=source[f"{prefix}{policy}_threshold"]
            np.testing.assert_array_equal(pred,score>=threshold)
            key=f"{arm}_{policy}"
            arrays[key+"_score"]=score
            arrays[key+"_prediction"]=pred
            arrays[key+"_threshold"]=threshold
            comparators[key]=metric(y,score,pred,people)
    require(hashes()==before,"Input source changed while running.")
    require(policy_hashes=={str(p):sha(p) for p in policy_paths},
            "Policy transition artifact changed.")
    atomic_npz(HERE/"scores.npz",arrays)
    with np.load(HERE/"scores.npz",allow_pickle=False) as saved:
        require(set(saved.files)==set(arrays),"NPZ key readback.")
        for k in arrays:np.testing.assert_array_equal(saved[k],arrays[k],err_msg="NPZ "+k)
    paired={}
    for policy in POLICIES:
        new=arrays[f"{policy}_prediction"]
        for baseline in ("F_MEAN_ba","stage1_regression_ba"):
            old=arrays[baseline+"_prediction"]
            changes={"recovered_misses":(y==1)&(old==0)&(new==1),
                     "new_misses":(y==1)&(old==1)&(new==0),
                     "removed_false_alarms":(y==0)&(old==1)&(new==0),
                     "new_false_alarms":(y==0)&(old==0)&(new==1)}
            paired[policy+"_minus_"+baseline]={name:dict(n=int(mask.sum()),
                sample_ids=data["sample_ids"][mask].tolist()) for name,mask in changes.items()}
    report=dict(status="complete",recipe=RECIPE,scope=protocol["limitations"],
        cohort=protocol["cohort"],training_target=protocol["training_target"],
        evaluation_target_unchanged=protocol["evaluation_target_unchanged"],
        score_layout=dict(sample_axis="Same original 248 sample IDs and order.",
            inner_fold_axis="Rows in fold_ids order, heldout_subjects names held-out people.",
            missing="Heldout person: inner_score NaN; inner predictions and inner_fold -1.",
            score="Estimated lapse fraction, not class probability."),
        evaluations=evaluations,comparators_without_refit=comparators,paired_changes=paired,
        original_y_vs_any_lapse=histogram["original_y_vs_any_lapse"],
        fit_counts=dict(inner=39,outer=13,total_started=FIT_STARTED,total_completed=FIT_COMPLETED),
        wall_seconds=time.perf_counter()-started,protocol_sha256=sha(HERE/"protocol.json"),
        scores_sha256=sha(HERE/"scores.npz"),source_sha256=before,
        verification=dict(original_cohort_exact=True,all_event_counts_and_means_verified=True,
            original_y_used_for_weights_thresholds_metrics=True,all_52_preprocessing_and_weight_sums_match_stage1=True,
            person_partitions_disjoint=True,inner_thresholds_only=True,no_score_fusion=True,
            any_lapse_used_only_for_overlap=True,policy_files_unchanged=True,npz_readback_exact=True))
    atomic_json(HERE/"results.json",report)
    status("complete",wall_seconds=report["wall_seconds"],scores_sha256=report["scores_sha256"])
    for policy,ev in evaluations.items():
        m=ev["metrics"]
        print(policy,"FN",m["pooled"]["fn"],"FP",m["pooled"]["fp"],
              "person_BA",m["person_ba"],"pooled_BA",m["pooled_ba"],flush=True)
    print("COMPLETE",HERE/"results.json",flush=True)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Never silently restart fits after partial execution.
        if FIT_STARTED or (HERE/"protocol.json").exists():
            status("failed_no_automatic_refit",error=str(exc))
        raise
