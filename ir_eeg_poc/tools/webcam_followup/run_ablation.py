"""Person-held-out camera feature ablations, then a separate webcam answer join.

No webcam answers enter training, threshold selection, or candidate selection.
The source cohort has been used in previous research and remains development.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[2]
PREV = PROJECT / 'outputs/recall_ba_20261206_run02'
OLD = PROJECT / 'outputs/brow_mouth_eye_forecast_20261206_run01'
WEB = PROJECT / 'outputs/webcam_review_20261207_run01/baseline'
sys.path.insert(0, str(PREV / 'code'))
from run_new_candidates import group_class_weights
from threshold_rules import choose_threshold
sys.path.insert(0, str(OLD / 'code'))
from evaluate_tabular import load_splits


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def metrics(y, p, pred, s):
    y, pred = np.asarray(y), np.asarray(pred)
    result = {k: int(v) for k, v in dict(tp=((y==1)&(pred==1)).sum(),
        fn=((y==1)&(pred==0)).sum(), tn=((y==0)&(pred==0)).sum(),
        fp=((y==0)&(pred==1)).sum()).items()}
    recalls = [float(pred[(s==i)&(y==1)].mean()) for i in np.unique(s) if ((s==i)&(y==1)).any()]
    fprs = [float(pred[(s==i)&(y==0)].mean()) for i in np.unique(s) if ((s==i)&(y==0)).any()]
    result.update(n=len(y), positives=int(y.sum()),
        ba=float(((pred[y==1]==1).mean()+(pred[y==0]==0).mean())/2),
        person_ba=float((np.mean(recalls)+1-np.mean(fprs))/2),
        person_recall=float(np.mean(recalls)), person_fpr=float(np.mean(fprs)),
        brier=float(np.mean((p-y)**2)))
    return result


def recipes():
    result = []
    for family in ('all', 'no_mouth', 'eyes_only'):
        for block in ('base', 'context'):
            for c in (.03, .3, 3.):
                result.append(dict(name=f'{family}_{block}_lr{c:g}', family=family, block=block, kind='lr', c=c))
        result.append(dict(name=f'{family}_context_tree', family=family, block='context', kind='tree'))
        result.append(dict(name=f'{family}_blend', family=family, kind='blend'))
    return result


def columns(family, block):
    base = {'all':list(range(10)), 'no_mouth':[0,1,4,5,6,7,8,9], 'eyes_only':list(range(4,10))}[family]
    return np.array([offset+i for offset in (range(0,40,10) if block=='context' else [0]) for i in base])


def fit_model(x, y, subjects, recipe):
    w = group_class_weights(y, subjects)
    scale = StandardScaler().fit(x, sample_weight=w)
    z = scale.transform(x)
    if recipe['kind']=='lr':
        model = LogisticRegression(C=recipe['c'],solver='lbfgs',max_iter=2000,tol=1e-10)
    else:
        model = ExtraTreesClassifier(n_estimators=256,max_depth=4,min_samples_leaf=6,
            max_features=1.,random_state=2026,n_jobs=4,bootstrap=False)
    model.fit(z,y,sample_weight=w)
    return scale,model


def predict(model,x):
    return model[1].predict_proba(model[0].transform(x))[:,1]


def bootstrap_difference(y, s, a, b):
    # Cluster resampling: repeat an entire person, never individual overlapping rows.
    people=np.unique(s); rng=np.random.default_rng(20261207); diffs=[]
    for _ in range(2000):
        drawn=rng.choice(people,len(people),replace=True)
        ix=np.concatenate([np.flatnonzero(s==i) for i in drawn])
        if len(np.unique(y[ix]))<2: continue
        ss=np.concatenate([np.full((s==i).sum(),j) for j,i in enumerate(drawn)])
        diffs.append(metrics(y[ix],a[ix].astype(float),a[ix],ss)['person_ba']-
                     metrics(y[ix],b[ix].astype(float),b[ix],ss)['person_ba'])
    return dict(draws=len(diffs),percentile95=np.quantile(diffs,[.025,.975]).tolist(),unit='whole_person',
        caution='Development uncertainty; repeated prior use and search are not corrected by bootstrap.')


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    recipe_list=recipes(); names=[r['name'] for r in recipe_list]
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(), endpoint='mean_future_completed_rt_ms_ge450',
        horizon_s=30, history_s=60, target_s=30, source_role='previously_exposed_development',
        webcam_role='exposed_technical_development', recipes=recipe_list,
        threshold='person balanced accuracy from inner held-out people only',
        nested_selection='select recipe and threshold from inner people; score untouched outer person',
        final_selection='highest source outer person BA, then recall, then recipe order; before webcam answer join',
        webcam_used_for_fitting_or_selection=False, source_people=list(range(2,15)),
        random_seed=2026, source_hashes={str(p):sha(p) for p in (PREV/'context_dataset.npz',OLD/'split.json',Path(__file__))})
    save(out/'ablation_protocol.json',protocol)
    data=dict(np.load(PREV/'context_dataset.npz',allow_pickle=False))
    y,s=data['y'],data['subjects']; n=len(y); folds=load_splits(OLD/'split.json',s)
    x={r['name']:data['Xbase' if r['block']=='base' else 'Xcontext40'][:,columns(r['family'],r['block'])]
       for r in recipe_list if r['kind']!='blend'}
    outer={name:np.full(n,np.nan) for name in names}; inner={name:np.full((len(folds),n),np.nan) for name in names}
    thresholds={name:np.full(n,np.nan) for name in names}
    nested_p=np.full(n,np.nan);nested_threshold=np.full(n,np.nan);audit=[]
    for fidx, fold in enumerate(folds):
        dev=np.isin(s,fold['dev_pool_subjects']); test=s==fold['heldout_subject']
        steps=[(np.isin(s,inner_f['inner_train_subjects']),np.isin(s,inner_f['inner_val_subjects']),True)
               for inner_f in fold['inner_val_folds']]+[(dev,test,False)]
        for train,evaluate,is_inner in steps:
            assert not set(s[train])&set(s[evaluate])
            if is_inner: assert not (test&train).any() and not (test&evaluate).any()
            for r in recipe_list:
                name=r['name']
                target=inner[name][fidx] if is_inner else outer[name]
                if r['kind']=='blend':
                    source=inner if is_inner else outer
                    a,b=f"{r['family']}_base_lr0.3",f"{r['family']}_context_tree"
                    target[evaluate]=.5*((source[a][fidx] if is_inner else source[a])[evaluate]+
                                         (source[b][fidx] if is_inner else source[b])[evaluate])
                else:
                    model=fit_model(x[name][train],y[train],s[train],r)
                    target[evaluate]=predict(model,x[name][evaluate])
        points={}
        for name in names:
            assert np.isfinite(inner[name][fidx,dev]).all() and np.isnan(inner[name][fidx,test]).all()
            points[name]=choose_threshold(y[dev],inner[name][fidx,dev],s[dev],'ba')
            thresholds[name][test]=points[name]['threshold']
        selected=max(names,key=lambda name:(round(points[name]['person_ba'],12),round(points[name]['person_recall'],12),-names.index(name)))
        nested_p[test]=outer[selected][test]; nested_threshold[test]=points[selected]['threshold']
        audit.append(dict(heldout_person=int(fold['heldout_subject']),train_people=fold['dev_pool_subjects'],
            selected=selected,inner_points=points,inner_splits=fold['inner_val_folds']))
        print(f"Ablation {fidx+1}/13, heldout {fold['heldout_subject']}, nested selected {selected}",flush=True)
    summaries={name:metrics(y,outer[name],outer[name]>=thresholds[name],s) for name in names}
    selected=max(names,key=lambda name:(round(summaries[name]['person_ba'],12),round(summaries[name]['person_recall'],12),-names.index(name)))
    cached=np.load(PREV/'followup_scores.npz',allow_pickle=False)
    np.testing.assert_array_equal(data['sample_ids'],cached['sample_ids'])
    np.testing.assert_allclose(outer['all_blend'],cached['F_MEAN_probability'],rtol=0,atol=2e-7)
    np.testing.assert_array_equal(outer['all_blend']>=thresholds['all_blend'],cached['F_MEAN_ba_prediction'])
    np.savez_compressed(out/'source_predictions.npz',y=y,subjects=s,sample_ids=data['sample_ids'],
        nested_p=nested_p,nested_threshold=nested_threshold,
        **{name+'__p':outer[name] for name in names},**{name+'__threshold':thresholds[name] for name in names},
        **{name+'__inner_p':inner[name] for name in names})
    save(out/'source_results.json',dict(recipes=summaries,selected_for_next_recording=selected,
        nested_selection=metrics(y,nested_p,nested_p>=nested_threshold,s),folds=audit,
        reference_reproduced=True,nested_vs_reference_person_ba_ci=bootstrap_difference(y,s,nested_p>=nested_threshold,
            outer['all_blend']>=thresholds['all_blend']),
        caution='Choosing the highest individual recipe on these results is exploratory. Nested selection measures the selection procedure on exposed source development people.'))
    # Final export and webcam predictions happen before loading any webcam answer file.
    webcam=dict(np.load(WEB/'features_H30.npz',allow_pickle=False))
    assert webcam['valid'].all() and np.isfinite(webcam['Xcontext40']).all()
    full_models={};web_probs={};web_rows={};final_thresholds={}
    for r in recipe_list:
        name=r['name']
        if r['kind']=='blend':
            a,b=f"{r['family']}_base_lr0.3",f"{r['family']}_context_tree"
            web_probs[name]=.5*(web_probs[a]+web_probs[b])
        else:
            full_models[name]=fit_model(x[name],y,s,r)
            xx=webcam['Xbase' if r['block']=='base' else 'Xcontext40'][:,columns(r['family'],r['block'])]
            web_probs[name]=predict(full_models[name],xx)
        final_thresholds[name]=choose_threshold(y,outer[name],s,'ba')['threshold']
        web_rows[name]=dict(probability=web_probs[name].tolist(),threshold=final_thresholds[name],
            prediction=(web_probs[name]>=final_thresholds[name]).astype(int).tolist())
    joblib.dump(dict(models=full_models,recipes=recipe_list,thresholds=final_thresholds,selected=selected,
        feature_names=data['context_feature_names'].tolist()),out/'camera_candidates.joblib')
    save(out/'webcam_predictions_before_answers.json',dict(selected_before_answers=selected,
        sample_ids=webcam['sample_ids'].tolist(),history_end_s=webcam['history_end_s'].tolist(),
        candidates=web_rows,source_results_sha256=sha(out/'source_results.json')))
    prediction_hash=sha(out/'webcam_predictions_before_answers.json')
    answers=dict(np.load(WEB/'answers_H30.npz',allow_pickle=False))
    np.testing.assert_array_equal(webcam['sample_ids'],answers['sample_ids'])
    for key in ('label_start_s','label_end_s'): np.testing.assert_array_equal(webcam[key],answers[key])
    yy=(answers['mean_future_rt_ms']>=450).astype(int)
    web_scores={name:metrics(yy,web_probs[name],web_probs[name]>=final_thresholds[name],answers['subjects']) for name in names}
    assert prediction_hash==sha(out/'webcam_predictions_before_answers.json')
    save(out/'webcam_scores.json',dict(selected_before_answers=selected,selected_result=web_scores[selected],
        all_candidate_diagnostics_not_for_selection=web_scores,reference_comparator=web_scores['all_blend'],
        answer_sha256=sha(WEB/'answers_H30.npz'),prediction_sha256=prediction_hash,
        note='Nine development windows of one person, two positives. Same 248-row source cohort for all comparisons. No external validation claim.'))
    print(json.dumps(dict(selected=selected,source=summaries[selected],nested=metrics(y,nested_p,nested_p>=nested_threshold,s),webcam=web_scores[selected]),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
