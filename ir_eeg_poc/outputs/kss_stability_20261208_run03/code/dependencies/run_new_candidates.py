"""Three fixed new camera recipes; reuse all old data and person partitions."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'brow_mouth_eye_forecast_20261206_run01'
sys.path.insert(0,str(OLD/'code'))
from evaluate_tabular import load_splits,score_predictions,soft_label_rows
sys.path.insert(0,str(ROOT/'code'))
from threshold_rules import choose_threshold

ARMS=('C_weighted','C_context','C_tree')
POLICIES=('ba','recall_near_ba')

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def group_class_weights(y,people):
    weights=np.zeros(len(y),float)
    for c in (0,1):
        ids=np.unique(people[y==c])
        if not len(ids):raise ValueError('Training needs both classes')
        for s in ids:
            mask=(y==c)&(people==s)
            weights[mask]=len(y)/(2*len(ids)*mask.sum())
    assert np.isclose(weights.sum(),len(y))
    return weights

def fit_predict(x,y,people,xe,arm,soft=None):
    w=group_class_weights(y,people)
    median=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in x.T])
    x=np.where(np.isfinite(x),x,median)
    xe=np.where(np.isfinite(xe),xe,median)
    scaler=StandardScaler().fit(x,sample_weight=w)
    z,ze=scaler.transform(x),scaler.transform(xe)
    if arm=='C_tree':
        if soft is not None:raise ValueError('Soft teacher stage is restricted to matched logistic students')
        model=ExtraTreesClassifier(n_estimators=256,max_depth=4,min_samples_leaf=6,
                                  max_features=1.0,random_state=2026,n_jobs=4,bootstrap=False)
        model.fit(z,y,sample_weight=w)
        probe={'feature_importance':model.feature_importances_.tolist()}
    else:
        if soft is None:zz,yy,ww=z,y,w
        else:
            soft=np.asarray(soft)
            assert soft.shape==y.shape and np.all((soft>=0)&(soft<=1))
            zz,yy,ww=soft_label_rows(z,soft,w)
        model=LogisticRegression(C=.3,solver='lbfgs',max_iter=2000,tol=1e-10)
        model.fit(zz,yy,sample_weight=ww)
        probe={'coef_standardized':model.coef_[0].tolist(),'intercept':float(model.intercept_[0])}
    probe.update(train_n=len(y),train_subjects=np.unique(people).tolist(),
        scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        person_class_weight_sums={str(s):{str(c):float(w[(people==s)&(y==c)].sum()) for c in (0,1)} for s in np.unique(people)})
    return model.predict_proba(ze)[:,1],probe

def policy_result(y,people,p,inner,folds,policy):
    thresholds=np.full(len(y),np.nan)
    records=[]
    for i,f in enumerate(folds):
        fit=np.isin(people,f['dev_pool_subjects']);test=people==f['heldout_subject']
        assert np.isfinite(inner[i,fit]).all() and np.isnan(inner[i,test]).all()
        point=choose_threshold(y[fit],inner[i,fit],people[fit],policy)
        thresholds[test]=point['threshold']
        records.append({'outer_fold':f['outer_fold'],'heldout_subject':f['heldout_subject'],'inner_point':point})
    decisions=(p>=thresholds).astype(np.int8)
    return {'policy':policy,'metrics':score_predictions(y,p,decisions,people),'folds':records},decisions,thresholds

def main():
    data=dict(np.load(ROOT/'context_dataset.npz',allow_pickle=False))
    old=np.load(OLD/'dataset.npz',allow_pickle=False)
    for k in ('y','subjects','keys','sample_ids','t'):
        assert np.array_equal(data[k],old[k]),k
    assert np.array_equal(data['Xbase'],old['X1'])
    y,people=data['y'],data['subjects'];n=len(y)
    folds=load_splits(OLD/'split.json',people)
    outer={a:np.full(n,np.nan) for a in ARMS}
    inner={a:np.full((len(folds),n),np.nan) for a in ARMS}
    fold_reports=[];fold_ids=np.full(n,-1,int)
    for i,f in enumerate(folds):
        dev=np.isin(people,f['dev_pool_subjects']);test=people==f['heldout_subject']
        fold_ids[test]=f['outer_fold']
        record={'outer_fold':f['outer_fold'],'heldout_subject':f['heldout_subject'],'fits':{}}
        for arm in ARMS:
            x=data['Xbase' if arm=='C_weighted' else 'Xcontext40']
            for sf in f['inner_val_folds']:
                fit=np.isin(people,sf['inner_train_subjects']);val=np.isin(people,sf['inner_val_subjects'])
                assert not set(people[fit])&set(people[val]) and not fit[test].any()
                inner[arm][i,val],_=fit_predict(x[fit],y[fit],people[fit],x[val],arm)
            outer[arm][test],probe=fit_predict(x[dev],y[dev],people[dev],x[test],arm)
            record['fits'][arm]=probe
        fold_reports.append(record)
        print(f"New camera fold {i+1}/13 complete, heldout person {f['heldout_subject']}",flush=True)
    payload={k:data[k] for k in ('y','subjects','keys','sample_ids','t')}
    payload['outer_fold']=fold_ids
    evaluations={}
    for arm in ARMS:
        assert np.isfinite(outer[arm]).all()
        payload[arm+'_probability']=outer[arm]
        payload[arm+'_inner_probability']=inner[arm]
        evaluations[arm]={}
        for policy in POLICIES:
            result,pred,threshold=policy_result(y,people,outer[arm],inner[arm],folds,policy)
            evaluations[arm][policy]=result
            payload[arm+'_'+policy+'_prediction']=pred
            payload[arm+'_'+policy+'_threshold']=threshold
    report={'status':'complete','arms':list(ARMS),'policies':list(POLICIES),'evaluations':evaluations,
        'outer_fits':fold_reports,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'context_dataset.npz',ROOT/'locked_protocol.json',Path(__file__),ROOT/'code/threshold_rules.py')}}
    np.savez_compressed(ROOT/'new_camera_scores.npz',**payload)
    dump(ROOT/'new_camera_results.json',report)
    for a,v in evaluations.items():
        for policy,result in v.items():
            m=result['metrics'];c=m['pooled']
            print(a,policy,'FN',c['fn'],'FP',c['fp'],'personBA',round(m['person_ba'],4),flush=True)

if __name__=='__main__':main()
