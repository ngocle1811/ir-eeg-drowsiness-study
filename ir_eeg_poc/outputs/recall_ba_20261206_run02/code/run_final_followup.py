"""One representation control and one fixed score blend, then stop exploration."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from run_new_candidates import ROOT,OLD,load_splits,fit_predict,policy_result,dump,POLICIES

def main():
    data=dict(np.load(ROOT/'context_dataset.npz',allow_pickle=False))
    original=dict(np.load(ROOT/'new_camera_scores.npz',allow_pickle=False))
    y,s=data['y'],data['subjects'];n=len(y)
    folds=load_splits(OLD/'split.json',s)
    protocol={'at_utc':datetime.now(timezone.utc).isoformat(),
        'rationale':'C_tree_context improved missed-window count; need one control to distinguish nonlinear learner from added context. Weighted logistic and context tree recover different positives.',
        'C_tree_base':'Identical fixed ExtraTrees and group-class weights as C_tree, but only original X1 10 features. No depth/leaf/seed changes.',
        'F_MEAN':'0.5*C_weighted + 0.5*C_tree for both inner and outer probability vectors; no learned blending weights',
        'policies':list(POLICIES),'scope':'Adaptive followup on same exploratory development people; no independent confirmation',
        'stop':'After these two recipes, no additional model/parameter variants in this round'}
    path=ROOT/'followup_protocol.json'
    if path.exists():raise RuntimeError('Followup already locked')
    dump(path,protocol)
    outer=np.full(n,np.nan);inner=np.full((len(folds),n),np.nan);fit_records=[]
    x=data['Xbase']
    for i,f in enumerate(folds):
        for sf in f['inner_val_folds']:
            tr=np.isin(s,sf['inner_train_subjects']);va=np.isin(s,sf['inner_val_subjects'])
            inner[i,va],_=fit_predict(x[tr],y[tr],s[tr],x[va],'C_tree')
        tr=np.isin(s,f['dev_pool_subjects']);te=s==f['heldout_subject']
        outer[te],probe=fit_predict(x[tr],y[tr],s[tr],x[te],'C_tree')
        fit_records.append({'outer_fold':f['outer_fold'],'heldout_subject':f['heldout_subject'],'fit':probe})
        print(f"Tree10 control {i+1}/13",flush=True)
    all_p={'C_tree_base':outer,'F_MEAN':(original['C_weighted_probability']+original['C_tree_probability'])/2}
    all_inner={'C_tree_base':inner,'F_MEAN':(original['C_weighted_inner_probability']+original['C_tree_inner_probability'])/2}
    payload={k:data[k] for k in ('y','subjects','keys','sample_ids','t')}
    payload['outer_fold']=original['outer_fold'];evaluations={}
    for arm in all_p:
        payload[arm+'_probability']=all_p[arm];payload[arm+'_inner_probability']=all_inner[arm]
        evaluations[arm]={}
        for policy in POLICIES:
            result,pred,threshold=policy_result(y,s,all_p[arm],all_inner[arm],folds,policy)
            evaluations[arm][policy]=result;payload[arm+'_'+policy+'_prediction']=pred;payload[arm+'_'+policy+'_threshold']=threshold
    np.savez_compressed(ROOT/'followup_scores.npz',**payload)
    dump(ROOT/'followup_results.json',{'status':'complete','evaluations':evaluations,'outer_fits':fit_records,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
          (ROOT/'followup_protocol.json',ROOT/'new_camera_scores.npz',ROOT/'context_dataset.npz',Path(__file__))}})
    for a,v in evaluations.items():
        for policy,e in v.items():
            m=e['metrics'];c=m['pooled'];print(a,policy,'FN',c['fn'],'FP',c['fp'],'personBA',m['person_ba'],flush=True)

if __name__=='__main__':main()
