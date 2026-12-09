"""One fixed fusion of ranks, calibrated with development scores only."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=ROOT.parent/'brow_mouth_eye_forecast_20261206_run01'
PREV=ROOT.parent/'recall_ba_20261206_run02'
sys.path[:0]=[str(OLD/'code'),str(PREV/'code')]
from evaluate_tabular import score_predictions
from threshold_rules import choose_threshold

def rank(ref,x):
    a=np.sort(ref)
    return (np.searchsorted(a,x,side='left')+np.searchsorted(a,x,side='right'))/(2*len(a))

def main():
    a=np.load(PREV/'followup_scores.npz',allow_pickle=False)
    b=np.load(ROOT/'lapse/scores.npz',allow_pickle=False)
    for k in ('sample_ids','subjects','y','outer_fold'):np.testing.assert_array_equal(a[k],b[k])
    n=len(b['y']);y=b['y'];s=b['subjects'];folds=b['fold_ids']
    outer=np.zeros(n);inner=np.full((len(folds),n),np.nan)
    out={k:b[k] for k in ('sample_ids','subjects','y','outer_fold','fold_ids')}
    for policy in ('ba','recall_near_ba'):
        out[policy+'_prediction']=np.zeros(n,int);out[policy+'_threshold']=np.zeros(n)
    selection=[]
    for j,fold in enumerate(folds):
        test=b['outer_fold']==fold;dev=~test
        ra=a['F_MEAN_inner_probability'][j,dev];rb=b['inner_score'][j,dev]
        assert np.isfinite(ra).all() and np.isfinite(rb).all()
        assert np.isnan(a['F_MEAN_inner_probability'][j,test]).all() and np.isnan(b['inner_score'][j,test]).all()
        inner[j,dev]=.5*rank(ra,ra)+.5*rank(rb,rb)
        outer[test]=.5*rank(ra,a['F_MEAN_probability'][test])+.5*rank(rb,b['outer_score'][test])
        entry={'fold':int(fold),'heldout_subjects':np.unique(s[test]).tolist(),'policies':{}}
        for policy in ('ba','recall_near_ba'):
            q=choose_threshold(y[dev],inner[j,dev],s[dev],policy)
            out[policy+'_threshold'][test]=q['threshold']
            out[policy+'_prediction'][test]=outer[test]>=q['threshold']
            entry['policies'][policy]=q
        selection.append(entry)
    out['outer_score']=outer;out['inner_score']=inner
    np.savez_compressed(HERE/'rank_fusion_scores.npz',**out)
    evaluations={}
    for policy in ('ba','recall_near_ba'):
        m=score_predictions(y,outer,out[policy+'_prediction'],s)
        m['pooled']['ba']=(m['pooled']['recall']+1-m['pooled']['fpr'])/2
        evaluations[policy]=m
        print(policy,m['pooled']['fn'],m['pooled']['fp'],m['person_ba'],m['pooled']['ba'])
    source=[PREV/'followup_scores.npz',ROOT/'lapse/scores.npz',ROOT/'fusion_protocol.json',Path(__file__)]
    result={'status':'complete','new_fits':0,'cohort':{'n':n,'positive':int(y.sum()),'negative':int((y==0).sum())},'evaluations':evaluations,'selection':selection,'calibration':'inner-development empirical mid-CDF only','scope':'adaptive same-cohort exploration','sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source}}
    (HERE/'rank_fusion_results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

if __name__=='__main__':main()
