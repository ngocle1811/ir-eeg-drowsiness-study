"""Two scheduled warnings for the same future interval; no model refits."""
import json, sys, hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/'brow_mouth_eye_forecast_20261206_run01'
sys.path.insert(0,str(OLD/'code'))
from evaluate_tabular import score_predictions

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def class_person_weights(y,s,label):
    w=np.zeros(len(y)); use=y==label
    people,count=np.unique(s[use],return_counts=True)
    for person,n in zip(people,count): w[use&(s==person)]=1/(len(people)*n)
    assert np.isclose(w.sum(),1)
    return w

def select_pairs(y,s,p30,p10):
    w1,w0=[class_person_weights(y,s,c) for c in (1,0)]
    t30=np.r_[np.unique(p30),np.nextafter(p30.max(),np.inf)]
    t10=np.r_[np.unique(p10),np.nextafter(p10.max(),np.inf)]
    late=p10[None,:]>=t10[:,None]
    rows=[]
    for a in t30:
        early=p30>=a
        both=late|early[None,:]
        recall=both@w1; fpr=both@w0
        ba=(recall+1-fpr)/2
        rows.append(np.column_stack([np.full(len(t10),a),t10,recall,fpr,ba,np.full(len(t10),np.sum(early&(y==1)))]))
    table=np.concatenate(rows)
    best=table[:,4].max(); out={}
    for policy in ('ba','recall_near_ba'):
        use=table if policy=='ba' else table[table[:,4]>=best-.02-1e-12]
        ba=np.round(use[:,4],12); recall=np.round(use[:,2],12)
        keys=(use[:,1],use[:,0],-use[:,5],-recall,-ba) if policy=='ba' else (use[:,1],use[:,0],-use[:,5],-ba,-recall)
        z=use[np.lexsort(keys)[0]]
        out[policy]=dict(zip(('threshold30','threshold10','person_recall','person_fpr','person_ba','early_true_positives'),map(float,z)))
        out[policy]['best_person_ba']=float(best)
    return out

def metrics(y,s,p,d):
    z=score_predictions(y,p,d,s)
    z['pooled']['ba']=(z['pooled']['recall']+1-z['pooled']['fpr'])/2
    return z

def main():
    source=ROOT/'timing/scores.npz'
    z=np.load(source,allow_pickle=False)
    orig=np.load(OLD/'dataset.npz',allow_pickle=False)
    y,s=z['y'],z['subjects']; ids=z['sample_ids']
    idx=np.array([np.flatnonzero(orig['sample_ids']==v)[0] for v in ids])
    assert np.array_equal(y,orig['y'][idx])
    current=orig['PVT'][idx,0]>=.450
    folds=z['fold_ids']; outer_fold=z['outer_fold']
    p30,p10=[z[f'H{h}_F_MEAN_probability'] for h in (30,10)]
    i30,i10=[z[f'H{h}_F_MEAN_inner_probability'] for h in (30,10)]
    assert i30.shape==i10.shape==(len(folds),len(y))
    arrays={k:z[k] for k in ('sample_ids','y','subjects','keys','t','outer_fold','fold_ids')}
    arrays['original_current_slow']=current
    for policy in ('ba','recall_near_ba'):
        for field,dtype in [('prediction',int),('first_warning_gap_s',int),('threshold30',float),('threshold10',float),('margin',float)]:
            arrays[policy+'_'+field]=np.zeros(len(y),dtype=dtype)
    selection=[]
    for j,fold in enumerate(folds):
        test=outer_fold==fold; dev=~test
        assert not np.intersect1d(s[test],s[dev]).size
        assert np.isnan(i30[j,test]).all() and np.isnan(i10[j,test]).all()
        assert np.isfinite(i30[j,dev]).all() and np.isfinite(i10[j,dev]).all()
        chosen=select_pairs(y[dev],s[dev],i30[j,dev],i10[j,dev])
        for policy,q in chosen.items():
            a,b=q['threshold30'],q['threshold10']
            early=p30[test]>=a; near=p10[test]>=b
            arrays[policy+'_prediction'][test]=early|near
            arrays[policy+'_first_warning_gap_s'][test]=np.where(early,30,np.where(near,10,-1))
            arrays[policy+'_threshold30'][test]=a
            arrays[policy+'_threshold10'][test]=b
            arrays[policy+'_margin'][test]=np.maximum(p30[test]-a,p10[test]-b)
        selection.append({'outer_fold':int(fold),'heldout_subjects':np.unique(s[test]).tolist(),'policies':chosen})
    result={}
    for policy in ('ba','recall_near_ba'):
        d=arrays[policy+'_prediction']; gap=arrays[policy+'_first_warning_gap_s']
        q=metrics(y,s,arrays[policy+'_margin'],d)
        q['timing_counts']={str(h):{'true_positive':int(((gap==h)&(y==1)).sum()),'false_positive':int(((gap==h)&(y==0)).sum())} for h in (30,10)}
        q['newly_slow']={'positive':int(((y==1)&~current).sum()),'misses':int(((y==1)&~current&(d==0)).sum())}
        q['persistent_slow']={'positive':int(((y==1)&current).sum()),'misses':int(((y==1)&current&(d==0)).sum())}
        result[policy]=q
    baseline={}
    for h in (30,10,0):
        for policy in ('ba','recall_near_ba'):
            k=f'H{h}_F_MEAN_{policy}'
            baseline[k]=metrics(y,s,z[f'H{h}_F_MEAN_probability'],z[k+'_prediction'])
    np.savez_compressed(HERE/'warning_scores.npz',**arrays)
    report={'status':'complete','scope':'Adaptive exploratory, interval forecasts not sleep-onset alarms','cohort':{'n':len(y),'positive':int(y.sum()),'negative':int((y==0).sum()),'people':len(np.unique(s))},'results':result,'comparators':baseline,'selection':selection,'rules':{'same_target_interval':True,'inner_only_joint_threshold_selection':True,'nominal_first_gap_s':[30,10],'actual_emission_latency_measured':False,'H0_is_positive_lead_alarm':False,'heldout_labels_used_for_thresholds':False},'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(HERE/'warning_results.json',report)
    for policy,q in result.items():print(policy,q['pooled']['fn'],q['pooled']['fp'],q['person_ba'],q['timing_counts'],q['newly_slow'])

if __name__=='__main__':main()
