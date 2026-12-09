"""One protected PVT recipe and its matched smoothing control; no teacher refit."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from run_new_candidates import (ROOT,OLD,load_splits,fit_predict,group_class_weights,
                                policy_result,dump,POLICIES)
from teacher_targets import CachedPVTTargets

ARMS=('T_selected','T_protected','T_smooth')
MODES={'T_protected':'protected_pvt','T_smooth':'matched_smoothing'}

def main():
    data=dict(np.load(ROOT/'context_dataset.npz',allow_pickle=False))
    scores=dict(np.load(ROOT/'new_camera_scores.npz',allow_pickle=False))
    camera=json.loads((ROOT/'new_camera_results.json').read_text(encoding='utf-8'))
    for k in ('y','subjects','keys','sample_ids','t'):assert np.array_equal(data[k],scores[k])
    y,people=data['y'],data['subjects'];n=len(y)
    folds=load_splits(OLD/'split.json',people)
    teacher=CachedPVTTargets(OLD/'teachers/teachers_results.json',data['sample_ids'],y,people)
    # Lock the weighted-mean control clarification before seeing teacher outcomes.
    addition={'at_utc':datetime.now(timezone.utc).isoformat(),
      'scope':'Clarify matched_smoothing before fitting either new teacher arm',
      'matched_mean':'Use training group-class weighted mean among negative targets; preserves negative weighted target mass in the actual loss',
      'gate':'C_weighted improved development person BA; choose weighted/context logistic using inner BA only each outer fold',
      'student_selection_rule':'max inner personBA under ba policy, then recall, then simpler Xbase',
      'hypothesis':'Positive labels remain1; matched control distinguishes sample-specific PVT guidance from mean negative-label smoothing'}
    path=ROOT/'teacher_stage_protocol.json'
    if path.exists():raise RuntimeError('Teacher stage already locked; choose a new output if re-running')
    dump(path,addition)
    outer={a:np.full(n,np.nan) for a in ARMS}
    inner={a:np.full((len(folds),n),np.nan) for a in ARMS}
    selected=np.full(n,'',dtype='U12');records=[]
    for i,f in enumerate(folds):
        dev=np.flatnonzero(np.isin(people,f['dev_pool_subjects']))
        test=np.flatnonzero(people==f['heldout_subject'])
        points={a:camera['evaluations'][a]['ba']['folds'][i]['inner_point'] for a in ('C_weighted','C_context')}
        arm=max(points,key=lambda a:(round(points[a]['person_ba'],12),round(points[a]['person_recall'],12),a=='C_weighted'))
        selected[test]=arm
        x=data['Xbase' if arm=='C_weighted' else 'Xcontext40']
        outer['T_selected'][test]=scores[arm+'_probability'][test]
        inner['T_selected'][i]=scores[arm+'_inner_probability'][i]
        record={'outer_fold':f['outer_fold'],'heldout_subject':f['heldout_subject'],
                'selected_camera':arm,'camera_inner_points':points,'fits':{}}
        for new_arm,mode in MODES.items():
            fits=[]
            for sf in f['inner_val_folds']:
                fit=np.flatnonzero(np.isin(people,sf['inner_train_subjects']))
                val=np.flatnonzero(np.isin(people,sf['inner_val_subjects']))
                w=group_class_weights(y[fit],people[fit])
                target,audit=teacher.get(f['outer_fold'],sf['inner_fold'],fit,mode,sample_weight=w)
                inner[new_arm][i,val],_=fit_predict(x[fit],y[fit],people[fit],x[val],arm,soft=target)
                fits.append({'inner_fold':sf['inner_fold'],'teacher_audit':audit})
            w=group_class_weights(y[dev],people[dev])
            target,audit=teacher.get(f['outer_fold'],None,dev,mode,sample_weight=w)
            outer[new_arm][test],probe=fit_predict(x[dev],y[dev],people[dev],x[test],arm,soft=target)
            record['fits'][new_arm]={'inner_fits':fits,'outer_teacher_audit':audit,'outer_fit':probe}
        records.append(record)
        print(f"Protected teacher fold {i+1}/13, heldout {f['heldout_subject']}, camera {arm}",flush=True)
    payload={k:data[k] for k in ('y','subjects','keys','sample_ids','t')}
    payload['outer_fold']=scores['outer_fold'];payload['selected_camera']=selected
    evaluations={}
    for arm in ARMS:
        payload[arm+'_probability']=outer[arm];payload[arm+'_inner_probability']=inner[arm]
        evaluations[arm]={}
        for policy in POLICIES:
            result,pred,threshold=policy_result(y,people,outer[arm],inner[arm],folds,policy)
            evaluations[arm][policy]=result
            payload[arm+'_'+policy+'_prediction']=pred;payload[arm+'_'+policy+'_threshold']=threshold
    np.savez_compressed(ROOT/'protected_teacher_scores.npz',**payload)
    dump(ROOT/'protected_teacher_results.json',{'status':'complete','evaluations':evaluations,'outer_fits':records,
         'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
          (ROOT/'context_dataset.npz',ROOT/'new_camera_scores.npz',ROOT/'teacher_stage_protocol.json',
           ROOT/'code/teacher_targets.py',Path(__file__),ROOT/'code/run_new_candidates.py',OLD/'teachers/teachers_results.json')}})
    for a,v in evaluations.items():
        for policy,e in v.items():
            m=e['metrics'];c=m['pooled'];print(a,policy,'FN',c['fn'],'FP',c['fp'],'personBA',m['person_ba'],flush=True)

if __name__=='__main__':main()
