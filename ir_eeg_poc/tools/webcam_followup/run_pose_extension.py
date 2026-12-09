"""Explore past-only head motion, with the same source people/windows as controls."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import joblib
from run_ablation import (PROJECT,PREV,OLD,WEB,save,sha,metrics,fit_model,predict,
                          load_splits,choose_threshold,bootstrap_difference)

RECIPES=[
    dict(name='frozen_all_blend',kind='reuse'),
    dict(name='head_base_lr0.03',kind='lr',c=.03,block='base'),
    dict(name='head_base_lr0.3',kind='lr',c=.3,block='base'),
    dict(name='head_context_tree',kind='tree',block='context'),
    dict(name='head_blend',kind='blend'),
    dict(name='head_only_tree',kind='tree',block='head'),
    dict(name='head_without_mouth_lr0.3',kind='lr',c=.3,block='no_mouth')]


def pose_signals(raw):
    pts=raw['landmarks_68'].astype(float)
    a=pts[:,36:42].mean(1);b=pts[:,42:48].mean(1);center=(a+b)/2
    delta=b-a;iod=np.linalg.norm(delta,axis=1);direction=delta/np.maximum(iod[:,None],1e-6)
    vertical=np.column_stack((-direction[:,1],direction[:,0]));nose=pts[:,30]-center
    values=np.column_stack(((nose*direction).sum(1)/np.maximum(iod,1e-6),
        (nose*vertical).sum(1)/np.maximum(iod,1e-6),
        np.arctan2(delta[:,1],delta[:,0]),np.log(np.maximum(iod,1e-6))))
    good=(raw['status_code']==0)&(iod>=4)&np.isfinite(values).all(1)
    return raw['source_s'],values,good


def summarize(t,z,good,a,b):
    ix=(t>=a)&(t<b);tt=t[ix];zz=z[ix];ok=good[ix]
    if ok.sum()<3:raise ValueError('Insufficient head observations; cannot silently delete a row')
    # Weighted support follows the existing 0.10-second face stream contract.
    weights=np.minimum(np.diff(np.r_[tt,b]),.1)*ok
    if weights.sum()/(b-a)<.8:raise ValueError('Head observation support below 80%')
    mean=np.average(zz[ok],axis=0,weights=weights[ok])
    std=np.sqrt(np.average((zz[ok]-mean)**2,axis=0,weights=weights[ok]))
    ran=np.quantile(zz[ok],.9,axis=0)-np.quantile(zz[ok],.1,axis=0)
    dt=np.diff(tt);edge=ok[:-1]&ok[1:]&(dt<=.1)&(dt>0)
    if not edge.any():raise ValueError('No contiguous head observations')
    speed=np.quantile(np.abs(np.diff(zz,axis=0)[edge])/dt[edge,None],.9,axis=0)
    return np.r_[mean,std,ran,speed].astype(np.float32)


def features(t,z,good,cutoff):
    ref=(t>=0)&(t<60)&good
    if ref.sum()<3:raise ValueError('Missing first-minute reference')
    # The first minute is an observed reference, never an assumed alert state.
    normalized=z-np.median(z[ref],axis=0)
    return np.r_[summarize(t,normalized,good,cutoff-60,cutoff),
                 summarize(t,normalized,good,cutoff-10,cutoff)].astype(np.float32)


def build_source(data,out):
    rows=np.zeros((len(data['y']),32),np.float32);hashes={};checks=0
    for key in np.unique(data['keys']):
        path=PROJECT/'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'/f'{key}.npz'
        raw=dict(np.load(path,allow_pickle=False));t,z,good=pose_signals(raw);hashes[str(path)]=sha(path)
        for i in np.flatnonzero(data['keys']==key):
            cutoff=int(data['t'][i]);rows[i]=features(t,z,good,cutoff)
            keep=raw['source_s']<cutoff
            prefix={k:raw[k][keep] for k in ('source_s','landmarks_68','status_code')}
            tp,zp,gp=pose_signals(prefix)
            np.testing.assert_array_equal(features(tp,zp,gp,cutoff),rows[i]);checks+=1
    np.savez_compressed(out/'head_features.npz',Xhead=rows,**{k:data[k] for k in ('y','subjects','sample_ids','keys','t')})
    save(out/'feature_audit.json',dict(rows=len(rows),physical_prefix_checks=checks,source_sha256=hashes,
        signal_names=['nose_horizontal_over_intereye','nose_vertical_over_intereye','eye_line_roll_radians','log_intereye_pixels'],
        feature_order='For each history60 then recent10: mean(4), std(4), p90-p10(4), p90 absolute derivative per second(4). Signals subtract first60s median.',
        warning='2D movement proxies; not measured 3D angles, nod labels, or sleep labels. No head labels used.'))
    return rows


def matrix(data,head,block):
    if block=='head':return head
    if block=='context':return np.column_stack((data['Xcontext40'],head))
    x=data['Xbase']
    if block=='no_mouth':x=x[:,[0,1,4,5,6,7,8,9]]
    return np.column_stack((x,head))


def main(out,ablation):
    out.mkdir(parents=True,exist_ok=True)
    save(out/'protocol.json',dict(recipes=RECIPES,source_people=list(range(2,15)),source_windows=248,
        adaptive_development=True,reason='Head motion was absent from the frozen webcam forecaster. New source-domain comparison after feature ablations.',
        webcam_fit_or_selection=False,source_selection='inner person BA then recall then fixed recipe order',
        code_sha256=sha(__file__),prior_ablation_source_results_sha256=sha(ablation/'source_results.json')))
    data=dict(np.load(PREV/'context_dataset.npz',allow_pickle=False));head=build_source(data,out)
    cache=dict(np.load(ablation/'source_predictions.npz',allow_pickle=False))
    np.testing.assert_array_equal(cache['sample_ids'],data['sample_ids'])
    y,s=data['y'],data['subjects'];n=len(y);folds=load_splits(OLD/'split.json',s);names=[r['name'] for r in RECIPES]
    outer={name:np.full(n,np.nan) for name in names};inner={name:np.full((len(folds),n),np.nan) for name in names}
    outer[names[0]]=cache['all_blend__p'];inner[names[0]]=cache['all_blend__inner_p']
    threshold={name:np.full(n,np.nan) for name in names}
    xx={r['name']:matrix(data,head,r['block']) for r in RECIPES if 'block' in r}
    nested_p=np.full(n,np.nan);nested_th=np.full(n,np.nan);audit=[]
    for fi,f in enumerate(folds):
        dev=np.isin(s,f['dev_pool_subjects']);te=s==f['heldout_subject']
        steps=[(np.isin(s,g['inner_train_subjects']),np.isin(s,g['inner_val_subjects']),True) for g in f['inner_val_folds']]+[(dev,te,False)]
        for tr,va,is_inner in steps:
            assert not set(s[tr])&set(s[va])
            if is_inner:assert not (te&tr).any() and not (te&va).any()
            for r in RECIPES[1:]:
                name=r['name'];target=inner[name][fi] if is_inner else outer[name]
                if r['kind']=='blend':
                    a=cache['all_base_lr0.3__inner_p'][fi] if is_inner else cache['all_base_lr0.3__p']
                    b=inner['head_context_tree'][fi] if is_inner else outer['head_context_tree']
                    target[va]=.5*(a[va]+b[va])
                else:
                    model=fit_model(xx[name][tr],y[tr],s[tr],r)
                    target[va]=predict(model,xx[name][va])
        points={}
        for name in names:
            assert np.isnan(inner[name][fi,te]).all()
            points[name]=choose_threshold(y[dev],inner[name][fi,dev],s[dev],'ba')
            threshold[name][te]=points[name]['threshold']
        win=max(names,key=lambda name:(round(points[name]['person_ba'],12),round(points[name]['person_recall'],12),-names.index(name)))
        nested_p[te]=outer[win][te];nested_th[te]=points[win]['threshold']
        audit.append(dict(heldout_person=int(f['heldout_subject']),selected=win,inner_points=points))
        print('Head motion',fi+1,'/13',win,flush=True)
    score={name:metrics(y,outer[name],outer[name]>=threshold[name],s) for name in names}
    win=max(names,key=lambda name:(round(score[name]['person_ba'],12),round(score[name]['person_recall'],12),-names.index(name)))
    save(out/'source_results.json',dict(recipes=score,selected=win,folds=audit,
        nested=metrics(y,nested_p,nested_p>=nested_th,s),
        nested_vs_reference_person_ba_ci=bootstrap_difference(y,s,nested_p>=nested_th,outer[names[0]]>=threshold[names[0]])))
    np.savez_compressed(out/'source_predictions.npz',y=y,subjects=s,sample_ids=data['sample_ids'],
        nested_p=nested_p,nested_threshold=nested_th,**{name+'__p':outer[name] for name in names},
        **{name+'__threshold':threshold[name] for name in names})
    web=dict(np.load(WEB/'features_H30.npz',allow_pickle=False));raw=dict(np.load(WEB/'pvt_face.npz',allow_pickle=False))
    t,z,good=pose_signals(raw);wh=np.stack([features(t,z,good,end) for end in web['history_end_s']])
    for i,end in enumerate(web['history_end_s']):
        keep=t<end
        np.testing.assert_array_equal(features(t[keep],z[keep],good[keep],end),wh[i])
    preds={};probs={};models={};th={}
    prior=json.loads((ablation/'webcam_predictions_before_answers.json').read_text())
    for r in RECIPES:
        name=r['name']
        if r['kind']=='reuse':probs[name]=np.array(prior['candidates']['all_blend']['probability'])
        elif r['kind']=='blend':
            probs[name]=.5*(np.array(prior['candidates']['all_base_lr0.3']['probability'])+probs['head_context_tree'])
        else:
            models[name]=fit_model(xx[name],y,s,r)
            probs[name]=predict(models[name],matrix(web,wh,r['block']))
        th[name]=choose_threshold(y,outer[name],s,'ba')['threshold']
        preds[name]=dict(probability=probs[name].tolist(),threshold=th[name],prediction=(probs[name]>=th[name]).astype(int).tolist())
    joblib.dump(dict(models=models,thresholds=th,recipes=RECIPES,selected=win,
        dependencies='frozen_all_blend and head_blend reuse all_base_lr0.3 from sibling ablation/camera_candidates.joblib'),out/'head_candidates.joblib')
    save(out/'webcam_predictions_before_answers.json',dict(selected=win,candidates=preds,
        sample_ids=web['sample_ids'].tolist(),source_results_sha256=sha(out/'source_results.json')))
    digest=sha(out/'webcam_predictions_before_answers.json')
    ans=dict(np.load(WEB/'answers_H30.npz',allow_pickle=False));np.testing.assert_array_equal(ans['sample_ids'],web['sample_ids'])
    yy=(ans['mean_future_rt_ms']>=450).astype(int)
    scores={name:metrics(yy,probs[name],probs[name]>=th[name],ans['subjects']) for name in names}
    save(out/'webcam_scores.json',dict(selected_before_answer_join=win,selected_result=scores[win],
        all_candidate_diagnostics_not_for_selection=scores,prediction_sha256=digest,answer_sha256=sha(WEB/'answers_H30.npz')))
    print(json.dumps(dict(source_selected=win,source=score[win],webcam=scores[win]),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--ablation',type=Path,required=True)
    a=p.parse_args();main(a.output,a.ablation)
