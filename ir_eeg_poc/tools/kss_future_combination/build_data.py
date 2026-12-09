"""Construct paired causal inputs from trusted saved data; preserve old outputs."""
import pickle
from runpy import run_path
from common import *

def phong_prefix(bag,columns,t,reference_end,first_test):
    if bag['test']==first_test and t<reference_end:return None
    m=bag['edges'][:,1]<=t
    return bag['X'][m][:,columns].mean(0) if m.any() else None

def raw_windows(trace,helpers,limit=600):
    fields=('source_s','status_code','mouth_ok','brow_eye_norm','mar_inner')
    cut=trace['source_s']<limit
    face=helpers['face_series']({k:trace[k][cut] for k in fields})
    first=(face['t']<60)&face['valid']
    if not first.any():return np.empty((0,4)),np.empty(0)
    baseline=float(np.median(face['mar'][first]));rows=[];ends=[]
    for end in np.arange(60,limit+1,30):
        a=end-60
        if helpers['coverage'](face['t'],face['valid'],a,end,.1)<.8:continue
        m=(face['t']>=a)&(face['t']<end)&face['valid']
        brow,mar=face['brow'][m],face['mar'][m]
        rows.append([np.std(brow),np.percentile(brow,95)-np.median(brow),np.percentile(mar,95),np.mean(mar>baseline+.15)])
        ends.append(end)
    return np.asarray(rows),np.asarray(ends)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=OUT/'protocol.json'
    if protocol.exists():raise RuntimeError('Run already initialized; do not overwrite locked protocol')
    dump(protocol,dict(status='locked_before_fitting',scope='exploratory development; binary KSS only',
        kss_label='recorded pre-session KSS>=6; not a time-resolved state label',
        future_target='unchanged mean RT>=450ms, >=3 valid responses in [t+30,t+60)',
        primary_kss_arms=['K9_Phong_prefix_enrolled_without_yawn','K4_raw_brow_mouth_prefix'],
        omitted_feature_reason='yawn_frac depends on first720 valid samples; raw original streams missing for35 sessions, cannot certify this reference cutoff',
        K9_audit_level='saved-window causal composition with source-code audit; not a full raw-frame replay',
        K4_audit_level='raw trace truncation before processing',
        kss_checkpoints=[120,180,300,600],
        reference='K9 median first3 saved valid windows of earliest session; do not use before reference complete; earlier sessions available unlabeled',
        K4_reference='mouth threshold from current first60s; no personal subtraction',
        future_cohort='intersection of old248 and availableK9/K4; retrain F_MEAN on same rows',
        kss_training_future='same paired sample rows/session labels, person-class-session weights',
        splits='original13 outer person folds and3 inner person folds for forecast; nested grouped3 for standalone KSS',
        classifiers='KSS logistic C=.3; F_MEAN unchanged weighted logistic +256 ExtraTrees',
        decision_policies=['own-endpoint thresholds and fixedOR','future-target BA thresholds','matched inner FPR budget OR'],
        comparators=['past PVT persistence diagnostic','camera current-PVT prediction','majority'],
        followup='if primary combination is weak, inspect errors then register at most one additional representation or fusion family before fitting',
        no_manual_review=True,no_new_independent_people=True,no_teacher_training=True))
    paths=[PHONG/'study_bags.pkl',PHONG/'study_bags.provenance.json',R2/'context_dataset.npz',
           R1/'dataset.npz',R1/'sample_manifest.json',R1/'split.json',POC/'data/DROZY/KSS.txt',
           R2/'feature_checks.json',R1/'code/build_dataset.py',Path(__file__),Path(__file__).with_name('common.py')]
    prov=json.loads((PHONG/'study_bags.provenance.json').read_text(encoding='utf-8'))
    assert sha(paths[0])==prov['bags_sha256']
    bags=pickle.loads(paths[0].read_bytes())
    names=prov['feature_names'];cols=[names.index(k) for k in ['mar_p95','pitch_std','nod_rate','yaw_std','roll_std','motion','scale_std','brow_std','brow_p95']]
    old=loadz(R2/'context_dataset.npz');labels=loadz(R1/'dataset.npz')
    for field in ('y','subjects','keys','sample_ids','t'):np.testing.assert_array_equal(old[field],labels[field])
    checks=json.loads((R2/'feature_checks.json').read_text(encoding='utf-8'))
    assert sha(R2/'context_dataset.npz')==checks['dataset_sha256']
    manifest=json.loads((R1/'sample_manifest.json').read_text(encoding='utf-8'))
    assert all(r['past_pvt_max_response_s']<r['t'] and r['n_label_responses']>=3 and r['label_start']==r['t']+30 and r['label_end']==r['t']+60 for r in manifest)
    helpers=run_path(str(R1/'code/build_dataset.py'))
    records=[];mapping={};causal=[];reference={};windows=[]
    for u in sorted({b['subject'] for b in bags}):
        first=min((b for b in bags if b['subject']==u),key=lambda b:b['test'])
        reference[u]=(int(first['test']),float(first['edges'][2,1]))
    for bag in bags:
        u,test=int(bag['subject']),int(bag['test']);key=f'{u}-{test}'
        path=TRACES/f'{key}.npz';paths.append(path);trace=loadz(path)
        rows,ends=raw_windows(trace,helpers)
        first,ref_end=reference[u]
        for t in range(60,601,30):
            k9=phong_prefix(bag,cols,t,ref_end,first);m=ends<=t
            if k9 is None or not m.any():continue
            k4=rows[m].mean(0)
            i=len(records);mapping[(key,t)]=i
            records.append(dict(key=key,subject=u,test=test,t=t,kss=int(bag['kss']),label=int(bag['kss']>=6),k9=k9,k4=k4))
        for t in (120,180,300):
            cut_rows,cut_ends=raw_windows(trace,helpers,t)
            np.testing.assert_allclose(cut_rows,rows[ends<=t],rtol=0,atol=0,equal_nan=True)
            np.testing.assert_array_equal(cut_ends,ends[ends<=t])
            modified=dict(bag,X=bag['X'].copy())
            modified['X'][bag['edges'][:,1]>t]=9999
            a=phong_prefix(bag,cols,t,ref_end,first);b=phong_prefix(modified,cols,t,ref_end,first)
            if a is not None:np.testing.assert_array_equal(a,b)
            causal.append(dict(key=key,t=t,raw_trace_prefix=True,cached_window_future_poison=True))
        windows.append(dict(key=key,raw_windows=len(ends),cached_windows=len(bag['X']),reference_first_session=first,reference_end=ref_end))
    state={k:np.array([r[k] for r in records]) for k in ('key','subject','test','t','kss','label','k9','k4')}
    np.savez_compressed(OUT/'state_dataset.npz',**state)
    idx=[];si=[];excluded=[]
    for i,(key,t) in enumerate(zip(old['keys'],old['t'])):
        j=mapping.get((str(key),int(t)))
        if j is None:excluded.append(dict(id=str(old['sample_ids'][i]),y=int(old['y'][i]),reason='KSS reference/prefix not yet available'))
        else:idx.append(i);si.append(j)
    idx=np.asarray(idx);si=np.asarray(si)
    data={k:v[idx] for k,v in old.items() if k!='context_feature_names'}
    data.update(K9=state['k9'][si],K4=state['k4'][si],kss_y=state['label'][si],
                current_rt=labels['PVT'][idx,0],current_y=(labels['PVT'][idx,0]>=.450).astype(int),old_indices=idx)
    np.savez_compressed(OUT/'paired_dataset.npz',**data)
    paths.extend(POC/'plans/20261203_phong_kaggle_full_v2/original'/name for name in ['features.py','train.py','distill.py'])
    dump(OUT/'source_manifest_before.json',{str(p):sha(p) for p in paths})
    report=dict(status='passed',rows=len(idx),positive=int(data['y'].sum()),people=len(np.unique(data['subjects'])),
                sessions=len(np.unique(data['keys'])),old_rows=248,excluded=excluded,reference=reference,windows=windows,
                causal_checks=causal,K9_feature_names=[names[c] for c in cols],
                K4_feature_names=['brow_std','brow_p95_minus_median','mar_p95','yawn_fraction'],
                state_checkpoints={str(t):int((state['t']==t).sum()) for t in [120,180,300,600]})
    dump(OUT/'data_checks.json',report)
    print(json.dumps({k:v for k,v in report.items() if k in ['status','rows','positive','people','sessions','state_checkpoints','excluded']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
