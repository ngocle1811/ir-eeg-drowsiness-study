from engine import *
import importlib.util
import sys

def outcome_audit(d, events, sync):
    records=[]
    for i,(key,t) in enumerate(zip(d['keys'],d['t'])):
        v=events[str(key)]
        f=v[(v[:,0]>=t+30)&(v[:,1]<t+60)&(v[:,2]>=.1)]
        p=v[(v[:,0]>=t-60)&(v[:,1]<t)&(v[:,2]>=.1)]
        assert len(f)>=3 and len(p)>=3
        q=f[:,2]; mean=float(q.mean()); label=int(mean>=.45)
        assert label==d['y'][i] and np.isclose(p[:,2].mean(),d['PVT'][i,0],atol=1e-7)
        loo=(q.sum()-q)/(len(q)-1)
        records.append(dict(sample_id=str(d['sample_ids'][i]),subject=int(d['subjects'][i]),
            key=str(key),t=float(t),n_responses=len(q),mean_rt=mean,median_rt=float(np.median(q)),
            max_rt=float(q.max()),past_median_rt=float(np.median(p[:,2])),
            label=label,loo_stable=bool(((loo>=.45)==label).all()),
            loo_min=float(loo.min()),loo_max=float(loo.max()),
            label400=int(mean>=.4),label500=int(mean>=.5),median450=int(np.median(q)>=.45),
            label400_loo_stable=bool(((loo>=.4)==(mean>=.4)).all()),
            label500_loo_stable=bool(((loo>=.5)==(mean>=.5)).all()),
            median450_loo_stable=bool(all((np.median(np.delete(q,j))>=.45)==(np.median(q)>=.45) for j in range(len(q)))),
            strict_sync=sync[str(key)]['joint_sync_ok']=='True',
            past_max_response=float(p[:,1].max()),future_min_stim=float(f[:,0].min()),
            future_max_response=float(f[:,1].max())))
    d['label_loo_stable']=np.array([r['loo_stable'] for r in records])
    for col in ('mean_rt','median_rt','past_median_rt','label400','label500','median450',
                'label400_loo_stable','label500_loo_stable','median450_loo_stable','strict_sync'):
        d[col]=np.array([r[col] for r in records])
    return records

def frozen_features(d):
    result=np.empty_like(d['X36'])
    for key in np.unique(d['keys']):
        ix=np.flatnonzero(d['keys']==key)
        first=ix[np.argmin(d['t'][ix])]
        assert (d['t'][first]<=d['t'][ix]).all()
        result[ix]=d['X36'][first]
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'common217.npz').exists(), 'Prepared data already exist'
    dump(OUT/'protocol.json',dict(status='registered_before_new_fits',date='2026-12-10',
        questions=['teacher strength','transfer rule and model capacity','camera input information',
                   'person sample size','reaction label sensitivity','sync and missing-data selection'],
        cohort='13 development people already exposed; all results exploratory, not independent confirmation',
        split='outer one person held out; three inner person groups; teacher crossfit inside every training scope',
        alpha_grid=ALPHAS,models=['LR C=.3','ExtraTrees256 depth4 leaf6','RBF128 C=.3 diagnostic'],
        threshold='inner FPR<=.20; sensitivity .10/.20/.30/.40; no threshold fit on test people',
        label_sensitivity=['mean>=400ms','mean>=500ms','median>=450ms'],
        extra_cohorts=['expanded camera+eye+PVT','strict synchronization'],
        learning_curve=dict(train_people=[4,8,12],repeats_for_4_and_8=3),
        data_limits='LOO reaction sensitivity is not proof of incorrect labels. Extra windows are not new people.',
        failure_interpretation='A finite negative test does not prove absence of camera or physiological information.',
        web_lookup='Attempt returned route_not_found; conclusions use local measured evidence.'))
    dump(OUT/'registered_arms.json',registry())
    source_paths=[OLD/'pvt/dataset.npz',OLD/'expanded/dataset.npz',OLD/'representation/features.npz',
        OLD/'pvt_rich36/predictions.npz',OLD/'pvt_rich36/results.json',
        POC/'outputs/eeg_teacher_external_20261206_run04/eeg_audit/aligned_past.npz',
        POC/'outputs/camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv',
        POC/'outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv']
    sources={str(p):sha(p) for p in source_paths}
    d=load(source_paths[0]); representations=load(source_paths[2])
    d['X10']=d['X']; d['X30']=representations['ordered30']
    d['X36']=representations['ordered30_eye6']; d['EYE6']=d['X36'][:,30:]
    d['FROZEN36']=frozen_features(d)
    eeg=load(source_paths[5]); lookup={str(sid):i for i,sid in enumerate(eeg['sample_ids'])}
    ix=np.array([lookup[str(sid)] for sid in d['sample_ids']])
    np.testing.assert_array_equal(d['EEG'],eeg['EEG_no_fz_unipolar_log_power_24'][ix])
    rich_mask=np.array(['Fz' not in n and not n.startswith('logcov') and
        n not in ('trend_ln_theta_alpha_over_beta','ln_mean_block_sd_uV') for n in eeg['EEG_names']])
    d['EEG_RICH']=eeg['EEG'][ix][:,rich_mask]
    shaped=d['EEG'].reshape(-1,4,6)
    d['EEG_SHAPE']=(shaped-shaped.mean(axis=2,keepdims=True)).reshape(-1,24)
    d['EEG_DELTA']=np.empty_like(d['EEG'])
    for i,(key,t) in enumerate(zip(d['keys'],d['t'])):
        candidates=np.flatnonzero((eeg['keys']==key)&(eeg['t']<=t))
        first=candidates[np.argmin(eeg['t'][candidates])]
        d['EEG_DELTA'][i]=d['EEG'][i]-eeg['EEG_no_fz_unipolar_log_power_24'][first]
    events={}
    with source_paths[6].open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            events.setdefault(row['key'],[]).append([float(row[k]) for k in ('stim_s','resp_s','local_rt')])
    events={k:np.asarray(v) for k,v in events.items()}
    with source_paths[7].open(encoding='utf-8-sig') as f:
        sync={r['key']:r for r in csv.DictReader(f)}
    label_records=outcome_audit(d,events,sync)
    np.savez_compressed(OUT/'common217.npz',**d)
    write_csv(OUT/'reaction_label_audit.csv',label_records)
    dump(OUT/'source_hashes.json',sources)
    finish_prepare(d,events,sync,sources,eeg['EEG_names'][rich_mask])

def finish_prepare(d,events,sync,sources,rich_names):
    by_person=[]
    for person in np.unique(d['subjects']):
        m=d['subjects']==person
        by_person.append(dict(person=int(person),windows=int(m.sum()),slow=int(d['y'][m].sum()),
            new_slow=int(((d['current_y']==0)&(d['y']==1)&m).sum()),
            sessions=int(len(np.unique(d['keys'][m])))))
    write_csv(OUT/'people_and_labels.csv',by_person)
    dimensions={}
    for field in ('X10','X30','X36','EYE6','EEG','EOG','EEG_RICH','PVT'):
        x=d[field]
        dimensions[field]=dict(columns=x.shape[1],missing_values=int((~np.isfinite(x)).sum()),
            constant_columns=int((np.nanstd(x,axis=0)<1e-12).sum()),
            rank=int(np.linalg.matrix_rank(np.nan_to_num(x)-np.nanmean(x,axis=0))))
    audit=dict(rows=len(d['y']),people=len(by_person),sessions=len(np.unique(d['keys'])),
        slow=int(d['y'].sum()),new_slow=int(((d['current_y']==0)&(d['y']==1)).sum()),
        new_slow_people=len(np.unique(d['subjects'][(d['current_y']==0)&(d['y']==1)])),
        zero_cam10_at120=int(((d['t']==120)&(np.linalg.norm(d['X10'],axis=1)<1e-12)).sum()),
        unstable_reaction_labels=int((~d['label_loo_stable']).sum()),
        unstable_positive_labels=int(((~d['label_loo_stable'])&(d['y']==1)).sum()),
        within25ms_of_threshold=int((np.abs(d['mean_rt']-.45)<=.025).sum()),
        changed_at400=int((d['label400']!=d['y']).sum()),
        changed_at500=int((d['label500']!=d['y']).sum()),
        changed_to_median450=int((d['median450']!=d['y']).sum()),
        strict_sync_rejected=int((~d['strict_sync']).sum()),
        strict_sync_sessions=sorted(set(d['keys'][~d['strict_sync']].tolist())),
        kss_values_per_session=sorted(set(len(np.unique(d['KSS'][d['keys']==key])) for key in np.unique(d['keys']))),
        eeg_window='past30s',camera_window='past120s plus already available reference',
        feature_diagnostics=dimensions,eeg_rich_columns=rich_names.tolist())
    expanded=expand_camera(d,events,sync,sources)
    audit['expanded']=expanded
    dump(OUT/'data_audit.json',audit)
    dump(OUT/'source_hashes.json',sources)
    dump(OUT/'code_at_registration.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    print(json.dumps({k:v for k,v in audit.items() if k not in ('feature_diagnostics','eeg_rich_columns')},ensure_ascii=False),flush=True)

def expand_camera(common,events,sync,sources):
    sys.path.insert(1,str(POC/'tools/forecast120_research'))
    from camera import Cached
    source=POC/'outputs/brow_mouth_eye_forecast_20261206_run01/code/build_dataset.py'
    spec=importlib.util.spec_from_file_location('legacy_eye_summary',source)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    sources[str(source)]=sha(source)
    roll=POC/'outputs/kss_rolling_runtime_20261209_run01'
    refs=read(roll/'references.json');sources[str(roll/'references.json')]=sha(roll/'references.json')
    expanded=load(OLD/'expanded/dataset.npz');ordered=np.empty((len(expanded['y']),30))
    eye6=np.full((len(expanded['y']),6),np.nan);quality=np.zeros(len(eye6));checks=[]
    empty=dict(t=np.array([]),valid=np.array([],bool),brow=np.array([]),mar=np.array([]))
    for key in np.unique(expanded['keys']):
        raw_path=roll/'raw'/f'{key}.npz';raw=load(raw_path);sources[str(raw_path)]=sha(raw_path)
        ref=refs[str(key).split('-')[0]];cache=Cached(raw,ref,key!=ref['key'])
        eye_path=POC/'outputs/brow_mouth_eye_forecast_20261206_run01/eye_cache'/f'{key}.npz'
        eye_raw=load(eye_path) if eye_path.exists() else None
        if eye_raw is not None:
            sources[str(eye_path)]=sha(eye_path);eye=legacy.eye_series(eye_raw)
        ids=np.flatnonzero(expanded['keys']==key)
        check_ids={int(ids[0]),int(ids[len(ids)//2]),int(ids[-1])}
        for i in ids:
            t=float(expanded['t'][i]);np.testing.assert_array_equal(cache.vector(t),expanded['X'][i])
            ordered[i]=np.concatenate([cache.windows[z]-np.asarray(ref['baseline']) for z in (t-60,t-30,t)])
            if eye_raw is not None:
                quality[i]=min(legacy.coverage(eye['t'],eye['valid'],a,a+30,.25) for a in (t-60,t-30))
                eye6[i]=legacy.summaries(empty,eye,t-60,t,0)[4:].astype(np.float32)
            if int(i) in check_ids:
                cache.verify(t)
                if eye_raw is not None:
                    mask=eye_raw['t']<t
                    prefix={k:(v[mask] if v.ndim and len(v)==len(mask) else v) for k,v in eye_raw.items()}
                    shorter=legacy.eye_series(prefix)
                    np.testing.assert_array_equal(eye6[i],legacy.summaries(empty,shorter,t-60,t,0)[4:].astype(np.float32))
                checks.append(dict(key=str(key),t=t,camera_and_eye_prefix_equal=True))
        print('prepared camera',key,flush=True)
    expanded['X10']=expanded['X'];expanded['X30']=ordered;expanded['EYE6']=eye6
    expanded['X36']=np.c_[ordered,eye6];expanded['eye_coverage']=quality
    expanded['FROZEN36']=frozen_features(expanded)
    records=outcome_audit(expanded,events,sync)
    write_csv(OUT/'expanded_reaction_labels.csv',records)
    good=(quality>=.8)&np.isfinite(eye6).all(axis=1)
    lookup={str(sid):i for i,sid in enumerate(expanded['sample_ids'])}
    for i,sid in enumerate(common['sample_ids']):
        j=lookup[str(sid)];assert good[j]
        np.testing.assert_array_equal(common['X36'][i],expanded['X36'][j])
    np.savez_compressed(OUT/'expanded_all422.npz',**expanded)
    selected={k:v[good] for k,v in expanded.items()};np.savez_compressed(OUT/'expanded_eyeok.npz',**selected)
    dump(OUT/'causal_feature_checks.json',checks)
    return dict(rows=len(selected['y']),slow=int(selected['y'].sum()),
        new_slow=int(((selected['current_y']==0)&(selected['y']==1)).sum()),
        people=len(np.unique(selected['subjects'])),common217_exact_matches=len(common['y']),
        missing_or_low_quality_eye_rows=int((~good).sum()),prefix_checks=len(checks))

if __name__=='__main__':
    main()
