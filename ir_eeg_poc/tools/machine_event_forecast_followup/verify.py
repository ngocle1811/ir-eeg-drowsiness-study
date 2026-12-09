from common import *
from revised_targets import revised_context
from run_experiment import causal_rank
import joblib

def main():
    rows,events,d=dataset();ids=np.arange(len(rows));checks=[]
    before=read(RUN/'protected_manifest_before.json')
    changed=[p for p,h in before.items() if digest(p)!=h]
    assert not changed
    checks.append(dict(name='protected_files_unchanged',count=len(before),passed=True))
    audits=sum((read(RUN/f) for f in ('fit_audit.json','revised_fit_audit.json','corrected_fit_audit.json','no_ecg_fit_audit.json')),[])
    for a in audits:
        assert not set(a['train_subjects'])&set(a['test_subjects'])
        assert 1 not in a['train_subjects']+a['test_subjects']
    checks.append(dict(name='all_fit_person_separation',count=len(audits),passed=True))
    for p in (RUN/'soft_targets').glob('*.npz'):
        with np.load(p,allow_pickle=False) as z:
            assert set(z['shuffle_donors'])==set(z['pool'])
            assert not set(d['subject'][z['pool']])&set(d['subject'][z['test']])
            assert np.isfinite(z['teacher_oof']).all()
    checks.append(dict(name='student_soft_target_pools',count=len(list((RUN/'soft_targets').glob('*.npz'))),passed=True))
    pred=np.load(RUN/'predictions.npz',allow_pickle=False)
    prev=np.load(PREV/'predictions.npz',allow_pickle=False)
    err=float(np.max(np.abs(pred['camera10_lr']-prev['camera'])))
    assert err<1e-8
    checks.append(dict(name='old_camera_exact_control_replay',max_error=err,passed=True))
    X=np.load(RUN/'features.npz',allow_pickle=False);maxerr=0
    for p in (RUN/'models').glob('p*_outer_*.joblib'):
        model=joblib.load(p);method=p.stem.split('_outer_')[1];ix=model['test_ids']
        q=model['model'].predict_proba(model['scaler'].transform(X[model['feature']][ix]))[:,1]
        err=float(np.max(np.abs(q-pred[method][ix])));maxerr=max(maxerr,err)
        assert err<1e-10
    checks.append(dict(name='all_saved_primary_models_replay',max_error=maxerr,passed=True))
    for file,resultsfile,revised in [('predictions.npz','results.json',False),('revised_predictions.npz','revised_results.json',True)]:
        p=np.load(RUN/file,allow_pickle=False);results=read(RUN/resultsfile)
        c=revised_context(rows,events,ids) if revised else make_context(rows,events,ids)
        for m,v in results.items():
            for b in (1,5):
                q=alarm_metrics(c,p[m]-p[f'{m}_threshold_{b}'],0,True)
                target=v['revised' if revised else 'operating_points'][str(b)]
                assert q==target,(m,b)
    checks.append(dict(name='all_metrics_recomputed',passed=True))
    for m in ('camera_long_lr','fusion_lr','camera_student'):
        q=causal_rank(pred[m],d['session'],d['time'])
        assert np.array_equal(q,pred[m+'_rank'])
    checks.append(dict(name='all_causal_rank_scores_replayed',passed=True))
    f=read(RUN/'feature_audit.json')
    assert all(x['causal_prefix_error']==0 for x in f['raw_prefix_checks'])
    checks.append(dict(name='causal_raw_and_feature_prefix_checks',raw=len(f['raw_prefix_checks']),features=f['feature_prefix_checks'],passed=True))
    for path,h in f['raw_sources'].items():assert digest(path)==h
    checks.append(dict(name='raw_edf_sources_unchanged',count=len(f['raw_sources']),passed=True))
    final=np.load(RUN/'final_predictions.npz',allow_pickle=False)
    final_results=read(RUN/'final_results.json');c=make_context(rows,events,ids)
    for m,v in final_results.items():
        for b in (1,5):
            assert alarm_metrics(c,final[m]-final[f'{m}_threshold_{b}'],0,True)==v['operating_points'][str(b)]
    checks.append(dict(name='final_primary_metrics_recomputed',methods=len(final_results),passed=True))
    revised=np.load(RUN/'final_revised_predictions.npz',allow_pickle=False)
    revised_results=read(RUN/'final_revised_results.json');rc=revised_context(rows,events,ids)
    assert len(rc['events'])==77 and np.array_equal(c['negative'],rc['negative'])
    for m,v in revised_results.items():
        for b in (1,5):
            assert alarm_metrics(rc,revised[m]-revised[f'{m}_threshold_{b}'],0,True)==v['revised'][str(b)]
    checks.append(dict(name='final_revised_metrics_recomputed',methods=len(revised_results),passed=True))
    xv=np.load(RUN/'features_ecg_v2.npz',allow_pickle=False)
    for name in ('camera10','camera_long','eeg','eog','emg'):
        assert np.array_equal(X[name],xv[name])
    noecg={k:xv[k] for k in xv.files}
    noecg['fusion']=np.column_stack([noecg[k] for k in ('camera_long','eeg','eog','emg')])
    errmax=0
    for path in (RUN/'models').glob('no_ecg_p*_outer_*.joblib'):
        obj=joblib.load(path);method=path.stem.split('_outer_')[1];ix=obj['test_ids']
        if method not in final_results:continue
        q=obj['model'].predict_proba(obj['scaler'].transform(noecg[obj['feature']][ix]))[:,1]
        err=float(np.max(np.abs(q-final[method][ix])));errmax=max(errmax,err)
        assert err<1e-10
    for path in (RUN/'models').glob('revised_no_ecg_p*_outer_fusion_lr.joblib'):
        obj=joblib.load(path);ix=obj['test_ids']
        q=obj['model'].predict_proba(obj['scaler'].transform(noecg['fusion'][ix]))[:,1]
        assert np.max(np.abs(q-revised['fusion_lr'][ix]))<1e-10
    checks.append(dict(name='final_no_ecg_models_replayed',max_error=errmax,passed=True))
    for m in ('fusion_lr','camera_student'):
        assert np.array_equal(causal_rank(final[m],d['session'],d['time']),final[m+'_rank'])
    checks.append(dict(name='final_rank_replayed',passed=True))
    write(RUN/'verification.json',dict(all_passed=True,checks=checks,independent_agent_review=False))
    print(json.dumps(checks))

if __name__=='__main__':main()
