from engine import *
import sys
import shutil
from analyze import Bootstrap

GROUPS=('main','label400','label500','median450','strict_sync','stable_train','expanded','shuffle_seeds','eeg_history')

def verify_models():
    rows=[];audits=0;methods=0
    for group in GROUPS:
        folder=OUT/group;assert read(folder/'completion.json')['done']
        d=load(folder/'dataset.npz');p=load(folder/'predictions.npz')
        for person in np.unique(d['subjects']):
            f=load(folder/f'fold_{int(person)}.npz');a=read(folder/f'fold_{int(person)}_audit.json')
            assert not set(d['subjects'][f['train']]) & set(d['subjects'][f['ev']])
            assert np.all(d['subjects'][f['ev']]==person)
            for s in a['scopes']:
                assert person not in s['train_people']
                assert not set(s['train_people']) & set(s['eval_people'])
                for c in s['crossfit']:
                    assert person not in c['train_people']
                    assert not set(c['train_people']) & set(c['recipient_people'])
                    audits+=1
            for teacher in a['teacher_audit']:
                assert person not in teacher['train_people']
                assert not set(teacher['train_people']) & set(teacher['recipients'])
                audits+=1
        names=[k.removesuffix('_p') for k in p if k.endswith('_p')]
        result=read(folder/'results.json')['methods']
        for name in names:
            s=p[name+'_p'];c=p[name+'_threshold'];assert np.isfinite(s).all() and np.isfinite(c).all()
            assert ((s>=0)&(s<=1)).all()
            m=metrics(d['y'],s,s>=c,d['subjects'])
            for field in ('tp','fp','tn','fn','auc','ba'):
                assert np.isclose(m[field],result[name]['all'][field],atol=1e-12)
        methods+=len(names);rows.append(dict(group=group,rows=len(d['y']),methods=len(names),folds=len(np.unique(d['subjects']))))
    b=Bootstrap(load(OUT/'common217.npz'));p=load(OUT/'main/predictions.npz')
    for name in ('CAM36_LR','TRUE_EEG_LR_0.25','DIRECT_CAM36_PVT_LR'):
        v=b.summarize(p[name+'_p'],p[name+'_threshold'])
        reference=read(OUT/'main/results.json')['methods'][name]['all']
        for field in ('auc','ba','fpr','recall','brier','person_ba'):
            assert np.isclose(v[field][0],reference[field],atol=1e-12)
    for path,h in read(OUT/'source_hashes.json').items(): assert sha(Path(path))==h
    for path,h in read(OUT/'eeg_history_preparation.json')['sources'].items(): assert sha(Path(path))==h
    full=load(OUT/'learning/n12_r0/predictions.npz')
    for k in full:
        if k.endswith('_p') or k.endswith('_threshold'): np.testing.assert_array_equal(full[k],p[k])
    return dict(groups=rows,method_cohort_combinations=methods,disjointness_checks=audits,
                metric_recalculation=True,bootstrap_matches_direct_metrics=True,
                sources_unchanged=True,learning12_exactly_matches_main=True)

def verify_features():
    sys.path.insert(1,str(POC/'tools/forecast120_research'))
    from camera import Cached,R
    d=load(OUT/'common217.npz');roll=POC/'outputs/kss_rolling_runtime_20261209_run01'
    refs=read(roll/'references.json');rows=[];ref_count=0
    for person in np.unique(d['subjects']):
        ref=refs[str(person)];raw=load(roll/'raw'/(ref['key']+'.npz'))
        actual=R.reference_from(raw,ref['ready_s'])
        np.testing.assert_array_equal(actual['baseline'],ref['baseline']);ref_count+=1
    for key in np.unique(d['keys']):
        raw=load(roll/'raw'/(str(key)+'.npz'));ref=refs[str(key).split('-')[0]]
        assert int(ref['key'].split('-')[1])<=int(str(key).split('-')[1])
        for i in np.flatnonzero(d['keys']==key):
            t=float(d['t'][i]);mask=raw['t']<t
            shorter={k:(v[mask] if v.ndim and len(v)==len(mask) else v) for k,v in raw.items()}
            cache=Cached(shorter,ref,key!=ref['key']);cache.vector(t)
            x=np.concatenate([cache.windows[z]-np.asarray(ref['baseline']) for z in (t-60,t-30,t)])
            np.testing.assert_array_equal(x,d['X30'][i])
            rows.append(dict(sample_id=str(d['sample_ids'][i]),ordered30_prefix_exact=True))
    write_csv(OUT/'all217_camera_prefix_checks.csv',rows)
    return dict(ordered30_prefix_exact=len(rows),personal_references_reconstructed=ref_count,
                note='Past personal reference available before decision; enrollment is required, not reference-free deployment.')

def main():
    result=verify_models();result['features']=verify_features()
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'): shutil.copyfile(p,snapshot/p.name)
    result['code_hashes']={p.name:sha(p) for p in snapshot.glob('*.py')}
    result['passed']=True;dump(OUT/'final_verification.json',result)
    print('FINAL VERIFICATION PASSED',result['method_cohort_combinations'],flush=True)

if __name__=='__main__': main()
