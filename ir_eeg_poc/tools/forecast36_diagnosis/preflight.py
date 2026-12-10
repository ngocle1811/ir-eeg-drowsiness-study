"""Repair derived audits, replay the old recipe, then check held-person invariance."""
from engine import *
from prepare import outcome_audit
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

def update_audits():
    events={}
    source=POC/'outputs/camera_eeg_target_study_20261125_run01'
    with (source/'s0_dev_rt_events.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            events.setdefault(r['key'],[]).append([float(r[k]) for k in ('stim_s','resp_s','local_rt')])
    events={k:np.asarray(v) for k,v in events.items()}
    with (source/'sync_audit.csv').open(encoding='utf-8-sig') as f:
        sync={r['key']:r for r in csv.DictReader(f)}
    for filename in ('common217','expanded_all422','expanded_eyeok'):
        path=OUT/(filename+'.npz');d=load(path)
        before={k:v.copy() for k,v in d.items()}
        records=outcome_audit(d,events,sync)
        for k,v in before.items(): np.testing.assert_array_equal(v,d[k])
        np.savez_compressed(path,**d)
        write_csv(OUT/(filename+'_reaction_audit_v2.csv'),records)
    dump(OUT/'preflight_amendment.json',dict(reason='Use past median and target-specific single-reaction sensitivity in alternate label definitions',
        before_new_model_results=True,base_features_and_labels_unchanged=True))

def main():
    started=time.monotonic();update_audits();d=load(OUT/'common217.npz')
    mapping={'CAM36_LR':'CAM10','SMOOTH_LR_0.25':'SMOOTH'}
    for t in ('EEG','EOG','PVT','KSS'):
        mapping.update({f'TRUE_{t}_LR_0.25':'S_'+t,f'SHUFFLE_{t}_LR_0.25':'SH_'+t,'TEACHER_'+t:'T_'+t})
    arms=[a for a in registry() if a['name'] in mapping]
    previous=load(OLD/'pvt_rich36/predictions.npz');rows=[];one=None
    np.testing.assert_array_equal(previous['sample_ids'],d['sample_ids'])
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(run_fold,d,arms,int(p)):p for p in np.unique(d['subjects'])}
        for job in as_completed(jobs):
            r=job.result();ev=r['ev'];j=list(np.unique(d['subjects'])).index(r['person'])
            for name,old in mapping.items():
                errors={}
                for field,new,ref in [('score',r['score'][name],previous[old+'_p'][ev]),
                        ('threshold',r['threshold'][name],previous[old+'_threshold'][ev]),
                        ('inner',r['inner'][name][r['train']],previous[old+'_inner'][j,r['train']])]:
                    np.testing.assert_allclose(new,ref,atol=1e-10,rtol=0)
                    errors[field+'_max_abs_error']=float(np.max(np.abs(new-ref)))
                rows.append(dict(person=r['person'],method=name,**errors))
            if r['person']==int(np.unique(d['subjects'])[0]): one=r
            print('replayed person',r['person'],flush=True)
    altered={k:v.copy() for k,v in d.items()};altered['y'][one['ev']]=1-d['y'][one['ev']]
    other=run_fold(altered,arms,one['person'])
    for name in one['score']:
        np.testing.assert_array_equal(one['score'][name],other['score'][name])
        np.testing.assert_array_equal(one['inner'][name],other['inner'][name])
        assert one['threshold'][name]==other['threshold'][name]
    # Deliberately corrupt held-out features; predictions on other evaluation rows are independent.
    tr=one['train'];ev=one['ev'];xe=d['X36'][ev].copy();xe[-1]=1e12
    p=fit(d['X36'][tr],d['y'][tr],d['subjects'][tr],xe)
    np.testing.assert_allclose(p[:-1],one['score']['CAM36_LR'][:-1],atol=1e-14,rtol=0)
    assert all(sha(Path(p))==h for p,h in read(OUT/'source_hashes.json').items())
    write_csv(OUT/'replay_against_historical.csv',rows)
    dump(OUT/'preflight.json',dict(passed=True,rows=len(d['y']),people=13,methods_replayed=len(mapping),
        replay_max_error=max(max(r[k] for k in r if k.endswith('_error')) for r in rows),
        held_person_label_flip_no_effect=True,held_person_features_not_used_for_scaling=True,
        historical_source_hashes_unchanged=True,elapsed_s=time.monotonic()-started))
    print('PREFLIGHT PASSED',flush=True)

if __name__=='__main__': main()
