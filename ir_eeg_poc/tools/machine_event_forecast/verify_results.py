from core import *
from evaluate import make_context,alarm_metrics,Experiment,METHODS
import unittest
import test_forecast

def main():
    checks={}
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_forecast)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    checks['eight_semantic_tests']=result.wasSuccessful() and result.testsRun==8
    ex=Experiment(); ids=np.arange(len(ex.y)); context=make_context(ex.rows,ex.events,ids)
    saved=read(RUN/'results.json'); audit=read(RUN/'fit_audit.json')
    checks['fit_count_260']=len(audit)==260
    checks['whole_person_train_test_disjoint']=all(not set(a['training_subjects'])&set(a['test_subjects']) for a in audit)
    checks['person1_excluded']=all(1 not in a['training_subjects']+a['test_subjects'] for a in audit)
    checks['event_markers_not_human_labels']=all(e.get('human_label') is None and not e.get('human_boundaries_confirmed') for e in ex.events)
    with np.load(RUN/'predictions.npz') as z:
        checks['finite_all_predictions']=all(np.isfinite(z[m]).all() for m in METHODS)
        for m in METHODS:
            for b in (1,5):
                got=alarm_metrics(context,z[m]-z[f'{m}_threshold_{b}'],0,True)
                expected=saved['methods'][m]['operating_points'][str(b)]
                checks[f'metrics_reproduce_{m}_{b}']=all(got[k]==expected[k] for k in got)
        errors=[]
        for p in (RUN/'fold_models').glob('*_outer_camera.npz'):
            with np.load(p) as f:
                test=f['test_ids']; train=f['train_ids']
                linear=((ex.c[test]-f['mean'])/f['scale'])@f['coef'][0]+f['intercept'][0]
                errors.append(float(np.max(np.abs(1/(1+np.exp(-linear))-z['camera'][test]))))
                assert not set(ex.s[train])&set(ex.s[test])
        checks['saved_camera_models_reproduce_scores']=max(errors)<1e-12
    manifest=read(RUN/'source_manifest.json')
    integrity={p:digest(p)==h for p,h in manifest.items()}
    checks['all_original_sources_unchanged']=all(integrity.values())
    write(RUN/'verification.json',dict(checks=checks,all_passed=all(checks.values()),
        source_integrity=integrity,model_replay_max_error=max(errors)))
    assert all(checks.values()),checks
    print('VERIFIED',len(checks),'checks; sources',len(integrity))

if __name__=='__main__':
    main()
