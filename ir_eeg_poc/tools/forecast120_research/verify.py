"""Independent reconstruction of counts/splits and adversarial boundary checks."""
from common import *
from event_metrics import context,alarms
from prepare_events import label_rows
from camera import Cached
import unittest

class Invariants(unittest.TestCase):
    def test_soft_zero_equals_hard(self):
        rng=np.random.default_rng(31);x=rng.normal(size=(60,10));y=(x[:,0]>.1).astype(int);s=np.repeat(np.arange(6),10)
        a=fit_predict(x,y,s,x);b=fit_predict(x,y,s,x,soft=y.astype(float))
        np.testing.assert_allclose(a,b,atol=2e-8,rtol=0)
    def test_heldout_answers_cannot_change_predictions(self):
        d=load(OUT/'pvt/dataset.npz');s=d['subjects'];train=np.flatnonzero(s!=9);ev=np.flatnonzero(s==9)
        a=Nested(d,['PVT','EEG']).scope(train,ev,'invariance')
        changed={k:v.copy() for k,v in d.items()};changed['y'][ev]=1-changed['y'][ev]
        b=Nested(changed,['PVT','EEG']).scope(train,ev,'invariance')
        for name in a:np.testing.assert_array_equal(a[name],b[name])
    def test_unknown_and_near_onset_excluded(self):
        ev=[dict(session='a',subject=2,id='e',start_s=130.,end_s=131.2,duration_s=1.2,complete=True)]
        ts=np.array([120,124,126,130,142,150.]);obs=np.array([True,True,True,True,True,False])
        y,neg=label_rows(np.array(['a']*6),ts,obs,ev)
        np.testing.assert_array_equal(y,[1,1,-3,-1,0,-2]);np.testing.assert_array_equal(neg,[False,False,False,False,True,False])
    def test_alarm_one_to_one_and_min_lead(self):
        ev=[dict(session='a',subject=2,id='e',start_s=130.,end_s=131.2,duration_s=1.2,complete=True)]
        ts=np.arange(115,150.);keys=np.array(['a']*len(ts));y,neg=label_rows(keys,ts,np.ones(len(ts),bool),ev)
        d=dict(keys=keys,t=ts,y=y,negative=neg,subjects=np.full(len(ts),2));c=context(d,ev,np.arange(len(ts)))
        p=np.zeros(len(ts));p[(ts==120)|(ts==125)]=1
        m=alarms(c,p,.5,True);self.assertEqual(m['hits'],1);self.assertEqual(len(m['hit_events']),1)
        p[:]=0;p[ts==128]=1;self.assertEqual(alarms(c,p,.5)['hits'],0)
    def test_future_poison_actual_camera(self):
        roll=POC/'outputs/kss_rolling_runtime_20261209_run01';refs=read(roll/'references.json')
        for key in ('2-1','7-3','14-3'):
            ref=refs[key.split('-')[0]];cache=Cached(load(roll/'raw'/f'{key}.npz'),ref,key!=ref['key'])
            for t in (120,183,287,500):cache.verify(t)

def audit_results():
    reports={}
    required=('pvt','pvt_first120','pvt_nonlinear','pvt_expanded','pvt_expanded_tree','pvt_rich36','events','events_lead1')
    assert all((OUT/name/'results.json').exists() for name in (*required,'representation')), 'Complete all registered groups before final verification'
    for name in required:
        path=OUT/name
        if not (path/'results.json').exists():continue
        scopes=read(path/'nested_scope_audit.json');fits=read(path/'teacher_fit_audit.json')
        for r in scopes:
            a=set(r['train_people']);b=set(r['eval_people']);assert not a&b
            covered=[]
            for q in r['teacher_crossfit']:
                train=set(q['train']);recipient=set(q['recipient']);assert not train&recipient and train<=a and recipient<=a and not (train|recipient)&b
                covered.extend(q['recipient'])
            assert len(covered)==len(set(covered)) and set(covered)==a
        for r in fits:assert not set(r['training_people'])&set(r['predicted_people'])
        z=load(path/'predictions.npz');r=read(path/'results.json');checks=0
        for arm,q in r['methods'].items():
            p=z[arm+'_p'];th=z[arm+'_threshold'];assert np.isfinite(p).all() and np.isfinite(th).all()
            if not name.startswith('events'):
                pred=p>=th;m=q['all']
                assert int((pred&(z['y']==1)).sum())==m['tp'];assert int((pred&(z['y']==0)).sum())==m['fp']
                inner=z.get(arm+'_inner')
                if inner is not None:
                    for fi,u in enumerate(np.unique(z['subjects'])):
                        train=z['subjects']!=u;test=~train
                        assert np.isnan(inner[fi,test]).all() and np.isfinite(inner[fi,train]).all()
                        cut=threshold(z['y'][train],inner[fi,train]);np.testing.assert_array_equal(th[test],np.full(test.sum(),cut))
            else:
                details=q['alarms'];hits=[a for a in details if a['kind']=='hit'];assert len(hits)==q['hits']
                assert len({a['event'] for a in hits})==len(hits)
                event={e['id']:e for e in r['eligible_events']}
                assert all(r.get('minimum_lead_s',5)<=event[a['event']]['start_s']-a['t']<=10 for a in hits)
                assert sum(a['kind']=='proxy_false' for a in details)==q['false_alarms']
            checks+=1
        reports[name]=dict(arms=checks,student_scopes=len(scopes),teacher_fits=len(fits),split_disjoint=True,recount=True)
    # Preserve historical source fingerprints and verify all files of this run.
    changed=[];count=0
    for name,key in [('pvt','sources'),('events','source_hashes')]:
        a=read(OUT/name/'data_audit.json')
        for file,expected in a[key].items():
            count+=1
            if sha(file)!=expected:changed.append(file)
    assert not changed,changed
    dump(OUT/'verification.json',dict(status='passed',checked=reports,source_hashes_rechecked=count,source_changed=changed,
        independently_run_by='primary agent verification script; no independent agent review occurred',scope='checks code and arithmetic, cannot validate machine labels as human truth'))
    print(json.dumps(reports),flush=True)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Invariants)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    audit_results()
