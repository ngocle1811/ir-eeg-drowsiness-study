"""Behavioral safeguards and independent recounts; no claim of independent reviewer."""
from base import *
from prepare_events import make_labels
from run_events import context
from event_metrics import alarms
from run_auxiliary import Auxiliary
import unittest

class Behavior(unittest.TestCase):
    def event_fixture(self):
        t=np.arange(120,181,dtype=float);d=dict(keys=np.array(['2-1']*len(t)),t=t,subjects=np.full(len(t),2))
        e=[dict(id='event',session='2-1',subject=2,start_s=150.,end_s=152.,duration_s=2.,complete=True)]
        d['y']=make_labels(d,e,{'2-1':[(0,180)]},5,10);d['negative']=d['y']==0
        return d,e
    def test_unknown_and_ongoing_not_negative(self):
        d,e=self.event_fixture()
        for t,value in [(141,1),(149,-3),(150,-1),(165,0),(170,-2)]:
            self.assertEqual(d['y'][np.flatnonzero(d['t']==t)[0]],value)
    def test_one_to_one_and_real_alarm_start(self):
        d,e=self.event_fixture();c=context(d,e,np.arange(len(d['t'])),5,10)
        p=np.zeros(len(d['t']));p[np.isin(d['t'],[141,145])]=1
        self.assertEqual(alarms(c,p,.5)['hits'],1)
        p[(d['t']>=130)&(d['t']<=145)]=1
        self.assertEqual(alarms(c,p,.5)['hits'],0)
    def test_human_ongoing_exclusion(self):
        d,e=self.event_fixture()
        e.append(dict(id='prior',session='2-1',subject=2,start_s=135.,end_s=144.,duration_s=9.,complete=True))
        c=context(d,e,np.arange(len(d['t'])),5,10,True)
        self.assertNotIn('event',[r['id'] for r in c['events']])
        self.assertFalse(c['negative'].any())
    def test_auxiliary_heldout_label_poison(self):
        rng=np.random.default_rng(10);s=np.repeat([2,4,6,7],8)
        d=dict(X=rng.normal(size=(32,10)),y=np.tile([0,1],16),subjects=s)
        tr=np.flatnonzero(s!=7);ev=np.flatnonzero(s==7)
        a=Auxiliary(d);b=Auxiliary(d)
        h=dict(X=rng.normal(size=(32,10)),y=np.tile([0,1],16),subjects=s)
        a.h={k:{j:v.copy() for j,v in h.items()} for k in a.h}
        b.h={k:{j:v.copy() for j,v in h.items()} for k in b.h}
        for v in b.h.values():
            v['y'][v['subjects']==7]=1-v['y'][v['subjects']==7];v['X'][v['subjects']==7]=1e6
        first=a.scope(tr,ev,'test');second=b.scope(tr,ev,'poison')
        for arm in first:np.testing.assert_array_equal(first[arm],second[arm])

def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Behavior))
    assert result.wasSuccessful()
    checked=[];sources={}
    inv=read(OUT/'annotation_inventory.json');sources.update(inv['source_hashes'])
    sources.update(read(OUT/'recent_blink_mapping.json')['source_hashes'])
    for group in ['human','events','events_cameraonly']:
        p=OUT/group/'feature_audit.json'
        if p.exists():sources.update(read(p)['source_hashes'])
    changed=[p for p,h in sources.items() if sha(Path(p))!=h]
    assert not changed,changed
    for path in sorted((OUT/'human').glob('*/predictions.npz'))+sorted(OUT.glob('auxiliary_*/predictions.npz')):
        pred=load(path);res=read(path.parent/'results.json')['methods']
        for a,m in res.items():
            if a+'_p' not in pred:continue
            p=pred[a+'_p'];cut=pred[a+'_threshold'];assert np.isfinite(p).all() and np.isfinite(cut).all()
            q=metric(pred['y'],p,p>=cut,pred['subjects'])
            for k in ['n','tp','fp','tn','fn']:assert q[k]==m['all'][k],(path,a,k)
        if path.parent.parent.name=='human':
            assert (pred['t']+int(path.parent.name.split('lead')[1])<=pred['target_start']+1e-9).all()
        checked.append(str(path.parent.relative_to(OUT)))
    for group in ['events','events_cameraonly']:
        base=OUT/group
        for path in sorted(base.glob('*/predictions.npz')):
            pred=load(path);name=path.parent.name;res=read(path.parent/'results.json')
            proto=read(base/f'{name}_protocol.json');d=load(base/'features.npz');d.update(load(base/f'{name}_labels.npz'))
            events=read(base/proto.get('reference_event_file','hybrid_events.json' if proto['human_augmented'] else 'machine_events.json'))
            ids=np.arange(len(d['t']));c=context(d,events,ids,proto['lead'],proto['horizon'])
            h=context(d,read(base/proto.get('human_event_file','human_events.json')),ids,proto['lead'],proto['horizon'],True)
            assert {e['id'] for e in h['events']}=={e['id'] for e in res['eligible_known_human_events']}
            for a,m in res['methods'].items():
                arm,b=a.rsplit('_b',1);p=pred[arm+'_p'];cut=pred[arm+f'_threshold_b{b}']
                assert np.isfinite(p).all() and np.isfinite(cut).all()
                q=alarms(c,p-cut,0);hm=alarms(h,p-cut,0)
                for k in ['hits','events','false_alarms']:assert q[k]==m['reference'][k],(group,name,a,k)
                for k in ['hits','events']:assert hm[k]==m['human_known_positive'][k],(group,name,a,k)
            checked.append(group+'/'+name)
    for p in OUT.glob('**/nested_scope_audit.json'):
        for r in read(p):
            assert not set(r['train_people'])&set(r['eval_people'])
            for a in r['teacher_crossfit']:assert not set(a['train'])&set(a['recipient'])
    for p in OUT.glob('auxiliary_*/scope_audit.json'):
        for r in read(p):assert not set(r['train_people'])&set(r['eval_people'])
    for p in OUT.glob('auxiliary_*/helper_fit_audit.json'):
        for r in read(p):assert set(r['human_training_people'])<=set(r['allowed'])
    sensitivity=read(OUT/'sensitivity/results.json')
    sensitivity_checked=0
    for name,v in sensitivity.items():
        for arm,m in v['methods'].items():
            a=load(OUT/'sensitivity'/f'{name}_{arm}.npz')
            assert np.isfinite(a['p']).all() and np.isfinite(a['threshold']).all()
            q=metric(a['y'],a['p'],a['p']>=a['threshold'],a['subjects'])
            for k in ['n','tp','fp','tn','fn']:assert q[k]==m[k]
            sensitivity_checked+=1
    recent=read(OUT/'recent_blink_mapping.json')['mapped']
    assert len(recent)==30 and len({e['id'] for e in recent})==30
    for e in recent:
        times=np.loadtxt(POC/'data/DROZY/timestamps'/f"{e['session']}.txt",usecols=(-1,),dtype=np.int64)/1000
        assert e['start_s']==times[e['source_start_frame']]
        assert e['end_s']==times[e['source_end_frame']]
        assert e['coverage_status']=='pending' and e['boundary_status']=='approximate'
    causal=Features()
    source_features=load(OUT/'events_cameraonly/features.npz')
    for key in np.unique(source_features['keys']):
        ts=source_features['t'][source_features['keys']==key]
        for t in np.unique(ts[[0,len(ts)//2,-1]]):causal.verify(str(key),float(t))
    dump(OUT/'final_causal_checks.json',causal.audit)
    dump(OUT/'verification.json',dict(status='passed',behavioral_tests=result.testsRun,groups_recounted=checked,
        source_hashes_rechecked=len(sources),source_changed=changed,
        sensitivity_methods_recounted=sensitivity_checked,recent_frame_mappings_rechecked=len(recent),
        final_causal_checks=len(causal.audit),
        independent_reviewer=False,limitation='Checks program behavior, provenance, person separation and arithmetic. Does not turn weak/machine labels into confirmed truth.'))
    print('VERIFIED',len(checked),'groups;',len(sources),'sources unchanged',flush=True)
if __name__=='__main__':main()
