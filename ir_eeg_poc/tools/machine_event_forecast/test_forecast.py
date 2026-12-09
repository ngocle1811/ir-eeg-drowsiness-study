import unittest,tempfile
from unittest.mock import patch
from core import *
from evaluate import make_context,alarm_metrics,Experiment

def trace():
    t=np.arange(0,40,.05)
    p=np.full(len(t),.01)
    return dict(source_s=t,frame_index=np.arange(len(t))*2,status_code=np.zeros(len(t),int),
        p_closed_pair=p,p_closed_36=p.copy(),p_closed_42=p.copy(),stride=np.array(2))

def event(a=20,b=21):
    return dict(id='2-1-E001',session='2-1',subject=2,start_s=a,end_s=b,duration_s=b-a,complete=True)

class Tests(unittest.TestCase):
    def test_future_camera_does_not_change_features(self):
        tr=trace(); before=eye_features(tr,20)
        for k in ('p_closed_pair','p_closed_36','p_closed_42'):
            tr[k][tr['source_s']>=20]=.99
        np.testing.assert_array_equal(before,eye_features(tr,20))

    def test_missing_frame_rejects_history(self):
        tr=trace(); tr['status_code'][300]=2
        self.assertIsNone(eye_features(tr,20))

    def test_event_cannot_bridge_gap(self):
        tr=trace(); tr['p_closed_pair'][200:230]=.8
        self.assertEqual(len(events_from_trace('2-1',tr)),1)
        tr['frame_index'][215:]+=4
        es=events_from_trace('2-1',tr)
        self.assertEqual(len(es),2)
        self.assertTrue(all(not e['complete'] for e in es))

    def test_horizon_ongoing_and_unknown_separate(self):
        rows=[dict(session='2-1',subject=2,t_s=t,future_observed=True) for t in (9,10,19,20,21,25,32)]
        y,n=target_rows(rows,[event()])
        self.assertEqual(y.tolist(),[0,1,1,-1,-1,0,0])
        self.assertFalse(n[-2]); self.assertTrue(n[-1])
        rows[1]['future_observed']=False
        self.assertEqual(target_rows(rows,[event()])[0][1],-2)

    def test_truncated_event_is_not_negative(self):
        e=event(); e['complete']=False
        y,n=target_rows([dict(session='2-1',subject=2,t_s=15,future_observed=True)],[e])
        self.assertEqual(y[0],-2); self.assertFalse(n[0])

    def test_one_continuous_alarm_cannot_capture_every_event(self):
        rows=[dict(session='2-1',subject=2,t_s=t,future_observed=True) for t in range(40)]
        e1=event(10,11); e2=event(25,26); e2['id']='2-1-E002'
        c=make_context(rows,[e1,e2],np.arange(40))
        m=alarm_metrics(c,np.ones(40),.5)
        self.assertEqual(m['events'],2); self.assertEqual(m['hits'],1)
        self.assertEqual(m['alarm_episodes'],1)

    def test_alarm_does_not_merge_across_missing_input(self):
        rows=[dict(session='2-1',subject=2,t_s=t,future_observed=True) for t in (0,1,3,4)]
        c=make_context(rows,[],np.arange(4))
        self.assertEqual(alarm_metrics(c,np.ones(4),.5)['alarm_episodes'],2)

    def test_shuffle_excludes_receiver_and_test_people(self):
        x=Experiment.__new__(Experiment)
        x.s=np.repeat([2,3,4],3); x.t=np.tile([1,2,3],3)
        x.key=np.repeat(['2-1','3-1','4-1'],3)
        x.c=np.zeros((9,13)); x.e=np.arange(9*30).reshape(9,30)
        x.look={(str(k),int(t)):i for i,(k,t) in enumerate(zip(x.key,x.t))}
        x.shuffle_audit=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'shuffle_mappings').mkdir()
            with patch('evaluate.RUN',root):
                x.features(np.arange(6,9),'camera_eeg_no_fz_shuffled',np.arange(6),'check')
            with np.load(root/'shuffle_mappings/check.npz') as z:
                self.assertTrue((x.s[z['donor']]!=4).all())
                np.testing.assert_array_equal(x.t[z['receiver']],x.t[z['donor']])
        before=x.features(np.arange(9),'camera_eeg_no_fz',np.arange(6),'unused')
        x.e[:,:6]=99999
        np.testing.assert_array_equal(before,x.features(np.arange(9),'camera_eeg_no_fz',np.arange(6),'unused'))

if __name__=='__main__':
    unittest.main(verbosity=2)
