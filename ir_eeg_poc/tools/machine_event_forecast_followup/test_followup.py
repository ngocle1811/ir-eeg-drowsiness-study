import unittest
from common import *
from revised_targets import revised_target_rows
from run_experiment import causal_rank,weights
from build_features import ecg_features
from ecg_v2 import peaks_v2

class Semantics(unittest.TestCase):
    def test_history_prefix_and_future_change(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(75,3));s=np.array(['a']*75);t=np.arange(75)
        full=past_summary(x,s,t);prefix=past_summary(x[:45],s[:45],t[:45])
        np.testing.assert_array_equal(prefix,full[:45])
        x[45:]=100000
        np.testing.assert_array_equal(past_summary(x,s,t)[:45],full[:45])
    def test_history_does_not_mix_sessions(self):
        x=np.r_[np.ones((10,1))*100,np.ones((10,1))*2];s=np.array(['a']*10+['b']*10);t=np.r_[np.arange(10),np.arange(10)]
        q=past_summary(x,s,t)
        self.assertEqual(q[10,1],2);self.assertEqual(q[10,4],0)
    def test_rank_prefix(self):
        rng=np.random.default_rng(2);x=rng.normal(size=90);s=np.array(['a']*90);t=np.arange(90)
        np.testing.assert_array_equal(causal_rank(x,s,t)[:50],causal_rank(x[:50],s[:50],t[:50]))
    def test_positive_known_without_full_future(self):
        r=[dict(session='a',t_s=100,future_observed=False)]
        e=[dict(session='a',start_s=106,end_s=108,complete=True,duration_s=2)]
        y,n=revised_target_rows(r,e);self.assertEqual(y[0],1);self.assertFalse(n[0])
    def test_absence_not_negative_without_future(self):
        y,n=revised_target_rows([dict(session='a',t_s=100,future_observed=False)],[])
        self.assertEqual(y[0],-2);self.assertFalse(n[0])
    def test_ongoing_not_forecast(self):
        e=[dict(session='a',start_s=100,end_s=102,complete=True,duration_s=2)]
        y,n=revised_target_rows([dict(session='a',t_s=100,future_observed=False)],e)
        self.assertEqual(y[0],-1);self.assertFalse(n[0])
    def test_horizon_edges(self):
        e=[dict(session='a',start_s=110,end_s=112,complete=True,duration_s=2)]
        r=[dict(session='a',t_s=t,future_observed=True) for t in (99,100,110)]
        y,_=revised_target_rows(r,e);self.assertEqual(y.tolist(),[0,1,-1])
    def test_class_and_subject_weights(self):
        y=np.array([0,0,0,1,1,1,1]);s=np.array([2,2,3,2,3,3,3]);w=weights(y,s)
        self.assertAlmostEqual(w[y==0].sum(),w[y==1].sum())
        self.assertAlmostEqual(w[(y==1)&(s==2)].sum(),w[(y==1)&(s==3)].sum())
    def test_ecg_constant_unknown(self):
        x=ecg_features(np.zeros(7680));self.assertEqual(x[-1],0);self.assertTrue(np.isfinite(x).all())
    def test_ecg_v2_ignores_smaller_secondary_peaks(self):
        x=np.zeros(7680)
        for sec in range(1,60):
            x[sec*128]=-200;x[sec*128+44]=-50
        self.assertEqual(len(peaks_v2(x)),59)

if __name__=='__main__':unittest.main()
