import unittest
from common import *
from build_data import phong_prefix
from run_primary import matched_or

class Semantics(unittest.TestCase):
    def test_reference_must_be_complete(self):
        bag={'test':1,'edges':np.array([[0,60],[30,90],[60,120]]),'X':np.ones((3,2))}
        self.assertIsNone(phong_prefix(bag,[0],60,120,1))
        self.assertIsNotNone(phong_prefix(bag,[0],120,120,1))

    def test_prior_session_reference_is_available(self):
        bag={'test':2,'edges':np.array([[0,60],[30,90],[60,120]]),'X':np.ones((3,2))}
        np.testing.assert_array_equal(phong_prefix(bag,[0],60,120,1),[1])

    def test_future_window_does_not_change_prefix(self):
        bag={'test':1,'edges':np.array([[0,60],[30,90],[60,120],[90,150]]),'X':np.array([[1],[2],[3],[900.]])}
        a=phong_prefix(bag,[0],120,120,1);bag['X'][-1]=-900
        np.testing.assert_array_equal(a,phong_prefix(bag,[0],120,120,1))

    def test_matched_or_against_exhaustive_decisions(self):
        y=np.array([0,0,1,1,0,1,0,1]);s=np.repeat([2,3,4,5],2)
        k=np.array([.2,.8,.7,.4,.5,.9,.1,.6]);f=np.array([.1,.3,.4,.7,.8,.6,.2,.9])
        for budget in (0,.25,.5,1):
            result=matched_or(y,s,k,f,budget);best=-1
            for a in np.r_[np.unique(k),1.01]:
                for b in np.r_[np.unique(f),1.01]:
                    m=rates(y,(k>=a)|(f>=b),s)
                    if m['person_fpr']<=budget+1e-12:best=max(best,m['person_recall'])
            self.assertAlmostEqual(result['inner_recall'],best)
            self.assertLessEqual(result['inner_fpr'],budget+1e-12)

    def test_person_balancing_differs_from_pooled(self):
        y=np.array([1,1,1,1,1,0,0]);s=np.array([1,1,1,1,2,1,2]);p=np.array([1,1,1,1,0,0,0],bool)
        r=rates(y,p,s);self.assertEqual(r['person_recall'],.5);self.assertEqual(r['tp'],4)

    def test_causal_cohort_does_not_delete_positives(self):
        d=loadz(OUT/'paired_dataset.npz')
        self.assertEqual(len(d['y']),235);self.assertEqual(int(d['y'].sum()),51)
        self.assertEqual(len(np.unique(d['subjects'])),13)
        self.assertTrue(np.array_equal(d['kss_y'],[int(np.loadtxt(POC/'data/DROZY/KSS.txt',dtype=int)[int(k.split('-')[0])-1,int(k.split('-')[1])-1]>=6) for k in d['keys']]))

if __name__=='__main__':unittest.main()
