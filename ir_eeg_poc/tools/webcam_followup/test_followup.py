"""Boundary and failure-mode tests; these do not measure real behavior accuracy."""
import sys
from pathlib import Path
import unittest
import numpy as np
from quality_sequence import region_features, summarize_windows, supported_seconds

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'webcam_pvt_capture'))
from capture_core import behavior_step,BEHAVIOR_STEPS,MODES


class FollowupTests(unittest.TestCase):
    def test_missing_observation_is_not_quiet(self):
        t=np.arange(0,9,.2);mar=np.zeros(len(t))
        windows=summarize_windows(t,mar,np.zeros(len(t),bool),8)
        self.assertEqual(len(windows),2)
        self.assertTrue(all(x['descriptor']=='unknown_observation' and x['behavior']=='unlabeled' for x in windows))

    def test_large_gap_cannot_pass_with_good_average_coverage(self):
        t=np.r_[np.arange(0,1,.2),np.arange(2,4.21,.2)]
        windows=summarize_windows(t,np.zeros(len(t)),np.ones(len(t),bool),4)
        self.assertEqual(windows[0]['descriptor'],'unknown_observation')
        self.assertGreater(windows[0]['max_gap_s'],.6)

    def test_prefix_does_not_use_future_mouth_or_validity(self):
        t=np.arange(0,30,.19);mar=.2+.1*np.sin(t)
        good=np.ones(len(t),bool);good[(t>10)&(t<12)]=False
        full=summarize_windows(t,mar,good,28)
        for i in range(1,len(t)):
            got=summarize_windows(t[:i+1],mar[:i+1],good[:i+1],28)
            self.assertEqual(got,[r for r in full if r['available_s']<=t[i]])

    def test_sustained_singing_like_shape_is_not_a_yawn_label(self):
        t=np.arange(0,24.2,.2)
        windows=summarize_windows(t,np.full(len(t),.4),np.ones(len(t),bool),24)
        self.assertEqual(len(windows),6)
        self.assertTrue(all(x['descriptor']=='sustained_open_shape' and x['behavior']=='unlabeled' for x in windows))
        self.assertTrue(all(x['end_s']-x['start_s']==4 for x in windows))

    def test_no_backward_fill_or_long_forward_fill(self):
        t=np.array([1.,3.])
        self.assertAlmostEqual(supported_seconds(t,[True,True],0,4).sum(),.6)
        self.assertAlmostEqual(supported_seconds(t,[False,True],0,4).sum(),.3)

    def test_hand_over_mouth_does_not_hide_visible_eyes(self):
        bgr=np.full((240,320,3),100,np.uint8)
        mask=np.zeros((240,320),np.uint8);mask[140:230,60:250]=255
        eye=np.array([[90,75],[100,70],[110,70],[120,75],[110,80],[100,80]],float)
        mouth=np.array([[90,175],[100,170],[110,170],[120,170],[130,170],[140,170],[150,175]]+
                       [[120,180]]*13,float)
        e=region_features(bgr,mask,eye,'eye');m=region_features(bgr,mask,mouth,'mouth')
        self.assertFalse(e['unknown']);self.assertTrue(m['unknown'])
        self.assertIn('possible_hand_overlap',m['reasons'])

    def test_glare_flag_does_not_claim_real_occlusion(self):
        bgr=np.full((240,320,3),255,np.uint8);mask=np.zeros((240,320),np.uint8)
        eye=np.array([[90,75],[100,70],[110,70],[120,75],[110,80],[100,80]],float)
        r=region_features(bgr,mask,eye,'eye')
        self.assertEqual(r['reasons'],['possible_saturated_reflection'])

    def test_prompt_boundaries_and_no_sleep_instruction(self):
        self.assertIsNone(behavior_step(-.01));self.assertIsNone(behavior_step(240))
        self.assertEqual(BEHAVIOR_STEPS[-1][1],MODES['behavior_check'])
        for i,step in enumerate(BEHAVIOR_STEPS):
            self.assertEqual(behavior_step(step[0]),step)
            self.assertEqual(behavior_step(step[1]-.001),step)
            if i:self.assertEqual(BEHAVIOR_STEPS[i-1][1],step[0])


if __name__=='__main__':unittest.main()
