"""Check timestamp and missing-observation failure modes, not accuracy."""
import unittest
import numpy as np
from behavior_visual_audit import past_indices
from analyze_behavior_followup import prepare_regions, eye_ratio, risk_intervals


class BehaviorDiagnosticsTests(unittest.TestCase):
    def test_no_future_frame_or_stale_carry_across_gap(self):
        ts=np.array([-.01,.03,.11,.31,.9])
        idx,good=past_indices(ts,np.array([0.,.1,.2,.5,.91]))
        self.assertEqual(idx.tolist(),[0,1,2,3,4])
        self.assertEqual(good.tolist(),[True,True,True,False,True])

    def test_no_initial_frame_backward_fill(self):
        ids,good=past_indices(np.array([.3,.4]),np.array([.1,.2,.31]))
        self.assertEqual(good.tolist(),[False,False,True])

    def test_geometry_uses_display_side_and_real_mouth_corners(self):
        p=np.zeros((478,2))
        from analyze_behavior_followup import EYE_A,EYE_B
        p[EYE_A]=[200,50];p[EYE_B]=[80,50];p[61]=[100,100];p[291]=[180,100]
        r=prepare_regions(p)
        self.assertLess(r['image_left_eye'][:,0].mean(),r['image_right_eye'][:,0].mean())
        self.assertEqual(np.linalg.norm(r['mouth'][0]-r['mouth'][6]),80)

    def test_eye_ratio_degenerate_is_missing(self):
        self.assertIsNone(eye_ratio(np.zeros((6,2))))

    def test_hand_ranges_do_not_merge_across_recording_gap(self):
        rows=[dict(t=t,frame_index=i,regions={'mouth':{'reasons':['possible_hand_overlap']}}) for i,t in enumerate([.1,.3,1.1,1.3])]
        result=risk_intervals(rows,'mouth')
        self.assertEqual([x['sample_count'] for x in result],[2,2])


if __name__=='__main__':unittest.main()
