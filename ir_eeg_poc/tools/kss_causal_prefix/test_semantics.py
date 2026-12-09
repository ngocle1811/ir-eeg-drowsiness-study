"""Availability tests with explicitly synthetic in-memory timing, not study labels."""
import unittest
import numpy as np
from build_data import prefix,loadz,OUT,series,window

class TimingTests(unittest.TestCase):
    def setUp(self):
        probe=loadz(OUT/'probe_1-1.npz');n=2160
        self.raw={k:np.repeat(probe[k][0:1],n,axis=0) for k in ('pts','box','face','mar_pfld')}
        self.raw['t']=np.arange(n)/12

    def test_exact_720th_sample_is_required(self):
        self.assertFalse(prefix(self.raw,719/12)['available'])
        self.assertTrue(prefix(self.raw,60)['available'])
        self.assertEqual(prefix(self.raw,60)['mouth_ready_s'],719/12)

    def test_invalid_samples_delay_reference(self):
        self.raw['face'][:800]=False
        self.assertFalse(prefix(self.raw,120)['available'])
        f=prefix(self.raw,180)
        self.assertTrue(f['available']);self.assertEqual(f['mouth_ready_s'],1519/12)

    def test_reference_uses_first720_valid_not_first60_seconds(self):
        self.raw['face'][:360]=False
        f=prefix(self.raw,120)
        self.assertTrue(f['available']);self.assertEqual(f['mouth_ready_s'],1079/12)

    def test_future_mouth_changes_do_not_rewrite_reference(self):
        before=prefix(self.raw,120)
        self.raw['mar_pfld'][1440:]=9999;self.raw['pts'][1440:]=9999
        after=prefix(self.raw,120)
        np.testing.assert_array_equal(before['X'],after['X'])
        self.assertEqual(before['mouth_base'],after['mouth_base'])

    def test_no_valid_face_cannot_emit_a_feature_vector(self):
        self.raw['face'][:]=False
        self.assertFalse(prefix(self.raw,180)['available'])

    def test_empty_window_is_unavailable(self):
        self.assertIsNone(window(series(self.raw,60),90,120,.1))

if __name__=='__main__':unittest.main()
