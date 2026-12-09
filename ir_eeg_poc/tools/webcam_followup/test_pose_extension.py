import unittest
import numpy as np
from run_pose_extension import pose_signals,features


class HeadFeatureTests(unittest.TestCase):
    @staticmethod
    def fixture():
        t=np.arange(0,120,.05);p=np.zeros((len(t),68,2),float)
        p[:]=[100,100];p[:,36:42]=[70,70];p[:,42:48]=[130,70]
        p[:,30,0]=100+2*np.sin(t);p[:,30,1]=100+3*np.cos(t)
        return dict(source_s=t,landmarks_68=p,status_code=np.zeros(len(t),int))

    def test_same_geometry_under_pixel_translation_and_scale(self):
        raw=self.fixture();a=features(*pose_signals(raw),90)
        raw['landmarks_68']=raw['landmarks_68']*2+np.array([400,700])
        b=features(*pose_signals(raw),90)
        np.testing.assert_allclose(a,b,atol=2e-6,rtol=0)

    def test_future_landmarks_cannot_change_previous_prediction(self):
        raw=self.fixture();a=features(*pose_signals(raw),90)
        raw['landmarks_68'][raw['source_s']>=90]*=4
        b=features(*pose_signals(raw),90)
        np.testing.assert_array_equal(a,b)

    def test_insufficient_visibility_cannot_silently_become_zero_movement(self):
        raw=self.fixture();raw['status_code'][raw['source_s']>=70]=3
        with self.assertRaises(ValueError):features(*pose_signals(raw),90)


if __name__=='__main__':unittest.main()
