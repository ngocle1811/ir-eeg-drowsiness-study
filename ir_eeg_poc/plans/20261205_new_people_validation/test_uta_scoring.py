"""Small fixtures verify scoring, ties, paired uncertainty and cache integrity."""
import contextlib,csv,io,json,tempfile,unittest
from pathlib import Path
import run_uta_evaluation as run


class ScoringChecks(unittest.TestCase):
    def test_fixed_ties_and_paired_subject_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);keys=['1/0','1/5','1/10','2/0','2/5','2/10']
            probs={'M0':[.5,.8,.9,.1,.7,.2],'M1':[.5,.8,.9,.1,.7,.2],
                   'M2':[.1,.9,.9,.1,.9,.9],'M3':[.5]*6}
            with (root/'predictions_locked.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['session_key','model','p_high']);w.writeheader()
                for model,values in probs.items():
                    w.writerows(dict(session_key=k,model=model,p_high=p) for k,p in zip(keys,values))
            with contextlib.redirect_stdout(io.StringIO()):run.score(root,{'calibration':'fixture'})
            r=json.loads((root/'metrics.json').read_text())
            self.assertEqual(r['metrics']['M0']['balanced_accuracy'],.875)
            self.assertEqual(r['metrics']['M0']['confusion_low_high'],[[2,0],[1,3]])
            self.assertEqual(r['comparisons'][0]['ci95_percentage_points'],[0,0])
            self.assertEqual(r['comparisons'][1]['delta_percentage_points'],-50)
            self.assertEqual(r['comparisons'][1]['ci95_percentage_points'],[-50,-50])
            self.assertFalse(r['pristine_test_claim'])

    def test_subject_groups_are_disjoint(self):
        self.assertEqual(len(run.EVALUATION),20)
        self.assertFalse(set(run.TECHNICAL)&set(run.EVALUATION))

    def test_changed_cache_code_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'0.npz';out.write_bytes(b'fixture')
            out.with_suffix('.json').write_text(json.dumps({'code_sha256':'changed'}))
            with self.assertRaisesRegex(ValueError,'Changed extraction code'):
                run.worker((Path(tmp)/'video.mp4',out))


if __name__=='__main__':unittest.main()
