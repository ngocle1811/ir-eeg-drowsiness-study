"""Meaningful invariants; toy timestamps test code only, no fake performance."""
import hashlib, unittest
import torch
from common import *

class PipelineChecks(unittest.TestCase):
    def test_timestamp_pairing_toy_only(self):
        ref=np.array([.5,1.5,2.5]); q=np.array([.49,1.51,2.49])
        np.testing.assert_array_equal(nearest_indices(ref,q),[0,1,2])

    def test_real_subject_split_and_oof_no_leakage(self):
        splits=json.loads((OUT/'training'/'splits.json').read_text())
        cache=np.load(OUT/'windows.npz'); subjects=cache['subjects']; all_test=[]
        for split in splits:
            sets=[]
            for part in ['train','validation','test']:
                ids=split[part+'_indices']; actual=set(map(int,subjects[ids])); declared=set(split[part+'_subjects'])
                self.assertEqual(actual,declared); sets.append(actual)
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertEqual(set.union(*sets),set(map(int,subjects)))
            all_test.extend(split['test_indices'])
            oof=json.loads((OUT/'training'/f"teacher_oof_fold{split['fold']}.json").read_text())
            for f in oof:
                fit=set(f['fit_subjects']); held=set(f['heldout_subjects'])
                self.assertFalse(fit&held); self.assertTrue((fit|held)<=sets[0]); self.assertFalse((fit|held)&(sets[1]|sets[2]))
        self.assertEqual(sorted(all_test),list(range(len(subjects))))

    def test_normalization_fits_train_only_and_AC_same_budget(self):
        cache=np.load(OUT/'windows.npz'); x=torch.tensor(cache['images'].astype('float32')/255)
        self.assertEqual(str(cache['config_sha256']),hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest())
        splits=json.loads((OUT/'training'/'splits.json').read_text())
        for split in splits:
            train=x[split['train_indices']]; mean=float(train.mean()); std=float(train.std())
            for seed in CFG['training_seeds']:
                states=[]
                for name in ['A','C']:
                    p=OUT/'training'/f"{name}_fold{split['fold']}_seed{seed}"
                    ck=torch.load(str(p)+'.pt',map_location='cpu',weights_only=False)
                    self.assertAlmostEqual(ck['mean'],mean,places=6); self.assertAlmostEqual(ck['std'],std,places=6)
                    self.assertEqual(len(json.loads(Path(str(p)+'_history.json').read_text())),CFG['epochs'])
                    states.append({k:tuple(v.shape) for k,v in ck['state_dict'].items()})
                self.assertEqual(states[0],states[1])

    def test_real_data_labels_windows_and_export(self):
        rows=json.loads((OUT/'windows.json').read_text()); sessions={r['key']:r for r in json.loads((OUT/'sessions.json').read_text())}
        for r in rows:
            self.assertTrue(sessions[r['key']]['usable']); self.assertNotEqual(r['kss'],6)
            self.assertIn(r['kss'],range(1,10)); self.assertEqual(r['label'],int(r['kss']>=7))
            self.assertAlmostEqual(r['end_s']-r['start_s'],CFG['window_seconds'])
            self.assertLessEqual(r['max_frame_distance_ms'],CFG['max_frame_distance_seconds']*1000+1e-6)
            self.assertGreaterEqual(r['eeg_start_s'],0)
        split=json.loads((OUT/'training'/'splits.json').read_text())[0]; ci=np.load(OUT/'deployment'/'calibration_indices.npy')
        self.assertTrue(set(ci)<=set(split['train_indices']))
        for r in json.loads((OUT/'deployment'/'results.json').read_text()):
            self.assertLess(r['onnx_probability_max_abs_diff'],1e-5)
            self.assertEqual(r['espdl_status'],'exported_and_cpu_simulated')
            self.assertFalse(r['unsupported_against_reviewed_table'])

if __name__=='__main__': unittest.main(verbosity=2)
