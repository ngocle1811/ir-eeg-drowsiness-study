"""Focused checks for formula, synchronization, sequence order and data leakage."""
import csv
import inspect
import json
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from common import ROOT, OUT, metrics, save_json
from sequence_features import DEST,SCFG,FEATURES,geometry,past_indices,longest_run,sha,pose,calibration,MODEL_3D,ANCHORS
from sequence_train import TRAIN,TinySequence,fit_normalizer,transform_camera,probabilities


class SequenceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache=np.load(DEST/'sequences.npz')
        cls.windows=json.loads((DEST/'windows.json').read_text())
        cls.splits=json.loads((TRAIN/'splits.json').read_text())

    def test_geometry_known_shape_and_invariance(self):
        p=np.zeros((68,2))
        p[42:48]=[[0,0],[1,-1],[3,-1],[4,0],[3,1],[1,1]]
        p[36:42]=p[42:48]+[10,0]
        p[60:68]=[[0,0],[1,-1],[2,-1],[3,-1],[4,0],[3,1],[2,1],[1,1]]
        np.testing.assert_allclose(geometry(p),[.5,.5,.5])
        angle=.4;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        np.testing.assert_allclose(geometry((p@rotation)*3+[90,65]),[.5,.5,.5])
        p[45]=p[42];self.assertIsNone(geometry(p)[0])
        p[0,0]=np.nan;self.assertEqual(geometry(p),[None,None,None])

    def test_causal_sampling_and_missing_run(self):
        ts=np.array([.023,.19,.39,.9]);targets=np.array([0,.2,.8,.9])
        np.testing.assert_array_equal(past_indices(ts,targets),[-1,1,2,3])
        self.assertGreater(.8-ts[past_indices(ts,targets)[2]],SCFG['max_frame_age_seconds'])
        self.assertEqual(longest_run([False,True,True,False,True]),2)

    def test_pose_mathematical_convention_not_real_angle_accuracy(self):
        import cv2
        camera,distortion=calibration()
        x,y,z=np.deg2rad([10,15,5])
        rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
        ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
        rz=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
        r=cv2.Rodrigues(rz@ry@rx)[0]
        projected=cv2.projectPoints(MODEL_3D,r,np.array([0.,0.,2000.]),camera,distortion)[0].reshape(-1,2)
        points=np.zeros((68,2));points[ANCHORS]=projected
        angles,error,status=pose(points,camera,distortion)
        np.testing.assert_allclose(angles,[10,15,5],atol=1e-5)
        self.assertLess(error,1e-5);self.assertEqual(status,'ok_approximate')

    def test_exported_sequence_order_missingness_and_eeg_coverage(self):
        for session in set(r['key'] for r in self.windows):
            folder=DEST/'sessions'/session
            payload=json.loads((folder/'features.json').read_text())
            rows=payload['camera'];ev=np.load(folder/'eeg_5s_vectors.npy')
            # Actual time, requested time and per-feature validity must agree.
            for r in rows:
                if r['measured_t'] is not None:self.assertLessEqual(r['measured_t'],r['t']+1e-9)
                if not r['valid_time']:self.assertTrue(all(r[k] is None for k in FEATURES))
            for m in [m for m in self.windows if m['key']==session]:
                a=m['start_s'];i=m['index'];first=int(a*5)
                part=rows[first:first+150]
                self.assertEqual(part[0]['tick'],first+1);self.assertEqual(part[-1]['t'],m['end_s'])
                expected=np.array([[r[k] if r[k] is not None else np.nan for k in FEATURES] for r in part],dtype='float32')
                np.testing.assert_allclose(self.cache['camera'][i],expected,equal_nan=True)
                valid=np.isfinite(expected)
                self.assertTrue(np.all(valid.mean(0)>=.9))
                self.assertLessEqual(max(longest_run(~valid[:,j]) for j in range(2)),5)
                blocks=payload['eeg'][int(a/5):int(a/5)+6]
                self.assertEqual(len(blocks),6);self.assertEqual(blocks[0]['start'],a)
                self.assertEqual(blocks[-1]['end'],m['end_s'])
                offset=payload['meta']['sync']['offset_s'];fs=payload['meta']['sync']['fs']
                for b in blocks:
                    self.assertTrue(b['valid'])
                    self.assertAlmostEqual(b['eeg_start_s'],b['start']+offset)
                    self.assertLessEqual(abs(b['sample_start']/fs-b['eeg_start_s']),.5/fs+1e-9)
                np.testing.assert_allclose(self.cache['eeg'][i],ev[int(a/5):int(a/5)+6].mean(0))
            selected=sorted([m for m in self.windows if m['key']==session],key=lambda m:m['start_s'])
            self.assertTrue(all(a['end_s']<=b['start_s'] for a,b in zip(selected,selected[1:])))

    def test_subject_splits_scalers_and_teacher_oof(self):
        groups=self.cache['subjects'];raw=self.cache['camera'];seen=[]
        old=json.loads((OUT/'training/splits.json').read_text())
        for s in self.splits:
            fold=s['fold'];tr,va,te=[np.array(s[k+'_indices']) for k in ['train','validation','test']]
            sets=[set(groups[ix]) for ix in [tr,va,te]]
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            for k in ['train','validation','test']:self.assertEqual(s[k+'_subjects'],old[fold][k+'_subjects'])
            seen.extend(te.tolist())
            normalizer=json.loads((TRAIN/f'normalizer_fold{fold}.json').read_text())
            mean,std=fit_normalizer(raw,tr)
            np.testing.assert_allclose(normalizer['mean'],mean);np.testing.assert_allclose(normalizer['std'],std)
            adversarial=raw.copy();adversarial[te]=1e5
            am,astd=fit_normalizer(adversarial,tr)
            np.testing.assert_array_equal(mean,am);np.testing.assert_array_equal(std,astd)
            x=transform_camera(raw,mean,std)
            self.assertEqual(x.shape,(len(raw),4,150));self.assertTrue(np.isfinite(x).all())
            np.testing.assert_array_equal(x[:,2:,:],(~np.isfinite(raw)).transpose(0,2,1))
            np.testing.assert_array_equal(x[:,:2,:][x[:,2:,:].astype(bool)],0)
            oof=json.loads((TRAIN/f'teacher_oof_fold{fold}.json').read_text());held=[]
            for r in oof:
                self.assertFalse(set(r['fit_subjects'])&set(r['heldout_subjects']))
                self.assertTrue(set(r['fit_subjects'])|set(r['heldout_subjects'])<=sets[0])
                held+=r['heldout_indices']
            self.assertEqual(sorted(held),sorted(tr.tolist()))
        self.assertEqual(sorted(seen),list(range(len(raw))))

    def test_paired_models_and_camera_only_forward(self):
        rows=list(csv.DictReader((TRAIN/'predictions.csv').open(encoding='utf-8-sig')))
        raw=self.cache['camera']
        for s in self.splits:
            fold=s['fold']
            for seed in SCFG['training_seeds']:
                pair=[torch.load(TRAIN/f'{name}_fold{fold}_seed{seed}.pt',map_location='cpu',weights_only=False) for name in ['A_seq','C_seq']]
                for k in ['initial_state_sha256','batch_order_sha256','epochs_run']:
                    self.assertEqual(pair[0][k],pair[1][k])
                a=[r['index'] for r in rows if r['fold']==str(fold) and r['seed']==str(seed) and r['model']=='A_seq']
                c=[r['index'] for r in rows if r['fold']==str(fold) and r['seed']==str(seed) and r['model']=='C_seq']
                self.assertEqual(a,c)
        saved=pair[1];m=TinySequence();m.load_state_dict(saved['state_dict'])
        camera=torch.tensor(transform_camera(raw[:4],saved['normalizer_mean'],saved['normalizer_std']))
        # Forward has exactly one camera argument. Deliberately destroy all EEG arrays.
        before=probabilities(m,camera);discarded_eeg=np.full_like(self.cache['eeg'],np.nan)
        self.assertTrue(np.isnan(discarded_eeg).all())
        after=probabilities(m,camera);np.testing.assert_array_equal(before,after)
        self.assertEqual(list(inspect.signature(TinySequence.forward).parameters),['self','camera'])

    def test_metrics_and_saved_results(self):
        rows=list(csv.DictReader((TRAIN/'predictions.csv').open(encoding='utf-8-sig')))
        for r in json.loads((TRAIN/'results.json').read_text()):
            selected=[p for p in rows if p['fold']==str(r['fold']) and p['model']==r['model'] and p['seed']==str(r['seed'])]
            m=metrics([int(p['label']) for p in selected],[int(p['prediction']) for p in selected])
            self.assertEqual(m,{k:r[k] for k in m})

    def test_viewer_preserves_camera_exports_and_includes_all_present_sessions(self):
        html=(DEST/'feature_timeline.html').read_text(encoding='utf-8')
        index=json.loads(re.search(r'<script id="index" type="application/json">(.*?)</script>',html,re.S).group(1))
        present=[s for s in json.loads((OUT/'sessions.json').read_text()) if s['eeg'] and s['video']]
        self.assertEqual({s['session'] for s in index['sessions']},{s['key'] for s in present})
        self.assertEqual(len(index['sessions']),36)
        self.assertEqual(len([s for s in index['sessions'] if s['kss']==6]),5)
        for old in (DEST/'sessions').glob('*/features.json'):
            data=json.loads((DEST/'viewer_data'/f'{old.parent.name}.js').read_text(encoding='utf-8').removeprefix('window.receiveTimelineSession(').removesuffix(');\n'))
            self.assertEqual(data['camera'],json.loads(old.read_text(encoding='utf-8'))['camera'])
            self.assertEqual(data['meta']['training_included'],True)
        self.assertNotIn('<script src=',html)
        self.assertIn("joined=false",html)

    def test_original_artifacts_and_sources_unchanged(self):
        hashes=json.loads((DEST/'original_artifact_hashes.json').read_text())
        for p,h in hashes.items():self.assertEqual(sha(ROOT/p),h,p)
        for p in (DEST/'sessions').glob('*/audit.json'):
            d=json.loads(p.read_text());s=next(s for s in json.loads((OUT/'sessions.json').read_text()) if s['key']==d['key'])
            for k,h in d['source_hashes'].items():self.assertEqual(sha(ROOT/s[k]),h)

    def test_exported_contracts_and_saved_quantized_predictions(self):
        import onnx
        dest=DEST/'deployment'
        for r in json.loads((dest/'results.json').read_text()):
            name=r['model'];onnx.checker.check_model(onnx.load(dest/f'{name}.onnx'))
            self.assertEqual(r['onnx_bytes'],(dest/f'{name}.onnx').stat().st_size)
            self.assertEqual(r['espdl_status'],'exported_and_cpu_simulated')
            self.assertEqual(r['espdl_bytes'],(dest/f'{name}.espdl').stat().st_size)
            self.assertLess(r['onnx_max_probability_abs_diff'],1e-5)
            contract=json.loads((dest/f'{name}_inference_contract.json').read_text())
            self.assertFalse(contract['requires_eeg']);self.assertFalse(contract['board_verified'])
            self.assertEqual(contract['onnx_shape'],[1,4,150]);self.assertEqual(contract['espdl_input_shape'],[1,150,4])
            self.assertEqual(r['input_float32_bytes'],1*4*150*np.dtype('float32').itemsize)
            quant=list(csv.DictReader((dest/f'{name}_int8_predictions.csv').open(encoding='utf-8-sig')))
            self.assertEqual(len(quant),len(self.splits[0]['test_indices']))
            threshold=r['threshold'];labels=[int(p['label']) for p in quant]
            pred=[float(p['int8_probability'])>=threshold for p in quant]
            self.assertEqual(metrics(labels,pred),r['int8_metrics'])
            ci=np.load(dest/'calibration_indices.npy')
            self.assertTrue(set(ci)<=set(self.splits[0]['train_indices']))


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(SequenceChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save_json(DEST/'verification.json',dict(tests_run=result.testsRun,successful=result.wasSuccessful(),
        failures=[str(x) for x in result.failures],errors=[str(x) for x in result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
