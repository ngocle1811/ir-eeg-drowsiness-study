"""One parameter-free same-session EEG/EOG reference transform. No model fitting."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parent, HERE.parent.parent
CACHE = OUT / 'fullface_eeg_distill_v2_20261126_run01/p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz'
MANIFEST = OUT / 'v3_2_pc_first_20261128/v2_ref_snapshot/sample_manifest_v2.csv'

def load(path):
    z = np.load(path, allow_pickle=False)
    data = dict(z)
    z.close()
    return data

def decomposition(x, people):
    mu = x.mean(0)
    total = np.square(x - mu).sum(0)
    between = sum((people == s).sum() * np.square(x[people == s].mean(0) - mu) for s in np.unique(people))
    return dict(mean_feature_between_person_fraction=float(np.mean(between / total)),
                sum_between_person_fraction=float(between.sum() / total.sum()))

def main():
    past = load(ROOT / 'eeg_audit/aligned_past.npz')
    future = load(ROOT / 'future_aux/targets.npz')
    z = np.load(CACHE, allow_pickle=False)
    fc_ids = z['fc_sample_ids'].tolist()
    eeg, eog = z['fc_eeg_m0'], z['fc_eog_m0']
    z.close()
    manifest = {r['sample_id']: r for r in csv.DictReader(MANIFEST.read_text(encoding='utf-8-sig').splitlines())}
    for k in ('sample_ids', 'subjects', 'keys', 't', 'y'):
        np.testing.assert_array_equal(past[k], future[k])
    indices, reference_ids = [], []
    for key, t in zip(past['keys'], past['t']):
        sample_id = f'M1a_forecast_{key}_m060_120'
        row = manifest[sample_id]
        assert row['key'] == key and row['task'] == 'M1a_forecast'
        assert float(row['input_start_s']) == 30 and float(row['input_end_s']) == 60 <= t
        assert row['eligible_joint_eeg_mode0'] == 'True' and row['eligible_joint_psg_mode0'] == 'True'
        indices.append(fc_ids.index(sample_id))
        reference_ids.append(sample_id)
    ref_eeg, ref_eog = eeg[indices, 6:30].astype(float), eog[indices].astype(float)
    assert ref_eeg.shape == (248, 24) and ref_eog.shape == (248, 17)
    assert np.isfinite(ref_eeg).all() and np.isfinite(ref_eog).all()
    values = {k: past[k] for k in ('sample_ids', 'subjects', 'keys', 't', 'y', 'outer_fold')}
    values.update(reference_ids=np.array(reference_ids), reference_fc_index=np.array(indices),
                  reference_start_s=np.full(248, 30), reference_end_s=np.full(248, 60),
                  reference_eeg24=ref_eeg, reference_eog17=ref_eog,
                  past_eeg24_delta=past['EEG_no_fz_unipolar_log_power_24'].astype(float) - ref_eeg,
                  past_eog17_delta=past['EOG'].astype(float) - ref_eog,
                  future_eeg24_delta=future['future_eeg24'].astype(float) - ref_eeg,
                  future_eog17_delta=future['future_eog17'].astype(float) - ref_eog,
                  future_target_mask=future['future_target_mask'])
    for key in ('future_eeg24_delta', 'future_eog17_delta'):
        np.testing.assert_array_equal(np.isfinite(values[key]).all(1), future['future_target_mask'])
    mask = future['future_target_mask']
    diagnostic = {name: decomposition(x, s) for name, x, s in [
        ('past_absolute', past['EEG_no_fz_unipolar_log_power_24'].astype(float), past['subjects']),
        ('past_reference_delta', values['past_eeg24_delta'], past['subjects']),
        ('future_absolute', future['future_eeg24'][mask].astype(float), past['subjects'][mask]),
        ('future_reference_delta', values['future_eeg24_delta'][mask], past['subjects'][mask])]}
    path = HERE / 'prepared_inputs.npz'
    if path.exists():
        raise FileExistsError('Do not overwrite prepared inputs')
    np.savez_compressed(path, **values)
    files = [Path(__file__), HERE / 'protocol.json', CACHE, MANIFEST,
             ROOT / 'eeg_audit/aligned_past.npz', ROOT / 'future_aux/targets.npz', path]
    report = dict(status='passed_no_model_fit', rows=248, sessions=len(set(past['keys'])),
                  future_rows=243, reference_interval_camera_seconds=[30, 60],
                  reference_not_assumed_alert=True, reference_end_le_all_prediction_cutoffs=True,
                  prediction_time_camera_inputs_unchanged=True, between_person_diagnostics=diagnostic,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (HERE / 'preparation_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
