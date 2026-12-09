"""Exposure inventory and contract tests; never claims external model accuracy."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

from run_frozen import check_contract

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent
paths = [
    OUT/'uta_temporal_20261120_run01/video_manifest.json',
    OUT/'new_people_validation_20261205/uta_gpu_results_review_20261206/evaluation/metrics.json',
    OUT/'camera_eeg_target_study_20261125_run01/holdout_history_audit.md']
temporal = json.loads(paths[0].read_text(encoding='utf-8-sig'))
external = json.loads(paths[1].read_text(encoding='utf-8-sig'))
history = paths[2].read_text(encoding='utf-8-sig')
assert 'Không được gọi Người 1' in history
report = dict(status='audit_complete_external_evaluation_pending_matching_data',
              drozy={'participants_seen_in_project':list(range(1,15)), 'original248_training_people':list(range(2,15)),
                     'person1_pristine_holdout':False},
              uta={'cached_temporal_people':sorted({int(x['subject']) for x in temporal['records']}),
                   'latest_evaluated_people':external['evaluated_subjects'],
                   'technical_people':[17,31,45], 'label':'Whole-video categories0/5/10',
                   'timed_pvt_labels_available_in_these_artifacts':False,
                   'compatible_with_frozen_future_pvt_endpoint':False},
              remaining_need='Independent participants, causal camera feature extraction, synchronized completed PVT responses; or a separately defined onset-labelled study.',
              source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
# Technical fixtures contain timing only, no model scores or claimed human observations.
meta=dict(dataset_id='CONTRACT_TEST_ONLY', endpoint='mean_completed_future_pvt_rt_ms_ge450',
          reference='observed_first60s_not_assumed_alert', history_seconds=60,
          feature_contract='run02_context40_v1',participant_exposure_audit='synthetic timing fixture, not a human evaluation')
data=dict(sample_ids=np.array(['technical_fixture']), subjects=np.array(['technical_only']),
          history_end_s=np.array([120.]),label_start_s=np.array([150.]),label_end_s=np.array([180.]),
          reference_end_s=np.array([60.]),valid=np.array([True]))
model={'horizon_s':30}
check_contract(meta,data,model)
checks=[]
for name,change in [
    ('wrong_horizon',lambda m,d:d.update(history_end_s=np.array([140.]))),
    ('future_reference',lambda m,d:d.update(reference_end_s=np.array([150.]))),
    ('wrong_label_endpoint',lambda m,d:m.update(endpoint='UTA_video_0_vs_5_10')),
    ('exposed_training_dataset',lambda m,d:m.update(dataset_id='DROZY')),
    ('answer_duration',lambda m,d:d.update(label_end_s=np.array([210.]))),
    ('missing_timing',lambda m,d:d.update(history_end_s=np.array([np.nan])))]:
    m,d=copy.deepcopy(meta),copy.deepcopy(data)
    change(m,d)
    try:
        check_contract(m,d,model)
    except ValueError:
        checks.append(name)
    else:
        raise AssertionError('Invalid fixture accepted: '+name)
report['technical_contract_checks_passed']=checks
report['real_external_predictions_scored']=0
(HERE/'data_availability_and_contract_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
