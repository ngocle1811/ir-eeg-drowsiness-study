"""Summarize existing evidence only; never fit models or rewrite prior results."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
POC = ROOT / 'ir_eeg_poc'
paths = {
    'kss': POC / 'data/DROZY/KSS.txt',
    'kss_review': POC / 'plans/20261207_webcam_eeg_next_stage/sol_kss/KSS_REVIEW.txt',
    'features': POC / 'plans/20261203_phong_kaggle_full_v2/original/features.py',
    'normalization': POC / 'plans/20261203_phong_kaggle_full_v2/original/train.py',
    'student': POC / 'plans/20261203_phong_kaggle_full_v2/original/distill2.py',
    'export': POC / 'plans/20261205_new_people_validation/prepare_models.py',
    'pvt_results': POC / 'outputs/early_warning_recall_20261206_run03/report/final_analysis.json',
    'pvt_transition_definitions': POC / 'outputs/early_warning_recall_20261206_run03/policy/transition_review.json',
}
manifest = {key: {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for key,p in paths.items()}
kss = [list(map(int, line.split())) for line in paths['kss'].read_text().splitlines() if line.strip()]
assert len(kss) == 14 and all(len(row) == 3 for row in kss)
decreases = []
for person, row in enumerate(kss, 1):
    for i in range(2):
        if row[i] > 0 and row[i+1] > 0 and row[i+1] < row[i]:
            decreases.append(dict(person=person, from_session=i+1, to_session=i+2, before=row[i], after=row[i+1]))
assert kss[12][:2] == [6, 3]
analysis = json.loads(paths['pvt_results'].read_text(encoding='utf-8'))
groups = {key: value['pooled'] for key,value in analysis['transition_original'].items()}
counts = {key:value['n'] for key,value in groups.items()}
assert counts == dict(newly_slow=20, persistent_slow=31, recoveries=12, stable_negatives=185)
assert sum(counts.values()) == 248
assert sum(row['fn'] for row in groups.values()) == 15
assert sum(row['fp'] for row in groups.values()) == 57
feature_code = paths['features'].read_text(encoding='utf-8')
norm_code = paths['normalization'].read_text(encoding='utf-8')
student_code = paths['student'].read_text(encoding='utf-8')
export_code = paths['export'].read_text(encoding='utf-8')
assert 'def build(win_s=60.0, stride_s=30.0' in feature_code
assert 'np.nanmedian(first["X"][:3], 0)' in norm_code
assert 'P[i] = f(b["X"].mean(0)[None])[0]' in student_code
assert 'enroll-normalized window features averaged over session' in export_code
assert 'S["mar"][S["valid"]][: int(12 * 60)]' in feature_code
obj = {
    'status': 'completed_read_only_evidence_audit',
    'new_model_fits': 0,
    'independent_agents_used': 0,
    'source_files': manifest,
    'kss_decreases_between_sessions': decreases,
    'kss_zero_is_missing_not_alert': True,
    'pvt_248_groups': groups,
    'temporal_audit': {
        'nominal_window_seconds': 60,
        'nominal_stride_seconds': 30,
        'reference_first_3_valid_windows': True,
        'ideal_first_reference_window_edges': [[0,60],[30,90],[60,120]],
        'ideal_first_reference_available_at_seconds': 120,
        'reference_can_be_later_if_windows_missing': True,
        'prior_completed_reference_can_be_reused_in_later_session': True,
        'full_session_nominal_end_seconds': 600,
        'legacy_decision_uses_whole_session_means': True,
        'mouth_reference_uses_first_720_valid_samples_not_strict_60s': True,
        'whole_session_score_is_not_validated_online_performance': True,
        'kss_collected_before_task': 'DROZY paper 2016, sections 3.1 and 4.1; checked PDF page 2 visually',
    },
    'interpretation_limits': [
        'PVT transition groups are thresholded mean reaction times, not confirmed recovery from physiological sleepiness.',
        'Repeated windows are not independent people or exact event-onset labels.',
        'Session KSS does not label changing KSS at every timestamp.',
        'Machine eye-closure labels are separate from recorded human KSS and PVT responses.',
        'Existing whole-session KSS exports trained on historical people cannot score those people as held-out evaluation.',
    ],
}
(BASE/'EVIDENCE.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(status=obj['status'], counts=counts, kss_decreases=decreases, new_model_fits=0),ensure_ascii=False))
