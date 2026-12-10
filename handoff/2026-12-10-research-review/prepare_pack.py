"""Build a review snapshot from an explicit publication policy; never train or push."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path('handoff/2026-12-10-research-review')
BASE = 'b81b244431e19bcab7d873d021897e9fcfd9ea3d'
CODE_EXT = {'.py', '.js', '.cjs', '.html', '.css', '.cmd', '.ps1', '.sh'}
DOC_EXT = {'.md', '.txt'}
SKIP_PARTS = {'__pycache__', 'node_modules', 'site-packages', 'vendor', 'upstream',
              'sources', 'public_sources', 'chi_dieu_phoi', 'models', 'raw', 'crops',
              'frames', 'execution_logs', 'cham_mu', 'assisted_review'}
PLAN_JSON = {'run_config.json', 'kernel-metadata.json', 'protocol_draft.json',
             'source_manifest.json', 'VALIDATION.json', 'DATAFIX_TESTS.json',
             'PACKAGE_CHECK.json', 'INPUT_CONTRACT.json', 'REFERENCE_AUDIT.json',
             'SPLIT_MANIFEST.json', 'review_manifest.json', 'source_evidence.json',
             'collection_protocol.json', 'locked_recipe.json', 'summary.json',
             'EVIDENCE.json', 'KSS_EVIDENCE.json', 'decision_3_7_days.json',
             'public_source_snapshot.json'}
SKIP_NAMES = {'UL_DD_ACCESS_REQUEST_DRAFT.txt', 'NHAP_THU_XIN_POTSDAM.txt',
              'video_inventory_paths.txt', 'massoz_article.txt', 'kaggle.json'}
RUNS = '''
fullface_eeg_distill_v2_20261126_run01
v3_2_pc_first_20261128
mrl96_kaggle_first_20261129
dynamic_teacher_audit_20261202_run01
phong_v2_validation_20261203
phong_full_v2_validation_20261203
phong_v3_comparison_20261204
phong_fair_comparison_v3_20261205
new_people_validation_20261205
brow_mouth_eye_forecast_20261206_run01
recall_ba_20261206_run02
early_warning_recall_20261206_run03
eeg_teacher_external_20261206_run04
kss_causal_prefix_20261208_run02
kss_stability_20261208_run03
kss_future_combination_20261208_run01
kss_short_eeg_20261209_run01
kss_rolling_runtime_20261209_run01
eeg_connectivity_future_20261208_run04
machine_event_forecast_20261207_run01
machine_event_forecast_20261207_run02
forecast120_research_20261209_run01
forecast120_label_rescue_20261209_run02
forecast36_diagnosis_20261210_run01
phong_long_context_20261209_side01
massoz_precomparison_audit_20261210_run01
massoz_forecast120_20261210_run01
'''.split()
JSON_NAMES = set('''
summary.json results.json final_results.json final_revised_results.json metrics.json
protocol.json locked_protocol.json followup_protocol.json staged_protocol.json freeze_protocol.json
quality_specification.json verification.json final_verification.json results_summary.json
all_results_summary.json runtime_and_dependencies.json runtime_smoke.json scheduler_verification.json
data_audit.json statistical_supplement.json nested_scope_audit.json teacher_fit_audit.json
scope_audit.json helper_fit_audit.json registered_arms.json uncertainty_protocol.json
supplement_protocol.json eeg_history_protocol.json eeg_history_preparation.json
causal_feature_checks.json feature_checks.json duration_audit.json paired_comparisons.json
historical_anchors.json fit_audit.json teacher_scope_audit.json final_analysis.json
code_and_runtime_manifest.json source_hashes.json completion.json code_at_registration.json
preflight.json preflight_amendment.json coverage.json comparisons.json run_identity.json
protocol_locked.json comparison_counts.json human_duration_audit.json alarm_gap_sensitivity.json
delegation_status.json final_provenance.json port_verification.json preparation_verification.json
published_sequence_audit.json rt_identity_check.json rt_identity_all_ids.json
development_session_mapping.json download_manifest.json artifact_hashes.json
audit_protocol.json A_verification.json B_raw_verification.json massoz_source_version.json
massoz_local_code_hashes.json scope.json references.json data_checks.json raw_frame_checks.json
machine_input_review.json training_completion.json resume_progress.json verification_results.json
'''.split())
CSV_NAMES = set('''
all_comparisons.csv all_paired_differences.csv all_uncertainty.csv BANG_CAN_CU.csv
BANG_KET_QUA.csv results.csv paired_differences.csv uncertainty.csv learning_results.csv
threshold_policy.csv alpha_selection.csv matched_cohort_comparisons.csv matched_cohort_metrics.csv
past_pvt_reconstruction.csv people_and_labels.csv replay_against_historical.csv
teacher_guidance_diagnostics.csv within_session_diagnostics.csv alarm_gap_comparisons.csv
A_metrics.csv A_by_person.csv B_raw_summary.csv C_feasibility.csv
'''.split())
FIGURES = {
    'forecast36_diagnosis_20261210_run01/teacher_effect.png',
    'forecast36_diagnosis_20261210_run01/learning_curve.png',
    'forecast120_label_rescue_20261209_run02/ket_qua_tong_hop.png',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def excluded(path):
    return any(p in SKIP_PARTS or p.startswith('.') for p in path.parts) or path.name in SKIP_NAMES


def walk(folder):
    for current, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_PARTS and not d.startswith('.')]
        for name in sorted(files):
            p = Path(current) / name
            if name not in SKIP_NAMES:
                yield p


def prepare(root, target):
    root, target = root.resolve(), target.resolve()
    if root == target or not (target / '.git').is_file():
        raise ValueError('Use a different, existing Git worktree')
    head = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
    if head != BASE:
        raise ValueError('Snapshot target must still be at the documented base commit')
    selected = {}
    def add(rel, role):
        rel = Path(rel)
        if not (root / rel).is_file():
            raise FileNotFoundError(rel)
        selected[rel.as_posix()] = role

    listed = subprocess.check_output(['git', '-C', str(root), 'ls-files',
                                    '--others', '--exclude-standard', '-z']).decode().split('\0')
    listed += subprocess.check_output(['git', '-C', str(root), 'diff',
                                     '--name-only', 'HEAD', '-z']).decode().split('\0')
    for name in filter(None, listed):
        rel = Path(name)
        if excluded(rel):
            continue
        if name.startswith('ir_eeg_poc/tools/') and rel.suffix in CODE_EXT | DOC_EXT:
            add(rel, 'research_code' if rel.suffix in CODE_EXT else 'method_document')
        elif name.startswith('ir_eeg_poc/plans/'):
            if rel.suffix in CODE_EXT | DOC_EXT or rel.name in PLAN_JSON:
                add(rel, 'research_code' if rel.suffix in CODE_EXT else 'historical_plan')
        elif len(rel.parts) == 1 and (rel.name.startswith('PLAN_') or
                rel.name.startswith('MO_') or rel.name == 'HUONG_DAN_DUYET_VIDEO_IR.md'):
            if rel.suffix in CODE_EXT | DOC_EXT:
                add(rel, 'support_document')

    for run in RUNS:
        folder = root / 'ir_eeg_poc/outputs' / run
        if not folder.exists():
            raise FileNotFoundError(folder)
        for src in walk(folder):
            rel = src.relative_to(root)
            short = src.relative_to(folder)
            if src.suffix == '.py':
                add(rel, 'research_code')
            elif src.name in JSON_NAMES or src.name in CSV_NAMES or (
                    src.name.startswith('fold_') and src.name.endswith('_audit.json')):
                add(rel, 'saved_result_or_protocol')
            elif src.suffix == '.md' or (src.suffix == '.txt' and any(
                    src.name.startswith(x) for x in ('BAO_CAO', 'KET_QUA', 'KET_LUAN',
                    'TONG_HOP', 'FINAL_REPORT', 'CHAY_LAI'))):
                add(rel, 'historical_report')
            elif f'{run}/{short.as_posix()}' in FIGURES:
                add(rel, 'aggregate_chart')

    add('ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/cham_mu/schema_nhan.json', 'public_label_schema')
    for src in sorted((root / HERE).iterdir()):
        if src.suffix in {'.md', '.py'} and src.name != 'ROOT_README.md':
            add(src.relative_to(root), 'review_handoff')
    rows = []
    for name, role in sorted(selected.items()):
        src, dst = root / name, target / name
        if not dst.resolve().is_relative_to(target):
            raise ValueError(name)
        data = src.read_bytes()
        source_sha256 = sha(data)
        transformation = None
        if src.suffix == '.py' and data.startswith((b'\xff\xfe', b'\xfe\xff')):
            data = data.decode('utf-16').encode('utf-8')
            transformation = 'UTF-16 source decoded and saved as UTF-8; code text unchanged'
        if len(data) > 5_000_000:
            raise ValueError(f'File exceeds 5 MB review limit: {name}')
        if src.suffix == '.py':
            ast.parse(data.decode('utf-8-sig'), filename=name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        rows.append(dict(path=name, source=name, role=role, bytes=len(data), sha256=sha(data),
                         source_sha256=source_sha256, transformation=transformation))

    attrs = target / '.gitattributes'
    marker = '# Research review 2026-12-10: preserve snapshot bytes'
    old = attrs.read_text(encoding='utf-8') if attrs.exists() else ''
    prefix = old.split(marker, 1)[0].rstrip()
    rules = [json.dumps(name) + ' -text' for name in sorted(selected)]
    rules += ['.gitattributes -text', '.gitignore -text', 'README.md -text', f'{HERE.as_posix()}/** -text']
    attrs.write_text(prefix + '\n' + marker + '\n' + '\n'.join(rules) + '\n', encoding='utf-8')
    ignore = (root / '.gitignore').read_text(encoding='utf-8')
    ignore += '\n# Local credentials, review stores and temporary exports\n.env\n.env.*\n*.pem\n*.key\n*.sqlite\n*.sqlite3\n*.db\ntmp/\ntmp_kss_audit_*/\n.validation*/\n'
    (target / '.gitignore').write_text(ignore, encoding='utf-8')
    template = root / HERE / 'ROOT_README.md'
    (target / 'README.md').write_bytes((template if template.exists() else root / 'README.md').read_bytes())
    massoz = target / 'ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1'
    progress = json.loads((massoz / 'resume_progress.json').read_text(encoding='utf-8-sig')) if (massoz / 'resume_progress.json').exists() else None
    captured = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    status = dict(captured_at=captured, timezone='Asia/Bangkok', base_commit=BASE,
        massoz=dict(training_completion_present=(massoz / 'training_completion.json').exists(),
                    saved_progress=progress, final_results_present=(massoz / 'results.json').exists(),
                    meaning='Historical snapshot only; this packaging task did not run or monitor training.'),
        ul_dd='Plan only: method selection and independent evaluation not completed.',
        research_execution_in_this_task=False)
    (target / HERE / 'SNAPSHOT_STATUS.json').write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for name in ['.gitattributes', '.gitignore', 'README.md', (HERE / 'SNAPSHOT_STATUS.json').as_posix()]:
        data = (target / name).read_bytes()
        rows.append(dict(path=name, source=None, role='generated_index', bytes=len(data), sha256=sha(data)))
    manifest = dict(captured_at=captured, base_commit=BASE,
        scope='Explicit research source/report allowlist; inherited files remain from base commit.',
        exclusions=['raw video/images/signals', 'dataset arrays and trained weights',
                    'review databases, individual annotation exports and blind-review keys',
                    'third-party full text and downloaded source trees', 'credentials and temporary environments'],
        files=rows, self_and_validation_reports_not_hashed=True)
    (target / HERE / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(files=len(rows), bytes=sum(r['bytes'] for r in rows),
                         captured_at=captured, massoz=status['massoz']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--target', required=True, type=Path)
    args = p.parse_args()
    prepare(args.root, args.target)
