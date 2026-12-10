"""Build a reviewable publication tree from a fixed commit and explicit sources."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

BASE='7933c91d643432b68812e28debac077253e3d4da'
HERE=Path('handoff/2026-12-10-massoz-completed')
OLD=Path('handoff/2026-12-10-research-review')
PREP=Path('ir_eeg_poc/outputs/massoz_forecast120_20261210_run01')
RUN=PREP/'execution_v1'
DIAG=Path('ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01')
AUDIT=Path('ir_eeg_poc/outputs/massoz_precomparison_audit_20261210_run01')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def build(root,stage):
    if stage.exists():raise ValueError('Use a new empty destination; do not overwrite a published tree')
    if not stage.is_relative_to(root/'tmp'):raise ValueError('Stage must be inside the workspace tmp directory')
    stage.parent.mkdir(parents=True,exist_ok=True)
    archive=stage.with_suffix('.zip')
    subprocess.run(['git','-C',str(root),'archive','--format=zip','--output',str(archive),BASE],check=True)
    stage.mkdir()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (stage/name).resolve().is_relative_to(stage):raise ValueError('Unsafe archive path')
        z.extractall(stage)
    original_manifest=read(stage/OLD/'MANIFEST.json')
    selected=set()
    changes=[]
    def copy(rel):
        src=root/rel;dst=stage/rel
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        selected.add(Path(rel).as_posix())
    for src in (root/HERE).rglob('*'):
        if src.is_file() and '__pycache__' not in src.parts and src.name not in {'PUBLISH_RECEIPT.json','VALIDATION.json','MANIFEST.json'}:
            copy(src.relative_to(root))
    for folder in [root/PREP,root/RUN]:
        for src in folder.iterdir():
            if src.is_file() and (src.suffix in {'.py','.json','.csv','.md'} or src.name in {'comparison.png','comparison.pdf'}):
                copy(src.relative_to(root))
    for person in range(2,15):
        for arm in ('CAM36','GEOMETRIC','AUTHORSEQ'):copy(RUN/'folds'/f'{arm}_{person}.json')
    for name in ['common217_reaction_audit_v2.csv','all217_camera_prefix_checks.csv','learning/design.json','per_session_auc.csv']:
        copy(DIAG/name)
    copy(Path('ir_eeg_poc/outputs/forecast120_label_rescue_20261209_run02/dien_bien_bon_phien.png'))
    for name in ['A_common_predictions.csv','A_threshold_audit.csv','A_metrics.csv','A_by_person.csv',
                 'C_manifests.json','C_feasibility.csv','B_raw_verification.json','final_verification.json']:
        copy(AUDIT/name)
    historical=stage/HERE/'historical'
    historical.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(stage/OLD/'MANIFEST.json',historical/'MANIFEST_7933c91.json')
    shutil.copyfile(stage/OLD/'SNAPSHOT_STATUS.json',historical/'SNAPSHOT_STATUS_7933c91.json')
    selected.update((p.relative_to(stage).as_posix() for p in historical.iterdir() if p.is_file()))

    report=stage/RUN/'report.py'
    old_hash=sha(report)
    shutil.copyfile(report,historical/'report_before_completion_guard.py')
    selected.add((HERE/'historical/report_before_completion_guard.py').as_posix())
    content=report.read_text(encoding='utf-8-sig')
    needle='def main():\n'
    if content.count(needle)!=1:raise ValueError('Unexpected report source')
    content=content.replace(needle,needle+'    from completion_guard import require_complete\n    require_complete(ROOT)\n',1)
    report.write_text(content,encoding='utf-8')
    shutil.copyfile(root/HERE/'completion_guard.py',stage/RUN/'completion_guard.py')
    selected.add((RUN/'completion_guard.py').as_posix())
    changes.append(dict(path=(RUN/'report.py').as_posix(),before_sha256=old_hash,after_sha256=sha(report),
        original=(HERE/'historical/report_before_completion_guard.py').as_posix(),
        meaning='Publication-only completion gate. Training code/protocol and historical generated results unchanged.'))

    def historical_notice(rel,link):
        path=stage/rel
        if not path.exists():return
        backup=historical/'original_docs'/rel
        backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,backup)
        before=sha(path)
        text=path.read_text(encoding='utf-8-sig')
        notice=f'> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành]({link}). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.\n\n'
        path.write_text(notice+text,encoding='utf-8')
        selected.update([Path(rel).as_posix(),backup.relative_to(stage).as_posix()])
        changes.append(dict(path=Path(rel).as_posix(),before_sha256=before,after_sha256=sha(path),
            original=backup.relative_to(stage).as_posix(),meaning='Visible historical notice; original text retained below it'))
    for name in ['README.md','METHODS_RESULTS.md','CODE_EVIDENCE_MAP.md','REPRODUCIBILITY.md','PROMPT_AGENT.md']:
        historical_notice(OLD/name,'../2026-12-10-massoz-completed/README.md')
    for name in ['TRANG_THAI_SO_SANH.md','VIET_QUYEN_TRUOC.md']:
        historical_notice(PREP/name,'execution_v1/BAO_CAO_SO_SANH.md')
    for name in ['BAO_CAO_BO_SUNG.md','MASSOZ_DA_DOC.md','PHUONG_AN_SO_SANH.md']:
        historical_notice(AUDIT/name,'../massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md')
    historical_notice(Path('ir_eeg_poc/README.md'),'../handoff/2026-12-10-massoz-completed/README.md')
    root_readme='''# IR–EEG: kết quả hoàn tất và bổ sung phản biện

Đọc [bản cập nhật 10/12/2026](handoff/2026-12-10-massoz-completed/README.md) và [báo cáo bổ sung](handoff/2026-12-10-massoz-completed/BAO_CAO_BO_SUNG.md).

- [Kết quả ba nhánh dựa trên Massoz](ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md): đã hoàn tất 13 người, 215 khoảng.
- [Prompt đánh giá có nên khôi phục bộ đọc mí](handoff/2026-12-10-massoz-completed/PROMPT_AGENT.md).
- [Cách tự tính lại kết quả từ bảng dự báo](handoff/2026-12-10-massoz-completed/EVIDENCE_SCOPE.md).
- [Bàn giao phương pháp trước đó](handoff/2026-12-10-research-review/README.md), giữ để truy lịch sử.

Phép so là nghiên cứu thăm dò trên người đã dùng phát triển nhiều lần. Chưa phải tái hiện nguyên bản Massoz hoặc xác nhận báo trước buồn ngủ ở người mới. Đích phản ứng chậm PVT, điểm tự báo KSS, sự kiện mắt và ngủ sinh lý phải được phân biệt.

Bản xuất có mã, giao thức, báo cáo và điểm dự báo để kiểm các chỉ số; không có video, ảnh khuôn mặt, EEG, trọng số hay toàn bộ dữ liệu cần để học lại từ đầu.
'''
    (stage/'README.md').write_text(root_readme,encoding='utf-8');selected.add('README.md')
    captured=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    status=dict(captured_at=captured,timezone='Asia/Bangkok',reviewed_parent_commit=BASE,
        massoz=dict(training_completion_present=True,final_results_present=True,state='completed',
            completed_people=13,arms=3,eligible_samples=215,
            actual_result_files=['analysis.json','results.csv'],
            meaning='Completed historical training. This update only exports, documents and rechecks saved predictions.'),
        new_training=False,ul_dd='Unchanged plan; no independent evaluation claimed')
    dump(stage/OLD/'SNAPSHOT_STATUS.json',status);selected.add((OLD/'SNAPSHOT_STATUS.json').as_posix())
    dump(stage/HERE/'PUBLICATION_AMENDMENTS.json',dict(parent_commit=BASE,captured_at=captured,changes=changes,
        original_experiment_artifact_hashes='Apply to the original run; report.py original retained in historical/',
        no_training_code_or_labels_changed=True))
    selected.add((HERE/'PUBLICATION_AMENDMENTS.json').as_posix())
    all_names={r['path'] for r in original_manifest['files']}|selected
    attrs=stage/'.gitattributes'
    old_attrs=attrs.read_text(encoding='utf-8') if attrs.exists() else ''
    attrs.write_text(old_attrs+'\n# Completed Massoz publication: preserve exact bytes\n'+
        '\n'.join(json.dumps(name)+' -text' for name in sorted(all_names-selected.intersection({'.gitattributes'})))+
        '\n'+HERE.as_posix()+'/** -text\n',encoding='utf-8')
    all_names.add('.gitattributes')
    rows=[]
    original_rows={r['path']:r for r in original_manifest['files']}
    for name in sorted(all_names):
        path=stage/name
        if not path.is_file():raise FileNotFoundError(path)
        row=dict(path=name,sha256=sha(path),bytes=path.stat().st_size,
                 role='completed_result_or_review_evidence' if name in selected else 'prior_review_snapshot')
        if name in original_rows:row['previous_snapshot_sha256']=original_rows[name]['sha256']
        rows.append(row)
    old_manifest=dict(original_manifest,files=rows,captured_at=captured,
        updated_from_commit=BASE,previous_manifest=(HERE/'historical/MANIFEST_7933c91.json').as_posix())
    dump(stage/OLD/'MANIFEST.json',old_manifest)
    rows.append(dict(path=(OLD/'MANIFEST.json').as_posix(),sha256=sha(stage/OLD/'MANIFEST.json'),
                     bytes=(stage/OLD/'MANIFEST.json').stat().st_size,role='updated_legacy_manifest'))
    dump(stage/HERE/'MANIFEST.json',dict(parent_commit=BASE,captured_at=captured,files=rows,
        excluded_from_hashes=['this manifest','VALIDATION.json','PUBLISH_RECEIPT.json'],
        scope='Previous explicit publication manifest plus this update; other inherited files remain from parent commit'))
    print(json.dumps(dict(stage=str(stage),files=len(rows),bytes=sum(r['bytes'] for r in rows),
                         changes=len(changes)),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--stage',required=True,type=Path)
    a=p.parse_args();build(a.root.resolve(),a.stage.resolve())
