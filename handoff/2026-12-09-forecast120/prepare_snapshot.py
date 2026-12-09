"""Copy an explicit code/report allowlist to an existing Git worktree; no network."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

HANDOFF = Path("handoff/2026-12-09-forecast120")
TOOLS = ["kss_causal_prefix", "kss_stability", "kss_rolling_runtime", "kss_future_combination",
         "kss_short_eeg", "eeg_connectivity_future", "machine_event_forecast",
         "machine_event_forecast_followup", "event_label_audit", "assisted_event_review",
         "blind_event_review", "webcam_pvt_capture", "webcam_timeline", "webcam_followup"]
CODE_ROOTS = [f"ir_eeg_poc/tools/{name}" for name in TOOLS] + [
    "ir_eeg_poc/plans/20261203_phong_kaggle_full_v2/original",
    "ir_eeg_poc/plans/20261205_phong_fair_comparison_v3",
    "ir_eeg_poc/outputs/brow_mouth_eye_forecast_20261206_run01/code",
    "ir_eeg_poc/outputs/recall_ba_20261206_run02/code",
    "ir_eeg_poc/outputs/early_warning_recall_20261206_run03",
    "ir_eeg_poc/outputs/eeg_teacher_external_20261206_run04",
]
CODE_SUFFIXES = {".py", ".html", ".css", ".js", ".cjs"}
REPORTS = {
    "kss_causal_prefix_20261208_run02": ["KET_QUA_VA_HUONG_TIEP.txt", "protocol.json", "summary.json", "results.json", "verification.json"],
    "kss_stability_20261208_run03": ["KET_QUA_VA_HUONG_TIEP.txt", "protocol.json", "summary.json", "results.json", "verification.json", "runtime_and_dependencies.json"],
    "kss_rolling_runtime_20261209_run01": ["KET_QUA_VA_CACH_DUNG.md", "protocol.json", "summary.json", "results.json", "quality_specification.json", "verification.json", "runtime_smoke.json", "scheduler_verification.json"],
    "kss_future_combination_20261208_run01": ["KET_QUA_VA_HUONG_TIEP.txt", "protocol.json", "followup_protocol.json", "final_results.json", "diagnostic_controls.json", "verification.json"],
    "kss_short_eeg_20261209_run01": ["KET_QUA_VA_GIAI_PHAP.txt", "protocol.json", "summary.json", "results.json", "verification.json"],
    "eeg_connectivity_future_20261208_run04": ["KET_QUA_VA_HUONG_TIEP.txt", "protocol.json", "summary.json", "results.json", "verification.json"],
    "machine_event_forecast_20261207_run01": ["KET_QUA_VA_HUONG_TIEP.txt", "protocol.json", "results.json", "verification.json"],
    "machine_event_forecast_20261207_run02": ["KET_LUAN_ASTRA.txt", "CHAY_LAI.txt", "protocol.json", "summary.json", "final_results.json", "final_revised_results.json", "final_provenance.json", "verification.json"],
    "brow_mouth_eye_forecast_20261206_run01": ["KET_QUA_VA_HUONG_TIEP.txt", "locked_protocol.json", "results_summary.json"],
    "recall_ba_20261206_run02": ["KET_QUA_VA_HUONG_TIEP.txt", "locked_protocol.json", "followup_protocol.json"],
    "eeg_teacher_external_20261206_run04": ["report/BAO_CAO_THAY_EEG_RUN04.txt", "staged_protocol.json"],
    "phong_fair_comparison_v3_20261205": ["TONG_HOP_ASTRA.txt", "KET_QUA_CAU_NOI_PHONG.txt"],
}
PLAN_REPORTS = [
    "20261208_kss_precautionary_next_stage/CAP_NHAT_20261209.txt",
    "20261207_webcam_eeg_next_stage/sol_event/KE_HOACH_CHAM_VA_GIO_AM.txt",
    "20261207_webcam_eeg_next_stage/DU_BAO_SOM_DA_CHAY_VOI_NHAN_MAY.txt",
]
DOCS = ["README.md", "AUDIT_VA_CAU_HOI.md", "CODE_MAP.md", "PROMPT_AGENT.md", "VALIDATION.md",
        "AUDIT_COUNTS.json", "audit_available_evidence.py", "prepare_snapshot.py"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(root: Path, target: Path):
    root, target = root.resolve(), target.resolve()
    if root == target or not (target / ".git").exists():
        raise ValueError("Target must be a different, existing Git worktree")
    paths = {}
    for name in CODE_ROOTS:
        base = root / name
        if not base.is_dir():
            raise FileNotFoundError(base)
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in CODE_SUFFIXES and not any(x in p.parts for x in ("__pycache__", "venv", "node_modules")):
                # Only Python in output folders: do not copy generated media viewers/reports.
                if "/outputs/" in p.as_posix() and p.suffix != ".py":
                    continue
                relative = p.relative_to(root)
                paths[relative] = (relative, "research_code")
    for relative in [Path(".gitignore"), Path("MO_DEMO_CANH_BAO.cmd"),
                     Path("ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/kiem_ke.py"),
                     Path("ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/cham_mu/schema_nhan.json"),
                     Path("ir_eeg_poc/outputs/v3_2_pc_first_20261128/v2_ref_snapshot/code/p3_extract_eeg_psg.py"),
                     Path("ir_eeg_poc/outputs/v3_2_pc_first_20261128/v2_ref_snapshot/code/p2_metrics_and_utils.py")]:
        paths[relative] = (relative, "support_code")
    for run, names in REPORTS.items():
        for name in names:
            relative = Path("ir_eeg_poc/outputs") / run / name
            paths[relative] = (HANDOFF / "evidence" / relative, "historical_evidence")
    for name in PLAN_REPORTS:
        relative = Path("ir_eeg_poc/plans") / name
        paths[relative] = (HANDOFF / "evidence" / relative, "historical_plan")
    for name in DOCS:
        relative = HANDOFF / name
        paths[relative] = (relative, "new_handoff")

    missing = [str(p) for p in paths if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError(json.dumps(missing, ensure_ascii=False))
    rows, syntax_checked = [], 0
    for relative, (destination, role) in sorted(paths.items()):
        src, dst = root / relative, target / destination
        if not dst.resolve().is_relative_to(target):
            raise ValueError("Path leaves target worktree")
        if src.suffix == ".py":
            ast.parse(src.read_text(encoding="utf-8-sig"), filename=str(relative))
            syntax_checked += 1
        if src.stat().st_size > 5_000_000:
            raise ValueError(f"Unexpected large file: {relative}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        assert sha(src) == sha(dst)
        rows.append(dict(source=relative.as_posix(), path=destination.as_posix(), role=role,
                         bytes=dst.stat().st_size, sha256=sha(dst)))

    # Preserve byte-for-byte source hashes when Git would otherwise normalize CRLF.
    attrs = target / ".gitattributes"
    existing = attrs.read_text(encoding="utf-8") if attrs.exists() else ""
    marker = "# Forecast120 handoff: preserve copied research bytes"
    # Replace only this script's trailing attribute block on a repeated preparation.
    prefix = existing.split(marker, 1)[0].rstrip()
    rules = [marker, ".gitattributes -text", "README.md -text", f"{HANDOFF.as_posix()}/** -text", ".gitignore -text", "MO_DEMO_CANH_BAO.cmd -text"]
    rules += [f"{name}/** -text" for name in CODE_ROOTS]
    rules += ["ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/kiem_ke.py -text",
              "ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/cham_mu/schema_nhan.json -text",
              "ir_eeg_poc/outputs/v3_2_pc_first_20261128/v2_ref_snapshot/code/p3_extract_eeg_psg.py -text",
              "ir_eeg_poc/outputs/v3_2_pc_first_20261128/v2_ref_snapshot/code/p2_metrics_and_utils.py -text"]
    attrs.write_text(prefix + "\n" + "\n".join(rules) + "\n", encoding="utf-8")
    (target / "README.md").write_text(
        "# IR–EEG: bản bàn giao hướng dự báo 120 giây\n\n"
        "Nhánh này bổ sung mã nguồn hiện tại và hồ sơ để đề xuất dự báo tương lai từ camera 120 giây, "
        "kiểm chứng từng loại thầy. Chưa huấn luyện mô hình dự báo 120 giây mới.\n\n"
        "- [Đọc trước: hiện trạng, số đếm và giới hạn](handoff/2026-12-09-forecast120/README.md)\n"
        "- [Prompt giao agent lập phương hướng](handoff/2026-12-09-forecast120/PROMPT_AGENT.md)\n"
        "- [Bản đồ mã](handoff/2026-12-09-forecast120/CODE_MAP.md)\n"
        "- [Bản báo cáo bàn giao trước, ngày 07/12](handoff/2026-12-07/README.md)\n\n"
        "Video, tín hiệu gốc, cơ sở nhãn riêng và trọng số lớn không nằm trong bản này. "
        "Các kết quả được giữ riêng theo đích KSS, PVT và sự kiện mắt; không dùng thay thế lẫn nhau.\n",
        encoding="utf-8")
    for name in [".gitattributes", "README.md"]:
        p = target / name
        rows.append(dict(source=None, path=name, role="generated_index", bytes=p.stat().st_size, sha256=sha(p)))
    manifest = dict(date="2026-12-09", parent_commit="8bb7b8b190ceb8bb780916fab391f13c0f20dd13",
        copied_from="Local D:/test_cam worktree, including relevant uncommitted research code",
        scope="Explicit allowlist; no raw data, model binaries, SQLite review stores, private blind-review keys or third-party papers",
        files=rows, generated_manifest_not_self_hashed=True)
    folder = target / HANDOFF
    (folder / "SNAPSHOT_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validation = dict(status="passed", files=len(rows), copied_files=len(paths), bytes=sum(r["bytes"] for r in rows),
        python_syntax_files=syntax_checked, roles=dict(Counter(r["role"] for r in rows)),
        all_copied_hashes_match=True, raw_media_or_private_review_store_exported=False,
        new_model_training=False, historical_unit_tests_passed=56,
        snapshot_complete_synthetic_suites_passed={"machine_event_forecast": 8, "machine_event_forecast_followup": 10, "event_label_audit": 26},
        snapshot_kss_combination=dict(passed=5, unavailable_without_local_dataset=1),
        note="Syntax/hash verification of explicit snapshot plus tests documented in VALIDATION.md; not a clean-machine full experiment reproduction.")
    (folder / "SNAPSHOT_VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.target)
