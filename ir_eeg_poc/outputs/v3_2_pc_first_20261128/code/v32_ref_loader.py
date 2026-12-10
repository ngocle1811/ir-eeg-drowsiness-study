"""Self-contained read-only reference loader & hard Person 1 guard for Plan v3.2.
Snapshots read-only v2.1 manifests/metrics directly from git ref 'release/v2-p6-final-lock'
into outputs/v3_2_pc_first_20261128/v2_ref_snapshot/ so v3.2 works regardless of checked-out git branch,
without modifying git HEAD or any v2.1 files.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
REPO_ROOT = ROOT.parent
DROZY_DIR = ROOT / "data" / "DROZY"
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
V2_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
V2_SNAP = OUT_V3 / "v2_ref_snapshot"
V2_GIT_REF = "release/v2-p6-final-lock"

DEV_SUBJECTS = tuple(range(2, 15))
HOLDOUT_SUBJECT = 1

V2_TRACKED_FILES = [
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/sample_manifest_v2.csv",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/split_manifest_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/contract_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/p1_human_qc_audit.csv",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/p1_qc_by_session.csv",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p2_camera/m2b_technical_alarms.csv",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p2_camera/camera_m1a_predictions_v2.csv",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p2_camera/camera_results_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p3_eeg_teacher/p3_results_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p4_distill/p4_results_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p6_final/final_lock_v2.json",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/code/p2_metrics_and_utils.py",
    "ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/code/p3_extract_eeg_psg.py",
]


class Person1AccessBlockedError(RuntimeError):
    """Raised whenever v3.2 development code attempts to access Person 1 DROZY data."""


def parse_subject_from_key(key: str) -> int:
    m = re.match(r"^(\d+)-(\d+)$", str(key).strip())
    if not m:
        raise ValueError(f"Invalid DROZY session key: {key!r}")
    return int(m.group(1))


def assert_subject_allowed(subject: int, allow_person1_p6: bool = False) -> None:
    subject = int(subject)
    if subject == HOLDOUT_SUBJECT:
        raise Person1AccessBlockedError("BLOCKED: Person 1 DROZY data is strictly forbidden in v3.2 development.")
    if subject not in DEV_SUBJECTS:
        raise ValueError(f"Unknown DROZY subject ID: {subject}")


def assert_key_allowed(key: str, allow_person1_p6: bool = False) -> int:
    subj = parse_subject_from_key(key)
    assert_subject_allowed(subj, allow_person1_p6=allow_person1_p6)
    return subj


def guarded_video_path(key: str, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    p = DROZY_DIR / "videos_i8" / f"{key}.mp4"
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {p}")
    return p


def load_kss_dev_only() -> dict:
    lines = (DROZY_DIR / "KSS.txt").read_text(encoding="utf-8").strip().splitlines()
    out = {}
    for subj_idx, line in enumerate(lines, start=1):
        if subj_idx == HOLDOUT_SUBJECT:
            continue
        vals = [int(x) for x in line.strip().split()]
        for sess_idx, val in enumerate(vals, start=1):
            out[f"{subj_idx}-{sess_idx}"] = val
    return out


def ensure_v2_ref_file(rel_under_v2: str) -> Path:
    """Return local path to a v2.1 reference file; if not checked out in working tree,
    materialize read-only copy from git ref release/v2-p6-final-lock into v2_ref_snapshot/.
    """
    direct = V2_DIR / rel_under_v2
    if direct.exists():
        return direct
    snap_path = V2_SNAP / rel_under_v2
    if not snap_path.exists():
        git_rel = f"ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/{rel_under_v2.replace(chr(92), '/')}"
        data = subprocess.check_output(["git", "show", f"{V2_GIT_REF}:{git_rel}"], cwd=str(REPO_ROOT))
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_bytes(data)
    return snap_path


def materialize_all_v2_refs() -> Path:
    for git_rel in V2_TRACKED_FILES:
        rel = git_rel.split("fullface_eeg_distill_v2_20261126_run01/", 1)[1]
        ensure_v2_ref_file(rel)
    return V2_SNAP


if __name__ == "__main__":
    snap = materialize_all_v2_refs()
    print(f"Materialized read-only v2.1 references from {V2_GIT_REF} -> {snap}")
