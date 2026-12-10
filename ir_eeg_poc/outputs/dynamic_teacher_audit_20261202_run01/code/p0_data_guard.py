"""Hard data-loader guard blocking Person 1 raw DROZY data during P0-P5 (Plan v2.1 Section 2.1).
Person 1 may ONLY be opened in P6 when BOTH:
  1) allow_person1_p6=True is explicitly passed, AND
  2) p6_final/final_lock_v2.json already exists on disk.
"""
from pathlib import Path
import re

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DROZY_DIR = ROOT / "data" / "DROZY"
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
OUT_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
FINAL_LOCK_PATH = OUT_DIR / "p6_final" / "final_lock_v2.json"

DEV_SUBJECTS = tuple(range(2, 15))
HOLDOUT_SUBJECT = 1


class Person1AccessBlockedError(RuntimeError):
    """Raised whenever code attempts to access Person 1 raw data before P6 lock."""


def parse_subject_from_key(key: str) -> int:
    m = re.match(r"^(\d+)-(\d+)$", str(key).strip())
    if not m:
        raise ValueError(f"Invalid DROZY session key: {key!r}")
    return int(m.group(1))


def assert_subject_allowed(subject: int, allow_person1_p6: bool = False) -> None:
    subject = int(subject)
    if subject == HOLDOUT_SUBJECT:
        if not allow_person1_p6:
            raise Person1AccessBlockedError(
                "BLOCKED: Attempted to read Person 1 raw data during P0-P5 without P6 unlock flag."
            )
        if not FINAL_LOCK_PATH.exists():
            raise Person1AccessBlockedError(
                f"BLOCKED: P6 unlock requested for Person 1, but lock file does not exist: {FINAL_LOCK_PATH}"
            )
    elif subject not in DEV_SUBJECTS:
        raise ValueError(f"Unknown DROZY subject ID: {subject}")


def assert_key_allowed(key: str, allow_person1_p6: bool = False) -> int:
    subj = parse_subject_from_key(key)
    assert_subject_allowed(subj, allow_person1_p6=allow_person1_p6)
    return subj


def guarded_drozy_path(subdir: str, filename: str, allow_person1_p6: bool = False) -> Path:
    """Return path inside DROZY/<subdir>/<filename> after blocking Person 1 unless unlocked in P6."""
    stem = Path(filename).stem
    # Handle files like '1-1.mp4', '1-2.edf', '1-3.csv', '1-1-s2.txt', '1-1-s3.txt'
    m = re.match(r"^(\d+)-\d+", stem)
    if m:
        assert_subject_allowed(int(m.group(1)), allow_person1_p6=allow_person1_p6)
    elif subdir == "annotations-manual" and re.match(r"^(\d+)$", stem):
        assert_subject_allowed(int(stem), allow_person1_p6=allow_person1_p6)
    path = DROZY_DIR / subdir / filename
    if not path.exists():
        raise FileNotFoundError(f"DROZY file not found: {path}")
    return path


def guarded_video_path(key: str, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    return guarded_drozy_path("videos_i8", f"{key}.mp4", allow_person1_p6=allow_person1_p6)


def guarded_timestamp_path(key: str, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    return guarded_drozy_path("timestamps", f"{key}.txt", allow_person1_p6=allow_person1_p6)


def guarded_edf_path(key: str, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    return guarded_drozy_path("psg", f"{key}.edf", allow_person1_p6=allow_person1_p6)


def guarded_pvt_path(key: str, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    return guarded_drozy_path("pvt-rt", f"{key}.csv", allow_person1_p6=allow_person1_p6)


def guarded_auto_annot_path(key: str, dim: int = 2, allow_person1_p6: bool = False) -> Path:
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    return guarded_drozy_path("annotations-auto", f"{key}-s{dim}.txt", allow_person1_p6=allow_person1_p6)


def load_kss_dev_only() -> dict:
    """Read DROZY KSS.txt and strip Person 1 immediately at load time."""
    lines = (DROZY_DIR / "KSS.txt").read_text(encoding="utf-8").strip().splitlines()
    out = {}
    for subj_idx, line in enumerate(lines, start=1):
        if subj_idx == HOLDOUT_SUBJECT:
            continue
        vals = [int(x) for x in line.strip().split()]
        for sess_idx, val in enumerate(vals, start=1):
            out[f"{subj_idx}-{sess_idx}"] = val
    return out


def self_test_guard() -> dict:
    """Verify guard blocks Person 1 under both default and fake P6 flag before lock."""
    blocked_default = False
    try:
        guarded_video_path("1-1", allow_person1_p6=False)
    except Person1AccessBlockedError:
        blocked_default = True

    blocked_without_lock = False
    if not FINAL_LOCK_PATH.exists():
        try:
            guarded_edf_path("1-2", allow_person1_p6=True)
        except Person1AccessBlockedError:
            blocked_without_lock = True
    else:
        blocked_without_lock = True

    dev_ok = guarded_timestamp_path("2-1", allow_person1_p6=False).exists()
    kss_dev = load_kss_dev_only()
    no_p1_kss = all(not k.startswith("1-") for k in kss_dev.keys())

    assert blocked_default, "Guard failed to block Person 1 by default!"
    assert blocked_without_lock, "Guard failed to block Person 1 without lock file!"
    assert dev_ok, "Guard blocked valid dev subject 2!"
    assert no_p1_kss, "KSS loader leaked Person 1!"
    return {
        "blocked_person1_default": blocked_default,
        "blocked_person1_without_lock": blocked_without_lock,
        "dev_subject2_allowed": dev_ok,
        "kss_dev_excludes_person1": no_p1_kss,
    }


if __name__ == "__main__":
    print(self_test_guard())
