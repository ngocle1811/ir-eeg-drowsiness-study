"""Keep clip preparation and review writes from replacing each other."""
from pathlib import Path

import pandas as pd
from filelock import FileLock


def review_lock(directory: Path):
    return FileLock(str(directory / ".review.lock"), timeout=15)


def require_unreviewed(directory: Path):
    for path in directory.glob("pack_*.csv"):
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        if "human_review_status" not in frame:
            continue
        annotated = [
            column for column in frame
            if column != "human_review_status"
            and (column.startswith("human_") or column.startswith("rater_")
                 or column.endswith("_s") and column.startswith(
                     ("eye_long_", "head_nod_", "yawn_or_talk_", "unknown_or_"))
                 or column in ("glasses_visible", "lighting_condition"))
        ]
        if (frame["human_review_status"] != "PENDING_HUMAN_REVIEW").any() or (
            annotated and frame[annotated].ne("").any().any()
        ):
            raise RuntimeError(f"Đã có nhãn trong {path.name}. Dừng tạo lại gói để giữ nhãn.")
