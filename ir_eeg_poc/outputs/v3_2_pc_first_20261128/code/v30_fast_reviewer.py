"""Local reviewer for the camera-only v3.3 review packs."""
import argparse
import os
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from v30_review_storage import review_lock

ROOT = Path(__file__).resolve().parents[3]
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
V30_DIR = ROOT / "outputs" / "v3_2_pc_first_20261128" / "v30_human_review_and_landmarks"
WEB_MEDIA = V30_DIR / "web_media"

app = FastAPI(title="V3-0 Fast IR Video Reviewer")


def atomic_write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def clean_str(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def load_pack_a() -> list[dict]:
    df = pd.read_csv(V30_DIR / "pack_a_p1_review_sheet.csv", encoding="utf-8-sig")
    items = []
    for _, r in df.iterrows():
        cid = clean_str(r["item_id"])
        clean_name = Path(clean_str(r["clean_mp4_rel"])).name
        over_name = Path(clean_str(r["diagnostic_overlay_mp4_rel"])).name
        items.append({
            "id": cid,
            "session": clean_str(r["session"]),
            "subject": int(r["subject"]),
            "category": clean_str(r["category"]),
            "review_split": clean_str(r["review_split"]),
            "center_s": float(r["center_s"]),
            "clean_url": f"/media/pack_a_p1_clips/clean/{clean_name}",
            "overlay_url": f"/media/pack_a_p1_clips/overlay/{over_name}",
            "status": clean_str(r["human_review_status"]) or "PENDING_HUMAN_REVIEW",
            "landmark_quality": clean_str(r["human_landmark_quality"]),
            "mouth_label": clean_str(r["human_mouth_yawn_or_talk"]),
            "glasses": clean_str(r["human_glasses_or_occlusion"]),
            "notes": clean_str(r["human_notes"]),
        })
    return items


def load_pack_b_head() -> list[dict]:
    df = pd.read_csv(V30_DIR / "pack_b_head_nod_clusters.csv", encoding="utf-8-sig")
    items = []
    for _, r in df.iterrows():
        items.append({
            "id": clean_str(r["cluster_id"]),
            "session": clean_str(r["session"]),
            "subject": int(r["subject"]),
            "kss_raw": int(r["kss_raw"]),
            "member_event_ids": clean_str(r["member_event_ids"]),
            "n_merged_alarms": int(r["n_merged_alarms"]),
            "start_s": float(r["start_s"]),
            "end_s": float(r["end_s"]),
            "total_span_s": float(r["total_span_s"]),
            "max_peak_drop_iod": float(r["max_peak_drop_iod"]),
            "any_rebound_3s": bool(r["any_rebound_3s"]),
            "overlap_eye_long_ids": clean_str(r["overlap_eye_long_ids"]),
            "clean_url": f"/media/{clean_str(r['clean_web_mp4_rel']).replace('web_media/', '')}",
            "overlay_url": f"/media/{clean_str(r['overlay_web_mp4_rel']).replace('web_media/', '')}",
            "timeline_url": f"/v30asset/{clean_str(r['timeline_png_rel'])}",
            "status": clean_str(r["human_review_status"]) or "PENDING_HUMAN_REVIEW",
            "label": clean_str(r["human_label"]),
            "notes": clean_str(r["human_notes"]),
        })
    return items


def load_pack_b_eye() -> list[dict]:
    df = pd.read_csv(V30_DIR / "pack_b_eye_priority.csv", encoding="utf-8-sig")
    items = []
    for _, r in df.iterrows():
        cid = clean_str(r["clip_id"])
        sess = clean_str(r["session"])
        items.append({
            "id": cid,
            "session": sess,
            "subject": int(r["subject"]),
            "mining_tag": clean_str(r["mining_tag"]),
            "n_model_events": int(r["n_model_events"]),
            "n_model_long_ge800ms": int(r["n_model_long_ge800ms"]),
            "max_model_closed_s": float(r["max_model_closed_s"]),
            "clean_url": f"/media/{clean_str(r['clean_web_mp4_rel']).replace('web_media/', '')}",
            "overlay_url": f"/media/{clean_str(r['overlay_web_mp4_rel']).replace('web_media/', '')}",
            "timeline_url": f"/eye_timeline/{cid}_{sess}_timeline.png",
            "status": clean_str(r["human_review_status"]) or "PENDING_HUMAN_REVIEW",
            "verdict": clean_str(r["human_eye_verdict"]),
            "true_long": clean_str(r["human_true_long_closure"]),
            "notes": clean_str(r["human_notes"]),
        })
    return items


def load_pack_c(rater: str = "A") -> list[dict]:
    rater = "B" if str(rater).upper() == "B" else "A"
    df = pd.read_csv(V30_DIR / f"pack_c_rater_{rater}_blind.csv", encoding="utf-8-sig")
    items = []
    for _, r in df.iterrows():
        cid = clean_str(r["blind_clip_id"])
        mp4_name = Path(clean_str(r["clip_mp4_rel"])).name
        items.append({
            "id": cid,
            "rater": rater,
            "duration_s": float(r["duration_s"]),
            "blind_url": f"/media/pack_c_continuous_2min/blind_clips/{mp4_name}",
            "status": clean_str(r["human_review_status"]) or "PENDING_HUMAN_REVIEW",
            "eye_events": clean_str(r["eye_long_events_start_end_s"]),
            "head_events": clean_str(r["head_nod_events_start_end_s"]),
            "yawn_talk_events": clean_str(r["yawn_or_talk_events_start_end_s"]),
            "unknown_intervals": clean_str(r["unknown_or_occluded_intervals_s"]),
            "glasses": clean_str(r["glasses_visible"]),
            "lighting": clean_str(r["lighting_condition"]),
            "notes": clean_str(r["rater_notes"]),
        })
    return items


class SavePackA(BaseModel):
    id: str
    landmark_quality: str
    mouth_label: str = ""
    glasses: str = ""
    notes: str = ""


class SavePackBHead(BaseModel):
    id: str
    label: str
    notes: str = ""


class SavePackBEye(BaseModel):
    id: str
    verdict: str
    notes: str = ""


class SavePackC(BaseModel):
    id: str
    rater: str = "A"
    no_observations: bool = False
    eye_events: str = ""
    head_events: str = ""
    yawn_talk_events: str = ""
    unknown_intervals: str = ""
    glasses: str = ""
    lighting: str = ""
    notes: str = ""


def check_choice(value: str, allowed: tuple[str, ...]):
    if value not in allowed:
        raise HTTPException(422, "Hãy chọn một nhãn có trong danh sách.")


def validate_intervals(value: str, duration: Decimal, label: str,
                       minimum: Decimal = Decimal("0")):
    if not value.strip():
        return ""
    parts = value.split(";")
    for part in parts:
        match = re.fullmatch(r"\s*(\d+(?:\.\d{1,3})?)\s*-\s*(\d+(?:\.\d{1,3})?)\s*", part)
        if not match:
            raise HTTPException(422, f"{label}: mốc thời gian không hợp lệ.")
        start, end = map(Decimal, match.groups())
        if not (0 <= start < end <= duration) or end - start < minimum:
            raise HTTPException(422, f"{label}: kiểm tra mốc đầu, mốc cuối và thời lượng.")
    return "; ".join(part.strip() for part in parts)


@app.get("/api/state")
def api_state(rater: str = "A"):
    with review_lock(V30_DIR):
        pa = load_pack_a()
        pb_h = load_pack_b_head()
        pb_e = load_pack_b_eye()
        pc = load_pack_c(rater=rater)
    diagnostics_open = bool(pc) and all(item["status"] == "REVIEWED" for item in pc)
    return {
        "pack_a": pa if diagnostics_open else [],
        "pack_b_head": pb_h if diagnostics_open else [],
        "pack_b_eye": pb_e if diagnostics_open else [],
        "pack_c": pc,
        "progress": {
            "pack_a": [sum(1 for x in pa if x["status"] == "REVIEWED"), len(pa)],
            "pack_b_head": [sum(1 for x in pb_h if x["status"] == "REVIEWED"), len(pb_h)],
            "pack_b_eye": [sum(1 for x in pb_e if x["status"] == "REVIEWED"), len(pb_e)],
            "pack_c": [sum(1 for x in pc if x["status"] == "REVIEWED"), len(pc)],
        },
    }


@app.post("/api/save/pack_a")
def api_save_pack_a(body: SavePackA):
    check_choice(body.landmark_quality, ("good", "slight_drift", "bad_or_no_face", "unclear"))
    check_choice(body.mouth_label, ("", "yawn", "talk_or_smile", "normal_or_other", "unclear"))
    with review_lock(V30_DIR):
        path = V30_DIR / "pack_a_p1_review_sheet.csv"
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        m = df["item_id"] == body.id
        if not m.any():
            raise HTTPException(404, f"Unknown Pack A id: {body.id}")
        if df.loc[m, "category"].iloc[0] == "yawn_high_mar" and not body.mouth_label:
            raise HTTPException(422, "Hãy chọn thêm nhãn cho miệng. Nếu bị che, chọn Không rõ.")
        df.loc[m, "human_review_status"] = "REVIEWED"
        df.loc[m, "human_landmark_quality"] = body.landmark_quality
        df.loc[m, "human_mouth_yawn_or_talk"] = body.mouth_label
        df.loc[m, "human_glasses_or_occlusion"] = body.glasses
        df.loc[m, "human_notes"] = body.notes
        atomic_write_csv(df, path)
    return {"ok": True, "id": body.id}


@app.post("/api/save/pack_b_head")
def api_save_pack_b_head(body: SavePackBHead):
    check_choice(body.label, ("nod_motion", "lookdown_or_posture", "unclear_or_occluded"))
    with review_lock(V30_DIR):
        path = V30_DIR / "pack_b_head_nod_clusters.csv"
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        match = df["cluster_id"] == body.id
        if not match.any():
            raise HTTPException(404, "Không tìm thấy clip đầu.")
        # A cluster can contain multiple alarms. One clip verdict does not label each alarm.
        df.loc[match, "human_review_status"] = "REVIEWED"
        df.loc[match, "human_label"] = body.label
        df.loc[match, "human_notes"] = body.notes
        atomic_write_csv(df, path)
    return {"ok": True, "id": body.id}


@app.post("/api/save/pack_b_eye")
def api_save_pack_b_eye(body: SavePackBEye):
    long_state = {
        "true_long_closure": "True",
        "short_blink_only": "False",
        "false_positive_open_or_squint": "False",
        "unclear_or_occluded": "unknown",
    }
    check_choice(body.verdict, tuple(long_state))
    with review_lock(V30_DIR):
        path = V30_DIR / "pack_b_eye_priority.csv"
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        m = df["clip_id"] == body.id
        if not m.any():
            raise HTTPException(404, f"Unknown Eye clip id: {body.id}")
        df.loc[m, "human_review_status"] = "REVIEWED"
        df.loc[m, "human_eye_verdict"] = body.verdict
        df.loc[m, "human_true_long_closure"] = long_state[body.verdict]
        df.loc[m, "human_notes"] = body.notes
        atomic_write_csv(df, path)
    return {"ok": True, "id": body.id}


@app.post("/api/save/pack_c")
def api_save_pack_c(body: SavePackC):
    check_choice(body.rater, ("A", "B"))
    rater = body.rater
    with review_lock(V30_DIR):
        path = V30_DIR / f"pack_c_rater_{rater}_blind.csv"
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        m = df["blind_clip_id"] == body.id
        if not m.any():
            raise HTTPException(404, f"Unknown Pack C id: {body.id}")
        duration = Decimal(df.loc[m, "duration_s"].iloc[0])
        fields = {
            "eye_long_events_start_end_s": validate_intervals(
                body.eye_events, duration, "Nhắm mắt dài", Decimal("1.2")),
            "head_nod_events_start_end_s": validate_intervals(body.head_events, duration, "Đầu gục"),
            "yawn_or_talk_events_start_end_s": validate_intervals(
                body.yawn_talk_events, duration, "Hoạt động miệng"),
            "unknown_or_occluded_intervals_s": validate_intervals(
                body.unknown_intervals, duration, "Đoạn không nhìn rõ"),
        }
        if body.no_observations == any(fields.values()):
            raise HTTPException(422, "Hãy ghi ít nhất một đoạn hoặc chọn rõ không có sự kiện.")
        df.loc[m, "human_review_status"] = "REVIEWED"
        for column, value in fields.items():
            df.loc[m, column] = value
        df.loc[m, "glasses_visible"] = body.glasses
        df.loc[m, "lighting_condition"] = body.lighting
        df.loc[m, "rater_notes"] = body.notes
        atomic_write_csv(df, path)
    return {"ok": True, "id": body.id, "rater": rater}


@app.get("/api/summary")
def api_summary(rater: str = "A"):
    """Report progress only. Machine results are reserved for later evaluation."""
    with review_lock(V30_DIR):
        pa = load_pack_a()
        pb_h = load_pack_b_head()
        pb_e = load_pack_b_eye()
        pc = load_pack_c(rater=rater)

    def count_by(rows, key):
        out = {}
        for r in rows:
            if r["status"] == "REVIEWED":
                v = r.get(key) or "(empty)"
                out[v] = out.get(v, 0) + 1
        return out

    pc_done = sum(1 for x in pc if x["status"] == "REVIEWED")
    return {
        "pack_a": {"done": sum(1 for x in pa if x["status"] == "REVIEWED"), "total": len(pa), "landmark_counts": count_by(pa, "landmark_quality"), "mouth_counts": count_by(pa, "mouth_label")},
        "pack_b_head": {"done": sum(1 for x in pb_h if x["status"] == "REVIEWED"), "total": len(pb_h), "label_counts": count_by(pb_h, "label")},
        "pack_b_eye": {"done": sum(1 for x in pb_e if x["status"] == "REVIEWED"), "total": len(pb_e), "verdict_counts": count_by(pb_e, "verdict")},
        "pack_c": {
            "done": pc_done, "total": len(pc),
        },
    }


@app.get("/media/{rel_path:path}")
def serve_media(rel_path: str):
    full = (WEB_MEDIA / rel_path).resolve()
    if not full.is_relative_to(WEB_MEDIA.resolve()) or not full.is_file():
        raise HTTPException(404, "Media not found")
    return FileResponse(full, media_type="video/mp4")


@app.get("/v30asset/{rel_path:path}")
def serve_v30asset(rel_path: str):
    full = (V30_DIR / rel_path).resolve()
    timeline_dir = (V30_DIR / "pack_b_head_nod" / "timelines").resolve()
    if not full.is_relative_to(timeline_dir) or full.suffix.lower() != ".png" or not full.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(full)


@app.get("/eye_timeline/{fname}")
def serve_eye_timeline(fname: str):
    base = (RUN01_DIR / "s2_eye_audit" / "human_review_pack").resolve()
    full = (base / fname).resolve()
    if not full.is_relative_to(base) or full.suffix.lower() != ".png" or not full.is_file():
        raise HTTPException(404, "Timeline not found")
    return FileResponse(full)


@app.get("/", response_class=HTMLResponse)
def index():
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    print(f"[V3-0 Fast Reviewer] Open in browser: http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
