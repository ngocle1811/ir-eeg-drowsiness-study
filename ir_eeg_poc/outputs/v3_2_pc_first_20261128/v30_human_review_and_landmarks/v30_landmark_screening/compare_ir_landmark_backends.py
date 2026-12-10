"""Head-to-head IR landmark screening comparator on the locked 30-clip / 360-frame V3-0 screening pack.
Compares existing YuNet+PFLD baseline against MediaPipe Face Landmarker (478 3D pts + 52 blendshapes)
when mediapipe + face_landmarker.task are installed locally.
Measures:
- Overall, per-condition, and per-subject detection rate (and recovery on PFLD-failed frames)
- Temporal landmark jitter normalized by inter-ocular distance (IOD) across consecutive frames inside each clip
  (both 68-pt semantic equivalent landmarks and full 468 face-mesh landmarks, comparable to PFLD's 68-pt jitter/IOD)
- CPU latency (median & p95 ms/frame, excluding 1st warmup frame)
- Agreement with PFLD eye/mouth metrics (Spearman correlation of eyeBlink vs EAR and jawOpen vs MAR)
Does NOT touch Person 1 and does NOT process all 33 sessions until screening passes.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SCREEN_DIR = Path(__file__).resolve().parent

# Standard 68-point facial landmark indices mapped to MediaPipe 468-pt Face Mesh (jaw 17, brows 10, nose 9, eyes 12, mouth 20)
MP_68_MAP = [
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
    71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
    168, 197, 5, 4, 75, 97, 2, 326, 305,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    78, 82, 13, 312, 308, 317, 14, 87,
]

# Left/right eye 6-point rings in MediaPipe for EAR & eye-center IOD
MP_LEFT_EYE = [33, 160, 158, 133, 153, 144]
MP_RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def mp_ear(pts_xy: np.ndarray, idx6: list[int]) -> float:
    p = pts_xy[idx6]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return float((v1 + v2) / max(2.0 * h, 1e-6))


def spearman_corr(a: pd.Series, b: pd.Series) -> float | None:
    df = pd.DataFrame({"a": pd.to_numeric(a, errors="coerce"), "b": pd.to_numeric(b, errors="coerce")}).dropna()
    if len(df) < 5:
        return None
    val = df["a"].rank().corr(df["b"].rank())
    return round(float(val), 4) if np.isfinite(val) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mediapipe-task",
        type=str,
        default=str(SCREEN_DIR / "face_landmarker.task"),
        help="Path to local face_landmarker.task model file",
    )
    ap.add_argument(
        "--min-detect-conf",
        type=float,
        default=0.3,
        help="Minimum face detection confidence (default 0.3 for low-contrast IR; also tests default 0.5)",
    )
    args = ap.parse_args()

    df_f = pd.read_csv(SCREEN_DIR / "screening_360_frames_manifest.csv", encoding="utf-8-sig")
    pfld_base = json.loads((SCREEN_DIR / "landmark_screening_baseline_pfld.json").read_text(encoding="utf-8"))

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError:
        print(
            "[MISSING] Package 'mediapipe' is not installed in this Python environment.\n"
            "Install locally first: ir_eeg_poc/.venv/Scripts/pip.exe install mediapipe\n"
            "Then pass --mediapipe-task path/to/face_landmarker.task to compare on all 360 IR frames."
        )
        return

    task_path = Path(args.mediapipe_task)
    if not args.mediapipe_task or not task_path.exists():
        print(
            "[MISSING] Provide --mediapipe-task <path/to/face_landmarker.task>.\n"
            "Official source: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker"
        )
        return

    # Run default threshold (0.5) AND relaxed IR threshold (args.min_detect_conf, e.g. 0.3) in IMAGE mode
    # Plus VIDEO mode across each 12-frame clip (real tracking mode, matching real DMS runtime!)
    def eval_config(mode_name: str, det_conf: float, use_video_mode: bool):
        running_mode = mp_vision.RunningMode.VIDEO if use_video_mode else mp_vision.RunningMode.IMAGE
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
            running_mode=running_mode,
            min_face_detection_confidence=det_conf,
            min_face_presence_confidence=det_conf,
            min_tracking_confidence=det_conf,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )

        rows = []
        lat_ms = []
        jit_68_iod = []
        jit_468_iod = []
        clip_pts_68 = {}
        clip_pts_468 = {}
        clip_iod = {}

        if not use_video_mode:
            landmarker = mp_vision.FaceLandmarker.create_from_options(options)

        ts_ms = 0
        for clip_id, grp in df_f.groupby("clip_id", sort=True):
            if use_video_mode:
                landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                ts_ms = 0
            grp = grp.sort_values("frame_rank_in_clip")
            prev68 = None
            prev468 = None
            prev_iod = None
            for _, r in grp.iterrows():
                img_path = SCREEN_DIR / r["local_png_rel"]
                bgr = cv2.imread(str(img_path))
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                t0 = time.perf_counter()
                if use_video_mode:
                    ts_ms += 67  # ~15 Hz spacing matching screening clips (step=2 frames at 30fps)
                    res = landmarker.detect_for_video(mp_img, ts_ms)
                else:
                    res = landmarker.detect(mp_img)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                detected = len(res.face_landmarks) > 0
                ear_val = None
                iod_val = None
                pitch_deg = None
                yaw_deg = None
                if detected:
                    lm = res.face_landmarks[0]
                    pts_xy = np.array([[p.x * w, p.y * h] for p in lm[:468]], dtype=np.float64)
                    # Inter-ocular distance matching PFLD (distance between left & right eye centers)
                    lc = pts_xy[MP_LEFT_EYE].mean(axis=0)
                    rc = pts_xy[MP_RIGHT_EYE].mean(axis=0)
                    iod_val = float(np.linalg.norm(rc - lc))
                    ear_val = 0.5 * (mp_ear(pts_xy, MP_LEFT_EYE) + mp_ear(pts_xy, MP_RIGHT_EYE))
                    p68 = pts_xy[MP_68_MAP]
                    if prev68 is not None and prev_iod is not None and prev_iod > 4.0:
                        d68 = float(np.linalg.norm(p68 - prev68, axis=1).mean() / prev_iod)
                        d468 = float(np.linalg.norm(pts_xy - prev468, axis=1).mean() / prev_iod)
                        jit_68_iod.append(d68)
                        jit_468_iod.append(d468)
                    prev68, prev468, prev_iod = p68, pts_xy, iod_val

                    if res.facial_transformation_matrixes:
                        M = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
                        # Decompose rotation matrix to approx pitch/yaw in degrees
                        sy = np.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2)
                        pitch_deg = round(float(np.degrees(np.arctan2(M[2, 1], M[2, 2]))), 2)
                        yaw_deg = round(float(np.degrees(np.arctan2(-M[2, 0], sy))), 2)
                else:
                    prev68 = prev468 = prev_iod = None

                bs = {b.category_name: round(float(b.score), 4) for b in (res.face_blendshapes[0] if res.face_blendshapes else [])}
                b_l = bs.get("eyeBlinkLeft")
                b_r = bs.get("eyeBlinkRight")
                rows.append({
                    "clip_id": r["clip_id"],
                    "frame_rank_in_clip": int(r["frame_rank_in_clip"]),
                    "session": r["session"],
                    "subject": int(r["subject"]),
                    "condition_tag": r["condition_tag"],
                    "frame_index": int(r["frame_index"]),
                    "pfld_ok": int(r["pfld_status_code"]) == 0,
                    "pfld_ear_pair": r["pfld_ear_pair"],
                    "pfld_mar_outer": r["pfld_mar_outer"],
                    "mp_ok": detected,
                    "mp_iod_px": round(iod_val, 2) if iod_val is not None else None,
                    "mp_ear_pair": round(ear_val, 4) if ear_val is not None else None,
                    "mp_eyeBlinkLeft": b_l,
                    "mp_eyeBlinkRight": b_r,
                    "mp_eyeBlinkMean": round(0.5 * (b_l + b_r), 4) if (b_l is not None and b_r is not None) else None,
                    "mp_jawOpen": bs.get("jawOpen"),
                    "mp_pitch_deg": pitch_deg,
                    "mp_yaw_deg": yaw_deg,
                })
            if use_video_mode:
                landmarker.close()
        if not use_video_mode:
            landmarker.close()

        df_out = pd.DataFrame(rows)
        lat_steady = lat_ms[1:] if len(lat_ms) > 1 else lat_ms
        cond_breakdown = {}
        for tag, g in df_out.groupby("condition_tag"):
            cond_breakdown[str(tag)] = {
                "n": int(len(g)),
                "pfld_ok_pct": round(100.0 * float(g["pfld_ok"].mean()), 2),
                "mp_ok_pct": round(100.0 * float(g["mp_ok"].mean()), 2),
            }
        subj_breakdown = {}
        for subj, g in df_out.groupby("subject"):
            subj_breakdown[f"P{int(subj)}"] = {
                "n": int(len(g)),
                "pfld_ok_pct": round(100.0 * float(g["pfld_ok"].mean()), 2),
                "mp_ok_pct": round(100.0 * float(g["mp_ok"].mean()), 2),
            }
        pfld_fail = df_out[~df_out["pfld_ok"]]
        mp_fail = df_out[~df_out["mp_ok"]]
        both_ok = df_out[df_out["pfld_ok"] & df_out["mp_ok"]]

        cfg_summary = {
            "mode": mode_name,
            "min_conf": det_conf,
            "n_frames": int(len(df_out)),
            "mp_ok_count": int(df_out["mp_ok"].sum()),
            "mp_ok_pct": round(100.0 * float(df_out["mp_ok"].mean()), 2),
            "recovered_of_pfld_failed": f"{int(pfld_fail['mp_ok'].sum())}/{len(pfld_fail)}",
            "missed_where_pfld_ok": int((df_out["pfld_ok"] & (~df_out["mp_ok"])).sum()),
            "median_jitter_68_iod": round(float(np.median(jit_68_iod)), 5) if jit_68_iod else None,
            "p95_jitter_68_iod": round(float(np.percentile(jit_68_iod, 95)), 5) if jit_68_iod else None,
            "median_jitter_468_iod": round(float(np.median(jit_468_iod)), 5) if jit_468_iod else None,
            "p95_jitter_468_iod": round(float(np.percentile(jit_468_iod, 95)), 5) if jit_468_iod else None,
            "n_jitter_pairs": len(jit_68_iod),
            "median_ms_per_frame_steady": round(float(np.median(lat_steady)), 2),
            "p95_ms_per_frame_steady": round(float(np.percentile(lat_steady, 95)), 2),
            "spearman_mp_ear_vs_pfld_ear": spearman_corr(both_ok["mp_ear_pair"], both_ok["pfld_ear_pair"]),
            "spearman_mp_blink_vs_pfld_ear": spearman_corr(both_ok["mp_eyeBlinkMean"], both_ok["pfld_ear_pair"]),
            "spearman_mp_jawOpen_vs_pfld_mar": spearman_corr(both_ok["mp_jawOpen"], both_ok["pfld_mar_outer"]),
            "by_condition": cond_breakdown,
            "by_subject": subj_breakdown,
            "failed_clip_ids": sorted(mp_fail["clip_id"].unique().tolist()),
        }
        return df_out, cfg_summary

    df_img05, s_img05 = eval_config("IMAGE_conf0.5", 0.5, False)
    df_vid05, s_vid05 = eval_config("VIDEO_conf0.5", 0.5, True)
    df_vid03, s_vid03 = eval_config(f"VIDEO_conf{args.min_detect_conf}", args.min_detect_conf, True)

    # Save primary VIDEO_conf0.5 per-frame CSV (and VIDEO_conf0.3 for analysis)
    df_vid05.to_csv(SCREEN_DIR / "comparison_pfld_vs_mediapipe_360.csv", index=False, encoding="utf-8-sig")
    df_vid03.to_csv(SCREEN_DIR / "comparison_pfld_vs_mediapipe_360_conf03.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_frames": int(len(df_f)),
        "mediapipe_version": getattr(mp, "__version__", "unknown"),
        "model_file": task_path.name,
        "pfld_baseline": pfld_base["pfld_baseline_on_360_screening_frames"],
        "mediapipe_image_conf05": s_img05,
        "mediapipe_video_conf05": s_vid05,
        "mediapipe_video_conf03": s_vid03,
    }
    (SCREEN_DIR / "comparison_pfld_vs_mediapipe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
