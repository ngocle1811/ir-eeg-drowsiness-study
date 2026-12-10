"""Prepare browser-native H.264 (yuv420p + faststart) clips and merged/priority review manifests
for the V3-0 Fast Web Reviewer:
1. Pack A (21 x 5s P1 QC clips): transcode existing clean & overlay MP4 -> web H.264.
2. Pack B Head-Nod Clusters (21 raw alarms merged into 14 independent clusters when gap <= 2.0s):
   decode directly from DROZY DEV videos -> clean & overlay H.264 + cluster manifest.
3. Pack B Eye Priority (12 high-value clips from S2 eye_event_audit: all 7 long_closure + 1 no_face_or_edge
   + 4 key eye_disagreement on P4/P6/P7/P8): decode directly -> clean & overlay H.264 + manifest.
4. Pack C Blind Continuous (12 x 2-min clean blind clips): transcode -> web H.264 faststart.
Strictly DEV subjects 2..14 ONLY (Person 1 hard-blocked). Never modifies v2.1 outputs or raw data.
"""
from v30_review_storage import require_unreviewed, review_lock

import concurrent.futures
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import av
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
V2_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
DROZY_DIR = ROOT / "data" / "DROZY"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
V30_DIR = OUT_V3 / "v30_human_review_and_landmarks"
WEB_MEDIA = V30_DIR / "web_media"
WEB_MEDIA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_V3 / "code"))
from v32_ref_loader import assert_key_allowed, guarded_video_path  # noqa: E402

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def transcode_to_h264(args):
    src, dst = args
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        return str(dst)
    cmd = [
        FFMPEG_EXE, "-y", "-loglevel", "error",
        "-i", str(src),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "23",
        "-movflags", "+faststart",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return str(dst)


def write_h264_from_frames(frames_bgr: list[np.ndarray], fps: float, out_path: Path):
    """Write BGR numpy frames directly to browser-compatible H.264 yuv420p +faststart MP4 via ffmpeg pipe."""
    if not frames_bgr:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames_bgr[0].shape[:2]
    # Ensure even dimensions for yuv420p
    W_even = W - (W % 2)
    H_even = H - (H % 2)
    cmd = [
        FFMPEG_EXE, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_even}x{H_even}", "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "23",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(fr[:H_even, :W_even]).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc} for {out_path}")
    finally:
        if proc.poll() is None:
            proc.kill()


def build_head_nod_clusters() -> pd.DataFrame:
    """Merge consecutive head-nod candidates in the same session with gap <= 2.0s into clean clusters."""
    require_unreviewed(V30_DIR)
    df = pd.read_csv(V30_DIR / "pack_b_head_nod_audit.csv", encoding="utf-8-sig")
    df = df.sort_values(["session", "model_start_s"]).reset_index(drop=True)
    clusters = []
    cid = 0
    for sess, grp in df.groupby("session", sort=True):
        assert_key_allowed(str(sess), allow_person1_p6=False)
        cur = None
        for _, r in grp.iterrows():
            s_t, e_t = float(r["model_start_s"]), float(r["model_end_s"])
            if cur is None or (s_t - cur["end_s"]) > 2.0:
                if cur is not None:
                    clusters.append(cur)
                cid += 1
                cur = {
                    "cluster_id": f"HC{cid:02d}",
                    "session": str(sess),
                    "subject": int(r["subject"]),
                    "kss_raw": int(r["kss_raw"]),
                    "event_ids": [str(r["event_id"])],
                    "start_s": s_t,
                    "end_s": e_t,
                    "max_peak_drop_iod": float(r["model_peak_drop_iod"]),
                    "any_rebound_3s": bool(r["model_rebound_3s"]),
                    "any_dynamic_cand": bool(r["model_dynamic_nod_candidate"]),
                    "first_timeline_png_rel": str(r["timeline_png_rel"]),
                }
            else:
                cur["event_ids"].append(str(r["event_id"]))
                cur["end_s"] = max(cur["end_s"], e_t)
                cur["max_peak_drop_iod"] = max(cur["max_peak_drop_iod"], float(r["model_peak_drop_iod"]))
                cur["any_rebound_3s"] = cur["any_rebound_3s"] or bool(r["model_rebound_3s"])
                cur["any_dynamic_cand"] = cur["any_dynamic_cand"] or bool(r["model_dynamic_nod_candidate"])
        if cur is not None:
            clusters.append(cur)

    # Cross-check overlap with eye_long_ge1p2s events for helpful diagnostic hint
    df_ev = pd.read_csv(V30_DIR / "v30_m2b_events_log.csv", encoding="utf-8-sig")
    df_eyes = df_ev[df_ev["event_kind"] == "eye_long_ge1p2s"]

    rows = []
    for c in clusters:
        s_t, e_t = c["start_s"], c["end_s"]
        ov_eyes = df_eyes[(df_eyes["session"] == c["session"]) & (df_eyes["end_s"] >= s_t - 0.5) & (df_eyes["start_s"] <= e_t + 0.5)]
        clip_s = max(0.0, s_t - 3.0)
        clip_e = max(e_t + 3.0, s_t + 5.0)
        rows.append({
            "cluster_id": c["cluster_id"],
            "session": c["session"],
            "subject": c["subject"],
            "kss_raw": c["kss_raw"],
            "member_event_ids": ",".join(c["event_ids"]),
            "n_merged_alarms": len(c["event_ids"]),
            "start_s": round(s_t, 3),
            "end_s": round(e_t, 3),
            "total_span_s": round(e_t - s_t, 3),
            "max_peak_drop_iod": round(c["max_peak_drop_iod"], 3),
            "any_rebound_3s": c["any_rebound_3s"],
            "overlap_eye_long_ids": ",".join(ov_eyes["event_id"].astype(str).tolist()),
            "clip_start_s": round(clip_s, 3),
            "clip_end_s": round(clip_e, 3),
            "clean_web_mp4_rel": f"web_media/pack_b_head_clusters/clean/{c['cluster_id']}_{c['session']}_clean.mp4",
            "overlay_web_mp4_rel": f"web_media/pack_b_head_clusters/overlay/{c['cluster_id']}_{c['session']}_overlay.mp4",
            "timeline_png_rel": c["first_timeline_png_rel"],
            "human_review_status": "PENDING_HUMAN_REVIEW",
            "human_label": "",
            "human_notes": "",
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(V30_DIR / "pack_b_head_nod_clusters.csv", index=False, encoding="utf-8-sig")
    return df_out


def build_eye_priority_manifest() -> pd.DataFrame:
    """Select 12 highest-value clips from S2 eye_event_audit (7 long_closure + 1 no_face_or_edge + 4 key disagreement)."""
    require_unreviewed(V30_DIR)
    df = pd.read_csv(RUN01_DIR / "eye_event_audit.csv", encoding="utf-8-sig")
    priority_ids = [
        # All 7 long_closure clips
        "S2C03", "S2C06", "S2C07", "S2C08", "S2C12", "S2C18", "S2C21",
        # 1 no_face_or_edge (Person 6)
        "S2C05",
        # 4 key eye_disagreement clips on high-error subjects (P4, P6, P7, P8)
        "S2C11", "S2C13", "S2C14", "S2C15",
    ]
    rows = []
    for cid in priority_ids:
        sub = df[df["clip_id"] == cid]
        assert len(sub) > 0, f"Missing clip {cid}"
        r0 = sub.iloc[0]
        sess = str(r0["key"])
        assert_key_allowed(sess, allow_person1_p6=False)
        n_long = int((sub["model_is_long_ge800ms"] == True).sum())
        max_obs = float(pd.to_numeric(sub["model_obs_closed_s"], errors="coerce").max() or 0.0)
        if not np.isfinite(max_obs):
            max_obs = 0.0
        rows.append({
            "clip_id": cid,
            "session": sess,
            "subject": int(r0["subject"]),
            "mining_tag": str(r0["mining_tag"]),
            "clip_start_s": round(float(r0["clip_start_s"]), 3),
            "clip_end_s": round(float(r0["clip_end_s"]), 3),
            "n_model_events": int((sub["event_idx"] > 0).sum()),
            "n_model_long_ge800ms": n_long,
            "max_model_closed_s": round(max_obs, 3),
            "clean_web_mp4_rel": f"web_media/pack_b_eye_priority/clean/{cid}_{sess}_clean.mp4",
            "overlay_web_mp4_rel": f"web_media/pack_b_eye_priority/overlay/{cid}_{sess}_overlay.mp4",
            "legacy_timeline_png_abs": str(RUN01_DIR / "s2_eye_audit" / "human_review_pack" / f"{cid}_{sess}_timeline.png"),
            "human_review_status": "PENDING_HUMAN_REVIEW",
            "human_eye_verdict": "",
            "human_true_long_closure": "",
            "human_notes": "",
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(V30_DIR / "pack_b_eye_priority.csv", index=False, encoding="utf-8-sig")
    return df_out


def extract_fresh_h264_clips(jobs_by_key: dict):
    """Single-pass decode per DROZY DEV video -> direct H.264 clean + overlay clips."""
    for key, ivs in sorted(jobs_by_key.items()):
        assert_key_allowed(key, allow_person1_p6=False)
        # Skip if all outputs already exist
        if all(
            (not iv.get("clean_path") or Path(iv["clean_path"]).exists())
            and (not iv.get("overlay_path") or Path(iv["overlay_path"]).exists())
            for iv in ivs
        ):
            continue
        vpath = guarded_video_path(key, allow_person1_p6=False)
        ts_path = DROZY_DIR / "timestamps" / f"{key}.txt"
        lines = [ln.strip() for ln in ts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ts_vals = [float(p[3]) * 3600.0 + float(p[4]) * 60.0 + float(p[5]) for p in (ln.split() for ln in lines) if len(p) >= 6]
        ts_arr = np.asarray(ts_vals, dtype=float)
        ts_arr = ts_arr - ts_arr[0]
        nominal_fps = 1.0 / max(float(np.median(np.diff(ts_arr))), 1e-3)
        stride = 2 if nominal_fps > 22.0 else 1

        tr_npz = np.load(V2_DIR / "p1_fullface" / "traces" / f"{key}.npz")
        trace = {k: tr_npz[k] for k in tr_npz.files}
        tr_idx_map = {int(fi): idx_i for idx_i, fi in enumerate(trace["frame_index"])}

        min_s = min(iv["start_s"] for iv in ivs) - 0.5
        max_s = max(iv["end_s"] for iv in ivs) + 0.5
        buf_clean = defaultdict(list)
        buf_over = defaultdict(list)

        container = av.open(str(vpath))
        container.streams.video[0].thread_type = "AUTO"
        try:
            for f_idx, frame in enumerate(container.decode(video=0)):
                if f_idx >= len(ts_arr):
                    break
                t_s = float(ts_arr[f_idx])
                if t_s < min_s:
                    continue
                if t_s > max_s:
                    break
                if f_idx % stride != 0:
                    continue
                active = [iv for iv in ivs if iv["start_s"] <= t_s <= iv["end_s"]]
                if not active:
                    continue
                bgr = frame.to_ndarray(format="bgr24")
                H, W = bgr.shape[:2]
                for iv in active:
                    cid = iv["id"]
                    t_rel = t_s - iv["start_s"]
                    if iv.get("clean_path"):
                        img_c = bgr.copy()
                        cv2.rectangle(img_c, (4, 4), (260, 26), (0, 0, 0), -1)
                        cv2.putText(img_c, f"{cid} ({key}) t={t_s:06.2f}s (+{t_rel:04.1f}s)", (8, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                        buf_clean[cid].append(img_c)
                    if iv.get("overlay_path"):
                        img_o = bgr.copy()
                        ti = tr_idx_map.get(f_idx)
                        if ti is not None and trace["status_code"][ti] == 0:
                            pts = trace["landmarks_68"][ti].astype(np.float32)
                            for p_i, (px, py) in enumerate(pts):
                                col = (0, 255, 0) if 36 <= p_i < 48 else ((0, 200, 255) if 48 <= p_i < 68 else (255, 200, 0))
                                cv2.circle(img_o, (int(round(px)), int(round(py))), 1, col, -1)
                            txt1 = f"{cid} {key} t={t_s:06.2f}s | p_cl={trace['p_closed_pair'][ti]:.2f} EAR={trace['ear_pair'][ti]:.2f} MAR={trace['mar_outer'][ti]:.2f}"
                            txt2 = f"hy={trace['head_y_norm'][ti]:+.2f} yaw={trace['yaw_proxy'][ti]:+.2f} pitch={trace['pitch_proxy'][ti]:+.2f}"
                        else:
                            txt1 = f"{cid} {key} t={t_s:06.2f}s | NO_FACE"
                            txt2 = "DIAGNOSTIC_OVERLAY"
                        # Highlight event window border in orange when inside candidate interval
                        if iv.get("hl_start") is not None and iv["hl_start"] <= t_s <= iv["hl_end"]:
                            cv2.rectangle(img_o, (2, 2), (W - 3, H - 3), (0, 140, 255), 3)
                        cv2.rectangle(img_o, (4, 4), (W - 4, 44), (0, 0, 0), -1)
                        cv2.putText(img_o, txt1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(img_o, txt2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 255, 180), 1, cv2.LINE_AA)
                        buf_over[cid].append(img_o)
        finally:
            container.close()

        for iv in ivs:
            cid = iv["id"]
            if iv.get("clean_path") and buf_clean[cid]:
                write_h264_from_frames(buf_clean[cid], 15.0, Path(iv["clean_path"]))
            if iv.get("overlay_path") and buf_over[cid]:
                write_h264_from_frames(buf_over[cid], 15.0, Path(iv["overlay_path"]))


def main():
    t0 = time.perf_counter()
    print("[V3-0 Media] Building merged Pack B head clusters & Pack B eye priority manifests...", flush=True)
    df_hc = build_head_nod_clusters()
    df_eye = build_eye_priority_manifest()
    print(f"  Head clusters: {len(df_hc)} (merged from 21 raw alarms) | Eye priority clips: {len(df_eye)}", flush=True)

    # 1) Extract fresh H.264 clips for Pack B Head Clusters (14) and Pack B Eye Priority (12)
    fresh_jobs = defaultdict(list)
    for _, r in df_hc.iterrows():
        fresh_jobs[str(r["session"])].append({
            "id": str(r["cluster_id"]),
            "start_s": float(r["clip_start_s"]),
            "end_s": float(r["clip_end_s"]),
            "hl_start": float(r["start_s"]),
            "hl_end": float(r["end_s"]),
            "clean_path": V30_DIR / r["clean_web_mp4_rel"],
            "overlay_path": V30_DIR / r["overlay_web_mp4_rel"],
        })
    for _, r in df_eye.iterrows():
        fresh_jobs[str(r["session"])].append({
            "id": str(r["clip_id"]),
            "start_s": float(r["clip_start_s"]),
            "end_s": float(r["clip_end_s"]),
            "hl_start": None,
            "hl_end": None,
            "clean_path": V30_DIR / r["clean_web_mp4_rel"],
            "overlay_path": V30_DIR / r["overlay_web_mp4_rel"],
        })
    print(f"[V3-0 Media] Extracting H.264 Pack B clips across {len(fresh_jobs)} DEV videos...", flush=True)
    extract_fresh_h264_clips(fresh_jobs)

    # 2) Transcode existing Pack A (21 clean + 21 overlay) and Pack C (12 blind 2-min) to web H.264 in parallel!
    transcode_jobs = []
    df_a = pd.read_csv(V30_DIR / "pack_a_p1_review_sheet.csv", encoding="utf-8-sig")
    for _, r in df_a.iterrows():
        for col, sub in [("clean_mp4_rel", "pack_a_p1_clips/clean"), ("diagnostic_overlay_mp4_rel", "pack_a_p1_clips/overlay")]:
            src = V30_DIR / r[col]
            dst = WEB_MEDIA / sub / src.name
            transcode_jobs.append((src, dst))

    df_c = pd.read_csv(V30_DIR / "pack_c_rater_A_blind.csv", encoding="utf-8-sig")
    for _, r in df_c.iterrows():
        src = V30_DIR / r["clip_mp4_rel"]
        dst = WEB_MEDIA / "pack_c_continuous_2min" / "blind_clips" / src.name
        transcode_jobs.append((src, dst))

    print(f"[V3-0 Media] Transcoding {len(transcode_jobs)} Pack A & Pack C clips to browser H.264 (8 workers)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(transcode_to_h264, transcode_jobs))

    # Verify counts
    counts = {
        "pack_a_clean_h264": len(list((WEB_MEDIA / "pack_a_p1_clips" / "clean").glob("*.mp4"))),
        "pack_a_overlay_h264": len(list((WEB_MEDIA / "pack_a_p1_clips" / "overlay").glob("*.mp4"))),
        "pack_b_head_clusters_clean_h264": len(list((WEB_MEDIA / "pack_b_head_clusters" / "clean").glob("*.mp4"))),
        "pack_b_head_clusters_overlay_h264": len(list((WEB_MEDIA / "pack_b_head_clusters" / "overlay").glob("*.mp4"))),
        "pack_b_eye_priority_clean_h264": len(list((WEB_MEDIA / "pack_b_eye_priority" / "clean").glob("*.mp4"))),
        "pack_b_eye_priority_overlay_h264": len(list((WEB_MEDIA / "pack_b_eye_priority" / "overlay").glob("*.mp4"))),
        "pack_c_blind_h264": len(list((WEB_MEDIA / "pack_c_continuous_2min" / "blind_clips").glob("*.mp4"))),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (WEB_MEDIA / "web_media_manifest.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("[V3-0 Media] COMPLETE:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    with review_lock(V30_DIR):
        require_unreviewed(V30_DIR)
        main()
