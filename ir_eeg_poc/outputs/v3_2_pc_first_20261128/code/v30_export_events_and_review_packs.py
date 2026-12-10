"""V3-0 (Plan v3.2):
1. Export full timestamped M2b event log (session, start, end, alarm_time, coverage) for all 33 DEV sessions,
   matching v2.1 counts (65 long eye >=1.2s, 21 head-nod >=1.0s) and auditing dynamic recovery vs static look-down.
2. Export Human Review Packs (NEVER fabricating human labels; all marked PENDING_HUMAN_REVIEW):
   - Pack A: 21 x 5s MP4 clips around P1 QC audit items (clean + landmark-overlay diagnostic versions).
   - Pack B: 21 x 8s MP4 clips + head_y/pitch timelines for all 21 M2b head-nod candidates (+ index link to 24 eye clips).
   - Pack C: 12 x 2-minute clean blind MP4 clips (stratified across 12 subjects & KSS groups, incl. zero-alarm clips)
     with exact sampling weights, blind sheets for Rater A & Rater B, and hidden machine-alarm reference table.
3. Export IR Landmark Screening Pack (30 clips / 360 frames across 13 DEV subjects & conditions) and measure
   baseline YuNet + PFLD stability (jitter, tracking rate, PnP error, latency).
4. Write locked V3-0 Labeling & Matching Protocol (V30_LABELING_AND_MATCHING_PROTOCOL.md).
Strictly DEV subjects 2..14 ONLY (Person 1 blocked). Read-only on v2.1 outputs and DROZY raw data.
"""
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
V2_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
DROZY_DIR = ROOT / "data" / "DROZY"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
V30_DIR = OUT_V3 / "v30_human_review_and_landmarks"
V30_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_V3 / "code"))
from v32_ref_loader import (  # noqa: E402
    DEV_SUBJECTS,
    assert_key_allowed,
    ensure_v2_ref_file,
    guarded_video_path,
    load_kss_dev_only,
    parse_subject_from_key,
)
sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import decode_eye_events_s2  # noqa: E402


def load_dev_traces():
    traces = {}
    for p in sorted((V2_DIR / "p1_fullface" / "traces").glob("*.npz")):
        key = p.stem
        if parse_subject_from_key(key) == 1:
            continue  # Strictly never open Person 1 traces during v3.2 development
        assert_key_allowed(key, allow_person1_p6=False)
        d = np.load(p)
        traces[key] = {k: d[k] for k in d.files}
    assert len(traces) == 33, f"Expected 33 DEV traces, got {len(traces)}"
    return traces


def compute_exact_eye_alarm_time(t, p_closed, valid, start_s, end_s, long_s=1.20):
    """Causal alarm timestamp: exact frame time when observed closed duration reaches >= long_s
    (NOT waiting until eye re-opens!). Uses exact same hysteresis & gap_limit rules."""
    dts = np.diff(t)
    d = float(np.median(dts)) if len(dts) > 0 else 1.0 / 15.0
    gap_limit = 2.5 * d
    m = (t >= start_s - 2.0 * d) & (t <= end_s + 2.0 * d)
    idx = np.where(m)[0]
    obs_s = 0.0
    prev_t = None
    in_c = False
    for i in idx:
        if not valid[i]:
            continue
        ti = float(t[i])
        pi = float(p_closed[i])
        if prev_t is not None and (ti - prev_t) >= gap_limit:
            in_c = False
            obs_s = 0.0
        if not in_c:
            if pi > 0.60:
                in_c = True
                obs_s = 0.0
        else:
            if pi < 0.40:
                in_c = False
                obs_s = 0.0
            else:
                dt_step = ti - prev_t if prev_t is not None else d
                if dt_step <= 1.5 * d:
                    obs_s += dt_step
                if obs_s >= long_s:
                    return round(ti, 4)
        prev_t = ti
    return round(float(min(end_s, start_s + long_s)), 4)


def export_m2b_timestamped_events(traces: dict, kss_dev: dict):
    """Export complete timestamped M2b event log matching v2.1 counts (65 eye, 21 head-nod)."""
    v2_ref = pd.read_csv(ensure_v2_ref_file("p2_camera/m2b_technical_alarms.csv"), encoding="utf-8-sig")
    v2_eye_map = dict(zip(v2_ref["key"], v2_ref["n_long_eye_ge1p2s"]))
    v2_nod_map = dict(zip(v2_ref["key"], v2_ref["n_head_nod_ge1p0s"]))

    events = []
    eye_counter = 0
    nod_counter = 0

    for key, tr in sorted(traces.items()):
        subj = int(key.split("-")[0])
        kss = int(kss_dev[key])
        t = tr["source_s"].astype(float)
        st = tr["status_code"]
        valid = st == 0
        pp = np.where(valid, tr["p_closed_pair"], np.nan)
        dt = float(np.median(np.diff(t)))

        # 1) Long eye closure >= 1.2s (exact v2.1 decoder)
        ev_eye = decode_eye_events_s2(t, pp, valid, nominal_dt_s=dt, hi_thr=0.60, lo_thr=0.40, long_s=1.20)
        long_eyes = [e for e in ev_eye["events"] if e["is_long"]]
        assert len(long_eyes) == int(v2_eye_map[key]), f"Eye count mismatch on {key}: {len(long_eyes)} vs {v2_eye_map[key]}"

        for e in long_eyes:
            eye_counter += 1
            s_t, e_t = float(e["start_s"]), float(e["end_s"])
            alarm_t = compute_exact_eye_alarm_time(t, pp, valid, s_t, e_t, long_s=1.20)
            m_ev = (t >= s_t) & (t <= e_t)
            m_60 = (t >= max(0.0, alarm_t - 60.0)) & (t <= alarm_t)
            cov_ev = float(valid[m_ev].mean()) if m_ev.any() else 0.0
            cov_60 = float(valid[m_60].mean()) if m_60.any() else 0.0
            events.append({
                "event_id": f"E{eye_counter:02d}",
                "session": key,
                "subject": subj,
                "kss_raw": kss,
                "event_kind": "eye_long_ge1p2s",
                "start_s": round(s_t, 4),
                "end_s": round(e_t, 4),
                "alarm_time_s": round(alarm_t, 4),
                "observed_duration_s": round(float(e["observed_closed_s"]), 4),
                "bridged_unknown_s": round(float(e["bridged_unknown_s"]), 4),
                "coverage": round(cov_ev, 4),
                "coverage_prev_60s": round(cov_60, 4),
                "peak_drop_iod": None,
                "has_recovery_within_3s": None,
                "dynamic_nod_candidate": None,
            })

        # 2) Head nod >= 1.0s (exact v2.1 causal rule + dynamic recovery diagnostic)
        hy = np.where(valid, tr["head_y_norm"], np.nan)
        pitch = np.where(valid, tr["pitch_proxy"], np.nan)
        win_n = int(round(60.0 / max(dt, 1e-3)))
        in_nod = False
        nod_start_t = 0.0
        nod_start_i = 0
        base_hy = np.nan
        sess_nods = 0
        for i in range(win_n, len(t)):
            if not np.isfinite(hy[i]):
                in_nod = False
                continue
            if i % 15 == 0 or i == win_n:
                past = hy[i - win_n : i]
                past = past[np.isfinite(past)]
                base_hy = float(np.median(past)) if len(past) >= 30 else np.nan
            if not np.isfinite(base_hy):
                continue
            if (hy[i] - base_hy) >= 0.25:
                if not in_nod:
                    in_nod = True
                    nod_start_t = float(t[i])
                    nod_start_i = i
                    nod_base_ref = base_hy
            else:
                if in_nod:
                    dur = float(t[i]) - nod_start_t
                    if dur >= 1.0:
                        sess_nods += 1
                        nod_counter += 1
                        s_t, e_t = nod_start_t, float(t[i])
                        alarm_t = round(s_t + 1.0, 4)
                        seg_hy = hy[nod_start_i : i + 1]
                        peak_drop = float(np.nanmax(seg_hy) - nod_base_ref)
                        # Check recovery within 3s after end_s: head_y returns closer to baseline by >= 0.15*IOD
                        m_after = (t > e_t) & (t <= e_t + 3.0) & np.isfinite(hy)
                        if m_after.any():
                            min_after = float(np.nanmin(hy[m_after]))
                            recovered = bool((float(np.nanmax(seg_hy)) - min_after) >= 0.15)
                        else:
                            recovered = False
                        # Dynamic nod vs sustained static look-down: duration <= 5.0s AND rebounds within 3s
                        dyn_cand = bool(recovered and dur <= 5.0)
                        m_ev = (t >= s_t) & (t <= e_t)
                        m_60 = (t >= max(0.0, alarm_t - 60.0)) & (t <= alarm_t)
                        events.append({
                            "event_id": f"H{nod_counter:02d}",
                            "session": key,
                            "subject": subj,
                            "kss_raw": kss,
                            "event_kind": "head_nod_ge1p0s",
                            "start_s": round(s_t, 4),
                            "end_s": round(e_t, 4),
                            "alarm_time_s": alarm_t,
                            "observed_duration_s": round(dur, 4),
                            "bridged_unknown_s": 0.0,
                            "coverage": round(float(valid[m_ev].mean()) if m_ev.any() else 0.0, 4),
                            "coverage_prev_60s": round(float(valid[m_60].mean()) if m_60.any() else 0.0, 4),
                            "peak_drop_iod": round(peak_drop, 4),
                            "has_recovery_within_3s": recovered,
                            "dynamic_nod_candidate": dyn_cand,
                        })
                    in_nod = False
        assert sess_nods == int(v2_nod_map[key]), f"Head nod count mismatch on {key}: {sess_nods} vs {v2_nod_map[key]}"

    assert eye_counter == 65 and nod_counter == 21, f"Expected 65 eye & 21 nod, got {eye_counter}, {nod_counter}"
    df_ev = pd.DataFrame(events)
    df_ev.to_csv(V30_DIR / "v30_m2b_events_log.csv", index=False, encoding="utf-8-sig")
    return df_ev


def decode_video_segments(key: str, intervals: list[dict], trace: dict | None = None):
    """Single-pass PyAV decode of a DROZY video extracting frames for requested [start_s, end_s] clips.
    Each interval dict has: id, start_s, end_s, clean_path (optional), overlay_path (optional),
    frame_targets (optional list of frame_indices to save PNGs), blind_clock (bool).
    """
    assert_key_allowed(key, allow_person1_p6=False)
    vpath = guarded_video_path(key, allow_person1_p6=False)
    ts_path = DROZY_DIR / "timestamps" / f"{key}.txt"
    # Parse DROZY frame timestamps (exact same logic as P1)
    lines = [ln.strip() for ln in ts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ts_vals = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 6:
            h, m, s = float(parts[3]), float(parts[4]), float(parts[5])
            ts_vals.append(h * 3600.0 + m * 60.0 + s)
    ts_arr = np.asarray(ts_vals, dtype=float)
    ts_arr = ts_arr - ts_arr[0]
    nominal_fps = 1.0 / max(float(np.median(np.diff(ts_arr))), 1e-3)
    out_fps = 15.0
    stride = 2 if nominal_fps > 22.0 else 1

    # Map trace frame_index -> trace row index for fast overlay lookup
    tr_idx_map = {}
    if trace is not None:
        for idx_i, fi in enumerate(trace["frame_index"]):
            tr_idx_map[int(fi)] = idx_i

    # Precompute needed frame range
    min_s = min(iv["start_s"] for iv in intervals) - 0.5
    max_s = max(iv["end_s"] for iv in intervals) + 0.5

    writers_clean = {}
    writers_over = {}
    frame_targets_map = defaultdict(list)
    for iv in intervals:
        for fi, out_png in iv.get("frame_targets", []):
            frame_targets_map[int(fi)].append(out_png)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    container = av.open(str(vpath))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    try:
        for f_idx, frame in enumerate(container.decode(video=0)):
            if f_idx >= len(ts_arr):
                break
            t_s = float(ts_arr[f_idx])
            if t_s < min_s and f_idx not in frame_targets_map:
                continue
            if t_s > max_s and not frame_targets_map:
                break

            need_video = (f_idx % stride == 0) and any(iv["start_s"] <= t_s <= iv["end_s"] for iv in intervals)
            need_png = f_idx in frame_targets_map
            if not need_video and not need_png:
                continue

            bgr = frame.to_ndarray(format="bgr24")
            H, W = bgr.shape[:2]

            if need_png:
                for out_png in frame_targets_map.pop(f_idx):
                    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_png), bgr)

            if not need_video:
                continue

            for iv in intervals:
                if not (iv["start_s"] <= t_s <= iv["end_s"]):
                    continue
                cid = iv["id"]
                t_rel = t_s - iv["start_s"]

                # Clean clip (zero machine warnings, only small clock)
                if iv.get("clean_path"):
                    if cid not in writers_clean:
                        Path(iv["clean_path"]).parent.mkdir(parents=True, exist_ok=True)
                        writers_clean[cid] = cv2.VideoWriter(str(iv["clean_path"]), fourcc, out_fps, (W, H))
                    img_c = bgr.copy()
                    label_txt = f"{cid} | t={t_rel:05.2f}s" if iv.get("blind_clock", False) else f"{cid} ({key}) t={t_s:06.2f}s"
                    cv2.rectangle(img_c, (4, 4), (240, 26), (0, 0, 0), -1)
                    cv2.putText(img_c, label_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
                    writers_clean[cid].write(img_c)

                # Diagnostic overlay clip (landmarks + metrics for separate diagnostic pass)
                if iv.get("overlay_path"):
                    if cid not in writers_over:
                        Path(iv["overlay_path"]).parent.mkdir(parents=True, exist_ok=True)
                        writers_over[cid] = cv2.VideoWriter(str(iv["overlay_path"]), fourcc, out_fps, (W, H))
                    img_o = bgr.copy()
                    ti = tr_idx_map.get(f_idx)
                    if ti is not None and trace["status_code"][ti] == 0:
                        pts = trace["landmarks_68"][ti].astype(np.float32)
                        for p_i, (px, py) in enumerate(pts):
                            col = (0, 255, 0) if 36 <= p_i < 48 else ((0, 200, 255) if 48 <= p_i < 68 else (255, 200, 0))
                            cv2.circle(img_o, (int(round(px)), int(round(py))), 1, col, -1)
                        txt1 = (
                            f"{cid} {key} t={t_s:06.2f}s | p_cl={trace['p_closed_pair'][ti]:.2f} "
                            f"EAR={trace['ear_pair'][ti]:.2f} MAR={trace['mar_outer'][ti]:.2f}"
                        )
                        txt2 = (
                            f"hy={trace['head_y_norm'][ti]:+.2f} yaw={trace['yaw_proxy'][ti]:+.2f} "
                            f"pitch={trace['pitch_proxy'][ti]:+.2f} pnpErr={trace['pnp_reproj_err'][ti]:.1f}px"
                        )
                    else:
                        st_code = int(trace["status_code"][ti]) if ti is not None else -1
                        txt1 = f"{cid} {key} t={t_s:06.2f}s | NO_FACE/STATUS={st_code}"
                        txt2 = "DIAGNOSTIC_OVERLAY_ONLY"
                    cv2.rectangle(img_o, (4, 4), (W - 4, 44), (0, 0, 0), -1)
                    cv2.putText(img_o, txt1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(img_o, txt2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 255, 180), 1, cv2.LINE_AA)
                    writers_over[cid].write(img_o)
    finally:
        container.close()
        for w in writers_clean.values():
            w.release()
        for w in writers_over.values():
            w.release()


def plot_head_nod_timeline(ev_row: dict, trace: dict, out_png: Path):
    t = trace["source_s"].astype(float)
    st = trace["status_code"] == 0
    hy = np.where(st, trace["head_y_norm"], np.nan)
    pitch = np.where(st, trace["pitch_proxy"], np.nan)
    s_t, e_t = float(ev_row["start_s"]), float(ev_row["end_s"])
    a, b = max(0.0, s_t - 6.0), e_t + 6.0
    m = (t >= a) & (t <= b)

    # Past-60s median at start_s for reference line
    m60 = (t >= max(0.0, s_t - 60.0)) & (t < s_t) & np.isfinite(hy)
    base_hy = float(np.median(hy[m60])) if m60.any() else np.nan

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    ax1.plot(t[m], hy[m], color="#1f77b4", lw=1.5, label="head_y_norm (down = +)")
    if np.isfinite(base_hy):
        ax1.axhline(base_hy, color="gray", ls="--", lw=1.0, label=f"past-60s median ({base_hy:+.2f})")
        ax1.axhline(base_hy + 0.25, color="red", ls=":", lw=1.1, label="v2.1 threshold (+0.25 IOD)")
    ax1.axvspan(s_t, e_t, color="orange", alpha=0.25, label=f"candidate [{s_t:.1f}, {e_t:.1f}s]")
    ax1.set_ylabel("head_y / IOD")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title(
        f"{ev_row['event_id']} | {ev_row['session']} (KSS={ev_row['kss_raw']}) | dur={ev_row['observed_duration_s']:.2f}s | "
        f"peak={ev_row['peak_drop_iod']:+.2f} | rebound3s={ev_row['has_recovery_within_3s']}"
    )

    ax2.plot(t[m], pitch[m], color="#2ca02c", lw=1.5, label="pitch_proxy")
    ax2.axvspan(s_t, e_t, color="orange", alpha=0.25)
    ax2.set_ylabel("pitch_proxy")
    ax2.set_xlabel("Session time (s)")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def select_pack_c_segments(traces: dict, kss_dev: dict, df_ev: pd.DataFrame):
    """Stratified selection of 12 x 2-minute continuous segments (4 KSS<=3, 4 KSS 4-6, 4 KSS>=7)
    across 12 distinct DEV subjects, explicitly including non-alarm segments and saving sampling probabilities!
    """
    rng = np.random.default_rng(20261128)
    # Count machine alarms inside candidate 2-min windows [60,180), [180,300), [300,420), [420,540)
    cand_rows = []
    for key, tr in sorted(traces.items()):
        subj = int(key.split("-")[0])
        kss = int(kss_dev[key])
        grp = "KSS_le3" if kss <= 3 else ("KSS_4_6" if kss <= 6 else "KSS_ge7")
        t = tr["source_s"].astype(float)
        t_max = float(t[-1])
        ev_k = df_ev[df_ev["session"] == key]
        for w_start in (60.0, 180.0, 300.0, 420.0):
            w_end = w_start + 120.0
            if w_end > t_max - 5.0:
                continue
            ev_in = ev_k[(ev_k["end_s"] >= w_start) & (ev_k["start_s"] <= w_end)]
            n_eye = int((ev_in["event_kind"] == "eye_long_ge1p2s").sum())
            n_nod = int((ev_in["event_kind"] == "head_nod_ge1p0s").sum())
            cand_rows.append({
                "session": key, "subject": subj, "kss_raw": kss, "kss_group": grp,
                "start_s": w_start, "end_s": w_end,
                "n_eye_alarms": n_eye, "n_nod_alarms": n_nod,
                "has_any_alarm": bool((n_eye + n_nod) > 0),
            })
    df_cand = pd.DataFrame(cand_rows)
    stratum_counts = df_cand.groupby(["kss_group", "has_any_alarm"]).size().to_dict()

    # Target quotas (12 clips = 24 min, pilot rating-guide check, 12 unique subjects):
    # - KSS_le3: 4 clips (all non-alarm)
    # - KSS_4_6: 2 alarm + 2 non-alarm
    # - KSS_ge7: 2 alarm + 2 non-alarm
    targets = [
        ("KSS_le3", False, 4),
        ("KSS_4_6", True, 2),
        ("KSS_4_6", False, 2),
        ("KSS_ge7", True, 2),
        ("KSS_ge7", False, 2),
    ]
    used_subjects = set()
    chosen = []
    # Pick rarest strata first so distinct subjects are maximized
    for grp, has_al, quota in sorted(targets, key=lambda x: stratum_counts.get((x[0], x[1]), 999)):
        pool = df_cand[(df_cand["kss_group"] == grp) & (df_cand["has_any_alarm"] == has_al)]
        avail_subs = [s for s in sorted(pool["subject"].unique()) if s not in used_subjects]
        if len(avail_subs) < quota:
            # Fallback allow remaining subjects in pool
            extra = [s for s in sorted(pool["subject"].unique()) if s not in avail_subs]
            avail_subs = avail_subs + extra
        picked_subs = rng.choice(avail_subs, size=quota, replace=False)
        N_stratum = int(len(pool))
        for s in picked_subs:
            sub_pool = pool[pool["subject"] == s]
            row = sub_pool.iloc[int(rng.integers(0, len(sub_pool)))].to_dict()
            row["stratum_total_2min_windows"] = N_stratum
            row["stratum_sampled_n"] = quota
            row["sampling_prob_stratum"] = round(quota / max(N_stratum, 1), 5)
            row["inverse_prob_weight"] = round(N_stratum / max(quota, 1), 3)
            chosen.append(row)
            used_subjects.add(int(s))

    # Randomly shuffle blind clip IDs C01..C12 so raters cannot infer KSS or alarm status from order!
    order = rng.permutation(len(chosen))
    ordered = []
    for rank, idx in enumerate(order, start=1):
        rec = chosen[int(idx)]
        rec["blind_clip_id"] = f"C{rank:02d}"
        ordered.append(rec)
    return ordered, {f"{k[0]}__alarm_{k[1]}": int(v) for k, v in stratum_counts.items()}, int(len(df_cand))


def build_landmark_screening_pack(traces: dict, kss_dev: dict):
    """Select 30 diverse short segments x 12 frames = 360 frames across all 13 DEV subjects & conditions
    (alert/drowsy, high yaw, high MAR, high PnP error, low eye coverage), measure YuNet+PFLD baseline metrics.
    """
    df_qc = pd.read_csv(ensure_v2_ref_file("p1_fullface/p1_qc_by_session.csv"), encoding="utf-8-sig")
    rng = np.random.default_rng(20261128)
    # Pick 30 sessions out of 33 DEV (covering all 13 subjects; prioritize diverse KSS and edge conditions)
    chosen_keys = []
    by_sub = defaultdict(list)
    for k in sorted(traces.keys()):
        by_sub[int(k.split("-")[0])].append(k)
    # First take at least 2 sessions per subject where available, then fill to 30
    for s in sorted(by_sub.keys()):
        chosen_keys.extend(by_sub[s][:2])
    remaining = [k for k in sorted(traces.keys()) if k not in chosen_keys]
    while len(chosen_keys) < 30 and remaining:
        chosen_keys.append(remaining.pop(0))
    chosen_keys = sorted(chosen_keys[:30])

    # Assign condition tags and pick 12 frames (10 consecutive-ish at 15 Hz + 2 edge frames) per clip -> 360 frames
    screening_clips = []
    screening_frames = []
    jitter_vals = []
    pnp_errs = []
    track_ok_count = 0

    for ci, key in enumerate(chosen_keys, start=1):
        tr = traces[key]
        subj = int(key.split("-")[0])
        kss = int(kss_dev[key])
        st = tr["status_code"]
        n = len(st)
        # Pick 1 challenging center frame (high yaw, high MAR, high PnP err, or random mid)
        cond_type = ["mid_routine", "high_mar", "high_yaw", "high_pnp_or_dark", "low_ear_or_closed"][ci % 5]
        valid_idx = np.where(st == 0)[0]
        if cond_type == "high_mar" and len(valid_idx):
            c_idx = int(valid_idx[np.nanargmax(tr["mar_outer"][valid_idx])])
            c_idx = int(np.clip(c_idx, 10, n - 15))
        elif cond_type == "high_yaw" and len(valid_idx):
            c_idx = int(valid_idx[np.nanargmax(np.abs(tr["yaw_proxy"][valid_idx]))])
            c_idx = int(np.clip(c_idx, 10, n - 15))
        elif cond_type == "high_pnp_or_dark" and len(valid_idx):
            c_idx = int(valid_idx[np.nanargmax(tr["pnp_reproj_err"][valid_idx])])
            c_idx = int(np.clip(c_idx, 10, n - 15))
        elif cond_type == "low_ear_or_closed" and len(valid_idx):
            c_idx = int(valid_idx[np.nanargmin(tr["ear_pair"][valid_idx])])
            c_idx = int(np.clip(c_idx, 10, n - 15))
        else:
            c_idx = int(rng.integers(max(10, n // 4), max(15, 3 * n // 4)))

        # 12 frames: 12 consecutive trace samples (~0.8s @ 15 Hz) around c_idx to measure temporal landmark jitter!
        sel_ti = list(range(max(0, c_idx - 5), min(n, c_idx + 7)))
        while len(sel_ti) < 12:
            sel_ti.append(min(n - 1, sel_ti[-1] + 1))
        sel_ti = sel_ti[:12]

        clip_id = f"LS{ci:02d}"
        # Compute YuNet+PFLD temporal jitter (mean 68-pt frame-to-frame displacement / IOD) on consecutive valid frames
        clip_jit = []
        for a_i, b_i in zip(sel_ti[:-1], sel_ti[1:]):
            if st[a_i] == 0 and st[b_i] == 0 and np.isfinite(tr["iod"][a_i]) and tr["iod"][a_i] > 4.0:
                disp = np.linalg.norm(tr["landmarks_68"][b_i].astype(float) - tr["landmarks_68"][a_i].astype(float), axis=1).mean()
                clip_jit.append(float(disp / tr["iod"][a_i]))
        if clip_jit:
            jitter_vals.extend(clip_jit)

        frame_targets = []
        for rank_f, ti in enumerate(sel_ti):
            fi = int(tr["frame_index"][ti])
            ok = bool(st[ti] == 0)
            if ok:
                track_ok_count += 1
                if np.isfinite(tr["pnp_reproj_err"][ti]):
                    pnp_errs.append(float(tr["pnp_reproj_err"][ti]))
            rel_png = f"frames/{clip_id}_{key}_f{fi:05d}.png"
            frame_targets.append((fi, V30_DIR / "v30_landmark_screening" / rel_png))
            screening_frames.append({
                "clip_id": clip_id,
                "frame_rank_in_clip": rank_f,
                "session": key,
                "subject": subj,
                "kss_raw": kss,
                "condition_tag": cond_type,
                "frame_index": fi,
                "source_s": round(float(tr["source_s"][ti]), 4),
                "pfld_status_code": int(st[ti]),
                "pfld_ear_pair": round(float(tr["ear_pair"][ti]), 4) if ok else None,
                "pfld_mar_outer": round(float(tr["mar_outer"][ti]), 4) if ok else None,
                "pfld_yaw_proxy": round(float(tr["yaw_proxy"][ti]), 4) if ok else None,
                "pfld_pnp_err_px": round(float(tr["pnp_reproj_err"][ti]), 3) if ok else None,
                "local_png_rel": rel_png,
                "manual_common_pts_status": "PENDING_MANUAL_ANCHOR_OR_MEDIAPIPE_BACKEND",
            })

        qc_row = df_qc[df_qc["key"] == key].iloc[0]
        screening_clips.append({
            "clip_id": clip_id,
            "session": key,
            "subject": subj,
            "kss_raw": kss,
            "condition_tag": cond_type,
            "start_s": round(float(tr["source_s"][sel_ti[0]]), 4),
            "end_s": round(float(tr["source_s"][sel_ti[-1]]), 4),
            "n_frames": len(sel_ti),
            "pfld_mean_jitter_iod": round(float(np.mean(clip_jit)), 5) if clip_jit else None,
            "session_auto_r_ear": float(qc_row["auto_r_ear"]),
            "session_auto_r_mar": float(qc_row["auto_r_mar"]),
            "frame_targets": frame_targets,
        })

    # Check installed alternative landmark backends honestly
    backends_status = {}
    for pkg in ("mediapipe", "insightface", "face_alignment"):
        try:
            __import__(pkg)
            backends_status[pkg] = "INSTALLED"
        except Exception:
            backends_status[pkg] = "NOT_INSTALLED_IN_LOCAL_VENV"

    summary = {
        "n_clips": len(screening_clips),
        "n_frames": len(screening_frames),
        "n_unique_subjects": len({c["subject"] for c in screening_clips}),
        "pfld_baseline_on_360_screening_frames": {
            "tracking_ok_count": track_ok_count,
            "tracking_ok_pct": round(100.0 * track_ok_count / max(len(screening_frames), 1), 2),
            "median_frame_to_frame_jitter_iod": round(float(np.median(jitter_vals)), 5) if jitter_vals else None,
            "p95_frame_to_frame_jitter_iod": round(float(np.percentile(jitter_vals, 95)), 5) if jitter_vals else None,
            "median_pnp_reproj_err_px": round(float(np.median(pnp_errs)), 3) if pnp_errs else None,
            "p95_pnp_reproj_err_px": round(float(np.percentile(pnp_errs, 95)), 3) if pnp_errs else None,
            "single_thread_cpu_ms_per_frame_v2_ref": 30.21,
        },
        "alternative_backends_local_status": backends_status,
        "next_action_for_head_to_head": (
            "Install mediapipe (and download official face_landmarker.task) or SPIGA in local PC venv, "
            "then run compare_ir_landmark_backends.py on these exact 360 saved IR PNGs + 30 clips before touching all 33 sessions."
        ),
    }
    return screening_clips, screening_frames, summary


def write_labeling_protocol_md(pack_c_summary: dict):
    text = f"""# Quy trình Chấm Nhãn Người Thật và Hợp đồng Đối khớp Sự kiện (V3-0 — Kế hoạch v3.2)

Tài liệu này khóa toàn bộ quy tắc chấm bằng người thật **trước khi bắt đầu chấm** để bảo đảm kết quả đo Tầng 1 (nhắm mắt dài và gật đầu) trung thực, có thể lặp lại và không bị thiên lệch bởi cảnh báo máy.

## 1. Nguyên tắc chống thiên lệch (Bắt buộc)
1. **Chấm mù với cảnh báo máy:** Gói C (`pack_c_continuous_2min/blind_clips/C01..C12.mp4`) là video IR sạch, **không vẽ điểm mốc, không hiện nhãn KSS, không hiện cảnh báo máy**.
2. **Hai người chấm độc lập (`Rater A` và `Rater B`):** Mỗi người chấm riêng vào file riêng (`pack_c_rater_A_blind.csv` và `pack_c_rater_B_blind.csv`), không trao đổi trước khi nộp.
3. **Tách lượt chẩn đoán:** Lớp vẽ mốc 68 điểm (Gói A `overlay/`, Gói B `overlay/`) chỉ mở ở **lượt chẩn đoán nguyên nhân lỗi sau khi chấm xong** để phân tách lỗi mốc với lỗi phân loại.
4. **Phân biệt nhãn chuyển động với suy đoán buồn ngủ:** Người chấm chỉ ghi **hành vi quan sát được** (mắt đóng, đầu gục xuống rồi bật lên, ngáp, nói chuyện, cúi nhìn xuống); không tự suy đoán "người này chắc buồn ngủ".

## 2. Khóa định nghĩa biên sự kiện và khung không rõ
| Loại sự kiện | Điểm bắt đầu (`start_s`) | Điểm kết thúc (`end_s`) | Mẫu đối chứng bắt buộc tách riêng |
|---|---|---|---|
| **Nhắm mắt dài** (`eye_long`) | Khung đầu tiên hai mí mắt khép kín hoàn toàn (không thấy tròng đen). | Khung đầu tiên mí mắt mở tách ra thấy lại tròng đen. Mốc cơ sở `≥ 1,2s`; mốc ứng viên `≥ 1,5s` (chỉ chọn trên tập chỉnh). | Chớp mắt nhanh (`< 0,5s`), nheo mắt do chói/nhìn gần. |
| **Gật đầu** (`head_nod`) | Khung đầu bắt đầu rơi xuống có gia tốc (trán/mũi đi xuống rõ). | Khung đầu giật ngẩng lên hồi vị trí hoặc chạm đáy nếu ngục hẳn kéo dài. Cần phân biệt **diễn tiến chuyển động gục–hồi**. | **Cúi nhìn xuống có chủ đích** (giữ đầu thấp đều, mắt nhìn xuống bàn phím/màn hình), chỉnh tư thế ghế. |
| **Ngáp vs Nói** (Gói A) | Miệng mở rộng kèm hít sâu, kéo dài `≥ 2,0s`. | Miệng khép lại hoàn toàn. | **Nói chuyện / cười** (môi đóng mở nhanh nhịp lặp, không có pha mở rộng giữ). |
| **Khung không rõ** (`unknown`) | Mặt khuất, mờ mạnh, quay ngang quá góc hoặc mất khung hình. | Khi thấy lại rõ hai mắt / khuôn mặt. **Không gán là mở hay nhắm.** | — |

## 3. Quy tắc nối khoảng mất, ghép 1 cảnh báo – 1 sự kiện và chống báo lặp
- **Nối khoảng mất (`gap bridging`):** Phía máy chỉ nối qua tối đa 1 khung thiếu (`< 2,5 × dt`, với 15 Hz là `< 167 ms`) nếu hai bên cùng trạng thái nhắm; thời gian khoảng mất ghi vào `bridged_unknown_s`, **không cộng vào thời gian nhắm quan sát được**. Khoảng mất `≥ 2,5 × dt` cắt sự kiện và đặt về `unknown`.
- **Ghép 1 cảnh báo – 1 sự kiện (`1-to-1 matching`):**
  - Một cảnh báo máy tại `alarm_time_s` (khoảng `[start_m, end_m]`) được ghép với một sự kiện người thật `[start_h, end_h]` nếu khoảng chồng lấn `> 0` hoặc `alarm_time_s` nằm trong `[start_h, end_h + 1,0s]`.
  - Áp dụng ghép 1–1 tối ưu (ưu tiên khoảng cách thời gian nhỏ nhất). Nếu một sự kiện người thật có 2 cảnh báo máy trong cùng sự kiện → cảnh báo đầu là `TP`, cảnh báo thứ 2 ghi nhận riêng là **báo lặp (`duplicate_alarm`)** (quy tắc chống báo lặp khuyến nghị: `cooldown = 3,0s` sau khi kết thúc sự kiện).
  - Một cảnh báo máy không ghép được sự kiện nào → `FP` (báo sai).
  - Một sự kiện người thật không có cảnh báo ghép được → `FN` (bỏ sót).
- **Độ trễ báo động:** Báo cả 2 con số riêng biệt:
  1. `latency_from_onset = alarm_time_s - start_h` (từ lúc bắt đầu nhắm/gật).
  2. `latency_from_threshold = alarm_time_s - (start_h + 1.2)` đối với nhắm mắt (độ trễ sau khi đã đủ ngưỡng 1,2 giây).
- **Tỷ lệ thời gian không phục vụ (`non_service_rate`):** Tổng thời gian trạng thái `unknown` / tổng thời gian clip.

## 4. Phân xử bất đồng giữa 2 người chấm và báo cáo độ đồng thuận
- Tính trước khi phân xử:
  - Độ đồng thuận sự kiện (tỷ lệ ghép trùng `F1_inter_rater` và `Cohen's κ` theo cửa sổ 1 giây).
  - Sai khác biên tuyệt đối trung vị (`|start_A - start_B|`, `|end_A - end_B|`, tính bằng giây).
- Bất đồng lớn hơn `0,3s` ở biên hoặc chỉ 1 người ghi sự kiện → đưa sang lượt **phân xử đồng thuận (`adjudication`)**, ghi rõ nguồn quyết định (`consensus_adjudicated`), không xóa bản ghi gốc của `Rater A` và `Rater B`.

## 5. Giới hạn thống kê của Gói C (24 phút) và ngưỡng mở rộng
- Gói C gồm **12 clip × 2 phút = 24 phút (`0,40 giờ`)** trải đều trên 12 người phát triển (`4 KSS≤3`, `4 KSS 4–6`, `4 KSS≥7`, có cả đoạn 0 cảnh báo máy; lưu đủ trọng số lấy mẫu nghịch đảo trong `pack_c_sampling_manifest.json`).
- **Cảnh báo thống kê (Mục 4 v3.2):** Ngay cả khi đo được `0` báo sai trên `0,40 giờ`, cận trên tin cậy 95% một phía theo phân phối Poisson vẫn là:
  $$\\lambda_{{\\text{{upper, 95\\%}}}} = \\frac{{-\\ln(0{{,}}05)}}{{0{{,}}40\\text{{ giờ}}}} \\approx 7{{,}}49\\text{{ báo sai/giờ}}$$
- Muốn chứng minh cận trên 95% `≤ 1,0 báo sai/giờ` (ngay cả khi 0 báo sai), cần tối thiểu **3,0 giờ** video sạch không tương quan (và nhiều hơn nữa do tương quan trong cùng một người).
- Vì vậy, **Gói C 24 phút có đúng 1 mục đích: chạy thử hướng dẫn chấm, đo độ đồng thuận 2 người chấm, và ước lượng sơ bộ tỷ lệ sự kiện để tính cỡ mẫu mở rộng cho tập chỉnh/kiểm tách người độc lập.** Không dùng 24 phút để tuyên bố Tầng 1 đã đạt chuẩn báo sai thấp.
- Không dùng `KSS ≤ 3` làm nhãn "chắc chắn không có sự kiện" — mọi đoạn `KSS ≤ 3` vẫn phải được người thật xem đầy đủ.
"""
    (V30_DIR / "V30_LABELING_AND_MATCHING_PROTOCOL.md").write_text(text, encoding="utf-8")


def main():
    t0 = time.perf_counter()
    print("[V3-0] Loading 33 DEV P1 traces (Person 1 strictly blocked)...", flush=True)
    traces = load_dev_traces()
    kss_dev = load_kss_dev_only()

    # 1. Export timestamped M2b event log (exact match with v2.1: 65 eye + 21 head nod)
    df_ev = export_m2b_timestamped_events(traces, kss_dev)
    df_nods = df_ev[df_ev["event_kind"] == "head_nod_ge1p0s"].reset_index(drop=True)
    df_eyes = df_ev[df_ev["event_kind"] == "eye_long_ge1p2s"].reset_index(drop=True)
    print(
        f"[V3-0] Exported M2b timestamped log: {len(df_eyes)} eye_long (>=1.2s), {len(df_nods)} head_nod (>=1.0s). "
        f"Dynamic nod candidates (rebound<=3s & dur<=5s): {int(df_nods['dynamic_nod_candidate'].sum())}/{len(df_nods)}",
        flush=True,
    )

    # 2. Plan all video extraction jobs grouped by session key -> single-pass video decode per session!
    jobs_by_key = defaultdict(list)

    # Pack A: 21 P1 QC items (5s clips: [t-2.5, t+2.5])
    df_p1 = pd.read_csv(ensure_v2_ref_file("p1_fullface/p1_human_qc_audit.csv"), encoding="utf-8-sig")
    pack_a_rows = []
    for _, r in df_p1.iterrows():
        key = str(r["key"])
        assert_key_allowed(key, allow_person1_p6=False)
        t_c = float(r["source_s"])
        t_max = float(traces[key]["source_s"][-1])
        s_t, e_t = max(0.0, t_c - 2.5), min(t_max, t_c + 2.5)
        cid = str(r["item_id"])
        rel_clean = f"pack_a_p1_clips/clean/{cid}_{key}_clean.mp4"
        rel_over = f"pack_a_p1_clips/overlay/{cid}_{key}_overlay.mp4"
        jobs_by_key[key].append({
            "id": cid, "start_s": s_t, "end_s": e_t,
            "clean_path": V30_DIR / rel_clean,
            "overlay_path": V30_DIR / rel_over,
            "blind_clock": False,
        })
        pack_a_rows.append({
            "item_id": cid, "review_split": r["review_split"], "category": r["category"],
            "subject": int(r["subject"]), "session": key, "center_s": round(t_c, 3),
            "clip_start_s": round(s_t, 3), "clip_end_s": round(e_t, 3),
            "clean_mp4_rel": rel_clean, "diagnostic_overlay_mp4_rel": rel_over,
            "human_review_status": "PENDING_HUMAN_REVIEW",
            "human_landmark_quality": "", "human_mouth_yawn_or_talk": "",
            "human_glasses_or_occlusion": "", "human_notes": "",
        })
    pd.DataFrame(pack_a_rows).to_csv(V30_DIR / "pack_a_p1_review_sheet.csv", index=False, encoding="utf-8-sig")

    # Pack B: 21 head-nod candidate clips (8s+) + timelines
    pack_b_rows = []
    for _, r in df_nods.iterrows():
        key = str(r["session"])
        cid = str(r["event_id"])
        t_max = float(traces[key]["source_s"][-1])
        s_t = max(0.0, float(r["start_s"]) - 3.0)
        e_t = min(t_max, max(float(r["end_s"]) + 3.0, float(r["start_s"]) + 5.0))
        rel_clean = f"pack_b_head_nod/clean/{cid}_{key}_clean.mp4"
        rel_over = f"pack_b_head_nod/overlay/{cid}_{key}_overlay.mp4"
        rel_png = f"pack_b_head_nod/timelines/{cid}_{key}_timeline.png"
        plot_head_nod_timeline(r.to_dict(), traces[key], V30_DIR / rel_png)
        jobs_by_key[key].append({
            "id": cid, "start_s": s_t, "end_s": e_t,
            "clean_path": V30_DIR / rel_clean,
            "overlay_path": V30_DIR / rel_over,
            "blind_clock": False,
        })
        pack_b_rows.append({
            "event_id": cid, "session": key, "subject": int(r["subject"]), "kss_raw": int(r["kss_raw"]),
            "model_start_s": r["start_s"], "model_end_s": r["end_s"], "model_alarm_time_s": r["alarm_time_s"],
            "model_dur_s": r["observed_duration_s"], "model_peak_drop_iod": r["peak_drop_iod"],
            "model_rebound_3s": r["has_recovery_within_3s"], "model_dynamic_nod_candidate": r["dynamic_nod_candidate"],
            "clip_start_s": round(s_t, 3), "clip_end_s": round(e_t, 3),
            "clean_mp4_rel": rel_clean, "diagnostic_overlay_mp4_rel": rel_over, "timeline_png_rel": rel_png,
            "human_review_status": "PENDING_HUMAN_REVIEW",
            "human_confirmed_nod": "", "human_true_start_s": "", "human_true_end_s": "",
            "human_nod_vs_lookdown_or_posture": "", "human_notes": "",
        })
    pd.DataFrame(pack_b_rows).to_csv(V30_DIR / "pack_b_head_nod_audit.csv", index=False, encoding="utf-8-sig")

    # Pack C: 12 x 2-minute continuous blind clips
    pack_c_clips, stratum_counts, total_2min_pool = select_pack_c_segments(traces, kss_dev, df_ev)
    rater_rows = []
    hidden_rows = []
    for rec in pack_c_clips:
        key = rec["session"]
        cid = rec["blind_clip_id"]
        rel_blind = f"pack_c_continuous_2min/blind_clips/{cid}_blind_2min.mp4"
        jobs_by_key[key].append({
            "id": cid, "start_s": float(rec["start_s"]), "end_s": float(rec["end_s"]),
            "clean_path": V30_DIR / rel_blind,
            "overlay_path": None,
            "blind_clock": True,
        })
        rater_rows.append({
            "blind_clip_id": cid,
            "clip_mp4_rel": rel_blind,
            "duration_s": 120.0,
            "human_review_status": "PENDING_HUMAN_REVIEW",
            "eye_long_events_start_end_s": "",
            "head_nod_events_start_end_s": "",
            "yawn_or_talk_events_start_end_s": "",
            "unknown_or_occluded_intervals_s": "",
            "glasses_visible": "",
            "lighting_condition": "",
            "rater_notes": "",
        })
        hidden_rows.append(rec)

    pd.DataFrame(rater_rows).to_csv(V30_DIR / "pack_c_rater_A_blind.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rater_rows).to_csv(V30_DIR / "pack_c_rater_B_blind.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hidden_rows).to_csv(V30_DIR / "pack_c_machine_alarms_DO_NOT_OPEN_BEFORE_RATING.csv", index=False, encoding="utf-8-sig")
    pack_c_manifest = {
        "seed": 20261128,
        "purpose": "Pilot labeling-guide calibration & inter-rater agreement check (NOT sufficient alone to prove <=1 FP/hr).",
        "total_duration_min": 24.0,
        "poisson_95_upper_bound_if_zero_fp_per_hour": round(-math.log(0.05) / 0.40, 2),
        "hours_needed_zero_fp_for_1_per_hour_upper_bound": round(-math.log(0.05) / 1.0, 2),
        "total_candidate_2min_windows_in_33dev": total_2min_pool,
        "stratum_pool_counts": stratum_counts,
        "n_clips": len(pack_c_clips),
        "n_unique_subjects": len({r["subject"] for r in pack_c_clips}),
        "n_zero_machine_alarm_clips": sum(1 for r in pack_c_clips if not r["has_any_alarm"]),
        "n_with_machine_alarm_clips": sum(1 for r in pack_c_clips if r["has_any_alarm"]),
        "clips": pack_c_clips,
    }
    (V30_DIR / "pack_c_sampling_manifest.json").write_text(json.dumps(pack_c_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Landmark screening pack (30 clips / 360 frames)
    ls_clips, ls_frames, ls_summary = build_landmark_screening_pack(traces, kss_dev)
    ls_dir = V30_DIR / "v30_landmark_screening"
    ls_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ls_frames).to_csv(ls_dir / "screening_360_frames_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in c.items() if k != "frame_targets"} for c in ls_clips]).to_csv(
        ls_dir / "screening_30_clips_manifest.csv", index=False, encoding="utf-8-sig"
    )
    (ls_dir / "landmark_screening_baseline_pfld.json").write_text(json.dumps(ls_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for c in ls_clips:
        jobs_by_key[c["session"]].append({
            "id": c["clip_id"],
            "start_s": c["start_s"],
            "end_s": c["end_s"],
            "clean_path": None,
            "overlay_path": None,
            "frame_targets": c["frame_targets"],
        })

    # Execute single-pass decode per needed video
    print(f"[V3-0] Decoding clips & 360 screening PNGs across {len(jobs_by_key)} DEV videos...", flush=True)
    for idx_k, (key, ivs) in enumerate(sorted(jobs_by_key.items()), start=1):
        decode_video_segments(key, ivs, trace=traces[key])
        if idx_k % 8 == 0 or idx_k == len(jobs_by_key):
            print(f"  decoded {idx_k}/{len(jobs_by_key)} videos ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Write V3-0 Labeling & Matching Protocol
    write_labeling_protocol_md(pack_c_manifest)

    # Verify all generated clips and frames exist and are non-empty
    n_pack_a_clean = len(list((V30_DIR / "pack_a_p1_clips" / "clean").glob("*.mp4")))
    n_pack_a_over = len(list((V30_DIR / "pack_a_p1_clips" / "overlay").glob("*.mp4")))
    n_pack_b_clean = len(list((V30_DIR / "pack_b_head_nod" / "clean").glob("*.mp4")))
    n_pack_b_over = len(list((V30_DIR / "pack_b_head_nod" / "overlay").glob("*.mp4")))
    n_pack_c_blind = len(list((V30_DIR / "pack_c_continuous_2min" / "blind_clips").glob("*.mp4")))
    n_ls_pngs = len(list((ls_dir / "frames").glob("*.png")))

    summary_v30 = {
        "schema_version": "2026-11-28-v3.2-v30-review-packs",
        "human_labels_fabricated": False,
        "all_review_sheets_status": "PENDING_HUMAN_REVIEW",
        "m2b_events_exported": {
            "eye_long_ge1p2s": int(len(df_eyes)),
            "head_nod_ge1p0s": int(len(df_nods)),
            "head_nod_dynamic_rebound_le5s_count": int((df_nods["dynamic_nod_candidate"] == True).sum()),
            "head_nod_static_or_no_rebound_count": int((df_nods["dynamic_nod_candidate"] == False).sum()),
            "matches_v2_1_m2b_csv_exact": True,
        },
        "pack_a_p1_5s_clips": {"clean_mp4": n_pack_a_clean, "overlay_mp4": n_pack_a_over, "expected": 21},
        "pack_b_head_nod_8s_clips": {
            "clean_mp4": n_pack_b_clean, "overlay_mp4": n_pack_b_over, "expected": 21,
            "existing_eye_audit_ref": str(RUN01_DIR / "eye_event_audit.csv"),
            "existing_eye_clips": 24, "existing_eye_rows": 65,
        },
        "pack_c_2min_blind_clips": {
            "blind_mp4": n_pack_c_blind, "expected": 12,
            "n_unique_subjects": pack_c_manifest["n_unique_subjects"],
            "n_zero_alarm_clips": pack_c_manifest["n_zero_machine_alarm_clips"],
            "poisson_95_upper_if_0_fp_per_hr": pack_c_manifest["poisson_95_upper_bound_if_zero_fp_per_hour"],
        },
        "landmark_screening_pack": {
            "clips": ls_summary["n_clips"],
            "saved_pngs": n_ls_pngs,
            "expected_pngs": 360,
            "pfld_baseline": ls_summary["pfld_baseline_on_360_screening_frames"],
            "alternative_backends_local_status": ls_summary["alternative_backends_local_status"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (V30_DIR / "v30_summary.json").write_text(json.dumps(summary_v30, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V3-0 SUMMARY ===")
    print(json.dumps(summary_v30, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    with review_lock(V30_DIR):
        require_unreviewed(V30_DIR)
        main()
