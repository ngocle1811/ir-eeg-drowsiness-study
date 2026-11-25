"""S0 Feasibility & Holdout History Audit (strictly excludes Person 1 raw data)."""
import csv
import datetime
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyedflib

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DATA = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
OUT.mkdir(parents=True, exist_ok=True)

DEV_SUBJECTS = list(range(2, 15))  # 2..14
HOLDOUT_SUBJECTS = [1]


def nearest_indices(sorted_arr, queries):
    idx = np.searchsorted(sorted_arr, queries)
    idx = np.clip(idx, 0, len(sorted_arr) - 1)
    prev = np.clip(idx - 1, 0, len(sorted_arr) - 1)
    choose_prev = np.abs(sorted_arr[prev] - queries) < np.abs(sorted_arr[idx] - queries)
    return np.where(choose_prev, prev, idx)


def parse_pvt_dt(s):
    return datetime.datetime.strptime(s.strip(), "%Y-%m-%d_%H.%M.%S.%f")


def parse_pvt_file(path):
    """Parse DROZY pvt-rt CSV file."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    start_dt = parse_pvt_dt(lines[0])
    events = []
    seen_pairs = set()
    anomalies = Counter()
    prev_stim = None
    for row_idx, ln in enumerate(lines[1:], start=1):
        parts = ln.split(";")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            anomalies["malformed_or_missing_field"] += 1
            events.append({"idx": row_idx, "valid": False, "reason": "malformed_or_missing_field"})
            continue
        try:
            stim_dt = parse_pvt_dt(parts[0])
            resp_dt = parse_pvt_dt(parts[1])
        except Exception:
            anomalies["parse_error"] += 1
            events.append({"idx": row_idx, "valid": False, "reason": "parse_error"})
            continue
        stim_s = (stim_dt - start_dt).total_seconds()
        resp_s = (resp_dt - start_dt).total_seconds()
        rt_s = resp_s - stim_s
        pair_key = (parts[0].strip(), parts[1].strip())
        if pair_key in seen_pairs:
            anomalies["duplicate_row"] += 1
            events.append({"idx": row_idx, "stim_s": stim_s, "resp_s": resp_s, "rt_s": rt_s, "valid": False, "reason": "duplicate_row"})
            continue
        seen_pairs.add(pair_key)
        if prev_stim is not None and stim_s <= prev_stim:
            anomalies["non_monotonic_stim"] += 1
        prev_stim = stim_s
        if rt_s <= 0:
            anomalies["non_positive_rt"] += 1
            events.append({"idx": row_idx, "stim_s": stim_s, "resp_s": resp_s, "rt_s": rt_s, "valid": False, "reason": "non_positive_rt"})
            continue
        if rt_s < 0.100:
            anomalies["false_start_lt_100ms"] += 1
            # Still record as valid=False or flag? Let's flag false starts < 100ms separately and see how many exist!
        if stim_s < 0:
            anomalies["negative_stim_s"] += 1
            events.append({"idx": row_idx, "stim_s": stim_s, "resp_s": resp_s, "rt_s": rt_s, "valid": False, "reason": "negative_stim_s"})
            continue
        events.append({
            "idx": row_idx,
            "stim_s": stim_s,
            "resp_s": resp_s,
            "rt_s": rt_s,
            "valid": True,
            "false_start_lt_100ms": rt_s < 0.100,
            "reason": "ok",
        })
    return start_dt, events, dict(anomalies)


def check_edf_sync_and_pvt(key, ts_arr, pvt_events):
    edf_path = DATA / "psg" / f"{key}.edf"
    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    eeg_chs = ["Fz", "Cz", "C3", "C4", "Pz"]
    has_5ch = all(ch in labels for ch in eeg_chs)
    dims = {ch: f.getPhysicalDimension(labels.index(ch)) for ch in eeg_chs if ch in labels}
    fs_eeg = float(f.getSampleFrequency(labels.index("Fz"))) if "Fz" in labels else 0.0
    duration_s = float(f.getFileDuration())

    # Cam-Sync
    cam_idx = labels.index("Cam-Sync")
    cam_sig = f.readSignal(cam_idx)
    cam_fs = float(f.getSampleFrequency(cam_idx))
    cam_edges = (np.flatnonzero(np.diff(cam_sig > 0) != 0) + 1) / cam_fs
    vid_s = ts_arr[:, -1] / 1000.0
    ix = nearest_indices(cam_edges, vid_s)
    delta = cam_edges[ix] - vid_s
    cam_offset_ms = float(np.median(delta) * 1000.0)
    cam_p95_ms = float(np.quantile(np.abs(delta), 0.95) * 1000.0)
    cam_unique = float(len(np.unique(ix)) / len(vid_s))

    # Cam-Sync drift in thirds: [0,200), [200,400), [400,600]
    thirds_cam = []
    for lo, hi in [(0, 200), (200, 400), (400, 650)]:
        m = (vid_s >= lo) & (vid_s < hi)
        if m.sum() > 0:
            thirds_cam.append(round(float(np.median(delta[m]) * 1000.0), 3))
        else:
            thirds_cam.append(None)

    # PVT channel in EDF: +3V when stimulus appears, -3V when subject reacts
    pvt_idx = labels.index("PVT")
    pvt_sig = f.readSignal(pvt_idx)
    pvt_fs = float(f.getSampleFrequency(pvt_idx))
    pvt_min, pvt_max = float(pvt_sig.min()), float(pvt_sig.max())
    # Rising crossings (> 0 from <= 0) = stimulus onset; Falling crossings (<= 0 from > 0) = response
    pos = pvt_sig > 0
    rising = (np.flatnonzero((~pos[:-1]) & pos[1:]) + 1) / pvt_fs
    falling = (np.flatnonzero(pos[:-1] & (~pos[1:])) + 1) / pvt_fs

    valid_stims = np.array([e["stim_s"] for e in pvt_events if e["valid"]], dtype=float)
    valid_resps = np.array([e["resp_s"] for e in pvt_events if e["valid"]], dtype=float)

    pvt_sync = {
        "pvt_sig_min": round(pvt_min, 3),
        "pvt_sig_max": round(pvt_max, 3),
        "n_rising_edges": int(len(rising)),
        "n_falling_edges": int(len(falling)),
        "n_valid_csv_stims": int(len(valid_stims)),
    }
    if len(rising) > 0 and len(valid_stims) > 0:
        rix = nearest_indices(rising, valid_stims)
        rdelta = rising[rix] - valid_stims
        pvt_sync["stim_offset_ms"] = round(float(np.median(rdelta) * 1000.0), 3)
        pvt_sync["stim_p95_abs_ms"] = round(float(np.quantile(np.abs(rdelta), 0.95) * 1000.0), 3)
        pvt_sync["stim_max_abs_ms"] = round(float(np.max(np.abs(rdelta)) * 1000.0), 3)
        pvt_sync["stim_unique_frac"] = round(float(len(np.unique(rix)) / len(valid_stims)), 4)
        # Drift of PVT stimulus edges across thirds
        t3 = []
        for lo, hi in [(0, 200), (200, 400), (400, 650)]:
            m = (valid_stims >= lo) & (valid_stims < hi)
            t3.append(round(float(np.median(rdelta[m]) * 1000.0), 3) if m.sum() > 0 else None)
        pvt_sync["stim_offset_thirds_ms"] = t3
        pvt_sync["cam_minus_pvt_offset_ms"] = round(cam_offset_ms - pvt_sync["stim_offset_ms"], 3)
    if len(falling) > 0 and len(valid_resps) > 0:
        fix = nearest_indices(falling, valid_resps)
        fdelta = falling[fix] - valid_resps
        pvt_sync["resp_offset_ms"] = round(float(np.median(fdelta) * 1000.0), 3)
        pvt_sync["resp_p95_abs_ms"] = round(float(np.quantile(np.abs(fdelta), 0.95) * 1000.0), 3)
        pvt_sync["resp_unique_frac"] = round(float(len(np.unique(fix)) / len(valid_resps)), 4)

    f.close()
    return {
        "has_5ch_eeg": has_5ch,
        "eeg_dims": dims,
        "eeg_fs": fs_eeg,
        "eeg_duration_s": duration_s,
        "cam_edges": int(len(cam_edges)),
        "cam_offset_ms": round(cam_offset_ms, 3),
        "cam_p95_ms": round(cam_p95_ms, 3),
        "cam_unique_frac": round(cam_unique, 5),
        "cam_offset_thirds_ms": thirds_cam,
        "cam_sync_ok_legacy": bool(abs(cam_offset_ms) <= 20.0 and cam_p95_ms <= 30.0 and cam_unique >= 0.95),
        **pvt_sync,
    }


def compute_video_coverage_in_window(vid_s, left, right):
    """Fraction of [left, right) covered by frames assuming each frame holds up to min(next_gap, max_hold).
    Here use conservative 2.5*median_dt gap limit per S2 Section 5.2."""
    dt_med = float(np.median(np.diff(vid_s)))
    gap_limit = 2.5 * dt_med
    in_win = vid_s[(vid_s >= left) & (vid_s < right)]
    if len(in_win) == 0:
        return 0.0
    # Coverage: each interval between consecutive frames <= gap_limit counts; plus tail up to min(dt_med, right - last)
    diffs = np.diff(in_win)
    covered = float(np.sum(diffs[diffs < gap_limit]))
    # Add leading/trailing small margins if within gap_limit
    first_gap = in_win[0] - left
    if first_gap < gap_limit:
        covered += first_gap
    last_gap = right - in_win[-1]
    if last_gap < gap_limit:
        covered += last_gap
    return min(1.0, covered / (right - left))


def evaluate_cui_rt_labels(events, vid_s, eeg_duration_s, cam_offset_s, pvt_offset_s):
    """Apply exact S0 Section 3.2 Cui-inspired RT labeling rules."""
    valid = [e for e in events if e["valid"]]
    rts = np.array([e["rt_s"] for e in valid], dtype=float)
    alert_rt = float(np.percentile(rts, 5)) if len(rts) > 0 else float("nan")

    labeled_rows = []
    counts = Counter()
    for e in events:
        if not e["valid"]:
            counts["invalid_rt"] += 1
            continue
        t = e["stim_s"]
        local_rt = e["rt_s"]
        # Check [t-30, t) camera and EEG coverage
        has_30s_time = t >= 30.0
        cam_cov = compute_video_coverage_in_window(vid_s, t - 30.0, t) if has_30s_time else 0.0
        # EEG interval using cam_offset (for camera-EEG joint) and pvt_offset (for EEG alignment check)
        eeg_lo = t - 30.0 + pvt_offset_s
        eeg_hi = t + pvt_offset_s
        eeg_in_bounds = bool(has_30s_time and eeg_lo >= 0.0 and eeg_hi <= eeg_duration_s)

        # Cui 90s history rule: full 90s history (t >= 90) and >= 3 valid completed responses in [t-90, t)
        if t < 90.0:
            counts["excluded_lt_90s"] += 1
            cui_label = "excluded_lt_90s"
            global_rt = float("nan")
            n_hist = 0
        else:
            hist = [
                h["rt_s"] for h in valid
                if h["stim_s"] >= (t - 90.0) and h["stim_s"] < t and h["resp_s"] < t
            ]
            n_hist = len(hist)
            if n_hist < 3:
                counts["excluded_lt_3_hist"] += 1
                cui_label = "excluded_lt_3_hist"
                global_rt = float("nan")
            else:
                global_rt = float(np.mean(hist))
                if local_rt < 1.5 * alert_rt and global_rt < 1.5 * alert_rt:
                    cui_label = "0"
                    counts["cui_class_0"] += 1
                elif local_rt > 2.5 * alert_rt and global_rt > 2.5 * alert_rt:
                    cui_label = "1"
                    counts["cui_class_1"] += 1
                else:
                    cui_label = "ambiguous"
                    counts["cui_ambiguous"] += 1

        # Descriptive PVT standard lapse (>= 0.500s) for t >= 30s
        lapse_500 = int(local_rt >= 0.500) if has_30s_time else -1
        if has_30s_time:
            counts[f"lapse500_{lapse_500}"] += 1

        labeled_rows.append({
            "stim_idx": e["idx"],
            "stim_s": round(t, 4),
            "resp_s": round(e["resp_s"], 4),
            "local_rt": round(local_rt, 4),
            "alert_rt_session": round(alert_rt, 4),
            "global_rt_90s": round(global_rt, 4) if np.isfinite(global_rt) else "",
            "n_hist_90s": n_hist,
            "cui_label": cui_label,
            "lapse_500ms": lapse_500,
            "cam_cov_30s": round(cam_cov, 4),
            "eeg_in_bounds_30s": eeg_in_bounds,
            "false_start_lt_100ms": e["false_start_lt_100ms"],
        })

    return alert_rt, rts, counts, labeled_rows


def audit_historical_o():
    o_247_path = ROOT / "outputs" / "eye_learning_20261117_run02" / "current_O_final" / "all_label_windows.csv"
    o_win_json = ROOT / "outputs" / "eye_learning_20261117_run02" / "current_O_final" / "windows.json"
    o_185_path = ROOT / "outputs" / "teacher_student_current_O_20261118_run01" / "terra" / "coverage_windows.csv"
    post6_path = ROOT / "outputs" / "post_review_20261118_run01" / "data" / "real_windows.json"

    by_session_247 = defaultdict(lambda: Counter())
    by_session_185 = defaultdict(lambda: Counter())
    by_session_post6 = defaultdict(lambda: Counter())

    if o_win_json.exists():
        wins = json.loads(o_win_json.read_text(encoding="utf-8"))
        for w in wins:
            key = w.get("key") or f"{w['subject']}-{w['session']}"
            lbl = w.get("label") or w.get("human_O") or w.get("target") or w.get("class")
            by_session_247[key][str(lbl)] += 1

    if o_185_path.exists():
        with o_185_path.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if str(r.get("eligible", r.get("eeg_eligible", ""))).lower() in ("true", "1", "yes"):
                    key = r.get("key") or f"{r['subject']}-{r['session']}"
                    lbl = r.get("label") or r.get("human_label") or r.get("O_label") or r.get("target")
                    by_session_185[key][str(lbl)] += 1

    if post6_path.exists():
        p6 = json.loads(post6_path.read_text(encoding="utf-8"))
        items = p6 if isinstance(p6, list) else p6.get("windows", [])
        for w in items:
            key = w.get("key") or f"{w.get('subject')}-{w.get('session')}"
            lbl = w.get("label") or w.get("human_O") or w.get("O")
            by_session_post6[key][str(lbl)] += 1

    return by_session_247, by_session_185, by_session_post6


def audit_holdout_history():
    """Collect exact verified facts on Person 1 usage across historical repo artifacts (no raw P1 data opened)."""
    facts = {}

    # 1. outputs/training/splits.json (KSS 5s image CNN A/B/C)
    sp1 = ROOT / "outputs" / "training" / "splits.json"
    if sp1.exists():
        data = json.loads(sp1.read_text(encoding="utf-8"))
        facts["kss_image_5s_splits"] = [
            {
                "fold": f["fold"],
                "p1_role": (
                    "train" if 1 in f["train_subjects"] else
                    "validation" if 1 in f["validation_subjects"] else
                    "test" if 1 in f["test_subjects"] else "absent"
                ),
                "train_subjects": f["train_subjects"],
                "validation_subjects": f["validation_subjects"],
                "test_subjects": f["test_subjects"],
            }
            for f in data
        ]

    # 2. outputs/sequence_extension/training/splits.json (KSS 30s sequence CNN)
    sp2 = ROOT / "outputs" / "sequence_extension" / "training" / "splits.json"
    if sp2.exists():
        data = json.loads(sp2.read_text(encoding="utf-8"))
        facts["kss_sequence_30s_splits"] = [
            {
                "fold": f["fold"],
                "p1_role": (
                    "train" if 1 in f.get("train_subjects", []) else
                    "validation" if 1 in f.get("validation_subjects", []) else
                    "test" if 1 in f.get("test_subjects", []) else "absent"
                ),
            }
            for f in data
        ]

    # 3. Check outputs/training/per_subject.csv for Person 1
    ps_csv = ROOT / "outputs" / "training" / "per_subject.csv"
    if ps_csv.exists():
        with ps_csv.open(encoding="utf-8-sig", newline="") as fh:
            p1_rows = [r for r in csv.DictReader(fh) if str(r.get("subject")) == "1"]
        facts["kss_image_5s_p1_test_rows"] = len(p1_rows)

    # 4. Check outputs/preview.html & audit_data.py
    facts["preview_html_uses_1_1"] = (ROOT / "outputs" / "preview.html").exists() and "1-1" in (ROOT / "outputs" / "preview.html").read_text(encoding="utf-8", errors="ignore")

    # 5. Check experiments/20261028_camera_screening_v1 and 20261030_E4A_eye_from_scratch
    for exp_name in ["20261028_camera_screening_v1", "20261030_E4A_eye_from_scratch", "20261109_eye_detail_ab"]:
        exp_dir = ROOT / "experiments" / exp_name
        if exp_dir.exists():
            hits = []
            for p in exp_dir.rglob("*.json"):
                if p.stat().st_size > 200_000:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if any(k in txt for k in ["\"1-1\"", "\"1-3\"", "subject\": 1,", "holdout", "held_out"]):
                    hits.append(str(p.relative_to(ROOT)))
            facts[f"exp_{exp_name}_json_mentions"] = hits[:10]

    # 6. Check current_O_final and teacher_student_current_O and improvement_routes
    o_win = ROOT / "outputs" / "eye_learning_20261117_run02" / "current_O_final" / "windows.json"
    if o_win.exists():
        wins = json.loads(o_win.read_text(encoding="utf-8"))
        subjs = sorted({int(w["subject"]) for w in wins})
        facts["current_O_247_subjects"] = subjs
        facts["current_O_247_has_p1"] = 1 in subjs

    kss_aux = ROOT / "outputs" / "improvement_routes_20261118_run01" / "kss" / "source_audit.json"
    if kss_aux.exists():
        d = json.loads(kss_aux.read_text(encoding="utf-8"))
        facts["kss_aux_20261118_type"] = type(d).__name__
        facts["kss_aux_20261118_mentions_p1"] = "1-1" in json.dumps(d) or "1-3" in json.dumps(d)

    return facts


def main():
    print("=== S0 AUDIT START (strictly excluding Person 1 raw signals/labels) ===", flush=True)
    kss_mat = np.loadtxt(DATA / "KSS.txt", dtype=int)

    # Read historical sessions.csv purely for holdout metadata & comparison
    hist_sessions = {}
    with (ROOT / "outputs" / "sessions.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            hist_sessions[r["key"]] = r

    o247, o185, opost6 = audit_historical_o()
    holdout_facts = audit_holdout_history()
    print("\n--- Historical Holdout Audit (Person 1) ---", flush=True)
    print(json.dumps(holdout_facts, indent=2, ensure_ascii=False), flush=True)

    feasibility_rows = []
    all_dev_rt_events = []
    dev_subject_rt_rts = defaultdict(list)

    for s in range(1, 15):
        is_holdout = s in HOLDOUT_SUBJECTS
        for sess in range(1, 4):
            key = f"{s}-{sess}"
            kss_val = int(kss_mat[s - 1, sess - 1])
            kss_bin = 0 if 1 <= kss_val <= 5 else (1 if 7 <= kss_val <= 9 else (-1 if kss_val == 6 else -9))

            p_vid = DATA / "videos_i8" / f"{key}.mp4"
            p_eeg = DATA / "psg" / f"{key}.edf"
            p_ts = DATA / "timestamps" / f"{key}.txt"
            p_lm = DATA / "annotations-auto" / f"{key}-s2.txt"
            p_pvt = DATA / "pvt-rt" / f"{key}.csv"

            files_ok = all(p.exists() for p in [p_vid, p_eeg, p_ts, p_lm, p_pvt])

            o247_c = o247.get(key, Counter())
            o185_c = o185.get(key, Counter())
            op6_c = opost6.get(key, Counter())

            base_row = {
                "source": "DROZY",
                "subject": s,
                "session": sess,
                "key": key,
                "split_group": "holdout_locked" if is_holdout else "dev",
                "has_video": p_vid.exists(),
                "has_eeg": p_eeg.exists(),
                "has_timestamps": p_ts.exists(),
                "has_auto_landmarks": p_lm.exists(),
                "has_pvt_rt": p_pvt.exists(),
                "kss_raw": kss_val if not is_holdout else f"locked_hist({hist_sessions[key]['kss']})",
                "kss_binary": kss_bin if not is_holdout else "locked_holdout",
                "o247_total": sum(o247_c.values()),
                "o247_detail": json.dumps(dict(o247_c)) if o247_c else "",
                "o185_total": sum(o185_c.values()),
                "o185_detail": json.dumps(dict(o185_c)) if o185_c else "",
                "opost6_total": sum(op6_c.values()),
            }

            if not files_ok:
                base_row["sensor_status"] = "missing_files_in_release"
                feasibility_rows.append(base_row)
                continue

            if is_holdout:
                # Strictly DO NOT open raw signals/video/pvt-rt of Person 1!
                hs = hist_sessions[key]
                base_row.update({
                    "sensor_status": "holdout_not_inspected_in_S0",
                    "video_fps_hist": hs["video_fps"],
                    "hist_sync_status": hs["status"],
                })
                feasibility_rows.append(base_row)
                continue

            # --- DEV SUBJECTS (2..14): Full inspection ---
            ts_arr = np.loadtxt(p_ts)
            vid_s = ts_arr[:, -1] / 1000.0
            dt_ms = np.diff(ts_arr[:, -1])
            med_dt_ms = float(np.median(dt_ms))
            nominal_fps = round(1000.0 / med_dt_ms, 1)
            vid_dur_s = float(vid_s[-1] - vid_s[0])

            # Check wall clock alignment between timestamps line 0 and pvt-rt header
            start_dt, pvt_events, pvt_anom = parse_pvt_file(p_pvt)
            first_ts_parts = [int(x) for x in ts_arr[0, :7]]
            first_vid_dt = datetime.datetime(
                first_ts_parts[0], first_ts_parts[1], first_ts_parts[2],
                first_ts_parts[3], first_ts_parts[4], first_ts_parts[5],
                first_ts_parts[6] * 1000
            )
            wall_check_ms = round(((first_vid_dt - start_dt).total_seconds() - vid_s[0]) * 1000.0, 3)

            # EDF Cam-Sync & PVT channel check
            edf_info = check_edf_sync_and_pvt(key, ts_arr, pvt_events)

            # Evaluate Cui RT rules
            cam_off_s = edf_info["cam_offset_ms"] / 1000.0
            pvt_off_s = edf_info.get("stim_offset_ms", edf_info["cam_offset_ms"]) / 1000.0
            alert_rt, rts, rt_counts, rt_rows = evaluate_cui_rt_labels(
                pvt_events, vid_s, edf_info["eeg_duration_s"], cam_off_s, pvt_off_s
            )
            for rr in rt_rows:
                rr.update({
                    "subject": s,
                    "session": sess,
                    "key": key,
                    "kss_raw": kss_val,
                    "nominal_fps": nominal_fps,
                    "cam_sync_ok": edf_info["cam_sync_ok_legacy"],
                    "pvt_sync_p95_ms": edf_info.get("stim_p95_abs_ms", float("nan")),
                    "cam_minus_pvt_offset_ms": edf_info.get("cam_minus_pvt_offset_ms", float("nan")),
                })
                all_dev_rt_events.append(rr)
            dev_subject_rt_rts[s].extend(rts.tolist())

            n_cui_labeled = rt_counts["cui_class_0"] + rt_counts["cui_class_1"]
            n_total_stims = len(pvt_events)
            # Check how many labeled stimuli also have >= 80% video timestamp coverage in [t-30, t) and EEG in bounds
            cui_0_cam80 = sum(1 for r in rt_rows if r["cui_label"] == "0" and r["cam_cov_30s"] >= 0.80)
            cui_1_cam80 = sum(1 for r in rt_rows if r["cui_label"] == "1" and r["cam_cov_30s"] >= 0.80)

            base_row.update({
                "sensor_status": "ok" if edf_info["cam_sync_ok_legacy"] else "cam_sync_uncertain",
                "nominal_fps": nominal_fps,
                "video_duration_s": round(vid_dur_s, 2),
                "video_frames": len(ts_arr),
                "wall_ts_vs_pvt_header_err_ms": wall_check_ms,
                "has_5ch_eeg": edf_info["has_5ch_eeg"],
                "eeg_units": json.dumps(edf_info["eeg_dims"]),
                "eeg_fs": edf_info["eeg_fs"],
                "eeg_duration_s": edf_info["eeg_duration_s"],
                "cam_offset_ms": edf_info["cam_offset_ms"],
                "cam_p95_ms": edf_info["cam_p95_ms"],
                "cam_unique_frac": edf_info["cam_unique_frac"],
                "cam_offset_thirds_ms": json.dumps(edf_info["cam_offset_thirds_ms"]),
                "cam_sync_ok_legacy": edf_info["cam_sync_ok_legacy"],
                "pvt_edf_rising": edf_info["n_rising_edges"],
                "pvt_edf_falling": edf_info["n_falling_edges"],
                "pvt_stim_offset_ms": edf_info.get("stim_offset_ms", ""),
                "pvt_stim_p95_ms": edf_info.get("stim_p95_abs_ms", ""),
                "pvt_stim_max_ms": edf_info.get("stim_max_abs_ms", ""),
                "pvt_stim_unique_frac": edf_info.get("stim_unique_frac", ""),
                "pvt_stim_thirds_ms": json.dumps(edf_info.get("stim_offset_thirds_ms", [])),
                "cam_minus_pvt_offset_ms": edf_info.get("cam_minus_pvt_offset_ms", ""),
                "pvt_resp_offset_ms": edf_info.get("resp_offset_ms", ""),
                "pvt_resp_p95_ms": edf_info.get("resp_p95_abs_ms", ""),
                "pvt_total_stims": n_total_stims,
                "pvt_valid_stims": len(rts),
                "pvt_anomalies": json.dumps(pvt_anom) if pvt_anom else "",
                "rt_alert_5pct_s": round(alert_rt, 4),
                "rt_median_s": round(float(np.median(rts)), 4),
                "rt_p90_s": round(float(np.percentile(rts, 90)), 4),
                "rt_max_s": round(float(np.max(rts)), 4),
                "rt_excl_lt_90s": rt_counts["excluded_lt_90s"],
                "rt_excl_lt_3_hist": rt_counts["excluded_lt_3_hist"],
                "rt_cui_0": rt_counts["cui_class_0"],
                "rt_cui_1": rt_counts["cui_class_1"],
                "rt_cui_ambiguous": rt_counts["cui_ambiguous"],
                "rt_cui_labeled_frac": round(n_cui_labeled / max(1, n_total_stims), 4),
                "rt_cui_0_cam80": cui_0_cam80,
                "rt_cui_1_cam80": cui_1_cam80,
                "rt_lapse500_0_tge30": rt_counts["lapse500_0"],
                "rt_lapse500_1_tge30": rt_counts["lapse500_1"],
            })
            feasibility_rows.append(base_row)
            print(
                f"{key:4s} | KSS={kss_val} | fps={nominal_fps:4.1f} | "
                f"CamOff={edf_info['cam_offset_ms']:+6.2f}ms(p95={edf_info['cam_p95_ms']:6.1f}) | "
                f"PVTOff={edf_info.get('stim_offset_ms', float('nan')):+6.2f}ms(p95={edf_info.get('stim_p95_abs_ms', float('nan')):5.2f}) | "
                f"alert={alert_rt:.3f}s med={np.median(rts):.3f}s | "
                f"Cui(0/1/amb)={rt_counts['cui_class_0']:2d}/{rt_counts['cui_class_1']:2d}/{rt_counts['cui_ambiguous']:2d} | "
                f"Lapse500(0/1)={rt_counts['lapse500_0']:2d}/{rt_counts['lapse500_1']:2d}",
                flush=True
            )

    # Save target_feasibility.csv
    fields = list(dict.fromkeys(k for row in feasibility_rows for k in row.keys()))
    with (OUT / "target_feasibility.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(feasibility_rows)

    # Save dev RT events CSV
    if all_dev_rt_events:
        efields = list(dict.fromkeys(k for row in all_dev_rt_events for k in row.keys()))
        with (OUT / "s0_dev_rt_events.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=efields)
            w.writeheader()
            w.writerows(all_dev_rt_events)

    # --- Summarize Feasibility across RT (Cui session-alert), RT (diagnostic lapse>=500ms), KSS (session), O ---
    dev_rows = [r for r in feasibility_rows if r["split_group"] == "dev" and r["has_video"]]
    dev_sync_rows = [r for r in dev_rows if r.get("cam_sync_ok_legacy")]

    print("\n================ S0 SUMMARY (DEV SUBJECTS 2..14 ONLY) ================", flush=True)
    # 1. RT Cui rule (session alert_rt)
    def summarize_rt(rows_subset, label_name):
        by_s = defaultdict(lambda: [0, 0, 0, 0])  # c0, c1, amb, total
        for r in rows_subset:
            s = r["subject"]
            by_s[s][0] += r["rt_cui_0"]
            by_s[s][1] += r["rt_cui_1"]
            by_s[s][2] += r["rt_cui_ambiguous"]
            by_s[s][3] += r["pvt_total_stims"]
        tot0 = sum(v[0] for v in by_s.values())
        tot1 = sum(v[1] for v in by_s.values())
        tot_amb = sum(v[2] for v in by_s.values())
        tot_all = sum(v[3] for v in by_s.values())
        n_s0 = sum(1 for v in by_s.values() if v[0] > 0)
        n_s1 = sum(1 for v in by_s.values() if v[1] > 0)
        n_both = sum(1 for v in by_s.values() if v[0] > 0 and v[1] > 0)
        max_s1 = max(((v[1], s) for s, v in by_s.items()), default=(0, None))
        print(f"\n[RT Cui-rule | {label_name}] sessions={len(rows_subset)}, stims={tot_all}", flush=True)
        print(f"  Class0={tot0}, Class1={tot1}, Ambiguous={tot_amb}, Labeled={tot0+tot1}/{tot_all} ({100*(tot0+tot1)/max(1,tot_all):.1f}%)", flush=True)
        print(f"  Dev subjects with C0={n_s0}, with C1={n_s1}, with BOTH={n_both}; top C1 subject={max_s1[1]} ({max_s1[0]}/{tot1} = {100*max_s1[0]/max(1,tot1):.1f}%)", flush=True)
        for s in sorted(by_s):
            c0, c1, amb, tot = by_s[s]
            print(f"    Subj {s:2d}: C0={c0:3d}, C1={c1:3d}, amb={amb:3d}, tot={tot:3d}", flush=True)

    summarize_rt(dev_rows, "ALL 33 dev sessions (camera)")
    summarize_rt(dev_sync_rows, "29 Cam-Sync-OK dev sessions (camera+EEG)")

    # 1b. Descriptive: Standard PVT lapse >= 500ms (t >= 30s)
    def summarize_lapse500(rows_subset, label_name):
        by_s = defaultdict(lambda: [0, 0])
        for r in rows_subset:
            s = r["subject"]
            by_s[s][0] += r["rt_lapse500_0_tge30"]
            by_s[s][1] += r["rt_lapse500_1_tge30"]
        tot0 = sum(v[0] for v in by_s.values())
        tot1 = sum(v[1] for v in by_s.values())
        n_s0 = sum(1 for v in by_s.values() if v[0] > 0)
        n_s1 = sum(1 for v in by_s.values() if v[1] > 0)
        n_both = sum(1 for v in by_s.values() if v[0] > 0 and v[1] > 0)
        max_s1 = max(((v[1], s) for s, v in by_s.items()), default=(0, None))
        print(f"\n[RT PVT Lapse >= 500ms (t>=30s) | {label_name}] sessions={len(rows_subset)}", flush=True)
        print(f"  Fast(<500ms)={tot0}, Lapse(>=500ms)={tot1}, Total={tot0+tot1} ({100*tot1/max(1,tot0+tot1):.1f}% pos)", flush=True)
        print(f"  Dev subjects with C0={n_s0}, with C1={n_s1}, with BOTH={n_both}; top C1 subject={max_s1[1]} ({max_s1[0]}/{tot1} = {100*max_s1[0]/max(1,tot1):.1f}%)", flush=True)
        for s in sorted(by_s):
            print(f"    Subj {s:2d}: fast={by_s[s][0]:3d}, lapse={by_s[s][1]:3d}", flush=True)

    summarize_lapse500(dev_rows, "ALL 33 dev sessions")
    summarize_lapse500(dev_sync_rows, "29 Cam-Sync-OK dev sessions")

    # 1c. Diagnostic: What if Cui rule uses SUBJECT-level alert_rt (5th pct across subject's dev sessions)?
    # Note: ONLY diagnostic to understand why session-level alert_rt loses/gains samples!
    subj_alert = {s: float(np.percentile(v, 5)) for s, v in dev_subject_rt_rts.items()}
    by_s_subja = defaultdict(lambda: [0, 0, 0])
    for ev in all_dev_rt_events:
        if ev["cui_label"] in ("excluded_lt_90s", "excluded_lt_3_hist"):
            continue
        if not ev["cam_sync_ok"]:
            continue
        a = subj_alert[ev["subject"]]
        lrt = ev["local_rt"]
        grt = ev["global_rt_90s"]
        if lrt < 1.5 * a and grt < 1.5 * a:
            by_s_subja[ev["subject"]][0] += 1
        elif lrt > 2.5 * a and grt > 2.5 * a:
            by_s_subja[ev["subject"]][1] += 1
        else:
            by_s_subja[ev["subject"]][2] += 1
    tot0_sa = sum(v[0] for v in by_s_subja.values())
    tot1_sa = sum(v[1] for v in by_s_subja.values())
    tot_amb_sa = sum(v[2] for v in by_s_subja.values())
    print(f"\n[Diagnostic: Cui rule with SUBJECT-level alert_rt | 29 Cam-Sync-OK sessions]", flush=True)
    print(f"  Class0={tot0_sa}, Class1={tot1_sa}, Amb={tot_amb_sa}; Subjs w/ C0={sum(v[0]>0 for v in by_s_subja.values())}, w/ C1={sum(v[1]>0 for v in by_s_subja.values())}, BOTH={sum(v[0]>0 and v[1]>0 for v in by_s_subja.values())}", flush=True)
    for s in sorted(by_s_subja):
        print(f"    Subj {s:2d} (subj_alert={subj_alert[s]:.3f}s): C0={by_s_subja[s][0]:3d}, C1={by_s_subja[s][1]:3d}, amb={by_s_subja[s][2]:3d}", flush=True)

    # 2. KSS session-level summary
    def summarize_kss(rows_subset, label_name):
        by_s = defaultdict(lambda: [0, 0, 0])  # low, high, kss6
        fps_by_cls = Counter()
        for r in rows_subset:
            s = r["subject"]
            b = r["kss_binary"]
            if b == 0:
                by_s[s][0] += 1
                fps_by_cls[(0, int(round(r["nominal_fps"])))] += 1
            elif b == 1:
                by_s[s][1] += 1
                fps_by_cls[(1, int(round(r["nominal_fps"])))] += 1
            elif b == -1:
                by_s[s][2] += 1
        n0 = sum(v[0] for v in by_s.values())
        n1 = sum(v[1] for v in by_s.values())
        n6 = sum(v[2] for v in by_s.values())
        s0 = sum(1 for v in by_s.values() if v[0] > 0)
        s1 = sum(1 for v in by_s.values() if v[1] > 0)
        sb = sum(1 for v in by_s.values() if v[0] > 0 and v[1] > 0)
        print(f"\n[KSS session-level | {label_name}]", flush=True)
        print(f"  Low(1-5)={n0} sessions, High(7-9)={n1} sessions, KSS=6(excl)={n6} sessions", flush=True)
        print(f"  Dev subjects with Low={s0}, with High={s1}, with BOTH={sb}", flush=True)
        print(f"  FPS x Class (class, fps): {dict(fps_by_cls)}", flush=True)

    summarize_kss(dev_rows, "ALL 33 dev sessions")
    summarize_kss(dev_sync_rows, "29 Cam-Sync-OK dev sessions")

    # 3. O summary
    print("\n[O historical datasets | dev subjects]", flush=True)
    for name, d in [("247-set", o247), ("185-EEG-set", o185), ("post6-set", opost6)]:
        by_s = defaultdict(Counter)
        for key, cnt in d.items():
            subj = int(key.split("-")[0])
            by_s[subj].update(cnt)
        tot = sum(sum(c.values()) for c in by_s.values())
        print(f"  {name}: total={tot}, subjects={sorted(by_s.keys())}", flush=True)
        for s in sorted(by_s):
            print(f"    Subj {s:2d}: {dict(by_s[s])}", flush=True)

    # Save structured summary JSON
    summary_json = {
        "holdout_history_facts": holdout_facts,
        "dev_subjects": DEV_SUBJECTS,
        "holdout_subjects": HOLDOUT_SUBJECTS,
        "n_dev_sessions_present": len(dev_rows),
        "n_dev_sessions_cam_sync_ok": len(dev_sync_rows),
    }
    (OUT / "s0_audit_summary.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== S0 AUDIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
