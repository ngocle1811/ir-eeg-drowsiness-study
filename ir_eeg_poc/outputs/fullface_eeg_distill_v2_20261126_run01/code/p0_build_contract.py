"""P0: Build locked v2.1 contract, manifests, split verification, evidence registry,
environment audit, and real CPU timing budget (strictly DEV subjects 2..14; Person 1 BLOCKED).
"""
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import pyedflib
import scipy
import sklearn
import torch
from scipy import signal
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch import nn

from p0_data_guard import (
    DEV_SUBJECTS,
    DROZY_DIR,
    OUT_DIR,
    ROOT,
    RUN01_DIR,
    assert_key_allowed,
    guarded_edf_path,
    guarded_timestamp_path,
    guarded_video_path,
    load_kss_dev_only,
    self_test_guard,
)

# Import legacy hysteresis decoder from run01 (read-only) to keep exact eye coverage & eyes-open definition
sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import (  # noqa: E402
    crop_eye_phong,
    decode_eye_events_s2,
    rgb565_gray,
    round_half_away,
)

SUBDIRS = [
    "code",
    "p1_fullface",
    "p2_camera",
    "p3_eeg_teacher",
    "p4_distill",
    "p5_external_multidata",
    "p6_final",
]

EEG_CHS = ["Fz", "Cz", "C3", "C4", "Pz"]
EOG_CHS = ["EOG-V", "EOG-H"]
FS_RAW = 512.0
FS_OUT = 128.0
DECIM = 4

EXPECTED_ONNX_SHA256 = {
    "face_detection_yunet_2026may.onnx": "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    "pfld.onnx": "1dced238bd58395ab37b0a500338a33938ff0ec4e424752d4d86987e3b87b339",
    "open_closed_eye_official.onnx": "4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(args, cwd=str(ROOT.parent), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception as e:
            return f"ERR:{e}"
    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "head_commit": _run(["git", "rev-parse", "HEAD"]),
        "plan_v2_1_commit": _run(["git", "rev-parse", "codex/plan-v2-1"]),
        "main_commit": _run(["git", "rev-parse", "main"]),
    }


def get_ram_gb() -> float:
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        return -1.0


def verify_run01_m2a_reproduction() -> dict:
    """Recompute run01 M2a-original metrics directly from saved predictions CSV and compare with results.json."""
    pred_path = RUN01_DIR / "s3_camera" / "camera_paired_predictions.csv"
    res_path = RUN01_DIR / "s3_camera" / "camera_results.json"
    df = pd.read_csv(pred_path, encoding="utf-8-sig")
    res = json.loads(res_path.read_text(encoding="utf-8"))

    assert (df["subject"] != 1).all(), "Person 1 found in run01 dev predictions!"
    y = df["y_pvt_lapse500"].to_numpy(dtype=int)
    subs = df["subject"].to_numpy(dtype=int)
    probs = df["prob_A3_temporal_split_lr"].to_numpy(dtype=float)
    preds = df["pred_A3_temporal_split_lr"].to_numpy(dtype=int)

    recs, specs, briers = [], [], []
    for s in np.unique(subs):
        m = subs == s
        briers.append(float(np.mean((probs[m] - y[m]) ** 2)))
        if (y[m] == 1).sum() > 0:
            recs.append(float((preds[m][y[m] == 1] == 1).mean()))
        if (y[m] == 0).sum() > 0:
            specs.append(float((preds[m][y[m] == 0] == 0).mean()))

    pba = 0.5 * (float(np.mean(recs)) + float(np.mean(specs)))
    pauc = float(roc_auc_score(y, probs))
    pbrier = float(np.mean(briers))
    ref = res["paired_cam_eeg"]["summary"]["A3_temporal_split_lr"]

    diff_pba = abs(pba - ref["person_ba"])
    diff_auc = abs(pauc - ref["pooled_auc"])
    diff_brier = abs(pbrier - ref["person_brier"])
    assert diff_pba < 1e-3 and diff_auc < 1e-3 and diff_brier < 1e-3, (
        f"M2a-original reproduction mismatch: {diff_pba}, {diff_auc}, {diff_brier}"
    )

    return {
        "n_samples": int(len(df)),
        "n_pos": int(y.sum()),
        "n_subjects": int(len(np.unique(subs))),
        "recomputed_person_ba": round(pba, 4),
        "reported_person_ba": ref["person_ba"],
        "recomputed_pooled_auc": round(pauc, 4),
        "reported_pooled_auc": ref["pooled_auc"],
        "recomputed_person_brier": round(pbrier, 4),
        "reported_person_brier": ref["person_brier"],
        "status": "exact_match",
    }


def window_eye_qc(trace: dict, left_s: float, right_s: float) -> dict:
    """Compute causal eye coverage and closed stats on [left_s, right_s) using locked run01 trace."""
    t_all = trace["source_s"]
    nominal_dt = float(np.median(np.diff(t_all)))
    m = (t_all >= left_s) & (t_all < right_s)
    dur = right_s - left_s
    if m.sum() < 2:
        return {"cov": 0.0, "closed_frac": np.nan, "n_frames": int(m.sum()), "n_clean": 0}
    t = t_all[m]
    st = trace["status_code"][m]
    valid = st == 0
    pp = np.where(valid, trace["p_closed_pair"][m], np.nan)
    ev = decode_eye_events_s2(t, pp, valid, nominal_dt_s=nominal_dt)
    cov = float(min(1.0, ev["observed_time_s"] / dur))
    return {
        "cov": cov,
        "closed_frac": float(ev["closed_fraction_of_observed"]),
        "n_frames": int(m.sum()),
        "n_clean": int(valid.sum()),
    }


def audit_session_physio(key: str) -> dict:
    """Audit raw EDF duration and signal QC (EEG 5ch + EOG-V/H) on DEV session (Person 1 blocked)."""
    assert_key_allowed(key, allow_person1_p6=False)
    edf_path = guarded_edf_path(key, allow_person1_p6=False)
    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    eeg_raw = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EEG_CHS], axis=0)
    eog_raw = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EOG_CHS], axis=0)
    fs_eeg = [float(f.getSampleFrequency(labels.index(ch))) for ch in EEG_CHS]
    fs_eog = [float(f.getSampleFrequency(labels.index(ch))) for ch in EOG_CHS]
    f.close()

    assert all(abs(x - FS_RAW) < 1e-6 for x in fs_eeg + fs_eog), f"Unexpected fs in {key}: {fs_eeg}, {fs_eog}"
    dur_s = eeg_raw.shape[1] / FS_RAW

    # Locked physiological QC rules (device/training-agnostic physical validity checks):
    # Per 3s block: valid iff finite, not saturated (|raw| < 3000 uV on all channels),
    # and not flat (min channel std >= 0.1 uV).
    n_blocks_3s = int(eeg_raw.shape[1] // int(3 * FS_RAW))
    eeg_blk_ok = np.zeros(n_blocks_3s, dtype=bool)
    eog_blk_ok = np.zeros(n_blocks_3s, dtype=bool)
    step = int(3 * FS_RAW)
    for bi in range(n_blocks_3s):
        seg_e = eeg_raw[:, bi * step : (bi + 1) * step]
        seg_o = eog_raw[:, bi * step : (bi + 1) * step]
        e_ok = (
            np.isfinite(seg_e).all()
            and (np.max(np.abs(seg_e)) < 3000.0)
            and (np.min(np.std(seg_e, axis=-1)) >= 0.1)
        )
        o_ok = (
            np.isfinite(seg_o).all()
            and (np.max(np.abs(seg_o)) < 3000.0)
            and (np.min(np.std(seg_o, axis=-1)) >= 0.1)
        )
        eeg_blk_ok[bi] = e_ok
        eog_blk_ok[bi] = o_ok

    return {
        "key": key,
        "dur_s": round(dur_s, 3),
        "n_samples_512hz": int(eeg_raw.shape[1]),
        "eeg_nan": int(np.isnan(eeg_raw).sum()),
        "eog_nan": int(np.isnan(eog_raw).sum()),
        "eeg_sat_ge3000": int((np.abs(eeg_raw) >= 3000.0).sum()),
        "eog_sat_ge3000": int((np.abs(eog_raw) >= 3000.0).sum()),
        "eeg_blk_ok": eeg_blk_ok,
        "eog_blk_ok": eog_blk_ok,
        "eeg_valid_frac_all": round(float(eeg_blk_ok.mean()), 4),
        "eog_valid_frac_all": round(float(eog_blk_ok.mean()), 4),
    }


def physio_window_valid_frac(phys_info: dict, start_s: float, end_s: float, cam_off_s: float, include_eog: bool = False) -> tuple[bool, float]:
    """Check if [start_s + cam_off_s, end_s + cam_off_s) is in EDF bounds and >=80% 3s blocks valid."""
    s_edf = start_s + cam_off_s
    e_edf = end_s + cam_off_s
    if e_edf > phys_info["dur_s"] or e_edf <= 0.0:
        return False, 0.0
    # Clamp slight negative start (e.g., t=0 with -8ms offset) to 0
    s_clamped = max(0.0, s_edf)
    b0 = int(np.floor(s_clamped / 3.0))
    b1 = int(np.ceil(e_edf / 3.0))
    b1 = min(b1, len(phys_info["eeg_blk_ok"]))
    if b1 <= b0:
        return False, 0.0
    ok_arr = phys_info["eeg_blk_ok"][b0:b1]
    if include_eog:
        ok_arr = ok_arr & phys_info["eog_blk_ok"][b0:b1]
    frac = float(ok_arr.mean())
    return (frac >= 0.80), frac


def build_manifests_and_splits() -> dict:
    """Build v2.1 manifests for M1a-assess, M1a-forecast, M1b-KSS, M2a-PVT, exclusion report, and splits."""
    kss_dev = load_kss_dev_only()
    with (RUN01_DIR / "sync_audit.csv").open(encoding="utf-8-sig", newline="") as fh:
        sync_map = {r["key"]: r for r in csv.DictReader(fh)}
    with (RUN01_DIR / "s0_dev_rt_events.csv").open(encoding="utf-8-sig", newline="") as fh:
        rt_events = list(csv.DictReader(fh))
    with (RUN01_DIR / "label_manifest.csv").open(encoding="utf-8-sig", newline="") as fh:
        run01_manifest = list(csv.DictReader(fh))
    run01_splits = json.loads((RUN01_DIR / "split_manifest.json").read_text(encoding="utf-8"))

    # Verify strict DEV-only subjects
    for k in sync_map:
        assert_key_allowed(k, allow_person1_p6=False)

    # Sync-verified sessions (exact run01 criterion: cam_ok and resp_p95<=30ms and resp_uniq>=0.95 -> 29 sessions)
    sync_ok_keys = {
        k for k, sm in sync_map.items()
        if sm["cam_ok"] == "True" and float(sm["resp_p95_ms"]) <= 30.0 and float(sm["resp_uniq"]) >= 0.95
    }
    assert len(sync_ok_keys) == 29, f"Expected 29 synced sessions, got {len(sync_ok_keys)}"

    # Load run01 DEV eye traces (strictly 2..14)
    traces = {}
    for key in sorted(sync_map.keys()):
        assert_key_allowed(key, allow_person1_p6=False)
        d = np.load(RUN01_DIR / "s2_eye_traces" / f"{key}.npz")
        traces[key] = {k: d[k] for k in d.files}

    # Audit EDF physio on all 33 DEV sessions
    physio_info = {}
    for key in sorted(sync_map.keys()):
        physio_info[key] = audit_session_physio(key)

    # Group RT events by session
    ev_by_key = defaultdict(list)
    for e in rt_events:
        assert_key_allowed(e["key"], allow_person1_p6=False)
        ev_by_key[e["key"]].append({
            "stim_idx": int(e["stim_idx"]),
            "stim_s": float(e["stim_s"]),
            "resp_s": float(e["resp_s"]),
            "local_rt": float(e["local_rt"]),
            "nominal_fps": float(e["nominal_fps"]),
        })

    # Precompute Mode 1 [0, 60) calibration anchor validity per session
    mode1_anchor = {}
    for key in sorted(sync_map.keys()):
        cam0_60 = window_eye_qc(traces[key], 0.0, 60.0)
        off_s = float(sync_map[key]["cam_med_ms"]) / 1000.0
        eeg0_60_ok, eeg0_60_frac = physio_window_valid_frac(physio_info[key], 0.0, 60.0, off_s, include_eog=False)
        psg0_60_ok, psg0_60_frac = physio_window_valid_frac(physio_info[key], 0.0, 60.0, off_s, include_eog=True)
        mode1_anchor[key] = {
            "cam_cov_0_60": round(cam0_60["cov"], 4),
            "cam_valid_0_60": bool(cam0_60["cov"] >= 0.80),
            "eeg_cov_0_60": round(eeg0_60_frac, 4),
            "eeg_valid_0_60": bool(eeg0_60_ok),
            "psg_cov_0_60": round(psg0_60_frac, 4),
            "psg_valid_0_60": bool(psg0_60_ok),
        }

    manifest_rows = []
    exclusion_rows = []
    boundary_dropped_rts = []
    boundary_dropped_details = []

    # ---------------- 1. M1a-assess (Primary) & M1a-forecast (Exploratory) ----------------
    # Minutes: [60,120), [120,180), ..., [540,600) -> 9 minutes per session
    minute_bins = [(a, a + 60) for a in range(60, 600, 60)]

    for key in sorted(sync_map.keys()):
        subj = int(key.split("-")[0])
        sess = int(key.split("-")[1])
        sync_ok = key in sync_ok_keys
        off_s = float(sync_map[key]["cam_med_ms"]) / 1000.0
        kss = int(kss_dev[key])
        fps = float(ev_by_key[key][0]["nominal_fps"])
        evs = ev_by_key[key]
        anc = mode1_anchor[key]

        for a, b in minute_bins:
            sid_assess = f"M1a_assess_{key}_m{a:03d}_{b:03d}"
            # Strict label rule: BOTH stim_s and resp_s in [a, b)
            strict_evs = [e for e in evs if (e["stim_s"] >= a) and (e["resp_s"] < b)]
            # Sensitivity rule: stim_s in [a, b), even if resp_s >= b
            stim_in_evs = [e for e in evs if (e["stim_s"] >= a) and (e["stim_s"] < b)]
            dropped_evs = [e for e in stim_in_evs if e["resp_s"] >= b]
            for de in dropped_evs:
                boundary_dropped_rts.append(de["local_rt"])
                boundary_dropped_details.append({
                    "key": key, "subject": subj, "minute": f"[{a},{b})",
                    "stim_idx": de["stim_idx"], "stim_s": de["stim_s"],
                    "resp_s": de["resp_s"], "local_rt": de["local_rt"],
                })

            n_strict = len(strict_evs)
            mean_rt = float(np.mean([e["local_rt"] for e in strict_evs])) if n_strict > 0 else np.nan
            mean_inv_rt = float(np.mean([1.0 / e["local_rt"] for e in strict_evs])) if n_strict > 0 else np.nan
            y_strict = int(mean_rt >= 0.450) if n_strict >= 3 else -1

            n_sens = len(stim_in_evs)
            mean_rt_sens = float(np.mean([e["local_rt"] for e in stim_in_evs])) if n_sens > 0 else np.nan
            y_sens = int(mean_rt_sens >= 0.450) if n_sens >= 3 else -1

            # Two 30s halves: [a, a+30) and [a+30, b)
            qc_h1 = window_eye_qc(traces[key], float(a), float(a + 30))
            qc_h2 = window_eye_qc(traces[key], float(a + 30), float(b))
            cam_ok = (qc_h1["cov"] >= 0.80) and (qc_h2["cov"] >= 0.80)

            # Eyes-open subset (Plan Section 3.5): locked legacy eye stream in last 5s [b-5, b):
            # last5_closed == 0.0 with >=80% coverage in [b-5, b)
            qc_last5 = window_eye_qc(traces[key], float(b - 5), float(b))
            eyes_open_last5 = bool(
                qc_last5["cov"] >= 0.80 and np.isfinite(qc_last5["closed_frac"]) and qc_last5["closed_frac"] == 0.0
            )

            # Physio QC for both 30s halves
            eeg_h1_ok, eeg_h1_f = physio_window_valid_frac(physio_info[key], float(a), float(a + 30), off_s, False)
            eeg_h2_ok, eeg_h2_f = physio_window_valid_frac(physio_info[key], float(a + 30), float(b), off_s, False)
            psg_h1_ok, psg_h1_f = physio_window_valid_frac(physio_info[key], float(a), float(a + 30), off_s, True)
            psg_h2_ok, psg_h2_f = physio_window_valid_frac(physio_info[key], float(a + 30), float(b), off_s, True)

            eeg_ok = eeg_h1_ok and eeg_h2_ok
            psg_ok = psg_h1_ok and psg_h2_ok

            label_ok = n_strict >= 3
            elig_cam = label_ok and cam_ok
            elig_joint_eeg = elig_cam and sync_ok and eeg_ok
            elig_joint_psg = elig_cam and sync_ok and psg_ok

            if not label_ok:
                status = "excluded_lt_3_valid_responses"
            elif not cam_ok:
                status = "excluded_cam_half_cov_lt_80pct"
            elif not sync_ok:
                status = "camera_only_sync_uncertain"
            elif not eeg_ok:
                status = "camera_only_eeg_qc_or_oob"
            elif not psg_ok:
                status = "joint_eeg_only_eog_qc_fail"
            else:
                status = "eligible_joint_cam_eeg_psg"

            row_assess = {
                "sample_id": sid_assess,
                "task": "M1a_assess",
                "subject": subj,
                "session": sess,
                "key": key,
                "kss_raw": kss,
                "nominal_fps": fps,
                "input_start_s": a,
                "input_end_s": b,
                "label_start_s": a,
                "label_end_s": b,
                "n_valid_resp": n_strict,
                "n_boundary_dropped": len(dropped_evs),
                "mean_rt_s": round(mean_rt, 5) if np.isfinite(mean_rt) else "",
                "mean_inv_rt": round(mean_inv_rt, 5) if np.isfinite(mean_inv_rt) else "",
                "y": y_strict,
                "y_sensitivity_stim_in_min": y_sens,
                "cam_cov_h1": round(qc_h1["cov"], 4),
                "cam_cov_h2": round(qc_h2["cov"], 4),
                "eeg_cov_min": round(min(eeg_h1_f, eeg_h2_f), 4),
                "psg_cov_min": round(min(psg_h1_f, psg_h2_f), 4),
                "sync_verified": sync_ok,
                "cam_offset_ms": float(sync_map[key]["cam_med_ms"]),
                "mode1_cam_anchor_ok": anc["cam_valid_0_60"],
                "mode1_eeg_anchor_ok": anc["eeg_valid_0_60"],
                "mode1_psg_anchor_ok": anc["psg_valid_0_60"],
                "last5_cov": round(qc_last5["cov"], 4),
                "last5_closed_frac": round(qc_last5["closed_frac"], 4) if np.isfinite(qc_last5["closed_frac"]) else "",
                "is_eyes_open_last5": eyes_open_last5,
                "eligible_cam_mode0": elig_cam,
                "eligible_joint_eeg_mode0": elig_joint_eeg,
                "eligible_joint_psg_mode0": elig_joint_psg,
                "eligible_cam_mode1": elig_cam and anc["cam_valid_0_60"],
                "eligible_joint_eeg_mode1": elig_joint_eeg and anc["cam_valid_0_60"] and anc["eeg_valid_0_60"],
                "eligible_joint_psg_mode1": elig_joint_psg and anc["cam_valid_0_60"] and anc["psg_valid_0_60"],
                "status": status,
            }
            manifest_rows.append(row_assess)
            exclusion_rows.append({
                "task": "M1a_assess", "sample_id": sid_assess, "subject": subj, "key": key,
                "y": y_strict, "sync_verified": sync_ok, "mode1_anchor_ok": anc["cam_valid_0_60"],
                "eligible_cam_mode0": elig_cam, "eligible_joint_eeg_mode0": elig_joint_eeg,
                "status": status,
            })

            # M1a-forecast: input [a-30, a) predicting label of [a, b)
            sid_fc = f"M1a_forecast_{key}_m{a:03d}_{b:03d}"
            qc_fc = window_eye_qc(traces[key], float(a - 30), float(a))
            fc_cam_ok = qc_fc["cov"] >= 0.80
            fc_eeg_ok, fc_eeg_f = physio_window_valid_frac(physio_info[key], float(a - 30), float(a), off_s, False)
            fc_psg_ok, fc_psg_f = physio_window_valid_frac(physio_info[key], float(a - 30), float(a), off_s, True)
            fc_last5 = window_eye_qc(traces[key], float(a - 5), float(a))
            fc_eo = bool(fc_last5["cov"] >= 0.80 and np.isfinite(fc_last5["closed_frac"]) and fc_last5["closed_frac"] == 0.0)
            # Note: for Mode 1 forecast, a >= 90 avoids overlapping [0, 60) calibration window!
            fc_m1_no_overlap = (a >= 90) and anc["cam_valid_0_60"]
            fc_elig_cam = label_ok and fc_cam_ok
            fc_elig_eeg = fc_elig_cam and sync_ok and fc_eeg_ok
            fc_elig_psg = fc_elig_cam and sync_ok and fc_psg_ok
            if not label_ok:
                fc_st = "excluded_lt_3_valid_responses"
            elif not fc_cam_ok:
                fc_st = "excluded_cam_cov_lt_80pct"
            elif not sync_ok:
                fc_st = "camera_only_sync_uncertain"
            elif not fc_eeg_ok:
                fc_st = "camera_only_eeg_qc_or_oob"
            else:
                fc_st = "eligible_joint_cam_eeg_psg" if fc_psg_ok else "joint_eeg_only_eog_qc_fail"

            manifest_rows.append({
                "sample_id": sid_fc,
                "task": "M1a_forecast",
                "subject": subj,
                "session": sess,
                "key": key,
                "kss_raw": kss,
                "nominal_fps": fps,
                "input_start_s": a - 30,
                "input_end_s": a,
                "label_start_s": a,
                "label_end_s": b,
                "n_valid_resp": n_strict,
                "n_boundary_dropped": len(dropped_evs),
                "mean_rt_s": round(mean_rt, 5) if np.isfinite(mean_rt) else "",
                "mean_inv_rt": round(mean_inv_rt, 5) if np.isfinite(mean_inv_rt) else "",
                "y": y_strict,
                "y_sensitivity_stim_in_min": y_sens,
                "cam_cov_h1": round(qc_fc["cov"], 4),
                "cam_cov_h2": "",
                "eeg_cov_min": round(fc_eeg_f, 4),
                "psg_cov_min": round(fc_psg_f, 4),
                "sync_verified": sync_ok,
                "cam_offset_ms": float(sync_map[key]["cam_med_ms"]),
                "mode1_cam_anchor_ok": fc_m1_no_overlap,
                "mode1_eeg_anchor_ok": fc_m1_no_overlap and anc["eeg_valid_0_60"],
                "mode1_psg_anchor_ok": fc_m1_no_overlap and anc["psg_valid_0_60"],
                "last5_cov": round(fc_last5["cov"], 4),
                "last5_closed_frac": round(fc_last5["closed_frac"], 4) if np.isfinite(fc_last5["closed_frac"]) else "",
                "is_eyes_open_last5": fc_eo,
                "eligible_cam_mode0": fc_elig_cam,
                "eligible_joint_eeg_mode0": fc_elig_eeg,
                "eligible_joint_psg_mode0": fc_elig_psg,
                "eligible_cam_mode1": fc_elig_cam and fc_m1_no_overlap,
                "eligible_joint_eeg_mode1": fc_elig_eeg and fc_m1_no_overlap and anc["eeg_valid_0_60"],
                "eligible_joint_psg_mode1": fc_elig_psg and fc_m1_no_overlap and anc["psg_valid_0_60"],
                "status": fc_st,
            })
            exclusion_rows.append({
                "task": "M1a_forecast", "sample_id": sid_fc, "subject": subj, "key": key,
                "y": y_strict, "sync_verified": sync_ok, "mode1_anchor_ok": fc_m1_no_overlap,
                "eligible_cam_mode0": fc_elig_cam, "eligible_joint_eeg_mode0": fc_elig_eeg,
                "status": fc_st,
            })

        # ---------------- 2. M1b-KSS (Session-level: 1-5 vs 7-9, drop 6; 18 non-overlapping 30s segments in [60,600)) ----------------
        sid_kss = f"M1b_KSS_{key}"
        y_kss = 0 if (1 <= kss <= 5) else (1 if (7 <= kss <= 9) else -1)
        cam_seg_ok = 0
        eeg_seg_ok = 0
        psg_seg_ok = 0
        for s0 in range(60, 600, 30):
            qc_s = window_eye_qc(traces[key], float(s0), float(s0 + 30))
            c_ok = qc_s["cov"] >= 0.80
            e_ok, _ = physio_window_valid_frac(physio_info[key], float(s0), float(s0 + 30), off_s, False)
            p_ok, _ = physio_window_valid_frac(physio_info[key], float(s0), float(s0 + 30), off_s, True)
            cam_seg_ok += int(c_ok)
            eeg_seg_ok += int(c_ok and e_ok)
            psg_seg_ok += int(c_ok and p_ok)
        frac_cam_segs = cam_seg_ok / 18.0
        frac_eeg_segs = eeg_seg_ok / 18.0
        frac_psg_segs = psg_seg_ok / 18.0

        kss_elig_cam = (y_kss in (0, 1)) and (frac_cam_segs >= 0.80)
        kss_elig_eeg = kss_elig_cam and sync_ok and (frac_eeg_segs >= 0.80)
        kss_elig_psg = kss_elig_cam and sync_ok and (frac_psg_segs >= 0.80)
        if y_kss == -1:
            kss_st = "excluded_kss_6_neutral"
        elif frac_cam_segs < 0.80:
            kss_st = "excluded_lt_80pct_valid_30s_segs"
        elif not sync_ok:
            kss_st = "camera_only_sync_uncertain"
        elif frac_eeg_segs < 0.80:
            kss_st = "camera_only_eeg_seg_cov_lt_80pct"
        else:
            kss_st = "eligible_joint_cam_eeg_psg" if kss_elig_psg else "joint_eeg_only_eog_seg_fail"

        manifest_rows.append({
            "sample_id": sid_kss,
            "task": "M1b_KSS",
            "subject": subj,
            "session": sess,
            "key": key,
            "kss_raw": kss,
            "nominal_fps": fps,
            "input_start_s": 60,
            "input_end_s": 600,
            "label_start_s": 0,
            "label_end_s": 600,
            "n_valid_resp": 18,
            "n_boundary_dropped": 0,
            "mean_rt_s": "",
            "mean_inv_rt": "",
            "y": y_kss,
            "y_sensitivity_stim_in_min": "",
            "cam_cov_h1": round(frac_cam_segs, 4),
            "cam_cov_h2": "",
            "eeg_cov_min": round(frac_eeg_segs, 4),
            "psg_cov_min": round(frac_psg_segs, 4),
            "sync_verified": sync_ok,
            "cam_offset_ms": float(sync_map[key]["cam_med_ms"]),
            "mode1_cam_anchor_ok": anc["cam_valid_0_60"],
            "mode1_eeg_anchor_ok": anc["eeg_valid_0_60"],
            "mode1_psg_anchor_ok": anc["psg_valid_0_60"],
            "last5_cov": "",
            "last5_closed_frac": "",
            "is_eyes_open_last5": False,
            "eligible_cam_mode0": kss_elig_cam,
            "eligible_joint_eeg_mode0": kss_elig_eeg,
            "eligible_joint_psg_mode0": kss_elig_psg,
            "eligible_cam_mode1": kss_elig_cam and anc["cam_valid_0_60"],
            "eligible_joint_eeg_mode1": kss_elig_eeg and anc["cam_valid_0_60"] and anc["eeg_valid_0_60"],
            "eligible_joint_psg_mode1": kss_elig_psg and anc["cam_valid_0_60"] and anc["psg_valid_0_60"],
            "status": kss_st,
        })
        exclusion_rows.append({
            "task": "M1b_KSS", "sample_id": sid_kss, "subject": subj, "key": key,
            "y": y_kss, "sync_verified": sync_ok, "mode1_anchor_ok": anc["cam_valid_0_60"],
            "eligible_cam_mode0": kss_elig_cam, "eligible_joint_eeg_mode0": kss_elig_eeg,
            "status": kss_st,
        })

    # ---------------- 3. M2a-PVT (stimulus-level: original t>=30s AND mode-compare t>=90s) ----------------
    # Reuse exact run01 manifest IDs & eye coverage definition for exact alignment with run01!
    for r in run01_manifest:
        key = r["key"]
        assert_key_allowed(key, allow_person1_p6=False)
        subj = int(r["subject"])
        sess = int(r["session"])
        stim_s = float(r["stim_s"])
        rt_s = float(r["local_rt_s"])
        y_m2a = int(r["y_pvt_lapse500"])
        sync_ok = r["sync_verified"] == "True"
        off_s = float(r["cam_offset_ms"]) / 1000.0
        anc = mode1_anchor[key]

        if stim_s < 30.0:
            qc30 = {"cov": 0.0}
            qc5 = {"cov": 0.0, "closed_frac": np.nan}
            eeg_ok, eeg_f = False, 0.0
            psg_ok, psg_f = False, 0.0
            st_m2a = "excluded_lt_30s_history"
            elig_cam = False
            elig_eeg = False
            elig_psg = False
        else:
            qc30 = window_eye_qc(traces[key], stim_s - 30.0, stim_s)
            qc5 = window_eye_qc(traces[key], stim_s - 5.0, stim_s)
            cam_ok = qc30["cov"] >= 0.80
            eeg_ok, eeg_f = physio_window_valid_frac(physio_info[key], stim_s - 30.0, stim_s, off_s, False)
            psg_ok, psg_f = physio_window_valid_frac(physio_info[key], stim_s - 30.0, stim_s, off_s, True)
            # Match run01 eligible_joint_s0 (which already checks eeg_in_bounds & sync_ok)
            elig_cam = cam_ok
            elig_eeg = cam_ok and sync_ok and eeg_ok and (r["eligible_joint_s0"] == "True")
            elig_psg = elig_eeg and psg_ok
            if not cam_ok:
                st_m2a = "excluded_eye_coverage_lt_80pct"
            elif not sync_ok:
                st_m2a = "camera_only_sync_uncertain"
            elif not elig_eeg:
                st_m2a = "camera_only_eeg_qc_or_oob"
            else:
                st_m2a = "eligible_joint_cam_eeg_psg" if elig_psg else "joint_eeg_only_eog_qc_fail"

        eo_last5 = bool(qc5["cov"] >= 0.80 and np.isfinite(qc5["closed_frac"]) and qc5["closed_frac"] == 0.0)
        # Mode 1 compare strictly requires stim_s >= 90.0 so [t-30, t) does NOT touch [0, 60)
        m1_ok_cam = (stim_s >= 90.0) and anc["cam_valid_0_60"]
        m1_ok_eeg = m1_ok_cam and anc["eeg_valid_0_60"]
        m1_ok_psg = m1_ok_cam and anc["psg_valid_0_60"]

        manifest_rows.append({
            "sample_id": r["sample_id"],
            "task": "M2a_PVT",
            "subject": subj,
            "session": sess,
            "key": key,
            "kss_raw": int(r["kss_session_raw"]),
            "nominal_fps": float(r["nominal_fps"]),
            "input_start_s": round(stim_s - 30.0, 4),
            "input_end_s": round(stim_s, 4),
            "label_start_s": round(stim_s, 4),
            "label_end_s": round(float(r["resp_s"]), 4),
            "n_valid_resp": 1,
            "n_boundary_dropped": 0,
            "mean_rt_s": round(rt_s, 5),
            "mean_inv_rt": round(1.0 / rt_s, 5),
            "y": y_m2a,
            "y_sensitivity_stim_in_min": "",
            "cam_cov_h1": round(qc30["cov"], 4),
            "cam_cov_h2": "",
            "eeg_cov_min": round(eeg_f, 4),
            "psg_cov_min": round(psg_f, 4),
            "sync_verified": sync_ok,
            "cam_offset_ms": float(r["cam_offset_ms"]),
            "mode1_cam_anchor_ok": m1_ok_cam,
            "mode1_eeg_anchor_ok": m1_ok_eeg,
            "mode1_psg_anchor_ok": m1_ok_psg,
            "last5_cov": round(qc5["cov"], 4),
            "last5_closed_frac": round(qc5["closed_frac"], 4) if np.isfinite(qc5["closed_frac"]) else "",
            "is_eyes_open_last5": eo_last5,
            "eligible_cam_mode0": elig_cam,
            "eligible_joint_eeg_mode0": elig_eeg,
            "eligible_joint_psg_mode0": elig_psg,
            "eligible_cam_mode1": elig_cam and m1_ok_cam,
            "eligible_joint_eeg_mode1": elig_eeg and m1_ok_eeg,
            "eligible_joint_psg_mode1": elig_psg and m1_ok_psg,
            "status": st_m2a,
        })
        exclusion_rows.append({
            "task": "M2a_PVT", "sample_id": r["sample_id"], "subject": subj, "key": key,
            "y": y_m2a, "sync_verified": sync_ok, "mode1_anchor_ok": m1_ok_cam,
            "eligible_cam_mode0": elig_cam, "eligible_joint_eeg_mode0": elig_eeg,
            "status": st_m2a,
        })

    # Write sample_manifest_v2.csv & exclusion_report_v2.csv
    with (OUT_DIR / "sample_manifest_v2.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with (OUT_DIR / "exclusion_report_v2.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(exclusion_rows[0].keys()))
        w.writeheader()
        w.writerows(exclusion_rows)

    # ---------------- Summarize exact sample counts per task / mode / subject ----------------
    df_m = pd.DataFrame(manifest_rows)
    task_summaries = {}
    for task in ("M1a_assess", "M1a_forecast", "M1b_KSS", "M2a_PVT"):
        dt = df_m[df_m["task"] == task]
        j0 = dt[dt["eligible_joint_eeg_mode0"] == True]
        j0_psg = dt[dt["eligible_joint_psg_mode0"] == True]
        c0 = dt[dt["eligible_cam_mode0"] == True]
        j1 = dt[dt["eligible_joint_eeg_mode1"] == True]
        c1 = dt[dt["eligible_cam_mode1"] == True]

        per_subj = {}
        two_class_subjs = 0
        for s in DEV_SUBJECTS:
            ds = j0[j0["subject"] == s]
            n0 = int((ds["y"] == 0).sum())
            n1 = int((ds["y"] == 1).sum())
            if n0 > 0 and n1 > 0:
                two_class_subjs += 1
            per_subj[str(s)] = {"n": int(len(ds)), "n0": n0, "n1": n1}

        status_by_class = Counter(zip(dt["status"], dt["y"]))
        eo_j0 = j0[j0["is_eyes_open_last5"] == True]

        t_info = {
            "total_candidates": int(len(dt)),
            "eligible_cam_mode0": {"n": int(len(c0)), "n0": int((c0["y"] == 0).sum()), "n1": int((c0["y"] == 1).sum()), "pos_rate": round(float((c0["y"] == 1).mean()), 4) if len(c0) else 0.0},
            "eligible_joint_eeg_mode0": {"n": int(len(j0)), "n0": int((j0["y"] == 0).sum()), "n1": int((j0["y"] == 1).sum()), "pos_rate": round(float((j0["y"] == 1).mean()), 4) if len(j0) else 0.0},
            "eligible_joint_psg_mode0": {"n": int(len(j0_psg)), "n0": int((j0_psg["y"] == 0).sum()), "n1": int((j0_psg["y"] == 1).sum())},
            "eligible_cam_mode1": {"n": int(len(c1)), "n0": int((c1["y"] == 0).sum()), "n1": int((c1["y"] == 1).sum())},
            "eligible_joint_eeg_mode1": {"n": int(len(j1)), "n0": int((j1["y"] == 0).sum()), "n1": int((j1["y"] == 1).sum())},
            "eyes_open_subset_joint_mode0": {"n": int(len(eo_j0)), "n0": int((eo_j0["y"] == 0).sum()), "n1": int((eo_j0["y"] == 1).sum())},
            "n_subjects_with_both_classes_joint_mode0": two_class_subjs,
            "per_subject_joint_mode0": per_subj,
            "exclusion_breakdown": {f"{st}__y{y}": int(cnt) for (st, y), cnt in sorted(status_by_class.items())},
        }
        if task == "M1a_assess":
            # Sensitivity label comparison on eligible_joint_eeg_mode0
            y_s = j0["y"].to_numpy(dtype=int)
            y_alt = j0["y_sensitivity_stim_in_min"].to_numpy(dtype=int)
            t_info["sensitivity_stim_in_minute"] = {
                "n_flipped_labels": int((y_s != y_alt).sum()),
                "strict_pos": int((y_s == 1).sum()),
                "alt_pos": int((y_alt == 1).sum()),
                "n_boundary_responses_dropped_all_33_sessions": len(boundary_dropped_rts),
                "dropped_rt_quantiles_s": {
                    "min": round(float(np.min(boundary_dropped_rts)), 4) if boundary_dropped_rts else None,
                    "p50": round(float(np.median(boundary_dropped_rts)), 4) if boundary_dropped_rts else None,
                    "p90": round(float(np.percentile(boundary_dropped_rts, 90)), 4) if boundary_dropped_rts else None,
                    "max": round(float(np.max(boundary_dropped_rts)), 4) if boundary_dropped_rts else None,
                    "n_ge_500ms": int(sum(1 for x in boundary_dropped_rts if x >= 0.500)),
                },
            }
        task_summaries[task] = t_info

    # ---------------- 4. Verify & lock split_manifest_v2.json for M1a-assess ----------------
    # Keep EXACT 13 outer folds from run01; check whether run01 inner 3-folds and 4-fold teacher OOF
    # have both classes in every inner train/val/fit/target fold for M1a-assess!
    df_m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].copy()
    subj_counts_m1a = {
        s: (int((df_m1a[df_m1a["subject"] == s]["y"] == 0).sum()),
            int((df_m1a[df_m1a["subject"] == s]["y"] == 1).sum()))
        for s in DEV_SUBJECTS
    }

    def greedy_balanced_groups(subs_list, n_groups, counts_map):
        """Deterministic pre-training stratification of subjects into n_groups balanced by M1a positive counts."""
        # Sort descending by (n1, n0, subject_id) and snake-assign
        ordered = sorted(subs_list, key=lambda s: (-counts_map[s][1], -counts_map[s][0], s))
        groups = [[] for _ in range(n_groups)]
        pos_sums = [0] * n_groups
        tot_sums = [0] * n_groups
        for s in ordered:
            # Pick group with fewest members first, then smallest pos_sum, then smallest tot_sum
            idx = min(range(n_groups), key=lambda g: (len(groups[g]), pos_sums[g], tot_sums[g], g))
            groups[idx].append(s)
            pos_sums[idx] += counts_map[s][1]
            tot_sums[idx] += counts_map[s][0] + counts_map[s][1]
        return [sorted(g) for g in groups]

    # Check run01 inner folds first
    run01_inner_issues = 0
    for fo in run01_splits["outer_folds"]:
        for iv in fo["inner_val_folds"]:
            n1_va = sum(subj_counts_m1a[s][1] for s in iv["inner_val_subjects"])
            n0_va = sum(subj_counts_m1a[s][0] for s in iv["inner_val_subjects"])
            if n1_va == 0 or n0_va == 0:
                run01_inner_issues += 1
        for tf in fo["teacher_oof_folds"]:
            n1_tg = sum(subj_counts_m1a[s][1] for s in tf["oof_target_subjects"])
            n0_tg = sum(subj_counts_m1a[s][0] for s in tf["oof_target_subjects"])
            n1_dv = sum(subj_counts_m1a[s][1] for s in tf["deep_val_subjects"])
            if n1_tg == 0 or n0_tg == 0 or n1_dv == 0:
                run01_inner_issues += 1

    # Always construct M1a-stratified inner folds pre-training if run01 has any single-class inner fold
    # (Plan v2.1 Section 3.3 #1 explicitly permits adjusting inner groups for the new task BEFORE training!)
    new_outer_folds = []
    min_inner_val_pos = 999
    min_oof_target_pos = 999
    for fo in run01_splits["outer_folds"]:
        heldout = int(fo["heldout_subject"])
        rem = list(fo["dev_pool_subjects"])
        assert heldout not in rem and len(rem) == 12

        if run01_inner_issues > 0:
            val_groups = greedy_balanced_groups(rem, 3, subj_counts_m1a)
            inner_val_folds = []
            for gi, vg in enumerate(val_groups):
                tr = sorted([s for s in rem if s not in vg])
                inner_val_folds.append({
                    "inner_fold": gi,
                    "inner_train_subjects": tr,
                    "inner_val_subjects": vg,
                    "inner_train_counts_m1a": [sum(subj_counts_m1a[s][0] for s in tr), sum(subj_counts_m1a[s][1] for s in tr)],
                    "inner_val_counts_m1a": [sum(subj_counts_m1a[s][0] for s in vg), sum(subj_counts_m1a[s][1] for s in vg)],
                })
                min_inner_val_pos = min(min_inner_val_pos, inner_val_folds[-1]["inner_val_counts_m1a"][1])

            oof_groups = greedy_balanced_groups(rem, 4, subj_counts_m1a)
            teacher_oof_folds = []
            for oi, og in enumerate(oof_groups):
                fit_s = sorted([s for s in rem if s not in og])
                # Split 9 fit subjects into 3 inner folds of 3 for epoch selection inside teacher fit
                fit_inner_groups = greedy_balanced_groups(fit_s, 3, subj_counts_m1a)
                teacher_oof_folds.append({
                    "oof_fold": oi,
                    "fit_subjects": fit_s,
                    "oof_target_subjects": og,
                    "fit_inner_groups": fit_inner_groups,
                    "fit_counts_m1a": [sum(subj_counts_m1a[s][0] for s in fit_s), sum(subj_counts_m1a[s][1] for s in fit_s)],
                    "oof_target_counts_m1a": [sum(subj_counts_m1a[s][0] for s in og), sum(subj_counts_m1a[s][1] for s in og)],
                })
                min_oof_target_pos = min(min_oof_target_pos, teacher_oof_folds[-1]["oof_target_counts_m1a"][1])
            inner_policy = "re_stratified_pretraining_for_M1a_assess_balance"
        else:
            inner_val_folds = []
            for iv in fo["inner_val_folds"]:
                tr, vg = iv["inner_train_subjects"], iv["inner_val_subjects"]
                inner_val_folds.append({
                    "inner_fold": iv["inner_fold"],
                    "inner_train_subjects": tr,
                    "inner_val_subjects": vg,
                    "inner_train_counts_m1a": [sum(subj_counts_m1a[s][0] for s in tr), sum(subj_counts_m1a[s][1] for s in tr)],
                    "inner_val_counts_m1a": [sum(subj_counts_m1a[s][0] for s in vg), sum(subj_counts_m1a[s][1] for s in vg)],
                })
                min_inner_val_pos = min(min_inner_val_pos, inner_val_folds[-1]["inner_val_counts_m1a"][1])
            teacher_oof_folds = []
            for tf in fo["teacher_oof_folds"]:
                fit_s, og = tf["fit_subjects"], tf["oof_target_subjects"]
                fit_inner_groups = greedy_balanced_groups(fit_s, 3, subj_counts_m1a)
                teacher_oof_folds.append({
                    "oof_fold": tf["oof_fold"],
                    "fit_subjects": fit_s,
                    "oof_target_subjects": og,
                    "fit_inner_groups": fit_inner_groups,
                    "fit_counts_m1a": [sum(subj_counts_m1a[s][0] for s in fit_s), sum(subj_counts_m1a[s][1] for s in fit_s)],
                    "oof_target_counts_m1a": [sum(subj_counts_m1a[s][0] for s in og), sum(subj_counts_m1a[s][1] for s in og)],
                })
                min_oof_target_pos = min(min_oof_target_pos, teacher_oof_folds[-1]["oof_target_counts_m1a"][1])
            inner_policy = "reused_run01_inner_folds_verified_2class_for_M1a_assess"

        # Anti-leakage assertion for this outer fold
        for iv in inner_val_folds:
            assert heldout not in iv["inner_train_subjects"] and heldout not in iv["inner_val_subjects"]
            assert set(iv["inner_train_subjects"]).isdisjoint(set(iv["inner_val_subjects"]))
            assert sorted(iv["inner_train_subjects"] + iv["inner_val_subjects"]) == sorted(rem)
        for tf in teacher_oof_folds:
            assert heldout not in tf["fit_subjects"] and heldout not in tf["oof_target_subjects"]
            assert set(tf["fit_subjects"]).isdisjoint(set(tf["oof_target_subjects"]))
            assert sorted(tf["fit_subjects"] + tf["oof_target_subjects"]) == sorted(rem)

        new_outer_folds.append({
            "outer_fold": int(fo["outer_fold"]),
            "heldout_subject": heldout,
            "dev_pool_subjects": rem,
            "heldout_counts_m1a_joint": list(subj_counts_m1a[heldout]),
            "inner_val_folds": inner_val_folds,
            "teacher_oof_folds": teacher_oof_folds,
        })

    split_v2 = {
        "schema_version": "2026-11-26-v2.1",
        "dev_subjects": list(DEV_SUBJECTS),
        "holdout_locked_until_P6": [1],
        "outer_cv_type": "LOPO_13_dev_subjects_exact_run01",
        "inner_cv_type": "3fold_by_subject_4_val_8_train",
        "teacher_oof_type": "4fold_by_subject_3_target_9_fit_strictly_excluding_X_and_Y",
        "run01_inner_single_class_issues_on_M1a": run01_inner_issues,
        "inner_split_policy": inner_policy,
        "min_inner_val_pos_m1a": int(min_inner_val_pos),
        "min_oof_target_pos_m1a": int(min_oof_target_pos),
        "outer_folds": new_outer_folds,
    }
    (OUT_DIR / "split_manifest_v2.json").write_text(json.dumps(split_v2, indent=2), encoding="utf-8")

    return {
        "task_summaries": task_summaries,
        "mode1_anchor": mode1_anchor,
        "physio_session_qc": {
            k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)}
            for k, v in physio_info.items()
        },
        "split_summary": {
            "run01_inner_single_class_issues_on_M1a": run01_inner_issues,
            "inner_split_policy": inner_policy,
            "min_inner_val_pos_m1a": int(min_inner_val_pos),
            "min_oof_target_pos_m1a": int(min_oof_target_pos),
        },
        "boundary_dropped_details_count": len(boundary_dropped_details),
    }


# ---------------- Real CPU Micro-benchmarks (strictly small DEV subset, zero outer scores) ----------------
def _bench_p1_worker(args):
    key, max_frames = args
    cv2.setNumThreads(1)
    models_dir = RUN01_DIR / "models_locked"
    pfld_net = cv2.dnn.readNetFromONNX(str(models_dir / "pfld.onnx"))
    eye_net = cv2.dnn.readNetFromONNX(str(models_dir / "open_closed_eye_official.onnx"))
    video_path = guarded_video_path(key, allow_person1_p6=False)
    det = None
    dw = dh = w = h = 0
    # Load Kinect intrinsics for solvePnP timing
    cam_mat = np.array([[365.7894, 0.0, 261.905], [0.0, 365.7894, 205.4221], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_c = np.array([[0.092688, -0.271639, 0.0, 0.0, 0.092832]], dtype=np.float64)
    model_3d = np.array([
        [0.0, 0.0, 0.0],          # Nose tip (30)
        [0.0, -63.6, -12.5],      # Chin (8)
        [-43.3, 32.7, -26.0],     # Left eye outer (36)
        [43.3, 32.7, -26.0],      # Right eye outer (45)
        [-28.9, -28.9, -24.1],    # Left mouth corner (48)
        [28.9, -28.9, -24.1],     # Right mouth corner (54)
    ], dtype=np.float64)
    pnp_idx = [30, 8, 36, 45, 48, 54]

    t0 = time.perf_counter()
    n_done = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx % 2 != 0:
                continue
            bgr = frame.to_ndarray(format="bgr24")
            if det is None:
                h, w = bgr.shape[:2]
                dw, dh = 640, round(h * 640 / w)
                det = cv2.FaceDetectorYN.create(
                    str(models_dir / "face_detection_yunet_2026may.onnx"), "", (dw, dh), 0.80, 0.30, 5000
                )
            _, faces = det.detect(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA))
            if faces is not None and len(faces) == 1:
                x, y, bw, bh = faces[0, :4] * np.array([w / dw, h / dh, w / dw, h / dh])
                x1, y1, x2, y2 = round_half_away(np.array([x, y, x + bw, y + bh]))
                side = 1.2 * max(x2 - x1, y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                a, b, c_, d = round_half_away(np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]))
                a, b, c_, d = max(0, a), max(0, b), min(w, c_), min(h, d)
                if c_ - a >= 2 and d - b >= 2:
                    rgb = cv2.cvtColor(cv2.resize(bgr[b:d, a:c_], (112, 112)), cv2.COLOR_BGR2RGB)
                    inp = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
                    pfld_net.setInput(inp)
                    pts = pfld_net.forward().reshape(68, 2)
                    pts = (pts * np.array([c_ - a, d - b]) + np.array([a, b])).astype(np.float32)
                    gray = rgb565_gray(bgr)
                    for st in (36, 42):
                        crop, _, _ = crop_eye_phong(gray, pts[st : st + 6])
                        if crop is not None:
                            pix = (crop.astype(np.float32) - 127.0) / 255.0
                            eye_net.setInput(np.ascontiguousarray(np.broadcast_to(pix, (1, 3, 32, 32))))
                            _ = eye_net.forward()
                    # SolvePnP timing
                    img_pts = pts[pnp_idx].astype(np.float64)
                    cv2.solvePnP(model_3d, img_pts, cam_mat, dist_c, flags=cv2.SOLVEPNP_ITERATIVE)
            n_done += 1
            if n_done >= max_frames:
                break
    return n_done, time.perf_counter() - t0


def run_cpu_benchmarks() -> dict:
    """Measure real CPU speed on small DEV slice (no model selection, no outer scores)."""
    # 1. Single-frame PFLD vs full pipeline latency (on 100 frames of 2-1)
    n1, t1 = _bench_p1_worker(("2-1", 100))
    ms_per_frame_single = (t1 / max(n1, 1)) * 1000.0

    # 2. Parallel P1 extraction benchmark (12 workers x 80 frames = 960 frames)
    dev_keys_12 = ["2-1", "2-2", "3-1", "3-2", "4-1", "5-1", "6-1", "7-2", "8-1", "9-2", "10-1", "11-1"]
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        res12 = list(ex.map(_bench_p1_worker, [(k, 80) for k in dev_keys_12]))
    wall12 = time.perf_counter() - t0
    tot_f12 = sum(r[0] for r in res12)
    fps_12w = tot_f12 / max(wall12, 1e-6)
    est_p1_33sess_min = (291599.0 / fps_12w) / 60.0

    # 3. Synthetic timing benchmark for A_net (TCN+GRU on M1a size: N=200 train mins x 2 halves x 15 steps x 24 feats, 30 epochs)
    torch.set_num_threads(4)
    class BenchANet(nn.Module):
        def __init__(self, d_in=24):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(d_in, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.gru = nn.GRU(32, 32, batch_first=True)
            self.ln = nn.LayerNorm(32)
            self.attn = nn.Linear(32, 1)
            self.head_cls = nn.Linear(32, 1)
            self.head_reg = nn.Linear(32, 1)

        def forward(self, x):
            # x: [B, 2, 15, D]
            B, H, T, D = x.shape
            z = x.reshape(B * H, T, D).transpose(1, 2)
            z = self.conv(z).transpose(1, 2)
            out, _ = self.gru(z)
            out = self.ln(out)
            w = torch.softmax(self.attn(out), dim=1)
            pooled = (w * out).sum(dim=1).reshape(B, H, 32)
            p_half = torch.sigmoid(self.head_cls(pooled).squeeze(-1))
            r_half = self.head_reg(pooled).squeeze(-1)
            return p_half.mean(dim=1), r_half.mean(dim=1)

    t0 = time.perf_counter()
    x_syn = torch.randn(200, 2, 15, 24)
    y_syn = torch.randint(0, 2, (200,)).float()
    r_syn = torch.randn(200)
    m_a = BenchANet(24)
    opt_a = torch.optim.AdamW(m_a.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(30):
        for i in range(0, 200, 32):
            opt_a.zero_grad()
            p, reg = m_a(x_syn[i : i + 32])
            loss = nn.functional.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), y_syn[i : i + 32]) + 0.25 * nn.functional.mse_loss(reg, r_syn[i : i + 32])
            loss.backward()
            opt_a.step()
    anet_one_fit_s = time.perf_counter() - t0

    # 4. Synthetic timing benchmark for B2_eegnet_gru_30s (N=200 mins x 2 halves x 10x3s x 5ch x 384, 25 epochs)
    class BenchB2EEGNetGRU(nn.Module):
        def __init__(self, in_ch=5):
            super().__init__()
            self.spatial = nn.Conv1d(in_ch, 4, kernel_size=1)
            self.temporal = nn.Conv1d(4, 8, kernel_size=64, groups=4)
            self.bn = nn.BatchNorm1d(8, track_running_stats=True)
            self.gru = nn.GRU(8, 32, batch_first=True)
            self.ln = nn.LayerNorm(32)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            # x: [B, 2, 10, C, 384]
            B, H, K, C, L = x.shape
            z = x.reshape(B * H * K, C, L)
            z = self.bn(torch.relu(self.temporal(self.spatial(z)))).mean(dim=-1)
            z = z.reshape(B * H, K, 8)
            out, _ = self.gru(z)
            h_last = self.ln(out[:, -1, :]).reshape(B, H, 32)
            return torch.sigmoid(self.head(h_last).squeeze(-1)).mean(dim=1)

    t0 = time.perf_counter()
    x_eeg = torch.randn(200, 2, 10, 5, 384)
    m_b = BenchB2EEGNetGRU(5)
    opt_b = torch.optim.AdamW(m_b.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(25):
        for i in range(0, 200, 32):
            opt_b.zero_grad()
            p = m_b(x_eeg[i : i + 32])
            loss = nn.functional.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), y_syn[i : i + 32])
            loss.backward()
            opt_b.step()
    b2_one_fit_s = time.perf_counter() - t0

    # Calculate FULL nested run counts (13 outer x (3 inner + 1 refit) x 3 seeds = 156 fits per mode per config!)
    fits_per_mode_1cfg = 13 * (3 + 1) * 3  # 156 fits
    fits_teacher_nested_1mode = 13 * (4 * (3 + 1) + 1) * 3  # nested OOF fits if NN teacher per fold

    est_anet_2modes_1cfg_min = (2 * fits_per_mode_1cfg * anet_one_fit_s) / 60.0
    est_b2_1mode_1cfg_min = (fits_per_mode_1cfg * b2_one_fit_s) / 60.0

    return {
        "cpu_threads_available": os.cpu_count(),
        "torch_threads_bench": 4,
        "p1_single_worker_full_pipeline_ms_per_frame": round(ms_per_frame_single, 2),
        "p1_12workers_total_fps": round(fps_12w, 2),
        "p1_est_33dev_sessions_uniform15hz_min": round(est_p1_33sess_min, 2),
        "anet_one_fit_30ep_m1a_s": round(anet_one_fit_s, 3),
        "b2_eegnet_gru_one_fit_25ep_m1a_s": round(b2_one_fit_s, 3),
        "fits_per_config_per_mode_13outer_3inner_1refit_3seeds": fits_per_mode_1cfg,
        "est_anet_2modes_1cfg_min": round(est_anet_2modes_1cfg_min, 2),
        "est_b2_eegnet_gru_1mode_1cfg_min": round(est_b2_1mode_1cfg_min, 2),
        "est_b2_eegnet_gru_nested_oof_1mode_min": round((fits_teacher_nested_1mode * b2_one_fit_s) / 60.0, 2),
    }


def build_evidence_registry(m2a_repro: dict) -> list[dict]:
    """Document every baseline claim in Plan v2.1 Sections 6.1 & 6.2 with exact provenance & verification status."""
    rows = [
        {
            "claim_id": "E61_run01_m2a_cam_A3",
            "section": "6.1",
            "claim": "Camera A3_temporal_split_lr on M2a-original (2502 synced samples, 13 dev subjects): person_BA=57.0%, pooled_AUC=0.6454, Brier=0.2140",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/FINAL_REPORT.md",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s3_extract_camera_features_and_train.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "s3_camera" / "camera_paired_predictions.csv"),
            "eval_unit": "PVT stimulus [t-30, t), RT>=500ms",
            "split": "13-fold LOPO (subjects 2..14)",
            "status": f"verified_reproduced (recomputed person_BA={m2a_repro['recomputed_person_ba']}, AUC={m2a_repro['recomputed_pooled_auc']})",
        },
        {
            "claim_id": "E61_run01_teacher_fail",
            "section": "6.1",
            "claim": "Multimodal Teacher T failed S5 gate (person_BA 52.0-53.2% vs 57.0%); S5 distillation stopped before execution",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/FINAL_REPORT.md",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s4_teacher_and_s5_distill.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "results.json"),
            "eval_unit": "PVT stimulus [t-30, t), N=2502",
            "split": "13-fold LOPO (subjects 2..14)",
            "status": "verified_from_repo_artifact",
        },
        {
            "claim_id": "E61_run01_pfld_68pts_eye_clean",
            "section": "6.1",
            "claim": "PFLD returns 68 landmarks; 99.81% clean frames (291,043/291,599) measures eye stream only, NOT mouth/chin/head quality",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s2_dev_eye_extract_summary.json",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s2_bench_and_extract.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "code" / "s2_bench_and_extract.py"),
            "eval_unit": "frame (uniform 15 Hz, 33 dev sessions)",
            "split": "DEV subjects 2..14",
            "status": "verified_from_code_and_summary",
        },
        {
            "claim_id": "E61_cui_compatibility",
            "section": "6.1",
            "claim": "Cui unbalanced_dataset.mat (2952,30,384), 11 subjects, 3s segments, offline ICA+A1+A2 ref; no sequence timestamps",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/source_compatibility.md",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s1_verify_cui_dataset.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "channel_mapping.json"),
            "eval_unit": "3s EEG segment (128 Hz)",
            "split": "11-fold LOPO (Cui subjects 1..11)",
            "status": "verified_from_repo_artifact",
        },
        {
            "claim_id": "E61_person1_history",
            "section": "6.1",
            "claim": "Person 1 previously evaluated in legacy KSS rounds AND in run01 S6 (274 stimuli, 8 pos, AUC=0.6184, BA=50.2%)",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/holdout_history_audit.md",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s6_lock_eval_and_verify.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "holdout_history_audit.md"),
            "eval_unit": "Person 1 (3 sessions: 1-1, 1-2, 1-3)",
            "split": "Post-lock supplementary check (NOT unseen test set)",
            "status": "verified_from_repo_artifact",
        },
        {
            "claim_id": "E61_mrl_history_75p2",
            "section": "5/P5B-1",
            "claim": "Previous MRL Eye 32x16 tiny CNN evaluated on 5 test subjects (26/6/5 split, seed 20261119): macro-F1=0.7519, closed_recall=67.35% (269/824 missed), open_recall=88.79%",
            "source_file": "ir_eeg_poc/outputs/public_eye_20261119_run01/astra/B_verified.json",
            "script_path": "ir_eeg_poc/outputs/public_eye_20261119_run01/astra/verify_b.py",
            "artifact_sha256": sha256_file(ROOT / "outputs" / "public_eye_20261119_run01" / "astra" / "B_verified.json"),
            "eval_unit": "5,229 test eye images (5 subjects)",
            "split": "26 train / 6 val / 5 test (test ALREADY VIEWED on 2026-11-19)",
            "status": "verified_from_repo_artifact",
        },
        {
            "claim_id": "E62_pfld_4p1ms",
            "section": "6.2",
            "claim": "4.1 ms/frame latency",
            "source_file": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s2_bench_and_extract.py",
            "script_path": "ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s2_bench_and_extract.py",
            "artifact_sha256": sha256_file(RUN01_DIR / "code" / "s2_bench_and_extract.py"),
            "eval_unit": "PFLD cv2.dnn forward pass ONLY (NOT full decode+YuNet+PFLD+Eye pipeline)",
            "split": "Technical micro-benchmark",
            "status": "verified_pfld_only_not_full_pipeline",
        },
        {
            "claim_id": "E62_mouth_head_auc_0768",
            "section": "6.2",
            "claim": "Mouth+head AUC 0.768 at minute >=450ms; within-person AUC 0.652 at single stimulus",
            "source_file": "NOT_FOUND_IN_REPO",
            "script_path": "NOT_FOUND_IN_REPO",
            "artifact_sha256": "",
            "eval_unit": "Minute / single stimulus (unverified)",
            "split": "13 DEV subjects (iterative diagnostic hypothesis)",
            "status": "unverified_diagnostic_hypothesis",
        },
        {
            "claim_id": "E62_ear_avr_acc_86p2",
            "section": "6.2",
            "claim": "Calibrated EAR+AVR Accuracy 86.2% at minute >=500ms",
            "source_file": "NOT_FOUND_IN_REPO",
            "script_path": "NOT_FOUND_IN_REPO",
            "artifact_sha256": "",
            "eval_unit": "Minute >=500ms (unverified; note majority-class prior ~88.5% accuracy)",
            "split": "13 DEV subjects (iterative diagnostic hypothesis)",
            "status": "unverified_diagnostic_hypothesis",
        },
        {
            "claim_id": "E62_cam_eeg_kss_0806_0855",
            "section": "6.2",
            "claim": "Calibrated Camera+EEG KSS AUC 0.806 -> 0.855",
            "source_file": "NOT_FOUND_IN_REPO",
            "script_path": "NOT_FOUND_IN_REPO",
            "artifact_sha256": "",
            "eval_unit": "Session KSS (unverified)",
            "split": "13 DEV subjects (iterative diagnostic hypothesis)",
            "status": "unverified_diagnostic_hypothesis",
        },
        {
            "claim_id": "E62_e2_grid10_eyes_open",
            "section": "6.2",
            "claim": "E2_grid10 eyes-open subset: pooled AUC 0.701 vs 0.552; within-person AUC 0.635 vs 0.611",
            "source_file": "NOT_FOUND_IN_REPO",
            "script_path": "NOT_FOUND_IN_REPO",
            "artifact_sha256": "",
            "eval_unit": "Eyes-open stimuli (unverified)",
            "split": "13 DEV subjects (iterative diagnostic hypothesis)",
            "status": "unverified_diagnostic_hypothesis",
        },
        {
            "claim_id": "E62_burstiness_eog_sem",
            "section": "6.2",
            "claim": "Burstiness within-person AUC 0.601; EOG SEM person_BA 60.2%",
            "source_file": "NOT_FOUND_IN_REPO",
            "script_path": "NOT_FOUND_IN_REPO",
            "artifact_sha256": "",
            "eval_unit": "Stimulus/minute (unverified)",
            "split": "13 DEV subjects (iterative diagnostic hypothesis)",
            "status": "unverified_diagnostic_hypothesis",
        },
    ]
    with (OUT_DIR / "evidence_registry.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    t0 = time.perf_counter()
    for sd in SUBDIRS:
        (OUT_DIR / sd).mkdir(parents=True, exist_ok=True)

    # 1. Verify Person 1 guard
    guard_res = self_test_guard()
    print("[P0] Person 1 data guard self-test PASSED:", guard_res, flush=True)

    # 2. Verify locked ONNX hashes & run01 eye_protocol.json
    onnx_verified = {}
    for fn, exp_sha in EXPECTED_ONNX_SHA256.items():
        p = RUN01_DIR / "models_locked" / fn
        act_sha = sha256_file(p)
        assert act_sha == exp_sha, f"ONNX SHA mismatch for {fn}: {act_sha} != {exp_sha}"
        onnx_verified[fn] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": act_sha, "match": True}
    eye_proto_sha = sha256_file(RUN01_DIR / "eye_protocol.json")
    print("[P0] 3 locked ONNX models SHA-256 verified.", flush=True)

    # 3. Verify M2a-original reproduction from run01
    m2a_repro = verify_run01_m2a_reproduction()
    print("[P0] M2a-original reproduction PASSED:", m2a_repro, flush=True)

    # 4. Build sample manifests, exclusion report, and split_manifest_v2.json
    manifest_info = build_manifests_and_splits()
    print("[P0] Manifests & splits built:", json.dumps(manifest_info["split_summary"]), flush=True)
    for tname, tsum in manifest_info["task_summaries"].items():
        j0 = tsum["eligible_joint_eeg_mode0"]
        c0 = tsum["eligible_cam_mode0"]
        j1 = tsum["eligible_joint_eeg_mode1"]
        eo = tsum["eyes_open_subset_joint_mode0"]
        print(
            f"  Task {tname:13s}: cam_m0={c0['n']} (pos={c0['n1']}), "
            f"joint_eeg_m0={j0['n']} (pos={j0['n1']}, rate={j0['pos_rate']:.3f}, 2cls_subjs={tsum['n_subjects_with_both_classes_joint_mode0']}/13), "
            f"joint_m1={j1['n']} (pos={j1['n1']}), eyes_open_m0={eo['n']} (pos={eo['n1']})",
            flush=True,
        )

    # 5. Build evidence_registry.csv
    ev_rows = build_evidence_registry(m2a_repro)
    print(f"[P0] evidence_registry.csv written ({len(ev_rows)} entries).", flush=True)

    # 6. Run real CPU timing benchmarks
    print("[P0] Running real CPU micro-benchmarks (P1 pipeline + A_net + B2_eegnet_gru)...", flush=True)
    bench = run_cpu_benchmarks()
    print("[P0] Benchmarks:", json.dumps(bench, indent=2), flush=True)

    # 7. Save environment_v2.json
    env_v2 = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_info(),
        "os": platform.platform(),
        "python": sys.version,
        "cpu_count_logical": os.cpu_count(),
        "ram_gb": get_ram_gb(),
        "libraries": {
            "torch": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_default_threads": torch.get_num_threads(),
            "cv2": cv2.__version__,
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
            "pyedflib": pyedflib.__version__,
            "onnxruntime": ort.__version__,
            "av": av.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "locked_onnx_models": onnx_verified,
        "run01_eye_protocol_sha256": eye_proto_sha,
        "person1_guard_selftest": guard_res,
        "m2a_original_reproduction": m2a_repro,
    }
    (OUT_DIR / "environment_v2.json").write_text(json.dumps(env_v2, indent=2), encoding="utf-8")

    # 8. Save run_budget_v2.json (honest CPU budget derived from actual benchmarks)
    # Count exact fits across phases for transparency:
    # P1: 1 full extraction pass over 33 DEV sessions (291,599 frames @ uniform 15 Hz) with 12 workers
    # P2: Tabular models (A0, A1, A2, A3_hgb, A_prior, A_qual) + A4_fullface_tcn_gru (A_net: 2 configs x 2 modes x 13 outer x (3 inner + 1 refit) x 3 seeds)
    # P3: B1_eeg_rich_tab (EEG & PSG, Mode 0 no-EA / online-EA & Mode 1) + B2_eegnet_gru_30s (scratch & Cui-pretrain, EEG & PSG)
    #     + Gated Teacher T_gated_eeg & T_gated_psg (Nested OOF strictly excluding X and Y) + no_Fz sensitivity
    # P4: C_aux_eeg, C_aux_psg, C_aux_shifted_control (lambda=0.25 fixed, 13 outer x (3 inner + 1 refit) x 3 seeds x 2 modes)
    #     + conditional C_full_kd_eeg / C_full_kd_psg ONLY on outer folds where inner KD gate passes
    # P5A-1 (on-disk Cui): 11-fold LOPO x 6 channel configs (30ch, 27ch no-occipital, 4ch, 5ch DROZY, 5ch+O1/O2, 5ch+2 non-occipital control) x B1 + 3s EEGNet (3 seeds)
    # P5B-1 (on-disk MRL & UTA): MRL 64x64 eye CNN (26/6/5 split, 3 seeds, explicitly logging prior test view) + UTA 5-fold blink GRU comparison
    p1_min = bench["p1_est_33dev_sessions_uniform15hz_min"]
    p2_anet_min = round(2 * bench["est_anet_2modes_1cfg_min"] + 3.0, 2)  # 2 configs max + tabular + M2a/M1b/M1a-forecast + camera-loss
    p3_b2_min = round(4 * bench["est_b2_eegnet_gru_1mode_1cfg_min"] + 10.0, 2)  # scratch+cui, EEG+PSG + B1 + Teacher nested OOF
    p4_c_min = round(3 * bench["est_anet_2modes_1cfg_min"] + 5.0, 2)  # C_aux_eeg, C_aux_psg, shifted_control (+ conditional KD)
    p5_ondisk_min = 25.0  # Cui 11-fold channel ablation + MRL 64x64 + UTA 5-fold blink
    p6_min = 5.0
    total_est_min = round(p1_min + p2_anet_min + p3_b2_min + p4_c_min + p5_ondisk_min + p6_min, 1)

    budget_v2 = {
        "schema_version": "2026-11-26-v2.1",
        "measured_benchmarks": bench,
        "priority_order": ["P0_QC_Contract", "P1_Fullface_Extract", "P2_A_tab_and_A_net", "P3_B1_B2_Teacher_Gates", "P4_C_aux_and_Conditional_KD", "P5_OnDisk_Cui_MRL_UTA", "P6_Lock_and_Person1"],
        "seeds_locked": [11, 29, 47],
        "max_hyperparam_configs_per_neural_family": 2,
        "c_aux_locked_lambda": 0.25,
        "c_kd_locked_lambda": 0.25,
        "c_kd_temperature": 1.0,
        "estimated_wall_minutes_by_phase": {
            "P1_fullface_33_dev_sessions_12w": round(p1_min, 1),
            "P2_camera_baselines_and_A_net_2modes_3seeds": round(p2_anet_min, 1),
            "P3_eeg_psg_B1_B2_cui_and_nested_teacher": round(p3_b2_min, 1),
            "P4_C_aux_eeg_psg_control_and_cond_KD": round(p4_c_min, 1),
            "P5A1_Cui_channel_ablation_and_P5B1_MRL_UTA": round(p5_ondisk_min, 1),
            "P6_final_lock_reload_and_Person1_check": round(p6_min, 1),
            "total_estimated_minutes": total_est_min,
            "total_estimated_hours": round(total_est_min / 60.0, 2),
        },
        "external_download_policy": {
            "P5A2_SEED_VIG": "REQUIRES_USER_CONFIRMATION_BEFORE_DOWNLOAD",
            "P5B2_NTHU_or_UTA_extra_videos": "REQUIRES_USER_CONFIRMATION_BEFORE_DOWNLOAD",
        },
        "note": "Estimates computed from real CPU micro-benchmarks on this 22-thread machine, accounting for full 13-outer x 3-inner + refit x 3-seed nested loops.",
    }
    (OUT_DIR / "run_budget_v2.json").write_text(json.dumps(budget_v2, indent=2), encoding="utf-8")

    # 9. Save locked contract_v2.json
    m1a_j0 = manifest_info["task_summaries"]["M1a_assess"]["eligible_joint_eeg_mode0"]
    contract_v2 = {
        "schema_version": "2026-11-26-v2.1",
        "plan_source_path": "D:/test_cam/ir_eeg_poc/plans/20261126_fullface_eeg_distill_v2/PROMPT_THUC_HIEN.md",
        "plan_git_commit": env_v2["git"]["plan_v2_1_commit"],
        "iterative_development_disclosure": (
            "Several exploratory numbers cited in plan v2 (Section 6.2) were viewed on the 13 DEV subjects prior to v2.1 "
            "and have no saved scripts on disk (marked unverified_diagnostic_hypothesis in evidence_registry.csv). "
            "Therefore, v2.1 is explicitly disclosed as iterative development on the 13 DROZY DEV subjects, not a pre-registered first-look study. "
            "Person 1 was also evaluated in run01 and earlier KSS rounds (holdout_history_audit.md) and serves as a post-lock supplementary check in P6."
        ),
        "primary_decision_endpoint": {
            "task": "M1a_assess",
            "mode": "Mode_0",
            "label_definition": "mean(RT) >= 0.450 s over stimuli with BOTH stim_s >= a and resp_s < b in [a, b), requiring >= 3 valid responses; continuous auxiliary target mean(1/RT)",
            "primary_metric": "pooled_oof_roc_auc_at_minute_level",
            "secondary_required_metrics": ["person_ba", "person_fpr", "person_brier", "pooled_ba", "pooled_brier", "within_person_auc_defined_subjects"],
            "minute_aggregation": "Two 30s halves [b-60, b-30) and [b-30, b) processed by shared 30s encoder; minute probability = mean(p_h1, p_h2); minute regression = mean(r_h1, r_h2); training loss and all metrics computed strictly at minute level.",
            "n_samples_joint_mode0": m1a_j0["n"],
            "n_pos_joint_mode0": m1a_j0["n1"],
            "pos_rate_joint_mode0": m1a_j0["pos_rate"],
            "n_subjects_2class_joint_mode0": manifest_info["task_summaries"]["M1a_assess"]["n_subjects_with_both_classes_joint_mode0"],
            "primary_comparison_family": "EEG_only (Fz, Cz, C3, C4, Pz)",
            "secondary_comparison_family": "EEG_plus_EOG (PSG-full 7ch: Fz, Cz, C3, C4, Pz, EOG-V, EOG-H)",
        },
        "tasks": manifest_info["task_summaries"],
        "calibration_modes": {
            "Mode_0_primary": {
                "description": "No 60s personal calibration required; camera normalized using training-set stats and scale-invariant geometry; EEG reports both no-EA baseline and causal online-adapt Streaming EA (initialized from training covariance, updated on completed non-overlapping 3s blocks, reset per session).",
            },
            "Mode_1_secondary": {
                "description": "Unsupervised session-start baseline using [0, 60) of each session (NOT assumed alert), frozen after 60s; valid iff >=80% coverage in [0, 60); fallback to Mode 0 when anchor invalid.",
                "session_anchor_validity": manifest_info["mode1_anchor"],
            },
        },
        "qc_rules_locked": {
            "camera_half_min_coverage": 0.80,
            "physio_3s_block_validity": "finite, max(|raw_uV|) < 3000.0, min_ch_std(raw_uV) >= 0.1 uV; window valid iff >= 80% of 3s blocks valid and strictly within EDF duration.",
            "eyes_open_subset_definition": "Locked legacy run01 eye stream in last 5s [end-5, end): coverage >= 0.80 AND hysteresis closed_fraction_of_observed == 0.0.",
            "camera_loss_30pct_protocol": "On uniform 15 Hz grid, drop one continuous 3.0s block inside each 10.0s segment across the full session BEFORE windowing; dropout positions determined by seeds [101, 202, 303] independent of labels; no future fill; report refusal rate and common-served metrics.",
            "m2b_eye_event_protocol": {
                "hi_thr": 0.60, "lo_thr": 0.40, "gap_limit_mult": 2.5, "long_closure_s": 1.20,
                "human_labels_available": False,
                "human_audit_status": "65/65 rows in run01 eye_event_audit.csv are PENDING_HUMAN_REVIEW; M2b reports technical alarm rates/hour (including KSS<=3 sessions) and runtime latency only, marked NOT_HUMAN_EVALUATED.",
            },
        },
        "threshold_and_selection_rules": {
            "threshold_rule": "Grid [0.05..0.95 step 0.02] on inner OOF predictions (12 dev subjects): maximize person_BA; ties broken by lower person_FPR, then |thr - 0.5| smaller.",
            "epoch_selection": "Select optimal epoch via 3-fold inner CV on 12 dev subjects (by inner OOF loss / AUC as locked per model), then refit on all 12 dev subjects for each seed [11, 29, 47] with the selected epoch count.",
            "bootstrap_ci": "5,000 person-level bootstrap resamples (keeping all sessions/minutes of each sampled subject together, identical resample across paired models and seeds); drop resamples with <2 classes and report dropped fraction.",
            "bn_invariance_rule": "NEVER use BatchNorm with track_running_stats=False; unit-test single-sample vs in-batch invariance < 1e-5.",
            "causality_unit_test": "Truncate session at prediction timestamp t and perturb all future data > t: output at <= t must remain identical (<1e-7).",
        },
        "gates_locked": {
            "P3_2_KD_gate_per_outer_fold_inner_OOF_M1a_Mode0": {
                "comparison": "Teacher T vs A_best on same inner OOF M1a-assess Mode 0 samples",
                "mean_3seeds_delta_auc_ge": 0.020,
                "mean_3seeds_delta_ba_ge": 0.020,
                "all_3_seeds_delta_auc_gt": 0.0,
                "all_3_seeds_delta_ba_gt": 0.0,
                "each_seed_delta_fpr_le": 0.020,
                "mean_3seeds_delta_brier_le": 0.0,
                "fallback_if_fail": "KD disabled in that outer fold; C_full_kd falls back to C_aux (if available) else A_net.",
            },
            "P3_3_AUX_core_independent": {
                "requires_teacher_win": False,
                "allowed_fixed_models": ["C_aux_eeg (lambda=0.25)", "C_aux_psg (lambda=0.25)"],
                "eeg_targets_default": ["log((theta+alpha+eps)/(beta+eps))", "std_logpower_theta_across_10x3s", "std_logpower_alpha_across_10x3s"],
                "psg_additional_target": ["log_eog_sem_power_0p3_1p5Hz"],
            },
            "P3_3_AUX_evidence_for_extra_variant": {
                "target_metric": "mean(1/RT) at minute level (M1a); NOT per-person KSS",
                "min_valid_units_per_person": 10,
                "stat_threshold_median_abs_rho_ge": 0.15,
                "holm_adjusted_block_perm_p_lt": 0.05,
                "note": "If p cannot be reliably computed due to short/trending series, mark p=undefined and keep AUX-core only.",
            },
            "P4_benefit_gate_outer_OOF_M1a_Mode0": {
                "comparison": "Internally-selected C procedure vs A_net on exact same M1a-assess Mode 0 outer OOF samples",
                "mean_3seeds_delta_auc_ge": 0.015,
                "mean_3seeds_delta_ba_ge": 0.020,
                "all_3_seeds_delta_auc_gt": 0.0,
                "all_3_seeds_delta_ba_gt": 0.0,
                "each_seed_delta_fpr_le": 0.020,
                "mean_3seeds_delta_brier_le": 0.0,
                "statistical_evidence_criterion": "95% person-bootstrap CI lower bound of delta_AUC > 0 (otherwise report 'promising point estimate, not statistically confirmed').",
            },
        },
        "split_verification": manifest_info["split_summary"],
        "physio_session_qc": manifest_info["physio_session_qc"],
        "p0_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "contract_v2.json").write_text(json.dumps(contract_v2, indent=2, ensure_ascii=False), encoding="utf-8")

    # 10. Write initial DECISION_LOG.md for branch exp/v2-p0-p2-fullface-camera
    m1a_sens = manifest_info["task_summaries"]["M1a_assess"]["sensitivity_stim_in_minute"]
    m1b_j0 = manifest_info["task_summaries"]["M1b_KSS"]["eligible_joint_eeg_mode0"]
    m2a_j0 = manifest_info["task_summaries"]["M2a_PVT"]["eligible_joint_eeg_mode0"]
    m2a_j1 = manifest_info["task_summaries"]["M2a_PVT"]["eligible_joint_eeg_mode1"]
    m1a_eo = manifest_info["task_summaries"]["M1a_assess"]["eyes_open_subset_joint_mode0"]
    m2a_eo = manifest_info["task_summaries"]["M2a_PVT"]["eyes_open_subset_joint_mode0"]

    decision_log = f"""# Nhật ký quyết định — Nhánh `exp/v2-p0-p2-fullface-camera`

- **Nhánh nguồn:** `codex/plan-v2-1` (commit `{env_v2['git']['plan_v2_1_commit']}`, tách từ `main` tại `{env_v2['git']['main_commit']}`).
- **Thư mục đầu ra cục bộ:** `D:/test_cam/ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/`.
- **Giả thuyết nhánh P0–P2:** Đặc trưng toàn khuôn mặt (mắt + động học mí AVR + miệng MAR/diện tích + tư thế đầu/lông mày + đồng tử nếu hữu ích nội bộ) và mạng chuỗi thời gian (`A4_fullface_tcn_gru`) có thể cải thiện dự đoán trạng thái chậm phản ứng cấp phút (`M1a-assess`, Mode 0) so với chỉ dùng mắt đơn thuần.
- **Công bố minh bạch về dữ liệu & lịch sử:**
  - Người 1 bị chặn cứng tại bộ nạp (`p0_data_guard.py`) trong toàn bộ P0–P5; đồng thời công bố rõ Người 1 đã từng được đánh giá ở `run01` và các vòng KSS trước đó.
  - Các số chẩn đoán trong mục 6.2 không có mã/đầu ra lưu trên đĩa được gắn nhãn `unverified_diagnostic_hypothesis` trong `evidence_registry.csv` (trừ `4.1 ms` xác minh là thời gian riêng PFLD `cv2.dnn`, không phải toàn bộ pipeline).
- **Quy mô thực tế tính lại ở P0 (13 người phát triển 2–14):**
  - **Bài chính `M1a-assess` (Mode 0, phút `[60,120)…[540,600)`, nhãn nghiêm ngặt cả kích thích và phản ứng trong phút, ≥3 phản ứng, `mean RT ≥ 450 ms`):**
    - Tập giao đồng bộ Camera–EEG (`29` phiên): **`{m1a_j0['n']}` phút** (`{m1a_j0['n0']}` âm, **`{m1a_j0['n1']}` dương = {100*m1a_j0['pos_rate']:.1f}%**), **`{manifest_info['task_summaries']['M1a_assess']['n_subjects_with_both_classes_joint_mode0']}/13` người** có đủ 2 lớp (những người chỉ có 1 lớp không gán AUC = 0,5 mà ghi không xác định; AUC gộp OOF vẫn hợp lệ).
    - Tập chỉ camera rộng (`33` phiên): **`{manifest_info['task_summaries']['M1a_assess']['eligible_cam_mode0']['n']}` phút** (`{manifest_info['task_summaries']['M1a_assess']['eligible_cam_mode0']['n1']}` dương).
    - Độ nhạy biên phút: có `{m1a_sens['n_boundary_responses_dropped_all_33_sessions']}` kích thích xuất hiện trong phút nhưng phản ứng kết thúc sau biên phút (trung vị RT = `{m1a_sens['dropped_rt_quantiles_s']['p50']} s`, có `{m1a_sens['dropped_rt_quantiles_s']['n_ge_500ms']}` phản ứng ≥ 500 ms), làm đổi nhãn ở `{m1a_sens['n_flipped_labels']}` phút so với quy tắc `stim_in_minute` (sẽ báo cáo song song độ nhạy).
    - Tập con mắt mở (`last5_closed = 0`, độ phủ 5s cuối ≥ 80%): `{m1a_eo['n']}` phút (`{m1a_eo['n1']}` dương) ở `M1a-assess`; `{m2a_eo['n']}` kích thích (`{m2a_eo['n1']}` dương) ở `M2a-PVT`.
  - **Bài phụ `M1a-forecast` (tập giao Mode 0):** `{manifest_info['task_summaries']['M1a_forecast']['eligible_joint_eeg_mode0']['n']}` phút (`{manifest_info['task_summaries']['M1a_forecast']['eligible_joint_eeg_mode0']['n1']}` dương).
  - **Bài phụ `M1b-KSS` (bỏ KSS=6, 18 đoạn 30s trong `[60,600)`, ≥80% hợp lệ):** `{m1b_j0['n']}` phiên đồng bộ (`{m1b_j0['n0']}` lớp 0 vs `{m1b_j0['n1']}` lớp 1).
  - **Bài phụ `M2a-PVT`:** `M2a-original` (Mode 0, t ≥ 30s) = `{m2a_j0['n']}` mẫu (`{m2a_j0['n1']}` dương, khớp tái lập `run01` `A3 person_BA = {m2a_repro['recomputed_person_ba']}`, `AUC = {m2a_repro['recomputed_pooled_auc']}`); `M2a-mode-compare` (Mode 1, t ≥ 90s) = `{m2a_j1['n']}` mẫu (`{m2a_j1['n1']}` dương).
  - **Bài phụ `M2b-eye/head`:** Thiếu nhãn duyệt người thật (`65/65` dòng `PENDING_HUMAN_REVIEW`); chỉ báo cáo đo kỹ thuật và ghi rõ chưa đánh giá theo nhãn người.
- **Khóa phép chia `split_manifest_v2.json`:** Giữ nguyên 13 lượt ngoài từ `run01`. Chính sách chia nội bộ: `{manifest_info['split_summary']['inner_split_policy']}` (số mẫu dương nhỏ nhất ở lượt chọn nội bộ = `{manifest_info['split_summary']['min_inner_val_pos_m1a']}`, ở lượt mục tiêu Teacher OOF = `{manifest_info['split_summary']['min_oof_target_pos_m1a']}`).
- **Ngân sách CPU đo thực tế (`run_budget_v2.json`):**
  - Toàn pipeline P1 đo thực trên 12 luồng song song: `{bench['p1_12workers_total_fps']} fps` (~`{bench['p1_est_33dev_sessions_uniform15hz_min']} phút` cho 33 phiên uniform 15 Hz); một luồng đơn là `{bench['p1_single_worker_full_pipeline_ms_per_frame']} ms/khung` (so với `4.1 ms` chỉ riêng PFLD).
  - 1 lượt học `A_net` (30 epoch, M1a) = `{bench['anet_one_fit_30ep_m1a_s']} s`; 1 lượt `B2_eegnet_gru_30s` (25 epoch, M1a) = `{bench['b2_eegnet_gru_one_fit_25ep_m1a_s']} s`.
  - Tổng dự kiến toàn bộ P1–P6 (kể cả P5 dữ liệu sẵn có trên đĩa): ~`{budget_v2['estimated_wall_minutes_by_phase']['total_estimated_minutes']} phút` (`{budget_v2['estimated_wall_minutes_by_phase']['total_estimated_hours']} giờ` tường máy).
- **Trạng thái P0:** **ĐẠT** — đủ điều kiện đi tiếp sang P1 (hợp đồng chạy được, chống rò rỉ đạt, bài chính có đủ 2 lớp trên mọi lượt học/chọn nội bộ).
"""
    (OUT_DIR / "DECISION_LOG.md").write_text(decision_log, encoding="utf-8")
    print(f"\n[P0] ALL P0 ARTIFACTS COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
