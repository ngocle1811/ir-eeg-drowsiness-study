"""G0 (Plan v3.2): Lock v3.2 contracts, audit label/window/regression differences vs v2.1,
diagnose Person 4 & Person 6 error sources, and build Data Governance & License Registry.
Strictly DEV subjects 2..14 ONLY (Person 1 blocked). Read-only on v2.1 outputs and raw data.
"""
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
V2_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
RUN01_DIR = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
DROZY_DIR = ROOT / "data" / "DROZY"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
G0_DIR = OUT_V3 / "g0_contract"
G0_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V2_DIR / "code"))
from p0_data_guard import DEV_SUBJECTS, assert_key_allowed, load_kss_dev_only  # noqa: E402
sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import decode_eye_events_s2  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_pvt_raw_and_regression():
    """Inspect raw PVT CSV files (DEV 2..14) for missing/early/outlier responses,
    and compare v3.2 1000/mean_RT_ms vs v2.1 mean(1000/RT_ms) on the exact 244 synced minutes.
    """
    df_rt = pd.read_csv(RUN01_DIR / "s0_dev_rt_events.csv", encoding="utf-8-sig")
    for k in df_rt["key"].unique():
        assert_key_allowed(k, allow_person1_p6=False)

    # Raw PVT line audit across all 33 DEV sessions
    raw_stats = {
        "n_sessions": 0,
        "total_stim_lines": 0,
        "missing_resp_lines": 0,
        "rt_lt_100ms_false_starts": 0,
        "rt_ge_500ms_lapses": 0,
        "rt_ge_1000ms": 0,
        "rt_ge_3000ms": 0,
        "rt_ge_5000ms": 0,
        "rt_nonpositive_or_bad": 0,
        "min_rt_ms": None,
        "max_rt_ms": None,
        "median_iti_s": None,
    }
    all_rts_ms = []
    all_itis_s = []
    kss_dev = load_kss_dev_only()
    dev_keys = sorted(df_rt["key"].unique())
    raw_stats["n_sessions"] = len(dev_keys)

    for key in dev_keys:
        assert_key_allowed(key, allow_person1_p6=False)
        pvt_path = DROZY_DIR / "pvt-rt" / f"{key}.csv"
        lines = [ln.strip() for ln in pvt_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        # Line 0 is start timestamp, subsequent lines are stim;resp
        for ln in lines[1:]:
            raw_stats["total_stim_lines"] += 1
            parts = ln.split(";")
            if len(parts) < 2 or not parts[1].strip():
                raw_stats["missing_resp_lines"] += 1
        sub = df_rt[df_rt["key"] == key].sort_values("stim_s")
        rts_ms = sub["local_rt"].to_numpy(dtype=float) * 1000.0
        all_rts_ms.extend(rts_ms.tolist())
        if len(sub) >= 2:
            all_itis_s.extend(np.diff(sub["stim_s"].to_numpy(dtype=float)).tolist())

    rts_arr = np.asarray(all_rts_ms, dtype=float)
    raw_stats["rt_lt_100ms_false_starts"] = int((rts_arr < 100.0).sum())
    raw_stats["rt_ge_500ms_lapses"] = int((rts_arr >= 500.0).sum())
    raw_stats["rt_ge_1000ms"] = int((rts_arr >= 1000.0).sum())
    raw_stats["rt_ge_3000ms"] = int((rts_arr >= 3000.0).sum())
    raw_stats["rt_ge_5000ms"] = int((rts_arr >= 5000.0).sum())
    raw_stats["rt_nonpositive_or_bad"] = int((~np.isfinite(rts_arr) | (rts_arr <= 0)).sum())
    raw_stats["min_rt_ms"] = round(float(np.min(rts_arr)), 2)
    raw_stats["p50_rt_ms"] = round(float(np.median(rts_arr)), 2)
    raw_stats["p95_rt_ms"] = round(float(np.percentile(rts_arr, 95)), 2)
    raw_stats["max_rt_ms"] = round(float(np.max(rts_arr)), 2)
    raw_stats["median_iti_s"] = round(float(np.median(all_itis_s)), 3)
    raw_stats["n_parsed_valid_responses"] = int(len(rts_arr))

    # Compare 1000/mean_RT_ms vs mean(1000/RT_ms) on exact 244 synced minutes
    df_m = pd.read_csv(V2_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")
    m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    mean_inv_rt = m1a["mean_inv_rt"].to_numpy(dtype=float)          # mean(1/RT_s) = mean(1000/RT_ms)
    inv_mean_rt = 1.0 / m1a["mean_rt_s"].to_numpy(dtype=float)      # 1/mean(RT_s) = 1000/mean_RT_ms
    diff = mean_inv_rt - inv_mean_rt  # By Jensen's inequality (1/x is convex for x>0), always >= 0!

    reg_cmp = {
        "n_minutes": int(len(m1a)),
        "jensen_inequality_always_nonnegative": bool((diff >= -1e-9).all()),
        "mean_inv_rt_avg_s_inv": round(float(np.mean(mean_inv_rt)), 4),
        "inv_mean_rt_avg_s_inv": round(float(np.mean(inv_mean_rt)), 4),
        "mean_abs_diff_s_inv": round(float(np.mean(np.abs(diff))), 4),
        "p95_abs_diff_s_inv": round(float(np.percentile(np.abs(diff), 95)), 4),
        "max_abs_diff_s_inv": round(float(np.max(np.abs(diff))), 4),
        "pearson_r": round(float(pearsonr(mean_inv_rt, inv_mean_rt)[0]), 5),
        "spearman_rho": round(float(spearmanr(mean_inv_rt, inv_mean_rt)[0]), 5),
        "note": (
            "By Jensen's inequality, mean(1000/RT_ms) >= 1000/mean_RT_ms. "
            "On minutes with a single very slow lapse (e.g. >1500ms) mixed with normal RTs, "
            "1000/mean_RT_ms drops more strongly and aligns monotonically with the binary threshold mean_RT >= 450ms (<= 2.222 s^-1)."
        ),
    }

    # Check forecast window feasibility: v3.2 [t-60, t) -> [t+30, t+60) vs v2.1 [t-30, t) -> [t, t+60)
    with (RUN01_DIR / "sync_audit.csv").open(encoding="utf-8-sig", newline="") as fh:
        sync_map = {r["key"]: r for r in csv.DictReader(fh)}
    sync_ok_keys = {
        k for k, sm in sync_map.items()
        if sm["cam_ok"] == "True" and float(sm["resp_p95_ms"]) <= 30.0 and float(sm["resp_uniq"]) >= 0.95
    }

    # Load P1 traces for camera coverage check
    traces = {}
    for key in dev_keys:
        d = np.load(V2_DIR / "p1_fullface" / "traces" / f"{key}.npz")
        traces[key] = {k: d[k] for k in ["source_s", "status_code", "p_closed_pair"]}

    def cam_cov(tr, a, b):
        m = (tr["source_s"] >= a) & (tr["source_s"] < b)
        if not m.any():
            return 0.0
        return float((tr["status_code"][m] == 0).mean())

    # Evaluate non-overlapping minute grid t = 60, 120, ..., 540 for v3.2 forecast: input [t-60, t), label [t+30, t+60)
    # Also evaluate 60s future window with 30s lead: input [t-60, t), label [t+30, t+90)
    ev_by_key = {k: grp for k, grp in df_rt.groupby("key")}
    fc_variants = {}
    for vname, lbl_offset, lbl_len in [
        ("v32_plan_30s_window_[t+30,t+60)", 30.0, 30.0),
        ("alt_60s_window_30s_lead_[t+30,t+90)", 30.0, 60.0),
        ("v21_ref_60s_window_0s_lead_[t,t+60)", 0.0, 60.0),
    ]:
        rows = []
        for key in dev_keys:
            sub_id = int(key.split("-")[0])
            tr = traces[key]
            t_max = float(tr["source_s"][-1])
            evs = ev_by_key[key]
            stim = evs["stim_s"].to_numpy(dtype=float)
            resp = evs["resp_s"].to_numpy(dtype=float)
            rt = evs["local_rt"].to_numpy(dtype=float)
            is_sync = key in sync_ok_keys
            for t in range(60, 600, 60):
                la, lb = t + lbl_offset, t + lbl_offset + lbl_len
                if lb > t_max + 1.0:
                    continue
                c1 = cam_cov(tr, t - 60.0, t - 30.0)
                c2 = cam_cov(tr, t - 30.0, float(t))
                in_win = (stim >= la) & (resp < lb)
                n_resp = int(in_win.sum())
                cam_ok = (c1 >= 0.80) and (c2 >= 0.80)
                if n_resp >= 3 and cam_ok:
                    mean_rt = float(np.mean(rt[in_win]))
                    y_lbl = int(mean_rt >= 0.450)
                    rows.append({"key": key, "subject": sub_id, "t": t, "n_resp": n_resp, "y": y_lbl, "sync": is_sync})
                else:
                    rows.append({"key": key, "subject": sub_id, "t": t, "n_resp": n_resp, "y": -1, "sync": is_sync, "cam_ok": cam_ok})
        df_v = pd.DataFrame(rows)
        valid_cam = df_v[df_v["y"] >= 0]
        valid_sync = valid_cam[valid_cam["sync"]]
        n_sub_2cls_sync = int(sum(1 for _, g in valid_sync.groupby("subject") if g["y"].nunique() == 2))
        fc_variants[vname] = {
            "total_grid_candidates": int(len(df_v)),
            "dropped_lt3_resp": int((df_v["n_resp"] < 3).sum()),
            "valid_cam_only_n": int(len(valid_cam)),
            "valid_cam_only_pos": int(valid_cam["y"].sum()),
            "valid_sync_n": int(len(valid_sync)),
            "valid_sync_pos": int(valid_sync["y"].sum()),
            "valid_sync_subjects_with_2classes": n_sub_2cls_sync,
            "median_resp_per_window_all_candidates": round(float(df_v["n_resp"].median()), 2),
        }

    return raw_stats, reg_cmp, fc_variants


def audit_eyes_open_definitions():
    """Compare v2 last5_closed=0 subset (115 mins) vs full-60s eyes-open definitions on the exact 244 synced minutes."""
    df_m = pd.read_csv(V2_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")
    m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)

    # Load P1 traces & decode eye events per session (same hysteresis 0.60/0.40, gap_limit=2.5*dt)
    ev_cache = {}
    tr_cache = {}
    for key in sorted(m1a["key"].unique()):
        assert_key_allowed(key, allow_person1_p6=False)
        d = np.load(V2_DIR / "p1_fullface" / "traces" / f"{key}.npz")
        t = d["source_s"]
        valid = d["status_code"] == 0
        pp = np.where(valid, d["p_closed_pair"], np.nan)
        dt = float(np.median(np.diff(t)))
        ev_res = decode_eye_events_s2(t, pp, valid, nominal_dt_s=dt, hi_thr=0.60, lo_thr=0.40, long_s=0.50)
        ev_cache[key] = ev_res["events"]
        tr_cache[key] = (t, valid, pp)

    rows = []
    for _, r in m1a.iterrows():
        key = r["key"]
        a, b = float(r["input_start_s"]), float(r["input_end_s"])
        t, valid, pp = tr_cache[key]
        m = (t >= a) & (t < b)
        cov_60s = float(valid[m].mean()) if m.any() else 0.0
        obs_closed_frac = float((pp[m & valid] >= 0.60).mean()) if (m & valid).any() else np.nan
        # Max single closure event overlapping [a, b)
        max_ev_s = 0.0
        n_ev_ge_400ms = 0
        n_ev_ge_500ms = 0
        n_ev_ge_800ms = 0
        for ev in ev_cache[key]:
            if ev["end_s"] > a and ev["start_s"] < b:
                dur = float(ev["observed_closed_s"])
                max_ev_s = max(max_ev_s, dur)
                if dur >= 0.40:
                    n_ev_ge_400ms += 1
                if dur >= 0.50:
                    n_ev_ge_500ms += 1
                if dur >= 0.80:
                    n_ev_ge_800ms += 1
        rows.append({
            "sample_id": r["sample_id"],
            "subject": int(r["subject"]),
            "key": key,
            "y": int(r["y"]),
            "v2_last5_eo": bool(r["is_eyes_open_last5"]),
            "cov_60s": round(cov_60s, 4),
            "obs_closed_frac_60s": round(obs_closed_frac, 4),
            "max_closure_event_s": round(max_ev_s, 4),
            "full60s_eo_no_closure_ge400ms": bool(cov_60s >= 0.80 and n_ev_ge_400ms == 0),
            "full60s_eo_no_closure_ge500ms": bool(cov_60s >= 0.80 and n_ev_ge_500ms == 0),
            "full60s_eo_no_closure_ge800ms": bool(cov_60s >= 0.80 and n_ev_ge_800ms == 0),
            "full60s_strict_zero_closed_frames": bool(cov_60s >= 0.80 and obs_closed_frac == 0.0),
        })

    df_eo = pd.DataFrame(rows)
    df_eo.to_csv(G0_DIR / "g0_eyes_open_subsets_244.csv", index=False, encoding="utf-8-sig")

    summary = {}
    for col in [
        "v2_last5_eo",
        "full60s_eo_no_closure_ge400ms",
        "full60s_eo_no_closure_ge500ms",
        "full60s_eo_no_closure_ge800ms",
        "full60s_strict_zero_closed_frames",
    ]:
        sub = df_eo[df_eo[col]]
        n_2cls = int(sum(1 for _, g in sub.groupby("subject") if g["y"].nunique() == 2))
        summary[col] = {
            "n_minutes": int(len(sub)),
            "n_pos": int(sub["y"].sum()),
            "pos_rate": round(float(sub["y"].mean()), 4) if len(sub) else None,
            "n_subjects": int(sub["subject"].nunique()),
            "n_subjects_with_2classes": n_2cls,
        }
    return summary


def diagnose_person4_and_person6():
    """Quantitative diagnosis of Person 4 (FPR=76.2%) and Person 6 (FPR=58.3%, AUC=1.000) vs other 11 DEV subjects."""
    df_pred = pd.read_csv(V2_DIR / "p2_camera" / "camera_m1a_predictions_v2.csv", encoding="utf-8-sig")
    df_qc = pd.read_csv(V2_DIR / "p1_fullface" / "p1_qc_by_session.csv", encoding="utf-8-sig")
    kss_dev = load_kss_dev_only()

    df_pred["anet_mean3_p"] = df_pred[["m0_p_A_net_s11", "m0_p_A_net_s29", "m0_p_A_net_s47"]].mean(axis=1)
    df_pred["a0_p"] = df_pred["m0_p_A0_run01_eye"]

    # Extract session-level visual statistics from P1 traces (exact 33 DEV sessions present in P1 QC)
    sess_rows = []
    for key in sorted(df_qc["key"].unique()):
        assert_key_allowed(key, allow_person1_p6=False)
        subj = int(key.split("-")[0])
        d = np.load(V2_DIR / "p1_fullface" / "traces" / f"{key}.npz")
        v = d["status_code"] == 0
        p_sub = df_pred[df_pred["key"] == key]
        qc_row = df_qc[df_qc["key"] == key].iloc[0]
        sess_rows.append({
            "key": key,
            "subject": subj,
            "kss": int(kss_dev[key]),
            "eye_clean_pct": float(qc_row["eye_clean_pct"]),
            "pnp_reproj_med_px": float(qc_row["pnp_reproj_med_px"]),
            "auto_r_ear": float(qc_row["auto_r_ear"]),
            "auto_r_mar": float(qc_row["auto_r_mar"]),
            "mean_p_closed": round(float(np.nanmean(d["p_closed_pair"][v])), 4),
            "frac_p_closed_ge06": round(float(np.mean(d["p_closed_pair"][v] >= 0.60)), 4),
            "med_ear": round(float(np.nanmedian(d["ear_pair"][v])), 4),
            "med_mar": round(float(np.nanmedian(d["mar_outer"][v])), 4),
            "med_head_y": round(float(np.nanmedian(d["head_y_norm"][v])), 4),
            "med_pitch": round(float(np.nanmedian(d["pitch_proxy"][v])), 4),
            "med_brow_eye": round(float(np.nanmedian(d["brow_eye_norm"][v])), 4),
            "m1a_n_min": int(len(p_sub)),
            "m1a_n_pos": int(p_sub["y"].sum()) if len(p_sub) else 0,
            "anet_mean_p_on_y0": round(float(p_sub[p_sub["y"] == 0]["anet_mean3_p"].mean()), 4) if (p_sub["y"] == 0).any() else None,
            "anet_mean_p_on_y1": round(float(p_sub[p_sub["y"] == 1]["anet_mean3_p"].mean()), 4) if (p_sub["y"] == 1).any() else None,
            "a0_mean_p_on_y0": round(float(p_sub[p_sub["y"] == 0]["a0_p"].mean()), 4) if (p_sub["y"] == 0).any() else None,
        })

    df_s = pd.DataFrame(sess_rows)
    df_s.to_csv(G0_DIR / "g0_session_feature_profile_33dev.csv", index=False, encoding="utf-8-sig")

    # Compare P4 and P6 alert sessions vs population distribution of alert (KSS<=3) sessions
    alert_all = df_s[df_s["kss"] <= 3]
    alert_others = df_s[(df_s["kss"] <= 3) & (~df_s["subject"].isin([4, 6]))]

    def stats_group(df_g):
        return {
            "n_sessions": int(len(df_g)),
            "mean_p_closed": round(float(df_g["mean_p_closed"].mean()), 4),
            "med_ear": round(float(df_g["med_ear"].median()), 4),
            "med_mar": round(float(df_g["med_mar"].median()), 4),
            "med_head_y": round(float(df_g["med_head_y"].median()), 4),
            "med_pitch": round(float(df_g["med_pitch"].median()), 4),
            "med_brow_eye": round(float(df_g["med_brow_eye"].median()), 4),
            "eye_clean_pct_mean": round(float(df_g["eye_clean_pct"].mean()), 3),
        }

    p6_detail = df_s[df_s["subject"] == 6].to_dict(orient="records")
    p4_detail = df_s[df_s["subject"] == 4].to_dict(orient="records")
    # Percentile rank of P6-1 and P4-1 among all 33 DEV sessions for key features
    def pct_rank(val, col):
        return round(float((df_s[col] <= val).mean() * 100.0), 1)

    p6_1 = df_s[df_s["key"] == "6-1"].iloc[0]
    p4_1 = df_s[df_s["key"] == "4-1"].iloc[0]

    diag = {
        "alert_others_kss_le3_reference": stats_group(alert_others),
        "person_6_sessions": p6_detail,
        "person_4_sessions": p4_detail,
        "person_6_session_6_1_percentile_ranks_across_33dev": {
            "med_ear_pct": pct_rank(p6_1["med_ear"], "med_ear"),
            "mean_p_closed_pct": pct_rank(p6_1["mean_p_closed"], "mean_p_closed"),
            "med_head_y_pct": pct_rank(p6_1["med_head_y"], "med_head_y"),
            "med_pitch_pct": pct_rank(p6_1["med_pitch"], "med_pitch"),
            "med_brow_eye_pct": pct_rank(p6_1["med_brow_eye"], "med_brow_eye"),
            "eye_clean_pct": float(p6_1["eye_clean_pct"]),
        },
        "person_4_session_4_1_percentile_ranks_across_33dev": {
            "med_ear_pct": pct_rank(p4_1["med_ear"], "med_ear"),
            "mean_p_closed_pct": pct_rank(p4_1["mean_p_closed"], "mean_p_closed"),
            "med_head_y_pct": pct_rank(p4_1["med_head_y"], "med_head_y"),
            "med_pitch_pct": pct_rank(p4_1["med_pitch"], "med_pitch"),
            "med_brow_eye_pct": pct_rank(p4_1["med_brow_eye"], "med_brow_eye"),
            "eye_clean_pct": float(p4_1["eye_clean_pct"]),
        },
    }
    return diag


def build_data_governance_registry():
    """Plan v3.2 Section 10 line 140: Explicit license, derivatives, cloud processor & privacy profile per dataset."""
    drozy_pdf = DROZY_DIR / "DROZY-LicenseAgreement-20180718.pdf"
    mrl_zip = ROOT / "data" / "external" / "public_eye_20261119" / "mrl" / "mrlEyes_2018_01.zip"
    cui_mat = ROOT / "data" / "external" / "cui_eeg" / "unbalanced_dataset.mat"

    datasets = [
        {
            "dataset": "DROZY (ULg Multimodality Drowsiness Database)",
            "local_status": "ON_DISK",
            "license_evidence_file": str(drozy_pdf),
            "license_sha256": sha256_file(drozy_pdf) if drozy_pdf.exists() else None,
            "key_terms": [
                "Term 1 (Ownership): ULg-INTELSIG owns database and content; sole distributor.",
                "Term 2 (Redistribution): CANNOT distribute the database, in full or in part, to any third party without prior written approval from ULg-INTELSIG.",
                "Term 4 (Commercial use): Research and evaluation purposes ONLY; no commercial product development.",
                "Term 5 (Protection of identity): Cannot reveal identities of subjects.",
                "Term 6 (Publication): Cannot show or display in any form the images in the database, except those marked as being publishable.",
                "Term 8 (Citation): Must cite Massoz et al., WACV 2016.",
            ],
            "derivatives_risk": "Crops and visual embeddings extracted from DROZY videos may remain personally identifiable biometric derivatives; Private cloud dataset does NOT waive Term 2 (third-party upload/transfer ambiguity).",
            "cloud_upload_decision": "LOCAL_ONLY_UNTIL_WRITTEN_APPROVAL_OR_LEGAL_CLEARANCE",
            "allowed_local_use": "Research & evaluation locally on PC (DEV subjects 2..14; Person 1 blocked during development).",
            "git_policy": "NEVER commit raw videos, frame PNGs, EDF, or biometric embeddings/crops; commit only aggregate metrics/code/plans.",
        },
        {
            "dataset": "MRL Eye Dataset (84,898 IR eye crops, 37 subjects)",
            "local_status": "ON_DISK (ZIP + decoded v2 cache)",
            "license_evidence_file": str(ROOT / "data" / "external" / "public_eye_20261119" / "download_manifest.json"),
            "license_sha256": sha256_file(mrl_zip) if mrl_zip.exists() else None,
            "key_terms": [
                "Published by MRL VSB-TUO (http://mrl.cs.vsb.cz/eyedataset) for research use; verify exact non-commercial/redistribution clause before cloud upload.",
                "Original label convention: 0=closed, 1=open; v2 cache inverted to y_closed (1=closed).",
                "Historical disclosure: 5 TEST subjects were already evaluated on 2026-11-19.",
            ],
            "derivatives_risk": "Periocular/eye images are biometric data; even Private Kaggle datasets are stored on third-party infrastructure (Google/Kaggle).",
            "cloud_upload_decision": "HOLD_LOCAL_OR_VERIFY_REDISTRIBUTION_CLAUSE_BEFORE_UPLOAD",
            "allowed_local_use": "Local training/screening on PC; check Kaggle/RunPod ToS and MRL terms before any cloud staging.",
            "git_policy": "NEVER commit ZIP, decoded .npz, or eye images.",
        },
        {
            "dataset": "Cui et al. Sustaining-Attention Driving EEG (11 subjects, 2,952 x 3s)",
            "local_status": "ON_DISK",
            "license_evidence_file": str(ROOT / "data" / "external" / "cui_eeg" / "figshare_16586957_meta.json"),
            "license_sha256": sha256_file(cui_mat) if cui_mat.exists() else None,
            "key_terms": [
                "Figshare record 16586957 (derived from Cao et al. 2019); pre-processed 3s ICA-cleaned epochs.",
                "Only valid for 3-second epoch pretraining/ablation; NEVER stitch into 30s sequences.",
            ],
            "derivatives_risk": "Low re-identification risk compared to facial images, still verify Figshare license before external upload.",
            "cloud_upload_decision": "VERIFY_FIGSHARE_LICENSE_BEFORE_CLOUD",
            "allowed_local_use": "Local 3s EEG research/pretraining.",
            "git_policy": "NEVER commit raw .mat or .npz.",
        },
        {
            "dataset": "UTA-RLDD (60 subjects RGB; local disk has 5-fold blink features + partial Fold 2-3 videos)",
            "local_status": "PARTIAL_ON_DISK (5-fold blink .npy + Fold 2-3 videos)",
            "license_evidence_file": str(ROOT / "data" / "external" / "public_eye_20261119" / "README.md"),
            "license_sha256": None,
            "key_terms": [
                "Academic research dataset (Ghoddoosian et al., CVPRW 2019); RGB videos (NOT IR), video-level labels 0/5/10 (NOT frame eye labels or minute RT).",
                "Code repo LICENSE does NOT grant commercial or redistribution rights for raw videos.",
            ],
            "derivatives_risk": "Full-face RGB videos/crops contain clear facial identity; do NOT upload raw videos or face crops to third-party clouds without explicit license check.",
            "cloud_upload_decision": "LOCAL_ONLY_UNTIL_LICENSE_VERIFIED",
            "allowed_local_use": "Local RGB blink/architecture benchmarks (kept strictly separate from IR DROZY labels).",
            "git_policy": "NEVER commit videos, crops, or .npy feature archives.",
        },
        {
            "dataset": "SEED-VIG (SJTU, 23 subjects x 2h, 17-ch EEG with O1/O2, PERCLOS)",
            "local_status": "NOT_DOWNLOADED (requires signed agreement)",
            "license_evidence_file": "https://bcmi.sjtu.edu.cn/home/seed/resource/license/SEED-VIG%20license.pdf",
            "license_sha256": None,
            "key_terms": [
                "Requires formal signed license agreement with SJTU BCMI lab; strictly academic non-commercial, no redistribution to third parties.",
                "Contains EEG + PERCLOS (eye closure rate), NO public face video -> cannot directly prove camera KD without paired video.",
            ],
            "derivatives_risk": "Signed agreement typically prohibits uploading to external cloud platforms shared with third parties.",
            "cloud_upload_decision": "BLOCKED_NOT_DOWNLOADED_AND_REQUIRES_AGREEMENT_REVIEW",
            "allowed_local_use": "Only after user obtains official approval and verifies waveform/unit/reference specs.",
            "git_policy": "NEVER commit any SEED-VIG data.",
        },
        {
            "dataset": "NTHU-DDD (IR night/glasses drowsiness dataset)",
            "local_status": "NOT_DOWNLOADED (requires official request/license)",
            "license_evidence_file": "Pending official NTHU dataset agreement",
            "license_sha256": None,
            "key_terms": [
                "Academic research license required from NTHU; separate label taxonomy from DROZY PVT RT.",
            ],
            "derivatives_risk": "Facial IR video/crops are biometric data.",
            "cloud_upload_decision": "BLOCKED_NOT_DOWNLOADED",
            "allowed_local_use": "Conditional branch V3-3B only after official download approval.",
            "git_policy": "NEVER commit any NTHU-DDD data.",
        },
        {
            "dataset": "V3-4 New Human Subjects (Pilot 3-5 dev + Main cohort + Locked Holdout)",
            "local_status": "NOT_COLLECTED_YET",
            "license_evidence_file": "Requires written Informed Consent Form (IRB/ethics & data scope) BEFORE recording",
            "license_sha256": None,
            "key_terms": [
                "Written participant consent MUST explicitly state: data types (IR video, EEG, PVT), storage location, retention duration, who has access, and whether off-machine cloud processing is permitted.",
                "Safety rule: Supervised indoor/simulator collection ONLY; NEVER induce drowsiness on public roads.",
            ],
            "derivatives_risk": "Eye/face crops and embeddings are NOT automatically anonymous; keep raw video & identifiable tensors local unless explicit written consent names the cloud processor.",
            "cloud_upload_decision": "LOCAL_BY_DEFAULT_UNLESS_EXPLICIT_CONSENT_AND_DPA",
            "allowed_local_use": "Controlled local pipeline with hard holdout guard.",
            "git_policy": "NEVER commit personal videos, tensors, or per-person identifiable details without privacy review.",
        },
    ]
    return {"schema_version": "2026-11-28-v3.2-data-governance", "datasets": datasets}


def main():
    t0 = time.perf_counter()
    print("[G0] Running v3.2 contract audit, label/window checks, P4/P6 diagnosis, and data governance...", flush=True)

    pvt_raw, reg_cmp, fc_variants = audit_pvt_raw_and_regression()
    eo_summary = audit_eyes_open_definitions()
    p4_p6_diag = diagnose_person4_and_person6()
    governance = build_data_governance_registry()

    contract_v32 = {
        "schema_version": "2026-11-28-v3.2-g0-locked",
        "plan_source": "ir_eeg_poc/plans/20261127_v3_two_tier_dms_eeg_kaggle/PLAN_V3_TWO_TIER_DMS_EEG_KAGGLE.md",
        "v2_1_preserved_read_only": True,
        "person1_blocked_during_dev": True,
        "dev_subjects": list(DEV_SUBJECTS),
        "tier1_contract": {
            "eye_long_closure_baseline_s": 1.2,
            "eye_long_closure_candidate_s": 1.5,
            "hysteresis_hi_lo": [0.60, 0.40],
            "gap_limit_mult_dt": 2.5,
            "missing_face_state": "unknown (NEVER coerced to open or closed)",
            "head_nod_rule_note": "v2.1 static head_y drop >=0.25*IOD for >=1.0s is audited as baseline; v3.2 requires dynamic nod trajectory (downward drop + recovery / velocity) separated from static look-down.",
        },
        "tier2_contract": {
            "primary_task": {
                "name": "M1a_assess_Mode0",
                "camera_window": "[t-60, t)",
                "label_window": "[t-60, t)",
                "binary_label": "mean(RT) >= 450 ms over stimuli with stim_s >= t-60 and resp_s < t, requiring >= 3 valid responses",
                "regression_target_v32_locked": "1000 / mean_RT_ms (unit: s^-1, strictly monotonic with binary threshold 2.222 s^-1)",
                "regression_target_v21_reference": "mean(1000 / RT_ms) (reported alongside for exact v2.1 traceability)",
                "pvt_outlier_and_missing_policy": {
                    "false_start_lt_100ms": "Exclude from valid responses (0 found in 33 DEV DROZY sessions)",
                    "missing_response_or_device_error": "Log separately, do not impute RT=0; exclude window if valid responses < 3",
                    "long_lapse_ge_500ms": "RETAIN (core drowsiness signal, never trim as outlier)",
                },
            },
            "secondary_task_forecast": {
                "plan_v32_spec": "camera [t-60, t) -> mean RT in [t+30, t+60), >= 3 valid responses",
                "v21_reference_spec": "camera [t-30, t) -> mean RT in [t, t+60), >= 3 valid responses",
                "feasibility_audit_on_drozy_dev": fc_variants,
            },
            "eyes_open_subgroups": {
                "v2_comparable_primary_eo": "last5_closed == 0 with last5 coverage >= 80% (exact same 115 synced minutes, 21 pos, 12 subjects as v2.1)",
                "full_60s_eo_separate": "cov_60s >= 80% AND zero closure events >= 500 ms (permits natural blinks < 500 ms; also audited at 400 ms and 800 ms)",
                "measured_counts_on_244_synced": eo_summary,
            },
            "strict_nested_oof_boundary_rule": (
                "For every outer fold (heldout X) AND every inner fold (inner_train S_in, inner_val V_in), "
                "teacher OOF targets for training subjects S MUST be generated by cross-validating the teacher strictly inside S "
                "(normalization, Streaming EA R0, hyperparameter C, and calibration all fitted without seeing target subject, V_in, or X)."
            ),
        },
        "pvt_raw_audit_33dev": pvt_raw,
        "regression_formula_comparison_244": reg_cmp,
        "person4_person6_diagnosis": p4_p6_diag,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    (G0_DIR / "g0_contract_v32.json").write_text(json.dumps(contract_v32, indent=2, ensure_ascii=False), encoding="utf-8")
    (G0_DIR / "g0_data_governance_v32.json").write_text(json.dumps(governance, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Vietnamese markdown summary for G0 Data Governance
    md_lines = [
        "# Hồ sơ Quyền Dữ liệu, Giấy phép và Riêng tư (Cổng G0 — Kế hoạch v3.2)",
        "",
        "Nguyên tắc bắt buộc của v3.2: **Dataset để Private trên đám mây KHÔNG thay thế giấy phép sử dụng hay sự đồng ý của người tham gia.** Khi chưa có căn cứ rõ ràng, xử lý hoàn toàn cục bộ trên máy PC.",
        "",
        "| Nguồn dữ liệu | Trạng thái trên đĩa | Quyết định đẩy mây | Lưu ý pháp lý & riêng tư chính |",
        "|---|---|---|---|",
    ]
    for ds in governance["datasets"]:
        md_lines.append(
            f"| {ds['dataset']} | `{ds['local_status']}` | **`{ds['cloud_upload_decision']}`** | {ds['key_terms'][0]} {ds['derivatives_risk']} |"
        )
    (G0_DIR / "G0_DATA_GOVERNANCE_V32.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== G0 AUDIT SUMMARY ===")
    print("PVT raw 33 DEV:", json.dumps(pvt_raw, indent=2))
    print("Regression 1000/mean_RT vs mean(1000/RT):", json.dumps(reg_cmp, indent=2))
    print("Forecast window feasibility:", json.dumps(fc_variants, indent=2))
    print("Eyes-open definitions on 244 synced mins:", json.dumps(eo_summary, indent=2))
    print("Person 6 (6-1) percentiles across 33 DEV:", json.dumps(p4_p6_diag["person_6_session_6_1_percentile_ranks_across_33dev"], indent=2))
    print("Person 4 (4-1) percentiles across 33 DEV:", json.dumps(p4_p6_diag["person_4_session_4_1_percentile_ranks_across_33dev"], indent=2))
    print(f"[G0] COMPLETE in {contract_v32['elapsed_s']}s -> {G0_DIR}")


if __name__ == "__main__":
    main()
