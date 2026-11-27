"""P6 Step 2 & Step 3:
  Part A — ONE-TIME Post-Lock Evaluation on Person 1 (ONLY after final_lock_v2.json exists, DEV reload
           verification PASSED, and p1_extract_fullface_ir.py --holdout-p6-unlock finished).
           ZERO parameter/threshold changes after viewing Person 1!
           Explicitly discloses that Person 1 was previously evaluated in run01 and earlier KSS rounds.
  Part B — Generate 4 clean publication-quality summary figures in p6_final/figures/ (NO raw face images!):
           1) fig1_m1a_mode0_ABTC_comparison.png
           2) fig2_eyes_open_and_camera_loss.png
           3) fig3_mode0_vs_mode1_and_EA.png
           4) fig4_p5a1_cui_channels_and_m2a_orig.png
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from p0_data_guard import (
    DROZY_DIR,
    FINAL_LOCK_PATH,
    OUT_DIR,
    RUN01_DIR,
    assert_key_allowed,
    guarded_pvt_path,
)
from p2_camera_features import extract_30s_fullface_features, extract_minute_fullface_features
from p2_camera_models import SEEDS_V2, FullfaceTCNGRU, predict_anet

sys.path.insert(0, str(RUN01_DIR / "code"))
from s0_run_audit import parse_pvt_file  # noqa: E402
from s2_verify_and_select_yunet import decode_eye_events_s2  # noqa: E402

P1_TRACES = OUT_DIR / "p1_fullface" / "traces"
P2_DIR = OUT_DIR / "p2_camera"
P3_DIR = OUT_DIR / "p3_eeg_teacher"
P4_DIR = OUT_DIR / "p4_distill"
P5_DIR = OUT_DIR / "p5_external_multidata"
P6_DIR = OUT_DIR / "p6_final"
FIG_DIR = P6_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def window_eye_qc(trace: dict, left_s: float, right_s: float) -> dict:
    """Exact same causal eye coverage/closed check as p0_build_contract.py."""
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


def eval_binary_safe(y: np.ndarray, probs: np.ndarray, thr: float) -> dict:
    """Compute binary metrics safely (returns None for AUC/BA when single-class, NEVER assigns 0.5)."""
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= float(thr)).astype(int)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    has_both = (n0 > 0) and (n1 > 0)
    auc = round(float(roc_auc_score(y, probs)), 4) if has_both else None
    ba = round(float(balanced_accuracy_score(y, preds)), 4) if has_both else None
    rec = round(float((preds[y == 1] == 1).mean()), 4) if n1 > 0 else None
    fpr = round(float((preds[y == 0] == 1).mean()), 4) if n0 > 0 else None
    brier = round(float(brier_score_loss(y, np.clip(probs, 0.0, 1.0))), 4) if len(y) > 0 else None
    acc = round(float((preds == y).mean()), 4) if len(y) > 0 else None
    return {
        "n": int(len(y)),
        "n0": n0,
        "n1": n1,
        "has_both_classes": has_both,
        "threshold": round(float(thr), 4),
        "auc": auc,
        "ba": ba,
        "recall": rec,
        "fpr": fpr,
        "brier": brier,
        "acc": acc,
        "mean_prob": round(float(np.mean(probs)), 4) if len(probs) > 0 else None,
        "pred_pos_count": int(preds.sum()),
    }


def count_m2b_alarms_one_session(tr: dict) -> dict:
    """Exact same deterministic M2b technical alarm rule as p2_run_camera_suite.py (NOT_HUMAN_EVALUATED)."""
    t = tr["source_s"]
    dur_h = float(t[-1] - t[0]) / 3600.0
    valid = tr["status_code"] == 0
    pp = np.where(valid, tr["p_closed_pair"], np.nan)
    dt = float(np.median(np.diff(t)))
    ev = decode_eye_events_s2(t, pp, valid, nominal_dt_s=dt, hi_thr=0.60, lo_thr=0.40, long_s=1.20)
    n_long_eye = int(ev["n_events_long_obs"])

    hy = np.where(valid, tr["head_y_norm"], np.nan)
    n_nods = 0
    in_nod = False
    nod_start_t = 0.0
    win_n = int(round(60.0 / max(dt, 1e-3)))
    base_hy = np.nan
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
        else:
            if in_nod:
                if (float(t[i]) - nod_start_t) >= 1.0:
                    n_nods += 1
                in_nod = False
    return {
        "duration_min": round(dur_h * 60.0, 2),
        "n_long_eye_ge1p2s": n_long_eye,
        "eye_alarms_per_hour": round(n_long_eye / max(dur_h, 1e-6), 2),
        "n_head_nod_ge1p0s": n_nods,
        "head_nod_alarms_per_hour": round(n_nods / max(dur_h, 1e-6), 2),
    }


def run_person1_post_lock_check() -> dict:
    """ONE-TIME Person 1 evaluation strictly AFTER final_lock_v2.json and DEV reload verification pass."""
    assert FINAL_LOCK_PATH.exists(), f"REFUSING Person 1 eval: {FINAL_LOCK_PATH} does not exist!"
    reload_path = P6_DIR / "reload_verification_v2.json"
    assert reload_path.exists(), f"REFUSING Person 1 eval: {reload_path} does not exist!"
    reload_ver = json.loads(reload_path.read_text(encoding="utf-8"))
    assert reload_ver.get("passed") is True, "REFUSING Person 1 eval: DEV reload verification did not pass!"

    lock = json.loads(FINAL_LOCK_PATH.read_text(encoding="utf-8"))
    ckpt_m1a = torch.load(Path(lock["primary_locked_model"]["local_checkpoint_path"]), map_location="cpu", weights_only=False)
    ckpt_kss = torch.load(Path(lock["separate_auxiliary_kss_model"]["local_checkpoint_path"]), map_location="cpu", weights_only=False)
    assert ckpt_m1a["requires_eeg_eog_or_labels"] is False
    assert ckpt_kss["requires_eeg_eog_or_labels"] is False

    # Load Person 1 KSS row 1 (unlocked ONLY after lock check above!)
    kss_line1 = (DROZY_DIR / "KSS.txt").read_text(encoding="utf-8").strip().splitlines()[0]
    p1_kss = {f"1-{i+1}": int(v) for i, v in enumerate(kss_line1.strip().split())}

    # Load Person 1 extracted full-face IR traces
    p1_traces = {}
    for sess in (1, 2, 3):
        key = f"1-{sess}"
        assert_key_allowed(key, allow_person1_p6=True)
        tr_path = P1_TRACES / f"{key}.npz"
        assert tr_path.exists(), f"Missing Person 1 P1 trace: {tr_path}. Run p1_extract_fullface_ir.py --holdout-p6-unlock first."
        d = np.load(tr_path)
        p1_traces[key] = {k: d[k] for k in d.files}

    # Build Person 1 M1a-assess Mode 0 minutes [60,120)...[540,600)
    minute_bins = [(a, a + 60) for a in range(60, 600, 60)]
    min_rows = []
    X_m1a_list = []
    boundary_dropped_total = 0
    boundary_label_flips = 0
    excluded_minutes = []

    for sess in (1, 2, 3):
        key = f"1-{sess}"
        tr = p1_traces[key]
        pvt_path = guarded_pvt_path(key, allow_person1_p6=True)
        _, raw_events, _ = parse_pvt_file(pvt_path)
        valid_evs = [e for e in raw_events if e.get("valid", False)]

        for a, b in minute_bins:
            strict_evs = [e for e in valid_evs if (e["stim_s"] >= a) and (e["resp_s"] < b)]
            stim_in_evs = [e for e in valid_evs if (e["stim_s"] >= a) and (e["stim_s"] < b)]
            n_drop = len(stim_in_evs) - len(strict_evs)
            boundary_dropped_total += n_drop

            qc_h1 = window_eye_qc(tr, float(a), float(a + 30))
            qc_h2 = window_eye_qc(tr, float(a + 30), float(b))
            qc_last5 = window_eye_qc(tr, float(b - 5), float(b))
            cam_ok = (qc_h1["cov"] >= 0.80) and (qc_h2["cov"] >= 0.80)
            eo_flag = bool(qc_last5["cov"] >= 0.80 and np.isfinite(qc_last5["closed_frac"]) and qc_last5["closed_frac"] == 0.0)

            n_strict = len(strict_evs)
            mean_rt = float(np.mean([e["rt_s"] for e in strict_evs])) if n_strict > 0 else np.nan
            mean_inv_rt = float(np.mean([1.0 / e["rt_s"] for e in strict_evs])) if n_strict > 0 else np.nan
            y_strict = int(mean_rt >= 0.450) if n_strict >= 3 else -1

            mean_rt_sens = float(np.mean([e["rt_s"] for e in stim_in_evs])) if len(stim_in_evs) > 0 else np.nan
            y_sens = int(mean_rt_sens >= 0.450) if len(stim_in_evs) >= 3 else -1

            if n_strict < 3 or not cam_ok:
                excluded_minutes.append({
                    "key": key, "minute": f"[{a},{b})",
                    "n_strict": n_strict, "cov_h1": round(qc_h1["cov"], 4), "cov_h2": round(qc_h2["cov"], 4),
                    "reason": "lt_3_responses" if n_strict < 3 else "cam_cov_lt_80pct",
                })
                continue

            if y_sens != -1 and y_sens != y_strict:
                boundary_label_flips += 1

            ft = extract_minute_fullface_features(tr, float(a), float(b), anchor=None)
            assert ft is not None
            X_m1a_list.append(ft["seq_2x15x28"][:, :, :24].astype(np.float32))
            min_rows.append({
                "sample_id": f"M1a_assess_{key}_m{a:03d}_{b:03d}",
                "subject": 1,
                "key": key,
                "kss_raw": p1_kss[key],
                "input_start_s": a,
                "input_end_s": b,
                "n_valid_resp": n_strict,
                "n_boundary_dropped": n_drop,
                "mean_rt_s": round(mean_rt, 5),
                "mean_inv_rt": round(mean_inv_rt, 5),
                "y": y_strict,
                "y_sensitivity_stim_in_min": y_sens,
                "cam_cov_h1": round(qc_h1["cov"], 4),
                "cam_cov_h2": round(qc_h2["cov"], 4),
                "is_eyes_open_last5": eo_flag,
            })

    X_p1 = np.stack(X_m1a_list, axis=0)
    y_p1 = np.array([r["y"] for r in min_rows], dtype=int)
    rt_p1 = np.array([r["mean_rt_s"] for r in min_rows], dtype=np.float64)
    eo_p1 = np.array([r["is_eyes_open_last5"] for r in min_rows], dtype=bool)
    keys_p1 = np.array([r["key"] for r in min_rows])

    # Run LOCKED primary M1a-assess Mode 0 camera-only model (ZERO parameter changes!)
    cfg = ckpt_m1a["cfg"]
    mn, sd = ckpt_m1a["mean"], ckpt_m1a["std"]
    seed_probs = {}
    seed_metrics = {}
    for s in SEEDS_V2:
        mod = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=cfg["dropout"], aux_dim=0)
        mod.load_state_dict(ckpt_m1a["seed_state_dicts"][str(s)], strict=True)
        p_s = predict_anet(mod, X_p1, mn, sd)
        seed_probs[s] = p_s
        thr_s = float(ckpt_m1a["seed_thresholds"][s] if s in ckpt_m1a["seed_thresholds"] else ckpt_m1a["seed_thresholds"][str(s)])
        seed_metrics[str(s)] = eval_binary_safe(y_p1, p_s, thr_s)

    ens_prob = np.mean([seed_probs[s] for s in SEEDS_V2], axis=0)
    ens_thr = float(ckpt_m1a["ensemble_threshold"])
    ens_metrics = eval_binary_safe(y_p1, ens_prob, ens_thr)
    eo_metrics = eval_binary_safe(y_p1[eo_p1], ens_prob[eo_p1], ens_thr) if eo_p1.any() else None

    # Continuous Spearman correlation with mean_rt_s across Person 1 minutes (descriptive)
    rho_rt, _ = spearmanr(ens_prob, rt_p1)
    per_session_m1a = {}
    for sess in (1, 2, 3):
        key = f"1-{sess}"
        km = keys_p1 == key
        per_session_m1a[key] = {
            "kss_raw": p1_kss[key],
            "mean_rt_ms": round(float(np.mean(rt_p1[km]) * 1000.0), 1) if km.any() else None,
            "max_rt_ms": round(float(np.max(rt_p1[km]) * 1000.0), 1) if km.any() else None,
            "ensemble": eval_binary_safe(y_p1[km], ens_prob[km], ens_thr),
            "per_seed_mean_prob": {str(s): round(float(np.mean(seed_probs[s][km])), 4) for s in SEEDS_V2},
        }

    # Save row-level predictions CSV for Person 1
    for i, r in enumerate(min_rows):
        r["prob_ens"] = round(float(ens_prob[i]), 5)
        r["pred_ens"] = int(ens_prob[i] >= ens_thr)
        for s in SEEDS_V2:
            r[f"prob_s{s}"] = round(float(seed_probs[s][i]), 5)
    pd.DataFrame(min_rows).to_csv(P6_DIR / "holdout_person1_predictions_v2.csv", index=False, encoding="utf-8-sig")

    # Separate Auxiliary M1b-KSS locked model evaluation on Person 1 (1-1 KSS=3, 1-2 KSS=6 dropped, 1-3 KSS=7)
    kss_rows = {}
    kss_cfg = ckpt_kss["cfg"]
    kss_mn, kss_sd = ckpt_kss["mean"], ckpt_kss["std"]
    kss_thr = float(ckpt_kss["ensemble_threshold"])
    for sess in (1, 2, 3):
        key = f"1-{sess}"
        tr = p1_traces[key]
        s_seq = np.full((1, 18, 15, 24), np.nan, dtype=np.float32)
        s_msk = np.zeros((1, 18), dtype=np.float32)
        for si, s0 in enumerate(range(60, 600, 30)):
            ft30 = extract_30s_fullface_features(tr, float(s0), float(s0 + 30), anchor=None)
            if ft30 is not None and ft30["cov_30s"] >= 0.80:
                s_seq[0, si] = ft30["seq_28"][:, :24]
                s_msk[0, si] = 1.0
        ps = []
        for s in SEEDS_V2:
            mk = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=kss_cfg["dropout"], aux_dim=0)
            mk.load_state_dict(ckpt_kss["seed_state_dicts"][str(s)], strict=True)
            ps.append(float(predict_anet(mk, s_seq, kss_mn, kss_sd, seg_mask=s_msk)[0]))
        p_mean = float(np.mean(ps))
        kss_val = p1_kss[key]
        kss_rows[key] = {
            "kss_raw": kss_val,
            "kss_binary_label_drop6": (0 if kss_val <= 5 else (1 if kss_val >= 7 else None)),
            "n_valid_30s_segs": int(s_msk.sum()),
            "prob_ens": round(p_mean, 4),
            "per_seed_prob": [round(x, 4) for x in ps],
            "pred_at_locked_thr": int(p_mean >= kss_thr),
            "locked_threshold": round(kss_thr, 4),
        }

    # Check 2-session KSS binary subset (1-1 vs 1-3 ONLY — explicitly warn not to generalize!)
    kss_eval_keys = [k for k, v in kss_rows.items() if v["kss_binary_label_drop6"] is not None]
    y_kss_p1 = np.array([kss_rows[k]["kss_binary_label_drop6"] for k in kss_eval_keys], dtype=int)
    p_kss_p1 = np.array([kss_rows[k]["prob_ens"] for k in kss_eval_keys], dtype=float)
    kss_2sess_metrics = eval_binary_safe(y_kss_p1, p_kss_p1, kss_thr)

    # M2b Technical Alarms on Person 1 (NOT_HUMAN_EVALUATED)
    m2b_p1 = {}
    for sess in (1, 2, 3):
        key = f"1-{sess}"
        m2b_p1[key] = {"kss_raw": p1_kss[key], **count_m2b_alarms_one_session(p1_traces[key])}

    res = {
        "schema_version": "2026-11-27-v2.1-person1-post-lock-check",
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "history_disclosure": (
            "Person 1 was strictly excluded from all v2.1 P0-P5 training, tuning, feature/model selection, "
            "and threshold locking (enforced by p0_data_guard.py until final_lock_v2.json existed). "
            "HOWEVER, Person 1 was previously evaluated in run01 (S6) and earlier KSS rounds. "
            "Therefore this is a ONE-TIME supplementary post-lock check, NOT a fully unseen independent final test set. "
            "Zero parameters or thresholds were modified after viewing these results."
        ),
        "locked_model_used": lock["primary_locked_model"]["name"],
        "locked_checkpoint_sha256": lock["primary_locked_model"]["checkpoint_sha256"],
        "requires_eeg_eog_or_labels": False,
        "M1a_assess_Mode0_person1": {
            "n_eligible_minutes": int(len(y_p1)),
            "n_excluded_minutes": int(len(excluded_minutes)),
            "excluded_minutes": excluded_minutes,
            "n_boundary_dropped_stimuli": int(boundary_dropped_total),
            "n_boundary_label_flips_vs_stim_in_min": int(boundary_label_flips),
            "ensemble_3seed": ens_metrics,
            "per_seed": seed_metrics,
            "eyes_open_subset": eo_metrics,
            "spearman_rho_prob_vs_mean_rt": round(float(rho_rt), 4) if np.isfinite(rho_rt) else None,
            "per_session": per_session_m1a,
        },
        "M1b_KSS_Mode0_separate_aux_model_person1": {
            "warning": "After dropping KSS=6 (session 1-2), only 2 sessions remain (1-1 KSS=3 and 1-3 KSS=7). Do NOT generalize from 2 sessions.",
            "per_session": kss_rows,
            "two_session_summary_drop6": kss_2sess_metrics,
        },
        "M2b_technical_alarms_person1": {
            "human_evaluation_status": "NOT_EVALUATED_MISSING_HUMAN_LABELS",
            "per_session": m2b_p1,
        },
    }
    (P6_DIR / "holdout_person1_results_v2.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def generate_all_figures():
    """Generate the 4 clean figures required by Plan v2.1 Section 5/P6 (ZERO raw face images!)."""
    p2 = json.loads((P2_DIR / "camera_results_v2.json").read_text(encoding="utf-8"))
    p3 = json.loads((P3_DIR / "p3_results_v2.json").read_text(encoding="utf-8"))
    p4 = json.loads((P4_DIR / "p4_results_v2.json").read_text(encoding="utf-8"))
    p5a = json.loads((P5_DIR / "p5a1_cui_channels_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "#444444",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    # ================= FIGURE 1: A / B / T / C on EXACT SAME M1a-assess Mode 0 (N=244) =================
    m0_det = p2["M1a_assess_Mode0_paired"]["summary"]
    m0_m3 = p2["M1a_assess_Mode0_paired"]["mean3_summary"]
    b_sum = p3["B1_and_B2_summary_M1a_Mode0_and_Mode1"]
    b2_m3 = p3["B2_mean3_summary_M1a_Mode0"]
    p4_sum = p4["summary"]

    items_f1 = [
        ("A_quality\n(sanity)", m0_det["A_pure_quality_only"]["full"]["pooled_auc"], None, "A"),
        ("A0_eye\n(run01)", m0_det["A0_run01_eye"]["full"]["pooled_auc"], None, "A"),
        ("A2_fusion\n(3-stream)", m0_det["A2_fullface_late_fusion"]["full"]["pooled_auc"], None, "A"),
        ("A3_HGB\n(shallow)", m0_m3["A3_fullface_hgb"]["pooled_auc"], m0_m3["A3_fullface_hgb"]["pooled_auc_per_seed"], "A"),
        ("A_net*\n(24ch)", m0_m3["A_net"]["pooled_auc"], m0_m3["A_net"]["pooled_auc_per_seed"], "A"),
        ("A_best\n(inner)", m0_m3["A_best"]["pooled_auc"], m0_m3["A_best"]["pooled_auc_per_seed"], "A"),
        ("B1_EEG\n(no-EA)", b_sum["B1_eeg_rich_tab_m0_noEA"]["full"]["pooled_auc"], None, "B"),
        ("B1_EEG\n(online-EA)", b_sum["B1_eeg_rich_tab_m0_onlineEA"]["full"]["pooled_auc"], None, "B"),
        ("B1_EOG\n(only)", b_sum["B1_eog_only_tab_m0"]["full"]["pooled_auc"], None, "B"),
        ("B1_PSG\n(online-EA)", b_sum["B1_psg_full_tab_m0_onlineEA"]["full"]["pooled_auc"], None, "B"),
        ("B2_Cui+EA\n(CNN-GRU)", b2_m3["B2_eeg_cui_pretrain_m0_onlineEA"]["pooled_auc"], b2_m3["B2_eeg_cui_pretrain_m0_onlineEA"]["pooled_auc_per_seed"], "B"),
        ("T_gated\n(EEG)", p3["T_gated_eeg"]["outer_mean3"]["pooled_auc"], p3["T_gated_eeg"]["outer_mean3"]["pooled_auc_per_seed"], "T"),
        ("T_gated\n(EEG+EOG)", p3["T_gated_psg"]["outer_mean3"]["pooled_auc"], p3["T_gated_psg"]["outer_mean3"]["pooled_auc_per_seed"], "T"),
        ("C_aux\n(EEG)", p4_sum["m0_C_aux_eeg"]["mean3"]["pooled_auc"], p4_sum["m0_C_aux_eeg"]["mean3"]["pooled_auc_per_seed"], "C"),
        ("C_kd\n(EEG 1/13)", p4_sum["m0_C_full_kd_eeg"]["mean3"]["pooled_auc"], p4_sum["m0_C_full_kd_eeg"]["mean3"]["pooled_auc_per_seed"], "C"),
        ("C_aux\n(PSG)", p4_sum["m0_C_aux_psg"]["mean3"]["pooled_auc"], p4_sum["m0_C_aux_psg"]["mean3"]["pooled_auc_per_seed"], "C"),
        ("C_kd\n(PSG 1/13)", p4_sum["m0_C_full_kd_psg"]["mean3"]["pooled_auc"], p4_sum["m0_C_full_kd_psg"]["mean3"]["pooled_auc_per_seed"], "C"),
        ("C_shift\n(ctrl)", p4_sum["m0_C_aux_shifted_ctrl"]["mean3"]["pooled_auc"], p4_sum["m0_C_aux_shifted_ctrl"]["mean3"]["pooled_auc_per_seed"], "C"),
    ]
    fam_colors = {"A": "#1f77b4", "B": "#2ca02c", "T": "#9467bd", "C": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    xs = np.arange(len(items_f1))
    vals = [x[1] for x in items_f1]
    cols = [fam_colors[x[3]] for x in items_f1]
    bars = ax.bar(xs, vals, color=cols, alpha=0.86, edgecolor="#222222", linewidth=0.6, width=0.68)
    for i, (_, val, seeds_v, _) in enumerate(items_f1):
        top_y = val
        if seeds_v is not None:
            ax.scatter([i - 0.14, i, i + 0.14], seeds_v, color="#111111", s=20, zorder=5)
            top_y = max(val, max(seeds_v))
        ax.text(i, top_y + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    ax.axhline(m0_det["A0_run01_eye"]["full"]["pooled_auc"], color="#555555", linestyle="--", linewidth=1.0, label="A0 eye baseline (0.724)")
    ax.axhline(m0_m3["A_net"]["pooled_auc"], color="#1f77b4", linestyle=":", linewidth=1.2, label="A_net locked candidate (0.819)")
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in items_f1], fontsize=8.3)
    ax.set_ylim(0.40, 0.98)
    ax.set_ylabel("Pooled OOF AUC (13-subject LOPO)")
    ax.set_title("Primary Endpoint: M1a-assess Mode 0 (Exact Same N = 244 Synced Minutes, 45 Pos = 18.4%)\nA = Camera-only | B = Physio-only | T = Multimodal Teacher (EEG at inference) | C = Camera-only Student (black dots = 3 seeds)")
    # Family legend handles
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=fam_colors["A"], edgecolor="#222", label="A: Camera-only (*A_net locked)"),
        Patch(facecolor=fam_colors["B"], edgecolor="#222", label="B: Physio-only (EEG / EOG / PSG)"),
        Patch(facecolor=fam_colors["T"], edgecolor="#222", label="T: Multimodal Teacher (needs EEG)"),
        Patch(facecolor=fam_colors["C"], edgecolor="#222", label="C: Camera-only Student (P4)"),
    ] + ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=8.3, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_m1a_mode0_ABTC_comparison.png", dpi=160)
    plt.close(fig)

    # ================= FIGURE 2: Eyes-Open Subset (N=115) & 30% Temporal Camera Loss =================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel A: Eyes-Open subset (last5_closed == 0, N = 115, pos = 21)
    eo_items = [
        ("A0_eye\n(Cam)", m0_det["A0_run01_eye"]["eyes_open"]["pooled_auc"], "A"),
        ("A3_HGB\n(Cam)", m0_m3["A3_fullface_hgb"]["eyes_open_pooled_auc"], "A"),
        ("A_net*\n(Cam)", m0_m3["A_net"]["eyes_open_pooled_auc"], "A"),
        ("A_best\n(Cam)", m0_m3["A_best"]["eyes_open_pooled_auc"], "A"),
        ("C_eeg\n(Cam)", p4_sum["m0_C_aux_eeg"]["mean3"]["eyes_open_pooled_auc"], "C"),
        ("C_psg\n(Cam)", p4_sum["m0_C_aux_psg"]["mean3"]["eyes_open_pooled_auc"], "C"),
        ("B1_EEG\n(EA)", b_sum["B1_eeg_rich_tab_m0_onlineEA"]["eyes_open"]["pooled_auc"], "B"),
        ("B1_PSG\n(EA)", b_sum["B1_psg_full_tab_m0_onlineEA"]["eyes_open"]["pooled_auc"], "B"),
        ("T_eeg\n(+EEG)", p3["T_gated_eeg"]["outer_mean3"]["eyes_open_pooled_auc"], "T"),
        ("T_psg\n(+PSG)", p3["T_gated_psg"]["outer_mean3"]["eyes_open_pooled_auc"], "T"),
    ]
    x_eo = np.arange(len(eo_items))
    v_eo = [x[1] for x in eo_items]
    c_eo = [fam_colors[x[2]] for x in eo_items]
    ax1.bar(x_eo, v_eo, color=c_eo, alpha=0.86, edgecolor="#222", width=0.65)
    for i, v in enumerate(v_eo):
        ax1.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.axvline(5.5, color="#666666", linestyle="--", linewidth=1.0)
    ax1.text(2.5, 0.91, "Camera-only at inference", ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
    ax1.text(7.5, 0.91, "Uses EEG/EOG at inference", ha="center", fontsize=8.5, color="#2ca02c", fontweight="bold")
    ax1.set_xticks(x_eo)
    ax1.set_xticklabels([x[0] for x in eo_items], fontsize=8.2)
    ax1.set_ylim(0.45, 0.96)
    ax1.set_ylabel("Pooled OOF AUC")
    ax1.set_title("A. Eyes-Open Subset (last5_closed = 0, cov ≥ 80%)\nN = 115 mins (21 pos, 12 subjects), Mode 0")

    # Panel B: 30% Temporal Camera Loss (3s continuous drop / 10s, 3 loss seeds [101, 202, 303])
    loss_cam = p2["camera_30pct_loss_M1a_Mode0"]["models_mean_auc_on_degraded_50pct"]
    t_eeg_loss = p3["T_gated_eeg"]["cam_30pct_loss_with_eeg"]["mean_pooled_auc_under_30pct_cam_loss_with_eeg"]
    t_psg_loss = p3["T_gated_psg"]["cam_30pct_loss_with_eeg"]["mean_pooled_auc_under_30pct_cam_loss_with_eeg"]
    loss_items = [
        ("A0_eye\n(Cam-only)", loss_cam["A0_run01_eye"]["pooled_auc"], "A"),
        ("A1_kin\n(Cam-only)", loss_cam["A1_eye_kin_lr"]["pooled_auc"], "A"),
        ("A3_HGB\n(Cam-only)", loss_cam["A3_fullface_hgb"]["pooled_auc"], "A"),
        ("A_net*\n(Cam-only)", loss_cam["A_net"]["pooled_auc"], "A"),
        ("T_gated_eeg\n(+intact EEG)", t_eeg_loss, "T"),
        ("T_gated_psg\n(+intact PSG)", t_psg_loss, "T"),
    ]
    x_ls = np.arange(len(loss_items))
    v_ls = [x[1] for x in loss_items]
    c_ls = [fam_colors[x[2]] for x in loss_items]
    ax2.bar(x_ls, v_ls, color=c_ls, alpha=0.86, edgecolor="#222", width=0.58)
    for i, v in enumerate(v_ls):
        ax2.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.axvline(3.5, color="#666666", linestyle="--", linewidth=1.0)
    ax2.text(1.5, 0.90, "Camera-only\n(degraded cov ≥ 50%: 100% served)", ha="center", fontsize=8.2, color="#1f77b4", fontweight="bold")
    ax2.text(4.5, 0.90, "Teacher T\n(uses intact EEG; NOT Student)", ha="center", fontsize=8.2, color="#9467bd", fontweight="bold")
    ax2.set_xticks(x_ls)
    ax2.set_xticklabels([x[0] for x in loss_items], fontsize=8.5)
    ax2.set_ylim(0.45, 0.96)
    ax2.set_ylabel("Pooled OOF AUC (mean 3 loss seeds)")
    ax2.set_title("B. 30% Temporal Camera Dropout (3s/10s, N = 244 mins)\nStrict cov ≥ 80%: 100% refused | Degraded cov ≥ 50%: 100% served (mean cov 68.1%)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_eyes_open_and_camera_loss.png", dpi=160)
    plt.close(fig)

    # ================= FIGURE 3: Mode 0 vs Mode 1 & Causal Streaming EA on SAME 244 mins =================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1))
    m1_det = p2["M1a_assess_Mode1_paired"]["summary"]
    m1_m3 = p2["M1a_assess_Mode1_paired"]["mean3_summary"]

    m_names = ["A1_kin", "A2_fusion", "A3_HGB", "A_net*", "A_best", "C_aux_eeg", "C_aux_psg", "B1_EEG", "B1_PSG"]
    v_mode0 = [
        m0_det["A1_eye_kin_lr"]["full"]["pooled_auc"],
        m0_det["A2_fullface_late_fusion"]["full"]["pooled_auc"],
        m0_m3["A3_fullface_hgb"]["pooled_auc"],
        m0_m3["A_net"]["pooled_auc"],
        m0_m3["A_best"]["pooled_auc"],
        p4_sum["m0_C_aux_eeg"]["mean3"]["pooled_auc"],
        p4_sum["m0_C_aux_psg"]["mean3"]["pooled_auc"],
        b_sum["B1_eeg_rich_tab_m0_onlineEA"]["full"]["pooled_auc"],
        b_sum["B1_psg_full_tab_m0_onlineEA"]["full"]["pooled_auc"],
    ]
    v_mode1 = [
        m1_det["A1_eye_kin_lr"]["full"]["pooled_auc"],
        m1_det["A2_fullface_late_fusion"]["full"]["pooled_auc"],
        m1_m3["A3_fullface_hgb"]["pooled_auc"],
        m1_m3["A_net"]["pooled_auc"],
        m1_m3["A_best"]["pooled_auc"],
        p4_sum["m1_C_aux_eeg"]["mean3"]["pooled_auc"],
        p4_sum["m1_C_aux_psg"]["mean3"]["pooled_auc"],
        b_sum["B1_eeg_rich_tab_m1_EA"]["full"]["pooled_auc"],
        b_sum["B1_psg_full_tab_m1_EA"]["full"]["pooled_auc"],
    ]
    xm = np.arange(len(m_names))
    w = 0.36
    ax1.bar(xm - w / 2, v_mode0, width=w, color="#1f77b4", alpha=0.88, edgecolor="#222", label="Mode 0 (no [0,60) anchor subtraction)")
    ax1.bar(xm + w / 2, v_mode1, width=w, color="#d62728", alpha=0.78, edgecolor="#222", label="Mode 1 (subtract frozen [0,60) median)")
    for i, (v0, v1) in enumerate(zip(v_mode0, v_mode1)):
        ax1.text(i - w / 2, v0 + 0.008, f"{v0:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax1.text(i + w / 2, v1 + 0.008, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_names, fontsize=8.3, rotation=15)
    ax1.set_ylim(0.45, 0.92)
    ax1.set_ylabel("Pooled OOF AUC")
    ax1.set_title("A. Mode 0 vs Mode 1 on Exact Same N = 244 Paired Minutes\n(Subtracting [0,60) hurts A_net because drowsy sessions are already fatigued in min 0)")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: EA Effect on Same 244 mins
    ea_groups = ["B1_EEG\n(tabular)", "B1_PSG\n(tabular)", "B2_scratch\n(CNN-GRU)", "B2_Cui3s\n(CNN-GRU)"]
    ea_none = [
        b_sum["B1_eeg_rich_tab_m0_noEA"]["full"]["pooled_auc"],
        b_sum["B1_psg_full_tab_m0_noEA"]["full"]["pooled_auc"],
        b2_m3["B2_eeg_scratch_m0_noEA"]["pooled_auc"],
        b2_m3["B2_eeg_cui_pretrain_m0_noEA"]["pooled_auc"],
    ]
    ea_online = [
        b_sum["B1_eeg_rich_tab_m0_onlineEA"]["full"]["pooled_auc"],
        b_sum["B1_psg_full_tab_m0_onlineEA"]["full"]["pooled_auc"],
        b2_m3["B2_eeg_scratch_m0_onlineEA"]["pooled_auc"],
        b2_m3["B2_eeg_cui_pretrain_m0_onlineEA"]["pooled_auc"],
    ]
    xe = np.arange(len(ea_groups))
    ax2.bar(xe - w / 2, ea_none, width=w, color="#7f7f7f", alpha=0.85, edgecolor="#222", label="No EA (Mode 0 raw)")
    ax2.bar(xe + w / 2, ea_online, width=w, color="#2ca02c", alpha=0.88, edgecolor="#222", label="Causal online-adapt Streaming EA")
    for i, (vn, vo) in enumerate(zip(ea_none, ea_online)):
        ax2.text(i - w / 2, vn + 0.010, f"{vn:.3f}", ha="center", va="bottom", fontsize=8.4)
        ax2.text(i + w / 2, vo + 0.010, f"{vo:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(ea_groups, fontsize=9.0)
    ax2.set_ylim(0.45, 0.90)
    ax2.set_ylabel("Pooled OOF AUC")
    ax2.set_title("B. Effect of Causal Streaming EA (online-adapt) on N = 244 Minutes\n(Updates 3s covariance online per session; NOT zero-personal-stats)")
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_mode0_vs_mode1_and_EA.png", dpi=160)
    plt.close(fig)

    # ================= FIGURE 4: P5A-1 Cui 6-Config Channels & Separate M2a-original person_BA =================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    cfgs_order = [
        ("30ch_full", "30ch\nfull"),
        ("27ch_no_occipital", "27ch\nno-Occ"),
        ("4ch_O1_O2_Fp1_Fp2", "4ch\nO1O2Fp1Fp2"),
        ("5ch_drozy", "5ch\nDROZY"),
        ("7ch_drozy_plus_O1_O2", "7ch\n+O1/O2"),
        ("7ch_drozy_plus_F3_F4_ctrl", "7ch\n+F3/F4 ctrl"),
    ]
    xc = np.arange(len(cfgs_order))
    b1_cui = [p5a["B1_3s_spectral"][k]["metrics"]["pooled_auc"] for k, _ in cfgs_order]
    en_cui = [p5a["EEGNet_3s_mean3"][k]["mean3"]["pooled_auc"] for k, _ in cfgs_order]
    en_seeds = [p5a["EEGNet_3s_mean3"][k]["mean3"]["pooled_auc_per_seed"] for k, _ in cfgs_order]
    en_params = [p5a["EEGNet_3s_mean3"][k]["eegnet_n_params"] for k, _ in cfgs_order]

    ax1.bar(xc - w / 2, b1_cui, width=w, color="#17becf", alpha=0.86, edgecolor="#222", label="B1 3s spectral LR")
    ax1.bar(xc + w / 2, en_cui, width=w, color="#2ca02c", alpha=0.86, edgecolor="#222", label="EEGNet 3s (mean 3 seeds)")
    for i in range(len(cfgs_order)):
        ax1.text(i - w / 2, b1_cui[i] + 0.008, f"{b1_cui[i]:.3f}", ha="center", va="bottom", fontsize=7.8)
        top_en = max(en_cui[i], max(en_seeds[i]))
        ax1.text(i + w / 2, top_en + 0.009, f"{en_cui[i]:.3f}", ha="center", va="bottom", fontsize=7.8)
        ax1.scatter([i + w / 2 - 0.07, i + w / 2, i + w / 2 + 0.07], en_seeds[i], color="#111", s=16, zorder=5)
    ax1.set_xticks(xc)
    ax1.set_xticklabels([f"{lbl}\n({p}p)" for (_, lbl), p in zip(cfgs_order, en_params)], fontsize=8.0)
    ax1.set_ylim(0.54, 0.85)
    ax1.set_ylabel("Pooled LOPO AUC (11 Cui subjects, 2,952 3s segs)")
    ax1.set_title("A. P5A-1 Cui 6-Config Electrode Ablation (3s offline-ICA ONLY)\n(B1: +O1/O2 beats 5ch by +0.043 & +F3/F4 ctrl by +0.073; NOT DROZY ceiling)")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Separate M2a-original person_BA (N = 2,502 stimuli, Mode 0) — the ONLY chart with 57.0% run01 line!
    m2a_det = p2["M2a_original_Mode0"]["summary"]
    m2a_m3 = p2["M2a_original_Mode0"]["mean3_summary"]
    m2a_items = [
        ("A_prior", m2a_det["A_prior"]["full"]["person_ba"], None),
        ("A_quality", m2a_det["A_pure_quality_only"]["full"]["person_ba"], None),
        ("A0_eye\n(run01)", m2a_det["A0_run01_eye"]["full"]["person_ba"], None),
        ("A1_kin", m2a_det["A1_eye_kin_lr"]["full"]["person_ba"], None),
        ("A2_fusion", m2a_det["A2_fullface_late_fusion"]["full"]["person_ba"], None),
        ("A3_HGB", m2a_m3["A3_fullface_hgb"]["person_ba"], m2a_m3["A3_fullface_hgb"]["person_ba_per_seed"]),
        ("A_net\n(24ch)", m2a_m3["A_net"]["person_ba"], m2a_m3["A_net"]["person_ba_per_seed"]),
    ]
    x2 = np.arange(len(m2a_items))
    v2 = [x[1] for x in m2a_items]
    ax2.bar(x2, v2, color="#1f77b4", alpha=0.82, edgecolor="#222", width=0.58)
    for i, (_, val, sv) in enumerate(m2a_items):
        top_v = val
        if sv is not None:
            ax2.scatter([i - 0.1, i, i + 0.1], sv, color="#111", s=18, zorder=5)
            top_v = max(val, max(sv))
        # Keep label clear of red baseline line at 0.5698
        y_txt = max(top_v + 0.010, 0.576) if (0.550 <= top_v <= 0.572) else (top_v + 0.010)
        ax2.text(i, y_txt, f"{val*100:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.axhline(0.5698, color="#d62728", linestyle="--", linewidth=1.3, label="run01 M2a-original baseline (57.0%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([x[0] for x in m2a_items], fontsize=8.4)
    ax2.set_ylim(0.45, 0.72)
    ax2.set_ylabel("Person-weighted Balanced Accuracy (person_BA)")
    ax2.set_title("B. Secondary Task: M2a-original (N = 2,502 Stimuli, Mode 0)\n(57.0% run01 baseline belongs ONLY here, NOT on minute-level AUC plots)")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_p5a1_cui_channels_and_m2a_orig.png", dpi=160)
    plt.close(fig)
    print(f"[P6 Figures] Saved 4 summary figures to {FIG_DIR}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true", help="Only regenerate DEV summary figures (does not touch Person 1).")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if not args.figures_only:
        print("[P6] Running ONE-TIME post-lock Person 1 evaluation (ZERO parameter changes)...", flush=True)
        p1_res = run_person1_post_lock_check()
        m1a = p1_res["M1a_assess_Mode0_person1"]
        print(
            f"[P6 Person 1] M1a-assess Mode 0 (N={m1a['n_eligible_minutes']}, n1={m1a['ensemble_3seed']['n1']}): "
            f"ens={m1a['ensemble_3seed']} | rho_vs_RT={m1a['spearman_rho_prob_vs_mean_rt']}",
            flush=True,
        )
        print(f"[P6 Person 1] Per-session M1a: {json.dumps(m1a['per_session'], indent=2)}", flush=True)
        print(f"[P6 Person 1] Aux M1b-KSS (2-sess drop6): {json.dumps(p1_res['M1b_KSS_Mode0_separate_aux_model_person1']['per_session'], indent=2)}", flush=True)
        print(f"[P6 Person 1] M2b technical alarms (NOT_HUMAN_EVALUATED): {json.dumps(p1_res['M2b_technical_alarms_person1']['per_session'], indent=2)}", flush=True)

    print("\n[P6] Generating 4 clean summary figures (zero raw face images)...", flush=True)
    generate_all_figures()
    print(f"[P6] ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
