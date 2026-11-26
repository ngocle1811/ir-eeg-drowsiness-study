"""P2 Feature Builder from P1 4-stream Full-Face traces (strictly causal, Mode 0 & Mode 1).
Builds:
- High-rate (15 Hz) blink kinematics (AVR = amplitude / peak velocity, eyelid velocity) BEFORE 2s binning.
- 30s sequence tensor: 15 steps x 2s -> 24 core fullface channels + 4 pupil64 channels (optional ablation).
- Tabular feature sets for M1a-assess (minute-level over 2 halves), M1a-forecast, M1b-KSS, M2a-PVT:
  * A_pure_quality_only (4 cols)
  * A0_run01_eye (20 cols exact run01 A3_temporal_split_lr)
  * A1_eye_kin (eye + AVR + velocity; Mode 0 & Mode 1)
  * Stream-specific features for A2_fullface_late_fusion (eye, mouth, head, pupil64)
  * Full-face tabular vector for A3_fullface_hgb
- Mode 1 calibration: strictly unsupervised [0, 60) median baseline frozen at t=60s (NOT assumed alert!).
- Unit test verifying strict causality: perturbing all trace frames >= right_s produces 0.0 difference.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

from p0_data_guard import RUN01_DIR

sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import decode_eye_events_s2  # noqa: E402
from s3_extract_camera_features_and_train import extract_window_camera_features as run01_extract_30s  # noqa: E402


SEQ_CORE_CHANNELS = [
    # Eye (8)
    "pp_mean", "pp_q90", "closed_frac", "ear_mean", "ear_q10", "ear_vel_abs_mean", "avr_mean", "eye_disagree_frac",
    # Mouth (6)
    "mar_outer_mean", "mar_outer_q90", "mar_inner_mean", "mouth_area_norm_mean", "mouth_open_frac", "mouth_ok_frac",
    # Head / Eyebrow (9)
    "pitch_proxy_mean", "pitch_proxy_std", "yaw_proxy_abs_mean", "roll_deg_abs_mean",
    "head_y_norm_mean", "head_y_norm_std", "brow_eye_norm_mean", "pnp_pitch_mean", "pnp_ok_frac",
    # Coverage (1)
    "eye_valid_frac",
]  # 24 channels

SEQ_PUPIL64_CHANNELS = [
    "pup64_std", "pup64_sem_03_15", "pup64_conf_mean", "pup64_ok_frac",
]  # 4 channels -> total 28 if pupil included

# Channels whose baseline is subtracted in Mode 1 (continuous anatomical/pose levels; NOT binary flags/coverage/std)
MODE1_SUBTRACT_SEQ_IDX = [0, 1, 3, 4, 6, 8, 9, 10, 11, 14, 18, 20, 21]


def compute_highrate_blink_kinematics(t: np.ndarray, ear: np.ndarray, pp: np.ndarray, valid: np.ndarray) -> dict:
    """Compute causal eyelid closing/opening velocity and AVR (Amplitude / Peak Velocity, seconds)
    at native trace rate (~15 Hz) BEFORE 2s binning (Plan v2.1 Section 5/P1 & P2).
    """
    n = len(t)
    ear_vel = np.full(n, np.nan, dtype=np.float32)
    pp_vel = np.full(n, np.nan, dtype=np.float32)
    if n >= 2:
        dt = np.diff(t)
        ok_pair = valid[:-1] & valid[1:] & (dt > 1e-3) & (dt < 0.25) & np.isfinite(ear[:-1]) & np.isfinite(ear[1:])
        de = np.where(ok_pair, (ear[1:] - ear[:-1]) / np.maximum(dt, 1e-3), np.nan)
        dp = np.where(ok_pair, (pp[1:] - pp[:-1]) / np.maximum(dt, 1e-3), np.nan)
        ear_vel[1:] = de
        pp_vel[1:] = dp

    # Event-level AVR from completed blinks/closures in window (using EAR dips around closed runs)
    avr_close_list = []
    avr_open_list = []
    avr_per_frame = np.full(n, np.nan, dtype=np.float32)

    # Identify local closure dips where p_closed >= 0.50 on consecutive valid frames
    is_cl = valid & np.isfinite(pp) & (pp >= 0.50)
    i = 0
    while i < n:
        if not is_cl[i]:
            i += 1
            continue
        j = i
        while j < n and is_cl[j]:
            j += 1
        # Expand 2 frames left (causal pre-dip) and 2 frames right within window [0, n)
        a = max(0, i - 2)
        b = min(n, j + 2)
        seg_ear = ear[a:b]
        seg_vel = ear_vel[a:b]
        if np.isfinite(seg_ear).sum() >= 3:
            e_max = float(np.nanmax(seg_ear))
            e_min = float(np.nanmin(seg_ear))
            amp = max(0.0, e_max - e_min)
            if amp > 0.02:
                neg_v = seg_vel[np.isfinite(seg_vel) & (seg_vel < -0.05)]
                pos_v = seg_vel[np.isfinite(seg_vel) & (seg_vel > 0.05)]
                if len(neg_v) > 0:
                    peak_cl_v = float(np.max(np.abs(neg_v)))
                    avr_c = min(amp / max(peak_cl_v, 1e-3), 3.0)
                    avr_close_list.append(avr_c)
                    avr_per_frame[i:j] = avr_c
                if len(pos_v) > 0:
                    peak_op_v = float(np.max(pos_v))
                    avr_o = min(amp / max(peak_op_v, 1e-3), 3.0)
                    avr_open_list.append(avr_o)
        i = j

    return {
        "ear_vel": ear_vel,
        "pp_vel": pp_vel,
        "avr_per_frame": avr_per_frame,
        "avr_close_mean": float(np.mean(avr_close_list)) if avr_close_list else np.nan,
        "avr_close_max": float(np.max(avr_close_list)) if avr_close_list else np.nan,
        "avr_open_mean": float(np.mean(avr_open_list)) if avr_open_list else np.nan,
        "n_avr_events": len(avr_close_list),
    }


def compute_mode1_camera_anchor(trace: dict) -> dict:
    """Unsupervised session-start baseline on [0, 60) frozen at 60s (Mode 1).
    NOT assumed alert. Valid iff eye coverage >= 0.80 in [0, 60).
    """
    t_all = trace["source_s"]
    nominal_dt = float(np.median(np.diff(t_all))) if len(t_all) > 1 else 1.0 / 15.0
    m = (t_all >= 0.0) & (t_all < 60.0)
    if m.sum() < 10:
        return {"valid": False, "cov": 0.0}
    st = trace["status_code"][m]
    valid_e = st == 0
    pp = np.where(valid_e, trace["p_closed_pair"][m], np.nan)
    ev = decode_eye_events_s2(t_all[m], pp, valid_e, nominal_dt_s=nominal_dt)
    cov = float(min(1.0, ev["observed_time_s"] / 60.0))
    if cov < 0.80:
        return {"valid": False, "cov": cov}

    def _med(arr, mask):
        vals = arr[mask]
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if len(vals) > 0 else 0.0

    m_ok = trace["mouth_ok"][m]
    pnp_ok = trace["pnp_ok"][m]
    kin0 = compute_highrate_blink_kinematics(t_all[m], np.where(valid_e, trace["ear_pair"][m], np.nan), pp, valid_e)

    return {
        "valid": True,
        "cov": cov,
        "pp_med": _med(trace["p_closed_pair"][m], valid_e),
        "ear_med": _med(trace["ear_pair"][m], valid_e),
        "avr_med": kin0["avr_close_mean"] if np.isfinite(kin0["avr_close_mean"]) else 0.15,
        "mar_outer_med": _med(trace["mar_outer"][m], m_ok),
        "mar_inner_med": _med(trace["mar_inner"][m], m_ok),
        "mouth_area_med": _med(trace["mouth_area_norm"][m], m_ok),
        "pitch_proxy_med": _med(trace["pitch_proxy"][m], valid_e),
        "head_y_med": _med(trace["head_y_norm"][m], valid_e),
        "brow_eye_med": _med(trace["brow_eye_norm"][m], valid_e),
        "pnp_pitch_med": _med(trace["pnp_pitch"][m], pnp_ok),
        "yaw_proxy_med": _med(trace["yaw_proxy"][m], valid_e),
        "roll_deg_med": _med(trace["roll_deg"][m], valid_e),
    }


def extract_30s_fullface_features(trace: dict, left_s: float, right_s: float, anchor: dict | None = None) -> dict | None:
    """Extract strictly causal features from trace on [left_s, right_s) (duration 30.0s).
    If anchor is provided and anchor['valid'] is True, computes Mode 1 baseline-adjusted features;
    otherwise Mode 0 (pure training-normalized / scale-invariant features).
    """
    t_all = trace["source_s"]
    nominal_dt = float(np.median(np.diff(t_all))) if len(t_all) > 1 else 1.0 / 15.0
    m = (t_all >= left_s) & (t_all < right_s)
    if m.sum() < 5:
        return None

    use_m1 = bool(anchor is not None and anchor.get("valid", False))

    # Legacy run01 features (for exact A0_run01_eye & A_pure_quality_only)
    leg = run01_extract_30s(trace, right_s)
    if leg is None:
        return None
    f_qual_pure = leg["f_qual"][:4].astype(np.float32)  # cov_30s, unk_frac, no_face, edge
    f_a0_eye = leg["f_a3"].astype(np.float32)           # 20 exact run01 A3_temporal_split_lr features

    t = t_all[m]
    st = trace["status_code"][m]
    valid_e = st == 0
    pp = np.where(valid_e, trace["p_closed_pair"][m], np.nan)
    p36 = np.where(valid_e, trace["p_closed_36"][m], np.nan)
    p42 = np.where(valid_e, trace["p_closed_42"][m], np.nan)
    ep = np.where(valid_e, trace["ear_pair"][m], np.nan)
    m_ok = trace["mouth_ok"][m]
    mar_o = np.where(m_ok, trace["mar_outer"][m], np.nan)
    mar_i = np.where(m_ok, trace["mar_inner"][m], np.nan)
    m_area = np.where(m_ok, trace["mouth_area_norm"][m], np.nan)
    pitch = np.where(valid_e, trace["pitch_proxy"][m], np.nan)
    yaw = np.where(valid_e, trace["yaw_proxy"][m], np.nan)
    roll = np.where(valid_e, trace["roll_deg"][m], np.nan)
    head_y = np.where(valid_e, trace["head_y_norm"][m], np.nan)
    brow = np.where(valid_e, trace["brow_eye_norm"][m], np.nan)
    pnp_ok = trace["pnp_ok"][m]
    pnp_p = np.where(pnp_ok, trace["pnp_pitch"][m], np.nan)
    pnp_y = np.where(pnp_ok, trace["pnp_yaw"][m], np.nan)
    pnp_r = np.where(pnp_ok, trace["pnp_roll"][m], np.nan)
    pup_ok = trace["pupil64_ok"][m]
    pup_x = np.where(pup_ok, trace["pupil64_x"][m], np.nan)
    pup_y = np.where(pup_ok, trace["pupil64_y"][m], np.nan)
    pup_cf = np.where(pup_ok, trace["pupil64_conf"][m], 0.0)

    # High-rate eyelid kinematics & AVR BEFORE 2s binning
    kin = compute_highrate_blink_kinematics(t, ep, pp, valid_e)

    # Helper stats
    def _s(arr, default=np.nan):
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return default, default, default, default
        return float(np.mean(v)), float(np.std(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))

    # Mode 1 relative shift (strictly subtracting frozen [0, 60) anchor median)
    pp_adj = pp - anchor["pp_med"] if use_m1 else pp
    ep_adj = ep - anchor["ear_med"] if use_m1 else ep
    mar_o_adj = mar_o - anchor["mar_outer_med"] if use_m1 else mar_o
    mar_i_adj = mar_i - anchor["mar_inner_med"] if use_m1 else mar_i
    m_area_adj = m_area - anchor["mouth_area_med"] if use_m1 else m_area
    pitch_adj = pitch - anchor["pitch_proxy_med"] if use_m1 else pitch
    head_y_adj = head_y - anchor["head_y_med"] if use_m1 else head_y
    brow_adj = brow - anchor["brow_eye_med"] if use_m1 else brow
    pnp_p_adj = pnp_p - anchor["pnp_pitch_med"] if use_m1 else pnp_p
    yaw_adj = yaw - anchor["yaw_proxy_med"] if use_m1 else yaw
    roll_adj = roll - anchor["roll_deg_med"] if use_m1 else roll

    # -------- Stream 1: Eye + Kinematics (A1_eye_kin: 28 features) --------
    ev_vel_abs = np.abs(kin["ear_vel"])
    ev_m, ev_sd, _, ev_q90 = _s(ev_vel_abs)
    pv_m, _, _, pv_q90 = _s(np.abs(kin["pp_vel"]))
    avr_c_m = kin["avr_close_mean"] - (anchor["avr_med"] if use_m1 else 0.0) if np.isfinite(kin["avr_close_mean"]) else np.nan
    avr_c_mx = kin["avr_close_max"]
    avr_o_m = kin["avr_open_mean"]
    pp_a_m, pp_a_sd, _, pp_a_q90 = _s(pp_adj)
    ep_a_m, ep_a_sd, ep_a_q10, _ = _s(ep_adj)
    # Append kinematics + Mode 1 adjusted levels to A0 eye features
    f_eye_kin = np.concatenate([
        f_a0_eye,
        np.array([
            ev_m, ev_sd, ev_q90, pv_m, pv_q90,
            avr_c_m, avr_c_mx, avr_o_m, float(kin["n_avr_events"]),
            pp_a_m, ep_a_m, ep_a_q10,
        ], dtype=np.float32),
    ])  # 32 features

    # -------- Stream 2: Mouth (12 features) --------
    mo_m, mo_sd, _, mo_q90 = _s(mar_o_adj)
    mi_m, _, _, mi_q90 = _s(mar_i_adj)
    ma_m, ma_sd, _, ma_q90 = _s(m_area_adj)
    # Mouth open duration (raw MAR_outer > 0.50; note: open mouth != confirmed yawn)
    m_open_mask = m_ok & np.isfinite(mar_o) & (mar_o > 0.50)
    m_open_frac = float(m_open_mask.mean()) if m_ok.any() else np.nan
    # Longest continuous mouth-open bout (seconds)
    max_open_s = 0.0
    cur_open = 0
    for flg in m_open_mask:
        if flg:
            cur_open += 1
            max_open_s = max(max_open_s, cur_open * nominal_dt)
        else:
            cur_open = 0
    f_mouth = np.array([
        mo_m, mo_sd, mo_q90, mi_m, mi_q90,
        ma_m, ma_sd, ma_q90,
        m_open_frac, max_open_s, float(m_ok.mean()),
        float(np.nanmax(mar_o_adj)) if np.isfinite(mar_o_adj).any() else np.nan,
    ], dtype=np.float32)

    # -------- Stream 3: Head & Eyebrow (18 features) --------
    pi_m, pi_sd, pi_q10, pi_q90 = _s(pitch_adj)
    yw_m, yw_sd, _, yw_q90 = _s(np.abs(yaw_adj))
    rl_m, rl_sd, _, _ = _s(np.abs(roll_adj))
    hy_m, hy_sd, _, hy_q90 = _s(head_y_adj)
    br_m, br_sd, br_q10, _ = _s(brow_adj)
    ppnp_m, ppnp_sd, _, _ = _s(pnp_p_adj)
    f_head = np.array([
        pi_m, pi_sd, pi_q10, pi_q90,
        yw_m, yw_sd, yw_q90,
        rl_m, rl_sd,
        hy_m, hy_sd, hy_q90,
        br_m, br_sd, br_q10,
        ppnp_m, ppnp_sd, float(pnp_ok.mean()),
    ], dtype=np.float32)

    # -------- Stream 4: Pupil 64x64 source crop (8 features, optional ablation) --------
    pup_cov = float(pup_ok.mean())
    if pup_ok.sum() >= 15:
        px_v = pup_x[pup_ok]
        py_v = pup_y[pup_ok]
        p_std = float(np.sqrt(np.var(px_v) + np.var(py_v)))
        p_disp_mean = float(np.mean(np.sqrt((px_v - np.mean(px_v)) ** 2 + (py_v - np.mean(py_v)) ** 2)))
        # Causal forward-fill for 0.3-1.5 Hz bandpower (no future lookahead!)
        px_ff = np.copy(pup_x.astype(np.float64))
        py_ff = np.copy(pup_y.astype(np.float64))
        lx = float(px_v[0]); ly = float(py_v[0])
        for ii in range(len(px_ff)):
            if np.isfinite(px_ff[ii]):
                lx, ly = px_ff[ii], py_ff[ii]
            else:
                px_ff[ii], py_ff[ii] = lx, ly
        px_ff -= np.mean(px_ff); py_ff -= np.mean(py_ff)
        nper = min(128, len(px_ff))
        fp, ppx = signal.welch(px_ff, fs=15.0, nperseg=nper, noverlap=nper // 2)
        _, ppy = signal.welch(py_ff, fs=15.0, nperseg=nper, noverlap=nper // 2)
        bm = (fp >= 0.3) & (fp <= 1.5)
        dfp = fp[1] - fp[0] if len(fp) > 1 else 1.0
        sem_x = float(np.log(np.sum(ppx[bm]) * dfp + 1e-12))
        sem_y = float(np.log(np.sum(ppy[bm]) * dfp + 1e-12))
        sem_tot = float(np.log((np.sum(ppx[bm]) + np.sum(ppy[bm])) * dfp + 1e-12))
        # Stillness fraction: fraction of consecutive valid steps with tiny movement < 0.02 eye_width
        dv = np.sqrt(np.diff(px_ff) ** 2 + np.diff(py_ff) ** 2)
        still_frac = float(np.mean(dv < 0.02))
        cf_mean = float(np.mean(pup_cf[pup_ok]))
    else:
        p_std = p_disp_mean = sem_x = sem_y = sem_tot = still_frac = cf_mean = np.nan
    f_pupil = np.array([p_std, p_disp_mean, sem_x, sem_y, sem_tot, still_frac, cf_mean, pup_cov], dtype=np.float32)

    # -------- 15 steps x 2s Sequence Tensor for A_net (A4_fullface_tcn_gru): [15, 28] --------
    seq = np.full((15, 28), np.nan, dtype=np.float32)
    for bi in range(15):
        b0 = left_s + bi * 2.0
        b1 = b0 + 2.0
        mb = (t >= b0) & (t < b1)
        if mb.sum() == 0:
            seq[bi, 13] = 0.0  # mouth_ok_frac
            seq[bi, 22] = 0.0  # pnp_ok_frac
            seq[bi, 23] = 0.0  # eye_valid_frac
            seq[bi, 27] = 0.0  # pup64_ok_frac
            continue
        vb = valid_e[mb]
        seq[bi, 23] = float(vb.mean())
        if vb.any():
            ppb = pp_adj[mb][vb]
            raw_ppb = pp[mb][vb]
            epb = ep_adj[mb][vb]
            velb = ev_vel_abs[mb][vb]
            avrb = kin["avr_per_frame"][mb][vb]
            p36b = p36[mb][vb]
            p42b = p42[mb][vb]
            seq[bi, 0] = float(np.nanmean(ppb))
            seq[bi, 1] = float(np.nanpercentile(ppb, 90))
            seq[bi, 2] = float(np.mean(raw_ppb >= 0.5))
            seq[bi, 3] = float(np.nanmean(epb))
            seq[bi, 4] = float(np.nanpercentile(epb, 10))
            seq[bi, 5] = float(np.nanmean(velb)) if np.isfinite(velb).any() else np.nan
            seq[bi, 6] = float(np.nanmean(avrb)) - (anchor["avr_med"] if use_m1 else 0.0) if np.isfinite(avrb).any() else np.nan
            dis_m = np.isfinite(p36b) & np.isfinite(p42b)
            seq[bi, 7] = float(np.mean((p36b[dis_m] >= 0.5) != (p42b[dis_m] >= 0.5))) if dis_m.any() else np.nan

            # Head proxies
            pib = pitch_adj[mb][vb]
            ywb = np.abs(yaw_adj[mb][vb])
            rlb = np.abs(roll_adj[mb][vb])
            hyb = head_y_adj[mb][vb]
            brb = brow_adj[mb][vb]
            seq[bi, 14] = float(np.nanmean(pib))
            seq[bi, 15] = float(np.nanstd(pib))
            seq[bi, 16] = float(np.nanmean(ywb))
            seq[bi, 17] = float(np.nanmean(rlb))
            seq[bi, 18] = float(np.nanmean(hyb))
            seq[bi, 19] = float(np.nanstd(hyb))
            seq[bi, 20] = float(np.nanmean(brb))

        # Mouth in bin
        mokb = m_ok[mb]
        seq[bi, 13] = float(mokb.mean())
        if mokb.any():
            mob = mar_o_adj[mb][mokb]
            mib = mar_i_adj[mb][mokb]
            mab = m_area_adj[mb][mokb]
            seq[bi, 8] = float(np.nanmean(mob))
            seq[bi, 9] = float(np.nanpercentile(mob, 90))
            seq[bi, 10] = float(np.nanmean(mib))
            seq[bi, 11] = float(np.nanmean(mab))
            seq[bi, 12] = float(np.mean(mar_o[mb][mokb] > 0.50))

        # PnP in bin
        pokb = pnp_ok[mb]
        seq[bi, 22] = float(pokb.mean())
        if pokb.any():
            seq[bi, 21] = float(np.nanmean(pnp_p_adj[mb][pokb]))

        # Pupil 64x64 in bin
        puob = pup_ok[mb]
        seq[bi, 27] = float(puob.mean())
        if puob.sum() >= 3:
            pxb = pup_x[mb][puob]
            pyb = pup_y[mb][puob]
            seq[bi, 24] = float(np.sqrt(np.var(pxb) + np.var(pyb)))
            seq[bi, 25] = sem_tot if np.isfinite(sem_tot) else np.nan
            seq[bi, 26] = float(np.mean(pup_cf[mb][puob]))

    return {
        "cov_30s": float(leg["cov_30s"]),
        "f_qual_pure": f_qual_pure,
        "f_a0_eye": f_a0_eye,
        "f_eye_kin": f_eye_kin,
        "f_mouth": f_mouth,
        "f_head": f_head,
        "f_pupil": f_pupil,
        "seq_28": seq,
    }


def extract_minute_fullface_features(trace: dict, a_s: float, b_s: float, anchor: dict | None = None) -> dict | None:
    """For M1a-assess minute [a, b): process TWO 30s halves [a, a+30) and [a+30, b) separately.
    Tabular features combine both halves (mean & delta h2-h1); sequence keeps exact shape [2, 15, 28]
    so the shared 30s encoder processes both halves and aggregates probabilities/regression at minute level.
    """
    h1 = extract_30s_fullface_features(trace, a_s, a_s + 30.0, anchor=anchor)
    h2 = extract_30s_fullface_features(trace, a_s + 30.0, b_s, anchor=anchor)
    if h1 is None or h2 is None:
        return None

    def _agg_tab(v1, v2):
        # Minute-level summary: nanmean of two halves + second-half value (captures evolution inside minute)
        both = np.stack([v1, v2], axis=0)
        with np.errstate(all="ignore"):
            mn = np.nanmean(both, axis=0)
        return np.concatenate([mn, v2], axis=0).astype(np.float32)

    return {
        "cov_h1": h1["cov_30s"],
        "cov_h2": h2["cov_30s"],
        "cov_min": min(h1["cov_30s"], h2["cov_30s"]),
        "f_qual_pure": _agg_tab(h1["f_qual_pure"], h2["f_qual_pure"]),
        "f_a0_eye": _agg_tab(h1["f_a0_eye"], h2["f_a0_eye"]),
        "f_eye_kin": _agg_tab(h1["f_eye_kin"], h2["f_eye_kin"]),
        "f_mouth": _agg_tab(h1["f_mouth"], h2["f_mouth"]),
        "f_head": _agg_tab(h1["f_head"], h2["f_head"]),
        "f_pupil": _agg_tab(h1["f_pupil"], h2["f_pupil"]),
        "seq_2x15x28": np.stack([h1["seq_28"], h2["seq_28"]], axis=0),
    }


def verify_feature_causality(trace: dict, test_t: float = 180.0) -> float:
    """Plan v2.1 Section 3.3 #7: Perturb ALL frames at source_s >= test_t with huge values;
    features extracted on [test_t - 60, test_t) MUST remain identical (max diff == 0.0).
    """
    orig = extract_minute_fullface_features(trace, test_t - 60.0, test_t, anchor=compute_mode1_camera_anchor(trace))
    perturbed = {}
    future = trace["source_s"] >= test_t
    for k, v in trace.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(future) and k not in ("frame_index", "source_s"):
            arr = v.copy()
            if np.issubdtype(arr.dtype, np.floating):
                arr[future] = 9999.0
            elif arr.dtype == bool:
                arr[future] = ~arr[future]
            elif k == "status_code":
                arr[future] = 2
            perturbed[k] = arr
        else:
            perturbed[k] = v
    pert = extract_minute_fullface_features(perturbed, test_t - 60.0, test_t, anchor=compute_mode1_camera_anchor(perturbed))
    max_d = 0.0
    for key in ("f_eye_kin", "f_mouth", "f_head", "f_pupil", "seq_2x15x28"):
        a = np.nan_to_num(orig[key], nan=-12345.0)
        b = np.nan_to_num(pert[key], nan=-12345.0)
        max_d = max(max_d, float(np.max(np.abs(a - b))))
    assert max_d < 1e-7, f"CAUSALITY CHECK FAILED: max_diff={max_d}"
    return max_d
