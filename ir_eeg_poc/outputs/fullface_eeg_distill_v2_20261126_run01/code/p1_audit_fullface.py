"""P1 Audit:
1) Verify 100% exact legacy eye equivalence vs run01 (< 1e-6 on all 33 DEV sessions).
2) Compute per-stream / per-session / per-subject missingness and solvePnP reprojection error QC.
3) Cross-check 68-landmark geometry (EAR, MAR, yaw/pitch/roll proxies) against DROZY annotations-auto
   (agreement check only, NOT absolute ground truth; reports r, MAE, bias, and failure cases).
4) Cross-check Pupil (32x32 legacy & 64x64 source crop) against causal EOG-V/H (0.3-1.5 Hz) STRICTLY
   inside inner training folds (NEVER selecting features across all 13 subjects).
5) Export pre-selected diverse local human QC review pack (glasses/head-turn/yawn/dark/no-face;
   split into diagnostic subjects 2..9 and recheck subjects 10..14) into p1_fullface/human_review_pack/
   (gitignored!) plus empty metadata template p1_human_qc_audit.csv (NO model drowsiness predictions shown).
"""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import pyedflib
from scipy import signal
from scipy.stats import pearsonr, spearmanr

from p0_data_guard import (
    DEV_SUBJECTS,
    OUT_DIR,
    RUN01_DIR,
    assert_key_allowed,
    guarded_auto_annot_path,
    guarded_edf_path,
    guarded_video_path,
)

P1_DIR = OUT_DIR / "p1_fullface"
TRACES_DIR = P1_DIR / "traces"
REVIEW_DIR = P1_DIR / "human_review_pack"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)


def auto_annot_geometry(pts68_2d: np.ndarray) -> dict:
    """Compute identical EAR, outer MAR, pitch/yaw/roll proxies from DROZY annotations-auto 68x2 array."""
    # Shape: [N, 68, 2]
    le_c = pts68_2d[:, 36:42, :].mean(axis=1)
    re_c = pts68_2d[:, 42:48, :].mean(axis=1)
    mid_e = 0.5 * (le_c + re_c)
    iod = np.linalg.norm(re_c - le_c, axis=1)
    valid = np.isfinite(iod) & (iod >= 4.0)

    def _ear(s):
        g = pts68_2d[:, s : s + 6, :]
        v = np.linalg.norm(g[:, 1] - g[:, 5], axis=1) + np.linalg.norm(g[:, 2] - g[:, 4], axis=1)
        h = 2.0 * np.linalg.norm(g[:, 0] - g[:, 3], axis=1)
        return np.where(h > 1e-6, v / np.maximum(h, 1e-6), np.nan)

    ear = 0.5 * (_ear(36) + _ear(42))
    mw = np.linalg.norm(pts68_2d[:, 48] - pts68_2d[:, 54], axis=1)
    mv = (
        np.linalg.norm(pts68_2d[:, 50] - pts68_2d[:, 58], axis=1)
        + np.linalg.norm(pts68_2d[:, 51] - pts68_2d[:, 57], axis=1)
        + np.linalg.norm(pts68_2d[:, 52] - pts68_2d[:, 56], axis=1)
    ) / 3.0
    mar_outer = np.where(mw >= 4.0, mv / np.maximum(mw, 1e-6), np.nan)

    nose = pts68_2d[:, 30]
    pitch_proxy = np.where(valid, (nose[:, 1] - mid_e[:, 1]) / np.maximum(iod, 1e-6), np.nan)
    yaw_proxy = np.where(
        valid,
        ((nose[:, 0] - pts68_2d[:, 36, 0]) - (pts68_2d[:, 45, 0] - nose[:, 0])) / np.maximum(iod, 1e-6),
        np.nan,
    )
    roll_deg = np.degrees(np.arctan2(re_c[:, 1] - le_c[:, 1], re_c[:, 0] - le_c[:, 0]))
    return {
        "ear_pair": ear,
        "mar_outer": mar_outer,
        "pitch_proxy": pitch_proxy,
        "yaw_proxy": yaw_proxy,
        "roll_deg": roll_deg,
        "valid": valid,
    }


def compute_session_eog_pupil_bandpower(key: str, trace: dict, cam_off_s: float) -> dict:
    """Compute 30s non-overlapping segment causal EOG 0.3-1.5 Hz log-power vs Pupil 32/64 0.3-1.5 Hz log-power."""
    assert_key_allowed(key, allow_person1_p6=False)
    edf_path = guarded_edf_path(key, allow_person1_p6=False)
    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    eog_v = f.readSignal(labels.index("EOG-V")).astype(np.float64)
    eog_h = f.readSignal(labels.index("EOG-H")).astype(np.float64)
    f.close()

    # Dedicated causal EOG bandpass 0.25-15 Hz (preserves 0.3-1.5 Hz SEM band! Plan v2.1 Section 5/P3.1)
    sos_eog = signal.butter(4, [0.25, 15.0], btype="bandpass", fs=512.0, output="sos")
    eog_v_128 = signal.sosfilt(sos_eog, eog_v)[::4]
    eog_h_128 = signal.sosfilt(sos_eog, eog_h)[::4]

    t_all = trace["source_s"]
    rows = []
    # Non-overlapping 30s segments in [60, 600)
    for s0 in range(60, 600, 30):
        s1 = s0 + 30
        m = (t_all >= s0) & (t_all < s1)
        if m.sum() < 150:
            continue
        i0 = int(np.floor((s0 + cam_off_s) * 128.0))
        i1 = i0 + 3840
        if i0 < 0 or i1 > len(eog_v_128):
            continue

        # EOG 0.3-1.5 Hz bandpower (V and H combined)
        f_e, p_ev = signal.welch(eog_v_128[i0:i1], fs=128.0, nperseg=512, noverlap=256)
        _, p_eh = signal.welch(eog_h_128[i0:i1], fs=128.0, nperseg=512, noverlap=256)
        bm = (f_e >= 0.3) & (f_e <= 1.5)
        df_e = f_e[1] - f_e[0]
        eog_sem_v = float(np.log(np.sum(p_ev[bm]) * df_e + 1e-12))
        eog_sem_h = float(np.log(np.sum(p_eh[bm]) * df_e + 1e-12))
        eog_sem_tot = float(np.log((np.sum(p_ev[bm]) + np.sum(p_eh[bm])) * df_e + 1e-12))

        rec = {"key": key, "subject": int(key.split("-")[0]), "s0": s0, "eog_sem_v": eog_sem_v, "eog_sem_h": eog_sem_h, "eog_sem_tot": eog_sem_tot}
        for sz in ("32", "64"):
            ok = trace[f"pupil{sz}_ok"][m]
            cov = float(ok.mean())
            rec[f"pup{sz}_cov"] = cov
            if cov >= 0.50:
                px = trace[f"pupil{sz}_x"][m].astype(np.float64)
                py = trace[f"pupil{sz}_y"][m].astype(np.float64)
                # Causal forward-fill ONLY from past valid samples (zero future interpolation!)
                px_ff = np.copy(px)
                py_ff = np.copy(py)
                last_x = np.nanmedian(px[ok])
                last_y = np.nanmedian(py[ok])
                for ii in range(len(px_ff)):
                    if np.isfinite(px_ff[ii]):
                        last_x, last_y = px_ff[ii], py_ff[ii]
                    else:
                        px_ff[ii], py_ff[ii] = last_x, last_y
                # Detrend mean & compute Welch PSD at ~15 Hz
                px_ff -= np.mean(px_ff)
                py_ff -= np.mean(py_ff)
                nper = min(128, len(px_ff))
                fp, ppx = signal.welch(px_ff, fs=15.0, nperseg=nper, noverlap=nper // 2)
                _, ppy = signal.welch(py_ff, fs=15.0, nperseg=nper, noverlap=nper // 2)
                pm = (fp >= 0.3) & (fp <= 1.5)
                dfp = fp[1] - fp[0]
                rec[f"pup{sz}_sem_x"] = float(np.log(np.sum(ppx[pm]) * dfp + 1e-12))
                rec[f"pup{sz}_sem_y"] = float(np.log(np.sum(ppy[pm]) * dfp + 1e-12))
                rec[f"pup{sz}_sem_tot"] = float(np.log((np.sum(ppx[pm]) + np.sum(ppy[pm])) * dfp + 1e-12))
                # Gaze stillness (std of displacement)
                rec[f"pup{sz}_std"] = float(np.sqrt(np.var(px[ok]) + np.var(py[ok])))
            else:
                rec[f"pup{sz}_sem_x"] = np.nan
                rec[f"pup{sz}_sem_y"] = np.nan
                rec[f"pup{sz}_sem_tot"] = np.nan
                rec[f"pup{sz}_std"] = np.nan
        rows.append(rec)
    return rows


def export_human_qc_pack(traces: dict, auto_diffs: dict) -> list[dict]:
    """Export diverse pre-selected frames (glasses/head-turn/yawn/dark/no-face/auto-mismatch) to local human_review_pack/."""
    # Pre-declared diagnostic (subjects 2..9) vs recheck (subjects 10..14)
    picks = []
    # Categories per subject pool
    def select_candidates(sub_pool, split_name, max_per_cat=2):
        cats = {"yawn_high_mar": [], "head_turn_high_yaw": [], "high_pnp_err": [], "no_face_or_fail": [], "dark_low_fps_eye_closed": []}
        for key, tr in sorted(traces.items()):
            subj = int(key.split("-")[0])
            if subj not in sub_pool:
                continue
            fidx = tr["frame_index"]
            src_s = tr["source_s"]
            st = tr["status_code"]
            mar = tr["mar_outer"]
            yaw = np.abs(tr["yaw_proxy"])
            perr = tr["pnp_reproj_err"]
            pp = tr["p_closed_pair"]

            # 1) High MAR (potential yawn/open mouth)
            m_ok = tr["mouth_ok"] & np.isfinite(mar)
            if m_ok.any():
                ii = int(np.nanargmax(np.where(m_ok, mar, -1.0)))
                cats["yawn_high_mar"].append((float(mar[ii]), key, subj, int(fidx[ii]), float(src_s[ii]), ii))
            # 2) High yaw proxy (head turn)
            y_ok = (st == 0) & np.isfinite(yaw)
            if y_ok.any():
                ii = int(np.nanargmax(np.where(y_ok, yaw, -1.0)))
                cats["head_turn_high_yaw"].append((float(yaw[ii]), key, subj, int(fidx[ii]), float(src_s[ii]), ii))
            # 3) High solvePnP reprojection error
            p_ok = (st == 0) & np.isfinite(perr)
            if p_ok.any():
                ii = int(np.nanargmax(np.where(p_ok, perr, -1.0)))
                cats["high_pnp_err"].append((float(perr[ii]), key, subj, int(fidx[ii]), float(src_s[ii]), ii))
            # 4) No face / failure
            nf = np.where(st != 0)[0]
            if len(nf) > 0:
                ii = int(nf[len(nf) // 2])
                cats["no_face_or_fail"].append((float(len(nf)), key, subj, int(fidx[ii]), float(src_s[ii]), ii))
            # 5) Eye closed / dark session (stride==1 -> 15fps dark)
            cl = (st == 0) & (pp > 0.80)
            if cl.any() and int(tr["stride"]) == 1:
                ii = int(np.where(cl)[0][len(np.where(cl)[0]) // 2])
                cats["dark_low_fps_eye_closed"].append((float(pp[ii]), key, subj, int(fidx[ii]), float(src_s[ii]), ii))

        chosen = []
        for cname, items in cats.items():
            # Pick diverse subjects first
            items_sorted = sorted(items, key=lambda x: -x[0])
            seen_s = set()
            cnt = 0
            for val, key, subj, fi, ts_s, trace_i in items_sorted:
                if subj in seen_s and cnt < len(items_sorted) - 1:
                    continue
                seen_s.add(subj)
                chosen.append({
                    "split": split_name, "category": cname, "key": key, "subject": subj,
                    "frame_index": fi, "source_s": round(ts_s, 3), "trace_idx": trace_i,
                    "metric_val": round(val, 4),
                })
                cnt += 1
                if cnt >= max_per_cat:
                    break
        return chosen

    picks.extend(select_candidates(set(range(2, 10)), "diagnostic_2_9", max_per_cat=3))
    picks.extend(select_candidates(set(range(10, 15)), "recheck_10_14", max_per_cat=2))

    # Render annotated PNG overlays locally into human_review_pack/ (STRICTLY gitignored!)
    by_key = defaultdict(list)
    for idx_p, p in enumerate(picks):
        p["item_id"] = f"P1QC{idx_p+1:02d}"
        by_key[p["key"]].append(p)

    audit_rows = []
    for key, items in sorted(by_key.items()):
        target_fidx = {it["frame_index"]: it for it in items}
        max_fi = max(target_fidx.keys())
        vpath = guarded_video_path(key, allow_person1_p6=False)
        tr = traces[key]
        with av.open(str(vpath)) as container:
            stream = container.streams.video[0]
            for fi, frame in enumerate(container.decode(stream)):
                if fi in target_fidx:
                    it = target_fidx[fi]
                    bgr = frame.to_ndarray(format="bgr24")
                    ti = it["trace_idx"]
                    lm = tr["landmarks_68"][ti].astype(np.float32)
                    vis = bgr.copy()
                    if np.isfinite(lm).all():
                        # Draw eyes (green), mouth (yellow), brows/jaw (cyan)
                        for pt_i in range(68):
                            px, py = int(round(lm[pt_i, 0])), int(round(lm[pt_i, 1]))
                            col = (0, 255, 0) if 36 <= pt_i <= 47 else ((0, 255, 255) if 48 <= pt_i <= 67 else (255, 200, 0))
                            cv2.circle(vis, (px, py), 1, col, -1)
                    # Header with ONLY technical QC info (NO drowsiness label or model prediction!)
                    txt = f"{it['item_id']} {key} f={fi} t={it['source_s']}s cat={it['category']} st={int(tr['status_code'][ti])}"
                    cv2.putText(vis, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
                    out_png = REVIEW_DIR / f"{it['item_id']}_{it['split']}_{key}_f{fi}.png"
                    cv2.imwrite(str(out_png), vis)
                    audit_rows.append({
                        "item_id": it["item_id"],
                        "review_split": it["split"],
                        "category": it["category"],
                        "subject": it["subject"],
                        "key": key,
                        "frame_index": fi,
                        "source_s": it["source_s"],
                        "status_code": int(tr["status_code"][ti]),
                        "mar_outer": round(float(tr["mar_outer"][ti]), 4) if np.isfinite(tr["mar_outer"][ti]) else "",
                        "yaw_proxy": round(float(tr["yaw_proxy"][ti]), 4) if np.isfinite(tr["yaw_proxy"][ti]) else "",
                        "pnp_reproj_err_px": round(float(tr["pnp_reproj_err"][ti]), 3) if np.isfinite(tr["pnp_reproj_err"][ti]) else "",
                        "local_image_rel": f"human_review_pack/{out_png.name}",
                        "human_review_status": "PENDING_HUMAN_REVIEW",
                        "human_landmark_quality": "",
                        "human_mouth_yawn_or_talk": "",
                        "human_glasses_or_occlusion": "",
                        "human_notes": "",
                    })
                if fi >= max_fi:
                    break

    audit_rows.sort(key=lambda r: r["item_id"])
    with (P1_DIR / "p1_human_qc_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)
    return audit_rows


def main():
    t0 = time.perf_counter()
    with (RUN01_DIR / "sync_audit.csv").open(encoding="utf-8-sig", newline="") as fh:
        sync_map = {r["key"]: r for r in csv.DictReader(fh)}
    sync_ok_keys = {
        k for k, sm in sync_map.items()
        if sm["cam_ok"] == "True" and float(sm["resp_p95_ms"]) <= 30.0 and float(sm["resp_uniq"]) >= 0.95
    }
    splits = json.loads((OUT_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]

    traces = {}
    qc_rows = []
    auto_all = defaultdict(lambda: ([], []))
    auto_per_session = {}
    eog_pupil_rows = []

    max_dp_global = 0.0
    max_dear_global = 0.0

    for p in sorted(TRACES_DIR.glob("*.npz")):
        key = p.stem
        assert_key_allowed(key, allow_person1_p6=False)
        subj = int(key.split("-")[0])
        d = np.load(p)
        tr = {k: d[k] for k in d.files}
        traces[key] = tr
        n = len(tr["frame_index"])
        st = tr["status_code"]
        valid_eye = st == 0
        m_ok = tr["mouth_ok"]
        pnp_ok = tr["pnp_ok"]
        p32_ok = tr["pupil32_ok"]
        p64_ok = tr["pupil64_ok"]
        open_eye_mask = valid_eye & (tr["p_closed_pair"] < 0.40)

        # 1) Legacy eye match vs run01
        r01 = np.load(RUN01_DIR / "s2_eye_traces" / f"{key}.npz")
        dp = float(np.max(np.abs(r01["p_closed_pair"][valid_eye] - tr["p_closed_pair"][valid_eye]))) if valid_eye.any() else 0.0
        dear = float(np.max(np.abs(r01["ear_pair"][valid_eye] - tr["ear_pair"][valid_eye]))) if valid_eye.any() else 0.0
        max_dp_global = max(max_dp_global, dp)
        max_dear_global = max(max_dear_global, dear)
        assert dp < 1e-6 and dear < 1e-6, f"Legacy eye mismatch on {key}: {dp}, {dear}"

        # 2) Agreement with DROZY annotations-auto (2D)
        aa_path = guarded_auto_annot_path(key, dim=2, allow_person1_p6=False)
        aa_raw = np.loadtxt(aa_path)
        fidx = tr["frame_index"]
        in_range = fidx < len(aa_raw)
        aa_sub = aa_raw[fidx[in_range]].reshape(-1, 68, 2)
        aa_geom = auto_annot_geometry(aa_sub)

        sess_aa = {}
        for feat in ("ear_pair", "mar_outer", "pitch_proxy", "yaw_proxy", "roll_deg"):
            pfld_v = tr[feat][in_range].astype(np.float64)
            auto_v = aa_geom[feat].astype(np.float64)
            ok = np.isfinite(pfld_v) & np.isfinite(auto_v) & (st[in_range] == 0)
            if ok.sum() > 20:
                r_val = float(pearsonr(pfld_v[ok], auto_v[ok])[0]) if (np.std(pfld_v[ok]) > 1e-8 and np.std(auto_v[ok]) > 1e-8) else np.nan
                mae = float(np.mean(np.abs(pfld_v[ok] - auto_v[ok])))
                bias = float(np.mean(pfld_v[ok] - auto_v[ok]))
                sess_aa[feat] = {"r": round(r_val, 4), "mae": round(mae, 4), "bias": round(bias, 4), "n": int(ok.sum())}
                auto_all[feat][0].append(pfld_v[ok])
                auto_all[feat][1].append(auto_v[ok])
        # Mean 68-landmark pixel distance (normalized by IOD)
        lm_pfld = tr["landmarks_68"][in_range].astype(np.float64)
        ok_lm = (st[in_range] == 0) & np.isfinite(lm_pfld).all(axis=(1, 2)) & np.isfinite(aa_sub).all(axis=(1, 2)) & aa_geom["valid"]
        nme_iod = np.nan
        if ok_lm.sum() > 10:
            pt_dist = np.linalg.norm(lm_pfld[ok_lm] - aa_sub[ok_lm], axis=-1).mean(axis=-1)
            iod_v = tr["iod"][in_range][ok_lm].astype(np.float64)
            nme_iod = float(np.mean(pt_dist / np.maximum(iod_v, 1.0)))
        sess_aa["mean_68pt_nme_iod"] = round(nme_iod, 4) if np.isfinite(nme_iod) else None
        auto_per_session[key] = sess_aa

        # 3) EOG vs Pupil SEM bandpower (only on 29 sync-verified sessions!)
        if key in sync_ok_keys:
            off_s = float(sync_map[key]["cam_med_ms"]) / 1000.0
            eog_pupil_rows.extend(compute_session_eog_pupil_bandpower(key, tr, off_s))

        reproj_med = float(np.nanmedian(tr["pnp_reproj_err"][pnp_ok])) if pnp_ok.any() else np.nan
        reproj_p95 = float(np.nanpercentile(tr["pnp_reproj_err"][pnp_ok], 95)) if pnp_ok.any() else np.nan

        qc_rows.append({
            "key": key,
            "subject": subj,
            "n_frames": n,
            "eye_clean_pct": round(100.0 * valid_eye.mean(), 3),
            "mouth_ok_pct": round(100.0 * m_ok.mean(), 3),
            "pnp_ok_pct": round(100.0 * pnp_ok.mean(), 3),
            "pnp_reproj_med_px": round(reproj_med, 3) if np.isfinite(reproj_med) else "",
            "pnp_reproj_p95_px": round(reproj_p95, 3) if np.isfinite(reproj_p95) else "",
            "open_eye_frames": int(open_eye_mask.sum()),
            "pupil32_ok_given_open_pct": round(100.0 * (p32_ok & open_eye_mask).sum() / max(int(open_eye_mask.sum()), 1), 2),
            "pupil64_ok_given_open_pct": round(100.0 * (p64_ok & open_eye_mask).sum() / max(int(open_eye_mask.sum()), 1), 2),
            "auto_r_ear": sess_aa.get("ear_pair", {}).get("r", ""),
            "auto_r_mar": sess_aa.get("mar_outer", {}).get("r", ""),
            "auto_r_yaw": sess_aa.get("yaw_proxy", {}).get("r", ""),
            "auto_r_pitch": sess_aa.get("pitch_proxy", {}).get("r", ""),
            "auto_r_roll": sess_aa.get("roll_deg", {}).get("r", ""),
            "auto_68pt_nme_iod": sess_aa.get("mean_68pt_nme_iod", ""),
            "max_diff_p_vs_run01": dp,
        })

    with (P1_DIR / "p1_qc_by_session.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qc_rows[0].keys()))
        w.writeheader()
        w.writerows(qc_rows)

    # Pooled agreement vs annotations-auto across 33 DEV sessions (agreement check ONLY)
    pooled_auto = {}
    for feat, (p_list, a_list) in auto_all.items():
        pv = np.concatenate(p_list)
        av_ = np.concatenate(a_list)
        r_val = float(pearsonr(pv, av_)[0])
        rho_val = float(spearmanr(pv, av_)[0])
        mae = float(np.mean(np.abs(pv - av_)))
        bias = float(np.mean(pv - av_))
        # Identify worst 3 sessions by r
        worst = sorted(
            [(k, auto_per_session[k][feat]["r"], auto_per_session[k][feat]["mae"]) for k in auto_per_session if feat in auto_per_session[k]],
            key=lambda x: x[1],
        )[:3]
        pooled_auto[feat] = {
            "n_frames": int(len(pv)),
            "pearson_r": round(r_val, 4),
            "spearman_rho": round(rho_val, 4),
            "mae": round(mae, 4),
            "bias_pfld_minus_auto": round(bias, 4),
            "worst_3_sessions": [{"key": k, "r": rv, "mae": mv} for k, rv, mv in worst],
        }

    # 4) Pupil vs EOG-SEM correlation STRICTLY INSIDE outer training folds (12 dev subjects per fold; NO full-13 selection!)
    df_ep = pd.DataFrame(eog_pupil_rows)
    pupil_eog_by_fold = []
    for sp in splits:
        heldout = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        sub_df = df_ep[df_ep["subject"].isin(rem)]
        fold_rec = {"heldout_subject": heldout, "n_train_30s_segs": int(len(sub_df))}
        for sz in ("32", "64"):
            ok = np.isfinite(sub_df[f"pup{sz}_sem_tot"]) & np.isfinite(sub_df["eog_sem_tot"])
            if ok.sum() >= 20:
                rho_tot = float(spearmanr(sub_df.loc[ok, f"pup{sz}_sem_tot"], sub_df.loc[ok, "eog_sem_tot"])[0])
                rho_h = float(spearmanr(sub_df.loc[ok, f"pup{sz}_sem_x"], sub_df.loc[ok, "eog_sem_h"])[0])
                rho_v = float(spearmanr(sub_df.loc[ok, f"pup{sz}_sem_y"], sub_df.loc[ok, "eog_sem_v"])[0])
                # Within-person median Spearman across training subjects
                p_rhos = []
                for s_tr in rem:
                    ds = sub_df[(sub_df["subject"] == s_tr) & ok]
                    if len(ds) >= 10 and ds[f"pup{sz}_sem_tot"].std() > 1e-8 and ds["eog_sem_tot"].std() > 1e-8:
                        p_rhos.append(float(spearmanr(ds[f"pup{sz}_sem_tot"], ds["eog_sem_tot"])[0]))
                fold_rec[f"pup{sz}_n_valid"] = int(ok.sum())
                fold_rec[f"pup{sz}_pooled_rho_tot"] = round(rho_tot, 4)
                fold_rec[f"pup{sz}_pooled_rho_h"] = round(rho_h, 4)
                fold_rec[f"pup{sz}_pooled_rho_v"] = round(rho_v, 4)
                fold_rec[f"pup{sz}_median_within_person_rho"] = round(float(np.median(p_rhos)), 4) if p_rhos else None
        pupil_eog_by_fold.append(fold_rec)

    pupil_eog_summary = {
        "n_synced_sessions": int(df_ep["key"].nunique()),
        "n_total_30s_segs": int(len(df_ep)),
        "mean_across_13_train_folds_pup32_rho_tot": round(float(np.mean([r["pup32_pooled_rho_tot"] for r in pupil_eog_by_fold])), 4),
        "mean_across_13_train_folds_pup64_rho_tot": round(float(np.mean([r["pup64_pooled_rho_tot"] for r in pupil_eog_by_fold])), 4),
        "mean_across_13_train_folds_pup32_within_rho": round(float(np.mean([r["pup32_median_within_person_rho"] for r in pupil_eog_by_fold if r.get("pup32_median_within_person_rho") is not None])), 4),
        "mean_across_13_train_folds_pup64_within_rho": round(float(np.mean([r["pup64_median_within_person_rho"] for r in pupil_eog_by_fold if r.get("pup64_median_within_person_rho") is not None])), 4),
        "per_outer_train_fold": pupil_eog_by_fold,
        "note": "Computed strictly within each 12-subject training fold (excluding heldout subject). Low correlation does NOT ban pupil: P2 evaluates with/without pupil inside inner CV.",
    }

    # 5) Export local human QC review pack
    human_rows = export_human_qc_pack(traces, auto_per_session)

    # Aggregate global QC stats
    tot_f = sum(r["n_frames"] for r in qc_rows)
    tot_eye = sum(int((traces[r["key"]]["status_code"] == 0).sum()) for r in qc_rows)
    tot_mouth = sum(int(traces[r["key"]]["mouth_ok"].sum()) for r in qc_rows)
    tot_pnp = sum(int(traces[r["key"]]["pnp_ok"].sum()) for r in qc_rows)
    tot_open = sum(r["open_eye_frames"] for r in qc_rows)
    tot_p32 = sum(int((traces[r["key"]]["pupil32_ok"] & (traces[r["key"]]["status_code"] == 0) & (traces[r["key"]]["p_closed_pair"] < 0.40)).sum()) for r in qc_rows)
    tot_p64 = sum(int((traces[r["key"]]["pupil64_ok"] & (traces[r["key"]]["status_code"] == 0) & (traces[r["key"]]["p_closed_pair"] < 0.40)).sum()) for r in qc_rows)

    summary = {
        "n_dev_sessions": len(qc_rows),
        "total_frames_uniform15hz": tot_f,
        "legacy_eye_equivalence_vs_run01": {
            "max_abs_diff_p_closed_pair": max_dp_global,
            "max_abs_diff_ear_pair": max_dear_global,
            "passed_lt_1e6": bool(max_dp_global < 1e-6 and max_dear_global < 1e-6),
        },
        "stream_technical_coverage_pct": {
            "eye_clean": round(100.0 * tot_eye / tot_f, 3),
            "mouth_in_bounds": round(100.0 * tot_mouth / tot_f, 3),
            "head_pnp_ok": round(100.0 * tot_pnp / tot_f, 3),
            "pupil32_given_open_eye": round(100.0 * tot_p32 / max(tot_open, 1), 3),
            "pupil64_given_open_eye": round(100.0 * tot_p64 / max(tot_open, 1), 3),
        },
        "agreement_vs_drozy_annotations_auto": pooled_auto,
        "pupil_vs_eog_sem_inner_train_audit": pupil_eog_summary,
        "human_qc_pack": {
            "n_items_exported_local": len(human_rows),
            "human_review_status": "PENDING_HUMAN_REVIEW (no synthetic human labels created)",
            "local_dir_gitignored": str(REVIEW_DIR),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P1_DIR / "p1_qc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[P1 AUDIT] DONE in", summary["elapsed_s"], "s", flush=True)
    print("  Legacy eye max diff vs run01:", summary["legacy_eye_equivalence_vs_run01"], flush=True)
    print("  Stream coverage %:", summary["stream_technical_coverage_pct"], flush=True)
    print("  Annotations-auto agreement:", {k: {"r": v["pearson_r"], "mae": v["mae"]} for k, v in pooled_auto.items()}, flush=True)
    print("  Pupil vs EOG-SEM (13 train folds mean rho): pup32=", pupil_eog_summary["mean_across_13_train_folds_pup32_rho_tot"],
          "pup64=", pupil_eog_summary["mean_across_13_train_folds_pup64_rho_tot"], flush=True)


if __name__ == "__main__":
    main()
