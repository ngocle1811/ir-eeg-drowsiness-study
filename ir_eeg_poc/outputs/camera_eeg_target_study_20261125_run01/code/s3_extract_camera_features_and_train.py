"""S3: Build causal camera features from S2 Phong eye traces & train/evaluate Camera A0, A_quality, A1, A2, A3, A4
on the locked PVT Lapse (>= 500 ms) target and 13-fold LOPO split_manifest.json.
Strictly DEV subjects 2..14 ONLY (Person 1 untouched until S6).
Reports BOTH:
  - Paired Camera-EEG intersection set (for fair S4/S5 comparison against B, T, C)
  - Full eligible Camera-only set (including 4 sync-uncertain sessions, reported separately)
Also reports fps-stratified (15 vs 30 fps), KSS-stratified, RT-bucket breakdown, and exclusion_report.csv!
"""
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from s2_verify_and_select_yunet import decode_eye_events_s2
from s4_cui_external_and_pretrain import (
    BATCH_SIZE,
    LR,
    MAX_EPOCHS,
    PATIENCE,
    SEEDS,
    person_metrics,
    select_threshold_s9,
)
from s4_train_drozy_eeg import (
    bootstrap_person_ci,
    compute_person_class_weights,
    evaluate_outer_predictions,
)

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
TRACES_DIR = OUT / "s2_eye_traces"
S3_DIR = OUT / "s3_camera"
MODELS_S3 = S3_DIR / "models"
MODELS_S3.mkdir(parents=True, exist_ok=True)


# Feature name definitions (locked per Plan Section 6.1)
A_QUAL_NAMES = [
    "coverage_30s", "unknown_frac_30s", "no_face_frac_30s", "edge_frac_30s", "eye_disagree_frac_30s"
]
A1_EAR_NAMES = [
    "ear36_mean", "ear36_std", "ear36_min", "ear36_max", "ear36_q10", "ear36_q50", "ear36_q90", "ear36_miss",
    "ear42_mean", "ear42_std", "ear42_min", "ear42_max", "ear42_q10", "ear42_q50", "ear42_q90", "ear42_miss",
]
A2_EYE_NAMES = [
    "pp_mean", "pp_std", "pp_q10", "pp_q50", "pp_q90", "pp_max",
    "p36_mean", "p42_mean", "closed_frac_obs",
    "hyst_n_completed", "hyst_n_long", "hyst_longest_closed_s",
    "eye_disagree_frac", "coverage_30s", "no_face_frac_30s", "edge_frac_30s",
]
A3_TEMP_NAMES = [
    "last5_pp_mean", "last5_pp_q90", "last5_pp_max", "last5_closed_frac", "last5_longest_closed_s",
    "base25_pp_mean", "base25_pp_q90", "base25_closed_frac",
    "delta_pp_mean", "delta_closed_frac",
    "last5_ear_mean", "last5_ear_q10", "base25_ear_mean", "base25_ear_q10", "delta_ear_mean",
    "hyst_n_long_30s", "hyst_n_completed_30s", "hyst_longest_30s",
    "eye_disagree_last5", "coverage_30s",
]
# A4 sequence: 6 bins x 5s -> 7 channels per bin
A4_SEQ_CHANNELS = ["pp_mean", "pp_q90", "closed_frac", "ear_mean", "ear_q10", "eye_disagree_frac", "missing_frac"]


def safe_stats(arr):
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return [np.nan] * 7
    return [
        float(np.mean(valid)),
        float(np.std(valid)),
        float(np.min(valid)),
        float(np.max(valid)),
        float(np.percentile(valid, 10)),
        float(np.percentile(valid, 50)),
        float(np.percentile(valid, 90)),
    ]


def extract_window_camera_features(trace, stim_s):
    """Extract causal [stim_s - 30.0, stim_s) features from a session's S2 eye trace."""
    t_all = trace["source_s"]
    left = stim_s - 30.0
    right = stim_s
    # Strictly causal: t < stim_s (NO frame at or after stimulus onset!)
    m = (t_all >= left) & (t_all < right)
    if m.sum() < 5:
        return None

    t = t_all[m]
    st = trace["status_code"][m]
    valid = st == 0
    pp = np.where(valid, trace["p_closed_pair"][m], np.nan)
    p36 = np.where(valid, trace["p_closed_36"][m], np.nan)
    p42 = np.where(valid, trace["p_closed_42"][m], np.nan)
    e36 = np.where(valid, trace["ear_36"][m], np.nan)
    e42 = np.where(valid, trace["ear_42"][m], np.nan)
    ep = np.where(valid, trace["ear_pair"][m], np.nan)

    # Use S2 Section 5.2 exact hysteresis + gap_limit=2.5*d over the 30s window
    nominal_dt = float(np.median(np.diff(t_all)))
    ev30 = decode_eye_events_s2(t, pp, valid, nominal_dt_s=nominal_dt)
    # Coverage normalized to full 30.0s window (not just span of present frames!)
    cov_30s = float(min(1.0, ev30["observed_time_s"] / 30.0))
    unk_frac = float(max(0.0, 1.0 - cov_30s))
    no_face_frac = float((st == 2).mean())
    edge_frac = float((st == 1).mean())
    dis_valid = valid & np.isfinite(p36) & np.isfinite(p42)
    dis_frac = float(np.mean((p36[dis_valid] >= 0.5) != (p42[dis_valid] >= 0.5))) if dis_valid.sum() > 0 else np.nan
    longest_30 = max((e["observed_closed_s"] for e in ev30["events"]), default=0.0)

    # A_quality (5)
    f_qual = np.array([cov_30s, unk_frac, no_face_frac, edge_frac, dis_frac], dtype=np.float32)

    # A1 EAR PFLD (16)
    s36 = safe_stats(e36)
    s42 = safe_stats(e42)
    miss36 = float(1.0 - np.isfinite(e36).mean())
    miss42 = float(1.0 - np.isfinite(e42).mean())
    f_a1 = np.array(s36 + [miss36] + s42 + [miss42], dtype=np.float32)

    # A2 Phong eye probabilities (16)
    sp = safe_stats(pp)  # mean, std, min, max, q10, q50, q90
    p36_m = float(np.nanmean(p36)) if np.isfinite(p36).any() else np.nan
    p42_m = float(np.nanmean(p42)) if np.isfinite(p42).any() else np.nan
    f_a2 = np.array([
        sp[0], sp[1], sp[4], sp[5], sp[6], sp[3],
        p36_m, p42_m, ev30["closed_fraction_of_observed"],
        float(ev30["n_events_completed"]), float(ev30["n_events_long_obs"]), float(longest_30),
        dis_frac, cov_30s, no_face_frac, edge_frac,
    ], dtype=np.float32)

    # A3 Temporal split: last 5s [t-5, t) vs base 25s [t-30, t-5) (20 features)
    m_last = t >= (right - 5.0)
    m_base = t < (right - 5.0)
    ev_last = decode_eye_events_s2(t[m_last], pp[m_last], valid[m_last], nominal_dt_s=nominal_dt) if m_last.sum() >= 2 else {"closed_fraction_of_observed": np.nan, "events": []}
    ev_base = decode_eye_events_s2(t[m_base], pp[m_base], valid[m_base], nominal_dt_s=nominal_dt) if m_base.sum() >= 2 else {"closed_fraction_of_observed": np.nan, "events": []}

    l_pp = pp[m_last]; b_pp = pp[m_base]
    l_ep = ep[m_last]; b_ep = ep[m_base]
    l_pp_m = float(np.nanmean(l_pp)) if np.isfinite(l_pp).any() else np.nan
    l_pp_q90 = float(np.nanpercentile(l_pp, 90)) if np.isfinite(l_pp).any() else np.nan
    l_pp_max = float(np.nanmax(l_pp)) if np.isfinite(l_pp).any() else np.nan
    b_pp_m = float(np.nanmean(b_pp)) if np.isfinite(b_pp).any() else np.nan
    b_pp_q90 = float(np.nanpercentile(b_pp, 90)) if np.isfinite(b_pp).any() else np.nan
    l_cf = float(ev_last["closed_fraction_of_observed"])
    b_cf = float(ev_base["closed_fraction_of_observed"])
    l_long = max((e["observed_closed_s"] for e in ev_last["events"]), default=0.0)
    l_ear_m = float(np.nanmean(l_ep)) if np.isfinite(l_ep).any() else np.nan
    l_ear_q10 = float(np.nanpercentile(l_ep, 10)) if np.isfinite(l_ep).any() else np.nan
    b_ear_m = float(np.nanmean(b_ep)) if np.isfinite(b_ep).any() else np.nan
    b_ear_q10 = float(np.nanpercentile(b_ep, 10)) if np.isfinite(b_ep).any() else np.nan
    dis_l = m_last & dis_valid
    dis_l_frac = float(np.mean((p36[dis_l] >= 0.5) != (p42[dis_l] >= 0.5))) if dis_l.sum() > 0 else np.nan

    f_a3 = np.array([
        l_pp_m, l_pp_q90, l_pp_max, l_cf, l_long,
        b_pp_m, b_pp_q90, b_cf,
        l_pp_m - b_pp_m if (np.isfinite(l_pp_m) and np.isfinite(b_pp_m)) else np.nan,
        l_cf - b_cf if (np.isfinite(l_cf) and np.isfinite(b_cf)) else np.nan,
        l_ear_m, l_ear_q10, b_ear_m, b_ear_q10,
        l_ear_m - b_ear_m if (np.isfinite(l_ear_m) and np.isfinite(b_ear_m)) else np.nan,
        float(ev30["n_events_long_obs"]), float(ev30["n_events_completed"]), float(longest_30),
        dis_l_frac, cov_30s,
    ], dtype=np.float32)

    # A4 Sequence: 6 bins x 5s -> [7, 6]
    seq = np.full((7, 6), np.nan, dtype=np.float32)
    for bi in range(6):
        b0 = left + bi * 5.0
        b1 = b0 + 5.0
        mb = (t >= b0) & (t < b1)
        if mb.sum() == 0:
            seq[6, bi] = 1.0  # 100% missing
            continue
        vb = valid[mb]
        miss_b = float(1.0 - vb.mean())
        seq[6, bi] = miss_b
        if vb.sum() > 0:
            ppb = pp[mb][vb]
            epb = ep[mb][vb]
            p36b = p36[mb][vb]
            p42b = p42[mb][vb]
            seq[0, bi] = float(np.mean(ppb))
            seq[1, bi] = float(np.percentile(ppb, 90))
            seq[2, bi] = float(np.mean(ppb >= 0.5))
            seq[3, bi] = float(np.mean(epb))
            seq[4, bi] = float(np.percentile(epb, 10))
            seq[5, bi] = float(np.mean((p36b >= 0.5) != (p42b >= 0.5)))

    return {
        "cov_30s": cov_30s,
        "f_qual": f_qual,
        "f_a1": f_a1,
        "f_a2": f_a2,
        "f_a3": f_a3,
        "seq_a4": seq,
    }


def impute_and_scale_fit(X_tr):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_tr), X_tr, med[None, :])
    sc = StandardScaler().fit(X_imp)
    return med, sc, sc.transform(X_imp)


def impute_and_scale_apply(X, med, sc):
    X_imp = np.where(np.isfinite(X), X, med[None, :])
    return sc.transform(X_imp)


class CameraA4CNN1D(nn.Module):
    """Single locked small 1D-CNN for A4 (6 steps x 5s, 7 channels)."""

    def __init__(self, in_ch=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        # x: [B, 7, 6]
        h = self.net(x).mean(dim=-1)
        return self.fc(h)


def fit_eval_tabular_outer(X, y, subjects, split_entry, C=1.0):
    heldout = split_entry["heldout_subject"]
    rem = split_entry["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout

    inner_probs = np.zeros(len(y), dtype=np.float64)
    for iv in split_entry["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        med, sc, X_tr_s = impute_and_scale_fit(X[itr_m])
        w_tr = compute_person_class_weights(y[itr_m], subjects[itr_m])
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
        clf.fit(X_tr_s, y[itr_m], sample_weight=w_tr)
        inner_probs[iva_m] = clf.predict_proba(impute_and_scale_apply(X[iva_m], med, sc))[:, 1]

    thr, meets_ops, val_m = select_threshold_s9(y[rem_m], inner_probs[rem_m], subjects[rem_m])
    med_f, sc_f, X_rem_s = impute_and_scale_fit(X[rem_m])
    w_f = compute_person_class_weights(y[rem_m], subjects[rem_m])
    clf_f = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
    clf_f.fit(X_rem_s, y[rem_m], sample_weight=w_f)
    te_probs = clf_f.predict_proba(impute_and_scale_apply(X[te_m], med_f, sc_f))[:, 1]
    return {
        "median": med_f, "scaler": sc_f, "clf": clf_f,
        "threshold": thr, "val_meets_ops": meets_ops,
        "val_person_ba": val_m["person_ba"], "val_person_brier": val_m["person_brier"],
        "te_probs": te_probs, "te_preds": (te_probs >= thr).astype(int),
        "inner_oof_probs_rem": inner_probs[rem_m],
    }


def train_a4_cnn_es(X_tr, y_tr, sub_tr, seed):
    """Train A4 1D-CNN using an internal 2-subject early-stopping split inside sub_tr (strictly by weighted val BCE loss,
    NEVER touching outer validation/test subjects!)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    uniq = sorted(np.unique(sub_tr).tolist())
    es_subs = uniq[:: max(1, len(uniq) // 2)][:2]
    es_m = np.isin(sub_tr, es_subs)
    fit_m = ~es_m

    ch_mean = np.zeros((1, 7, 1), dtype=np.float32)
    ch_std = np.ones((1, 7, 1), dtype=np.float32)
    for c in range(7):
        vals = X_tr[fit_m, c, :][np.isfinite(X_tr[fit_m, c, :])]
        ch_mean[0, c, 0] = float(np.mean(vals)) if len(vals) else 0.0
        ch_std[0, c, 0] = max(float(np.std(vals)), 1e-6) if len(vals) else 1.0

    def norm_seq(X):
        Xn = (X - ch_mean) / ch_std
        return np.where(np.isfinite(Xn), Xn, 0.0).astype(np.float32)

    xt = torch.from_numpy(norm_seq(X_tr[fit_m]))
    yt = torch.from_numpy(y_tr[fit_m].astype(np.int64))
    xv = torch.from_numpy(norm_seq(X_tr[es_m]))
    yv = torch.from_numpy(y_tr[es_m].astype(np.int64))
    w_tr = torch.from_numpy(compute_person_class_weights(y_tr[fit_m], sub_tr[fit_m]).astype(np.float32))
    w_es = torch.from_numpy(compute_person_class_weights(y_tr[es_m], sub_tr[es_m]).astype(np.float32))

    model = CameraA4CNN1D(in_ch=7)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_ep, best_state, no_imp = 1e9, 1, None, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            opt.zero_grad()
            loss = (nn.functional.cross_entropy(model(xt[idx]), yt[idx], reduction="none") * w_tr[idx]).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            es_loss = float((nn.functional.cross_entropy(model(xv), yv, reduction="none") * w_es).mean())
        if es_loss < best_loss - 1e-4:
            best_loss = es_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ch_mean, ch_std, best_ep


def train_a4_cnn(X_tr, y_tr, sub_tr, X_va, y_va, sub_va, seed):
    """Compat wrapper for S4/S6: trains A4 on (X_tr, y_tr) via internal early-stopping loss, selects threshold on (X_va, y_va)."""
    model, ch_mean, ch_std, best_ep = train_a4_cnn_es(X_tr, y_tr, sub_tr, seed)
    va_p = predict_a4(model, X_va, ch_mean, ch_std)
    thr, meets, vm = select_threshold_s9(y_va, va_p, sub_va)
    return model, ch_mean, ch_std, thr, meets, best_ep, vm["person_ba"], vm["person_brier"]


def predict_a4(model, X, ch_mean, ch_std):
    model.eval()
    Xn = (X - ch_mean) / ch_std
    Xn = np.where(np.isfinite(Xn), Xn, 0.0).astype(np.float32)
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(Xn)), dim=-1)[:, 1].numpy()


def run_camera_suite(dataset_tag, rows_meta, X_qual, X_a1, X_a2, X_a3, X_a4, splits, save_models=False):
    y = np.array([int(r["y_pvt_lapse500"]) for r in rows_meta], dtype=np.int64)
    subjects = np.array([int(r["subject"]) for r in rows_meta], dtype=np.int64)
    N = len(y)

    models = [
        "A0_prior",
        "A_pure_quality_only",
        "A_quality_plus_disagree",
        "A1_ear_pfld_lr",
        "A2_eye_prob_lr",
        "A3_temporal_split_lr",
        "A4_1dcnn_seed11",
        "A4_1dcnn_seed29",
    ]
    oof_probs = {m: np.zeros(N, dtype=np.float64) for m in models}
    oof_preds = {m: np.zeros(N, dtype=int) for m in models}
    fold_val_ba = defaultdict(list)
    fold_val_brier = defaultdict(list)
    fold_winner = []

    for sp in splits:
        heldout = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        rem_m = np.isin(subjects, rem)
        te_m = subjects == heldout
        if te_m.sum() == 0:
            continue

        # A0 prior (training-set class prior only)
        p_prior = float(y[rem_m].mean())
        oof_probs["A0_prior"][te_m] = p_prior
        oof_preds["A0_prior"][te_m] = int(p_prior >= 0.5)
        fold_val_ba["A0_prior"].append(0.5)
        fold_val_brier["A0_prior"].append(float(np.mean((p_prior - y[rem_m]) ** 2)))

        # Tabular linear candidates: pure quality (cols 0..3), quality+disagree (0..4), A1, A2, A3
        tab_map = {
            "A_pure_quality_only": X_qual[:, :4],
            "A_quality_plus_disagree": X_qual,
            "A1_ear_pfld_lr": X_a1,
            "A2_eye_prob_lr": X_a2,
            "A3_temporal_split_lr": X_a3,
        }
        fold_cands_val = {}
        for mname, Xmat in tab_map.items():
            res = fit_eval_tabular_outer(Xmat, y, subjects, sp, C=1.0)
            oof_probs[mname][te_m] = res["te_probs"]
            oof_preds[mname][te_m] = res["te_preds"]
            fold_val_ba[mname].append(res["val_person_ba"])
            fold_val_brier[mname].append(res["val_person_brier"])
            if mname not in ("A_pure_quality_only", "A_quality_plus_disagree"):
                fold_cands_val[mname] = (res["val_person_ba"], -res["val_person_brier"])
            if save_models:
                joblib.dump({
                    "median": res["median"], "scaler": res["scaler"], "clf": res["clf"],
                    "threshold": res["threshold"], "heldout": heldout, "model": mname, "dataset": dataset_tag,
                }, MODELS_S3 / f"{dataset_tag}_{mname}_hold{heldout}.joblib")

        # A4 1D-CNN x 2 seeds: EXACT SAME 12-subject 3-fold inner OOF protocol as A1-A3 (zero epoch-max bias!)
        for seed in SEEDS:
            mname = f"A4_1dcnn_seed{seed}"
            a4_in_oof = np.zeros(N, dtype=np.float64)
            for iv in sp["inner_val_folds"]:
                itr_m = np.isin(subjects, iv["inner_train_subjects"])
                iva_m = np.isin(subjects, iv["inner_val_subjects"])
                mod_i, mn_i, sd_i, _ = train_a4_cnn_es(X_a4[itr_m], y[itr_m], subjects[itr_m], seed=seed)
                a4_in_oof[iva_m] = predict_a4(mod_i, X_a4[iva_m], mn_i, sd_i)
            thr, meets, vm = select_threshold_s9(y[rem_m], a4_in_oof[rem_m], subjects[rem_m])
            # Final refit on all 12 rem subjects (internal early stopping inside rem)
            mod_f, mn_f, sd_f, ep_f = train_a4_cnn_es(X_a4[rem_m], y[rem_m], subjects[rem_m], seed=seed)
            te_p = predict_a4(mod_f, X_a4[te_m], mn_f, sd_f)
            oof_probs[mname][te_m] = te_p
            oof_preds[mname][te_m] = (te_p >= thr).astype(int)
            fold_val_ba[mname].append(vm["person_ba"])
            fold_val_brier[mname].append(vm["person_brier"])
            fold_cands_val[mname] = (vm["person_ba"], -vm["person_brier"])
            if save_models:
                torch.save({
                    "state_dict": mod_f.state_dict(), "ch_mean": mn_f, "ch_std": sd_f,
                    "threshold": thr, "best_epoch": ep_f, "seed": seed, "heldout": heldout,
                }, MODELS_S3 / f"{dataset_tag}_{mname}_hold{heldout}.pt")

        # Record honest 12-subject OOF inner-val winner for this fold
        best_f = max(fold_cands_val.keys(), key=lambda k: fold_cands_val[k])
        fold_winner.append({"heldout": heldout, "inner_val_winner": best_f, "inner_val_pba": round(fold_cands_val[best_f][0], 4)})

    summary = {}
    per_person_rows = []
    print(f"\n================ S3 CAMERA RESULTS [{dataset_tag}] (N={N}, pos={int(y.sum())}) ================", flush=True)
    for m in models:
        s_res, pp = evaluate_outer_predictions(y, oof_probs[m], oof_preds[m], subjects)
        s_res["mean_inner_val_person_ba"] = round(float(np.mean(fold_val_ba[m])), 4)
        summary[m] = s_res
        for r in pp:
            per_person_rows.append({"dataset": dataset_tag, "model": m, **r})
        print(
            f"  {m:22s} | val_pBA={s_res['mean_inner_val_person_ba']:.4f} | OUT person_BA={s_res['person_ba']:.4f} "
            f"(rec={s_res['person_recall']:.4f}, fpr={s_res['person_fpr']:.4f}, brier={s_res['person_brier']:.4f}, AUC={s_res['pooled_auc']:.4f})",
            flush=True
        )

    # Select Camera_A strictly by mean inner validation person_BA (among real camera models A1, A2, A3, A4 mean)
    cand_scores = {
        "A1_ear_pfld_lr": summary["A1_ear_pfld_lr"]["mean_inner_val_person_ba"],
        "A2_eye_prob_lr": summary["A2_eye_prob_lr"]["mean_inner_val_person_ba"],
        "A3_temporal_split_lr": summary["A3_temporal_split_lr"]["mean_inner_val_person_ba"],
        "A4_1dcnn_mean2seeds": 0.5 * (summary["A4_1dcnn_seed11"]["mean_inner_val_person_ba"] + summary["A4_1dcnn_seed29"]["mean_inner_val_person_ba"]),
    }
    selected_camera_a = max(cand_scores.keys(), key=lambda k: cand_scores[k])

    # Stratified diagnostics on selected Camera_A (15fps vs 30fps, KSS, RT buckets)
    ref_m = "A4_1dcnn_seed11" if selected_camera_a == "A4_1dcnn_mean2seeds" else selected_camera_a
    fps_arr = np.array([int(round(float(r["nominal_fps"]))) for r in rows_meta])
    kss_arr = np.array([int(r["kss_session_raw"]) for r in rows_meta])
    rt_arr = np.array([float(r["local_rt_s"]) for r in rows_meta])

    fps_strat = {}
    for fv in (15, 30):
        fm = fps_arr == fv
        if fm.sum() > 0 and len(np.unique(y[fm])) == 2:
            fps_strat[f"{fv}fps"] = {
                "n": int(fm.sum()), "n_pos": int(y[fm].sum()),
                "pooled_ba": round(float(balanced_accuracy_score(y[fm], oof_preds[ref_m][fm])), 4),
                "pooled_auc": round(float(roc_auc_score(y[fm], oof_probs[ref_m][fm])), 4),
                "pooled_brier": round(float(np.mean((oof_probs[ref_m][fm] - y[fm]) ** 2)), 4),
            }

    rt_buckets = {}
    for lo, hi in [(0.0, 0.35), (0.35, 0.45), (0.45, 0.50), (0.50, 0.65), (0.65, 1.00), (1.00, 99.0)]:
        bm = (rt_arr >= lo) & (rt_arr < hi)
        if bm.sum() > 0:
            rt_buckets[f"[{lo:.2f},{hi:.2f})s"] = {
                "n": int(bm.sum()),
                "mean_prob": round(float(oof_probs[ref_m][bm].mean()), 4),
                "pred_pos_rate": round(float(oof_preds[ref_m][bm].mean()), 4),
            }

    # Auxiliary KSS session-level correlation (Plan Section 3.3 & 10 — NEVER replaces primary conclusion!)
    by_sess = defaultdict(list)
    sess_kss = {}
    for i, r in enumerate(rows_meta):
        by_sess[r["key"]].append(float(oof_probs[ref_m][i]))
        sess_kss[r["key"]] = int(r["kss_session_raw"])
    s_keys = sorted(by_sess.keys())
    s_probs = np.array([np.mean(by_sess[k]) for k in s_keys])
    s_kss_vals = np.array([sess_kss[k] for k in s_keys], dtype=float)
    from scipy.stats import spearmanr
    rho, pval = spearmanr(s_kss_vals, s_probs)
    aux_kss = {
        "n_sessions": len(s_keys),
        "spearman_rho_session_mean_prob_vs_KSS": round(float(rho), 4),
        "spearman_p_value": round(float(pval), 6),
        "sessions": [{"key": k, "kss": int(sess_kss[k]), "mean_pred_lapse_prob": round(float(np.mean(by_sess[k])), 4)} for k in s_keys],
    }

    return {
        "dataset": dataset_tag,
        "n_samples": N,
        "n_pos": int(y.sum()),
        "selected_camera_a_by_inner_val": selected_camera_a,
        "inner_val_scores": cand_scores,
        "fold_winners": fold_winner,
        "summary": summary,
        "fps_stratified": fps_strat,
        "rt_bucket_behavior": rt_buckets,
        "auxiliary_kss_session_crosscheck": aux_kss,
    }, oof_probs, oof_preds, per_person_rows


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    with (OUT / "label_manifest.csv").open(encoding="utf-8-sig", newline="") as fh:
        manifest = list(csv.DictReader(fh))
    splits = json.loads((OUT / "split_manifest.json").read_text(encoding="utf-8"))["outer_folds"]

    # Load all extracted S2 DEV eye traces into memory (~33 small npz files)
    traces = {}
    for p in sorted(TRACES_DIR.glob("*.npz")):
        key = p.stem
        subj = int(key.split("-")[0])
        assert subj != 1, "Person 1 trace MUST NOT exist during S3!"
        d = np.load(p)
        traces[key] = {k: d[k] for k in d.files}
    print(f"Loaded {len(traces)} DEV S2 eye traces.", flush=True)

    # Extract camera features for ALL 3,093 DEV stimuli & build complete exclusion_report.csv
    excl_rows = []
    excl_counts = Counter()

    cam_all_meta, cam_all_q, cam_all_a1, cam_all_a2, cam_all_a3, cam_all_a4 = [], [], [], [], [], []
    joint_meta, joint_q, joint_a1, joint_a2, joint_a3, joint_a4 = [], [], [], [], [], []

    for r in manifest:
        key = r["key"]
        subj = int(r["subject"])
        y_cls = int(r["y_pvt_lapse500"])
        stim_s = float(r["stim_s"])
        s0_st = r["s0_status"]

        if stim_s < 30.0:
            reason = "excluded_lt_30s_history"
            excl_counts[(reason, y_cls)] += 1
            excl_rows.append({"sample_id": r["sample_id"], "subject": subj, "key": key, "y": y_cls, "eye_cov_30s": "", "sync_ok": r["sync_verified"], "final_status": reason})
            continue

        feats = extract_window_camera_features(traces[key], stim_s)
        eye_cov = feats["cov_30s"] if feats is not None else 0.0

        if feats is None or eye_cov < 0.80:
            reason = "excluded_eye_coverage_lt_80pct"
            excl_counts[(reason, y_cls)] += 1
            excl_rows.append({"sample_id": r["sample_id"], "subject": subj, "key": key, "y": y_cls, "eye_cov_30s": round(eye_cov, 4), "sync_ok": r["sync_verified"], "final_status": reason})
            continue

        # Eligible for Camera-only wide set!
        r_ext = {**r, "eye_cov_30s": round(eye_cov, 4)}
        cam_all_meta.append(r_ext)
        cam_all_q.append(feats["f_qual"])
        cam_all_a1.append(feats["f_a1"])
        cam_all_a2.append(feats["f_a2"])
        cam_all_a3.append(feats["f_a3"])
        cam_all_a4.append(feats["seq_a4"])

        if r["eligible_joint_s0"] == "True":
            reason = "included_camera_and_eeg_joint"
            joint_meta.append(r_ext)
            joint_q.append(feats["f_qual"])
            joint_a1.append(feats["f_a1"])
            joint_a2.append(feats["f_a2"])
            joint_a3.append(feats["f_a3"])
            joint_a4.append(feats["seq_a4"])
        else:
            reason = f"camera_only_{s0_st}"

        excl_counts[(reason, y_cls)] += 1
        excl_rows.append({"sample_id": r["sample_id"], "subject": subj, "key": key, "y": y_cls, "eye_cov_30s": round(eye_cov, 4), "sync_ok": r["sync_verified"], "final_status": reason})

    with (OUT / "exclusion_report.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(excl_rows[0].keys()))
        w.writeheader()
        w.writerows(excl_rows)

    print("Exclusion breakdown by (status, class):", {f"{k[0]}_c{k[1]}": v for k, v in sorted(excl_counts.items())}, flush=True)
    print(f"Eligible counts: camera_all={len(cam_all_meta)}, joint_cam_eeg={len(joint_meta)}", flush=True)

    # Save versioned feature arrays for S4/S5/S6 reproducibility
    np.savez_compressed(
        S3_DIR / "camera_features_joint_dev.npz",
        sample_ids=np.array([r["sample_id"] for r in joint_meta]),
        subjects=np.array([int(r["subject"]) for r in joint_meta], dtype=np.int64),
        keys=np.array([r["key"] for r in joint_meta]),
        y=np.array([int(r["y_pvt_lapse500"]) for r in joint_meta], dtype=np.int64),
        X_qual=np.stack(joint_q),
        X_a1=np.stack(joint_a1),
        X_a2=np.stack(joint_a2),
        X_a3=np.stack(joint_a3),
        X_a4=np.stack(joint_a4),
    )

    # 1. Run S3 on PAIRED Camera-EEG intersection set (primary for S4/S5 fair comparison)
    res_joint, probs_j, preds_j, pp_j = run_camera_suite(
        "paired_cam_eeg", joint_meta,
        np.stack(joint_q), np.stack(joint_a1), np.stack(joint_a2), np.stack(joint_a3), np.stack(joint_a4),
        splits, save_models=True,
    )

    # 2. Run S3 on FULL eligible Camera-only set (reported separately per Plan Section 6.1 & 9.3!)
    res_all, probs_a, preds_a, pp_a = run_camera_suite(
        "camera_all_eligible", cam_all_meta,
        np.stack(cam_all_q), np.stack(cam_all_a1), np.stack(cam_all_a2), np.stack(cam_all_a3), np.stack(cam_all_a4),
        splits, save_models=False,
    )

    # Save predictions CSV for paired set
    pred_rows = []
    for i, r in enumerate(joint_meta):
        row = {
            "sample_id": r["sample_id"], "subject": int(r["subject"]), "key": r["key"],
            "stim_s": r["stim_s"], "local_rt_s": r["local_rt_s"], "y_pvt_lapse500": int(r["y_pvt_lapse500"]),
            "kss_session_raw": int(r["kss_session_raw"]), "nominal_fps": r["nominal_fps"], "eye_cov_30s": r["eye_cov_30s"],
        }
        for m in probs_j:
            row[f"prob_{m}"] = round(float(probs_j[m][i]), 6)
            row[f"pred_{m}"] = int(preds_j[m][i])
        pred_rows.append(row)
    with (S3_DIR / "camera_paired_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)

    with (S3_DIR / "camera_metrics_by_person.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pp_j[0].keys()))
        w.writeheader()
        w.writerows(pp_j + pp_a)

    out_json = {
        "feature_names": {
            "A_quality": A_QUAL_NAMES, "A1_ear_pfld": A1_EAR_NAMES,
            "A2_eye_prob": A2_EYE_NAMES, "A3_temporal_split": A3_TEMP_NAMES, "A4_seq_channels": A4_SEQ_CHANNELS,
        },
        "exclusion_counts": {f"{k[0]}_c{k[1]}": v for k, v in sorted(excl_counts.items())},
        "paired_cam_eeg": res_joint,
        "camera_all_eligible": res_all,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (S3_DIR / "camera_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nS3 COMPLETE in {out_json['elapsed_s']}s! Selected Camera_A (paired) = {res_joint['selected_camera_a_by_inner_val']}", flush=True)


if __name__ == "__main__":
    main()
