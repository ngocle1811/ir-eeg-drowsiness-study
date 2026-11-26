"""P2: Full Camera Benchmark Suite (A_prior, A_pure_quality_only, A0_run01_eye, A1_eye_kin_lr,
A2_fullface_late_fusion, A3_fullface_hgb, A4_fullface_tcn_gru = A_net, and inner-selected A_best).
Covers:
  - Primary: M1a-assess Mode 0 & Mode 1 on paired 244 synced minutes (+ wide camera-only 273 minutes)
  - Secondary: M1a-forecast (251 mins), M1b-KSS (24 sessions, 18x30s segments), M2a-original (2,502 stimuli) & M2a-mode-compare (2,225 stimuli)
  - Subsets & Stress Tests: Eyes-open subset (last5_closed=0), 30% temporal camera loss (seeds [101, 202, 303])
  - Technical M2b-eye/head alarm rates per hour (explicitly marked NOT_HUMAN_EVALUATED due to missing human labels)
Strictly DEV subjects 2..14 ONLY (Person 1 blocked by p0_data_guard).
"""
import concurrent.futures
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from p0_data_guard import DEV_SUBJECTS, OUT_DIR, RUN01_DIR, assert_key_allowed
from p2_camera_features import (
    compute_mode1_camera_anchor,
    extract_30s_fullface_features,
    extract_minute_fullface_features,
    verify_feature_causality,
)
from p2_camera_models import (
    SEEDS_V2,
    fit_eval_anet_outer_fold,
    predict_anet,
    self_test_anet_invariance,
)
from p2_metrics_and_utils import (
    apply_camera_30pct_loss_mask,
    compute_all_metrics,
    compute_person_class_weights,
    multi_seed_paired_bootstrap_ci,
    select_threshold_v2,
)

sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import decode_eye_events_s2  # noqa: E402

P1_TRACES = OUT_DIR / "p1_fullface" / "traces"
P2_DIR = OUT_DIR / "p2_camera"
P2_MODELS = P2_DIR / "models"
P2_MODELS.mkdir(parents=True, exist_ok=True)

ANET_CONFIGS = {
    "cfg0_d15_wd1e3": {"dropout": 0.15, "wd": 1e-3, "lr": 1.5e-3, "batch_size": 32, "lambda_reg": 0.25},
    "cfg1_d30_wd5e3": {"dropout": 0.30, "wd": 5e-3, "lr": 1.0e-3, "batch_size": 32, "lambda_reg": 0.25},
}


def impute_scale_fit(X: np.ndarray):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med[None, :])
    sc = StandardScaler().fit(Xi)
    return med, sc, sc.transform(Xi)


def impute_scale_apply(X: np.ndarray, med: np.ndarray, sc: StandardScaler):
    Xi = np.where(np.isfinite(X), X, med[None, :])
    return sc.transform(Xi)


def fit_eval_logistic_outer(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, sp: dict, C: float = 1.0):
    heldout = sp["heldout_subject"]
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout

    inner_p = np.zeros(len(y), dtype=np.float64)
    for iv in sp["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        if len(np.unique(y[itr_m])) < 2:
            inner_p[iva_m] = float(y[itr_m].mean())
            continue
        med, sc, Xtr = impute_scale_fit(X[itr_m])
        w = compute_person_class_weights(y[itr_m], subjects[itr_m])
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
        clf.fit(Xtr, y[itr_m], sample_weight=w)
        inner_p[iva_m] = clf.predict_proba(impute_scale_apply(X[iva_m], med, sc))[:, 1]

    thr, inner_m = select_threshold_v2(y[rem_m], inner_p[rem_m], subjects[rem_m])
    med_f, sc_f, Xrem = impute_scale_fit(X[rem_m])
    w_f = compute_person_class_weights(y[rem_m], subjects[rem_m])
    clf_f = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
    clf_f.fit(Xrem, y[rem_m], sample_weight=w_f)
    te_p = clf_f.predict_proba(impute_scale_apply(X[te_m], med_f, sc_f))[:, 1]
    return {
        "te_probs": te_p,
        "te_preds": (te_p >= thr).astype(int),
        "threshold": thr,
        "inner_oof_probs": inner_p[rem_m],
        "inner_metrics": {k: v for k, v in inner_m.items() if k != "per_person"},
        "bundle": {"med": med_f, "sc": sc_f, "clf": clf_f, "threshold": thr},
    }


def fit_eval_late_fusion_outer(stream_mats: dict, y: np.ndarray, subjects: np.ndarray, sp: dict):
    """A2_fullface_late_fusion: Fit per-stream logistic models strictly inside inner folds;
    meta-fuser trains ONLY on inner OOF stream predictions (zero leakage!).
    """
    heldout = sp["heldout_subject"]
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout
    snames = list(stream_mats.keys())
    K = len(snames)

    # Step 1: Inner OOF probability matrix [N, K] on rem_m
    inner_stream_p = np.zeros((len(y), K), dtype=np.float64)
    for k_i, sn in enumerate(snames):
        Xk = stream_mats[sn]
        for iv in sp["inner_val_folds"]:
            itr_m = np.isin(subjects, iv["inner_train_subjects"])
            iva_m = np.isin(subjects, iv["inner_val_subjects"])
            med, sc, Xtr = impute_scale_fit(Xk[itr_m])
            w = compute_person_class_weights(y[itr_m], subjects[itr_m])
            clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs", random_state=0)
            clf.fit(Xtr, y[itr_m], sample_weight=w)
            inner_stream_p[iva_m, k_i] = clf.predict_proba(impute_scale_apply(Xk[iva_m], med, sc))[:, 1]

    # Step 2: Fit nested inner OOF meta-fuser to get honest 12-subject inner OOF probabilities & threshold
    meta_inner_p = np.zeros(len(y), dtype=np.float64)
    for iv in sp["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        Ztr = np.log(np.clip(inner_stream_p[itr_m], 1e-4, 1 - 1e-4) / (1 - np.clip(inner_stream_p[itr_m], 1e-4, 1 - 1e-4)))
        Zva = np.log(np.clip(inner_stream_p[iva_m], 1e-4, 1 - 1e-4) / (1 - np.clip(inner_stream_p[iva_m], 1e-4, 1 - 1e-4)))
        w = compute_person_class_weights(y[itr_m], subjects[itr_m])
        meta = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs", random_state=0).fit(Ztr, y[itr_m], sample_weight=w)
        meta_inner_p[iva_m] = meta.predict_proba(Zva)[:, 1]

    thr, inner_m = select_threshold_v2(y[rem_m], meta_inner_p[rem_m], subjects[rem_m])

    # Step 3: Fit final meta-fuser on 12-subject inner OOF logits, and final stream models on all 12 rem subjects
    Zrem = np.log(np.clip(inner_stream_p[rem_m], 1e-4, 1 - 1e-4) / (1 - np.clip(inner_stream_p[rem_m], 1e-4, 1 - 1e-4)))
    w_rem = compute_person_class_weights(y[rem_m], subjects[rem_m])
    meta_f = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs", random_state=0).fit(Zrem, y[rem_m], sample_weight=w_rem)

    te_stream_p = np.zeros((int(te_m.sum()), K), dtype=np.float64)
    stream_bundles = {}
    for k_i, sn in enumerate(snames):
        Xk = stream_mats[sn]
        med_f, sc_f, Xrem = impute_scale_fit(Xk[rem_m])
        clf_f = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs", random_state=0).fit(Xrem, y[rem_m], sample_weight=w_rem)
        te_stream_p[:, k_i] = clf_f.predict_proba(impute_scale_apply(Xk[te_m], med_f, sc_f))[:, 1]
        stream_bundles[sn] = {"med": med_f, "sc": sc_f, "clf": clf_f}

    Zte = np.log(np.clip(te_stream_p, 1e-4, 1 - 1e-4) / (1 - np.clip(te_stream_p, 1e-4, 1 - 1e-4)))
    te_p = meta_f.predict_proba(Zte)[:, 1]
    return {
        "te_probs": te_p,
        "te_preds": (te_p >= thr).astype(int),
        "threshold": thr,
        "inner_oof_probs": meta_inner_p[rem_m],
        "inner_metrics": {k: v for k, v in inner_m.items() if k != "per_person"},
        "bundle": {"streams": stream_bundles, "meta": meta_f, "snames": snames, "threshold": thr},
    }


def fit_eval_hgb_outer(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, sp: dict, seed: int = 11):
    """A3_fullface_hgb: Shallow HistGradientBoosting (max_depth=3, min_samples_leaf=30);
    selects between 2 locked regularization configs (l2=0.1 vs l2=2.0) strictly by inner OOF AUC.
    """
    heldout = sp["heldout_subject"]
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout

    cfgs = [
        {"name": "l2_0p1", "max_depth": 3, "min_samples_leaf": 30, "l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 120},
        {"name": "l2_2p0", "max_depth": 3, "min_samples_leaf": 30, "l2_regularization": 2.0, "learning_rate": 0.05, "max_iter": 120},
    ]
    best_cfg = None
    best_auc = -1.0
    best_inner_p = None
    best_thr = 0.5
    best_inner_m = None

    for cfg in cfgs:
        inner_p = np.zeros(len(y), dtype=np.float64)
        for iv in sp["inner_val_folds"]:
            itr_m = np.isin(subjects, iv["inner_train_subjects"])
            iva_m = np.isin(subjects, iv["inner_val_subjects"])
            w = compute_person_class_weights(y[itr_m], subjects[itr_m])
            clf = HistGradientBoostingClassifier(
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                l2_regularization=cfg["l2_regularization"],
                learning_rate=cfg["learning_rate"],
                max_iter=cfg["max_iter"],
                random_state=seed,
            )
            clf.fit(X[itr_m], y[itr_m], sample_weight=w)
            inner_p[iva_m] = clf.predict_proba(X[iva_m])[:, 1]
        auc_in = float(roc_auc_score(y[rem_m], inner_p[rem_m]))
        if auc_in > best_auc:
            best_auc = auc_in
            best_cfg = cfg
            best_inner_p = inner_p[rem_m].copy()
            best_thr, best_inner_m = select_threshold_v2(y[rem_m], best_inner_p, subjects[rem_m])

    w_f = compute_person_class_weights(y[rem_m], subjects[rem_m])
    clf_f = HistGradientBoostingClassifier(
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        l2_regularization=best_cfg["l2_regularization"],
        learning_rate=best_cfg["learning_rate"],
        max_iter=best_cfg["max_iter"],
        random_state=seed,
    )
    clf_f.fit(X[rem_m], y[rem_m], sample_weight=w_f)
    te_p = clf_f.predict_proba(X[te_m])[:, 1]
    return {
        "te_probs": te_p,
        "te_preds": (te_p >= best_thr).astype(int),
        "threshold": best_thr,
        "chosen_cfg": best_cfg["name"],
        "inner_oof_probs": best_inner_p,
        "inner_metrics": {k: v for k, v in best_inner_m.items() if k != "per_person"},
        "bundle": {"clf": clf_f, "threshold": best_thr, "cfg": best_cfg},
    }


def _anet_fold_worker(args):
    """Parallel worker for one (outer_fold, seed, cfg_name) of A4_fullface_tcn_gru."""
    torch.set_num_threads(2)
    X, y, subjects, reg_y, sp, seed, cfg_name, cfg, seg_mask, max_ep = args
    res = fit_eval_anet_outer_fold(
        X=X, y=y, subjects=subjects, split_entry=sp, seed=seed, cfg=cfg,
        reg_y=reg_y, seg_mask=seg_mask, min_epoch=5, max_epochs=max_ep,
    )
    return {
        "outer_fold": sp["outer_fold"],
        "heldout": sp["heldout_subject"],
        "seed": seed,
        "cfg_name": cfg_name,
        "best_epoch": res["best_epoch"],
        "inner_oof_bce": res["inner_oof_bce"],
        "inner_oof_probs": res["inner_oof_probs"],
        "inner_metrics": res["inner_metrics"],
        "threshold": res["threshold"],
        "te_probs": res["te_probs"],
        "te_preds": res["te_preds"],
        "state_dict": {k: v.detach().cpu() for k, v in res["model"].state_dict().items()},
        "mean": res["mean"],
        "std": res["std"],
    }


def build_task_dataset(traces: dict, anchors: dict, df_sub: pd.DataFrame, task_name: str, mode: int) -> dict:
    """Build feature arrays aligned row-by-row with df_sub."""
    N = len(df_sub)
    qual_l, a0_l, a1_l, mouth_l, head_l, pup_l, seq_l = [], [], [], [], [], [], []
    seg_mask_l = []

    for _, r in df_sub.iterrows():
        key = r["key"]
        tr = traces[key]
        anc = anchors[key] if mode == 1 else None
        if task_name == "M1a_assess":
            ft = extract_minute_fullface_features(tr, float(r["input_start_s"]), float(r["input_end_s"]), anchor=anc)
            assert ft is not None, f"Unexpected None features for {r['sample_id']}"
            qual_l.append(ft["f_qual_pure"])
            a0_l.append(ft["f_a0_eye"])
            a1_l.append(ft["f_eye_kin"])
            mouth_l.append(ft["f_mouth"])
            head_l.append(ft["f_head"])
            pup_l.append(ft["f_pupil"])
            seq_l.append(ft["seq_2x15x28"])  # [2, 15, 28]
            seg_mask_l.append(np.ones(2, dtype=np.float32))
        elif task_name in ("M1a_forecast", "M2a_PVT"):
            ft = extract_30s_fullface_features(tr, float(r["input_start_s"]), float(r["input_end_s"]), anchor=anc)
            assert ft is not None, f"Unexpected None features for {r['sample_id']}"
            qual_l.append(ft["f_qual_pure"])
            a0_l.append(ft["f_a0_eye"])
            a1_l.append(ft["f_eye_kin"])
            mouth_l.append(ft["f_mouth"])
            head_l.append(ft["f_head"])
            pup_l.append(ft["f_pupil"])
            seq_l.append(ft["seq_28"][None, :, :])  # [1, 15, 28]
            seg_mask_l.append(np.ones(1, dtype=np.float32))
        elif task_name == "M1b_KSS":
            # 18 non-overlapping 30s segments in [60, 600)
            s_seq = np.full((18, 15, 28), np.nan, dtype=np.float32)
            s_msk = np.zeros(18, dtype=np.float32)
            q_s, a0_s, a1_s, mo_s, hd_s, pu_s = [], [], [], [], [], []
            for si, s0 in enumerate(range(60, 600, 30)):
                ft = extract_30s_fullface_features(tr, float(s0), float(s0 + 30), anchor=anc)
                if ft is not None and ft["cov_30s"] >= 0.80:
                    s_seq[si] = ft["seq_28"]
                    s_msk[si] = 1.0
                    q_s.append(ft["f_qual_pure"])
                    a0_s.append(ft["f_a0_eye"])
                    a1_s.append(ft["f_eye_kin"])
                    mo_s.append(ft["f_mouth"])
                    hd_s.append(ft["f_head"])
                    pu_s.append(ft["f_pupil"])
            with np.errstate(all="ignore"):
                qual_l.append(np.nanmean(np.stack(q_s), axis=0).astype(np.float32))
                a0_l.append(np.nanmean(np.stack(a0_s), axis=0).astype(np.float32))
                a1_l.append(np.nanmean(np.stack(a1_s), axis=0).astype(np.float32))
                mouth_l.append(np.nanmean(np.stack(mo_s), axis=0).astype(np.float32))
                head_l.append(np.nanmean(np.stack(hd_s), axis=0).astype(np.float32))
                pup_l.append(np.nanmean(np.stack(pu_s), axis=0).astype(np.float32))
            seq_l.append(s_seq)
            seg_mask_l.append(s_msk)

    y = df_sub["y"].to_numpy(dtype=np.int64)
    subjects = df_sub["subject"].to_numpy(dtype=np.int64)
    reg_y = pd.to_numeric(df_sub["mean_inv_rt"], errors="coerce").to_numpy(dtype=np.float64)
    eyes_open = df_sub["is_eyes_open_last5"].astype(bool).to_numpy()
    return {
        "sample_ids": df_sub["sample_id"].to_numpy(),
        "keys": df_sub["key"].to_numpy(),
        "subjects": subjects,
        "y": y,
        "reg_y": reg_y,
        "eyes_open": eyes_open,
        "X_qual": np.stack(qual_l),
        "X_a0": np.stack(a0_l),
        "X_a1": np.stack(a1_l),
        "X_mouth": np.stack(mouth_l),
        "X_head": np.stack(head_l),
        "X_pupil": np.stack(pup_l),
        "X_full_core": np.concatenate([np.stack(a1_l), np.stack(mouth_l), np.stack(head_l)], axis=1),
        "X_full_plus_pup": np.concatenate([np.stack(a1_l), np.stack(mouth_l), np.stack(head_l), np.stack(pup_l)], axis=1),
        "X_seq_28": np.stack(seq_l),
        "seg_mask": np.stack(seg_mask_l),
    }


def run_tabular_and_neural_suite(
    ds: dict,
    splits: list,
    tag: str,
    run_neural: bool = True,
    save_m1a_models: bool = False,
    max_epochs: int = 35,
) -> dict:
    """Run all P2 camera models on dataset ds with strict 13-fold LOPO & inner selection."""
    y = ds["y"]
    subjects = ds["subjects"]
    N = len(y)
    oof_probs = {}
    oof_preds = {}
    inner_oof_store = {}  # model -> dict[heldout_sub -> inner_oof_probs]
    saved_bundles = defaultdict(dict)
    inner_val_aucs = defaultdict(list)

    # 1) A_prior
    p_pr, pr_pr = np.zeros(N), np.zeros(N, dtype=int)
    for sp in splits:
        te_m = subjects == sp["heldout_subject"]
        rem_m = np.isin(subjects, sp["dev_pool_subjects"])
        if not te_m.any():
            continue
        pi = float(y[rem_m].mean())
        p_pr[te_m] = pi
        pr_pr[te_m] = int(pi >= 0.5)
    oof_probs["A_prior"] = p_pr
    oof_preds["A_prior"] = pr_pr

    # 2) Deterministic linear & late fusion models
    lin_specs = {
        "A_pure_quality_only": ("lr", ds["X_qual"], 1.0),
        "A0_run01_eye": ("lr", ds["X_a0"], 1.0),
        "A1_eye_kin_lr": ("lr", ds["X_a1"], 0.5),
        "A2_fullface_late_fusion": ("fusion", {"eye": ds["X_a1"], "mouth": ds["X_mouth"], "head": ds["X_head"]}, None),
        "A2_fullface_late_fusion_plus_pupil64": ("fusion", {"eye": ds["X_a1"], "mouth": ds["X_mouth"], "head": ds["X_head"], "pupil": ds["X_pupil"]}, None),
    }

    for mname, (kind, Xobj, Cval) in lin_specs.items():
        p_out = np.zeros(N, dtype=np.float64)
        pr_out = np.zeros(N, dtype=int)
        in_map = {}
        for sp in splits:
            ho = sp["heldout_subject"]
            te_m = subjects == ho
            if not te_m.any():
                continue
            if kind == "lr":
                res = fit_eval_logistic_outer(Xobj, y, subjects, sp, C=Cval)
            else:
                res = fit_eval_late_fusion_outer(Xobj, y, subjects, sp)
            p_out[te_m] = res["te_probs"]
            pr_out[te_m] = res["te_preds"]
            in_map[ho] = res["inner_oof_probs"]
            inner_val_aucs[mname].append(res["inner_metrics"]["pooled_auc"] or 0.5)
            if save_m1a_models:
                saved_bundles[mname][ho] = res["bundle"]
        oof_probs[mname] = p_out
        oof_preds[mname] = pr_out
        inner_oof_store[mname] = in_map

    # 3) A3_fullface_hgb (3 seeds [11, 29, 47])
    for seed in SEEDS_V2:
        mname = f"A3_fullface_hgb_s{seed}"
        p_out = np.zeros(N, dtype=np.float64)
        pr_out = np.zeros(N, dtype=int)
        in_map = {}
        for sp in splits:
            ho = sp["heldout_subject"]
            te_m = subjects == ho
            if not te_m.any():
                continue
            res = fit_eval_hgb_outer(ds["X_full_core"], y, subjects, sp, seed=seed)
            p_out[te_m] = res["te_probs"]
            pr_out[te_m] = res["te_preds"]
            in_map[ho] = res["inner_oof_probs"]
            inner_val_aucs[mname].append(res["inner_metrics"]["pooled_auc"] or 0.5)
            if save_m1a_models:
                saved_bundles[mname][ho] = res["bundle"]
        oof_probs[mname] = p_out
        oof_preds[mname] = pr_out
        inner_oof_store[mname] = in_map

    # 4) A4_fullface_tcn_gru (A_net): 2 locked configs (24 core ch) + 1 pupil64 variant (28 ch), parallelized across folds/seeds!
    anet_selected_cfg_by_fold = {}
    if run_neural:
        X_core = ds["X_seq_28"][:, :, :, :24]
        X_pup = ds["X_seq_28"]
        reg_y = ds["reg_y"] if np.isfinite(ds["reg_y"]).sum() >= 10 else None
        seg_mask = ds["seg_mask"] if ds["X_seq_28"].shape[1] > 2 else None

        jobs = []
        active_splits = [sp for sp in splits if (subjects == sp["heldout_subject"]).any()]
        for sp in active_splits:
            for seed in SEEDS_V2:
                for cfg_name, cfg in ANET_CONFIGS.items():
                    jobs.append((X_core, y, subjects, reg_y, sp, seed, cfg_name, cfg, seg_mask, max_epochs))
                # Plus locked single pupil64 ablation on cfg0
                jobs.append((X_pup, y, subjects, reg_y, sp, seed, "plus_pupil64_cfg0", ANET_CONFIGS["cfg0_d15_wd1e3"], seg_mask, max_epochs))

        print(f"  [{tag}] Running {len(jobs)} A4_fullface_tcn_gru outer fits (6 parallel workers)...", flush=True)
        t_nn = time.perf_counter()
        raw_nn = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_anet_fold_worker, jobs):
                raw_nn[(res["heldout"], res["seed"], res["cfg_name"])] = res
        print(f"  [{tag}] A4 neural suite finished in {time.perf_counter() - t_nn:.1f}s.", flush=True)

        # Assemble individual variants & inner-selected A_net (strictly choosing between cfg0 & cfg1 per outer fold on inner OOF!)
        for vname in ("cfg0_d15_wd1e3", "cfg1_d30_wd5e3", "plus_pupil64_cfg0"):
            for seed in SEEDS_V2:
                mname = f"A4_tcn_gru_{vname}_s{seed}"
                p_out = np.zeros(N, dtype=np.float64)
                pr_out = np.zeros(N, dtype=int)
                in_map = {}
                for sp in active_splits:
                    ho = sp["heldout_subject"]
                    te_m = subjects == ho
                    r = raw_nn[(ho, seed, vname)]
                    p_out[te_m] = r["te_probs"]
                    pr_out[te_m] = r["te_preds"]
                    in_map[ho] = r["inner_oof_probs"]
                    inner_val_aucs[mname].append(r["inner_metrics"]["pooled_auc"] or 0.5)
                oof_probs[mname] = p_out
                oof_preds[mname] = pr_out
                inner_oof_store[mname] = in_map

        # Locked A_net procedure: in each outer fold, pick best config (cfg0 vs cfg1) by mean-3-seed inner OOF AUC (NEVER touching heldout!)
        for seed in SEEDS_V2:
            oof_probs[f"A_net_s{seed}"] = np.zeros(N, dtype=np.float64)
            oof_preds[f"A_net_s{seed}"] = np.zeros(N, dtype=int)
            inner_oof_store[f"A_net_s{seed}"] = {}

        for sp in active_splits:
            ho = sp["heldout_subject"]
            te_m = subjects == ho
            cfg_in_scores = {}
            for cn in ANET_CONFIGS.keys():
                cfg_in_scores[cn] = float(np.mean([raw_nn[(ho, s, cn)]["inner_metrics"]["pooled_auc"] or 0.5 for s in SEEDS_V2]))
            best_cn = max(cfg_in_scores.keys(), key=lambda c: cfg_in_scores[c])
            anet_selected_cfg_by_fold[str(ho)] = {"chosen_cfg": best_cn, "inner_aucs": {k: round(v, 4) for k, v in cfg_in_scores.items()}}
            for seed in SEEDS_V2:
                r = raw_nn[(ho, seed, best_cn)]
                oof_probs[f"A_net_s{seed}"][te_m] = r["te_probs"]
                oof_preds[f"A_net_s{seed}"][te_m] = r["te_preds"]
                inner_oof_store[f"A_net_s{seed}"][ho] = r["inner_oof_probs"]
                if save_m1a_models:
                    saved_bundles[f"A_net_s{seed}"][ho] = {
                        "state_dict": r["state_dict"], "mean": r["mean"], "std": r["std"],
                        "threshold": r["threshold"], "best_epoch": r["best_epoch"], "cfg": ANET_CONFIGS[best_cn], "cfg_name": best_cn,
                    }

    # 5) A_best procedure (Plan v2.1 Section 5/P2): in EACH outer fold, select best camera candidate strictly by 12-subject inner OOF pooled AUC!
    # Candidates: A0_run01_eye, A1_eye_kin_lr, A2_fullface_late_fusion, A3_fullface_hgb (mean 3 seeds), and A_net (mean 3 seeds if run_neural)
    cand_families = ["A0_run01_eye", "A1_eye_kin_lr", "A2_fullface_late_fusion", "A3_fullface_hgb"]
    if run_neural:
        cand_families.append("A_net")

    abest_choices = {}
    for seed in SEEDS_V2:
        oof_probs[f"A_best_s{seed}"] = np.zeros(N, dtype=np.float64)
        oof_preds[f"A_best_s{seed}"] = np.zeros(N, dtype=int)
        inner_oof_store[f"A_best_s{seed}"] = {}

    for sp in splits:
        ho = sp["heldout_subject"]
        te_m = subjects == ho
        if not te_m.any():
            continue
        rem_m = np.isin(subjects, sp["dev_pool_subjects"])
        fam_scores = {}
        for fam in cand_families:
            if fam in ("A3_fullface_hgb", "A_net"):
                aucs_s = [float(roc_auc_score(y[rem_m], inner_oof_store[f"{fam}_s{s}"][ho])) for s in SEEDS_V2]
                fam_scores[fam] = float(np.mean(aucs_s))
            else:
                fam_scores[fam] = float(roc_auc_score(y[rem_m], inner_oof_store[fam][ho]))
        winner = max(fam_scores.keys(), key=lambda f: fam_scores[f])
        abest_choices[str(ho)] = {"winner": winner, "inner_aucs": {k: round(v, 4) for k, v in fam_scores.items()}}
        for seed in SEEDS_V2:
            src_name = f"{winner}_s{seed}" if winner in ("A3_fullface_hgb", "A_net") else winner
            oof_probs[f"A_best_s{seed}"][te_m] = oof_probs[src_name][te_m]
            oof_preds[f"A_best_s{seed}"][te_m] = oof_preds[src_name][te_m]
            inner_oof_store[f"A_best_s{seed}"][ho] = inner_oof_store[src_name][ho]

    # Summarize all metrics (outer OOF + eyes-open subset + mean-of-3-seeds for multi-seed families!)
    summary = {}
    eo_mask = ds["eyes_open"]
    for mname in oof_probs:
        m_full = compute_all_metrics(y, oof_probs[mname], oof_preds[mname], subjects)
        m_eo = compute_all_metrics(y[eo_mask], oof_probs[mname][eo_mask], oof_preds[mname][eo_mask], subjects[eo_mask]) if (eo_mask.sum() >= 10 and len(np.unique(y[eo_mask])) == 2) else None
        summary[mname] = {
            "full": {k: v for k, v in m_full.items() if k != "per_person"},
            "per_person": m_full["per_person"],
            "eyes_open": None if m_eo is None else {k: v for k, v in m_eo.items() if k != "per_person"},
        }

    # Add mean-of-3-seed aggregates (Plan v2.1 Section 3.4: report per-seed AND mean of 3 seeds!)
    multi_seed_fams = ["A3_fullface_hgb", "A_best"] + (["A_net", "A4_tcn_gru_cfg0_d15_wd1e3", "A4_tcn_gru_cfg1_d30_wd5e3", "A4_tcn_gru_plus_pupil64_cfg0"] if run_neural else [])
    mean3_summary = {}
    for fam in multi_seed_fams:
        keys_s = [f"{fam}_s{s}" for s in SEEDS_V2]
        agg = {}
        for metric_k in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "pooled_ba", "pooled_brier", "within_person_auc_mean"):
            vals = [summary[ks]["full"][metric_k] for ks in keys_s if summary[ks]["full"][metric_k] is not None]
            agg[metric_k] = round(float(np.mean(vals)), 4) if vals else None
            agg[f"{metric_k}_per_seed"] = [summary[ks]["full"][metric_k] for ks in keys_s]
        if summary[keys_s[0]]["eyes_open"] is not None:
            agg["eyes_open_pooled_auc"] = round(float(np.mean([summary[ks]["eyes_open"]["pooled_auc"] for ks in keys_s])), 4)
            agg["eyes_open_person_ba"] = round(float(np.mean([summary[ks]["eyes_open"]["person_ba"] for ks in keys_s])), 4)
        mean3_summary[fam] = agg

    # Paired bootstrap CIs vs A0_run01_eye
    boot_vs_a0 = {}
    p_a0 = [oof_probs["A0_run01_eye"]]
    pr_a0 = [oof_preds["A0_run01_eye"]]
    for fam in ["A1_eye_kin_lr", "A2_fullface_late_fusion", "A3_fullface_hgb", "A_best"] + (["A_net", "A4_tcn_gru_plus_pupil64_cfg0"] if run_neural else []):
        if fam in multi_seed_fams:
            pc = [oof_probs[f"{fam}_s{s}"] for s in SEEDS_V2]
            prc = [oof_preds[f"{fam}_s{s}"] for s in SEEDS_V2]
        else:
            pc = [oof_probs[fam]]
            prc = [oof_preds[fam]]
        boot_vs_a0[fam] = multi_seed_paired_bootstrap_ci(y, pc, prc, p_a0, pr_a0, subjects, n_boot=5000, seed=2026)

    if save_m1a_models:
        joblib.dump(saved_bundles, P2_MODELS / f"{tag}_bundles.joblib")

    return {
        "tag": tag,
        "n": N,
        "n_pos": int(y.sum()),
        "summary": summary,
        "mean3_summary": mean3_summary,
        "boot_vs_A0_run01_eye": boot_vs_a0,
        "anet_selected_cfg_by_fold": anet_selected_cfg_by_fold,
        "abest_choices_by_fold": abest_choices,
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "inner_oof_store": inner_oof_store,
        "saved_bundles": saved_bundles,
    }


def evaluate_camera_30pct_loss(traces: dict, df_m1a_j0: pd.DataFrame, splits: list, saved_bundles: dict) -> dict:
    """Plan v2.1 Section 3.5: 30% temporal camera loss stress test (seeds [101, 202, 303])
    applied to full session trace BEFORE windowing; re-extract features & evaluate locked Mode 0 models.
    Reports refusal rates (at strict cov>=0.80 and degraded cov>=0.50) AND served-set metrics.
    """
    from p2_camera_models import FullfaceTCNGRU

    y = df_m1a_j0["y"].to_numpy(dtype=np.int64)
    subjects = df_m1a_j0["subject"].to_numpy(dtype=np.int64)
    N = len(y)
    per_loss_seed = {}

    for lseed in (101, 202, 303):
        masked_traces = {k: apply_camera_30pct_loss_mask(tr, lseed) for k, tr in traces.items()}
        cov_mins = np.zeros(N, dtype=np.float64)
        X_a0 = np.full((N, 40), np.nan, dtype=np.float32)
        X_a1 = np.full((N, 64), np.nan, dtype=np.float32)
        X_full = np.full((N, 64 + 24 + 36), np.nan, dtype=np.float32)
        X_seq = np.full((N, 2, 15, 24), np.nan, dtype=np.float32)
        valid_any = np.zeros(N, dtype=bool)

        for i, (_, r) in enumerate(df_m1a_j0.iterrows()):
            ft = extract_minute_fullface_features(masked_traces[r["key"]], float(r["input_start_s"]), float(r["input_end_s"]), anchor=None)
            if ft is not None:
                cov_mins[i] = ft["cov_min"]
                X_a0[i] = ft["f_a0_eye"]
                X_a1[i] = ft["f_eye_kin"]
                X_full[i] = np.concatenate([ft["f_eye_kin"], ft["f_mouth"], ft["f_head"]])
                X_seq[i] = ft["seq_2x15x28"][:, :, :24]
                valid_any[i] = True

        served_80 = valid_any & (cov_mins >= 0.80)
        served_50 = valid_any & (cov_mins >= 0.50)

        # Score locked Mode 0 models on all valid_any minutes (evaluating strictly on served_50 & all valid_any)
        model_res = {}
        for mname in ("A0_run01_eye", "A1_eye_kin_lr", "A3_fullface_hgb_s11", "A3_fullface_hgb_s29", "A3_fullface_hgb_s47", "A_net_s11", "A_net_s29", "A_net_s47"):
            if mname not in saved_bundles:
                continue
            p_out = np.full(N, np.nan, dtype=np.float64)
            pr_out = np.full(N, -1, dtype=int)
            for sp in splits:
                ho = sp["heldout_subject"]
                te_m = (subjects == ho) & valid_any
                if not te_m.any():
                    continue
                b = saved_bundles[mname][ho]
                if mname in ("A0_run01_eye", "A1_eye_kin_lr"):
                    Xm = X_a0[te_m] if mname == "A0_run01_eye" else X_a1[te_m]
                    p = b["clf"].predict_proba(impute_scale_apply(Xm, b["med"], b["sc"]))[:, 1]
                elif mname.startswith("A3_fullface_hgb"):
                    p = b["clf"].predict_proba(X_full[te_m])[:, 1]
                else:
                    mod = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=b["cfg"]["dropout"], aux_dim=0)
                    mod.load_state_dict(b["state_dict"])
                    p = predict_anet(mod, X_seq[te_m], b["mean"], b["std"])
                p_out[te_m] = p
                pr_out[te_m] = (p >= b["threshold"]).astype(int)

            m_50 = compute_all_metrics(y[served_50], p_out[served_50], pr_out[served_50], subjects[served_50]) if (served_50.sum() >= 10 and len(np.unique(y[served_50])) == 2) else None
            m_all = compute_all_metrics(y[valid_any], p_out[valid_any], pr_out[valid_any], subjects[valid_any]) if (valid_any.sum() >= 10 and len(np.unique(y[valid_any])) == 2) else None
            model_res[mname] = {
                "served_cov50": None if m_50 is None else {k: v for k, v in m_50.items() if k != "per_person"},
                "all_extracted": None if m_all is None else {k: v for k, v in m_all.items() if k != "per_person"},
            }

        per_loss_seed[str(lseed)] = {
            "mean_cov_min_after_30pct_loss": round(float(cov_mins.mean()), 4),
            "refusal_rate_at_strict_80pct": round(float(1.0 - served_80.mean()), 4),
            "served_rate_at_strict_80pct": round(float(served_80.mean()), 4),
            "served_n_at_strict_80pct": int(served_80.sum()),
            "refusal_rate_at_degraded_50pct": round(float(1.0 - served_50.mean()), 4),
            "served_n_at_degraded_50pct": int(served_50.sum()),
            "all_extracted_n": int(valid_any.sum()),
            "models": model_res,
        }

    # Aggregate across 3 loss seeds [101, 202, 303]
    agg = {
        "mean_refusal_rate_strict_80pct": round(float(np.mean([per_loss_seed[str(s)]["refusal_rate_at_strict_80pct"] for s in (101, 202, 303)])), 4),
        "mean_served_rate_degraded_50pct": round(float(np.mean([1.0 - per_loss_seed[str(s)]["refusal_rate_at_degraded_50pct"] for s in (101, 202, 303)])), 4),
        "models_mean_auc_on_degraded_50pct": {},
    }
    for fam, mlist in [("A0_run01_eye", ["A0_run01_eye"]), ("A1_eye_kin_lr", ["A1_eye_kin_lr"]),
                       ("A3_fullface_hgb", ["A3_fullface_hgb_s11", "A3_fullface_hgb_s29", "A3_fullface_hgb_s47"]),
                       ("A_net", ["A_net_s11", "A_net_s29", "A_net_s47"])]:
        aucs = []
        bas = []
        for ls in ("101", "202", "303"):
            for mn in mlist:
                r = per_loss_seed[ls]["models"].get(mn, {}).get("served_cov50")
                if r and r["pooled_auc"] is not None:
                    aucs.append(r["pooled_auc"])
                    bas.append(r["person_ba"])
        agg["models_mean_auc_on_degraded_50pct"][fam] = {
            "pooled_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "person_ba": round(float(np.mean(bas)), 4) if bas else None,
        }
    return {"per_loss_seed": per_loss_seed, "aggregate_3_loss_seeds": agg}


def run_m2b_technical_alarms(traces: dict, kss_map: dict) -> dict:
    """Plan v2.1 Section 5/P2 M2b-eye/head:
    Compute long eye closure (>=1.2s, 0.60/0.40 hysteresis, gap_limit=2.5*d) and head-nod technical alarm rates/hour
    across all 33 DEV sessions (including KSS<=3 alert sessions).
    Explicitly marked NOT_HUMAN_EVALUATED (human labels pending).
    """
    rows = []
    for key, tr in sorted(traces.items()):
        t = tr["source_s"]
        dur_h = float(t[-1] - t[0]) / 3600.0
        st = tr["status_code"]
        valid = st == 0
        pp = np.where(valid, tr["p_closed_pair"], np.nan)
        dt = float(np.median(np.diff(t)))
        ev = decode_eye_events_s2(t, pp, valid, nominal_dt_s=dt, hi_thr=0.60, lo_thr=0.40, long_s=1.20)
        n_long_eye = int(ev["n_events_long_obs"])

        # Head nod observable rule (strictly causal): head_y_norm exceeds past-60s median by >= 0.25*IOD for >= 1.0s
        hy = np.where(valid, tr["head_y_norm"], np.nan)
        n_nods = 0
        in_nod = False
        nod_start_t = 0.0
        # Compute causal past-60s rolling median every ~1s for efficiency
        win_n = int(round(60.0 / max(dt, 1e-3)))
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

        kss = int(kss_map[key])
        rows.append({
            "key": key,
            "subject": int(key.split("-")[0]),
            "kss_raw": kss,
            "duration_min": round(dur_h * 60.0, 2),
            "n_long_eye_ge1p2s": n_long_eye,
            "eye_alarms_per_hour": round(n_long_eye / max(dur_h, 1e-6), 2),
            "n_head_nod_ge1p0s": n_nods,
            "head_nod_alarms_per_hour": round(n_nods / max(dur_h, 1e-6), 2),
        })

    with (P2_DIR / "m2b_technical_alarms.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    df_a = pd.DataFrame(rows)
    by_kss = {}
    for lbl, cond in [("KSS_le3_alert", df_a["kss_raw"] <= 3), ("KSS_4_6_mid", (df_a["kss_raw"] >= 4) & (df_a["kss_raw"] <= 6)), ("KSS_ge7_sleepy", df_a["kss_raw"] >= 7)]:
        sub = df_a[cond]
        tot_h = float(sub["duration_min"].sum()) / 60.0
        by_kss[lbl] = {
            "n_sessions": int(len(sub)),
            "total_hours": round(tot_h, 2),
            "eye_long1p2s_total": int(sub["n_long_eye_ge1p2s"].sum()),
            "eye_alarms_per_hour": round(float(sub["n_long_eye_ge1p2s"].sum()) / max(tot_h, 1e-6), 2),
            "head_nod_total": int(sub["n_head_nod_ge1p0s"].sum()),
            "head_nod_per_hour": round(float(sub["n_head_nod_ge1p0s"].sum()) / max(tot_h, 1e-6), 2),
        }
    return {
        "human_evaluation_status": "NOT_EVALUATED_MISSING_HUMAN_LABELS",
        "note": "Only technical alarm rates/hour reported; detection rate, true latency, and false alarm rate vs human ground truth require human review of exported review packs.",
        "by_kss_group": by_kss,
    }


def main():
    t0 = time.perf_counter()
    print("[P2] Starting full camera benchmark suite (DEV 2..14 ONLY)...", flush=True)

    # 1. Self-tests (BN/LayerNorm single-vs-batch invariance + feature causality)
    inv_diff = self_test_anet_invariance()
    print(f"[P2] FullfaceTCNGRU single-vs-batch eval invariance PASSED (max_diff={inv_diff:.2e}).", flush=True)

    # Load P1 traces (strictly DEV 2..14)
    traces = {}
    anchors = {}
    for p in sorted(P1_TRACES.glob("*.npz")):
        key = p.stem
        assert_key_allowed(key, allow_person1_p6=False)
        d = np.load(p)
        traces[key] = {k: d[k] for k in d.files}
        anchors[key] = compute_mode1_camera_anchor(traces[key])
    assert len(traces) == 33, f"Expected 33 DEV P1 traces, got {len(traces)}"
    caus_diff = verify_feature_causality(traces["2-1"], test_t=180.0)
    print(f"[P2] Feature causality unit test PASSED on 2-1 (max_diff={caus_diff:.2e}).", flush=True)

    # Load P0 manifests & splits
    df_m = pd.read_csv(OUT_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")
    splits = json.loads((OUT_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]
    kss_map = {r["key"]: int(r["kss_raw"]) for _, r in df_m[df_m["task"] == "M1b_KSS"].iterrows()}

    # ---------------- A. Primary Task: M1a-assess (Paired 244 mins: Mode 0 & Mode 1; Wide 273 mins: Mode 0) ----------------
    df_m1a_j0 = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    df_m1a_c0 = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_cam_mode0"] == True)].reset_index(drop=True)

    ds_m1a_m0 = build_task_dataset(traces, anchors, df_m1a_j0, "M1a_assess", mode=0)
    ds_m1a_m1 = build_task_dataset(traces, anchors, df_m1a_j0, "M1a_assess", mode=1)
    ds_m1a_wide_m0 = build_task_dataset(traces, anchors, df_m1a_c0, "M1a_assess", mode=0)

    # Save versioned P2 camera feature cache for P3 & P4 (exact same inputs!)
    np.savez_compressed(
        P2_DIR / "camera_m1a_features_v2.npz",
        sample_ids=ds_m1a_m0["sample_ids"],
        keys=ds_m1a_m0["keys"],
        subjects=ds_m1a_m0["subjects"],
        y=ds_m1a_m0["y"],
        reg_y=ds_m1a_m0["reg_y"],
        eyes_open=ds_m1a_m0["eyes_open"],
        m0_X_seq_28=ds_m1a_m0["X_seq_28"],
        m1_X_seq_28=ds_m1a_m1["X_seq_28"],
        m0_X_a0=ds_m1a_m0["X_a0"],
        m0_X_a1=ds_m1a_m0["X_a1"],
        m0_X_full_core=ds_m1a_m0["X_full_core"],
        m1_X_full_core=ds_m1a_m1["X_full_core"],
    )

    print("\n[P2] === Running PRIMARY: M1a-assess Mode 0 (paired N=244) ===", flush=True)
    res_m1a_m0 = run_tabular_and_neural_suite(ds_m1a_m0, splits, "M1a_assess_Mode0_paired", run_neural=True, save_m1a_models=True, max_epochs=35)

    print("\n[P2] === Running M1a-assess Mode 1 (paired N=244, exact same IDs) ===", flush=True)
    res_m1a_m1 = run_tabular_and_neural_suite(ds_m1a_m1, splits, "M1a_assess_Mode1_paired", run_neural=True, save_m1a_models=True, max_epochs=35)

    print("\n[P2] === Running M1a-assess Mode 0 WIDE camera-only (33 sessions, N=273) ===", flush=True)
    res_m1a_wide = run_tabular_and_neural_suite(ds_m1a_wide_m0, splits, "M1a_assess_Mode0_wide", run_neural=True, save_m1a_models=False, max_epochs=35)

    # Save inner OOF predictions of A_best & A_net for P3 KD Gate and Teacher fusion!
    inner_save = {
        "sample_ids": ds_m1a_m0["sample_ids"],
        "subjects": ds_m1a_m0["subjects"],
        "y": ds_m1a_m0["y"],
    }
    for mode_tag, res_obj in [("m0", res_m1a_m0), ("m1", res_m1a_m1)]:
        for fam in ("A_best", "A_net", "A3_fullface_hgb"):
            for seed in SEEDS_V2:
                mn = f"{fam}_s{seed}"
                inner_save[f"{mode_tag}_outer_prob_{mn}"] = res_obj["oof_probs"][mn]
                inner_save[f"{mode_tag}_outer_pred_{mn}"] = res_obj["oof_preds"][mn]
                for ho, arr in res_obj["inner_oof_store"][mn].items():
                    inner_save[f"{mode_tag}_inner_prob_{mn}_ho{ho}"] = arr
        for det_m in ("A0_run01_eye", "A1_eye_kin_lr", "A2_fullface_late_fusion"):
            inner_save[f"{mode_tag}_outer_prob_{det_m}"] = res_obj["oof_probs"][det_m]
            inner_save[f"{mode_tag}_outer_pred_{det_m}"] = res_obj["oof_preds"][det_m]
            for ho, arr in res_obj["inner_oof_store"][det_m].items():
                inner_save[f"{mode_tag}_inner_prob_{det_m}_ho{ho}"] = arr
    np.savez_compressed(P2_DIR / "camera_m1a_oof_v2.npz", **inner_save)

    # Save readable CSV of M1a Mode 0 & Mode 1 outer predictions
    pred_rows = []
    for i in range(len(df_m1a_j0)):
        r = df_m1a_j0.iloc[i]
        row = {
            "sample_id": r["sample_id"], "subject": int(r["subject"]), "key": r["key"],
            "y": int(r["y"]), "mean_rt_s": r["mean_rt_s"], "is_eyes_open_last5": bool(r["is_eyes_open_last5"]),
        }
        for mn in ("A_prior", "A_pure_quality_only", "A0_run01_eye", "A1_eye_kin_lr", "A2_fullface_late_fusion",
                   "A3_fullface_hgb_s11", "A3_fullface_hgb_s29", "A3_fullface_hgb_s47",
                   "A_net_s11", "A_net_s29", "A_net_s47", "A_best_s11", "A_best_s29", "A_best_s47"):
            row[f"m0_p_{mn}"] = round(float(res_m1a_m0["oof_probs"][mn][i]), 5)
            row[f"m1_p_{mn}"] = round(float(res_m1a_m1["oof_probs"][mn][i]), 5)
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(P2_DIR / "camera_m1a_predictions_v2.csv", index=False, encoding="utf-8-sig")

    # Mode 1 vs Mode 0 paired bootstrap on exact same 244 M1a minutes!
    m1_vs_m0_boot = {}
    for fam in ("A1_eye_kin_lr", "A2_fullface_late_fusion", "A3_fullface_hgb", "A_net", "A_best"):
        if fam in ("A3_fullface_hgb", "A_net", "A_best"):
            p1 = [res_m1a_m1["oof_probs"][f"{fam}_s{s}"] for s in SEEDS_V2]
            pr1 = [res_m1a_m1["oof_preds"][f"{fam}_s{s}"] for s in SEEDS_V2]
            p0 = [res_m1a_m0["oof_probs"][f"{fam}_s{s}"] for s in SEEDS_V2]
            pr0 = [res_m1a_m0["oof_preds"][f"{fam}_s{s}"] for s in SEEDS_V2]
        else:
            p1, pr1 = [res_m1a_m1["oof_probs"][fam]], [res_m1a_m1["oof_preds"][fam]]
            p0, pr0 = [res_m1a_m0["oof_probs"][fam]], [res_m1a_m0["oof_preds"][fam]]
        m1_vs_m0_boot[fam] = multi_seed_paired_bootstrap_ci(ds_m1a_m0["y"], p1, pr1, p0, pr0, ds_m1a_m0["subjects"], n_boot=5000, seed=2027)

    # ---------------- B. Stress Test: 30% Temporal Camera Loss on M1a Mode 0 ----------------
    print("\n[P2] === Running 30% Temporal Camera-Loss Stress Test (seeds [101, 202, 303]) ===", flush=True)
    cam_loss_res = evaluate_camera_30pct_loss(traces, df_m1a_j0, splits, res_m1a_m0["saved_bundles"])
    (P2_DIR / "camera_loss_30pct_results.json").write_text(json.dumps(cam_loss_res, indent=2), encoding="utf-8")

    # ---------------- C. Secondary Tasks: M1a-forecast, M1b-KSS, M2a-original & M2a-mode-compare ----------------
    print("\n[P2] === Running SECONDARY Tasks: M1a-forecast, M1b-KSS, M2a-original, M2a-mode-compare ===", flush=True)
    df_fc = df_m[(df_m["task"] == "M1a_forecast") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    ds_fc = build_task_dataset(traces, anchors, df_fc, "M1a_forecast", mode=0)
    res_fc = run_tabular_and_neural_suite(ds_fc, splits, "M1a_forecast_Mode0", run_neural=True, save_m1a_models=False, max_epochs=30)

    df_kss = df_m[(df_m["task"] == "M1b_KSS") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    ds_kss_m0 = build_task_dataset(traces, anchors, df_kss, "M1b_KSS", mode=0)
    ds_kss_m1 = build_task_dataset(traces, anchors, df_kss, "M1b_KSS", mode=1)
    # Note: KSS has only 24 sessions across 13 subjects; run tabular + session-aggregated A_net cleanly
    res_kss_m0 = run_tabular_and_neural_suite(ds_kss_m0, splits, "M1b_KSS_Mode0", run_neural=True, save_m1a_models=False, max_epochs=25)
    res_kss_m1 = run_tabular_and_neural_suite(ds_kss_m1, splits, "M1b_KSS_Mode1", run_neural=True, save_m1a_models=False, max_epochs=25)

    # M2a-original (2,502 stimuli, Mode 0) and M2a-mode-compare (2,225 stimuli t>=90s, Mode 0 vs Mode 1)
    df_m2a_orig = df_m[(df_m["task"] == "M2a_PVT") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    df_m2a_cmp = df_m[(df_m["task"] == "M2a_PVT") & (df_m["eligible_joint_eeg_mode1"] == True)].reset_index(drop=True)
    ds_m2a_orig = build_task_dataset(traces, anchors, df_m2a_orig, "M2a_PVT", mode=0)
    ds_m2a_cmp_m0 = build_task_dataset(traces, anchors, df_m2a_cmp, "M2a_PVT", mode=0)
    ds_m2a_cmp_m1 = build_task_dataset(traces, anchors, df_m2a_cmp, "M2a_PVT", mode=1)

    # Run tabular + neural on M2a-original (25 epochs for 2,502 samples), tabular on M2a-mode-compare
    res_m2a_orig = run_tabular_and_neural_suite(ds_m2a_orig, splits, "M2a_original_Mode0", run_neural=True, save_m1a_models=False, max_epochs=25)
    res_m2a_cmp_m0 = run_tabular_and_neural_suite(ds_m2a_cmp_m0, splits, "M2a_compare_Mode0", run_neural=False, save_m1a_models=False)
    res_m2a_cmp_m1 = run_tabular_and_neural_suite(ds_m2a_cmp_m1, splits, "M2a_compare_Mode1", run_neural=False, save_m1a_models=False)

    # ---------------- D. M2b Technical Alarms ----------------
    m2b_res = run_m2b_technical_alarms(traces, kss_map)

    # Pack clean JSON summary (excluding raw numpy arrays)
    def _clean(r):
        return {k: v for k, v in r.items() if k not in ("oof_probs", "oof_preds", "inner_oof_store", "saved_bundles")}

    out_all = {
        "unit_tests": {
            "anet_single_vs_batch_max_diff": inv_diff,
            "feature_causality_max_diff": caus_diff,
        },
        "M1a_assess_Mode0_paired": _clean(res_m1a_m0),
        "M1a_assess_Mode1_paired": _clean(res_m1a_m1),
        "M1a_assess_Mode0_wide_camera": _clean(res_m1a_wide),
        "M1a_Mode1_vs_Mode0_paired_bootstrap": m1_vs_m0_boot,
        "camera_30pct_loss_M1a_Mode0": cam_loss_res["aggregate_3_loss_seeds"],
        "M1a_forecast_Mode0": _clean(res_fc),
        "M1b_KSS_Mode0": _clean(res_kss_m0),
        "M1b_KSS_Mode1": _clean(res_kss_m1),
        "M2a_original_Mode0": _clean(res_m2a_orig),
        "M2a_compare_Mode0_tge90": _clean(res_m2a_cmp_m0),
        "M2a_compare_Mode1_tge90": _clean(res_m2a_cmp_m1),
        "M2b_technical_alarms": m2b_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P2_DIR / "camera_results_v2.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print key results table to stdout
    print("\n================ P2 SUMMARY: M1a-assess Mode 0 (PRIMARY, N=244, pos=45) ================", flush=True)
    for m in ("A_prior", "A_pure_quality_only", "A0_run01_eye", "A1_eye_kin_lr", "A2_fullface_late_fusion", "A2_fullface_late_fusion_plus_pupil64"):
        s = res_m1a_m0["summary"][m]["full"]
        eo = res_m1a_m0["summary"][m]["eyes_open"]
        print(f"  {m:36s} | AUC={s['pooled_auc']} | pBA={s['person_ba']} | FPR={s['person_fpr']} | Brier={s['person_brier']} | EO_AUC={eo['pooled_auc'] if eo else None}", flush=True)
    for fam in ("A3_fullface_hgb", "A_net", "A4_tcn_gru_plus_pupil64_cfg0", "A_best"):
        s = res_m1a_m0["mean3_summary"][fam]
        print(f"  {fam+' (mean 3s)':36s} | AUC={s['pooled_auc']} {s['pooled_auc_per_seed']} | pBA={s['person_ba']} | FPR={s['person_fpr']} | Brier={s['person_brier']} | EO_AUC={s.get('eyes_open_pooled_auc')}", flush=True)
    print(f"\n[P2] COMPLETE in {out_all['elapsed_s']}s ({out_all['elapsed_s']/60:.1f} min)!", flush=True)


if __name__ == "__main__":
    main()
