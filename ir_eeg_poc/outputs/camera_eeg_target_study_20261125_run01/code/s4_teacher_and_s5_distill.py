"""S4 Step 4 (Multimodal Teacher B/T vs Camera A) & Conditional S5 (Knowledge Distillation C vs A).
Strictly runs on the exact paired Camera-EEG intersection of DEV subjects 2..14 (Person 1 untouched!).
Follows Plan Sections 7.4, 8.1, 8.2, 9.2 to the letter:
- Evaluates BOTH the top NN EEG candidate (across BOTH seeds 11 and 29 — never cherry-picking 1 seed!)
  AND the top deterministic EEG candidate (E0_short_3s_grid_lr) as EEG_B & Multimodal Fusion T!
- Checks locked S5 Gate (Plan Section 9.2):
    delta_person_ba >= +0.03, delta_person_brier <= 0.0, delta_person_recall >= -0.02, delta_person_fpr <= +0.02,
    AND requires same-direction benefit on BOTH seeds 11 & 29 if a neural network teacher is selected!
- Only runs S5 if Gate PASSES; otherwise stops S5 cleanly and retains Camera_A!
"""
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from s3_extract_camera_features_and_train import (
    CameraA4CNN1D,
    impute_and_scale_apply,
    impute_and_scale_fit,
    predict_a4,
    train_a4_cnn,
)
from s4_cui_external_and_pretrain import (
    BATCH_SIZE,
    LR,
    MAX_EPOCHS,
    PATIENCE,
    SEEDS,
    FixedEEGCNN5Ch,
    person_metrics,
    predict_cnn,
    select_threshold_s9,
)
from s4_train_drozy_eeg import (
    bootstrap_person_ci,
    compute_person_class_weights,
    evaluate_outer_predictions,
    predict_grid10_mean,
    train_eeg_cnn_drozy,
)

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
S3_DIR = OUT / "s3_camera"
S4_DIR = OUT / "s4_eeg"
S5_DIR = OUT / "s5_distill"
S5_DIR.mkdir(parents=True, exist_ok=True)


def clip_logit(p, eps=1e-5):
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def fit_soft_logistic(X_scaled, q_target, sample_weight, C=1.0):
    n, d = X_scaled.shape
    w = np.asarray(sample_weight, dtype=np.float64)
    q = np.asarray(q_target, dtype=np.float64)
    lam = 1.0 / float(C)

    def obj_and_grad(params):
        beta = params[:d]
        b0 = params[d]
        z = X_scaled @ beta + b0
        sp = np.logaddexp(0.0, z)
        loss = np.sum(w * (sp - q * z)) + 0.5 * lam * np.sum(beta ** 2)
        p = expit(z)
        diff = w * (p - q)
        grad_beta = X_scaled.T @ diff + lam * beta
        grad_b0 = np.sum(diff)
        return float(loss), np.concatenate([grad_beta, [grad_b0]])

    res = minimize(obj_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
    return {"beta": res.x[:d], "intercept": float(res.x[d]), "converged": bool(res.success)}


def predict_soft_logistic(model_dict, X_scaled):
    return expit(X_scaled @ model_dict["beta"] + model_dict["intercept"])


def verify_soft_logistic_alpha0_equivalence(X_scaled, y, w, C=1.0):
    sk = LogisticRegression(C=C, max_iter=5000, tol=1e-10, solver="lbfgs", random_state=0).fit(X_scaled, y, sample_weight=w)
    p_sk = sk.predict_proba(X_scaled)[:, 1]
    sm = fit_soft_logistic(X_scaled, y.astype(np.float64), w, C=C)
    p_sm = predict_soft_logistic(sm, X_scaled)
    max_diff = float(np.max(np.abs(p_sk - p_sm)))
    assert max_diff < 1e-3, f"Soft logistic alpha=0 equivalence FAILED: max_diff={max_diff}"
    return max_diff


def fit_camera_component(cam_name, cam_arrays, idx_tr, idx_va, y, subjects, seed=11):
    if cam_name in ("A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr"):
        X = cam_arrays[cam_name]
        med, sc, X_tr_s = impute_and_scale_fit(X[idx_tr])
        w_tr = compute_person_class_weights(y[idx_tr], subjects[idx_tr])
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=0).fit(X_tr_s, y[idx_tr], sample_weight=w_tr)
        def pred(idx_q):
            return clf.predict_proba(impute_and_scale_apply(X[idx_q], med, sc))[:, 1]
        return pred, {"type": "tabular_lr", "median": med, "scaler": sc, "clf": clf}
    else:
        X = cam_arrays["A4_seq"]
        mod, mn, sd, thr, _, ep, _, _ = train_a4_cnn(
            X[idx_tr], y[idx_tr], subjects[idx_tr], X[idx_va], y[idx_va], subjects[idx_va], seed=seed
        )
        def pred(idx_q):
            return predict_a4(mod, X[idx_q], mn, sd)
        return pred, {"type": "a4_cnn", "model": mod, "ch_mean": mn, "ch_std": sd, "best_epoch": ep}


def fit_eeg_component(eeg_name, eeg_arrays, idx_tr, idx_va, y, subjects):
    if eeg_name in ("E0_long_30s_lr", "E0_short_3s_grid_lr"):
        X = eeg_arrays[eeg_name]
        sc = StandardScaler().fit(X[idx_tr])
        w_tr = compute_person_class_weights(y[idx_tr], subjects[idx_tr])
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=0).fit(sc.transform(X[idx_tr]), y[idx_tr], sample_weight=w_tr)
        def pred(idx_q):
            return clf.predict_proba(sc.transform(X[idx_q]))[:, 1]
        return pred, {"type": "eeg_lr", "scaler": sc, "clf": clf}
    else:
        use_pretrain = eeg_name.startswith("E2_")
        use_grid10 = "grid10mean" in eeg_name
        seed = 29 if eeg_name.endswith("seed29") else 11
        ck_path = (S4_DIR / f"cui_pretrain_5ch_seed{seed}.pt") if use_pretrain else None
        X_grid = eeg_arrays["X_eeg_3s_grid"]
        X_last = X_grid[:, -1, :, :]
        mod, mn, sd, _, _, ep, _, _, _ = train_eeg_cnn_drozy(
            X_last[idx_tr], y[idx_tr], subjects[idx_tr],
            X_last[idx_va], y[idx_va], subjects[idx_va],
            seed=seed, init_ckpt_path=ck_path,
        )
        def pred(idx_q):
            p3, m10, _ = predict_grid10_mean(mod, X_grid[idx_q], mn, sd)
            return m10 if use_grid10 else p3
        return pred, {"type": "eeg_cnn", "model": mod, "mean": mn, "std": sd, "best_epoch": ep}


def check_gate(cand_res, base_res, gate_cfg):
    d_ba = cand_res["person_ba"] - base_res["person_ba"]
    d_brier = cand_res["person_brier"] - base_res["person_brier"]
    d_rec = cand_res["person_recall"] - base_res["person_recall"]
    d_fpr = cand_res["person_fpr"] - base_res["person_fpr"]
    passed = (
        d_ba >= gate_cfg["delta_person_ba_min"] - 1e-9
        and d_brier <= gate_cfg["delta_person_brier_max"] + 1e-9
        and d_rec >= gate_cfg["delta_person_recall_min"] - 1e-9
        and d_fpr <= gate_cfg["delta_person_fpr_max"] + 1e-9
    )
    return {
        "passed": bool(passed),
        "delta_person_ba": round(d_ba, 4),
        "delta_person_brier": round(d_brier, 4),
        "delta_person_recall": round(d_rec, 4),
        "delta_person_fpr": round(d_fpr, 4),
        "checks": {
            "ba_ge_plus_0.03": bool(d_ba >= gate_cfg["delta_person_ba_min"] - 1e-9),
            "brier_le_0": bool(d_brier <= gate_cfg["delta_person_brier_max"] + 1e-9),
            "recall_ge_minus_0.02": bool(d_rec >= gate_cfg["delta_person_recall_min"] - 1e-9),
            "fpr_le_plus_0.02": bool(d_fpr <= gate_cfg["delta_person_fpr_max"] + 1e-9),
        },
    }


def run_paired_teacher_variant(cam_winner, eeg_name, cam_arrays, eeg_arrays, y, subjects, splits, cached_cam_inner=None, cached_cam_outer=None):
    """Run exact paired A, B, and Fusion T for a given EEG_B model name."""
    N = len(y)
    probs_A = np.zeros(N, dtype=np.float64); preds_A = np.zeros(N, dtype=int)
    probs_B = np.zeros(N, dtype=np.float64); preds_B = np.zeros(N, dtype=int)
    probs_T = np.zeros(N, dtype=np.float64); preds_T = np.zeros(N, dtype=int)
    val_scores = {"A": [], "B": [], "T": []}
    fusion_weights = []

    cam_in_cache = cached_cam_inner if cached_cam_inner is not None else {}
    cam_out_cache = cached_cam_outer if cached_cam_outer is not None else {}

    for sp in splits:
        heldout = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        rem_idx = np.flatnonzero(np.isin(subjects, rem))
        te_idx = np.flatnonzero(subjects == heldout)

        pA_in_oof = np.zeros(N, dtype=np.float64)
        pB_in_oof = np.zeros(N, dtype=np.float64)
        fold_id_rem = np.full(N, -1, dtype=int)

        for iv in sp["inner_val_folds"]:
            fi = iv["inner_fold"]
            itr_idx = np.flatnonzero(np.isin(subjects, iv["inner_train_subjects"]))
            iva_idx = np.flatnonzero(np.isin(subjects, iv["inner_val_subjects"]))
            fold_id_rem[iva_idx] = fi

            ck_key = (heldout, fi)
            if ck_key in cam_in_cache:
                pA_in_oof[iva_idx] = cam_in_cache[ck_key]
            else:
                predA_in, _ = fit_camera_component(cam_winner, cam_arrays, itr_idx, iva_idx, y, subjects)
                pA_val = predA_in(iva_idx)
                cam_in_cache[ck_key] = pA_val
                pA_in_oof[iva_idx] = pA_val

            predB_in, _ = fit_eeg_component(eeg_name, eeg_arrays, itr_idx, iva_idx, y, subjects)
            pB_in_oof[iva_idx] = predB_in(iva_idx)

        thr_A, _, vm_A = select_threshold_s9(y[rem_idx], pA_in_oof[rem_idx], subjects[rem_idx])
        thr_B, _, vm_B = select_threshold_s9(y[rem_idx], pB_in_oof[rem_idx], subjects[rem_idx])
        val_scores["A"].append(vm_A["person_ba"])
        val_scores["B"].append(vm_B["person_ba"])

        # Nested inner-OOF for Fusion T
        Z_oof = np.column_stack([clip_logit(pA_in_oof), clip_logit(pB_in_oof)])
        pT_in_oof = np.zeros(N, dtype=np.float64)
        for fi in (0, 1, 2):
            f_tr = rem_idx[fold_id_rem[rem_idx] != fi]
            f_va = rem_idx[fold_id_rem[rem_idx] == fi]
            sc_t = StandardScaler().fit(Z_oof[f_tr])
            w_t = compute_person_class_weights(y[f_tr], subjects[f_tr])
            clf_t = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0).fit(sc_t.transform(Z_oof[f_tr]), y[f_tr], sample_weight=w_t)
            pT_in_oof[f_va] = clf_t.predict_proba(sc_t.transform(Z_oof[f_va]))[:, 1]

        thr_T, _, vm_T = select_threshold_s9(y[rem_idx], pT_in_oof[rem_idx], subjects[rem_idx])
        val_scores["T"].append(vm_T["person_ba"])

        iv0 = sp["inner_val_folds"][0]
        itr0 = np.flatnonzero(np.isin(subjects, iv0["inner_train_subjects"]))
        iva0 = np.flatnonzero(np.isin(subjects, iv0["inner_val_subjects"]))

        if heldout in cam_out_cache:
            pA_te = cam_out_cache[heldout]
        else:
            if cam_winner in ("A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr"):
                predA_out, _ = fit_camera_component(cam_winner, cam_arrays, rem_idx, iva0, y, subjects)
            else:
                predA_out, _ = fit_camera_component(cam_winner, cam_arrays, itr0, iva0, y, subjects)
            pA_te = predA_out(te_idx)
            cam_out_cache[heldout] = pA_te

        if eeg_name in ("E0_long_30s_lr", "E0_short_3s_grid_lr"):
            predB_out, _ = fit_eeg_component(eeg_name, eeg_arrays, rem_idx, iva0, y, subjects)
        else:
            predB_out, _ = fit_eeg_component(eeg_name, eeg_arrays, itr0, iva0, y, subjects)
        pB_te = predB_out(te_idx)

        sc_T_full = StandardScaler().fit(Z_oof[rem_idx])
        w_T_full = compute_person_class_weights(y[rem_idx], subjects[rem_idx])
        clf_T_full = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0).fit(
            sc_T_full.transform(Z_oof[rem_idx]), y[rem_idx], sample_weight=w_T_full
        )
        Z_te = np.column_stack([clip_logit(pA_te), clip_logit(pB_te)])
        pT_te = clf_T_full.predict_proba(sc_T_full.transform(Z_te))[:, 1]

        probs_A[te_idx] = pA_te; preds_A[te_idx] = (pA_te >= thr_A).astype(int)
        probs_B[te_idx] = pB_te; preds_B[te_idx] = (pB_te >= thr_B).astype(int)
        probs_T[te_idx] = pT_te; preds_T[te_idx] = (pT_te >= thr_T).astype(int)
        fusion_weights.append({
            "heldout": heldout,
            "coef_camera": round(float(clf_T_full.coef_[0, 0]), 4),
            "coef_eeg": round(float(clf_T_full.coef_[0, 1]), 4),
            "thr_A": thr_A, "thr_B": thr_B, "thr_T": thr_T,
        })
        joblib.dump({"scaler": sc_T_full, "clf": clf_T_full, "threshold": thr_T, "heldout": heldout, "eeg_name": eeg_name}, S4_DIR / "models" / f"T_fusion_{eeg_name}_hold{heldout}.joblib")

    res_A, pp_A = evaluate_outer_predictions(y, probs_A, preds_A, subjects)
    res_B, pp_B = evaluate_outer_predictions(y, probs_B, preds_B, subjects)
    res_T, pp_T = evaluate_outer_predictions(y, probs_T, preds_T, subjects)
    res_A["mean_inner_val_person_ba"] = round(float(np.mean(val_scores["A"])), 4)
    res_B["mean_inner_val_person_ba"] = round(float(np.mean(val_scores["B"])), 4)
    res_T["mean_inner_val_person_ba"] = round(float(np.mean(val_scores["T"])), 4)
    return {
        "eeg_name": eeg_name,
        "res_A": res_A, "pp_A": pp_A, "probs_A": probs_A, "preds_A": preds_A,
        "res_B": res_B, "pp_B": pp_B, "probs_B": probs_B, "preds_B": preds_B,
        "res_T": res_T, "pp_T": pp_T, "probs_T": probs_T, "preds_T": preds_T,
        "fusion_weights": fusion_weights,
    }, cam_in_cache, cam_out_cache


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    contract = json.loads((OUT / "target_contract.json").read_text(encoding="utf-8"))
    splits = json.loads((OUT / "split_manifest.json").read_text(encoding="utf-8"))["outer_folds"]
    s3_res = json.loads((S3_DIR / "camera_results.json").read_text(encoding="utf-8"))
    s4_res = json.loads((S4_DIR / "eeg_only_results.json").read_text(encoding="utf-8"))

    cam_npz = np.load(S3_DIR / "camera_features_joint_dev.npz", allow_pickle=False)
    eeg_npz = np.load(S4_DIR / "drozy_dev_eeg_cache.npz", allow_pickle=False)

    eeg_id_to_idx = {str(sid): i for i, sid in enumerate(eeg_npz["sample_ids"])}
    cam_keep, eeg_keep = [], []
    for ci, sid in enumerate(cam_npz["sample_ids"]):
        s_str = str(sid)
        if s_str in eeg_id_to_idx:
            cam_keep.append(ci)
            eeg_keep.append(eeg_id_to_idx[s_str])
    cam_keep = np.array(cam_keep, dtype=int)
    eeg_keep = np.array(eeg_keep, dtype=int)

    sample_ids = cam_npz["sample_ids"][cam_keep]
    subjects = cam_npz["subjects"][cam_keep]
    keys = cam_npz["keys"][cam_keep]
    y = cam_npz["y"][cam_keep]
    assert np.array_equal(y, eeg_npz["y"][eeg_keep])
    assert np.array_equal(subjects, eeg_npz["subjects"][eeg_keep])
    N = len(y)
    print(f"Aligned exact paired Camera-EEG DEV intersection: N={N}, pos={int(y.sum())} ({100*y.mean():.1f}%), subjects={len(np.unique(subjects))}", flush=True)

    cam_arrays = {
        "A1_ear_pfld_lr": cam_npz["X_a1"][cam_keep],
        "A2_eye_prob_lr": cam_npz["X_a2"][cam_keep],
        "A3_temporal_split_lr": cam_npz["X_a3"][cam_keep],
        "A4_seq": cam_npz["X_a4"][cam_keep],
    }
    eeg_arrays = {
        "E0_long_30s_lr": eeg_npz["X_e0_long"][eeg_keep],
        "E0_short_3s_grid_lr": eeg_npz["X_e0_short"][eeg_keep],
        "X_eeg_3s_grid": eeg_npz["X_eeg_3s_grid"][eeg_keep],
    }

    cam_winner = s3_res["paired_cam_eeg"]["selected_camera_a_by_inner_val"]
    if cam_winner == "A4_1dcnn_mean2seeds":
        cam_winner = "A4_1dcnn_seed11"

    # Evaluate BOTH seeds of the top NN EEG (E2_cnn_cui_last3s seed11 & seed29) AND deterministic E0_short_3s_grid_lr!
    # This strictly prevents cherry-picking a single NN seed (Plan Section 7.4 & 9.2).
    eeg_candidates = ["E0_short_3s_grid_lr", "E2_cnn_cui_last3s_seed11", "E2_cnn_cui_last3s_seed29"]
    print(f"Camera_A (inner val) = {cam_winner}; testing paired Teacher B/T with EEG candidates: {eeg_candidates}", flush=True)

    if cam_winner in ("A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr"):
        _, _, X_s_test = impute_and_scale_fit(cam_arrays[cam_winner])
        w_test = compute_person_class_weights(y, subjects)
        eq_diff = verify_soft_logistic_alpha0_equivalence(X_s_test, y, w_test, C=1.0)
        print(f"Soft logistic alpha=0.0 equivalence unit test PASSED (max_diff={eq_diff:.2e})", flush=True)
    else:
        eq_diff = None

    variant_results = {}
    cam_in_cache, cam_out_cache = {}, {}
    gate_cfg = contract["evaluation_and_gates"]["gate_teacher_to_S5"]

    for ename in eeg_candidates:
        print(f"\n--- Running paired A / B / T with EEG = {ename} ---", flush=True)
        vr, cam_in_cache, cam_out_cache = run_paired_teacher_variant(
            cam_winner, ename, cam_arrays, eeg_arrays, y, subjects, splits, cam_in_cache, cam_out_cache
        )
        variant_results[ename] = vr
        for nm, rs in [("A", vr["res_A"]), (f"B({ename})", vr["res_B"]), (f"T({ename})", vr["res_T"])]:
            print(
                f"  {nm:30s} | val_pBA={rs['mean_inner_val_person_ba']:.4f} | OUT person_BA={rs['person_ba']:.4f} "
                f"(rec={rs['person_recall']:.4f}, fpr={rs['person_fpr']:.4f}, brier={rs['person_brier']:.4f}, AUC={rs['pooled_auc']:.4f})",
                flush=True
            )

    # Check S5 gate for:
    # (1) Deterministic E0_short_3s_grid_lr (best of B/T by inner val)
    # (2) Neural E2_cnn_cui_last3s across BOTH seeds 11 & 29 (must pass / same direction on BOTH seeds!)
    vr_det = variant_results["E0_short_3s_grid_lr"]
    role_det = "T" if vr_det["res_T"]["mean_inner_val_person_ba"] >= vr_det["res_B"]["mean_inner_val_person_ba"] else "B"
    gate_det = check_gate(vr_det[f"res_{role_det}"], vr_det["res_A"], gate_cfg)

    vr_s11 = variant_results["E2_cnn_cui_last3s_seed11"]
    vr_s29 = variant_results["E2_cnn_cui_last3s_seed29"]
    role_nn = "T" if (vr_s11["res_T"]["mean_inner_val_person_ba"] + vr_s29["res_T"]["mean_inner_val_person_ba"]) >= (vr_s11["res_B"]["mean_inner_val_person_ba"] + vr_s29["res_B"]["mean_inner_val_person_ba"]) else "B"
    gate_s11 = check_gate(vr_s11[f"res_{role_nn}"], vr_s11["res_A"], gate_cfg)
    gate_s29 = check_gate(vr_s29[f"res_{role_nn}"], vr_s29["res_A"], gate_cfg)
    both_seeds_positive_ba = (gate_s11["delta_person_ba"] > 0) and (gate_s29["delta_person_ba"] > 0)
    gate_nn_both_pass = bool(gate_s11["passed"] and gate_s29["passed"] and both_seeds_positive_ba)

    print("\n=== S5 ENTRY GATE EVALUATION (Plan Section 9.2) ===", flush=True)
    print(f"  Deterministic ({role_det} with E0_short): {json.dumps(gate_det)}", flush=True)
    print(f"  Neural E2 seed11 ({role_nn}):           {json.dumps(gate_s11)}", flush=True)
    print(f"  Neural E2 seed29 ({role_nn}):           {json.dumps(gate_s29)}", flush=True)
    print(f"  Neural E2 both-seed gate passed: {gate_nn_both_pass} (same positive direction={both_seeds_positive_ba})", flush=True)

    # Pick primary reported teacher (strictly by mean inner-val person_BA across variants, respecting 2-seed average for NN!)
    nn_val_avg = 0.5 * (vr_s11[f"res_{role_nn}"]["mean_inner_val_person_ba"] + vr_s29[f"res_{role_nn}"]["mean_inner_val_person_ba"])
    det_val = vr_det[f"res_{role_det}"]["mean_inner_val_person_ba"]

    if gate_nn_both_pass and (not gate_det["passed"] or nn_val_avg >= det_val):
        s5_trigger = True
        chosen_eeg = "E2_cnn_cui_last3s_seed11"
        best_vr = vr_s11
        best_teacher_role = role_nn
        gate_s5 = {**gate_s11, "both_seeds_verified": True, "seed29_gate": gate_s29}
    elif gate_det["passed"]:
        s5_trigger = True
        chosen_eeg = "E0_short_3s_grid_lr"
        best_vr = vr_det
        best_teacher_role = role_det
        gate_s5 = gate_det
    else:
        s5_trigger = False
        # Report whichever had higher inner val (preferring deterministic if NN seeds disagree per Plan Section 7.4!)
        if not both_seeds_positive_ba:
            chosen_eeg = "E0_short_3s_grid_lr"
            best_vr = vr_det
            best_teacher_role = role_det
            gate_s5 = {**gate_det, "neural_e2_seed11_gate": gate_s11, "neural_e2_seed29_gate": gate_s29, "neural_e2_seeds_same_direction": both_seeds_positive_ba}
        else:
            chosen_eeg = "E2_cnn_cui_last3s_seed11"
            best_vr = vr_s11
            best_teacher_role = role_nn
            gate_s5 = {**gate_s11, "neural_e2_seed29_gate": gate_s29, "det_e0_short_gate": gate_det}

    res_A, pp_A, probs_A, preds_A = best_vr["res_A"], best_vr["pp_A"], best_vr["probs_A"], best_vr["preds_A"]
    res_B, pp_B, probs_B, preds_B = best_vr["res_B"], best_vr["pp_B"], best_vr["probs_B"], best_vr["preds_B"]
    res_T, pp_T, probs_T, preds_T = best_vr["res_T"], best_vr["pp_T"], best_vr["probs_T"], best_vr["preds_T"]
    best_teacher_preds = preds_T if best_teacher_role == "T" else preds_B
    best_teacher_pp = pp_T if best_teacher_role == "T" else pp_B

    subj_deltas = []
    for ra, rt in zip(pp_A, best_teacher_pp):
        d_ba = (rt["ba"] - ra["ba"]) if (rt["ba"] is not None and ra["ba"] is not None) else None
        subj_deltas.append({"subject": ra["subject"], "A_ba": ra["ba"], "Teacher_ba": rt["ba"], "delta_ba": round(d_ba, 4) if d_ba is not None else None, "A_brier": ra["brier"], "Teacher_brier": rt["brier"]})
    n_improved = sum(1 for d in subj_deltas if d["delta_ba"] is not None and d["delta_ba"] > 1e-4)
    n_degraded = sum(1 for d in subj_deltas if d["delta_ba"] is not None and d["delta_ba"] < -1e-4)
    n_tied = sum(1 for d in subj_deltas if d["delta_ba"] is not None and abs(d["delta_ba"]) <= 1e-4)

    changed_rows = []
    for i in range(N):
        changed_rows.append({
            "sample_id": str(sample_ids[i]), "subject": int(subjects[i]), "key": str(keys[i]),
            "y_pvt_lapse500": int(y[i]),
            "prob_A": round(float(probs_A[i]), 6), "pred_A": int(preds_A[i]),
            "prob_B": round(float(probs_B[i]), 6), "pred_B": int(preds_B[i]),
            "prob_T": round(float(probs_T[i]), 6), "pred_T": int(preds_T[i]),
            "teacher_changed_pred_vs_A": bool(best_teacher_preds[i] != preds_A[i]),
            "teacher_fixed_A_error": bool((preds_A[i] != y[i]) and (best_teacher_preds[i] == y[i])),
            "teacher_broke_A_correct": bool((preds_A[i] == y[i]) and (best_teacher_preds[i] != y[i])),
        })
    with (OUT / "changed_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(changed_rows[0].keys()))
        w.writeheader()
        w.writerows(changed_rows)

    # --- Conditional S5 Knowledge Distillation ---
    s5_outcome = {
        "executed": False,
        "reason": "Neither deterministic EEG teacher (E0_short) nor 2-seed Cui-pretrained CNN teacher (E2) passed the locked S5 entry gate (Plan Section 9.2); retaining Camera_A without tuning to force the gate.",
    }
    probs_C = None
    preds_C = None

    if s5_trigger:
        print(f"\n>>> S5 GATE PASSED ({best_teacher_role} with {chosen_eeg})! Running strict nested Teacher OOF + Student C (alpha=0.3)... <<<", flush=True)
        alpha = float(contract["evaluation_and_gates"]["distillation_alpha_fixed"])
        probs_C = np.zeros(N, dtype=np.float64)
        preds_C = np.zeros(N, dtype=int)
        oof_csv_rows = []
        s5_models_dir = S5_DIR / "models"
        s5_models_dir.mkdir(exist_ok=True)

        for sp in splits:
            heldout = sp["heldout_subject"]
            rem = sp["dev_pool_subjects"]
            rem_idx = np.flatnonzero(np.isin(subjects, rem))
            te_idx = np.flatnonzero(subjects == heldout)

            p_teacher_oof_rem = np.full(N, np.nan, dtype=np.float64)
            for of in sp["teacher_oof_folds"]:
                fit_s = of["fit_subjects"]
                tgt_s = of["oof_target_subjects"]
                assert heldout not in fit_s and not (set(fit_s) & set(tgt_s))
                fit_idx = np.flatnonzero(np.isin(subjects, fit_s))
                tgt_idx = np.flatnonzero(np.isin(subjects, tgt_s))
                dtr_idx = np.flatnonzero(np.isin(subjects, of["deep_train_subjects"]))
                dva_idx = np.flatnonzero(np.isin(subjects, of["deep_val_subjects"]))

                if best_teacher_role == "B":
                    predB_of, _ = fit_eeg_component(chosen_eeg, eeg_arrays, fit_idx if chosen_eeg.startswith("E0_") else dtr_idx, dva_idx, y, subjects)
                    p_oof_tgt = predB_of(tgt_idx)
                else:
                    pA_deep = np.zeros(len(fit_idx)); pB_deep = np.zeros(len(fit_idx))
                    sub_fit = sorted(fit_s)
                    for dfi in range(3):
                        dv_s = sub_fit[dfi::3]
                        dt_s = [s for s in sub_fit if s not in dv_s]
                        dt_i = np.flatnonzero(np.isin(subjects, dt_s))
                        dv_i = np.flatnonzero(np.isin(subjects, dv_s))
                        pA_d, _ = fit_camera_component(cam_winner, cam_arrays, dt_i, dv_i, y, subjects)
                        pB_d, _ = fit_eeg_component(chosen_eeg, eeg_arrays, dt_i, dv_i, y, subjects)
                        loc_m = np.isin(subjects[fit_idx], dv_s)
                        pA_deep[loc_m] = pA_d(dv_i)
                        pB_deep[loc_m] = pB_d(dv_i)
                    Z_fit = np.column_stack([clip_logit(pA_deep), clip_logit(pB_deep)])
                    sc_tf = StandardScaler().fit(Z_fit)
                    w_tf = compute_person_class_weights(y[fit_idx], subjects[fit_idx])
                    clf_tf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0).fit(sc_tf.transform(Z_fit), y[fit_idx], sample_weight=w_tf)

                    predA_of, _ = fit_camera_component(cam_winner, cam_arrays, fit_idx if not cam_winner.startswith("A4_") else dtr_idx, dva_idx, y, subjects)
                    predB_of, _ = fit_eeg_component(chosen_eeg, eeg_arrays, fit_idx if chosen_eeg.startswith("E0_") else dtr_idx, dva_idx, y, subjects)
                    Z_tgt = np.column_stack([clip_logit(predA_of(tgt_idx)), clip_logit(predB_of(tgt_idx))])
                    p_oof_tgt = clf_tf.predict_proba(sc_tf.transform(Z_tgt))[:, 1]

                p_teacher_oof_rem[tgt_idx] = p_oof_tgt
                for ti, pt in zip(tgt_idx, p_oof_tgt):
                    oof_csv_rows.append({
                        "outer_heldout_X": heldout,
                        "sample_id": str(sample_ids[ti]),
                        "target_subject_Y": int(subjects[ti]),
                        "teacher_role": best_teacher_role,
                        "teacher_eeg_model": chosen_eeg,
                        "teacher_oof_prob": round(float(pt), 6),
                        "fit_subjects_used": ";".join(map(str, fit_s)),
                        "source_pretrain": "cui_5ch" if chosen_eeg.startswith("E2_") else "none",
                    })

            assert np.isfinite(p_teacher_oof_rem[rem_idx]).all()
            q_rem = (1.0 - alpha) * y[rem_idx].astype(np.float64) + alpha * p_teacher_oof_rem[rem_idx]
            if cam_winner in ("A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr"):
                X_cam = cam_arrays[cam_winner]
                c_in_probs = np.zeros(N, dtype=np.float64)
                for iv in sp["inner_val_folds"]:
                    itr_i = np.flatnonzero(np.isin(subjects, iv["inner_train_subjects"]))
                    iva_i = np.flatnonzero(np.isin(subjects, iv["inner_val_subjects"]))
                    med_i, sc_i, X_tr_s = impute_and_scale_fit(X_cam[itr_i])
                    w_i = compute_person_class_weights(y[itr_i], subjects[itr_i])
                    q_i = (1.0 - alpha) * y[itr_i].astype(np.float64) + alpha * p_teacher_oof_rem[itr_i]
                    sm_i = fit_soft_logistic(X_tr_s, q_i, w_i, C=1.0)
                    c_in_probs[iva_i] = predict_soft_logistic(sm_i, impute_and_scale_apply(X_cam[iva_i], med_i, sc_i))
                thr_C, _, _ = select_threshold_s9(y[rem_idx], c_in_probs[rem_idx], subjects[rem_idx])

                med_f, sc_f, X_rem_s = impute_and_scale_fit(X_cam[rem_idx])
                w_f = compute_person_class_weights(y[rem_idx], subjects[rem_idx])
                sm_f = fit_soft_logistic(X_rem_s, q_rem, w_f, C=1.0)
                pC_te = predict_soft_logistic(sm_f, impute_and_scale_apply(X_cam[te_idx], med_f, sc_f))
                probs_C[te_idx] = pC_te
                preds_C[te_idx] = (pC_te >= thr_C).astype(int)
                joblib.dump({"median": med_f, "scaler": sc_f, "soft_lr": sm_f, "threshold": thr_C, "heldout": heldout, "alpha": alpha, "camera_features_only": True}, s5_models_dir / f"C_student_hold{heldout}.joblib")
            else:
                X_seq = cam_arrays["A4_seq"]
                iv0 = sp["inner_val_folds"][0]
                itr_i = np.flatnonzero(np.isin(subjects, iv0["inner_train_subjects"]))
                iva_i = np.flatnonzero(np.isin(subjects, iv0["inner_val_subjects"]))
                seed_c = 29 if cam_winner.endswith("seed29") else 11
                random.seed(seed_c); np.random.seed(seed_c); torch.manual_seed(seed_c)
                ch_mean = np.zeros((1, 7, 1), dtype=np.float32); ch_std = np.ones((1, 7, 1), dtype=np.float32)
                for cc in range(7):
                    vals = X_seq[itr_i, cc, :][np.isfinite(X_seq[itr_i, cc, :])]
                    ch_mean[0, cc, 0] = float(np.mean(vals)) if len(vals) else 0.0
                    ch_std[0, cc, 0] = max(float(np.std(vals)), 1e-6) if len(vals) else 1.0
                def norm_s(X):
                    Xn = (X - ch_mean) / ch_std
                    return np.where(np.isfinite(Xn), Xn, 0.0).astype(np.float32)
                xt = torch.from_numpy(norm_s(X_seq[itr_i]))
                xv = torch.from_numpy(norm_s(X_seq[iva_i]))
                q_tr = (1.0 - alpha) * y[itr_i].astype(np.float32) + alpha * p_teacher_oof_rem[itr_i].astype(np.float32)
                qt = torch.from_numpy(np.stack([1.0 - q_tr, q_tr], axis=1))
                wt = torch.from_numpy(compute_person_class_weights(y[itr_i], subjects[itr_i]).astype(np.float32))
                mod_c = CameraA4CNN1D(in_ch=7)
                opt_c = torch.optim.Adam(mod_c.parameters(), lr=LR, weight_decay=1e-4)
                gen_c = torch.Generator().manual_seed(seed_c)
                b_sc, b_br, b_thr, b_st, no_i = -1.0, 1e9, 0.5, None, 0
                for ep in range(1, MAX_EPOCHS + 1):
                    mod_c.train()
                    order = torch.randperm(len(xt), generator=gen_c)
                    for bi in range(0, len(xt), BATCH_SIZE):
                        ix = order[bi : bi + BATCH_SIZE]
                        opt_c.zero_grad()
                        lp = torch.log_softmax(mod_c(xt[ix]), dim=-1)
                        loss = (-(qt[ix] * lp).sum(dim=-1) * wt[ix]).mean()
                        loss.backward()
                        opt_c.step()
                    mod_c.eval()
                    with torch.no_grad():
                        vp = torch.softmax(mod_c(xv), dim=-1)[:, 1].numpy()
                    th, _, vm = select_threshold_s9(y[iva_i], vp, subjects[iva_i])
                    if (vm["person_ba"] > b_sc + 1e-4) or (abs(vm["person_ba"] - b_sc) <= 1e-4 and vm["person_brier"] < b_br - 1e-5):
                        b_sc, b_br, b_thr = vm["person_ba"], vm["person_brier"], th
                        b_st = {k: v.detach().cpu().clone() for k, v in mod_c.state_dict().items()}
                        no_i = 0
                    else:
                        no_i += 1
                        if no_i >= PATIENCE:
                            break
                mod_c.load_state_dict(b_st)
                pC_te = predict_a4(mod_c, X_seq[te_idx], ch_mean, ch_std)
                probs_C[te_idx] = pC_te; preds_C[te_idx] = (pC_te >= b_thr).astype(int)
                torch.save({"state_dict": mod_c.state_dict(), "ch_mean": ch_mean, "ch_std": ch_std, "threshold": b_thr, "heldout": heldout, "alpha": alpha, "camera_features_only": True}, s5_models_dir / f"C_student_hold{heldout}.pt")

        with (OUT / "teacher_oof.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(oof_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(oof_csv_rows)

        res_C, pp_C = evaluate_outer_predictions(y, probs_C, preds_C, subjects)
        gate_C = check_gate(res_C, res_A, contract["evaluation_and_gates"]["gate_student_C_vs_A"])
        print("\n================ S5 STUDENT C vs CAMERA A ================", flush=True)
        print(f"  A (Camera_A): person_BA={res_A['person_ba']:.4f}, rec={res_A['person_recall']:.4f}, fpr={res_A['person_fpr']:.4f}, brier={res_A['person_brier']:.4f}", flush=True)
        print(f"  C (Student) : person_BA={res_C['person_ba']:.4f}, rec={res_C['person_recall']:.4f}, fpr={res_C['person_fpr']:.4f}, brier={res_C['person_brier']:.4f}", flush=True)
        print("  Gate C vs A:", json.dumps(gate_C, indent=2), flush=True)
        s5_outcome = {
            "executed": True,
            "alpha": alpha,
            "soft_lr_alpha0_equiv_max_diff": eq_diff,
            "student_C_summary": res_C,
            "student_C_per_person": pp_C,
            "gate_C_vs_A": gate_C,
            "keep_student_C": gate_C["passed"],
        }

    # Save unified predictions.csv, metrics_by_person.csv, and results.json
    final_preds = []
    for i in range(N):
        row = {
            "source": "DROZY",
            "person_id": f"drozy_{int(subjects[i]):02d}",
            "subject": int(subjects[i]),
            "key": str(keys[i]),
            "sample_id": str(sample_ids[i]),
            "label_source": "DROZY_pvt_rt_lapse500ms",
            "y_true": int(y[i]),
            "outer_heldout_fold": int(subjects[i]),
            "prob_A": round(float(probs_A[i]), 6), "pred_A": int(preds_A[i]),
            "prob_B": round(float(probs_B[i]), 6), "pred_B": int(preds_B[i]),
            "prob_T": round(float(probs_T[i]), 6), "pred_T": int(preds_T[i]),
            "prob_T_E2_seed11": round(float(vr_s11["probs_T"][i]), 6),
            "prob_T_E2_seed29": round(float(vr_s29["probs_T"][i]), 6),
            "prob_T_E0_short": round(float(vr_det["probs_T"][i]), 6),
        }
        if probs_C is not None:
            row["prob_C"] = round(float(probs_C[i]), 6)
            row["pred_C"] = int(preds_C[i])
        final_preds.append(row)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(final_preds[0].keys()))
        w.writeheader()
        w.writerows(final_preds)

    all_pp = (
        [{"model": f"A_{cam_winner}", **r} for r in pp_A]
        + [{"model": f"B_{chosen_eeg}", **r} for r in pp_B]
        + [{"model": f"T_fusion_{chosen_eeg}", **r} for r in pp_T]
    )
    if s5_outcome["executed"]:
        all_pp += [{"model": f"C_student_{cam_winner}", **r} for r in s5_outcome["student_C_per_person"]]
    with (OUT / "metrics_by_person.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_pp[0].keys()))
        w.writeheader()
        w.writerows(all_pp)

    results = {
        "n_paired_dev_samples": N,
        "n_paired_dev_pos": int(y.sum()),
        "camera_A_selected": cam_winner,
        "eeg_B_selected": chosen_eeg,
        "best_teacher_role_by_inner_val": best_teacher_role,
        "paired_outer_summary": {"A": res_A, "B": res_B, "T": res_T},
        "all_teacher_variants_summary": {
            ename: {"B": vr["res_B"], "T": vr["res_T"], "fusion_weights": vr["fusion_weights"]}
            for ename, vr in variant_results.items()
        },
        "fusion_weights_per_fold": best_vr["fusion_weights"],
        "teacher_vs_A_per_person_deltas": subj_deltas,
        "teacher_vs_A_person_counts": {"improved": n_improved, "degraded": n_degraded, "tied": n_tied},
        "gate_S5_teacher_vs_A": gate_s5,
        "S5_distillation": s5_outcome,
        "final_selected_camera_model": (f"C_student_{cam_winner}" if s5_outcome.get("keep_student_C") else f"A_{cam_winner}"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nS4/S5 COMPLETE in {results['elapsed_s']}s! Final selected model = {results['final_selected_camera_model']}", flush=True)


if __name__ == "__main__":
    main()
