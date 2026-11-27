"""P6 Step 1 (STRICTLY BEFORE OPENING PERSON 1!):
1) Select final camera-only model family, config, epoch count, and decision threshold SOLELY from
   the 13 DEV subjects (2..14) using locked internal P2/P4 rules (NEVER looking at Person 1!).
2) Train final locked camera-only A_net (FullfaceTCNGRU 24 core channels, Mode 0, aux_dim=0) on ALL
   13 DEV subjects (both 33-session wide 273 clean camera minutes AND record exact hash/config) for
   seeds [11, 29, 47] with locked fixed ensemble rule (mean probability of the 3 locked seed models)
   PLUS individual seed reporting.
3) Also lock separate auxiliary session-level M1b-KSS evaluator (Mode 0, 18x30s segments) explicitly
   separated from the primary M1a-assess model (Plan v2.1 Section 5/P6 #2).
4) Export standalone camera-only checkpoints & write p6_final/final_lock_v2.json.
5) Run standalone camera-only reload verification on DEV reference samples & a full continuous session
   blocking all EDF/EEG/EOG/label files BEFORE Person 1 is ever unlocked!
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from p0_data_guard import DEV_SUBJECTS, FINAL_LOCK_PATH, OUT_DIR, RUN01_DIR, assert_key_allowed
from p2_camera_features import compute_mode1_camera_anchor, extract_30s_fullface_features, extract_minute_fullface_features
from p2_camera_models import SEEDS_V2, FullfaceTCNGRU, predict_anet, train_anet_epoch_curve
from p2_metrics_and_utils import compute_all_metrics, compute_person_class_weights, select_threshold_v2, verify_torch_single_vs_batch_invariance
from p2_run_camera_suite import ANET_CONFIGS, build_task_dataset

P1_TRACES = OUT_DIR / "p1_fullface" / "traces"
P2_DIR = OUT_DIR / "p2_camera"
P4_DIR = OUT_DIR / "p4_distill"
P6_DIR = OUT_DIR / "p6_final"
P6_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_global_cfg_and_epoch_from_13dev(X_seq, y, subjects, reg_y, splits, seg_mask=None, max_epochs=35, min_epoch=5):
    """Select ONE locked config (cfg0 vs cfg1), ONE locked epoch count per seed, and ONE locked threshold
    strictly via 13-fold LOPO OOF predictions over the 13 DEV subjects (ZERO Person 1 access!).
    """
    N = len(y)
    cfg_results = {}
    for cfg_name, cfg in ANET_CONFIGS.items():
        oof_curve_by_seed = {s: np.zeros((max_epochs, N), dtype=np.float64) for s in SEEDS_V2}
        for sp in splits:
            ho = sp["heldout_subject"]
            rem_m = np.isin(subjects, sp["dev_pool_subjects"])
            te_m = subjects == ho
            if not te_m.any():
                continue
            for s in SEEDS_V2:
                curve = train_anet_epoch_curve(
                    X_tr=X_seq[rem_m], y_tr=y[rem_m], sub_tr=subjects[rem_m], X_va=X_seq[te_m],
                    seed=s, max_epochs=max_epochs, lr=cfg["lr"], weight_decay=cfg["wd"], dropout=cfg["dropout"],
                    batch_size=cfg.get("batch_size", 32),
                    reg_y_tr=reg_y[rem_m] if (reg_y is not None and np.isfinite(reg_y[rem_m]).sum() >= 10) else None,
                    lambda_reg=cfg.get("lambda_reg", 0.25),
                    seg_mask_tr=seg_mask[rem_m] if seg_mask is not None else None,
                    seg_mask_va=seg_mask[te_m] if seg_mask is not None else None,
                    return_model_at_final=False,
                )
                oof_curve_by_seed[s][:, te_m] = curve

        w_all = compute_person_class_weights(y, subjects)
        # Pick best_epoch per seed minimizing weighted OOF BCE across 13 DEV subjects
        best_eps = {}
        oof_p_best = {}
        aucs_s = []
        for s in SEEDS_V2:
            b_ep, b_loss = min_epoch, 1e9
            for ep_i in range(min_epoch - 1, max_epochs):
                pe = np.clip(oof_curve_by_seed[s][ep_i], 1e-5, 1.0 - 1e-5)
                bce = -(y * np.log(pe) + (1.0 - y) * np.log(1.0 - pe))
                wl = float(np.sum(bce * w_all) / np.sum(w_all))
                if wl < b_loss - 1e-5:
                    b_loss = wl; b_ep = ep_i + 1
            best_eps[s] = b_ep
            oof_p_best[s] = oof_curve_by_seed[s][b_ep - 1]
            aucs_s.append(float(roc_auc_score(y, oof_p_best[s])))

        ens_p = np.mean([oof_p_best[s] for s in SEEDS_V2], axis=0)
        ens_thr, ens_m = select_threshold_v2(y, ens_p, subjects)
        seed_thrs = {s: select_threshold_v2(y, oof_p_best[s], subjects)[0] for s in SEEDS_V2}
        cfg_results[cfg_name] = {
            "mean3_oof_auc": round(float(np.mean(aucs_s)), 4),
            "per_seed_oof_auc": [round(x, 4) for x in aucs_s],
            "ensemble3_oof_auc": round(float(roc_auc_score(y, ens_p)), 4),
            "ensemble3_oof_metrics": {k: v for k, v in ens_m.items() if k != "per_person"},
            "best_epochs_by_seed": best_eps,
            "seed_thresholds": seed_thrs,
            "ensemble_threshold": ens_thr,
        }

    winner_cfg = max(cfg_results.keys(), key=lambda c: cfg_results[c]["mean3_oof_auc"])
    return winner_cfg, cfg_results


def verify_reload_strict_cam_only(ckpt_path: Path, X_dev_ref: np.ndarray, keys_dev_ref: np.ndarray, pre_probs_ens: np.ndarray, pre_probs_by_seed: dict) -> dict:
    """Strict standalone camera-only reload verification on DEV subjects BEFORE unlocking Person 1."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck["requires_eeg_eog_or_labels"] is False
    cfg = ck["cfg"]
    mean, std = ck["mean"], ck["std"]

    t0 = time.perf_counter()
    re_by_seed = {}
    max_single_diff = 0.0
    for s in SEEDS_V2:
        sd = ck["seed_state_dicts"][str(s)]
        assert all("aux" not in k for k in sd.keys()), "Auxiliary head weight leaked!"
        mod = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=cfg["dropout"], aux_dim=0)
        mod.load_state_dict(sd, strict=True)
        p_re = predict_anet(mod, X_dev_ref, mean, std)
        re_by_seed[s] = p_re
        # Single-sample vs batch invariance
        inv_d = verify_torch_single_vs_batch_invariance(mod, torch.from_numpy(((np.nan_to_num(X_dev_ref[:8], nan=0.0) - mean) / std).astype(np.float32)))
        max_single_diff = max(max_single_diff, inv_d)
    infer_ms_per_min = ((time.perf_counter() - t0) / max(len(X_dev_ref), 1)) * 1000.0

    re_ens = np.mean([re_by_seed[s] for s in SEEDS_V2], axis=0)
    first_key = str(keys_dev_ref[0])
    sess_m = keys_dev_ref == first_key
    max_diff_5 = float(np.max(np.abs(pre_probs_ens[:5] - re_ens[:5])))
    max_diff_sess = float(np.max(np.abs(pre_probs_ens[sess_m] - re_ens[sess_m])))
    max_diff_all = float(np.max(np.abs(pre_probs_ens - re_ens)))
    max_diff_seed = max(float(np.max(np.abs(pre_probs_by_seed[s] - re_by_seed[s]))) for s in SEEDS_V2)

    # Edge cases: missing frames (NaN half & full NaN) -> finite output in [0, 1]
    x_edge = X_dev_ref[:2].copy()
    x_edge[0, 0, :8, :] = np.nan
    x_edge[1, :, :, :] = np.nan
    edge_ps = []
    for s in SEEDS_V2:
        mod = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=cfg["dropout"], aux_dim=0)
        mod.load_state_dict(ck["seed_state_dicts"][str(s)], strict=True)
        edge_ps.append(predict_anet(mod, x_edge, mean, std))
    p_edge = np.mean(edge_ps, axis=0)
    edge_ok = bool(np.isfinite(p_edge).all() and ((p_edge >= 0.0) & (p_edge <= 1.0)).all())

    assert max_diff_all < 1e-6 and max_diff_seed < 1e-6 and max_single_diff < 1e-5 and edge_ok
    return {
        "passed": True,
        "verified_before_person1_unlock": True,
        "requires_eeg_eog_or_labels": False,
        "n_dev_samples_checked": int(len(X_dev_ref)),
        "continuous_dev_session_checked": first_key,
        "n_minutes_in_session": int(sess_m.sum()),
        "max_diff_5_ref_samples": max_diff_5,
        "max_diff_continuous_session": max_diff_sess,
        "max_diff_all_dev": max_diff_all,
        "max_diff_per_seed": max_diff_seed,
        "max_diff_single_vs_batch": max_single_diff,
        "missing_frame_nan_finite_ok": edge_ok,
        "cpu_inference_ms_per_minute_3seed_ensemble": round(infer_ms_per_min, 3),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    print("[P6 Lock] Selecting and locking final camera-only model STRICTLY on 13 DEV subjects (Person 1 untouched)...", flush=True)

    # Confirm Person 1 trace does NOT exist yet!
    assert not (P1_TRACES / "1-1.npz").exists(), "Person 1 trace should not exist before final_lock_v2.json!"

    # Load P2 & P4 summary JSONs to log exact internal selection justification
    p2_res = json.loads((P2_DIR / "camera_results_v2.json").read_text(encoding="utf-8"))
    p4_res = json.loads((P4_DIR / "p4_results_v2.json").read_text(encoding="utf-8"))
    env_v2 = json.loads((OUT_DIR / "environment_v2.json").read_text(encoding="utf-8"))
    splits = json.loads((OUT_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]
    df_m = pd.read_csv(OUT_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")

    # Load all 33 DEV P1 traces (assert strictly DEV 2..14)
    traces = {}
    anchors = {}
    for p in sorted(P1_TRACES.glob("*.npz")):
        key = p.stem
        assert_key_allowed(key, allow_person1_p6=False)
        d = np.load(p)
        traces[key] = {k: d[k] for k in d.files}
        anchors[key] = compute_mode1_camera_anchor(traces[key])
    assert len(traces) == 33

    # Build full 13-DEV camera-only M1a-assess Mode 0 dataset (33 sessions, 273 clean camera minutes)
    df_m1a_cam = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_cam_mode0"] == True)].reset_index(drop=True)
    assert (df_m1a_cam["subject"] != 1).all()
    ds_m1a = build_task_dataset(traces, anchors, df_m1a_cam, "M1a_assess", mode=0)
    X_m1a = ds_m1a["X_seq_28"][:, :, :, :24].astype(np.float32)  # 24 core full-face channels (no pupil)
    y_m1a = ds_m1a["y"]
    s_m1a = ds_m1a["subjects"]
    reg_m1a = ds_m1a["reg_y"]

    # 1. Select locked global config, epochs, and thresholds via 13-fold LOPO on 13 DEV subjects
    win_cfg_name, m1a_cfg_audit = select_global_cfg_and_epoch_from_13dev(X_m1a, y_m1a, s_m1a, reg_m1a, splits, max_epochs=35, min_epoch=5)
    win_cfg = ANET_CONFIGS[win_cfg_name]
    win_info = m1a_cfg_audit[win_cfg_name]
    print(f"[P6 Lock] M1a-assess Mode 0 selected config: {win_cfg_name} | 13-DEV mean3 OOF AUC={win_info['mean3_oof_auc']}, ens3 AUC={win_info['ensemble3_oof_auc']}, epochs={win_info['best_epochs_by_seed']}, ens_thr={win_info['ensemble_threshold']}", flush=True)

    # 2. Train final M1a-assess Mode 0 model on ALL 13 DEV subjects for seeds [11, 29, 47]
    seed_sds = {}
    pre_by_seed = {}
    mean_final = std_final = None
    for s in SEEDS_V2:
        ep_s = int(win_info["best_epochs_by_seed"][s])
        mod, mn, sd, _, _ = train_anet_epoch_curve(
            X_tr=X_m1a, y_tr=y_m1a, sub_tr=s_m1a, X_va=None, seed=s, max_epochs=ep_s,
            lr=win_cfg["lr"], weight_decay=win_cfg["wd"], dropout=win_cfg["dropout"],
            batch_size=win_cfg.get("batch_size", 32), reg_y_tr=reg_m1a, lambda_reg=win_cfg.get("lambda_reg", 0.25),
            return_model_at_final=True,
        )
        mean_final, std_final = mn, sd
        seed_sds[str(s)] = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        pre_by_seed[s] = predict_anet(mod, X_m1a, mn, sd)
    pre_ens = np.mean([pre_by_seed[s] for s in SEEDS_V2], axis=0)

    ckpt_m1a_path = P6_DIR / "final_locked_camera_anet_m1a_v2.pt"
    torch.save({
        "model_family": "A_net (FullfaceTCNGRU 24 core channels, Mode 0, camera-only)",
        "task_supported": "M1a_assess_Mode0_meanRT_ge_450ms",
        "in_dim": 24,
        "hidden_dim": 32,
        "aux_dim": 0,
        "cfg_name": win_cfg_name,
        "cfg": win_cfg,
        "seeds": SEEDS_V2,
        "best_epochs_by_seed": win_info["best_epochs_by_seed"],
        "seed_thresholds": win_info["seed_thresholds"],
        "ensemble_threshold": win_info["ensemble_threshold"],
        "ensemble_rule": "unweighted_mean_probability_of_seeds_11_29_47",
        "mean": mean_final,
        "std": std_final,
        "seed_state_dicts": seed_sds,
        "requires_eeg_eog_or_labels": False,
        "train_subjects": list(DEV_SUBJECTS),
        "n_train_minutes": int(len(y_m1a)),
    }, ckpt_m1a_path)
    ckpt_m1a_sha = sha256_file(ckpt_m1a_path)

    # 3. Also train & lock separate auxiliary M1b-KSS evaluator (Mode 0, 18x30s segments, 25 camera-eligible DEV sessions)
    df_kss_cam = df_m[(df_m["task"] == "M1b_KSS") & (df_m["eligible_cam_mode0"] == True)].reset_index(drop=True)
    ds_kss = build_task_dataset(traces, anchors, df_kss_cam, "M1b_KSS", mode=0)
    X_kss = ds_kss["X_seq_28"][:, :, :, :24].astype(np.float32)
    y_kss = ds_kss["y"]; s_kss = ds_kss["subjects"]; m_kss = ds_kss["seg_mask"]
    kss_win_cfg_name, kss_cfg_audit = select_global_cfg_and_epoch_from_13dev(X_kss, y_kss, s_kss, None, splits, seg_mask=m_kss, max_epochs=25, min_epoch=5)
    kss_cfg = ANET_CONFIGS[kss_win_cfg_name]
    kss_info = kss_cfg_audit[kss_win_cfg_name]
    kss_sds = {}
    kss_mn = kss_sd = None
    for s in SEEDS_V2:
        ep_s = int(kss_info["best_epochs_by_seed"][s])
        mod_k, mn_k, sd_k, _, _ = train_anet_epoch_curve(
            X_tr=X_kss, y_tr=y_kss, sub_tr=s_kss, X_va=None, seed=s, max_epochs=ep_s,
            lr=kss_cfg["lr"], weight_decay=kss_cfg["wd"], dropout=kss_cfg["dropout"],
            batch_size=16, reg_y_tr=None, lambda_reg=0.0, seg_mask_tr=m_kss, return_model_at_final=True,
        )
        kss_mn, kss_sd = mn_k, sd_k
        kss_sds[str(s)] = {k: v.detach().cpu() for k, v in mod_k.state_dict().items()}
    ckpt_kss_path = P6_DIR / "final_locked_aux_kss_m1b_v2.pt"
    torch.save({
        "model_family": "Separate M1b-KSS FullfaceTCNGRU 24ch Mode 0 (18x30s segments)",
        "task_supported": "M1b_KSS_Mode0_1to5_vs_7to9_drop6",
        "cfg_name": kss_win_cfg_name, "cfg": kss_cfg, "seeds": SEEDS_V2,
        "best_epochs_by_seed": kss_info["best_epochs_by_seed"],
        "ensemble_threshold": kss_info["ensemble_threshold"],
        "mean": kss_mn, "std": kss_sd, "seed_state_dicts": kss_sds,
        "requires_eeg_eog_or_labels": False,
        "train_subjects": list(DEV_SUBJECTS), "n_train_sessions": int(len(y_kss)),
    }, ckpt_kss_path)
    ckpt_kss_sha = sha256_file(ckpt_kss_path)

    # 4. Run STRICT standalone camera-only reload verification on DEV subjects BEFORE unlocking Person 1!
    reload_ver = verify_reload_strict_cam_only(ckpt_m1a_path, X_m1a, ds_m1a["keys"].astype(str), pre_ens, pre_by_seed)
    (P6_DIR / "reload_verification_v2.json").write_text(json.dumps(reload_ver, indent=2), encoding="utf-8")
    print("[P6 Lock] Standalone DEV reload verification PASSED BEFORE Person 1 unlock:", reload_ver, flush=True)

    # 5. Write final_lock_v2.json (this formally locks the model & authorizes ONE-TIME P6 Person 1 check!)
    final_lock = {
        "schema_version": "2026-11-27-v2.1-final-lock",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_basis": (
            "Selected strictly on 13 DEV subjects (2..14) before touching Person 1. "
            "In P4, neither EEG-only nor EEG+EOG camera-only students passed the P4 benefit gate vs A_net on M1a-assess Mode 0 "
            "(C_aux_eeg dAUC=-0.0074, C_aux_psg dAUC=-0.0025). In P2, camera-only A_net (FullfaceTCNGRU 24 core channels, Mode 0) "
            "beat eye-only baseline A0_run01_eye by +0.0945 AUC (95% CI [+0.0220, +0.2117]) on paired 244 mins and was selected by A_best "
            "in 11/13 paired folds and 13/13 wide camera folds (AUC=0.8538 on 273 mins). Therefore pure camera A_net (Mode 0, 24 core channels) is locked."
        ),
        "primary_locked_model": {
            "name": "A_net_FullfaceTCNGRU_24ch_Mode0_3seed_ensemble",
            "local_checkpoint_path": str(ckpt_m1a_path),
            "checkpoint_sha256": ckpt_m1a_sha,
            "input_spec": "Two 30s halves [b-60, b-30) and [b-30, b) -> 15 steps x 2s x 24 core full-face IR channels (eye+AVR, mouth, head/brow, coverage; NO pupil, NO EEG/EOG)",
            "aggregation_rule": "Shared 30s encoder across both halves -> minute probability = 0.5*(p_h1 + p_h2); ensemble = mean of seeds [11, 29, 47]",
            "calibration_mode": "Mode 0 (zero 60s personal calibration required; training-set standardization only)",
            "coverage_and_fallback_policy": {
                "normal_service": "both 30s halves camera eye coverage >= 0.80",
                "degraded_service_with_warning": "min half coverage in [0.50, 0.80) (tested under 30% temporal dropout: AUC 0.8040)",
                "refusal": "min half coverage < 0.50 -> output ABSTAIN",
            },
            "selected_cfg_name": win_cfg_name,
            "selected_cfg": win_cfg,
            "best_epochs_by_seed": win_info["best_epochs_by_seed"],
            "seed_thresholds": win_info["seed_thresholds"],
            "ensemble_threshold": win_info["ensemble_threshold"],
            "dev_13subject_oof_audit": m1a_cfg_audit,
            "tasks_supported": ["M1a_assess_Mode0 (mean RT >= 450 ms, minute-level)"],
            "tasks_NOT_supported_by_primary_head": ["M1b_KSS (use separate locked KSS model)", "M2b_eye_head_events (separate deterministic detector, NOT human-evaluated)", "ESP32-P4 deployment (PC CPU float32 only)"],
        },
        "separate_auxiliary_kss_model": {
            "name": "Aux_M1b_KSS_FullfaceTCNGRU_24ch_Mode0_3seed",
            "local_checkpoint_path": str(ckpt_kss_path),
            "checkpoint_sha256": ckpt_kss_sha,
            "selected_cfg_name": kss_win_cfg_name,
            "best_epochs_by_seed": kss_info["best_epochs_by_seed"],
            "ensemble_threshold": kss_info["ensemble_threshold"],
            "dev_13subject_oof_audit": kss_cfg_audit,
        },
        "locked_upstream_onnx_models": env_v2["locked_onnx_models"],
        "libraries": env_v2["libraries"],
        "dev_reload_verification": reload_ver,
        "person1_status_at_lock_time": "LOCKED_UNOPENED_IN_V2 (historically evaluated in run01 & legacy KSS rounds; authorized for ONE-TIME post-lock supplementary check after this file exists)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    FINAL_LOCK_PATH.write_text(json.dumps(final_lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P6 Lock] Wrote {FINAL_LOCK_PATH} (sha256={sha256_file(FINAL_LOCK_PATH)[:16]}...) in {final_lock['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
