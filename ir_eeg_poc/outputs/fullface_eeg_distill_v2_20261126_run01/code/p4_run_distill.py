"""P4: Camera-Only Student Training (C_aux_eeg, C_aux_psg, C_aux_shifted_control,
conditional C_full_kd_eeg / C_full_kd_psg) with exact same A_net architecture, inputs, splits,
3 seeds [11, 29, 47], and selection budget as P2.
Checks Plan v2.1 Section 5/P4 Benefit Gate vs A_net (and compares vs A_best & A_tab),
plus standalone camera-only inference verification (head_aux stripped, zero EEG/EDF/label access, <1e-6 diff).
Strictly DEV subjects 2..14 ONLY (Person 1 blocked).
"""
import concurrent.futures
import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from p0_data_guard import OUT_DIR
from p2_camera_models import (
    SEEDS_V2,
    FullfaceTCNGRU,
    fit_eval_anet_outer_fold,
    predict_anet,
)
from p2_metrics_and_utils import (
    compute_all_metrics,
    multi_seed_paired_bootstrap_ci,
)
from p2_run_camera_suite import ANET_CONFIGS

P2_DIR = OUT_DIR / "p2_camera"
P3_DIR = OUT_DIR / "p3_eeg_teacher"
P4_DIR = OUT_DIR / "p4_distill"
P4_MODELS = P4_DIR / "models"
P4_MODELS.mkdir(parents=True, exist_ok=True)


def build_within_session_shifted_aux(aux_eeg: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Plan v2.1 Section 5/P4 mechanism control:
    Circularly shift EEG auxiliary targets WITHIN each session by floor(len/2) minutes (~4-5 min),
    preserving temporal smoothness while breaking true frame-to-EEG pairing.
    """
    out = np.copy(aux_eeg)
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        if len(idx) >= 2:
            shift = max(1, len(idx) // 2)
            out[idx] = np.roll(aux_eeg[idx], shift=shift, axis=0)
    return out


def _student_worker(args):
    torch.set_num_threads(2)
    (
        X_seq, y, subjects, reg_y, aux_y, lambda_aux,
        kd_inner_oof, kd_full_rem, lambda_kd,
        sp, seed, branch_name, cfg_name, cfg, max_ep,
    ) = args
    res = fit_eval_anet_outer_fold(
        X=X_seq,
        y=y,
        subjects=subjects,
        split_entry=sp,
        seed=seed,
        cfg=cfg,
        reg_y=reg_y,
        aux_y=aux_y,
        lambda_aux=lambda_aux,
        kd_soft_inner_oof=kd_inner_oof,
        kd_soft_full_rem=kd_full_rem,
        lambda_kd=lambda_kd,
        seg_mask=None,
        min_epoch=5,
        max_epochs=max_ep,
    )
    # Strip auxiliary head for standalone camera-only state_dict export verification
    mod = res["model"]
    # Record reference probabilities BEFORE stripping aux head
    te_m = subjects == sp["heldout_subject"]
    p_before = res["te_probs"].copy()
    mod.strip_auxiliary_head()
    p_after = predict_anet(mod, X_seq[te_m], res["mean"], res["std"])
    strip_diff = float(np.max(np.abs(p_before - p_after)))
    assert strip_diff < 1e-6, f"Auxiliary head stripping changed predictions! diff={strip_diff}"

    return {
        "branch": branch_name,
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
        "strip_diff": strip_diff,
        "state_dict_cam_only": {k: v.detach().cpu() for k, v in mod.state_dict().items()},
        "mean": res["mean"],
        "std": res["std"],
    }


def evaluate_p4_benefit_gate(
    cand_probs_s: dict,
    cand_preds_s: dict,
    anet_probs_s: dict,
    anet_preds_s: dict,
    y: np.ndarray,
    subjects: np.ndarray,
) -> dict:
    """Plan v2.1 Section 5/P4 EXACT Benefit Gate vs A_net on M1a-assess Mode 0:
      - Mean 3-seed: delta_AUC >= +0.015 AND delta_person_BA >= +0.020
      - All 3/3 seeds: delta_AUC > 0 AND delta_person_BA > 0
      - Each seed: delta_person_FPR <= +0.020 AND mean 3-seed delta_person_Brier <= 0
      - Plus 5,000 person-bootstrap 95% CI on delta_AUC (ci_lo > 0 -> statistically supported on dev set).
    """
    per_seed = {}
    for s in SEEDS_V2:
        mc = compute_all_metrics(y, cand_probs_s[s], cand_preds_s[s], subjects)
        ma = compute_all_metrics(y, anet_probs_s[s], anet_preds_s[s], subjects)
        per_seed[str(s)] = {
            "c_auc": mc["pooled_auc"], "a_auc": ma["pooled_auc"],
            "d_auc": round(mc["pooled_auc"] - ma["pooled_auc"], 4),
            "c_ba": mc["person_ba"], "a_ba": ma["person_ba"],
            "d_ba": round(mc["person_ba"] - ma["person_ba"], 4),
            "c_fpr": mc["person_fpr"], "a_fpr": ma["person_fpr"],
            "d_fpr": round(mc["person_fpr"] - ma["person_fpr"], 4),
            "c_brier": mc["person_brier"], "a_brier": ma["person_brier"],
            "d_brier": round(mc["person_brier"] - ma["person_brier"], 4),
        }
    mean_d_auc = float(np.mean([per_seed[str(s)]["d_auc"] for s in SEEDS_V2]))
    mean_d_ba = float(np.mean([per_seed[str(s)]["d_ba"] for s in SEEDS_V2]))
    mean_d_brier = float(np.mean([per_seed[str(s)]["d_brier"] for s in SEEDS_V2]))
    all3_auc_gt0 = all(per_seed[str(s)]["d_auc"] > 0.0 for s in SEEDS_V2)
    all3_ba_gt0 = all(per_seed[str(s)]["d_ba"] > 0.0 for s in SEEDS_V2)
    all3_fpr_ok = all(per_seed[str(s)]["d_fpr"] <= 0.020 for s in SEEDS_V2)

    gate_pass = bool(
        (mean_d_auc >= 0.015)
        and (mean_d_ba >= 0.020)
        and all3_auc_gt0
        and all3_ba_gt0
        and all3_fpr_ok
        and (mean_d_brier <= 0.0)
    )
    boot = multi_seed_paired_bootstrap_ci(
        y,
        [cand_probs_s[s] for s in SEEDS_V2], [cand_preds_s[s] for s in SEEDS_V2],
        [anet_probs_s[s] for s in SEEDS_V2], [anet_preds_s[s] for s in SEEDS_V2],
        subjects, n_boot=5000, seed=2029,
    )
    stat_confirmed = bool(gate_pass and boot["delta_auc_ci_lower_gt_0"])
    if stat_confirmed:
        verdict = "GATE_PASSED_AND_DEV_STATISTICALLY_SUPPORTED"
    elif gate_pass:
        verdict = "GATE_PASSED_PROMISING_CI_CONTAINS_ZERO"
    else:
        verdict = "GATE_NOT_PASSED"

    return {
        "gate_pass": gate_pass,
        "statistically_supported_ci_lo_gt_0": stat_confirmed,
        "verdict": verdict,
        "mean_d_auc": round(mean_d_auc, 4),
        "mean_d_ba": round(mean_d_ba, 4),
        "mean_d_brier": round(mean_d_brier, 4),
        "all3_auc_gt0": all3_auc_gt0,
        "all3_ba_gt0": all3_ba_gt0,
        "all3_fpr_le_0p02": all3_fpr_ok,
        "per_seed": per_seed,
        "bootstrap_5000_vs_A_net": boot,
    }


def standalone_camera_only_reload_verify(bundle_sample: dict, X_seq_ref: np.ndarray, keys_ref: np.ndarray) -> dict:
    """Plan v2.1 Section 5/P4 standalone camera-only inference verification:
    - Saves pure camera-only checkpoint (head_aux already stripped, zero EEG/EOG/label keys).
    - Reloads into a fresh FullfaceTCNGRU(aux_dim=0) model.
    - Verifies >= 5 reference samples AND one full continuous session (all minutes of one session) match < 1e-6.
    - Verifies edge cases: reset/missing frames (all NaN half -> finite output), single-sample vs batch invariance < 1e-6.
    """
    ckpt_path = P4_MODELS / "verify_cam_only_student_tmp.pt"
    cam_only_keys = [k for k in bundle_sample["state_dict_cam_only"].keys()]
    assert all("aux" not in k for k in cam_only_keys), f"Auxiliary weights leaked into camera-only checkpoint: {cam_only_keys}"

    torch.save({
        "state_dict": bundle_sample["state_dict_cam_only"],
        "mean": bundle_sample["mean"],
        "std": bundle_sample["std"],
        "cfg": bundle_sample["cfg"],
        "threshold": bundle_sample["threshold"],
        "requires_eeg_eog_or_labels": False,
    }, ckpt_path)

    # Pre-export reference predictions
    m_pre = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=bundle_sample["cfg"]["dropout"], aux_dim=0)
    m_pre.load_state_dict(bundle_sample["state_dict_cam_only"])
    p_pre = predict_anet(m_pre, X_seq_ref, bundle_sample["mean"], bundle_sample["std"])

    # Fresh reload from disk
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_re = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=ck["cfg"]["dropout"], aux_dim=0)
    m_re.load_state_dict(ck["state_dict"], strict=True)
    p_re = predict_anet(m_re, X_seq_ref, ck["mean"], ck["std"])

    # Check >=5 reference samples AND full continuous session (first session in X_seq_ref)
    first_key = keys_ref[0]
    sess_m = keys_ref == first_key
    max_diff_all = float(np.max(np.abs(p_pre - p_re)))
    max_diff_5ref = float(np.max(np.abs(p_pre[:5] - p_re[:5])))
    max_diff_sess = float(np.max(np.abs(p_pre[sess_m] - p_re[sess_m])))

    # Single-sample vs batch check on reloaded model
    single_diffs = [abs(float(predict_anet(m_re, X_seq_ref[i : i + 1], ck["mean"], ck["std"])[0]) - float(p_re[i])) for i in range(min(8, len(X_seq_ref)))]
    max_single_diff = max(single_diffs)

    # Missing-frame / NaN robustness check
    x_nan = X_seq_ref[:2].copy()
    x_nan[0, :, :6, :] = np.nan
    x_nan[1, :, :, :] = np.nan
    p_nan = predict_anet(m_re, x_nan, ck["mean"], ck["std"])
    nan_finite = bool(np.isfinite(p_nan).all() and ((p_nan >= 0.0) & (p_nan <= 1.0)).all())

    assert max_diff_all < 1e-6 and max_single_diff < 1e-6 and nan_finite
    return {
        "passed": True,
        "aux_weights_present": False,
        "n_ref_samples_checked": int(min(5, len(X_seq_ref))),
        "continuous_session_checked": str(first_key),
        "n_minutes_in_continuous_session": int(sess_m.sum()),
        "max_diff_5ref": max_diff_5ref,
        "max_diff_continuous_session": max_diff_sess,
        "max_diff_single_vs_batch": max_single_diff,
        "missing_frames_finite_valid_prob": nan_finite,
    }


def main():
    t0 = time.perf_counter()
    print("[P4] Starting Camera-Only Student Suite (AUX-core, Mechanism Control, Conditional KD)...", flush=True)

    # Load P2 camera features & OOFs + P3 Nested OOF Teacher & AUX targets + P3 KD gate status
    f2 = np.load(P2_DIR / "camera_m1a_features_v2.npz", allow_pickle=True)
    c2 = np.load(P2_DIR / "camera_m1a_oof_v2.npz", allow_pickle=True)
    p3_npz = np.load(P3_DIR / "teacher_nested_oof_and_aux_v2.npz", allow_pickle=False)
    p3_res = json.loads((P3_DIR / "p3_results_v2.json").read_text(encoding="utf-8"))
    splits = json.loads((OUT_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]

    assert np.array_equal(f2["sample_ids"].astype(str), p3_npz["sample_ids"].astype(str)), "Sample ID mismatch P2 vs P3!"
    y = f2["y"].astype(np.int64)
    subjects = f2["subjects"].astype(np.int64)
    keys = f2["keys"].astype(str)
    reg_y = f2["reg_y"].astype(np.float64)
    eyes_open = f2["eyes_open"].astype(bool)
    X_m0 = f2["m0_X_seq_28"][:, :, :, :24].astype(np.float32)
    X_m1 = f2["m1_X_seq_28"][:, :, :, :24].astype(np.float32)
    N = len(y)

    aux_all4 = p3_npz["aux_targets"].astype(np.float32)  # [N, 4]: 3 EEG + 1 EOG SEM
    aux_eeg3 = aux_all4[:, :3]
    aux_psg4 = aux_all4
    aux_shifted3 = build_within_session_shifted_aux(aux_eeg3, keys)

    # KD gate flags per outer fold from P3.2 (STRICTLY locked, never altered!)
    kd_pass_eeg = {int(k): bool(v["kd_gate_pass"]) for k, v in p3_res["T_gated_eeg"]["kd_gate_by_outer_fold"].items()}
    kd_pass_psg = {int(k): bool(v["kd_gate_pass"]) for k, v in p3_res["T_gated_psg"]["kd_gate_by_outer_fold"].items()}
    print(f"[P4] Locked P3.2 KD gate passes: EEG={sum(kd_pass_eeg.values())}/13 ({[k for k,v in kd_pass_eeg.items() if v]}), PSG={sum(kd_pass_psg.values())}/13 ({[k for k,v in kd_pass_psg.items() if v]})", flush=True)

    # Reference baselines from P2 (exact same 244 minutes & 3 seeds!)
    anet_m0_p = {s: c2[f"m0_outer_prob_A_net_s{s}"] for s in SEEDS_V2}
    anet_m0_pr = {s: c2[f"m0_outer_pred_A_net_s{s}"] for s in SEEDS_V2}
    abest_m0_p = {s: c2[f"m0_outer_prob_A_best_s{s}"] for s in SEEDS_V2}
    abest_m0_pr = {s: c2[f"m0_outer_pred_A_best_s{s}"] for s in SEEDS_V2}
    anet_m1_p = {s: c2[f"m1_outer_prob_A_net_s{s}"] for s in SEEDS_V2}
    anet_m1_pr = {s: c2[f"m1_outer_pred_A_net_s{s}"] for s in SEEDS_V2}

    # Build parallel job list for Mode 0:
    # 1) C_aux_eeg (all 13 folds, 2 configs, 3 seeds)
    # 2) C_aux_psg (all 13 folds, 2 configs, 3 seeds)
    # 3) C_aux_shifted_control (all 13 folds, 2 configs, 3 seeds)
    # 4) C_full_kd_eeg (ONLY on outer folds where kd_pass_eeg[ho]==True; fallback to C_aux_eeg elsewhere!)
    # 5) C_full_kd_psg (ONLY on outer folds where kd_pass_psg[ho]==True; fallback to C_aux_psg elsewhere!)
    # 6) Mode 1 C_aux_eeg & C_aux_psg (for complete Mode 0 vs Mode 1 table!)
    jobs = []
    for sp in splits:
        ho = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        rem_m = np.isin(subjects, rem)
        s_rem = subjects[rem_m]

        for seed in SEEDS_V2:
            for cfg_name, cfg in ANET_CONFIGS.items():
                # Mode 0 AUX branches
                jobs.append((X_m0, y, subjects, reg_y, aux_eeg3, 0.25, None, None, 0.0, sp, seed, "m0_C_aux_eeg", cfg_name, cfg, 35))
                jobs.append((X_m0, y, subjects, reg_y, aux_psg4, 0.25, None, None, 0.0, sp, seed, "m0_C_aux_psg", cfg_name, cfg, 35))
                jobs.append((X_m0, y, subjects, reg_y, aux_shifted3, 0.25, None, None, 0.0, sp, seed, "m0_C_aux_shifted_ctrl", cfg_name, cfg, 35))
                # Mode 1 AUX branches (same locked 2 configs & 3 seeds)
                jobs.append((X_m1, y, subjects, reg_y, aux_eeg3, 0.25, None, None, 0.0, sp, seed, "m1_C_aux_eeg", cfg_name, cfg, 35))
                jobs.append((X_m1, y, subjects, reg_y, aux_psg4, 0.25, None, None, 0.0, sp, seed, "m1_C_aux_psg", cfg_name, cfg, 35))

                # Conditional KD (ONLY when KD gate passed for this outer fold!)
                if kd_pass_eeg[ho]:
                    q_rem = p3_npz[f"t_eeg_nested_oof_ho{ho}_s{seed}"]
                    kd_in = {}
                    for iv in sp["inner_val_folds"]:
                        itr_loc = np.isin(s_rem, iv["inner_train_subjects"])
                        kd_in[int(iv["inner_fold"])] = q_rem[itr_loc]
                    jobs.append((X_m0, y, subjects, reg_y, aux_eeg3, 0.25, kd_in, q_rem, 0.25, sp, seed, "m0_C_full_kd_eeg", cfg_name, cfg, 35))

                if kd_pass_psg[ho]:
                    q_rem = p3_npz[f"t_psg_nested_oof_ho{ho}_s{seed}"]
                    kd_in = {}
                    for iv in sp["inner_val_folds"]:
                        itr_loc = np.isin(s_rem, iv["inner_train_subjects"])
                        kd_in[int(iv["inner_fold"])] = q_rem[itr_loc]
                    jobs.append((X_m0, y, subjects, reg_y, aux_psg4, 0.25, kd_in, q_rem, 0.25, sp, seed, "m0_C_full_kd_psg", cfg_name, cfg, 35))

    print(f"[P4] Running {len(jobs)} Student outer fits (6 parallel workers)...", flush=True)
    t_run = time.perf_counter()
    raw = {}
    max_strip_diff = 0.0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_student_worker, jobs):
            raw[(res["branch"], res["heldout"], res["seed"], res["cfg_name"])] = res
            max_strip_diff = max(max_strip_diff, res["strip_diff"])
    print(f"[P4] All {len(jobs)} Student fits finished in {time.perf_counter() - t_run:.1f}s (max aux-strip diff={max_strip_diff:.2e}).", flush=True)

    # Assemble each branch using EXACT same inner-OOF config selection (cfg0 vs cfg1) as A_net in P2!
    def _assemble_branch(branch_key: str, fallback_branch: str | None = None, active_folds: dict | None = None):
        out_p = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2}
        out_pr = {s: np.zeros(N, dtype=int) for s in SEEDS_V2}
        in_p = {s: {} for s in SEEDS_V2}
        chosen_cfgs = {}
        bundles = defaultdict(dict)
        for sp in splits:
            ho = sp["heldout_subject"]
            te_m = subjects == ho
            use_key = branch_key if (active_folds is None or active_folds.get(ho, False)) else fallback_branch
            # Pick best cfg (cfg0 vs cfg1) strictly by mean 3-seed inner OOF AUC (NEVER touching heldout!)
            cfg_scores = {
                cn: float(np.mean([raw[(use_key, ho, s, cn)]["inner_metrics"]["pooled_auc"] or 0.5 for s in SEEDS_V2]))
                for cn in ANET_CONFIGS.keys()
            }
            best_cn = max(cfg_scores.keys(), key=lambda c: cfg_scores[c])
            chosen_cfgs[str(ho)] = {"source_branch": use_key, "chosen_cfg": best_cn, "inner_aucs": {k: round(v, 4) for k, v in cfg_scores.items()}}
            for s in SEEDS_V2:
                r = raw[(use_key, ho, s, best_cn)]
                out_p[s][te_m] = r["te_probs"]
                out_pr[s][te_m] = r["te_preds"]
                in_p[s][ho] = r["inner_oof_probs"]
                bundles[s][ho] = {
                    "state_dict_cam_only": r["state_dict_cam_only"], "mean": r["mean"], "std": r["std"],
                    "threshold": r["threshold"], "best_epoch": r["best_epoch"], "cfg": ANET_CONFIGS[best_cn], "cfg_name": best_cn,
                }
        return out_p, out_pr, in_p, chosen_cfgs, bundles

    branches = {}
    for bname, fb, af in [
        ("m0_C_aux_eeg", None, None),
        ("m0_C_aux_psg", None, None),
        ("m0_C_aux_shifted_ctrl", None, None),
        ("m0_C_full_kd_eeg", "m0_C_aux_eeg", kd_pass_eeg),
        ("m0_C_full_kd_psg", "m0_C_aux_psg", kd_pass_psg),
        ("m1_C_aux_eeg", None, None),
        ("m1_C_aux_psg", None, None),
    ]:
        op, opr, ip, ccfgs, bnd = _assemble_branch(bname, fb, af)
        branches[bname] = {"outer_p": op, "outer_pr": opr, "inner_p": ip, "chosen_cfgs": ccfgs, "bundles": bnd}

    # Internal procedure selection per family (Plan v2.1 Section 3.4: 1 selected C procedure per family!)
    def _select_family_c(fam_name: str, cand_keys: list[str]):
        op = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2}
        opr = {s: np.zeros(N, dtype=int) for s in SEEDS_V2}
        sel_log = {}
        for sp in splits:
            ho = sp["heldout_subject"]
            rem_m = np.isin(subjects, sp["dev_pool_subjects"])
            te_m = subjects == ho
            sc = {}
            for ck in cand_keys:
                sc[ck] = float(np.mean([roc_auc_score(y[rem_m], branches[ck]["inner_p"][s][ho]) for s in SEEDS_V2]))
            win = max(sc.keys(), key=lambda c: sc[c])
            sel_log[str(ho)] = {"winner": win, "inner_aucs": {k: round(v, 4) for k, v in sc.items()}}
            for s in SEEDS_V2:
                op[s][te_m] = branches[win]["outer_p"][s][te_m]
                opr[s][te_m] = branches[win]["outer_pr"][s][te_m]
        return {"outer_p": op, "outer_pr": opr, "selection_by_fold": sel_log}

    c_sel_eeg = _select_family_c("C_selected_eeg", ["m0_C_aux_eeg", "m0_C_full_kd_eeg"])
    c_sel_psg = _select_family_c("C_selected_psg", ["m0_C_aux_psg", "m0_C_full_kd_psg"])
    branches["m0_C_selected_eeg"] = c_sel_eeg
    branches["m0_C_selected_psg"] = c_sel_psg

    # Compute metrics, P4 benefit gates vs A_net, and comparisons vs A_best for EVERY branch
    summary_all = {}
    gates_p4 = {}
    boot_vs_abest = {}
    for bname, bobj in branches.items():
        per_s = {}
        for s in SEEDS_V2:
            mf = compute_all_metrics(y, bobj["outer_p"][s], bobj["outer_pr"][s], subjects)
            meo = compute_all_metrics(y[eyes_open], bobj["outer_p"][s][eyes_open], bobj["outer_pr"][s][eyes_open], subjects[eyes_open])
            per_s[str(s)] = {
                "full": {k: v for k, v in mf.items() if k != "per_person"},
                "per_person": mf["per_person"],
                "eyes_open": {k: v for k, v in meo.items() if k != "per_person"},
            }
        m3 = {}
        for mk in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "pooled_ba", "pooled_brier", "within_person_auc_mean"):
            vals = [per_s[str(s)]["full"][mk] for s in SEEDS_V2 if per_s[str(s)]["full"][mk] is not None]
            m3[mk] = round(float(np.mean(vals)), 4) if vals else None
            m3[f"{mk}_per_seed"] = [per_s[str(s)]["full"][mk] for s in SEEDS_V2]
        m3["eyes_open_pooled_auc"] = round(float(np.mean([per_s[str(s)]["eyes_open"]["pooled_auc"] for s in SEEDS_V2])), 4)
        m3["eyes_open_person_ba"] = round(float(np.mean([per_s[str(s)]["eyes_open"]["person_ba"] for s in SEEDS_V2])), 4)
        summary_all[bname] = {"mean3": m3, "per_seed": per_s}

        if bname.startswith("m0_"):
            gates_p4[bname] = evaluate_p4_benefit_gate(bobj["outer_p"], bobj["outer_pr"], anet_m0_p, anet_m0_pr, y, subjects)
            boot_vs_abest[bname] = multi_seed_paired_bootstrap_ci(
                y,
                [bobj["outer_p"][s] for s in SEEDS_V2], [bobj["outer_pr"][s] for s in SEEDS_V2],
                [abest_m0_p[s] for s in SEEDS_V2], [abest_m0_pr[s] for s in SEEDS_V2],
                subjects, n_boot=5000, seed=2030,
            )
        else:
            gates_p4[bname] = evaluate_p4_benefit_gate(bobj["outer_p"], bobj["outer_pr"], anet_m1_p, anet_m1_pr, y, subjects)

    # Standalone camera-only reload verification (on Person 2 heldout fold of C_aux_eeg seed 11)
    ho2_m = subjects == 2
    reload_ver = standalone_camera_only_reload_verify(
        branches["m0_C_aux_eeg"]["bundles"][11][2], X_m0[ho2_m], keys[ho2_m],
    )
    print("[P4] Standalone camera-only reload verification PASSED:", reload_ver, flush=True)

    # Save P4 models locally (gitignored) & predictions CSV (committed!)
    joblib.dump(
        {k: branches[k]["bundles"] for k in ("m0_C_aux_eeg", "m0_C_aux_psg", "m0_C_full_kd_eeg", "m0_C_full_kd_psg")},
        P4_MODELS / "p4_student_cam_only_bundles.joblib",
    )
    pred_rows = []
    for i in range(N):
        row = {"sample_id": str(f2["sample_ids"][i]), "subject": int(subjects[i]), "y": int(y[i]), "eyes_open": bool(eyes_open[i])}
        for bn in ("m0_C_aux_eeg", "m0_C_aux_psg", "m0_C_aux_shifted_ctrl", "m0_C_full_kd_eeg", "m0_C_full_kd_psg"):
            for s in SEEDS_V2:
                row[f"p_{bn}_s{s}"] = round(float(branches[bn]["outer_p"][s][i]), 5)
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(P4_DIR / "p4_m1a_student_predictions_v2.csv", index=False, encoding="utf-8-sig")

    # Save complete P4 results JSON
    out_json = {
        "kd_gate_active_folds": {"eeg": kd_pass_eeg, "psg": kd_pass_psg},
        "hidden_alignment_status": "DEFERRED_PER_PLAN_P4 (KD active on only 1/13 folds; basic KD did not open broad teacher advantage)",
        "max_aux_head_strip_diff": max_strip_diff,
        "standalone_camera_only_reload_verify": reload_ver,
        "summary": summary_all,
        "p4_benefit_gates_vs_A_net": gates_p4,
        "paired_bootstrap_5000_vs_A_best": boot_vs_abest,
        "c_selected_eeg_by_fold": c_sel_eeg["selection_by_fold"],
        "c_selected_psg_by_fold": c_sel_psg["selection_by_fold"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P4_DIR / "p4_results_v2.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clear summary table
    print("\n================ P4 SUMMARY: Camera-Only Students vs A_net / A_best (M1a Mode 0, N=244) ================", flush=True)
    for bn in ("m0_C_aux_eeg", "m0_C_full_kd_eeg", "m0_C_selected_eeg", "m0_C_aux_psg", "m0_C_full_kd_psg", "m0_C_selected_psg", "m0_C_aux_shifted_ctrl", "m1_C_aux_eeg", "m1_C_aux_psg"):
        m3 = summary_all[bn]["mean3"]
        gt = gates_p4[bn]
        print(
            f"  {bn:24s} | AUC={m3['pooled_auc']} {m3['pooled_auc_per_seed']} | pBA={m3['person_ba']} | FPR={m3['person_fpr']} | Brier={m3['person_brier']} | EO={m3['eyes_open_pooled_auc']} "
            f"| dAUC_vs_Anet={gt['mean_d_auc']} {gt['bootstrap_5000_vs_A_net']['delta_auc_ci95']} | dBA={gt['mean_d_ba']} | {gt['verdict']}",
            flush=True,
        )
    print(f"[P4] COMPLETE in {out_json['elapsed_s']}s ({out_json['elapsed_s']/60:.1f} min)!", flush=True)


if __name__ == "__main__":
    main()
