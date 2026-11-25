"""S4 Step 3: Train & Evaluate EEG-only models (E0-long, E0-short, E1 scratch x2 seeds, E2 Cui-pretrained x2 seeds)
on the 2,502 synced DEV stimuli using the locked 13-fold LOPO split_manifest.json.
Also computes:
- EOG/EMG & high-amplitude (>150uV) subgroup analysis (Plan Section 7.1 & 7.3)
- Saliency / occlusion faithfulness test vs control occlusion (Plan Section 7.3)
- Person-level bootstrap 95% CI (1000 resamples by person, Plan Section 9.3)
"""
import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from s4_cui_external_and_pretrain import (
    BATCH_SIZE,
    LR,
    MAX_EPOCHS,
    PATIENCE,
    SEEDS,
    FixedEEGCNN5Ch,
    fit_channel_scaler,
    person_metrics,
    predict_cnn,
    select_threshold_s9,
)

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
S4_DIR = OUT / "s4_eeg"
MODELS_S4 = S4_DIR / "models"
MODELS_S4.mkdir(parents=True, exist_ok=True)


def compute_person_class_weights(y, subjects):
    """Same person-then-class weighting used across S3 & S4 (matches project README convention)."""
    y = np.asarray(y, dtype=int)
    subjects = np.asarray(subjects)
    w = np.zeros(len(y), dtype=np.float64)
    for s in np.unique(subjects):
        m = subjects == s
        w[m] = 1.0 / m.sum()
    # Balance total weight across class 0 and class 1
    for c in (0, 1):
        mc = y == c
        if mc.sum() > 0:
            w[mc] *= 0.5 / w[mc].sum()
    w *= len(y) / w.sum()
    return w


def fit_eval_logistic_outer(X, y, subjects, split_entry, C=1.0):
    """Run inner 3-fold CV over the 12 dev-pool subjects to select threshold (Plan Section 9.2),
    then fit final model on all 12 dev-pool subjects to predict outer heldout subject."""
    heldout = split_entry["heldout_subject"]
    rem = split_entry["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout

    # Inner 3-fold OOF predictions on rem subjects (zero leakage from heldout!)
    inner_probs = np.zeros(len(y), dtype=np.float64)
    inner_mask = np.zeros(len(y), dtype=bool)
    for iv in split_entry["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        sc = StandardScaler().fit(X[itr_m])
        w_tr = compute_person_class_weights(y[itr_m], subjects[itr_m])
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
        clf.fit(sc.transform(X[itr_m]), y[itr_m], sample_weight=w_tr)
        inner_probs[iva_m] = clf.predict_proba(sc.transform(X[iva_m]))[:, 1]
        inner_mask[iva_m] = True

    assert np.array_equal(inner_mask, rem_m)
    thr, meets_ops, val_m = select_threshold_s9(y[rem_m], inner_probs[rem_m], subjects[rem_m])

    # Refit on all 12 rem subjects
    sc_full = StandardScaler().fit(X[rem_m])
    w_full = compute_person_class_weights(y[rem_m], subjects[rem_m])
    clf_full = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=0)
    clf_full.fit(sc_full.transform(X[rem_m]), y[rem_m], sample_weight=w_full)
    te_probs = clf_full.predict_proba(sc_full.transform(X[te_m]))[:, 1]
    return {
        "scaler": sc_full,
        "clf": clf_full,
        "threshold": thr,
        "val_meets_ops": meets_ops,
        "val_person_ba": val_m["person_ba"],
        "val_person_brier": val_m["person_brier"],
        "te_probs": te_probs,
        "te_preds": (te_probs >= thr).astype(int),
        "inner_oof_probs": inner_probs[rem_m],
    }


def train_eeg_cnn_drozy(X_tr, y_tr, sub_tr, X_va, y_va, sub_va, seed, init_ckpt_path=None):
    """Train FixedEEGCNN5Ch on DROZY 3s segments with person-class weighting & early stopping on inner val."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mean, std = fit_channel_scaler(X_tr)
    X_tr_n = ((X_tr - mean) / std).astype(np.float32)
    X_va_n = ((X_va - mean) / std).astype(np.float32)

    model = FixedEEGCNN5Ch()
    if init_ckpt_path is not None:
        ck = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        # Plan Section 7.2: replace source classification head & reset BN running stats for DROZY adaptation
        model.reset_bn_stats_and_head(num_classes=2)

    w_tr = torch.from_numpy(compute_person_class_weights(y_tr, sub_tr).astype(np.float32))
    xt = torch.from_numpy(X_tr_n)
    yt = torch.from_numpy(y_tr.astype(np.int64))
    xv = torch.from_numpy(X_va_n)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)

    best_score = -1.0
    best_brier = 1e9
    best_state = None
    best_epoch = 0
    best_thr = 0.5
    best_meets = False
    no_improve = 0
    history = []

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        loss_sum = 0.0
        n_seen = 0
        for i in range(0, len(xt), BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            logits = model(xt[idx])
            per_sample_loss = nn.functional.cross_entropy(logits, yt[idx], reduction="none")
            loss = (per_sample_loss * w_tr[idx]).mean()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
            n_seen += len(idx)

        model.eval()
        with torch.no_grad():
            va_probs = torch.softmax(model(xv), dim=-1)[:, 1].numpy()
        thr, meets, vm = select_threshold_s9(y_va, va_probs, sub_va)
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(1, n_seen), 5), "val_pba": round(vm["person_ba"], 4), "val_pbrier": round(vm["person_brier"], 4), "thr": thr})
        score, brier = vm["person_ba"], vm["person_brier"]
        if (score > best_score + 1e-4) or (abs(score - best_score) <= 1e-4 and brier < best_brier - 1e-5):
            best_score = score
            best_brier = brier
            best_epoch = ep
            best_thr = thr
            best_meets = meets
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, mean, std, best_thr, best_meets, best_epoch, best_score, best_brier, history


def predict_grid10_mean(model, X_grid, mean, std):
    """Evaluate 3s CNN across all 10 segments of [t-30, t) and return (last3s_probs, mean10_probs, max10_probs)."""
    N, K, C, T = X_grid.shape
    flat = X_grid.reshape(N * K, C, T)
    p_flat = predict_cnn(model, flat, mean, std).reshape(N, K)
    return p_flat[:, -1], p_flat.mean(axis=1), p_flat.max(axis=1)


def bootstrap_person_ci(y, probs, preds, subjects, n_boot=1000, seed=2026):
    """Plan Section 9.3: bootstrap resampling by PERSON (keeping all samples of each person together)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(subjects)
    bas, recs, fprs, briers = [], [], [], []
    valid_boots = 0
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        r_list, s_list, b_list = [], [], []
        for s in chosen:
            m = subjects == s
            yt, pr, pb = y[m], preds[m], probs[m]
            b_list.append(float(np.mean((pb - yt) ** 2)))
            if (yt == 1).sum() > 0:
                r_list.append(float((pr[yt == 1] == 1).mean()))
            if (yt == 0).sum() > 0:
                s_list.append(float((pr[yt == 0] == 0).mean()))
        if r_list and s_list:
            valid_boots += 1
            mr, ms = float(np.mean(r_list)), float(np.mean(s_list))
            bas.append(0.5 * (mr + ms))
            recs.append(mr)
            fprs.append(1.0 - ms)
            briers.append(float(np.mean(b_list)))
    def ci(arr):
        return [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)]
    return {"valid_bootstraps": valid_boots, "person_ba_95ci": ci(bas), "person_recall_95ci": ci(recs), "person_fpr_95ci": ci(fprs), "person_brier_95ci": ci(briers)}


def evaluate_outer_predictions(y, probs, preds, subjects):
    recalls, specs, briers = [], [], []
    per_person = []
    for s in sorted(np.unique(subjects).tolist()):
        m = subjects == s
        yt, pr, pb = y[m], preds[m], probs[m]
        tp = int(((yt == 1) & (pr == 1)).sum())
        fn = int(((yt == 1) & (pr == 0)).sum())
        tn = int(((yt == 0) & (pr == 0)).sum())
        fp = int(((yt == 0) & (pr == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        br = float(np.mean((pb - yt) ** 2))
        if np.isfinite(rec):
            recalls.append(rec)
        if np.isfinite(spec):
            specs.append(spec)
        briers.append(br)
        per_person.append({
            "subject": int(s), "n": int(m.sum()), "n_pos": tp + fn, "n_neg": tn + fp,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "recall": round(rec, 4) if np.isfinite(rec) else None,
            "fpr": round(1.0 - spec, 4) if np.isfinite(spec) else None,
            "ba": round(0.5 * (rec + spec), 4) if (np.isfinite(rec) and np.isfinite(spec)) else None,
            "brier": round(br, 4),
        })
    mr = float(np.mean(recalls))
    ms = float(np.mean(specs))
    summary = {
        "person_ba": round(0.5 * (mr + ms), 4),
        "person_recall": round(mr, 4),
        "person_fpr": round(1.0 - ms, 4),
        "person_brier": round(float(np.mean(briers)), 4),
        "n_pos_subjects": len(recalls),
        "n_neg_subjects": len(specs),
        "pooled_ba": round(float(balanced_accuracy_score(y, preds)), 4),
        "pooled_macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
        "pooled_brier": round(float(np.mean((probs - y) ** 2)), 4),
        "pooled_auc": round(float(roc_auc_score(y, probs)), 4),
        "bootstrap": bootstrap_person_ci(y, probs, preds, subjects),
    }
    return summary, per_person


def run_occlusion_faithfulness_test(model, X_sub, y_sub, mean, std):
    """Plan Section 7.3: check whether masking salient temporal region shifts class-1 prob more than masking a same-length control region."""
    model.eval()
    Xn = torch.from_numpy(((X_sub - mean) / std).astype(np.float32))
    with torch.no_grad():
        h = model.forward_features(Xn)  # [M, 8, 321]
        w_fc = model.fc.weight[1] - model.fc.weight[0]  # [8]
        cam = (h * w_fc[None, :, None]).sum(dim=1).numpy()  # [M, 321]
        base_p = torch.softmax(model(Xn), dim=-1)[:, 1].numpy()

    # For each sample, mask 64 samples centered on peak CAM vs control region shifted by 160 samples
    salient_drops, control_drops = [], []
    for i in range(len(Xn)):
        peak = int(np.argmax(cam[i]))
        # Peak maps to input window [peak, peak+64]
        s0, s1 = peak, min(384, peak + 64)
        ctrl_start = (peak + 160) % (384 - 64)
        c0, c1 = ctrl_start, ctrl_start + 64
        xs = Xn[i : i + 1].clone()
        xc = Xn[i : i + 1].clone()
        xs[:, :, s0:s1] = 0.0
        xc[:, :, c0:c1] = 0.0
        with torch.no_grad():
            ps = float(torch.softmax(model(xs), dim=-1)[0, 1])
            pc = float(torch.softmax(model(xc), dim=-1)[0, 1])
        salient_drops.append(abs(base_p[i] - ps))
        control_drops.append(abs(base_p[i] - pc))
    return {
        "n_cases": len(Xn),
        "mean_abs_prob_shift_salient_masked": round(float(np.mean(salient_drops)), 4),
        "mean_abs_prob_shift_control_masked": round(float(np.mean(control_drops)), 4),
        "salient_gt_control_frac": round(float(np.mean(np.array(salient_drops) > np.array(control_drops))), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one-fold-bench", action="store_true", help="Measure 1 representative outer fold first for run_budget.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(4)

    cache = np.load(S4_DIR / "drozy_dev_eeg_cache.npz", allow_pickle=False)
    sample_ids = cache["sample_ids"]
    subjects = cache["subjects"]
    keys = cache["keys"]
    y = cache["y"]
    X_long = cache["X_e0_long"]
    X_short = cache["X_e0_short"]
    X_grid = cache["X_eeg_3s_grid"]  # [N, 10, 5, 384]
    X_last3s = X_grid[:, -1, :, :]   # [N, 5, 384]
    qc = cache["qc_flags"]           # [max_abs, frac_gt150, frac_gt200, n_flat, eog_corr, emg_corr]

    splits = json.loads((OUT / "split_manifest.json").read_text(encoding="utf-8"))["outer_folds"]
    if args.one_fold_bench:
        splits = splits[:1]

    N = len(y)
    model_names = [
        "E0_long_30s_lr",
        "E0_short_3s_grid_lr",
        "E1_cnn_scratch_last3s_seed11",
        "E1_cnn_scratch_last3s_seed29",
        "E1_cnn_scratch_grid10mean_seed11",
        "E1_cnn_scratch_grid10mean_seed29",
        "E2_cnn_cui_last3s_seed11",
        "E2_cnn_cui_last3s_seed29",
        "E2_cnn_cui_grid10mean_seed11",
        "E2_cnn_cui_grid10mean_seed29",
    ]
    oof_probs = {m: np.zeros(N, dtype=np.float64) for m in model_names}
    oof_preds = {m: np.zeros(N, dtype=int) for m in model_names}
    fold_records = []
    occ_records = []

    for sp in splits:
        ft0 = time.perf_counter()
        heldout = sp["heldout_subject"]
        te_m = subjects == heldout
        # Inner validation fold 0 (4 subjects) for CNN early stopping & threshold selection; remaining 8 subjects for inner train
        iv0 = sp["inner_val_folds"][0]
        itr_m = np.isin(subjects, iv0["inner_train_subjects"])
        iva_m = np.isin(subjects, iv0["inner_val_subjects"])

        # 1. E0-long & E0-short (full 3-fold inner CV threshold + refit on all 12 rem subjects)
        r_long = fit_eval_logistic_outer(X_long, y, subjects, sp, C=1.0)
        r_short = fit_eval_logistic_outer(X_short, y, subjects, sp, C=1.0)
        oof_probs["E0_long_30s_lr"][te_m] = r_long["te_probs"]
        oof_preds["E0_long_30s_lr"][te_m] = r_long["te_preds"]
        oof_probs["E0_short_3s_grid_lr"][te_m] = r_short["te_probs"]
        oof_preds["E0_short_3s_grid_lr"][te_m] = r_short["te_preds"]

        if not args.one_fold_bench:
            joblib.dump({"scaler": r_long["scaler"], "clf": r_long["clf"], "threshold": r_long["threshold"], "heldout": heldout}, MODELS_S4 / f"E0_long_hold{heldout}.joblib")
            joblib.dump({"scaler": r_short["scaler"], "clf": r_short["clf"], "threshold": r_short["threshold"], "heldout": heldout}, MODELS_S4 / f"E0_short_hold{heldout}.joblib")

        # 2. E1 (scratch) and E2 (Cui pretrained) x 2 seeds
        cnn_info = {}
        for variant, use_pretrain in [("E1_cnn_scratch", False), ("E2_cnn_cui", True)]:
            for seed in SEEDS:
                ck_path = (S4_DIR / f"cui_pretrain_5ch_seed{seed}.pt") if use_pretrain else None
                model, mn, sd, thr3, meets3, best_ep, vba3, vbr3, hist = train_eeg_cnn_drozy(
                    X_last3s[itr_m], y[itr_m], subjects[itr_m],
                    X_last3s[iva_m], y[iva_m], subjects[iva_m],
                    seed=seed, init_ckpt_path=ck_path,
                )
                # Also select threshold for grid10_mean strictly on inner validation iv0!
                _, va_m10, _ = predict_grid10_mean(model, X_grid[iva_m], mn, sd)
                thr10, meets10, vm10 = select_threshold_s9(y[iva_m], va_m10, subjects[iva_m])

                te_p3, te_m10, _ = predict_grid10_mean(model, X_grid[te_m], mn, sd)
                k3 = f"{variant}_last3s_seed{seed}"
                k10 = f"{variant}_grid10mean_seed{seed}"
                oof_probs[k3][te_m] = te_p3
                oof_preds[k3][te_m] = (te_p3 >= thr3).astype(int)
                oof_probs[k10][te_m] = te_m10
                oof_preds[k10][te_m] = (te_m10 >= thr10).astype(int)

                cnn_info[k3] = {"best_epoch": best_ep, "thr": thr3, "val_pba": round(vba3, 4), "val_pbrier": round(vbr3, 4)}
                cnn_info[k10] = {"thr": thr10, "val_pba": round(vm10["person_ba"], 4), "val_pbrier": round(vm10["person_brier"], 4)}

                if not args.one_fold_bench:
                    torch.save({
                        "state_dict": model.state_dict(),
                        "mean": mn, "std": sd,
                        "thr_last3s": thr3, "thr_grid10mean": thr10,
                        "best_epoch": best_ep, "seed": seed, "heldout": heldout,
                        "inner_train_subjects": iv0["inner_train_subjects"],
                        "inner_val_subjects": iv0["inner_val_subjects"],
                        "history": hist,
                    }, MODELS_S4 / f"{variant}_hold{heldout}_seed{seed}.pt")

                if variant == "E2_cnn_cui" and seed == 11:
                    # Occlusion faithfulness test on up to 20 stratified samples (pos + neg) of heldout
                    pos_idx = np.flatnonzero(te_m & (y == 1))[:10]
                    neg_idx = np.flatnonzero(te_m & (y == 0))[:10]
                    sel = np.concatenate([pos_idx, neg_idx])
                    if len(sel) > 0:
                        occ = run_occlusion_faithfulness_test(model, X_last3s[sel], y[sel], mn, sd)
                        occ["heldout"] = heldout
                        occ_records.append(occ)

        fsec = round(time.perf_counter() - ft0, 2)
        fold_records.append({
            "heldout": heldout,
            "elapsed_s": fsec,
            "E0_long_val_pba": round(r_long["val_person_ba"], 4),
            "E0_long_thr": r_long["threshold"],
            "E0_short_val_pba": round(r_short["val_person_ba"], 4),
            "E0_short_thr": r_short["threshold"],
            "cnn": cnn_info,
        })
        print(
            f"  Fold hold={heldout:2d} ({fsec:4.1f}s) | "
            f"E0-long BA={balanced_accuracy_score(y[te_m], oof_preds['E0_long_30s_lr'][te_m]):.3f} | "
            f"E0-short BA={balanced_accuracy_score(y[te_m], oof_preds['E0_short_3s_grid_lr'][te_m]):.3f} | "
            f"E1(s11) BA={balanced_accuracy_score(y[te_m], oof_preds['E1_cnn_scratch_last3s_seed11'][te_m]):.3f} | "
            f"E2(s11) BA={balanced_accuracy_score(y[te_m], oof_preds['E2_cnn_cui_last3s_seed11'][te_m]):.3f}",
            flush=True
        )

    if args.one_fold_bench:
        print(f"ONE-FOLD BENCH DONE in {time.perf_counter()-t0:.2f}s (est 13 folds = {13*(time.perf_counter()-t0):.1f}s)", flush=True)
        return

    # Aggregate outer LOPO results across all 13 DEV subjects
    summary = {}
    per_person_all = []
    print("\n================ S4 EEG-ONLY OUTER LOPO RESULTS (13 DEV SUBJECTS, N=2502) ================", flush=True)
    for m in model_names:
        s_res, pp = evaluate_outer_predictions(y, oof_probs[m], oof_preds[m], subjects)
        # Also record mean inner validation BA (used for honest model selection without peeking outer!)
        if m == "E0_long_30s_lr":
            val_ba = float(np.mean([fr["E0_long_val_pba"] for fr in fold_records]))
        elif m == "E0_short_3s_grid_lr":
            val_ba = float(np.mean([fr["E0_short_val_pba"] for fr in fold_records]))
        else:
            val_ba = float(np.mean([fr["cnn"][m]["val_pba"] for fr in fold_records]))
        s_res["mean_inner_val_person_ba"] = round(val_ba, 4)
        summary[m] = s_res
        for row in pp:
            per_person_all.append({"model": m, **row})
        print(
            f"  {m:34s} | val_pBA={val_ba:.4f} | OUT person_BA={s_res['person_ba']:.4f} "
            f"(rec={s_res['person_recall']:.4f}, fpr={s_res['person_fpr']:.4f}, brier={s_res['person_brier']:.4f}, AUC={s_res['pooled_auc']:.4f})",
            flush=True
        )

    # EOG/EMG & amplitude subgroup audit on best EEG model (by inner val BA!)
    best_eeg_name = max(summary.keys(), key=lambda m: summary[m]["mean_inner_val_person_ba"])
    eog_med = float(np.median(qc[:, 4]))
    subgroups = {
        "eog_corr_low_le_med": qc[:, 4] <= eog_med,
        "eog_corr_high_gt_med": qc[:, 4] > eog_med,
        "amp_clean_le_150uV": qc[:, 0] <= 150.0,
        "amp_flagged_gt_150uV": qc[:, 0] > 150.0,
    }
    subgroup_res = {}
    for sg_name, mask in subgroups.items():
        if mask.sum() > 0 and len(np.unique(y[mask])) == 2:
            subgroup_res[sg_name] = {
                "n": int(mask.sum()),
                "n_pos": int(y[mask].sum()),
                "pooled_ba": round(float(balanced_accuracy_score(y[mask], oof_preds[best_eeg_name][mask])), 4),
                "pooled_auc": round(float(roc_auc_score(y[mask], oof_probs[best_eeg_name][mask])), 4),
                "pooled_brier": round(float(np.mean((oof_probs[best_eeg_name][mask] - y[mask]) ** 2)), 4),
            }

    # Save predictions CSV
    pred_rows = []
    for i in range(N):
        row = {
            "sample_id": str(sample_ids[i]),
            "subject": int(subjects[i]),
            "key": str(keys[i]),
            "y_pvt_lapse500": int(y[i]),
            "eeg_max_abs_uV": round(float(qc[i, 0]), 2),
            "fz_eog_corr": round(float(qc[i, 4]), 3),
        }
        for m in model_names:
            row[f"prob_{m}"] = round(float(oof_probs[m][i]), 6)
            row[f"pred_{m}"] = int(oof_preds[m][i])
        pred_rows.append(row)
    with (S4_DIR / "eeg_outer_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)

    with (S4_DIR / "eeg_metrics_by_person.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_person_all[0].keys()))
        w.writeheader()
        w.writerows(per_person_all)

    out_json = {
        "best_eeg_selected_by_inner_val": best_eeg_name,
        "summary": summary,
        "fold_records": fold_records,
        "artifact_subgroup_audit_on_best_eeg": {"eog_corr_median": round(eog_med, 4), "subgroups": subgroup_res},
        "occlusion_faithfulness_E2_seed11": occ_records,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (S4_DIR / "eeg_only_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nBest EEG by inner validation: {best_eeg_name}", flush=True)
    print("Artifact subgroup audit:", json.dumps(subgroup_res), flush=True)
    print(f"Saved S4 EEG-only results in {out_json['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
