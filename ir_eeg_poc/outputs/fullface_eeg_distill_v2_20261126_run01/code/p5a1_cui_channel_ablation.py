"""P5A-1 (On-disk Cui ONLY, zero external downloads):
Controlled EEG electrode configuration ablation on Cui dataset (2,952 x 3s segments, 11 subjects LOPO).
Strictly follows Plan v2.1 Section 5/P5A-1:
- Uses ONLY 3-second segments (B1 3s spectral log-power + 3s EEGNet encoder x 3 seeds [11, 29, 47]).
- NEVER stitches Cui rows into 30s sequences and NEVER claims causal Streaming EA on Cui.
- 6 pre-locked controlled channel configurations:
    1) 30ch_full                     (all 30 channels)
    2) 27ch_no_occipital             (drop O1, Oz, O2 -> indices 27, 28, 29)
    3) 4ch_O1_O2_Fp1_Fp2             ([27, 29, 0, 1])
    4) 5ch_drozy                     (Fz, Cz, C3, C4, Pz -> [4, 14, 13, 15, 24])
    5) 7ch_drozy_plus_O1_O2          (5ch DROZY + O1, O2 -> [4, 14, 13, 15, 24, 27, 29])
    6) 7ch_drozy_plus_F3_F4_ctrl     (5ch DROZY + F3, F4 -> [4, 14, 13, 15, 24, 3, 5], non-occipital count control!)
- Same 11-fold LOPO split, same inner validation & normalization, reports model parameter counts,
  paired 11-person bootstrap 95% CIs, and explicit scope disclaimer (effect on Cui with these models, NOT DROZY hardware ceiling).
"""
import concurrent.futures
import json
import random
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from p0_data_guard import OUT_DIR, ROOT
from p2_metrics_and_utils import (
    compute_all_metrics,
    compute_person_class_weights,
    multi_seed_paired_bootstrap_ci,
    select_threshold_v2,
    verify_torch_single_vs_batch_invariance,
)
from p3_run_eeg_and_teacher import Cui3sPretrainModel

SEEDS_V2 = [11, 29, 47]
CUI_MAT = ROOT / "data" / "external" / "cui_eeg" / "unbalanced_dataset.mat"
P5_DIR = OUT_DIR / "p5_external_multidata"
P5_DIR.mkdir(parents=True, exist_ok=True)

CUI_CH_NAMES = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT7", "FC3", "FCZ",
    "FC4", "FT8", "T3", "C3", "Cz", "C4", "T4", "TP7", "CP3", "CPz",
    "CP4", "TP8", "T5", "P3", "PZ", "P4", "T6", "O1", "Oz", "O2",
]

CHANNEL_CONFIGS = {
    "30ch_full": list(range(30)),
    "27ch_no_occipital": [i for i in range(30) if i not in (27, 28, 29)],
    "4ch_O1_O2_Fp1_Fp2": [27, 29, 0, 1],
    "5ch_drozy": [4, 14, 13, 15, 24],
    "7ch_drozy_plus_O1_O2": [4, 14, 13, 15, 24, 27, 29],
    "7ch_drozy_plus_F3_F4_ctrl": [4, 14, 13, 15, 24, 3, 5],
}

BANDS_6 = [(1.0, 4.0), (4.0, 8.0), (8.0, 10.0), (10.0, 13.0), (13.0, 20.0), (20.0, 30.0)]
POWER_EPS = 1e-6


def extract_cui_3s_spectral(X_sub: np.ndarray) -> np.ndarray:
    """B1 3s spectral log-power (6 bands x C) + power-domain theta/beta & (theta+alpha)/beta ratios (2 x C)."""
    freqs, psd = signal.welch(X_sub.astype(np.float64), fs=128.0, nperseg=256, noverlap=128, axis=-1)
    df = freqs[1] - freqs[0]
    bp = np.zeros((X_sub.shape[0], X_sub.shape[1], len(BANDS_6)), dtype=np.float64)
    for bi, (f0, f1) in enumerate(BANDS_6):
        m = (freqs >= f0) & (freqs < f1)
        bp[:, :, bi] = np.sum(psd[:, :, m], axis=-1) * df
    lp = np.log(bp + POWER_EPS).reshape(X_sub.shape[0], -1)
    p_th = bp[:, :, 1]
    p_al = bp[:, :, 2] + bp[:, :, 3]
    p_be = bp[:, :, 4] + bp[:, :, 5]
    r_tb = np.log((p_th + POWER_EPS) / (p_be + POWER_EPS))
    r_tab = np.log((p_th + p_al + POWER_EPS) / (p_be + POWER_EPS))
    return np.concatenate([lp, r_tb, r_tab], axis=1).astype(np.float32)


def run_b1_cui_lopo(X_feat: np.ndarray, y: np.ndarray, subs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq = sorted(np.unique(subs).tolist())
    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_pr = np.zeros(len(y), dtype=int)
    for ho in uniq:
        rem = [s for s in uniq if s != ho]
        rem_m = np.isin(subs, rem)
        te_m = subs == ho
        # Deterministic 5-fold inner CV over 10 remaining subjects (2 val subjects per inner fold)
        inner_groups = [rem[i * 2 : (i + 1) * 2] for i in range(5)]
        best_C, best_auc, best_thr = 0.25, -1.0, 0.5
        for Cval in (0.05, 0.25, 1.0):
            in_p = np.zeros(len(y), dtype=np.float64)
            for vg in inner_groups:
                iva_m = np.isin(subs, vg)
                itr_m = rem_m & (~iva_m)
                sc = StandardScaler().fit(X_feat[itr_m])
                w = compute_person_class_weights(y[itr_m], subs[itr_m])
                clf = LogisticRegression(C=Cval, max_iter=2000, solver="lbfgs", random_state=0).fit(sc.transform(X_feat[itr_m]), y[itr_m], sample_weight=w)
                in_p[iva_m] = clf.predict_proba(sc.transform(X_feat[iva_m]))[:, 1]
            auc = float(roc_auc_score(y[rem_m], in_p[rem_m]))
            if auc > best_auc:
                best_auc = auc; best_C = Cval
                best_thr, _ = select_threshold_v2(y[rem_m], in_p[rem_m], subs[rem_m])
        sc_f = StandardScaler().fit(X_feat[rem_m])
        w_f = compute_person_class_weights(y[rem_m], subs[rem_m])
        clf_f = LogisticRegression(C=best_C, max_iter=2000, solver="lbfgs", random_state=0).fit(sc_f.transform(X_feat[rem_m]), y[rem_m], sample_weight=w_f)
        tp = clf_f.predict_proba(sc_f.transform(X_feat[te_m]))[:, 1]
        oof_p[te_m] = tp; oof_pr[te_m] = (tp >= best_thr).astype(int)
    return oof_p, oof_pr


def _fit_cui_eegnet_curve(X_tr, y_tr, s_tr, X_va, seed, max_ep=25, return_model=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    mn = X_tr.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
    xt = torch.from_numpy(np.clip((X_tr - mn) / sd, -8.0, 8.0).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    wt = torch.from_numpy(compute_person_class_weights(y_tr, s_tr).astype(np.float32))
    mod = Cui3sPretrainModel(in_ch=X_tr.shape[1])
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)
    xv = torch.from_numpy(np.clip((X_va - mn) / sd, -8.0, 8.0).astype(np.float32)) if X_va is not None else None
    curve = np.zeros((max_ep, len(X_va)), dtype=np.float64) if X_va is not None else None

    for ep in range(max_ep):
        mod.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), 64):
            idx = order[i : i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = (nn.functional.binary_cross_entropy_with_logits(mod(xt[idx]), yt[idx], reduction="none") * wt[idx]).mean()
            loss.backward()
            opt.step()
        if xv is not None:
            mod.eval()
            with torch.no_grad():
                curve[ep] = torch.sigmoid(mod(xv)).numpy()
    if return_model:
        return mod, mn, sd
    return curve


def _cui_eegnet_worker(args):
    torch.set_num_threads(2)
    cfg_name, ch_idx, X_all_30, y, subs, ho, seed, max_ep = args
    X_sub = X_all_30[:, ch_idx, :]
    uniq = sorted(np.unique(subs).tolist())
    rem = [s for s in uniq if s != ho]
    rem_m = np.isin(subs, rem)
    te_m = subs == ho
    rem_idx = np.where(rem_m)[0]
    pos_in_rem = {int(g): i for i, g in enumerate(rem_idx)}

    # 2-fold inner split (5 val / 5 train) or 5-fold? Use 5-fold? Wait: 3-fold (3-3-4) matches DROZY budget cleanly!
    inner_groups = [rem[:3], rem[3:6], rem[6:]]
    in_curve = np.zeros((max_ep, len(rem_idx)), dtype=np.float64)
    for vg in inner_groups:
        iva_m = np.isin(subs, vg)
        itr_m = rem_m & (~iva_m)
        c = _fit_cui_eegnet_curve(X_sub[itr_m], y[itr_m], subs[itr_m], X_sub[iva_m], seed=seed, max_ep=max_ep, return_model=False)
        va_pos = np.array([pos_in_rem[int(g)] for g in np.where(iva_m)[0]], dtype=int)
        in_curve[:, va_pos] = c

    y_rem, s_rem = y[rem_m], subs[rem_m]
    w_rem = compute_person_class_weights(y_rem, s_rem)
    best_ep, best_loss = 4, 1e9
    for ep_i in range(3, max_ep):
        pe = np.clip(in_curve[ep_i], 1e-5, 1.0 - 1e-5)
        bce = -(y_rem * np.log(pe) + (1.0 - y_rem) * np.log(1.0 - pe))
        wl = float(np.sum(bce * w_rem) / np.sum(w_rem))
        if wl < best_loss - 1e-5:
            best_loss = wl; best_ep = ep_i + 1
    thr, _ = select_threshold_v2(y_rem, in_curve[best_ep - 1], s_rem)

    mod, mn, sd = _fit_cui_eegnet_curve(X_sub[rem_m], y_rem, s_rem, None, seed=seed, max_ep=best_ep, return_model=True)
    mod.eval()
    with torch.no_grad():
        xte = torch.from_numpy(np.clip((X_sub[te_m] - mn) / sd, -8.0, 8.0).astype(np.float32))
        tp = torch.sigmoid(mod(xte)).numpy()
    return cfg_name, ho, seed, tp, (tp >= thr).astype(int), best_ep


def main():
    t0 = time.perf_counter()
    print("[P5A-1] Running controlled 6-config EEG channel ablation on Cui (11 subjects LOPO, 3s segments)...", flush=True)
    mat = sio.loadmat(str(CUI_MAT))
    X30 = mat["EEGsample"].astype(np.float32)  # [2952, 30, 384]
    y = mat["substate"].reshape(-1).astype(np.int64)
    subs = mat["subindex"].reshape(-1).astype(np.int64)
    uniq_subs = sorted(np.unique(subs).tolist())

    # Verify BN single-vs-batch eval invariance on 3s EEGNet
    torch.manual_seed(0)
    mt = Cui3sPretrainModel(in_ch=5)
    mt.train(); _ = mt(torch.randn(8, 5, 384))
    inv_diff = verify_torch_single_vs_batch_invariance(mt, torch.randn(8, 5, 384))
    print(f"[P5A-1] Cui3sPretrainModel eval invariance PASSED (max_diff={inv_diff:.2e}).", flush=True)

    # 1) B1 3s Spectral Logistic across all 6 configs
    b1_probs, b1_preds, b1_summary, param_counts = {}, {}, {}, {}
    for cname, cidx in CHANNEL_CONFIGS.items():
        Xf = extract_cui_3s_spectral(X30[:, cidx, :])
        p, pr = run_b1_cui_lopo(Xf, y, subs)
        b1_probs[cname] = p; b1_preds[cname] = pr
        m = compute_all_metrics(y, p, pr, subs)
        b1_summary[cname] = {
            "n_channels": len(cidx),
            "channels": [CUI_CH_NAMES[i] for i in cidx],
            "b1_n_features": int(Xf.shape[1]),
            "b1_n_params": int(Xf.shape[1] + 1),
            "metrics": {k: v for k, v in m.items() if k != "per_person"},
        }
        mod_tmp = Cui3sPretrainModel(in_ch=len(cidx))
        param_counts[cname] = int(sum(v.numel() for v in mod_tmp.parameters()))
        print(f"  B1 {cname:28s} ({len(cidx):2d}ch, {Xf.shape[1]:3d} feats) | AUC={m['pooled_auc']} | pBA={m['person_ba']} | FPR={m['person_fpr']} | Brier={m['person_brier']}", flush=True)

    # 2) 3s EEGNet across all 6 configs x 11 subjects x 3 seeds (198 fits, 6 parallel workers)
    jobs = []
    for cname, cidx in CHANNEL_CONFIGS.items():
        for ho in uniq_subs:
            for seed in SEEDS_V2:
                jobs.append((cname, cidx, X30, y, subs, ho, seed, 22))
    print(f"\n[P5A-1] Running {len(jobs)} 3s EEGNet outer fits across 6 channel configs (6 parallel workers)...", flush=True)
    t_nn = time.perf_counter()
    nn_probs = {cn: {s: np.zeros(len(y), dtype=np.float64) for s in SEEDS_V2} for cn in CHANNEL_CONFIGS}
    nn_preds = {cn: {s: np.zeros(len(y), dtype=int) for s in SEEDS_V2} for cn in CHANNEL_CONFIGS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for cname, ho, seed, tp, tpr, bep in ex.map(_cui_eegnet_worker, jobs):
            te_m = subs == ho
            nn_probs[cname][seed][te_m] = tp
            nn_preds[cname][seed][te_m] = tpr
    print(f"[P5A-1] EEGNet 3s ablation finished in {time.perf_counter() - t_nn:.1f}s.", flush=True)

    nn_summary = {}
    for cname in CHANNEL_CONFIGS:
        per_s = {}
        for s in SEEDS_V2:
            m = compute_all_metrics(y, nn_probs[cname][s], nn_preds[cname][s], subs)
            per_s[str(s)] = {k: v for k, v in m.items() if k != "per_person"}
        m3 = {}
        for mk in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "within_person_auc_mean"):
            vals = [per_s[str(s)][mk] for s in SEEDS_V2 if per_s[str(s)][mk] is not None]
            m3[mk] = round(float(np.mean(vals)), 4)
            m3[f"{mk}_per_seed"] = [per_s[str(s)][mk] for s in SEEDS_V2]
        nn_summary[cname] = {
            "n_channels": len(CHANNEL_CONFIGS[cname]),
            "channels": [CUI_CH_NAMES[i] for i in CHANNEL_CONFIGS[cname]],
            "eegnet_n_params": param_counts[cname],
            "mean3": m3,
            "per_seed": per_s,
        }
        print(f"  EEGNet3s {cname:24s} ({len(CHANNEL_CONFIGS[cname]):2d}ch, {param_counts[cname]:4d} params) | AUC={m3['pooled_auc']} {m3['pooled_auc_per_seed']} | pBA={m3['person_ba']} | Brier={m3['person_brier']}", flush=True)

    # Key controlled comparisons (11-person paired bootstrap 5,000 resamples):
    # 1) 30ch vs 27ch_no_occipital
    # 2) 7ch_drozy_plus_O1_O2 vs 5ch_drozy
    # 3) 7ch_drozy_plus_O1_O2 vs 7ch_drozy_plus_F3_F4_ctrl (isolates occipital location vs channel count!)
    # 4) 4ch_O1_O2_Fp1_Fp2 vs 5ch_drozy
    comps = [
        ("30ch_vs_27ch_no_occipital", "30ch_full", "27ch_no_occipital"),
        ("7ch_drozy_O1O2_vs_5ch_drozy", "7ch_drozy_plus_O1_O2", "5ch_drozy"),
        ("7ch_drozy_O1O2_vs_7ch_drozy_F3F4_ctrl", "7ch_drozy_plus_O1_O2", "7ch_drozy_plus_F3_F4_ctrl"),
        ("4ch_O1O2Fp1Fp2_vs_5ch_drozy", "4ch_O1_O2_Fp1_Fp2", "5ch_drozy"),
    ]
    boot_comps = {}
    for label, cA, cB in comps:
        boot_comps[f"B1_{label}"] = multi_seed_paired_bootstrap_ci(
            y, [b1_probs[cA]], [b1_preds[cA]], [b1_probs[cB]], [b1_preds[cB]], subs, n_boot=5000, seed=2031
        )
        boot_comps[f"EEGNet3s_{label}"] = multi_seed_paired_bootstrap_ci(
            y, [nn_probs[cA][s] for s in SEEDS_V2], [nn_preds[cA][s] for s in SEEDS_V2],
            [nn_probs[cB][s] for s in SEEDS_V2], [nn_preds[cB][s] for s in SEEDS_V2], subs, n_boot=5000, seed=2031
        )

    out = {
        "scope_disclaimer": (
            "Measures the effect of EEG electrode configuration on the Cui driving dataset (11 subjects, 3s offline-ICA segments) "
            "using these specific 3s algorithms (B1 spectral logistic and 3s EEGNet). Does NOT define a DROZY hardware ceiling "
            "and does NOT predict exact DROZY gains from adding occipital electrodes."
        ),
        "n_samples": int(len(y)),
        "n_subjects": len(uniq_subs),
        "eval_invariance_max_diff": inv_diff,
        "B1_3s_spectral": b1_summary,
        "EEGNet_3s_mean3": nn_summary,
        "controlled_comparisons_boot5000": boot_comps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P5_DIR / "p5a1_cui_channels_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[P5A-1] COMPLETE in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
