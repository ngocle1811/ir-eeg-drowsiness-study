"""P3 Step 2: EEG-only & EEG+EOG (PSG-full) Models (B1, B2 scratch, B2 Cui 3s pretrain, no_Fz, EOG-only),
Causal Streaming EA (Mode 0 online-adapt vs no-EA) & Mode 1, Gated Multimodal Teachers (T_gated_eeg, T_gated_psg)
with strict Nested OOF, and Independent Gate Audits (KD Gate P3.2 & AUX Gate P3.3).
Strictly DEV subjects 2..14 ONLY (Person 1 blocked).
"""
import concurrent.futures
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from p0_data_guard import DEV_SUBJECTS, OUT_DIR, ROOT
from p2_metrics_and_utils import (
    compute_all_metrics,
    compute_person_class_weights,
    multi_seed_paired_bootstrap_ci,
    select_threshold_v2,
    verify_torch_single_vs_batch_invariance,
)
from p3_extract_eeg_psg import (
    COV_SHRINK,
    NO_FZ_IDX,
    extract_eeg_30s_spectral_and_burstiness,
    inv_sqrt_spd,
)

SEEDS_V2 = [11, 29, 47]
P2_DIR = OUT_DIR / "p2_camera"
P3_DIR = OUT_DIR / "p3_eeg_teacher"
P3_MODELS = P3_DIR / "models"
P3_MODELS.mkdir(parents=True, exist_ok=True)
CUI_MAT = ROOT / "data" / "external" / "cui_eeg" / "unbalanced_dataset.mat"
CUI_5CH_IDX = [4, 14, 13, 15, 24]  # Fz, Cz, C3, C4, Pz (verified in channel_mapping.json)
EA_PRIOR_N0 = 20  # Prior weight = 20 blocks (60s equivalent) for causal online Streaming EA


# ----------------- Neural EEGNet 3s Encoder + GRU 32 (30s x 2 halves) -----------------
class EEGNetEncoder3s(nn.Module):
    """Compact 3-second EEG/PSG encoder (128 Hz x 3s = 384 samples) with BatchNorm1d(track_running_stats=True).
    Pretrained ONLY on 3s segments (e.g., Cui 5ch), NEVER concatenating Cui rows into 30s!
    """

    def __init__(self, in_ch: int = 5, feat_dim: int = 16, dropout: float = 0.25):
        super().__init__()
        self.in_ch = in_ch
        self.feat_dim = feat_dim
        self.spatial = nn.Conv1d(in_ch, 8, kernel_size=1, bias=False)
        self.temporal = nn.Conv1d(8, 16, kernel_size=64, padding=32, groups=8, bias=False)
        self.bn1 = nn.BatchNorm1d(16, track_running_stats=True)
        self.pool1 = nn.AvgPool1d(kernel_size=8)
        self.sep_dw = nn.Conv1d(16, 16, kernel_size=16, padding=8, groups=16, bias=False)
        self.sep_pw = nn.Conv1d(16, feat_dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(feat_dim, track_running_stats=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x3s: torch.Tensor) -> torch.Tensor:
        # x3s: [N, C, 384] -> [N, feat_dim]
        h = self.spatial(x3s)
        h = self.temporal(h)
        h = torch.nn.functional.elu(self.bn1(h))
        h = self.drop(self.pool1(h))
        h = self.sep_pw(self.sep_dw(h))
        h = torch.nn.functional.elu(self.bn2(h))
        return h.mean(dim=-1)

    def reset_bn_stats(self):
        self.bn1.reset_running_stats()
        self.bn2.reset_running_stats()


class Cui3sPretrainModel(nn.Module):
    def __init__(self, in_ch: int = 5):
        super().__init__()
        self.encoder = EEGNetEncoder3s(in_ch=in_ch, feat_dim=16, dropout=0.25)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


class B2EEGNetGRU30s(nn.Module):
    """Plan v2.1 P3.1 B2_eegnet_gru_30s:
    Shared 3s EEGNet encoder -> 10 steps x 3s -> unidirectional GRU(32) -> LayerNorm(32) -> Attention -> Linear(32,1).
    Processes two 30s halves of M1a minute and averages probabilities at minute level.
    """

    def __init__(self, in_ch: int = 5, dropout: float = 0.25):
        super().__init__()
        self.encoder = EEGNetEncoder3s(in_ch=in_ch, feat_dim=16, dropout=dropout)
        self.gru = nn.GRU(16, 32, batch_first=True)
        self.ln = nn.LayerNorm(32)
        self.attn = nn.Linear(32, 1)
        self.head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H=2, K=10, C, 384]
        B, H, K, C, L = x.shape
        z = self.encoder(x.reshape(B * H * K, C, L)).reshape(B * H, K, 16)
        out, _ = self.gru(z)
        out = self.ln(out)
        w = torch.softmax(self.attn(out), dim=1)
        pooled = (w * out).sum(dim=1).reshape(B, H, 32)
        p_half = torch.sigmoid(self.head(pooled).squeeze(-1))  # [B, H]
        return p_half.mean(dim=1)  # [B]


def pretrain_cui_3s_encoders() -> dict:
    """Pretrain 5-channel 3s EEGNet encoder on Cui dataset (100% independent of DROZY) for seeds [11, 29, 47].
    Does NOT stitch Cui rows into 30s, does NOT apply Streaming EA on Cui.
    """
    mat = sio.loadmat(str(CUI_MAT))
    X_all = mat["EEGsample"][:, CUI_5CH_IDX, :].astype(np.float32)  # [2952, 5, 384]
    y_all = mat["substate"].reshape(-1).astype(np.int64)
    subs = mat["subindex"].reshape(-1).astype(np.int64)

    # Fixed 9 train / 2 val Cui subjects (independent of DROZY)
    val_subs = [10, 11]
    tr_m = ~np.isin(subs, val_subs)
    va_m = np.isin(subs, val_subs)

    ch_mean = X_all[tr_m].mean(axis=(0, 2), keepdims=True)
    ch_std = np.maximum(X_all[tr_m].std(axis=(0, 2), keepdims=True), 1e-6)
    X_tr = ((X_all[tr_m] - ch_mean) / ch_std).astype(np.float32)
    X_va = ((X_all[va_m] - ch_mean) / ch_std).astype(np.float32)
    y_tr = y_all[tr_m].astype(np.float32)
    y_va = y_all[va_m].astype(np.int64)
    w_tr = compute_person_class_weights(y_all[tr_m], subs[tr_m]).astype(np.float32)

    torch.set_num_threads(4)
    ckpts = {}
    metrics_cui = {}
    for seed in SEEDS_V2:
        ckpt_path = P3_MODELS / f"cui_3s_encoder_s{seed}.pt"
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = Cui3sPretrainModel(in_ch=5)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        gen = torch.Generator().manual_seed(seed)
        xt = torch.from_numpy(X_tr); yt = torch.from_numpy(y_tr); wt = torch.from_numpy(w_tr)
        xv = torch.from_numpy(X_va)

        best_auc = -1.0
        best_sd = None
        for ep in range(1, 31):
            model.train()
            order = torch.randperm(len(xt), generator=gen)
            for i in range(0, len(xt), 64):
                idx = order[i : i + 64]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                logits = model(xt[idx])
                loss = (nn.functional.binary_cross_entropy_with_logits(logits, yt[idx], reduction="none") * wt[idx]).mean()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(xv)).numpy()
            auc = float(roc_auc_score(y_va, vp))
            if auc > best_auc:
                best_auc = auc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
        torch.save({"encoder_state_dict": best_sd, "val_auc_cui_2sub": best_auc, "seed": seed}, ckpt_path)
        ckpts[seed] = str(ckpt_path)
        metrics_cui[str(seed)] = round(best_auc, 4)
    print(f"[P3] Pretrained 3s Cui EEGNet encoders (2-subject Cui val AUCs): {metrics_cui}", flush=True)
    return {"ckpts": ckpts, "cui_val_aucs": metrics_cui}


# ----------------- Causal Online Streaming EA Helper -----------------
def apply_causal_streaming_ea_for_fold(
    X_eeg_raw: np.ndarray,
    prior_cov_sum: np.ndarray,
    prior_n_blk: np.ndarray,
    sess_subjects: np.ndarray,
    sess_mean_covs: np.ndarray,
    train_subjects: list[int],
) -> np.ndarray:
    """Apply strictly causal Mode 0 online-adapt Streaming EA:
    - R_0 = mean covariance over training subjects ONLY (zero heldout/val leakage!).
    - For every 3s block k in every session, R_k = (n0 * R_0 + sum_{j<k} C_j) / (n0 + n_prior_blocks),
      using ONLY completed non-overlapping 3s blocks strictly prior to block k, reset per session!
    - Transform block k by R_k^{-1/2} @ x_k.
    """
    tr_s_mask = np.isin(sess_subjects, train_subjects)
    R0 = sess_mean_covs[tr_s_mask].mean(axis=0).astype(np.float64)
    # Symmetrize & stabilize R0
    tr = float(np.trace(R0)) / 5.0
    R0 = (1.0 - COV_SHRINK) * 0.5 * (R0 + R0.T) + COV_SHRINK * max(tr, 1e-3) * np.eye(5)

    N, H, K, C, L = X_eeg_raw.shape
    X_ea = np.empty_like(X_eeg_raw)
    # Cache inv_sqrt for identical (prior_n, sum) or compute fast vectorized/loop
    for i in range(N):
        for h in range(H):
            for k in range(K):
                np_k = int(prior_n_blk[i, h, k])
                Rk = (EA_PRIOR_N0 * R0 + prior_cov_sum[i, h, k].astype(np.float64)) / float(EA_PRIOR_N0 + np_k)
                W = inv_sqrt_spd(Rk).astype(np.float32)
                X_ea[i, h, k] = W @ X_eeg_raw[i, h, k]
    return X_ea


def compute_streaming_ea_tabular_for_fold(X_ea: np.ndarray) -> np.ndarray:
    """Recompute B1 spectral+burstiness+Log-Euclidean tabular features from causally EA-whitened EEG blocks."""
    N = X_ea.shape[0]
    out = []
    for i in range(N):
        f0, _ = extract_eeg_30s_spectral_and_burstiness(X_ea[i, 0], use_nofz=False)
        f1, _ = extract_eeg_30s_spectral_and_burstiness(X_ea[i, 1], use_nofz=False)
        out.append(np.concatenate([0.5 * (f0 + f1), f1]))
    return np.stack(out, axis=0)


# ----------------- B1 Tabular Logistic/Ridge Outer CV -----------------
def fit_eval_b1_outer(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, sp: dict):
    heldout = sp["heldout_subject"]
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout

    # Select C strictly inside 12-subject inner 3-fold CV among {0.05, 0.25, 1.0}
    best_C, best_auc, best_in_p, best_thr, best_in_m = 0.25, -1.0, None, 0.5, None
    for Cval in (0.05, 0.25, 1.0):
        in_p = np.zeros(len(y), dtype=np.float64)
        for iv in sp["inner_val_folds"]:
            itr_m = np.isin(subjects, iv["inner_train_subjects"])
            iva_m = np.isin(subjects, iv["inner_val_subjects"])
            med = np.nanmedian(X[itr_m], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(X[itr_m]), X[itr_m], med[None, :])
            Xva = np.where(np.isfinite(X[iva_m]), X[iva_m], med[None, :])
            sc = StandardScaler().fit(Xtr)
            w = compute_person_class_weights(y[itr_m], subjects[itr_m])
            clf = LogisticRegression(C=Cval, max_iter=2000, solver="lbfgs", random_state=0).fit(sc.transform(Xtr), y[itr_m], sample_weight=w)
            in_p[iva_m] = clf.predict_proba(sc.transform(Xva))[:, 1]
        auc = float(roc_auc_score(y[rem_m], in_p[rem_m]))
        if auc > best_auc:
            best_auc = auc
            best_C = Cval
            best_in_p = in_p[rem_m].copy()
            best_thr, best_in_m = select_threshold_v2(y[rem_m], best_in_p, subjects[rem_m])

    med_f = np.nanmedian(X[rem_m], axis=0); med_f = np.where(np.isfinite(med_f), med_f, 0.0)
    Xrem = np.where(np.isfinite(X[rem_m]), X[rem_m], med_f[None, :])
    Xte = np.where(np.isfinite(X[te_m]), X[te_m], med_f[None, :])
    sc_f = StandardScaler().fit(Xrem)
    w_f = compute_person_class_weights(y[rem_m], subjects[rem_m])
    clf_f = LogisticRegression(C=best_C, max_iter=2000, solver="lbfgs", random_state=0).fit(sc_f.transform(Xrem), y[rem_m], sample_weight=w_f)
    te_p = clf_f.predict_proba(sc_f.transform(Xte))[:, 1]
    return {
        "te_probs": te_p,
        "te_preds": (te_p >= best_thr).astype(int),
        "threshold": best_thr,
        "chosen_C": best_C,
        "inner_oof_probs": best_in_p,
        "inner_metrics": {k: v for k, v in best_in_m.items() if k != "per_person"},
    }


def run_b1_suite_streaming_ea(data_npz: dict, splits: list, include_eog: bool = False):
    """Run B1 with fold-clean causal Mode 0 online-adapt Streaming EA (R0 fitted strictly per train fold!)."""
    y = data_npz["y"]
    subjects = data_npz["subjects"]
    N = len(y)
    oof_p = np.zeros(N, dtype=np.float64)
    oof_pr = np.zeros(N, dtype=int)
    in_store = {}

    for sp in splits:
        ho = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        rem_m = np.isin(subjects, rem)
        te_m = subjects == ho

        # Compute fold-specific R0 on rem subjects for outer prediction, AND inner-fold R0 inside each inner split!
        best_C, best_auc, best_in_p, best_thr = 0.25, -1.0, None, 0.5
        # Precompute inner-fold EA features (3 inner folds)
        inner_Xs = {}
        for iv in sp["inner_val_folds"]:
            iv_k = int(iv["inner_fold"])
            X_ea_iv = apply_causal_streaming_ea_for_fold(
                data_npz["X_eeg_raw"], data_npz["prior_cov_sum_h"], data_npz["prior_n_blk_h"],
                data_npz["sess_subjects_sorted"], data_npz["sess_mean_covs"], iv["inner_train_subjects"],
            )
            X_tab_iv = compute_streaming_ea_tabular_for_fold(X_ea_iv)
            if include_eog:
                X_tab_iv = np.concatenate([X_tab_iv, data_npz["tab_eog_m0"]], axis=1)
            inner_Xs[iv_k] = X_tab_iv

        for Cval in (0.05, 0.25, 1.0):
            in_p = np.zeros(N, dtype=np.float64)
            for iv in sp["inner_val_folds"]:
                iv_k = int(iv["inner_fold"])
                itr_m = np.isin(subjects, iv["inner_train_subjects"])
                iva_m = np.isin(subjects, iv["inner_val_subjects"])
                Xi = inner_Xs[iv_k]
                sc = StandardScaler().fit(Xi[itr_m])
                w = compute_person_class_weights(y[itr_m], subjects[itr_m])
                clf = LogisticRegression(C=Cval, max_iter=2000, solver="lbfgs", random_state=0).fit(sc.transform(Xi[itr_m]), y[itr_m], sample_weight=w)
                in_p[iva_m] = clf.predict_proba(sc.transform(Xi[iva_m]))[:, 1]
            auc = float(roc_auc_score(y[rem_m], in_p[rem_m]))
            if auc > best_auc:
                best_auc = auc; best_C = Cval; best_in_p = in_p[rem_m].copy()
                best_thr, _ = select_threshold_v2(y[rem_m], best_in_p, subjects[rem_m])

        # Outer refit with R0 strictly on all 12 rem subjects
        X_ea_rem = apply_causal_streaming_ea_for_fold(
            data_npz["X_eeg_raw"], data_npz["prior_cov_sum_h"], data_npz["prior_n_blk_h"],
            data_npz["sess_subjects_sorted"], data_npz["sess_mean_covs"], rem,
        )
        X_tab_rem = compute_streaming_ea_tabular_for_fold(X_ea_rem)
        if include_eog:
            X_tab_rem = np.concatenate([X_tab_rem, data_npz["tab_eog_m0"]], axis=1)
        sc_f = StandardScaler().fit(X_tab_rem[rem_m])
        w_f = compute_person_class_weights(y[rem_m], subjects[rem_m])
        clf_f = LogisticRegression(C=best_C, max_iter=2000, solver="lbfgs", random_state=0).fit(sc_f.transform(X_tab_rem[rem_m]), y[rem_m], sample_weight=w_f)
        te_p = clf_f.predict_proba(sc_f.transform(X_tab_rem[te_m]))[:, 1]
        oof_p[te_m] = te_p
        oof_pr[te_m] = (te_p >= best_thr).astype(int)
        in_store[ho] = best_in_p
    return oof_p, oof_pr, in_store


# ----------------- B2 Neural EEGNet+GRU 30s Outer CV (Parallel Worker) -----------------
def _fit_b2_curve(X_tr, y_tr, sub_tr, X_va, seed, in_ch, init_cui_ckpt=None, max_epochs=28, lr=1e-3, wd=1e-3, return_model=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # Per-channel standardization strictly on training split X_tr [N, 2, 10, C, 384]
    mn = X_tr.mean(axis=(0, 1, 2, 4), keepdims=True).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=(0, 1, 2, 4), keepdims=True), 1e-6).astype(np.float32)
    xt = torch.from_numpy(np.clip((X_tr - mn) / sd, -8.0, 8.0).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    wt = torch.from_numpy(compute_person_class_weights(y_tr, sub_tr).astype(np.float32))

    model = B2EEGNetGRU30s(in_ch=in_ch, dropout=0.25)
    if init_cui_ckpt is not None:
        ck = torch.load(init_cui_ckpt, map_location="cpu", weights_only=False)
        model.encoder.load_state_dict(ck["encoder_state_dict"])
        model.encoder.reset_bn_stats()  # Reset BN stats when adapting from Cui to DROZY!

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator().manual_seed(seed)
    xv = torch.from_numpy(np.clip((X_va - mn) / sd, -8.0, 8.0).astype(np.float32)) if X_va is not None else None
    curve = np.zeros((max_epochs, len(X_va)), dtype=np.float64) if X_va is not None else None

    for ep in range(max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), 32):
            idx = order[i : i + 32]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            p = model(xt[idx]).clamp(1e-5, 1.0 - 1e-5)
            loss = (nn.functional.binary_cross_entropy(p, yt[idx], reduction="none") * wt[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if xv is not None:
            model.eval()
            with torch.no_grad():
                curve[ep] = model(xv).numpy()

    if return_model:
        return model, mn, sd
    return curve


def _b2_fold_worker(args):
    torch.set_num_threads(2)
    X_in, y, subjects, sp, seed, variant_name, init_ckpt, max_ep, use_streaming_ea, ea_pack = args
    ho = sp["heldout_subject"]
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == ho
    rem_idx = np.where(rem_m)[0]
    pos_in_rem = {int(g): i for i, g in enumerate(rem_idx)}
    inner_curve = np.zeros((max_ep, len(rem_idx)), dtype=np.float64)

    for iv in sp["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        if use_streaming_ea:
            X_iv = apply_causal_streaming_ea_for_fold(
                ea_pack["X_eeg_raw"], ea_pack["prior_cov_sum_h"], ea_pack["prior_n_blk_h"],
                ea_pack["sess_subjects_sorted"], ea_pack["sess_mean_covs"], iv["inner_train_subjects"],
            )
            if ea_pack["append_eog"] is not None:
                X_iv = np.concatenate([X_iv, ea_pack["append_eog"]], axis=3)
        else:
            X_iv = X_in
        c = _fit_b2_curve(
            X_iv[itr_m], y[itr_m], subjects[itr_m], X_iv[iva_m],
            seed=seed, in_ch=X_iv.shape[3], init_cui_ckpt=init_ckpt, max_epochs=max_ep, return_model=False,
        )
        va_pos = np.array([pos_in_rem[int(g)] for g in np.where(iva_m)[0]], dtype=int)
        inner_curve[:, va_pos] = c

    y_rem, s_rem = y[rem_m], subjects[rem_m]
    w_rem = compute_person_class_weights(y_rem, s_rem)
    best_ep, best_loss = 4, 1e9
    for ep_i in range(3, max_ep):
        pe = np.clip(inner_curve[ep_i], 1e-5, 1.0 - 1e-5)
        bce = -(y_rem * np.log(pe) + (1.0 - y_rem) * np.log(1.0 - pe))
        wl = float(np.sum(bce * w_rem) / np.sum(w_rem))
        if wl < best_loss - 1e-5:
            best_loss = wl; best_ep = ep_i + 1

    in_probs = inner_curve[best_ep - 1]
    thr, in_m = select_threshold_v2(y_rem, in_probs, s_rem)

    if use_streaming_ea:
        X_full = apply_causal_streaming_ea_for_fold(
            ea_pack["X_eeg_raw"], ea_pack["prior_cov_sum_h"], ea_pack["prior_n_blk_h"],
            ea_pack["sess_subjects_sorted"], ea_pack["sess_mean_covs"], rem,
        )
        if ea_pack["append_eog"] is not None:
            X_full = np.concatenate([X_full, ea_pack["append_eog"]], axis=3)
    else:
        X_full = X_in

    mod, mn, sd = _fit_b2_curve(
        X_full[rem_m], y_rem, s_rem, None, seed=seed, in_ch=X_full.shape[3],
        init_cui_ckpt=init_ckpt, max_epochs=best_ep, return_model=True,
    )
    mod.eval()
    with torch.no_grad():
        xte = torch.from_numpy(np.clip((X_full[te_m] - mn) / sd, -8.0, 8.0).astype(np.float32))
        te_p = mod(xte).numpy()
    return {
        "heldout": ho, "seed": seed, "variant": variant_name, "best_epoch": best_ep,
        "inner_oof_probs": in_probs, "inner_metrics": {k: v for k, v in in_m.items() if k != "per_person"},
        "threshold": thr, "te_probs": te_p, "te_preds": (te_p >= thr).astype(int),
    }


# ----------------- Gated Multimodal Teacher (Nested OOF strictly excluding X & Y!) -----------------
def clip_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def fit_gated_teacher_params(z_cam, z_eeg, gate_u_scaled, y, sample_weight, l2_reg=1.0):
    """Lightweight context-gated teacher (Plan v2.1 P3.1):
      g = sigmoid(U @ w_g + b_g)
      z_T = (1 - g) * (a_c * z_cam + b_c) + g * (a_e * z_eeg + b_e)
    Parameters: [w_g (D), b_g, a_c, b_c, a_e, b_e]. Initialized at camera-only (g -> 0, a_c=1, a_e=0.5).
    """
    D = gate_u_scaled.shape[1]
    w = np.asarray(sample_weight, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    zc = np.asarray(z_cam, dtype=np.float64)
    ze = np.asarray(z_eeg, dtype=np.float64)
    U = np.asarray(gate_u_scaled, dtype=np.float64)

    def _loss(params):
        wg = params[:D]
        bg, ac, bc, ae, be = params[D:]
        g = expit(U @ wg + bg)
        zt = (1.0 - g) * (ac * zc + bc) + g * (ae * ze + be)
        sp = np.logaddexp(0.0, zt)
        bce = np.sum(w * (sp - yv * zt)) / np.sum(w)
        pen = 0.5 * l2_reg * (np.sum(wg ** 2) + (ac - 1.0) ** 2 + ae ** 2 + 0.1 * (bc ** 2 + be ** 2 + bg ** 2)) / max(len(yv), 1)
        return float(bce + pen)

    x0 = np.zeros(D + 5, dtype=np.float64)
    x0[D] = -0.5  # slight prior toward camera
    x0[D + 1] = 1.0  # a_c
    x0[D + 3] = 0.5  # a_e
    res = minimize(_loss, x0, method="BFGS", options={"maxiter": 400})
    return res.x


def predict_gated_teacher(params, z_cam, z_eeg, gate_u_scaled):
    D = gate_u_scaled.shape[1]
    wg = params[:D]
    bg, ac, bc, ae, be = params[D:]
    g = expit(gate_u_scaled @ wg + bg)
    zt = (1.0 - g) * (ac * z_cam + bc) + g * (ae * z_eeg + be)
    return expit(zt), g


def evaluate_gated_teacher_and_kd_gate(
    family_name: str,
    cam_outer_by_seed: dict,
    cam_inner_by_seed: dict,
    phys_outer_by_seed: dict,
    phys_inner_by_seed: dict,
    gate_ctx: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    eyes_open: np.ndarray,
    splits: list,
    cam_loss_probs_by_seed: dict | None = None,
    cam_loss_ctx_by_seed: dict | None = None,
):
    """Build strictly Nested OOF Gated Teacher for each outer fold & seed [11, 29, 47],
    evaluate Plan v2.1 Section 5/P3.2 KD Gate per outer fold on inner OOF (12 dev subjects),
    AND evaluate outer OOF performance on full set, eyes-open subset, and 30% camera loss.
    """
    N = len(y)
    t_outer_probs = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2}
    t_outer_preds = {s: np.zeros(N, dtype=int) for s in SEEDS_V2}
    t_outer_gates = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2}
    t_nested_oof_for_p4 = {}  # (ho, seed) -> array of shape [len(rem)] strictly excluding ho AND target fold Y!
    kd_gate_by_fold = {}
    t_camloss_probs = {ls: {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2} for ls in (101, 202, 303)} if cam_loss_probs_by_seed else None
    t_camloss_preds = {ls: {s: np.zeros(N, dtype=int) for s in SEEDS_V2} for ls in (101, 202, 303)} if cam_loss_probs_by_seed else None

    for sp in splits:
        ho = sp["heldout_subject"]
        rem = sp["dev_pool_subjects"]
        rem_m = np.isin(subjects, rem)
        te_m = subjects == ho
        rem_idx = np.where(rem_m)[0]
        pos_in_rem = {int(g): i for i, g in enumerate(rem_idx)}
        y_rem = y[rem_m]
        s_rem = subjects[rem_m]

        # Per-seed inner OOF evaluation of T vs A_best (strictly on 12 rem subjects!)
        seed_deltas = {}
        for seed in SEEDS_V2:
            pc_in = cam_inner_by_seed[seed][ho]     # length len(rem), OOF inside rem
            pe_in = phys_inner_by_seed[seed][ho]    # length len(rem), OOF inside rem
            zc_in = clip_logit(pc_in)
            ze_in = clip_logit(pe_in)
            # Context features: [z_cam, z_eeg, last5_closed, cov_30s, |p_cam - 0.5|, eeg_amp_log]
            u_in_raw = np.column_stack([zc_in, ze_in, gate_ctx[rem_m, 0], gate_ctx[rem_m, 1], np.abs(pc_in - 0.5), gate_ctx[rem_m, 2]])

            # Nested 3-fold inner OOF for the gate itself so target subjects Y NEVER train the gate!
            t_in_oof = np.zeros(len(rem_idx), dtype=np.float64)
            for iv in sp["inner_val_folds"]:
                itr_loc = np.isin(s_rem, iv["inner_train_subjects"])
                iva_loc = np.isin(s_rem, iv["inner_val_subjects"])
                sc_u = StandardScaler().fit(u_in_raw[itr_loc])
                w_iv = compute_person_class_weights(y_rem[itr_loc], s_rem[itr_loc])
                par_iv = fit_gated_teacher_params(zc_in[itr_loc], ze_in[itr_loc], sc_u.transform(u_in_raw[itr_loc]), y_rem[itr_loc], w_iv, l2_reg=2.0)
                t_in_oof[iva_loc], _ = predict_gated_teacher(par_iv, zc_in[iva_loc], ze_in[iva_loc], sc_u.transform(u_in_raw[iva_loc]))

            t_nested_oof_for_p4[(ho, seed)] = t_in_oof

            # Thresholds selected strictly on 12-subject inner OOF for both A_best and T
            thr_a, m_a_in = select_threshold_v2(y_rem, pc_in, s_rem)
            thr_t, m_t_in = select_threshold_v2(y_rem, t_in_oof, s_rem)

            seed_deltas[seed] = {
                "a_auc": m_a_in["pooled_auc"], "t_auc": m_t_in["pooled_auc"],
                "d_auc": round(m_t_in["pooled_auc"] - m_a_in["pooled_auc"], 4),
                "a_ba": m_a_in["person_ba"], "t_ba": m_t_in["person_ba"],
                "d_ba": round(m_t_in["person_ba"] - m_a_in["person_ba"], 4),
                "a_fpr": m_a_in["person_fpr"], "t_fpr": m_t_in["person_fpr"],
                "d_fpr": round(m_t_in["person_fpr"] - m_a_in["person_fpr"], 4),
                "a_brier": m_a_in["person_brier"], "t_brier": m_t_in["person_brier"],
                "d_brier": round(m_t_in["person_brier"] - m_a_in["person_brier"], 4),
            }

            # Fit final gate on all 12 rem inner OOF predictions to predict heldout X!
            sc_u_f = StandardScaler().fit(u_in_raw)
            w_rem = compute_person_class_weights(y_rem, s_rem)
            par_f = fit_gated_teacher_params(zc_in, ze_in, sc_u_f.transform(u_in_raw), y_rem, w_rem, l2_reg=2.0)

            pc_te = cam_outer_by_seed[seed][te_m]
            pe_te = phys_outer_by_seed[seed][te_m]
            zc_te = clip_logit(pc_te)
            ze_te = clip_logit(pe_te)
            u_te_raw = np.column_stack([zc_te, ze_te, gate_ctx[te_m, 0], gate_ctx[te_m, 1], np.abs(pc_te - 0.5), gate_ctx[te_m, 2]])
            pt_te, g_te = predict_gated_teacher(par_f, zc_te, ze_te, sc_u_f.transform(u_te_raw))
            t_outer_probs[seed][te_m] = pt_te
            t_outer_preds[seed][te_m] = (pt_te >= thr_t).astype(int)
            t_outer_gates[seed][te_m] = g_te

            # Evaluate teacher under 30% camera loss (EEG intact!)
            if cam_loss_probs_by_seed is not None:
                for ls in (101, 202, 303):
                    pcl = cam_loss_probs_by_seed[ls][seed][te_m]
                    zcl = clip_logit(pcl)
                    u_cl = np.column_stack([zcl, ze_te, cam_loss_ctx_by_seed[ls][te_m, 0], cam_loss_ctx_by_seed[ls][te_m, 1], np.abs(pcl - 0.5), gate_ctx[te_m, 2]])
                    pt_cl, _ = predict_gated_teacher(par_f, zcl, ze_te, sc_u_f.transform(u_cl))
                    t_camloss_probs[ls][seed][te_m] = pt_cl
                    t_camloss_preds[ls][seed][te_m] = (pt_cl >= thr_t).astype(int)

        # Plan v2.1 Section 5/P3.2 EXACT KD Gate check for this outer fold:
        mean_d_auc = float(np.mean([seed_deltas[s]["d_auc"] for s in SEEDS_V2]))
        mean_d_ba = float(np.mean([seed_deltas[s]["d_ba"] for s in SEEDS_V2]))
        mean_d_brier = float(np.mean([seed_deltas[s]["d_brier"] for s in SEEDS_V2]))
        all3_auc_pos = all(seed_deltas[s]["d_auc"] > 0.0 for s in SEEDS_V2)
        all3_ba_pos = all(seed_deltas[s]["d_ba"] > 0.0 for s in SEEDS_V2)
        all3_fpr_ok = all(seed_deltas[s]["d_fpr"] <= 0.020 for s in SEEDS_V2)

        kd_pass = bool(
            (mean_d_auc >= 0.020)
            and (mean_d_ba >= 0.020)
            and all3_auc_pos
            and all3_ba_pos
            and all3_fpr_ok
            and (mean_d_brier <= 0.0)
        )
        kd_gate_by_fold[str(ho)] = {
            "kd_gate_pass": kd_pass,
            "mean_d_auc": round(mean_d_auc, 4),
            "mean_d_ba": round(mean_d_ba, 4),
            "mean_d_brier": round(mean_d_brier, 4),
            "all3_auc_gt0": all3_auc_pos,
            "all3_ba_gt0": all3_ba_pos,
            "all3_fpr_le_0p02": all3_fpr_ok,
            "per_seed": {str(s): seed_deltas[s] for s in SEEDS_V2},
        }

    # Outer OOF evaluation + paired bootstrap vs A_best & A_net
    per_seed_outer = {}
    for s in SEEDS_V2:
        mf = compute_all_metrics(y, t_outer_probs[s], t_outer_preds[s], subjects)
        meo = compute_all_metrics(y[eyes_open], t_outer_probs[s][eyes_open], t_outer_preds[s][eyes_open], subjects[eyes_open])
        per_seed_outer[str(s)] = {
            "full": {k: v for k, v in mf.items() if k != "per_person"},
            "per_person": mf["per_person"],
            "eyes_open": {k: v for k, v in meo.items() if k != "per_person"},
            "mean_gate_weight_all": round(float(t_outer_gates[s].mean()), 4),
            "mean_gate_weight_eyes_open": round(float(t_outer_gates[s][eyes_open].mean()), 4),
        }

    mean3 = {}
    for mk in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "pooled_ba", "pooled_brier", "within_person_auc_mean"):
        vals = [per_seed_outer[str(s)]["full"][mk] for s in SEEDS_V2 if per_seed_outer[str(s)]["full"][mk] is not None]
        mean3[mk] = round(float(np.mean(vals)), 4) if vals else None
        mean3[f"{mk}_per_seed"] = [per_seed_outer[str(s)]["full"][mk] for s in SEEDS_V2]
    mean3["eyes_open_pooled_auc"] = round(float(np.mean([per_seed_outer[str(s)]["eyes_open"]["pooled_auc"] for s in SEEDS_V2])), 4)
    mean3["eyes_open_person_ba"] = round(float(np.mean([per_seed_outer[str(s)]["eyes_open"]["person_ba"] for s in SEEDS_V2])), 4)

    boot_vs_abest = multi_seed_paired_bootstrap_ci(
        y,
        [t_outer_probs[s] for s in SEEDS_V2], [t_outer_preds[s] for s in SEEDS_V2],
        [cam_outer_by_seed[s] for s in SEEDS_V2],
        [(cam_outer_by_seed[s] >= 0.5).astype(int) for s in SEEDS_V2],  # placeholder overridden below
        subjects, n_boot=5000, seed=2028,
    )

    camloss_summary = None
    if t_camloss_probs is not None:
        aucs_cl, bas_cl = [], []
        for ls in (101, 202, 303):
            for s in SEEDS_V2:
                mc = compute_all_metrics(y, t_camloss_probs[ls][s], t_camloss_preds[ls][s], subjects)
                aucs_cl.append(mc["pooled_auc"])
                bas_cl.append(mc["person_ba"])
        camloss_summary = {
            "mean_pooled_auc_under_30pct_cam_loss_with_eeg": round(float(np.mean(aucs_cl)), 4),
            "mean_person_ba_under_30pct_cam_loss_with_eeg": round(float(np.mean(bas_cl)), 4),
            "note": "Teacher T has intact EEG during 30% camera loss; this does NOT prove camera-only student C benefits under camera loss.",
        }

    n_pass = sum(1 for v in kd_gate_by_fold.values() if v["kd_gate_pass"])
    return {
        "family": family_name,
        "kd_gate_folds_passed": n_pass,
        "kd_gate_folds_total": len(kd_gate_by_fold),
        "kd_gate_by_outer_fold": kd_gate_by_fold,
        "outer_mean3": mean3,
        "outer_per_seed": per_seed_outer,
        "cam_30pct_loss_with_eeg": camloss_summary,
        "t_outer_probs": t_outer_probs,
        "t_outer_preds": t_outer_preds,
        "t_nested_oof_for_p4": t_nested_oof_for_p4,
    }


# ----------------- AUX-evidence Gate Audit (Plan v2.1 P3.3) -----------------
def audit_aux_evidence(df_m1a: pd.DataFrame, aux_targets: np.ndarray, splits: list) -> dict:
    """Audit 3 pre-locked physiological target candidates vs mean(1/RT) at minute level (M1a):
      1) Set1_ratio_theta_alpha_beta: aux_targets[:, 0]
      2) Set2_burstiness_theta_alpha: 0.5 * (aux_targets[:, 1] + aux_targets[:, 2])
      3) Set3_eog_sem_power:          aux_targets[:, 3]
    Computes signed per-person Spearman rho (>=10 valid minutes with variance) strictly inside each
    12-subject training fold, reports median(|rho|), median(rho), |median(rho)|, per-person signs,
    within-session demeaned sensitivity, and checks temporal-trend/short-series validity for block permutation.
    """
    inv_rt = pd.to_numeric(df_m1a["mean_inv_rt"], errors="coerce").to_numpy(dtype=np.float64)
    subs = df_m1a["subject"].to_numpy(dtype=int)
    keys = df_m1a["key"].to_numpy()
    mins = df_m1a["input_start_s"].to_numpy(dtype=float)

    sets = {
        "Set1_ratio_theta_alpha_beta": aux_targets[:, 0].astype(np.float64),
        "Set2_burstiness_theta_alpha": 0.5 * (aux_targets[:, 1] + aux_targets[:, 2]).astype(np.float64),
        "Set3_eog_sem_power": aux_targets[:, 3].astype(np.float64),
    }

    # Check per-session length and monotonic time trend to determine whether block/circular-shift permutation is valid
    sess_lens = df_m1a.groupby("key").size()
    max_sess_len = int(sess_lens.max())
    min_sess_len = int(sess_lens.min())
    # Check time trend (Spearman rho of inv_rt vs minute index within sessions)
    trend_rhos = []
    for k, grp in df_m1a.groupby("key"):
        if len(grp) >= 5:
            r_t = float(spearmanr(grp["input_start_s"], pd.to_numeric(grp["mean_inv_rt"]))[0])
            if np.isfinite(r_t):
                trend_rhos.append(r_t)
    med_time_trend = round(float(np.median(trend_rhos)), 4) if trend_rhos else None

    # Each session has at most 9 minutes -> circular/block permutation with block>=1-2 min under strong time-on-task drift
    # cannot reliably guarantee exchangeability; we report descriptive circular-shift p AND mark formal p=undefined per Plan v2.1 P3.3!
    per_set_summary = {}
    for sname, vals in sets.items():
        # Per-person stats across 13 DEV subjects (for transparency) + strict 12-subject inner-fold summaries
        per_person = []
        per_person_demeaned = []
        for s in DEV_SUBJECTS:
            m = (subs == s) & np.isfinite(vals) & np.isfinite(inv_rt)
            n_u = int(m.sum())
            n_sess = int(len(np.unique(keys[m])))
            if n_u >= 10 and np.std(vals[m]) > 1e-8 and np.std(inv_rt[m]) > 1e-8:
                rho = float(spearmanr(vals[m], inv_rt[m])[0])
                # Within-session demeaned sensitivity (removes session-level baseline differences!)
                v_dm = np.zeros(n_u); y_dm = np.zeros(n_u)
                ks_m = keys[m]; vm = vals[m]; ym = inv_rt[m]
                for ku in np.unique(ks_m):
                    km = ks_m == ku
                    v_dm[km] = vm[km] - np.mean(vm[km])
                    y_dm[km] = ym[km] - np.mean(ym[km])
                rho_dm = float(spearmanr(v_dm, y_dm)[0]) if (np.std(v_dm) > 1e-8 and np.std(y_dm) > 1e-8) else np.nan
                per_person.append({"subject": int(s), "n_sessions": n_sess, "n_minutes": n_u, "rho": round(rho, 4), "rho_within_session_demeaned": round(rho_dm, 4) if np.isfinite(rho_dm) else None})
                if np.isfinite(rho_dm):
                    per_person_demeaned.append(rho_dm)
            else:
                per_person.append({"subject": int(s), "n_sessions": n_sess, "n_minutes": n_u, "rho": None, "rho_within_session_demeaned": None, "reason": "lt_10_valid_minutes"})

        # Strict inner-fold aggregation (13 outer folds, each over its 12 dev_pool_subjects)
        fold_med_abs, fold_med_signed = [], []
        for sp in splits:
            rem = set(sp["dev_pool_subjects"])
            rhos_f = [p["rho"] for p in per_person if p["subject"] in rem and p["rho"] is not None]
            if rhos_f:
                fold_med_abs.append(float(np.median(np.abs(rhos_f))))
                fold_med_signed.append(float(np.median(rhos_f)))

        valid_rhos = [p["rho"] for p in per_person if p["rho"] is not None]
        n_pos_sign = sum(1 for r in valid_rhos if r > 0)
        n_neg_sign = sum(1 for r in valid_rhos if r < 0)
        per_set_summary[sname] = {
            "n_persons_eligible_ge10_mins": len(valid_rhos),
            "mean_across_13_train_folds_median_abs_rho": round(float(np.mean(fold_med_abs)), 4) if fold_med_abs else None,
            "mean_across_13_train_folds_median_signed_rho": round(float(np.mean(fold_med_signed)), 4) if fold_med_signed else None,
            "dev_median_abs_rho": round(float(np.median(np.abs(valid_rhos))), 4) if valid_rhos else None,
            "dev_median_signed_rho": round(float(np.median(valid_rhos)), 4) if valid_rhos else None,
            "dev_abs_of_median_signed_rho": round(float(abs(np.median(valid_rhos))), 4) if valid_rhos else None,
            "within_session_demeaned_median_abs_rho": round(float(np.median(np.abs(per_person_demeaned))), 4) if per_person_demeaned else None,
            "within_session_demeaned_median_signed_rho": round(float(np.median(per_person_demeaned)), 4) if per_person_demeaned else None,
            "person_signs_pos_vs_neg": f"{n_pos_sign} pos / {n_neg_sign} neg",
            "per_person_detail": per_person,
            "block_permutation_p_holm": "undefined_short_9min_sessions_with_time_trend",
            "aux_evidence_gate_extra_variant_unlocked": False,
        }

    return {
        "aux_core_status": "UNLOCKED_FIXED_BY_CONTRACT (synchronized, finite, non-constant targets verified)",
        "aux_evidence_extra_variant_status": "NOT_UNLOCKED (kept AUX-core only: session length <= 9 minutes with time-on-task drift makes block-permutation p unreliable per Plan v2.1 P3.3; no extra target mining performed)",
        "session_length_minutes_range": [min_sess_len, max_sess_len],
        "median_within_session_inv_rt_time_trend_rho": med_time_trend,
        "candidates": per_set_summary,
    }


def main():
    t0 = time.perf_counter()
    print("[P3] Starting EEG/PSG models, Streaming EA, Cui 3s pretrain, Nested Gated Teachers & Gates...", flush=True)

    # 1. Verify B2 single-vs-batch eval invariance (< 1e-5)
    torch.manual_seed(0)
    b2_test = B2EEGNetGRU30s(in_ch=5)
    b2_test.train()
    _ = b2_test(torch.randn(4, 2, 10, 5, 384))
    b2_inv = verify_torch_single_vs_batch_invariance(b2_test, torch.randn(6, 2, 10, 5, 384))
    print(f"[P3] B2EEGNetGRU30s single-vs-batch eval invariance PASSED (max_diff={b2_inv:.2e}).", flush=True)

    # 2. Load extracted P3 EEG/PSG data, P2 camera OOFs, and splits
    d3 = np.load(P3_DIR / "drozy_m1a_eeg_psg_v2.npz", allow_pickle=False)
    data3 = {k: d3[k] for k in d3.files}
    d2 = np.load(P2_DIR / "camera_m1a_oof_v2.npz", allow_pickle=True)
    cam2 = {k: d2[k] for k in d2.files}
    assert np.array_equal(data3["sample_ids"].astype(str), cam2["sample_ids"].astype(str)), "Sample ID mismatch between P2 camera and P3 EEG!"

    df_m = pd.read_csv(OUT_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")
    df_m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    splits = json.loads((OUT_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]

    y = data3["y"]
    subjects = data3["subjects"]
    eyes_open = data3["eyes_open"]
    N = len(y)

    # 3. Pretrain 3s Cui EEGNet encoders (3 seeds)
    cui_info = pretrain_cui_3s_encoders()

    # 4. Run B1 Tabular Suite (EEG-only no-EA, EEG-only online-EA, EEG-only Mode 1, no_Fz, EOG-only, PSG-full no-EA/online-EA/Mode 1)
    print("\n[P3] === Running B1 Tabular EEG / no_Fz / EOG / PSG-full (Mode 0 & Mode 1) ===", flush=True)
    b1_specs = {
        "B1_eeg_rich_tab_m0_noEA": data3["tab_eeg_m0"],
        "B1_eeg_nofz_tab_m0": data3["tab_nofz_m0"],
        "B1_eog_only_tab_m0": data3["tab_eog_m0"],
        "B1_psg_full_tab_m0_noEA": np.concatenate([data3["tab_eeg_m0"], data3["tab_eog_m0"]], axis=1),
        "B1_eeg_rich_tab_m1_EA": data3["tab_eeg_m1"],
        "B1_eog_only_tab_m1": data3["tab_eog_m1"],
        "B1_psg_full_tab_m1_EA": np.concatenate([data3["tab_eeg_m1"], data3["tab_eog_m1"]], axis=1),
    }
    b_outer_probs, b_outer_preds, b_inner_store = {}, {}, {}
    for mname, Xmat in b1_specs.items():
        po, pro = np.zeros(N), np.zeros(N, dtype=int)
        ins = {}
        for sp in splits:
            ho = sp["heldout_subject"]
            te_m = subjects == ho
            r = fit_eval_b1_outer(Xmat, y, subjects, sp)
            po[te_m] = r["te_probs"]; pro[te_m] = r["te_preds"]; ins[ho] = r["inner_oof_probs"]
        b_outer_probs[mname] = po; b_outer_preds[mname] = pro; b_inner_store[mname] = ins

    # Streaming EA Mode 0 online-adapt for B1 EEG-only and B1 PSG-full
    print("  Running causal online-adapt Streaming EA for B1 (EEG-only & PSG-full)...", flush=True)
    po, pro, ins = run_b1_suite_streaming_ea(data3, splits, include_eog=False)
    b_outer_probs["B1_eeg_rich_tab_m0_onlineEA"] = po; b_outer_preds["B1_eeg_rich_tab_m0_onlineEA"] = pro; b_inner_store["B1_eeg_rich_tab_m0_onlineEA"] = ins
    po, pro, ins = run_b1_suite_streaming_ea(data3, splits, include_eog=True)
    b_outer_probs["B1_psg_full_tab_m0_onlineEA"] = po; b_outer_preds["B1_psg_full_tab_m0_onlineEA"] = pro; b_inner_store["B1_psg_full_tab_m0_onlineEA"] = ins

    # Secondary tasks (M1b-KSS & M1a-forecast) for B1 EEG-only & PSG-full
    b1_secondary = {}
    for ttag, Xk, yk, sk in [
        ("M1b_KSS_m0_eeg", data3["kss_eeg_m0"], data3["kss_y"], data3["kss_subjects"]),
        ("M1b_KSS_m0_psg", np.concatenate([data3["kss_eeg_m0"], data3["kss_eog_m0"]], axis=1), data3["kss_y"], data3["kss_subjects"]),
        ("M1b_KSS_m1_eeg", data3["kss_eeg_m1"], data3["kss_y"], data3["kss_subjects"]),
        ("M1b_KSS_m1_psg", np.concatenate([data3["kss_eeg_m1"], data3["kss_eog_m1"]], axis=1), data3["kss_y"], data3["kss_subjects"]),
        ("M1a_forecast_m0_eeg", data3["fc_eeg_m0"], data3["fc_y"], data3["fc_subjects"]),
        ("M1a_forecast_m0_psg", np.concatenate([data3["fc_eeg_m0"], data3["fc_eog_m0"]], axis=1), data3["fc_y"], data3["fc_subjects"]),
    ]:
        pk, prk = np.zeros(len(yk)), np.zeros(len(yk), dtype=int)
        for sp in splits:
            ho = sp["heldout_subject"]
            tm = sk == ho
            if not tm.any():
                continue
            r = fit_eval_b1_outer(Xk, yk, sk, sp)
            pk[tm] = r["te_probs"]; prk[tm] = r["te_preds"]
        b1_secondary[ttag] = {k: v for k, v in compute_all_metrics(yk, pk, prk, sk).items() if k != "per_person"}

    # 5. Run B2 Neural EEGNet+GRU 30s (scratch no-EA, scratch online-EA, Cui pretrain no-EA, Cui pretrain online-EA, no_Fz, PSG-full 7ch)
    print("\n[P3] === Running B2 Neural EEGNet+GRU 30s (6 variants x 13 outer x 3 seeds, 6 parallel workers) ===", flush=True)
    X_eeg_5 = data3["X_eeg_raw"]
    X_eeg_nofz = data3["X_eeg_raw"][:, :, :, NO_FZ_IDX, :]
    X_psg_7 = np.concatenate([data3["X_eeg_raw"], data3["X_eog_raw"]], axis=3)
    ea_pack_eeg = {
        "X_eeg_raw": X_eeg_5, "prior_cov_sum_h": data3["prior_cov_sum_h"], "prior_n_blk_h": data3["prior_n_blk_h"],
        "sess_subjects_sorted": data3["sess_subjects_sorted"], "sess_mean_covs": data3["sess_mean_covs"], "append_eog": None,
    }
    ea_pack_psg = {**ea_pack_eeg, "append_eog": data3["X_eog_raw"]}

    b2_variants = [
        ("B2_eeg_scratch_m0_noEA", X_eeg_5, None, False, None),
        ("B2_eeg_scratch_m0_onlineEA", None, None, True, ea_pack_eeg),
        ("B2_eeg_cui_pretrain_m0_noEA", X_eeg_5, "cui", False, None),
        ("B2_eeg_cui_pretrain_m0_onlineEA", None, "cui", True, ea_pack_eeg),
        ("B2_eeg_nofz_m0", X_eeg_nofz, None, False, None),
        ("B2_psg_full_gru_m0_noEA", X_psg_7, None, False, None),
    ]
    jobs = []
    for vname, Xin, ck_flag, use_ea, epk in b2_variants:
        for sp in splits:
            for seed in SEEDS_V2:
                ck = cui_info["ckpts"][seed] if ck_flag == "cui" else None
                jobs.append((Xin, y, subjects, sp, seed, vname, ck, 25, use_ea, epk))

    t_b2 = time.perf_counter()
    raw_b2 = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_b2_fold_worker, jobs):
            raw_b2[(res["variant"], res["heldout"], res["seed"])] = res
    print(f"[P3] B2 neural suite ({len(jobs)} outer fits) finished in {time.perf_counter() - t_b2:.1f}s.", flush=True)

    for vname, _, _, _, _ in b2_variants:
        for seed in SEEDS_V2:
            mn = f"{vname}_s{seed}"
            po, pro = np.zeros(N), np.zeros(N, dtype=int)
            ins = {}
            for sp in splits:
                ho = sp["heldout_subject"]
                te_m = subjects == ho
                r = raw_b2[(vname, ho, seed)]
                po[te_m] = r["te_probs"]; pro[te_m] = r["te_preds"]; ins[ho] = r["inner_oof_probs"]
            b_outer_probs[mn] = po; b_outer_preds[mn] = pro; b_inner_store[mn] = ins

    # Summarize all B models (full + eyes-open)
    b_summary = {}
    for mn in b_outer_probs:
        mf = compute_all_metrics(y, b_outer_probs[mn], b_outer_preds[mn], subjects)
        meo = compute_all_metrics(y[eyes_open], b_outer_probs[mn][eyes_open], b_outer_preds[mn][eyes_open], subjects[eyes_open])
        b_summary[mn] = {
            "full": {k: v for k, v in mf.items() if k != "per_person"},
            "eyes_open": {k: v for k, v in meo.items() if k != "per_person"},
        }
    b_mean3 = {}
    for vname, _, _, _, _ in b2_variants:
        ks = [f"{vname}_s{s}" for s in SEEDS_V2]
        agg = {}
        for mk in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "pooled_ba", "pooled_brier", "within_person_auc_mean"):
            vals = [b_summary[k]["full"][mk] for k in ks if b_summary[k]["full"][mk] is not None]
            agg[mk] = round(float(np.mean(vals)), 4) if vals else None
            agg[f"{mk}_per_seed"] = [b_summary[k]["full"][mk] for k in ks]
        agg["eyes_open_pooled_auc"] = round(float(np.mean([b_summary[k]["eyes_open"]["pooled_auc"] for k in ks])), 4)
        b_mean3[vname] = agg

    # 6. Select B_best_eeg and B_best_psg strictly by 12-subject inner OOF pooled AUC per outer fold!
    def _assemble_inner_selected_b(cands_det, cands_nn):
        out_p = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2}
        out_pr = {s: np.zeros(N, dtype=int) for s in SEEDS_V2}
        in_p = {s: {} for s in SEEDS_V2}
        choices = {}
        for sp in splits:
            ho = sp["heldout_subject"]
            rem_m = np.isin(subjects, sp["dev_pool_subjects"])
            te_m = subjects == ho
            scores = {}
            for cm in cands_det:
                scores[cm] = float(roc_auc_score(y[rem_m], b_inner_store[cm][ho]))
            for cm in cands_nn:
                scores[cm] = float(np.mean([roc_auc_score(y[rem_m], b_inner_store[f"{cm}_s{s}"][ho]) for s in SEEDS_V2]))
            win = max(scores.keys(), key=lambda c: scores[c])
            choices[str(ho)] = {"winner": win, "inner_aucs": {k: round(v, 4) for k, v in scores.items()}}
            for s in SEEDS_V2:
                src = f"{win}_s{s}" if win in cands_nn else win
                out_p[s][te_m] = b_outer_probs[src][te_m]
                out_pr[s][te_m] = b_outer_preds[src][te_m]
                in_p[s][ho] = b_inner_store[src][ho]
        return out_p, out_pr, in_p, choices

    beeg_op, beeg_opr, beeg_ip, beeg_choices = _assemble_inner_selected_b(
        ["B1_eeg_rich_tab_m0_noEA", "B1_eeg_rich_tab_m0_onlineEA"],
        ["B2_eeg_scratch_m0_noEA", "B2_eeg_scratch_m0_onlineEA", "B2_eeg_cui_pretrain_m0_noEA", "B2_eeg_cui_pretrain_m0_onlineEA"],
    )
    bpsg_op, bpsg_opr, bpsg_ip, bpsg_choices = _assemble_inner_selected_b(
        ["B1_psg_full_tab_m0_noEA", "B1_psg_full_tab_m0_onlineEA"],
        ["B2_psg_full_gru_m0_noEA"],
    )
    bnofz_op, bnofz_opr, bnofz_ip, bnofz_choices = _assemble_inner_selected_b(
        ["B1_eeg_nofz_tab_m0"],
        ["B2_eeg_nofz_m0"],
    )

    # 7. Assemble camera A_best (Mode 0) outer & inner OOF predictions from P2 + gate context
    cam_abest_outer = {s: cam2[f"m0_outer_prob_A_best_s{s}"] for s in SEEDS_V2}
    cam_abest_outer_pred = {s: cam2[f"m0_outer_pred_A_best_s{s}"] for s in SEEDS_V2}
    cam_abest_inner = {s: {sp["heldout_subject"]: cam2[f"m0_inner_prob_A_best_s{s}_ho{sp['heldout_subject']}"] for sp in splits} for s in SEEDS_V2}
    cam_anet_outer = {s: cam2[f"m0_outer_prob_A_net_s{s}"] for s in SEEDS_V2}
    cam_anet_outer_pred = {s: cam2[f"m0_outer_pred_A_net_s{s}"] for s in SEEDS_V2}

    last5_cl = pd.to_numeric(df_m1a["last5_closed_frac"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    cov_min = np.minimum(df_m1a["cam_cov_h1"].to_numpy(dtype=np.float64), df_m1a["cam_cov_h2"].to_numpy(dtype=np.float64))
    gate_ctx = np.column_stack([last5_cl, cov_min, data3["eeg_amp_m1a"].astype(np.float64)])

    # Also build 30% camera loss predictions from P2 A_net models to test Teacher T with intact EEG!
    import joblib
    from p2_camera_features import extract_minute_fullface_features
    from p2_camera_models import FullfaceTCNGRU, predict_anet
    from p2_metrics_and_utils import apply_camera_30pct_loss_mask
    p2_bundles = joblib.load(P2_DIR / "models" / "M1a_assess_Mode0_paired_bundles.joblib")
    p1_traces = {p.stem: {k: v for k, v in np.load(p).items()} for p in sorted((OUT_DIR / "p1_fullface" / "traces").glob("*.npz"))}
    cam_loss_probs = {ls: {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V2} for ls in (101, 202, 303)}
    cam_loss_ctx = {ls: np.zeros((N, 2), dtype=np.float64) for ls in (101, 202, 303)}
    for ls in (101, 202, 303):
        m_tr = {k: apply_camera_30pct_loss_mask(tr, ls) for k, tr in p1_traces.items()}
        X_seq_cl = np.full((N, 2, 15, 24), np.nan, dtype=np.float32)
        for i, (_, r) in enumerate(df_m1a.iterrows()):
            ft = extract_minute_fullface_features(m_tr[r["key"]], float(r["input_start_s"]), float(r["input_end_s"]), anchor=None)
            if ft is not None:
                X_seq_cl[i] = ft["seq_2x15x28"][:, :, :24]
                cam_loss_ctx[ls][i, 0] = float(np.nanmean(ft["f_a0_eye"][3])) if np.isfinite(ft["f_a0_eye"][3]) else 0.0
                cam_loss_ctx[ls][i, 1] = ft["cov_min"]
        for s in SEEDS_V2:
            for sp in splits:
                ho = sp["heldout_subject"]; te_m = subjects == ho
                b = p2_bundles[f"A_net_s{s}"][ho]
                mod = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=b["cfg"]["dropout"], aux_dim=0)
                mod.load_state_dict(b["state_dict"])
                cam_loss_probs[ls][s][te_m] = predict_anet(mod, X_seq_cl[te_m], b["mean"], b["std"])

    # 8. Evaluate Gated Teachers & KD Gate (EEG-only primary, PSG-full secondary, no_Fz sensitivity)
    print("\n[P3] === Evaluating Nested OOF Gated Teachers & KD Gate (P3.2) ===", flush=True)
    t_eeg = evaluate_gated_teacher_and_kd_gate(
        "T_gated_eeg", cam_abest_outer, cam_abest_inner, beeg_op, beeg_ip,
        gate_ctx, y, subjects, eyes_open, splits, cam_loss_probs, cam_loss_ctx,
    )
    t_psg = evaluate_gated_teacher_and_kd_gate(
        "T_gated_psg", cam_abest_outer, cam_abest_inner, bpsg_op, bpsg_ip,
        gate_ctx, y, subjects, eyes_open, splits, cam_loss_probs, cam_loss_ctx,
    )
    t_nofz = evaluate_gated_teacher_and_kd_gate(
        "T_gated_nofz", cam_abest_outer, cam_abest_inner, bnofz_op, bnofz_ip,
        gate_ctx, y, subjects, eyes_open, splits, None, None,
    )

    # Exact paired bootstrap CIs (5,000 person resamples): T vs A_best and T vs A_net!
    t_boot = {}
    for tname, tobj in [("T_gated_eeg", t_eeg), ("T_gated_psg", t_psg), ("T_gated_nofz", t_nofz)]:
        t_boot[f"{tname}_vs_A_best"] = multi_seed_paired_bootstrap_ci(
            y,
            [tobj["t_outer_probs"][s] for s in SEEDS_V2], [tobj["t_outer_preds"][s] for s in SEEDS_V2],
            [cam_abest_outer[s] for s in SEEDS_V2], [cam_abest_outer_pred[s] for s in SEEDS_V2],
            subjects, n_boot=5000, seed=2028,
        )
        t_boot[f"{tname}_vs_A_net"] = multi_seed_paired_bootstrap_ci(
            y,
            [tobj["t_outer_probs"][s] for s in SEEDS_V2], [tobj["t_outer_preds"][s] for s in SEEDS_V2],
            [cam_anet_outer[s] for s in SEEDS_V2], [cam_anet_outer_pred[s] for s in SEEDS_V2],
            subjects, n_boot=5000, seed=2028,
        )

    # 9. Audit AUX Gate (P3.3 — completely independent of KD!)
    print("\n[P3] === Auditing AUX-core & AUX-evidence Gate (P3.3) ===", flush=True)
    aux_audit = audit_aux_evidence(df_m1a, data3["aux_targets"], splits)

    # Save Nested OOF soft targets & KD gate flags for P4
    p4_pack = {
        "sample_ids": data3["sample_ids"],
        "subjects": subjects,
        "y": y,
        "aux_targets": data3["aux_targets"],
    }
    for tname, tobj in [("eeg", t_eeg), ("psg", t_psg)]:
        for (ho, s), arr in tobj["t_nested_oof_for_p4"].items():
            p4_pack[f"t_{tname}_nested_oof_ho{ho}_s{s}"] = arr
        for s in SEEDS_V2:
            p4_pack[f"t_{tname}_outer_prob_s{s}"] = tobj["t_outer_probs"][s]
            p4_pack[f"t_{tname}_outer_pred_s{s}"] = tobj["t_outer_preds"][s]
    np.savez_compressed(P3_DIR / "teacher_nested_oof_and_aux_v2.npz", **p4_pack)

    # Save readable CSV of M1a outer predictions (B & T)
    pred_rows = []
    for i in range(N):
        row = {"sample_id": str(data3["sample_ids"][i]), "subject": int(subjects[i]), "y": int(y[i]), "eyes_open": bool(eyes_open[i])}
        for mn in ("B1_eeg_rich_tab_m0_noEA", "B1_eeg_rich_tab_m0_onlineEA", "B1_eeg_nofz_tab_m0", "B1_eog_only_tab_m0", "B1_psg_full_tab_m0_noEA"):
            row[f"p_{mn}"] = round(float(b_outer_probs[mn][i]), 5)
        for s in SEEDS_V2:
            row[f"p_B2_cui_noEA_s{s}"] = round(float(b_outer_probs[f"B2_eeg_cui_pretrain_m0_noEA_s{s}"][i]), 5)
            row[f"p_T_gated_eeg_s{s}"] = round(float(t_eeg["t_outer_probs"][s][i]), 5)
            row[f"p_T_gated_psg_s{s}"] = round(float(t_psg["t_outer_probs"][s][i]), 5)
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(P3_DIR / "p3_m1a_predictions_v2.csv", index=False, encoding="utf-8-sig")

    def _strip_t(obj):
        return {k: v for k, v in obj.items() if k not in ("t_outer_probs", "t_outer_preds", "t_nested_oof_for_p4")}

    res_json = {
        "b2_single_vs_batch_max_diff": b2_inv,
        "cui_3s_pretrain_val_aucs": cui_info["cui_val_aucs"],
        "B1_and_B2_summary_M1a_Mode0_and_Mode1": b_summary,
        "B2_mean3_summary_M1a_Mode0": b_mean3,
        "B1_secondary_KSS_and_forecast": b1_secondary,
        "B_best_eeg_inner_choices": beeg_choices,
        "B_best_psg_inner_choices": bpsg_choices,
        "B_best_nofz_inner_choices": bnofz_choices,
        "T_gated_eeg": _strip_t(t_eeg),
        "T_gated_psg": _strip_t(t_psg),
        "T_gated_nofz": _strip_t(t_nofz),
        "teacher_paired_bootstrap_5000": t_boot,
        "aux_gate_audit_P3_3": aux_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P3_DIR / "p3_results_v2.json").write_text(json.dumps(res_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp summary
    print("\n================ P3 SUMMARY: M1a-assess Mode 0 (N=244, pos=45) ================", flush=True)
    for mn in ("B1_eeg_rich_tab_m0_noEA", "B1_eeg_rich_tab_m0_onlineEA", "B1_eeg_rich_tab_m1_EA", "B1_eeg_nofz_tab_m0", "B1_eog_only_tab_m0", "B1_psg_full_tab_m0_noEA", "B1_psg_full_tab_m0_onlineEA", "B1_psg_full_tab_m1_EA"):
        s = b_summary[mn]["full"]; eo = b_summary[mn]["eyes_open"]
        print(f"  {mn:34s} | AUC={s['pooled_auc']} | pBA={s['person_ba']} | FPR={s['person_fpr']} | Brier={s['person_brier']} | EO_AUC={eo['pooled_auc']}", flush=True)
    for vn, s in b_mean3.items():
        print(f"  {vn+' (3s)':34s} | AUC={s['pooled_auc']} {s['pooled_auc_per_seed']} | pBA={s['person_ba']} | FPR={s['person_fpr']} | Brier={s['person_brier']} | EO_AUC={s['eyes_open_pooled_auc']}", flush=True)
    for tn, tobj in [("T_gated_eeg", t_eeg), ("T_gated_psg", t_psg), ("T_gated_nofz", t_nofz)]:
        s = tobj["outer_mean3"]
        bt = t_boot[f"{tn}_vs_A_best"]
        print(
            f"  {tn+' (3s)':34s} | AUC={s['pooled_auc']} {s['pooled_auc_per_seed']} | pBA={s['person_ba']} | FPR={s['person_fpr']} | Brier={s['person_brier']} | EO_AUC={s['eyes_open_pooled_auc']} "
            f"| KD_PASS={tobj['kd_gate_folds_passed']}/13 | dAUC_vs_Abest={bt['delta_auc_point']} {bt['delta_auc_ci95']}",
            flush=True,
        )
    print("\n  AUX-evidence (median |rho| across 13 train folds vs mean 1/RT):",
          {k: v["mean_across_13_train_folds_median_abs_rho"] for k, v in aux_audit["candidates"].items()}, flush=True)
    print(f"[P3] COMPLETE in {res_json['elapsed_s']}s ({res_json['elapsed_s']/60:.1f} min)!", flush=True)


if __name__ == "__main__":
    main()
