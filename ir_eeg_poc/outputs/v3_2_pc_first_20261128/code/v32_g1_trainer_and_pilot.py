"""G1 Gate & V3-2 Fair Staged Pilot Engine (Plan v3.2 Sections 3, 6, 8, 9, 10, 11).
Implements:
1. Strictly causal neural models (left-padded CausalConv1d + unidirectional GRU + LayerNorm):
   - FullfaceTCNGRUCausal (v2.1 two-half mean baseline)
   - FullfaceTCNGRUOrdered (v3.2 ordered two-half [h1, h2, h2-h1] candidate)
2. Strict 2-level nested Teacher OOF generator (B1 + Causal Streaming EA, EEG-only 5ch):
   - For outer refit on S_outer (12 subjects): LOPO strictly inside S_outer, with nested C selection inside 11 fit subjects.
   - For every inner fold on S_inner_train (8 subjects): LOPO strictly inside S_inner_train, with nested C selection inside 7 fit subjects.
   - Guarantees ZERO leakage from outer heldout X, inner_val V_in, or target subject u!
3. Full G1 verification suite:
   - Step-level causality truncation test (<1e-6)
   - Single-vs-batch eval invariance (<1e-6)
   - Atomic checkpoint save -> destroy -> reload -> resume exact equivalence (<1e-6)
   - Standalone camera-only CPU float32 reload verification (<1e-6, zero aux/EEG/EOG/label keys)
   - Teacher ECE/Brier calibration & within-session autocorrelation audit (lags 1..5 min)
4. Fair staged 8-branch V3-2 Pilot on exact 244 synced DROZY DEV minutes (13 LOPO x 3 inner x 3 seeds [11, 29, 47]):
   A_cls, A_reg, A_reg_ordered, C_kd_uniform, C_eo_weighted, C_ctrl_shift_in_sess, C_ctrl_cross_sess, C_aux_eeg.
Strictly DEV subjects 2..14 ONLY (Person 1 blocked). Read-only on v2.1 outputs.
"""
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
import torch.nn.functional as F

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
V2_DIR = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
G1_DIR = OUT_V3 / "g1_v32_pilot"
G1_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_V3 / "code"))
from v32_ref_loader import DEV_SUBJECTS, assert_subject_allowed, ensure_v2_ref_file  # noqa: E402

# Load v2 metrics utilities cleanly from materialized read-only snapshot
_m_path = ensure_v2_ref_file("code/p2_metrics_and_utils.py")
sys.path.insert(0, str(_m_path.parent))
from p2_metrics_and_utils import (  # noqa: E402
    compute_all_metrics,
    compute_person_class_weights,
    multi_seed_paired_bootstrap_ci,
    select_threshold_v2,
)

SEEDS_V3 = [11, 29, 47]
ANET_CFGS = {
    "cfg0_d15_wd1e3": {"dropout": 0.15, "wd": 1e-3, "lr": 1.5e-3, "batch_size": 32},
    "cfg1_d30_wd5e3": {"dropout": 0.30, "wd": 5e-3, "lr": 1.0e-3, "batch_size": 32},
}

# EEG feature extraction constants matching v2.1 P3
BIPOLAR_PAIRS = [(1, 4), (2, 3), (2, 4), (3, 4), (0, 4)]
BANDS_6 = [(1.0, 4.0), (4.0, 8.0), (8.0, 10.0), (10.0, 13.0), (13.0, 20.0), (20.0, 30.0)]
FS_OUT = 128.0
POWER_EPS = 1e-6
COV_SHRINK = 0.05
EA_PRIOR_N0 = 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. Pure-NumPy Causal Streaming EA & B1 Tabular Extractor (Self-Contained)
# ==============================================================================
def inv_sqrt_spd(M: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs * (eigvals ** -0.5)[None, :]) @ eigvecs.T


def reg_cov_3s(seg_c_t: np.ndarray, shrink: float = COV_SHRINK) -> np.ndarray:
    x = seg_c_t.astype(np.float64)
    x = x - np.mean(x, axis=-1, keepdims=True)
    C = (x @ x.T) / max(x.shape[1] - 1, 1)
    tr = float(np.trace(C)) / max(C.shape[0], 1)
    return (1.0 - shrink) * C + max(tr, 1e-3) * shrink * np.eye(C.shape[0], dtype=np.float64)


def log_euclidean_vec(C: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(0.5 * (C + C.T))
    eigvals = np.maximum(eigvals, 1e-6)
    L = (eigvecs * np.log(eigvals)[None, :]) @ eigvecs.T
    d = L.shape[0]
    rt2 = np.sqrt(2.0)
    return np.array([L[i, j] if i == j else rt2 * L[i, j] for i in range(d) for j in range(i, d)], dtype=np.float32)


def extract_eeg_30s_tab(seg_10x5x384: np.ndarray) -> np.ndarray:
    uni = seg_10x5x384
    bip = np.stack([seg_10x5x384[:, a, :] - seg_10x5x384[:, b, :] for a, b in BIPOLAR_PAIRS], axis=1)
    all_ch = np.concatenate([uni, bip], axis=1).astype(np.float64)
    freqs, psd = signal.welch(all_ch, fs=FS_OUT, nperseg=256, noverlap=128, axis=-1)
    df = freqs[1] - freqs[0]
    bp_lin = np.zeros((10, all_ch.shape[1], len(BANDS_6)), dtype=np.float64)
    for bi, (f0, f1) in enumerate(BANDS_6):
        m = (freqs >= f0) & (freqs < f1)
        bp_lin[:, :, bi] = np.sum(psd[:, :, m], axis=-1) * df
    bp_log = np.log(bp_lin + POWER_EPS)

    lp_mean = bp_log.mean(axis=0).reshape(-1)
    lp_std = bp_log.std(axis=0).reshape(-1)
    lp_q50 = np.percentile(bp_log, 50, axis=0)
    lp_q90 = np.percentile(bp_log, 90, axis=0)
    lp_max = np.max(bp_log, axis=0)
    burst_q90_50 = (lp_q90 - lp_q50).reshape(-1)
    burst_max_med = (lp_max - lp_q50).reshape(-1)

    p_mean_ch = bp_lin.mean(axis=0)
    p_theta = p_mean_ch[:, 1]
    p_la, p_ha = p_mean_ch[:, 2], p_mean_ch[:, 3]
    p_alpha = p_la + p_ha
    p_beta = p_mean_ch[:, 4] + p_mean_ch[:, 5]
    r_tb = np.log((p_theta + POWER_EPS) / (p_beta + POWER_EPS))
    r_lh = np.log((p_la + POWER_EPS) / (p_ha + POWER_EPS))
    r_tab = np.log((p_theta + p_alpha + POWER_EPS) / (p_beta + POWER_EPS))

    p_first = bp_lin[:3, :5, :].mean(axis=(0, 1))
    p_last = bp_lin[-3:, :5, :].mean(axis=(0, 1))
    trend_tab = float(
        np.log((p_last[1] + p_last[2] + p_last[3] + POWER_EPS) / (p_last[4] + p_last[5] + POWER_EPS))
        - np.log((p_first[1] + p_first[2] + p_first[3] + POWER_EPS) / (p_first[4] + p_first[5] + POWER_EPS))
    )
    flat_uni = uni.transpose(1, 0, 2).reshape(5, -1)
    log_cov_vec = log_euclidean_vec(reg_cov_3s(flat_uni))
    amp_log = float(np.log(np.mean(np.std(uni, axis=-1)) + 1e-3))
    return np.concatenate([
        lp_mean, lp_std, burst_q90_50, burst_max_med,
        r_tb, r_lh, r_tab, [trend_tab, amp_log], log_cov_vec,
    ]).astype(np.float32)


def compute_b1_ea_features_for_subset(
    X_eeg_raw: np.ndarray,
    prior_cov_sum: np.ndarray,
    prior_n_blk: np.ndarray,
    sess_subjects: np.ndarray,
    sess_mean_covs: np.ndarray,
    fit_subjects: list[int],
    sample_indices: np.ndarray,
) -> np.ndarray:
    """Compute strictly causal Streaming EA tabular features for `sample_indices`,
    using prior covariance R0 fitted EXCLUSIVELY on `fit_subjects`."""
    tr_s_mask = np.isin(sess_subjects, fit_subjects)
    R0 = sess_mean_covs[tr_s_mask].mean(axis=0).astype(np.float64)
    tr = float(np.trace(R0)) / 5.0
    R0 = (1.0 - COV_SHRINK) * 0.5 * (R0 + R0.T) + COV_SHRINK * max(tr, 1e-3) * np.eye(5)

    out = []
    for i in sample_indices:
        halves = []
        for h in range(2):
            seg_ea = np.empty((10, 5, 384), dtype=np.float32)
            for k in range(10):
                np_k = int(prior_n_blk[i, h, k])
                Rk = (EA_PRIOR_N0 * R0 + prior_cov_sum[i, h, k].astype(np.float64)) / float(EA_PRIOR_N0 + np_k)
                W = inv_sqrt_spd(Rk).astype(np.float32)
                seg_ea[k] = W @ X_eeg_raw[i, h, k]
            halves.append(extract_eeg_30s_tab(seg_ea))
        out.append(np.concatenate([0.5 * (halves[0] + halves[1]), halves[1]]))
    return np.stack(out, axis=0)


def fit_predict_b1_ea_for_target(
    eeg_bundle: dict,
    y: np.ndarray,
    subjects: np.ndarray,
    fit_subjects: list[int],
    target_subjects: list[int],
) -> tuple[np.ndarray, float]:
    """Fit B1+Streaming EA strictly on `fit_subjects` (choosing C in {0.05, 0.25, 1.0} via LOPO inside `fit_subjects`,
    NEVER touching `target_subjects`), and return predicted probabilities for `target_subjects`."""
    assert set(fit_subjects).isdisjoint(set(target_subjects)), "Boundary breach: target in fit_subjects!"
    fit_idx = np.where(np.isin(subjects, fit_subjects))[0]
    tgt_idx = np.where(np.isin(subjects, target_subjects))[0]
    comb_idx = np.concatenate([fit_idx, tgt_idx])

    X_comb = compute_b1_ea_features_for_subset(
        eeg_bundle["X_eeg_raw"], eeg_bundle["prior_cov_sum_h"], eeg_bundle["prior_n_blk_h"],
        eeg_bundle["sess_subjects_sorted"], eeg_bundle["sess_mean_covs"],
        fit_subjects, comb_idx,
    )
    n_fit = len(fit_idx)
    X_fit = X_comb[:n_fit]
    X_tgt = X_comb[n_fit:]
    y_fit = y[fit_idx]
    s_fit = subjects[fit_idx]

    # Select C strictly by LOPO inside fit_subjects (never touching target_subjects!)
    best_C, best_auc = 0.25, -1.0
    uniq_fit = sorted(np.unique(s_fit).tolist())
    for Cval in (0.05, 0.25, 1.0):
        in_p = np.zeros(n_fit, dtype=np.float64)
        for u in uniq_fit:
            tr_m = s_fit != u
            va_m = s_fit == u
            if len(np.unique(y_fit[tr_m])) < 2:
                in_p[va_m] = float(y_fit[tr_m].mean())
                continue
            sc = StandardScaler().fit(X_fit[tr_m])
            w = compute_person_class_weights(y_fit[tr_m], s_fit[tr_m])
            clf = LogisticRegression(C=Cval, max_iter=2000, solver="lbfgs", random_state=0)
            clf.fit(sc.transform(X_fit[tr_m]), y_fit[tr_m], sample_weight=w)
            in_p[va_m] = clf.predict_proba(sc.transform(X_fit[va_m]))[:, 1]
        auc = float(roc_auc_score(y_fit, in_p)) if len(np.unique(y_fit)) == 2 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_C = Cval

    sc_f = StandardScaler().fit(X_fit)
    w_f = compute_person_class_weights(y_fit, s_fit)
    clf_f = LogisticRegression(C=best_C, max_iter=2000, solver="lbfgs", random_state=0)
    clf_f.fit(sc_f.transform(X_fit), y_fit, sample_weight=w_f)
    p_tgt = clf_f.predict_proba(sc_f.transform(X_tgt))[:, 1]
    return p_tgt, best_C


def _oof_outer_fold_worker(args):
    """Build strict 2-level nested Teacher OOF for ONE outer fold:
    - Outer prediction on heldout `ho` (fitted on 12 rem subjects)
    - Outer-refit OOF targets for the 12 rem subjects (12-way LOPO strictly inside rem)
    - Inner-train OOF targets for EACH of the 3 inner folds (8-way LOPO strictly inside inner_train,
      NEVER seeing inner_val or heldout!)
    """
    sp, eeg_bundle, y, subjects, data_hash = args
    ho = int(sp["heldout_subject"])
    rem = [int(s) for s in sp["dev_pool_subjects"]]
    audit_records = []

    # 1) Outer prediction for heldout subject `ho`
    p_ho, c_ho = fit_predict_b1_ea_for_target(eeg_bundle, y, subjects, fit_subjects=rem, target_subjects=[ho])
    audit_records.append({
        "outer_heldout": ho, "level": "outer_test", "inner_fold": -1,
        "target_subject": ho, "fit_subjects": rem, "excluded_inner_val": [],
        "chosen_C": c_ho, "data_sha256": data_hash,
    })

    # 2) Outer-refit OOF for all 12 subjects in `rem` (each u predicted by rem \ {u})
    rem_idx = np.where(np.isin(subjects, rem))[0]
    s_rem = subjects[rem_idx]
    q_outer_rem = np.full(len(rem_idx), np.nan, dtype=np.float64)
    for u in rem:
        fit_s = [x for x in rem if x != u]
        assert ho not in fit_s and u not in fit_s
        p_u, c_u = fit_predict_b1_ea_for_target(eeg_bundle, y, subjects, fit_subjects=fit_s, target_subjects=[u])
        q_outer_rem[s_rem == u] = p_u
        audit_records.append({
            "outer_heldout": ho, "level": "outer_refit_oof", "inner_fold": -1,
            "target_subject": u, "fit_subjects": fit_s, "excluded_inner_val": [],
            "chosen_C": c_u, "data_sha256": data_hash,
        })
    assert np.isfinite(q_outer_rem).all()

    # 3) Inner-train OOF for EACH inner fold (each u in inner_train predicted strictly by inner_train \ {u}!)
    q_inner_by_fold = {}
    for iv in sp["inner_val_folds"]:
        iv_k = int(iv["inner_fold"])
        itr_subs = [int(s) for s in iv["inner_train_subjects"]]
        iva_subs = [int(s) for s in iv["inner_val_subjects"]]
        itr_idx = np.where(np.isin(subjects, itr_subs))[0]
        s_itr = subjects[itr_idx]
        q_iv = np.full(len(itr_idx), np.nan, dtype=np.float64)
        for u in itr_subs:
            fit_s = [x for x in itr_subs if x != u]
            # Hard mathematical assertions guaranteeing Plan v3.2 Section 6 line 90!
            assert ho not in fit_s
            assert u not in fit_s
            assert set(fit_s).isdisjoint(set(iva_subs))
            p_u, c_u = fit_predict_b1_ea_for_target(eeg_bundle, y, subjects, fit_subjects=fit_s, target_subjects=[u])
            q_iv[s_itr == u] = p_u
            audit_records.append({
                "outer_heldout": ho, "level": "inner_train_oof", "inner_fold": iv_k,
                "target_subject": u, "fit_subjects": fit_s, "excluded_inner_val": iva_subs,
                "chosen_C": c_u, "data_sha256": data_hash,
            })
        assert np.isfinite(q_iv).all()
        q_inner_by_fold[iv_k] = q_iv

    return {
        "ho": ho,
        "p_ho": p_ho,
        "q_outer_rem": q_outer_rem,
        "q_inner_by_fold": q_inner_by_fold,
        "audit_records": audit_records,
    }


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if m.any():
            ece += (m.sum() / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return round(float(ece), 4)


def audit_teacher_autocorrelation_and_controls(q_outer_all: np.ndarray, keys: np.ndarray):
    """Plan v3.2 Section 6 line 97: Measure within-session autocorrelation across lags 1..5 min
    and correlation between aligned teacher OOF vs within-session circular-shifted control."""
    lag_corrs = {}
    for lag in range(1, 6):
        xs, ys = [], []
        for k in np.unique(keys):
            v = q_outer_all[keys == k]
            if len(v) > lag:
                xs.extend(v[:-lag].tolist())
                ys.extend(v[lag:].tolist())
        lag_corrs[f"lag_{lag}_min"] = round(float(spearmanr(xs, ys)[0]), 4) if len(xs) >= 5 else None

    # Circular shift within session by floor(len/2) (v2 control)
    shifted = np.copy(q_outer_all)
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        if len(idx) >= 2:
            shifted[idx] = np.roll(q_outer_all[idx], shift=max(1, len(idx) // 2))
    rho_shift = round(float(spearmanr(q_outer_all, shifted)[0]), 4)
    return {
        "within_session_autocorrelation_spearman": lag_corrs,
        "aligned_vs_within_session_half_shift_spearman": rho_shift,
        "warning_slow_drift_retained_under_within_session_shift": bool(abs(rho_shift) >= 0.25),
    }


# ==============================================================================
# 2. Strictly Causal Neural Models & Plan v3.2 Eyes-Open-Weighted KD Loss
# ==============================================================================
class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padding only so step t depends ONLY on <= t)."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class FullfaceTCNGRUCausal(nn.Module):
    """Strictly causal TCN-GRU supporting BOTH:
    - ordered_halves=False: v2.1 baseline (mean across two 30s halves)
    - ordered_halves=True:  v3.2 candidate preserving temporal order [h1, h2, h2 - h1]
    Uses LayerNorm only (exact single-vs-batch invariance).
    """
    def __init__(self, in_dim: int = 24, hidden_dim: int = 32, dropout: float = 0.30,
                 aux_dim: int = 0, ordered_halves: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.aux_dim = aux_dim
        self.ordered_halves = ordered_halves
        self.tcn1 = CausalConv1d(in_dim, hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.ln = nn.LayerNorm(hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)

        head_in = hidden_dim * 3 if ordered_halves else hidden_dim
        self.head_cls = nn.Linear(head_in, 1)
        self.head_reg = nn.Linear(head_in, 1)
        self.head_aux = nn.Linear(head_in, aux_dim) if aux_dim > 0 else None

    def encode_30s_steps(self, x30: torch.Tensor) -> torch.Tensor:
        """Return causal per-step sequence [N, T, H] for step-level causality testing."""
        z = x30.transpose(1, 2)
        z = self.drop(F.relu(self.tcn1(z)))
        z = self.drop(F.relu(self.tcn2(z)))
        out, _ = self.gru(z.transpose(1, 2))
        return self.ln(out)

    def encode_30s(self, x30: torch.Tensor) -> torch.Tensor:
        out = self.encode_30s_steps(x30)
        w = torch.softmax(self.attn(out), dim=1)
        return (w * out).sum(dim=1)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        # x: [B, S=2, T=15, D]
        B, S, T, D = x.shape
        h = self.encode_30s(x.reshape(B * S, T, D)).reshape(B, S, self.hidden_dim)
        if self.ordered_halves:
            h_ord = torch.cat([h[:, 0], h[:, 1], h[:, 1] - h[:, 0]], dim=-1)  # [B, 3H]
            p_agg = torch.sigmoid(self.head_cls(h_ord).squeeze(-1))
            r_agg = self.head_reg(h_ord).squeeze(-1)
            aux_agg = self.head_aux(h_ord) if self.head_aux is not None else None
        else:
            p_agg = torch.sigmoid(self.head_cls(h).squeeze(-1)).mean(dim=1)
            r_agg = self.head_reg(h).squeeze(-1).mean(dim=1)
            aux_agg = self.head_aux(h).mean(dim=1) if self.head_aux is not None else None
        if not return_all:
            return p_agg
        return p_agg, r_agg, aux_agg

    def strip_auxiliary_head(self):
        self.head_aux = None
        self.aux_dim = 0


def eyes_open_weighted_kd_loss_v32(
    p_student: torch.Tensor,
    y_true: torch.Tensor,
    q_teacher_eeg_oof: torch.Tensor,
    is_eyes_open: torch.Tensor,
    sample_w: torch.Tensor,
    lambda_kd: float = 0.25,
    w_eyes_open: float = 1.0,
    w_eyes_closed: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Plan v3.2 Section 6 & 12 loss:
    - Float32 BCE outside autocast.
    - Denominator of KD excludes eye-open multiplier so 0.25 attenuation is NEVER cancelled out.
    - Unknown eye state (NaN or not in {0, 1}) receives ZERO KD weight.
    """
    with torch.autocast(device_type=p_student.device.type, enabled=False):
        p = p_student.float().clamp(1e-5, 1.0 - 1e-5)
        sw = sample_w.float()
        cls = (F.binary_cross_entropy(p, y_true.float(), reduction="none") * sw).sum() / sw.sum().clamp(min=1e-6)
        if lambda_kd <= 0.0:
            return cls, torch.zeros((), dtype=torch.float32, device=p.device)
        finite_q = torch.isfinite(q_teacher_eeg_oof)
        valid_eye = (is_eyes_open == 0) | (is_eyes_open == 1)
        valid = finite_q & valid_eye
        if not valid.any():
            return cls, torch.zeros((), dtype=torch.float32, device=p.device)
        q = torch.nan_to_num(q_teacher_eeg_oof.detach().float(), nan=0.5).clamp(1e-5, 1.0 - 1e-5)
        ew = torch.where(is_eyes_open == 1, float(w_eyes_open), float(w_eyes_closed))
        base_w = valid.float() * sw
        kd = (F.binary_cross_entropy(p, q, reduction="none") * base_w * ew).sum() / base_w.sum().clamp(min=1e-6)
    return cls, kd


def fit_seq_scaler(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    D = X_tr.shape[-1]
    flat = X_tr.reshape(-1, D)
    mean = np.zeros(D, dtype=np.float32)
    std = np.ones(D, dtype=np.float32)
    for c in range(D):
        v = flat[:, c]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            mean[c] = float(np.mean(v))
            s = float(np.std(v))
            std[c] = s if s > 1e-6 else 1.0
    return mean, std


def apply_seq_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xn = (X - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
    return np.where(np.isfinite(Xn), np.clip(Xn, -8.0, 8.0), 0.0).astype(np.float32)


# ==============================================================================
# 3. Atomic Checkpoint Save & Resume Trainer (Plan v3.2 Section 10 & Gate G1)
# ==============================================================================
def save_checkpoint_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train_with_checkpoint_support(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sub_tr: np.ndarray,
    X_va: np.ndarray | None,
    seed: int,
    max_epochs: int,
    cfg: dict,
    ordered_halves: bool = False,
    reg_y_tr: np.ndarray | None = None,
    lambda_reg: float = 0.0,
    aux_y_tr: np.ndarray | None = None,
    lambda_aux: float = 0.0,
    kd_soft_tr: np.ndarray | None = None,
    eo_state_tr: np.ndarray | None = None,
    lambda_kd: float = 0.0,
    w_eyes_open: float = 1.0,
    w_eyes_closed: float = 0.25,
    return_model: bool = False,
    ckpt_path: Path | None = None,
    stop_after_epoch: int | None = None,
    data_hash: str = "",
    meta_tag: dict | None = None,
):
    """End-to-end trainer with full atomic checkpoint & exact RNG resume support."""
    mean, std = fit_seq_scaler(X_tr)
    xt = torch.from_numpy(apply_seq_scaler(X_tr, mean, std))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    wt = torch.from_numpy(compute_person_class_weights(y_tr, sub_tr).astype(np.float32))

    has_reg = reg_y_tr is not None and np.isfinite(reg_y_tr).sum() >= 10 and lambda_reg > 0
    reg_mean, reg_std = 0.0, 1.0
    if has_reg:
        fv = reg_y_tr[np.isfinite(reg_y_tr)]
        reg_mean, reg_std = float(np.mean(fv)), max(float(np.std(fv)), 1e-6)
        rt_t = torch.from_numpy(np.where(np.isfinite(reg_y_tr), (reg_y_tr - reg_mean) / reg_std, 0.0).astype(np.float32))
        rm_t = torch.from_numpy(np.isfinite(reg_y_tr).astype(np.float32))
    else:
        rt_t = rm_t = None

    aux_dim = 0
    at_t = am_t = None
    if aux_y_tr is not None and lambda_aux > 0:
        A_raw = np.asarray(aux_y_tr, dtype=np.float64)
        if A_raw.ndim == 1:
            A_raw = A_raw[:, None]
        keep = [c for c in range(A_raw.shape[1]) if np.isfinite(A_raw[:, c]).sum() >= 10 and np.nanstd(A_raw[:, c]) >= 1e-4]
        if keep:
            aux_dim = len(keep)
            A_sel = A_raw[:, keep]
            am = np.nanmean(A_sel, axis=0)
            as_ = np.maximum(np.nanstd(A_sel, axis=0), 1e-6)
            A_norm = np.where(np.isfinite(A_sel), (A_sel - am) / as_, 0.0).astype(np.float32)
            at_t = torch.from_numpy(np.clip(A_norm, -6.0, 6.0))
            am_t = torch.from_numpy(np.isfinite(A_sel).astype(np.float32))

    has_kd = kd_soft_tr is not None and eo_state_tr is not None and lambda_kd > 0
    if has_kd:
        kd_t = torch.from_numpy(kd_soft_tr.astype(np.float32))
        eo_t = torch.from_numpy(eo_state_tr.astype(np.float32))
    else:
        kd_t = eo_t = None

    resuming = ckpt_path is not None and ckpt_path.exists()
    if not resuming:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    model = FullfaceTCNGRUCausal(
        in_dim=X_tr.shape[-1], hidden_dim=32, dropout=cfg["dropout"],
        aux_dim=aux_dim, ordered_halves=ordered_halves,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=max_epochs)
    scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu", enabled=False)
    gen = torch.Generator()
    if not resuming:
        gen.manual_seed(seed)

    start_ep = 0
    val_curve = np.zeros((max_epochs, len(X_va)), dtype=np.float64) if X_va is not None else None

    if resuming:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["amp_scaler_state_dict"])
        random.setstate(ck["python_rng_state"])
        np.random.set_state(ck["numpy_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        gen.set_state(ck["data_gen_state"])
        start_ep = int(ck["epoch"])
        if val_curve is not None and ck.get("val_curve") is not None:
            val_curve[:start_ep] = ck["val_curve"][:start_ep]

    xv = torch.from_numpy(apply_seq_scaler(X_va, mean, std)) if X_va is not None else None
    batch_size = cfg.get("batch_size", 32)

    for ep in range(start_ep, max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            p_agg, r_agg, aux_agg = model(xt[idx], return_all=True)
            if has_kd:
                loss_cls, loss_kd = eyes_open_weighted_kd_loss_v32(
                    p_agg, yt[idx], kd_t[idx], eo_t[idx], wt[idx],
                    lambda_kd=lambda_kd, w_eyes_open=w_eyes_open, w_eyes_closed=w_eyes_closed,
                )
                loss = loss_cls + lambda_kd * loss_kd
            else:
                loss_cls, _ = eyes_open_weighted_kd_loss_v32(
                    p_agg, yt[idx], torch.full_like(p_agg, float("nan")), torch.full_like(p_agg, float("nan")),
                    wt[idx], lambda_kd=0.0,
                )
                loss = loss_cls

            if has_reg:
                rm = rm_t[idx]
                if rm.sum() > 0:
                    loss_reg = (((r_agg - rt_t[idx]) ** 2) * rm * wt[idx]).sum() / (rm * wt[idx]).sum().clamp(min=1e-6)
                    loss = loss + lambda_reg * loss_reg

            if aux_dim > 0 and aux_agg is not None:
                am = am_t[idx]
                if am.sum() > 0:
                    per_sample_mse = (((aux_agg - at_t[idx]) ** 2) * am).sum(dim=1) / am.sum(dim=1).clamp(min=1.0)
                    has_any = (am.sum(dim=1) > 0).float()
                    loss_aux = (per_sample_mse * has_any * wt[idx]).sum() / (has_any * wt[idx]).sum().clamp(min=1e-6)
                    loss = loss + lambda_aux * loss_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if xv is not None:
            model.eval()
            with torch.no_grad():
                val_curve[ep] = model(xv, return_all=False).numpy()

        if ckpt_path is not None:
            save_checkpoint_atomic(ckpt_path, {
                "epoch": ep + 1,
                "seed": seed,
                "data_sha256": data_hash,
                "meta": meta_tag or {},
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "amp_scaler_state_dict": scaler.state_dict(),
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "data_gen_state": gen.get_state(),
                "scaler_mean": mean,
                "scaler_std": std,
                "reg_stats": {"mean": reg_mean, "std": reg_std},
                "val_curve": val_curve,
            })

        if stop_after_epoch is not None and (ep + 1) >= stop_after_epoch:
            break

    if return_model:
        return model, mean, std
    return val_curve


def predict_model(model: FullfaceTCNGRUCausal, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(apply_seq_scaler(X, mean, std))
    with torch.no_grad():
        return model(xt, return_all=False).numpy()


def run_g1_scientific_guards(X_m0: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                             reg_y: np.ndarray, eo_state: np.ndarray, q_oof_sample: np.ndarray,
                             keys: np.ndarray, data_hash: str) -> dict:
    """Execute & verify ALL Gate G1 technical proofs on real DROZY DEV tensors."""
    res = {}

    # 1) Step-level causality truncation test (corrupting future steps > t must give 0 diff at <= t)
    torch.manual_seed(0)
    m_v2 = FullfaceTCNGRUCausal(in_dim=24, hidden_dim=32, dropout=0.0, ordered_halves=False).eval()
    m_ord = FullfaceTCNGRUCausal(in_dim=24, hidden_dim=32, dropout=0.0, ordered_halves=True).eval()
    x_seq = torch.randn(4, 15, 24)
    x_fut = x_seq.clone()
    t_cut = 8
    x_fut[:, t_cut + 1 :, :] = 999.0  # Extreme future perturbation
    with torch.no_grad():
        h_orig = m_v2.encode_30s_steps(x_seq)[:, : t_cut + 1, :]
        h_pert = m_v2.encode_30s_steps(x_fut)[:, : t_cut + 1, :]
        max_caus_diff = float((h_orig - h_pert).abs().max().item())
    assert max_caus_diff < 1e-6, f"Causality test failed: {max_caus_diff}"
    res["step_causality_truncation_max_diff"] = max_caus_diff

    # 2) Single-sample vs batch eval invariance (both baseline & ordered architectures)
    xb = torch.randn(6, 2, 15, 24)
    with torch.no_grad():
        d_v2 = float((m_v2(xb) - torch.cat([m_v2(xb[i : i + 1]) for i in range(6)])).abs().max().item())
        d_ord = float((m_ord(xb) - torch.cat([m_ord(xb[i : i + 1]) for i in range(6)])).abs().max().item())
    assert d_v2 < 1e-6 and d_ord < 1e-6
    res["single_vs_batch_invariance_v2ref"] = d_v2
    res["single_vs_batch_invariance_ordered"] = d_ord

    # 3) Atomic Checkpoint Save -> Stop -> Reload -> Resume Equivalence Test (< 1e-6)
    tr_m = subjects != 2
    va_m = subjects == 2
    cfg_t = ANET_CFGS["cfg1_d30_wd5e3"]
    t_ckpt0 = time.perf_counter()
    m_full, mn_f, sd_f = train_with_checkpoint_support(
        X_m0[tr_m], y[tr_m], subjects[tr_m], X_va=None, seed=11, max_epochs=6, cfg=cfg_t,
        reg_y_tr=reg_y[tr_m], lambda_reg=0.25, kd_soft_tr=q_oof_sample, eo_state_tr=eo_state[tr_m],
        lambda_kd=0.25, w_eyes_open=1.0, w_eyes_closed=0.25, return_model=True,
    )
    p_full = predict_model(m_full, X_m0[va_m], mn_f, sd_f)

    with tempfile.TemporaryDirectory() as tmpd:
        ckp = Path(tmpd) / "g1_resume_test.pt"
        # Run epochs 1..3 then stop
        _ = train_with_checkpoint_support(
            X_m0[tr_m], y[tr_m], subjects[tr_m], X_va=None, seed=11, max_epochs=6, cfg=cfg_t,
            reg_y_tr=reg_y[tr_m], lambda_reg=0.25, kd_soft_tr=q_oof_sample, eo_state_tr=eo_state[tr_m],
            lambda_kd=0.25, w_eyes_open=1.0, w_eyes_closed=0.25, return_model=True,
            ckpt_path=ckp, stop_after_epoch=3, data_hash=data_hash, meta_tag={"test": "stop_resume"},
        )
        # Resume epochs 4..6 from atomic checkpoint
        m_res, mn_r, sd_r = train_with_checkpoint_support(
            X_m0[tr_m], y[tr_m], subjects[tr_m], X_va=None, seed=11, max_epochs=6, cfg=cfg_t,
            reg_y_tr=reg_y[tr_m], lambda_reg=0.25, kd_soft_tr=q_oof_sample, eo_state_tr=eo_state[tr_m],
            lambda_kd=0.25, w_eyes_open=1.0, w_eyes_closed=0.25, return_model=True,
            ckpt_path=ckp, stop_after_epoch=None, data_hash=data_hash,
        )
        p_res = predict_model(m_res, X_m0[va_m], mn_r, sd_r)
        max_w_diff = max(float((m_full.state_dict()[k] - m_res.state_dict()[k]).abs().max().item()) for k in m_full.state_dict())
        max_p_diff = float(np.max(np.abs(p_full - p_res)))
        assert max_w_diff < 1e-6 and max_p_diff < 1e-6, f"Resume mismatch: w={max_w_diff}, p={max_p_diff}"

        # 4) Standalone camera-only CPU float32 reload test (with aux head stripped + NaN check)
        m_res.strip_auxiliary_head()
        cam_ckp = Path(tmpd) / "cam_only_export.pt"
        sd_cam = {k: v.detach().cpu() for k, v in m_res.state_dict().items()}
        assert all("aux" not in k for k in sd_cam.keys())
        save_checkpoint_atomic(cam_ckp, {"state_dict": sd_cam, "mean": mn_r, "std": sd_r, "requires_eeg_or_labels": False})
        loaded = torch.load(cam_ckp, map_location="cpu", weights_only=False)
        m_re = FullfaceTCNGRUCausal(in_dim=24, hidden_dim=32, dropout=cfg_t["dropout"], aux_dim=0, ordered_halves=False)
        m_re.load_state_dict(loaded["state_dict"], strict=True)
        p_re = predict_model(m_re, X_m0[va_m], loaded["mean"], loaded["std"])
        max_reload_diff = float(np.max(np.abs(p_res - p_re)))
        # All-NaN missing frame check
        x_nan = np.full((2, 2, 15, 24), np.nan, dtype=np.float32)
        p_nan = predict_model(m_re, x_nan, loaded["mean"], loaded["std"])
        nan_ok = bool(np.isfinite(p_nan).all() and ((p_nan >= 0) & (p_nan <= 1)).all())
        assert max_reload_diff < 1e-6 and nan_ok

    res["checkpoint_stop_resume_max_weight_diff"] = max_w_diff
    res["checkpoint_stop_resume_max_prob_diff"] = max_p_diff
    res["standalone_cpu_float32_reload_max_diff"] = max_reload_diff
    res["missing_frame_all_nan_finite_ok"] = nan_ok
    res["single_6epoch_fold_wall_s"] = round(time.perf_counter() - t_ckpt0, 3)
    res["g1_technical_gate_passed"] = True
    return res


# ==============================================================================
# 4. Fair Nested Outer-Fold Worker for V3-2 Staged Branches
# ==============================================================================
def make_shifted_within_session(q_arr: np.ndarray, keys_sub: np.ndarray) -> np.ndarray:
    out = np.copy(q_arr)
    for k in np.unique(keys_sub):
        idx = np.where(keys_sub == k)[0]
        if len(idx) >= 2:
            out[idx] = np.roll(q_arr[idx], shift=max(1, len(idx) // 2))
    return out


def make_cross_session_permuted(q_arr: np.ndarray, keys_sub: np.ndarray, seed_perm: int) -> np.ndarray:
    """Permute session blocks across OTHER sessions within the same training split,
    destroying slow within-session drowsiness alignment while preserving exact marginal distribution."""
    rng = np.random.default_rng(seed_perm)
    uniq_k = sorted(np.unique(keys_sub).tolist())
    if len(uniq_k) < 2:
        return np.copy(q_arr)
    # Derangement (no session stays mapped to itself)
    perm_k = list(uniq_k)
    for _ in range(50):
        rng.shuffle(perm_k)
        if all(a != b for a, b in zip(uniq_k, perm_k)):
            break
    out = np.copy(q_arr)
    for dst_k, src_k in zip(uniq_k, perm_k):
        dst_idx = np.where(keys_sub == dst_k)[0]
        src_vals = q_arr[keys_sub == src_k]
        # Tile/trim cleanly to match length
        rep = np.resize(src_vals, len(dst_idx))
        out[dst_idx] = rep
    return out


def _branch_outer_worker(args):
    torch.set_num_threads(2)
    (
        branch_name, ordered_halves, lambda_reg, lambda_kd, w_eo, w_ec, lambda_aux,
        X, y, subjects, keys, reg_y, eo_state, aux_eeg,
        sp, seed, cfg_name, cfg,
        q_outer_rem, q_inner_by_fold, max_epochs,
    ) = args

    ho = int(sp["heldout_subject"])
    rem = sp["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == ho
    rem_idx = np.where(rem_m)[0]
    pos_in_rem = {int(g): i for i, g in enumerate(rem_idx)}

    inner_oof_curve = np.zeros((max_epochs, len(rem_idx)), dtype=np.float64)
    for iv in sp["inner_val_folds"]:
        iv_k = int(iv["inner_fold"])
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        kd_iv = q_inner_by_fold[iv_k] if q_inner_by_fold is not None else None

        curve = train_with_checkpoint_support(
            X[itr_m], y[itr_m], subjects[itr_m], X_va=X[iva_m], seed=seed,
            max_epochs=max_epochs, cfg=cfg, ordered_halves=ordered_halves,
            reg_y_tr=reg_y[itr_m] if lambda_reg > 0 else None, lambda_reg=lambda_reg,
            aux_y_tr=aux_eeg[itr_m] if lambda_aux > 0 else None, lambda_aux=lambda_aux,
            kd_soft_tr=kd_iv, eo_state_tr=eo_state[itr_m] if kd_iv is not None else None,
            lambda_kd=lambda_kd if kd_iv is not None else 0.0,
            w_eyes_open=w_eo, w_eyes_closed=w_ec, return_model=False,
        )
        va_pos = np.array([pos_in_rem[int(g)] for g in np.where(iva_m)[0]], dtype=int)
        inner_oof_curve[:, va_pos] = curve

    y_rem = y[rem_m]
    s_rem = subjects[rem_m]
    w_rem = compute_person_class_weights(y_rem, s_rem)
    best_ep, best_loss = 5, 1e9
    for ep_i in range(4, max_epochs):
        p_ep = np.clip(inner_oof_curve[ep_i], 1e-5, 1.0 - 1e-5)
        bce = -(y_rem * np.log(p_ep) + (1.0 - y_rem) * np.log(1.0 - p_ep))
        wl = float(np.sum(bce * w_rem) / np.sum(w_rem))
        if wl < best_loss - 1e-5:
            best_loss = wl
            best_ep = ep_i + 1

    inner_p = inner_oof_curve[best_ep - 1]
    thr, inner_m = select_threshold_v2(y_rem, inner_p, s_rem)

    # Final refit on all 12 rem subjects for exact best_ep
    model, mean, std = train_with_checkpoint_support(
        X[rem_m], y_rem, s_rem, X_va=None, seed=seed, max_epochs=best_ep, cfg=cfg,
        ordered_halves=ordered_halves,
        reg_y_tr=reg_y[rem_m] if lambda_reg > 0 else None, lambda_reg=lambda_reg,
        aux_y_tr=aux_eeg[rem_m] if lambda_aux > 0 else None, lambda_aux=lambda_aux,
        kd_soft_tr=q_outer_rem, eo_state_tr=eo_state[rem_m] if q_outer_rem is not None else None,
        lambda_kd=lambda_kd if q_outer_rem is not None else 0.0,
        w_eyes_open=w_eo, w_eyes_closed=w_ec, return_model=True,
    )
    te_before = predict_model(model, X[te_m], mean, std)
    model.strip_auxiliary_head()
    te_after = predict_model(model, X[te_m], mean, std)
    strip_diff = float(np.max(np.abs(te_before - te_after)))
    assert strip_diff < 1e-6

    return {
        "branch": branch_name, "ho": ho, "seed": seed, "cfg_name": cfg_name,
        "best_epoch": best_ep, "threshold": thr,
        "inner_auc": inner_m["pooled_auc"],
        "te_probs": te_after, "te_preds": (te_after >= thr).astype(int),
        "strip_diff": strip_diff,
    }


def main():
    t0 = time.perf_counter()
    print("[G1/V3-2] Loading locked 244 synced DEV minutes (Person 1 strictly excluded)...", flush=True)

    f2_path = V2_DIR / "p2_camera" / "camera_m1a_features_v2.npz"
    d3_path = V2_DIR / "p3_eeg_teacher" / "drozy_m1a_eeg_psg_v2.npz"
    f2 = np.load(f2_path, allow_pickle=True)
    d3 = np.load(d3_path, allow_pickle=False)
    data_hash = f"cam:{sha256_file(f2_path)[:12]}|eeg:{sha256_file(d3_path)[:12]}"

    assert np.array_equal(f2["sample_ids"].astype(str), d3["sample_ids"].astype(str))
    sample_ids = f2["sample_ids"].astype(str)
    keys = f2["keys"].astype(str)
    subjects = f2["subjects"].astype(np.int64)
    for s in np.unique(subjects):
        assert_subject_allowed(int(s), allow_person1_p6=False)
    y = f2["y"].astype(np.int64)
    X_m0 = f2["m0_X_seq_28"][:, :, :, :24].astype(np.float32)  # Locked 24 core fullface channels
    aux_eeg = d3["aux_targets"][:, :3].astype(np.float32)

    # Load v3.2 locked regression target 1000/mean_RT_ms and eyes-open subgroups from manifest & G0!
    df_m = pd.read_csv(ensure_v2_ref_file("sample_manifest_v2.csv"), encoding="utf-8-sig")
    m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    assert np.array_equal(m1a["sample_id"].astype(str).to_numpy(), sample_ids)

    inv_mean_rt_v32 = (1.0 / m1a["mean_rt_s"].to_numpy(dtype=np.float64))  # 1000 / mean_RT_ms (s^-1)
    # Eyes-open state for KD: 1=eyes open (last5_closed==0 & last5_cov>=0.80), 0=eyes closed in last5 (& cov>=0.80), NaN=unknown
    eo_last5 = m1a["is_eyes_open_last5"].to_numpy(dtype=bool)
    last5_cov = m1a["last5_cov"].to_numpy(dtype=float)
    eo_kd_state = np.where(last5_cov >= 0.80, eo_last5.astype(np.float32), np.nan).astype(np.float32)

    df_eo_g0 = pd.read_csv(OUT_V3 / "g0_contract" / "g0_eyes_open_subsets_244.csv", encoding="utf-8-sig")
    assert np.array_equal(df_eo_g0["sample_id"].astype(str).to_numpy(), sample_ids)
    eo_full60s_500 = df_eo_g0["full60s_eo_no_closure_ge500ms"].to_numpy(dtype=bool)

    splits = json.loads(ensure_v2_ref_file("split_manifest_v2.json").read_text(encoding="utf-8"))["outer_folds"]
    N = len(y)

    # ---------------- STEP 1: Strict 2-Level Nested Teacher OOF (B1 + Causal Streaming EA) ----------------
    t_oof0 = time.perf_counter()
    print("[G1/V3-2] Generating STRICT 2-LEVEL nested Teacher OOF (outer 12-sub LOPO + inner 8-sub LOPO)...", flush=True)
    eeg_bundle = {
        "X_eeg_raw": d3["X_eeg_raw"],
        "prior_cov_sum_h": d3["prior_cov_sum_h"],
        "prior_n_blk_h": d3["prior_n_blk_h"],
        "sess_subjects_sorted": d3["sess_subjects_sorted"],
        "sess_mean_covs": d3["sess_mean_covs"],
    }
    oof_jobs = [(sp, eeg_bundle, y, subjects, data_hash) for sp in splits]
    teacher_outer_probs = np.full(N, np.nan, dtype=np.float64)
    q_outer_rem_by_ho = {}
    q_inner_by_ho = {}
    all_audit_records = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for out in ex.map(_oof_outer_fold_worker, oof_jobs):
            ho = out["ho"]
            teacher_outer_probs[subjects == ho] = out["p_ho"]
            q_outer_rem_by_ho[ho] = out["q_outer_rem"]
            q_inner_by_ho[ho] = out["q_inner_by_fold"]
            all_audit_records.extend(out["audit_records"])

    assert np.isfinite(teacher_outer_probs).all()
    t_oof_s = round(time.perf_counter() - t_oof0, 2)

    # Verify zero boundary violations across ALL audit records
    n_violations = 0
    for rec in all_audit_records:
        fit_set = set(rec["fit_subjects"])
        if rec["outer_heldout"] in fit_set or rec["target_subject"] in fit_set:
            n_violations += 1
        if not fit_set.isdisjoint(set(rec["excluded_inner_val"])):
            n_violations += 1
    assert n_violations == 0, f"OOF boundary violation detected: {n_violations}"

    # Teacher quality, calibration (ECE/Brier), and autocorrelation audit
    t_thr, _ = select_threshold_v2(y, teacher_outer_probs, subjects)
    t_m_all = compute_all_metrics(y, teacher_outer_probs, (teacher_outer_probs >= t_thr).astype(int), subjects)
    t_m_eo5 = compute_all_metrics(y[eo_last5], teacher_outer_probs[eo_last5], (teacher_outer_probs[eo_last5] >= t_thr).astype(int), subjects[eo_last5])
    t_m_eo60 = compute_all_metrics(y[eo_full60s_500], teacher_outer_probs[eo_full60s_500], (teacher_outer_probs[eo_full60s_500] >= t_thr).astype(int), subjects[eo_full60s_500])
    t_autocorr = audit_teacher_autocorrelation_and_controls(teacher_outer_probs, keys)

    # EOG-only sensitivity baseline (strictly outer LOPO on tab_eog_m0)
    X_eog = d3["tab_eog_m0"].astype(np.float64)
    eog_outer_p = np.zeros(N, dtype=np.float64)
    for sp in splits:
        ho = int(sp["heldout_subject"])
        rem_m = np.isin(subjects, sp["dev_pool_subjects"])
        te_m = subjects == ho
        sc = StandardScaler().fit(X_eog[rem_m])
        w = compute_person_class_weights(y[rem_m], subjects[rem_m])
        clf = LogisticRegression(C=0.25, max_iter=2000, solver="lbfgs", random_state=0).fit(sc.transform(X_eog[rem_m]), y[rem_m], sample_weight=w)
        eog_outer_p[te_m] = clf.predict_proba(sc.transform(X_eog[te_m]))[:, 1]
    eog_auc_all = round(float(roc_auc_score(y, eog_outer_p)), 4)
    eog_auc_eo5 = round(float(roc_auc_score(y[eo_last5], eog_outer_p[eo_last5])), 4)

    teacher_audit = {
        "teacher_model": "B1_eeg_5ch_causal_StreamingEA_strict_2level_OOF",
        "data_sha256": data_hash,
        "total_oof_records_audited": len(all_audit_records),
        "boundary_violations": n_violations,
        "oof_generation_wall_s": t_oof_s,
        "outer_performance_full_244": {k: v for k, v in t_m_all.items() if k != "per_person"},
        "outer_ece_full_244": compute_ece(y, teacher_outer_probs),
        "outer_performance_eo_last5_115": {k: v for k, v in t_m_eo5.items() if k != "per_person"},
        "outer_ece_eo_last5_115": compute_ece(y[eo_last5], teacher_outer_probs[eo_last5]),
        "outer_performance_eo_full60s_198": {k: v for k, v in t_m_eo60.items() if k != "per_person"},
        "eog_only_sensitivity_reference": {"auc_full_244": eog_auc_all, "auc_eo_last5_115": eog_auc_eo5},
        "autocorrelation_and_shift_control_audit": t_autocorr,
    }
    (G1_DIR / "g1_strict_nested_teacher_oof_audit.json").write_text(json.dumps(teacher_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    # Save sample provenance CSV (first 500 records + full summary)
    pd.DataFrame(all_audit_records).to_csv(G1_DIR / "g1_teacher_oof_provenance_table.csv", index=False, encoding="utf-8-sig")

    oof_cache_path = G1_DIR / "g1_strict_nested_teacher_oof.npz"
    save_oof = {"teacher_outer_probs": teacher_outer_probs, "sample_ids": sample_ids}
    for ho_k, arr in q_outer_rem_by_ho.items():
        save_oof[f"q_outer_rem_ho{ho_k}"] = arr
    for ho_k, d_iv in q_inner_by_ho.items():
        for iv_k, arr in d_iv.items():
            save_oof[f"q_inner_ho{ho_k}_iv{iv_k}"] = arr
    np.savez_compressed(oof_cache_path, **save_oof)

    print(
        f"[G1/V3-2] Strict 2-level Teacher OOF DONE in {t_oof_s}s | records={len(all_audit_records)} | violations=0 | "
        f"EEG_EA AUC={t_m_all['pooled_auc']} (EO5={t_m_eo5['pooled_auc']}, EO60={t_m_eo60['pooled_auc']}, ECE={teacher_audit['outer_ece_full_244']}) | "
        f"shift_rho={t_autocorr['aligned_vs_within_session_half_shift_spearman']}",
        flush=True,
    )

    # ---------------- STEP 2: Gate G1 Technical Proofs ----------------
    g1_guards = run_g1_scientific_guards(X_m0, y, subjects, inv_mean_rt_v32, eo_kd_state, q_outer_rem_by_ho[2], keys, data_hash)
    g1_guards["strict_2level_oof_verified"] = True
    g1_guards["oof_records_audited"] = len(all_audit_records)
    g1_guards["oof_boundary_violations"] = n_violations
    (G1_DIR / "g1_gate_verification.json").write_text(json.dumps(g1_guards, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[G1/V3-2] ALL Gate G1 technical proofs PASSED:", json.dumps(g1_guards, indent=2), flush=True)

    # ---------------- STEP 3: Fair Staged 8-Branch Pilot on Exact 244 Minutes ----------------
    # Build aligned, within-session shifted, and cross-session permuted KD targets strictly inside each fold!
    branch_specs = [
        # (name, ordered_halves, lambda_reg, lambda_kd, w_eo, w_ec, lambda_aux, kd_mode)
        ("A_cls",                False, 0.00, 0.00, 1.0, 1.00, 0.00, "none"),
        ("A_reg",                False, 0.25, 0.00, 1.0, 1.00, 0.00, "none"),
        ("A_reg_ordered",        True,  0.25, 0.00, 1.0, 1.00, 0.00, "none"),
        ("C_kd_uniform",         False, 0.25, 0.25, 1.0, 1.00, 0.00, "aligned"),
        ("C_eo_weighted",        False, 0.25, 0.25, 1.0, 0.25, 0.00, "aligned"),
        ("C_ctrl_shift_in_sess", False, 0.25, 0.25, 1.0, 0.25, 0.00, "shift_in_sess"),
        ("C_ctrl_cross_sess",    False, 0.25, 0.25, 1.0, 0.25, 0.00, "cross_sess"),
        ("C_aux_eeg",            False, 0.25, 0.00, 1.0, 1.00, 0.25, "none"),
    ]

    jobs = []
    for bname, ord_h, l_reg, l_kd, w_eo, w_ec, l_aux, kd_mode in branch_specs:
        for sp in splits:
            ho = int(sp["heldout_subject"])
            rem_m = np.isin(subjects, sp["dev_pool_subjects"])
            if kd_mode == "none":
                q_rem = None
                q_in = None
            elif kd_mode == "aligned":
                q_rem = q_outer_rem_by_ho[ho]
                q_in = q_inner_by_ho[ho]
            elif kd_mode == "shift_in_sess":
                q_rem = make_shifted_within_session(q_outer_rem_by_ho[ho], keys[rem_m])
                q_in = {}
                for iv in sp["inner_val_folds"]:
                    iv_k = int(iv["inner_fold"])
                    itr_m = np.isin(subjects, iv["inner_train_subjects"])
                    q_in[iv_k] = make_shifted_within_session(q_inner_by_ho[ho][iv_k], keys[itr_m])
            elif kd_mode == "cross_sess":
                q_rem = make_cross_session_permuted(q_outer_rem_by_ho[ho], keys[rem_m], seed_perm=1000 + ho)
                q_in = {}
                for iv in sp["inner_val_folds"]:
                    iv_k = int(iv["inner_fold"])
                    itr_m = np.isin(subjects, iv["inner_train_subjects"])
                    q_in[iv_k] = make_cross_session_permuted(q_inner_by_ho[ho][iv_k], keys[itr_m], seed_perm=2000 + ho * 10 + iv_k)
            else:
                raise ValueError(kd_mode)

            for seed in SEEDS_V3:
                for cfg_name, cfg in ANET_CFGS.items():
                    jobs.append((
                        bname, ord_h, l_reg, l_kd, w_eo, w_ec, l_aux,
                        X_m0, y, subjects, keys, inv_mean_rt_v32, eo_kd_state, aux_eeg,
                        sp, seed, cfg_name, cfg, q_rem, q_in, 35,
                    ))

    print(f"[G1/V3-2] Running {len(jobs)} outer fits (8 branches x 13 folds x 3 seeds x 2 cfgs) across 8 CPU workers...", flush=True)
    t_fit0 = time.perf_counter()
    raw = {}
    max_strip_diff = 0.0
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_branch_outer_worker, jobs):
            raw[(r["branch"], r["ho"], r["seed"], r["cfg_name"])] = r
            max_strip_diff = max(max_strip_diff, r["strip_diff"])
    t_fit_s = round(time.perf_counter() - t_fit0, 2)
    print(f"[G1/V3-2] Finished {len(jobs)} outer fits in {t_fit_s}s ({t_fit_s/60:.2f} min), max_strip_diff={max_strip_diff:.2e}", flush=True)

    # Assemble each branch selecting cfg0 vs cfg1 strictly by mean 3-seed inner OOF AUC (zero heldout leakage!)
    branch_outputs = {}
    for bname, *_ in branch_specs:
        outer_p = {s: np.zeros(N, dtype=np.float64) for s in SEEDS_V3}
        outer_pr = {s: np.zeros(N, dtype=int) for s in SEEDS_V3}
        chosen_cfgs = {}
        for sp in splits:
            ho = int(sp["heldout_subject"])
            te_m = subjects == ho
            c_scores = {
                cn: float(np.mean([raw[(bname, ho, s, cn)]["inner_auc"] or 0.5 for s in SEEDS_V3]))
                for cn in ANET_CFGS.keys()
            }
            best_cn = max(c_scores.keys(), key=lambda c: c_scores[c])
            chosen_cfgs[str(ho)] = best_cn
            for s in SEEDS_V3:
                r = raw[(bname, ho, s, best_cn)]
                outer_p[s][te_m] = r["te_probs"]
                outer_pr[s][te_m] = r["te_preds"]

        # Compute per-seed, mean-3-seed, AND separate 3-seed probability ensemble metrics on all 3 subsets!
        ens_p = np.mean([outer_p[s] for s in SEEDS_V3], axis=0)
        # Note: ensemble threshold for descriptive reporting uses 0.50 (never tuned on outer!)
        ens_pr = (ens_p >= 0.50).astype(int)

        subsets = {
            "full_244": np.ones(N, dtype=bool),
            "eo_last5_115": eo_last5,
            "eo_full60s_198": eo_full60s_500,
        }
        sub_summary = {}
        for sname, smask in subsets.items():
            per_s = {}
            for s in SEEDS_V3:
                m = compute_all_metrics(y[smask], outer_p[s][smask], outer_pr[s][smask], subjects[smask])
                per_s[str(s)] = {k: v for k, v in m.items() if k != "per_person"}
            m_ens = compute_all_metrics(y[smask], ens_p[smask], ens_pr[smask], subjects[smask])
            mean3 = {}
            for mk in ("pooled_auc", "person_ba", "person_recall", "person_fpr", "person_brier", "pooled_brier"):
                vals = [per_s[str(s)][mk] for s in SEEDS_V3 if per_s[str(s)][mk] is not None]
                mean3[mk] = round(float(np.mean(vals)), 4) if vals else None
                mean3[f"{mk}_per_seed"] = [per_s[str(s)][mk] for s in SEEDS_V3]
            sub_summary[sname] = {
                "mean_of_3_seeds": mean3,
                "prob_ensemble_3seeds_separate": {
                    "pooled_auc": m_ens["pooled_auc"],
                    "pooled_brier": m_ens["pooled_brier"],
                    "person_brier": m_ens["person_brier"],
                },
                "per_seed": per_s,
            }
        branch_outputs[bname] = {
            "outer_p": outer_p, "outer_pr": outer_pr,
            "chosen_cfgs": chosen_cfgs, "subsets": sub_summary,
        }

    # Paired person-level 5,000 bootstrap CIs:
    # - Primary comparison locked by v3.2: C_eo_weighted vs A_reg on eo_last5_115 (and full_244 & eo_full60s_198)
    # - Plus every other branch vs A_reg (and A_reg vs A_cls)
    paired_comparisons = {}
    comp_pairs = [
        ("A_reg_vs_A_cls", "A_reg", "A_cls"),
        ("A_reg_ordered_vs_A_reg", "A_reg_ordered", "A_reg"),
        ("C_kd_uniform_vs_A_reg", "C_kd_uniform", "A_reg"),
        ("C_eo_weighted_vs_A_reg", "C_eo_weighted", "A_reg"),
        ("C_ctrl_shift_in_sess_vs_A_reg", "C_ctrl_shift_in_sess", "A_reg"),
        ("C_ctrl_cross_sess_vs_A_reg", "C_ctrl_cross_sess", "A_reg"),
        ("C_aux_eeg_vs_A_reg", "C_aux_eeg", "A_reg"),
        ("C_eo_weighted_vs_C_ctrl_cross_sess", "C_eo_weighted", "C_ctrl_cross_sess"),
    ]
    subsets_map = {
        "full_244": np.ones(N, dtype=bool),
        "eo_last5_115": eo_last5,
        "eo_full60s_198": eo_full60s_500,
    }
    for cname, b_cand, b_base in comp_pairs:
        paired_comparisons[cname] = {}
        for sname, smask in subsets_map.items():
            bc = branch_outputs[b_cand]
            bb = branch_outputs[b_base]
            boot = multi_seed_paired_bootstrap_ci(
                y[smask],
                [bc["outer_p"][s][smask] for s in SEEDS_V3], [bc["outer_pr"][s][smask] for s in SEEDS_V3],
                [bb["outer_p"][s][smask] for s in SEEDS_V3], [bb["outer_pr"][s][smask] for s in SEEDS_V3],
                subjects[smask], n_boot=5000, seed=2032,
            )
            paired_comparisons[cname][sname] = boot

    # Save predictions CSV (for downstream power simulation & reproducibility!)
    pred_rows = []
    for i in range(N):
        row = {
            "sample_id": sample_ids[i], "subject": int(subjects[i]), "key": keys[i],
            "y": int(y[i]), "eo_last5": bool(eo_last5[i]), "eo_full60s_500": bool(eo_full60s_500[i]),
            "teacher_b1_ea_outer_p": round(float(teacher_outer_probs[i]), 5),
        }
        for bname, *_ in branch_specs:
            for s in SEEDS_V3:
                row[f"{bname}_s{s}"] = round(float(branch_outputs[bname]["outer_p"][s][i]), 5)
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(G1_DIR / "v32_pilot_244_predictions.csv", index=False, encoding="utf-8-sig")

    final_out = {
        "schema_version": "2026-11-28-v3.2-g1-and-pilot",
        "disclosure": "Iterative development pilot on 13 DROZY DEV subjects (2..14; Person 1 blocked). Not an independent unseen holdout claim.",
        "data_sha256": data_hash,
        "timing_breakdown_cpu_s": {
            "strict_2level_teacher_oof_s": t_oof_s,
            "g1_guards_and_resume_test_s": g1_guards["single_6epoch_fold_wall_s"],
            "all_8_branches_624_outer_fits_s": t_fit_s,
            "avg_per_outer_fit_wall_s": round(t_fit_s / max(len(jobs), 1), 3),
            "total_script_wall_s": round(time.perf_counter() - t0, 2),
        },
        "g1_gate_verification": g1_guards,
        "teacher_audit": teacher_audit,
        "branches": {b: {"subsets": branch_outputs[b]["subsets"], "chosen_cfgs": branch_outputs[b]["chosen_cfgs"]} for b, *_ in branch_specs},
        "paired_bootstrap_5000": paired_comparisons,
    }
    (G1_DIR / "v32_pilot_results.json").write_text(json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ V3-2 FAIR STAGED PILOT SUMMARY (244 SYNCED MINS, STRICT 2-LEVEL OOF) ================")
    for bname, *_ in branch_specs:
        f_m = branch_outputs[bname]["subsets"]["full_244"]["mean_of_3_seeds"]
        e5_m = branch_outputs[bname]["subsets"]["eo_last5_115"]["mean_of_3_seeds"]
        e60_m = branch_outputs[bname]["subsets"]["eo_full60s_198"]["mean_of_3_seeds"]
        f_ens = branch_outputs[bname]["subsets"]["full_244"]["prob_ensemble_3seeds_separate"]["pooled_auc"]
        print(
            f"  {bname:22s} | Full244 AUC={f_m['pooled_auc']:.4f} {f_m['pooled_auc_per_seed']} (ens={f_ens:.4f}) "
            f"pBA={f_m['person_ba']:.4f} FPR={f_m['person_fpr']:.4f} Brier={f_m['person_brier']:.4f} "
            f"| EO_last5(115)={e5_m['pooled_auc']:.4f} | EO_60s(198)={e60_m['pooled_auc']:.4f}",
            flush=True,
        )
    print("\n--- Key Paired Person-Bootstrap 95% CIs ---")
    for k in ("A_reg_vs_A_cls", "A_reg_ordered_vs_A_reg", "C_kd_uniform_vs_A_reg", "C_eo_weighted_vs_A_reg", "C_ctrl_shift_in_sess_vs_A_reg", "C_ctrl_cross_sess_vs_A_reg", "C_aux_eeg_vs_A_reg"):
        b_full = paired_comparisons[k]["full_244"]
        b_eo5 = paired_comparisons[k]["eo_last5_115"]
        print(
            f"  {k:34s} | Full244 dAUC={b_full['delta_auc_point']:+.4f} {b_full['delta_auc_ci95']} "
            f"| EO_last5 dAUC={b_eo5['delta_auc_point']:+.4f} {b_eo5['delta_auc_ci95']}",
            flush=True,
        )
    print(f"[G1/V3-2] COMPLETE in {final_out['timing_breakdown_cpu_s']['total_script_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
