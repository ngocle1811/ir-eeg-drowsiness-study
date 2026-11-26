"""P3 Step 1: Strictly Causal EEG (5ch: Fz,Cz,C3,C4,Pz) & Dedicated EOG (2ch: EOG-V,EOG-H) Feature & Tensor Extractor
for DROZY DEV subjects 2..14 ONLY (Person 1 hard-blocked by p0_data_guard).
Implements Plan v2.1 Section 5/P3.1:
- Causal one-way EEG filter: sosfilt 1-45 Hz (4th HPF + 8th anti-alias LPF) at 512 Hz -> decimate to 128 Hz ([::4]).
- Separate causal EOG filter: sosfilt 0.25-15 Hz at 512 Hz -> decimate to 128 Hz (preserves full 0.3-1.5 Hz SEM band!).
- 30s window = ten 3s blocks (384 samples each). For M1a-assess: TWO 30s halves [a, a+30) & [a+30, b).
- Spectral features (6 bands: 1-4, 4-8, 8-10, 10-13, 13-20, 20-30 Hz) on 5 unipolar + 5 bipolar derivations
  (Cz-Pz, C3-C4, C3-Pz, C4-Pz, Fz-Pz): mean log-power, power-domain ratios (theta/beta, low-alpha/high-alpha,
  (theta+alpha)/beta with locked eps=1e-6), and burstiness (std, q90-q50, max-median over 10 log-power values).
- Log-Euclidean covariance coordinates strictly on linearly independent 5-channel basis (Fz,Cz,C3,C4,Pz) with shrinkage.
- Causal Streaming EA (Mode 0 online-adapt, initialized per outer/inner fold from training covariance, updated strictly on
  completed non-overlapping 3s blocks, reset per session) AND Mode 1 frozen [0, 60) EA covariance.
- Fixed AUX-core continuous minute-level targets (EEG 3 targets + PSG 4th target EOG SEM log-power) + artifact audit stats.
- Causality unit test verifying zero future leakage (< 1e-7).
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy import linalg, signal

from p0_data_guard import DEV_SUBJECTS, OUT_DIR, assert_key_allowed, guarded_edf_path

P3_DIR = OUT_DIR / "p3_eeg_teacher"
P3_DIR.mkdir(parents=True, exist_ok=True)

EEG_CHS = ["Fz", "Cz", "C3", "C4", "Pz"]
EOG_CHS = ["EOG-V", "EOG-H"]
# 5 bipolar pairs (Plan v2.1 P3.1): Cz-Pz, C3-C4, C3-Pz, C4-Pz, Fz-Pz
BIPOLAR_PAIRS = [(1, 4), (2, 3), (2, 4), (3, 4), (0, 4)]
NO_FZ_IDX = [1, 2, 3, 4]  # Cz, C3, C4, Pz
NO_FZ_BIPOLAR = [(1, 4), (2, 3), (2, 4), (3, 4)]

BANDS_6 = [(1.0, 4.0), (4.0, 8.0), (8.0, 10.0), (10.0, 13.0), (13.0, 20.0), (20.0, 30.0)]
FS_RAW = 512.0
FS_OUT = 128.0
DECIM = 4
POWER_EPS = 1e-6
COV_SHRINK = 0.05


def build_filters():
    sos_hp = signal.butter(4, 1.0, btype="highpass", fs=FS_RAW, output="sos")
    sos_lp = signal.butter(8, 45.0, btype="lowpass", fs=FS_RAW, output="sos")
    sos_eeg = np.vstack([sos_hp, sos_lp])
    sos_eog = signal.butter(4, [0.25, 15.0], btype="bandpass", fs=FS_RAW, output="sos")
    return sos_eeg, sos_eog


def reg_cov_3s(seg_c_t: np.ndarray, shrink: float = COV_SHRINK) -> np.ndarray:
    """Compute regularized symmetric positive-definite covariance [C, C] for a 3s EEG block."""
    x = seg_c_t.astype(np.float64)
    x = x - np.mean(x, axis=-1, keepdims=True)
    C = (x @ x.T) / max(x.shape[1] - 1, 1)
    tr = float(np.trace(C)) / max(C.shape[0], 1)
    reg = max(tr, 1e-3) * shrink
    return (1.0 - shrink) * C + reg * np.eye(C.shape[0], dtype=np.float64)


def inv_sqrt_spd(M: np.ndarray) -> np.ndarray:
    """Compute M^{-1/2} stably via eigendecomposition of symmetric positive-definite matrix."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs * (eigvals ** -0.5)[None, :]) @ eigvecs.T


def log_euclidean_vec(C: np.ndarray, R_ref: np.ndarray | None = None) -> np.ndarray:
    """Log-Euclidean tangent coordinates on SPD manifold:
    If R_ref is provided, whitens C_w = R_ref^{-1/2} C R_ref^{-1/2} then takes matrix log;
    vectorizes upper triangle with sqrt(2) weighting on off-diagonals (exact Frobenius isometry).
    """
    if R_ref is not None:
        W = inv_sqrt_spd(R_ref)
        Cw = W @ C @ W
    else:
        Cw = C
    eigvals, eigvecs = np.linalg.eigh(0.5 * (Cw + Cw.T))
    eigvals = np.maximum(eigvals, 1e-6)
    L = (eigvecs * np.log(eigvals)[None, :]) @ eigvecs.T
    d = L.shape[0]
    out = []
    rt2 = np.sqrt(2.0)
    for i in range(d):
        for j in range(i, d):
            out.append(L[i, j] if i == j else rt2 * L[i, j])
    return np.array(out, dtype=np.float32)


def extract_eeg_30s_spectral_and_burstiness(seg_10x5x384: np.ndarray, use_nofz: bool = False) -> tuple[np.ndarray, dict]:
    """Compute rich 30s EEG tabular features from ten 3s blocks [10, 5, 384]:
    - 6 bands x (unipolar + bipolar): mean log-power, burstiness (std, q90-q50, max-median) over 10 blocks.
    - Power-domain ratios (NOT ratios of DE/log-power!): log((theta+eps)/(beta+eps)),
      log((low_alpha+eps)/(high_alpha+eps)), log((theta+alpha+eps)/(beta+eps)).
    - Also returns AUX-core targets & amplitude diagnostic.
    """
    if use_nofz:
        uni = seg_10x5x384[:, NO_FZ_IDX, :]  # [10, 4, 384]
        bip = np.stack([seg_10x5x384[:, a, :] - seg_10x5x384[:, b, :] for a, b in NO_FZ_BIPOLAR], axis=1)  # [10, 4, 384]
    else:
        uni = seg_10x5x384  # [10, 5, 384]
        bip = np.stack([seg_10x5x384[:, a, :] - seg_10x5x384[:, b, :] for a, b in BIPOLAR_PAIRS], axis=1)  # [10, 5, 384]
    all_ch = np.concatenate([uni, bip], axis=1).astype(np.float64)  # [10, C_tot, 384]

    freqs, psd = signal.welch(all_ch, fs=FS_OUT, nperseg=256, noverlap=128, axis=-1)
    df = freqs[1] - freqs[0]
    # Band linear power [10, C_tot, 6] and log-power [10, C_tot, 6]
    bp_lin = np.zeros((10, all_ch.shape[1], len(BANDS_6)), dtype=np.float64)
    for bi, (f0, f1) in enumerate(BANDS_6):
        m = (freqs >= f0) & (freqs < f1)
        bp_lin[:, :, bi] = np.sum(psd[:, :, m], axis=-1) * df
    bp_log = np.log(bp_lin + POWER_EPS)

    # 1) Mean log-power across 10 blocks -> [C_tot * 6]
    lp_mean = bp_log.mean(axis=0).reshape(-1)
    # 2) Burstiness across 10 blocks on log-power: std, q90-q50, max-median -> [3 * C_tot * 6]
    lp_std = bp_log.std(axis=0)
    lp_q50 = np.percentile(bp_log, 50, axis=0)
    lp_q90 = np.percentile(bp_log, 90, axis=0)
    lp_max = np.max(bp_log, axis=0)
    burst_std = lp_std.reshape(-1)
    burst_q90_50 = (lp_q90 - lp_q50).reshape(-1)
    burst_max_med = (lp_max - lp_q50).reshape(-1)

    # 3) Power-domain ratios on mean linear power per channel (strictly linear power sum, then log!)
    p_mean_ch = bp_lin.mean(axis=0)  # [C_tot, 6]: 0=delta, 1=theta, 2=low_a, 3=high_a, 4=low_b, 5=high_b
    p_theta = p_mean_ch[:, 1]
    p_la = p_mean_ch[:, 2]
    p_ha = p_mean_ch[:, 3]
    p_alpha = p_la + p_ha
    p_beta = p_mean_ch[:, 4] + p_mean_ch[:, 5]
    r_tb = np.log((p_theta + POWER_EPS) / (p_beta + POWER_EPS))
    r_lh = np.log((p_la + POWER_EPS) / (p_ha + POWER_EPS))
    r_tab = np.log((p_theta + p_alpha + POWER_EPS) / (p_beta + POWER_EPS))

    # Temporal trend (last 3 blocks minus first 3 blocks) on unipolar theta+alpha / beta
    p_first = bp_lin[:3, :uni.shape[1], :].mean(axis=(0, 1))
    p_last = bp_lin[-3:, :uni.shape[1], :].mean(axis=(0, 1))
    trend_tab = float(
        np.log((p_last[1] + p_last[2] + p_last[3] + POWER_EPS) / (p_last[4] + p_last[5] + POWER_EPS))
        - np.log((p_first[1] + p_first[2] + p_first[3] + POWER_EPS) / (p_first[4] + p_first[5] + POWER_EPS))
    )

    # Fixed AUX-core continuous EEG targets (unipolar channels only; Plan v2.1 Section 5/P3.3):
    # (a) log((theta + alpha + eps) / (beta + eps))
    # (b) std of log-power theta across 10x3s
    # (c) std of log-power alpha (8-13 Hz combined) across 10x3s
    u_lin = bp_lin[:, :uni.shape[1], :]  # [10, C_uni, 6]
    u_mean_lin = u_lin.mean(axis=(0, 1))  # [6]
    aux_tab_ratio = float(np.log((u_mean_lin[1] + u_mean_lin[2] + u_mean_lin[3] + POWER_EPS) / (u_mean_lin[4] + u_mean_lin[5] + POWER_EPS)))
    u_theta_lp = np.log(u_lin[:, :, 1].mean(axis=1) + POWER_EPS)  # [10]
    u_alpha_lp = np.log((u_lin[:, :, 2] + u_lin[:, :, 3]).mean(axis=1) + POWER_EPS)  # [10]
    aux_theta_std = float(np.std(u_theta_lp))
    aux_alpha_std = float(np.std(u_alpha_lp))

    # Log-Euclidean covariance of 30s independent unipolar channels (5ch -> 15 dims, or 4ch -> 10 dims)
    flat_uni = uni.transpose(1, 0, 2).reshape(uni.shape[1], -1)  # [C_uni, 3840]
    cov_uni = reg_cov_3s(flat_uni)
    log_cov_vec = log_euclidean_vec(cov_uni, R_ref=None)

    amp_log = float(np.log(np.mean(np.std(uni, axis=-1)) + 1e-3))

    feat_vec = np.concatenate([
        lp_mean, burst_std, burst_q90_50, burst_max_med,
        r_tb, r_lh, r_tab, [trend_tab, amp_log], log_cov_vec,
    ]).astype(np.float32)

    meta = {
        "aux_tab_ratio": aux_tab_ratio,
        "aux_theta_std": aux_theta_std,
        "aux_alpha_std": aux_alpha_std,
        "amp_log": amp_log,
        "cov_uni": cov_uni.astype(np.float32),
    }
    return feat_vec, meta


def extract_eog_30s_features(eog_10x2x384: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute dedicated EOG features from 0.25-15 Hz causally filtered EOG-V & EOG-H [10, 2, 384].
    Returns (eog_feat_vec, aux_eog_sem_logpower).
    """
    x = eog_10x2x384.astype(np.float64)
    # Full 30s Welch for fine 0.3-1.5 Hz resolution (nperseg=512 -> df=0.25 Hz!)
    x_30 = x.transpose(1, 0, 2).reshape(2, -1)  # [2, 3840]
    freqs, psd30 = signal.welch(x_30, fs=FS_OUT, nperseg=512, noverlap=256, axis=-1)
    df = freqs[1] - freqs[0]
    m_sem = (freqs >= 0.3) & (freqs <= 1.5)
    m_fast = (freqs > 1.5) & (freqs <= 8.0)
    m_tot = (freqs >= 0.3) & (freqs <= 15.0)

    p_sem = np.sum(psd30[:, m_sem], axis=-1) * df  # [2]
    p_fast = np.sum(psd30[:, m_fast], axis=-1) * df
    p_tot = np.sum(psd30[:, m_tot], axis=-1) * df

    lp_sem = np.log(p_sem + POWER_EPS)
    lp_fast = np.log(p_fast + POWER_EPS)
    r_sem_tot = np.log((p_sem + POWER_EPS) / (p_tot + POWER_EPS))
    r_sem_fast = np.log((p_sem + POWER_EPS) / (p_fast + POWER_EPS))

    # Block-wise (10 x 3s) burstiness of EOG energy & amplitude
    f3, psd3 = signal.welch(x, fs=FS_OUT, nperseg=256, noverlap=128, axis=-1)
    df3 = f3[1] - f3[0]
    m3_sem = (f3 >= 0.3) & (f3 <= 1.5)
    b_sem = np.log(np.sum(psd3[:, :, m3_sem], axis=-1) * df3 + POWER_EPS)  # [10, 2]
    b_std = b_sem.std(axis=0)
    b_q90_50 = np.percentile(b_sem, 90, axis=0) - np.percentile(b_sem, 50, axis=0)
    amp_p90 = np.log(np.percentile(np.abs(x_30), 90, axis=-1) + 1e-3)
    amp_std = np.log(np.std(x_30, axis=-1) + 1e-3)

    aux_eog_sem = float(np.log(np.sum(p_sem) + POWER_EPS))
    feat = np.concatenate([
        lp_sem, lp_fast, r_sem_tot, r_sem_fast, b_std, b_q90_50, amp_p90, amp_std, [aux_eog_sem],
    ]).astype(np.float32)  # 17 features
    return feat, aux_eog_sem


def verify_eeg_causality(key: str, sos_eeg: np.ndarray, sos_eog: np.ndarray) -> float:
    """Verify causal filtering: perturbing all raw EDF samples at >= 180s produces 0.0 difference at < 180s."""
    edf_path = guarded_edf_path(key, allow_person1_p6=False)
    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    raw_e = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EEG_CHS], axis=0)
    raw_o = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EOG_CHS], axis=0)
    f.close()

    cut_i = int(180.0 * FS_RAW)
    raw_e_pert = raw_e.copy(); raw_e_pert[:, cut_i:] = 5000.0
    raw_o_pert = raw_o.copy(); raw_o_pert[:, cut_i:] = 5000.0

    fe1 = signal.sosfilt(sos_eeg, raw_e, axis=-1)[:, ::DECIM]
    fe2 = signal.sosfilt(sos_eeg, raw_e_pert, axis=-1)[:, ::DECIM]
    fo1 = signal.sosfilt(sos_eog, raw_o, axis=-1)[:, ::DECIM]
    fo2 = signal.sosfilt(sos_eog, raw_o_pert, axis=-1)[:, ::DECIM]

    end128 = int(180.0 * FS_OUT)
    diff = max(
        float(np.max(np.abs(fe1[:, :end128] - fe2[:, :end128]))),
        float(np.max(np.abs(fo1[:, :end128] - fo2[:, :end128]))),
    )
    assert diff < 1e-7, f"EEG/EOG causality test FAILED: diff={diff}"
    return diff


def main():
    t0 = time.perf_counter()
    sos_eeg, sos_eog = build_filters()
    caus_diff = verify_eeg_causality("2-1", sos_eeg, sos_eog)
    print(f"[P3 Extract] Causal EEG+EOG filter unit test PASSED (max_diff={caus_diff:.2e}).", flush=True)

    df_m = pd.read_csv(OUT_DIR / "sample_manifest_v2.csv", encoding="utf-8-sig")
    df_m1a = df_m[(df_m["task"] == "M1a_assess") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    assert (df_m1a["subject"] != 1).all(), "Person 1 leak in M1a manifest!"

    # Also prepare M1b-KSS (24 sessions) & M1a-forecast (251 mins) for secondary reporting
    df_kss = df_m[(df_m["task"] == "M1b_KSS") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)
    df_fc = df_m[(df_m["task"] == "M1a_forecast") & (df_m["eligible_joint_eeg_mode0"] == True)].reset_index(drop=True)

    synced_keys = sorted(df_m1a["key"].unique().tolist())
    assert len(synced_keys) == 29, f"Expected 29 synced sessions, got {len(synced_keys)}"
    cam_off_map = {r["key"]: float(r["cam_offset_ms"]) / 1000.0 for _, r in df_m1a.drop_duplicates("key").iterrows()}

    # Load and causally filter all 29 DEV sessions once, plus precompute causal non-overlapping 3s covariance stream
    # for Streaming EA (updated strictly from completed prior 3s blocks, reset per session!).
    sess_eeg = {}
    sess_eog = {}
    sess_block_covs = {}       # [n_blocks_3s, 5, 5] for non-overlapping 3s blocks [0,3), [3,6), ...
    sess_mode1_cov = {}        # Frozen [0, 60) mean covariance of first 20 blocks (Mode 1 EA)
    sess_eog_corr_audit = {}   # EOG-V/H correlation with each EEG channel (for no_Fz audit!)

    for key in synced_keys:
        assert_key_allowed(key, allow_person1_p6=False)
        edf_path = guarded_edf_path(key, allow_person1_p6=False)
        f = pyedflib.EdfReader(str(edf_path))
        labels = f.getSignalLabels()
        raw_e = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EEG_CHS], axis=0)
        raw_o = np.stack([f.readSignal(labels.index(ch)).astype(np.float64) for ch in EOG_CHS], axis=0)
        f.close()

        fe = signal.sosfilt(sos_eeg, raw_e, axis=-1)[:, ::DECIM].astype(np.float32)  # [5, T128]
        fo = signal.sosfilt(sos_eog, raw_o, axis=-1)[:, ::DECIM].astype(np.float32)  # [2, T128]
        sess_eeg[key] = fe
        sess_eog[key] = fo

        # Non-overlapping 3s blocks from t=0 for strictly causal Streaming EA & Mode 1 [0, 60) anchor
        n_blk = fe.shape[1] // 384
        covs = np.stack([reg_cov_3s(fe[:, bi * 384 : (bi + 1) * 384]) for bi in range(n_blk)], axis=0).astype(np.float32)
        sess_block_covs[key] = covs
        sess_mode1_cov[key] = covs[:20].mean(axis=0).astype(np.float32)  # [0, 60) = 20 x 3s blocks

        # Audit correlation of each EEG channel with EOG-V and EOG-H (on [60, 600))
        i0, i1 = int(60 * FS_OUT), min(int(600 * FS_OUT), fe.shape[1])
        c_v = [round(float(abs(np.corrcoef(fe[ci, i0:i1], fo[0, i0:i1])[0, 1])), 4) for ci in range(5)]
        c_h = [round(float(abs(np.corrcoef(fe[ci, i0:i1], fo[1, i0:i1])[0, 1])), 4) for ci in range(5)]
        sess_eog_corr_audit[key] = {
            "abs_corr_EOGV": dict(zip(EEG_CHS, c_v)),
            "abs_corr_EOGH": dict(zip(EEG_CHS, c_h)),
        }

    def _slice_10x3s(arr_c_t, start_s, end_s, off_s):
        end_i = int(np.floor((end_s + off_s) * FS_OUT))
        start_i = end_i - 3840
        if start_i < 0:
            seg = np.pad(arr_c_t[:, 0:end_i], ((0, 0), (-start_i, 0)), mode="edge")
        else:
            seg = arr_c_t[:, start_i:end_i]
        assert seg.shape[1] == 3840, f"Bad slice shape {seg.shape}"
        return seg.reshape(arr_c_t.shape[0], 10, 384).transpose(1, 0, 2)  # [10, C, 384]

    # ---------------- Extract M1a-assess (N=244 minutes x 2 halves of 30s) ----------------
    N = len(df_m1a)
    X_eeg_raw = np.zeros((N, 2, 10, 5, 384), dtype=np.float32)
    X_eog_raw = np.zeros((N, 2, 10, 2, 384), dtype=np.float32)
    X_eeg_m1ea = np.zeros((N, 2, 10, 5, 384), dtype=np.float32)  # Mode 1 EA using frozen [0, 60) cov

    # Also save cumulative prior block-cov sums strictly BEFORE each half for fold-clean Mode 0 online Streaming EA!
    # At block k inside session: prior_cov_sum = sum_{j < k} C_j, prior_n_blocks = k (zero future blocks!)
    prior_cov_sum_h = np.zeros((N, 2, 10, 5, 5), dtype=np.float32)
    prior_n_blk_h = np.zeros((N, 2, 10), dtype=np.int32)
    # Save session mean covariance on [60, 600) blocks for computing training-set R_0 per fold!
    sess_mean_cov_map = {k: sess_block_covs[k][20:200].mean(axis=0).astype(np.float32) for k in synced_keys}

    tab_eeg_m0, tab_nofz_m0, tab_eog_m0 = [], [], []
    tab_eeg_m1, tab_nofz_m1, tab_eog_m1 = [], [], []
    aux_targets = np.zeros((N, 4), dtype=np.float32)  # [tab_ratio, theta_std, alpha_std, eog_sem]
    eeg_amp_m1a = np.zeros(N, dtype=np.float32)

    # Precompute Mode 1 baseline [0, 60) tabular features per session (2 x 30s halves in [0, 60))
    m1_base_eeg = {}
    m1_base_nofz = {}
    m1_base_eog = {}
    for key in synced_keys:
        off_s = cam_off_map[key]
        W1 = inv_sqrt_spd(sess_mode1_cov[key]).astype(np.float32)
        e0_a = _slice_10x3s(sess_eeg[key], 0.0, 30.0, off_s)
        e0_b = _slice_10x3s(sess_eeg[key], 30.0, 60.0, off_s)
        o0_a = _slice_10x3s(sess_eog[key], 0.0, 30.0, off_s)
        o0_b = _slice_10x3s(sess_eog[key], 30.0, 60.0, off_s)
        # Apply Mode 1 EA transform W1 to EEG blocks for Mode 1 features
        e0_a_ea = np.einsum("ij,kjt->kit", W1, e0_a)
        e0_b_ea = np.einsum("ij,kjt->kit", W1, e0_b)
        m1_base_eeg[key] = 0.5 * (extract_eeg_30s_spectral_and_burstiness(e0_a_ea, False)[0] + extract_eeg_30s_spectral_and_burstiness(e0_b_ea, False)[0])
        m1_base_nofz[key] = 0.5 * (extract_eeg_30s_spectral_and_burstiness(e0_a, True)[0] + extract_eeg_30s_spectral_and_burstiness(e0_b, True)[0])
        m1_base_eog[key] = 0.5 * (extract_eog_30s_features(o0_a)[0] + extract_eog_30s_features(o0_b)[0])

    for i, r in df_m1a.iterrows():
        key = r["key"]
        off_s = cam_off_map[key]
        a_s = float(r["input_start_s"])
        b_s = float(r["input_end_s"])
        fe = sess_eeg[key]
        fo = sess_eog[key]
        covs = sess_block_covs[key]
        W1 = inv_sqrt_spd(sess_mode1_cov[key]).astype(np.float32)

        h_eeg_m0, h_nofz_m0, h_eog_m0 = [], [], []
        h_eeg_m1, h_nofz_m1, h_eog_m1 = [], [], []
        aux_h = []
        amps_h = []

        for hi, (hs, he) in enumerate([(a_s, a_s + 30.0), (a_s + 30.0, b_s)]):
            seg_e = _slice_10x3s(fe, hs, he, off_s)
            seg_o = _slice_10x3s(fo, hs, he, off_s)
            X_eeg_raw[i, hi] = seg_e
            X_eog_raw[i, hi] = seg_o
            # Mode 1 EA using frozen [0, 60) anchor
            seg_e_m1 = np.einsum("ij,kjt->kit", W1, seg_e)
            X_eeg_m1ea[i, hi] = seg_e_m1

            # Record strictly prior completed non-overlapping 3s blocks for each of the 10 blocks in this half
            # Block k spans [hs + 3k, hs + 3(k+1)) -> strictly prior blocks are 0 .. floor((hs + 3k + off_s)/3) - 1
            for bk in range(10):
                t_blk_start = hs + 3.0 * bk + off_s
                n_prior = max(0, min(len(covs), int(np.floor(t_blk_start / 3.0))))
                prior_n_blk_h[i, hi, bk] = n_prior
                if n_prior > 0:
                    prior_cov_sum_h[i, hi, bk] = covs[:n_prior].sum(axis=0)

            f_e0, meta_e0 = extract_eeg_30s_spectral_and_burstiness(seg_e, use_nofz=False)
            f_nf0, _ = extract_eeg_30s_spectral_and_burstiness(seg_e, use_nofz=True)
            f_o0, aux_sem = extract_eog_30s_features(seg_o)

            f_e1_raw, _ = extract_eeg_30s_spectral_and_burstiness(seg_e_m1, use_nofz=False)
            f_e1 = f_e1_raw - m1_base_eeg[key]
            f_nf1 = f_nf0 - m1_base_nofz[key]
            f_o1 = f_o0 - m1_base_eog[key]

            h_eeg_m0.append(f_e0); h_nofz_m0.append(f_nf0); h_eog_m0.append(f_o0)
            h_eeg_m1.append(f_e1); h_nofz_m1.append(f_nf1); h_eog_m1.append(f_o1)
            aux_h.append([meta_e0["aux_tab_ratio"], meta_e0["aux_theta_std"], meta_e0["aux_alpha_std"], aux_sem])
            amps_h.append(meta_e0["amp_log"])

        # Minute-level tabular summary: mean of 2 halves + 2nd half (mirrors camera P2!)
        tab_eeg_m0.append(np.concatenate([0.5 * (h_eeg_m0[0] + h_eeg_m0[1]), h_eeg_m0[1]]))
        tab_nofz_m0.append(np.concatenate([0.5 * (h_nofz_m0[0] + h_nofz_m0[1]), h_nofz_m0[1]]))
        tab_eog_m0.append(np.concatenate([0.5 * (h_eog_m0[0] + h_eog_m0[1]), h_eog_m0[1]]))
        tab_eeg_m1.append(np.concatenate([0.5 * (h_eeg_m1[0] + h_eeg_m1[1]), h_eeg_m1[1]]))
        tab_nofz_m1.append(np.concatenate([0.5 * (h_nofz_m1[0] + h_nofz_m1[1]), h_nofz_m1[1]]))
        tab_eog_m1.append(np.concatenate([0.5 * (h_eog_m1[0] + h_eog_m1[1]), h_eog_m1[1]]))
        aux_targets[i] = np.mean(aux_h, axis=0)
        eeg_amp_m1a[i] = float(np.mean(amps_h))

    # ---------------- Also extract M1b-KSS (24 sessions, 18 x 30s) & M1a-forecast (251 mins) tabular ----------------
    kss_eeg_m0, kss_eog_m0, kss_eeg_m1, kss_eog_m1 = [], [], [], []
    for _, r in df_kss.iterrows():
        key = r["key"]
        off_s = cam_off_map[key]
        W1 = inv_sqrt_spd(sess_mode1_cov[key]).astype(np.float32)
        e0s, o0s, e1s, o1s = [], [], [], []
        for s0 in range(60, 600, 30):
            se = _slice_10x3s(sess_eeg[key], float(s0), float(s0 + 30), off_s)
            so = _slice_10x3s(sess_eog[key], float(s0), float(s0 + 30), off_s)
            se1 = np.einsum("ij,kjt->kit", W1, se)
            e0s.append(extract_eeg_30s_spectral_and_burstiness(se, False)[0])
            o0s.append(extract_eog_30s_features(so)[0])
            e1s.append(extract_eeg_30s_spectral_and_burstiness(se1, False)[0] - m1_base_eeg[key])
            o1s.append(extract_eog_30s_features(so)[0] - m1_base_eog[key])
        kss_eeg_m0.append(np.mean(e0s, axis=0))
        kss_eog_m0.append(np.mean(o0s, axis=0))
        kss_eeg_m1.append(np.mean(e1s, axis=0))
        kss_eog_m1.append(np.mean(o1s, axis=0))

    fc_eeg_m0, fc_eog_m0 = [], []
    for _, r in df_fc.iterrows():
        key = r["key"]
        off_s = cam_off_map[key]
        se = _slice_10x3s(sess_eeg[key], float(r["input_start_s"]), float(r["input_end_s"]), off_s)
        so = _slice_10x3s(sess_eog[key], float(r["input_start_s"]), float(r["input_end_s"]), off_s)
        fc_eeg_m0.append(extract_eeg_30s_spectral_and_burstiness(se, False)[0])
        fc_eog_m0.append(extract_eog_30s_features(so)[0])

    # Save local caches (gitignored .npz; fixed-width unicode arrays so allow_pickle=False always works!)
    np.savez_compressed(
        P3_DIR / "drozy_m1a_eeg_psg_v2.npz",
        sample_ids=np.asarray(df_m1a["sample_id"].tolist(), dtype="U64"),
        keys=np.asarray(df_m1a["key"].tolist(), dtype="U16"),
        subjects=df_m1a["subject"].to_numpy(dtype=np.int64),
        y=df_m1a["y"].to_numpy(dtype=np.int64),
        mean_inv_rt=pd.to_numeric(df_m1a["mean_inv_rt"], errors="coerce").to_numpy(dtype=np.float64),
        eyes_open=df_m1a["is_eyes_open_last5"].astype(bool).to_numpy(),
        X_eeg_raw=X_eeg_raw,
        X_eog_raw=X_eog_raw,
        X_eeg_m1ea=X_eeg_m1ea,
        prior_cov_sum_h=prior_cov_sum_h,
        prior_n_blk_h=prior_n_blk_h,
        tab_eeg_m0=np.stack(tab_eeg_m0),
        tab_nofz_m0=np.stack(tab_nofz_m0),
        tab_eog_m0=np.stack(tab_eog_m0),
        tab_eeg_m1=np.stack(tab_eeg_m1),
        tab_nofz_m1=np.stack(tab_nofz_m1),
        tab_eog_m1=np.stack(tab_eog_m1),
        aux_targets=aux_targets,
        eeg_amp_m1a=eeg_amp_m1a,
        sess_keys_sorted=np.asarray(synced_keys, dtype="U16"),
        sess_subjects_sorted=np.array([int(k.split("-")[0]) for k in synced_keys], dtype=np.int64),
        sess_mean_covs=np.stack([sess_mean_cov_map[k] for k in synced_keys], axis=0),
        kss_sample_ids=np.asarray(df_kss["sample_id"].tolist(), dtype="U64"),
        kss_subjects=df_kss["subject"].to_numpy(dtype=np.int64),
        kss_y=df_kss["y"].to_numpy(dtype=np.int64),
        kss_eeg_m0=np.stack(kss_eeg_m0),
        kss_eog_m0=np.stack(kss_eog_m0),
        kss_eeg_m1=np.stack(kss_eeg_m1),
        kss_eog_m1=np.stack(kss_eog_m1),
        fc_sample_ids=np.asarray(df_fc["sample_id"].tolist(), dtype="U64"),
        fc_subjects=df_fc["subject"].to_numpy(dtype=np.int64),
        fc_y=df_fc["y"].to_numpy(dtype=np.int64),
        fc_eeg_m0=np.stack(fc_eeg_m0),
        fc_eog_m0=np.stack(fc_eog_m0),
    )

    # Save artifact audit summary JSON (lightweight, committed to GitHub!)
    mean_v = {ch: round(float(np.mean([v["abs_corr_EOGV"][ch] for v in sess_eog_corr_audit.values()])), 4) for ch in EEG_CHS}
    mean_h = {ch: round(float(np.mean([v["abs_corr_EOGH"][ch] for v in sess_eog_corr_audit.values()])), 4) for ch in EEG_CHS}
    audit_json = {
        "causality_test_max_diff": caus_diff,
        "n_m1a_minutes": N,
        "n_synced_sessions": len(synced_keys),
        "eeg_tab_dim": int(tab_eeg_m0[0].shape[0]),
        "nofz_tab_dim": int(tab_nofz_m0[0].shape[0]),
        "eog_tab_dim": int(tab_eog_m0[0].shape[0]),
        "aux_targets_names": ["log_theta_alpha_over_beta", "std_logpower_theta_10x3s", "std_logpower_alpha_10x3s", "log_eog_sem_power_0p3_1p5Hz"],
        "aux_targets_finite_all": bool(np.isfinite(aux_targets).all()),
        "aux_targets_std": [round(float(x), 4) for x in aux_targets.std(axis=0)],
        "mean_abs_corr_EEG_vs_EOGV_across_29_sessions": mean_v,
        "mean_abs_corr_EEG_vs_EOGH_across_29_sessions": mean_h,
        "note_no_fz": "Removing Fz tests sensitivity to frontal EOG leakage; remaining channels (Cz, C3, C4, Pz) still retain non-zero EOG correlation and are NOT certified artifact-free EEG.",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P3_DIR / "p3_eeg_extract_audit.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")
    print(f"[P3 Extract] DONE in {audit_json['elapsed_s']}s!", flush=True)
    print("  EEG vs EOG-V mean |r|:", mean_v, flush=True)
    print("  EEG vs EOG-H mean |r|:", mean_h, flush=True)
    print("  AUX targets std:", audit_json["aux_targets_std"], flush=True)


if __name__ == "__main__":
    main()
