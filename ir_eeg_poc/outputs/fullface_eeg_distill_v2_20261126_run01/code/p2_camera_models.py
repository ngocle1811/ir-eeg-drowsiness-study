"""P2/P4 Shared Neural Camera Model (A4_fullface_tcn_gru = A_net) and Training Utilities.
Supports:
- Causal TCN (left-padded Conv1d) -> unidirectional GRU(32) -> LayerNorm(32) -> Attention Pooling.
- Multi-segment aggregation (M1a-assess: 2 halves of 30s; M1b-KSS: 18 segments of 30s; M2a/forecast: 1 segment of 30s).
- Joint classification head (BCE at minute/session level) + regression head for mean(1/RT) (lambda_reg=0.25 locked).
- Optional auxiliary physiological regression head (aux_dim > 0) for P4 C_aux, cleanly stripped at camera-only inference.
- Optional soft-target KD loss (lambda_kd=0.25, T=1.0) for P4 C_full_kd ONLY when inner KD gate passes.
- Exact Plan v2.1 Section 3.3 #3 protocol: choose best_epoch via 3-fold inner CV OOF loss on 12 dev subjects,
  then refit on ALL 12 dev subjects for exact best_epoch at each seed in [11, 29, 47].
"""
import random
import numpy as np
import torch
from torch import nn

from p2_metrics_and_utils import (
    compute_person_class_weights,
    select_threshold_v2,
    verify_torch_single_vs_batch_invariance,
)

SEEDS_V2 = [11, 29, 47]


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padding only so step t depends only on <= t)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T]
        if self.pad > 0:
            x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)


class FullfaceTCNGRU(nn.Module):
    """A_net (A4_fullface_tcn_gru) shared across P2, P3 Teacher camera branch, P4 Student C, and P6 Lock.
    Uses LayerNorm (NEVER BatchNorm with track_running_stats=False) -> exact single-vs-batch invariance.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.20, aux_dim: int = 0):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.aux_dim = aux_dim
        self.tcn1 = CausalConv1d(in_dim, hidden_dim, kernel_size=3)
        self.tcn2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.ln = nn.LayerNorm(hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, 1)
        self.head_reg = nn.Linear(hidden_dim, 1)
        self.head_aux = nn.Linear(hidden_dim, aux_dim) if aux_dim > 0 else None

    def encode_30s(self, x30: torch.Tensor) -> torch.Tensor:
        # x30: [N, T=15, D]
        z = x30.transpose(1, 2)  # [N, D, T]
        z = self.drop(torch.relu(self.tcn1(z)))
        z = self.drop(torch.relu(self.tcn2(z)))
        z = z.transpose(1, 2)  # [N, T, H]
        out, _ = self.gru(z)
        out = self.ln(out)
        w = torch.softmax(self.attn(out), dim=1)  # [N, T, 1]
        return (w * out).sum(dim=1)  # [N, H]

    def forward(self, x: torch.Tensor, seg_mask: torch.Tensor | None = None, return_all: bool = False):
        """x: [B, S, T=15, D] where S=2 for M1a-assess, S=18 for M1b-KSS, S=1 for M2a/forecast.
        seg_mask: optional [B, S] boolean/float mask for valid segments (e.g., M1b-KSS valid 30s segments).
        Returns aggregated probability [B] (or tuple if return_all=True).
        """
        B, S, T, D = x.shape
        h = self.encode_30s(x.reshape(B * S, T, D)).reshape(B, S, self.hidden_dim)
        p_seg = torch.sigmoid(self.head_cls(h).squeeze(-1))  # [B, S]
        r_seg = self.head_reg(h).squeeze(-1)                 # [B, S]

        if seg_mask is not None:
            m = seg_mask.float()
            denom = m.sum(dim=1).clamp(min=1.0)
            p_agg = (p_seg * m).sum(dim=1) / denom
            r_agg = (r_seg * m).sum(dim=1) / denom
            h_agg = (h * m.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
        else:
            p_agg = p_seg.mean(dim=1)
            r_agg = r_seg.mean(dim=1)
            h_agg = h.mean(dim=1)

        if not return_all:
            return p_agg

        aux_agg = None
        if self.head_aux is not None:
            aux_seg = self.head_aux(h)  # [B, S, aux_dim]
            if seg_mask is not None:
                m = seg_mask.float().unsqueeze(-1)
                aux_agg = (aux_seg * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            else:
                aux_agg = aux_seg.mean(dim=1)
        return p_agg, r_agg, aux_agg, h_agg

    def strip_auxiliary_head(self):
        """Remove auxiliary head for standalone camera-only inference (Plan v2.1 Section 5/P4)."""
        self.head_aux = None
        self.aux_dim = 0


def fit_seq_scaler(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel mean/std strictly on finite values of training split X_tr [N, S, T, D]."""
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
    """Normalize sequence and append/impute NaN -> 0.0 (training mean)."""
    Xn = (X - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
    return np.where(np.isfinite(Xn), np.clip(Xn, -8.0, 8.0), 0.0).astype(np.float32)


def train_anet_epoch_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sub_tr: np.ndarray,
    X_va: np.ndarray | None,
    seed: int,
    max_epochs: int = 35,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.15,
    batch_size: int = 32,
    reg_y_tr: np.ndarray | None = None,
    lambda_reg: float = 0.25,
    aux_y_tr: np.ndarray | None = None,
    lambda_aux: float = 0.0,
    kd_soft_tr: np.ndarray | None = None,
    lambda_kd: float = 0.0,
    kd_weights_tr: np.ndarray | None = None,
    seg_mask_tr: np.ndarray | None = None,
    seg_mask_va: np.ndarray | None = None,
    return_model_at_final: bool = False,
):
    """Train FullfaceTCNGRU for max_epochs.
    If X_va is given: returns val_probs_by_epoch [max_epochs, len(X_va)] (used for inner 3-fold OOF epoch selection).
    If return_model_at_final=True: returns (model, scaler_mean, scaler_std, reg_stats, aux_stats).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mean, std = fit_seq_scaler(X_tr)
    xt = torch.from_numpy(apply_seq_scaler(X_tr, mean, std))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    wt = torch.from_numpy(compute_person_class_weights(y_tr, sub_tr).astype(np.float32))
    mt = torch.from_numpy(seg_mask_tr.astype(np.float32)) if seg_mask_tr is not None else None

    # Regression target mean(1/RT) normalized strictly inside training split
    has_reg = reg_y_tr is not None and np.isfinite(reg_y_tr).sum() >= 10 and lambda_reg > 0
    reg_mean, reg_std = 0.0, 1.0
    if has_reg:
        fv = reg_y_tr[np.isfinite(reg_y_tr)]
        reg_mean = float(np.mean(fv))
        reg_std = max(float(np.std(fv)), 1e-6)
        rt_norm = np.where(np.isfinite(reg_y_tr), (reg_y_tr - reg_mean) / reg_std, 0.0).astype(np.float32)
        rt_mask = np.isfinite(reg_y_tr).astype(np.float32)
        rt_t = torch.from_numpy(rt_norm)
        rm_t = torch.from_numpy(rt_mask)
    else:
        rt_t = rm_t = None

    # Auxiliary physiological targets (normalized strictly on training split, dropping near-constant dims!)
    aux_dim = 0
    aux_keep = None
    aux_mean = aux_std = None
    at_t = am_t = None
    if aux_y_tr is not None and lambda_aux > 0:
        A_raw = np.asarray(aux_y_tr, dtype=np.float64)
        if A_raw.ndim == 1:
            A_raw = A_raw[:, None]
        # Drop dimensions with std < 1e-4 or < 10 finite values (Plan v2.1 Section 5/P3.3)
        keep_cols = []
        means_c, stds_c = [], []
        for c in range(A_raw.shape[1]):
            vc = A_raw[:, c]
            vc = vc[np.isfinite(vc)]
            if len(vc) >= 10 and float(np.std(vc)) >= 1e-4:
                keep_cols.append(c)
                means_c.append(float(np.mean(vc)))
                stds_c.append(float(np.std(vc)))
        if keep_cols:
            aux_keep = keep_cols
            aux_dim = len(keep_cols)
            aux_mean = np.array(means_c, dtype=np.float32)
            aux_std = np.array(stds_c, dtype=np.float32)
            A_sel = A_raw[:, keep_cols]
            A_norm = np.where(np.isfinite(A_sel), (A_sel - aux_mean[None, :]) / aux_std[None, :], 0.0).astype(np.float32)
            A_mask = np.isfinite(A_sel).astype(np.float32)
            at_t = torch.from_numpy(np.clip(A_norm, -6.0, 6.0))
            am_t = torch.from_numpy(A_mask)

    # Soft KD target (Nested OOF Teacher probability, strictly excluding heldout & target!)
    has_kd = kd_soft_tr is not None and lambda_kd > 0
    if has_kd:
        kd_t = torch.from_numpy(np.clip(kd_soft_tr.astype(np.float32), 1e-5, 1.0 - 1e-5))
        kd_m = torch.from_numpy(np.isfinite(kd_soft_tr).astype(np.float32))
        kd_g = torch.from_numpy(kd_weights_tr.astype(np.float32)) if kd_weights_tr is not None else torch.ones(len(y_tr), dtype=torch.float32)
    else:
        kd_t = kd_m = kd_g = None

    model = FullfaceTCNGRU(in_dim=X_tr.shape[-1], hidden_dim=32, dropout=dropout, aux_dim=aux_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    xv = torch.from_numpy(apply_seq_scaler(X_va, mean, std)) if X_va is not None else None
    mv = torch.from_numpy(seg_mask_va.astype(np.float32)) if (X_va is not None and seg_mask_va is not None) else None
    val_curve = np.zeros((max_epochs, len(X_va)), dtype=np.float64) if X_va is not None else None

    for ep in range(max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            mb_mask = mt[idx] if mt is not None else None
            p_agg, r_agg, aux_agg, _ = model(xt[idx], seg_mask=mb_mask, return_all=True)
            p_cl = p_agg.clamp(1e-5, 1.0 - 1e-5)
            loss_cls = (nn.functional.binary_cross_entropy(p_cl, yt[idx], reduction="none") * wt[idx]).mean()
            loss = loss_cls

            if has_reg:
                rm = rm_t[idx]
                if rm.sum() > 0:
                    loss_reg = (((r_agg - rt_t[idx]) ** 2) * rm * wt[idx]).sum() / (rm * wt[idx]).sum().clamp(min=1e-6)
                    loss = loss + lambda_reg * loss_reg

            if aux_dim > 0 and aux_agg is not None:
                am = am_t[idx]  # [b, aux_dim]
                if am.sum() > 0:
                    # Normalized over valid dimensions & weighted by sample weight
                    per_elem = ((aux_agg - at_t[idx]) ** 2) * am
                    per_sample_mse = per_elem.sum(dim=1) / am.sum(dim=1).clamp(min=1.0)
                    has_any = (am.sum(dim=1) > 0).float()
                    loss_aux = (per_sample_mse * has_any * wt[idx]).sum() / (has_any * wt[idx]).sum().clamp(min=1e-6)
                    loss = loss + lambda_aux * loss_aux

            if has_kd:
                km = kd_m[idx]
                if km.sum() > 0:
                    bce_soft = nn.functional.binary_cross_entropy(p_cl, kd_t[idx], reduction="none")
                    loss_kd = (bce_soft * km * kd_g[idx] * wt[idx]).sum() / (km * kd_g[idx] * wt[idx]).sum().clamp(min=1e-6)
                    loss = loss + lambda_kd * loss_kd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if xv is not None:
            model.eval()
            with torch.no_grad():
                val_curve[ep] = model(xv, seg_mask=mv, return_all=False).numpy()

    if return_model_at_final:
        return model, mean, std, {"reg_mean": reg_mean, "reg_std": reg_std}, {"aux_keep": aux_keep, "aux_mean": aux_mean, "aux_std": aux_std}
    return val_curve


def predict_anet(model: FullfaceTCNGRU, X: np.ndarray, mean: np.ndarray, std: np.ndarray, seg_mask: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(apply_seq_scaler(X, mean, std))
    mt = torch.from_numpy(seg_mask.astype(np.float32)) if seg_mask is not None else None
    out = []
    with torch.no_grad():
        for i in range(0, len(xt), 128):
            mi = mt[i : i + 128] if mt is not None else None
            out.append(model(xt[i : i + 128], seg_mask=mi, return_all=False).numpy())
    return np.concatenate(out, axis=0)


def fit_eval_anet_outer_fold(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    split_entry: dict,
    seed: int,
    cfg: dict,
    reg_y: np.ndarray | None = None,
    aux_y: np.ndarray | None = None,
    lambda_aux: float = 0.0,
    kd_soft_inner_oof: dict | None = None,
    kd_soft_full_rem: np.ndarray | None = None,
    lambda_kd: float = 0.0,
    seg_mask: np.ndarray | None = None,
    min_epoch: int = 5,
    max_epochs: int = 35,
):
    """Exact Plan v2.1 Section 3.3 #3 nested protocol for one outer fold & one seed:
    1) Run 3-fold inner CV over the 12 dev_pool_subjects -> assemble full 12-subject inner OOF probability curve [max_epochs, N_rem].
    2) Pick best_epoch minimizing weighted BCE loss on 12-subject inner OOF (for ep >= min_epoch).
    3) Select decision threshold on 12-subject inner OOF at best_epoch using select_threshold_v2.
    4) Refit on ALL 12 dev_pool_subjects for exact best_epoch with the same seed -> predict heldout subject!
    """
    heldout = split_entry["heldout_subject"]
    rem = split_entry["dev_pool_subjects"]
    rem_m = np.isin(subjects, rem)
    te_m = subjects == heldout
    rem_idx = np.where(rem_m)[0]

    # Map global index -> position inside rem
    pos_in_rem = {int(g): i for i, g in enumerate(rem_idx)}
    inner_oof_curve = np.zeros((max_epochs, len(rem_idx)), dtype=np.float64)

    for iv in split_entry["inner_val_folds"]:
        itr_m = np.isin(subjects, iv["inner_train_subjects"])
        iva_m = np.isin(subjects, iv["inner_val_subjects"])
        iv_k = int(iv["inner_fold"])
        kd_iv = kd_soft_inner_oof[iv_k] if (kd_soft_inner_oof is not None and iv_k in kd_soft_inner_oof) else None

        curve = train_anet_epoch_curve(
            X_tr=X[itr_m],
            y_tr=y[itr_m],
            sub_tr=subjects[itr_m],
            X_va=X[iva_m],
            seed=seed,
            max_epochs=max_epochs,
            lr=cfg["lr"],
            weight_decay=cfg["wd"],
            dropout=cfg["dropout"],
            batch_size=cfg.get("batch_size", 32),
            reg_y_tr=reg_y[itr_m] if reg_y is not None else None,
            lambda_reg=cfg.get("lambda_reg", 0.25),
            aux_y_tr=aux_y[itr_m] if aux_y is not None else None,
            lambda_aux=lambda_aux,
            kd_soft_tr=kd_iv,
            lambda_kd=lambda_kd if kd_iv is not None else 0.0,
            seg_mask_tr=seg_mask[itr_m] if seg_mask is not None else None,
            seg_mask_va=seg_mask[iva_m] if seg_mask is not None else None,
            return_model_at_final=False,
        )
        va_globals = np.where(iva_m)[0]
        va_rem_pos = np.array([pos_in_rem[int(g)] for g in va_globals], dtype=int)
        inner_oof_curve[:, va_rem_pos] = curve

    # Select best_epoch by weighted BCE loss on full 12-subject inner OOF
    y_rem = y[rem_m]
    s_rem = subjects[rem_m]
    w_rem = compute_person_class_weights(y_rem, s_rem)
    best_ep = min_epoch
    best_loss = 1e9
    for ep_i in range(min_epoch - 1, max_epochs):
        p_ep = np.clip(inner_oof_curve[ep_i], 1e-5, 1.0 - 1e-5)
        bce = -(y_rem * np.log(p_ep) + (1.0 - y_rem) * np.log(1.0 - p_ep))
        wl = float(np.sum(bce * w_rem) / np.sum(w_rem))
        if wl < best_loss - 1e-5:
            best_loss = wl
            best_ep = ep_i + 1

    inner_oof_probs = inner_oof_curve[best_ep - 1]
    thr, inner_m = select_threshold_v2(y_rem, inner_oof_probs, s_rem)

    # Final refit on ALL 12 dev_pool_subjects for exact best_ep!
    model, mean, std, reg_st, aux_st = train_anet_epoch_curve(
        X_tr=X[rem_m],
        y_tr=y_rem,
        sub_tr=s_rem,
        X_va=None,
        seed=seed,
        max_epochs=best_ep,
        lr=cfg["lr"],
        weight_decay=cfg["wd"],
        dropout=cfg["dropout"],
        batch_size=cfg.get("batch_size", 32),
        reg_y_tr=reg_y[rem_m] if reg_y is not None else None,
        lambda_reg=cfg.get("lambda_reg", 0.25),
        aux_y_tr=aux_y[rem_m] if aux_y is not None else None,
        lambda_aux=lambda_aux,
        kd_soft_tr=kd_soft_full_rem,
        lambda_kd=lambda_kd if kd_soft_full_rem is not None else 0.0,
        seg_mask_tr=seg_mask[rem_m] if seg_mask is not None else None,
        return_model_at_final=True,
    )
    te_probs = predict_anet(model, X[te_m], mean, std, seg_mask=seg_mask[te_m] if seg_mask is not None else None)
    return {
        "model": model,
        "mean": mean,
        "std": std,
        "best_epoch": int(best_ep),
        "inner_oof_bce": round(best_loss, 5),
        "inner_oof_probs": inner_oof_probs,
        "inner_metrics": {k: v for k, v in inner_m.items() if k != "per_person"},
        "threshold": thr,
        "te_probs": te_probs,
        "te_preds": (te_probs >= thr).astype(int),
        "aux_stats": aux_st,
    }


def self_test_anet_invariance() -> float:
    torch.manual_seed(0)
    m = FullfaceTCNGRU(in_dim=24, hidden_dim=32, dropout=0.15, aux_dim=3)
    x = torch.randn(8, 2, 15, 24)
    return verify_torch_single_vs_batch_invariance(m, x)
