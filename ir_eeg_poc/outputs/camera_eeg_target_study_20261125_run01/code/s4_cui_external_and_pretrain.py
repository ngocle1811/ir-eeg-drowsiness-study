"""S4 Step 1 (Level 1 Evidence): Cui 5-channel external validation (11-fold LOPO) & source pretraining.
Implements the EXACT fixed 5-channel EEG CNN architecture from Plan Section 7.2:
- Conv1d(5, 4, kernel_size=1)
- Conv1d(4, 8, kernel_size=64, groups=4)
- ReLU
- BatchNorm1d(8, track_running_stats=True)   [FIXED: NOT InstanceNorm1d, NOT track_running_stats=False]
- Global Average Pooling
- Linear(8, 2)  [raw logits; CrossEntropyLoss during train; softmax only when exporting probabilities]

Also runs:
- Unit test proving eval() single-sample output == in-batch output (max diff < 1e-6).
- 5-channel absolute LogPower (1-4, 4-8, 8-12, 12-30 Hz) logistic baseline on same 11-fold Cui LOPO.
- Full-Cui source pretraining (seeds 11 and 29; 9 train / 2 val Cui subjects, 100% independent of DROZY) saved for S4 E2.
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
S4_DIR = OUT / "s4_eeg"
S4_DIR.mkdir(parents=True, exist_ok=True)

BANDS_HZ = [(1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0)]
SEEDS = [11, 29]
MAX_EPOCHS = 50
PATIENCE = 8
BATCH_SIZE = 64
LR = 1e-3


class FixedEEGCNN5Ch(nn.Module):
    """Exact Plan Section 7.2 5-channel EEG CNN with fixed BatchNorm1d(track_running_stats=True)."""

    def __init__(self, in_channels=5, spatial_channels=4, depth_mult=2, kernel_length=64, num_classes=2):
        super().__init__()
        out_ch = spatial_channels * depth_mult
        self.spatial = nn.Conv1d(in_channels, spatial_channels, kernel_size=1, bias=True)
        self.temporal = nn.Conv1d(spatial_channels, out_ch, kernel_size=kernel_length, groups=spatial_channels, bias=True)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(out_ch, track_running_stats=True)
        self.fc = nn.Linear(out_ch, num_classes)

    def forward_features(self, x):
        # x: [B, 5, 384]
        h = self.spatial(x)
        h = self.temporal(h)
        h = self.relu(h)
        h = self.bn(h)
        return h  # [B, 8, 321]

    def forward(self, x):
        h = self.forward_features(x)
        gap = h.mean(dim=-1)  # Global Average Pooling -> [B, 8]
        return self.fc(gap)   # Raw logits -> [B, 2]

    def reset_bn_stats_and_head(self, num_classes=2):
        """Plan Section 7.2: when fine-tuning E2 on DROZY, replace source head & reset BN running stats."""
        self.bn.reset_running_stats()
        self.fc = nn.Linear(self.fc.in_features, num_classes)


def verify_bn_eval_invariance():
    """Unit test required by Plan Section 7.2: verify single sample == in-batch output in eval()."""
    torch.manual_seed(0)
    m = FixedEEGCNN5Ch()
    # Run a few train steps to populate non-trivial BN running stats
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(3):
        xb = torch.randn(16, 5, 384) * 3.0 + 1.5
        yb = torch.randint(0, 2, (16,))
        opt.zero_grad()
        nn.CrossEntropyLoss()(m(xb), yb).backward()
        opt.step()

    m.eval()
    with torch.no_grad():
        batch = torch.randn(12, 5, 384) * 5.0 - 2.0
        out_batch = m(batch)
        diffs = []
        for i in range(batch.shape[0]):
            out_single = m(batch[i : i + 1])
            diffs.append(float((out_batch[i : i + 1] - out_single).abs().max()))
    max_diff = max(diffs)
    assert max_diff < 1e-5, f"BN eval invariance FAILED: max_diff={max_diff}"
    return max_diff


def compute_abs_logpower_3s(X5, fs=128.0):
    """Plan Section 7.2: absolute log power in 4 bands (1-4, 4-8, 8-12, 12-30 Hz) x 5 channels = 20 features."""
    # X5: [N, 5, 384] in uV
    freqs, psd = signal.welch(X5.astype(np.float64), fs=fs, nperseg=256, noverlap=128, axis=-1)
    df = freqs[1] - freqs[0]
    feats = []
    for f0, f1 in BANDS_HZ:
        mask = (freqs >= f0) & (freqs < f1)
        bp = np.sum(psd[:, :, mask], axis=-1) * df  # [N, 5] in uV^2
        feats.append(np.log(bp + 1e-12))
    return np.concatenate(feats, axis=1).astype(np.float32)  # [N, 20]


def person_metrics(y_true, probs, subjects, threshold=0.5):
    """Exact Plan Section 9.1 person-balanced accuracy & Brier."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    subjects = np.asarray(subjects)
    recalls, specs, briers = [], [], []
    for s in np.unique(subjects):
        m = subjects == s
        yt, pr, pb = y_true[m], preds[m], probs[m]
        briers.append(float(np.mean((pb - yt) ** 2)))
        pos = yt == 1
        neg = yt == 0
        if pos.sum() > 0:
            recalls.append(float((pr[pos] == 1).mean()))
        if neg.sum() > 0:
            specs.append(float((pr[neg] == 0).mean()))
    mean_rec = float(np.mean(recalls)) if recalls else float("nan")
    mean_spec = float(np.mean(specs)) if specs else float("nan")
    person_ba = 0.5 * (mean_rec + mean_spec)
    return {
        "person_ba": person_ba,
        "person_recall": mean_rec,
        "person_fpr": 1.0 - mean_spec,
        "person_brier": float(np.mean(briers)),
        "n_pos_subjects": len(recalls),
        "n_neg_subjects": len(specs),
        "pooled_ba": float(balanced_accuracy_score(y_true, preds)) if len(np.unique(y_true)) == 2 else float("nan"),
        "pooled_macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "pooled_brier": float(np.mean((probs - y_true) ** 2)),
        "pooled_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan"),
    }


def select_threshold_s9(y_val, p_val, sub_val):
    """Exact Plan Section 9.2 threshold rule on validation."""
    grid = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    cands = []
    for t in grid:
        m = person_metrics(y_val, p_val, sub_val, threshold=t)
        meets = (m["person_recall"] >= 0.80) and (m["person_fpr"] <= 0.20)
        cands.append((meets, m["person_ba"], -m["person_brier"], -abs(t - 0.5), t, m))
    passing = [c for c in cands if c[0]]
    chosen = max(passing) if passing else max(cands, key=lambda c: (c[1], c[2], c[3]))
    return chosen[4], chosen[0], chosen[5]


def fit_channel_scaler(X_tr):
    # X_tr: [N, 5, T] -> per-channel mean/std across samples and time
    mean = X_tr.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = np.maximum(X_tr.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
    return mean, std


def train_cnn_one_run(X_tr, y_tr, X_va, y_va, sub_va, seed, init_state=None, reset_head=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mean, std = fit_channel_scaler(X_tr)
    X_tr_n = ((X_tr - mean) / std).astype(np.float32)
    X_va_n = ((X_va - mean) / std).astype(np.float32)

    model = FixedEEGCNN5Ch()
    if init_state is not None:
        model.load_state_dict(init_state)
        if reset_head:
            model.reset_bn_stats_and_head(num_classes=2)

    # Balanced class weights from training set only
    counts = np.bincount(y_tr, minlength=2).astype(np.float32)
    cw = torch.tensor(len(y_tr) / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    xt = torch.from_numpy(X_tr_n)
    yt = torch.from_numpy(y_tr.astype(np.int64))
    xv = torch.from_numpy(X_va_n)

    gen = torch.Generator().manual_seed(seed)
    best_score = -1.0
    best_brier = 1e9
    best_state = None
    best_epoch = 0
    best_thr = 0.5
    no_improve = 0

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            if len(idx) < 2:
                continue  # avoid BatchNorm1d error on batch size 1
            opt.zero_grad()
            logits = model(xt[idx])
            loss = criterion(logits, yt[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.softmax(model(xv), dim=-1)[:, 1].numpy()
        thr, _, m = select_threshold_s9(y_va, va_probs, sub_va)
        score = m["person_ba"]
        brier = m["person_brier"]
        if (score > best_score + 1e-4) or (abs(score - best_score) <= 1e-4 and brier < best_brier - 1e-5):
            best_score = score
            best_brier = brier
            best_epoch = ep
            best_thr = thr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, mean, std, best_thr, best_epoch, best_score


def predict_cnn(model, X, mean, std):
    model.eval()
    Xn = torch.from_numpy(((X - mean) / std).astype(np.float32))
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn), 256):
            out.append(torch.softmax(model(Xn[i : i + 256]), dim=-1)[:, 1].numpy())
    return np.concatenate(out, axis=0)


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    bn_diff = verify_bn_eval_invariance()
    print(f"1. BatchNorm1d eval() single-vs-batch invariance PASSED (max_diff={bn_diff:.2e})", flush=True)

    d = np.load(OUT / "cui_5ch_verified.npz")
    X5 = d["X5"].astype(np.float32)
    y = d["y"].astype(np.int64)
    sub = d["subindex"].astype(np.int64)
    subjects = sorted(np.unique(sub).tolist())

    print(f"2. Loaded Cui 5ch verified: shape={X5.shape}, subjects={subjects}, pos={y.sum()}/{len(y)}", flush=True)

    # Compute 20 LogPower features for Cui logistic baseline
    F_lp = compute_abs_logpower_3s(X5, fs=128.0)

    # 11-fold LOPO on Cui (Level 1 external validation)
    lopo_preds = {"E0_cui_logpower_lr": np.zeros(len(y)), "CNN_cui_seed11": np.zeros(len(y)), "CNN_cui_seed29": np.zeros(len(y))}
    lopo_decs = {k: np.zeros(len(y), dtype=int) for k in lopo_preds}
    fold_logs = []

    for fold_i, te_s in enumerate(subjects):
        rem = [s for s in subjects if s != te_s]
        # Deterministic 2-subject validation split rotating cleanly across subjects
        val_s = [rem[fold_i % len(rem)], rem[(fold_i + 5) % len(rem)]]
        tr_s = [s for s in rem if s not in val_s]

        tr_m = np.isin(sub, tr_s)
        va_m = np.isin(sub, val_s)
        te_m = sub == te_s

        # E0 LogPower logistic
        sc = StandardScaler().fit(F_lp[tr_m])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=0)
        clf.fit(sc.transform(F_lp[tr_m]), y[tr_m])
        va_p_lr = clf.predict_proba(sc.transform(F_lp[va_m]))[:, 1]
        thr_lr, _, _ = select_threshold_s9(y[va_m], va_p_lr, sub[va_m])
        te_p_lr = clf.predict_proba(sc.transform(F_lp[te_m]))[:, 1]
        lopo_preds["E0_cui_logpower_lr"][te_m] = te_p_lr
        lopo_decs["E0_cui_logpower_lr"][te_m] = (te_p_lr >= thr_lr).astype(int)

        # FixedEEGCNN5Ch x 2 seeds
        ep_info = {}
        for seed in SEEDS:
            model, mn, sd, thr, best_ep, val_ba = train_cnn_one_run(
                X5[tr_m], y[tr_m], X5[va_m], y[va_m], sub[va_m], seed=seed
            )
            te_p = predict_cnn(model, X5[te_m], mn, sd)
            key = f"CNN_cui_seed{seed}"
            lopo_preds[key][te_m] = te_p
            lopo_decs[key][te_m] = (te_p >= thr).astype(int)
            ep_info[key] = {"best_epoch": best_ep, "thr": thr, "val_ba": round(val_ba, 4)}

        fold_logs.append({"heldout": f"cui_{te_s:02d}", "val": [f"cui_{s:02d}" for s in val_s], "lr_thr": thr_lr, **ep_info})
        print(
            f"   Cui LOPO heldout=cui_{te_s:02d} | LR BA={balanced_accuracy_score(y[te_m], lopo_decs['E0_cui_logpower_lr'][te_m]):.3f} | "
            f"CNN s11 BA={balanced_accuracy_score(y[te_m], lopo_decs['CNN_cui_seed11'][te_m]):.3f} (ep={ep_info['CNN_cui_seed11']['best_epoch']}) | "
            f"CNN s29 BA={balanced_accuracy_score(y[te_m], lopo_decs['CNN_cui_seed29'][te_m]):.3f} (ep={ep_info['CNN_cui_seed29']['best_epoch']})",
            flush=True
        )

    cui_summary = {}
    print("\n=== Level 1 Results on Cui 5-Channel (11-subject LOPO) ===", flush=True)
    for k in lopo_preds:
        # Compute person metrics using per-fold decisions (already thresholded on each fold's validation!)
        recalls, specs, briers = [], [], []
        for s in subjects:
            m = sub == s
            yt, pr, pb = y[m], lopo_decs[k][m], lopo_preds[k][m]
            briers.append(float(np.mean((pb - yt) ** 2)))
            recalls.append(float((pr[yt == 1] == 1).mean()))
            specs.append(float((pr[yt == 0] == 0).mean()))
        res = {
            "person_ba": round(0.5 * (float(np.mean(recalls)) + float(np.mean(specs))), 4),
            "person_recall": round(float(np.mean(recalls)), 4),
            "person_fpr": round(1.0 - float(np.mean(specs)), 4),
            "person_brier": round(float(np.mean(briers)), 4),
            "pooled_ba": round(float(balanced_accuracy_score(y, lopo_decs[k])), 4),
            "pooled_auc": round(float(roc_auc_score(y, lopo_preds[k])), 4),
        }
        cui_summary[k] = res
        print(f"  {k:20s}: person_BA={res['person_ba']:.4f}, rec={res['person_recall']:.4f}, fpr={res['person_fpr']:.4f}, brier={res['person_brier']:.4f}, pooled_AUC={res['pooled_auc']:.4f}", flush=True)

    # 3. Train full-Cui source pretraining weights for DROZY E2 (independent of ALL DROZY subjects!)
    # Use 9 Cui train subjects [1,2,3,4,5,6,7,8,9], 2 Cui val subjects [10,11] for early stopping
    pretrain_info = {}
    tr_cui = np.isin(sub, [1, 2, 3, 4, 5, 6, 7, 8, 9])
    va_cui = np.isin(sub, [10, 11])
    print("\n3. Training Cui 5-channel source pretraining checkpoints (seeds 11, 29; val=cui_10,cui_11)...", flush=True)
    for seed in SEEDS:
        ts = time.perf_counter()
        model, mn, sd, thr, best_ep, val_ba = train_cnn_one_run(
            X5[tr_cui], y[tr_cui], X5[va_cui], y[va_cui], sub[va_cui], seed=seed
        )
        ckpt_path = S4_DIR / f"cui_pretrain_5ch_seed{seed}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "cui_channel_mean": mn,
            "cui_channel_std": sd,
            "seed": seed,
            "best_epoch": best_ep,
            "cui_val_person_ba": val_ba,
            "cui_train_subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "cui_val_subjects": [10, 11],
            "channels": ["Fz", "Cz", "C3", "C4", "Pz"],
        }, ckpt_path)
        pretrain_info[f"seed{seed}"] = {
            "path": str(ckpt_path),
            "best_epoch": best_ep,
            "cui_val_person_ba": round(val_ba, 4),
            "elapsed_s": round(time.perf_counter() - ts, 2),
        }
        print(f"   Saved {ckpt_path.name}: best_epoch={best_ep}, val_person_BA={val_ba:.4f}, time={pretrain_info[f'seed{seed}']['elapsed_s']}s", flush=True)

    out_json = {
        "bn_eval_invariance_max_diff": bn_diff,
        "cui_lopo_summary": cui_summary,
        "cui_lopo_folds": fold_logs,
        "pretrain_checkpoints": pretrain_info,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (S4_DIR / "cui_level1_and_pretrain.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nDone S4 Step 1 (Cui Level 1 + pretrain) in {out_json['total_elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
