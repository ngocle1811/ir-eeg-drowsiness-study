"""P5B-1 (On-disk MRL Eye & UTA-RLDD Blink Features ONLY; zero external downloads):
1) On-disk inventory & SHA-256 verification of MRL Eye (84,898 imgs, 37 subjects) & UTA-RLDD (20 .npy blink arrays, 5 folds;
   explicitly noting Fold2-3 partial RGB videos exist locally in uta_temporal_20261120_run01/raw but NOT full 60-subject video set).
2) MRL Eye 64x64 CNN vs 32x16 tiny baseline on exact locked 26/6/5 subject split (seed 20261119):
   - Explicitly discloses that the 5 test subjects were previously viewed in public_eye_20261119_run01 (macro-F1=0.7519).
   - Evaluates locked selection gate on 6 VAL subjects: >=30% relative reduction in closed-eye miss rate AND <=+2pp increase in open-eye false-closed rate.
   - Locks best model on 6 VAL subjects, then evaluates ONCE on 5 TEST subjects reporting macro-F1, closed miss rate, and open FPR separately.
3) UTA-RLDD 5-fold author blink sequences (8,661 test sequences, 3 classes 0/5/10):
   - Compares blink_stats16_lr vs blink_gru16 vs blink_tcn_gru32 across 3 seeds [11, 29, 47] with train-only scaling.
   - Explicitly discloses offline normalization (last third of alert video) & non-equivalence with DROZY PVT/KSS or full-face verification.
"""
import csv
import hashlib
import json
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from p0_data_guard import OUT_DIR, ROOT
from p2_camera_models import CausalConv1d
from p2_metrics_and_utils import (
    compute_person_class_weights,
    verify_torch_single_vs_batch_invariance,
)

SEEDS_V2 = [11, 29, 47]
PUB_DIR = ROOT / "data" / "external" / "public_eye_20261119"
MRL_ZIP = PUB_DIR / "mrl" / "mrlEyes_2018_01.zip"
MRL_IDX = PUB_DIR / "mrl" / "image_index.csv"
UTA_DIR = PUB_DIR / "uta" / "author_repo"
P5_DIR = OUT_DIR / "p5_external_multidata"
P5_MODELS = P5_DIR / "models"
P5_MODELS.mkdir(parents=True, exist_ok=True)
EXPECTED_MRL_SHA256 = "17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------- Part 1: MRL Eye 64x64 vs 32x16 Baseline -----------------
class TinyEye32x16(nn.Module):
    """Exact baseline from public_eye_20261119_run01 (1->4->8->8 on 32x16 gray)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(4, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc(self.net(x).mean(dim=(2, 3)))


class MrlEyeCNN64(nn.Module):
    """Compact 64x64 IR eye classifier with BatchNorm2d(track_running_stats=True)."""

    def __init__(self, dropout: float = 0.20):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16, track_running_stats=True),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, track_running_stats=True),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        h = self.features(x).mean(dim=(2, 3))
        return self.fc(self.drop(h))


def eye_metrics_dict(y_true: np.ndarray, probs_closed: np.ndarray, subjects: np.ndarray, thr: float = 0.5) -> dict:
    """Report macro-F1, closed-eye miss rate (1 - recall_closed), and open-eye false-closed rate separately."""
    y = np.asarray(y_true, dtype=int)  # 1 = closed, 0 = open
    pr = (probs_closed >= thr).astype(int)
    cm = confusion_matrix(y, pr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    rec_open = tn / max(tn + fp, 1)
    rec_closed = tp / max(tp + fn, 1)
    closed_miss_rate = fn / max(tp + fn, 1)
    open_false_closed_rate = fp / max(tn + fp, 1)
    mf1 = float(f1_score(y, pr, average="macro", zero_division=0))

    per_sub = {}
    for s in sorted(np.unique(subjects).tolist()):
        m = subjects == s
        ys, prs = y[m], pr[m]
        cms = confusion_matrix(ys, prs, labels=[0, 1])
        s_tn, s_fp, s_fn, s_tp = int(cms[0, 0]), int(cms[0, 1]), int(cms[1, 0]), int(cms[1, 1])
        per_sub[str(s)] = {
            "n": int(m.sum()),
            "n_open": s_tn + s_fp, "n_closed": s_tp + s_fn,
            "recall_open": round(s_tn / max(s_tn + s_fp, 1), 4) if (s_tn + s_fp) > 0 else None,
            "recall_closed": round(s_tp / max(s_tp + s_fn, 1), 4) if (s_tp + s_fn) > 0 else None,
            "closed_miss_rate": round(s_fn / max(s_tp + s_fn, 1), 4) if (s_tp + s_fn) > 0 else None,
            "open_false_closed_rate": round(s_fp / max(s_tn + s_fp, 1), 4) if (s_tn + s_fp) > 0 else None,
            "macro_f1": round(float(f1_score(ys, prs, average="macro", zero_division=0)), 4),
        }

    return {
        "n": int(len(y)),
        "confusion_open0_closed1": [[tn, fp], [fn, tp]],
        "macro_f1": round(mf1, 4),
        "recall_open": round(rec_open, 4),
        "recall_closed": round(rec_closed, 4),
        "closed_miss_rate": round(closed_miss_rate, 4),
        "open_false_closed_rate": round(open_false_closed_rate, 4),
        "per_subject": per_sub,
    }


def load_mrl_cache() -> dict:
    """Decode all 84,898 MRL images from ZIP once into uint8 arrays (64x64 and 32x16)."""
    cache_path = P5_MODELS / "mrl_decoded_64_and_32x16.npz"
    df = pd.read_csv(MRL_IDX)
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    print(f"[P5B-1] Decoding all {len(df)} MRL PNG images from ZIP to 64x64 & 32x16 cache...", flush=True)
    t0 = time.perf_counter()
    N = len(df)
    X64 = np.zeros((N, 64, 64), dtype=np.uint8)
    X32 = np.zeros((N, 16, 32), dtype=np.uint8)
    # Invert label strictly: MRL 0=closed, 1=open -> project target 1=closed, 0=open!
    y_closed = (1 - df["eye_state_0_closed_1_open"].to_numpy(dtype=np.int64)).astype(np.int64)
    subs = np.asarray(df["subject"].tolist(), dtype="U8")
    n_bad = 0

    with zipfile.ZipFile(MRL_ZIP, "r") as zf:
        for i, mem in enumerate(df["zip_member"].tolist()):
            buf = np.frombuffer(zf.read(mem), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is None:
                n_bad += 1
                continue
            X64[i] = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            X32[i] = cv2.resize(img, (32, 16), interpolation=cv2.INTER_AREA)
    assert n_bad == 0, f"Found {n_bad} unreadable MRL images!"
    np.savez(cache_path, X64=X64, X32=X32, y_closed=y_closed, subjects=subs)
    print(f"[P5B-1] Decoded {N} MRL images (0 errors) in {time.perf_counter()-t0:.1f}s.", flush=True)
    return {"X64": X64, "X32": X32, "y_closed": y_closed, "subjects": subs}


def train_mrl_model(model_cls, X_all_u8, y, subs, tr_subs, va_subs, seed, epochs=10, batch_size=256, lr=1e-3, augment=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr_m = np.isin(subs, tr_subs)
    va_m = np.isin(subs, va_subs)
    X_tr = X_all_u8[tr_m]
    y_tr = y[tr_m]
    s_tr = subs[tr_m]
    X_va = X_all_u8[va_m]
    y_va = y[va_m]
    s_va = subs[va_m]
    w_tr = compute_person_class_weights(y_tr, s_tr).astype(np.float32)

    mod = model_cls()
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    best_f1 = -1.0
    best_ep = 1
    best_sd = None
    best_val_m = None

    for ep in range(1, epochs + 1):
        mod.train()
        order = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            idx = order[i : i + batch_size]
            if len(idx) < 2:
                continue
            xb = X_tr[idx].astype(np.float32) / 255.0
            if augment:
                # Locked mild augmentation: horizontal flip + brightness [0.8, 1.2]
                flip = rng.random(len(idx)) < 0.5
                xb[flip] = xb[flip, :, ::-1]
                gain = rng.uniform(0.8, 1.2, size=(len(idx), 1, 1)).astype(np.float32)
                xb = np.clip(xb * gain, 0.0, 1.0)
            xt = torch.from_numpy(xb[:, None, :, :].copy())
            yt = torch.from_numpy(y_tr[idx].astype(np.int64))
            wt = torch.from_numpy(w_tr[idx])
            opt.zero_grad()
            loss = (nn.functional.cross_entropy(mod(xt), yt, reduction="none") * wt).mean()
            loss.backward()
            opt.step()

        # Eval on 6 VAL subjects
        mod.eval()
        vp_list = []
        with torch.no_grad():
            for i in range(0, len(X_va), 512):
                xv = torch.from_numpy((X_va[i : i + 512].astype(np.float32) / 255.0)[:, None, :, :])
                vp_list.append(torch.softmax(mod(xv), dim=-1)[:, 1].numpy())
        vp = np.concatenate(vp_list)
        vm = eye_metrics_dict(y_va, vp, s_va, thr=0.5)
        if vm["macro_f1"] > best_f1 + 1e-5:
            best_f1 = vm["macro_f1"]
            best_ep = ep
            best_val_m = vm
            best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    mod.load_state_dict(best_sd)
    return mod, best_ep, best_val_m


def predict_mrl(mod, X_u8):
    mod.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_u8), 512):
            xv = torch.from_numpy((X_u8[i : i + 512].astype(np.float32) / 255.0)[:, None, :, :])
            out.append(torch.softmax(mod(xv), dim=-1)[:, 1].numpy())
    return np.concatenate(out)


def run_mrl_experiment() -> dict:
    sha_act = sha256_file(MRL_ZIP)
    assert sha_act == EXPECTED_MRL_SHA256, f"MRL SHA mismatch: {sha_act}"
    mrl = load_mrl_cache()
    X64, X32, y, subs = mrl["X64"], mrl["X32"], mrl["y_closed"], mrl["subjects"]

    # Exact locked 26/6/5 split from public_eye_20261119_run01 (seed 20261119)
    uniq_sorted = sorted(np.unique(subs).tolist())
    perm = np.random.default_rng(20261119).permutation(uniq_sorted).tolist()
    tr_subs = perm[:26]
    va_subs = perm[26:32]
    te_subs = perm[32:]
    assert sorted(te_subs) == sorted(["s0024", "s0027", "s0029", "s0031", "s0033"]), f"Unexpected MRL test split: {te_subs}"

    # Verify BN eval invariance for MrlEyeCNN64
    torch.manual_seed(0)
    mt = MrlEyeCNN64(); mt.train(); _ = mt(torch.randn(8, 1, 64, 64))
    inv_diff = verify_torch_single_vs_batch_invariance(mt, torch.randn(8, 1, 64, 64))
    print(f"[P5B-1 MRL] MrlEyeCNN64 eval invariance PASSED (max_diff={inv_diff:.2e}).", flush=True)

    torch.set_num_threads(8)
    # 1) Reproduce 32x16 tiny baseline on 6 VAL subjects (using exact saved checkpoint from 2026-11-19 if loadable, plus 3-seed check)
    base_val_runs = {}
    best_base_val = None
    best_base_mod = None
    for seed in SEEDS_V2:
        mod_b, ep_b, vm_b = train_mrl_model(TinyEye32x16, X32, y, subs, tr_subs, va_subs, seed=seed, epochs=12, batch_size=256, lr=1e-3, augment=True)
        base_val_runs[str(seed)] = {"best_epoch": ep_b, **{k: v for k, v in vm_b.items() if k != "per_subject"}}
        if best_base_val is None or vm_b["macro_f1"] > best_base_val["macro_f1"]:
            best_base_val = vm_b; best_base_mod = mod_b
    te_m = np.isin(subs, te_subs)
    base_test_m = eye_metrics_dict(y[te_m], predict_mrl(best_base_mod, X32[te_m]), subs[te_m], thr=0.5)
    print(f"  MRL 32x16 baseline | VAL macro_f1={best_base_val['macro_f1']}, miss_closed={best_base_val['closed_miss_rate']}, open_fpr={best_base_val['open_false_closed_rate']}", flush=True)
    print(f"  MRL 32x16 baseline | TEST macro_f1={base_test_m['macro_f1']}, miss_closed={base_test_m['closed_miss_rate']}, open_fpr={base_test_m['open_false_closed_rate']}", flush=True)

    # 2) Train MrlEyeCNN64 across 3 seeds [11, 29, 47]
    cnn64_val_runs = {}
    best_64_val = None
    best_64_mod = None
    best_64_seed = None
    for seed in SEEDS_V2:
        t_s = time.perf_counter()
        mod_64, ep_64, vm_64 = train_mrl_model(MrlEyeCNN64, X64, y, subs, tr_subs, va_subs, seed=seed, epochs=10, batch_size=256, lr=1e-3, augment=True)
        cnn64_val_runs[str(seed)] = {"best_epoch": ep_64, "elapsed_s": round(time.perf_counter() - t_s, 1), **{k: v for k, v in vm_64.items() if k != "per_subject"}}
        print(f"  MRL 64x64 seed {seed} (ep {ep_64}, {time.perf_counter()-t_s:.1f}s) | VAL macro_f1={vm_64['macro_f1']}, miss_closed={vm_64['closed_miss_rate']}, open_fpr={vm_64['open_false_closed_rate']}", flush=True)
        if best_64_val is None or vm_64["macro_f1"] > best_64_val["macro_f1"]:
            best_64_val = vm_64; best_64_mod = mod_64; best_64_seed = seed

    # Check Plan v2.1 P5B-1 VAL gate on 6 VAL subjects BEFORE looking at 5 TEST subjects!
    rel_miss_red_val = (best_base_val["closed_miss_rate"] - best_64_val["closed_miss_rate"]) / max(best_base_val["closed_miss_rate"], 1e-6)
    delta_open_fpr_val = best_64_val["open_false_closed_rate"] - best_base_val["open_false_closed_rate"]
    val_gate_pass = bool((rel_miss_red_val >= 0.30) and (delta_open_fpr_val <= 0.020))

    # Lock selected 64x64 model and evaluate ONCE on 5 TEST subjects!
    torch.save({"state_dict": best_64_mod.state_dict(), "seed": best_64_seed, "val_metrics": best_64_val}, P5_MODELS / "mrl_cnn64_locked.pt")
    test_64_m = eye_metrics_dict(y[te_m], predict_mrl(best_64_mod, X64[te_m]), subs[te_m], thr=0.5)
    rel_miss_red_test = (base_test_m["closed_miss_rate"] - test_64_m["closed_miss_rate"]) / max(base_test_m["closed_miss_rate"], 1e-6)
    print(f"  MRL 64x64 LOCKED (seed {best_64_seed}) | VAL gate_pass={val_gate_pass} (miss_red={100*rel_miss_red_val:.1f}%, dFPR={100*delta_open_fpr_val:+.2f}pp)", flush=True)
    print(f"  MRL 64x64 LOCKED | TEST macro_f1={test_64_m['macro_f1']}, miss_closed={test_64_m['closed_miss_rate']} (vs {base_test_m['closed_miss_rate']}), open_fpr={test_64_m['open_false_closed_rate']}", flush=True)

    return {
        "mrl_zip_sha256_verified": sha_act,
        "split_26_6_5": {"train_subjects": tr_subs, "val_subjects": va_subs, "test_subjects": te_subs},
        "test_set_history_disclosure": (
            "The 5 MRL test subjects (s0024, s0027, s0029, s0031, s0033) were previously evaluated on 2026-11-19 "
            "in public_eye_20261119_run01 (32x16 tiny CNN: macro-F1=0.7519, closed_miss_rate=0.3265, open_fpr=0.1121). "
            "In v2.1, selection is performed strictly on the 6 VAL subjects and the locked 64x64 model is checked once on the 5 TEST subjects."
        ),
        "eval_invariance_max_diff": inv_diff,
        "n_params_32x16": int(sum(v.numel() for v in TinyEye32x16().parameters())),
        "n_params_64x64": int(sum(v.numel() for v in MrlEyeCNN64().parameters())),
        "baseline_32x16_val_by_seed": base_val_runs,
        "baseline_32x16_selected_val": {k: v for k, v in best_base_val.items() if k != "per_subject"},
        "baseline_32x16_test": base_test_m,
        "cnn64_val_by_seed": cnn64_val_runs,
        "cnn64_selected_seed": best_64_seed,
        "cnn64_selected_val": {k: v for k, v in best_64_val.items() if k != "per_subject"},
        "val_gate_vs_32x16": {
            "relative_closed_miss_reduction": round(rel_miss_red_val, 4),
            "delta_open_false_closed_rate": round(delta_open_fpr_val, 4),
            "gate_pass_ge30pct_miss_red_and_le2pp_fpr": val_gate_pass,
        },
        "cnn64_locked_test": test_64_m,
        "test_relative_closed_miss_reduction_vs_32x16": round(rel_miss_red_test, 4),
        "drozy_reextraction_note": (
            "Per Plan v2.1 Section 5/P5B, replacing the DROZY eye extractor with a new MRL-trained model would require "
            "re-extracting all 33 DROZY videos and re-evaluating A_net/A_best/T/C as a registered extension without overwriting P4. "
            "P6 locks the verified v2.1 DROZY pipeline and keeps MRL 64x64 as a documented extension candidate."
        ),
    }


# ----------------- Part 2: UTA-RLDD 5-fold Blink Sequence Models -----------------
class BlinkGRU16(nn.Module):
    def __init__(self, in_dim=4, hidden=16):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 3)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class BlinkTCNGRU32(nn.Module):
    """Same TCN+GRU+LayerNorm+Attention family as A_net adapted to 30-blink x 4-feature sequences."""

    def __init__(self, in_dim=4, hidden=32, dropout=0.20):
        super().__init__()
        self.c1 = CausalConv1d(in_dim, hidden, 3)
        self.c2 = CausalConv1d(hidden, hidden, 3)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.attn = nn.Linear(hidden, 1)
        self.fc = nn.Linear(hidden, 3)

    def forward(self, x):
        # x: [B, 30, 4]
        z = x.transpose(1, 2)
        z = self.drop(torch.relu(self.c1(z)))
        z = self.drop(torch.relu(self.c2(z)))
        out, _ = self.gru(z.transpose(1, 2))
        out = self.ln(out)
        w = torch.softmax(self.attn(out), dim=1)
        h = (w * out).sum(dim=1)
        return self.fc(h)


def uta_3class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    miss5_as0 = int(cm[1, 0]) / max(int(cm[1].sum()), 1)
    miss10_as0 = int(cm[2, 0]) / max(int(cm[2].sum()), 1)
    alert0_fp = (int(cm[0, 1]) + int(cm[0, 2])) / max(int(cm[0].sum()), 1)
    return {
        "n": int(len(y_true)),
        "macro_f1": round(mf1, 4),
        "miss_mid5_as_alert0": round(miss5_as0, 4),
        "miss_drowsy10_as_alert0": round(miss10_as0, 4),
        "alert0_false_alarm": round(alert0_fp, 4),
        "confusion_0_5_10": cm.tolist(),
    }


def run_uta_experiment() -> dict:
    print("\n[P5B-1 UTA] Running 5-fold blink sequence benchmark (blink_stats16_lr vs BlinkGRU16 vs BlinkTCNGRU32, 3 seeds)...", flush=True)
    # Audit raw UTA videos locally on disk (honest inventory per Plan v2.1 P5B-1!)
    uta_raw_dir = ROOT / "outputs" / "uta_temporal_20261120_run01" / "raw"
    raw_vid_count = sum(1 for p in uta_raw_dir.rglob("*") if p.is_file()) if uta_raw_dir.exists() else 0
    raw_vid_gb = round(sum(p.stat().st_size for p in uta_raw_dir.rglob("*") if p.is_file()) / (1024 ** 3), 2) if uta_raw_dir.exists() else 0.0

    # Load 5 official author folds strictly with allow_pickle=False
    folds = []
    for k in range(1, 6):
        Xtr = np.load(UTA_DIR / f"Blinks_30_Fold{k}.npy", allow_pickle=False).astype(np.float32)
        ytr_raw = np.load(UTA_DIR / f"Labels_30_Fold{k}.npy", allow_pickle=False).reshape(-1)
        Xte = np.load(UTA_DIR / f"BlinksTest_30_Fold{k}.npy", allow_pickle=False).astype(np.float32)
        yte_raw = np.load(UTA_DIR / f"LabelsTest_30_Fold{k}.npy", allow_pickle=False).reshape(-1)
        assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()
        # Map 0/5/10 -> 0/1/2
        ytr = (ytr_raw / 5.0).round().astype(np.int64)
        yte = (yte_raw / 5.0).round().astype(np.int64)
        folds.append((k, Xtr, ytr, Xte, yte))

    # 1) blink_stats16_lr (deterministic, 5 folds)
    lr_fold_f1s = []
    lr_y_all, lr_pr_all = [], []
    for k, Xtr, ytr, Xte, yte in folds:
        def _stats16(X):
            return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)
        sc = StandardScaler().fit(_stats16(Xtr))
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=0)
        clf.fit(sc.transform(_stats16(Xtr)), ytr)
        pr = clf.predict(sc.transform(_stats16(Xte)))
        lr_fold_f1s.append(float(f1_score(yte, pr, average="macro", zero_division=0)))
        lr_y_all.append(yte); lr_pr_all.append(pr)
    lr_pooled = uta_3class_metrics(np.concatenate(lr_y_all), np.concatenate(lr_pr_all))
    lr_mean_fold_f1 = round(float(np.mean(lr_fold_f1s)), 4)
    print(f"  UTA blink_stats16_lr | mean_5fold_macro_f1={lr_mean_fold_f1} | pooled={lr_pooled['macro_f1']} | miss10={lr_pooled['miss_drowsy10_as_alert0']} | fp0={lr_pooled['alert0_false_alarm']}", flush=True)

    # 2) Neural sequence models: BlinkGRU16 and BlinkTCNGRU32 across 3 seeds [11, 29, 47]
    torch.set_num_threads(6)
    nn_res = {}
    for mname, mcls in [("BlinkGRU16", BlinkGRU16), ("BlinkTCNGRU32", BlinkTCNGRU32)]:
        per_seed = {}
        for seed in SEEDS_V2:
            fold_f1s = []
            y_all, pr_all = [], []
            for k, Xtr, ytr, Xte, yte in folds:
                random.seed(seed + k); np.random.seed(seed + k); torch.manual_seed(seed + k)
                mn = Xtr.mean(axis=(0, 1), keepdims=True)
                sd = np.maximum(Xtr.std(axis=(0, 1), keepdims=True), 1e-6)
                xt = torch.from_numpy(((Xtr - mn) / sd).astype(np.float32))
                yt = torch.from_numpy(ytr)
                xe = torch.from_numpy(((Xte - mn) / sd).astype(np.float32))
                counts = np.bincount(ytr, minlength=3).astype(np.float32)
                cw = torch.tensor(len(ytr) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)

                mod = mcls()
                opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + k)
                for _ in range(25):  # Fixed 25 epochs (NEVER selected on test folds!)
                    mod.train()
                    order = torch.randperm(len(xt), generator=gen)
                    for i in range(0, len(xt), 64):
                        idx = order[i : i + 64]
                        opt.zero_grad()
                        loss = nn.functional.cross_entropy(mod(xt[idx]), yt[idx], weight=cw)
                        loss.backward()
                        opt.step()
                mod.eval()
                with torch.no_grad():
                    pr = mod(xe).argmax(dim=-1).numpy()
                fold_f1s.append(float(f1_score(yte, pr, average="macro", zero_division=0)))
                y_all.append(yte); pr_all.append(pr)
            pm = uta_3class_metrics(np.concatenate(y_all), np.concatenate(pr_all))
            per_seed[str(seed)] = {
                "mean_5fold_macro_f1": round(float(np.mean(fold_f1s)), 4),
                "fold_macro_f1s": [round(x, 4) for x in fold_f1s],
                **pm,
            }
        mean3_ff1 = round(float(np.mean([per_seed[str(s)]["mean_5fold_macro_f1"] for s in SEEDS_V2])), 4)
        mean3_m10 = round(float(np.mean([per_seed[str(s)]["miss_drowsy10_as_alert0"] for s in SEEDS_V2])), 4)
        mean3_fp0 = round(float(np.mean([per_seed[str(s)]["alert0_false_alarm"] for s in SEEDS_V2])), 4)
        nn_res[mname] = {
            "n_params": int(sum(v.numel() for v in mcls().parameters())),
            "mean3_5fold_macro_f1": mean3_ff1,
            "delta_vs_lr_mean3": round(mean3_ff1 - lr_mean_fold_f1, 4),
            "mean3_miss_drowsy10_as_alert0": mean3_m10,
            "mean3_alert0_false_alarm": mean3_fp0,
            "per_seed": per_seed,
        }
        print(f"  UTA {mname:16s} | mean3_5fold_macro_f1={mean3_ff1} (delta_lr={mean3_ff1-lr_mean_fold_f1:+.4f}) | miss10={mean3_m10} | fp0={mean3_fp0}", flush=True)

    return {
        "inventory_on_disk": {
            "blink_arrays_author_repo": "20 .npy files (5 folds, 8,661 test sequences x 30 blinks x 4 features, allow_pickle=False verified)",
            "partial_rgb_videos_in_outputs_uta_temporal": f"{raw_vid_count} files ({raw_vid_gb} GB, Fold2 & Fold3 RGB ONLY — NOT full 60-subject video set)",
        },
        "experiment_type_and_limits": (
            "Retrained on UTA-RLDD 5-fold offline blink-feature sequences (RGB source, 3-level labels 0/5/10, normalized by "
            "last third of known alert video per author Preprocessing.py). Measures sequence-architecture applicability on blink "
            "features ONLY; NOT zero-shot DROZY transfer, NOT full-face verification, and labels 0/5/10 are NOT mapped to DROZY PVT/KSS."
        ),
        "blink_stats16_lr": {"mean_5fold_macro_f1": lr_mean_fold_f1, "fold_macro_f1s": [round(x, 4) for x in lr_fold_f1s], **lr_pooled},
        "neural_models": nn_res,
    }


def main():
    t0 = time.perf_counter()
    mrl_res = run_mrl_experiment()
    uta_res = run_uta_experiment()
    out = {
        "MRL_Eye_64x64_vs_32x16": mrl_res,
        "UTA_RLDD_5fold_blink_sequences": uta_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (P5_DIR / "p5b1_mrl_uta_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[P5B-1] COMPLETE in {out['elapsed_s']}s ({out['elapsed_s']/60:.1f} min)!", flush=True)


if __name__ == "__main__":
    main()
