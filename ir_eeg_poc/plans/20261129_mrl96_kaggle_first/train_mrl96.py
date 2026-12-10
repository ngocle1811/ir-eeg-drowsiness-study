"""Shared PC + Kaggle GPU training & verification module for MRL Eye 96x96 (F2 / Plan 2026-11-29).
Supports:
- Direct download of official mrlEyes_2018_01.zip into /kaggle/tmp/ with retry + strict SHA-256 verification
  (no permanent Kaggle Dataset copy required), OR reading local PC ZIP via --zip-path.
- Row-by-row filename metadata parsing, raw-byte + decoded-pixel deduplication, full exclusion of
  label-conflicting groups, and HARD exclusion of the 5 TEST subjects on Kaggle.
- Models: MrlEyeCNN64v3 (64x64) and ResNet18IR96 (96x96, 1-ch IR, 128-dim periocular embedding).
- Smoke test (50 batches, verifies actual weight update + eval BN invariance + stop-resume checkpointing).
- Atomic checkpoint save/resume (model, optimizer, scheduler, AMP scaler, Python/NumPy/Torch/CUDA RNGs, epoch, history).
- Post-selection temperature scaling strictly on VAL, per-subject and glasses/reflection/light/sensor audits.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision
    import torchvision.models as tvm
    HAS_TV = True
except Exception:
    torchvision = None
    tvm = None
    HAS_TV = False

MRL_OFFICIAL_URL = "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
EXPECTED_MRL_SHA256 = "17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc"
MRL_CITATION = (
    'Radovan Fusek, "Pupil Localization Using Geodesic Distance", '
    "Advances in Visual Computing (ISVC 2018), MRL Eye Dataset (VSB-TUO)."
)

# Locked 26 / 6 / 5 subject split (seed 20261119 — identical to mrl_split.json & v2.1)
LOCKED_SPLIT = {
    "train": [
        "s0015", "s0032", "s0009", "s0034", "s0028", "s0026", "s0022", "s0021",
        "s0006", "s0020", "s0003", "s0005", "s0016", "s0008", "s0036", "s0007",
        "s0018", "s0010", "s0023", "s0030", "s0017", "s0012", "s0011", "s0019",
        "s0014", "s0025",
    ],
    "validation": ["s0004", "s0001", "s0035", "s0037", "s0013", "s0002"],
    "test": ["s0031", "s0033", "s0029", "s0027", "s0024"],
}

FNAME_RE = re.compile(r"^(s\d{4})_(\d+)_(\d)_(\d)_(\d)_(\d)_(\d)_(\d{2})\.png$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def download_mrl_zip_with_verify(dst_zip: Path, url: str = MRL_OFFICIAL_URL,
                                 expected_sha256: str = EXPECTED_MRL_SHA256,
                                 max_retries: int = 5) -> Path:
    """Download official MRL ZIP into temporary storage (e.g. /kaggle/tmp/) with resume + SHA-256 verification."""
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    if dst_zip.exists():
        print(f"[DATA] Found existing ZIP {dst_zip}, verifying SHA-256...", flush=True)
        if sha256_file(dst_zip) == expected_sha256:
            print("[DATA] Existing ZIP SHA-256 VERIFIED.", flush=True)
            return dst_zip
        print("[DATA] Existing ZIP SHA-256 mismatch -> re-downloading cleanly.", flush=True)
        dst_zip.unlink()

    part_path = dst_zip.with_suffix(".zip.part")
    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 MRL-Research-Loader"})
            if existing_bytes > 0:
                req.add_header("Range", f"bytes={existing_bytes}-")
            t0 = time.perf_counter()
            print(f"[DATA] Attempt {attempt}/{max_retries}: downloading {url} (resume_from={existing_bytes} B)...", flush=True)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                if mode == "wb":
                    existing_bytes = 0
                total = resp.headers.get("Content-Length")
                total_bytes = existing_bytes + int(total) if total else None
                downloaded = existing_bytes
                last_log = time.perf_counter()
                with part_path.open(mode) as out_f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if time.perf_counter() - last_log > 10.0:
                            pct = f" ({100.0 * downloaded / total_bytes:.1f}%)" if total_bytes else ""
                            print(f"  downloaded {downloaded / (1024**2):.1f} MB{pct}...", flush=True)
                            last_log = time.perf_counter()
            actual_sha = sha256_file(part_path)
            if actual_sha != expected_sha256:
                part_path.unlink(missing_ok=True)
                raise ValueError(f"Downloaded ZIP SHA-256 mismatch: {actual_sha} != {expected_sha256}")
            os.replace(part_path, dst_zip)
            print(f"[DATA] Download & SHA-256 VERIFIED in {time.perf_counter() - t0:.1f}s -> {dst_zip}", flush=True)
            print(f"[CITATION] {MRL_CITATION}", flush=True)
            return dst_zip
        except Exception as exc:
            print(f"[DATA] Download attempt {attempt} failed: {exc}", flush=True)
            if attempt == max_retries:
                raise RuntimeError(f"Failed to download verified MRL ZIP after {max_retries} attempts: {exc}") from exc
            time.sleep(3 * attempt)
    raise RuntimeError("Unreachable")


def parse_mrl_member(zip_member: str) -> dict | None:
    m = FNAME_RE.match(Path(zip_member).name)
    if not m:
        return None
    sub, img_id, gender, glasses, eye_raw, refl, light, sensor = m.groups()
    eye_raw_i = int(eye_raw)
    return {
        "zip_member": zip_member,
        "subject": sub,
        "image_id": img_id,
        "gender": int(gender),
        "glasses": int(glasses),
        "eye_state_0_closed_1_open": eye_raw_i,
        "y_closed": 1 - eye_raw_i,  # 1 = closed, 0 = open
        "reflection": int(refl),
        "light": int(light),
        "sensor": sensor,
    }


def load_clean_mrl_dev_from_zip(zip_path: Path, exclude_test: bool = True) -> dict:
    """Decode MRL ZIP cleanly, run BOTH raw-byte and decoded-pixel deduplication across all subjects,
    remove ALL images in label-conflicting duplicate groups, keep 1 deterministic representative for
    same-label duplicates, and HARD-EXCLUDE the 5 TEST subjects when exclude_test=True.
    Builds 96x96 and 64x64 uint8 grayscale arrays independently from original source PNGs via cv2.INTER_AREA.
    """
    t0 = time.perf_counter()
    zip_sha = sha256_file(zip_path)
    assert zip_sha == EXPECTED_MRL_SHA256, f"MRL ZIP SHA-256 mismatch: {zip_sha}"

    sub_to_split = {}
    for sp_name, slist in LOCKED_SPLIT.items():
        for s in slist:
            sub_to_split[s] = sp_name

    # Pass 1: Read all PNG metadata + hashes (across all 37 subjects to guarantee zero cross-split leakage!)
    records = []
    byte_groups = defaultdict(list)
    pixel_groups = defaultdict(list)
    corrupt = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        png_infos = sorted([info for info in zf.infolist() if info.filename.lower().endswith(".png")], key=lambda x: x.filename)
        for info in png_infos:
            rec = parse_mrl_member(info.filename)
            if rec is None:
                continue
            raw = zf.read(info)
            byte_md5 = hashlib.md5(raw).hexdigest()
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                corrupt += 1
                continue
            h, w = img.shape[:2]
            pix_md5 = hashlib.md5(f"{h}x{w}:".encode() + img.tobytes()).hexdigest()
            rec["orig_h"], rec["orig_w"] = int(h), int(w)
            rec["split"] = sub_to_split[rec["subject"]]
            rec_id = len(records)
            records.append(rec)
            byte_groups[byte_md5].append(rec_id)
            pixel_groups[pix_md5].append(rec_id)

    assert corrupt == 0, f"Found {corrupt} unreadable MRL PNGs!"

    # Union-Find over byte_md5 and pixel_md5
    parent = list(range(len(records)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for g in list(byte_groups.values()) + list(pixel_groups.values()):
        if len(g) > 1:
            for j in g[1:]:
                union(g[0], j)

    eq_groups = defaultdict(list)
    for i in range(len(records)):
        eq_groups[find(i)].append(i)

    excluded = set()
    conflict_groups = 0
    same_label_groups = 0
    for members in eq_groups.values():
        if len(members) <= 1:
            continue
        subs_in = {records[i]["subject"] for i in members}
        splits_in = {records[i]["split"] for i in members}
        if len(subs_in) > 1 or len(splits_in) > 1:
            raise RuntimeError(f"Cross-subject or cross-split duplicate detected: {subs_in} / {splits_in}")
        lbls_in = {records[i]["y_closed"] for i in members}
        if len(lbls_in) > 1:
            conflict_groups += 1
            excluded.update(members)
        else:
            same_label_groups += 1
            ordered = sorted(members, key=lambda idx: records[idx]["zip_member"])
            excluded.update(ordered[1:])

    # Keep ONLY clean TRAIN + VAL (hard-excluding TEST when exclude_test=True!)
    kept_meta = []
    for i, rec in enumerate(records):
        if i in excluded:
            continue
        if exclude_test and rec["split"] == "test":
            continue
        kept_meta.append(rec)

    if exclude_test:
        loaded_subs = {r["subject"] for r in kept_meta}
        assert loaded_subs.isdisjoint(set(LOCKED_SPLIT["test"])), "TEST subject leaked into DEV arrays!"

    # Pass 2: Allocate exact uint8 arrays [N_dev, 96, 96] and [N_dev, 64, 64]
    N = len(kept_meta)
    X96 = np.empty((N, 96, 96), dtype=np.uint8)
    X64 = np.empty((N, 64, 64), dtype=np.uint8)
    y_closed = np.empty(N, dtype=np.int64)
    subjects = np.empty(N, dtype="U8")
    splits = np.empty(N, dtype="U12")
    mem_to_pos = {r["zip_member"]: pos for pos, r in enumerate(kept_meta)}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for pos, rec in enumerate(kept_meta):
            raw = zf.read(rec["zip_member"])
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            X96[pos] = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            X64[pos] = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            y_closed[pos] = rec["y_closed"]
            subjects[pos] = rec["subject"]
            splits[pos] = rec["split"]

    tr_m = splits == "train"
    va_m = splits == "validation"
    audit = {
        "mrl_zip_sha256": zip_sha,
        "total_raw_images": len(records),
        "total_excluded_duplicates": len(excluded),
        "label_conflict_groups_all_excluded": conflict_groups,
        "same_label_groups_kept_one": same_label_groups,
        "test_excluded_from_dev_arrays": bool(exclude_test),
        "n_dev_loaded": N,
        "n_train": int(tr_m.sum()),
        "n_train_open": int((y_closed[tr_m] == 0).sum()),
        "n_train_closed": int((y_closed[tr_m] == 1).sum()),
        "n_val": int(va_m.sum()),
        "n_val_open": int((y_closed[va_m] == 0).sum()),
        "n_val_closed": int((y_closed[va_m] == 1).sum()),
        "decode_and_dedup_wall_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[DATA] Loaded clean DEV arrays in {audit['decode_and_dedup_wall_s']}s: "
          f"TRAIN={audit['n_train']} (open={audit['n_train_open']}, closed={audit['n_train_closed']}) | "
          f"VAL={audit['n_val']} (open={audit['n_val_open']}, closed={audit['n_val_closed']}) | "
          f"excluded_dups={audit['total_excluded_duplicates']}", flush=True)
    return {
        "X96": X96,
        "X64": X64,
        "y_closed": y_closed,
        "subjects": subjects,
        "splits": splits,
        "meta_df": pd.DataFrame(kept_meta),
        "audit": audit,
    }


# ==============================================================================
# Models (with BatchNorm2d(track_running_stats=True) & 128-dim embedding output)
# ==============================================================================
class MrlEyeCNN64v3(nn.Module):
    """Lightweight 64x64 IR eye CNN baseline (~66K params) trained cleanly on deduplicated MRL."""
    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, return_emb: bool = False):
        emb = self.net(x).flatten(1)
        logit = self.fc(self.drop(emb)).squeeze(-1)
        return (logit, emb) if return_emb else logit


class ResNet18IR96(nn.Module):
    """PC-grade ResNet18 adapted from RGB->1-ch IR (conv1 channel-mean) with 128-dim periocular embedding."""
    def __init__(self, pretrained: bool = True, emb_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        if not HAS_TV:
            raise RuntimeError("torchvision is required for ResNet18IR96. Never silently fall back.")
        if pretrained:
            weights = tvm.ResNet18_Weights.DEFAULT
            self.weights_provenance = f"torchvision.{weights.__class__.__name__}.{weights.name}"
        else:
            weights = None
            self.weights_provenance = "scratch_no_pretrain"
        m = tvm.resnet18(weights=weights)
        old_w = m.conv1.weight.data.clone()
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.conv1.weight.data = old_w.mean(dim=1, keepdim=True)
        in_feat = m.fc.in_features
        m.fc = nn.Identity()
        self.backbone = m
        self.proj = nn.Sequential(
            nn.Linear(in_feat, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, x: torch.Tensor, return_emb: bool = False):
        feat = self.backbone(x)
        emb = self.proj(feat)
        logit = self.head(self.drop(emb)).squeeze(-1)
        return (logit, emb) if return_emb else logit


def build_model(arch: str, pretrained: bool = True, dropout: float = 0.25) -> tuple[nn.Module, dict]:
    if arch == "cnn64_v3":
        mod = MrlEyeCNN64v3(dropout=dropout)
        meta = {
            "arch": arch, "img_size": 64, "in_channels": 1, "emb_dim": 64,
            "pretrained": False, "weights_provenance": "scratch_cnn64_v3",
            "norm_mean": 0.0, "norm_std": 1.0, "resize_interp": "cv2.INTER_AREA",
        }
        return mod, meta
    if arch == "resnet18_ir96":
        mod = ResNet18IR96(pretrained=pretrained, emb_dim=128, dropout=dropout)
        # ImageNet grayscale-equivalent mean/std (weighted average of RGB ImageNet stats)
        meta = {
            "arch": arch, "img_size": 96, "in_channels": 1, "emb_dim": 128,
            "pretrained": bool(pretrained), "weights_provenance": mod.weights_provenance,
            "conv1_rgb_to_gray": "mean_over_rgb_channels",
            "norm_mean": 0.449, "norm_std": 0.226, "resize_interp": "cv2.INTER_AREA",
        }
        return mod, meta
    raise ValueError(f"Unsupported arch: {arch}")


class MRLAugmentDataset(Dataset):
    """On-the-fly uint8->float32 dataset with controlled IR augmentations (edge-padded shift, NEVER np.roll!)."""
    def __init__(self, X_u8: np.ndarray, y: np.ndarray, train: bool = False,
                 norm_mean: float = 0.0, norm_std: float = 1.0, max_shift_px: int = 4):
        self.X = X_u8
        self.y = y.astype(np.float32)
        self.train = train
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        self.max_shift = int(max_shift_px)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = self.X[idx].astype(np.float32) / 255.0
        H, W = img.shape
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
            gain = random.uniform(0.80, 1.25)
            bias = random.uniform(-0.10, 0.10)
            img = np.clip(img * gain + bias, 0.0, 1.0)
            s = self.max_shift
            if s > 0:
                dx = random.randint(-s, s)
                dy = random.randint(-s, s)
                img = np.pad(img, ((s, s), (s, s)), mode="edge")[s - dy : s - dy + H, s - dx : s - dx + W].copy()
            if random.random() < 0.40:
                noise = np.random.normal(0.0, 0.025, img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)
            if random.random() < 0.25:
                img = cv2.GaussianBlur(img, (3, 3), sigmaX=random.uniform(0.3, 0.9))
        img = (img - self.norm_mean) / self.norm_std
        return torch.from_numpy(img[None, :, :].astype(np.float32)), torch.tensor(self.y[idx], dtype=torch.float32)


# ==============================================================================
# Metrics, Threshold Selection & Temperature Scaling (VAL-only!)
# ==============================================================================
def compute_eye_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    pr = (p >= thr).astype(int)
    cm = confusion_matrix(y, pr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n_open, n_closed = tn + fp, tp + fn
    miss = fn / n_closed if n_closed > 0 else None
    fpr = fp / n_open if n_open > 0 else None
    mf1 = float(f1_score(y, pr, average="macro", zero_division=0)) if len(np.unique(y)) == 2 else None
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    brier = float(np.mean((p - y) ** 2))
    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if m.any():
            ece += (m.sum() / max(len(y), 1)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return {
        "n": int(len(y)),
        "n_open": n_open,
        "n_closed": n_closed,
        "threshold": round(float(thr), 4),
        "confusion_open0_closed1": [[tn, fp], [fn, tp]],
        "closed_miss_rate": round(miss, 4) if miss is not None else None,
        "open_fpr": round(fpr, 4) if fpr is not None else None,
        "macro_f1": round(mf1, 4) if mf1 is not None else None,
        "roc_auc": round(auc, 4) if auc is not None else None,
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
    }


def select_val_threshold(y_val: np.ndarray, p_val: np.ndarray, max_fpr: float = 0.0442) -> tuple[float, dict, bool]:
    """Minimize closed_miss_rate subject to open_fpr <= max_fpr (Plan Section 4.2)."""
    grid = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    feasible, all_cands = [], []
    for thr in grid:
        m = compute_eye_metrics(y_val, p_val, thr=thr)
        all_cands.append((thr, m))
        if m["open_fpr"] is not None and m["open_fpr"] <= max_fpr + 1e-12:
            feasible.append((thr, m))
    if feasible:
        best_thr, best_m = min(
            feasible,
            key=lambda it: (it[1]["closed_miss_rate"], it[1]["open_fpr"], abs(it[0] - 0.5)),
        )
        return best_thr, best_m, True
    best_thr, best_m = min(
        all_cands,
        key=lambda it: (it[1]["open_fpr"], it[1]["closed_miss_rate"], abs(it[0] - 0.5)),
    )
    return best_thr, best_m, False


def fit_temperature_scaling(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit post-hoc scalar temperature T > 0 strictly on VAL logits (does NOT change AUC or ranking)."""
    z = torch.tensor(logits_val, dtype=torch.float64)
    y = torch.tensor(y_val, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(z / T, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


def evaluate_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Strictly eval() + inference_mode(): ZERO BatchNorm running_stats mutation."""
    model.eval()
    logits_all, y_all = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            out = model(xb, return_emb=False)
            logits_all.append(out.detach().float().cpu().numpy())
            y_all.append(yb.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all).astype(int)


def verify_bn_eval_invariance(model: nn.Module, img_size: int, device: torch.device) -> float:
    model.eval()
    x = torch.randn(4, 1, img_size, img_size, device=device)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.inference_mode():
        batch_out = model(x)
        single_out = torch.cat([model(x[i : i + 1]) for i in range(4)])
    max_diff = float((batch_out - single_out).abs().max().item())
    for k, v in before.items():
        if not torch.allclose(v, model.state_dict()[k]):
            raise AssertionError(f"State dict mutated during eval() on key {k}!")
    if max_diff >= 1e-4:
        raise AssertionError(f"Eval single-vs-batch invariance failed: {max_diff}")
    return max_diff


# ==============================================================================
# Core Trainer with Atomic Checkpoint Save/Resume & Time Budget
# ==============================================================================
def run_single_training(
    arch: str,
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    val_meta_df: pd.DataFrame,
    out_dir: Path,
    *,
    pretrained: bool = True,
    max_epochs: int = 20,
    min_epochs: int = 3,
    patience: int = 5,
    batch_size: int = 128,
    max_fpr_gate: float = 0.0442,
    cnn64_v2_ref_miss: float = 0.0685,
    max_minutes: float = 45.0,
    resume_from: Path | None = None,
    stop_after_epoch: int | None = None,
    max_train_batches: int | None = None,
    data_sha256: str = "",
    use_amp: bool = True,
    num_workers: int = 2,
) -> dict:
    """Train one (arch, seed) run with full atomic checkpointing, OOM fallback, and VAL evaluation."""
    t_run0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")

    resuming = resume_from is not None and resume_from.exists()
    if not resuming:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model, model_meta = build_model(arch, pretrained=pretrained, dropout=0.25)
    model = model.to(device)
    img_size = model_meta["img_size"]
    max_shift = 6 if img_size >= 96 else 4

    # Differential learning rate for ResNet18 pretrained backbone vs fresh head (Plan Section 4.2)
    if arch == "resnet18_ir96" and pretrained:
        param_groups = [
            {"params": model.backbone.parameters(), "lr": 1e-4},
            {"params": list(model.proj.parameters()) + list(model.head.parameters()), "lr": 1e-3},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": 1e-3}]

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(max_epochs, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=amp_enabled)
    gen = torch.Generator()
    if not resuming:
        gen.manual_seed(seed)

    start_epoch = 0
    history = []
    best_key = None  # tuple: (feasible_flag_neg, closed_miss_rate, open_fpr, epoch)
    best_epoch = 0
    no_improve = 0
    best_thr = 0.50

    if resuming:
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["amp_scaler_state_dict"])
        random.setstate(ck["python_rng_state"])
        np.random.set_state(ck["numpy_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu(), device=device)
        gen.set_state(ck["data_gen_state"].cpu())
        start_epoch = int(ck["epoch"])
        history = list(ck.get("history", []))
        best_key = ck.get("best_key")
        best_epoch = int(ck.get("best_epoch", 0))
        no_improve = int(ck.get("no_improve", 0))
        best_thr = float(ck.get("best_thr", 0.50))
        print(f"[RESUME] Resumed {arch} seed={seed} from epoch {start_epoch} ({resume_from})", flush=True)

    # Save preprocess.json right away
    (out_dir / "preprocess.json").write_text(json.dumps(model_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build datasets & loaders (with clean CUDA OOM fallback 128 -> 64 -> 32)
    ds_tr = MRLAugmentDataset(X_tr, y_tr, train=True, norm_mean=model_meta["norm_mean"],
                              norm_std=model_meta["norm_std"], max_shift_px=max_shift)
    ds_va = MRLAugmentDataset(X_va, y_va, train=False, norm_mean=model_meta["norm_mean"],
                              norm_std=model_meta["norm_std"], max_shift_px=0)

    eff_bs = batch_size
    va_loader = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    def make_tr_loader(bs_val):
        return DataLoader(ds_tr, batch_size=bs_val, shuffle=True, generator=gen,
                          num_workers=num_workers, pin_memory=(device.type == "cuda"), drop_last=False)

    tr_loader = make_tr_loader(eff_bs)
    init_weights_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    epoch_times_train, epoch_times_eval = [], []
    stopped_by_budget = False

    for ep in range(start_epoch + 1, max_epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_seen = 0
        batches_done = 0

        while True:
            try:
                for xb, yb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=amp_enabled):
                        logits = model(xb, return_emb=False)
                        loss = F.binary_cross_entropy_with_logits(logits, yb)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {ep}: {loss.item()}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()

                    loss_sum += float(loss.item()) * len(yb)
                    n_seen += len(yb)
                    batches_done += 1
                    if max_train_batches is not None and batches_done >= max_train_batches:
                        break
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if eff_bs <= 32:
                    raise
                eff_bs = eff_bs // 2
                print(f"[OOM] Reducing batch_size -> {eff_bs} at epoch {ep}", flush=True)
                tr_loader = make_tr_loader(eff_bs)

        sched.step()
        t_tr_s = time.perf_counter() - t_ep0
        epoch_times_train.append(t_tr_s)

        t_ev0 = time.perf_counter()
        val_logits, val_y = evaluate_logits(model, va_loader, device)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        m_05 = compute_eye_metrics(val_y, val_probs, thr=0.50)
        sel_thr, m_sel, feas = select_val_threshold(val_y, val_probs, max_fpr=max_fpr_gate)
        t_ev_s = time.perf_counter() - t_ev0
        epoch_times_eval.append(t_ev_s)

        tr_loss = loss_sum / max(n_seen, 1)
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_auc": m_05["roc_auc"],
            "val_brier": m_05["brier"],
            "val_thr05_miss": m_05["closed_miss_rate"],
            "val_thr05_fpr": m_05["open_fpr"],
            "val_thr05_f1": m_05["macro_f1"],
            "val_sel_feasible": feas,
            "val_sel_thr": sel_thr,
            "val_sel_miss": m_sel["closed_miss_rate"],
            "val_sel_fpr": m_sel["open_fpr"],
            "val_sel_f1": m_sel["macro_f1"],
            "train_s": round(t_tr_s, 2),
            "eval_s": round(t_ev_s, 2),
            "batch_size": eff_bs,
        }
        history.append(row)

        # Selection key: feasible (0 < 1), lowest closed_miss_rate, lowest open_fpr, earlier epoch
        cand_key = (0 if feas else 1, m_sel["closed_miss_rate"], m_sel["open_fpr"], ep)
        improved = (best_key is None) or (cand_key[:3] < best_key[:3])
        if improved:
            best_key = cand_key
            best_epoch = ep
            best_thr = sel_thr
            no_improve = 0
            save_atomic(out_dir / "best.pt", {
                "arch": arch,
                "seed": seed,
                "epoch": ep,
                "model_meta": model_meta,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "val_sel_threshold": sel_thr,
                "val_sel_metrics": m_sel,
                "val_thr05_metrics": m_05,
                "data_sha256": data_sha256,
            })
        else:
            no_improve += 1

        # Save atomic resumable last.pt EVERY epoch!
        save_atomic(out_dir / "last.pt", {
            "arch": arch,
            "seed": seed,
            "epoch": ep,
            "model_meta": model_meta,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "amp_scaler_state_dict": scaler.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device).cpu() if torch.cuda.is_available() else None,
            "data_gen_state": gen.get_state().cpu(),
            "best_key": best_key,
            "best_epoch": best_epoch,
            "best_thr": best_thr,
            "no_improve": no_improve,
            "history": history,
            "data_sha256": data_sha256,
        })
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")

        print(
            f"[{arch} s={seed}] ep {ep:02d}/{max_epochs} | loss={tr_loss:.4f} | "
            f"VAL@0.5: miss={m_05['closed_miss_rate']:.4f} fpr={m_05['open_fpr']:.4f} f1={m_05['macro_f1']:.4f} | "
            f"VAL@sel({sel_thr:.2f}, feas={feas}): miss={m_sel['closed_miss_rate']:.4f} fpr={m_sel['open_fpr']:.4f} | "
            f"best_ep={best_epoch} | {t_tr_s:.1f}s+{t_ev_s:.1f}s",
            flush=True,
        )

        if stop_after_epoch is not None and ep >= stop_after_epoch:
            break
        if ep >= min_epochs and no_improve >= patience:
            print(f"[{arch} s={seed}] Early stopping at epoch {ep} (no improvement for {patience} epochs).", flush=True)
            break
        if (time.perf_counter() - t_run0) / 60.0 >= max_minutes:
            stopped_by_budget = True
            print(f"[{arch} s={seed}] Soft time budget {max_minutes} min reached at epoch {ep}; last.pt saved.", flush=True)
            break

    # Verify weights actually updated (not a no-op stub!)
    weight_delta = max(
        float((init_weights_snap[k].float() - model.state_dict()[k].detach().cpu().float()).abs().max().item())
        for k in init_weights_snap
        if init_weights_snap[k].is_floating_point()
    )

    # Load best.pt for final VAL report + post-hoc Temperature Scaling + BN invariance check
    best_ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["state_dict"], strict=True)
    bn_inv_diff = verify_bn_eval_invariance(model, img_size, device)
    best_logits, best_y = evaluate_logits(model, va_loader, device)
    best_probs_raw = 1.0 / (1.0 + np.exp(-np.clip(best_logits, -30.0, 30.0)))

    temp_val = fit_temperature_scaling(best_logits, best_y)
    best_probs_cal = 1.0 / (1.0 + np.exp(-np.clip(best_logits / temp_val, -30.0, 30.0)))

    m_raw_05 = compute_eye_metrics(best_y, best_probs_raw, thr=0.50)
    thr_raw_sel, m_raw_sel, feas_raw = select_val_threshold(best_y, best_probs_raw, max_fpr=max_fpr_gate)
    thr_cal_sel, m_cal_sel, feas_cal = select_val_threshold(best_y, best_probs_cal, max_fpr=max_fpr_gate)

    # Per-subject and subgroup breakdowns on VAL (at VAL-selected calibrated threshold AND raw 0.50)
    per_subject = {}
    subs_arr = val_meta_df["subject"].to_numpy()
    for s in sorted(np.unique(subs_arr).tolist()):
        ms = subs_arr == s
        per_subject[s] = {
            "at_val_sel_thr": compute_eye_metrics(best_y[ms], best_probs_raw[ms], thr=thr_raw_sel),
            "at_thr_0p50": compute_eye_metrics(best_y[ms], best_probs_raw[ms], thr=0.50),
        }

    subgroups = {}
    for col in ("glasses", "reflection", "light", "sensor"):
        if col in val_meta_df.columns:
            vals = val_meta_df[col].to_numpy()
            subgroups[col] = {}
            for v in sorted(np.unique(vals).tolist()):
                mv = vals == v
                subgroups[col][str(v)] = compute_eye_metrics(best_y[mv], best_probs_raw[mv], thr=thr_raw_sel)

    # Save per-image VAL predictions for exact PC reload comparison!
    pred_df = val_meta_df[["zip_member", "subject", "y_closed", "glasses", "reflection", "light", "sensor"]].copy()
    pred_df["logit"] = np.round(best_logits, 6)
    pred_df["prob_raw"] = np.round(best_probs_raw, 6)
    pred_df["prob_cal"] = np.round(best_probs_cal, 6)
    pred_df.to_csv(out_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    threshold_info = {
        "max_fpr_gate_used": max_fpr_gate,
        "raw_selected_thr": thr_raw_sel,
        "raw_feasible": feas_raw,
        "temperature_T_fitted_on_val": round(temp_val, 5),
        "calibrated_selected_thr": thr_cal_sel,
        "calibrated_feasible": feas_cal,
        "note": "Fitted strictly on 6 VAL subjects (development only; TEST never touched).",
    }
    (out_dir / "threshold.json").write_text(json.dumps(threshold_info, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics_val = {
        "arch": arch,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "stopped_by_time_budget": stopped_by_budget,
        "effective_batch_size": eff_bs,
        "weight_update_max_delta": round(weight_delta, 6),
        "bn_eval_single_vs_batch_max_diff": bn_inv_diff,
        "val_at_fixed_thr_0p50": m_raw_05,
        "val_at_selected_thr_raw": m_raw_sel,
        "val_at_selected_thr_calibrated": m_cal_sel,
        "temperature_scaling": threshold_info,
        "candidate_gate_vs_cnn64_v2": {
            "ref_cnn64_v2_miss": cnn64_v2_ref_miss,
            "ref_max_fpr": max_fpr_gate,
            "beats_cnn64_v2_on_val": bool(
                m_raw_sel["closed_miss_rate"] is not None
                and m_raw_sel["open_fpr"] is not None
                and m_raw_sel["closed_miss_rate"] < cnn64_v2_ref_miss
                and m_raw_sel["open_fpr"] <= max_fpr_gate
            ),
            "requires_video_event_evaluation_m6": True,
        },
        "per_subject_val": per_subject,
        "subgroups_val_at_sel_thr": subgroups,
    }
    (out_dir / "metrics_val.json").write_text(json.dumps(metrics_val, indent=2, ensure_ascii=False), encoding="utf-8")

    timing = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "amp_enabled": amp_enabled,
        "total_wall_s": round(time.perf_counter() - t_run0, 2),
        "mean_train_epoch_s": round(float(np.mean(epoch_times_train)), 2) if epoch_times_train else None,
        "mean_eval_epoch_s": round(float(np.mean(epoch_times_eval)), 2) if epoch_times_eval else None,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__ if HAS_TV else None,
        "python_version": platform.python_version(),
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"metrics_val": metrics_val, "timing": timing}


def run_local_synthetic_self_test() -> dict:
    """Fast CPU self-test (M2 gate) on synthetic 2-class data:
    Verifies weight update > 0, finite loss, BN eval invariance, and EXACT stop->resume checkpoint equivalence!
    """
    rng = np.random.default_rng(11)
    N_tr, N_va = 160, 64
    X_tr = rng.integers(0, 256, size=(N_tr, 64, 64), dtype=np.uint8)
    y_tr = np.array([0] * (N_tr // 2) + [1] * (N_tr // 2), dtype=np.int64)
    # Give slight learnable signal so metrics/losses move cleanly
    X_tr[y_tr == 1] = np.clip(X_tr[y_tr == 1].astype(int) - 30, 0, 255).astype(np.uint8)
    X_va = rng.integers(0, 256, size=(N_va, 64, 64), dtype=np.uint8)
    y_va = np.array([0] * (N_va // 2) + [1] * (N_va // 2), dtype=np.int64)
    X_va[y_va == 1] = np.clip(X_va[y_va == 1].astype(int) - 30, 0, 255).astype(np.uint8)
    val_meta = pd.DataFrame({
        "zip_member": [f"syn_{i}.png" for i in range(N_va)],
        "subject": ["s0001" if i < N_va // 2 else "s0002" for i in range(N_va)],
        "y_closed": y_va, "glasses": 0, "reflection": 0, "light": 0, "sensor": "01",
    })

    with tempfile.TemporaryDirectory() as td:
        d_full = Path(td) / "full"
        d_res = Path(td) / "resumed"
        # Run 4 epochs straight
        r_full = run_single_training(
            "cnn64_v3", 11, X_tr, y_tr, X_va, y_va, val_meta, d_full,
            pretrained=False, max_epochs=4, min_epochs=4, patience=10, batch_size=32,
            use_amp=False, num_workers=0, data_sha256="synthetic",
        )
        # Run epochs 1..2 -> stop -> resume epochs 3..4 from last.pt
        _ = run_single_training(
            "cnn64_v3", 11, X_tr, y_tr, X_va, y_va, val_meta, d_res,
            pretrained=False, max_epochs=4, min_epochs=4, patience=10, batch_size=32,
            stop_after_epoch=2, use_amp=False, num_workers=0, data_sha256="synthetic",
        )
        r_res = run_single_training(
            "cnn64_v3", 11, X_tr, y_tr, X_va, y_va, val_meta, d_res,
            pretrained=False, max_epochs=4, min_epochs=4, patience=10, batch_size=32,
            resume_from=d_res / "last.pt", use_amp=False, num_workers=0, data_sha256="synthetic",
        )
        ck_f = torch.load(d_full / "last.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        ck_r = torch.load(d_res / "last.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        max_w_diff = max(float((ck_f[k].float() - ck_r[k].float()).abs().max().item()) for k in ck_f)
        p_f = pd.read_csv(d_full / "val_predictions.csv")["prob_raw"].to_numpy()
        p_r = pd.read_csv(d_res / "val_predictions.csv")["prob_raw"].to_numpy()
        max_p_diff = float(np.max(np.abs(p_f - p_r)))
        assert r_full["metrics_val"]["weight_update_max_delta"] > 1e-4
        assert max_w_diff < 1e-6 and max_p_diff < 1e-6, f"Stop-resume mismatch: w={max_w_diff}, p={max_p_diff}"
        return {
            "passed": True,
            "weight_update_max_delta": r_full["metrics_val"]["weight_update_max_delta"],
            "bn_eval_invariance_max_diff": r_full["metrics_val"]["bn_eval_single_vs_batch_max_diff"],
            "stop_resume_max_weight_diff": max_w_diff,
            "stop_resume_max_prob_diff": max_p_diff,
            "note": "CPU synthetic test PASSED; CUDA/AMP and real ResNet18 ImageNet training are verified when running on Kaggle GPU.",
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run fast synthetic CPU smoke + stop-resume test")
    ap.add_argument("--zip-path", type=str, default="", help="Local MRL ZIP path; if omitted downloads to /kaggle/tmp/")
    ap.add_argument("--out-root", type=str, default="./mrl96_outputs")
    ap.add_argument("--archs", type=str, default="cnn64_v3,resnet18_ir96")
    ap.add_argument("--seeds", type=str, default="11")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-minutes-per-run", type=float, default=45.0)
    ap.add_argument("--smoke-batches", type=int, default=50)
    ap.add_argument("--max-fpr-gate", type=float, default=0.0442)
    ap.add_argument("--cnn64-v2-ref-miss", type=float, default=0.0685)
    ap.add_argument("--resume-root", type=str, default="", help="Optional dir (e.g. /kaggle/input/prev-run) to resume last.pt")
    args = ap.parse_args()

    if args.self_test:
        res = run_local_synthetic_self_test()
        print(json.dumps(res, indent=2))
        return

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    zip_path = Path(args.zip_path) if args.zip_path else Path("/kaggle/tmp/mrlEyes_2018_01.zip")
    if not zip_path.exists():
        zip_path = download_mrl_zip_with_verify(zip_path)

    data = load_clean_mrl_dev_from_zip(zip_path, exclude_test=True)
    (out_root / "data_audit_clean_dev.json").write_text(json.dumps(data["audit"], indent=2), encoding="utf-8")

    tr_m = data["splits"] == "train"
    va_m = data["splits"] == "validation"
    val_meta_df = data["meta_df"].loc[va_m].reset_index(drop=True)
    y_tr, y_va = data["y_closed"][tr_m], data["y_closed"][va_m]

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    summary = {}

    for arch in archs:
        X_arr = data["X96"] if "96" in arch else data["X64"]
        X_tr, X_va = X_arr[tr_m], X_arr[va_m]

        # Mandatory 50-batch smoke test on first seed before full epochs (Plan Section 4.3)
        if args.smoke_batches > 0:
            smoke_dir = out_root / f"_smoke_{arch}"
            print(f"\n[SMOKE] Running {args.smoke_batches}-batch sanity check for {arch}...", flush=True)
            sm = run_single_training(
                arch, seeds[0], X_tr, y_tr, X_va, y_va, val_meta_df, smoke_dir,
                pretrained=("resnet18" in arch), max_epochs=1, min_epochs=1, patience=5,
                batch_size=args.batch_size, max_train_batches=args.smoke_batches,
                max_fpr_gate=args.max_fpr_gate, cnn64_v2_ref_miss=args.cnn64_v2_ref_miss,
                data_sha256=data["audit"]["mrl_zip_sha256"],
            )
            assert sm["metrics_val"]["weight_update_max_delta"] > 1e-5
            shutil.rmtree(smoke_dir, ignore_errors=True)
            print(f"[SMOKE] {arch} PASSED (weight_delta={sm['metrics_val']['weight_update_max_delta']:.5f}, "
                  f"bn_inv={sm['metrics_val']['bn_eval_single_vs_batch_max_diff']:.2e}).", flush=True)

        for seed in seeds:
            run_tag = f"{arch}_seed{seed}"
            run_dir = out_root / run_tag
            resume_ckpt = None
            if args.resume_root:
                cand_ck = Path(args.resume_root) / run_tag / "last.pt"
                if cand_ck.exists():
                    resume_ckpt = cand_ck
            elif (run_dir / "last.pt").exists():
                resume_ckpt = run_dir / "last.pt"

            print(f"\n================ TRAINING {run_tag} ================", flush=True)
            res = run_single_training(
                arch, seed, X_tr, y_tr, X_va, y_va, val_meta_df, run_dir,
                pretrained=("resnet18" in arch), max_epochs=args.max_epochs,
                batch_size=args.batch_size, max_minutes=args.max_minutes_per_run,
                max_fpr_gate=args.max_fpr_gate, cnn64_v2_ref_miss=args.cnn64_v2_ref_miss,
                resume_from=resume_ckpt, data_sha256=data["audit"]["mrl_zip_sha256"],
            )
            summary[run_tag] = {
                "best_epoch": res["metrics_val"]["best_epoch"],
                "val_sel_raw": res["metrics_val"]["val_at_selected_thr_raw"],
                "val_sel_cal": res["metrics_val"]["val_at_selected_thr_calibrated"],
                "val_thr05": res["metrics_val"]["val_at_fixed_thr_0p50"],
                "beats_cnn64_v2_on_val": res["metrics_val"]["candidate_gate_vs_cnn64_v2"]["beats_cnn64_v2_on_val"],
                "timing": res["timing"],
            }

    (out_root / "summary_all_runs.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ ALL RUNS SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
