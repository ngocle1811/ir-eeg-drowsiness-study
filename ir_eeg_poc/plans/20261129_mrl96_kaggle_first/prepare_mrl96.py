"""M1 (Plan MRL 96x96 Kaggle-First):
1. Verify official MRL ZIP SHA-256 and parse every PNG member strictly by filename,
   cross-checking 100% row-by-row against local image_index.csv.
2. Detect BOTH raw-byte duplicates AND decoded-pixel duplicates across all 84,898 images:
   - Stop immediately if any cross-subject/cross-split duplicate is found.
   - Exclude ALL images in label-conflicting duplicate groups (never guess a label).
   - Keep 1 deterministic representative (sorted zip_member) for same-label duplicate groups.
3. Re-evaluate locked v2.1 CNN64 (mrl_cnn64_locked.pt) on the EXACT clean VAL set (6 subjects)
   using exact v2.1 64x64 preprocessing, reporting fixed thr=0.50, VAL-selected threshold,
   per-subject and glasses/reflection/light/sensor subgroups.
4. Export visual sanity montage (96x96 open vs closed) and full audit JSON/CSV locally.
Does NOT upload anything to cloud and does NOT overwrite any v2.1 files.
"""
import csv
import hashlib
import json
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch import nn

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
MRL_DIR = ROOT / "data" / "external" / "public_eye_20261119" / "mrl"
MRL_ZIP = MRL_DIR / "mrlEyes_2018_01.zip"
MRL_IDX = MRL_DIR / "image_index.csv"
SPLIT_JSON = ROOT / "outputs" / "public_eye_20261119_run01" / "terra" / "mrl_split.json"
CNN64_V2_PT = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01" / "p5_external_multidata" / "models" / "mrl_cnn64_locked.pt"

PLAN_DIR = ROOT / "plans" / "20261129_mrl96_kaggle_first"
OUT_DIR = ROOT / "outputs" / "mrl96_kaggle_first_20261129" / "m1_clean_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_MRL_SHA256 = "17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc"
FNAME_RE = re.compile(r"^(s\d{4})_(\d+)_(\d)_(\d)_(\d)_(\d)_(\d)_(\d{2})\.png$")


class MrlEyeCNN64v2(nn.Module):
    """Exact v2.1 P5B-1 MrlEyeCNN64 architecture for apples-to-apples clean-VAL re-evaluation."""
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_mrl_member(zip_member: str) -> dict | None:
    fname = Path(zip_member).name
    m = FNAME_RE.match(fname)
    if not m:
        return None
    sub, img_id, gender, glasses, eye_raw, refl, light, sensor = m.groups()
    eye_raw_i = int(eye_raw)
    assert eye_raw_i in (0, 1)
    return {
        "zip_member": zip_member,
        "subject": sub,
        "image_id": img_id,
        "gender": int(gender),
        "glasses": int(glasses),
        "eye_state_0_closed_1_open": eye_raw_i,
        "y_closed": 1 - eye_raw_i,  # Project locked target: 1=closed, 0=open
        "reflection": int(refl),
        "light": int(light),
        "sensor": sensor,
    }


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
    }


def select_val_threshold(y_val: np.ndarray, p_val: np.ndarray, max_fpr: float = 0.0442) -> tuple[float, dict, bool]:
    """Select threshold minimizing closed_miss_rate subject to open_fpr <= max_fpr.
    Tie-breakers: lower open_fpr, then |thr - 0.5| smaller.
    If no threshold meets max_fpr, fallback to lowest open_fpr then lowest miss.
    """
    grid = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    feasible = []
    all_cands = []
    for thr in grid:
        m = compute_eye_metrics(y_val, p_val, thr=thr)
        all_cands.append((thr, m))
        if m["open_fpr"] is not None and m["open_fpr"] <= max_fpr + 1e-12:
            feasible.append((thr, m))
    if feasible:
        best_thr, best_m = min(
            feasible,
            key=lambda item: (item[1]["closed_miss_rate"], item[1]["open_fpr"], abs(item[0] - 0.5)),
        )
        return best_thr, best_m, True
    best_thr, best_m = min(
        all_cands,
        key=lambda item: (item[1]["open_fpr"], item[1]["closed_miss_rate"], abs(item[0] - 0.5)),
    )
    return best_thr, best_m, False


def main():
    t0 = time.perf_counter()
    print("[M1] Verifying MRL ZIP SHA-256 and auditing ALL 84,898 images (raw bytes + decoded pixels)...", flush=True)
    sha_actual = sha256_file(MRL_ZIP)
    assert sha_actual == EXPECTED_MRL_SHA256, f"SHA-256 mismatch: {sha_actual}"

    split_cfg = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    sub_to_split = {}
    for sp_name, sub_list in split_cfg["groups"].items():
        for s in sub_list:
            sub_to_split[s] = sp_name

    # Load local image_index.csv for 100% row-by-row filename parser verification
    df_idx = pd.read_csv(MRL_IDX, dtype={"sensor": str})
    idx_map = {r["zip_member"]: r for _, r in df_idx.iterrows()}

    records = []
    byte_groups = defaultdict(list)
    pixel_groups = defaultdict(list)
    val_imgs_64 = {}
    sample_open_96 = []
    sample_closed_96 = []
    corrupt_rows = []
    row_match_errors = 0

    with zipfile.ZipFile(MRL_ZIP, "r") as zf:
        png_infos = sorted([info for info in zf.infolist() if info.filename.lower().endswith(".png")], key=lambda x: x.filename)
        for idx_i, info in enumerate(png_infos):
            rec = parse_mrl_member(info.filename)
            assert rec is not None, f"Unparseable PNG filename: {info.filename}"
            # Verify 100% row-by-row match with image_index.csv
            ref = idx_map.get(info.filename)
            if ref is None or ref["subject"] != rec["subject"] or int(ref["eye_state_0_closed_1_open"]) != rec["eye_state_0_closed_1_open"] or int(ref["glasses"]) != rec["glasses"] or int(ref["reflection"]) != rec["reflection"] or int(ref["light"]) != rec["light"] or str(ref["sensor"]).zfill(2) != rec["sensor"]:
                row_match_errors += 1

            raw = zf.read(info)
            byte_md5 = hashlib.md5(raw).hexdigest()
            buf = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                corrupt_rows.append({"zip_member": info.filename, "subject": rec["subject"], "reason": "corrupt_decode"})
                continue

            h, w = img.shape[:2]
            pix_md5 = hashlib.md5(f"{h}x{w}:".encode() + img.tobytes()).hexdigest()
            rec["orig_h"] = int(h)
            rec["orig_w"] = int(w)
            rec["split"] = sub_to_split[rec["subject"]]
            rec["byte_md5"] = byte_md5
            rec["pixel_md5"] = pix_md5
            rec_id = len(records)
            records.append(rec)
            byte_groups[byte_md5].append(rec_id)
            pixel_groups[pix_md5].append(rec_id)

            if rec["split"] == "validation":
                val_imgs_64[rec_id] = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
                if rec["y_closed"] == 0 and len(sample_open_96) < 24 and (idx_i % 53 == 0):
                    sample_open_96.append((rec["subject"], rec["orig_w"], cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)))
                elif rec["y_closed"] == 1 and len(sample_closed_96) < 24 and (idx_i % 53 == 0):
                    sample_closed_96.append((rec["subject"], rec["orig_w"], cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)))

    assert row_match_errors == 0, f"Row-by-row index mismatch count: {row_match_errors}"
    assert len(corrupt_rows) == 0, f"Corrupt images found: {len(corrupt_rows)}"
    print(f"[M1] Decoded {len(records)} images in {time.perf_counter()-t0:.1f}s (0 corrupt, 0 filename-vs-index mismatches).", flush=True)

    # Union-Find over byte_md5 and pixel_md5 to build exact duplicate equivalence classes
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

    dup_groups_byte_only = sum(1 for g in byte_groups.values() if len(g) > 1)
    dup_groups_pixel_total = sum(1 for g in eq_groups.values() if len(g) > 1)
    cross_subject_dups = 0
    cross_split_dups = 0
    conflict_groups = 0
    same_label_groups = 0
    excluded_map = {}  # rec_id -> reason

    for root_id, members in eq_groups.items():
        if len(members) <= 1:
            continue
        subs_in = {records[i]["subject"] for i in members}
        splits_in = {records[i]["split"] for i in members}
        lbls_in = {records[i]["y_closed"] for i in members}
        if len(subs_in) > 1:
            cross_subject_dups += 1
        if len(splits_in) > 1:
            cross_split_dups += 1
        if len(lbls_in) > 1:
            conflict_groups += 1
            for i in members:
                excluded_map[i] = f"duplicate_label_conflict_group_size_{len(members)}"
        else:
            same_label_groups += 1
            # Keep lexicographically first zip_member deterministically; drop the rest
            ordered = sorted(members, key=lambda idx: records[idx]["zip_member"])
            for i in ordered[1:]:
                excluded_map[i] = f"duplicate_same_label_kept_{records[ordered[0]]['zip_member']}"

    assert cross_subject_dups == 0 and cross_split_dups == 0, f"Cross-subject/split duplicates detected! {cross_subject_dups}, {cross_split_dups}"

    excluded_rows = []
    kept_counts = defaultdict(lambda: {"total": 0, "open": 0, "closed": 0})
    excluded_counts_by_split = defaultdict(int)
    clean_val_ids = []
    for i, rec in enumerate(records):
        if i in excluded_map:
            excluded_counts_by_split[rec["split"]] += 1
            excluded_rows.append({
                "zip_member": rec["zip_member"],
                "subject": rec["subject"],
                "split": rec["split"],
                "y_closed": rec["y_closed"],
                "byte_md5": rec["byte_md5"],
                "pixel_md5": rec["pixel_md5"],
                "reason": excluded_map[i],
            })
        else:
            sp = rec["split"]
            kept_counts[sp]["total"] += 1
            kept_counts[sp]["closed" if rec["y_closed"] == 1 else "open"] += 1
            if sp == "validation":
                clean_val_ids.append(i)

    pd.DataFrame(excluded_rows).to_csv(OUT_DIR / "excluded_images_audit.csv", index=False, encoding="utf-8-sig")

    # Re-evaluate locked CNN64 v2 on EXACT clean VAL set
    print(f"[M1] Re-evaluating locked CNN64 v2 on {len(clean_val_ids)} clean VAL images...", flush=True)
    ck = torch.load(CNN64_V2_PT, map_location="cpu", weights_only=False)
    mod = MrlEyeCNN64v2(dropout=0.20)
    mod.load_state_dict(ck["state_dict"], strict=True)
    mod.eval()

    X_val64 = np.stack([val_imgs_64[i] for i in clean_val_ids], axis=0)
    y_val = np.array([records[i]["y_closed"] for i in clean_val_ids], dtype=int)
    s_val = np.array([records[i]["subject"] for i in clean_val_ids])

    probs_list = []
    with torch.no_grad():
        for j in range(0, len(X_val64), 512):
            xb = torch.from_numpy((X_val64[j : j + 512].astype(np.float32) / 255.0)[:, None, :, :])
            probs_list.append(torch.softmax(mod(xb), dim=-1)[:, 1].numpy())
    p_val = np.concatenate(probs_list)

    m_thr05 = compute_eye_metrics(y_val, p_val, thr=0.50)
    opt_thr, m_opt, opt_feas = select_val_threshold(y_val, p_val, max_fpr=0.0442)

    # Per-subject and subgroup breakdowns at thr=0.50
    per_sub = {}
    for s in sorted(np.unique(s_val).tolist()):
        ms = s_val == s
        per_sub[s] = compute_eye_metrics(y_val[ms], p_val[ms], thr=0.50)

    subgroups = {}
    for col in ("glasses", "reflection", "light", "sensor"):
        vals = np.array([records[i][col] for i in clean_val_ids])
        subgroups[col] = {}
        for v in sorted(np.unique(vals).tolist()):
            mv = vals == v
            subgroups[col][str(v)] = compute_eye_metrics(y_val[mv], p_val[mv], thr=0.50)

    # Save 96x96 sanity montage (16 open + 16 closed)
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.2))
    for k in range(16):
        ax = axes[k // 8, k % 8]
        if k < len(sample_open_96):
            sub, ow, im = sample_open_96[k]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"OPEN(0) {sub} {ow}px", fontsize=7, color="green")
        ax.axis("off")
    for k in range(16):
        ax = axes[2 + k // 8, k % 8]
        if k < len(sample_closed_96):
            sub, ow, im = sample_closed_96[k]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"CLOSED(1) {sub} {ow}px", fontsize=7, color="red")
        ax.axis("off")
    fig.suptitle("MRL 96x96 Clean VAL Sanity Check (y_closed: 0=OPEN, 1=CLOSED)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mrl96_val_sample_montage.png", dpi=110)
    plt.close(fig)

    audit_summary = {
        "schema_version": "2026-11-29-mrl96-m1-audit",
        "mrl_zip_sha256": sha_actual,
        "total_raw_images": len(records),
        "corrupt_images": len(corrupt_rows),
        "filename_vs_image_index_mismatches": row_match_errors,
        "duplicate_audit_byte_plus_pixel": {
            "byte_duplicate_groups": dup_groups_byte_only,
            "union_byte_plus_pixel_duplicate_groups": dup_groups_pixel_total,
            "extra_pixel_only_duplicate_groups": dup_groups_pixel_total - dup_groups_byte_only,
            "cross_subject_duplicate_groups": cross_subject_dups,
            "cross_split_duplicate_groups": cross_split_dups,
            "label_conflict_groups_all_excluded": conflict_groups,
            "same_label_groups_kept_one": same_label_groups,
            "total_excluded_images": len(excluded_rows),
            "excluded_by_split": dict(excluded_counts_by_split),
            "total_clean_images": len(records) - len(excluded_rows),
        },
        "clean_split_counts": dict(kept_counts),
        "cnn64_v2_recheck_on_clean_val": {
            "checkpoint": str(CNN64_V2_PT),
            "v2_seed": int(ck["seed"]),
            "at_fixed_thr_0p50": m_thr05,
            "at_val_selected_thr_fpr_le_0p0442": {"feasible": opt_feas, "metrics": m_opt},
            "per_subject_at_0p50": per_sub,
            "subgroups_at_0p50": subgroups,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "m1_clean_audit_and_cnn64_v2_baseline.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== M1 CLEAN AUDIT & CNN64 v2 BASELINE ON CLEAN VAL ===")
    print(json.dumps({
        "duplicate_audit": audit_summary["duplicate_audit_byte_plus_pixel"],
        "clean_split_counts": audit_summary["clean_split_counts"],
        "cnn64_v2_clean_val_thr05": m_thr05,
        "cnn64_v2_clean_val_opt": m_opt,
        "elapsed_s": audit_summary["elapsed_s"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
