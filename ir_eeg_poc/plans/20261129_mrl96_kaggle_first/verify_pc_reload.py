"""Verify Kaggle-trained MRL best.pt reloads cleanly on local PC CPU and reproduces
Kaggle's saved val_predictions.csv within tolerance on the exact clean VAL set (19,875 images).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_mrl96 import (
    MRLAugmentDataset,
    build_model,
    evaluate_logits,
    load_clean_mrl_dev_from_zip,
)

DEFAULT_ZIP = Path(r"D:\test_cam\ir_eeg_poc\data\external\public_eye_20261119\mrl\mrlEyes_2018_01.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True, help="Downloaded run dir containing best.pt & val_predictions.csv")
    ap.add_argument("--zip-path", type=str, default=str(DEFAULT_ZIP))
    ap.add_argument("--tol", type=float, default=1e-3, help="Max allowed prob abs diff CPU vs Kaggle CUDA/AMP")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    arch = ck["arch"]
    meta = ck["model_meta"]
    mod, _ = build_model(arch, pretrained=False, dropout=0.25)
    mod.load_state_dict(ck["state_dict"], strict=True)
    mod.eval()

    data = load_clean_mrl_dev_from_zip(Path(args.zip_path), exclude_test=True)
    va_m = data["splits"] == "validation"
    X_va = (data["X96"] if "96" in arch else data["X64"])[va_m]
    y_va = data["y_closed"][va_m]
    va_members = data["meta_df"].loc[va_m, "zip_member"].to_numpy()

    ref_df = pd.read_csv(run_dir / "val_predictions.csv", encoding="utf-8-sig")
    assert np.array_equal(va_members, ref_df["zip_member"].to_numpy()), "VAL sample ordering mismatch!"

    ds_va = MRLAugmentDataset(X_va, y_va, train=False, norm_mean=meta["norm_mean"], norm_std=meta["norm_std"], max_shift_px=0)
    loader = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0)
    logits_pc, _ = evaluate_logits(mod, loader, torch.device("cpu"))
    probs_pc = 1.0 / (1.0 + np.exp(-np.clip(logits_pc, -30.0, 30.0)))
    probs_kg = ref_df["prob_raw"].to_numpy(dtype=np.float64)

    max_diff = float(np.max(np.abs(probs_pc - probs_kg)))
    mean_diff = float(np.mean(np.abs(probs_pc - probs_kg)))
    passed = bool(max_diff <= args.tol)
    out = {
        "run_dir": str(run_dir),
        "arch": arch,
        "n_val": int(len(probs_pc)),
        "max_abs_prob_diff_pc_vs_kaggle": round(max_diff, 6),
        "mean_abs_prob_diff_pc_vs_kaggle": round(mean_diff, 6),
        "tolerance": args.tol,
        "passed": passed,
    }
    (run_dir / "pc_reload_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert passed, f"PC reload diff {max_diff} exceeds tolerance {args.tol}"


if __name__ == "__main__":
    main()
