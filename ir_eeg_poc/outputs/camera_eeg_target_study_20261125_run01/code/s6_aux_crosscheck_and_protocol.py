"""Auxiliary descriptive cross-check (Plan Section 3.4 & 9.3):
Match historical 247 O windows to nearest DEV PVT stimulus within +/- 5.0 s (leave unmatched as missing; NEVER interpolate!).
Also inspect exact feature weights of final locked A3_temporal_split_lr and per-person breakdown for FINAL_REPORT.md.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"


def main():
    # 1. Auxiliary O cross-check on DEV outer predictions
    with (OUT / "s3_camera" / "camera_paired_predictions.csv").open(encoding="utf-8-sig", newline="") as fh:
        cam_preds = list(csv.DictReader(fh))
    by_key = defaultdict(list)
    for r in cam_preds:
        by_key[r["key"]].append((float(r["stim_s"]), float(r["prob_A3_temporal_split_lr"]), int(r["pred_A3_temporal_split_lr"]), float(r["local_rt_s"]), int(r["y_pvt_lapse500"])))

    o_wins = json.loads((ROOT / "outputs/eye_learning_20261117_run02/current_O_final/windows.json").read_text(encoding="utf-8"))
    matched_by_o = defaultdict(list)
    unmatched = 0
    for w in o_wins:
        key = w["key"]
        end_s = float(w["end"])
        cands = by_key.get(key, [])
        best = None
        for st, prob, pred, rt, y_l in cands:
            dist = abs(st - end_s)
            if dist <= 5.0 and (best is None or dist < best[0]):
                best = (dist, st, prob, pred, rt, y_l)
        if best is None:
            unmatched += 1
        else:
            matched_by_o[int(w["label"])].append(best)

    aux_o = {"rule": "nearest_DEV_PVT_stimulus_within_5.0s_of_O_window_end_no_interpolation", "total_O247_windows": len(o_wins), "unmatched_no_synced_stim_within_5s": unmatched, "by_O_class": {}}
    print("=== Auxiliary O-247 Cross-check (matched within +/-5s to synced DEV PVT stimuli) ===", flush=True)
    for o_cls in (0, 1, 2):
        arr = matched_by_o[o_cls]
        if arr:
            probs = [x[2] for x in arr]
            preds = [x[3] for x in arr]
            rts = [x[4] for x in arr]
            lapses = [x[5] for x in arr]
            info = {
                "n_matched": len(arr),
                "mean_A3_lapse_prob": round(float(np.mean(probs)), 4),
                "A3_pred_pos_rate": round(float(np.mean(preds)), 4),
                "true_pvt_lapse500_rate": round(float(np.mean(lapses)), 4),
                "median_true_rt_s": round(float(np.median(rts)), 4),
            }
            aux_o["by_O_class"][f"O{o_cls}"] = info
            print(f"  O{o_cls}: n={len(arr):3d} | mean_A3_prob={info['mean_A3_lapse_prob']:.3f} | A3_pred_pos={100*info['A3_pred_pos_rate']:5.1f}% | true_PVT_lapse={100*info['true_pvt_lapse500_rate']:5.1f}% | med_RT={info['median_true_rt_s']:.3f}s", flush=True)
    print(f"  Unmatched O windows (e.g. session 4-2 sync_uncertain or >5s from stimulus): {unmatched}/{len(o_wins)}", flush=True)

    (OUT / "s6_final" / "auxiliary_O_crosscheck.json").write_text(json.dumps(aux_o, indent=2), encoding="utf-8")

    # 2. Inspect locked A3 feature weights & results summary
    obj = joblib.load(OUT / "s6_final" / "final_locked_camera_A.joblib")
    coefs = list(zip(obj["feature_names"], obj["clf"].coef_[0].tolist()))
    coefs_sorted = sorted(coefs, key=lambda x: abs(x[1]), reverse=True)
    print("\n=== Final Locked Camera_A (A3_temporal_split_lr) Standardized Weights ===", flush=True)
    print(f"  Threshold={obj['threshold']}, Intercept={obj['clf'].intercept_[0]:.4f}", flush=True)
    for name, c in coefs_sorted:
        print(f"  {name:26s}: {c:+.4f}", flush=True)

    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    print("\n=== S4 Per-Person Table (A vs B vs T on paired 2502) ===", flush=True)
    print("  Teacher vs A counts:", res["teacher_vs_A_person_counts"], flush=True)
    print("  Fusion weights (mean across 13 folds):",
          "coef_cam=", round(float(np.mean([f["coef_camera"] for f in res["fusion_weights_per_fold"]])), 3),
          "coef_eeg=", round(float(np.mean([f["coef_eeg"] for f in res["fusion_weights_per_fold"]])), 3), flush=True)
    for d in res["teacher_vs_A_per_person_deltas"]:
        print(f"  P{d['subject']:2d}: A_BA={d['A_ba']:.4f} -> T_BA={d['Teacher_ba']:.4f} (delta={d['delta_ba']:+.4f}) | A_Brier={d['A_brier']:.4f} -> T_Brier={d['Teacher_brier']:.4f}", flush=True)

    # Also write protocol.json (Plan Section 11.2)
    protocol = {
        "study_id": "camera_eeg_target_study_20261125_run01",
        "target_contract_file": "target_contract.json",
        "eye_protocol_file": "eye_protocol.json",
        "split_manifest_file": "split_manifest.json",
        "run_budget_file": "run_budget.json",
        "eeg_filter_spec_file": "s4_eeg/eeg_filter_spec.json",
        "cui_channel_mapping_file": "channel_mapping.json",
        "camera_A_protocol": {
            "candidates": ["A0_prior", "A_pure_quality_only", "A_quality_plus_disagree", "A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr", "A4_1dcnn (seeds 11, 29)"],
            "inner_validation": "Identical 3-fold 12-subject OOF CV across all candidates (fixed bug where A4 originally used max-epoch on 1 inner fold).",
            "selected_camera_A": res["camera_A_selected"],
            "regularization": "L2 LogisticRegression C=1.0, lbfgs, person-then-class sample weighting, train-only median imputation and StandardScaler.",
        },
        "eeg_and_teacher_protocol": {
            "eeg_candidates": ["E0_long_30s_lr", "E0_short_3s_grid_lr", "E1_cnn_scratch (seeds 11, 29)", "E2_cnn_cui_pretrain (seeds 11, 29)"],
            "cnn_architecture": "Conv1d(5,4,k=1) -> Conv1d(4,8,k=64,groups=4) -> ReLU -> BatchNorm1d(8,track_running_stats=True) -> GAP -> Linear(8,2)",
            "cnn_budget": "max 50 epochs, early stopping patience 8, Adam lr=1e-3, wd=1e-4, batch_size=64, seeds=[11,29]",
            "fusion_teacher": "LogisticRegression(C=1.0) trained strictly on inner-OOF logits of Camera_A and EEG_B (never in-sample predictions).",
            "s5_distillation_gate": "delta_person_BA >= +0.03, delta_person_Brier <= 0, delta_person_recall >= -0.02, delta_person_FPR <= +0.02, same direction both seeds if NN.",
            "s5_executed": res["S5_distillation"]["executed"],
        },
        "final_lock_file": "final_lock.json",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved auxiliary_O_crosscheck.json & protocol.json!", flush=True)


if __name__ == "__main__":
    main()
