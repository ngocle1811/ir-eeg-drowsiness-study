"""S6: Lock final model(s) into final_lock.json, unlock Person 1 ONCE after lock, evaluate locked model(s) on Person 1,
run standalone independent reload verification (confirming zero EEG/label/metadata dependency at inference!),
and generate summary figures for the final report.
"""
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyedflib
import torch
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from s0_run_audit import nearest_indices, parse_pvt_file
from s0_verify_sync import find_falling_crossings
from s2_verify_and_select_yunet import DATA, MODELS_DIR, OUT, decode_eye_events_s2
from s3_extract_camera_features_and_train import (
    A1_EAR_NAMES,
    A2_EYE_NAMES,
    A3_TEMP_NAMES,
    A4_SEQ_CHANNELS,
    A_QUAL_NAMES,
    CameraA4CNN1D,
    extract_window_camera_features,
    impute_and_scale_apply,
    impute_and_scale_fit,
    predict_a4,
    train_a4_cnn,
)
from s4_cui_external_and_pretrain import select_threshold_s9
from s4_extract_drozy_eeg import DECIM, EEG_CHS, FS_OUT, abs_logpower, build_causal_filter
from s4_teacher_and_s5_distill import (
    clip_logit,
    fit_camera_component,
    fit_eeg_component,
    fit_soft_logistic,
    predict_soft_logistic,
)
from s4_train_drozy_eeg import compute_person_class_weights

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
S3_DIR = OUT / "s3_camera"
S4_DIR = OUT / "s4_eeg"
S5_DIR = OUT / "s5_distill"
S6_DIR = OUT / "s6_final"
S6_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fit_final_locked_dev_models(results, cam_npz, eeg_npz, contract):
    """Fit final locked model(s) on ALL 13 DEV subjects (2..14 ONLY) using locked threshold from DEV 13-fold LOPO OOF.
    NEVER touches Person 1!"""
    cam_name = results["camera_A_selected"]
    eeg_name = results["eeg_B_selected"]
    s5_ran = results["S5_distillation"]["executed"]

    # Align paired DEV set
    eeg_map = {str(sid): i for i, sid in enumerate(eeg_npz["sample_ids"])}
    ck, ek = [], []
    for ci, sid in enumerate(cam_npz["sample_ids"]):
        if str(sid) in eeg_map:
            ck.append(ci)
            ek.append(eeg_map[str(sid)])
    ck = np.array(ck, int); ek = np.array(ek, int)

    subjects = cam_npz["subjects"][ck]
    y = cam_npz["y"][ck]
    assert 1 not in set(subjects.tolist()), "Person 1 MUST NOT be in DEV fit!"

    # Select final locked decision threshold strictly from DEV 13-fold outer OOF predictions in predictions.csv!
    with (OUT / "predictions.csv").open(encoding="utf-8-sig", newline="") as fh:
        dev_preds = list(csv.DictReader(fh))
    y_dev = np.array([int(r["y_true"]) for r in dev_preds], dtype=int)
    s_dev = np.array([int(r["subject"]) for r in dev_preds], dtype=int)
    pA_dev = np.array([float(r["prob_A"]) for r in dev_preds], dtype=float)
    thr_A_lock, meets_A_lock, vm_A_lock = select_threshold_s9(y_dev, pA_dev, s_dev)

    # Fit final Camera_A on ALL 13 DEV subjects
    cam_map = {
        "A1_ear_pfld_lr": (cam_npz["X_a1"][ck], A1_EAR_NAMES),
        "A2_eye_prob_lr": (cam_npz["X_a2"][ck], A2_EYE_NAMES),
        "A3_temporal_split_lr": (cam_npz["X_a3"][ck], A3_TEMP_NAMES),
    }

    locked_artifacts = {}
    if cam_name in cam_map:
        X_cam, feat_names = cam_map[cam_name]
        med, sc, X_s = impute_and_scale_fit(X_cam)
        w = compute_person_class_weights(y, subjects)
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=0).fit(X_s, y, sample_weight=w)
        p_A_artifact = S6_DIR / "final_locked_camera_A.joblib"
        joblib.dump({
            "model_role": "Camera_A",
            "model_name": cam_name,
            "feature_names": feat_names,
            "median": med,
            "scaler": sc,
            "clf": clf,
            "threshold": thr_A_lock,
            "train_subjects": sorted(set(subjects.tolist())),
            "n_train": int(len(y)),
            "camera_only_inference": True,
        }, p_A_artifact)
        locked_artifacts["Camera_A"] = {
            "path": str(p_A_artifact),
            "sha256": sha256_file(p_A_artifact),
            "model_name": cam_name,
            "threshold": thr_A_lock,
            "dev_oof_meets_ops_80_20": bool(meets_A_lock),
            "feature_names": feat_names,
        }
    else:
        # A4 1D-CNN final fit (use subjects 2..11 train, 12..14 val for early stop — strictly DEV only)
        X_seq = cam_npz["X_a4"][ck]
        tr_m = np.isin(subjects, list(range(2, 12)))
        va_m = np.isin(subjects, [12, 13, 14])
        seed_a = 29 if cam_name.endswith("seed29") else 11
        mod, mn, sd, thr_a4, meets_a4, ep, _, _ = train_a4_cnn(
            X_seq[tr_m], y[tr_m], subjects[tr_m], X_seq[va_m], y[va_m], subjects[va_m], seed=seed_a
        )
        p_A_artifact = S6_DIR / "final_locked_camera_A.pt"
        torch.save({
            "model_role": "Camera_A",
            "model_name": cam_name,
            "state_dict": mod.state_dict(),
            "ch_mean": mn, "ch_std": sd,
            "threshold": thr_A_lock,
            "best_epoch": ep,
            "train_subjects": sorted(set(subjects.tolist())),
            "camera_only_inference": True,
        }, p_A_artifact)
        locked_artifacts["Camera_A"] = {
            "path": str(p_A_artifact),
            "sha256": sha256_file(p_A_artifact),
            "model_name": cam_name,
            "threshold": thr_A_lock,
            "dev_oof_meets_ops_80_20": bool(meets_A_lock),
            "channels": A4_SEQ_CHANNELS,
        }

    # If S5 ran, also lock Student C fitted on all 13 DEV subjects using DEV outer teacher predictions as OOF!
    if s5_ran:
        pC_dev = np.array([float(r["prob_C"]) for r in dev_preds], dtype=float)
        thr_C_lock, meets_C_lock, _ = select_threshold_s9(y_dev, pC_dev, s_dev)
        best_t_col = "prob_T" if results["best_teacher_role_by_inner_val"] == "T" else "prob_B"
        p_teacher_dev_oof = np.array([float(r[best_t_col]) for r in dev_preds], dtype=float)
        alpha = float(contract["evaluation_and_gates"]["distillation_alpha_fixed"])
        q_dev = (1.0 - alpha) * y.astype(np.float64) + alpha * p_teacher_dev_oof
        if cam_name in cam_map:
            X_cam, feat_names = cam_map[cam_name]
            med, sc, X_s = impute_and_scale_fit(X_cam)
            w = compute_person_class_weights(y, subjects)
            sm = fit_soft_logistic(X_s, q_dev, w, C=1.0)
            p_C_artifact = S6_DIR / "final_locked_student_C.joblib"
            joblib.dump({
                "model_role": "Student_C",
                "model_name": f"C_student_{cam_name}",
                "feature_names": feat_names,
                "median": med, "scaler": sc, "soft_lr": sm,
                "threshold": thr_C_lock, "alpha": alpha,
                "train_subjects": sorted(set(subjects.tolist())),
                "camera_only_inference": True,
            }, p_C_artifact)
            locked_artifacts["Student_C"] = {
                "path": str(p_C_artifact),
                "sha256": sha256_file(p_C_artifact),
                "model_name": f"C_student_{cam_name}",
                "threshold": thr_C_lock,
                "dev_oof_meets_ops_80_20": bool(meets_C_lock),
                "alpha": alpha,
            }

    # Write final_lock.json BEFORE unlocking Person 1!
    eye_proto = json.loads((OUT / "eye_protocol.json").read_text(encoding="utf-8"))
    lock_doc = {
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked_before_opening_person_1": True,
        "target_contract_sha256": sha256_file(OUT / "target_contract.json"),
        "eye_protocol_sha256": sha256_file(OUT / "eye_protocol.json"),
        "split_manifest_sha256": sha256_file(OUT / "split_manifest.json"),
        "results_dev_sha256": sha256_file(OUT / "results.json"),
        "target": contract["primary_target"]["name"],
        "sample_unit": contract["primary_target"]["sample_and_decision_unit"],
        "dev_subjects_trained": sorted(set(subjects.tolist())),
        "holdout_subject_to_evaluate_once": [1],
        "holdout_independence_status": "held_out_from_new_development_cycle_not_previously_unseen_see_holdout_history_audit",
        "eye_models_locked": eye_proto["models_locked"],
        "yunet_threshold_locked": eye_proto["locked_yunet_threshold"],
        "eye_sampling_cadence": "uniform15hz (stride=1 for 15fps, stride=2 for 30fps)",
        "history_seconds": 30.0,
        "min_eye_coverage_30s": 0.80,
        "hysteresis_and_gap_rule": "enter>0.60, exit<0.40, gap_limit=2.5*d, unknown never counted as closed",
        "s5_distillation_executed": s5_ran,
        "final_primary_model_role": "Student_C" if results["S5_distillation"].get("keep_student_C") else "Camera_A",
        "locked_models": locked_artifacts,
        "hardware_scope_disclaimer": "Desktop CPU evaluation ONLY; INT8 quantization and ESP32-P4 latency/RAM NOT measured in this study.",
    }
    (OUT / "final_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("LOCKED final_lock.json BEFORE opening Person 1!", flush=True)
    return lock_doc


def evaluate_holdout_person1(lock_doc):
    """ONLY called AFTER final_lock.json is written! Extracts Person 1 (1-1, 1-2, 1-3) and evaluates locked models ONCE."""
    assert (OUT / "final_lock.json").exists(), "final_lock.json must exist before touching Person 1!"

    # 1. Extract Person 1 eye traces using locked s2_bench_and_extract.py --holdout-s6-unlock
    print("\n--- Unlocking Person 1 (1-1, 1-2, 1-3) AFTER final_lock.json ---", flush=True)
    cmd = [
        sys.executable, "-u", str(OUT / "code" / "s2_bench_and_extract.py"),
        "--mode", "uniform15hz", "--workers", "3", "--holdout-s6-unlock",
    ]
    subprocess.run(cmd, check=True)

    # 2. Check Person 1 sync & PVT-RT labels
    kss_mat = np.loadtxt(DATA / "KSS.txt", dtype=int)
    p1_sync_info = {}
    p1_samples = []
    p1_excl = Counter()

    for sess in (1, 2, 3):
        key = f"1-{sess}"
        kss_val = int(kss_mat[0, sess - 1])
        ts_arr = np.loadtxt(DATA / "timestamps" / f"{key}.txt")
        vid_s = ts_arr[:, -1] / 1000.0
        fps = round(1000.0 / float(np.median(np.diff(ts_arr[:, -1]))), 1)
        _, events, anom = parse_pvt_file(DATA / "pvt-rt" / f"{key}.csv")
        stims = np.array([e["stim_s"] for e in events if e["valid"]])
        resps = np.array([e["resp_s"] for e in events if e["valid"]])

        # Sync check
        f = pyedflib.EdfReader(str(DATA / "psg" / f"{key}.edf"))
        labels = f.getSignalLabels()
        cs = f.readSignal(labels.index("Cam-Sync"))
        cs_fs = f.getSampleFrequency(labels.index("Cam-Sync"))
        cs_edges = (np.flatnonzero(np.diff(cs > 0) != 0) + 1) / cs_fs
        cix = nearest_indices(cs_edges, vid_s)
        cdelta = (cs_edges[cix] - vid_s) * 1000.0
        cam_med = float(np.median(cdelta)); cam_p95 = float(np.quantile(np.abs(cdelta), 0.95))
        cam_uniq = float(len(np.unique(cix)) / len(vid_s))

        ps = f.readSignal(labels.index("PVT"))
        ps_fs = f.getSampleFrequency(labels.index("PVT"))
        resp_edges = find_falling_crossings(ps, ps_fs, -1000.0, min_gap_s=0.5)
        rix = nearest_indices(resp_edges, resps)
        rdelta = (resp_edges[rix] - resps) * 1000.0
        resp_p95 = float(np.quantile(np.abs(rdelta), 0.95))
        resp_uniq = float(len(np.unique(rix)) / len(resps))
        f.close()

        sync_ok = bool(abs(cam_med) <= 20.0 and cam_p95 <= 30.0 and cam_uniq >= 0.95 and resp_p95 <= 30.0 and resp_uniq >= 0.95)
        p1_sync_info[key] = {
            "kss": kss_val, "fps": fps, "n_stims": len(events), "anomalies": anom,
            "cam_med_ms": round(cam_med, 2), "cam_p95_ms": round(cam_p95, 2), "cam_uniq": round(cam_uniq, 4),
            "resp_p95_ms": round(resp_p95, 2), "resp_uniq": round(resp_uniq, 4), "sync_ok": sync_ok,
        }

        tr_npz = np.load(OUT / "s2_eye_traces" / f"{key}.npz")
        trace = {k: tr_npz[k] for k in tr_npz.files}

        for e in events:
            if not e["valid"]:
                p1_excl["invalid_rt"] += 1
                continue
            stim_s = float(e["stim_s"])
            rt_s = float(e["rt_s"])
            y_cls = int(rt_s >= 0.500)
            if stim_s < 30.0:
                p1_excl["excluded_lt_30s"] += 1
                continue
            feats = extract_window_camera_features(trace, stim_s)
            cov = feats["cov_30s"] if feats is not None else 0.0
            if feats is None or cov < 0.80:
                p1_excl["excluded_eye_cov_lt_80"] += 1
                continue
            p1_excl["eligible"] += 1
            p1_samples.append({
                "sample_id": f"drozy_{key}_stim{int(e['idx']):03d}",
                "subject": 1, "session": sess, "key": key, "kss": kss_val, "fps": fps,
                "stim_s": round(stim_s, 4), "local_rt_s": round(rt_s, 4), "y_true": y_cls,
                "eye_cov_30s": round(cov, 4), "sync_ok": sync_ok,
                "feats": feats,
            })

    print("Person 1 sync & counts:", json.dumps(p1_sync_info, indent=2), flush=True)
    print("Person 1 exclusion counts:", dict(p1_excl), flush=True)

    # 3. Run LOCKED Camera_A (and Student_C if locked) on Person 1 — NO RETRAINING!
    y1 = np.array([s["y_true"] for s in p1_samples], dtype=int)
    print(f"Person 1 eligible stimuli: N={len(y1)}, class_0={int((y1==0).sum())}, class_1={int((y1==1).sum())}", flush=True)

    def score_locked_artifact(art_info, samples_list):
        p = Path(art_info["path"])
        mname = art_info["model_name"]
        thr = float(art_info["threshold"])
        if p.suffix == ".joblib":
            obj = joblib.load(p)
            fk = "f_a1" if "A1_" in mname else ("f_a2" if "A2_" in mname else "f_a3")
            X = np.stack([s["feats"][fk] for s in samples_list])
            Xs = impute_and_scale_apply(X, obj["median"], obj["scaler"])
            if "soft_lr" in obj:
                probs = predict_soft_logistic(obj["soft_lr"], Xs)
            else:
                probs = obj["clf"].predict_proba(Xs)[:, 1]
        else:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            mod = CameraA4CNN1D(in_ch=7)
            mod.load_state_dict(ck["state_dict"])
            X = np.stack([s["feats"]["seq_a4"] for s in samples_list])
            probs = predict_a4(mod, X, ck["ch_mean"], ck["ch_std"])
        preds = (probs >= thr).astype(int)
        return probs, preds, thr

    p1_eval = {"sync_info": p1_sync_info, "exclusion_counts": dict(p1_excl), "n_eligible": int(len(y1)), "n_pos": int((y1 == 1).sum()), "n_neg": int((y1 == 0).sum()), "models": {}}
    pred_out_rows = [{k: v for k, v in s.items() if k != "feats"} for s in p1_samples]

    for role, art_info in lock_doc["locked_models"].items():
        probs, preds, thr = score_locked_artifact(art_info, p1_samples)
        tp = int(((y1 == 1) & (preds == 1)).sum())
        fn = int(((y1 == 1) & (preds == 0)).sum())
        tn = int(((y1 == 0) & (preds == 0)).sum())
        fp = int(((y1 == 0) & (preds == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
        ba = 0.5 * (rec + spec) if (rec is not None and spec is not None) else None
        auc = float(roc_auc_score(y1, probs)) if len(np.unique(y1)) == 2 else None
        br = float(np.mean((probs - y1) ** 2))
        by_sess = {}
        for sk in ("1-1", "1-2", "1-3"):
            sm = np.array([s["key"] == sk for s in p1_samples])
            if sm.sum() > 0:
                by_sess[sk] = {
                    "n": int(sm.sum()), "n_pos": int(y1[sm].sum()),
                    "mean_prob": round(float(probs[sm].mean()), 4),
                    "pred_pos": int(preds[sm].sum()),
                    "brier": round(float(np.mean((probs[sm] - y1[sm]) ** 2)), 4),
                }
        p1_eval["models"][role] = {
            "model_name": art_info["model_name"], "threshold": thr,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "recall": round(rec, 4) if rec is not None else None,
            "fpr": round(1.0 - spec, 4) if spec is not None else None,
            "balanced_accuracy": round(ba, 4) if ba is not None else None,
            "roc_auc": round(auc, 4) if auc is not None else None,
            "brier": round(br, 4),
            "by_session": by_sess,
        }
        for i in range(len(pred_out_rows)):
            pred_out_rows[i][f"prob_{role}"] = round(float(probs[i]), 6)
            pred_out_rows[i][f"pred_{role}"] = int(preds[i])
        print(f"  Person 1 [{role} / {art_info['model_name']}]: BA={p1_eval['models'][role]['balanced_accuracy']}, rec={p1_eval['models'][role]['recall']}, fpr={p1_eval['models'][role]['fpr']}, brier={p1_eval['models'][role]['brier']}, AUC={p1_eval['models'][role]['roc_auc']} | TP={tp} FN={fn} TN={tn} FP={fp}", flush=True)

    with (S6_DIR / "holdout_person1_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_out_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_out_rows)
    (S6_DIR / "holdout_person1_results.json").write_text(json.dumps(p1_eval, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Save 5 reference camera-only input/output test vectors for independent reload verification!
    primary_role = lock_doc["final_primary_model_role"]
    art = lock_doc["locked_models"][primary_role]
    mname = art["model_name"]
    fk = "f_a1" if "A1_" in mname else ("f_a2" if "A2_" in mname else ("f_a3" if "A3_" in mname else "seq_a4"))
    ref_indices = np.linspace(0, len(p1_samples) - 1, min(5, len(p1_samples)), dtype=int)
    ref_vectors = []
    for ri in ref_indices:
        s = p1_samples[ri]
        ref_vectors.append({
            "sample_id": s["sample_id"],
            "camera_input_feature_key": fk,
            "camera_input_array": np.where(np.isfinite(s["feats"][fk]), s["feats"][fk], None).tolist(),
            "expected_prob": pred_out_rows[ri][f"prob_{primary_role}"],
            "expected_pred": pred_out_rows[ri][f"pred_{primary_role}"],
        })
    (S6_DIR / "reference_io_examples.json").write_text(json.dumps({
        "model_role": primary_role,
        "model_path": art["path"],
        "model_sha256": art["sha256"],
        "threshold": art["threshold"],
        "examples": ref_vectors,
    }, indent=2), encoding="utf-8")
    return p1_eval


def write_and_run_standalone_reload_verifier():
    """Plan Section 10 step 5: Independent standalone script confirming camera-only reload & exact numerical reproduction."""
    verifier_code = r'''"""Standalone independent reload verifier for the locked camera-only model.
Imports ONLY standard libraries + numpy/joblib/scipy/torch (NO EEG, NO pyedflib, NO label/metadata files!).
"""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit

OUT = Path(__file__).resolve().parent.parent
S6 = OUT / "s6_final"


def main():
    ref = json.loads((S6 / "reference_io_examples.json").read_text(encoding="utf-8"))
    model_path = Path(ref["model_path"])
    actual_sha = hashlib.file_digest(model_path.open("rb"), "sha256").hexdigest()
    assert actual_sha == ref["model_sha256"], f"SHA mismatch: {actual_sha}"

    max_diff = 0.0
    all_pred_match = True
    if model_path.suffix == ".joblib":
        obj = joblib.load(model_path)
        assert obj.get("camera_only_inference") is True
        med = obj["median"]
        sc = obj["scaler"]
        thr = float(obj["threshold"])
        for ex in ref["examples"]:
            arr = np.array([np.nan if v is None else float(v) for v in ex["camera_input_array"]], dtype=np.float64)[None, :]
            arr_imp = np.where(np.isfinite(arr), arr, med[None, :])
            arr_s = sc.transform(arr_imp)
            if "soft_lr" in obj:
                sm = obj["soft_lr"]
                prob = float(expit(arr_s @ sm["beta"] + sm["intercept"])[0])
            else:
                prob = float(obj["clf"].predict_proba(arr_s)[0, 1])
            pred = int(prob >= thr)
            diff = abs(prob - float(ex["expected_prob"]))
            max_diff = max(max_diff, diff)
            all_pred_match = all_pred_match and (pred == int(ex["expected_pred"]))
            print(f"  {ex['sample_id']}: reloaded_prob={prob:.6f} vs expected={ex['expected_prob']:.6f} (diff={diff:.2e}), pred_match={pred == ex['expected_pred']}")
    else:
        import torch
        from torch import nn
        class _A4(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Conv1d(7, 8, 3, padding=1), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1), nn.ReLU())
                self.fc = nn.Linear(8, 2)
            def forward(self, x):
                return self.fc(self.net(x).mean(dim=-1))
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        assert ck.get("camera_only_inference") is True
        mod = _A4(); mod.load_state_dict(ck["state_dict"]); mod.eval()
        mn, sd, thr = ck["ch_mean"], ck["ch_std"], float(ck["threshold"])
        for ex in ref["examples"]:
            arr = np.array([[np.nan if v is None else float(v) for v in row] for row in ex["camera_input_array"]], dtype=np.float32)[None, :, :]
            xn = np.where(np.isfinite((arr - mn) / sd), (arr - mn) / sd, 0.0).astype(np.float32)
            with torch.no_grad():
                prob = float(torch.softmax(mod(torch.from_numpy(xn)), dim=-1)[0, 1])
            pred = int(prob >= thr)
            diff = abs(prob - float(ex["expected_prob"]))
            max_diff = max(max_diff, diff)
            all_pred_match = all_pred_match and (pred == int(ex["expected_pred"]))
            print(f"  {ex['sample_id']}: reloaded_prob={prob:.6f} vs expected={ex['expected_prob']:.6f} (diff={diff:.2e}), pred_match={pred == ex['expected_pred']}")

    assert max_diff < 1e-5 and all_pred_match, f"Reload verification failed: max_diff={max_diff}, match={all_pred_match}"
    res = {
        "status": "PASSED",
        "model_path": str(model_path),
        "sha256_verified": actual_sha,
        "n_examples_verified": len(ref["examples"]),
        "max_abs_prob_diff": max_diff,
        "all_decisions_exact_match": all_pred_match,
        "depends_on_eeg_or_labels": False,
    }
    (S6 / "reload_verification.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("STANDALONE RELOAD VERIFICATION PASSED:", json.dumps(res))


if __name__ == "__main__":
    main()
'''
    vpath = OUT / "code" / "s6_standalone_reload_verify.py"
    vpath.write_text(verifier_code, encoding="utf-8")
    subprocess.run([sys.executable, "-u", str(vpath)], check=True)


def generate_summary_figures(s3_res, s4_res, results, p1_eval):
    fig_dir = S6_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Figure 1: Model comparison bar chart (Camera A0..A4, EEG E0..E2, Teacher T, Student C if run)
    labels, pbas, briers = [], [], []
    cam_sum = s3_res["paired_cam_eeg"]["summary"]
    for k, lbl in [
        ("A0_prior", "A0\n(Prior)"),
        ("A_pure_quality_only", "A_qual\n(Pure QC)"),
        ("A1_ear_pfld_lr", "A1\n(EAR PFLD)"),
        ("A2_eye_prob_lr", "A2\n(Eye Prob)"),
        ("A3_temporal_split_lr", "A3\n(Temporal)"),
        ("A4_1dcnn_seed11", "A4 CNN\n(s11)"),
        ("A4_1dcnn_seed29", "A4 CNN\n(s29)"),
    ]:
        labels.append(lbl); pbas.append(cam_sum[k]["person_ba"]); briers.append(cam_sum[k]["person_brier"])

    eeg_sum = s4_res["summary"]
    for k, lbl in [
        ("E0_long_30s_lr", "E0-long\n(30s)"),
        ("E0_short_3s_grid_lr", "E0-short\n(3s grid)"),
        ("E1_cnn_scratch_last3s_seed11", "E1 CNN\n(s11)"),
        ("E2_cnn_cui_last3s_seed11", "E2 Cui\n(s11)"),
    ]:
        labels.append(lbl); pbas.append(eeg_sum[k]["person_ba"]); briers.append(eeg_sum[k]["person_brier"])

    labels.append("T Fusion\n(Cam+EEG)")
    pbas.append(results["paired_outer_summary"]["T"]["person_ba"])
    briers.append(results["paired_outer_summary"]["T"]["person_brier"])
    if results["S5_distillation"]["executed"]:
        labels.append("C Student\n(Distill)")
        pbas.append(results["S5_distillation"]["student_C_summary"]["person_ba"])
        briers.append(results["S5_distillation"]["student_C_summary"]["person_brier"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    x = np.arange(len(labels))
    colors = ["#999999", "#bbbbbb"] + ["#2b7bba"] * 5 + ["#e67e22"] * 4 + ["#27ae60"] + (["#8e44ad"] if results["S5_distillation"]["executed"] else [])
    ax1.bar(x, pbas, color=colors)
    ax1.axhline(0.5, ls="--", color="gray", lw=0.9)
    ax1.set_ylim(0.35, 0.90)
    ax1.set_ylabel("Person-Balanced Accuracy")
    ax1.set_title("So sánh mô hình Camera (A), EEG (E) và Thầy ghép (T) trên 13 người phát triển (PVT Lapse >= 500 ms)")
    for xi, v in zip(x, pbas):
        ax1.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax2.bar(x, briers, color=colors)
    ax2.set_ylabel("Person-Mean Brier (thấp hơn tốt hơn)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    for xi, v in zip(x, briers):
        ax2.text(xi, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(str(fig_dir / "fig1_model_comparison.png"), dpi=140)
    plt.close(fig)

    # Figure 2: Per-person BA comparison (Camera A vs EEG B vs Teacher T)
    deltas = results["teacher_vs_A_per_person_deltas"]
    subs = [d["subject"] for d in deltas]
    a_bas = [d["A_ba"] if d["A_ba"] is not None else 0 for d in deltas]
    t_bas = [d["Teacher_ba"] if d["Teacher_ba"] is not None else 0 for d in deltas]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(subs))
    w = 0.35
    ax.bar(x - w / 2, a_bas, width=w, label=f"Camera A ({results['camera_A_selected']})", color="#2b7bba")
    ax.bar(x + w / 2, t_bas, width=w, label=f"Teacher {results['best_teacher_role_by_inner_val']}", color="#27ae60")
    ax.axhline(0.5, ls="--", color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"P{s}" for s in subs])
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("Balanced Accuracy theo từng người")
    ax.set_title("Độ đúng cân bằng từng người phát triển: Camera A so với Thầy tốt nhất")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(fig_dir / "fig2_per_person_A_vs_teacher.png"), dpi=140)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    contract = json.loads((OUT / "target_contract.json").read_text(encoding="utf-8"))
    s3_res = json.loads((S3_DIR / "camera_results.json").read_text(encoding="utf-8"))
    s4_res = json.loads((S4_DIR / "eeg_only_results.json").read_text(encoding="utf-8"))
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    cam_npz = np.load(S3_DIR / "camera_features_joint_dev.npz", allow_pickle=False)
    eeg_npz = np.load(S4_DIR / "drozy_dev_eeg_cache.npz", allow_pickle=False)

    # 1. Lock BEFORE touching Person 1
    lock_doc = fit_final_locked_dev_models(results, cam_npz, eeg_npz, contract)

    # 2. Evaluate Person 1 ONCE after final_lock.json
    p1_eval = evaluate_holdout_person1(lock_doc)

    # 3. Standalone independent reload verification
    write_and_run_standalone_reload_verifier()

    # 4. Generate summary figures
    generate_summary_figures(s3_res, s4_res, results, p1_eval)
    print(f"\nS6 COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
