"""Fit the two frozen camera recipes at H0/H10 and evaluate paired warning gaps."""

from itertools import combinations
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import sklearn

from build_paired_features import (
    FEATURES, FEATURE_METADATA, HERE, HORIZONS, IDENTITY, RUN01, RUN02, THIRTY,
    atomic_write, json_bytes, read_json, require, save_npz, sha256,
)

sys.path[:0] = [str(RUN02 / "code"), str(RUN01 / "code")]
from evaluate_tabular import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, load_splits
from run_new_candidates import POLICIES, fit_predict, policy_result

NEW_HORIZONS = (0, 10)
FEATURE_BY_ARM = {"C_weighted": "Xbase", "C_tree": "Xcontext40"}
ARMS = (*FEATURE_BY_ARM, "F_MEAN")
PROTOCOL = HERE / "protocol.json"
SCORES = HERE / "scores.npz"
RESULTS = HERE / "results.json"


def cohort_summary(y, people):
    return {"n": len(y), "positive": int(y.sum()), "negative": int((y == 0).sum()),
            "subjects": np.unique(people).tolist(), "subjects_with_positives": np.unique(people[y == 1]).tolist()}


def load_features():
    feature_report = read_json(FEATURE_METADATA)
    require(sha256(FEATURES) == feature_report["features_sha256"], "Feature archive changed.")
    require(feature_report["h30_context_byte_identical"] and feature_report["original_labels_and_order_verified"],
            "Required feature verification is absent.")
    with np.load(FEATURES, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    np.testing.assert_array_equal(data["horizons_s"], HORIZONS)
    np.testing.assert_array_equal(data["common_mask"], data["eligible"].all(axis=0))
    np.testing.assert_array_equal(np.isfinite(data["Xcontext40"]).all(axis=2), data["eligible"])
    np.testing.assert_array_equal(data["prediction_t"], data["label_start"] - data["horizons_s"][:, None])
    np.testing.assert_array_equal(data["label_start"], data["t"] + 30)
    np.testing.assert_array_equal(data["label_end"], data["t"] + 60)
    np.testing.assert_array_equal(data["mean_future_rt_ms"] >= 450, data["y"])
    with np.load(RUN02 / "context_dataset.npz", allow_pickle=False) as old:
        for field in IDENTITY:
            np.testing.assert_array_equal(data[field], old[field], err_msg=field)
        require(data["Xcontext40"][THIRTY].tobytes() == old["Xcontext40"].tobytes(), "H30 values changed.")
    return data, feature_report


def partition(folds, y, people):
    """Materialize all original group partitions on the same paired rows."""
    outer_ids = np.full(len(y), -1)
    inner_ids = np.full((len(folds), len(y)), -1)
    masks = []
    for i, fold in enumerate(folds):
        test = people == fold["heldout_subject"]
        dev = np.isin(people, fold["dev_pool_subjects"])
        np.testing.assert_array_equal(dev, ~test)
        require(test.any() and np.array_equal(np.unique(y[dev]), [0, 1]), "Invalid outer split on paired rows.")
        outer_ids[test] = fold["outer_fold"]
        parts = []
        for split in fold["inner_val_folds"]:
            train = np.isin(people, split["inner_train_subjects"])
            val = np.isin(people, split["inner_val_subjects"])
            require(np.array_equal(np.unique(y[train]), [0, 1]) and val.any(), "Invalid inner split on paired rows.")
            require(not (train & val).any() and not (test & (train | val)).any()
                    and (inner_ids[i, val] == -1).all(), "Inner groups overlap or include outer rows.")
            inner_ids[i, val] = split["inner_fold"]
            parts.append((train, val))
        np.testing.assert_array_equal(inner_ids[i] != -1, dev)
        masks.append((dev, test, parts))
    require((outer_ids != -1).all(), "Some rows have no outer fold.")
    return masks, outer_ids, inner_ids


def fit_horizon(horizon, data, common, folds, masks, y, people):
    h = HORIZONS.index(horizon)
    preds = {}
    fits = {}
    for arm, column in FEATURE_BY_ARM.items():
        x = data[column][h, common]
        require(np.isfinite(x).all(), f"Invalid features supplied to {arm} at H{horizon}.")
        outer = np.full(len(y), np.nan)
        inner = np.full((len(folds), len(y)), np.nan)
        records = []
        for i, (fold, (dev, test, parts)) in enumerate(zip(folds, masks, strict=True)):
            inner_fits = []
            for split, (train, val) in zip(fold["inner_val_folds"], parts, strict=True):
                inner[i, val], probe = fit_predict(x[train], y[train], people[train], x[val], arm)
                np.testing.assert_array_equal(probe["train_subjects"], np.unique(people[train]))
                inner_fits.append({"inner_fold": split["inner_fold"],
                                   "validation_subjects": np.unique(people[val]).tolist(),
                                   "validation_n": int(val.sum()), **probe})
            outer[test], probe = fit_predict(x[dev], y[dev], people[dev], x[test], arm)
            np.testing.assert_array_equal(probe["train_subjects"], np.unique(people[dev]))
            records.append({
                "outer_fold": fold["outer_fold"], "heldout_subject": fold["heldout_subject"],
                "heldout_n": int(test.sum()), "outer_fit": probe, "inner_fits": inner_fits,
            })
        preds[arm] = (outer, inner)
        fits[arm] = records
        print(f"H{horizon} {arm}: {len(records)} outer groups complete.", flush=True)
    preds["F_MEAN"] = tuple(
        (x + z) / 2 for x, z in zip(preds["C_weighted"], preds["C_tree"], strict=True)
    )
    return preds, fits


def cached_h30(data, outer_ids):
    """Load round-02 predictions only when the training/evaluation cohort is unchanged."""
    predictions, policy_arrays = {}, {}
    for name, arms in (("new_camera_scores.npz", FEATURE_BY_ARM), ("followup_scores.npz", ("F_MEAN",))):
        with np.load(RUN02 / name, allow_pickle=False) as old:
            for field in IDENTITY:
                np.testing.assert_array_equal(data[field], old[field], err_msg=f"{name}: {field}")
            np.testing.assert_array_equal(outer_ids, old["outer_fold"])
            for arm in arms:
                predictions[arm] = old[f"{arm}_probability"], old[f"{arm}_inner_probability"]
                for policy in POLICIES:
                    key = f"{arm}_{policy}"
                    policy_arrays[key] = old[f"{key}_prediction"], old[f"{key}_threshold"]
    for combined, weighted, tree in zip(
        predictions["F_MEAN"], predictions["C_weighted"], predictions["C_tree"], strict=True
    ):
        np.testing.assert_array_equal(combined, (weighted + tree) / 2)
    return predictions, policy_arrays


def evaluate(horizon, predictions, cached, y, people, folds, masks, arrays):
    by_arm = {}
    for arm, (outer, inner) in predictions.items():
        stem = f"H{horizon}_{arm}"
        require(outer.shape == y.shape and inner.shape == (len(folds), len(y)), f"Wrong shapes: {stem}")
        require(np.isfinite(outer).all() and ((0 <= outer) & (outer <= 1)).all(), f"Invalid outer scores: {stem}")
        for i, (dev, test, _) in enumerate(masks):
            np.testing.assert_array_equal(np.isfinite(inner[i]), dev)
            require(np.isnan(inner[i, test]).all() and ((0 <= inner[i, dev]) & (inner[i, dev] <= 1)).all(),
                    f"Invalid inner scores: {stem} fold {i}")
        arrays[f"{stem}_probability"] = outer
        arrays[f"{stem}_inner_probability"] = inner
        by_arm[arm] = {}
        for policy in POLICIES:
            result, pred, threshold = policy_result(y, people, outer, inner, folds, policy)
            require(np.isfinite(threshold).all(), f"Invalid threshold: {stem} {policy}")
            np.testing.assert_array_equal(pred, outer >= threshold)
            if cached is not None:
                old_pred, old_threshold = cached[f"{arm}_{policy}"]
                np.testing.assert_array_equal(pred, old_pred, err_msg=stem)
                np.testing.assert_array_equal(threshold, old_threshold, err_msg=stem)
                pred, threshold = old_pred, old_threshold
            inner_threshold = np.array([fold["inner_point"]["threshold"] for fold in result["folds"]])
            inner_pred = np.full(inner.shape, -1, dtype=np.int8)
            for i, (dev, test, _) in enumerate(masks):
                require((threshold[test] == inner_threshold[i]).all(), f"Threshold mismatch: {stem}")
                inner_pred[i, dev] = inner[i, dev] >= inner_threshold[i]

            key = f"{stem}_{policy}"
            arrays[f"{key}_prediction"] = pred
            arrays[f"{key}_threshold"] = threshold
            arrays[f"{key}_inner_prediction"] = inner_pred
            arrays[f"{key}_inner_threshold"] = inner_threshold
            m = result["metrics"]
            for row in [m["pooled"], *m["per_person"]]:
                recall, fpr = row["recall"], row["fpr"]
                row["ba"] = (recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None
            m["pooled_ba"] = m["pooled"]["ba"]
            by_arm[arm][policy] = result
            print(f"H{horizon} {arm} {policy}: FN {m['pooled']['fn']}/{int(y.sum())}, "
                  f"FP {m['pooled']['fp']}/{int((y == 0).sum())}, "
                  f"person BA {m['person_ba']:.8f}, pooled BA {m['pooled_ba']:.8f}", flush=True)
    return by_arm


def sampled_metrics(metrics, draws):
    by_person = metrics["per_person"]
    counts = {k: np.array([person[k] for person in by_person])[draws].sum(axis=1)
              for k in ("fn", "fp", "tp", "tn")}
    recall = np.nanmean(np.array([p["recall"] for p in by_person], dtype=float)[draws], axis=1)
    fpr = np.nanmean(np.array([p["fpr"] for p in by_person], dtype=float)[draws], axis=1)
    pooled_recall = counts["tp"] / (counts["tp"] + counts["fn"])
    pooled_fpr = counts["fp"] / (counts["fp"] + counts["tn"])
    return {"person_ba": (recall + 1 - fpr) / 2, "pooled_ba": (pooled_recall + 1 - pooled_fpr) / 2,
            "person_recall": recall, "person_fpr": fpr, "fn": counts["fn"], "fp": counts["fp"]}


def paired_differences(results, arrays):
    y, people = arrays["y"], arrays["subjects"]
    subjects, row_ids = np.unique(people, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(subjects), size=(BOOTSTRAP_DRAWS, len(subjects)))
    pos = np.bincount(row_ids[y == 1], minlength=len(subjects))
    neg = np.bincount(row_ids[y == 0], minlength=len(subjects))
    draws = draws[(pos[draws].sum(axis=1) > 0) & (neg[draws].sum(axis=1) > 0)]
    comparisons = {}
    for short, long in combinations(sorted(results), 2):
        arms = {}
        for arm in ARMS:
            arms[arm] = {}
            for policy in POLICIES:
                a, b = [results[h][arm][policy]["metrics"] for h in (short, long)]
                old_pred, new_pred = [arrays[f"H{h}_{arm}_{policy}_prediction"] for h in (short, long)]
                a_boot, b_boot = sampled_metrics(a, draws), sampled_metrics(b, draws)
                delta = {k: b[k] - a[k] for k in ("person_ba", "pooled_ba", "person_recall", "person_fpr")}
                delta.update({k: b["pooled"][k] - a["pooled"][k] for k in ("fn", "fp")})
                change_masks = {
                    "recovered_misses": (y == 1) & (old_pred == 0) & (new_pred == 1),
                    "new_misses": (y == 1) & (old_pred == 1) & (new_pred == 0),
                    "removed_false_alarms": (y == 0) & (old_pred == 1) & (new_pred == 0),
                    "new_false_alarms": (y == 0) & (old_pred == 0) & (new_pred == 1),
                }
                person_deltas = []
                for old, new in zip(a["per_person"], b["per_person"], strict=True):
                    require(old["subject"] == new["subject"] and old["n"] == new["n"]
                            and old["n_pos"] == new["n_pos"], "Paired participant misalignment.")
                    person_deltas.append({"subject": old["subject"], "n": old["n"], "n_pos": old["n_pos"],
                                          "fn_delta": new["fn"] - old["fn"], "fp_delta": new["fp"] - old["fp"],
                                          "ba_delta": new["ba"] - old["ba"] if old["ba"] is not None else None})
                arms[arm][policy] = {
                    "metrics": {k: {"delta": v, "ci95": np.percentile(b_boot[k] - a_boot[k], [2.5, 97.5]).tolist()}
                                for k, v in delta.items()},
                    "per_person": person_deltas,
                    "changes": {
                        k: {"n": int(mask.sum()), "sample_ids": arrays["sample_ids"][mask].tolist(),
                            "by_person": {str(s): int((mask & (people == s)).sum()) for s in np.unique(people[mask])}}
                        for k, mask in change_masks.items()
                    },
                }
        comparisons[f"H{long}_minus_H{short}"] = arms
    return {
        "unit": "participant", "draws_requested": BOOTSTRAP_DRAWS, "draws_used": len(draws),
        "seed": BOOTSTRAP_SEED, "conditional_on_frozen_development_predictions": True,
        "contrasts": comparisons,
    }


def main():
    require(not any(p.exists() for p in (PROTOCOL, SCORES, RESULTS)), "Existing fit artifacts; inspect first.")
    data, feature_report = load_features()
    common = data["common_mask"]
    reuse_h30 = bool(common.all())
    inputs = (
        Path(__file__).resolve(), FEATURES, FEATURE_METADATA, RUN02 / "context_dataset.npz",
        RUN01 / "split.json", RUN01 / "code" / "evaluate_tabular.py",
        RUN02 / "code" / "threshold_rules.py", RUN02 / "code" / "run_new_candidates.py",
    )
    if reuse_h30:
        inputs += (RUN02 / "new_camera_scores.npz", RUN02 / "followup_scores.npz")
    hashes = {str(path): sha256(path) for path in inputs}
    arrays = {k: data[k][common] for k in (*IDENTITY, "label_start", "label_end", "mean_future_rt_ms")}
    y, people = arrays["y"], arrays["subjects"]
    folds = load_splits(RUN01 / "split.json", people)
    masks, outer_ids, inner_ids = partition(folds, y, people)
    h30 = (
        {"status": "reuse_run02_on_identical_cohort", "refit_needed": False}
        if reuse_h30 else
        {"status": "matching_control_pending_refit", "refit_needed": True,
         "reason": "The paired cohort changed. Historical H30 models and thresholds used excluded rows.",
         "usable_h30_feature_rows": len(y), "historical_h30_score_cohort_rows": len(common)}
    )
    cached = cached_h30(data, outer_ids) if reuse_h30 else None
    protocol = {
        "status": "locked_before_first_fit", "horizons_s": list(HORIZONS), "new_fit_horizons_s": list(NEW_HORIZONS),
        "prediction_time": "old_t + 30 - H", "camera_input": "[prediction_time-60, prediction_time)",
        "session_baseline": "[0,60) of same session", "frozen_target_window": "[old_t+30,old_t+60)",
        "positive_label": "Mean future PVT response time >= 450 ms", "coverage": feature_report["coverage_rule"],
        "training_cohort_rule": "Keep rows meeting coverage and producing finite features at all three horizons.",
        "original_cohort": cohort_summary(data["y"], data["subjects"]), "paired_cohort": cohort_summary(y, people),
        "eligible_by_horizon": feature_report["eligible_by_horizon"],
        "excluded_from_common": feature_report["excluded_from_common"], "h30_control": h30,
        "models": {
            "C_weighted": {"features": "Xbase, 10 columns", "learner": "LogisticRegression",
                           "params": {"C": 0.3, "solver": "lbfgs", "max_iter": 2000, "tol": 1e-10}},
            "C_tree": {"features": "Xcontext40, 40 columns", "learner": "ExtraTreesClassifier",
                       "params": {"n_estimators": 256, "max_depth": 4, "min_samples_leaf": 6,
                                  "max_features": 1.0, "random_state": 2026, "n_jobs": 4, "bootstrap": False}},
            "F_MEAN": {"fit": False, "rule": "0.5*C_weighted + 0.5*C_tree on inner and outer scores"},
        },
        "preprocessing": "Reuse run-02 fit_predict: person-class weights and training-only median/weighted scaling.",
        "threshold_policies": list(POLICIES), "folds": folds,
        "paired_uncertainty": {"unit": "participant", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "expected_fits": {"inner": 156, "outer": 52, "h30": 0, "blend": 0},
        "file_sha256": hashes,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "scope": "Exploratory development. Horizon is the gap before a PVT summary window.",
    }
    with PROTOCOL.open("xb") as stream:
        stream.write(json_bytes(protocol))
        stream.flush()
        os.fsync(stream.fileno())

    arrays.update(
        horizons_s=data["horizons_s"],
        scored_horizons_s=np.array(HORIZONS if reuse_h30 else NEW_HORIZONS),
        prediction_t=data["prediction_t"][:, common], original_row=np.flatnonzero(common),
        outer_fold=outer_ids, inner_fold=inner_ids,
        fold_ids=np.array([f["outer_fold"] for f in folds]),
        heldout_subjects=np.array([f["heldout_subject"] for f in folds]),
    )
    results, fit_reports = {}, {}
    for h in NEW_HORIZONS:
        predictions, fit_reports[h] = fit_horizon(h, data, common, folds, masks, y, people)
        results[h] = evaluate(h, predictions, None, y, people, folds, masks, arrays)
    if cached is not None:
        results[30] = evaluate(30, *cached, y, people, folds, masks, arrays)

    for filename, digest in hashes.items():
        require(sha256(Path(filename)) == digest, f"Input changed during evaluation: {filename}")
    outer_n = sum(len(records) for arms in fit_reports.values() for records in arms.values())
    inner_n = sum(len(f["inner_fits"]) for arms in fit_reports.values() for records in arms.values() for f in records)
    require((inner_n, outer_n) == (156, 52), "Unexpected number of fits.")
    score_hash = save_npz(SCORES, arrays)
    report = {
        "status": "complete_for_authorized_horizon_fits", "scored_horizons_s": list(results),
        "paired_cohort": protocol["paired_cohort"], "original_cohort": protocol["original_cohort"],
        "eligible_by_horizon": protocol["eligible_by_horizon"], "h30_control": h30,
        "coverage_exclusions": feature_report["exclusions"], "evaluations": results,
        "paired_participant_bootstrap": paired_differences(results, arrays),
        "fit_metadata": fit_reports, "fit_counts": {"inner": inner_n, "outer": outer_n, "h30": 0, "blend": 0},
        "feature_metadata_sha256": hashes[str(FEATURE_METADATA)], "protocol_sha256": sha256(PROTOCOL),
        "features_sha256": hashes[str(FEATURES)], "scores_sha256": score_hash,
        "verification": {
            "h30_features_exact_for_all_original_rows": True, "original_target_and_order_preserved": True,
            "same_common_rows_used_for_all_scored_horizons": True, "folds_match_original_person_splits": True,
            "heldout_subject_excluded_from_training_and_threshold_selection": True,
            "all_scored_rows_finite": True, "output_score_arrays_readback_exact": True,
            "input_hashes_unchanged": True,
        },
        "score_layout": {
            "sample_axis": "Original order filtered by common_mask; original_row maps to features.npz.",
            "inner_axis": "One matrix row per entry in fold_ids; heldout_subjects identifies excluded people.",
            "inner_missing": "NaN score and -1 prediction or fold ID at each held-out location.",
            "probability_rule": "Positive when probability >= the policy's inner-selected threshold.",
        },
    }
    atomic_write(RESULTS, lambda stream: stream.write(json_bytes(report)))
    print(f"Fit counts {report['fit_counts']}; H30 {h30['status']}.", flush=True)


if __name__ == "__main__":
    main()
