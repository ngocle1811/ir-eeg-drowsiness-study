"""Run the single preregistered round-03 future reaction-time regression."""

import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUN01 = HERE.parents[1] / "brow_mouth_eye_forecast_20261206_run01"
RUN02 = HERE.parents[1] / "recall_ba_20261206_run02"
sys.path[:0] = [str(RUN02 / "code"), str(RUN01 / "code")]

from evaluate_tabular import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, load_splits, score_predictions
from run_new_candidates import group_class_weights
from threshold_rules import choose_threshold

RECIPE = "C_tree_future_rt"
POLICIES = ("ba", "recall_near_ba")
PARAMETERS = {
    "n_estimators": 256, "max_depth": 4, "min_samples_leaf": 6,
    "max_features": 1.0, "random_state": 2026, "n_jobs": 4, "bootstrap": False,
}
IDENTITY = ("sample_ids", "y", "subjects", "keys", "t")
COMPARATORS = {
    "C_tree_ba": ("new_camera_scores.npz", "C_tree"),
    "C_tree_recall_near_ba": ("new_camera_scores.npz", "C_tree"),
    "F_MEAN_ba": ("followup_scores.npz", "F_MEAN"),
}
INPUTS = (
    RUN02 / "next_experiment_proposal.json", RUN02 / "context_dataset.npz",
    RUN02 / "new_camera_scores.npz", RUN02 / "followup_scores.npz",
    RUN02 / "code" / "run_new_candidates.py", RUN02 / "code" / "threshold_rules.py",
    RUN01 / "dataset.npz", RUN01 / "sample_manifest.json", RUN01 / "split.json",
    RUN01 / "code" / "evaluate_tabular.py", Path(__file__).resolve(),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_hashes():
    return {path.relative_to(HERE.parents[1]).as_posix(): sha256(path) for path in INPUTS}


def json_bytes(record):
    return (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_write(path, write):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            write(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_inputs():
    proposal = json.loads((RUN02 / "next_experiment_proposal.json").read_text(encoding="utf-8"))
    require(proposal["new_recipe_count"] == 1 and proposal["recipe"] == RECIPE
            and proposal["learner"] == "ExtraTreesRegressor"
            and proposal["fixed_parameters"] == PARAMETERS
            and proposal["threshold_policies"] == list(POLICIES)
            and proposal["comparators_reused_not_refitted"] == list(COMPARATORS),
            "Experiment differs from the round-02 proposal.")
    with np.load(RUN02 / "context_dataset.npz", allow_pickle=False) as source:
        data = {k: source[k] for k in (*IDENTITY, "Xcontext40", "context_feature_names")}
    with np.load(RUN01 / "dataset.npz", allow_pickle=False) as source:
        for field in IDENTITY:
            np.testing.assert_array_equal(data[field], source[field], err_msg=f"Run-01 {field}")

    y, people, t = data["y"], data["subjects"], data["t"]
    require(y.shape == (248,) and np.array_equal(np.unique(y), [0, 1])
            and int(y.sum()) == 51 and np.array_equal(np.unique(people), np.arange(2, 15))
            and len(np.unique(data["sample_ids"])) == 248, "Unexpected frozen cohort.")
    x = data["Xcontext40"]
    require(x.shape == (248, 40) and np.isfinite(x).all(), "Unexpected context feature shape or values.")

    manifest = json.loads((RUN01 / "sample_manifest.json").read_text(encoding="utf-8"))
    for field, key in zip(IDENTITY, ("sample_id", "y", "subject", "key", "t"), strict=True):
        np.testing.assert_array_equal(data[field], [row[key] for row in manifest], err_msg=f"Manifest {key}")
    np.testing.assert_array_equal([row["label_start"] for row in manifest], t + 30)
    np.testing.assert_array_equal([row["label_end"] for row in manifest], t + 60)
    require(all(row["n_label_responses"] >= 3 for row in manifest), "Missing future responses.")
    rt_ms = np.array([row["mean_future_rt_s"] for row in manifest], dtype=float) * 1000
    require(np.isfinite(rt_ms).all() and (rt_ms > 0).all(), "Invalid mean reaction time.")
    np.testing.assert_array_equal(rt_ms >= 450, y, err_msg="Historical label target")
    data["mean_future_rt_ms"] = rt_ms
    data["target_speed"] = 1000 / rt_ms

    folds = load_splits(RUN01 / "split.json", people)
    ids = {fold["heldout_subject"]: fold["outer_fold"] for fold in folds}
    data["outer_fold"] = np.array([ids[subject] for subject in people])
    baseline = {}
    for name, (filename, arm) in COMPARATORS.items():
        with np.load(RUN02 / filename, allow_pickle=False) as source:
            for field in (*IDENTITY, "outer_fold"):
                np.testing.assert_array_equal(data[field], source[field], err_msg=f"{name}: {field}")
            score = source[f"{arm}_probability"]
            pred = source[f"{name}_prediction"]
            threshold = source[f"{name}_threshold"]
        require(score.shape == pred.shape == threshold.shape == y.shape
                and np.isfinite(score).all() and ((0 <= score) & (score <= 1)).all()
                and np.isfinite(threshold).all(), f"Invalid saved scores for {name}.")
        np.testing.assert_array_equal(pred, score >= threshold, err_msg=name)
        baseline[name] = (score, pred, threshold)
    return data, folds, baseline, proposal


def fit_and_score(x, y, people, target, train, evaluate):
    require(not np.intersect1d(people[train], people[evaluate]).size, "Train and evaluate people overlap.")
    x_train, x_evaluate = x[train], x[evaluate]
    y_train, people_train = y[train], people[train]
    weights = group_class_weights(y_train, people_train)

    # Same train-only median fill and weighted standardization as run-02 C_tree.
    medians = np.array([
        np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0
        for col in x_train.T
    ])
    x_train = np.where(np.isfinite(x_train), x_train, medians)
    x_evaluate = np.where(np.isfinite(x_evaluate), x_evaluate, medians)
    scaler = StandardScaler().fit(x_train, sample_weight=weights)
    model = ExtraTreesRegressor(**PARAMETERS)
    model.fit(scaler.transform(x_train), target[train], sample_weight=weights)
    speed = model.predict(scaler.transform(x_evaluate))
    require(np.isfinite(speed).all() and (speed > 0).all(), "Invalid predicted speed.")
    train_people = np.unique(people_train)
    metadata = {
        "train_n": int(train.sum()), "train_positive": int(y_train.sum()),
        "train_subjects": train_people.tolist(),
        "evaluation_n": int(evaluate.sum()), "evaluation_subjects": np.unique(people[evaluate]).tolist(),
        "train_target_speed_range": [float(target[train].min()), float(target[train].max())],
        "train_weight_sum": float(weights.sum()),
        "person_class_weight_sums": {
            str(subject): {
                str(c): float(weights[(people_train == subject) & (y_train == c)].sum())
                for c in (0, 1)
            } for subject in train_people
        },
        "train_medians": medians.tolist(), "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(), "feature_importance": model.feature_importances_.tolist(),
    }
    return -speed, metadata


def metrics(y, people, score, pred):
    result = score_predictions(y, score, pred, people)
    for entry in [result["pooled"], *result["per_person"]]:
        recall, fpr = entry["recall"], entry["fpr"]
        entry["ba"] = (recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None
    result["pooled_ba"] = result["pooled"]["ba"]
    return result


def evaluate(data, folds, arrays):
    y, people = data["y"], data["subjects"]
    x, target = data["Xcontext40"], data["target_speed"]
    outer = np.full(y.shape, np.nan)
    inner = np.full((len(folds), len(y)), np.nan)
    inner_fold_ids = np.full(inner.shape, -1)
    outer_thresholds = {policy: np.full(y.shape, np.nan) for policy in POLICIES}
    inner_thresholds = {policy: np.full(len(folds), np.nan) for policy in POLICIES}
    inner_predictions = {policy: np.full(inner.shape, -1, dtype=np.int8) for policy in POLICIES}
    selections = {policy: [] for policy in POLICIES}
    fits = []
    for i, fold in enumerate(folds):
        held, fid = fold["heldout_subject"], fold["outer_fold"]
        test = people == held
        dev = np.isin(people, fold["dev_pool_subjects"])
        np.testing.assert_array_equal(dev, ~test)
        inner_fits = []
        for split in fold["inner_val_folds"]:
            train = np.isin(people, split["inner_train_subjects"])
            val = np.isin(people, split["inner_val_subjects"])
            require(not (test & (train | val)).any() and not np.isfinite(inner[i, val]).any(),
                    "Held-out person entered inner fold or validation row repeated.")
            inner[i, val], probe = fit_and_score(x, y, people, target, train, val)
            inner_fold_ids[i, val] = split["inner_fold"]
            inner_fits.append({"inner_fold": split["inner_fold"], **probe})

        np.testing.assert_array_equal(np.isfinite(inner[i]), dev)
        require(np.isnan(inner[i, test]).all(), "Invalid held-out inner score.")
        for policy in POLICIES:
            point = choose_threshold(y[dev], inner[i, dev], people[dev], policy)
            inner_thresholds[policy][i] = outer_thresholds[policy][test] = point["threshold"]
            inner_predictions[policy][i, dev] = inner[i, dev] >= point["threshold"]
            selections[policy].append({"outer_fold": fid, "heldout_subject": held, "inner_point": point})

        require(not np.isfinite(outer[test]).any(), "Outer samples already scored.")
        outer[test], probe = fit_and_score(x, y, people, target, dev, test)
        fits.append({"outer_fold": fid, "heldout_subject": held, "outer_fit": probe, "inner_fits": inner_fits})
        print(f"Outer fold {i + 1}/{len(folds)} complete, held-out person {held}", flush=True)

    require(np.isfinite(outer).all() and np.isfinite(inner).sum() == 12 * len(y), "Incomplete scores.")
    arrays.update(outer_score=outer, inner_score=inner, inner_fold=inner_fold_ids,
                  fold_ids=np.array([f["outer_fold"] for f in folds]),
                  heldout_subjects=np.array([f["heldout_subject"] for f in folds]))
    evaluations = {}
    for policy in POLICIES:
        threshold = outer_thresholds[policy]
        require(np.isfinite(threshold).all() and np.isfinite(inner_thresholds[policy]).all(),
                "Nonfinite selected threshold.")
        pred = (outer >= threshold).astype(np.int8)
        arrays[f"{policy}_prediction"] = pred
        arrays[f"{policy}_threshold"] = threshold
        arrays[f"{policy}_inner_prediction"] = inner_predictions[policy]
        arrays[f"{policy}_inner_threshold"] = inner_thresholds[policy]
        evaluations[policy] = {"metrics": metrics(y, people, outer, pred), "folds": selections[policy]}
    return evaluations, fits


def bootstrap_values(summary, draws):
    rows = summary["per_person"]
    counts = {k: np.array([row[k] for row in rows])[draws].sum(axis=1) for k in ("fn", "fp", "tp", "tn")}
    recall = np.nanmean(np.array([row["recall"] for row in rows], dtype=float)[draws], axis=1)
    fpr = np.nanmean(np.array([row["fpr"] for row in rows], dtype=float)[draws], axis=1)
    pooled_recall = counts["tp"] / (counts["tp"] + counts["fn"])
    pooled_fpr = counts["fp"] / (counts["fp"] + counts["tn"])
    return {
        "person_ba": (recall + 1 - fpr) / 2,
        "pooled_ba": (pooled_recall + 1 - pooled_fpr) / 2,
        "fn": counts["fn"], "fp": counts["fp"],
    }


def paired_results(data, arrays, evaluations, comparators):
    y, people = data["y"], data["subjects"]
    subject_ids, inverse = np.unique(people, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(subject_ids), size=(BOOTSTRAP_DRAWS, len(subject_ids)))
    pos = np.bincount(inverse[y == 1], minlength=len(subject_ids))
    neg = np.bincount(inverse[y == 0], minlength=len(subject_ids))
    draws = draws[(pos[draws].sum(axis=1) > 0) & (neg[draws].sum(axis=1) > 0)]
    contrasts = {}
    for policy in POLICIES:
        new = evaluations[policy]["metrics"]
        new_boot = bootstrap_values(new, draws)
        new_pred = arrays[f"{policy}_prediction"]
        for name, old in comparators.items():
            old_pred = arrays[f"{name}_prediction"]
            old_boot = bootstrap_values(old, draws)
            delta = {k: new[k] - old[k] for k in ("person_ba", "pooled_ba")}
            delta.update({k: new["pooled"][k] - old["pooled"][k] for k in ("fn", "fp")})
            masks = {
                "recovered_misses": (y == 1) & (old_pred == 0) & (new_pred == 1),
                "new_misses": (y == 1) & (old_pred == 1) & (new_pred == 0),
                "removed_false_alarms": (y == 0) & (old_pred == 1) & (new_pred == 0),
                "new_false_alarms": (y == 0) & (old_pred == 0) & (new_pred == 1),
            }
            contrasts[f"{RECIPE}_{policy}_minus_{name}"] = {
                "metrics": {k: {"delta": v, "ci95": np.percentile(new_boot[k] - old_boot[k], [2.5, 97.5]).tolist()}
                            for k, v in delta.items()},
                "changes": {
                    k: {"n": int(mask.sum()), "sample_ids": data["sample_ids"][mask].tolist(),
                        "by_person": {str(s): int((mask & (people == s)).sum()) for s in np.unique(people[mask])}}
                    for k, mask in masks.items()
                },
            }
    return {
        "resampling_unit": "participant", "seed": BOOTSTRAP_SEED,
        "requested_draws": BOOTSTRAP_DRAWS, "valid_draws": len(draws),
        "conditional_on_frozen_development_predictions": True, "contrasts": contrasts,
    }


def main():
    protocol_path = HERE / "protocol.json"
    scores_path = HERE / "scores.npz"
    results_path = HERE / "results.json"
    require(not any(path.exists() for path in (protocol_path, scores_path, results_path)),
            "Existing round-03 artifacts detected. Inspect them before any further fit.")
    hashes = input_hashes()
    data, folds, baseline, proposal = load_inputs()
    require(input_hashes() == hashes, "Source files changed during input validation.")
    y, people = data["y"], data["subjects"]
    goal = proposal["primary_development_advance_target"]
    protocol = {
        "status": "locked_before_first_fit", "recipe": RECIPE, "learner": proposal["learner"],
        "parameters": PARAMETERS, "training_target": proposal["training_target"],
        "evaluation_target": proposal["evaluation_target_unchanged"],
        "features": proposal["features"], "feature_names": data["context_feature_names"].tolist(),
        "risk_score": proposal["risk_score"], "preprocessing": proposal["preprocessing_and_weighting"],
        "policies": list(POLICIES), "folds": folds, "expected_fits": {"inner": 39, "outer": 13},
        "cohort": {"n": len(y), "positive": int(y.sum()), "negative": int((y == 0).sum()),
                   "subjects": np.unique(people).tolist()},
        "comparators_without_refit": list(COMPARATORS), "development_advance_goal": goal,
        "source_sha256": hashes, "source_path_root": str(HERE.parents[1]),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "paired_uncertainty": {"unit": "participant", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
    }
    with protocol_path.open("xb") as stream:
        stream.write(json_bytes(protocol))
        stream.flush()
        os.fsync(stream.fileno())

    arrays = {k: data[k] for k in (*IDENTITY, "outer_fold", "mean_future_rt_ms", "target_speed")}
    evaluations, fits = evaluate(data, folds, arrays)
    comparators = {}
    for name, (score, pred, threshold) in baseline.items():
        arrays.update({f"{name}_score": score, f"{name}_prediction": pred, f"{name}_threshold": threshold})
        comparators[name] = metrics(y, people, score, pred)
    passed = {}
    for policy, result in evaluations.items():
        m = result["metrics"]
        passed[policy] = m["pooled"]["fn"] < goal["fn_less_than"] and m["person_ba"] >= goal["person_ba_at_least"]

    require(input_hashes() == hashes, "Source files changed during evaluation.")
    report = {
        "status": "complete", "recipe": RECIPE, "cohort": protocol["cohort"],
        "scope": "Exploratory evaluation on the same development participants.",
        "score_layout": {
            "sample_axis": "Exact order of frozen run-02 context data.",
            "inner_fold_axis": "fold_ids in split.json order; heldout_subjects labels those rows.",
            "inner_missing": "Held-out subject entries only: NaN scores and -1 for decisions or inner fold IDs.",
            "score": "Negative predicted response speed; saved comparator scores are original probabilities.",
        },
        "evaluations": evaluations, "comparators_without_refit": comparators,
        "paired_participant_bootstrap": paired_results(data, arrays, evaluations, comparators),
        "advance_goal_met_by_policy": passed,
        "development_reference": RECIPE if any(passed.values()) else "F_MEAN_ba",
        "fit_counts": {"inner": sum(len(f["inner_fits"]) for f in fits), "outer": len(fits), "comparator": 0},
        "fit_metadata": fits, "protocol_sha256": sha256(protocol_path),
        "verification": {
            "row_order_id_people_time_and_label_exact": True,
            "label_matches_manifest_mean_rt_at_least_450_ms": True,
            "outer_people_excluded_from_inner_and_outer_training": True,
            "inner_train_excludes_inner_validation_people": True,
            "threshold_fit_uses_only_inner_validation_scores": True,
            "scores_finite_on_all_evaluated_rows": True,
            "source_hashes_unchanged": True,
        },
    }
    atomic_write(scores_path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(scores_path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), "Score archive keys changed.")
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value, err_msg=f"Score archive readback: {key}")
    report["verification"]["npz_readback_matches_all_arrays"] = True
    report["scores_sha256"] = sha256(scores_path)
    atomic_write(results_path, lambda stream: stream.write(json_bytes(report)))
    for name, m in {**{k: v["metrics"] for k, v in evaluations.items()}, **comparators}.items():
        print(f"{name}: FN={m['pooled']['fn']}/51 FP={m['pooled']['fp']}/197 "
              f"person BA={m['person_ba']:.8f} pooled BA={m['pooled_ba']:.8f}")
    print("Advance goal met:", passed)


if __name__ == "__main__":
    main()
