"""Run the registered H30 C_boost and F_BOOST on all 248 historical windows."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ["OMP_NUM_THREADS"] = "4"
sys.dont_write_bytecode = True

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
RUN01 = OUTPUTS / "brow_mouth_eye_forecast_20261206_run01"
RUN02 = OUTPUTS / "recall_ba_20261206_run02"
REGISTERED = HERE.parent / "stage3_protocol.json"
sys.path[:0] = [str(RUN02 / "code"), str(RUN01 / "code")]

from evaluate_tabular import load_splits, score_predictions
from run_new_candidates import POLICIES, group_class_weights, policy_result

IDENTITY = ("sample_ids", "y", "subjects", "keys", "t")
PARAMS = {
    "learning_rate": 0.05, "max_iter": 120, "max_leaf_nodes": 4, "max_depth": 3,
    "min_samples_leaf": 8, "l2_regularization": 5, "early_stopping": False, "random_state": 2026,
}
INPUTS = (
    REGISTERED, Path(__file__).resolve(), RUN02 / "context_dataset.npz",
    RUN02 / "new_camera_scores.npz", RUN02 / "followup_scores.npz", RUN01 / "dataset.npz",
    RUN01 / "sample_manifest.json", RUN01 / "split.json",
    RUN02 / "code" / "run_new_candidates.py", RUN02 / "code" / "threshold_rules.py",
    RUN01 / "code" / "evaluate_tabular.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    return {path.relative_to(OUTPUTS).as_posix(): sha256(path) for path in INPUTS}


def atomic_write(path, writer):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("xb") as stream:
            writer(stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def verify_registration(registration):
    recipe = registration["C_boost"]
    require(recipe.startswith("HistGradientBoostingClassifier on Xcontext40, ")
            and recipe.endswith("same person-class weights and train-only preprocessing."),
            "The registered learner, features, or preprocessing changed.")
    raw_values = dict(re.findall(r"(\w+)=([\w.]+)", recipe))
    require(raw_values.keys() == PARAMS.keys(), "The registered parameter list changed.")
    for name, value in PARAMS.items():
        raw = raw_values[name]
        if isinstance(value, bool):
            require(raw.lower() == str(value).lower(), f"Registration differs at {name}.")
        else:
            require(type(value)(raw) == value, f"Registration differs at {name}.")
    require(registration["F_BOOST"].startswith("Fixed average .5*C_weighted + .5*C_boost "),
            "The registered blend changed.")


def load_data():
    with np.load(RUN02 / "context_dataset.npz", allow_pickle=False) as source:
        data = {k: source[k] for k in (*IDENTITY, "Xcontext40", "context_feature_names")}
    with np.load(RUN01 / "dataset.npz", allow_pickle=False) as historical:
        for field in IDENTITY:
            np.testing.assert_array_equal(data[field], historical[field], err_msg=field)
    y, people = data["y"], data["subjects"]
    require(y.shape == (248,) and int(y.sum()) == 51 and np.array_equal(np.unique(y), [0, 1])
            and np.array_equal(np.unique(people), np.arange(2, 15))
            and len(np.unique(data["sample_ids"])) == 248, "Unexpected historical development cohort.")
    x = data["Xcontext40"]
    require(x.shape == (248, 40) and np.isfinite(x).all(), "Invalid H30 features.")
    manifest = read_json(RUN01 / "sample_manifest.json")
    for field, column in zip(IDENTITY, ("sample_id", "y", "subject", "key", "t"), strict=True):
        np.testing.assert_array_equal(data[field], [row[column] for row in manifest], err_msg=field)
    np.testing.assert_array_equal([row["label_start"] for row in manifest], data["t"] + 30)
    np.testing.assert_array_equal([row["label_end"] for row in manifest], data["t"] + 60)
    rt_ms = np.array([row["mean_future_rt_s"] for row in manifest], dtype=float) * 1000
    require(np.isfinite(rt_ms).all() and (rt_ms > 0).all(), "Invalid historical reaction time.")
    np.testing.assert_array_equal(rt_ms >= 450, y)
    data["mean_future_rt_ms"] = rt_ms

    folds = load_splits(RUN01 / "split.json", people)
    by_subject = {f["heldout_subject"]: f["outer_fold"] for f in folds}
    data["outer_fold"] = np.array([by_subject[p] for p in people])
    with np.load(RUN02 / "new_camera_scores.npz", allow_pickle=False) as source:
        for field in (*IDENTITY, "outer_fold"):
            np.testing.assert_array_equal(data[field], source[field], err_msg=f"C_weighted {field}")
        weighted = source["C_weighted_probability"], source["C_weighted_inner_probability"]
    with np.load(RUN02 / "followup_scores.npz", allow_pickle=False) as source:
        for field in (*IDENTITY, "outer_fold"):
            np.testing.assert_array_equal(data[field], source[field], err_msg=f"F_MEAN {field}")
        reference = {name: source[f"F_MEAN_{name}"] for name in ("probability", "ba_prediction", "ba_threshold")}
    np.testing.assert_array_equal(reference["ba_prediction"], reference["probability"] >= reference["ba_threshold"])
    return data, folds, weighted, reference


def partition(data, folds):
    y, people = data["y"], data["subjects"]
    inner_fold_ids = np.full((len(folds), len(y)), -1)
    partitions = []
    for i, fold in enumerate(folds):
        heldout = people == fold["heldout_subject"]
        dev = np.isin(people, fold["dev_pool_subjects"])
        np.testing.assert_array_equal(dev, ~heldout)
        require(np.array_equal(np.unique(y[dev]), [0, 1]), "Outer training classes incomplete.")
        inner = []
        for split in fold["inner_val_folds"]:
            train = np.isin(people, split["inner_train_subjects"])
            val = np.isin(people, split["inner_val_subjects"])
            require(not (train & val).any() and not (heldout & (train | val)).any()
                    and (inner_fold_ids[i, val] == -1).all(), "People overlap in inner split.")
            require(np.array_equal(np.unique(y[train]), [0, 1]), "Inner training classes incomplete.")
            inner_fold_ids[i, val] = split["inner_fold"]
            inner.append((train, val))
        np.testing.assert_array_equal(inner_fold_ids[i] != -1, dev)
        partitions.append((dev, heldout, inner))
    return partitions, inner_fold_ids


def verify_scores(outer, inner, y, partitions):
    require(outer.shape == y.shape and inner.shape == (len(partitions), len(y)), "Score shape mismatch.")
    require(np.isfinite(outer).all() and ((0 <= outer) & (outer <= 1)).all(), "Invalid outer probabilities.")
    for i, (dev, heldout, _) in enumerate(partitions):
        np.testing.assert_array_equal(np.isfinite(inner[i]), dev)
        require(np.isnan(inner[i, heldout]).all() and ((0 <= inner[i, dev]) & (inner[i, dev] <= 1)).all(),
                f"Invalid inner probabilities at fold {i}.")


def fit_predict(x, y, people, train, evaluate):
    require(not np.intersect1d(people[train], people[evaluate]).size, "People leak across fit and evaluation.")
    x_fit, x_eval = x[train], x[evaluate]
    labels, subjects = y[train], people[train]
    weights = group_class_weights(labels, subjects)

    # Match run-02 weighted candidates: median fill and scaling see training rows only.
    median = np.array([
        np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in x_fit.T
    ])
    x_fit = np.where(np.isfinite(x_fit), x_fit, median)
    x_eval = np.where(np.isfinite(x_eval), x_eval, median)
    scaler = StandardScaler().fit(x_fit, sample_weight=weights)
    model = HistGradientBoostingClassifier(**PARAMS)
    model.fit(scaler.transform(x_fit), labels, sample_weight=weights)
    require(model.n_iter_ == PARAMS["max_iter"] and np.array_equal(model.classes_, [0, 1]),
            "Unexpected boosting iterations or classes.")
    predictions = model.predict_proba(scaler.transform(x_eval))[:, 1]
    train_subjects = np.unique(subjects)
    metadata = {
        "train_n": int(train.sum()), "train_positive": int(labels.sum()), "train_subjects": train_subjects.tolist(),
        "evaluation_n": int(evaluate.sum()), "evaluation_subjects": np.unique(people[evaluate]).tolist(),
        "n_iter": int(model.n_iter_), "train_median": median.tolist(),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "train_weight_sum": float(weights.sum()),
        "person_class_weight_sums": {
            str(p): {str(c): float(weights[(subjects == p) & (labels == c)].sum()) for c in (0, 1)}
            for p in train_subjects
        },
    }
    return predictions, metadata


def fit_all(data, folds, partitions):
    x, y, people = data["Xcontext40"], data["y"], data["subjects"]
    outer = np.full(len(y), np.nan)
    inner = np.full((len(folds), len(y)), np.nan)
    fits = []
    for i, (fold, (dev, heldout, splits)) in enumerate(zip(folds, partitions, strict=True)):
        inner_fits = []
        for split, (train, val) in zip(fold["inner_val_folds"], splits, strict=True):
            inner[i, val], meta = fit_predict(x, y, people, train, val)
            inner_fits.append({"inner_fold": split["inner_fold"], **meta})
        outer[heldout], meta = fit_predict(x, y, people, dev, heldout)
        fits.append({"outer_fold": fold["outer_fold"], "heldout_subject": fold["heldout_subject"],
                     "inner_fits": inner_fits, "outer_fit": meta})
        print(f"C_boost fold {i+1}/{len(folds)}, held-out person {fold['heldout_subject']}", flush=True)
    return (outer, inner), fits


def add_ba(metrics):
    for row in [metrics["pooled"], *metrics["per_person"]]:
        recall, fpr = row["recall"], row["fpr"]
        row["ba"] = (recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None
    metrics["pooled_ba"] = metrics["pooled"]["ba"]
    return metrics


def save_evaluations(data, folds, partitions, arms, arrays):
    y, people = data["y"], data["subjects"]
    evaluations = {}
    for arm, (outer, inner) in arms.items():
        verify_scores(outer, inner, y, partitions)
        arrays[f"{arm}_probability"] = outer
        arrays[f"{arm}_inner_probability"] = inner
        evaluations[arm] = {}
        for policy in POLICIES:
            key = f"{arm}_{policy}"
            result, pred, threshold = policy_result(y, people, outer, inner, folds, policy)
            require(np.isfinite(threshold).all(), f"Nonfinite threshold for {key}.")
            np.testing.assert_array_equal(pred, outer >= threshold)
            inner_threshold = np.array([f["inner_point"]["threshold"] for f in result["folds"]])
            inner_pred = np.full(inner.shape, -1, dtype=np.int8)
            for i, (dev, heldout, _) in enumerate(partitions):
                require((threshold[heldout] == inner_threshold[i]).all(), f"Threshold binding for {key} differs.")
                inner_pred[i, dev] = inner[i, dev] >= inner_threshold[i]
            arrays.update({f"{key}_prediction": pred, f"{key}_threshold": threshold,
                           f"{key}_inner_prediction": inner_pred, f"{key}_inner_threshold": inner_threshold})
            add_ba(result["metrics"])
            evaluations[arm][policy] = result
    return evaluations


def paired_reference_differences(data, arrays, evaluations, reference):
    y, people = data["y"], data["subjects"]
    old = arrays["F_MEAN_ba_prediction"]
    contrasts = {}
    for arm, by_policy in evaluations.items():
        for policy, result in by_policy.items():
            name = f"{arm}_{policy}"
            new = arrays[f"{name}_prediction"]
            m = result["metrics"]
            delta = {k: m[k] - reference[k] for k in ("person_ba", "pooled_ba")}
            delta.update({k: m["pooled"][k] - reference["pooled"][k] for k in ("fn", "fp")})
            masks = {
                "recovered_misses": (y == 1) & (old == 0) & (new == 1),
                "new_misses": (y == 1) & (old == 1) & (new == 0),
                "removed_false_alarms": (y == 0) & (old == 1) & (new == 0),
                "new_false_alarms": (y == 0) & (old == 0) & (new == 1),
            }
            contrasts[f"{name}_minus_F_MEAN_ba"] = {
                "delta": delta, "changes": {
                    k: {"n": int(mask.sum()), "sample_ids": data["sample_ids"][mask].tolist(),
                        "by_person": {str(p): int((mask & (people == p)).sum()) for p in np.unique(people[mask])}}
                    for k, mask in masks.items()
                },
            }
    return contrasts


def main():
    protocol_path, scores_path, results_path = (HERE / name for name in ("protocol.json", "scores.npz", "results.json"))
    require(not any(p.exists() for p in (protocol_path, scores_path, results_path)), "Existing boost output; inspect first.")
    hashes = source_hashes()
    registration = read_json(REGISTERED)
    verify_registration(registration)
    data, folds, weighted, cached_reference = load_data()
    y, people = data["y"], data["subjects"]
    partitions, inner_fold_ids = partition(data, folds)
    verify_scores(*weighted, y, partitions)
    omp = [pool for pool in threadpool_info() if pool["user_api"] == "openmp"]
    require(omp and all(pool["num_threads"] == 4 for pool in omp), "Expected four OpenMP threads.")
    require(source_hashes() == hashes, "Input changed before locking protocol.")
    protocol = {
        "status": "locked_before_first_fit", "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "registration": REGISTERED.name,
        "registered_recipes": {k: registration[k] for k in ("C_boost", "F_BOOST")},
        "models": {
            "C_boost": {"learner": "HistGradientBoostingClassifier", "params": PARAMS, "features": "Xcontext40"},
            "F_BOOST": {"fit": False, "blend": {"C_weighted": 0.5, "C_boost": 0.5},
                        "cached_component": "round-02 new_camera_scores.npz"},
        },
        "preprocessing": "Round-02 person-class weights from binary labels; median and weighted scaling fit only on training rows.",
        "horizon_s": 30, "prediction_time": "old_t", "target_window": "[old_t+30,old_t+60)",
        "training_and_evaluation_target": "Mean future PVT reaction time >= 450 ms",
        "cohort": {"n": len(y), "positive": int(y.sum()), "negative": int((y == 0).sum()),
                   "subjects": np.unique(people).tolist()},
        "feature_names": data["context_feature_names"].tolist(),
        "policies": list(POLICIES), "folds": folds, "expected_fits": {"inner": 39, "outer": 13, "blend": 0},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                        "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"], "openmp_pools": omp},
        "source_path_root": str(OUTPUTS), "source_sha256": hashes,
    }
    with protocol_path.open("xb") as stream:
        stream.write(json_bytes(protocol))
        stream.flush()
        os.fsync(stream.fileno())

    boost, fits = fit_all(data, folds, partitions)
    blend = tuple((old + new) / 2 for old, new in zip(weighted, boost, strict=True))
    arrays = {k: data[k] for k in (*IDENTITY, "outer_fold", "mean_future_rt_ms")}
    arrays.update(inner_fold=inner_fold_ids, fold_ids=np.array([f["outer_fold"] for f in folds]),
                  heldout_subjects=np.array([f["heldout_subject"] for f in folds]),
                  C_weighted_probability=weighted[0], C_weighted_inner_probability=weighted[1])
    for name, values in cached_reference.items():
        arrays[f"F_MEAN_{name}"] = values
    evaluations = save_evaluations(data, folds, partitions, {"C_boost": boost, "F_BOOST": blend}, arrays)
    reference = add_ba(score_predictions(y, cached_reference["probability"], cached_reference["ba_prediction"], people))
    require(source_hashes() == hashes, "Input changed during boosting.")
    counts = {"inner": sum(len(f["inner_fits"]) for f in fits), "outer": len(fits), "blend": 0}
    require(counts == protocol["expected_fits"], "Wrong number of fits.")

    atomic_write(scores_path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(scores_path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), "Unexpected saved score keys.")
        for name, values in arrays.items():
            np.testing.assert_array_equal(saved[name], values, err_msg=name)
    report = {
        "status": "complete", "cohort": protocol["cohort"], "horizon_s": protocol["horizon_s"],
        "scope": "Exploratory development on the original 248 windows.", "evaluations": evaluations,
        "reused_reference_without_refit": {"F_MEAN_ba": reference},
        "paired_differences": paired_reference_differences(data, arrays, evaluations, reference),
        "fit_counts": counts, "fit_metadata": fits, "protocol_sha256": sha256(protocol_path),
        "scores_sha256": sha256(scores_path),
        "verification": {
            "original_cohort_order_and_labels_exact": True, "cache_row_ids_and_folds_exact": True,
            "no_participant_overlap_in_training_or_threshold_selection": True, "openmp_threads": 4,
            "evaluated_scores_finite": True, "scores_readback_exact": True, "sources_unchanged": True,
        },
        "score_layout": "Original row order. Inner matrices follow fold_ids; held-out positions use NaN and decision -1.",
    }
    atomic_write(results_path, lambda stream: stream.write(json_bytes(report)))
    for name, m in {
        **{f"{arm}_{p}": r["metrics"] for arm, by_policy in evaluations.items() for p, r in by_policy.items()},
        "F_MEAN_ba": reference,
    }.items():
        print(f"{name}: FN={m['pooled']['fn']}/51 FP={m['pooled']['fp']}/197 "
              f"person BA={m['person_ba']:.8f} pooled BA={m['pooled_ba']:.8f}", flush=True)


if __name__ == "__main__":
    main()
