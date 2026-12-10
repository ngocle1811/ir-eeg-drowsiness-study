"""Fixed-C, nested person-held-out evaluation for the future PVT minute task.

Pass the common cohort NPZ to both stages. No historical labels, models, or caches
are loaded. Importing this module performs no evaluation or file writes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


PEOPLE = tuple(range(2, 15))
CAMERA_COLUMNS = {"R0": ("X0", 4), "R1": ("X1", 10)}
TEACHER_SOURCES = {"R3": "PVT", "R4": "EEG"}
C = 0.3
BETA = 0.5
FPR_CAP = 0.2
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026


def load_data(path, stage):
    """Read the shared tabular cohort. The separate sequence model owns Xseq."""
    required = ["X0", "X1", "y", "subjects", "keys", "sample_ids"]
    if stage == "teachers":
        required.extend(TEACHER_SOURCES.values())
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in required}
    y = data["y"]
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("y must be a one-dimensional binary vector with both classes")
    n = len(y)
    subjects = data["subjects"]
    if subjects.shape != (n,) or subjects.dtype.kind not in "iu":
        raise ValueError("subjects must contain one integer person ID per row")
    if tuple(np.unique(subjects)) != PEOPLE:
        raise ValueError("the common cohort must contain all 13 development people, IDs 2–14")
    for name in ("keys", "sample_ids"):
        if data[name].shape != (n,) or data[name].dtype.kind != "U":
            raise ValueError(f"{name} must be a one-dimensional Unicode vector")
    if len(np.unique(data["sample_ids"])) != n or (data["sample_ids"] == "").any():
        raise ValueError("sample_ids must be nonempty and unique")
    for name, width in CAMERA_COLUMNS.values():
        x = np.asarray(data[name], dtype=np.float64)
        if x.shape != (n, width) or np.isinf(x).any():
            raise ValueError(f"{name} must have shape ({n}, {width}) and no infinities")
        data[name] = x
    if stage == "teachers":
        for name in TEACHER_SOURCES.values():
            x = np.asarray(data[name], dtype=np.float64)
            if x.ndim != 2 or x.shape[0] != n or x.shape[1] == 0 or not np.isfinite(x).all():
                raise ValueError(f"{name} must be a finite matrix with {n} rows")
            if name == "PVT" and x.shape[1] != 4:
                raise ValueError("PVT must have four past-only summary columns")
            data[name] = x
    data["y"] = y.astype(np.int8)
    return data


def load_splits(path, subjects):
    """Read the v2 manifest and verify partitions against the active cohort."""
    with Path(path).open(encoding="utf-8-sig") as handle:
        folds = json.load(handle)["outer_folds"]
    people = set(int(person) for person in np.unique(subjects))
    if len(folds) != len(people) or {f["heldout_subject"] for f in folds} != people:
        raise ValueError("outer_folds must hold each cohort person out exactly once")
    if len({f["outer_fold"] for f in folds}) != len(folds):
        raise ValueError("outer_fold IDs must be unique")
    for fold in folds:
        heldout = fold["heldout_subject"]
        train = fold["dev_pool_subjects"]
        pool = people - {heldout}
        if len(train) != len(pool) or set(train) != pool:
            raise ValueError(f"invalid outer training people for heldout person {heldout}")
        inner = fold["inner_val_folds"]
        if len(inner) != 3 or len({f["inner_fold"] for f in inner}) != 3:
            raise ValueError(f"expected three distinct inner folds for person {heldout}")
        seen = set()
        for split in inner:
            fit, val = split["inner_train_subjects"], split["inner_val_subjects"]
            val_set = set(val)
            if (
                len(fit) != 8 or len(val) != 4 or len(val_set) != 4
                or set(fit) != pool - val_set or not val_set <= pool or seen & val_set
            ):
                raise ValueError(f"invalid inner people for heldout person {heldout}")
            seen.update(val_set)
        if seen != pool:
            raise ValueError(f"inner validation does not cover outer pool for person {heldout}")
    return folds


def person_class_weights(y, subjects):
    """Reuse v2's rule: inverse rows per person, then equalize the two classes."""
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"training needs both classes, people: {np.unique(subjects).tolist()}")
    _, inverse, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    for label in (0, 1):
        mask = y == label
        weights[mask] *= 0.5 / weights[mask].sum()
    return weights * (len(y) / weights.sum())


def soft_label_rows(x, targets, weights):
    """Represent binary cross-entropy with fractional targets by weighted duplication."""
    n = len(targets)
    return (
        np.concatenate((x, x)),
        np.repeat([0, 1], n),
        np.concatenate((weights * (1 - targets), weights * targets)),
    )


def fit_logistic(x_fit, y_fit, subjects_fit, soft_targets=None):
    """Fit the fixed classifier and return a predictor accepting raw feature rows."""
    weights = person_class_weights(y_fit, subjects_fit)
    if np.isnan(x_fit).any():
        median = np.array([
            np.median(col[~np.isnan(col)]) if not np.isnan(col).all() else 0.0
            for col in x_fit.T
        ])
        empty = np.isnan(x_fit).all(axis=0)
    else:
        median = np.median(x_fit, axis=0)
        empty = np.zeros(x_fit.shape[1], dtype=bool)

    def impute(x):
        return np.where(empty, 0.0, np.where(np.isnan(x), median, x))

    x_fit = impute(x_fit)
    scaler = StandardScaler().fit(x_fit, sample_weight=weights)
    z_fit = scaler.transform(x_fit)
    if soft_targets is None:
        fit_rows, fit_labels, fit_weights = z_fit, y_fit, weights
    else:
        targets = np.asarray(soft_targets, dtype=np.float64)
        if targets.shape != y_fit.shape or not np.all((0 <= targets) & (targets <= 1)):
            raise ValueError("soft targets must be finite probabilities, one per training row")
        fit_rows, fit_labels, fit_weights = soft_label_rows(z_fit, targets, weights)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, tol=1e-10)
    model.fit(fit_rows, fit_labels, sample_weight=fit_weights)

    def predict(x):
        return model.predict_proba(scaler.transform(impute(x)))[:, 1]

    return predict


def _person_rates(y, decisions, subjects):
    def class_rate(label):
        mask = y == label
        if not mask.any():
            return None
        _, inverse, counts = np.unique(subjects[mask], return_inverse=True, return_counts=True)
        hits = np.bincount(inverse, weights=decisions[mask], minlength=len(counts))
        return float(np.mean(hits / counts))

    return class_rate(1), class_rate(0)


def choose_threshold(y, p, subjects):
    """Use pooled inner out-of-fold scores, averaging class-conditional rates by person."""
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("threshold selection needs both classes across inner validation")
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("threshold selection needs finite probabilities")
    # Every achievable decision on validation is represented. The final candidate
    # explicitly encodes an always-negative rule if only zero recall is feasible.
    candidates = np.append(np.unique(p), np.nextafter(1.0, np.inf))
    best_key = (-1.0, -1.0, -1.0)
    best = None
    for threshold in candidates:
        recall, fpr = _person_rates(y, p >= threshold, subjects)
        rank = (round(recall, 12), -round(fpr, 12), float(threshold))
        if fpr <= FPR_CAP + 1e-12 and rank > best_key:
            best_key = rank
            best = {
                "threshold": float(threshold), "person_recall": recall, "person_fpr": fpr,
                "candidate_count": int(len(candidates)),
            }
    return best


def _sha_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.dtype.str, array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


class TeacherOOF:
    """Cache confined to one dataset and process, with per-target fit provenance."""

    def __init__(self, data):
        self.y = data["y"]
        self.subjects = data["subjects"]
        self.label_hash = _sha_array(self.y)
        self.inputs = {
            (branch, source): np.column_stack((data[name], data[source]))
            for branch, (name, _) in CAMERA_COLUMNS.items()
            for source in TEACHER_SOURCES.values()
        }
        self.input_hashes = {key: _sha_array(x) for key, x in self.inputs.items()}
        self.cache = {}

    def probabilities(self, branch, source, train_people, excluded_people):
        """Return probabilities in dataset row order and the sorted-person fit audit."""
        train = set(train_people)
        excluded = set(excluded_people)
        cohort = set(self.subjects.tolist())
        if not train or train & excluded or train | excluded != cohort:
            raise ValueError("teacher fit and excluded people must partition the cohort")
        all_rows = np.flatnonzero(np.isin(self.subjects, list(train)))
        result = np.full(len(self.y), np.nan)
        audit = []
        x = self.inputs[(branch, source)]
        input_hash = self.input_hashes[(branch, source)]
        for target in sorted(train):
            fit = tuple(sorted(train - {target}))
            if target in fit or set(fit) & excluded:
                raise RuntimeError("teacher fit crossed a person boundary")
            cache_key = (fit, target, branch, source, input_hash, self.label_hash)
            target_rows = self.subjects == target
            if cache_key not in self.cache:
                fit_rows = np.isin(self.subjects, fit)
                try:
                    predictor = fit_logistic(x[fit_rows], self.y[fit_rows], self.subjects[fit_rows])
                except ValueError as error:
                    raise ValueError(f"teacher {source} target {target}, train {fit}: {error}") from error
                self.cache[cache_key] = predictor(x[target_rows])
            result[target_rows] = self.cache[cache_key]
            audit.append({"target_subject": target, "fit_subjects": list(fit)})
        return result[all_rows], audit


def score_predictions(y, p, pred, subjects):
    """Return pooled confusion and person-level rates with undefined values as null."""
    def one(yt, pt, dt):
        tn = int(np.sum((yt == 0) & (dt == 0)))
        fp = int(np.sum((yt == 0) & (dt == 1)))
        fn = int(np.sum((yt == 1) & (dt == 0)))
        tp = int(np.sum((yt == 1) & (dt == 1)))
        n0, n1 = tn + fp, fn + tp
        return {
            "n": n0 + n1, "n_pos": n1, "confusion": [[tn, fp], [fn, tp]],
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "recall": tp / n1 if n1 else None, "fpr": fp / n0 if n0 else None,
            "auc": float(roc_auc_score(yt, pt)) if n0 and n1 else None,
        }

    pooled = one(y, p, pred)
    per_person = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        per_person.append({"subject": int(subject), **one(y[mask], p[mask], pred[mask])})
    recall, fpr = _person_rates(y, pred, subjects)
    aucs = [row["auc"] for row in per_person if row["auc"] is not None]
    return {
        "pooled": pooled,
        "person_recall": recall,
        "person_fpr": fpr,
        "person_ba": (recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None,
        "within_person_auc_mean": float(np.mean(aucs)) if aucs else None,
        "per_person": per_person,
    }


def paired_bootstrap(y, subjects, predictions, summaries, pairs, draws=BOOTSTRAP_DRAWS):
    """Apply the same cluster resamples to the frozen out-of-fold predictions."""
    people, inverse = np.unique(subjects, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(people), size=(draws, len(people)))
    has_pos = np.bincount(inverse[y == 1], minlength=len(people)) > 0
    has_neg = np.bincount(inverse[y == 0], minlength=len(people)) > 0
    valid = np.any(has_pos[samples], axis=1) & np.any(has_neg[samples], axis=1)
    samples = samples[valid]
    names = ("person_recall", "person_fpr", "pooled_auc")
    values = {}
    points = {}
    for arm, summary in summaries.items():
        per_person = summary["per_person"]
        rec = np.array([row["recall"] for row in per_person], dtype=float)
        fpr = np.array([row["fpr"] for row in per_person], dtype=float)
        auc = []
        for selected in samples:
            counts = np.bincount(selected, minlength=len(people))
            # sklearn uses the same ranks as repeating all rows from each person.
            auc.append(roc_auc_score(y, predictions[arm], sample_weight=counts[inverse]))
        values[arm] = (np.nanmean(rec[samples], axis=1), np.nanmean(fpr[samples], axis=1), np.array(auc))
        points[arm] = (summary["person_recall"], summary["person_fpr"], summary["pooled"]["auc"])

    contrasts = {}
    for candidate, baseline in pairs:
        contrast = {}
        for i, name in enumerate(names):
            delta = values[candidate][i] - values[baseline][i]
            contrast[name] = {
                "delta": points[candidate][i] - points[baseline][i],
                "ci95": np.percentile(delta, [2.5, 97.5]).tolist() if len(delta) else None,
            }
        contrasts[f"{candidate}_minus_{baseline}"] = contrast
    return {
        "unit": "person", "seed": BOOTSTRAP_SEED, "requested_draws": draws,
        "valid_draws": int(valid.sum()), "dropped_single_class_draws": int((~valid).sum()),
        "contrasts": contrasts,
    }


def _probability_rows(data, idx, p):
    return [
        {
            "sample_id": str(data["sample_ids"][i]), "key": str(data["keys"][i]),
            "subject": int(data["subjects"][i]), "y": int(data["y"][i]), "probability": float(q),
        }
        for i, q in zip(idx, p, strict=True)
    ]


def evaluate_inner(data, fold, branch, teacher=None, source=None):
    """Create one score per outer-training row, then select a threshold."""
    x = data[CAMERA_COLUMNS[branch][0]]
    subjects, y = data["subjects"], data["y"]
    p = np.full(len(y), np.nan)
    validation = []
    for split in fold["inner_val_folds"]:
        fit_people = split["inner_train_subjects"]
        val_people = split["inner_val_subjects"]
        fit = np.isin(subjects, fit_people)
        val = np.flatnonzero(np.isin(subjects, val_people))
        entry = {"inner_fold": split["inner_fold"], "fit_subjects": fit_people, "val_subjects": val_people}
        soft = None
        if teacher is not None:
            excluded = {*val_people, fold["heldout_subject"]}
            q, audit = teacher.probabilities(branch, source, fit_people, excluded)
            soft = (1 - BETA) * y[fit] + BETA * q
            entry["teacher_fits"] = audit
        predict = fit_logistic(x[fit], y[fit], subjects[fit], soft)
        p[val] = predict(x[val])
        entry["predictions"] = _probability_rows(data, val, p[val])
        validation.append(entry)
    eligible = np.isin(subjects, fold["dev_pool_subjects"])
    threshold = choose_threshold(y[eligible], p[eligible], subjects[eligible])
    threshold["metrics"] = score_predictions(
        y[eligible], p[eligible], p[eligible] >= threshold["threshold"], subjects[eligible]
    )
    return {**threshold, "inner_folds": validation}


def select_camera(inner):
    """Break ties between camera arms by recall, FPR, then fewer inputs."""
    return max(
        CAMERA_COLUMNS,
        key=lambda arm: (
            round(inner[arm]["person_recall"], 12), -round(inner[arm]["person_fpr"], 12),
            -CAMERA_COLUMNS[arm][1],
        ),
    )


def evaluate(data, folds, stage):
    """Return JSON-ready results and an NPZ payload for the selected stage."""
    if stage not in ("camera", "teachers"):
        raise ValueError(f"unknown stage: {stage}")
    subjects, y = data["subjects"], data["y"]
    teacher = TeacherOOF(data) if stage == "teachers" else None
    arms = tuple(CAMERA_COLUMNS) if teacher is None else ("R_selected", *TEACHER_SOURCES)
    probabilities = {arm: np.full(len(y), np.nan) for arm in arms}
    thresholds = {arm: np.full(len(y), np.nan) for arm in arms}
    outer_folds = []
    chosen_camera = np.full(len(y), "", dtype="U2")
    outer_fold_id = np.full(len(y), -1, dtype=int)
    for fold in folds:
        heldout = fold["heldout_subject"]
        train_people = fold["dev_pool_subjects"]
        fit = np.isin(subjects, train_people)
        test = subjects == heldout
        outer_fold_id[test] = fold["outer_fold"]
        inner_camera = {arm: evaluate_inner(data, fold, arm) for arm in CAMERA_COLUMNS}
        chosen = select_camera(inner_camera) if teacher is not None else None
        entry = {
            "outer_fold": fold["outer_fold"], "heldout_subject": heldout,
            "fit_subjects": train_people, "camera_inner": inner_camera, "arms": {},
        }
        if chosen is not None:
            chosen_camera[test] = chosen
            entry["selected_camera"] = chosen
        for arm in arms:
            camera = arm if chosen is None else chosen
            x = data[CAMERA_COLUMNS[camera][0]]
            source = TEACHER_SOURCES.get(arm)
            inner = inner_camera[camera]
            soft = None
            record = {"camera": camera, "teacher_source": source}
            if source is not None:
                inner = evaluate_inner(data, fold, camera, teacher, source)
                q, audit = teacher.probabilities(camera, source, train_people, [heldout])
                record["outer_teacher_fits"] = audit
                record["inner"] = inner
                soft = (1 - BETA) * y[fit] + BETA * q
            else:
                record["inner_reference"] = camera
            threshold = inner["threshold"]
            predictor = fit_logistic(x[fit], y[fit], subjects[fit], soft)
            probabilities[arm][test] = predictor(x[test])
            thresholds[arm][test] = threshold
            record["threshold"] = threshold
            entry["arms"][arm] = record
        outer_folds.append(entry)

    pairs = [("R1", "R0")] if teacher is None else [(arm, "R_selected") for arm in TEACHER_SOURCES]
    if (outer_fold_id < 0).any() or any(not np.isfinite(p).all() for p in probabilities.values()):
        raise RuntimeError("outer folds did not generate a prediction for every row")
    summary = {}
    payload = {name: data[name] for name in ("y", "subjects", "keys", "sample_ids")}
    payload["outer_fold"] = outer_fold_id
    if teacher is not None:
        payload["selected_camera"] = chosen_camera
    outer_predictions = {}
    for arm in arms:
        p = probabilities[arm]
        pred = (p >= thresholds[arm]).astype(np.int8)
        summary[arm] = score_predictions(y, p, pred, subjects)
        payload[f"{arm}_probability"] = p
        payload[f"{arm}_prediction"] = pred
        payload[f"{arm}_threshold"] = thresholds[arm]
        rows = _probability_rows(data, np.arange(len(y)), p)
        for i, row in enumerate(rows):
            row.update(outer_fold=int(outer_fold_id[i]), decision=int(pred[i]), threshold=float(thresholds[arm][i]))
            if teacher is not None:
                row["selected_camera"] = str(chosen_camera[i])
        outer_predictions[arm] = rows

    report = {
        "stage": stage, "C": C, "teacher_beta": BETA if teacher is not None else None,
        "person_fpr_cap": FPR_CAP, "label_hash": _sha_array(y),
        "threshold_rule": "max person-mean recall under cap, then lower FPR, then higher threshold",
        "camera_arm_rule": "max inner recall, then lower inner FPR, then fewer features",
        "outer_folds": outer_folds, "metrics": summary, "outer_predictions": outer_predictions,
        "paired_bootstrap": paired_bootstrap(y, subjects, probabilities, summary, pairs),
    }
    if teacher is not None:
        report["teacher_cache_entries"] = len(teacher.cache)
    return report, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="directory for stage-specific results")
    parser.add_argument("--stage", required=True, choices=("camera", "teachers"))
    args = parser.parse_args(argv)
    data = load_data(args.data, args.stage)
    folds = load_splits(args.splits, data["subjects"])
    report, payload = evaluate(data, folds, args.stage)
    report.update(
        data_file=str(args.data.resolve()), split_file=str(args.splits.resolve()),
        cohort_hash=_sha_array(data["sample_ids"]),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    predictions_path = args.out / f"{args.stage}_predictions.npz"
    report_path = args.out / f"{args.stage}_results.json"
    np.savez_compressed(predictions_path, **payload)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.stage}: {len(data['y'])} rows, {len(folds)} outer folds")
    print(report_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
