"""Evaluate new threshold rules on saved nested predictions without fitting models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from threshold_rules import choose_threshold


SCRIPT = Path(__file__).resolve()
RUN = SCRIPT.parents[1]
SOURCE = RUN.parent / "brow_mouth_eye_forecast_20261206_run01"
CAMERA_ARMS = ("R0", "R1", "R2")
REUSED_ARMS = (*CAMERA_ARMS, "R_selected", "R3", "R4")
ARMS = (*REUSED_ARMS, "F_OR")
POLICIES = ("ba", "recall_near_ba")
SAMPLE_FIELDS = ("y", "subjects", "sample_ids", "keys")
SOURCE_FILES = {
    "dataset": "dataset.npz",
    "split": "split.json",
    "manifest": "sample_manifest.json",
    "camera_json": "camera/camera_results.json",
    "camera_npz": "camera/camera_predictions.npz",
    "sequence_json": "sequence/sequence_metrics.json",
    "sequence_npz": "sequence/sequence_predictions.npz",
    "teachers_json": "teachers/teachers_results.json",
    "teachers_npz": "teachers/teachers_predictions.npz",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path, names):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in names}


def atomic_write(path, write):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, result):
    content = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(content))


def indexed_folds(items, field, expected):
    indexed = {int(item[field]): item for item in items}
    require(set(indexed) == set(expected) and len(items) == len(indexed), f"Invalid {field} list")
    return indexed


def outer_arrays(path, prefix, arms):
    inputs = {
        "outer_fold": "outer_fold",
        **{name: prefix + name for name in SAMPLE_FIELDS},
        **{f"{arm}_{field}": (prefix if prefix else f"{arm}_") + field
           for arm in arms for field in ("probability", "prediction", "threshold")},
    }
    arrays = read_npz(path, inputs.values())
    return {name: arrays[source] for name, source in inputs.items()}


def check_outer(data, source, arms):
    for field in (*SAMPLE_FIELDS, "outer_fold"):
        np.testing.assert_array_equal(source[field], data[field], err_msg=f"{arms}: {field} order")
    for arm in arms:
        p, d, t = (source[f"{arm}_{field}"] for field in ("probability", "prediction", "threshold"))
        shape = data["y"].shape
        require(p.shape == d.shape == t.shape == shape, f"{arm}: invalid outer shape")
        require(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), f"{arm}: invalid outer scores")
        require(np.isfinite(t).all(), f"{arm}: invalid original thresholds")
        np.testing.assert_array_equal(d, p >= t, err_msg=f"{arm}: original threshold decision")


def check_person_split(record, subjects):
    holdout = int(record["heldout_subject"])
    dev = set(record["dev_pool_subjects"])
    require(dev == set(subjects) - {holdout}, "Invalid outer development cohort")
    groups = indexed_folds(record["inner_val_folds"], "inner_fold", range(3))
    covered = set()
    for split in groups.values():
        fit = set(split["inner_train_subjects"])
        val = set(split["inner_val_subjects"])
        require(len(fit) == 8 and len(val) == 4, "Invalid inner group size")
        require(fit | val == dev and not (fit & val or covered & val), "Inner person overlap")
        covered.update(val)
    require(covered == dev, "Incomplete inner partition")
    return groups


def json_inner_scores(groups, split, data, development):
    """Bind groups to the frozen split and every saved row to a dataset index."""
    indexed = indexed_folds(groups, "inner_fold", split)
    inner = np.full(len(data["y"]), np.nan)
    for group_id, group in indexed.items():
        expected = split[group_id]
        np.testing.assert_array_equal(group["fit_subjects"], expected["inner_train_subjects"])
        np.testing.assert_array_equal(group["val_subjects"], expected["inner_val_subjects"])
        idx = np.flatnonzero(np.isin(data["subjects"], group["val_subjects"]))
        rows = group["predictions"]
        for field, source in (("sample_id", "sample_ids"), ("key", "keys"), ("subject", "subjects"), ("y", "y")):
            np.testing.assert_array_equal([row[field] for row in rows], data[source][idx])
        inner[idx] = [row["probability"] for row in rows]
    np.testing.assert_array_equal(np.isfinite(inner), development)
    require(np.isnan(inner[~development]).all() and ((0 <= inner[development]) & (inner[development] <= 1)).all(),
            "Invalid inner scores or nonempty held-out person")
    return inner


def score_legacy_candidate(y, p, subjects, threshold):
    recall, fpr, _ = person_rates(y, p >= threshold, subjects)
    require(fpr <= 0.2 + 1e-12, "Original inner camera threshold violates cap")
    return round(recall, 12), -round(fpr, 12)


def load_scores(source):
    sources = {name: source / path for name, path in SOURCE_FILES.items()}
    data = read_npz(sources["dataset"], SAMPLE_FIELDS)
    people = data["subjects"]
    n = len(people)
    require(n == 248 and set(people) == set(range(2, 15)), "Unexpected cohort")
    require(len(set(data["sample_ids"])) == n and int(data["y"].sum()) == 51, "Invalid cohort labels or IDs")
    manifest = read_json(sources["manifest"])
    for field, name in (("y", "y"), ("subjects", "subject"), ("sample_ids", "sample_id"), ("keys", "key")):
        np.testing.assert_array_equal(data[field], [row[name] for row in manifest])

    split = read_json(sources["split"])["outer_folds"]
    fold_id_order = [int(f["outer_fold"]) for f in split]
    require(len(fold_id_order) == len(set(fold_id_order)) == 13, "Invalid outer fold list")
    require({f["heldout_subject"] for f in split} == set(people), "Outer holdouts do not cover all people")
    fold_by_subject = {f["heldout_subject"]: int(f["outer_fold"]) for f in split}
    data["outer_fold"] = np.array([fold_by_subject[person] for person in people], dtype=np.int64)
    camera = outer_arrays(sources["camera_npz"], "", ("R0", "R1"))
    sequence = outer_arrays(sources["sequence_npz"], "outer_", ("R2",))
    teachers = outer_arrays(sources["teachers_npz"], "", ("R_selected", "R3", "R4"))
    check_outer(data, camera, ("R0", "R1"))
    check_outer(data, sequence, ("R2",))
    check_outer(data, teachers, ("R_selected", "R3", "R4"))
    original = {
        arm: {field: file[f"{arm}_{field}"] for field in ("probability", "prediction", "threshold")}
        for file, subset in ((camera, ("R0", "R1")), (sequence, ("R2",)), (teachers, ("R_selected", "R3", "R4")))
        for arm in subset
    }
    camera_json = read_json(sources["camera_json"])
    sequence_json = read_json(sources["sequence_json"])
    teachers_json = read_json(sources["teachers_json"])
    camera_reports = indexed_folds(camera_json["outer_folds"], "outer_fold", fold_id_order)
    sequence_reports = indexed_folds(sequence_json["folds"], "outer_fold", fold_id_order)
    teacher_reports = indexed_folds(teachers_json["folds"], "outer_fold", fold_id_order)
    teacher_inputs = teachers_json["provenance"]["input_sha256"]
    hashes = {name: sha256(path) for name, path in sources.items()}
    for name in ("dataset", "split", "camera_json", "camera_npz", "sequence_json", "sequence_npz"):
        require(hashes[name] == teacher_inputs[name], f"Inconsistent teacher source hash: {name}")
    require(hashes["dataset"] == sequence_json["dataset_sha256"] and hashes["split"] == sequence_json["split_sha256"],
            "Inconsistent R2 source hash")
    require(hashes["teachers_json"] == sha256(sources["teachers_json"]), "Teacher source changed while reading")
    sequence_inner = read_npz(
        sources["sequence_npz"],
        ("outer_source_row", "inner_source_row", "inner_outer_fold", "inner_fold", "inner_probability"),
    )
    np.testing.assert_array_equal(sequence_inner["outer_source_row"], np.arange(n))
    require(set(sequence_inner["inner_outer_fold"]) == set(fold_id_order), "R2 inner fold IDs mismatch")
    require(len(sequence_inner["inner_source_row"]) == 12 * n, "R2 inner total size mismatch")
    saved_selection = read_npz(sources["teachers_npz"], ("selected_camera",))["selected_camera"]
    inner = {arm: np.full((len(split), n), np.nan) for arm in REUSED_ARMS}
    fold_metadata = []
    for matrix_row, record in enumerate(split):
        fid = int(record["outer_fold"])
        heldout_subject = int(record["heldout_subject"])
        camera_fold, sequence_fold, teacher_fold = (
            report[fid] for report in (camera_reports, sequence_reports, teacher_reports)
        )
        heldout = data["outer_fold"] == fid
        development = ~heldout
        require(all(f["heldout_subject"] == heldout_subject for f in (camera_fold, sequence_fold, teacher_fold)),
                "Saved source outer holdout mismatch")
        group_split = check_person_split(record, people)
        train_people = record["dev_pool_subjects"]
        for fit in (camera_fold["fit_subjects"], teacher_fold["fit_subjects"]):
            np.testing.assert_array_equal(fit, train_people)
        for arm in ("R0", "R1"):
            groups = camera_fold["camera_inner"][arm]["inner_folds"]
            inner[arm][matrix_row] = json_inner_scores(groups, group_split, data, development)
        for arm in ("R3", "R4"):
            groups = teacher_fold["arms"][arm]["inner_folds"]
            inner[arm][matrix_row] = json_inner_scores(groups, group_split, data, development)
        seq_mask = sequence_inner["inner_outer_fold"] == fid
        seq_idx = sequence_inner["inner_source_row"][seq_mask]
        seq_groups = sequence_inner["inner_fold"][seq_mask]
        np.testing.assert_array_equal(seq_idx, np.flatnonzero(development))
        require(set(seq_groups) == set(group_split), "Invalid R2 inner group IDs")
        for group_id, spec in group_split.items():
            expected = np.flatnonzero(np.isin(people, spec["inner_val_subjects"]))
            np.testing.assert_array_equal(seq_idx[seq_groups == group_id], expected)
        inner["R2"][matrix_row, seq_idx] = sequence_inner["inner_probability"][seq_mask]
        selected = teacher_fold["selected_camera"]
        legacy_inner_thresholds = {
            "R0": camera_fold["camera_inner"]["R0"]["threshold"],
            "R1": camera_fold["camera_inner"]["R1"]["threshold"],
            "R2": sequence_fold["inner_operating_point"]["threshold"],
        }
        for arm, threshold in legacy_inner_thresholds.items():
            require((original[arm]["threshold"][heldout] == threshold).all(),
                    f"Fold {fid}: historical {arm} threshold differs between inner and outer files")
        chosen_from_inner = max(
            CAMERA_ARMS,
            key=lambda arm: (
                *score_legacy_candidate(
                    data["y"][development], inner[arm][matrix_row, development], people[development],
                    legacy_inner_thresholds[arm],
                ),
                -CAMERA_ARMS.index(arm),
            ),
        )
        require(selected == chosen_from_inner and np.all(saved_selection[heldout] == selected),
                f"Fold {fid}: historical R_selected differs from old inner-only rule")
        inner["R_selected"][matrix_row] = inner[selected][matrix_row]
        for field in ("probability", "prediction", "threshold"):
            np.testing.assert_array_equal(original["R_selected"][field][heldout], original[selected][field][heldout])
        chosen_groups = teacher_fold["camera_inner"][selected]["inner_folds"]
        np.testing.assert_array_equal(
            inner["R_selected"][matrix_row], json_inner_scores(chosen_groups, group_split, data, development)
        )
        fold_metadata.append({
            "matrix_row": matrix_row, "outer_fold": fid, "heldout_subject": heldout_subject,
            "legacy_selected_camera": selected, "n_inner": int(development.sum()), "n_outer": int(heldout.sum()),
        })
    valid_mask = data["outer_fold"][None, :] != np.array(fold_id_order)[:, None]
    for arm, scores in inner.items():
        np.testing.assert_array_equal(np.isfinite(scores), valid_mask)
        require(np.isnan(scores[~valid_mask]).all() and ((0 <= scores[valid_mask]) & (scores[valid_mask] <= 1)).all(),
                f"{arm}: invalid inner probabilities")
    inner["F_OR"] = np.maximum(inner["R0"], inner["R1"])
    outer = {arm: original[arm]["probability"] for arm in REUSED_ARMS}
    outer["F_OR"] = np.maximum(outer["R0"], outer["R1"])
    source_hashes = {name: {"path": source_file.as_posix(), "sha256": hashes[name]}
                     for name, source_file in sources.items()}
    return data, outer, inner, original, fold_metadata, source_hashes


def person_rates(y, decision, person):
    """Compute class rates directly from a vector of binary decisions."""
    rates = {}
    for label in (0, 1):
        with_class = sorted(set(person[y == label]))
        rates[label] = float(np.mean([
            np.mean(decision[(y == label) & (person == subject)]) for subject in with_class
        ]))
    recall, fpr = rates[1], rates[0]
    return recall, fpr, (recall + 1.0 - fpr) / 2.0


def evaluate_decisions(y, probability, decision, person):
    tn, fp, fn, tp = map(int, np.bincount(2*y + decision, minlength=4))
    recall, fpr, ba = person_rates(y, decision, person)
    positives = probability[y == 1, None]
    negatives = probability[y == 0]
    auc = float(np.mean((positives > negatives) + 0.5 * (positives == negatives)))
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_positive": fn+tp, "n_negative": fp+tn,
        "pooled_recall": tp/(fn+tp), "pooled_fpr": fp/(fp+tn), "pooled_auc": auc,
        "person_recall": recall, "person_fpr": fpr, "person_ba": ba,
    }


def independent_inner_choices(y, p, people):
    """Enumerate every decision and count class proportions per person.

    This check uses the binary vectors directly. The public implementation
    instead uses weighted cumulative score counts.
    """
    thresholds = np.r_[np.unique(p), np.nextafter(np.max(p), np.inf)]
    predictions = p[None, :] >= thresholds[:, None]
    rates = {}
    for label in (0, 1):
        masks = [(y == label) & (people == person) for person in sorted(set(people[y == label]))]
        rates[label] = np.mean([predictions[:, mask].mean(axis=1) for mask in masks], axis=0)
    recall, fpr = rates[1], rates[0]
    ba = (recall + 1.0 - fpr) / 2.0
    best_ba = float(np.max(ba))
    best = max(range(len(ba)), key=lambda i: (round(float(ba[i]), 12), round(float(recall[i]), 12), -thresholds[i]))
    near = max(np.flatnonzero(ba >= best_ba - 0.02 - 1e-12),
               key=lambda i: (round(float(recall[i]), 12), round(float(ba[i]), 12), -thresholds[i]))
    return {
        policy: {
            "threshold": float(thresholds[i]), "person_recall": float(recall[i]), "person_fpr": float(fpr[i]),
            "person_ba": float(ba[i]), "best_ba": best_ba,
        }
        for policy, i in (("ba", best), ("recall_near_ba", near))
    }, len(thresholds)


def threshold_inputs(y, people, inner_probability, outer_mask):
    allowed = np.isfinite(inner_probability)
    np.testing.assert_array_equal(allowed, ~outer_mask, err_msg="Held-out rows entered threshold selection")
    return y[allowed], inner_probability[allowed], people[allowed]


def evaluate_policies(data, outer, inner, original, folds):
    y, subjects = data["y"], data["subjects"]
    outcomes = {}
    checks = 0
    for arm in ARMS:
        probability = outer[arm]
        record = {"outer_probability": probability.tolist(), "policies": {}}
        old = original.get(arm)
        if old is not None:
            record["original_fpr_cap"] = {
                "inner_person_fpr_cap": 0.2, "outer_decision": old["prediction"].astype(int).tolist(),
                "outer_threshold": old["threshold"].tolist(),
                "outer_metrics": evaluate_decisions(y, probability, old["prediction"], subjects),
            }
        else:
            record["original_fpr_cap"] = None
        for policy in POLICIES:
            record["policies"][policy] = {"folds": []}
        thresholds = {policy: np.empty(len(y), dtype=np.float64) for policy in POLICIES}
        for fold in folds:
            fid = fold["outer_fold"]
            heldout = data["outer_fold"] == fid
            inner_prob = inner[arm][fold["matrix_row"]]
            yi, pi, si = threshold_inputs(y, subjects, inner_prob, heldout)
            flipped_y = y.copy()
            flipped_y[heldout] = 1 - flipped_y[heldout]
            changed = threshold_inputs(flipped_y, subjects, inner_prob, heldout)
            for original_input, changed_input in zip((yi, pi, si), changed, strict=True):
                np.testing.assert_array_equal(original_input, changed_input)
            expected, candidate_count = independent_inner_choices(yi, pi, si)
            for policy in POLICIES:
                point = choose_threshold(yi, pi, si, policy)
                require(choose_threshold(*changed, policy) == point, f"{arm}/{policy}/{fid}: outer label changed threshold")
                require(point["threshold"] == expected[policy]["threshold"], f"{arm}/{policy}/{fid}: wrong threshold")
                for key in ("person_recall", "person_fpr", "person_ba", "best_ba"):
                    require(math.isclose(point[key], expected[policy][key], abs_tol=1e-12, rel_tol=0.0),
                            f"{arm}/{policy}/{fid}: incorrect {key}")
                thresholds[policy][heldout] = point["threshold"]
                record["policies"][policy]["folds"].append({
                    "outer_fold": fid, "heldout_subject": fold["heldout_subject"],
                    "n_inner": len(yi), "inner_n_positive": int(yi.sum()),
                    "n_outer": int(heldout.sum()), "candidate_count": candidate_count, "inner_selection": point,
                })
                checks += 1
        for policy, values in record["policies"].items():
            decision = (probability >= thresholds[policy]).astype(np.uint8)
            metrics = evaluate_decisions(y, probability, decision, subjects)
            values.update(outer_decision=decision.tolist(), outer_threshold=thresholds[policy].tolist(),
                          outer_metrics=metrics)
            if old is not None:
                reference = record["original_fpr_cap"]["outer_metrics"]
                values["delta_vs_original_cap"] = {
                    k: metrics[k] - reference[k] for k in ("fn", "fp", "person_recall", "person_fpr", "person_ba")
                }
        outcomes[arm] = record
    return outcomes, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Previous run with frozen scores")
    args = parser.parse_args()
    data, outer, inner, original, folds, sources = load_scores(args.source.resolve())
    outcomes, checks = evaluate_policies(data, outer, inner, original, folds)
    n = len(data["y"])
    require(checks == len(ARMS) * len(POLICIES) * len(folds), "Incomplete independent threshold checks")
    arrays = {
        **data,
        "fold_ids": np.array([f["outer_fold"] for f in folds], dtype=np.int64),
        "heldout_subjects": np.array([f["heldout_subject"] for f in folds], dtype=np.int64),
        **{f"{arm}_probability": outer[arm] for arm in ARMS},
        **{f"{arm}_inner_probability": inner[arm] for arm in ARMS},
    }
    score_path = RUN / "reused_scores.npz"
    meta_path = RUN / "reused_scores_metadata.json"
    results_path = RUN / "threshold_results.json"
    atomic_write(score_path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(score_path, allow_pickle=False) as reloaded:
        require(set(reloaded.files) == set(arrays), "Written score cache keys differ")
        for key, array in arrays.items():
            np.testing.assert_array_equal(reloaded[key], array, err_msg=f"Score cache readback: {key}")

    metadata = {
        "status": "complete", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": "DROZY future mean PVT reaction time >= 450 ms in [t+30,t+60)",
        "cohort": {"n": n, "positive": int(data["y"].sum()), "negative": int((data["y"] == 0).sum()),
                   "subjects": sorted(map(int, set(data["subjects"])))},
        "npz_sha256": sha256(score_path),
        "arm_names": list(ARMS),
        "outer_and_inner_layout": "Dataset order on the sample axis. Inner row i is fold_ids[i], "
                                  "with NaN for every sample of heldout_subjects[i].",
        "folds": folds,
        "r_selected": "Per-fold legacy camera selected from its original inner scores. Keep it fixed.",
        "f_or": "max(R0, R1) elementwise on the same inner and outer rows. No fitting or calibration.",
        "sources": sources,
        "code_sha256": {name.name: sha256(name) for name in (SCRIPT, SCRIPT.parent / "threshold_rules.py")},
        "verification": {
            "cohort_and_order_exactly_match_locked_source": True,
            "six_reused_outer_vectors_identical_to_saved_predictions": True,
            "original_selected_camera_reproduced_from_inner_only": True,
            "inner_rows_cover_only_and_all_outer_development_samples": True,
            "heldout_label_flip_has_no_effect_on_policy": True,
            "independently_exhaustive_threshold_checks": checks,
            "npz_readback_matches_all_arrays": True,
        },
    }
    results = {
        "scope": "Diagnostic on the same DROZY development cohort. No fitting or independent external validation.",
        "cohort": metadata["cohort"], "sample_ids": data["sample_ids"].tolist(),
        "folds": folds, "verification": metadata["verification"],
        "policy_rules": {
            "ba": "Max person BA, then max person recall, then lower threshold.",
            "recall_near_ba": "Max person recall at person BA >= best BA - 0.02, then max BA, then lower threshold.",
        },
        "person_ba_definition": "Mean of positive-person mean recall and negative-person mean specificity.",
        "fpr_cap_for_new_policies": None,
        "reused_scores_npz_sha256": metadata["npz_sha256"],
        "arms": outcomes,
    }
    write_json(meta_path, metadata)
    write_json(results_path, results)
    print(f"{len(ARMS)} arms, {n} rows, {checks} independent fold-policy checks. No models run.")
    for arm, record in outcomes.items():
        for policy, values in record["policies"].items():
            m = values["outer_metrics"]
            print(f"{arm:10s} {policy:14s} FN={m['fn']:2d} FP={m['fp']:3d} "
                  f"person_recall={m['person_recall']:.3f} BA={m['person_ba']:.3f}")


if __name__ == "__main__":
    main()
