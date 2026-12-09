"""Run only R3/R4 on the camera arm selected inside each outer fold.

R_selected copies the completed no-teacher scores and decisions. R2 students use
the original sequence trainer; its teachers use X1 camera summaries plus PVT/EEG.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import evaluate_tabular as tab
import evaluate_sequence as seq


RUN_DIR = Path(__file__).resolve().parents[1]
CAMERA_ARMS = ("R0", "R1", "R2")
ARMS = ("R_selected", *tab.TEACHER_SOURCES)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as result:
        return dict(result)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def by_id(records, key, expected, context):
    result = {row[key]: row for row in records}
    require(len(result) == len(records) and set(result) == set(expected), f"{context}: wrong {key} IDs")
    return result


def sample_row(data, index):
    return {
        "sample_id": str(data["sample_ids"][index]), "key": str(data["keys"][index]),
        "subject": int(data["subjects"][index]), "y": int(data["y"][index]),
    }


def rows_for(data, people):
    return np.flatnonzero(np.isin(data["subjects"], people))


def prediction_rows(data, idx, probability, by_seed=None):
    rows = tab._probability_rows(data, idx, probability)
    if by_seed is not None:
        for row, scores in zip(rows, by_seed, strict=True):
            row["probabilities_by_seed"] = scores.tolist()
    return rows


def check_probability(scores, shape, context):
    require(scores.shape == shape and np.all((scores >= 0) & (scores <= 1)),
            f"{context}: invalid probabilities")


def check_metadata(data, archive, index, prefix=""):
    for name in ("sample_ids", "keys", "subjects", "y"):
        require(np.array_equal(archive[prefix + name], data[name][index]),
                f"{prefix or 'camera'} artifact {name} differs from the dataset")


def check_operating_point(data, indices, p, cached, context):
    point = tab.choose_threshold(data["y"][indices], p, data["subjects"][indices])
    for name in ("threshold", "person_recall", "person_fpr"):
        require(point[name] == cached[name], f"{context}: inconsistent inner {name}")
    return point


def camera_candidates(data, folds, report, archive):
    n = len(data["y"])
    check_metadata(data, archive, np.arange(n))
    require(report["stage"] == "camera" and report["C"] == tab.C
            and report["person_fpr_cap"] == tab.FPR_CAP, "different tabular camera protocol")
    require(report["cohort_hash"] == tab._sha_array(data["sample_ids"])
            and report["label_hash"] == tab._sha_array(data["y"]), "camera cohort/label hash mismatch")
    expected_folds = [fold["outer_fold"] for fold in folds]
    records = by_id(report["outer_folds"], "outer_fold", expected_folds, "camera")
    require(archive["outer_fold"].shape == (n,), "invalid camera outer fold array")
    inner = {}
    outer = {}
    sample_ids = data["sample_ids"].tolist()
    for arm in ("R0", "R1"):
        p, d, t = (archive[f"{arm}_{kind}"] for kind in ("probability", "prediction", "threshold"))
        check_probability(p, (n,), arm)
        require(t.shape == (n,) and np.isfinite(t).all()
                and np.array_equal(d, (p >= t).astype(int)), f"{arm}: invalid decisions or thresholds")
        json_preds = by_id(report["outer_predictions"][arm], "sample_id", sample_ids, arm)
        for i, sample_id in enumerate(sample_ids):
            saved = json_preds[sample_id]
            require(all(saved.get(k) == v for k, v in sample_row(data, i).items())
                    and saved["probability"] == p[i] and saved["threshold"] == t[i]
                    and saved["decision"] == d[i] and saved["outer_fold"] == archive["outer_fold"][i],
                    f"{arm}: JSON/NPZ disagree for {sample_id}")
        outer[arm] = {"probability": p, "prediction": d, "threshold": t}

    for fold in folds:
        fid = fold["outer_fold"]
        heldout = fold["heldout_subject"]
        test = data["subjects"] == heldout
        development = rows_for(data, fold["dev_pool_subjects"])
        saved = records[fid]
        require(saved["heldout_subject"] == heldout and set(saved["fit_subjects"]) == set(fold["dev_pool_subjects"])
                and np.all(archive["outer_fold"][test] == fid), "camera outer split mismatch")
        inner[fid] = {}
        for arm in ("R0", "R1"):
            record = saved["camera_inner"][arm]
            ids = [split["inner_fold"] for split in fold["inner_val_folds"]]
            groups = by_id(record["inner_folds"], "inner_fold", ids, f"{arm} inner")
            p = np.full(n, np.nan)
            for split in fold["inner_val_folds"]:
                group = groups[split["inner_fold"]]
                fit, val = split["inner_train_subjects"], split["inner_val_subjects"]
                require(set(group["fit_subjects"]) == set(fit) and set(group["val_subjects"]) == set(val),
                        f"{arm}: inner person partition mismatch")
                idx = rows_for(data, val)
                preds = by_id(group["predictions"], "sample_id", data["sample_ids"][idx], f"{arm} validation")
                for i in idx:
                    row = preds[data["sample_ids"][i]]
                    require(all(row.get(k) == v for k, v in sample_row(data, i).items()),
                            f"{arm}: inner row metadata mismatch")
                    p[i] = row["probability"]
            point = check_operating_point(data, development, p[development], record, f"{arm} fold {fid}")
            require(np.all(outer[arm]["threshold"][test] == point["threshold"]),
                    f"{arm}: outer threshold differs from locked inner threshold")
            inner[fid][arm] = dict(point, inner_folds=record["inner_folds"])
    return inner, outer


def sequence_candidate(data, folds, report, archive):
    n = len(data["y"])
    index = archive["outer_source_row"]
    # R2 saved rows in dataset order and required the full cohort.
    require(np.array_equal(index, np.arange(n)), "R2 outer row index mismatch")
    check_metadata(data, archive, index, "outer_")
    require(report["status"] == "complete" and report["model"] == "R2"
            and report["head"] == "ordered_halves" and report["epochs"] == seq.EPOCHS
            and report["config"] == seq.CONFIG and report["seed_order"] == list(seq.SEEDS)
            and np.array_equal(archive["seed_order"], seq.SEEDS)
            and report["threshold"]["max_inner_macro_fpr"] == tab.FPR_CAP,
            "different or incomplete R2 protocol")
    p, d, t, by_seed = (archive["outer_" + name] for name in
                         ("probability", "prediction", "threshold", "probabilities_by_seed"))
    check_probability(by_seed, (n, len(seq.SEEDS)), "R2 outer by seed")
    require(p.shape == (n,) and t.shape == (n,) and np.isfinite(t).all()
            and np.array_equal(p, by_seed.mean(axis=1)) and np.array_equal(d, p >= t),
            "R2 outer decisions/ensemble do not match")
    require(archive["outer_fold"].shape == (n,), "invalid R2 outer fold array")

    source = archive["inner_source_row"]
    fold_ids = archive["inner_outer_fold"]
    split_ids = archive["inner_fold"]
    total = sum(len(rows_for(data, fold["dev_pool_subjects"])) for fold in folds)
    for vector in (source, fold_ids, split_ids):
        require(vector.shape == (total,) and vector.dtype.kind in "iu", "invalid R2 inner row index")
    inner_p = archive["inner_probability"]
    inner_d = archive["inner_prediction"]
    inner_seed = archive["inner_probabilities_by_seed"]
    check_probability(inner_seed, (total, len(seq.SEEDS)), "R2 inner by seed")
    require(np.array_equal(inner_p, inner_seed.mean(axis=1)) and inner_d.shape == (total,),
            "invalid R2 inner ensemble")
    expected_folds = [fold["outer_fold"] for fold in folds]
    saved = by_id(report["folds"], "outer_fold", expected_folds, "R2")
    result = {}
    for fold in folds:
        fid = fold["outer_fold"]
        heldout = fold["heldout_subject"]
        test = data["subjects"] == heldout
        development = rows_for(data, fold["dev_pool_subjects"])
        mask = fold_ids == fid
        require(np.array_equal(np.sort(source[mask]), development), "R2 inner development rows mismatch")
        require(saved[fid]["heldout_subject"] == heldout and np.all(archive["outer_fold"][test] == fid),
                "R2 outer held-out rows mismatch")
        point = check_operating_point(data, source[mask], inner_p[mask], saved[fid]["inner_operating_point"],
                                      f"R2 fold {fid}")
        threshold = point["threshold"]
        require(saved[fid]["threshold"] == threshold and np.all(t[test] == threshold)
                and np.array_equal(inner_d[mask], inner_p[mask] >= threshold),
                "R2 cached decisions/threshold disagree with inner validation")
        groups = []
        for split in fold["inner_val_folds"]:
            split_mask = mask & (split_ids == split["inner_fold"])
            idx = source[split_mask]
            require(np.array_equal(np.sort(idx), rows_for(data, split["inner_val_subjects"])),
                    "R2 inner validation rows mismatch")
            groups.append({
                "inner_fold": split["inner_fold"], "fit_subjects": split["inner_train_subjects"],
                "val_subjects": split["inner_val_subjects"],
                "predictions": prediction_rows(data, idx, inner_p[split_mask], inner_seed[split_mask]),
            })
        result[fid] = dict(point, inner_folds=groups)
    return result, {"probability": p, "prediction": d, "threshold": t, "probabilities_by_seed": by_seed}


def select_camera(inner):
    """Read only the three inner operating points for this outer fold."""
    return max(CAMERA_ARMS, key=lambda arm: (
        round(inner[arm]["person_recall"], 12), -round(inner[arm]["person_fpr"], 12),
        -CAMERA_ARMS.index(arm),
    ))


def fit_student(data, camera, train, evaluation, soft):
    y = data["y"]
    subjects = data["subjects"]
    if camera != "R2":
        x = data[tab.CAMERA_COLUMNS[camera][0]]
        predict = tab.fit_logistic(x[train], y[train], subjects[train], soft)
        return predict(x[evaluation]), None
    x = data["Xseq"]
    scores = []
    for seed in seq.SEEDS:
        p, _ = seq.fit_predict(x[train], y[train], subjects[train], x[evaluation], seed,
                               soft_targets=soft)
        scores.append(p)
    by_seed = np.column_stack(scores).astype(np.float64)
    return by_seed.mean(axis=1), by_seed


def teacher_student_fit(data, cache, camera, source, fit_people, excluded_people, evaluation):
    fit = rows_for(data, fit_people)
    require(not set(data["subjects"][evaluation]) & set(fit_people), "student fit crosses person boundary")
    teacher_camera = "R1" if camera == "R2" else camera
    q, audit = cache.probabilities(teacher_camera, source, fit_people, excluded_people)
    targets = (1 - tab.BETA) * data["y"][fit] + tab.BETA * q
    scores, by_seed = fit_student(data, camera, fit, evaluation, targets)
    oof_rows = prediction_rows(data, fit, q)
    for row, value in zip(oof_rows, targets, strict=True):
        row["student_soft_target"] = float(value)
    return scores, by_seed, {"teacher_fits": audit, "teacher_oof": oof_rows}


def evaluate(data, folds, cached_inner, cached_outer):
    """Fit the two matched students and keep the baseline exactly as cached."""
    y, people = data["y"], data["subjects"]
    cache = tab.TeacherOOF(data)
    n = len(y)
    selected = np.full(n, "", dtype="U2")
    fold_ids = np.full(n, -1, dtype=int)
    probabilities = {arm: np.full(n, np.nan) for arm in ARMS}
    thresholds = {arm: np.full(n, np.nan) for arm in ARMS}
    decisions = {arm: np.full(n, -1, dtype=np.int8) for arm in ARMS}
    seed_probabilities = {arm: np.full((n, len(seq.SEEDS)), np.nan) for arm in ARMS}
    fold_reports = []
    for fold in folds:
        fid = fold["outer_fold"]
        heldout = fold["heldout_subject"]
        train_people = fold["dev_pool_subjects"]
        development = rows_for(data, train_people)
        evaluation = rows_for(data, [heldout])
        inner = cached_inner[fid]
        camera = select_camera(inner)
        selected[evaluation] = camera
        fold_ids[evaluation] = fid
        baseline = cached_outer[camera]
        probabilities["R_selected"][evaluation] = baseline["probability"][evaluation]
        thresholds["R_selected"][evaluation] = baseline["threshold"][evaluation]
        decisions["R_selected"][evaluation] = baseline["prediction"][evaluation]
        if camera == "R2":
            seed_probabilities["R_selected"][evaluation] = baseline["probabilities_by_seed"][evaluation]
        entry = {
            "outer_fold": fid, "heldout_subject": heldout, "fit_subjects": train_people,
            "selected_camera": camera, "camera_inner": inner, "arms": {
                "R_selected": {"threshold": inner[camera]["threshold"], "cache_arm": camera},
            },
        }
        for arm, source in tab.TEACHER_SOURCES.items():
            inner_p = np.full(n, np.nan)
            inner_groups = []
            for split in fold["inner_val_folds"]:
                val_people = split["inner_val_subjects"]
                validation = rows_for(data, val_people)
                fit_people = split["inner_train_subjects"]
                p, by_seed, audit = teacher_student_fit(
                    data, cache, camera, source, fit_people, [heldout, *val_people], validation,
                )
                inner_p[validation] = p
                inner_groups.append({
                    "inner_fold": split["inner_fold"], "fit_subjects": fit_people, "val_subjects": val_people,
                    "predictions": prediction_rows(data, validation, p, by_seed), **audit,
                })
            p = inner_p[development]
            point = tab.choose_threshold(y[development], p, people[development])
            threshold = point["threshold"]
            point["metrics"] = tab.score_predictions(y[development], p, p >= threshold, people[development])
            p, by_seed, audit = teacher_student_fit(
                data, cache, camera, source, train_people, [heldout], evaluation,
            )
            probabilities[arm][evaluation] = p
            thresholds[arm][evaluation] = threshold
            decisions[arm][evaluation] = p >= threshold
            if by_seed is not None:
                seed_probabilities[arm][evaluation] = by_seed
            entry["arms"][arm] = {
                "teacher_source": source, "teacher_camera_summaries": "R1" if camera == "R2" else camera,
                "threshold": threshold, "inner_operating_point": point, "inner_folds": inner_groups,
                "outer_teacher_audit": audit,
            }
        fold_reports.append(entry)
        print(f"R3/R4 outer fold {fid} complete (person {heldout}, matched camera {camera})", flush=True)

    require(np.all(fold_ids >= 0), "outer folds did not cover the cohort")
    payload = {name: data[name] for name in ("y", "subjects", "keys", "sample_ids")}
    payload.update(outer_fold=fold_ids, selected_camera=selected, seed_order=np.array(seq.SEEDS))
    metrics = {}
    outer_predictions = {}
    for arm in ARMS:
        p, d, t = probabilities[arm], decisions[arm], thresholds[arm]
        check_probability(p, (n,), f"{arm} outer")
        require(np.array_equal(d, (p >= t).astype(int)) and np.isfinite(t).all(), f"{arm}: invalid decisions")
        for name, value in (
            ("probability", p), ("prediction", d), ("threshold", t),
            ("probabilities_by_seed", seed_probabilities[arm]),
        ):
            payload[f"{arm}_{name}"] = value
        metrics[arm] = tab.score_predictions(y, p, d, people)
        rows = prediction_rows(data, np.arange(n), p)
        for i, row in enumerate(rows):
            row.update(outer_fold=int(fold_ids[i]), selected_camera=str(selected[i]),
                       threshold=float(t[i]), decision=int(d[i]))
            if selected[i] == "R2":
                row["probabilities_by_seed"] = seed_probabilities[arm][i].tolist()
        outer_predictions[arm] = rows
    pairs = [(arm, "R_selected") for arm in tab.TEACHER_SOURCES]
    report = {
        "status": "complete", "arms": list(ARMS), "teacher_beta": tab.BETA, "teacher_fixed_C": tab.C,
        "fpr_cap_for_inner_selection": tab.FPR_CAP,
        "selection_rule": "max inner person recall under cap, lower FPR, then R0 before R1 before R2",
        "baseline": "exact cached per-fold predictions and thresholds of the selected no-teacher arm",
        "r2_student": {"epochs": seq.EPOCHS, "seeds": list(seq.SEEDS), "config": seq.CONFIG},
        "r2_teacher": "fixed logistic using X1 camera summaries and one privileged input",
        "teacher_cache_entries": len(cache.cache), "folds": fold_reports, "metrics": metrics,
        "outer_predictions": outer_predictions,
        "paired_bootstrap": tab.paired_bootstrap(y, people, probabilities, metrics, pairs),
    }
    return report, payload


def load_artifacts(dataset, split_path, camera_dir, sequence_dir, lock_path):
    paths = {
        "dataset": dataset, "split": split_path, "lock": lock_path,
        "camera_json": camera_dir / "camera_results.json",
        "camera_npz": camera_dir / "camera_predictions.npz",
        "sequence_json": sequence_dir / "sequence_metrics.json",
        "sequence_npz": sequence_dir / "sequence_predictions.npz",
    }
    hashes = {name: sha(path) for name, path in paths.items()}
    lock = read_json(lock_path)["sha256"]
    camera_report = read_json(paths["camera_json"])
    sequence_report = read_json(paths["sequence_json"])
    require(hashes["dataset"] == lock["dataset.npz"] == sequence_report["dataset_sha256"],
            "dataset does not match the protocol lock and R2 artifact")
    require(hashes["split"] == lock["split.json"] == sequence_report["split_sha256"],
            "split does not match the protocol lock and R2 artifact")
    architecture_hash = sha(seq.ARCH_PATH)
    require(architecture_hash == sequence_report["architecture_sha256"], "R2 architecture hash mismatch")
    require(sha(Path(tab.__file__)) == lock["code/evaluate_tabular.py"], "tabular evaluator differs from lock")
    data = tab.load_data(dataset, "teachers")
    data["Xseq"] = seq.load_data(dataset)["Xseq"]
    folds = tab.load_splits(split_path, data["subjects"])
    inner, outer = camera_candidates(data, folds, camera_report, read_npz(paths["camera_npz"]))
    r2_inner, outer["R2"] = sequence_candidate(data, folds, sequence_report, read_npz(paths["sequence_npz"]))
    for fid, candidate in r2_inner.items():
        inner[fid]["R2"] = candidate
    return data, folds, inner, outer, {
        "input_sha256": hashes, "sequence_architecture_sha256": architecture_hash,
        "sequence_evaluator_sha256_at_camera_lock": lock["code/evaluate_sequence.py"],
        "sequence_evaluator_sha256_with_soft_targets": sha(Path(seq.__file__)),
        "teacher_evaluator_sha256": sha(Path(__file__)),
        "camera_binding": "cohort/label hashes, exact rows and inner splits; dataset bytes bound by protocol lock",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RUN_DIR / "dataset.npz")
    parser.add_argument("--splits", type=Path, default=RUN_DIR / "split.json")
    parser.add_argument("--camera-dir", type=Path, default=RUN_DIR / "camera")
    parser.add_argument("--sequence-dir", type=Path, default=RUN_DIR / "sequence")
    parser.add_argument("--lock", type=Path, default=RUN_DIR / "locked_protocol.json")
    parser.add_argument("--out", type=Path, default=RUN_DIR / "teachers")
    parser.add_argument("--run", action="store_true", help="Fit R3/R4 after verifying inputs")
    args = parser.parse_args(argv)
    data, folds, inner, outer, provenance = load_artifacts(
        args.data, args.splits, args.camera_dir, args.sequence_dir, args.lock,
    )
    if not args.run:
        print("Camera and R2 artifacts verified. Selected arms by outer fold:")
        print(json.dumps({fid: select_camera(scores) for fid, scores in inner.items()}))
        return
    seq.torch.set_num_threads(2)
    seq.torch.set_num_interop_threads(1)
    report, payload = evaluate(data, folds, inner, outer)
    report["provenance"] = provenance
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "teachers_predictions.npz", **payload)
    seq.write_json(args.out / "teachers_results.json", report)


if __name__ == "__main__":
    main()
