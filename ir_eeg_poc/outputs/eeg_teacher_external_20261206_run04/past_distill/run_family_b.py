"""Fit the registered run04 family B once on the frozen 248-row cohort."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
OUT = RUN.parent
R1 = OUT / "brow_mouth_eye_forecast_20261206_run01"
R2 = OUT / "recall_ba_20261206_run02"
sys.path[:0] = [str(R2 / "code"), str(R1 / "code")]
from evaluate_tabular import load_splits, score_predictions
from run_new_candidates import POLICIES, fit_predict, policy_result

IDENTITY = ("sample_ids", "subjects", "keys", "t", "y")
REGISTRATION = RUN / "staged_protocol.json"
ALIGNED = RUN / "eeg_audit/aligned_past.npz"
ALIGNMENT = RUN / "eeg_audit/alignment.csv"
CONTEXT = R2 / "context_dataset.npz"
CAMERA = R2 / "new_camera_scores.npz"
FOLLOWUP = R2 / "followup_scores.npz"
SPLIT = R1 / "split.json"
SOURCE_FILES = (
    Path(__file__), REGISTRATION, ALIGNED, ALIGNMENT, RUN / "eeg_audit/audit.json",
    CONTEXT, CAMERA, FOLLOWUP, SPLIT, R1 / "dataset.npz",
    R2 / "code/run_new_candidates.py", R2 / "code/threshold_rules.py",
    R1 / "code/evaluate_tabular.py",
)
LOCK = HERE / "protocol.json"
MAP = HERE / "shuffle_mapping.npz"
MAP_AUDIT = HERE / "shuffle_audit.json"
SEED = 2026
BOOTSTRAP_DRAWS = 2000
TEACHERS = ("EEG24", "PVT4", "PVT4_EEG24", "PVT4_EOG17", "PVT4_EEG24_SHUFFLED")
SHUFFLED = TEACHERS[-1]
SMOOTH = "B_SMOOTH30"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def write_json(path, data):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def write_npz(path, data):
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, **data)
    temp.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<f8").tobytes()).hexdigest()


def input_hashes():
    return {path.relative_to(OUT).as_posix(): file_hash(path) for path in SOURCE_FILES}


def runtime():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__}


def names_for(stem):
    return stem + "_probability", stem + "_inner_probability"


def teacher_stem(source):
    return "T_" + source


def student_stem(source):
    return "B_" + source


def make_scopes(folds):
    scopes = []
    requested = defaultdict(set)
    for outer_index, fold in enumerate(folds):
        outer_person = fold["heldout_subject"]
        partitions = [(None, fold["dev_pool_subjects"], [outer_person])]
        partitions.extend(
            (split["inner_fold"], split["inner_train_subjects"], split["inner_val_subjects"])
            for split in fold["inner_val_folds"]
        )
        for inner_fold, train, evaluate in partitions:
            train = tuple(sorted(train))
            evaluate = tuple(sorted(evaluate))
            require(not set(train) & (set(evaluate) | {outer_person}), "Scope leakage.")
            scopes.append(dict(outer_index=outer_index, outer_fold=fold["outer_fold"],
                               outer_person=outer_person, inner_fold=inner_fold,
                               train=train, evaluate=evaluate))
            requested[train].update(evaluate)
            for recipient in train:
                allowed = tuple(person for person in train if person != recipient)
                requested[allowed].add(recipient)
    return scopes, dict(sorted(requested.items()))


def load_inputs():
    data = load_npz(ALIGNED)
    context, original = load_npz(CONTEXT), load_npz(R1 / "dataset.npz")
    camera, followup = load_npz(CAMERA), load_npz(FOLLOWUP)
    people, labels = data["subjects"], data["y"]
    for source in (context, original, camera, followup):
        for name in IDENTITY:
            np.testing.assert_array_equal(data[name], source[name], err_msg=name)
    np.testing.assert_array_equal(data["source_row"], np.arange(248))
    with ALIGNMENT.open(encoding="utf-8-sig", newline="") as file:
        alignment = list(csv.DictReader(file))
    np.testing.assert_array_equal(data["sample_ids"], [row["sample_id"] for row in alignment])
    for t, row in zip(data["t"], alignment):
        require(int(row["t_s"]) == t and float(row["past_pvt_max_response_s"]) < t
                and int(row["past_eeg_start_s"]) == t - 30 and int(row["past_eeg_end_s"]) == t,
                f"Past-signal alignment does not match for {row['sample_id']}.")
    np.testing.assert_array_equal(context["Xbase"], original["X1"])
    np.testing.assert_array_equal(np.unique(people), np.arange(2, 15))
    require(len(labels) == len(np.unique(data["sample_ids"])) == 248 and labels.sum() == 51,
            "Frozen row census does not match.")
    require(context["Xbase"].shape == (248, 10), "Original10 camera shape.")
    require(data["PVT"].shape == (248, 4) and data["EOG"].shape == (248, 17),
            "Past PVT/EOG shapes.")
    eeg = data["EEG_no_fz_unipolar_log_power_24"]
    require(eeg.shape == (248, 24), "Past EEG24 shape.")
    eeg_names = data["EEG_no_fz_unipolar_log_power_24_names"].tolist()
    require([name.split("__")[1] for name in eeg_names] ==
            [ch for ch in ("Cz", "C3", "C4", "Pz") for _ in range(6)], "EEG24 channels.")
    folds = load_splits(SPLIT, people)
    fold_by_person = {f["heldout_subject"]: f["outer_fold"] for f in folds}
    row_fold = np.array([fold_by_person[p] for p in people])
    for source in (data, camera, followup):
        np.testing.assert_array_equal(row_fold, source["outer_fold"])
    for hard, tree, fused in zip(names_for("C_weighted"), names_for("C_tree"), names_for("F_MEAN")):
        np.testing.assert_array_equal((camera[hard] + camera[tree]) / 2, followup[fused])
    data["Xbase"] = context["Xbase"]
    data["camera_feature_names"] = original["feature_names"]
    data["session_order"] = np.array([int(key.split("-")[1]) for key in data["keys"]])
    data["eeg24"] = eeg
    return data, folds, camera, followup


def correlation(left, right):
    keep = np.isfinite(left) & np.isfinite(right)
    x, y = left[keep], right[keep]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def make_mapping(people, session, allowed):
    """Rotate person blocks by the largest block, after seeded within-stratum randomization."""
    mapping = np.full(len(people), -1, dtype=np.int16)
    train = np.isin(people, allowed)
    for order in np.unique(session[train]):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(order), *allowed]))
        in_stratum = train & (session == order)
        groups = [rng.permutation(np.flatnonzero(in_stratum & (people == person)))
                  for person in rng.permutation(np.unique(people[in_stratum]))]
        largest = max(map(len, groups))
        require(2 * largest <= in_stratum.sum(),
                f"Cross-person permutation impossible: {allowed}, session {order}.")
        rows = np.concatenate(groups)
        mapping[rows] = np.roll(rows, largest)
    check_mapping(mapping, people, session, allowed)
    return mapping


def check_mapping(mapping, people, session, allowed):
    rows = np.flatnonzero(np.isin(people, allowed))
    donors = mapping[rows]
    require(np.array_equal(np.sort(donors), rows), "Shuffle uses out-of-scope or repeated donor.")
    require(np.all(people[rows] != people[donors]), "Shuffle used same person.")
    require(np.array_equal(session[rows], session[donors]), "Shuffle changed session order.")
    require(np.all(mapping[~np.isin(people, allowed)] == -1), "Shuffle touched held-out rows.")


def lock_run(data, requested, scopes):
    require(not LOCK.exists(), "Protocol already locked. Use --run.")
    people, session = data["subjects"], data["session_order"]
    eeg = data["eeg24"]
    mappings = []
    records = []
    for fit_id, allowed in enumerate(requested):
        require(np.array_equal(np.unique(data["y"][np.isin(people, allowed)]), [0, 1]),
                f"Teacher scope lacks a class: {allowed}.")
        mapping = make_mapping(people, session, allowed)
        mappings.append(mapping)
        rows = np.flatnonzero(mapping >= 0)
        before, after = eeg[rows], eeg[mapping[rows]]
        corr = [correlation(x, y) for x, y in zip(before.T, after.T)]
        defined = [x for x in corr if x is not None]
        records.append(dict(fit_id=fit_id, allowed_people=list(allowed), n=len(rows),
                            rows_by_session_order={str(o): int((session[rows] == o).sum())
                                                   for o in np.unique(session[rows])},
                            feature_pearson_r=corr, mean_r=float(np.mean(defined)),
                            mean_abs_r=float(np.mean(np.abs(defined))),
                            max_abs_r=float(np.max(np.abs(defined)))))
    write_npz(MAP, dict(sample_ids=data["sample_ids"], subjects=people, session_order=session,
                        fit_id=np.arange(len(mappings)), donor_row=np.stack(mappings)))
    write_json(MAP_AUDIT, dict(seed=SEED, cross_person=True, same_session_order=True,
                               fallback_count=0, feature_names=data["EEG_no_fz_unipolar_log_power_24_names"].tolist(),
                               correlation="Pearson per feature between aligned and permuted, within training rows",
                               fits=records))
    registration = read_json(REGISTRATION)
    require(registration["status"] == "registered_before_new_candidate_fits", "Parent protocol not locked.")
    write_json(LOCK, dict(status="locked_before_all_family_B_fits",
                         locked_at_utc=datetime.now(timezone.utc).isoformat(),
                         registered_family=registration["family_B"],
                         primary_policy="ba", secondary_policy="recall_near_ba",
                         screen=registration["screen_before_results"],
                         source_hashes_sha256=input_hashes(), software=runtime(),
                         teachers=list(TEACHERS), teacher_fit_sets=len(requested), scopes=len(scopes),
                         teacher_fit_budget=len(TEACHERS) * len(requested),
                         student_fit_budget=(len(TEACHERS) + 1) * len(scopes),
                         models={"C": 0.3, "solver": "lbfgs", "max_iter": 2000, "tol": 1e-10,
                                 "reuse": "run02 fit_predict C_weighted and policy_result"},
                         input_feature_names={"EEG24": data["EEG_no_fz_unipolar_log_power_24_names"].tolist(),
                                              "EOG17": data["EOG_names"].tolist(),
                                              "PVT4": data["PVT_names"].tolist(),
                                              "student": data["camera_feature_names"].tolist()},
                         shuffle={"seed": SEED, "fallback_count": 0, "mapping_sha256": file_hash(MAP),
                                  "audit_sha256": file_hash(MAP_AUDIT), "test_EEG": "aligned and unshuffled",
                                  "mapping_index": "fit_id by lexicographic allowed people, donor row by sample ID order"},
                         score_layout={"outer": "[sample]", "inner": "[outer split index, sample]",
                                       "inner_missing": "NaN on outer held-out rows",
                                       "teacher_targets": "[student fit scope index, sample], NaN outside its fit people",
                                       "probability_hash": "sha256 of contiguous little-endian float64 bytes"},
                         inner_teacher_errors="Use fixed 0.5 decision for pre-threshold diagnostics, and per-person Brier.",
                         bootstrap={"draws": BOOTSTRAP_DRAWS, "seed": SEED, "unit": "person",
                                    "count_delta": "sums on a resample of 13 people with replacement"}))
    print(f"Locked {len(scopes)} student scopes and {len(requested)} teacher fit sets before fitting.", flush=True)


def fit_teachers(data, requested, mapping):
    people, y = data["subjects"], data["y"]
    pvt, eeg, eog = data["PVT"], data["eeg24"], data["EOG"]
    pvt_eeg = np.column_stack((pvt, eeg))
    features = dict(EEG24=eeg, PVT4=pvt, PVT4_EEG24=pvt_eeg,
                    PVT4_EOG17=np.column_stack((pvt, eog)), PVT4_EEG24_SHUFFLED=pvt_eeg)
    cache = {}
    fit_records = []
    for fit_id, (allowed, recipients) in enumerate(requested.items()):
        train, evaluate = np.isin(people, allowed), np.isin(people, sorted(recipients))
        require(not (train & evaluate).any(), "Teacher evaluated a training person.")
        check_mapping(mapping[fit_id], people, data["session_order"], allowed)
        for source, matrix in features.items():
            x_train = matrix[train]
            if source == SHUFFLED:
                x_train = np.column_stack((pvt[train], eeg[mapping[fit_id, train]]))
            p, _ = fit_predict(x_train, y[train], people[train], matrix[evaluate], "C_weighted")
            require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), "Invalid teacher probabilities.")
            aligned = np.full(len(y), np.nan)
            aligned[evaluate] = p
            cache[(allowed, source)] = aligned
            fit_records.append(dict(fit_id=fit_id, source=source, train_people=list(allowed),
                                    train_n=int(train.sum()), train_positive=int(y[train].sum()),
                                    predicted_people=sorted(recipients),
                                    predicted_n=int(evaluate.sum()), prediction_sha256=vector_hash(p)))
    print(f"Fit {len(fit_records)} direct and cross-fit teachers, deduplicated by people and source.", flush=True)
    return cache, fit_records


def fit_students(data, folds, scopes, requested, cache):
    people, y, x = data["subjects"], data["y"], data["Xbase"]
    relevant_arms = [SMOOTH, *map(student_stem, TEACHERS), *map(teacher_stem, TEACHERS)]
    score = {arm: (np.full(len(y), np.nan), np.full((len(folds), len(y)), np.nan))
             for arm in relevant_arms}
    targets = {source: np.full((len(scopes), len(y)), np.nan) for source in TEACHERS}
    fit_ids = {allowed: index for index, allowed in enumerate(requested)}
    records = []
    for scope_id, scope in enumerate(scopes):
        train_people = scope["train"]
        train = np.isin(people, train_people)
        evaluate = np.isin(people, scope["evaluate"])
        require(not set(train_people) & (set(scope["evaluate"]) | {scope["outer_person"]}),
                "Student training scope includes a held-out person.")
        donor_fits = {}
        for target_person in train_people:
            allowed = tuple(p for p in train_people if p != target_person)
            require(not set(allowed) & (set(scope["evaluate"]) | {scope["outer_person"], target_person}),
                    "Teacher used target, inner-validation, or outer-held-out person.")
            donor_fits[str(target_person)] = fit_ids[allowed]
            target_rows = people == target_person
            for source in TEACHERS:
                targets[source][scope_id, target_rows] = cache[(allowed, source)][target_rows]
        student_targets = {SMOOTH: .7 * y[train] + .15}
        evidence = {}
        for source in TEACHERS:
            p_train = targets[source][scope_id, train]
            p_direct = cache[(train_people, source)][evaluate]
            require(np.isfinite(p_train).all() and np.isfinite(p_direct).all(), "Incomplete teacher targets.")
            student_targets[student_stem(source)] = .7 * y[train] + .3 * p_train
            evidence[source] = dict(teacher_probability_sha256=vector_hash(p_train),
                                    student_soft_label_sha256=vector_hash(student_targets[student_stem(source)]),
                                    per_target_person_sha256={
                                        str(p): vector_hash(targets[source][scope_id, people == p])
                                        for p in train_people},
                                    direct_teacher_probability_sha256=vector_hash(p_direct))
            outer, inner = score[teacher_stem(source)]
            output = outer if scope["inner_fold"] is None else inner[scope["outer_index"]]
            require(np.isnan(output[evaluate]).all(), "Repeated teacher score row.")
            output[evaluate] = p_direct
        for arm, soft in student_targets.items():
            fitted, _ = fit_predict(x[train], y[train], people[train], x[evaluate], "C_weighted", soft=soft)
            outer, inner = score[arm]
            output = outer if scope["inner_fold"] is None else inner[scope["outer_index"]]
            require(np.isnan(output[evaluate]).all(), "Repeated student score row.")
            output[evaluate] = fitted
        records.append(dict(scope_id=scope_id, **scope, train_n=int(train.sum()),
                            evaluate_n=int(evaluate.sum()), direct_fit_id=fit_ids[train_people],
                            target_fit_id_by_person=donor_fits, sources=evidence,
                            smooth_soft_label_sha256=vector_hash(student_targets[SMOOTH])))
    return score, targets, records


def brier(y, p, people):
    squared_error = (p - y) ** 2
    by_person = {str(s): float(squared_error[people == s].mean()) for s in np.unique(people)}
    return dict(person_mean=float(np.mean(list(by_person.values()))),
                sample_mean=float(squared_error.mean()), per_person=by_person)


def with_ba(summary):
    for row in [summary["pooled"], *summary["per_person"]]:
        recall, fpr = row["recall"], row["fpr"]
        row["ba"] = None if recall is None or fpr is None else (recall + 1 - fpr) / 2
    return summary


def audit_teacher(y, people, p, inner, folds):
    finite = np.isfinite(inner)
    inner_people = np.broadcast_to(people, inner.shape)[finite]
    inner_y = np.broadcast_to(y, inner.shape)[finite]
    p_inner = inner[finite]
    scope_reports = []
    for outer_index, fold in enumerate(folds):
        for split in fold["inner_val_folds"]:
            val = np.isin(people, split["inner_val_subjects"])
            inner_p = inner[outer_index, val]
            scope_reports.append(dict(outer_fold=fold["outer_fold"], inner_fold=split["inner_fold"],
                                      validation_people=split["inner_val_subjects"],
                                      brier=brier(y[val], inner_p, people[val]),
                                      at_fixed_half=with_ba(score_predictions(y[val], inner_p, inner_p >= .5, people[val]))))
    return dict(outer_brier=brier(y, p, people), inner_repeated_brier=brier(inner_y, p_inner, inner_people),
                outer_at_fixed_half=with_ba(score_predictions(y, p, p >= .5, people)),
                inner_repeated_at_fixed_half=with_ba(score_predictions(inner_y, p_inner, p_inner >= .5, inner_people)),
                inner_scopes=scope_reports)


def paired_comparison(new, ref, draws, new_brier=None, ref_brier=None):
    a, b = new["per_person"], ref["per_person"]
    require([r["subject"] for r in a] == [r["subject"] for r in b], "Unpaired people.")
    cols = ("recall", "fpr", "fn", "fp")
    d = {name: np.array([v[name] for v in a], dtype=float) - np.array([v[name] for v in b], dtype=float)
         for name in cols}
    point = {"recall": new["person_recall"] - ref["person_recall"],
             "fpr": new["person_fpr"] - ref["person_fpr"],
             "ba": new["person_ba"] - ref["person_ba"],
             "fn": new["pooled"]["fn"] - ref["pooled"]["fn"],
             "fp": new["pooled"]["fp"] - ref["pooled"]["fp"]}
    if new_brier is not None:
        d["brier"] = np.array([new_brier["per_person"][str(row["subject"])] -
                               ref_brier["per_person"][str(row["subject"])] for row in a])
        point["brier"] = new_brier["person_mean"] - ref_brier["person_mean"]
    valid = np.isfinite(d["recall"][draws]).any(axis=1) & np.isfinite(d["fpr"][draws]).any(axis=1)
    draws = draws[valid]
    replicates = {k: (np.nansum(v[draws], axis=1) if k in ("fn", "fp")
                      else np.nanmean(v[draws], axis=1)) for k, v in d.items()}
    replicates["ba"] = (replicates["recall"] - replicates["fpr"]) / 2
    interval = {k: np.quantile(v, [.025, .975]).tolist() for k, v in replicates.items()}
    per_person = []
    for i, row in enumerate(a):
        delta = {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in d.items()}
        delta["ba"] = None if row["ba"] is None else row["ba"] - b[i]["ba"]
        per_person.append(dict(subject=row["subject"], **delta))
    return dict(delta=point, interval_95=interval, bootstrap_draws_used=len(draws), per_person=per_person)


def finalize(data, folds, camera, followup, score, targets, scopes, fit_records):
    y, people = data["y"], data["subjects"]
    single = [SMOOTH, *map(student_stem, TEACHERS)]
    fused = [arm + "_FUSED" for arm in single]
    score["C_weighted"] = tuple(camera[key] for key in names_for("C_weighted"))
    score["C_tree"] = tuple(camera[key] for key in names_for("C_tree"))
    score["F_MEAN"] = tuple(followup[key] for key in names_for("F_MEAN"))
    for arm, combo in zip(single, fused):
        score[combo] = tuple((p_student + p_tree) / 2 for p_student, p_tree in zip(score[arm], score["C_tree"]))

    payload = {name: data[name] for name in (*IDENTITY, "outer_fold")}
    payload["inner_outer_fold_order"] = np.array([f["outer_fold"] for f in folds])
    results, direct = {}, {}
    for arm, (outer, inner) in score.items():
        require(np.isfinite(outer).all() and np.all((outer >= 0) & (outer <= 1)), f"Invalid scores: {arm}")
        payload.update(zip(names_for(arm), (outer, inner)))
        results[arm] = {}
        for policy in POLICIES:
            result, prediction, threshold = policy_result(y, people, outer, inner, folds, policy)
            result["metrics"] = with_ba(result["metrics"])
            results[arm][policy] = result
            for suffix, value in (("prediction", prediction), ("threshold", threshold)):
                name = f"{arm}_{policy}_{suffix}"
                payload[name] = value
                if arm in ("C_weighted", "C_tree", "F_MEAN"):
                    cached = followup if arm == "F_MEAN" else camera
                    np.testing.assert_array_equal(value, cached[name], err_msg=name)
        if arm.startswith("T_"):
            direct[arm] = audit_teacher(y, people, outer, inner, folds)

    n_people = len(np.unique(people))
    draws = np.random.default_rng(SEED).integers(0, n_people, (BOOTSTRAP_DRAWS, n_people))
    comparisons, screens = {}, {}
    for policy in POLICIES:
        pairs = {}
        for candidates, base, suffix in ((single, "C_weighted", ""), (fused, "F_MEAN", "_FUSED")):
            for arm in candidates:
                refs = [base]
                if arm != SMOOTH + suffix:
                    refs.append(SMOOTH + suffix)
                if arm == "B_PVT4_EEG24" + suffix:
                    refs.extend([s + suffix for s in ("B_PVT4", "B_PVT4_EOG17", "B_PVT4_EEG24_SHUFFLED")])
                for ref in refs:
                    pairs[f"{arm}_vs_{ref}"] = paired_comparison(
                        results[arm][policy]["metrics"], results[ref][policy]["metrics"], draws)
        for arm in direct:
            refs = ["T_PVT4"] if arm != "T_PVT4" else []
            if arm == "T_PVT4_EEG24":
                refs.extend(("T_PVT4_EEG24_SHUFFLED", "T_PVT4_EOG17"))
            for ref in refs:
                pairs[f"{arm}_vs_{ref}"] = paired_comparison(
                    results[arm][policy]["metrics"], results[ref][policy]["metrics"], draws,
                    direct[arm]["outer_brier"], direct[ref]["outer_brier"])
        comparisons[policy] = pairs
        screens[policy] = {}
        for arm in fused:
            m = results[arm][policy]["metrics"]
            d = pairs[f"{arm}_vs_F_MEAN"]["delta"]
            absolute = m["person_ba"] >= .65 and m["person_fpr"] <= .45 and m["pooled"]["fn"] <= 18
            improvement = ((d["ba"] >= .02 and d["fn"] <= 0)
                           or (d["fn"] <= -3 and d["ba"] >= 0))
            comparator_names = [SMOOTH + "_FUSED", "B_PVT4_EEG24_SHUFFLED_FUSED", "B_PVT4_FUSED"]
            specificity = None
            if arm == "B_PVT4_EEG24_FUSED":
                specificity = {
                    ref: pairs[f"{arm}_vs_{ref}"]["delta"]["ba"] >= 0
                    and pairs[f"{arm}_vs_{ref}"]["delta"]["fn"] <= 0 for ref in comparator_names
                }
            screens[policy][arm] = dict(absolute=absolute, matched_improvement=improvement,
                                        combined_eeg_specificity=specificity)

    score_path, target_path, provenance_path = [HERE / name for name in
        ("scores.npz", "teacher_targets.npz", "provenance.json")]
    write_npz(score_path, payload)
    write_npz(target_path, dict(sample_ids=data["sample_ids"], subjects=people,
                                scope_id=np.arange(len(scopes)), **targets))
    write_json(provenance_path, dict(protocol_sha256=file_hash(LOCK), target_file_sha256=file_hash(target_path),
                                    cache_key="exact sorted allowed people and teacher source",
                                    teacher_fits=fit_records, student_scopes=scopes))
    write_json(HERE / "metrics.json", dict(
        status="complete_development_only", cohort=dict(n=248, people=13, positive=51, negative=197),
        primary_camera_arms=["F_MEAN", *fused], secondary_camera_arms=["C_weighted", *single],
        exact_cached_controls_verified=True, policies=list(POLICIES), evaluations=results,
        teacher_audit=direct, paired_differences=comparisons, screen=screens,
        n_teacher_fits=len(fit_records), n_student_fits=len(scopes) * len(single),
        shuffle={"mapping": MAP.name, "audit": MAP_AUDIT.name, "fallback_count": 0},
        sha256={p.name: file_hash(p) for p in (LOCK, score_path, target_path, provenance_path, MAP, MAP_AUDIT)}))
    for arm in ("F_MEAN", *fused, "C_weighted", *single, *direct):
        for policy, result in results[arm].items():
            m = result["metrics"]
            pooled = m["pooled"]
            print(f"{arm} {policy}: BA={m['person_ba']:.6f} FN={pooled['fn']} FP={pooled['fp']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--lock", action="store_true")
    modes.add_argument("--run", action="store_true")
    opts = parser.parse_args()
    data, folds, camera, followup = load_inputs()
    scopes, requested = make_scopes(folds)
    require(len(scopes) == 52, "Wrong outer/inner scope count.")
    if opts.lock:
        lock_run(data, requested, scopes)
        return
    require(not (HERE / "metrics.json").exists(), "Family B has already completed.")
    protocol = read_json(LOCK)
    require(protocol["status"] == "locked_before_all_family_B_fits", "No valid protocol lock.")
    require(protocol["source_hashes_sha256"] == input_hashes() and protocol["software"] == runtime(),
            "Locked inputs or software changed.")
    require(protocol["shuffle"]["mapping_sha256"] == file_hash(MAP)
            and protocol["shuffle"]["audit_sha256"] == file_hash(MAP_AUDIT), "Locked shuffle changed.")
    mapping = load_npz(MAP)
    np.testing.assert_array_equal(mapping["sample_ids"], data["sample_ids"])
    require(mapping["donor_row"].shape == (len(requested), 248), "Wrong shuffle matrix size.")
    cache, teacher_fits = fit_teachers(data, requested, mapping["donor_row"])
    score, targets, student_scopes = fit_students(data, folds, scopes, requested, cache)
    require(len(teacher_fits) == protocol["teacher_fit_budget"], "Wrong teacher fit count.")
    require(len(student_scopes) * (len(TEACHERS) + 1) == protocol["student_fit_budget"],
            "Wrong student fit count.")
    finalize(data, folds, camera, followup, score, targets, student_scopes, teacher_fits)


if __name__ == "__main__":
    main()
