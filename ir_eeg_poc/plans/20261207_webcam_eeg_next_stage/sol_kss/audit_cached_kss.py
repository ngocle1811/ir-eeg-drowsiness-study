"""Reproduce the KSS session audit from saved predictions, without any fit."""
import ast
import csv
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
POC = HERE.parents[2]
OUT = POC / "outputs"
STUDY = OUT / "phong_fair_comparison_v3_20261205"
FAIR = STUDY / "route_a_final"
OTHER_FAIR = STUDY / "route_b"
LEGACY = STUDY / "legacy_bridge"
ORIGINAL = POC / "plans/20261203_phong_kaggle_full_v2"
KSS_EXPORT = OUT / "new_people_validation_20261205"
EXPORT_SOURCE = POC / "plans/20261205_new_people_validation"
REPORTS = STUDY / "input"
FAIR_ARMS = {
    "hard": "fixed__K4__none__b0",
    "smooth": "fixed__K4__smooth__b0",
    "camera": "fixed__K4__camera__b0.5",
    "camera_pvt": "fixed__K4__pvt__b0.5",
    "camera_eeg": "fixed__K4__eeg__b0.5",
    "camera_both": "fixed__K4__both__b0.5",
}
ROUTE_B_ARMS = dict(zip(FAIR_ARMS, ("none", "smooth", "camera", "pvt", "eeg", "both")))
PHONG_ARMS = ("original", "remove_eeg", "remove_pvt", "remove_both")
MODEL_SUFFIXES = {".onnx", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".keras",
                  ".safetensors", ".npz", ".npy", ".bin", ".tflite", ".caffemodel", ".cbm", ".sav"}
MODEL_JSON_NAMES = {"coefficients.json", "export.json", "model.json", "scaler.json", "weights.json"}
KNOWN_EXTRACTORS = {"face_detection_yunet_2023mar.onnx", "open_closed_eye_logits.onnx", "pfld_pruned16.onnx"}
PRUNED = {"venv", ".venv", "__pycache__", "inner_cache", "target_cache", "site-packages",
          ".validation_py311"}
P_TOLERANCE = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def path_name(path):
    return path.relative_to(POC).as_posix()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b, tol=1e-12):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


@dataclass(frozen=True)
class Session:
    index: int
    subject: int
    session: int
    kss: int
    y: int

    @property
    def key(self):
        return f"{self.subject}-{self.session}"


def read_sessions():
    def make(path):
        rows = [Session(**{key: int(row[key]) for key in ("index", "subject", "session", "kss", "y")})
                for row in read_json(path)]
        return sorted(rows, key=lambda row: row.index)

    original = make(REPORTS / "session_manifest.json")
    require(original == make(FAIR / "session_manifest.json"), "Session manifests differ.")
    require([r.index for r in original] == list(range(36)), "Bad or duplicate session indices.")
    sessions = {r.key: r for r in original}
    require(len(sessions) == 36 and {r.subject for r in original} == set(range(1, 15)), "Wrong cohort.")
    require(Counter(r.y for r in original) == {0: 16, 1: 20}, "Wrong class totals.")
    require(all(1 <= r.kss <= 9 and r.y == int(r.kss >= 6) for r in original), "Changed KSS endpoint.")
    return sessions


def load_predictions(path, group, groups, sessions, prediction_col):
    predictions = {arm: {} for arm in groups}
    for row in read_csv(path):
        arm = row[group]
        if arm not in predictions:
            continue
        key = row["key"]
        require(key in sessions and key not in predictions[arm], f"Bad or repeated key: {arm} {key}.")
        session = sessions[key]
        require(int(row["subject"]) == session.subject and int(row["y"]) == session.y, f"Label mismatch: {key}.")
        for column in ("index", "session", "kss"):
            if column in row:
                require(int(row[column]) == getattr(session, column), f"{column} mismatch: {key}.")
        high = float(row["p_high"])
        low = float(row.get("p_low", 1 - high))
        require(math.isfinite(high) and 0 <= high <= 1 and 0 <= low <= 1
                and close(high + low, 1), f"Invalid probability: {arm} {key}.")
        pred = int(row[prediction_col])
        require(pred == int(high > low), f"Original argmax rule changed: {arm} {key}.")
        if "correct" in row:
            require((row["correct"] == "True") == (pred == session.y), f"Correctness flag changed: {key}.")
        predictions[arm][key] = (high, pred)
    for arm, subset in predictions.items():
        require(set(subset) == set(sessions), f"Different coverage: {arm}.")
    return predictions


def check_folds(sessions, fair, phong):
    by_person = {person: {r.index for r in sessions.values() if r.subject == person}
                 for person in range(1, 15)}
    all_indices = set(range(36))
    saved_splits = read_json(FAIR / "splits.json")
    saved_by_person = {int(row["outer_subject"]): row for row in saved_splits["folds"]}
    cache_paths = sorted((FAIR / "folds").glob("*.json"))
    require(len(cache_paths) == len(saved_by_person) == 14, "Expected 14 fair outer folds.")
    checked_people = set()
    fair_checked = legacy_checked = inner_checked = 0
    for path in cache_paths:
        fold = read_json(path)["payload"]
        person = fold["outer_subject"]
        manifest = saved_by_person[person]
        hold = by_person[person]
        train = all_indices - hold
        require(person not in checked_people and set(fold["outer_test_indices"]) == hold
                and set(manifest["outer_test_indices"]) == hold, f"Invalid outer hold {person}.")
        train_people = set(by_person) - {person}
        require(set(fold["outer_train_subjects"]) == set(manifest["outer_train_subjects"]) == train_people,
                f"Invalid outer train {person}.")
        inner = manifest["inner_splits"]
        require(len(inner) == len(fold["inner_splits"]) == 3, f"Invalid inner count {person}.")
        seen = set()
        for split, cached in zip(inner, fold["inner_splits"]):
            for name in ("inner_fold", "student_train_subjects", "validation_subjects",
                         "student_train_indices", "validation_indices"):
                require(split[name] == cached[name], f"Different saved inner split {person}: {name}.")
            fit, val = set(split["student_train_indices"]), set(split["validation_indices"])
            fit_people, val_people = set(split["student_train_subjects"]), set(split["validation_subjects"])
            require(bool(fit) and bool(val) and not fit & val and not seen & val
                    and fit | val == train and fit_people | val_people == train_people
                    and not fit_people & val_people
                    and fit == set().union(*(by_person[s] for s in fit_people))
                    and val == set().union(*(by_person[s] for s in val_people)), f"Inner leakage {person}.")
            seen.update(val)
            inner_checked += 1
        require(seen == train, f"Inner coverage missing for {person}.")
        for arm, preds in fair.items():
            saved = fold["outputs"][arm]["predictions"]
            require({int(index) for index in saved} == hold, f"Wrong cached test group: {arm} {person}.")
            for key, row in sessions.items():
                if row.subject == person:
                    low, high = saved[str(row.index)]
                    require(close(preds[key][0], high) and preds[key][1] == int(high > low),
                            f"CSV/fold mismatch: {arm} {key}.")
                    fair_checked += 1
        for arm, preds in phong.items():
            path_legacy = LEGACY / "folds" / f"{arm}_{person}.json"
            fit = read_json(path_legacy)
            saved = fit["predictions"]
            require(fit["branch"] == arm and fit["subject"] == person
                    and {int(index) for index in saved} == hold, f"Wrong legacy test fold: {arm} {person}.")
            for key, row in sessions.items():
                if row.subject == person:
                    low, high = saved[str(row.index)]
                    require(close(preds[key][0], high) and preds[key][1] == int(high > low),
                            f"Legacy CSV/fold mismatch: {arm} {key}.")
                    legacy_checked += 1
        checked_people.add(person)
    require(checked_people == set(by_person), "Missing held-out person.")
    return {"fair_outer_folds": len(checked_people), "fair_inner_splits": inner_checked,
            "fair_csv_fold_predictions": fair_checked, "phong_outer_files": len(checked_people) * len(phong),
            "phong_csv_fold_predictions": legacy_checked, "legacy_inner_scope_available": False}


def metrics(sessions, predictions):
    rows = [(row.y, *predictions[row.key]) for row in sessions]
    tn, fp, fn, tp = (sum(y == a and pred == b for y, _, pred in rows)
                      for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)))
    low, high = tn + fp, fn + tp
    recall_low = tn / low if low else None
    recall_high = tp / high if high else None
    eps = math.ulp(1.0)
    neg = [p for y, p, _ in rows if y == 0]
    pos = [p for y, p, _ in rows if y == 1]
    auc = mean((float(a > b) + .5 * float(a == b)) for a in pos for b in neg) if low and high else None
    return dict(n_sessions=len(rows), people=len({row.subject for row in sessions}), low=low, high=high,
                tn=tn, fp=fp, fn=fn, tp=tp, confusion_matrix=[[tn, fp], [fn, tp]],
                wrong_sessions=fn+fp, recall_low=recall_low, recall_high=recall_high,
                balanced_accuracy=(recall_low+recall_high)/2 if low and high else None,
                auc=auc, brier=mean((p-y)**2 for y, p, _ in rows),
                log_loss=mean(-math.log(max(eps, min(1-eps, p if y else 1-p))) for y, p, _ in rows))


def compare(sessions, a, b):
    ma, mb = metrics(sessions, a), metrics(sessions, b)
    changed = []
    probabilities = []
    for row in sessions:
        pa, da = a[row.key]
        pb, db = b[row.key]
        if abs(pa-pb) > P_TOLERANCE:
            probabilities.append(row.key)
        if da != db:
            changed.append(dict(key=row.key, subject=row.subject, kss=row.kss, y=row.y,
                                baseline_probability=pb, candidate_probability=pa,
                                baseline_prediction=db, candidate_prediction=da,
                                change="corrected" if da == row.y else "broken"))
    return dict(
        delta_ba_pp=100*(ma["balanced_accuracy"]-mb["balanced_accuracy"]),
        delta_fn=ma["fn"]-mb["fn"], delta_fp=ma["fp"]-mb["fp"],
        delta_brier=ma["brier"]-mb["brier"], delta_log_loss=ma["log_loss"]-mb["log_loss"],
        changed_decisions=len(changed), corrected=sum(x["change"] == "corrected" for x in changed),
        broken=sum(x["change"] == "broken" for x in changed),
        changed_probabilities=len(probabilities), changed_probability_keys=probabilities,
        changed_sessions=changed)


def cached_interval(rows, a, b, delta):
    if (a, b) in rows:
        recorded, direction = rows[a, b], 1
    elif (b, a) in rows:
        recorded, direction = rows[b, a], -1
    else:
        return None
    require(close(direction * recorded["delta_pp"], delta), f"Cached bootstrap does not match {a} vs {b}.")
    lo, hi = recorded["ci95_pp"]
    return dict(source=recorded["source"], source_contrast=recorded["source_contrast"],
                reversed=direction == -1, ci95_pp=[lo, hi] if direction == 1 else [-hi, -lo],
                draws_used=recorded["draws_used"], method=recorded["method"])


def pair_record(sessions, a, b, pred_a, pred_b, interval_rows):
    both = compare(sessions, pred_a, pred_b)
    both["cached_ci95"] = cached_interval(interval_rows, a, b, both["delta_ba_pp"])
    omit = compare([r for r in sessions if r.subject != 9], pred_a, pred_b)
    return dict(candidate=a, baseline=b, full=both, omit_person_9=omit)


def check_metrics(calc, saved, legacy=False):
    for key, other in (("balanced_accuracy", "bacc" if legacy else "balanced_accuracy"),
                       ("brier", "brier"), ("log_loss", "log_loss"), ("auc", "auc")):
        require(close(calc[key], saved[other]), f"Saved metric differs: {key}.")
    require(calc["confusion_matrix"] == saved["confusion" if legacy else "confusion_matrix"], "Confusion differs.")


def check_exported_kss():
    """Verify the existing registry and static source without loading or scoring a model."""
    models = KSS_EXPORT / "models"
    registry_path = models / "model_registry.json"
    identity_path = models / "training_identity.json"
    prepare = EXPORT_SOURCE / "prepare_models.py"
    package = KSS_EXPORT / "BO_KIEM_CHUNG_SAN_SANG.zip"
    status_path = KSS_EXPORT / "execution_status.json"
    uta_protocol_path = KSS_EXPORT / "uta_gpu_results_review_20261206/evaluation/protocol_locked.json"
    prior_checks_path = KSS_EXPORT / "predictor_checks.json"
    registry = read_json(registry_path)
    identity = read_json(identity_path)
    status = read_json(status_path)
    uta_protocol = read_json(uta_protocol_path)
    registry_hash = sha(registry_path)
    require(registry_hash == status["model_registry_sha256"], "Registry digest differs from execution status.")
    require(identity["code_sha256"] == sha(prepare), "Exporter code differs from training identity.")
    require(identity["input_sha256"] == registry["input_sha256"] == sha(REPORTS / "study_bags.pkl"),
            "Model training bag hash differs.")
    require(registry["training_people"] == list(range(1, 15)), "Exported training cohort changed.")
    original = ORIGINAL / "original"
    original_hashes = identity["source"]["files_sha256"]
    for name, expected in original_hashes.items():
        require(sha(original / name) == expected, f"Original training source changed: {name}.")

    def assignment(path, name):
        return next(
            node.value for node in ast.parse(path.read_text(encoding="utf-8-sig")).body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
        )

    distill = original / "distill2.py"
    teacher_groups = ast.literal_eval(assignment(distill, "TEACHERS"))["F_pvt"]
    signal_nodes = assignment(distill, "G")
    signal_columns = {key.value: ast.unparse(value) for key, value in zip(signal_nodes.keys, signal_nodes.values)}
    require(teacher_groups == ["face", "pvt"]
            and signal_columns["face"] == "FEATURE_SETS['all']"
            and signal_columns["pvt"] == "d.PVT_FEATURES", "F_pvt source definition changed.")
    feature_code = original / "features.py"
    face_features = [name for group in ("MOUTH_FEATURES", "HEAD_FEATURES", "BROW_FEATURES")
                     for name in ast.literal_eval(assignment(feature_code, group))]
    pvt_features = ast.literal_eval(assignment(original / "privileged.py", "PVT_FEATURES"))
    require(len(face_features) == 13 and len(pvt_features) == 3, "Unexpected F_pvt feature count.")
    fair_recipe_code = POC / "plans/20261205_phong_fair_comparison_v3/route_a/route_a.py"
    fair_signals = ast.literal_eval(assignment(fair_recipe_code, "SIGNALS"))
    require(fair_signals["eeg"] == ["face", "eeg+face"], "Fair EEG teacher groups changed.")

    models_verified = {}
    roles = {
        "M0": "Phong session, hard labels, camera only",
        "M1": "Phong session, F_pvt teacher trained with face and PVT",
        "M2": "hard labels, K4, ten dynamic camera features",
        "M3": "hard labels, K4, four mouth/brow camera features",
    }
    with ZipFile(package) as archive:
        require(archive.read("models/model_registry.json") == registry_path.read_bytes(),
                "Published package registry differs.")
        for entry in registry["models"]:
            model_id = entry["model_id"]
            path = models / entry["file"]
            model = read_json(path)
            digest = sha(path)
            require(digest == entry["sha256"] == uta_protocol["model_sha256"][entry["file"]]
                    and path.read_bytes() == archive.read(f"models/{entry['file']}"),
                    f"Export identity mismatch: {model_id}.")
            require(model["model_id"] == model_id and model["selected_configuration"] == entry["selected_configuration"]
                    and model["input_features"] == entry["input_features"], f"Registry schema mismatch: {model_id}.")
            n = len(model["input_features"])
            require(n == (4 if model_id == "M3" else 10) and len(set(model["input_features"])) == n
                    and set(model["input_features"]) <= set(face_features), f"Wrong camera feature count: {model_id}.")
            require(len(model["mean"]) == len(model["scale"]) == len(model["coef"][0]) == n
                    and len(model["coef"]) == len(model["intercept"]) == 1
                    and all(math.isfinite(x) for key in ("mean", "scale", "intercept") for x in model[key])
                    and all(math.isfinite(x) for x in model["coef"][0])
                    and all(x > 0 for x in model["scale"]), f"Invalid exported numbers: {model_id}.")
            require(model["threshold"] == .5 and model["tie_class"] == 0, f"Model threshold changed: {model_id}.")
            models_verified[model_id] = dict(
                path=path_name(path), sha256=digest, registry_hash_matches=True,
                uta_protocol_hash_matches=True, package_matches_byte_for_byte=True,
                selected_configuration=model["selected_configuration"], role=roles[model_id],
                inference_camera_features=model["input_features"], input_semantics=model["input_semantics"],
                scaler_and_weights_present=True, threshold=model["threshold"], tie_class=model["tie_class"],
                previous_export_replay_vectors=entry["replay_vectors"],
                previous_export_replay_max_abs_error=entry["replay_max_abs_error"])
    require(set(models_verified) == set(roles), "Registry is missing an export.")
    require(models_verified["M1"]["selected_configuration"] == ["F_pvt", "session", 0, .5, "dynamic", .3],
            "M1 configuration changed.")
    require(models_verified["M0"]["selected_configuration"] == [None, "session", 0, 1.0, "dynamic", .3]
            and models_verified["M0"]["inference_camera_features"] == models_verified["M1"]["inference_camera_features"],
            "M0 is not the recorded Phong camera baseline.")
    require(all(models_verified[a]["selected_configuration"]["K"] == 4 for a in ("M2", "M3")),
            "M2/M3 do not match the recorded K4 models.")
    return dict(
        registry=path_name(registry_path), registry_sha256=registry_hash,
        registry_hash_matches_execution_status=True, registry_matches_packaged_copy=True,
        package=path_name(package), status_record=path_name(status_path),
        trained_on_drozy_people=registry["training_people"], model_exports=models_verified,
        m1_teacher=dict(name="F_pvt", groups=teacher_groups, face_features=face_features,
                        pvt_features=pvt_features, eeg=False, eog=False,
                        pvt_summary="Mean RT in ms; mean 1000/RT_ms; count RT >500 ms per source window.",
                        method="Mean of the two branch probabilities; student blends half original session label and half teacher probability.",
                        source=path_name(distill), source_sha256=sha(distill),
                        prepare_models=path_name(prepare), prepare_models_sha256=sha(prepare),
                        original_training_source_hashes_verified=original_hashes),
        tabular_predictor=path_name(EXPORT_SOURCE / "predict_features.py"),
        previous_read_only_predictor_checks=read_json(prior_checks_path),
        calibrate="Median of first three windows of the earliest available session of the same person, subtract before computing session means.",
        prior_uta_use=dict(people=status["new_people_evaluated"], videos=status["evaluated_sessions"],
                           target=uta_protocol["target"], protocol=path_name(uta_protocol_path),
                           note="Different target from self-reported KSS and different baseline rule."),
        suitable_frozen_comparisons=dict(phong_session_pvt_teacher_vs_hard=["M1", "M0"],
                                        k4_camera_feature_ablation=["M3", "M2"]),
        exact_fair_k4_matched_eeg_pair_available=False,
        fair_eeg_teacher_groups=fair_signals["eeg"],
        missing_eeg_isolation_exports=[
            "Final K4 beta=.50 dynamic camera student's learned weights and scaler for aligned camera+EEG teacher.",
            "Same-recipe matched hard camera, label smoothing and camera-only teacher; exact matched status of the M2 hard control would need verification.",
            "Same-recipe matched EEG-shuffled student; add an EOG control to distinguish ocular signal when required.",
            "Same-recipe camera+PVT comparator if testing EEG added to PVT; M1 is a session recipe and is not that K4 match."],
        inventory_only=True, no_model_fit_or_pilot_scoring=True)


def check_artifacts():
    def model_like(path):
        return path.suffix.lower() in MODEL_SUFFIXES or path.name.lower() in MODEL_JSON_NAMES

    roots = (STUDY, OUT / "phong_v3_comparison_20261204", OUT / "phong_full_v2_validation_20261203",
             ORIGINAL, POC / "plans/20261205_phong_fair_comparison_v3")
    findings = []
    for root in roots:
        require(root.is_dir(), f"Missing search root: {root}.")
        tabular_candidates = []
        input_or_extractor = []
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in PRUNED)
            for name in sorted(files):
                path = Path(folder) / name
                if not model_like(path):
                    continue
                relative = path.relative_to(root)
                if (path.name in KNOWN_EXTRACTORS or relative.parts[0] in {"features", "_check_cache"}
                    or path == REPORTS / "study_bags.pkl"):
                    input_or_extractor.append(path_name(path))
                else:
                    tabular_candidates.append(path_name(path))
        findings.append(dict(root=path_name(root), tabular_model_like_paths=tabular_candidates,
                             input_or_extractor_model_like_count=len(input_or_extractor),
                             first_input_or_extractor_examples=input_or_extractor[:7]))
    packs = (STUDY / "PHONG_SO_SANH_GON.zip", OUT / "phong_v3_comparison_20261204/PHONG_RESULTS_V2.zip",
             ORIGINAL / "PHONG_FULL_V2.zip")
    archives = {}
    for path in packs:
        with ZipFile(path) as zip_file:
            names = zip_file.namelist()
        archives[path_name(path)] = dict(
            sha256=sha(path), n_entries=len(names),
            model_like_entries=[entry for entry in names if model_like(Path(entry))])
    dynamic = OUT / "dynamic_teacher_audit_20261202_run01"
    other_saved = [dynamic / "models" / name for name in ("D0.pkl", "C13_pair_base.pkl", "C13_pair_T.pkl", "TE.pkl")]
    examples = [{"path": path_name(p), "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in other_saved if p.is_file()]
    phases = read_json(dynamic / "run_manifest.json")
    return dict(
        audited_roots=findings, zip_inventories=archives,
        model_inspection="Filenames, archive directories and run manifests. No model deserialization or inference.",
        relevant_candidate_status="verified_KSS_exports_M0_M3; no exact matched K4 EEG pair and controls",
        verified_kss_exports=check_exported_kss(),
        earlier_kss_route={"model_examples": examples, "n_sessions": phases["n_sessions"],
                           "manifest": path_name(dynamic / "run_manifest.json"),
                           "final_lock": path_name(dynamic / "final_lock.json"),
                           "reload_audit": path_name(dynamic / "model_reload_and_timing.csv"),
                           "status": "different adapted KSS recipe and cohort; cannot substitute for the matched Phong pair"},
        run04_camera_export_status="F_MEAN is a future PVT model with a different feature/target contract.",
        eeg_isolation_freeze_export_now=False,
        existing_kss_exports_reusable_for_recorded_comparisons=True,
        webcam_parity_and_target_validation_pending=True)


def build_evidence():
    session_map = read_sessions()
    sessions = list(session_map.values())
    fair_raw = load_predictions(FAIR / "predictions.csv", "analysis", FAIR_ARMS.values(), session_map, "prediction")
    independent_raw = load_predictions(OTHER_FAIR / "predictions.csv", "branch",
                                       [f"dynamic__{arm}" for arm in ROUTE_B_ARMS.values()], session_map, "prediction")
    legacy = load_predictions(LEGACY / "predictions.csv", "branch", PHONG_ARMS, session_map, "pred")
    checks = check_folds(session_map, fair_raw, legacy)
    fair = {name: fair_raw[raw] for name, raw in FAIR_ARMS.items()}
    checks["matched_route_b_predictions"] = 0
    max_diff = 0.0
    for name, branch in ROUTE_B_ARMS.items():
        for key, (p, d) in fair[name].items():
            q, e = independent_raw[f"dynamic__{branch}"][key]
            require(close(p, q, tol=P_TOLERANCE) and d == e, f"Route B disagreement {name} {key}.")
            max_diff = max(max_diff, abs(p-q))
            checks["matched_route_b_predictions"] += 1
    checks["max_route_a_b_probability_difference"] = max_diff
    fair_ci_source = FAIR / "paired_bootstrap.json"
    fair_ci = {(r["a"], r["b"]): dict(delta_pp=r["delta_bacc_percentage_points"],
                                         ci95_pp=r["ci95_percentage_points"], draws_used=r["draws_used"],
                                         method=r["method"], source=path_name(fair_ci_source),
                                         source_contrast=f'{r["a"]} minus {r["b"]}')
               for r in read_json(fair_ci_source)}
    legacy_ci_source = LEGACY / "comparisons.json"
    legacy_ci = {tuple(r["comparison"].split(" minus ")): dict(
                     delta_pp=r["delta_pp"], ci95_pp=r["ci95_pp"], draws_used=None, method=r["method"],
                     source=path_name(legacy_ci_source), source_contrast=r["comparison"])
                 for r in read_json(legacy_ci_source)}
    full = {"fair": {a: metrics(sessions, p) for a, p in fair.items()},
            "phong": {a: metrics(sessions, p) for a, p in legacy.items()}}
    saved_fair = read_json(FAIR / "metrics.json")
    saved_legacy = {m["branch"]: m for m in read_json(LEGACY / "metrics.json")}
    for a, m in full["fair"].items():
        check_metrics(m, saved_fair[FAIR_ARMS[a]])
    for a, m in full["phong"].items():
        check_metrics(m, saved_legacy[a], legacy=True)
    fair_pairs = {}
    fair_pair_archive = {(r["a"], r["b"]): r for r in read_json(FAIR / "comparisons.json")}
    for base, candidate in combinations(FAIR_ARMS, 2):
        raw_base, raw_candidate = FAIR_ARMS[base], FAIR_ARMS[candidate]
        row = pair_record(sessions, raw_candidate, raw_base, fair[candidate], fair[base], fair_ci)
        saved = fair_pair_archive.get((raw_candidate, raw_base))
        if saved:
            for key1, key2 in (("corrected", "corrected"), ("broken", "broken"),
                               ("changed_decisions", "prediction_changed"), ("changed_probabilities", "probability_changed")):
                require(row["full"][key1] == saved[key2], f"Pair does not match saved audit: {base}, {candidate}, {key1}.")
        fair_pairs[f"{candidate}_minus_{base}"] = row
    phong_pairs = {f"{b}_minus_original": pair_record(sessions, b, "original", legacy[b], legacy["original"], legacy_ci)
                   for b in PHONG_ARMS[1:]}
    checks["verified_full_cohort_cached_intervals"] = sum(row["full"]["cached_ci95"] is not None
                                                        for row in (*fair_pairs.values(), *phong_pairs.values()))
    by_person = {}
    for person in range(1, 15):
        rows = [r for r in sessions if r.subject == person]
        by_person[str(person)] = dict(
            sessions=[r.key for r in rows],
            fair={arm: metrics(rows, scores) for arm, scores in fair.items()},
            phong={arm: metrics(rows, scores) for arm, scores in legacy.items()})
    omit = [r for r in sessions if r.subject != 9]
    inputs = (
        REPORTS / "session_manifest.json", FAIR / "session_manifest.json", FAIR / "splits.json",
        FAIR / "predictions.csv", FAIR / "metrics.json", FAIR / "comparisons.json", fair_ci_source,
        OTHER_FAIR / "predictions.csv", LEGACY / "predictions.csv", LEGACY / "metrics.json",
        legacy_ci_source, LEGACY / "signature.json", FAIR / "run_identity.json", FAIR / "completion.json",
        *(sorted((FAIR / "folds").glob("*.json"))), *(sorted((LEGACY / "folds").glob("*.json"))))
    return dict(
        status="retrospective_cached_predictions_only", scope="no model fit, no parameter search, no video processing",
        endpoint={"unit": "one session", "label": "KSS <=5 low, >=6 high",
                  "historical_timing": "KSS before PVT, camera features summarized from the session",
                  "classifier_decision": "saved argmax of low/high probabilities; exact ties go to low",
                  "evaluation": "14 people with person-held-out predictions; all people previously exposed"},
        fair_recipe={"K_windows_per_group": 4, "teacher_weight": 0.5,
                     "signal_arms": FAIR_ARMS, "source_C_selection": "original saved fit per outer fold; never reselected here"},
        phong_recipe="Legacy bridge kept the original 18-config selection; source ablation set columns to constant and reselected within training.",
        checks=checks, full_cohort=full, per_person=by_person,
        pairs={"fair": fair_pairs, "phong": phong_pairs},
        sensitivity_omit_person_9={
            "method": "Remove person 9 from the existing scoring rows only. Other saved folds may have trained on person 9. No retraining or threshold changes.",
            "omitted_sessions": [r.key for r in sessions if r.subject == 9],
            "fair": {a: metrics(omit, p) for a, p in fair.items()},
            "phong": {a: metrics(omit, p) for a, p in legacy.items()},
            "legacy_intervals_reused_for_this_subset": False, "independent_test": False,
        },
        session_predictions=[dict(index=r.index, key=r.key, subject=r.subject, session=r.session, kss=r.kss, y=r.y,
                                  fair={a: dict(p_high=p[r.key][0], prediction=p[r.key][1]) for a, p in fair.items()},
                                  phong={a: dict(p_high=p[r.key][0], prediction=p[r.key][1]) for a, p in legacy.items()})
                             for r in sessions],
        model_inventory=check_artifacts(),
        decision={"new_eeg_fit_on_exposed_data": "no-go", "webcam_protocol_preparation": "go",
                  "phong_M1_vs_M0_KSS": "frozen models available; prepare retrospective pre-KSS scoring after webcam feature parity, enrollment and protocol checks",
                  "exact_matched_EEG_webcam_scoring": "no-go; missing matched EEG model and controls",
                  "reason": "M1 used a face+PVT teacher. Fair EEG added no correct decisions over hard camera; the original Phong EEG-ablation advantage disappears after excluding person 9."},
        webcam_kss={"pilot_date_planned": "2026-12-08",
                    "pilot_pre_and_post_kss": "planned, not collected",
                    "pilot_real_data_available": False,
                    "phong_primary": "pre-KSS at start, retrospective session association with camera features from subsequent session",
                    "phong_secondary": "post-KSS and change from pre as descriptive",
                    "post_kss_primary": "separate endpoint requiring a separate protocol locked before scoring",
                    "one_label_and_prediction_per_session": True},
        code_sha256=sha(Path(__file__)), input_sha256={path_name(p): sha(p) for p in inputs})


if __name__ == "__main__":
    evidence = build_evidence()
    (HERE / "KSS_EVIDENCE.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence["checks"], ensure_ascii=False))
    for group, scores in evidence["full_cohort"].items():
        for arm, m in scores.items():
            slim = evidence["sensitivity_omit_person_9"][group][arm]
            print(f'{group:5} {arm:12} BA={m["balanced_accuracy"]:.6f} '
                  f'FN/FP={m["fn"]}/{m["fp"]}, omit9 BA={slim["balanced_accuracy"]:.6f} FN/FP={slim["fn"]}/{slim["fp"]}')
