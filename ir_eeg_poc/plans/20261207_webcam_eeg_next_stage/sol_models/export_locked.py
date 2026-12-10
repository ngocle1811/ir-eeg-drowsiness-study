"""Export one locked KSS recipe from the audited, trusted local DROZY cache."""
import argparse
import csv
import json
import platform
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
POC = HERE.parents[2]
PLANS = POC / "plans"
V2 = PLANS / "20261203_phong_kaggle_full_v2"
ROUTE_A = PLANS / "20261205_phong_fair_comparison_v3/route_a"
OLD_CODE = PLANS / "20261205_new_people_validation"
FAIR = POC / "outputs/phong_fair_comparison_v3_20261205"
FOLD = FAIR / "route_a_final"
BAGS = FAIR / "input/study_bags.pkl"
OLD = POC / "outputs/new_people_validation_20261205/models"
EVIDENCE = HERE.parent / "sol_kss/KSS_EVIDENCE.json"
LOCK = HERE / "locked_recipe.json"
OUT = HERE / "models"

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROUTE_A))
import route_a as prior
from route_a import np, scipy, sklearn
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning

K = 4
C = 0.3
BETA = 0.5
SHUFFLE_SEED = 20261207
REPLAY_SEED = 20261205
REPLAY_TOL = 1e-12
BAGS_SHA = "7c44d5f258567335406725e8884e3351ff09898224e7b7eff53d05d64559136a"
M2_SHA = "f222e5f1e23597d8efe3ca3fba207d3399ecf889e01942533371eda5cfddcdd3"
ARMS = {
    "K4_hard": ("hard", []),
    "K4_smooth": ("smooth", []),
    "K4_camera": ("camera", ["face", "face"]),
    "K4_camera_eeg": ("camera_eeg", ["face", "eeg+face"]),
    "K4_camera_pvt": ("camera_pvt", ["pvt+face", "face"]),
    "K4_camera_eeg_pvt": ("camera_both", ["pvt+face", "eeg+face"]),
    "K4_camera_eeg_shuffled": (None, ["face", "eeg+face"]),
    "K4_camera_eog": (None, ["face", "eog+face"]),
}
FEATURES = [
    "mar_p95", "yawn_frac", "pitch_std", "nod_rate", "yaw_std",
    "roll_std", "motion", "scale_std", "brow_std", "brow_p95",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path):
    return path.relative_to(POC).as_posix()


def inspect_sources():
    evidence = read(EVIDENCE)
    evidence_recipe = evidence["fair_recipe"]
    require(evidence_recipe["K_windows_per_group"] == K and evidence_recipe["teacher_weight"] == BETA,
            "Cached evidence does not match locked K/beta")
    for path in (FOLD / "run_identity.json", FOLD / "completion.json", FOLD / "predictions.csv"):
        require(prior.file_sha(path) == evidence["input_sha256"][rel(path)], f"Changed audited file: {path}")
    run = read(FOLD / "run_identity.json")
    identity = run["identity"]
    completion = read(FOLD / "completion.json")
    require(run["signature"] == prior.digest(identity) == completion["signature"] and completion["complete"],
            "Invalid old Route A run identity/completion")
    require(prior.file_sha(ROUTE_A / "route_a.py") == identity["implementation_sha256"]
            and identity["version"] == prior.VERSION and identity["profile"] == "full"
            and identity["signals"] == prior.SIGNALS and identity["calibration"] == prior.CALIBRATION,
            "Route A implementation does not match the evaluated code")
    require(prior.file_sha(BAGS) == identity["bags_sha256"] == BAGS_SHA, "Unexpected trusted cache hash")
    api = prior.source_api(V2)
    bags, provenance = prior.load_input(BAGS, api)
    require(provenance == identity["provenance"] and api.manifest == identity["source_manifest"],
            "Cache sidecar or original source identity differs from the old run")
    require(api.features["FEATURE_SETS"]["dynamic"] == FEATURES, "Camera input order changed")

    old = read(OLD / "training_identity.json")
    old_registry = read(OLD / "model_registry.json")
    m2 = read(OLD / "M2.json")
    m2_entry, = [entry for entry in old_registry["models"] if entry["model_id"] == "M2"]
    old_status = read(OLD.parent / "execution_status.json")
    require(prior.file_sha(OLD / "model_registry.json") == old_status["model_registry_sha256"]
            and prior.file_sha(OLD / "M2.json") == m2_entry["sha256"] == M2_SHA
            and m2["selected_configuration"] == {"K": K, "C": C, "features": FEATURES}
            and m2["input_features"] == FEATURES and m2["threshold"] == 0.5 and m2["tie_class"] == 0
            and old["input_sha256"] == old_registry["input_sha256"] == BAGS_SHA
            and old["source"] == api.manifest and old["code_sha256"] == prior.file_sha(OLD_CODE / "prepare_models.py"),
            "Prior M2 does not establish the locked C on the same input and training code")

    with (FOLD / "selected_configs.csv").open(encoding="utf-8", newline="") as handle:
        selected = list(csv.DictReader(handle))
    people = prior.subject_ids(bags, range(len(bags)))
    arms = {}
    for model_id, (arm, groups) in ARMS.items():
        info = {"teacher_groups": groups, "teacher_weight": BETA if groups else 0.0}
        if arm is not None:
            analysis = evidence_recipe["signal_arms"][arm]
            rows = [row for row in selected if row["analysis"] == analysis]
            require(sorted(int(row["outer_subject"]) for row in rows) == people,
                    f"Missing old matched selections: {analysis}")
            for row in rows:
                signal = row["signal"]
                require(int(row["windows_per_chunk"]) == K and float(row["beta_teacher"]) == info["teacher_weight"]
                        and groups == prior.SIGNALS.get(signal, [])
                        and analysis == "fixed__" + prior.protocol_key(prior.config(K, signal, info["teacher_weight"])),
                        f"Old matched configuration differs: {analysis}")
            used_c = sum(float(row["C"]) == C for row in rows)
            require(used_c > 0, f"Locked C was absent from historical selected configurations: {analysis}")
            info.update(historical_analysis=analysis, historical_selected_C_0_3_count=used_c)
        else:
            info["historical_analysis"] = None
        arms[model_id] = info
    require(api.G["eeg+face"] == api.d.EEG_FEATURES + api.G["face"], "EEG order changed")
    eog = np.concatenate([b["X"][:, api.d.cols(api.G["eog"])] for b in bags])
    require(np.all(np.ptp(eog, axis=0) > 0), "Non-varying EOG columns in cache")

    source_paths = [
        Path(__file__), EVIDENCE, HERE.parent / "sol_kss/audit_cached_kss.py",
        HERE.parent / "sol_kss/KSS_REVIEW.txt", ROUTE_A / "route_a.py", BAGS,
        BAGS.with_suffix(".provenance.json"), V2 / "source_manifest.json",
        FOLD / "run_identity.json", FOLD / "completion.json", FOLD / "selected_configs.csv", FOLD / "predictions.csv",
        OLD / "training_identity.json", OLD / "model_registry.json", OLD / "M2.json",
        OLD.parent / "execution_status.json", OLD_CODE / "prepare_models.py", OLD_CODE / "predict_features.py",
    ]
    source_paths += [V2 / "original" / name for name in api.manifest["files_sha256"]]
    source_paths += [V2 / name for name in api.manifest["wrapper_sha256"]]
    lock = {
        "schema_version": 1,
        "status": "locked_before_fit",
        "scope": "DROZY deployment only; no grid, resplitting, external evaluation, future PVT or event training",
        "endpoint": "Session KSS reported before PVT; <=5 low, >=6 high; threshold 0.5 with exact ties low",
        "cohort": {"people": people, "sessions": len(bags), "class_counts_low_high": [16, 20]},
        "student": {
            "C": C,
            "C_source": rel(OLD / "M2.json"),
            "C_rationale": "Reuse the already exported hard-label K4 C for every arm. Historical Route A selected C per fold and arm.",
            "windows_per_chunk": K,
            "window_seconds": 60,
            "stride_seconds": 30,
            "tail_policy": "Original chunks() merges remainder into prior chunk; missing windows may exist",
            "features": FEATURES,
            "fit": "Original distill2.student_fit with scaled chunks, class weighting and equal total session weight within each class",
            "inference": "Original mean of every retained window after personal enrollment subtraction; then scale and predict once per session",
            "enrollment": prior.CALIBRATION,
            "smoothing_high_target": "0.8 * hard + 0.1",
        },
        "teacher": {
            "C": 0.3,
            "fit": "Original distill2.Teacher per recipient; train on cached sessions from all other people, equal two-branch KSS regressions",
            "target": "Original make_labels(kss_split): center predicted chunk KSS on recorded session KSS, round/clip to 1–9, threshold at 6, mix 50% with session class",
        },
        "arms": arms,
        "additional_controls": {
            "K4_camera_eeg_shuffled": {
                "seed": SHUFFLE_SEED,
                "generator": "numpy PCG64(SeedSequence([seed, subject, session]))",
                "rule": "Permute the five enrolled EEG columns jointly across windows within each recipient session before chunking. Same trained teacher as aligned EEG; camera and all other columns remain in place.",
                "scope": "Temporal alignment control. Preserves session EEG distribution and can retain some temporal association.",
            },
            "K4_camera_eog": {
                "rule": "Use the six cached EOG columns in place of the five EEG columns, each followed by the same face columns in the second teacher branch.",
            },
        },
        "replay": {"cached_sessions": len(bags), "synthetic_vectors": 50, "seed": REPLAY_SEED, "max_abs_error_limit": REPLAY_TOL},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "historical_route_a_runtime": {key: identity[key] for key in ("python", "numpy", "scipy", "sklearn")},
        "source_sha256": {rel(path): prior.file_sha(path) for path in source_paths},
    }
    return lock, api, bags, m2


def shuffled_chunks(bags, api):
    columns = api.d.cols(api.d.EEG_FEATURES)
    other = [i for i in range(len(api.all_names)) if i not in columns]
    result = []
    moved_windows = 0
    for bag in bags:
        x = bag["X"]
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            [SHUFFLE_SEED, int(bag["subject"]), int(bag["test"])])))
        perm = generator.permutation(len(x))
        permuted = x.copy()
        permuted[:, columns] = x[perm][:, columns]
        require(np.array_equal(permuted[:, other], x[:, other])
                and np.array_equal(np.sort(permuted[:, columns], axis=0), np.sort(x[:, columns], axis=0)),
                "EEG shuffle disturbed non-EEG columns or session distributions")
        moved_windows += np.count_nonzero(np.any(permuted[:, columns] != x[:, columns], axis=1))
        result.append(np.asarray(api.chunks(permuted, K)))
    require(moved_windows > 0, "Locked shuffle made no data changes")
    return result, int(moved_windows)


def train_once(lock, api, bags):
    tr = [dict(b, chunks=np.asarray(api.chunks(b["X"], K))) for b in bags]
    shifted, moved = shuffled_chunks(bags, api)
    columns = api.d.cols(FEATURES)
    require(all(alt.shape == b["chunks"].shape and np.array_equal(alt[:, columns], b["chunks"][:, columns])
                and np.isfinite(alt).all() for b, alt in zip(tr, shifted)),
            "Student chunks differ in the EEG shuffle arm")
    api.G["eog+face"] = api.G["eog"] + api.G["face"]
    teachers = {}
    fitted = {}
    stats = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for model_id, settings in lock["arms"].items():
            groups = tuple(settings["teacher_groups"])
            if groups and groups not in teachers:
                teachers[groups] = {
                    person: api.Teacher([b for b in tr if b["subject"] != person], groups, 2)
                    for person in lock["cohort"]["people"]
                }
            targets = []
            for index, b in enumerate(tr):
                hard = np.full(len(b["chunks"]), b["y"], dtype=float)
                if groups:
                    teacher_input = dict(b, chunks=shifted[index]) if model_id == "K4_camera_eeg_shuffled" else b
                    teacher = teachers[groups][b["subject"]]
                    y = api.make_labels(teacher_input, teacher, "kss_split", 1 - BETA, 2)[:, 1]
                else:
                    y = 0.8 * hard + 0.1 if model_id == "K4_smooth" else hard
                target = np.c_[1 - y, y]
                prior.check_proba(target, len(hard))
                targets.append(target)
            fitted[model_id] = api.student_fit(tr, targets, FEATURES, 2, C)
            stats[model_id] = np.concatenate(targets)[:, 1]
    require(len(fitted) == len(ARMS) and len(teachers) == 5, "Unexpected number of model arms")
    return fitted, {
        "student_fits": len(fitted), "teacher_objects": sum(len(v) for v in teachers.values()),
        "training_chunks": int(sum(len(b["chunks"]) for b in tr)),
        "eeg_shuffled_windows_changed": moved,
        "eeg_shuffle_changed_chunk_targets": int(np.count_nonzero(
            stats["K4_camera_eeg"] != stats["K4_camera_eeg_shuffled"])),
    }


def replay(artifact, x, names):
    require(list(names) == FEATURES == artifact["input_features"], "Input feature order mismatch")
    x = np.asarray(x, dtype=float)
    require(x.ndim == 2 and x.shape[1] == len(FEATURES) and np.isfinite(x).all(), "Invalid feature matrix")
    params = {}
    for name, shape in (
        ("mean", (10,)), ("scale", (10,)), ("coef", (1, 10)), ("intercept", (1,)),
    ):
        p = np.asarray(artifact[name], dtype=float)
        require(p.shape == shape and np.isfinite(p).all(), f"Invalid {name}")
        params[name] = p
    require(np.all(params["scale"] > 0), "Nonpositive scale")
    z = (x - params["mean"]) / params["scale"]
    logits = z @ params["coef"][0] + params["intercept"][0]
    require(np.isfinite(logits).all(), "Nonfinite logits")
    p_high = expit(logits)
    result = np.c_[1 - p_high, p_high]
    prior.check_proba(result, len(x))
    return result


def export_models(lock, api, bags, m2):
    require(not OUT.exists(), "Export already exists; use --verify")
    columns = api.d.cols(FEATURES)
    session_means = np.array([b["X"].mean(axis=0) for b in bags])
    rng = np.random.default_rng(REPLAY_SEED)
    probes = np.r_[session_means, session_means.mean(axis=0) + rng.normal(size=(50, len(api.all_names)))]
    x = probes[:, columns]
    # Publish all models together after every artifact passes replay.
    with (HERE / "fit_started.json").open("x", encoding="utf-8") as marker:
        json.dump({"recipe_sha256": prior.file_sha(LOCK), "old_independent_people_tested": 0}, marker)
    fitted, stats = train_once(lock, api, bags)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=HERE) as temp:
        staged = Path(temp) / "models"
        staged.mkdir()
        registry = []
        for model_id, model in fitted.items():
            cells = dict(zip(model.__code__.co_freevars, (cell.cell_contents for cell in model.__closure__)))
            m = cells["m"]
            require([api.all_names[i] for i in cells["c"]] == FEATURES and m.classes_.tolist() == [0, 1],
                    "Fitted feature or class order differs")
            artifact = {
                "schema_version": 1, "model_id": model_id, "recipe_sha256": prior.file_sha(LOCK),
                "selected_configuration": dict(K=K, C=C, **lock["arms"][model_id]),
                "input_features": FEATURES, "input_semantics": "Enrollment-adjusted session means; no raw landmarks",
                "mean": cells["mu"].tolist(), "scale": cells["sd"].tolist(),
                "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(),
                "threshold": 0.5, "tie_class": 0, "evaluation_on_new_people": False,
            }
            path = staged / f"{model_id}.json"
            prior.write_json(path, artifact)
            p = replay(read(path), x, FEATURES)
            expected = model(probes)
            error = float(np.max(np.abs(p - expected)))
            require(error < REPLAY_TOL and np.array_equal(p.argmax(axis=1), expected.argmax(axis=1)),
                    f"Fitted/JSON replay failed for {model_id}: {error}")
            registry.append({
                "model_id": model_id, "file": path.name, "sha256": prior.file_sha(path),
                "input_features": FEATURES, "selected_configuration": artifact["selected_configuration"],
                "replay_vectors": len(probes), "replay_max_abs_error": error,
            })
            if model_id == "K4_hard":
                old_p = replay(m2, x, FEATURES)
                stats["old_M2_replay_max_probability_difference"] = float(np.max(np.abs(p - old_p)))
                stats["old_M2_replay_decision_differences"] = int(np.sum(p.argmax(1) != old_p.argmax(1)))
                stats["old_M2_36_cached_max_probability_difference"] = float(
                    np.max(np.abs(p[:len(bags)] - old_p[:len(bags)])))
        report = {
            "schema_version": 1, "status": "frozen_drozy_deployment_models",
            "recipe_sha256": prior.file_sha(LOCK), "input_sha256": BAGS_SHA,
            "development_only": True, "new_people_evaluated": 0, "independent_people_tested": 0,
            "training_people": lock["cohort"]["people"], "training_sessions": len(bags),
            "calibration": prior.CALIBRATION,
            "primary_eeg_comparison": ["K4_camera_eeg", "K4_camera"],
            "models": registry, "fit_checks": stats,
        }
        prior.write_json(staged / "model_registry.json", report)
        staged.rename(OUT)
    return report


def verify_models(bags, api):
    report = read(OUT / "model_registry.json")
    require(report["recipe_sha256"] == prior.file_sha(LOCK) and report["input_sha256"] == BAGS_SHA
            and report["independent_people_tested"] == 0
            and [entry["model_id"] for entry in report["models"]] == list(ARMS), "Registry identity mismatch")
    x = np.array([b["X"].mean(axis=0) for b in bags])[:, api.d.cols(FEATURES)]
    for entry in report["models"]:
        path = OUT / (entry["model_id"] + ".json")
        require(entry["file"] == path.name and entry["sha256"] == prior.file_sha(path), "Changed frozen model")
        artifact = read(path)
        require(artifact["model_id"] == entry["model_id"] and artifact["recipe_sha256"] == report["recipe_sha256"]
                and artifact["threshold"] == 0.5 and artifact["tie_class"] == 0
                and entry["replay_vectors"] == len(bags) + 50 and entry["replay_max_abs_error"] < REPLAY_TOL,
                "Artifact identity or recorded numerical replay mismatch")
        replay(artifact, x, FEATURES)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock", action="store_true", help="write a lock without fitting")
    mode.add_argument("--fit", action="store_true", help="fit the existing lock exactly once and publish")
    mode.add_argument("--verify", action="store_true", help="check an existing export without fitting")
    mode.add_argument("--dry-run", action="store_true", help="check provenance and EOG cache without fitting (default)")
    args = parser.parse_args()
    lock, api, bags, m2 = inspect_sources()
    if args.lock:
        with LOCK.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(lock, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if LOCK.exists():
        require(read(LOCK) == lock, "Lock differs from current inputs, code, recipe or runtime")
    if args.fit or args.verify:
        require(LOCK.exists(), "First create and communicate the pre-fit lock")
        if args.fit:
            report = export_models(lock, api, bags, m2)
        else:
            report = verify_models(bags, api)
        print(json.dumps(report["fit_checks"], ensure_ascii=False))
    print(json.dumps({
        "status": "exported" if args.fit else "verified" if args.verify else "provenance_ok_no_fit",
        "lock_sha256": prior.file_sha(LOCK) if LOCK.exists() else None,
        "arms": list(lock["arms"]), "historical_cohort": lock["cohort"], "independent_people_tested": 0,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

