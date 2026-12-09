"""Run the preregistered matched EEG-only shuffle control after initial Family B."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import run_family_b as initial

HERE = initial.HERE
AMENDMENT = initial.RUN / "control_amendment_pre_result.json"
LOCK = HERE / "supplemental_protocol.json"
SCORES = HERE / "supplemental_scores.npz"
TARGETS = HERE / "supplemental_teacher_targets.npz"
PROVENANCE = HERE / "supplemental_provenance.json"
METRICS = HERE / "supplemental_metrics.json"
SOURCE = "EEG24_SHUFFLED"
TEACHER = initial.teacher_stem(SOURCE)
STUDENT = initial.student_stem(SOURCE)
FUSED = STUDENT + "_FUSED"
INITIAL_FILES = (
    "run_family_b.py", "protocol.json", "metrics.json", "scores.npz", "provenance.json",
    "teacher_targets.npz", "shuffle_mapping.npz", "shuffle_audit.json",
)


def source_hashes():
    return {
        p.relative_to(initial.OUT).as_posix(): initial.file_hash(p)
        for p in (Path(__file__), AMENDMENT, *(HERE / name for name in INITIAL_FILES))
    }


def check_inputs(data, scopes, requested):
    locked = initial.read_json(initial.LOCK)
    initial.require(locked["source_hashes_sha256"] == initial.input_hashes()
                    and locked["software"] == initial.runtime(), "Initial protocol sources changed.")
    amendment = initial.read_json(AMENDMENT)
    initial.require(amendment["status"] == "registered_before_parent_review_of_any_run04_candidate_scores"
                    and amendment["added_source"] == SOURCE, "Missing registered EEG-only control.")
    metrics = initial.read_json(HERE / "metrics.json")
    for name, digest in metrics["sha256"].items():
        initial.require(initial.file_hash(HERE / name) == digest, f"Initial file changed: {name}.")
    scope_records = initial.read_json(HERE / "provenance.json")["student_scopes"]
    initial.require(len(scope_records) == len(scopes) == 52 and len(requested) == 287,
                    "Initial scope counts changed.")
    for i, (scope, record) in enumerate(zip(scopes, scope_records)):
        for key, value in scope.items():
            expected = list(value) if isinstance(value, tuple) else value
            initial.require(record[key] == expected, f"Initial scope mismatch: {i} {key}.")
    mapping = initial.load_npz(initial.MAP)
    for name in ("sample_ids", "subjects", "session_order"):
        np.testing.assert_array_equal(mapping[name], data[name])
    map_audit = initial.read_json(initial.MAP_AUDIT)
    for fit_id, allowed in enumerate(requested):
        np.testing.assert_equal(mapping["fit_id"][fit_id], fit_id)
        np.testing.assert_equal(map_audit["fits"][fit_id]["allowed_people"], list(allowed))
        initial.check_mapping(mapping["donor_row"][fit_id], data["subjects"], data["session_order"], allowed)
    return locked, amendment, metrics, scope_records, mapping["donor_row"]


def lock_run(locked, amendment, requested, scopes):
    initial.require(not any(p.exists() for p in (LOCK, SCORES, TARGETS, PROVENANCE, METRICS)),
                    "Supplement already locked or recorded.")
    initial.write_json(LOCK, dict(
        status="registered_before_supplemental_fits_after_initial_completion",
        registered_at_utc=datetime.now(timezone.utc).isoformat(),
        parent_control_amendment=amendment,
        source_hashes_sha256=source_hashes(),
        verified_initial_inputs_sha256=locked["source_hashes_sha256"],
        software=initial.runtime(), source=SOURCE, models=locked["models"],
        eeg_features=locked["input_feature_names"]["EEG24"],
        timing=locked["registered_family"]["timing"],
        teacher_fit_budget=len(requested), student_fit_budget=len(scopes),
        teacher_cache_key="exact sorted allowed people and EEG24_SHUFFLED",
        shuffle="Reuse exact donor_row, fit_id and sample order. Training EEG vectors shuffled; evaluation EEG aligned.",
        requested_fits=[dict(fit_id=i, train_people=list(allowed), evaluation_people=sorted(recipients))
                        for i, (allowed, recipients) in enumerate(requested.items())],
        student_target=".70*y+.30*p_teacher; no prior arm refitted",
        scores="Student alone and 50/50 with exact initial C_tree probabilities.",
        comparisons={"primary": ["B_EEG24_FUSED", "B_SMOOTH30_FUSED", "F_MEAN", FUSED],
                     "secondary": ["B_EEG24", "B_SMOOTH30", "C_weighted", STUDENT],
                     "direct": ["T_EEG24", TEACHER]},
        policies=list(initial.POLICIES), bootstrap=locked["bootstrap"]))
    print(f"Locked the supplement before {len(requested)} teacher and {len(scopes)} student fits.", flush=True)


def fit_control(data, scopes, requested, scope_records, donor_row, folds):
    people, y, eeg, x = (data[k] for k in ("subjects", "y", "eeg24", "Xbase"))
    by_person = {int(s): people == s for s in np.unique(people)}
    cache, fits = {}, []
    for fit_id, (allowed, recipients) in enumerate(requested.items()):
        train = np.isin(people, allowed)
        evaluate = np.isin(people, sorted(recipients))
        initial.require(not (train & evaluate).any(), "Teacher train/evaluation overlap.")
        p, _ = initial.fit_predict(eeg[donor_row[fit_id, train]], y[train],
                                   people[train], eeg[evaluate], "C_weighted")
        aligned = np.full(len(y), np.nan)
        aligned[evaluate] = p
        cache[(allowed, SOURCE)] = aligned
        fits.append(dict(fit_id=fit_id, source=SOURCE, train_people=list(allowed),
                         prediction_people=sorted(recipients), n_train=int(train.sum()),
                         prediction_sha256=initial.vector_hash(p)))

    scores = {arm: (np.full(len(y), np.nan), np.full((len(folds), len(y)), np.nan))
              for arm in (TEACHER, STUDENT)}
    targets = np.full((len(scopes), len(y)), np.nan)
    records = []
    for scope_id, (scope, old) in enumerate(zip(scopes, scope_records)):
        allowed = scope["train"]
        train = np.isin(people, allowed)
        evaluate = np.isin(people, scope["evaluate"])
        forbidden = {scope["outer_person"], *scope["evaluate"]}
        initial.require(not (set(allowed) & forbidden), "Student train/evaluation overlap.")
        person_hashes = {}
        for person, fit_id in old["target_fit_id_by_person"].items():
            target_person = int(person)
            fit_people = tuple(fits[fit_id]["train_people"])
            initial.require(set(fit_people) == (set(allowed) - {target_person})
                            and not (set(fit_people) & forbidden), "Teacher target scope violation.")
            recipient_rows = by_person[target_person]
            p = cache[(fit_people, SOURCE)][recipient_rows]
            targets[scope_id, recipient_rows] = p
            person_hashes[person] = initial.vector_hash(p)
        p_train = targets[scope_id, train]
        p_out = cache[(allowed, SOURCE)][evaluate]
        initial.require(np.isfinite(p_train).all() and np.isfinite(p_out).all(), "Missing teacher probability.")
        soft = .7 * y[train] + .3 * p_train
        pred, _ = initial.fit_predict(x[train], y[train], people[train], x[evaluate], "C_weighted", soft=soft)
        for arm, values in ((TEACHER, p_out), (STUDENT, pred)):
            outer, inner = scores[arm]
            output = outer if scope["inner_fold"] is None else inner[scope["outer_index"]]
            initial.require(np.isnan(output[evaluate]).all(), "Repeated score row.")
            output[evaluate] = values
        records.append(dict(scope_id=scope_id, **scope, direct_fit_id=old["direct_fit_id"],
                            target_fit_id_by_person=old["target_fit_id_by_person"],
                            target_probability_sha256=initial.vector_hash(p_train),
                            student_soft_label_sha256=initial.vector_hash(soft),
                            direct_probability_sha256=initial.vector_hash(p_out),
                            per_target_person_sha256=person_hashes))
    return scores, targets, fits, records


def report(data, folds, old_scores, old_metrics, scores, targets, fits, records):
    y, people = data["y"], data["subjects"]
    for name in (*initial.IDENTITY, "outer_fold"):
        np.testing.assert_array_equal(data[name], old_scores[name], err_msg=name)
    scores[FUSED] = tuple((p + old_scores[k]) / 2
                          for p, k in zip(scores[STUDENT], initial.names_for("C_tree")))
    payload = {name: old_scores[name] for name in (*initial.IDENTITY, "outer_fold", "inner_outer_fold_order")}
    direct = initial.audit_teacher(y, people, *scores[TEACHER], folds)
    n_people = len(np.unique(people))
    draws = np.random.default_rng(initial.SEED).integers(0, n_people, (initial.BOOTSTRAP_DRAWS, n_people))
    evaluations, comparisons, screen = {}, {}, {}
    for arm, (outer, inner) in scores.items():
        initial.require(np.isfinite(outer).all(), f"Incomplete scores: {arm}.")
        payload.update(zip(initial.names_for(arm), (outer, inner)))
        evaluations[arm] = {}
        for policy in initial.POLICIES:
            result, prediction, threshold = initial.policy_result(y, people, outer, inner, folds, policy)
            result["metrics"] = initial.with_ba(result["metrics"])
            evaluations[arm][policy] = result
            payload[f"{arm}_{policy}_prediction"] = prediction
            payload[f"{arm}_{policy}_threshold"] = threshold
    for policy in initial.POLICIES:
        def metric(arm):
            record = evaluations[arm] if arm in evaluations else old_metrics["evaluations"][arm]
            return record[policy]["metrics"]

        pairs = {}
        for arm, suffix, base in ((STUDENT, "", "C_weighted"), (FUSED, "_FUSED", "F_MEAN")):
            aligned = "B_EEG24" + suffix
            smooth = initial.SMOOTH + suffix
            for a, b in ((aligned, base), (aligned, smooth), (aligned, arm), (arm, base), (arm, smooth)):
                pairs[f"{a}_vs_{b}"] = initial.paired_comparison(metric(a), metric(b), draws)
        pairs[f"T_EEG24_vs_{TEACHER}"] = initial.paired_comparison(
            metric("T_EEG24"), metric(TEACHER), draws,
            old_metrics["teacher_audit"]["T_EEG24"]["outer_brier"], direct["outer_brier"])
        comparisons[policy] = pairs
        candidate = "B_EEG24_FUSED"
        registered = old_metrics["screen"][policy][candidate]
        specificity = {}
        for ref in (FUSED, "B_SMOOTH30_FUSED"):
            d = pairs[f"{candidate}_vs_{ref}"]["delta"]
            specificity[ref] = d["ba"] >= 0 and d["fn"] <= 0
        screen[policy] = dict(initial_absolute=registered["absolute"],
                              initial_matched_improvement=registered["matched_improvement"],
                              specificity=specificity,
                              passes=registered["absolute"] and registered["matched_improvement"]
                              and all(specificity.values()))

    initial.require(source_hashes() == initial.read_json(LOCK)["source_hashes_sha256"],
                    "An initial or registration file changed during the supplement.")
    initial.write_npz(SCORES, payload)
    initial.write_npz(TARGETS, dict(sample_ids=data["sample_ids"], subjects=people,
                                    scope_id=np.arange(len(records)), **{SOURCE: targets}))
    initial.write_json(PROVENANCE, dict(protocol_sha256=initial.file_hash(LOCK),
                                        initial_provenance_sha256=initial.file_hash(HERE / "provenance.json"),
                                        donor_row_sha256=initial.file_hash(initial.MAP),
                                        target_file_sha256=initial.file_hash(TARGETS),
                                        teacher_fits=fits, student_scopes=records))
    initial.write_json(METRICS, dict(
        status="complete_matched_eeg_only_null_control", teacher_fits=len(fits), student_fits=len(records),
        initial_refits=0, evaluations=evaluations, direct_teacher_audit=direct,
        paired_differences=comparisons, aligned_eeg_only_screen=screen,
        sha256={p.name: initial.file_hash(p) for p in (LOCK, SCORES, TARGETS, PROVENANCE)}))
    for arm in ("F_MEAN", "B_SMOOTH30_FUSED", "B_EEG24_FUSED", FUSED, "B_EEG24", STUDENT, "T_EEG24", TEACHER):
        record = evaluations[arm] if arm in evaluations else old_metrics["evaluations"][arm]
        for policy, result in record.items():
            m = result["metrics"]
            print(f"{arm} {policy}: BA={m['person_ba']:.6f} FN={m['pooled']['fn']} FP={m['pooled']['fp']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    data, folds, _, _ = initial.load_inputs()
    scopes, requested = initial.make_scopes(folds)
    locked, amendment, old_metrics, scope_records, mapping = check_inputs(data, scopes, requested)
    if args.lock:
        lock_run(locked, amendment, requested, scopes)
        return
    initial.require(not METRICS.exists(), "Supplement already complete.")
    protocol = initial.read_json(LOCK)
    initial.require(protocol["status"] == "registered_before_supplemental_fits_after_initial_completion"
                    and protocol["source_hashes_sha256"] == source_hashes()
                    and protocol["software"] == initial.runtime(), "Supplement lock mismatch.")
    scores, targets, fits, records = fit_control(data, scopes, requested, scope_records, mapping, folds)
    initial.require(len(fits) == protocol["teacher_fit_budget"]
                    and len(records) == protocol["student_fit_budget"], "Unexpected fit count.")
    old_scores = initial.load_npz(HERE / "scores.npz")
    report(data, folds, old_scores, old_metrics, scores, targets, fits, records)


if __name__ == "__main__":
    main()
