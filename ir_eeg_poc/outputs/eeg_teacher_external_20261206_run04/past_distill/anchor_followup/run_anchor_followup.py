"""Run only the five registered Family B reference-delta sources."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_family_b as phase1
import run_eeg24_shuffle_supplement as supplement

PARENT = phase1.RUN / "normalized_followup"
PREPARED = PARENT / "prepared_inputs.npz"
REGISTRATION = PARENT / "protocol.json"
PREP_AUDIT = PARENT / "preparation_audit.json"
LOCK = HERE / "protocol.json"
SHUFFLE_AUDIT = HERE / "shuffle_audit.json"
SOURCES = (
    "EEG24_DELTA", "EEG24_DELTA_SHUFFLED", "PVT4_EEG24_DELTA",
    "PVT4_EEG24_DELTA_SHUFFLED", "PVT4_EOG17_DELTA",
)
ORIGINAL_SOURCE = dict(zip(SOURCES, (
    "EEG24", "EEG24_SHUFFLED", "PVT4_EEG24", "PVT4_EEG24_SHUFFLED", "PVT4_EOG17",
)))
CANDIDATES = (SOURCES[0], SOURCES[2])
MATCHED_SHUFFLE = {SOURCES[0]: SOURCES[1], SOURCES[2]: SOURCES[3]}


def source_hashes():
    files = (Path(__file__), REGISTRATION, PREPARED, PREP_AUDIT,
             *(HERE.parent / name for name in supplement.INITIAL_FILES),
             supplement.AMENDMENT, supplement.LOCK, supplement.SCORES, supplement.TARGETS,
             supplement.PROVENANCE, supplement.METRICS, Path(supplement.__file__))
    return {p.relative_to(phase1.OUT).as_posix(): phase1.file_hash(p) for p in files}


def validate_inputs(data, scopes, requested):
    locked, _, raw_metrics, scope_records, donor_row = supplement.check_inputs(data, scopes, requested)
    added_metrics = phase1.read_json(supplement.METRICS)
    for name, digest in added_metrics["sha256"].items():
        phase1.require(phase1.file_hash(HERE.parent / name) == digest, f"Supplement file changed: {name}.")
    registered = phase1.read_json(REGISTRATION)
    phase1.require(registered["status"] == "registered_after_phase1_before_any_normalized_followup_fit"
                   and tuple(registered["family_B"]["teacher_sources"]) == SOURCES, "Source registration mismatch.")
    prep = phase1.read_json(PREP_AUDIT)
    phase1.require(prep["source_sha256"][str(PREPARED)] == phase1.file_hash(PREPARED)
                   and prep["source_sha256"][str(REGISTRATION)] == phase1.file_hash(REGISTRATION)
                   and prep["source_sha256"][str(phase1.ALIGNED)] == phase1.file_hash(phase1.ALIGNED),
                   "Prepared data or its recorded source has changed.")
    ready = phase1.load_npz(PREPARED)
    for name in (*phase1.IDENTITY, "outer_fold"):
        np.testing.assert_array_equal(ready[name], data[name], err_msg=name)
    phase1.require((ready["reference_start_s"] == 30).all() and (ready["reference_end_s"] == 60).all()
                   and (ready["reference_end_s"] <= data["t"]).all(), "Reference occurs after prediction.")
    np.testing.assert_array_equal(ready["reference_ids"],
                                  [f"M1a_forecast_{key}_m060_120" for key in data["keys"]])
    session_keys = np.unique(data["keys"])
    phase1.require(len(session_keys) == 29, "Wrong anchor session count.")
    for key in session_keys:
        mask = data["keys"] == key
        for name in ("reference_fc_index", "reference_eeg24", "reference_eog17"):
            phase1.require(len(np.unique(ready[name][mask], axis=0)) == 1, f"Reference changed within {key}.")
    for prepared_key, old_key, ref_key in (
        ("past_eeg24_delta", "eeg24", "reference_eeg24"),
        ("past_eog17_delta", "EOG", "reference_eog17"),
    ):
        np.testing.assert_array_equal(ready[prepared_key], data[old_key].astype(float) - ready[ref_key])
        phase1.require(np.isfinite(ready[prepared_key]).all(), "Non-finite past delta.")
    return locked, registered, prep, ready, raw_metrics, added_metrics, scope_records, donor_row


def lock_run(locked, registered, prep, ready, requested, scope_records, donor_row):
    phase1.require(not LOCK.exists(), "Anchor protocol already locked.")
    r_values = []
    eeg = ready["past_eeg24_delta"]
    for fit_id, allowed in enumerate(requested):
        rows = np.flatnonzero(donor_row[fit_id] >= 0)
        after = eeg[donor_row[fit_id, rows]]
        pearson = [phase1.correlation(a, b) for a, b in zip(eeg[rows].T, after.T)]
        mean_abs_r = float(np.mean([abs(x) for x in pearson if x is not None]))
        r_values.append(dict(fit_id=fit_id, allowed_people=list(allowed), n=len(rows),
                             feature_pearson_r=pearson, mean_abs_r=mean_abs_r))
    phase1.write_json(SHUFFLE_AUDIT, dict(
        donor_mapping_sha256=phase1.file_hash(phase1.MAP), seed=phase1.SEED,
        definition="Pearson by delta feature before vs. after the same training-only donor permutation",
        fallback_count=0, feature_names=locked["input_feature_names"]["EEG24"], fits=r_values))
    phase1.write_json(LOCK, dict(
        status="registered_before_all_anchor_fits_after_phase1",
        locked_at_utc=datetime.now(timezone.utc).isoformat(), family_B=registered["family_B"],
        source_hashes_sha256=source_hashes(), initial_input_hashes_sha256=locked["source_hashes_sha256"],
        software=phase1.runtime(), shuffle_audit_sha256=phase1.file_hash(SHUFFLE_AUDIT),
        donor_mapping_sha256=phase1.file_hash(phase1.MAP), models=locked["models"],
        policies=list(phase1.POLICIES), screen=locked["screen"], bootstrap=locked["bootstrap"],
        sources=list(SOURCES), teacher_fit_budget=len(requested) * len(SOURCES),
        student_fit_budget=len(scope_records) * len(SOURCES), reused_controls_refit=0,
        score_layout=locked["score_layout"], reference_interval_camera_seconds=[30, 60],
        reference_session_count=29, diagnostic=prep["between_person_diagnostics"],
        limit="Adaptive development follow-up on the original exposed cohort. No follow-on fit allowed."))
    print("Locked anchor follow-up before all teacher and student fits.", flush=True)


def fit_teachers(data, ready, requested, donor_row):
    pvt, y, people = (data[k] for k in ("PVT", "y", "subjects"))
    eeg, eog = ready["past_eeg24_delta"], ready["past_eog17_delta"]
    pvt_eeg = np.column_stack((pvt, eeg))
    sources = {
        SOURCES[0]: eeg, SOURCES[1]: eeg,
        SOURCES[2]: pvt_eeg, SOURCES[3]: pvt_eeg,
        SOURCES[4]: np.column_stack((pvt, eog)),
    }
    cache, records = {}, []
    for fit_id, (allowed, recipients) in enumerate(requested.items()):
        train, evaluate = np.isin(people, allowed), np.isin(people, sorted(recipients))
        phase1.require(not (train & evaluate).any(), "Teacher train/evaluation overlap.")
        donor = donor_row[fit_id, train]
        for source, features in sources.items():
            x_train = features[train]
            if source == SOURCES[1]:
                x_train = eeg[donor]
            if source == SOURCES[3]:
                x_train = np.column_stack((pvt[train], eeg[donor]))
            pred, _ = phase1.fit_predict(x_train, y[train], people[train], features[evaluate], "C_weighted")
            aligned = np.full(len(y), np.nan)
            aligned[evaluate] = pred
            cache[(allowed, source)] = aligned
            records.append(dict(fit_id=fit_id, source=source, train_people=list(allowed),
                                predicted_people=sorted(recipients), train_n=int(train.sum()),
                                predicted_n=int(evaluate.sum()), prediction_sha256=phase1.vector_hash(pred)))
    print(f"Completed {len(records)} teacher fits.", flush=True)
    return cache, records


def fit_students(data, folds, scopes, prior_scopes, cache, requested):
    y, people, x = data["y"], data["subjects"], data["Xbase"]
    masks = {int(person): people == person for person in np.unique(people)}
    fit_people = tuple(requested)
    scores = {name: (np.full(len(y), np.nan), np.full((len(folds), len(y)), np.nan))
              for source in SOURCES for name in (phase1.teacher_stem(source), phase1.student_stem(source))}
    targets = {source: np.full((len(scopes), len(y)), np.nan) for source in SOURCES}
    records = []
    for i, (scope, prior) in enumerate(zip(scopes, prior_scopes)):
        allowed = scope["train"]
        forbidden = set(scope["evaluate"]) | {scope["outer_person"]}
        phase1.require(not (set(allowed) & forbidden), "Student training scope includes held-out person.")
        train, evaluate = np.isin(people, allowed), np.isin(people, scope["evaluate"])
        evidence = {}
        for source in SOURCES:
            for person, fit_id in prior["target_fit_id_by_person"].items():
                person = int(person)
                train_for_target = fit_people[fit_id]
                phase1.require(set(train_for_target) == set(allowed) - {person}
                               and not (set(train_for_target) & forbidden), "Cross-fit target scope violation.")
                targets[source][i, masks[person]] = cache[(train_for_target, source)][masks[person]]
            target_probs = targets[source][i, train]
            direct = cache[(allowed, source)][evaluate]
            phase1.require(np.isfinite(target_probs).all() and np.isfinite(direct).all(), "Missing teacher score.")
            soft = .7 * y[train] + .3 * target_probs
            student, _ = phase1.fit_predict(x[train], y[train], people[train], x[evaluate], "C_weighted", soft=soft)
            for arm, prediction in ((phase1.teacher_stem(source), direct), (phase1.student_stem(source), student)):
                outer, inner = scores[arm]
                output = outer if scope["inner_fold"] is None else inner[scope["outer_index"]]
                phase1.require(np.isnan(output[evaluate]).all(), "Repeated prediction.")
                output[evaluate] = prediction
            evidence[source] = dict(teacher_probability_sha256=phase1.vector_hash(target_probs),
                                    student_soft_label_sha256=phase1.vector_hash(soft),
                                    direct_teacher_probability_sha256=phase1.vector_hash(direct),
                                    per_target_person_sha256={
                                        str(p): phase1.vector_hash(targets[source][i, masks[p]]) for p in allowed})
        records.append(dict(scope_id=i, **scope, direct_fit_id=prior["direct_fit_id"],
                            target_fit_id_by_person=prior["target_fit_id_by_person"], sources=evidence))
    return scores, targets, records


def initial_controls(raw_metrics, added_metrics, old_scores, supplemental_scores):
    controls = ["F_MEAN", "C_weighted", "C_tree", "B_SMOOTH30", "B_SMOOTH30_FUSED", "B_PVT4", "B_PVT4_FUSED", "T_PVT4"]
    for source in ORIGINAL_SOURCE.values():
        stem = phase1.student_stem(source)
        controls.extend((stem, stem + "_FUSED", phase1.teacher_stem(source)))
    evaluations, payload, audit = {}, {}, {}
    for arm in controls:
        source, arrays = (added_metrics, supplemental_scores) if arm in added_metrics["evaluations"] else (raw_metrics, old_scores)
        evaluations[arm] = source["evaluations"][arm]
        payload.update({name: arr for name, arr in arrays.items() if name.startswith(arm + "_")
                        and name[len(arm) + 1:] in ("probability", "inner_probability",
                            "ba_prediction", "ba_threshold", "recall_near_ba_prediction", "recall_near_ba_threshold")})
        if arm.startswith("T_"):
            data = source["direct_teacher_audit"] if source is added_metrics else source["teacher_audit"][arm]
            audit[arm] = data
    return evaluations, payload, audit, controls


def compare(evaluations, audits, people):
    n_people = len(np.unique(people))
    draws = np.random.default_rng(phase1.SEED).integers(0, n_people, (phase1.BOOTSTRAP_DRAWS, n_people))
    paired, screens = {}, {}
    for policy in phase1.POLICIES:
        metrics = {arm: payload[policy]["metrics"] for arm, payload in evaluations.items()}
        pairs = {}
        for source in SOURCES:
            arm = phase1.student_stem(source)
            old_arm = phase1.student_stem(ORIGINAL_SOURCE[source])
            for suffix, baseline in (("", "C_weighted"), ("_FUSED", "F_MEAN")):
                refs = [baseline, phase1.SMOOTH + suffix, old_arm + suffix]
                if source in CANDIDATES:
                    refs.append(phase1.student_stem(MATCHED_SHUFFLE[source]) + suffix)
                if source.startswith("PVT4_"):
                    refs.append("B_PVT4" + suffix)
                if source == SOURCES[2]:
                    refs.append("B_PVT4_EOG17_DELTA" + suffix)
                these = arm + suffix
                for ref in refs:
                    pairs[f"{these}_vs_{ref}"] = phase1.paired_comparison(metrics[these], metrics[ref], draws)
            teacher = phase1.teacher_stem(source)
            refs = [phase1.teacher_stem(ORIGINAL_SOURCE[source])]
            if source in CANDIDATES:
                refs.append(phase1.teacher_stem(MATCHED_SHUFFLE[source]))
            if source.startswith("PVT4_"):
                refs.append("T_PVT4")
            if source == SOURCES[2]:
                refs.append("T_PVT4_EOG17_DELTA")
            for ref in refs:
                pairs[f"{teacher}_vs_{ref}"] = phase1.paired_comparison(
                    metrics[teacher], metrics[ref], draws, audits[teacher]["outer_brier"], audits[ref]["outer_brier"])
        paired[policy] = pairs
        screens[policy] = {}
        for source in SOURCES:
            arm = phase1.student_stem(source) + "_FUSED"
            row = metrics[arm]
            d = pairs[f"{arm}_vs_F_MEAN"]["delta"]
            absolute = row["person_ba"] >= .65 and row["person_fpr"] <= .45 and row["pooled"]["fn"] <= 18
            improvement = ((d["ba"] >= .02 and d["fn"] <= 0) or (d["fn"] <= -3 and d["ba"] >= 0))
            specificity = None
            if source in CANDIDATES:
                refs = ["B_SMOOTH30_FUSED", phase1.student_stem(MATCHED_SHUFFLE[source]) + "_FUSED"]
                if source == SOURCES[2]:
                    refs.append("B_PVT4_FUSED")
                specificity = {}
                for ref in refs:
                    delta = pairs[f"{arm}_vs_{ref}"]["delta"]
                    specificity[ref] = delta["ba"] >= 0 and delta["fn"] <= 0
            screens[policy][arm] = dict(absolute=absolute, matched_improvement=improvement,
                                       eeg_specificity=specificity,
                                       passes=None if specificity is None else
                                       bool(absolute and improvement and all(specificity.values())))
    return paired, screens


def report(data, folds, raw_metrics, added_metrics, scores, targets, teacher_fits, records):
    y, people = data["y"], data["subjects"]
    old_scores = phase1.load_npz(HERE.parent / "scores.npz")
    supplemental = phase1.load_npz(supplement.SCORES)
    evaluations, control_arrays, audits, controls = initial_controls(raw_metrics, added_metrics, old_scores, supplemental)
    payload = {name: old_scores[name] for name in (*phase1.IDENTITY, "outer_fold", "inner_outer_fold_order")}
    payload.update(control_arrays)
    for source in SOURCES:
        arm = phase1.student_stem(source)
        scores[arm + "_FUSED"] = tuple((p + old_scores[k]) / 2
                                      for p, k in zip(scores[arm], phase1.names_for("C_tree")))
    for arm, (outer, inner) in scores.items():
        phase1.require(np.isfinite(outer).all() and np.all((outer >= 0) & (outer <= 1)), f"Invalid score: {arm}.")
        payload.update(zip(phase1.names_for(arm), (outer, inner)))
        evaluations[arm] = {}
        for policy in phase1.POLICIES:
            result, pred, threshold = phase1.policy_result(y, people, outer, inner, folds, policy)
            evaluations[arm][policy] = result
            payload[f"{arm}_{policy}_prediction"] = pred
            payload[f"{arm}_{policy}_threshold"] = threshold
            result["metrics"] = phase1.with_ba(result["metrics"])
        if arm.startswith("T_"):
            audits[arm] = phase1.audit_teacher(y, people, outer, inner, folds)
    pairs, screens = compare(evaluations, audits, people)

    phase1.require(source_hashes() == phase1.read_json(LOCK)["source_hashes_sha256"],
                   "A locked source file changed during the follow-up.")
    score_file, target_file, prov_file = (HERE / name for name in ("scores.npz", "teacher_targets.npz", "provenance.json"))
    phase1.write_npz(score_file, payload)
    phase1.write_npz(target_file, dict(sample_ids=data["sample_ids"], subjects=people,
                                      scope_id=np.arange(len(records)), **targets))
    phase1.write_json(prov_file, dict(protocol_sha256=phase1.file_hash(LOCK),
                                     target_file_sha256=phase1.file_hash(target_file),
                                     donor_row_sha256=phase1.file_hash(phase1.MAP),
                                     cache_key="exact sorted allowed people and teacher source",
                                     teacher_fits=teacher_fits, student_scopes=records))
    phase1.write_json(HERE / "metrics.json", dict(
        status="complete_adaptive_development_only", cohort=dict(n=248, people=13, positive=51, negative=197),
        primary_camera_arms=["F_MEAN", *(phase1.student_stem(s) + "_FUSED" for s in SOURCES)],
        secondary_camera_arms=["C_weighted", *map(phase1.student_stem, SOURCES)], reused_reported_arms=controls,
        policies=list(phase1.POLICIES), evaluations=evaluations, teacher_audit=audits, paired_differences=pairs,
        screen=screens, n_teacher_fits=len(teacher_fits), n_student_fits=len(records) * len(SOURCES),
        reused_controls_refit=0, shuffle=dict(mapping=str(phase1.MAP.relative_to(phase1.RUN)),
                                             audit=SHUFFLE_AUDIT.name, fallback_count=0),
        sha256={p.name: phase1.file_hash(p) for p in (LOCK, score_file, target_file, prov_file, SHUFFLE_AUDIT)}))
    for arm in ("F_MEAN", *(phase1.student_stem(s) + "_FUSED" for s in SOURCES)):
        for policy in phase1.POLICIES:
            m = evaluations[arm][policy]["metrics"]
            print(f"{arm} {policy}: BA={m['person_ba']:.6f} FN={m['pooled']['fn']} FP={m['pooled']['fp']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--lock", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    data, folds, _, _ = phase1.load_inputs()
    scopes, requested = phase1.make_scopes(folds)
    init_lock, registered, prep, ready, raw, added, prior_scopes, donors = validate_inputs(data, scopes, requested)
    if args.lock:
        lock_run(init_lock, registered, prep, ready, requested, prior_scopes, donors)
        return
    phase1.require(not (HERE / "metrics.json").exists(), "Anchor follow-up already complete.")
    lock = phase1.read_json(LOCK)
    phase1.require(lock["status"] == "registered_before_all_anchor_fits_after_phase1"
                   and lock["source_hashes_sha256"] == source_hashes() and lock["software"] == phase1.runtime()
                   and lock["shuffle_audit_sha256"] == phase1.file_hash(SHUFFLE_AUDIT), "Anchor lock mismatch.")
    cache, teacher_fits = fit_teachers(data, ready, requested, donors)
    scores, targets, records = fit_students(data, folds, scopes, prior_scopes, cache, requested)
    phase1.require(len(teacher_fits) == lock["teacher_fit_budget"]
                   and len(records) * len(SOURCES) == lock["student_fit_budget"], "Unexpected fit count.")
    report(data, folds, raw, added, scores, targets, teacher_fits, records)


if __name__ == "__main__":
    main()
