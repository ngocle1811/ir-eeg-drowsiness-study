"""Fit only the three registered same-session-delta auxiliary arms."""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PHASE1 = HERE.parent
RUN = PHASE1.parent
OUTPUTS = RUN.parent
sys.path.insert(0, str(PHASE1))
import run_family_a as phase

NORMALIZED = RUN / "normalized_followup"
REGISTERED = NORMALIZED / "protocol.json"
REGISTERED_SHA = "a96a35b5a4b24bea4e38e9a935be73bde7fe4b1122dcf22f74bb2dd43392bf77"
PREPARED = NORMALIZED / "prepared_inputs.npz"
PREP_AUDIT = NORMALIZED / "preparation_audit.json"
LOCK = HERE / "protocol.json"
SCORES = HERE / "scores.npz"
RESULT = HERE / "result.json"
EEG = "A_FUTURE_EEG24_DELTA"
SHUFFLED = "A_FUTURE_EEG24_DELTA_SHUFFLED"
EOG = "A_FUTURE_EOG17_DELTA"
ARMS = (EEG, SHUFFLED, EOG)
PHASE1_ARM = {EEG: phase.ARMS[2], SHUFFLED: phase.ARMS[4], EOG: phase.ARMS[3]}
BASELINE, SMOOTH, ABS_EEG = phase.ARMS[:3]
POLICIES = phase.POLICIES


def all_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def source_hashes():
    paths = (Path(__file__), REGISTERED, PREPARED, PREP_AUDIT, NORMALIZED / "prepare_reference_deltas.py",
             phase.SNAPSHOT, phase.SCORES, phase.RESULT)
    hashes = phase.source_hashes()
    hashes.update({path.relative_to(OUTPUTS).as_posix(): phase.sha(path) for path in paths})
    return hashes


def verify_and_load():
    assert phase.sha(REGISTERED) == REGISTERED_SHA
    protocol = phase.read_json(REGISTERED)
    assert protocol["status"] == "registered_after_phase1_before_any_normalized_followup_fit"
    assert tuple(protocol["family_A"]["arms"]) == ARMS
    old_lock = phase.read_json(phase.SNAPSHOT)
    old_result = phase.read_json(phase.RESULT)
    assert old_result["status"] == "complete" and old_result["qa"]["n_fits_per_arm"] == 52
    assert old_result["locked_protocol_sha256"] == phase.sha(phase.SNAPSHOT)
    assert old_result["scores_sha256"] == phase.sha(phase.SCORES)
    assert phase.source_hashes() == old_lock["source_hashes_sha256_relative_to_outputs"]
    assert phase.environment() == old_lock["environment"]
    audit = phase.read_json(PREP_AUDIT)
    assert audit["status"] == "passed_no_model_fit"
    assert (audit["rows"], audit["sessions"], audit["future_rows"]) == (248, 29, 243)
    assert audit["reference_interval_camera_seconds"] == [30, 60]
    assert audit["reference_end_le_all_prediction_cutoffs"] and audit["prediction_time_camera_inputs_unchanged"]
    source_by_name = {entry.replace("\\", "/").rsplit("/", 1)[-1]: digest
                      for entry, digest in audit["source_sha256"].items()}
    for path in (REGISTERED, PREPARED, phase.TARGETS, NORMALIZED / "prepare_reference_deltas.py"):
        assert phase.sha(path) == source_by_name[path.name]

    _, absolute, folds = phase.load_data()
    delta = all_arrays(PREPARED)
    frozen = all_arrays(phase.SCORES)
    for key in (*phase.IDENTITY, "outer_fold", "future_target_mask"):
        np.testing.assert_array_equal(delta[key], absolute[key])
        np.testing.assert_array_equal(frozen[key], absolute[key])
    np.testing.assert_array_equal(delta["reference_start_s"], 30)
    np.testing.assert_array_equal(delta["reference_end_s"], 60)
    assert np.all(delta["reference_end_s"] <= delta["t"])
    np.testing.assert_array_equal(delta["reference_ids"], [f"M1a_forecast_{key}_m060_120" for key in delta["keys"]])
    assert len(np.unique(delta["reference_fc_index"])) == len(np.unique(delta["keys"])) == 29
    mask = delta["future_target_mask"]
    data = absolute.copy()
    for suffix in ("eeg24", "eog17"):
        target, ref, norm = (f"future_{suffix}", f"reference_{suffix}", f"future_{suffix}_delta")
        for key in np.unique(delta["keys"]):
            rows = np.flatnonzero(delta["keys"] == key)
            assert len(np.unique(delta["reference_fc_index"][rows])) == 1
            np.testing.assert_array_equal(delta[ref][rows], np.broadcast_to(delta[ref][rows[0]], delta[ref][rows].shape))
        np.testing.assert_array_equal(delta[norm], absolute[target].astype(np.float64) - delta[ref])
        assert np.isfinite(delta[norm][mask]).all() and np.isnan(delta[norm][~mask]).all()
        data[target] = delta[norm]
    return protocol, audit, data, folds, frozen, old_result, old_lock


def fixed_scopes(data, folds, frozen, old_result, old_lock):
    people = data["subjects"]
    sessions = np.array([int(key.rsplit("-", 1)[1]) for key in data["keys"]])
    keys = list(zip(frozen["shuffle_scope_outer_fold"], frozen["shuffle_scope_inner_fold"], strict=True))
    assert len(set(keys)) == len(keys) == 52
    np.testing.assert_array_equal(frozen["fold_ids"], [row["outer_fold"] for row in folds])
    slots = {f["outer_fold"]: (i, f) for i, f in enumerate(folds)}
    scopes = []
    for i, (outer_id, inner_id) in enumerate(keys):
        slot, fold = slots[outer_id]
        hold = fold["heldout_subject"]
        if inner_id == -1:
            fit_people, eval_people = fold["dev_pool_subjects"], [hold]
        else:
            inner = next(s for s in fold["inner_val_folds"] if s["inner_fold"] == inner_id)
            fit_people, eval_people = inner["inner_train_subjects"], inner["inner_val_subjects"]
        old = old_result["fit_scopes"][i]
        assert (old["scope_index"], old["outer_fold"], old["inner_fold"]) == (i, outer_id, inner_id)
        assert set(old["train_people"]) == set(fit_people) and set(old["eval_people"]) == set(eval_people)
        assert not set(fit_people) & set(eval_people) and hold not in fit_people
        fit = np.flatnonzero(np.isin(people, fit_people))
        heldout = np.flatnonzero(np.isin(people, eval_people))
        available = fit[data["future_target_mask"][fit]]
        donor = frozen["shuffle_donor_source_row"][i]
        np.testing.assert_array_equal(np.flatnonzero(donor >= 0), available)
        np.testing.assert_array_equal(np.sort(donor[available]), available)
        np.testing.assert_array_equal(sessions[donor[available]], sessions[available])
        assert np.all(people[donor[available]] != people[available])
        scopes.append(phase.Scope(i, slot, int(outer_id), hold, int(inner_id), fit, heldout,
                                  available, donor, old["shuffle_strata"]))
    assert phase.shuffle_hash(scopes) == old_lock["shuffle_preflight"]["donor_matrix_sha256_le_int64_c_order"]
    return scopes


def context_snapshot(protocol, audit, scopes):
    return {
        "registered_protocol_sha256": REGISTERED_SHA,
        "normalized_registered_protocol": protocol,
        "staged_screen": phase.read_json(phase.PARENT)["screen_before_results"],
        "source_hashes_sha256_relative_to_outputs": source_hashes(),
        "environment": phase.environment(),
        "n_registered_arms": len(ARMS), "n_scopes_each": len(scopes),
        "fixed_donor_matrix_sha256": phase.shuffle_hash(scopes),
        "prepared_reference_audit": audit,
        "fixed_recipe": "Reuse phase1 scope_setup, fit_core, initialization, weights, operating rules, and exact donor arrays. Only auxiliary target arrays change. All phase1 score arrays are copied and controls are not refit.",
    }


def fit_delta_scope(scope, data, old, expected_initial):
    train = scope.train
    y, people = data["y"], data["subjects"]
    (fit_x, eval_x, class_w, train_aux_local, eval_aux, eval_aux_local, fitted_aux,
     scaler_camera, medians) = phase.scope_setup(scope, data)
    for name, check in (("median", medians), ("mean", scaler_camera.mean_), ("scale", scaler_camera.scale_)):
        np.testing.assert_array_equal(old["camera_preprocessing"][name], check)
    aux_weights = phase.person_weights(people[scope.aux_rows])
    record = {key: value for key, value in old.items()
              if key not in ("arms", "shuffle_correlations_by_feature", "shuffle_mean_abs_correlation")}
    record["arms"] = {}
    probabilities, errors = {}, {}
    for arm, source in PHASE1_ARM.items():
        targets, donor_or_aligned, scaler = fitted_aux[source]
        train_aux = scaler.transform(targets[donor_or_aligned].astype(np.float64))
        core, head, initial = phase.fit_core(fit_x, y[train], class_w, train_aux_local, train_aux, aux_weights)
        assert initial == expected_initial
        with torch.inference_mode():
            camera = phase.tensor(eval_x)
            probabilities[arm] = torch.sigmoid(core(camera)).numpy().astype(np.float64)
            auxiliary_estimate = head(core.encoder(camera[eval_aux_local])).numpy()
        assert np.isfinite(probabilities[arm]).all()
        observed = scaler.transform(targets[eval_aux].astype(np.float64))
        learned = np.mean((auxiliary_estimate - observed) ** 2, axis=1)
        mean_reference = np.mean(observed ** 2, axis=1)
        assert np.isfinite(learned).all() and np.isfinite(mean_reference).all()
        errors[arm] = (eval_aux, learned, mean_reference)
        record["arms"][arm] = {
            "core_initialization_sha256": initial, "auxiliary_features": targets.shape[1],
            "auxiliary_scaler_mean": scaler.mean_.tolist(), "auxiliary_scaler_scale": scaler.scale_.tolist(),
            "heldout_auxiliary_error": phase.error_summary(learned, mean_reference, people[eval_aux]),
        }
    target = data["future_eeg24"]
    a, b = target[scope.aux_rows], target[scope.donor[scope.aux_rows]]
    corr = [float(np.corrcoef(ja, jb)[0, 1]) for ja, jb in zip(a.T, b.T, strict=True)]
    assert np.isfinite(corr).all()
    record["shuffle_correlations_by_feature"] = corr
    record["shuffle_mean_abs_correlation"] = float(np.mean(np.abs(corr)))
    return probabilities, errors, record


def comparisons(y, people, payload, evaluations):
    spec = importlib.util.spec_from_file_location("anchor_fixed_bootstrap", phase.BOOTSTRAP_CODE)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    pairs = [(arm, BASELINE) for arm in ARMS] + [(EEG, ref) for ref in (SMOOTH, SHUFFLED, EOG, ABS_EEG)]
    report = {}
    for policy in POLICIES:
        decisions = {arm: payload[f"{arm}_{policy}_prediction"] for arm in {a for pair in pairs for a in pair}}
        report[policy] = {
            "paired_bootstrap": helper.bootstrap(y, people, decisions, pairs),
            "per_participant_decision_changes": {
                f"{arm}_minus_{ref}": helper.paired_changes(y, decisions[ref], decisions[arm], people,
                                                            payload["sample_ids"])
                for arm, ref in pairs
            },
        }
    primary = {name: m["ba"]["metrics"] for name, m in evaluations.items()}

    def delta(arm, ref):
        a, b = primary[arm], primary[ref]
        return {"delta_person_ba": a["person_ba"] - b["person_ba"],
                "delta_fn": a["pooled"]["fn"] - b["pooled"]["fn"],
                "delta_fp": a["pooled"]["fp"] - b["pooled"]["fp"]}

    screen = {}
    for arm in ARMS:
        m, d = primary[arm], delta(arm, BASELINE)
        ba, fpr, fn = m["person_ba"], m["person_fpr"], m["pooled"]["fn"]
        matched = ((d["delta_person_ba"] >= 0.02 - 1e-12 and d["delta_fn"] <= 0)
                   or (d["delta_fn"] <= -3 and d["delta_person_ba"] >= -1e-12))
        screen[arm] = dict(absolute=ba >= 0.65 and fpr <= 0.45 and fn <= 18, matched_to_hard=matched, **d)
    contrasts = {ref: delta(EEG, ref) for ref in (SMOOTH, SHUFFLED, EOG, ABS_EEG)}
    specificity = all(contrasts[ref]["delta_person_ba"] >= -1e-12 and contrasts[ref]["delta_fn"] <= 0
                      for ref in (SMOOTH, SHUFFLED))
    return report, {"policy": "ba", "new_arms": screen, "EEG_vs_controls": contrasts,
                    "EEG_specificity_pass": specificity,
                    "EEG_passes_registered_screen": screen[EEG]["absolute"] and screen[EEG]["matched_to_hard"] and specificity,
                    "development_only": True}


def fit(scopes, data, folds, frozen, old, snapshot):
    if SCORES.exists() or RESULT.exists():
        raise FileExistsError("Anchor follow-up results already exist")
    lock = phase.read_json(LOCK)
    assert lock["status"] == "snapshot_before_any_anchor_A_fit"
    assert all(lock[k] == v for k, v in snapshot.items())
    started = phase.timestamp()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    people, y, mask = (data[k] for k in ("subjects", "y", "future_target_mask"))
    n, nf = len(y), len(folds)
    outer = {arm: np.full(n, np.nan) for arm in ARMS}
    inner = {arm: np.full((nf, n), np.nan) for arm in ARMS}
    errors = {(arm, part, name): np.full(n if part == "outer" else (nf, n), np.nan)
              for arm in ARMS for part in ("outer", "inner") for name in ("mse", "mean_reference_mse")}
    records = []
    expected_init = old["qa"]["shared_core_initialization_sha256"]
    for scope in scopes:
        part = "outer" if scope.inner_fold < 0 else "inner"
        preds, mseloss, record = fit_delta_scope(scope, data, old["fit_scopes"][scope.ordinal], expected_init)
        records.append(record)
        for arm in ARMS:
            scores = outer[arm] if part == "outer" else inner[arm][scope.outer_slot]
            assert np.isnan(scores[scope.heldout]).all()
            scores[scope.heldout] = preds[arm]
            rows, observed, ref = mseloss[arm]
            idx = rows if part == "outer" else (scope.outer_slot, rows)
            errors[arm, part, "mse"][idx], errors[arm, part, "mean_reference_mse"][idx] = observed, ref
        if scope.inner_fold == 2:
            print(f"Anchor follow-up A {scope.outer_slot + 1}/{nf} outer folds completed", flush=True)

    payload = frozen.copy()
    evaluations = old["evaluations"].copy()
    for arm in ARMS:
        assert np.isfinite(outer[arm]).all() and ((0 <= outer[arm]) & (outer[arm] <= 1)).all()
        payload[f"{arm}_probability"], payload[f"{arm}_inner_probability"] = outer[arm], inner[arm]
        evaluations[arm] = {}
        for policy in POLICIES:
            evaluation, decision, threshold = phase.policy_result(y, people, outer[arm], inner[arm], folds, policy)
            evaluations[arm][policy] = evaluation
            payload[f"{arm}_{policy}_prediction"] = decision
            payload[f"{arm}_{policy}_threshold"] = threshold
    inner_mask = np.stack([(people != f["heldout_subject"]) & mask for f in folds])
    for (arm, part, name), values in errors.items():
        np.testing.assert_array_equal(np.isfinite(values), mask if part == "outer" else inner_mask)
        payload[f"{arm}_{part}_aux_{name}"] = values
    heldout_aux = old["heldout_auxiliary_error"].copy()
    for arm in ARMS:
        heldout_aux[arm] = phase.error_summary(errors[arm, "outer", "mse"][mask],
                                               errors[arm, "outer", "mean_reference_mse"][mask], people[mask])
    paired, screen = comparisons(y, people, payload, evaluations)
    assert source_hashes() == lock["source_hashes_sha256_relative_to_outputs"]
    np.savez_compressed(SCORES, **payload)
    result = {
        "status": "complete", "started_utc": started, "completed_utc": phase.timestamp(),
        "locked_protocol_sha256": phase.sha(LOCK), "scores_sha256": phase.sha(SCORES),
        "evaluations": evaluations, "new_arms": list(ARMS), "reused_phase1_arms": list(old["evaluations"]),
        "primary_screen": screen, "paired_diagnostics": paired, "heldout_auxiliary_error": heldout_aux,
        "fit_scopes": records,
        "qa": {
            "n_rows": n, "n_people": len(np.unique(people)), "n_fits_per_new_arm": len(scopes),
            "n_fits_total": len(records) * len(ARMS), "epochs_per_fit": phase.EPOCHS,
            "n_controls_refit": 0, "shared_core_initialization_sha256": expected_init,
            "n_reference_sessions": 29, "n_reference_end_after_cutoff": 0, "n_rows_with_future_auxiliary": int(mask.sum()),
            "exact_phase1_donor_matrix": True, "prediction_uses_camera_only": True, "future_pvt_inputs": 0,
            "heldout_auxiliary_used_in_fit": False, "seed_sensitivity_run": False,
            "timing": "Four unipolar EEG channels × six bands in [t+30,t+60), subtract [30,60) same-session reference for training-only targets. The reference is not assumed alert. Past EEG comparison uses [t-30,t).",
            "limitations": "Anchor subtraction can remove stable physiological state. Results are adaptive on 13 exposed people.",
        },
        "score_schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in payload.items()},
    }
    phase.dump(RESULT, result)
    for arm in ARMS:
        print(arm, [(p, round(evaluations[arm][p]["metrics"]["person_ba"], 5),
                     evaluations[arm][p]["metrics"]["pooled"]["fn"],
                     evaluations[arm][p]["metrics"]["pooled"]["fp"]) for p in POLICIES], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    protocol, audit, data, folds, frozen, old, old_lock = verify_and_load()
    scopes = fixed_scopes(data, folds, frozen, old, old_lock)
    snapshot = context_snapshot(protocol, audit, scopes)
    if args.preflight:
        if any(path.exists() for path in (LOCK, SCORES, RESULT)):
            raise FileExistsError("Anchor follow-up already locked or completed")
        phase.dump(LOCK, dict(status="snapshot_before_any_anchor_A_fit", created_utc=phase.timestamp(), **snapshot))
        print("Snapshot locked. 29 references, 243 targets, 52 exact phase1 donor maps. No model fit.", flush=True)
    else:
        fit(scopes, data, folds, frozen, old, snapshot)


if __name__ == "__main__":
    main()
