"""Add only the H30 fits on the same 219 rows as the saved timing experiment."""

from datetime import datetime, timezone
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np

from evaluate_horizons import (
    FEATURES, FEATURE_METADATA, HERE, IDENTITY, NEW_HORIZONS, PROTOCOL, RESULTS, SCORES,
    RUN01, evaluate, fit_horizon, load_features, load_splits, paired_differences, partition,
    atomic_write, json_bytes, read_json, require, save_npz, sha256,
)

ADDENDUM = HERE / "h30_protocol_addendum.json"
STAGED_SCORES = HERE / ".scores_h30_staged.npz"
STAGED_RESULTS = HERE / ".results_h30_staged.json"


def main():
    require(not any(path.exists() for path in (ADDENDUM, STAGED_SCORES, STAGED_RESULTS)),
            "An H30 addendum or staged artifacts already exist; inspect before fitting.")
    protocol = read_json(PROTOCOL)
    report = read_json(RESULTS)
    data, feature_report = load_features()
    require(report["h30_control"]["refit_needed"] and report["scored_horizons_s"] == list(NEW_HORIZONS),
            "The existing timing report is not waiting for H30.")
    common = data["common_mask"]
    require(len(common) == 248 and int(common.sum()) == 219, "Unexpected paired cohort.")
    require(report["features_sha256"] == sha256(FEATURES)
            and report["feature_metadata_sha256"] == sha256(FEATURE_METADATA)
            and report["protocol_sha256"] == sha256(PROTOCOL)
            and report["scores_sha256"] == sha256(SCORES), "Existing feature/score provenance mismatch.")

    sources = {name: sha256(Path(name)) for name in protocol["file_sha256"]}
    require(sources == protocol["file_sha256"], "Inputs from the original paired run changed.")
    sources.update({str(path): sha256(path) for path in (Path(__file__).resolve(), PROTOCOL, SCORES, RESULTS)})
    with np.load(SCORES, allow_pickle=False) as saved:
        previous = {name: saved[name] for name in saved.files}
    np.testing.assert_array_equal(previous["scored_horizons_s"], NEW_HORIZONS)
    np.testing.assert_array_equal(previous["original_row"], np.flatnonzero(common))
    for name in (*IDENTITY, "label_start", "label_end", "mean_future_rt_ms"):
        np.testing.assert_array_equal(previous[name], data[name][common], err_msg=name)
    np.testing.assert_array_equal(previous["prediction_t"], data["prediction_t"][:, common])
    require(not any(name.startswith("H30_") for name in previous), "H30 scores already exist.")
    y, people = previous["y"], previous["subjects"]
    folds = load_splits(RUN01 / "split.json", people)
    require(folds == protocol["folds"], "Outer and inner split manifests changed.")
    masks, outer_ids, inner_ids = partition(folds, y, people)
    np.testing.assert_array_equal(previous["outer_fold"], outer_ids)
    np.testing.assert_array_equal(previous["inner_fold"], inner_ids)
    np.testing.assert_array_equal(previous["fold_ids"], [f["outer_fold"] for f in folds])
    np.testing.assert_array_equal(previous["heldout_subjects"], [f["heldout_subject"] for f in folds])

    addendum = {
        "status": "locked_before_H30_fit", "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Fit matching H30 only. Reuse all H0/H10 probability, label, threshold and decision arrays.",
        "reason": "The original H30 cached models used 248 rows; the timing comparison contains 219 common rows.",
        "horizon_s": 30, "features": "Bit-identical historical H30 features, restricted to the common rows.",
        "h30_context_exact_float32_rows": feature_report["h30_context_exact_float32_rows"],
        "paired_cohort": protocol["paired_cohort"], "original_rows": previous["original_row"].tolist(),
        "models": protocol["models"], "preprocessing": protocol["preprocessing"],
        "threshold_policies": protocol["threshold_policies"], "folds": folds,
        "expected_additional_fits": {"inner": 78, "outer": 26, "blend": 0, "H0": 0, "H10": 0},
        "previous_protocol_sha256": sha256(PROTOCOL), "previous_scores_sha256": sha256(SCORES),
        "previous_results_sha256": sha256(RESULTS), "source_sha256_before_H30_fit": sources,
    }
    with ADDENDUM.open("xb") as stream:
        stream.write(json_bytes(addendum))
        stream.flush()
        os.fsync(stream.fileno())

    arrays = {**previous, "scored_horizons_s": np.append(previous["scored_horizons_s"], 30)}
    preds, h30_fits = fit_horizon(30, data, common, folds, masks, y, people)
    h30_evaluation = evaluate(30, preds, None, y, people, folds, masks, arrays)
    outer_n = sum(len(arm) for arm in h30_fits.values())
    inner_n = sum(len(fold["inner_fits"]) for arm in h30_fits.values() for fold in arm)
    require((inner_n, outer_n) == (78, 26), "Unexpected number of H30 fits.")
    for name, saved in previous.items():
        if name != "scored_horizons_s":
            require(arrays[name].tobytes() == saved.tobytes(), f"Existing timing array changed: {name}.")
    for name, digest in sources.items():
        require(sha256(Path(name)) == digest, f"Source changed while fitting H30: {name}.")

    all_evaluations = {int(h): by_arm for h, by_arm in report["evaluations"].items()}
    all_evaluations[30] = h30_evaluation
    paired = paired_differences(all_evaluations, arrays)
    require(paired["contrasts"]["H10_minus_H0"]
            == report["paired_participant_bootstrap"]["contrasts"]["H10_minus_H0"],
            "Historical H10-H0 paired comparison changed.")
    supplemental_counts = {"inner": inner_n, "outer": outer_n, "blend": 0, "H0": 0, "H10": 0}
    old_counts = report["fit_counts"]
    report.update(
        status="complete_with_matching_H30_control", scored_horizons_s=[0, 10, 30],
        h30_control={
            "status": "refitted_on_same_219_paired_rows", "refit_needed": False,
            "paired_cohort_rows": len(y), "historical_h30_scores_reused": False,
            "additional_fits": supplemental_counts,
        },
        evaluations=all_evaluations, paired_participant_bootstrap=paired,
        fit_counts={"inner": old_counts["inner"] + inner_n, "outer": old_counts["outer"] + outer_n,
                    "h30": inner_n + outer_n, "blend": 0},
        fit_counts_initial=old_counts, fit_counts_h30_addendum=supplemental_counts,
        h30_protocol_addendum_sha256=sha256(ADDENDUM),
    )
    report["fit_metadata"]["30"] = h30_fits
    report["verification"].update(
        h0_h10_arrays_byte_identical_to_initial_run=True,
        original_h10_minus_h0_paired_comparison_unchanged=True,
        h30_fits_use_same_paired_rows_and_group_splits=True,
    )

    report["scores_sha256"] = save_npz(STAGED_SCORES, arrays)
    atomic_write(STAGED_RESULTS, lambda stream: stream.write(json_bytes(report)))
    require(sha256(SCORES) == sources[str(SCORES)] and sha256(RESULTS) == sources[str(RESULTS)],
            "Timing outputs changed before publishing H30.")
    STAGED_SCORES.replace(SCORES)
    STAGED_RESULTS.replace(RESULTS)
    require(sha256(SCORES) == read_json(RESULTS)["scores_sha256"], "Published timing score hash does not match.")
    print(f"H30 control complete: {len(y)} rows; {inner_n} inner and {outer_n} outer fits. H0/H10 reused.", flush=True)


if __name__ == "__main__":
    main()
