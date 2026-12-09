"""Prepare original248 training-only targets from the frozen 30 s DROZY cache."""

import ast
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy import signal


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
AUDIT_DIR = HERE.parent / "eeg_audit"
LOCKED_FILES = {
    "alignment.csv": "5f15e3f2679b6a8c7b77f7aa68234a8f75bf9194b76c624085d08c1e25f53560",
    "aligned_past.npz": "d5b0c85657c63542ed2b771e8941fdf7bc7829747e58d6ac33cf841ac559e047",
    "audit.json": "1fa927ca9547d8840e2525fc46428d6c5085f92cd004e88c61cd83777dee273d",
}
CACHE = OUTPUTS / "fullface_eeg_distill_v2_20261126_run01/p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz"
V2_REF = OUTPUTS / "v3_2_pc_first_20261128/v2_ref_snapshot"
EXTRACTOR = V2_REF / "code/p3_extract_eeg_psg.py"
MANIFEST = V2_REF / "sample_manifest_v2.csv"
ORIGINAL = OUTPUTS / "brow_mouth_eye_forecast_20261206_run01/dataset.npz"
SPLIT = ORIGINAL.with_name("split.json")
IDENTITY = ("sample_ids", "subjects", "keys", "t", "y")
ROW_METADATA = ("source_row", "outer_fold")
FORECAST_POWER = slice(6, 30)
NO_FZ_POWER = slice(0, 24)
ATOL = 2e-6
RTOL = 8 * float(np.finfo(np.float32).eps)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_npz(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_inputs():
    hashes = {}
    for name, expected in LOCKED_FILES.items():
        path = AUDIT_DIR / name
        digest = sha(path)
        if digest != expected:
            raise ValueError(f"Locked alignment artifact changed: {path}")
        hashes[path.relative_to(OUTPUTS).as_posix()] = digest
    locked_audit = json.loads((AUDIT_DIR / "audit.json").read_text(encoding="utf-8"))
    for path in (CACHE, EXTRACTOR, MANIFEST, ORIGINAL, SPLIT):
        key = path.relative_to(OUTPUTS).as_posix()
        digest = sha(path)
        if digest != locked_audit["source_hashes_sha256"][key]:
            raise ValueError(f"Legacy input differs from the audit: {path}")
        hashes[key] = digest
    return hashes, locked_audit


def load_legacy_functions():
    # A whole-module import makes directories and binds EDF access. Execute only
    # these reviewed definitions from the SHA-verified source, with no imports
    # or top-level calls from the legacy module.
    constants = {
        "EEG_CHS", "EOG_CHS", "BIPOLAR_PAIRS", "NO_FZ_IDX", "NO_FZ_BIPOLAR",
        "BANDS_6", "FS_OUT", "POWER_EPS", "COV_SHRINK",
    }
    names = {
        "reg_cov_3s", "inv_sqrt_spd", "log_euclidean_vec",
        "extract_eeg_30s_spectral_and_burstiness", "extract_eog_30s_features",
    }
    tree = ast.parse(EXTRACTOR.read_text(encoding="utf-8-sig"), filename=str(EXTRACTOR))
    assignments = [
        node for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in constants
    ]
    assert {node.targets[0].id for node in assignments} == constants
    for node in assignments:
        ast.literal_eval(node.value)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    main_node, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    slicer, = (node for node in main_node.body if isinstance(node, ast.FunctionDef) and node.name == "_slice_10x3s")
    module = ast.Module(body=[*assignments, *functions, slicer], type_ignores=[])
    env = {"np": np, "signal": signal}
    exec(compile(module, str(EXTRACTOR), "exec"), env)
    return env


def make_feature_names(legacy, locked):
    channels = [legacy["EEG_CHS"][index] for index in legacy["NO_FZ_IDX"]]
    assert channels == ["Cz", "C3", "C4", "Pz"]
    eeg = np.array([f"mean_ln_power__{ch}__{lo:g}_{hi:g}Hz"
                    for ch in channels for lo, hi in legacy["BANDS_6"]])
    eog_prefixes = (
        "ln_slow_eye_power", "ln_fast_eye_power", "ln_slow_over_total_power",
        "ln_slow_over_fast_power", "sd_block_ln_slow_power", "q90_minus_q50_block_ln_slow_power",
        "ln_p90_abs_uV", "ln_sd_uV",
    )
    eog = np.array([f"{prefix}__{ch}" for prefix in eog_prefixes for ch in legacy["EOG_CHS"]]
                   + ["ln_slow_power_sum"])
    assert eeg.shape == (24,) and eog.shape == (17,)
    np.testing.assert_array_equal(eeg, locked["EEG_no_fz_unipolar_log_power_24_names"])
    np.testing.assert_array_equal(eeg, locked["EEG_names"][FORECAST_POWER])
    np.testing.assert_array_equal(eog, locked["EOG_names"])
    return eeg, eog


def compare_clock(historic_row, is_assessment, alignment, markers, slicer, fs):
    # Use sample-index markers with the old slicer to check the complete
    # interval, including its rounding, endpoint and block order.
    start = int(historic_row["input_start_s"]) + 30 * is_assessment
    end = int(historic_row["input_end_s"])
    offset = float(historic_row["cam_offset_ms"]) / 1000
    assert historic_row["key"] == alignment["key"]
    assert int(historic_row["subject"]) == int(alignment["subject"])
    assert offset == float(alignment["cam_offset_ms"]) / 1000
    assert (start, end) == (int(alignment["target_start_s"]), int(alignment["target_end_s"]))
    time_indices = slicer(markers, start, end, offset).reshape(-1)
    locked_start = int(alignment["future_edf_start_index"])
    locked_end = int(alignment["future_edf_end_index"])
    assert locked_end == int(np.floor((end + offset) * fs))
    assert 0 <= locked_start < locked_end and locked_end - locked_start == 3840
    np.testing.assert_array_equal(time_indices, np.arange(locked_start, locked_end))
    return time_indices


def read_inputs():
    rows = read_csv(AUDIT_DIR / "alignment.csv")
    locked = read_npz(AUDIT_DIR / "aligned_past.npz",
                      IDENTITY + ROW_METADATA + ("EEG_names", "EOG_names", "EEG_no_fz_unipolar_log_power_24_names"))
    originals = read_npz(ORIGINAL, IDENTITY)
    assert len(rows) == len(locked["sample_ids"]) == len(set(locked["sample_ids"])) == 248
    for key in IDENTITY:
        np.testing.assert_array_equal(locked[key], originals[key])
        assert locked[key].dtype == originals[key].dtype
    historic_rows = [row for row in read_csv(MANIFEST) if row["task"] in ("M1a_forecast", "M1a_assess")]
    historic = {row["sample_id"]: row for row in historic_rows}
    assert len(historic) == len(historic_rows)
    cache = read_npz(CACHE, ("fc_sample_ids", "fc_subjects", "fc_eeg_m0", "fc_eog_m0",
                             "sample_ids", "subjects", "X_eeg_raw", "X_eog_raw"))
    assert cache["fc_eeg_m0"].shape == (251, 287)
    assert cache["fc_eog_m0"].shape == (251, 17)
    assert cache["X_eeg_raw"].shape == (244, 2, 10, 5, 384)
    assert cache["X_eog_raw"].shape == (244, 2, 10, 2, 384)
    return rows, locked, historic, cache


def cache_metadata(row, index, ids, subjects, candidate_column, historic, task):
    sample_id = row[candidate_column]
    assert 0 <= index < len(ids) and ids[index] == sample_id
    assert subjects[index] == int(row["subject"])
    location = historic[sample_id]
    assert location["task"] == task and location["sync_verified"] == "True"
    assert location["eligible_joint_eeg_mode0"] == "True"
    return location


def assemble(rows, locked, historic, cache, legacy):
    eeg_names, eog_names = make_feature_names(legacy, locked)
    payload = {key: locked[key] for key in IDENTITY + ROW_METADATA}
    payload.update(
        future_eeg24=np.full((len(rows), len(eeg_names)), np.nan, dtype=np.float32),
        future_eog17=np.full((len(rows), len(eog_names)), np.nan, dtype=np.float32),
        future_eeg24_names=eeg_names, future_eog17_names=eog_names,
        future_fc_sample_id=np.full(len(rows), "", dtype=cache["fc_sample_ids"].dtype),
        future_assess_sample_id=np.full(len(rows), "", dtype=cache["sample_ids"].dtype),
    )
    for key in ("future_fc_index", "future_assess_index", "future_assess_half", "target_start_s", "target_end_s",
                "future_edf_start_index", "future_edf_end_index"):
        payload[key] = np.array([int(row[key]) for row in rows], dtype=np.int64)
    payload["future_source"] = np.array([row["preferred_future_source"] for row in rows])
    payload["future_target_mask"] = payload["future_source"] != "missing"
    payload["future_assess_eog_eligible"] = np.array([row["future_assess_eog_eligible"] == "True" for row in rows])
    payload["cam_offset_ms"] = np.array([float(row["cam_offset_ms"]) for row in rows])
    fs = legacy["FS_OUT"]
    assert fs == 128
    markers = np.arange(int(max(payload["target_end_s"]) * fs) + 1, dtype=np.int64)[None, :]
    eeg_extract = legacy["extract_eeg_30s_spectral_and_burstiness"]
    eog_extract = legacy["extract_eog_30s_features"]
    slicer = legacy["_slice_10x3s"]
    overlap_diffs = {"eeg24": [], "eog17": []}
    overlap_non_psg = []
    for i, row in enumerate(rows):
        t = int(row["t_s"])
        row_identity = (row["sample_id"], int(row["subject"]), row["key"], t, int(row["y"]))
        assert row_identity == tuple(locked[key][i] for key in IDENTITY)
        assert int(row["source_row"]) == locked["source_row"][i] == i
        assert (int(row["target_start_s"]), int(row["target_end_s"])) == (t + 30, t + 60)
        assert int(row["camera_end_s"]) == t
        fi, ai = (payload[key][i] for key in ("future_fc_index", "future_assess_index"))
        assert fi >= -1 and ai >= -1
        source = "forecast" if fi >= 0 else "assessment_second_half" if ai >= 0 else "missing"
        assert source == payload["future_source"][i]
        if fi >= 0:
            forecast = cache_metadata(row, fi, cache["fc_sample_ids"], cache["fc_subjects"],
                                      "future_fc_candidate_id", historic, "M1a_forecast")
            assert forecast["eligible_joint_psg_mode0"] == "True"
            f_clock = compare_clock(forecast, False, row, markers, slicer, fs)
            f_eeg = cache["fc_eeg_m0"][fi, FORECAST_POWER]
            f_eog = cache["fc_eog_m0"][fi]
            payload["future_fc_sample_id"][i] = forecast["sample_id"]
        if ai >= 0:
            assessed = cache_metadata(row, ai, cache["sample_ids"], cache["subjects"],
                                      "future_assess_candidate_id", historic, "M1a_assess")
            eligible = assessed["eligible_joint_psg_mode0"] == "True"
            assert eligible == payload["future_assess_eog_eligible"][i]
            half = payload["future_assess_half"][i]
            assert half == 1 and int(assessed["input_start_s"]) == t
            a_clock = compare_clock(assessed, True, row, markers, slicer, fs)
            a_eeg = eeg_extract(cache["X_eeg_raw"][ai, half], use_nofz=True)[0][NO_FZ_POWER]
            a_eog = eog_extract(cache["X_eog_raw"][ai, half])[0]
            payload["future_assess_sample_id"][i] = assessed["sample_id"]
        else:
            assert payload["future_assess_half"][i] == -1 and not payload["future_assess_eog_eligible"][i]
        if fi >= 0 and ai >= 0:
            np.testing.assert_array_equal(f_clock, a_clock, err_msg=row["sample_id"])
            for kind, saved, derived in (("eeg24", f_eeg, a_eeg), ("eog17", f_eog, a_eog)):
                np.testing.assert_allclose(derived, saved, atol=ATOL, rtol=RTOL,
                                           equal_nan=False, err_msg=f"{row['sample_id']} {kind}")
                overlap_diffs[kind].append(np.abs(derived.astype(np.float64) - saved))
            if not eligible:
                overlap_non_psg.append(row["sample_id"])
        if fi >= 0:
            payload["future_eeg24"][i], payload["future_eog17"][i] = f_eeg, f_eog
        elif ai >= 0:
            assert eligible, "No eligible EOG for selected assessment fallback"
            payload["future_eeg24"][i], payload["future_eog17"][i] = a_eeg, a_eog

    mask = payload["future_target_mask"]
    for name in ("future_eeg24", "future_eog17"):
        assert np.isfinite(payload[name][mask]).all()
        assert np.isnan(payload[name][~mask]).all()
    by_source = Counter(payload["future_source"].tolist())
    assert by_source == {"forecast": 217, "assessment_second_half": 26, "missing": 5}
    assert len(overlap_diffs["eeg24"]) == len(overlap_diffs["eog17"]) == 213
    assert np.all(payload["t"][payload["future_source"] == "assessment_second_half"] == 540)
    return payload, by_source, overlap_diffs, overlap_non_psg


def report_for(payload, by_source, diffs, overlap_non_psg, hashes, locked_audit, target_hash):
    mask = payload["future_target_mask"]
    missing = payload["sample_ids"][~mask].tolist()
    assert missing == locked_audit["future_training_feasibility"]["missing_both_ids"]
    errors = {}
    for name, difference in diffs.items():
        delta = np.stack(difference)
        errors[name] = {
            "n_columns": delta.shape[1], "n_values": delta.size,
            "n_nonzero_absolute_differences": int(np.count_nonzero(delta)),
            "max_absolute_difference": float(delta.max()),
        }
    return {
        "schema_version": 1,
        "cohort": {"n_rows": len(mask), "n_people": len(np.unique(payload["subjects"])),
                   "identity_and_labels_match_locked_alignment_and_original": True, "previously_exposed": True},
        "coverage": {
            "n_valid_both": int(mask.sum()), "n_people_with_valid_targets": len(np.unique(payload["subjects"][mask])),
            "selected_source_counts": dict(sorted(by_source.items())), "missing_ids": missing,
            "valid_rows_by_person": dict(sorted(Counter(payload["subjects"][mask].tolist()).items())),
        },
        "target_contract": {
            "camera_clock_interval": "[t+30,t+60)", "camera_prediction_cutoff": "t",
            "forecast_eeg": "fc_eeg_m0[future_fc_index, 6:30]",
            "forecast_eog": "fc_eog_m0[future_fc_index, :]",
            "assessment_source": "X_eeg_raw[future_assess_index, 1] and X_eog_raw[future_assess_index, 1]",
            "assessment_eeg": "legacy extract_eeg_30s_spectral_and_burstiness(use_nofz=True)[0][:24]",
            "assessment_eog": "legacy extract_eog_30s_features()[0]",
            "eeg24_units": "Mean over ten 3 s blocks of ln(band power + 1e-6), one value per channel and band.",
            "missing_policy": "Both target matrices are NaN for false entries of the boolean future_target_mask. Select valid training rows before computing auxiliary errors. No imputation.",
            "future_training_only": "Apply only to subject-separated training rows in each fit. Camera predictions, threshold computation and evaluation must not receive future EEG/EOG, future coverage flags, future PVT or future camera.",
            "availability_context": "Availability reflects the historical cached joint-coverage rules. Use all 248 rows for evaluation.",
        },
        "overlap": {
            "n_rows_compared": len(diffs["eeg24"]), "feature_differences": errors,
            "float_atol": ATOL, "float_rtol": RTOL,
            "tolerance_reason": "Float32 storage and possible platform-level Welch FFT and log rounding. A 2e-6 absolute allowance covers near-zero log quantities; the relative allowance is eight float32 machine epsilons. Clock indices have zero tolerance.",
            "n_clock_sequences_identical": len(diffs["eeg24"]),
            "n_indices_per_sequence": 3840,
            "clock_formula": "Legacy slicer runs on synthetic sample-index markers. 128 Hz end index is exclusive floor((t+60+cam_offset_ms/1000)*128) and start=end-3840. The 512 Hz decimation tap index is four times the 128 Hz index.",
            "clock_limit": "This checks extraction addressing against both legacy manifest intervals and locked alignment. It does not newly measure camera-to-EDF synchronization.",
            "assessment_not_joint_psg_eligible_ids_in_overlap": overlap_non_psg,
            "assessment_psg_rule": "A row with an ineligible full assessment PSG interval can be compared in the overlap. Only the eligible forecast row supplies its output target.",
        },
        "npz_schema": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                       for name, value in payload.items()},
        "features": {"future_eeg24_names": payload["future_eeg24_names"].tolist(),
                     "future_eog17_names": payload["future_eog17_names"].tolist()},
        "index_conventions": "All indices are zero-based. -1 or empty source ID means unavailable for that cache. EDF indices refer to the filtered/downsampled 128 Hz grid, even where target availability is false.",
        "hashes_sha256": {
            "inputs_relative_to_outputs": hashes,
            "artifacts": {"prepare_targets.py": sha(Path(__file__)), "targets.npz": target_hash},
        },
        "environment": {"numpy": np.__version__, "scipy": scipy.__version__},
        "work_performed": "Decoded legacy feature arrays and filtered raw cache blocks. No EDF/video decoding, model fitting, target-based evaluation or performance inspection.",
    }


def main():
    hashes, locked_audit = verified_inputs()
    payload, by_source, diffs, overlap_non_psg = assemble(*read_inputs(), load_legacy_functions())
    binary = io.BytesIO()
    np.savez_compressed(binary, **payload)
    encoded = binary.getvalue()
    report = report_for(payload, by_source, diffs, overlap_non_psg, hashes, locked_audit,
                        hashlib.sha256(encoded).hexdigest())
    (HERE / "targets.npz").write_bytes(encoded)
    (HERE / "target_audit.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"Prepared {int(payload['future_target_mask'].sum())}/248 rows; "
          f"{len(diffs['eeg24'])} source overlaps verified. No model fit.")


if __name__ == "__main__":
    main()
