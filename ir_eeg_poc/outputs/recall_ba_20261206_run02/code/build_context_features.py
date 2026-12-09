"""Build the 40 camera-context features for the existing 248 forecast windows."""

from io import BytesIO
import json
from pathlib import Path
from runpy import run_path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
OLD = OUT.parent / "brow_mouth_eye_forecast_20261206_run01"
OLD_BUILDER = OLD / "code" / "build_dataset.py"
BASELINE_END = 60
METADATA = ("subjects", "keys", "sample_ids", "t")
FEATURE_BLOCKS = (
    ("abs", "Original X1 from [t-60,t)."),
    ("delta_session_first60", "Original X1 minus original X1 at t=60 of the same session."),
    ("recent10", "Exact summaries on [t-10,t)."),
    ("recent10_minus_prev50", "Exact summaries on [t-10,t) minus exact summaries on [t-60,t-10)."),
)
FACE_INPUTS = ("source_s", "status_code", "mouth_ok", "brow_eye_norm", "mar_inner")
EYE_INPUTS = ("t", "p_pair", "valid")


def load_arrays(path, names):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in names}


def load_source(path, expected_shapes):
    arrays = load_arrays(path, expected_shapes)
    time = arrays[expected_shapes[0]]
    if time.ndim != 1 or not len(time) or not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError(f"Invalid timestamps in {path}")
    if any(column.shape != time.shape for column in arrays.values()):
        raise ValueError(f"Source columns are misaligned in {path}")
    return arrays


def validate_cohort(data, base_names):
    x_base = data["X1"]
    if x_base.shape != (248, 10) or x_base.dtype != np.float32 or not np.isfinite(x_base).all():
        raise ValueError("Expected 248 finite original float32 rows of 10 features")
    if tuple(data["feature_names"]) != tuple(base_names):
        raise ValueError("Original feature names or order differ from the summary helper")
    for name in METADATA:
        if data[name].shape != (len(x_base),):
            raise ValueError(f"Invalid metadata vector: {name}")
    if len(np.unique(data["sample_ids"])) != len(x_base):
        raise ValueError("Original sample IDs are not unique")
    if data["t"].dtype.kind not in "iu" or np.any(data["t"] < BASELINE_END):
        raise ValueError("All cutoffs must be integer seconds at or after the end of the baseline")
    sessions = np.unique(data["keys"])
    if len(sessions) != 29 or len(np.unique(data["subjects"])) != 13:
        raise ValueError("Expected all 29 sessions of the 13 development people")
    return sessions


def mouth_baseline(face, session):
    # Keep exactly the original brow/mouth builder's mask and normalization.
    mask = (face["t"] < BASELINE_END) & face["valid"]
    if not mask.any():
        raise ValueError(f"No valid first-minute mouth baseline for session {session}")
    return float(np.median(face["mar"][mask])), mask


def checked_summary(summarize, face, eye, start, end, baseline, tag):
    values = summarize(face, eye, start, end, baseline)
    if values.shape != (10,) or not np.isfinite(values).all():
        raise ValueError(f"Missing or non-finite summary for {tag} at [{start},{end})")
    return values


def context_row(summarize, face, eye, t, mouth_base, absolute, first_minute, tag):
    recent = checked_summary(summarize, face, eye, t - 10, t, mouth_base, tag)
    preceding = checked_summary(summarize, face, eye, t - 60, t - 10, mouth_base, tag)
    row = np.concatenate((absolute, absolute - first_minute, recent, recent - preceding))
    return row.astype(np.float32)


def prefix(raw, time_field, cutoff):
    mask = raw[time_field] < cutoff
    return {name: values[mask] for name, values in raw.items()}


def verify_replay(helpers, raw_face, raw_eye, face, eye, cutoff, row, session):
    # Truncate original observations before constructing either processed stream.
    face_prefix = helpers["face_series"](prefix(raw_face, "source_s", cutoff))
    eye_prefix = helpers["eye_series"](prefix(raw_eye, "t", cutoff))
    for complete, cut in ((face, face_prefix), (eye, eye_prefix)):
        expected = prefix(complete, "t", cutoff)
        for name, values in cut.items():
            np.testing.assert_array_equal(values, expected[name], err_msg=f"{session} t={cutoff}, {name}")

    summarize = helpers["summaries"]
    baseline, _ = mouth_baseline(face_prefix, session)
    tag = f"{session} t={cutoff} replay"
    absolute = checked_summary(summarize, face_prefix, eye_prefix, cutoff - 60, cutoff, baseline, tag)
    first_minute = checked_summary(summarize, face_prefix, eye_prefix, 0, BASELINE_END, baseline, tag)
    replayed = context_row(
        summarize, face_prefix, eye_prefix, cutoff, baseline,
        absolute.astype(np.float32), first_minute.astype(np.float32), tag,
    )
    np.testing.assert_array_equal(replayed, row, err_msg=tag)


def build_context(data, helpers, source_hashes, original_hashes):
    keys, times = data["keys"], data["t"]
    x_base = data["X1"]
    sessions = validate_cohort(data, helpers["NAMES"])
    x_context = np.full((len(x_base), 40), np.nan, dtype=np.float32)
    summarize = helpers["summaries"]
    diagnostics = {}
    traces = helpers["V2"] / "p1_fullface" / "traces"

    for session in sessions.tolist():
        indices = np.flatnonzero(keys == session)
        cutoffs = times[indices]
        baseline_indices = indices[cutoffs == BASELINE_END]
        if len(baseline_indices) != 1 or len(np.unique(cutoffs)) != len(indices):
            raise ValueError(f"Expected one t=60 row and distinct times in session {session}")
        baseline_row = baseline_indices[0]
        face_path = traces / f"{session}.npz"
        eye_path = OLD / "eye_cache" / f"{session}.npz"
        for path in (face_path, eye_path):
            source_hashes[str(path)] = verify_source(helpers["sha"], path, original_hashes.get(str(path)))

        raw_face = load_source(face_path, FACE_INPUTS)
        raw_eye = load_source(eye_path, EYE_INPUTS)
        face = helpers["face_series"](raw_face)
        eye = helpers["eye_series"](raw_eye)
        baseline, mouth_frames = mouth_baseline(face, session)
        first_minute = checked_summary(summarize, face, eye, 0, BASELINE_END, baseline, session)
        np.testing.assert_array_equal(first_minute.astype(np.float32), x_base[baseline_row], err_msg=session)
        for i in indices:
            t = int(times[i])
            sample_id = str(data["sample_ids"][i])
            absolute = checked_summary(summarize, face, eye, t - 60, t, baseline, sample_id)
            np.testing.assert_array_equal(absolute.astype(np.float32), x_base[i], err_msg=sample_id)
            x_context[i] = context_row(summarize, face, eye, t, baseline, x_base[i], x_base[baseline_row], sample_id)

        # Earliest, near-middle and latest available cutoff in every session.
        test_cutoffs = sorted({BASELINE_END, int(cutoffs[np.argmin(np.abs(cutoffs - 300))]), int(cutoffs.max())})
        for t in test_cutoffs:
            i = indices[cutoffs == t][0]
            verify_replay(helpers, raw_face, raw_eye, face, eye, t, x_context[i], session)

        diagnostics[session] = {
            "baseline_sample_id": str(data["sample_ids"][baseline_row]),
            "n_rows": len(indices),
            "mouth_baseline_mar": baseline,
            "mouth_baseline_latest_s": float(face["t"][mouth_frames].max()),
            "baseline_face_latest_s": float(face["t"][face["t"] < BASELINE_END].max()),
            "baseline_eye_latest_s": float(eye["t"][eye["t"] < BASELINE_END].max()),
            "raw_prefix_replay_cutoffs_s": test_cutoffs,
        }

    if not np.isfinite(x_context).all():
        raise ValueError("Non-finite or unfilled context features; no rows will be exported")
    np.testing.assert_array_equal(x_context[:, :10], x_base)
    np.testing.assert_array_equal(x_context[times == BASELINE_END, 10:20], 0.0)
    return x_context, diagnostics


def verify_source(sha, path, expected_hash):
    digest = sha(path)
    if digest != expected_hash:
        raise ValueError(f"Missing or mismatched original source hash for {path}")
    return digest


def main():
    signature_path = OLD / "dataset_signature.json"
    sources_path = OLD / "dataset_sources.json"
    original_signature = json.loads(signature_path.read_text(encoding="utf-8-sig"))
    original_hashes = json.loads(sources_path.read_text(encoding="utf-8-sig"))
    helpers = run_path(str(OLD_BUILDER))
    sha = helpers["sha"]
    dataset_path = OLD / "dataset.npz"
    source_hashes = {
        str(dataset_path): verify_source(sha, dataset_path, original_signature["dataset_sha256"]),
        str(OLD_BUILDER): verify_source(sha, OLD_BUILDER, original_hashes.get(str(OLD_BUILDER))),
        str(signature_path): sha(signature_path),
        str(sources_path): sha(sources_path),
    }

    # Build features without reading y. Copy the existing target after all feature checks pass.
    data = load_arrays(dataset_path, ("X1", "feature_names", *METADATA))
    x_context, diagnostics = build_context(data, helpers, source_hashes, original_hashes)
    labels = load_arrays(dataset_path, ("y",))["y"]
    if labels.shape != (len(x_context),) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Original target must remain aligned and binary")

    feature_names = np.asarray([
        f"{prefix}__{name}" for prefix, _ in FEATURE_BLOCKS for name in data["feature_names"]
    ])
    payload = {
        "Xbase": data["X1"], "Xcontext40": x_context, "y": labels,
        **{name: data[name] for name in METADATA},
        "context_feature_names": feature_names,
    }
    archive = BytesIO()
    np.savez_compressed(archive, **payload)
    archive_bytes = archive.getvalue()
    with np.load(BytesIO(archive_bytes), allow_pickle=False) as saved:
        for name, values in payload.items():
            np.testing.assert_array_equal(saved[name], values, err_msg=name)

    archive_path = OUT / "context_dataset.npz"
    archive_path.write_bytes(archive_bytes)
    helpers["dump"](OUT / "feature_checks.json", {
        "status": "passed",
        "dataset_sha256": sha(archive_path),
        "source_sha256": source_hashes,
        "builder_sha256": sha(Path(__file__)),
        "context_shape": list(x_context.shape),
        "context_dtype": str(x_context.dtype),
        "n_sessions": len(diagnostics),
        "n_subjects": len(np.unique(data["subjects"])),
        "rows_and_order_unchanged": True,
        "baseline_rows_at_t60": len(diagnostics),
        "all_baseline_timestamps_strictly_before_prediction": True,
        "t60_session_delta_exact_zero": True,
        "all_features_finite": True,
        "absolute_replay_exact_float32_rows": len(x_context),
        "raw_prefix_replay_exact_rows": sum(len(entry["raw_prefix_replay_cutoffs_s"]) for entry in diagnostics.values()),
        "labels_used_in_feature_calculation": False,
        "labels_copied_after_feature_validation": True,
        "normalization": "Original first-minute mouth reference only; no cohort-wide scaler fitted.",
        "session_baseline_rule": "Same-session camera observations from [0,60); no assumed alertness.",
        "intervals": "Seconds relative to the session; left closed, right open.",
        "feature_blocks_in_column_order": dict(FEATURE_BLOCKS),
        "sessions": diagnostics,
    })
    print(f"Ready: {len(x_context)} by {x_context.shape[1]} finite features across {len(diagnostics)} sessions.")


if __name__ == "__main__":
    main()
