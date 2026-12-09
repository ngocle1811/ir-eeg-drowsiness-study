"""Rebuild camera features at three cutoffs paired to one historical PVT target."""

import hashlib
import json
import os
from pathlib import Path
from runpy import run_path
import sys

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
RUN01 = OUTPUTS / "brow_mouth_eye_forecast_20261206_run01"
RUN02 = OUTPUTS / "recall_ba_20261206_run02"
HORIZONS = (0, 10, 30)
THIRTY = HORIZONS.index(30)
IDENTITY = ("sample_ids", "y", "subjects", "keys", "t")
COVERAGE_NAMES = ("camera_first_half", "camera_second_half", "eye_first_half", "eye_second_half")
FEATURES = HERE / "features.npz"
FEATURE_METADATA = HERE / "feature_metadata.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_write(path, writer):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as stream:
            writer(stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_npz(path, arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), f"Array keys changed when saving {path.name}.")
        for name, values in arrays.items():
            np.testing.assert_array_equal(saved[name], values, err_msg=f"{path.name}: {name}")
    return sha256(path)


def make_features(context, old, manifest, trace_sources, expected_hashes):
    old_data = context["load_arrays"](
        RUN01 / "dataset.npz", ("X1", "feature_names", *context["METADATA"])
    )
    sessions = context["validate_cohort"](old_data, old["NAMES"])
    cached = context["load_arrays"](
        RUN02 / "context_dataset.npz", ("Xbase", "Xcontext40", "context_feature_names", *context["METADATA"])
    )
    for k in context["METADATA"]:
        np.testing.assert_array_equal(cached[k], old_data[k], err_msg=k)

    old_t = old_data["t"]
    n = len(old_t)
    predictions_at = old_t[None, :] + 30 - np.array(HORIZONS)[:, None]
    np.testing.assert_array_equal([row["label_start"] for row in manifest], old_t + 30)
    np.testing.assert_array_equal([row["label_end"] for row in manifest], old_t + 60)
    x = np.full((len(HORIZONS), n, 40), np.nan, dtype=np.float32)
    cover = np.full((len(HORIZONS), n, len(COVERAGE_NAMES)), np.nan)
    passed = np.zeros((len(HORIZONS), n), dtype=bool)
    summarize, coverage = old["summaries"], old["coverage"]
    baseline_end = context["BASELINE_END"]
    source_hashes, diagnostics, exclusions = {}, {}, []

    for session in sessions.tolist():
        idx = np.flatnonzero(old_data["keys"] == session)
        first = idx[old_t[idx] == baseline_end]
        require(len(first) == 1, f"Missing or repeated session baseline for {session}.")
        first = first[0]
        face_path = trace_sources / f"{session}.npz"
        eye_path = RUN01 / "eye_cache" / f"{session}.npz"
        for path in (face_path, eye_path):
            original = expected_hashes.get(str(path))
            source_hashes[str(path)] = context["verify_source"](old["sha"], path, original)
        raw_face = context["load_source"](face_path, context["FACE_INPUTS"])
        raw_eye = context["load_source"](eye_path, context["EYE_INPUTS"])
        face, eye = old["face_series"](raw_face), old["eye_series"](raw_eye)
        mouth_base, mouth_mask = context["mouth_baseline"](face, session)
        first_minute = context["checked_summary"](
            summarize, face, eye, 0, baseline_end, mouth_base, session
        ).astype(np.float32)
        np.testing.assert_array_equal(first_minute, old_data["X1"][first], err_msg=session)
        require(float(face["t"][mouth_mask].max()) < predictions_at[:, idx].min(),
                f"Session mouth baseline crosses cutoff for {session}.")
        replays = {}
        for h_idx, horizon in enumerate(HORIZONS):
            for i in idx:
                cutoff = int(predictions_at[h_idx, i])
                tag = f"{old_data['sample_ids'][i]} H{horizon}"
                require(cutoff >= baseline_end and cutoff <= old_t[i] + 30, f"Invalid cutoff: {tag}")
                a, b = cutoff - 60, cutoff - 30
                cover[h_idx, i] = [
                    coverage(stream["t"], stream["valid"], left, right, cap)
                    for stream, cap in ((face, 0.1), (eye, 0.25))
                    for left, right in ((a, b), (b, cutoff))
                ]
                failures = [
                    name for name, rate in zip(COVERAGE_NAMES, cover[h_idx, i], strict=True) if rate < 0.8
                ]
                if horizon == 30:
                    recorded = [manifest[i][f"{kind}_coverage_{left}_{right}"]
                                for kind in ("camera", "eye") for left, right in ((a, b), (b, cutoff))]
                    np.testing.assert_array_equal(cover[h_idx, i], recorded, err_msg=tag)
                if not failures:
                    absolute = summarize(face, eye, a, cutoff, mouth_base).astype(np.float32)
                    if np.isfinite(absolute).all():
                        try:
                            x[h_idx, i] = context["context_row"](
                                summarize, face, eye, cutoff, mouth_base, absolute, first_minute, tag
                            )
                        except ValueError:
                            failures.append("unavailable_context_summary")
                    else:
                        failures.append("unavailable_absolute_summary")
                if failures:
                    exclusions.append({"sample_id": str(old_data["sample_ids"][i]), "horizon_s": horizon,
                                       "subject": int(old_data["subjects"][i]), "cutoff_s": cutoff,
                                       "coverage": dict(zip(COVERAGE_NAMES, cover[h_idx, i].tolist(), strict=True)),
                                       "reasons": failures})
                    continue
                require(np.isfinite(x[h_idx, i]).all(), f"Nonfinite filled features: {tag}")
                passed[h_idx, i] = True

            eligible = idx[passed[h_idx, idx]]
            if len(eligible):
                times = predictions_at[h_idx, eligible]
                replay_rows = sorted({int(eligible[0]), int(eligible[np.abs(times - 300).argmin()]),
                                      int(eligible[-1])})
            else:
                replay_rows = []
            for i in replay_rows:
                context["verify_replay"](old, raw_face, raw_eye, face, eye, int(predictions_at[h_idx, i]),
                                         x[h_idx, i], session)
            replays[str(horizon)] = [int(predictions_at[h_idx, i]) for i in replay_rows]
        diagnostics[session] = {
            "n_rows": len(idx), "baseline_sample_id": str(old_data["sample_ids"][first]),
            "last_face_baseline_observation_s": float(face["t"][face["t"] < baseline_end].max()),
            "last_eye_baseline_observation_s": float(eye["t"][eye["t"] < baseline_end].max()),
            "past_only_raw_prefix_replay_cutoffs_s": replays,
        }

    require(passed[THIRTY].all() and np.isfinite(cover).all(), "Historical features or coverage incomplete.")
    np.testing.assert_array_equal(np.isfinite(x).all(axis=2), passed)
    np.testing.assert_array_equal(x[THIRTY, :, :10], old_data["X1"])
    np.testing.assert_array_equal(x[THIRTY, :, :10], cached["Xbase"])
    np.testing.assert_array_equal(x[THIRTY], cached["Xcontext40"])
    require(x[THIRTY].tobytes() == cached["Xcontext40"].tobytes(), "Historical context is not byte-identical.")
    feature_names = np.asarray([
        f"{prefix}__{name}" for prefix, _ in context["FEATURE_BLOCKS"] for name in old_data["feature_names"]
    ])
    np.testing.assert_array_equal(feature_names, cached["context_feature_names"])

    # Attach the frozen labels only after generating and checking the camera features.
    y = context["load_arrays"](RUN01 / "dataset.npz", ("y",))["y"]
    cached_y = context["load_arrays"](RUN02 / "context_dataset.npz", ("y",))["y"]
    np.testing.assert_array_equal(y, cached_y)
    for field, column in zip(IDENTITY, ("sample_id", "y", "subject", "key", "t"), strict=True):
        np.testing.assert_array_equal(y if field == "y" else old_data[field], [row[column] for row in manifest])
    rt_s = np.array([row["mean_future_rt_s"] for row in manifest])
    require(np.isfinite(rt_s).all() and (rt_s > 0).all() and int(y.sum()) == 51, "Invalid original endpoint.")
    np.testing.assert_array_equal(rt_s >= 0.45, y)
    common = passed.all(axis=0)
    arrays = {
        **{name: cached[name] for name in context["METADATA"]}, "y": cached_y,
        "horizons_s": np.array(HORIZONS), "prediction_t": predictions_at, "input_start": predictions_at - 60,
        "label_start": old_t + 30, "label_end": old_t + 60, "mean_future_rt_ms": rt_s * 1000,
        "Xcontext40": x, "Xbase": x[:, :, :10], "context_feature_names": feature_names,
        "coverage": cover, "coverage_names": np.array(COVERAGE_NAMES), "eligible": passed, "common_mask": common,
    }
    return arrays, source_hashes, diagnostics, exclusions


def main():
    require(not FEATURES.exists() and not FEATURE_METADATA.exists(), "Existing feature artifacts; inspect first.")
    context_file = RUN02 / "code" / "build_context_features.py"
    old_file = RUN01 / "code" / "build_dataset.py"
    manifest_file = RUN01 / "sample_manifest.json"
    sources_file = RUN01 / "dataset_sources.json"
    checks_file = RUN02 / "feature_checks.json"
    signature_file = RUN01 / "dataset_signature.json"
    checked = read_json(checks_file)
    expected_hashes = read_json(sources_file)
    inputs = (Path(__file__).resolve(), context_file, old_file, manifest_file, sources_file,
              checks_file, signature_file, RUN01 / "dataset.npz", RUN02 / "context_dataset.npz")
    fixed_hashes = {str(path): sha256(path) for path in inputs}
    checks = ((context_file, checked["builder_sha256"]),
              (RUN02 / "context_dataset.npz", checked["dataset_sha256"]),
              (RUN01 / "dataset.npz", read_json(signature_file)["dataset_sha256"]),
              (old_file, expected_hashes[str(old_file)]))
    for path, expected in checks:
        require(fixed_hashes[str(path)] == expected, f"Historical hash mismatch for {path}.")
    context, old = run_path(str(context_file)), run_path(str(old_file))
    traces = old["V2"] / "p1_fullface" / "traces"
    manifest = read_json(manifest_file)
    arrays, source_hashes, diagnostics, exclusions = make_features(context, old, manifest, traces, expected_hashes)
    hashes = {**fixed_hashes, **source_hashes}
    for filename, digest in hashes.items():
        require(sha256(Path(filename)) == digest, f"Source changed during feature build: {filename}.")
    common, y = arrays["common_mask"], arrays["y"]
    eligible = {str(h): int(arrays["eligible"][i].sum()) for i, h in enumerate(HORIZONS)}
    report = {
        "status": "complete", "horizons_s": list(HORIZONS),
        "prediction_t": "old_t + 30 - H", "frozen_label": "[old_t+30,old_t+60), mean future PVT RT >= 450 ms",
        "window": "[prediction_t-60,prediction_t); session baseline [0,60)",
        "coverage_rule": "Camera and eye coverage each >= 0.80 in each 30-second half of input; original support caps.",
        "coverage_columns": list(COVERAGE_NAMES), "eligible_by_horizon": eligible,
        "common_cohort": {"n": int(common.sum()), "positive": int(y[common].sum()),
                          "negative": int((y[common] == 0).sum()),
                          "subjects": np.unique(arrays["subjects"][common]).tolist()},
        "excluded_from_common": arrays["sample_ids"][~common].tolist(), "exclusions": exclusions,
        "h30_context_exact_float32_rows": len(y), "h30_coverage_exact_manifest_rows": len(y),
        "h30_context_byte_identical": True, "past_only_raw_prefix_replay_rows": sum(
            len(rows) for session in diagnostics.values() for rows in session["past_only_raw_prefix_replay_cutoffs_s"].values()
        ),
        "session_diagnostics": diagnostics, "original_labels_and_order_verified": True,
        "trace_and_input_sha256": hashes,
    }
    report["features_sha256"] = save_npz(FEATURES, arrays)
    atomic_write(FEATURE_METADATA, lambda stream: stream.write(json_bytes(report)))
    print(f"Eligible: {eligible}; common: {report['common_cohort']}; H30 exact: {len(y)} rows.", flush=True)
    print(f"Past-only raw prefix replays: {report['past_only_raw_prefix_replay_rows']}.", flush=True)


if __name__ == "__main__":
    main()
