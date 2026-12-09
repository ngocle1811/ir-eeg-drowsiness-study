"""Synthetic regressions for saved-file timing. Never start capture_app."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import adapter


NS = adapter.NS
BASE = 8_700_000_000_000
TASK = BASE + 2 * NS


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fixture(folder, *, mode="pvt", end_s=600, frame_seconds=None, response_specs=None,
            additional_events=(), final=True):
    folder.mkdir()
    duration = adapter.MODES[mode]
    meta = {"schema": adapter.INPUT_SCHEMA, "participant_id": "SYNTHETIC",
            "mode": mode, "role": "technical_development", "synthetic": True,
            "origin_monotonic_ns": BASE, "duration_planned_s": duration,
            "clock": "time.perf_counter_ns; host clock, NOT hardware capture/display time"}
    events = []
    def event(kind, stamp, **fields):
        events.append(dict(kind=kind, monotonic_ns=stamp, t_s=(stamp - BASE) / NS, **fields))
    event("session_created", BASE)
    event("camera_recording_started", BASE + NS, video_file="face.mp4")
    event("task_started", TASK, mode=mode)
    if mode in {"pvt", "practice"}:
        event("pvt_started", TASK, duration_s=duration,
              task_variant="red_circle_space_key_unvalidated")
    if response_specs is None:
        response_specs = [(90 * NS, 100_000_000), (91 * NS, 450_000_000), (92 * NS, 800_000_000)]
    for trial, (onset, rt) in enumerate(response_specs, 1):
        event("stimulus", TASK + onset, trial=trial, draw_return_ns=TASK + onset)
        event("response", TASK + onset + rt, trial=trial, onset_ns=TASK + onset,
              response_ns=TASK + onset + rt, rt_ms=rt / 1_000_000,
              valid_rt=100_000_000 <= rt < 10 * NS)
    for kind, offset, fields in additional_events:
        event(kind, TASK + offset, **fields)
    if end_s is not None:
        if mode in {"pvt", "practice"}:
            event("pvt_ended", TASK + round(end_s * NS),
                  reason="duration_complete" if end_s == duration else "stopped_by_user")
        event("camera_recording_stopped", TASK + round(end_s * NS) + 1, frames=0)
    events.sort(key=lambda e: e["monotonic_ns"])
    for i, e in enumerate(events):
        e["seq"] = i
    if frame_seconds is None:
        frame_seconds = [i / 5 for i in range(int((end_s or 0) * 5) + 1)]
    frames = []
    for i, seconds in enumerate(frame_seconds):
        stamp = TASK + round(seconds * NS)
        frames.append(dict(frame_index=i, read_start_ns=stamp - 2_000_000, read_end_ns=stamp,
                           t_read_start_s=(stamp - 2_000_000 - BASE) / NS,
                           t_read_end_s=(stamp - BASE) / NS))
    for e in events:
        if e["kind"] == "camera_recording_stopped":
            e["frames"] = len(frames)
    (folder / "session.json").write_text(encoded(meta), encoding="utf-8")
    (folder / "events.jsonl").write_text("".join(encoded(e) + "\n" for e in events), encoding="utf-8")
    (folder / "frame_times.jsonl").write_text("".join(encoded(f) + "\n" for f in frames), encoding="utf-8")
    (folder / "face.mp4").write_bytes(b"synthetic-placeholder-not-decoded")
    if final:
        summary = {"status": "completed" if end_s == duration else "stopped_by_user",
                   "event_count": len(events), "frames_logged": len(frames),
                   "video_file": "face.mp4", "writer_finalized": True}
        (folder / "session_final.json").write_text(encoded(summary), encoding="utf-8")
    return folder


def change_json(folder, name, transform):
    path = folder / name
    value = json.loads(path.read_text(encoding="utf-8"))
    transform(value)
    path.write_text(encoded(value), encoding="utf-8")


def change_rows(folder, name, transform):
    path = folder / name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    transform(rows)
    path.write_text("".join(encoded(row) + "\n" for row in rows), encoding="utf-8")


def verify():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    with tempfile.TemporaryDirectory(prefix="webcam_timeline_") as temporary:
        root = Path(temporary)
        normal = fixture(root / "normal")
        result = adapter.build_timeline(normal)
        window = result["future_pvt_windows"][0]
        check("rebase_uses_pvt_start_two_seconds_after_recording", result["timebase"]["pvt_start_s"] == 2
              and result["sampling_plan"][0]["target_ns"] == TASK)
        check("exact450ms_is_positive_with_three_responses", window["candidate_target_mean_rt_ge450"] == 1
              and window["mean_future_rt_ms"] == 450 and window["n_completed_responses"] == 3)
        check("cutoffs_match_existing60_to540", [w["history_end_s"] for w in result["future_pvt_windows"]]
              == list(range(60, 541, 60)))
        check("first60_reference_is_inside_pvt", window["reference_end_s"] == 60
              and window["history_start_s"] == 0)
        check("deterministic_repeated_output", encoded(result) == encoded(adapter.build_timeline(normal)))
        check("metadata_only_keeps_video_mapping_pending", not result["video"]["frame_mapping_verified"]
              and result["status"] == "video_decode_pending" and not window["history_frame_plan_ready"])
        check("no_external_or_sleep_claim", not result["external_validation_eligible"]
              and not result["model_scoring_performed"] and not result["physical_latency_calibrated"])

        varying = fixture(root / "varying", end_s=1, response_specs=[],
                          frame_seconds=[0.0, 0.07, 0.13, 0.46, 0.81, 1.0])
        variable = adapter.build_timeline(varying)
        p = variable["sampling_plan"]
        check("variable_fps_maps_actual_host_timestamp", p[1]["sample_frame_index"] == 2
              and p[1]["signed_mismatch_ns"] == -70_000_000)
        check("no_future_frame_used_to_fill_target", p[2]["candidate_frame_index"] == 2
              and not p[2]["within_tolerance"] and p[2]["sample_frame_index"] is None)
        check("unobserved_future_has_no_label", all(w["candidate_target_mean_rt_ge450"] is None
              for w in variable["future_pvt_windows"]))
        check("host_gaps_retained", len(variable["frame_gaps"]) == 2
              and variable["frame_gaps"][0]["duration_ns"] == 330_000_000)
        check("negative_signed_delta_and_absolute_delta_match", all(
            r["signed_mismatch_ns"] <= 0 and r["absolute_mismatch_ns"] == -r["signed_mismatch_ns"]
            for r in p if r["signed_mismatch_ns"] is not None))

        slow = fixture(root / "slow", end_s=1, frame_seconds=[0, .4, .8, 1], response_specs=[])
        slow_plan = adapter.build_timeline(slow)["sampling_plan"]
        check("same_frame_not_counted_twice", slow_plan[1]["within_tolerance"]
              and slow_plan[1]["reused_frame_candidate"] and slow_plan[1]["sample_frame_index"] is None)
        indices = [r["sample_frame_index"] for r in slow_plan if r["selected"]]
        check("all_selected_indices_unique", len(indices) == len(set(indices)))

        boundary = fixture(root / "boundary", response_specs=[
            (90 * NS, 100_000_000), (91 * NS, 450_000_000), (92 * NS, 800_000_000),
            (89_900_000_000, 600_000_000), (119_500_000_000, 500_000_000),
            (93 * NS, 99_999_999), (94 * NS, 10 * NS)])
        limits = adapter.build_timeline(boundary)
        check("rt_and_half_open_future_boundaries", limits["future_pvt_windows"][0]["n_completed_responses"] == 3
              and limits["future_pvt_windows"][0]["mean_future_rt_ms"] == 450)
        timeout_row = next(r for r in limits["responses"] if r["rt_ns"] == 10 * NS)
        check("timeout_response_excluded_even_with_recorded_value", "response_at_or_after_timeout"
              in timeout_row["exclusion_reasons"])
        change_rows(boundary, "events.jsonl", lambda rows: [r.update(valid_rt=True) for r in rows
                    if r.get("kind") == "response" and r.get("rt_ms") == 10000])
        check("legacy_timeout_valid_flag_cannot_override_actual_rt", adapter.build_timeline(boundary)
              ["future_pvt_windows"][0]["n_completed_responses"] == 3)
        incomplete = fixture(root / "incomplete", end_s=150)
        early = adapter.build_timeline(incomplete)
        check("complete_prefix_of_interrupted_session_preserved", early["future_pvt_windows"][0]["target_available"])
        check("partial_future_never_averaged_or_labeled", early["future_pvt_windows"][1]["mean_future_rt_ms"] is None
              and "future_interval_unavailable" in early["future_pvt_windows"][1]["target_exclusion_reasons"])
        noend = fixture(root / "noend", end_s=None, final=False, frame_seconds=[0,.2,.4])
        noend_result = adapter.build_timeline(noend)
        check("unknown_session_end_stays_unknown", noend_result["timebase"]["observed_task_end_ns"] is None
              and not any(w["target_available"] for w in noend_result["future_pvt_windows"]))

        focused = fixture(root / "focused", additional_events=[("focus_change", 91 * NS, {"widget": ".button"})])
        f = adapter.build_timeline(focused)
        check("focus_change_invalidates_unverified_remaining_interval", not f["future_pvt_windows"][0]["target_available"]
              and any(i["reason"] == "focus_change" for i in f["invalid_intervals"])
              and not any(p["selected"] for p in f["sampling_plan"] if p["target_task_s"] >= 91))
        lost = fixture(root / "lost", additional_events=[("focus_lost", 80 * NS, {})])
        check("focus_lost_excludes_crossing_window", not adapter.build_timeline(lost)["future_pvt_windows"][0]["target_available"])
        pre = fixture(root / "prefocus", additional_events=[("focus_change", -NS, {"widget": "."})])
        check("startup_widget_change_before_pvt_not_used_as_resume", adapter.build_timeline(pre)["future_pvt_windows"][0]["target_available"])

        timeout = fixture(root / "timeout", additional_events=[
            ("stimulus", 100 * NS, {"trial": 99, "draw_return_ns": TASK + 100 * NS}),
            ("no_response", 110 * NS, {"trial": 99, "onset_ns": TASK + 100 * NS, "rt_ms": None})])
        tw = adapter.build_timeline(timeout)["future_pvt_windows"][0]
        check("no_response_is_retained_not_converted_to_zero", tw["future_timeout_count"] == 1
              and tw["mean_future_rt_ms"] == 450 and tw["n_completed_responses"] == 3)
        lost_outcome = fixture(root / "lost_outcome", additional_events=[
            ("stimulus", 100 * NS, {"trial": 99, "draw_return_ns": TASK + 100 * NS})])
        lost_window = adapter.build_timeline(lost_outcome)["future_pvt_windows"][0]
        check("stimulus_without_outcome_keeps_affected_target_unknown", not lost_window["target_available"]
              and "stimulus_outcome_missing" in lost_window["target_exclusion_reasons"])
        few = fixture(root / "few", response_specs=[(90 * NS, 200_000_000), (91 * NS, 300_000_000)])
        fw = adapter.build_timeline(few)["future_pvt_windows"][0]
        check("two_responses_produce_no_target_or_mean", fw["candidate_target_mean_rt_ge450"] is None
              and fw["mean_future_rt_ms"] is None)
        for mode in ("practice", "camera_check", "behavior_check"):
            path = fixture(root / mode, mode=mode, end_s=adapter.MODES[mode], response_specs=[])
            check(mode + "_never_exports_pvt_targets", adapter.build_timeline(path)["future_pvt_windows"] == [])
        behavior = adapter.build_timeline(root / "behavior_check")
        check("behavior_240seconds_maps_1200_past_only_samples",
              behavior["task_duration_planned_s"] == 240 and
              len(behavior["sampling_plan"]) == 1200 and
              all(p["selected"] and p["frame_host_ns"] <= p["target_ns"] for p in behavior["sampling_plan"]))
        check("behavior_does_not_invent_reaction_or_pvt_origin",
              behavior["responses"] == [] and behavior["timebase"]["pvt_start_s"] is None)
        behavior_partial = fixture(root / "behavior_partial", mode="behavior_check", end_s=12,
                                   response_specs=[], additional_events=[("focus_lost", 12 * NS, {})])
        partial_behavior = adapter.build_timeline(behavior_partial)
        check("interrupted_behavior_keeps_missing_remainder_unknown",
              partial_behavior["future_pvt_windows"] == [] and
              not any(p["selected"] for p in partial_behavior["sampling_plan"] if p["target_task_s"] >= 12) and
              any(i["reason"] == "focus_lost" for i in partial_behavior["invalid_intervals"]))
        missing = fixture(root / "empty", frame_seconds=[], response_specs=[])
        (missing / "events.jsonl").write_text("", encoding="utf-8")
        empties = adapter.build_timeline(missing)
        check("empty_logs_report_unknown_without_crash", not empties["events_integrity_ok"]
              and not empties["frames_integrity_ok"] and empties["sampling_plan"] == [])
        partial = fixture(root / "truncated")
        with (partial / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write('{"seq":')
        check("truncated_log_never_supplies_targets", not any(w["target_available"]
              for w in adapter.build_timeline(partial)["future_pvt_windows"]))
        conflict = fixture(root / "clock_conflict")
        change_rows(conflict, "frame_times.jsonl", lambda rows: rows[0].update(t_read_end_s=777))
        check("contradictory_clock_fields_disable_sampling", not any(p["selected"]
              for p in adapter.build_timeline(conflict)["sampling_plan"]))
        unknown = fixture(root / "unknown_origin")
        change_json(unknown, "session.json", lambda row: row.pop("origin_monotonic_ns"))
        check("missing_origin_never_falls_back_to_fps", adapter.build_timeline(unknown)["timebase"]["task_start_ns"] is None)
        duplicate = fixture(root / "duplicate_response")
        def duplicate_response(rows):
            row = copy.deepcopy(next(r for r in rows if r["kind"] == "response"))
            rows.append(row)
            rows.sort(key=lambda r: r["monotonic_ns"])
            for i, r in enumerate(rows):
                r["seq"] = i
        change_rows(duplicate, "events.jsonl", duplicate_response)
        n_events = len((duplicate / "events.jsonl").read_text("utf-8").splitlines())
        change_json(duplicate, "session_final.json", lambda row: row.update(event_count=n_events))
        check("duplicate_trial_not_counted_as_extra_response", not adapter.build_timeline(duplicate)["future_pvt_windows"][0]["target_available"])

        import cv2
        import numpy as np
        video_dir = fixture(root / "video", mode="camera_check", end_s=1,
                            frame_seconds=[0, .1, .2, .35], response_specs=[])
        video_file = video_dir / "face.mp4"
        writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        if not writer.isOpened():
            raise RuntimeError("Synthetic MP4 encoder unavailable")
        for i in range(4):
            writer.write(np.full((48, 64, 3), i * 60, dtype=np.uint8))
        writer.release()
        original_capture = cv2.VideoCapture
        file_calls = []
        def file_only(source, *args):
            if not isinstance(source, str) or not Path(source).is_file():
                raise AssertionError("Non-file input reached VideoCapture")
            file_calls.append(source)
            return original_capture(source, *args)
        with patch.object(cv2, "VideoCapture", file_only):
            verified = adapter.build_timeline(video_dir, verify_video=True)
        check("decode_opens_saved_file_only", len(file_calls) == 1 and verified["video"]["decoded_frames"] == 4)
        check("container30fps_cannot_replace_variable_host_timeline", verified["frames"][3]["task_s"] == .35
              and verified["video"]["frame_mapping_verified"])
        bad_video = fixture(root / "bad_video", mode="camera_check", end_s=1, response_specs=[])
        (bad_video / "face.mp4").write_bytes(video_file.read_bytes())
        check("video_sidecar_count_mismatch_is_flagged", "decoded_frame_count_differs_from_log"
              in adapter.build_timeline(bad_video, verify_video=True)["issues"])
        unsafe = fixture(root / "unsafe_video")
        change_json(unsafe, "session_final.json", lambda row: row.update(video_file="../outside.mp4"))
        with patch.object(cv2, "VideoCapture", side_effect=AssertionError("Unexpected capture")):
            check("unsafe_video_path_rejected_before_decoder", "unsafe_or_conflicting_video_file"
                  in adapter.build_timeline(unsafe, verify_video=True)["issues"])
        output = root / "cli.json"
        completed = subprocess.run([sys.executable, "-B", str(Path(adapter.__file__)), str(varying),
                                    "--output", str(output)], text=True, capture_output=True, check=True)
        check("normal_cli_writes_deterministic_json", json.loads(output.read_text("utf-8"))["schema"] == adapter.OUTPUT_SCHEMA
              and json.loads(completed.stdout)["output"] == str(output))
        original_bytes = output.read_bytes()
        try:
            adapter.save_new_json(output, {"replace": True})
            refused = False
        except FileExistsError:
            refused = True
        check("existing_output_is_never_overwritten", refused and output.read_bytes() == original_bytes)
    return {"status": "pass", "check_count": len(checks), "checks": checks,
            "synthetic_only": True, "camera_opened": False, "model_scoring_performed": False,
            "human_sessions_processed": 0, "adapter_sha256": adapter.file_record(Path(adapter.__file__))["sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        adapter.save_new_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
