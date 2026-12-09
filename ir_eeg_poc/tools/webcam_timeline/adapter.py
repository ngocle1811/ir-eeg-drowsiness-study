"""File-only timeline adapter for webcam_pvt_technical_v1 recordings.

All arithmetic uses integer host-clock nanoseconds. No camera, GUI, models or
physiological labels are created. Optional decoding opens a verified local file.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


NS = 1_000_000_000
PERIOD_NS = 200_000_000
TOLERANCE_NS = 200_000_000
MODES = {"camera_check": 120, "practice": 60, "pvt": 600, "behavior_check": 240}
INPUT_SCHEMA = "webcam_pvt_technical_v1"
OUTPUT_SCHEMA = "webcam_analysis_timeline_v1"
INTERRUPTIONS = {"focus_change", "focus_lost", "camera_failure", "application_error"}


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def file_record(path):
    if not path.is_file():
        return {"name": path.name, "exists": False, "sha256": None}
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"name": path.name, "exists": True, "bytes": path.stat().st_size, "sha256": digest}


def read_source(path, issues, *, lines=False, required=True):
    if not path.is_file():
        if required:
            issues.append(f"missing:{path.name}")
        return [] if lines else {}
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        issues.append(f"unreadable:{path.name}")
        return [] if lines else {}
    if not lines:
        try:
            data = json.loads(content, parse_constant=reject_constant)
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            return data
        except (ValueError, TypeError):
            issues.append(f"invalid_json:{path.name}")
            return {}
    rows = []
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=reject_constant)
            if not isinstance(row, dict):
                raise ValueError("Expected JSON object")
            rows.append(row)
        except (ValueError, TypeError):
            issues.append(f"invalid_json:{path.name}:line{line_number}")
    return rows


def relative_matches(row, name, stamp, origin):
    return name not in row or (
        number(row[name]) and abs(row[name] - (stamp - origin) / NS) <= 0.000001
    )


def check_events(rows, origin, issues):
    previous = None
    usable = True
    if not rows:
        issues.append("empty_events")
        return False
    for index, row in enumerate(rows):
        stamp = row.get("monotonic_ns")
        valid = (integer(stamp) and integer(row.get("seq")) and row.get("seq") == index
                 and isinstance(row.get("kind"), str))
        if valid:
            valid = (previous is None or stamp >= previous) and relative_matches(row, "t_s", stamp, origin)
            previous = stamp
        if not valid:
            issues.append(f"event_clock_or_sequence_invalid:row{index}")
            usable = False
    return usable


def check_frames(rows, origin, issues):
    previous = None
    usable = True
    if not rows:
        issues.append("empty_frame_log")
        return False
    for index, row in enumerate(rows):
        start, end = row.get("read_start_ns"), row.get("read_end_ns")
        valid = (row.get("frame_index") == index and integer(row.get("frame_index"))
                 and integer(start) and integer(end) and start <= end)
        if valid:
            valid = ((previous is None or end > previous)
                     and relative_matches(row, "t_read_start_s", start, origin)
                     and relative_matches(row, "t_read_end_s", end, origin))
            previous = end
        if not valid:
            issues.append(f"frame_clock_or_index_invalid:row{index}")
            usable = False
    return usable


def task_interval(meta, events, final, issues):
    mode = meta.get("mode")
    start_kind = "pvt_started" if mode in ("pvt", "practice") else "task_started"
    end_kind = "pvt_ended" if mode in ("pvt", "practice") else "camera_recording_stopped"
    starts = [e for e in events if e.get("kind") == start_kind]
    ends = [e for e in events if e.get("kind") == end_kind]
    start = starts[0].get("monotonic_ns") if len(starts) == 1 else None
    end = ends[0].get("monotonic_ns") if len(ends) == 1 else None
    if mode not in MODES:
        issues.append("unknown_collection_mode")
        return None, None, None
    if not integer(start):
        issues.append("missing_or_ambiguous_task_start")
        start = None
    if not integer(end):
        issues.append("missing_or_ambiguous_task_end")
        end = None
    if start is not None and end is not None and end < start:
        issues.append("task_end_before_start")
        end = None
    duration = MODES[mode]
    if start is not None and end is not None:
        if final.get("status") == "completed" and not duration * NS <= end - start <= (duration + 2) * NS:
            issues.append("completed_task_duration_mismatch")
        end = min(end, start + duration * NS)
    return start, end, duration


def inspect_video(folder, final, captured, events, frame_count, verify, issues):
    names = []
    for entry in [final, captured] + [e for e in events if e.get("kind") == "camera_recording_started"]:
        if "video_file" in entry:
            names.append(entry["video_file"])
    name = names[0] if names else "face.mp4"
    result = {"file": name, "exists": False, "decode_checked": False,
              "decoded_frames": None, "frame_mapping_verified": False,
              "content_sha256": None, "container_fps_used_for_timing": False}
    if (not isinstance(name, str) or Path(name).name != name
            or Path(name).suffix.lower() not in {".mp4", ".avi"}
            or any(other != name for other in names)):
        issues.append("unsafe_or_conflicting_video_file")
        return result
    path = (folder / name).resolve()
    if path.parent != folder or not path.is_file():
        issues.append("video_missing_or_outside_session")
        return result
    result.update(exists=True, bytes=path.stat().st_size)
    if not verify:
        return result
    # A file path, never an integer device id or a remote stream, reaches OpenCV.
    import cv2
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    result["decode_checked"] = True
    decoded = 0
    try:
        if not cap.isOpened():
            issues.append("video_decode_open_failed")
        while cap.isOpened():
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
    finally:
        cap.release()
    result["decoded_frames"] = decoded
    result["content_sha256"] = file_record(path)["sha256"]
    result["frame_mapping_verified"] = decoded == frame_count and decoded > 0
    if not result["frame_mapping_verified"]:
        issues.append("decoded_frame_count_differs_from_log")
    return result


def invalid_intervals(events, start, end, duration):
    if start is None:
        return []
    nominal_end = start + duration * NS
    intervals = []
    for e in events:
        stamp = e.get("monotonic_ns")
        if not integer(stamp) or e.get("kind") not in INTERRUPTIONS or stamp >= nominal_end:
            continue
        # Initial widget focus changes occur before task onset. In-task focus
        # changes have no paired restoration marker in capture schema v1.
        if e["kind"] == "focus_change" and stamp < start:
            continue
        intervals.append({"start_ns": max(stamp, start), "end_ns": nominal_end,
                          "start_s": max(stamp - start, 0) / NS, "end_s": duration,
                          "reason": e["kind"], "event_seq": e.get("seq"),
                          "end_basis": "no_verified_resume_in_capture_v1"})
    if end is not None and end < nominal_end:
        intervals.append({"start_ns": end, "end_ns": nominal_end,
                          "start_s": (end - start) / NS, "end_s": duration,
                          "reason": "task_ended_early", "event_seq": None,
                          "end_basis": "task_end_marker"})
    outcome_trials = {e.get("trial") for e in events
                      if e.get("kind") in {"response", "no_response", "trial_interrupted"}
                      and integer(e.get("trial"))}
    for e in events:
        stamp, trial = e.get("monotonic_ns"), e.get("trial")
        if (e.get("kind") == "stimulus" and integer(stamp) and integer(trial)
                and start <= stamp < nominal_end and trial not in outcome_trials):
            intervals.append({"start_ns": stamp, "end_ns": min(stamp + 10 * NS, nominal_end),
                              "start_s": (stamp - start) / NS,
                              "end_s": min((stamp - start) / NS + 10, duration),
                              "reason": "stimulus_outcome_missing", "event_seq": e.get("seq"),
                              "end_basis": "10_second_capture_timeout_upper_limit"})
    return intervals


def overlap_reasons(intervals, start, end):
    return sorted({i["reason"] for i in intervals if i["start_ns"] < end and i["end_ns"] > start})


def sampling_plan(frames, start, end, duration, integrity, intervals):
    if start is None or duration is None:
        return []
    times = [f["read_end_ns"] for f in frames] if integrity else []
    used = set()
    plan = []
    for offset in range(0, duration * NS, PERIOD_NS):
        target = start + offset
        pos = bisect_right(times, target) - 1
        frame = frames[pos] if pos >= 0 else None
        stamp = frame["read_end_ns"] if frame else None
        delta = stamp - target if stamp is not None else None
        reasons = []
        if not integrity:
            reasons.append("frame_log_untrusted")
        if frame is None:
            reasons.append("no_frame_at_or_before_target")
        elif stamp < start:
            reasons.append("candidate_before_task_start")
        if delta is not None and abs(delta) > TOLERANCE_NS:
            reasons.append("outside_time_tolerance")
        duplicate = frame is not None and frame["frame_index"] in used
        if duplicate:
            reasons.append("frame_already_used")
        if end is None:
            reasons.append("task_end_unknown")
        elif target >= end:
            reasons.append("target_after_observed_task")
        if frame is not None:
            reasons.extend(overlap_reasons(intervals, stamp, target + 1))
        selected = frame is not None and not reasons
        if selected:
            used.add(frame["frame_index"])
        plan.append({"target_task_s": offset / NS, "target_ns": target,
                     "candidate_frame_index": frame["frame_index"] if frame else None,
                     "frame_host_ns": stamp,
                     "frame_task_s": (stamp - start) / NS if stamp is not None else None,
                     "read_duration_ns": stamp - frame["read_start_ns"] if frame else None,
                     "read_interval_exceeds_grid_period":
                         stamp - frame["read_start_ns"] > PERIOD_NS if frame else None,
                     "sensor_exposure_timestamp_known": False,
                     "signed_mismatch_ns": delta,
                     "absolute_mismatch_ns": abs(delta) if delta is not None else None,
                     "within_tolerance": delta is not None and abs(delta) <= TOLERANCE_NS,
                     "reused_frame_candidate": duplicate,
                     "sample_frame_index": frame["frame_index"] if selected else None,
                     "selected": selected, "exclusion_reasons": sorted(set(reasons))})
    return plan


def response_table(events, start, end, intervals):
    stimuli = defaultdict(list)
    responses = Counter()
    conflicts = set()
    for e in events:
        trial = e.get("trial")
        if not integer(trial):
            continue
        if e.get("kind") == "stimulus":
            stimuli[trial].append(e)
        if e.get("kind") == "response":
            responses[trial] += 1
        if e.get("kind") in {"no_response", "trial_interrupted"}:
            conflicts.add(trial)
    result = []
    for e in events:
        if e.get("kind") != "response":
            continue
        trial, onset, response = e.get("trial"), e.get("onset_ns"), e.get("response_ns")
        reasons = []
        times_known = integer(onset) and integer(response)
        elapsed = response - onset if times_known else None
        source_stimuli = stimuli[trial] if integer(trial) else []
        if (len(source_stimuli) != 1 or source_stimuli[0].get("monotonic_ns") != onset):
            reasons.append("stimulus_missing_duplicated_or_mismatched")
        elif ("draw_return_ns" in source_stimuli[0]
              and source_stimuli[0]["draw_return_ns"] != onset):
            reasons.append("stimulus_draw_timestamp_mismatched")
        if not integer(trial) or responses[trial] != 1:
            reasons.append("response_trial_invalid_or_duplicated")
        if integer(trial) and trial in conflicts:
            reasons.append("trial_also_timed_out_or_interrupted")
        if not times_known or response != e.get("monotonic_ns"):
            reasons.append("response_timestamp_invalid")
        if elapsed is not None:
            if elapsed < 100_000_000:
                reasons.append("anticipation_or_negative_rt")
            if elapsed >= 10 * NS:
                reasons.append("response_at_or_after_timeout")
            if not number(e.get("rt_ms")) or abs(e["rt_ms"] - elapsed / 1_000_000) > 0.000001:
                reasons.append("rt_value_does_not_match_clock")
            if start is None or end is None or onset < start or response >= end:
                reasons.append("response_outside_observed_task")
            reasons.extend(overlap_reasons(intervals, onset, response + 1))
        if e.get("valid_rt") is not True or e.get("exclusion_reason"):
            reasons.append("capture_did_not_mark_rt_valid")
        result.append({"event_seq": e.get("seq"), "trial": trial,
                       "onset_ns": onset, "response_ns": response,
                       "onset_task_s": (onset - start) / NS if integer(onset) and start is not None else None,
                       "response_task_s": (response - start) / NS if integer(response) and start is not None else None,
                       "rt_ns": elapsed, "rt_ms": elapsed / 1_000_000 if elapsed is not None else None,
                       "valid_completed_response": not reasons,
                       "exclusion_reasons": sorted(set(reasons))})
    return result


def sampling_coverage(plan, start_s, end_s):
    rows = [p for p in plan if start_s <= p["target_task_s"] < end_s]
    accepted = [p for p in rows if p["selected"] and start_s <= p["frame_task_s"] < end_s]
    expected = int(round((end_s - start_s) * 5))
    return {"start_s": start_s, "end_s": end_s, "expected_grid_points": expected,
            "unique_frames_selected": len(accepted),
            "selected_grid_fraction": len(accepted) / expected,
            "frame_indices": [p["sample_frame_index"] for p in accepted]}


def future_windows(mode, start, end, responses, events, plan, intervals, events_ok, video, frames_ok):
    if mode != "pvt" or start is None:
        return []
    windows = []
    reference = sampling_coverage(plan, 0, 60)
    for cutoff in range(60, 541, 60):
        future_start, future_end = start + (cutoff + 30) * NS, start + (cutoff + 60) * NS
        valid = [r for r in responses if r["valid_completed_response"]
                 and r["onset_ns"] >= future_start and r["response_ns"] < future_end]
        reasons = overlap_reasons(intervals, future_start, future_end)
        complete = end is not None and future_end <= end
        if not complete:
            reasons.append("future_interval_unavailable")
        if not events_ok:
            reasons.append("event_log_untrusted")
        if len(valid) < 3:
            reasons.append("fewer_than_three_valid_completed_responses")
        available = not reasons
        mean = sum(r["rt_ns"] for r in valid) / len(valid) / 1_000_000 if available else None
        # Integer comparison preserves the exact >=450 ms boundary.
        target = int(sum(r["rt_ns"] for r in valid) >= len(valid) * 450_000_000) if available else None
        halves = [sampling_coverage(plan, cutoff - 60, cutoff - 30),
                  sampling_coverage(plan, cutoff - 30, cutoff)]
        history_reasons = overlap_reasons(intervals, start + (cutoff - 60) * NS, start + cutoff * NS)
        history_reasons += overlap_reasons(intervals, start, start + 60 * NS)
        if not frames_ok:
            history_reasons.append("frame_log_untrusted")
        if not video["frame_mapping_verified"]:
            history_reasons.append("video_frame_mapping_unverified")
        if any(part["selected_grid_fraction"] < 0.8 for part in halves + [reference]):
            history_reasons.append("sample_grid_coverage_below_project_80_percent")
        if end is None or start + cutoff * NS > end:
            history_reasons.append("history_interval_unavailable")
        windows.append({"history_start_s": cutoff - 60, "history_end_s": cutoff,
                        "reference_start_s": 0, "reference_end_s": 60,
                        "label_start_s": cutoff + 30, "label_end_s": cutoff + 60,
                        "future_interval_observed": complete,
                        "n_completed_responses": len(valid),
                        "response_event_seqs": [r["event_seq"] for r in valid],
                        "mean_future_rt_ms": mean, "candidate_target_mean_rt_ge450": target,
                        "target_available": available, "target_exclusion_reasons": sorted(set(reasons)),
                        "future_timeout_count": sum(e.get("kind") == "no_response"
                            and integer(e.get("onset_ns")) and future_start <= e["onset_ns"] < future_end
                            for e in events),
                        "history_sampling": halves, "reference_sampling": reference,
                        "history_exclusion_reasons": sorted(set(history_reasons)),
                        "history_frame_plan_ready": not history_reasons,
                        "candidate_pair_ready_for_feature_checks": available and not history_reasons,
                        "requires_face_and_eye_visibility_checks": True,
                        "usable_for_external_validation": False})
    return windows


def build_timeline(session_dir, *, verify_video=False):
    folder = Path(session_dir).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("Đầu vào phải là thư mục phiên đã lưu.")
    issues = []
    meta = read_source(folder / "session.json", issues)
    final = read_source(folder / "session_final.json", issues, required=False)
    captured = read_source(folder / "capture_complete.json", issues, required=False)
    events = read_source(folder / "events.jsonl", issues, lines=True)
    frames = read_source(folder / "frame_times.jsonl", issues, lines=True)
    source_issues = list(issues)
    origin = meta.get("origin_monotonic_ns")
    contract_ok = (meta.get("schema") == INPUT_SCHEMA and integer(origin)
                   and "perf_counter_ns" in str(meta.get("clock", "")))
    if not contract_ok:
        issues.append("capture_clock_contract_unknown")
    # Zero below is only a validation placeholder. It is never emitted as an
    # inferred origin and no mapping is enabled without the real contract.
    events_ok = check_events(events, origin if integer(origin) else 0, issues) and contract_ok
    frames_ok = check_frames(frames, origin if integer(origin) else 0, issues) and contract_ok
    events_ok = events_ok and not any("events.jsonl" in i for i in source_issues)
    frames_ok = frames_ok and not any("frame_times.jsonl" in i for i in source_issues)
    if "event_count" in final and final["event_count"] != len(events):
        issues.append("saved_event_count_differs_from_log")
        events_ok = False
    start, end, duration = task_interval(meta, events, final, issues)
    if not contract_ok:
        start, end = None, None
    if start is not None and start < origin:
        issues.append("task_start_before_recording_origin")
        events_ok = False
    for summary in (final, captured):
        if "frames_logged" in summary and summary["frames_logged"] != len(frames):
            issues.append("saved_frame_count_differs_from_log")
            frames_ok = False
        if summary.get("writer_finalized") is False:
            issues.append("video_writer_not_finalized")
            frames_ok = False
    if not final and not captured:
        issues.append("capture_completion_unknown")
        events_ok = False
    if any(i.startswith("invalid_json:session") or i.startswith("unreadable:session") for i in source_issues):
        events_ok = frames_ok = False
    if "completed_task_duration_mismatch" in issues:
        events_ok = False
    video = inspect_video(folder, final, captured, events, len(frames), verify_video, issues)
    intervals = invalid_intervals(events, start, end, duration)
    plan = sampling_plan(frames, start, end, duration, frames_ok and events_ok, intervals)
    responses = response_table(events, start, end, intervals)
    windows = future_windows(meta.get("mode"), start, end, responses, events, plan,
                             intervals, events_ok, video, frames_ok)
    frame_table = []
    gaps = []
    for i, f in enumerate(frames):
        stamp = f.get("read_end_ns")
        row = dict(f)
        row["task_s"] = (stamp - start) / NS if integer(stamp) and start is not None else None
        frame_table.append(row)
        if i and integer(stamp) and integer(frames[i - 1].get("read_end_ns")):
            previous = frames[i - 1]["read_end_ns"]
            if stamp - previous > PERIOD_NS:
                gaps.append({"after_frame_index": frames[i - 1].get("frame_index"),
                             "before_frame_index": f.get("frame_index"),
                             "start_ns": previous, "end_ns": stamp, "duration_ns": stamp - previous,
                             "reason": "host_frame_gap_over_sampling_period"})
    event_table = []
    for e in events:
        row = dict(e)
        row["task_s"] = ((e["monotonic_ns"] - start) / NS
                         if integer(e.get("monotonic_ns")) and start is not None else None)
        event_table.append(row)
    names = ("session.json", "session_final.json", "capture_complete.json", "events.jsonl", "frame_times.jsonl")
    return {
        "schema": OUTPUT_SCHEMA, "session_directory": str(folder),
        "sources": [file_record(folder / name) for name in names],
        "adapter_sha256": file_record(Path(__file__))["sha256"],
        "mode": meta.get("mode"), "participant_id": meta.get("participant_id"),
        "synthetic": meta.get("synthetic"), "role": "technical_development",
        "capture_status": final.get("status", captured.get("status")),
        "capture_final_metadata_present": bool(final), "task_duration_planned_s": duration,
        "timebase": {"source": "time.perf_counter_ns", "recording_origin_ns": origin,
                     "task_start_ns": start, "pvt_start_s": (start - origin) / NS
                     if start is not None and integer(origin) and meta.get("mode") in ("pvt", "practice") else None,
                     "observed_task_end_ns": end,
                     "task_time_formula": "(source_monotonic_ns - task_start_ns) / 1e9",
                     "frame_stamp_basis": "host_read_end; sensor exposure time unknown",
                     "reaction_stamp_basis": "Tk draw return and host key event; physical latency unknown"},
        "sampling_policy": {"hz": 5, "selection": "latest_read_end_at_or_before_target",
                            "tolerance_ns": TOLERANCE_NS, "duplicate_frames_selected": False,
                            "gap_interpolation": False, "resizing_or_features_performed": False},
        "focus_policy": "In-task focus_change has no verified resume in schema v1; exclude its remaining task interval.",
        "issues": sorted(set(issues)), "events_integrity_ok": events_ok,
        "frames_integrity_ok": frames_ok, "video": video,
        "invalid_intervals": intervals, "frame_gaps": gaps,
        "frames": frame_table, "events": event_table, "sampling_plan": plan,
        "responses": responses, "future_pvt_windows": windows,
        "counts": {"frames_logged": len(frames), "events_logged": len(events),
                   "grid_points": len(plan), "unique_frames_selected": sum(p["selected"] for p in plan),
                   "candidate_targets_available": sum(w["target_available"] for w in windows)},
        "physical_latency_calibrated": False, "image_domain_validated": False,
        "model_scoring_performed": False, "external_validation_eligible": False,
        "target_scope": "Completed future PVT-style mean RT only. KSS and sleep onset are not inferred.",
        "status": "needs_review" if issues else ("file_timeline_verified" if verify_video else "video_decode_pending"),
    }


def save_new_json(path, value):
    """Publish a complete JSON file without replacing an existing artifact."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".timeline_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Dựng trục thời gian từ tệp webcam đã lưu.")
    parser.add_argument("session", type=Path, help="Thư mục phiên chứa session.json và nhật ký.")
    parser.add_argument("--output", required=True, type=Path, help="Tệp JSON mới, không ghi đè.")
    parser.add_argument("--verify-video", action="store_true", help="Giải mã tệp video để đối chiếu số khung.")
    args = parser.parse_args()
    result = build_timeline(args.session, verify_video=args.verify_video)
    save_new_json(args.output, result)
    print(json.dumps({"output": str(args.output.resolve()), "status": result["status"],
                      "counts": result["counts"], "issues": result["issues"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
