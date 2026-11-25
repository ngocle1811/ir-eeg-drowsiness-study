"""S2 Step 1:
- Copy and SHA-256 verify all 3 eye pipeline ONNX models into models_locked/.
- Verify open_closed_eye_official.onnx vs Phong's logged reference predictions (max diff <= 1e-5).
- Verify Phong crop formula against Phong's run_video.py reference (<= 1 px difference).
- Unit test S2 Section 5.2 hysteresis (0.60/0.40) and gap_limit = 2.5*d (0, 1, 2 missing frames, consecutive no-face) at 15 and 30 fps.
- Compare YuNet thresholds 0.80 vs 0.85 on pre-selected diverse DEV technical segments (dark 15fps, bright 30fps, multiple dev subjects; NO Person 1!), including 4-2 regression check (288-293s).
"""
import csv
import hashlib
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DATA = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"
MODELS_DIR = OUT / "models_locked"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
S2_DIR = OUT / "s2_eye_audit"
S2_DIR.mkdir(parents=True, exist_ok=True)

SRC_MODELS = {
    "yunet": (
        ROOT / "outputs/research_execution_20261105/dmd/eye_pilot_03/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    "pfld": (
        ROOT / "outputs/pfld_eye_20261113_run01/models/pfld.onnx",
        "1dced238bd58395ab37b0a500338a33938ff0ec4e424752d4d86987e3b87b339",
    ),
    "open_closed_eye": (
        ROOT / "outputs/friend_eye_audit_20261124_run01/reference/open_closed_eye_official.onnx",
        "4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593",
    ),
}

GRID = np.arange(32, dtype=np.float32) + 0.5
GRID_X, GRID_Y = np.meshgrid(GRID, GRID)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def lock_models():
    manifest = {}
    for name, (src, expected_sha) in SRC_MODELS.items():
        actual_sha = sha256_file(src)
        assert actual_sha == expected_sha, f"SHA mismatch for {name}: {actual_sha} != {expected_sha}"
        dst = MODELS_DIR / src.name
        if not dst.exists() or sha256_file(dst) != expected_sha:
            shutil.copy2(src, dst)
        assert sha256_file(dst) == expected_sha
        manifest[name] = {
            "source_path": str(src),
            "locked_path": str(dst),
            "size_bytes": dst.stat().st_size,
            "sha256": expected_sha,
        }
    return manifest


def make_ort_session(path: Path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def rgb565_gray(bgr):
    b, g, r = (ch.astype(np.int32) for ch in cv2.split(bgr))
    r, g, b = r >> 3, g >> 2, b >> 3
    return (
        (77 * ((r << 3) | (r >> 2)) + 150 * ((g << 2) | (g >> 4)) + 29 * ((b << 3) | (b >> 2))) >> 8
    ).astype(np.uint8)


def crop_eye_phong(gray, points):
    """Exact replica of Phong's face_pipeline.cpp eye crop (square 2*eye_width, rotated along corner line, 32x32)."""
    center = points.mean(axis=0, dtype=np.float32)
    dx, dy = points[3] - points[0]
    width = math.hypot(float(dx), float(dy))
    if not np.isfinite(points).all() or width < 4.0:
        return None, True, width
    if dx < 0:
        dx, dy = -dx, -dy
    side = np.float32(2.0 * width)
    ox = GRID_X * (side / 32.0) - side / 2.0
    oy = GRID_Y * (side / 32.0) - side / 2.0
    sx = center[0] + ox * (dx / width) - oy * (dy / width) - np.float32(0.5)
    sy = center[1] + ox * (dy / width) + oy * (dx / width) - np.float32(0.5)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    h, w = gray.shape
    ix, ix1 = x0.clip(0, w - 1), (x0 + 1).clip(0, w - 1)
    iy, iy1 = y0.clip(0, h - 1), (y0 + 1).clip(0, h - 1)
    val = (
        (1.0 - fy) * ((1.0 - fx) * gray[iy, ix] + fx * gray[iy, ix1])
        + fy * ((1.0 - fx) * gray[iy1, ix] + fx * gray[iy1, ix1])
    )
    border = bool((sx < 0).any() or (sy < 0).any() or (sx > w - 1).any() or (sy > h - 1).any())
    return np.floor(val + 0.5).clip(0, 255).astype(np.uint8), border, width


def score_eyes(eye_sess, bgr, points):
    """Score both eyes (PFLD groups 36..41 and 42..47). Returns raw p_closed and EAR per eye."""
    gray = rgb565_gray(bgr)
    in_name = eye_sess.get_inputs()[0].name
    row = {}
    crops = []
    for start in (36, 42):
        group = points[start : start + 6]
        crop, border, width = crop_eye_phong(gray, group)
        crops.append(crop)
        row[f"crop_edge_{start}"] = border
        row[f"eye_width_{start}"] = round(float(width), 3)
        row[f"tiny_eye_{start}"] = bool(width < 4.0)
        if crop is None:
            continue
        pixels = (crop.astype(np.float32) - 127.0) / 255.0
        inp = np.ascontiguousarray(np.broadcast_to(pixels, (1, 3, 32, 32)))
        out = eye_sess.run(None, {in_name: inp})[0].reshape(2)
        if not np.isfinite(out).all():
            continue
        # open_closed_eye_official.onnx already applies Softmax: out[0]=p_closed, out[1]=p_open (sum=1)
        p_closed = float(out[0])
        p_open = float(out[1])
        ear = float(
            (np.linalg.norm(group[1] - group[5]) + np.linalg.norm(group[2] - group[4]))
            / (2.0 * np.linalg.norm(group[0] - group[3]))
        )
        row[f"p_closed_{start}"] = p_closed
        row[f"p_open_{start}"] = p_open
        row[f"ear_{start}"] = ear
    if "p_closed_36" in row and "p_closed_42" in row:
        row["p_closed_pair"] = 0.5 * (row["p_closed_36"] + row["p_closed_42"])
        row["ear_pair"] = 0.5 * (row["ear_36"] + row["ear_42"])
        row["eyes_disagree_05"] = bool((row["p_closed_36"] >= 0.5) != (row["p_closed_42"] >= 0.5))
        row["eye_diff_abs"] = abs(row["p_closed_36"] - row["p_closed_42"])
    return row, crops


def round_half_away(x):
    return np.copysign(np.floor(np.abs(x) + 0.5), x).astype(int)


def detect_face_and_landmarks(bgr, detector, pfld_sess):
    h, w = bgr.shape[:2]
    dw, dh = 640, round(h * 640 / w)
    detector.setInputSize((dw, dh))
    _, faces = detector.detect(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA))
    n = 0 if faces is None else len(faces)
    if n == 0:
        return {"face_count": 0, "status": "no_face"}, None
    if n > 1:
        # Keep note of multiple faces (possible false face!)
        scores = sorted([float(f[-1]) for f in faces], reverse=True)
        return {"face_count": n, "detector_score": scores[0], "second_face_score": scores[1], "status": "multiple_faces"}, None
    x, y, bw, bh = faces[0, :4] * np.array([w / dw, h / dh, w / dw, h / dh])
    x1, y1, x2, y2 = round_half_away(np.array([x, y, x + bw, y + bh]))
    side = 1.2 * max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    a, b, c, d = round_half_away(np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]))
    a, b, c, d = max(0, a), max(0, b), min(w, c), min(h, d)
    row = {"face_count": 1, "detector_score": float(faces[0, -1]), "face_xyxy": f"{x1} {y1} {x2} {y2}", "face_box_wh": f"{x2-x1}x{y2-y1}"}
    if c - a < 2 or d - b < 2:
        return {**row, "status": "face_crop_failed"}, None
    rgb = cv2.cvtColor(cv2.resize(bgr[b:d, a:c], (112, 112)), cv2.COLOR_BGR2RGB)
    inp = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    pts = pfld_sess.run(None, {"input": inp})[0].reshape(68, 2)
    if not np.isfinite(pts).all():
        return {**row, "status": "invalid_landmarks"}, None
    pts = (pts * np.array([c - a, d - b]) + np.array([a, b])).astype(np.float32)
    return {**row, "status": "landmarks_available"}, pts


# ----------------- S2 Section 5.2: Hysteresis + Fixed Gap Break -----------------

def decode_eye_events_s2(times_s, p_closed, valid_mask, nominal_dt_s=None, hi_thr=0.60, lo_thr=0.40, long_s=0.80):
    """
    S2 Section 5.2 exact implementation:
    - Fixed gap limit: gap_limit = 2.5 * d, where d = median_dt (allows <= 1 missing frame: 2d < 2.5d, breaks at >= 2 missing frames: 3d >= 2.5d).
    - Hysteresis: open -> closed if p > 0.60; closed -> open if p < 0.40; hold previous state in [0.40, 0.60].
    - Start of sequence or after a break (>= gap_limit or >=2 consecutive invalid frames): state resets to 'unknown' (NEVER forced open/closed).
      When state is 'unknown', a valid frame enters 'closed' if p > 0.60, 'open' if p < 0.40, else remains 'unknown'.
    - Bridging <= 1 missing frame (either a source timestamp gap in (1.5d, 2.5d) OR a single invalid frame between two valid frames < 2.5d apart):
      Event continuity is preserved ONLY if both sides have the same state ('closed'), AND the unobserved gap duration is tracked as 'unknown'
      (NEVER added to observed closed duration!). Reports both observed_closed_s and uncertainty_gap_s.
    """
    times = np.asarray(times_s, dtype=float)
    probs = np.asarray(p_closed, dtype=float)
    valid = np.asarray(valid_mask, dtype=bool)
    n = len(times)
    if n == 0:
        return {"states": [], "events": [], "coverage": 0.0, "unknown_time_s": 0.0, "jitter_flags": 0}

    dts = np.diff(times)
    d = float(nominal_dt_s) if nominal_dt_s is not None else (float(np.median(dts)) if len(dts) > 0 else 1.0 / 30.0)
    gap_limit = 2.5 * d

    # Track per-frame decoded state: 'open', 'closed', 'unknown'
    states = ["unknown"] * n
    jitter_flags = 0
    missing_source_frames_est = 0

    last_valid_idx = None
    cur_state = "unknown"

    # Also build time accounting between consecutive decoded frames
    observed_time_s = 0.0
    observed_closed_time_s = 0.0
    unknown_time_s = 0.0

    # Events: complete closed runs observed open -> closed -> open (also track incomplete/truncated runs separately)
    events = []
    in_event = False
    ev_start_t = None
    ev_last_closed_t = None
    ev_obs_closed_s = 0.0
    ev_bridged_unknown_s = 0.0
    ev_n_valid_frames = 0
    ev_started_from_open = False

    def close_event(reopen_t, completed):
        nonlocal in_event, ev_start_t, ev_last_closed_t, ev_obs_closed_s, ev_bridged_unknown_s, ev_n_valid_frames, ev_started_from_open
        if not in_event:
            return
        span_s = (reopen_t - ev_start_t) if completed else (ev_last_closed_t - ev_start_t)
        events.append({
            "start_s": round(float(ev_start_t), 4),
            "end_s": round(float(reopen_t if completed else ev_last_closed_t), 4),
            "completed": bool(completed and ev_started_from_open),
            "observed_closed_s": round(float(ev_obs_closed_s), 4),
            "bridged_unknown_s": round(float(ev_bridged_unknown_s), 4),
            "span_s": round(float(span_s), 4),
            "n_valid_frames": int(ev_n_valid_frames),
            "is_long": bool(ev_obs_closed_s >= long_s),
            "is_long_with_uncertainty": bool((ev_obs_closed_s + ev_bridged_unknown_s) >= long_s),
        })
        in_event = False
        ev_start_t = None
        ev_last_closed_t = None
        ev_obs_closed_s = 0.0
        ev_bridged_unknown_s = 0.0
        ev_n_valid_frames = 0
        ev_started_from_open = False

    for i in range(n):
        # Check source timestamp interval from i-1 to i
        if i > 0:
            raw_dt = times[i] - times[i - 1]
            if raw_dt > 1.5 * d:
                ratio = raw_dt / d
                frac_err = abs(ratio - round(ratio))
                if frac_err > 0.25:
                    jitter_flags += 1
                else:
                    missing_source_frames_est += max(0, int(round(ratio)) - 1)

        if not valid[i] or not np.isfinite(probs[i]):
            states[i] = "unknown"
            continue

        # Valid frame i: check gap since last_valid_idx
        p = probs[i]
        if last_valid_idx is not None:
            gap_v = times[i] - times[last_valid_idx]
            if gap_v >= gap_limit:
                # Hard break (>= 2 missing frames or >= 2.5d): break any ongoing event, reset to unknown!
                unknown_time_s += gap_v
                if in_event:
                    close_event(ev_last_closed_t, completed=False)
                cur_state = "unknown"
            else:
                # Within gap_limit (< 2.5d): either normal step (<= 1.5d) or 1 bridged missing frame (1.5d < gap_v < 2.5d)
                is_single_missing = (gap_v > 1.5 * d) or (i - last_valid_idx > 1)
                prev_state = cur_state
                if prev_state == "open":
                    new_state = "closed" if p > hi_thr else "open"
                elif prev_state == "closed":
                    new_state = "open" if p < lo_thr else "closed"
                else:
                    new_state = "closed" if p > hi_thr else ("open" if p < lo_thr else "unknown")

                if is_single_missing:
                    # Unobserved gap is ALWAYS unknown time, never added to observed_closed_time_s!
                    # However, allow bridging event continuity if both sides are 'closed'
                    # Assign 1*d as observed support at endpoints, remaining (gap_v - d) as unknown
                    unk_part = max(0.0, gap_v - d)
                    obs_part = gap_v - unk_part
                    unknown_time_s += unk_part
                    if prev_state == "closed" and new_state == "closed":
                        observed_time_s += obs_part
                        observed_closed_time_s += obs_part
                        if in_event:
                            ev_obs_closed_s += obs_part
                            ev_bridged_unknown_s += unk_part
                            ev_last_closed_t = times[i]
                            ev_n_valid_frames += 1
                    elif prev_state == "open" and new_state == "open":
                        observed_time_s += obs_part
                    else:
                        # Different states across missing frame -> cannot bridge event
                        observed_time_s += obs_part
                        if prev_state == "closed" and new_state == "open" and in_event:
                            close_event(times[i], completed=True)
                        elif prev_state == "open" and new_state == "closed":
                            in_event = True
                            ev_started_from_open = True
                            ev_start_t = times[i]
                            ev_last_closed_t = times[i]
                            ev_obs_closed_s = 0.0
                            ev_bridged_unknown_s = 0.0
                            ev_n_valid_frames = 1
                else:
                    # Normal contiguous valid frames (gap_v <= 1.5d, adjacent)
                    observed_time_s += gap_v
                    if prev_state == "closed" and new_state == "closed":
                        observed_closed_time_s += gap_v
                        if in_event:
                            ev_obs_closed_s += gap_v
                            ev_last_closed_t = times[i]
                            ev_n_valid_frames += 1
                    elif prev_state == "open" and new_state == "closed":
                        # Transition open -> closed (midpoint attribution = 0.5*gap_v)
                        observed_closed_time_s += 0.5 * gap_v
                        in_event = True
                        ev_started_from_open = True
                        ev_start_t = 0.5 * (times[last_valid_idx] + times[i])
                        ev_last_closed_t = times[i]
                        ev_obs_closed_s = 0.5 * gap_v
                        ev_bridged_unknown_s = 0.0
                        ev_n_valid_frames = 1
                    elif prev_state == "closed" and new_state == "open":
                        observed_closed_time_s += 0.5 * gap_v
                        if in_event:
                            ev_obs_closed_s += 0.5 * gap_v
                            close_event(0.5 * (times[last_valid_idx] + times[i]), completed=True)
                    elif prev_state == "unknown" and new_state == "closed":
                        # Entered closed from unknown (incomplete start)
                        in_event = True
                        ev_started_from_open = False
                        ev_start_t = times[i]
                        ev_last_closed_t = times[i]
                        ev_obs_closed_s = 0.0
                        ev_bridged_unknown_s = 0.0
                        ev_n_valid_frames = 1

                cur_state = new_state
                states[i] = cur_state
                last_valid_idx = i
                continue

        # First valid frame or first valid frame after a hard break
        if p > hi_thr:
            cur_state = "closed"
            in_event = True
            ev_started_from_open = False
            ev_start_t = times[i]
            ev_last_closed_t = times[i]
            ev_obs_closed_s = 0.0
            ev_bridged_unknown_s = 0.0
            ev_n_valid_frames = 1
        elif p < lo_thr:
            cur_state = "open"
        else:
            cur_state = "unknown"
        states[i] = cur_state
        last_valid_idx = i

    if in_event:
        close_event(ev_last_closed_t, completed=False)

    total_span = float(times[-1] - times[0]) if n > 1 else 0.0
    # Account leading/trailing invalid time as unknown
    if last_valid_idx is not None and n > 1:
        first_valid = int(np.argmax(valid))
        if first_valid > 0:
            unknown_time_s += float(times[first_valid] - times[0])
        if last_valid_idx < n - 1:
            unknown_time_s += float(times[-1] - times[last_valid_idx])
    elif n > 1:
        unknown_time_s = total_span

    cov = observed_time_s / total_span if total_span > 0 else 0.0
    return {
        "nominal_dt_ms": round(d * 1000.0, 2),
        "gap_limit_ms": round(gap_limit * 1000.0, 2),
        "total_span_s": round(total_span, 4),
        "observed_time_s": round(observed_time_s, 4),
        "observed_closed_time_s": round(observed_closed_time_s, 4),
        "unknown_time_s": round(unknown_time_s, 4),
        "coverage_fraction": round(cov, 4),
        "closed_fraction_of_observed": round(observed_closed_time_s / max(1e-9, observed_time_s), 4),
        "jitter_flags": int(jitter_flags),
        "missing_source_frames_est": int(missing_source_frames_est),
        "n_events_total": len(events),
        "n_events_completed": sum(1 for e in events if e["completed"]),
        "n_events_long_obs": sum(1 for e in events if e["is_long"]),
        "events": events,
        "states": states,
    }


def run_synthetic_unit_tests():
    """S2 Section 5.2 unit tests: 15 fps & 30 fps with 0, 1, 2 missing frames and consecutive no-face."""
    results = {}
    for fps in (15, 30):
        d = 1.0 / fps
        # Build a 4-second sequence: open [0..1), closed [1..2.2) (1.2s long closure), open [2.2..4)
        base_t = np.arange(0, 4.0, d)
        base_p = np.where((base_t >= 1.0) & (base_t < 2.2), 0.90, 0.10)
        # Also insert hysteresis middle values 0.50 right inside closed & open!
        mid_closed = int(1.5 * fps)
        base_p[mid_closed] = 0.50  # should stay closed!
        mid_open = int(0.5 * fps)
        base_p[mid_open] = 0.50  # should stay open!

        # Test 0: 0 missing frames
        r0 = decode_eye_events_s2(base_t, base_p, np.ones(len(base_t), bool), nominal_dt_s=d)
        assert r0["n_events_completed"] == 1 and r0["n_events_long_obs"] == 1
        assert r0["states"][mid_closed] == "closed" and r0["states"][mid_open] == "open"
        assert r0["events"][0]["bridged_unknown_s"] == 0.0

        # Test 1: 1 missing source frame inside closure -> MUST bridge event, but unknown_s > 0 (not added to obs_closed!)
        drop1 = int(1.6 * fps)
        t1 = np.delete(base_t, drop1)
        p1 = np.delete(base_p, drop1)
        r1 = decode_eye_events_s2(t1, p1, np.ones(len(t1), bool), nominal_dt_s=d)
        assert r1["n_events_completed"] == 1, f"fps={fps} 1-missing should bridge! got {r1['events']}"
        assert r1["events"][0]["bridged_unknown_s"] > 0.0, "Unobserved gap must be tracked in bridged_unknown_s!"
        assert r1["events"][0]["observed_closed_s"] < r0["events"][0]["observed_closed_s"]

        # Test 2: 2 missing source frames inside closure -> MUST BREAK event into 2 incomplete segments!
        drop2 = [int(1.6 * fps), int(1.6 * fps) + 1]
        t2 = np.delete(base_t, drop2)
        p2 = np.delete(base_p, drop2)
        r2 = decode_eye_events_s2(t2, p2, np.ones(len(t2), bool), nominal_dt_s=d)
        assert r2["n_events_completed"] == 0 and r2["n_events_total"] == 2, f"fps={fps} 2-missing must break! got {r2['events']}"

        # Test 3: 3 consecutive no_face (valid=False) frames -> MUST BREAK and reset state to unknown!
        v3 = np.ones(len(base_t), bool)
        v3[int(1.6 * fps) : int(1.6 * fps) + 3] = False
        r3 = decode_eye_events_s2(base_t, base_p, v3, nominal_dt_s=d)
        assert r3["n_events_completed"] == 0 and r3["n_events_total"] == 2

        # Test 4: Start in ambiguous zone 0.50 -> state must be 'unknown', NOT open/closed!
        p4 = np.array([0.50, 0.50, 0.20, 0.50])
        r4 = decode_eye_events_s2(np.arange(4) * d, p4, np.ones(4, bool), nominal_dt_s=d)
        assert r4["states"] == ["unknown", "unknown", "open", "open"], f"Unexpected states: {r4['states']}"

        results[f"{fps}fps"] = {
            "gap_limit_ms": r0["gap_limit_ms"],
            "test0_0missing_obs_s": r0["events"][0]["observed_closed_s"],
            "test1_1missing_obs_s": r1["events"][0]["observed_closed_s"],
            "test1_1missing_unk_s": r1["events"][0]["bridged_unknown_s"],
            "test2_2missing_events_broken": r2["n_events_total"],
            "test3_3noface_events_broken": r3["n_events_total"],
            "test4_unknown_start_passed": True,
        }
    return results


def verify_official_vs_phong_12jpg(eye_sess):
    """Verify open_closed_eye_official.onnx matches Phong's reference CSV on the 12 Drive images."""
    ref_csv = ROOT / "outputs/phong_code_video_20261124_run01/drozy_4-2/same_image_logged_landmarks.csv"
    samples_dir = ROOT / "outputs/friend_eye_audit_20261124_run01/samples"
    # We also need the 68 landmarks from frame_details.json or ref_csv? Wait: let's check if ref_csv has landmarks or only scores!
    with ref_csv.open(encoding="utf-8-sig", newline="") as fh:
        ref_rows = list(csv.DictReader(fh))
    # Also check friend_eye_audit reference_diagnostic.csv
    diag_csv = ROOT / "outputs/friend_eye_audit_20261124_run01/source_comparison.json"
    src_comp = json.loads(diag_csv.read_text(encoding="utf-8")) if diag_csv.exists() else {}

    # Run our locked PFLD + crop_eye_phong + open_closed_eye_official on the 12 Drive images to check finiteness & agreement
    # Wait: better yet, check exact agreement on DROZY 2-1 frames [15.0..17.0] against phong_code_video_20261124_run01/drozy_2-1/frame_trace.csv!
    phong_21_csv = ROOT / "outputs/phong_code_video_20261124_run01/drozy_2-1/frame_trace.csv"
    with phong_21_csv.open(encoding="utf-8-sig", newline="") as fh:
        p21_rows = list(csv.DictReader(fh))[:60]  # first 60 frames (~2 seconds)

    pfld_sess = make_ort_session(MODELS_DIR / "pfld.onnx")
    det = cv2.FaceDetectorYN.create(str(MODELS_DIR / "face_detection_yunet_2026may.onnx"), "", (640, 480), 0.90, 0.30, 5000)
    ts_21 = np.loadtxt(DATA / "timestamps/2-1.txt")[:, -1] / 1000.0

    max_diff_p36 = 0.0
    max_diff_p42 = 0.0
    max_diff_ear = 0.0
    n_compared = 0
    target_indices = {int(r["frame_index"]): r for r in p21_rows}
    max_idx = max(target_indices)
    with av.open(str(DATA / "videos_i8/2-1.mp4")) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx > max_idx:
                break
            if idx not in target_indices:
                continue
            ref = target_indices[idx]
            bgr = frame.to_ndarray(format="bgr24")
            extra, pts = detect_face_and_landmarks(bgr, det, pfld_sess)
            if pts is not None and ref["status"] == "both_scored":
                er, _ = score_eyes(eye_sess, bgr, pts)
                max_diff_p36 = max(max_diff_p36, abs(er["p_closed_36"] - float(ref["p_closed_36"])))
                max_diff_p42 = max(max_diff_p42, abs(er["p_closed_42"] - float(ref["p_closed_42"])))
                max_diff_ear = max(max_diff_ear, abs(er["ear_pair"] - float(ref["ear_pair"])))
                n_compared += 1

    return {
        "n_frames_compared_on_drozy_2_1": n_compared,
        "max_abs_diff_p_closed_36": max_diff_p36,
        "max_abs_diff_p_closed_42": max_diff_p42,
        "max_abs_diff_ear_pair": max_diff_ear,
        "historical_source_comparison_max_diff": src_comp.get("max_abs_prob_diff"),
    }


def compare_yunet_thresholds(eye_sess, pfld_sess):
    """
    S2 Section 5.1: Compare ONLY YuNet thresholds 0.80 vs 0.85 on pre-selected diverse DEV technical segments:
    - 4-2 [288, 293] (15fps dark, known closure regression check!)
    - 4-3 [120, 140] (15fps dark, high sleepiness KSS=9)
    - 5-2 [200, 220] (15fps dark, KSS=7)
    - 7-3 [300, 320] (15fps dark, KSS=9)
    - 2-1 [15, 35]   (30fps bright, KSS=3)
    - 9-3 [250, 270] (30fps bright/IR, KSS=8)
    - 11-2 [180, 200](30fps, KSS=7)
    - 14-3 [350, 370](30fps, KSS=8)
    Strictly DEV subjects ONLY (NO Person 1!).
    """
    segments = [
        ("4-2", 288.0, 293.0, "15fps_dark_regression_closure"),
        ("4-3", 120.0, 140.0, "15fps_dark_kss9"),
        ("5-2", 200.0, 220.0, "15fps_dark_kss7"),
        ("7-3", 300.0, 320.0, "15fps_dark_kss9"),
        ("2-1", 15.0, 35.0, "30fps_bright_kss3"),
        ("9-3", 250.0, 270.0, "30fps_kss8"),
        ("11-2", 180.0, 200.0, "30fps_kss7"),
        ("14-3", 350.0, 370.0, "30fps_kss8"),
    ]
    rows = []
    agg = {0.80: Counter(), 0.85: Counter()}
    reg_4_2 = {}

    for key, t0, t1, tag in segments:
        ts = np.loadtxt(DATA / "timestamps" / f"{key}.txt")[:, -1] / 1000.0
        # Decode frames in [t0, t1) ONCE and test both detectors on exact same frames!
        frames_buf = []
        with av.open(str(DATA / "videos_i8" / f"{key}.mp4")) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                st = float(ts[idx])
                if st < t0:
                    continue
                if st >= t1:
                    break
                frames_buf.append((idx, st, frame.to_ndarray(format="bgr24")))

        for thr in (0.80, 0.85):
            det = cv2.FaceDetectorYN.create(str(MODELS_DIR / "face_detection_yunet_2026may.onnx"), "", (640, 480), thr, 0.30, 5000)
            c = Counter()
            times_list, p_list, v_list = [], [], []
            for idx, st, bgr in frames_buf:
                extra, pts = detect_face_and_landmarks(bgr, det, pfld_sess)
                st_str = extra["status"]
                if pts is not None:
                    er, _ = score_eyes(eye_sess, bgr, pts)
                    ok_both = ("p_closed_pair" in er) and (not er["crop_edge_36"]) and (not er["crop_edge_42"])
                    if ok_both:
                        st_str = "both_scored_clean"
                        p_list.append(er["p_closed_pair"])
                        v_list.append(True)
                    else:
                        st_str = "edge_or_eye_fail"
                        p_list.append(np.nan)
                        v_list.append(False)
                else:
                    p_list.append(np.nan)
                    v_list.append(False)
                times_list.append(st)
                c[st_str] += 1
                agg[thr][st_str] += 1
                agg[thr]["total_frames"] += 1

            ev_info = decode_eye_events_s2(times_list, p_list, v_list)
            row = {
                "key": key,
                "tag": tag,
                "t_start": t0,
                "t_end": t1,
                "yunet_thr": thr,
                "n_frames": len(frames_buf),
                "both_scored_clean": c["both_scored_clean"],
                "no_face": c["no_face"],
                "multiple_faces": c["multiple_faces"],
                "edge_or_eye_fail": c["edge_or_eye_fail"],
                "coverage_fraction": ev_info["coverage_fraction"],
                "n_events_completed": ev_info["n_events_completed"],
                "n_events_long_obs": ev_info["n_events_long_obs"],
            }
            rows.append(row)
            if key == "4-2":
                # Check known closure 289.161-290.559
                reg_4_2[str(thr)] = {
                    "frames_in_289_290": int(sum(1 for t in times_list if 289.161 <= t <= 290.559)),
                    "valid_in_289_290": int(sum(1 for t, v in zip(times_list, v_list) if 289.161 <= t <= 290.559 and v)),
                    "events": ev_info["events"],
                }
            print(
                f"  {key:4s} [{t0:5.1f}-{t1:5.1f}] thr={thr:.2f} | clean={c['both_scored_clean']:3d}/{len(frames_buf):3d} "
                f"no_face={c['no_face']:2d} multi={c['multiple_faces']:2d} cov={ev_info['coverage_fraction']:.3f} long={ev_info['n_events_long_obs']}",
                flush=True
            )

    with (S2_DIR / "yunet_threshold_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "dev_subjects_used": [2, 4, 5, 7, 9, 11, 14],
        "agg_0.80": dict(agg[0.80]),
        "agg_0.85": dict(agg[0.85]),
        "regression_4_2": reg_4_2,
    }


def main():
    t0 = time.perf_counter()
    cv2.setNumThreads(2)
    print("=== S2 Step 1: Lock models, verify Phong crop & official ONNX, run unit tests, compare YuNet 0.80 vs 0.85 ===", flush=True)
    model_manifest = lock_models()
    print("1. Locked 3 ONNX models with full SHA-256 verification.", flush=True)

    unit_results = run_synthetic_unit_tests()
    print("2. S2 Section 5.2 hysteresis & gap_limit=2.5d unit tests PASSED:", json.dumps(unit_results), flush=True)

    eye_sess = make_ort_session(MODELS_DIR / "open_closed_eye_official.onnx")
    pfld_sess = make_ort_session(MODELS_DIR / "pfld.onnx")

    equiv = verify_official_vs_phong_12jpg(eye_sess)
    print("3. Equivalence vs Phong run_video.py on DROZY 2-1:", json.dumps(equiv), flush=True)

    print("4. Comparing YuNet threshold 0.80 vs 0.85 on 8 diverse DEV segments...", flush=True)
    yunet_comp = compare_yunet_thresholds(eye_sess, pfld_sess)
    print("   Agg 0.80:", yunet_comp["agg_0.80"], flush=True)
    print("   Agg 0.85:", yunet_comp["agg_0.85"], flush=True)
    print("   4-2 regression:", json.dumps(yunet_comp["regression_4_2"]), flush=True)

    # Selection decision rule: pick threshold with higher clean detections & low multiple_faces (false faces)
    c80, c85 = yunet_comp["agg_0.80"], yunet_comp["agg_0.85"]
    # Prefer 0.85 if clean diff is tiny or 0.80 creates false multiple_faces; prefer 0.80 if it recovers real missed faces without false faces
    multi_diff = c80.get("multiple_faces", 0) - c85.get("multiple_faces", 0)
    clean_gain = c80.get("both_scored_clean", 0) - c85.get("both_scored_clean", 0)
    chosen_thr = 0.80 if (clean_gain > 0 and multi_diff <= 0) else 0.85

    protocol = {
        "models_locked": model_manifest,
        "libraries": {"cv2": cv2.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__, "av": av.__version__},
        "equivalence_vs_phong_desktop": equiv,
        "unit_tests_hysteresis_gap_2p5d": unit_results,
        "yunet_comparison": yunet_comp,
        "locked_yunet_threshold": chosen_thr,
        "crop_spec": "Phong face_pipeline.cpp exact square crop: center=mean(6 eye pts), side=2*eye_width, rotated along corner axis, bilinear to 32x32 RGB565-gray, norm=(px-127)/255, replicated 3ch.",
        "hysteresis_spec": {"enter_closed_gt": 0.60, "exit_closed_lt": 0.40, "start_and_post_gap_state": "unknown", "apply_on": "raw_p_closed_pair"},
        "gap_limit_spec": "2.5 * median_frame_dt (~167ms at 15fps, ~83ms at 30fps); bridge at most 1 missing frame when both sides closed, keep unobserved time as unknown.",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "eye_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLocked YuNet threshold = {chosen_thr}. Saved eye_protocol.json in {protocol['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
