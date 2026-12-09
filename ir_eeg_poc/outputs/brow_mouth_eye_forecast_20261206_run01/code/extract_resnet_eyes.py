"""Cache frozen ResNet18 IR96 per-eye closure scores on the 29 DROZY forecast sessions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
import torch
from torch import nn


SCRIPT = Path(__file__).resolve()
RUN = SCRIPT.parents[1]
PROJECT = RUN.parents[1]
CACHE = RUN / "eye_cache"
STATUS = RUN / "eye_extraction_status.json"
V2 = PROJECT / "outputs/fullface_eeg_distill_v2_20261126_run01"
EEG = V2 / "p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz"
SOURCE = PROJECT / "data/DROZY"
MODEL_DIR = (
    PROJECT / "outputs/comparison_audit_20261130/downloaded_results/mrl96_outputs"
    / "resnet18_ir96_seed11"
)
CHECKPOINT = MODEL_DIR / "best.pt"
PREPROCESS = MODEL_DIR / "preprocess.json"
PEOPLE = range(2, 15)
SAMPLE_ID = re.compile(r"M1a_forecast_([1-9][0-9]*-[1-3])_m([0-9]+)_([0-9]+)")
IMAGE_SIZE = 96
END_SECONDS = 540
PERIOD_SECONDS = 0.2
GRID_X, GRID_Y = np.meshgrid(
    (np.arange(IMAGE_SIZE, dtype=np.float32) + 0.5) / IMAGE_SIZE - 0.5,
    (np.arange(IMAGE_SIZE, dtype=np.float32) + 0.5) / IMAGE_SIZE - 0.5,
)


# Standalone definitions from comparison_audit_20261130/audit_outputs.py.
# Keep module names and tensor shapes compatible with its exact checkpoint architecture.
class Block(nn.Module):
    def __init__(self, inc, outc, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inc, outc, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outc)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(outc, outc, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outc)
        self.downsample = (
            nn.Sequential(nn.Conv2d(inc, outc, 1, stride, bias=False), nn.BatchNorm2d(outc))
            if stride != 1 or inc != outc else None
        )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(Block(64, 64), Block(64, 64))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128))
        self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256))
        self.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Identity()

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


class ResNetStandalone(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.proj = nn.Sequential(nn.Linear(512, 128), nn.LayerNorm(128), nn.SiLU(inplace=True))
        self.drop = nn.Dropout(0.25)
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.drop(self.proj(self.backbone(x)))).squeeze(-1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, write):
    temporary = CACHE / f".{path.name}.{os.getpid()}.tmp"
    try:
        with temporary.open("wb") as stream:
            write(stream)
        for attempt in range(20):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.1)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, data):
    payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload))


def forecast_keys():
    keys = set()
    with np.load(EEG, allow_pickle=False) as data:
        sample_ids = data["fc_sample_ids"]
    for sample_id in sample_ids:
        match = SAMPLE_ID.fullmatch(str(sample_id))
        if match is None:
            raise ValueError(f"Unexpected forecast ID: {sample_id}")
        key, start, end = match.groups()
        if int(key.split("-")[0]) not in PEOPLE or int(end) - int(start) != 60:
            raise ValueError(f"Invalid development sample: {sample_id}")
        keys.add(key)
    if len(keys) != 29:
        raise ValueError(f"Expected 29 forecast sessions, found {len(keys)}")
    return sorted(keys, key=lambda key: tuple(map(int, key.split("-"))))


def sample_trace(trace, timestamp_file, key):
    source_ms = np.loadtxt(timestamp_file, usecols=(-1,), dtype=np.int64)
    with np.load(trace, allow_pickle=False) as data:
        if str(data["key"].item()) != key:
            raise ValueError(f"{key}: trace identity does not match")
        frame = data["frame_index"]
        source_s = data["source_s"]
        status = data["status_code"]
        points = data["landmarks_68"]
    if (
        frame.ndim != 1 or not np.issubdtype(frame.dtype, np.integer) or not len(frame)
        or source_s.shape != frame.shape or status.shape != frame.shape
        or points.shape != (len(frame), 68, 2)
        or frame[0] < 0 or frame[-1] >= len(source_ms)
        or not (np.diff(frame) > 0).all() or not np.isfinite(source_s).all()
        or not (np.diff(source_s) > 0).all()
    ):
        raise ValueError(f"{key}: trace schema, frame bounds or timestamp order invalid")
    if not np.array_equal(source_s, source_ms[frame] / 1000.0):
        raise ValueError(f"{key}: trace timestamps disagree with original DROZY frame table")

    # Take the latest trace sample at or before each grid tick in source time.
    # Keep invalid trace rows too, to avoid replacing missing eyes with earlier good eyes.
    grid = np.arange(END_SECONDS * 5 + 1, dtype=np.float64) / 5
    rows = np.searchsorted(source_s, grid, side="right") - 1
    ticks_with_samples = rows >= 0
    rows, grid = rows[ticks_with_samples], grid[ticks_with_samples]
    age = grid - source_s[rows]
    supported = (age <= PERIOD_SECONDS + 1e-9) & (source_s[rows] < END_SECONDS)
    rows = np.unique(rows[supported])
    if not len(rows):
        raise ValueError(f"{key}: no samples before {END_SECONDS}s")
    return frame[rows], source_s[rows], status[rows], points[rows], len(source_ms)


def eye_crop(gray, points):
    """P1 rotated square (2x corner width), remapped directly from source at 96 pixels."""
    if not np.isfinite(points).all():
        return None
    dx, dy = points[3] - points[0]
    width = math.hypot(dx, dy)
    if width < 4.0:
        return None
    if dx < 0:
        dx, dy = -dx, -dy
    center_x, center_y = points.mean(axis=0, dtype=np.float32)
    # Scale and rotate the pixel-center grid using the unnormalized corner vector.
    map_x = center_x + 2 * (GRID_X * dx - GRID_Y * dy) - 0.5
    map_y = center_y + 2 * (GRID_X * dy + GRID_Y * dx) - 0.5
    height, image_width = gray.shape
    if (map_x.min() < 0 or map_x.max() > image_width - 1
            or map_y.min() < 0 or map_y.max() > height - 1):
        return None
    return cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR)


class EyeScorer:
    def __init__(self, batch_size):
        meta = json.loads(PREPROCESS.read_text(encoding="utf-8"))
        expected = dict(arch="resnet18_ir96", img_size=96, in_channels=1,
                        norm_mean=0.449, norm_std=0.226)
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("Unexpected checkpoint preprocessing contract")
        self.mean = float(meta["norm_mean"])
        self.std = float(meta["norm_std"])
        self.batch_size = batch_size
        self.batch_check = None
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        self.model = ResNetStandalone()
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval().to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict(self, crops):
        batch = np.stack(crops).astype(np.float32)
        batch /= 255.0
        batch -= self.mean
        batch /= self.std
        x = torch.from_numpy(batch[:, None]).contiguous(memory_format=torch.channels_last)
        logits = self.model(x)
        probs = logits.sigmoid()
        if self.batch_check is None:
            count = min(8, len(x))
            single_logits = torch.cat([self.model(x[j:j+1]) for j in range(count)])
            torch.testing.assert_close(logits[:count], single_logits, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(probs[:count], single_logits.sigmoid(), atol=1e-6, rtol=1e-6)
            self.batch_check = {
                "strict_checkpoint_load": True,
                "crops_checked": count,
                "batches_compared": [len(x), 1],
                "max_abs_logit_diff": float((logits[:count] - single_logits).abs().max()),
                "max_abs_prob_diff": float((probs[:count] - single_logits.sigmoid()).abs().max()),
            }
        result = probs.numpy()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model predictions")
        return result


def extract(key, video, trace, time_file, scorer):
    frames, timestamps, statuses, landmarks, source_count = sample_trace(trace, time_file, key)
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not capture.isOpened():
        capture.release()
        raise OSError(f"{key}: video could not be opened")
    scores = np.full((len(frames), 2), np.nan, dtype=np.float32)
    crops, destinations = [], []
    frames_grabbed = 0
    try:
        video_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if video_count != source_count or frames[-1] >= video_count:
            raise ValueError(f"{key}: video has {video_count} frames, timestamp table has {source_count}")
        for row, target in enumerate(frames):
            if statuses[row] not in (0, 1):
                continue
            while frames_grabbed <= int(target):
                if not capture.grab():
                    raise OSError(f"{key}: video ended before requested frame {int(target)}")
                frames_grabbed += 1
            ok, image = capture.retrieve()
            if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != int(target) + 1:
                raise OSError(f"{key}: could not verify decoded frame {int(target)}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # iBUG/PFLD: 42..47 is the subject's left and 36..41 the subject's right.
            for eye, start in enumerate((42, 36)):
                crop = eye_crop(gray, landmarks[row, start:start+6].astype(np.float32))
                if crop is not None:
                    crops.append(crop)
                    destinations.append((row, eye))
            if len(crops) >= scorer.batch_size:
                put_scores(scorer, scores, crops, destinations)
        if crops:
            put_scores(scorer, scores, crops, destinations)
    finally:
        capture.release()
    p_left, p_right = scores.T
    valid = np.isfinite(p_left) & np.isfinite(p_right)
    p_pair = (p_left + p_right) * np.float32(0.5)
    arrays = dict(t=timestamps, frame_index=frames, p_left=p_left,
                  p_right=p_right, p_pair=p_pair, valid=valid)
    counts = dict(rows=len(frames), source_frames=source_count, video_header_frames=video_count,
                  decoded_prefix_frames=frames_grabbed, valid_left=int(np.isfinite(p_left).sum()),
                  valid_right=int(np.isfinite(p_right).sum()), valid_pair=int(valid.sum()),
                  first_t=float(timestamps[0]), last_t=float(timestamps[-1]))
    return arrays, counts


def put_scores(scorer, scores, crops, destinations):
    probs = scorer.predict(crops)
    for (row, eye), value in zip(destinations, probs, strict=True):
        scores[row, eye] = value
    destinations.clear()
    crops.clear()


def cache_session(key, scorer, fingerprint):
    started = time.perf_counter()
    trace = V2 / "p1_fullface/traces" / f"{key}.npz"
    video = SOURCE / "videos_i8" / f"{key}.mp4"
    time_file = SOURCE / "timestamps" / f"{key}.txt"
    output = CACHE / f"{key}.npz"
    metadata = CACHE / f"{key}.json"
    inputs = {
        name: {"path": path.relative_to(PROJECT).as_posix(), "sha256": digest(path)}
        for name, path in (("video", video), ("trace", trace), ("frame_timestamps", time_file))
    }
    if output.is_file() and metadata.is_file():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if (previous["inputs"] != inputs or previous["fingerprint"] != fingerprint
                or previous["cache_sha256"] != digest(output)):
            raise ValueError(f"{key}: existing cache belongs to a different input or configuration")
        if scorer.batch_check is None:
            scorer.batch_check = previous["batch_verification"]
        return previous, True

    arrays, counts = extract(key, video, trace, time_file, scorer)
    if scorer.batch_check is None:
        raise RuntimeError(f"{key}: no usable crops for the inference check")
    atomic_write(output, lambda stream: np.savez(stream, **arrays))
    result = {
        "key": key, "inputs": inputs, "fingerprint": fingerprint,
        "cache_sha256": digest(output), "batch_verification": scorer.batch_check,
        "elapsed_seconds": round(time.perf_counter() - started, 3), **counts,
    }
    save_json(metadata, result)
    return result, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-key", default="2-1")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--max-estimate-minutes", type=float, default=20.0)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    keys = forecast_keys()
    if args.benchmark_key not in keys or args.batch_size < 8 or args.max_estimate_minutes <= 0:
        parser.error("benchmark key must be eligible, batch size >= 8, minutes > 0")
    CACHE.mkdir(exist_ok=True)
    order = [args.benchmark_key, *(key for key in keys if key != args.benchmark_key)]
    fingerprint = {
        "code_sha256": digest(SCRIPT), "checkpoint_sha256": digest(CHECKPOINT),
        "preprocess_sha256": digest(PREPROCESS), "forecast_index_sha256": digest(EEG),
        "torch_version": str(torch.__version__), "opencv_version": cv2.__version__,
        "torch_cpu_threads": 4, "batch_size": args.batch_size,
    }
    status = {
        "phase": "starting", "keys": keys, "sessions": {},
        "fingerprint": fingerprint, "sample_cap_s_exclusive": END_SECONDS,
        "sampling": "latest existing trace row at or before 0.2s source ticks through 540s; "
                    "age <= 0.2s; no repeated frame IDs; original frame and source time",
        "crop": "P1 crop_eye_source_64 geometry at 96x96 directly from source: "
                "six-point mean, aligned with corners, side twice corner width; "
                "OpenCV bilinear and native BGR-to-gray; reject border crops and width <4px; "
                "trace status 0 or 1 only; no redetection",
        "probabilities": "sigmoid raw closure scores; left/right refer to subject; "
                         "p_pair is arithmetic mean when both eyes valid; "
                         "valid is a two-eye mask; missing eye / pair is NaN",
    }
    started = time.perf_counter()
    save_json(STATUS, status)
    try:
        scorer = EyeScorer(args.batch_size)
        for key in order:
            status.update(phase="running", active_key=key)
            save_json(STATUS, status)
            result, reused = cache_session(key, scorer, fingerprint)
            status["sessions"][key] = {
                name: result[name] for name in (
                    "rows", "valid_left", "valid_right", "valid_pair", "elapsed_seconds", "cache_sha256"
                )
            }
            status["sessions"][key]["reused"] = reused
            completed = len(status["sessions"])
            elapsed = time.perf_counter() - started
            status.update(completed=completed, batch_verification=scorer.batch_check,
                          wall_seconds=round(elapsed, 3))
            if completed == 1:
                projected = result["elapsed_seconds"] * len(order) / 60
                status["benchmark"] = {"key": key, "seconds": result["elapsed_seconds"],
                                       "estimated_all_minutes": round(projected, 2)}
                print(f"BENCHMARK {key}: {result['elapsed_seconds']:.2f}s, "
                      f"{result['valid_pair']}/{result['rows']} valid pairs, "
                      f"29-session estimate {projected:.1f} min", flush=True)
                if args.benchmark_only or projected > args.max_estimate_minutes:
                    status.update(phase="benchmark_only" if args.benchmark_only else "estimate_exceeds_limit",
                                  active_key=None)
                    save_json(STATUS, status)
                    return
            print(f"{completed}/{len(order)} {key} {result['elapsed_seconds']:.2f}s "
                  f"{result['valid_pair']}/{result['rows']} valid "
                  f"({'reused' if reused else 'saved'})", flush=True)
            save_json(STATUS, status)
        status.update(phase="complete", active_key=None)
        save_json(STATUS, status)
    except (Exception, KeyboardInterrupt) as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}",
                      wall_seconds=round(time.perf_counter() - started, 3))
        save_json(STATUS, status)
        raise


if __name__ == "__main__":
    main()
