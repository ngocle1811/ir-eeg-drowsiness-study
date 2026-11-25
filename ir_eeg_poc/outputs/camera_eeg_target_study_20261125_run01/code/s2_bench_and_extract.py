"""S2 Step 2: Fast Parallel Native-Rate Extraction of Phong Eye Pipeline across DEV DROZY sessions (2..14 ONLY!).
Uses cv2.dnn for PFLD (4.1ms, max diff vs ORT = 2.4e-7) and open_closed_eye_official.onnx (0.06ms, max diff vs ORT = 1.1e-7),
plus YuNet at locked threshold 0.80 (from eye_protocol.json).
Strictly NEVER processes Person 1 in DEV mode (Person 1 only extracted via explicit --holdout-s6-unlock flag AFTER final_lock.json!).
"""
import argparse
import concurrent.futures
import csv
import json
import math
import time
from pathlib import Path

import av
import cv2
import numpy as np

from s2_verify_and_select_yunet import (
    DATA,
    MODELS_DIR,
    OUT,
    crop_eye_phong,
    rgb565_gray,
    round_half_away,
)

TRACES_DIR = OUT / "s2_eye_traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)

STATUS_MAP = {
    "both_scored_clean": 0,
    "edge_flag": 1,
    "no_face": 2,
    "multiple_faces": 3,
    "other_fail": 4,
}


def score_eyes_cv2(eye_net, bgr, points):
    gray = rgb565_gray(bgr)
    row = {}
    for start in (36, 42):
        group = points[start : start + 6]
        crop, border, width = crop_eye_phong(gray, group)
        row[f"crop_edge_{start}"] = border
        row[f"eye_width_{start}"] = float(width)
        row[f"tiny_eye_{start}"] = bool(width < 4.0)
        if crop is None:
            continue
        pixels = (crop.astype(np.float32) - 127.0) / 255.0
        inp = np.ascontiguousarray(np.broadcast_to(pixels, (1, 3, 32, 32)))
        eye_net.setInput(inp)
        out = eye_net.forward().reshape(2)
        if not np.isfinite(out).all():
            continue
        ear = float(
            (np.linalg.norm(group[1] - group[5]) + np.linalg.norm(group[2] - group[4]))
            / (2.0 * np.linalg.norm(group[0] - group[3]))
        )
        row[f"p_closed_{start}"] = float(out[0])
        row[f"ear_{start}"] = ear
    if "p_closed_36" in row and "p_closed_42" in row:
        row["p_closed_pair"] = 0.5 * (row["p_closed_36"] + row["p_closed_42"])
        row["ear_pair"] = 0.5 * (row["ear_36"] + row["ear_42"])
    return row


def extract_one_session(args):
    key, yunet_thr, stride, max_frames, save_npz = args
    cv2.setNumThreads(1)
    pfld_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "pfld.onnx"))
    eye_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "open_closed_eye_official.onnx"))

    ts = np.loadtxt(DATA / "timestamps" / f"{key}.txt")[:, -1] / 1000.0
    video_path = DATA / "videos_i8" / f"{key}.mp4"
    det = None
    dw = dh = w = h = 0

    t0 = time.perf_counter()
    f_idx_list = []
    src_s_list = []
    status_list = []
    det_score_list = []
    p36_list, p42_list, ppair_list = [], [], []
    e36_list, e42_list, epair_list = [], [], []
    edge36_list, edge42_list = [], []
    tiny36_list, tiny42_list = [], []
    w36_list, w42_list = [], []
    fcnt_list = []

    processed = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if stride > 1 and (idx % stride != 0):
                continue
            bgr = frame.to_ndarray(format="bgr24")
            if det is None:
                h, w = bgr.shape[:2]
                dw, dh = 640, round(h * 640 / w)
                det = cv2.FaceDetectorYN.create(
                    str(MODELS_DIR / "face_detection_yunet_2026may.onnx"), "", (dw, dh), float(yunet_thr), 0.30, 5000
                )
            _, faces = det.detect(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA))
            n_faces = 0 if faces is None else len(faces)
            f_idx_list.append(idx)
            src_s_list.append(float(ts[idx]))
            fcnt_list.append(n_faces)

            if n_faces != 1:
                status_list.append(STATUS_MAP["no_face"] if n_faces == 0 else STATUS_MAP["multiple_faces"])
                det_score_list.append(float(faces[0, -1]) if n_faces > 0 else np.nan)
                p36_list.append(np.nan); p42_list.append(np.nan); ppair_list.append(np.nan)
                e36_list.append(np.nan); e42_list.append(np.nan); epair_list.append(np.nan)
                edge36_list.append(False); edge42_list.append(False)
                tiny36_list.append(False); tiny42_list.append(False)
                w36_list.append(np.nan); w42_list.append(np.nan)
            else:
                det_score_list.append(float(faces[0, -1]))
                x, y, bw, bh = faces[0, :4] * np.array([w / dw, h / dh, w / dw, h / dh])
                x1, y1, x2, y2 = round_half_away(np.array([x, y, x + bw, y + bh]))
                side = 1.2 * max(x2 - x1, y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                a, b, c_, d = round_half_away(np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]))
                a, b, c_, d = max(0, a), max(0, b), min(w, c_), min(h, d)
                if c_ - a < 2 or d - b < 2:
                    status_list.append(STATUS_MAP["other_fail"])
                    p36_list.append(np.nan); p42_list.append(np.nan); ppair_list.append(np.nan)
                    e36_list.append(np.nan); e42_list.append(np.nan); epair_list.append(np.nan)
                    edge36_list.append(False); edge42_list.append(False)
                    tiny36_list.append(False); tiny42_list.append(False)
                    w36_list.append(np.nan); w42_list.append(np.nan)
                else:
                    rgb = cv2.cvtColor(cv2.resize(bgr[b:d, a:c_], (112, 112)), cv2.COLOR_BGR2RGB)
                    inp = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
                    pfld_net.setInput(inp)
                    pts = pfld_net.forward().reshape(68, 2)
                    if not np.isfinite(pts).all():
                        status_list.append(STATUS_MAP["other_fail"])
                        p36_list.append(np.nan); p42_list.append(np.nan); ppair_list.append(np.nan)
                        e36_list.append(np.nan); e42_list.append(np.nan); epair_list.append(np.nan)
                        edge36_list.append(False); edge42_list.append(False)
                        tiny36_list.append(False); tiny42_list.append(False)
                        w36_list.append(np.nan); w42_list.append(np.nan)
                    else:
                        pts = (pts * np.array([c_ - a, d - b]) + np.array([a, b])).astype(np.float32)
                        er = score_eyes_cv2(eye_net, bgr, pts)
                        ed36 = bool(er.get("crop_edge_36", True))
                        ed42 = bool(er.get("crop_edge_42", True))
                        t36 = bool(er.get("tiny_eye_36", True))
                        t42 = bool(er.get("tiny_eye_42", True))
                        edge36_list.append(ed36); edge42_list.append(ed42)
                        tiny36_list.append(t36); tiny42_list.append(t42)
                        w36_list.append(float(er.get("eye_width_36", np.nan)))
                        w42_list.append(float(er.get("eye_width_42", np.nan)))
                        if "p_closed_pair" in er:
                            p36_list.append(er["p_closed_36"]); p42_list.append(er["p_closed_42"]); ppair_list.append(er["p_closed_pair"])
                            e36_list.append(er["ear_36"]); e42_list.append(er["ear_42"]); epair_list.append(er["ear_pair"])
                            status_list.append(STATUS_MAP["both_scored_clean"] if (not ed36 and not ed42) else STATUS_MAP["edge_flag"])
                        else:
                            p36_list.append(np.nan); p42_list.append(np.nan); ppair_list.append(np.nan)
                            e36_list.append(np.nan); e42_list.append(np.nan); epair_list.append(np.nan)
                            status_list.append(STATUS_MAP["other_fail"])

            processed += 1
            if max_frames and processed >= max_frames:
                break

    elapsed = time.perf_counter() - t0
    st_arr = np.array(status_list, dtype=np.int8)
    if save_npz:
        out_npz = TRACES_DIR / f"{key}.npz"
        np.savez_compressed(
            out_npz,
            key=key,
            yunet_thr=float(yunet_thr),
            stride=int(stride),
            frame_index=np.array(f_idx_list, dtype=np.int32),
            source_s=np.array(src_s_list, dtype=np.float64),
            status_code=st_arr,
            face_count=np.array(fcnt_list, dtype=np.int8),
            detector_score=np.array(det_score_list, dtype=np.float32),
            p_closed_36=np.array(p36_list, dtype=np.float32),
            p_closed_42=np.array(p42_list, dtype=np.float32),
            p_closed_pair=np.array(ppair_list, dtype=np.float32),
            ear_36=np.array(e36_list, dtype=np.float32),
            ear_42=np.array(e42_list, dtype=np.float32),
            ear_pair=np.array(epair_list, dtype=np.float32),
            crop_edge_36=np.array(edge36_list, dtype=bool),
            crop_edge_42=np.array(edge42_list, dtype=bool),
            tiny_eye_36=np.array(tiny36_list, dtype=bool),
            tiny_eye_42=np.array(tiny42_list, dtype=bool),
            eye_width_36=np.array(w36_list, dtype=np.float32),
            eye_width_42=np.array(w42_list, dtype=np.float32),
        )

    return {
        "key": key,
        "stride": stride,
        "frames_processed": processed,
        "clean": int((st_arr == 0).sum()),
        "edge_flag": int((st_arr == 1).sum()),
        "no_face": int((st_arr == 2).sum()),
        "multiple_faces": int((st_arr == 3).sum()),
        "other_fail": int((st_arr == 4).sum()),
        "elapsed_s": round(elapsed, 2),
        "fps": round(processed / max(elapsed, 1e-6), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--mode", choices=["native", "uniform15hz"], default="native")
    ap.add_argument("--holdout-s6-unlock", action="store_true", help="ONLY for S6 after final_lock.json!")
    args = ap.parse_args()

    proto = json.loads((OUT / "eye_protocol.json").read_text(encoding="utf-8"))
    yunet_thr = float(proto["locked_yunet_threshold"])

    if args.bench:
        keys = ["2-1", "2-2", "3-1", "4-1", "4-3", "5-1", "6-1", "7-2", "9-3", "11-1"][: args.workers]
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(extract_one_session, [(k, yunet_thr, 1, 200, False) for k in keys]))
        tot = time.perf_counter() - t0
        tot_f = sum(r["frames_processed"] for r in res)
        rate = tot_f / tot
        print(f"CV2.DNN BENCH ({args.workers} workers, thr={yunet_thr}): {tot_f} frames in {tot:.2f}s => {rate:.1f} frames/s total!", flush=True)
        print(f"  Est 490,000 NATIVE frames (all 33 dev sessions): {490000/rate/60:.1f} min", flush=True)
        print(f"  Est 294,000 uniform-15Hz frames (all 33 dev sessions): {294000/rate/60:.1f} min", flush=True)
        return

    with (OUT / "target_feasibility.csv").open(encoding="utf-8-sig", newline="") as fh:
        feas = list(csv.DictReader(fh))

    jobs = []
    if args.holdout_s6_unlock:
        assert (OUT / "final_lock.json").exists(), "REFUSING to touch Person 1 before final_lock.json exists!"
        for sess in (1, 2, 3):
            key = f"1-{sess}"
            ts = np.loadtxt(DATA / "timestamps" / f"{key}.txt")[:, -1] / 1000.0
            fps = 1.0 / float(np.median(np.diff(ts)))
            stride = 2 if (args.mode == "uniform15hz" and fps > 22.0) else 1
            jobs.append((key, yunet_thr, stride, 0, True))
    else:
        for r in feas:
            if r["split_group"] != "dev" or r["has_video"] != "True":
                continue
            key = r["key"]
            fps = float(r["nominal_fps"])
            stride = 2 if (args.mode == "uniform15hz" and fps > 22.0) else 1
            out_npz = TRACES_DIR / f"{key}.npz"
            if out_npz.exists():
                print(f"  Skipping already extracted: {key}", flush=True)
                continue
            jobs.append((key, yunet_thr, stride, 0, True))

    print(f"Starting parallel extraction ({args.mode}, workers={args.workers}, thr={yunet_thr}) for {len(jobs)} sessions...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(extract_one_session, jobs):
            results.append(res)
            print(
                f"  DONE {res['key']:4s} (stride={res['stride']}): clean={res['clean']:5d}/{res['frames_processed']:5d} "
                f"no_face={res['no_face']:3d} multi={res['multiple_faces']:2d} edge={res['edge_flag']:3d} "
                f"in {res['elapsed_s']:5.1f}s ({res['fps']:.1f} fps)",
                flush=True
            )
    tot = time.perf_counter() - t0
    summary_name = "s6_holdout_eye_extract_summary.json" if args.holdout_s6_unlock else "s2_dev_eye_extract_summary.json"
    (OUT / summary_name).write_text(
        json.dumps({"mode": args.mode, "yunet_thr": yunet_thr, "workers": args.workers, "total_wall_s": round(tot, 2), "sessions": results}, indent=2),
        encoding="utf-8",
    )
    print(f"ALL DONE ({len(results)} sessions) in {tot:.1f}s ({tot/60:.2f} min)!", flush=True)


if __name__ == "__main__":
    main()
