"""P1: Parallel 4-stream Full-Face IR Extraction on DROZY DEV sessions (2..14 ONLY; Person 1 blocked by p0_data_guard).
Preserves EXACT run01 legacy eye pipeline (YuNet 0.80 -> PFLD 68pts -> Phong 32x32 square crop -> open_closed_eye_official.onnx)
so that legacy eye predictions match run01 within < 1e-6 on identical frames, while extracting from the same 68 landmarks:
  1) Eye stream: p_closed_36/42/pair, EAR_36/42/pair, eye_width, crop_edge, tiny_eye (AVR computed at native 15 Hz trace level)
  2) Pupil stream: dark-core centroid inside open eye (p_closed < 0.40) on BOTH legacy 32x32 crop AND locked 64x64 source-image crop,
     normalized by eye corner width, with contrast-based confidence flag.
  3) Mouth stream: outer MAR, inner MAR, mouth polygon area / IOD^2 (dimensionless), mouth_in_bounds QC flag.
  4) Head/Eyebrow stream: pitch_proxy, yaw_proxy, roll_deg, head_y/IOD, brow_eye/IOD, plus solvePnP (Kinect intrinsics) pitch/yaw/roll
     and pixel reprojection error.
Also stores 68-point landmarks (float16) for exact annotations-auto audit and human QC pack generation without re-decoding video.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

from p0_data_guard import (
    FINAL_LOCK_PATH,
    OUT_DIR,
    RUN01_DIR,
    assert_key_allowed,
    guarded_timestamp_path,
    guarded_video_path,
)

sys.path.insert(0, str(RUN01_DIR / "code"))
from s2_verify_and_select_yunet import (  # noqa: E402
    crop_eye_phong,
    rgb565_gray,
    round_half_away,
)

MODELS_DIR = RUN01_DIR / "models_locked"
P1_DIR = OUT_DIR / "p1_fullface"
TRACES_DIR = P1_DIR / "traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)

STATUS_MAP = {
    "both_scored_clean": 0,
    "edge_flag": 1,
    "no_face": 2,
    "multiple_faces": 3,
    "other_fail": 4,
}

# Precomputed grids for 64x64 source-image pupil crop (Plan v2.1 Section 5/P1 locked single variant)
GRID64 = np.arange(64, dtype=np.float32) + 0.5
GRID64_X, GRID64_Y = np.meshgrid(GRID64, GRID64)

# DROZY Kinect v2 intrinsics from data/DROZY/kinect-intrinsics.yaml
KINECT_CAM_MAT = np.array(
    [[365.789398, 0.0, 261.904999], [0.0, 365.789398, 205.422104], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
KINECT_DIST = np.array([[0.0926880687, -0.271639109, 0.0, 0.0, 0.0928321406]], dtype=np.float64)

# Standard generic 3D 6-point facial model (mm, OpenCV camera axes: +X right, +Y down, +Z forward/deeper from nose tip)
MODEL_3D_6PTS = np.array(
    [
        [0.0, 0.0, 0.0],          # 30: Nose tip (closest to camera)
        [0.0, 63.6, 12.5],        # 8:  Chin
        [-43.3, -32.7, 26.0],     # 36: Left eye outer corner
        [43.3, -32.7, 26.0],      # 45: Right eye outer corner
        [-28.9, 28.9, 24.1],      # 48: Left mouth corner
        [28.9, 28.9, 24.1],       # 54: Right mouth corner
    ],
    dtype=np.float64,
)
PNP_LM_IDX = [30, 8, 36, 45, 48, 54]


def crop_eye_source_64(gray: np.ndarray, points: np.ndarray):
    """Locked 64x64 eye crop sampled directly from original source gray image (NOT upscaled from 32x32)."""
    center = points.mean(axis=0, dtype=np.float32)
    dx, dy = points[3] - points[0]
    width = math.hypot(float(dx), float(dy))
    if not np.isfinite(points).all() or width < 4.0:
        return None, True
    if dx < 0:
        dx, dy = -dx, -dy
    side = np.float32(2.0 * width)
    ox = GRID64_X * (side / 64.0) - side / 2.0
    oy = GRID64_Y * (side / 64.0) - side / 2.0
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
    return np.floor(val + 0.5).clip(0, 255).astype(np.uint8), border


def estimate_pupil_from_crop(crop: np.ndarray | None, border: bool, p_closed: float):
    """Estimate dark-region centroid inside central eye ROI when eye is open (p_closed < 0.40).
    Crop is already rotated along corner axis and centered on eye with side = 2*eye_width,
    so normalized coordinates (px, py) in [-0.5, 0.5] are translation-, roll-, and scale-invariant.
    Returns (px, py, conf, valid_flag).
    """
    if crop is None or border or (not np.isfinite(p_closed)) or (p_closed >= 0.40):
        return np.nan, np.nan, 0.0, False
    S = crop.shape[0]
    # Eye width spans 0.5*S centered in crop => horizontal [0.25S, 0.75S], vertical inner [0.34S, 0.66S]
    y0, y1 = int(round(0.34 * S)), int(round(0.66 * S))
    x0, x1 = int(round(0.26 * S)), int(round(0.74 * S))
    roi = crop[y0:y1, x0:x1].astype(np.float32)
    if roi.size < 9:
        return np.nan, np.nan, 0.0, False
    # Contrast & dark-core isolation (bottom 20% darkest pixels inside eye ROI)
    q20 = float(np.percentile(roi, 20))
    q80 = float(np.percentile(roi, 80))
    contrast = (q80 - q20) / max(q80 + 1e-3, 1.0)
    dark_mask = roi <= q20
    if dark_mask.sum() < 2 or contrast < 0.05:
        return np.nan, np.nan, float(max(0.0, contrast)), False
    weights = np.maximum(q20 - roi + 1.0, 0.0) * dark_mask
    w_sum = float(weights.sum())
    if w_sum <= 1e-6:
        return np.nan, np.nan, float(contrast), False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx = float((xx * weights).sum() / w_sum)
    cy = float((yy * weights).sum() / w_sum)
    # Normalize relative to crop center and eye_width (= 0.5 * S)
    eye_w_px = 0.5 * S
    px = (cx - (S - 1) * 0.5) / eye_w_px
    py = (cy - (S - 1) * 0.5) / eye_w_px
    conf = float(np.clip(contrast * (1.0 - p_closed), 0.0, 1.0))
    return px, py, conf, True


def poly_area_shoelace(pts_xy: np.ndarray) -> float:
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_mouth_and_head(pts: np.ndarray, w: int, h: int) -> dict:
    """Compute dimensionless Mouth (MAR inner/outer, area/IOD^2) and Head/Eyebrow + solvePnP features."""
    left_eye_c = pts[36:42].mean(axis=0)
    right_eye_c = pts[42:48].mean(axis=0)
    mid_eye = 0.5 * (left_eye_c + right_eye_c)
    iod = float(np.linalg.norm(right_eye_c - left_eye_c))
    if not np.isfinite(iod) or iod < 4.0:
        return {
            "iod": np.nan, "mar_outer": np.nan, "mar_inner": np.nan, "mouth_area_norm": np.nan,
            "mouth_ok": False, "pitch_proxy": np.nan, "chin_nose_norm": np.nan, "yaw_proxy": np.nan,
            "roll_deg": np.nan, "head_y_norm": np.nan, "brow_eye_norm": np.nan,
            "pnp_pitch": np.nan, "pnp_yaw": np.nan, "pnp_roll": np.nan, "pnp_reproj_err": np.nan, "pnp_ok": False,
        }

    # Mouth stream (outer 48..59, inner 60..67)
    m_pts = pts[48:68]
    mouth_w_out = float(np.linalg.norm(pts[48] - pts[54]))
    mouth_w_in = float(np.linalg.norm(pts[60] - pts[64]))
    mouth_in_bounds = bool(
        (m_pts[:, 0] >= 2.0).all() and (m_pts[:, 0] <= w - 3.0).all()
        and (m_pts[:, 1] >= 2.0).all() and (m_pts[:, 1] <= h - 3.0).all()
        and mouth_w_out >= 4.0
    )
    if mouth_in_bounds:
        v_out = (
            np.linalg.norm(pts[50] - pts[58])
            + np.linalg.norm(pts[51] - pts[57])
            + np.linalg.norm(pts[52] - pts[56])
        ) / 3.0
        mar_outer = float(v_out / max(mouth_w_out, 1e-6))
        if mouth_w_in >= 2.0:
            v_in = (
                np.linalg.norm(pts[61] - pts[67])
                + np.linalg.norm(pts[62] - pts[66])
                + np.linalg.norm(pts[63] - pts[65])
            ) / 3.0
            mar_inner = float(v_in / max(mouth_w_in, 1e-6))
        else:
            mar_inner = 0.0
        # Dimensionless mouth area normalized by IOD^2 (Plan v2.1 Section 5/P1)
        mouth_area_norm = poly_area_shoelace(pts[48:60]) / (iod * iod)
    else:
        mar_outer = np.nan
        mar_inner = np.nan
        mouth_area_norm = np.nan

    # Head / eyebrow geometric proxies (all scale-normalized by IOD)
    nose = pts[30]
    chin = pts[8]
    pitch_proxy = float((nose[1] - mid_eye[1]) / iod)
    chin_nose_norm = float((chin[1] - nose[1]) / iod)
    d_left = float(nose[0] - pts[36, 0])
    d_right = float(pts[45, 0] - nose[0])
    yaw_proxy = float((d_left - d_right) / iod)
    roll_deg = float(math.degrees(math.atan2(float(right_eye_c[1] - left_eye_c[1]), float(right_eye_c[0] - left_eye_c[0]))))
    head_y_norm = float((mid_eye[1] - 0.5 * h) / iod)
    # Eyebrow-to-eye vertical distance normalized by IOD
    brow_l = pts[17:22, 1].mean()
    brow_r = pts[22:27, 1].mean()
    brow_eye_norm = float(0.5 * ((left_eye_c[1] - brow_l) + (right_eye_c[1] - brow_r)) / iod)

    # solvePnP with Kinect v2 intrinsics + reprojection error
    pnp_pitch = pnp_yaw = pnp_roll = pnp_reproj = np.nan
    pnp_ok = False
    try:
        img_pts = pts[PNP_LM_IDX].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_3D_6PTS, img_pts, KINECT_CAM_MAT, KINECT_DIST, flags=cv2.SOLVEPNP_EPNP
        )
        if ok and np.isfinite(rvec).all() and np.isfinite(tvec).all() and float(tvec[2, 0]) > 50.0:
            ok2, rvec2, tvec2 = cv2.solvePnP(
                MODEL_3D_6PTS, img_pts, KINECT_CAM_MAT, KINECT_DIST, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok2 and np.isfinite(rvec2).all() and np.isfinite(tvec2).all() and float(tvec2[2, 0]) > 50.0:
                rvec, tvec = rvec2, tvec2
            proj, _ = cv2.projectPoints(MODEL_3D_6PTS, rvec, tvec, KINECT_CAM_MAT, KINECT_DIST)
            reproj_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            rmat, _ = cv2.Rodrigues(rvec)
            # Extract Euler angles (degrees) from rotation matrix via RQDecomp3x3
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            pnp_pitch, pnp_yaw, pnp_roll = float(angles[0]), float(angles[1]), float(angles[2])
            pnp_reproj = reproj_err
            pnp_ok = bool(np.isfinite(reproj_err) and reproj_err < 15.0)
    except Exception:
        pass

    return {
        "iod": iod,
        "mar_outer": mar_outer,
        "mar_inner": mar_inner,
        "mouth_area_norm": mouth_area_norm,
        "mouth_ok": mouth_in_bounds,
        "pitch_proxy": pitch_proxy,
        "chin_nose_norm": chin_nose_norm,
        "yaw_proxy": yaw_proxy,
        "roll_deg": roll_deg,
        "head_y_norm": head_y_norm,
        "brow_eye_norm": brow_eye_norm,
        "pnp_pitch": pnp_pitch,
        "pnp_yaw": pnp_yaw,
        "pnp_roll": pnp_roll,
        "pnp_reproj_err": pnp_reproj,
        "pnp_ok": pnp_ok,
    }


def extract_one_session(args):
    key, yunet_thr, stride, allow_person1_p6 = args
    assert_key_allowed(key, allow_person1_p6=allow_person1_p6)
    cv2.setNumThreads(1)
    pfld_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "pfld.onnx"))
    eye_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "open_closed_eye_official.onnx"))

    ts = np.loadtxt(guarded_timestamp_path(key, allow_person1_p6=allow_person1_p6))[:, -1] / 1000.0
    video_path = guarded_video_path(key, allow_person1_p6=allow_person1_p6)

    det = None
    dw = dh = w = h = 0
    t0 = time.perf_counter()

    # Pre-allocate lists
    f_idx, src_s, status_code, face_cnt, det_score = [], [], [], [], []
    p36, p42, ppair, e36, e42, epair = [], [], [], [], [], []
    ed36, ed42, t36, t42, w36, w42 = [], [], [], [], [], []
    # Pupil 32x32 & 64x64 (average of valid eyes)
    pup32_x, pup32_y, pup32_conf, pup32_ok = [], [], [], []
    pup64_x, pup64_y, pup64_conf, pup64_ok = [], [], [], []
    # Mouth & Head
    iod_l, mar_o, mar_i, m_area, m_ok = [], [], [], [], []
    pitch_p, chin_p, yaw_p, roll_d, hy_n, br_n = [], [], [], [], [], []
    pnp_p, pnp_y, pnp_r, pnp_err, pnp_ok_l = [], [], [], [], []
    lm68_l = []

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
            f_idx.append(idx)
            src_s.append(float(ts[idx]))
            face_cnt.append(n_faces)

            if n_faces != 1:
                status_code.append(STATUS_MAP["no_face"] if n_faces == 0 else STATUS_MAP["multiple_faces"])
                det_score.append(float(faces[0, -1]) if n_faces > 0 else np.nan)
                p36.append(np.nan); p42.append(np.nan); ppair.append(np.nan)
                e36.append(np.nan); e42.append(np.nan); epair.append(np.nan)
                ed36.append(False); ed42.append(False); t36.append(False); t42.append(False)
                w36.append(np.nan); w42.append(np.nan)
                pup32_x.append(np.nan); pup32_y.append(np.nan); pup32_conf.append(0.0); pup32_ok.append(False)
                pup64_x.append(np.nan); pup64_y.append(np.nan); pup64_conf.append(0.0); pup64_ok.append(False)
                iod_l.append(np.nan); mar_o.append(np.nan); mar_i.append(np.nan); m_area.append(np.nan); m_ok.append(False)
                pitch_p.append(np.nan); chin_p.append(np.nan); yaw_p.append(np.nan); roll_d.append(np.nan); hy_n.append(np.nan); br_n.append(np.nan)
                pnp_p.append(np.nan); pnp_y.append(np.nan); pnp_r.append(np.nan); pnp_err.append(np.nan); pnp_ok_l.append(False)
                lm68_l.append(np.full((68, 2), np.nan, dtype=np.float16))
            else:
                det_score.append(float(faces[0, -1]))
                x, y, bw, bh = faces[0, :4] * np.array([w / dw, h / dh, w / dw, h / dh])
                x1, y1, x2, y2 = round_half_away(np.array([x, y, x + bw, y + bh]))
                side = 1.2 * max(x2 - x1, y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                a, b, c_, d = round_half_away(np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]))
                a, b, c_, d = max(0, a), max(0, b), min(w, c_), min(h, d)
                if c_ - a < 2 or d - b < 2:
                    status_code.append(STATUS_MAP["other_fail"])
                    p36.append(np.nan); p42.append(np.nan); ppair.append(np.nan)
                    e36.append(np.nan); e42.append(np.nan); epair.append(np.nan)
                    ed36.append(False); ed42.append(False); t36.append(False); t42.append(False)
                    w36.append(np.nan); w42.append(np.nan)
                    pup32_x.append(np.nan); pup32_y.append(np.nan); pup32_conf.append(0.0); pup32_ok.append(False)
                    pup64_x.append(np.nan); pup64_y.append(np.nan); pup64_conf.append(0.0); pup64_ok.append(False)
                    iod_l.append(np.nan); mar_o.append(np.nan); mar_i.append(np.nan); m_area.append(np.nan); m_ok.append(False)
                    pitch_p.append(np.nan); chin_p.append(np.nan); yaw_p.append(np.nan); roll_d.append(np.nan); hy_n.append(np.nan); br_n.append(np.nan)
                    pnp_p.append(np.nan); pnp_y.append(np.nan); pnp_r.append(np.nan); pnp_err.append(np.nan); pnp_ok_l.append(False)
                    lm68_l.append(np.full((68, 2), np.nan, dtype=np.float16))
                else:
                    rgb = cv2.cvtColor(cv2.resize(bgr[b:d, a:c_], (112, 112)), cv2.COLOR_BGR2RGB)
                    inp = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
                    pfld_net.setInput(inp)
                    pts = pfld_net.forward().reshape(68, 2)
                    if not np.isfinite(pts).all():
                        status_code.append(STATUS_MAP["other_fail"])
                        p36.append(np.nan); p42.append(np.nan); ppair.append(np.nan)
                        e36.append(np.nan); e42.append(np.nan); epair.append(np.nan)
                        ed36.append(False); ed42.append(False); t36.append(False); t42.append(False)
                        w36.append(np.nan); w42.append(np.nan)
                        pup32_x.append(np.nan); pup32_y.append(np.nan); pup32_conf.append(0.0); pup32_ok.append(False)
                        pup64_x.append(np.nan); pup64_y.append(np.nan); pup64_conf.append(0.0); pup64_ok.append(False)
                        iod_l.append(np.nan); mar_o.append(np.nan); mar_i.append(np.nan); m_area.append(np.nan); m_ok.append(False)
                        pitch_p.append(np.nan); chin_p.append(np.nan); yaw_p.append(np.nan); roll_d.append(np.nan); hy_n.append(np.nan); br_n.append(np.nan)
                        pnp_p.append(np.nan); pnp_y.append(np.nan); pnp_r.append(np.nan); pnp_err.append(np.nan); pnp_ok_l.append(False)
                        lm68_l.append(np.full((68, 2), np.nan, dtype=np.float16))
                    else:
                        pts = (pts * np.array([c_ - a, d - b]) + np.array([a, b])).astype(np.float32)
                        lm68_l.append(pts.astype(np.float16))

                        # 1) Legacy exact Phong eye scoring (must match run01 < 1e-6!)
                        gray = rgb565_gray(bgr)
                        er = {}
                        p32_vals, p64_vals = [], []
                        for start in (36, 42):
                            group = pts[start : start + 6]
                            crop32, border32, width_e = crop_eye_phong(gray, group)
                            er[f"crop_edge_{start}"] = border32
                            er[f"eye_width_{start}"] = float(width_e)
                            er[f"tiny_eye_{start}"] = bool(width_e < 4.0)
                            if crop32 is None:
                                continue
                            pixels = (crop32.astype(np.float32) - 127.0) / 255.0
                            inp_e = np.ascontiguousarray(np.broadcast_to(pixels, (1, 3, 32, 32)))
                            eye_net.setInput(inp_e)
                            out_e = eye_net.forward().reshape(2)
                            if not np.isfinite(out_e).all():
                                continue
                            ear_val = float(
                                (np.linalg.norm(group[1] - group[5]) + np.linalg.norm(group[2] - group[4]))
                                / (2.0 * np.linalg.norm(group[0] - group[3]))
                            )
                            pc = float(out_e[0])
                            er[f"p_closed_{start}"] = pc
                            er[f"ear_{start}"] = ear_val

                            # 2) Pupil on 32x32 legacy & 64x64 source crop (only when p_closed < 0.40)
                            px32, py32, cf32, ok32 = estimate_pupil_from_crop(crop32, border32, pc)
                            if ok32:
                                p32_vals.append((px32, py32, cf32))
                            if pc < 0.40 and not border32:
                                crop64, border64 = crop_eye_source_64(gray, group)
                                px64, py64, cf64, ok64 = estimate_pupil_from_crop(crop64, border64, pc)
                                if ok64:
                                    p64_vals.append((px64, py64, cf64))

                        ed36_v = bool(er.get("crop_edge_36", True))
                        ed42_v = bool(er.get("crop_edge_42", True))
                        ed36.append(ed36_v); ed42.append(ed42_v)
                        t36.append(bool(er.get("tiny_eye_36", True))); t42.append(bool(er.get("tiny_eye_42", True)))
                        w36.append(float(er.get("eye_width_36", np.nan))); w42.append(float(er.get("eye_width_42", np.nan)))
                        if "p_closed_36" in er and "p_closed_42" in er:
                            p36.append(er["p_closed_36"]); p42.append(er["p_closed_42"])
                            ppair.append(0.5 * (er["p_closed_36"] + er["p_closed_42"]))
                            e36.append(er["ear_36"]); e42.append(er["ear_42"])
                            epair.append(0.5 * (er["ear_36"] + er["ear_42"]))
                            status_code.append(STATUS_MAP["both_scored_clean"] if (not ed36_v and not ed42_v) else STATUS_MAP["edge_flag"])
                        else:
                            p36.append(np.nan); p42.append(np.nan); ppair.append(np.nan)
                            e36.append(np.nan); e42.append(np.nan); epair.append(np.nan)
                            status_code.append(STATUS_MAP["other_fail"])

                        if p32_vals:
                            pup32_x.append(float(np.mean([v[0] for v in p32_vals])))
                            pup32_y.append(float(np.mean([v[1] for v in p32_vals])))
                            pup32_conf.append(float(np.mean([v[2] for v in p32_vals])))
                            pup32_ok.append(True)
                        else:
                            pup32_x.append(np.nan); pup32_y.append(np.nan); pup32_conf.append(0.0); pup32_ok.append(False)

                        if p64_vals:
                            pup64_x.append(float(np.mean([v[0] for v in p64_vals])))
                            pup64_y.append(float(np.mean([v[1] for v in p64_vals])))
                            pup64_conf.append(float(np.mean([v[2] for v in p64_vals])))
                            pup64_ok.append(True)
                        else:
                            pup64_x.append(np.nan); pup64_y.append(np.nan); pup64_conf.append(0.0); pup64_ok.append(False)

                        # 3 & 4) Mouth + Head/Eyebrow + solvePnP
                        mh = compute_mouth_and_head(pts, w, h)
                        iod_l.append(mh["iod"]); mar_o.append(mh["mar_outer"]); mar_i.append(mh["mar_inner"])
                        m_area.append(mh["mouth_area_norm"]); m_ok.append(mh["mouth_ok"])
                        pitch_p.append(mh["pitch_proxy"]); chin_p.append(mh["chin_nose_norm"])
                        yaw_p.append(mh["yaw_proxy"]); roll_d.append(mh["roll_deg"])
                        hy_n.append(mh["head_y_norm"]); br_n.append(mh["brow_eye_norm"])
                        pnp_p.append(mh["pnp_pitch"]); pnp_y.append(mh["pnp_yaw"]); pnp_r.append(mh["pnp_roll"])
                        pnp_err.append(mh["pnp_reproj_err"]); pnp_ok_l.append(mh["pnp_ok"])

            processed += 1

    elapsed = time.perf_counter() - t0
    st_arr = np.array(status_code, dtype=np.int8)
    m_ok_arr = np.array(m_ok, dtype=bool)
    pnp_ok_arr = np.array(pnp_ok_l, dtype=bool)
    p32_ok_arr = np.array(pup32_ok, dtype=bool)
    p64_ok_arr = np.array(pup64_ok, dtype=bool)

    out_npz = TRACES_DIR / f"{key}.npz"
    np.savez_compressed(
        out_npz,
        key=key,
        yunet_thr=float(yunet_thr),
        stride=int(stride),
        frame_index=np.array(f_idx, dtype=np.int32),
        source_s=np.array(src_s, dtype=np.float64),
        status_code=st_arr,
        face_count=np.array(face_cnt, dtype=np.int8),
        detector_score=np.array(det_score, dtype=np.float32),
        p_closed_36=np.array(p36, dtype=np.float32),
        p_closed_42=np.array(p42, dtype=np.float32),
        p_closed_pair=np.array(ppair, dtype=np.float32),
        ear_36=np.array(e36, dtype=np.float32),
        ear_42=np.array(e42, dtype=np.float32),
        ear_pair=np.array(epair, dtype=np.float32),
        crop_edge_36=np.array(ed36, dtype=bool),
        crop_edge_42=np.array(ed42, dtype=bool),
        tiny_eye_36=np.array(t36, dtype=bool),
        tiny_eye_42=np.array(t42, dtype=bool),
        eye_width_36=np.array(w36, dtype=np.float32),
        eye_width_42=np.array(w42, dtype=np.float32),
        pupil32_x=np.array(pup32_x, dtype=np.float32),
        pupil32_y=np.array(pup32_y, dtype=np.float32),
        pupil32_conf=np.array(pup32_conf, dtype=np.float32),
        pupil32_ok=p32_ok_arr,
        pupil64_x=np.array(pup64_x, dtype=np.float32),
        pupil64_y=np.array(pup64_y, dtype=np.float32),
        pupil64_conf=np.array(pup64_conf, dtype=np.float32),
        pupil64_ok=p64_ok_arr,
        iod=np.array(iod_l, dtype=np.float32),
        mar_outer=np.array(mar_o, dtype=np.float32),
        mar_inner=np.array(mar_i, dtype=np.float32),
        mouth_area_norm=np.array(m_area, dtype=np.float32),
        mouth_ok=m_ok_arr,
        pitch_proxy=np.array(pitch_p, dtype=np.float32),
        chin_nose_norm=np.array(chin_p, dtype=np.float32),
        yaw_proxy=np.array(yaw_p, dtype=np.float32),
        roll_deg=np.array(roll_d, dtype=np.float32),
        head_y_norm=np.array(hy_n, dtype=np.float32),
        brow_eye_norm=np.array(br_n, dtype=np.float32),
        pnp_pitch=np.array(pnp_p, dtype=np.float32),
        pnp_yaw=np.array(pnp_y, dtype=np.float32),
        pnp_roll=np.array(pnp_r, dtype=np.float32),
        pnp_reproj_err=np.array(pnp_err, dtype=np.float32),
        pnp_ok=pnp_ok_arr,
        landmarks_68=np.stack(lm68_l, axis=0),
    )

    # Verify exact match with run01 eye trace if DEV session
    max_diff_p = np.nan
    max_diff_ear = np.nan
    if not allow_person1_p6:
        r01_p = RUN01_DIR / "s2_eye_traces" / f"{key}.npz"
        if r01_p.exists():
            r01 = np.load(r01_p)
            assert np.array_equal(r01["frame_index"], np.array(f_idx, dtype=np.int32)), f"Frame index mismatch on {key}"
            assert np.array_equal(r01["status_code"], st_arr), f"Status mismatch on {key}"
            valid = st_arr == 0
            if valid.sum() > 0:
                max_diff_p = float(np.max(np.abs(r01["p_closed_pair"][valid] - np.array(ppair, dtype=np.float32)[valid])))
                max_diff_ear = float(np.max(np.abs(r01["ear_pair"][valid] - np.array(epair, dtype=np.float32)[valid])))
                assert max_diff_p < 1e-6 and max_diff_ear < 1e-6, (
                    f"Legacy eye mismatch on {key}: dp={max_diff_p}, dear={max_diff_ear}"
                )

    return {
        "key": key,
        "stride": stride,
        "frames_processed": processed,
        "eye_clean": int((st_arr == 0).sum()),
        "mouth_ok": int(m_ok_arr.sum()),
        "pnp_ok": int(pnp_ok_arr.sum()),
        "pupil32_ok": int(p32_ok_arr.sum()),
        "pupil64_ok": int(p64_ok_arr.sum()),
        "no_face": int((st_arr == 2).sum()),
        "max_diff_p_vs_run01": None if np.isnan(max_diff_p) else float(max_diff_p),
        "max_diff_ear_vs_run01": None if np.isnan(max_diff_ear) else float(max_diff_ear),
        "elapsed_s": round(elapsed, 2),
        "fps": round(processed / max(elapsed, 1e-6), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--holdout-p6-unlock", action="store_true", help="ONLY for P6 after final_lock_v2.json exists!")
    ap.add_argument("--keys", type=str, default="", help="Optional comma-separated keys subset (e.g. for smoke test)")
    args = ap.parse_args()

    proto = json.loads((RUN01_DIR / "eye_protocol.json").read_text(encoding="utf-8"))
    yunet_thr = float(proto["locked_yunet_threshold"])

    jobs = []
    if args.holdout_p6_unlock:
        assert FINAL_LOCK_PATH.exists(), f"REFUSING Person 1 extraction before {FINAL_LOCK_PATH} exists!"
        for sess in (1, 2, 3):
            key = f"1-{sess}"
            ts = np.loadtxt(guarded_timestamp_path(key, allow_person1_p6=True))[:, -1] / 1000.0
            fps = 1.0 / float(np.median(np.diff(ts)))
            stride = 2 if fps > 22.0 else 1
            jobs.append((key, yunet_thr, stride, True))
    else:
        with (RUN01_DIR / "target_feasibility.csv").open(encoding="utf-8-sig", newline="") as fh:
            feas = list(csv.DictReader(fh))
        only_keys = {k.strip() for k in args.keys.split(",") if k.strip()} if args.keys else None
        for r in feas:
            if r["split_group"] != "dev" or r["has_video"] != "True":
                continue
            key = r["key"]
            if only_keys and key not in only_keys:
                continue
            assert_key_allowed(key, allow_person1_p6=False)
            fps = float(r["nominal_fps"])
            stride = 2 if fps > 22.0 else 1
            if (TRACES_DIR / f"{key}.npz").exists():
                print(f"  [P1] Already extracted: {key}", flush=True)
                continue
            jobs.append((key, yunet_thr, stride, False))

    print(f"[P1] Extracting 4-stream full-face traces (uniform15hz, workers={args.workers}, thr={yunet_thr}) for {len(jobs)} sessions...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(extract_one_session, jobs):
            results.append(res)
            print(
                f"  DONE {res['key']:4s} | clean_eye={res['eye_clean']:5d}/{res['frames_processed']:5d} "
                f"mouth={res['mouth_ok']:5d} pnp={res['pnp_ok']:5d} pup64={res['pupil64_ok']:5d} "
                f"dp_r01={res['max_diff_p_vs_run01']} | {res['elapsed_s']:5.1f}s ({res['fps']:.1f} fps)",
                flush=True,
            )
    tot = time.perf_counter() - t0
    summary_name = "p6_holdout_extract_summary.json" if args.holdout_p6_unlock else "p1_dev_extract_summary.json"
    out_summary = {
        "mode": "uniform15hz",
        "yunet_thr": yunet_thr,
        "workers": args.workers,
        "total_wall_s": round(tot, 2),
        "n_sessions_run": len(results),
        "sessions": results,
    }
    (P1_DIR / summary_name).write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"[P1] COMPLETE ({len(results)} sessions) in {tot:.1f}s ({tot/60:.2f} min)!", flush=True)


if __name__ == "__main__":
    main()
