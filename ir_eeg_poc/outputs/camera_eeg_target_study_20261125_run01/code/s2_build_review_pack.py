"""S2 Step 3: Build the 24-clip Human Eye-Review Package (100% native 15/30 fps, DEV subjects ONLY).
Strictly keeps machine candidates (`label_origin='model_candidate'`) separate from blank human review columns.
Split: 16 dev-diagnostic clips (subjects 2..9) + 8 re-check clips (subjects 10..14) — separated by person!
"""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from s2_bench_and_extract import TRACES_DIR, score_eyes_cv2
from s2_verify_and_select_yunet import (
    DATA,
    MODELS_DIR,
    OUT,
    crop_eye_phong,
    decode_eye_events_s2,
    rgb565_gray,
    round_half_away,
)

REVIEW_DIR = OUT / "s2_eye_audit" / "human_review_pack"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)
DIAG_SUBJS = [2, 3, 4, 5, 6, 7, 8, 9]
RECHECK_SUBJS = [10, 11, 12, 13, 14]


def find_interesting_clips_from_traces():
    """Mine 24 diverse 8-second clips (16 diag from subjs 2..9, 8 recheck from subjs 10..14) from S2 DEV traces."""
    candidates = defaultdict(list)  # subject -> list of (score, tag, key, t0, t1)
    for npz_path in sorted(TRACES_DIR.glob("*.npz")):
        key = npz_path.stem
        subj = int(key.split("-")[0])
        if subj == 1:
            continue
        d = np.load(npz_path)
        t = d["source_s"]
        p = d["p_closed_pair"]
        p36 = d["p_closed_36"]
        p42 = d["p_closed_42"]
        ear = d["ear_pair"]
        st = d["status_code"]
        valid = st == 0
        ev_info = decode_eye_events_s2(t, p, valid)

        def clip_bounds(c_t, t_max):
            t1_c = min(float(t_max) - 0.5, max(13.0, c_t + 4.0))
            t0_c = max(5.0, t1_c - 8.0)
            return t0_c, t1_c

        # 1. Long closures (>= 0.8s)
        for ev in ev_info["events"]:
            if ev["is_long"] and ev["completed"]:
                c_t = 0.5 * (ev["start_s"] + ev["end_s"])
                t0_c, t1_c = clip_bounds(c_t, t[-1])
                candidates[subj].append((10.0 + ev["observed_closed_s"], "long_closure", key, t0_c, t1_c))
                break

        # 2. Fast blinks (0.08..0.35s)
        for ev in ev_info["events"]:
            if ev["completed"] and 0.08 <= ev["observed_closed_s"] <= 0.35:
                c_t = 0.5 * (ev["start_s"] + ev["end_s"])
                t0_c, t1_c = clip_bounds(c_t, t[-1])
                candidates[subj].append((5.0, "fast_blink", key, t0_c, t1_c))
                break

        # 3. Eye disagreement (|p36 - p42| > 0.5)
        dis = valid & (np.abs(p36 - p42) > 0.5)
        if dis.sum() >= 3:
            idx = int(np.flatnonzero(dis)[dis.sum() // 2])
            t0_c, t1_c = clip_bounds(float(t[idx]), t[-1])
            candidates[subj].append((8.0, "eye_disagreement", key, t0_c, t1_c))

        # 4. No-face / edge drop
        nf = (st == 2) | (st == 1)
        if nf.sum() >= 3:
            idx = int(np.flatnonzero(nf)[nf.sum() // 2])
            t0_c, t1_c = clip_bounds(float(t[idx]), t[-1])
            candidates[subj].append((7.0, "no_face_or_edge", key, t0_c, t1_c))

        # 5. Low EAR with low p_closed (downward gaze / EAR vs CNN contrast)
        contrast = valid & (ear < 0.22) & (p < 0.30)
        if contrast.sum() >= 3:
            idx = int(np.flatnonzero(contrast)[contrast.sum() // 2])
            t0_c, t1_c = clip_bounds(float(t[idx]), t[-1])
            candidates[subj].append((6.0, "low_ear_open_cnn_contrast", key, t0_c, t1_c))

        # 6. 1-frame spike
        for ev in ev_info["events"]:
            if ev["completed"] and ev["n_valid_frames"] == 1:
                c_t = 0.5 * (ev["start_s"] + ev["end_s"])
                t0_c, t1_c = clip_bounds(c_t, t[-1])
                candidates[subj].append((4.0, "single_frame_spike", key, t0_c, t1_c))
                break

    selected = []
    def pick_from(subj_list, n_target, split_name):
        picked = []
        used_tags = set()
        # Pass 1: 1 clip per subject favoring diverse tags
        for s in subj_list:
            cands = sorted(candidates[s], key=lambda x: (x[1] not in used_tags, x[0]), reverse=True)
            if cands:
                best = cands[0]
                picked.append((split_name, s, best[1], best[2], best[3], best[4]))
                used_tags.add(best[1])
        # Pass 2: fill up to n_target with non-overlapping different tags
        for s in subj_list:
            if len(picked) >= n_target:
                break
            existing = [(p[3], p[4], p[5]) for p in picked if p[1] == s]
            for c in sorted(candidates[s], key=lambda x: x[0], reverse=True):
                if any(c[2] == ek and not (c[4] < et0 or c[3] > et1) for ek, et0, et1 in existing):
                    continue
                if any(p[1] == s and p[2] == c[1] for p in picked):
                    continue
                picked.append((split_name, s, c[1], c[2], c[3], c[4]))
                break
        return picked[:n_target]

    selected.extend(pick_from(DIAG_SUBJS, 16, "dev_diagnostic_2_3"))
    selected.extend(pick_from(RECHECK_SUBJS, 8, "dev_recheck_1_3"))
    return selected


def render_native_clip(clip_id, split_name, subj, tag, key, t0, t1, yunet_thr):
    """Run 100% NATIVE frame rate Phong pipeline on [t0, t1], save contact sheet + timeline plot + model events."""
    cv2.setNumThreads(1)
    pfld_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "pfld.onnx"))
    eye_net = cv2.dnn.readNetFromONNX(str(MODELS_DIR / "open_closed_eye_official.onnx"))
    ts = np.loadtxt(DATA / "timestamps" / f"{key}.txt")[:, -1] / 1000.0

    rows = []
    samples_for_sheet = []
    det = None
    w = h = dw = dh = 0

    with av.open(str(DATA / "videos_i8" / f"{key}.mp4")) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            st = float(ts[idx])
            if st < t0:
                continue
            if st > t1:
                break
            bgr = frame.to_ndarray(format="bgr24")
            if det is None:
                h, w = bgr.shape[:2]
                dw, dh = 640, round(h * 640 / w)
                det = cv2.FaceDetectorYN.create(str(MODELS_DIR / "face_detection_yunet_2026may.onnx"), "", (dw, dh), float(yunet_thr), 0.30, 5000)
            _, faces = det.detect(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA))
            n_faces = 0 if faces is None else len(faces)
            rec = {"t": st, "idx": idx, "valid": False, "p36": np.nan, "p42": np.nan, "pp": np.nan, "ear": np.nan, "status": "no_face" if n_faces == 0 else "multiple_faces"}
            crops = [None, None]
            if n_faces == 1:
                x, y, bw, bh = faces[0, :4] * np.array([w / dw, h / dh, w / dw, h / dh])
                x1, y1, x2, y2 = round_half_away(np.array([x, y, x + bw, y + bh]))
                side = 1.2 * max(x2 - x1, y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                a, b, c_, d = round_half_away(np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]))
                a, b, c_, d = max(0, a), max(0, b), min(w, c_), min(h, d)
                if c_ - a >= 2 and d - b >= 2:
                    rgb = cv2.cvtColor(cv2.resize(bgr[b:d, a:c_], (112, 112)), cv2.COLOR_BGR2RGB)
                    inp = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
                    pfld_net.setInput(inp)
                    pts = pfld_net.forward().reshape(68, 2)
                    if np.isfinite(pts).all():
                        pts = (pts * np.array([c_ - a, d - b]) + np.array([a, b])).astype(np.float32)
                        er = score_eyes_cv2(eye_net, bgr, pts)
                        gray = rgb565_gray(bgr)
                        crops = [crop_eye_phong(gray, pts[36:42])[0], crop_eye_phong(gray, pts[42:48])[0]]
                        if "p_closed_pair" in er and (not er["crop_edge_36"]) and (not er["crop_edge_42"]):
                            rec.update({"valid": True, "p36": er["p_closed_36"], "p42": er["p_closed_42"], "pp": er["p_closed_pair"], "ear": er["ear_pair"], "status": "clean"})
                        else:
                            rec["status"] = "edge_or_fail"
            rows.append(rec)
            samples_for_sheet.append((rec, crops))

    times = np.array([r["t"] for r in rows])
    pp = np.array([r["pp"] for r in rows])
    p36 = np.array([r["p36"] for r in rows])
    p42 = np.array([r["p42"] for r in rows])
    ear = np.array([r["ear"] for r in rows])
    valid = np.array([r["valid"] for r in rows])
    ev_info = decode_eye_events_s2(times, pp, valid)

    # Save 16-panel evenly spaced contact sheet
    if samples_for_sheet:
        pick_idx = np.linspace(0, len(samples_for_sheet) - 1, min(16, len(samples_for_sheet)), dtype=int)
        sheet = np.full((4 * 96, 4 * 185, 3), 245, dtype=np.uint8)
        for j, si in enumerate(pick_idx):
            rec, crops = samples_for_sheet[si]
            yy, xx = (j // 4) * 96, (j % 4) * 185
            lbl = f"{rec['t']:.2f}s p={rec['pp']:.2f} E={rec['ear']:.2f}" if rec["valid"] else f"{rec['t']:.2f}s {rec['status']}"
            cv2.putText(sheet, lbl, (xx + 4, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
            for k, cr in enumerate(crops):
                if cr is not None:
                    th = cv2.resize(cr, (64, 64), interpolation=cv2.INTER_NEAREST)
                    sheet[yy + 22 : yy + 86, xx + 10 + 78 * k : xx + 74 + 78 * k] = th[:, :, None]
        cv2.imwrite(str(REVIEW_DIR / f"{clip_id}_{key}_crops.jpg"), sheet)

    # Save timeline plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    ax1.plot(times, p36, lw=0.9, alpha=0.65, label="p_closed_36")
    ax1.plot(times, p42, lw=0.9, alpha=0.65, label="p_closed_42")
    ax1.plot(times, pp, lw=1.4, color="black", label="p_closed_pair")
    ax1.axhline(0.60, ls="--", color="red", lw=0.8, label="enter 0.60")
    ax1.axhline(0.40, ls="--", color="green", lw=0.8, label="exit 0.40")
    for ev in ev_info["events"]:
        ax1.axvspan(ev["start_s"], ev["end_s"], color="orange" if ev["is_long"] else "gold", alpha=0.25)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("p_closed")
    ax1.set_title(f"{clip_id} | {key} ({split_name}, {tag}) | dt={ev_info['nominal_dt_ms']:.1f}ms gap={ev_info['gap_limit_ms']:.1f}ms cov={ev_info['coverage_fraction']:.3f}")
    ax1.legend(loc="upper right", fontsize=7, ncol=3)
    ax2.plot(times, ear, lw=1.1, color="steelblue", label="EAR_pair (PFLD)")
    ax2.set_ylabel("EAR")
    ax2.set_xlabel("DROZY source time (s)")
    ax2.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(str(REVIEW_DIR / f"{clip_id}_{key}_timeline.png"), dpi=120)
    plt.close(fig)

    return ev_info


def main():
    t0 = time.perf_counter()
    proto = json.loads((OUT / "eye_protocol.json").read_text(encoding="utf-8"))
    yunet_thr = float(proto["locked_yunet_threshold"])
    clips = find_interesting_clips_from_traces()
    print(f"Selected {len(clips)} diverse DEV review clips (16 diag + 8 separate-person recheck).", flush=True)

    audit_rows = []
    clip_manifest = []
    for idx, (split_name, subj, tag, key, t0_s, t1_s) in enumerate(clips, start=1):
        clip_id = f"S2C{idx:02d}"
        ev_info = render_native_clip(clip_id, split_name, subj, tag, key, t0_s, t1_s, yunet_thr)
        clip_manifest.append({
            "clip_id": clip_id,
            "review_split": split_name,
            "subject": subj,
            "key": key,
            "mining_tag": tag,
            "start_s": round(t0_s, 3),
            "end_s": round(t1_s, 3),
            "nominal_dt_ms": ev_info["nominal_dt_ms"],
            "gap_limit_ms": ev_info["gap_limit_ms"],
            "coverage_fraction": ev_info["coverage_fraction"],
            "model_events_total": ev_info["n_events_total"],
            "model_events_long": ev_info["n_events_long_obs"],
            "crops_image": f"s2_eye_audit/human_review_pack/{clip_id}_{key}_crops.jpg",
            "timeline_plot": f"s2_eye_audit/human_review_pack/{clip_id}_{key}_timeline.png",
        })
        if ev_info["events"]:
            for ei, ev in enumerate(ev_info["events"], start=1):
                audit_rows.append({
                    "clip_id": clip_id,
                    "review_split": split_name,
                    "subject": subj,
                    "key": key,
                    "mining_tag": tag,
                    "clip_start_s": round(t0_s, 3),
                    "clip_end_s": round(t1_s, 3),
                    "event_idx": ei,
                    "label_origin": "model_candidate",
                    "model_start_s": ev["start_s"],
                    "model_end_s": ev["end_s"],
                    "model_completed": ev["completed"],
                    "model_obs_closed_s": ev["observed_closed_s"],
                    "model_bridged_unknown_s": ev["bridged_unknown_s"],
                    "model_is_long_ge800ms": ev["is_long"],
                    # Strictly BLANK human review columns (NEVER filled by machine!)
                    "human_review_status": "PENDING_HUMAN_REVIEW",
                    "human_confirmed_event": "",
                    "human_true_start_s": "",
                    "human_true_end_s": "",
                    "human_event_type": "",
                    "human_cause_if_false_positive": "",
                    "human_missed_events_in_clip": "",
                    "human_notes": "",
                })
        else:
            audit_rows.append({
                "clip_id": clip_id,
                "review_split": split_name,
                "subject": subj,
                "key": key,
                "mining_tag": tag,
                "clip_start_s": round(t0_s, 3),
                "clip_end_s": round(t1_s, 3),
                "event_idx": 0,
                "label_origin": "no_model_event_proposed",
                "model_start_s": "", "model_end_s": "", "model_completed": "",
                "model_obs_closed_s": "", "model_bridged_unknown_s": "", "model_is_long_ge800ms": "",
                "human_review_status": "PENDING_HUMAN_REVIEW",
                "human_confirmed_event": "", "human_true_start_s": "", "human_true_end_s": "",
                "human_event_type": "", "human_cause_if_false_positive": "",
                "human_missed_events_in_clip": "", "human_notes": "",
            })

    with (OUT / "eye_event_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    with (REVIEW_DIR / "clip_manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clip_manifest[0].keys()))
        w.writeheader()
        w.writerows(clip_manifest)

    guide = f"""# Hướng dẫn duyệt sự kiện mắt S2 (24 đoạn phát triển, nhịp khung gốc 15/30 fps)

**Trạng thái hiện tại:** Đã xuất đủ **{len(clip_manifest)} đoạn** (16 đoạn nhóm phát triển/tìm lỗi từ người 2–9; 8 đoạn nhóm kiểm lại riêng người từ người 10–14) tại nhịp gốc 15/30 fps với ảnh cắt mắt và đồ thị. Các cột người duyệt trong [eye_event_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/eye_event_audit.csv) đang để trống (`PENDING_HUMAN_REVIEW`); máy không tự ghi nhãn người.

## Quy tắc duyệt và ghép sự kiện (đã khóa trước khi chấm)

1. Mở ảnh chuỗi (`*_crops.jpg`) và đồ thị (`*_timeline.png`) trong thư mục `s2_eye_audit/human_review_pack/`, kèm video gốc `data/DROZY/videos_i8/{{key}}.mp4` khi cần xem kỹ chuyển động.
2. Với từng dòng đề xuất của máy (`label_origin = model_candidate`), điền:
   - `human_confirmed_event`: `yes` (đúng là nhắm/chớp), `no` (gọi nhầm), hoặc `unclear` (che khuất/kính lóa không thấy rõ).
   - `human_true_start_s`, `human_true_end_s`: mốc bắt đầu và kết thúc quan sát được bằng mắt người (giây nguồn).
   - `human_event_type`: `blink` (< 0,8 s), `long_closure` (≥ 0,8 s), `downward_gaze`, `glare`, `no_face`, `other`.
   - `human_cause_if_false_positive`: điền nguyên nhân nếu `no` (nhìn xuống, phản sáng kính, lệch PFLD, gai 1 khung).
3. **Bắt buộc ghi sự kiện máy bỏ sót (`human_missed_events_in_clip`):** nếu trong đoạn có lần nhắm/chớp thật mà máy không đề xuất, thêm dòng mới với `label_origin = human_added_missed_event` để tính đúng tỷ lệ bắt được (recall).
4. **Quy tắc ghép 1–1 khi tính điểm:** Một sự kiện máy chỉ ghép tối đa 1 sự kiện người duyệt khi khoảng thời gian giao nhau đạt ít nhất 50% độ dài sự kiện ngắn hơn (hoặc tâm sự kiện này nằm trong sự kiện kia). Đo sai số mốc bắt đầu/kết thúc, tỷ lệ bắt nhắm dài (mục tiêu kỹ thuật ban đầu ≥ 85% trong nhóm nhìn rõ) và số gọi nhầm mỗi phút quan sát.
5. **Tách riêng 2 nhóm:** Dùng 16 đoạn đầu (`dev_diagnostic_2_3`, người 2–9) nếu cần sửa lỗi bộ đọc mắt; chỉ mở 8 đoạn sau (`dev_recheck_1_3`, người 10–14) để kiểm lại sau khi khóa bản sửa.
"""
    (REVIEW_DIR / "HUONG_DAN_DUYET_MAT_S2.md").write_text(guide, encoding="utf-8")
    print(f"Done S2 human review pack ({len(clip_manifest)} clips, {len(audit_rows)} rows) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
