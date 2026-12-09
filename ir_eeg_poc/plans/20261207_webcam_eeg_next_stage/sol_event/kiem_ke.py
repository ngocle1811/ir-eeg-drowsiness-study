"""Kiểm kê cache và lập danh sách chấm mù. Chỉ đọc siêu dữ liệu của video."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
POC = HERE.parents[2]
OUT = POC / "outputs"
DATA = POC / "data/DROZY"
EARLY = OUT / "early_warning_01_20261111_run01"
TERRA = OUT / "teacher_student_current_O_20261118_run01/terra"
EYE = OUT / "eye_learning_20261117_run02/current_O_final"
V32 = OUT / "v3_2_pc_first_20261128"
V30 = V32 / "v30_human_review_and_landmarks"
V2 = OUT / "fullface_eeg_distill_v2_20261126_run01"
STUDY = OUT / "camera_eeg_target_study_20261125_run01"
PREVIOUS = OUT / "eeg_teacher_external_20261206_run04/research/NEXT_STEP_REVIEW.txt"
RUN04_REPORT = OUT / "eeg_teacher_external_20261206_run04/report/BAO_CAO_THAY_EEG_RUN04.txt"
SEEK_PROTOCOL = V30 / "V30_LABELING_AND_MATCHING_PROTOCOL.md"
BLIND = HERE / "cham_mu"
PRIVATE = HERE / "chi_dieu_phoi"
INPUT_HASHES = {}
DURATION = 24.0
SEED = 20261207
RULE = {
    "loai_dich": "nham_mat_hai_ben",
    "nguong_lien_tuc_chinh_s": 1.0,
    "nguong_lien_tuc_do_nhay_s": 1.2,
    "khoang_bao_truoc_s": 10.0,
    "gap_nguon_toi_da_s": 0.20,
    "dong_ho_thoi_luong": "giây nguồn sau khi ghép theo khung",
    "khong_du_bien_hoac_khoang_khong_ro": "unknown",
    "khong_chon_nguong_sau_khi_xem_ket_qua": True,
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def note(path):
    if path not in INPUT_HASHES:
        INPUT_HASHES[path] = sha(path)


def read_json(path):
    note(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    note(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_npz(path, names):
    note(path)
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in names}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def actor(key):
    return int(key.split("-")[0])


def number(value):
    return round(float(value), 6)


def coverage_rows(rows, key):
    keys = {r[key] for r in rows}
    return {"so_hang": len(rows), "so_phien": len(keys), "so_nguoi": len({actor(k) for k in keys})}


def label_counts(rows, key, label):
    by = defaultdict(Counter)
    for row in rows:
        by[row[key]][row[label] or "chưa có nhãn"] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(by.items())}


def groups(rows, key, a, b):
    """Ghép các ô liền mép theo phiên. Mỗi nhóm vẫn là cụm đoạn, không phải đợt sinh lý."""
    merged = []
    for row in sorted(rows, key=lambda x: (x[key], float(x[a]), float(x[b]))):
        k, start, end = row[key], float(row[a]), float(row[b])
        if merged and merged[-1]["phien"] == k and merged[-1]["het_s"] == start:
            merged[-1]["het_s"] = end
            merged[-1]["so_o"] += 1
        else:
            merged.append(dict(phien=k, dau_s=start, het_s=end, so_o=1))
    return merged


def merge_intervals(intervals):
    union = []
    for start, end in sorted(intervals):
        if union and start <= union[-1][1]:
            union[-1][1] = max(union[-1][1], end)
        else:
            union.append([start, end])
    return union


def raw_video_catalog():
    result = []
    for row in read_csv(EARLY / "source_catalog.csv"):
        path = DATA / "videos_i8" / f"{row['source_key']}.mp4"
        exists = path.is_file()
        result.append({"phien": row["source_key"], "video_goc": path.as_posix(), "co_tep": exists,
                       "kich_thuoc_khop_kiem_ke_cu": exists and path.stat().st_size == int(row["video_bytes"])})
    assert len({r["phien"] for r in result}) == len(result)
    return result


def load_players(labels):
    by_session = {r["session_id"]: r["time_map_file"] for r in labels}
    players = {}
    audit = []
    for record in read_json(EARLY / "source_time_checks.json"):
        session, key = record["session_id"], record["source_key"]
        mapping = read_json(EARLY / by_session[session])
        frame_source = np.array([f["source_seconds"] for f in mapping["frames"]])
        frames_player = np.array([f["player_pts"] for f in mapping["frames"]])
        frames_original = np.array([f["original_pts"] for f in mapping["frames"]])
        np.testing.assert_array_equal([f["decoded_id"] for f in mapping["frames"]], np.arange(len(frame_source)))
        assert len(frame_source) == record["timestamp_rows"] == record["player_decoded_frames"]
        assert np.all(np.diff(frame_source) > 0) and np.all(np.diff(frames_player) > 0)
        np.testing.assert_allclose(frames_player, frame_source - frame_source[0], atol=.00051, rtol=0)
        np.testing.assert_allclose(frame_source[-1], record["duration_source_seconds"], atol=.001, rtol=0)
        path = Path(record["player_file"])
        players[key] = {"path": path, "source": frame_source, "player": frames_player,
                        "original": frames_original, "map": EARLY / by_session[session],
                        "gaps": [(g["start"], g["end"]) for g in mapping["missing_ranges"]
                                 if g["reason"] == "timestamp_gap"]}
        audit.append({"phien": key, "video_sach": path.as_posix(), "co_tep": path.is_file(),
                      "video_goc": (DATA / "videos_i8" / f"{key}.mp4").as_posix(),
                      "map": str((EARLY / by_session[session]).relative_to(POC)),
                      "khung": len(frame_source), "nguon_giay_dau_cuoi": [number(frame_source[0]), number(frame_source[-1])],
                      "chenh_lech_giua_last_pts_goc_va_nguon_s": number(frames_original[-1] - frame_source[-1]),
                      "gap_nhat_ky_cu": record["gap_count"],
                      "da_xac_minh_khung_o_luot_cu": record["status"] == "verified_all_frames_and_hashes"})
    return players, audit


def load_caches():
    e = read_npz(V2 / "p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz",
                 ("sample_ids", "keys", "X_eeg_raw", "X_eog_raw", "fc_sample_ids", "fc_eeg_m0", "fc_eog_m0"))
    manifest = {r["sample_id"]: r for r in read_csv(V32 / "v2_ref_snapshot/sample_manifest_v2.csv")}
    sync = {r["key"]: r for r in read_csv(STUDY / "sync_audit.csv")}
    eeg, eog = e["X_eeg_raw"], e["X_eog_raw"]
    assert eeg.shape[1:] == (2, 10, 5, 384) and eog.shape[1:] == (2, 10, 2, 384)
    assert e["fc_eeg_m0"].shape == (len(e["fc_sample_ids"]), 287)
    assert e["fc_eog_m0"].shape == (len(e["fc_sample_ids"]), 17)
    intervals = defaultdict(lambda: {"EEG": [], "EOG": []})
    offsets = {}
    excluded_eog = []
    for i, sid in enumerate(e["sample_ids"]):
        row = manifest[sid]
        key = row["key"]
        assert row["task"] == "M1a_assess" and e["keys"][i] == key
        assert row["eligible_joint_eeg_mode0"] == "True" and sync[key]["cam_ok"] == "True"
        t = int(row["input_end_s"])
        assert t - int(row["input_start_s"]) == 60
        offset = float(row["cam_offset_ms"]) / 1000
        offsets[key] = offset
        assert float(sync[key]["cam_med_ms"]) / 1000 == offset
        for half in (0, 1):
            end = int(np.floor((t - 30 * (1 - half) + offset) * 128))
            if np.isfinite(eeg[i, half]).all():
                intervals[key]["EEG"].append((end - 3840, end))
            if np.isfinite(eog[i, half]).all() and row["eligible_joint_psg_mode0"] == "True":
                intervals[key]["EOG"].append((end - 3840, end))
        if row["eligible_joint_psg_mode0"] != "True":
            excluded_eog.append(str(sid))
    inventory = {
        "cua_so_song_60s": len(e["sample_ids"]), "so_phien_co_song": len(intervals),
        "so_nguoi_co_song": len({actor(k) for k in intervals}), "tan_so_cache_Hz": 128,
        "kenh_EEG": ["Fz", "Cz", "C3", "C4", "Pz"], "kenh_EOG": ["EOG-V", "EOG-H"],
        "song_luu": "X_eeg_raw và X_eog_raw là khối đã lọc một chiều và giảm tần. Mỗi phút có 2 nửa, mỗi nửa có 10 khối 3 giây.",
        "dong_ho": "end128=floor((giây nguồn + cam_offset_ms/1000)*128), mốc cuối không gồm. Đo tập chỉ số được lưu, không xác nhận mất mẫu thiết bị.",
        "so_cua_so_tong_hop_30s": len(e["fc_sample_ids"]), "so_dac_trung_EEG_EOG_moi_cua_so": [287, 17],
        "gioi_han": "Đặc trưng tổng hợp 30 giây không định vị được mốc từng giây. EOG chỉ được tính phủ nếu phút qua cờ PSG cũ.",
        "phut_khong_qua_co_PSG": excluded_eog,
        "dong_bo_Cam_Sync_phat_trien": {"tong": len(sync), "dat_cam_ok": sum(x["cam_ok"] == "True" for x in sync.values()),
                                      "dat_joint_sync_cu": sum(x["joint_sync_ok"] == "True" for x in sync.values())},
        "phien_4_2": {k: sync["4-2"][k] for k in ("cam_ok", "cam_med_ms", "cam_p95_ms", "cam_uniq")},
    }
    return intervals, offsets, sync, inventory


def wave_coverage(key, a, b, intervals, offsets):
    if key not in intervals:
        return {"EEG": 0.0, "EOG": 0.0}
    lo, hi = [int(np.floor((t + offsets[key]) * 128)) for t in (a, b)]
    return {kind: number(sum(max(0, min(hi, y) - max(lo, x))
                            for x, y in merge_intervals(spans)) / (hi - lo))
            for kind, spans in intervals[key].items()}


def read_traces(keys):
    result = {}
    for key in keys:
        file = V2 / f"p1_fullface/traces/{key}.npz"
        if file.is_file():
            result[key] = read_npz(file, ("source_s", "status_code", "p_closed_pair", "mar_outer", "pitch_proxy"))
    return result


def camera_diagnostic(traces, key, a, b):
    data = traces.get(key)
    if data is None:
        return None
    selected = (data["source_s"] >= a) & (data["source_s"] < b)
    n = int(selected.sum())
    valid = selected & (data["status_code"] == 0)
    return {"so_khung_cache": n, "so_khung_status_0": int(valid.sum()),
            "ty_le_khung_status_0": number(valid.sum() / n) if n else None,
            "so_gia_tri_huu_han_tren_khung_hop_le": {
                name: int(np.isfinite(data[name][valid]).sum()) for name in ("p_closed_pair", "mar_outer", "pitch_proxy")}}


def verify_legacy(labels, intervals, offsets):
    runs = read_csv(EARLY / "o2_runs.csv")
    usable = [x for x in labels if x["label_current_usable"] == "True" and x["annotation_status"] == "completed"]
    pos = [x for x in usable if x["observer_O"] == "O2"]
    recomputed = groups(pos, "source_key", "source_start_seconds", "source_end_seconds")
    published = [(r["source_key"], float(r["start_seconds"]), float(r["end_seconds"]), int(r["O2_segment_count"]))
                 for r in runs]
    assert sorted(published) == sorted(tuple(x.values()) for x in recomputed)
    near = {(r["source_key"], float(r["source_start_seconds"])): r["observer_O"] for r in usable}
    bounds = []
    for r in runs:
        key, a, b = r["source_key"], float(r["start_seconds"]), float(r["end_seconds"])
        left, right = near.get((key, a - 5)) in ("O0", "O1"), near.get((key, b)) in ("O0", "O1")
        assert (left, right) == (r["onset_observed"] == "True", r["end_observed"] == "True")
        bounds.append({"id_cum_cu": r["run_id"], "phien": key, "dau_o_s": a, "het_o_s": b,
                       "o_khong_O2_ke_trai": left, "o_khong_O2_ke_phai": right,
                       "o_ke_hai_ben": left and right, "gap_trong_cum_cu": int(r["source_gaps_in_run"]),
                       "phu_song_dau_o_cong_tru_10s": wave_coverage(key, a - 10, a + 10, intervals, offsets),
                       "phu_song_cum_cong_dem_2s": wave_coverage(key, a - 2, b + 2, intervals, offsets)})
    counts = {
        **coverage_rows(labels, "source_key"), "trang_thai": dict(Counter(x["annotation_status"] for x in labels)),
        "nhan_dung_duoc": len(usable), "O_theo_phien": label_counts(usable, "source_key", "observer_O"),
        "O2": coverage_rows(pos, "source_key"),
        "O2_so_giay_o": sum(float(r["source_end_seconds"]) - float(r["source_start_seconds"]) for r in pos),
        "O2_theo_nguoi": dict(Counter(actor(r["source_key"]) for r in pos)),
        "so_cum": len(bounds), "so_cum_co_san_bien_trai_luoi": sum(r["o_khong_O2_ke_trai"] for r in bounds),
        "so_cum_co_san_bien_phai_luoi": sum(r["o_khong_O2_ke_phai"] for r in bounds),
        "so_cum_co_san_hai_bien_luoi": sum(r["o_ke_hai_ben"] for r in bounds),
        "so_cum_sach_gap_theo_cache_cu": sum(r["gap_trong_cum_cu"] == 0 for r in bounds),
        "so_cum_o2_co_nhan_su_kien_doc_lap": 0,
        "ghi_chu": "Biên lưới 5 giây chỉ là biên cụm nhãn. Không được dùng làm mốc bắt đầu/kết thúc hành vi.",
    }
    for field in ("phu_song_dau_o_cong_tru_10s", "phu_song_cum_cong_dem_2s"):
        keep = [r for r in bounds if r[field] == {"EEG": 1, "EOG": 1}]
        counts[f"{field}_du"] = coverage_rows(keep, "phien")
    return counts, bounds, usable


def verify_other_o():
    labels = read_csv(EYE / "all_label_windows.csv")
    pred = read_csv(TERRA / "b/predictions.csv")
    cov = read_csv(TERRA / "coverage_windows.csv")
    f = read_npz(TERRA / "b/features.npz", ("window_ids", "subjects", "labels", "raw16", "eeg25", "indices"))
    by_id = {r["window_id"]: r for r in labels}
    cov_id = {r["window_id"]: r for r in cov}
    assert len(by_id) == len(labels) and len(cov_id) == len(cov)
    for i, row in enumerate(pred):
        key = row["window_id"]
        saved, original = cov_id[key], by_id[key]
        assert saved["eligible"] == "True" and row["key"] == saved["key"] == original["key"]
        assert f["window_ids"][i] == key and f["subjects"][i] == int(row["subject"])
        assert f["labels"][i] == int(row["label"]) == int(saved["label"]) == int(original["label"])
        assert float(saved["history_end_s"]) == float(original["end"])
        assert float(saved["history_end_s"]) - float(saved["history_start_s"]) == 30
    assert len(pred) == len(f["labels"]) == sum(r["eligible"] == "True" for r in cov)
    disagreement = [{**by_id[r["window_id"]], "raw16_alert": r["raw16_alert"],
                     "raw16_eeg25_alert": r["raw16_eeg25_alert"]}
                    for r in pred if r["raw16_alert"] != r["raw16_eeg25_alert"]]
    rich = {name: {**coverage_rows(seq, "key"), "O_theo_phien": label_counts(seq, "key", "label"),
                   "O2": coverage_rows([x for x in seq if x["label"] == "2"], "key"),
                   "O2_theo_nguoi": dict(Counter(actor(x["key"]) for x in seq if x["label"] == "2"))}
            for name, seq in (("eye_windows_mo_rong", labels), ("terra_da_kiem_nguon", cov), ("terra_da_cham_diem", pred))}
    rich["eye_windows_mo_rong"]["so_cum_o_lien_nhau"] = len(groups(
        [r for r in labels if r["label"] == "2"], "key", "start", "end"))
    rich["terra_da_cham_diem"]["so_cum_o_lien_nhau_trong_tap_con"] = len(groups(
        [by_id[r["window_id"]] for r in pred if r["label"] == "2"], "key", "start", "end"))
    rich["terra_da_cham_diem"]["ma_tran_cache"] = {"camera_mat_RAW16": list(f["raw16"].shape),
                                                  "EEG25": list(f["eeg25"].shape)}
    rich["terra_da_cham_diem"]["O2_bo_sot_camera_va_ghep_EEG"] = [
        sum(r["label"] == "2" and r[k] == "0" for r in pred) for k in ("raw16_alert", "raw16_eeg25_alert")]
    rich["terra_da_cham_diem"]["O0_bao_nham_camera_va_ghep_EEG"] = [
        sum(r["label"] == "0" and r[k] == "1" for r in pred) for k in ("raw16_alert", "raw16_eeg25_alert")]
    rich["terra_bat_dong"] = {**coverage_rows(disagreement, "key"),
                              "O_theo_phien": label_counts(disagreement, "key", "label")}
    rich["ghi_chu"] = "Nguồn lồng nhau và có phạm vi khác nhau. Không cộng số đoạn giữa các nguồn. Chia cụm từ tập con có thể bị cắt do chọn đoạn."
    return rich, disagreement


def scan_expressions(players, labels, intervals, offsets):
    by_session = {x["session_id"]: x["source_key"] for x in labels}
    rows = read_json(EARLY / "expression_labels.json")
    outs = []
    for r in rows:
        key = by_session[r["session_id"]]
        player = players[key]
        i, j = r.get("onset_frame"), r.get("offset_frame")
        a, b = r.get("start", r["proposed_start"]), r.get("end", r["proposed_end"])
        frame_ids = isinstance(i, int) and isinstance(j, int) and 0 <= i <= j < len(player["source"])
        exact = bool(frame_ids and np.allclose(player["source"][[i, j]], [a, b], atol=.001, rtol=0))
        outs.append({"phien": key, "trang_thai": r["status"], "loai": r["type"], "id_cu": r["id"],
                     "nguon_bien": r["boundary_source"], "dau_s": a, "het_s": b, "moc_khung_khop": exact,
                     "phu_song_cua_so": wave_coverage(key, a - 10, b + 10, intervals, offsets)})
    return outs


def timestamp_arrays(key):
    path = DATA / "timestamps" / f"{key}.txt"
    note(path)
    tab = np.loadtxt(path)
    wall = tab[:, 3] * 3600 + tab[:, 4] * 60 + tab[:, 5]
    v30 = wall - wall[0]
    elapsed = tab[:, -1] / 1000
    assert np.all(np.diff(v30) >= 0) and np.all(np.diff(elapsed) > 0)
    return v30, elapsed


def seed_key(*parts):
    return hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()


def add_sampling_window(existing, player, key, center, category, evidence, marker):
    # Một khoảng 24 giây cho mọi ứng viên ngắn. Xê dịch đích kín 1–3 giây theo mã cố định.
    shift = int(seed_key(key, center, category)[:4], 16) % 7 - 3
    first, last = player["source"][[0, -1]]
    start = number(np.clip(center - DURATION / 2 + shift, first, last - DURATION))
    end = start + DURATION
    if any(r["phien"] == key and max(start, r["dau_s"]) < min(end, r["het_s"]) for r in existing):
        return False
    if not player["path"].is_file() or any(not (start < x < end) for x in marker):
        return False
    existing.append({"phien": key, "dau_s": start, "het_s": number(end), "nhom_chon": category,
                     "bang_chung_chon_kin": evidence, "player": player})
    return True


def select_short(players, bounds, usable, expressions, disagreements, locked_c):
    chosen = []
    # Các đoạn dài (gói C) cũng tham gia chống trùng giờ.
    already = locked_c.copy()
    selected = []

    def take(candidates, quota, category):
        for key, center, evidence, markers in candidates:
            if len(selected) == quota:
                break
            if add_sampling_window(already, players[key], key, center, category, evidence, markers):
                selected.append(already[-1])
        if len(selected) < quota:
            raise ValueError(f"Thiếu đoạn cho nhóm {category}: {len(selected)}/{quota}")
        chosen.extend(selected)
        selected.clear()

    for key, quota in (("1-3", 1), ("4-2", 2), ("4-3", 4)):
        picks = [r for r in bounds if r["phien"] == key and r["o_ke_hai_ben"]]
        picks.sort(key=lambda x: (x["phu_song_cum_cong_dem_2s"] != {"EEG": 1, "EOG": 1},
                                  x["gap_trong_cum_cu"] > 0, x["het_o_s"] - x["dau_o_s"] > 10,
                                  seed_key(x["id_cum_cu"])))
        candidates = []
        for row in picks:
            a, b = row["dau_o_s"], row["het_o_s"]
            markers = (a, b) if b - a <= 10 else (a,)
            candidates.append((key, sum(markers) / len(markers), row, markers))
        take(candidates, quota, "cum_luoi_cu")
    for label, keys in (("O0", ("1-2", "2-1", "6-1")), ("O1", ("1-3", "4-3", "6-1"))):
        for key in keys:
            picks = [r for r in usable if r["source_key"] == key and r["observer_O"] == label]
            picks.sort(key=lambda r: (int(r["source_gap_count"]), seed_key(r["task_id"])))
            take([(key, (float(r["source_start_seconds"])+float(r["source_end_seconds"]))/2,
                   {"id_o_cu": r["task_id"], "nhan_o_cu": label}, ()) for r in picks], 1, f"doan_cu_{label}")
    for kind, status, key in (("head_nod", "rejected", "6-1"), ("head_nod", "rejected", "4-2"),
                              ("eye_closed", "confirmed", "4-3"), ("yawn", "confirmed", "4-3")):
        picks = [r for r in expressions if (r["loai"], r["trang_thai"], r["phien"]) == (kind, status, key)]
        picks.sort(key=lambda r: seed_key(r["id_cu"]))
        take([(key, (r["dau_s"] + r["het_s"])/2, r, (r["dau_s"], r["het_s"])) for r in picks],
             1, "goi_y_bieu_hien_de_nham")
    for key, quota in (("2-1", 1), ("6-1", 1), ("4-3", 2)):
        picks = sorted((r for r in disagreements if r["key"] == key), key=lambda r: seed_key(r["window_id"]))
        take([(key, (float(r["start"]) + float(r["end"]))/2,
               {k: r[k] for k in ("window_id", "label", "raw16_alert", "raw16_eeg25_alert")}, ()) for r in picks],
             quota, "bat_dong_cu")
    return chosen


def existing_c():
    note(V32 / "code/v30_export_events_and_review_packs.py")
    fa = read_csv(V30 / "pack_c_rater_A_blind.csv")
    fb = read_csv(V30 / "pack_c_rater_B_blind.csv")
    assert fa == fb and all(r["human_review_status"] == "PENDING_HUMAN_REVIEW" for r in fa)
    media = {x["blind_clip_id"]: x for x in fa}
    hidden = read_csv(V30 / "pack_c_machine_alarms_DO_NOT_OPEN_BEFORE_RATING.csv")
    previous_index = read_json(PRIVATE / "chi_muc_media_da_kiem.json")["tep"]
    outputs = []
    for row in hidden:
        key, media_id = row["session"], row["blind_clip_id"]
        a, b = float(row["start_s"]), float(row["end_s"])
        path = V30 / media[media_id]["clip_mp4_rel"]
        assert path.is_file() and b - a == float(media[media_id]["duration_s"]) == 120
        relative_clock, elapsed = timestamp_arrays(key)
        stride = 2 if 1 / max(np.median(np.diff(relative_clock)), .001) > 22 else 1
        idx = np.flatnonzero((relative_clock >= a) & (relative_clock <= b) &
                             (np.arange(len(elapsed)) % stride == 0))
        printed = np.array([f"{t - a:.2f}" for t in relative_clock[idx]])
        assert len(idx) > 0
        # Lượt đầu đã kiểm chỉ mục container. Dùng bản đã lưu và stat, không mở video.
        cached = previous_index[path.name]
        assert cached["kich_thuoc_byte"] == path.stat().st_size
        assert cached["so_khung"] == len(idx) and cached["fps"] == 15 and cached["bat_dau_pts_s"] == 0
        play_duration = cached["thoi_luong_phat_s"]
        assert abs(play_duration - len(idx) / 15) <= 1e-6
        difference = elapsed[idx] - relative_clock[idx]
        outputs.append({"phien": key, "dau_s": float(elapsed[idx[0]]), "het_s": float(elapsed[idx[-1]]),
                        "nhom_chon": "video_lien_tuc_da_luu", "duong_video": path.as_posix(),
                        "bang_chung_chon_kin": row, "goc_dong_ho_in_s": a, "so_khung_du_kien": len(idx),
                        "stride": stride, "lech_nguon_tru_dong_ho_xuat_min_max_s": [number(difference.min()), number(difference.max())],
                        "so_moc_in_lap": len(printed) - len(np.unique(printed)),
                        "khoang_trong_nguon_toi_da_s": number(np.diff(elapsed[idx]).max()),
                        "thoi_luong_danh_nghia_s": b-a, "thoi_luong_phat_s": play_duration,
                        "ma_khung_nguon_theo_thu_tu_phat": idx.tolist()})
    assert len(outputs) == len(media) == 12
    return outputs


def validate_review_sheets(paths):
    """Kiểm tra hai phiếu đã xem xong. Không cần đọc khóa riêng."""
    from jsonschema import Draft202012Validator

    schema = read_json(BLIND / "schema_nhan.json")
    validator = Draft202012Validator(schema)
    handoff = read_json(BLIND / "danh_sach.json")
    identities = []
    for which, path in zip(("A", "B"), paths, strict=True):
        payload = read_json(path)
        validator.validate(payload)
        assert payload["luot"] == which and payload["nguoi_cham"].strip()
        identities.append(payload["nguoi_cham"].strip().casefold())
        rows = payload["doan"]
        assert len({row["ma_doan"] for row in rows}) == len(rows) == len(handoff["doan"])
        assert set(row["ma_doan"] for row in rows) == set(handoff["doan"])
        for row in rows:
            clip = handoff["doan"][row["ma_doan"]]
            start, end = clip["dau_xem_s"], clip["het_xem_s"]
            assert row["trang_thai"] != "pending", row["ma_doan"]
            for interval in row["su_kien"] + row["khoang_loai"]:
                a, b = interval["dau_s"], interval["het_s"]
                # Sai số làm tròn của trình phát khi ghi đến 0,01 giây.
                assert all(t is None or start - .006 <= t <= end + .006 for t in (a, b)), row["ma_doan"]
                assert a is None or b is None or a < b, row["ma_doan"]
        print(f"Phiếu {which}: {len(rows)} đoạn, hợp lệ về biểu mẫu và mốc trình phát.", flush=True)
    assert len(set(identities)) == 2, "Hai phiếu phải có hai mã người khác nhau."
    print("Đạt kiểm tra kỹ thuật. Chưa tính đồng thuận hoặc đối chiếu nhãn cũ.")


def make_handoff(short, continuous, traces, intervals, offsets, sync):
    clips, keys = {}, {}
    items = sorted(short + continuous, key=lambda r: seed_key(r["phien"], r["dau_s"], r["het_s"]))
    for i, item in enumerate(items, 1):
        clip = f"EV{i:03d}"
        key, a, b = item["phien"], item["dau_s"], item["het_s"]
        private = {k: v for k, v in item.items() if k != "player"}
        if "player" in item:
            location = item["player"]
            start_play, end_play = [number(x - location["source"][0]) for x in (a, b)]
            p = location["path"].as_posix()
            clips[clip] = {"video": p, "dong_ho_ghi_moc": "giây của trình phát", "dau_xem_s": start_play,
                           "het_xem_s": end_play, "thoi_luong_danh_nghia_s": DURATION}
            private["doi_dong_ho"] = {"kieu": "player_pts", "bang_khung": str(location["map"].relative_to(POC)),
                                      "cong_vao_player_s_thanh_nguon_s": number(location["source"][0])}
            private["gap_nguon_trong_doan_s"] = [g for g in location["gaps"] if max(a, g[0]) < min(b, g[1])]
        else:
            clips[clip] = {"video": item["duong_video"], "dong_ho_ghi_moc": "giây của trình phát; bỏ qua chữ in trong ảnh",
                           "dau_xem_s": 0.0, "het_xem_s": number(item["thoi_luong_phat_s"]),
                           "thoi_luong_danh_nghia_s": 120.0}
            private["doi_dong_ho"] = {
                "kieu": "khung_phat_CFR_15Hz",
                "bang_khung": str((DATA / f"timestamps/{key}.txt").relative_to(POC)),
                "cong_thuc": "Với mốc nằm trên khung, làm tròn 15 × giây trình phát về chỉ số gần nhất. Tra ma_khung_nguon_theo_thu_tu_phat rồi lấy elapsedtime/1000 theo số hàng nguồn. Bỏ qua chữ in bị lặp.",
            }
        private["camera_cache"] = camera_diagnostic(traces, key, a, b)
        private["song_quanh_toan_doan"] = wave_coverage(key, a, b, intervals, offsets)
        private["dong_bo"] = {k: sync[key][k] for k in ("cam_ok", "cam_p95_ms", "cam_uniq", "joint_sync_ok")} if key in sync else None
        keys[clip] = private
    for row in clips.values():
        path = Path(row["video"])
        assert path.is_file()
        assert path.parent in {p["player"]["path"].parent for p in short} | {
            V30 / "pack_c_continuous_2min/blind_clips"
        }
        assert all(word not in path.name.lower() for word in ("o2", "eeg", "overlay", "alarms", "predictions"))
    order_a, order_b = list(clips), list(clips)
    random.Random(SEED + 1).shuffle(order_a)
    random.Random(SEED + 2).shuffle(order_b)
    assert order_a != order_b and set(order_a) == set(order_b)
    return {"phien_ban": 1, "doan": clips, "thu_tu_A": order_a, "thu_tu_B": order_b}, keys


def verify_packet(handoff, keys, players, sheets):
    """Đối chiếu schema, đường video và toàn bộ các khung trong mỗi đoạn qua siêu dữ liệu."""
    from jsonschema import Draft202012Validator

    schema = read_json(BLIND / "schema_nhan.json")
    Draft202012Validator.check_schema(schema)
    assert schema["x-quy_tac_su_kien"] == RULE
    validator = Draft202012Validator(schema)
    assert len(handoff["doan"]) == len(keys) == 33
    assert set(handoff["doan"]) == set(keys)
    for sheet in sheets:
        validator.validate(sheet)
        order = handoff[f"thu_tu_{sheet['luot']}"]
        assert [row["ma_doan"] for row in sheet["doan"]] == order and set(order) == set(keys)
        assert all(row["trang_thai"] == "pending" and not row["su_kien"] and not row["khoang_loai"]
                   for row in sheet["doan"])
    assert handoff["thu_tu_A"] != handoff["thu_tu_B"]
    rows = {}
    for clip, view in handoff["doan"].items():
        video_path = Path(view["video"])
        assert video_path.is_file() and video_path.stat().st_size > 0
        entry = keys[clip]
        kind = entry["doi_dong_ho"]["kieu"]
        if kind == "player_pts":
            mapping = players[entry["phien"]]
            source, play = mapping["source"], mapping["player"]
            i, j = np.searchsorted(play, [view["dau_xem_s"], view["het_xem_s"]])
            source_rows = np.arange(i, j)
            independent = np.flatnonzero((source >= entry["dau_s"]) & (source < entry["het_s"]))
            np.testing.assert_array_equal(source_rows, independent)
            from_source = np.searchsorted(source, source[source_rows])
            back = np.searchsorted(play, play[from_source])
            formula_error = float(np.max(np.abs(
                play[source_rows] + entry["doi_dong_ho"]["cong_vao_player_s_thanh_nguon_s"]
                - source[source_rows])))
            assert formula_error <= .00051
            np.testing.assert_array_equal(back, source_rows)
            first_play, last_play = play[source_rows][[0, -1]]
        else:
            assert kind == "khung_phat_CFR_15Hz"
            wall, source = timestamp_arrays(entry["phien"])
            source_rows = np.array(entry["ma_khung_nguon_theo_thu_tu_phat"], dtype=int)
            start = entry["goc_dong_ho_in_s"]
            selected = np.flatnonzero((wall >= start) & (wall <= start + entry["thoi_luong_danh_nghia_s"]) &
                                      (np.arange(len(wall)) % entry["stride"] == 0))
            np.testing.assert_array_equal(source_rows, selected)
            frame = np.arange(len(source_rows))
            play = frame / 15
            np.testing.assert_array_equal(np.rint(play * 15).astype(int), frame)
            original = np.searchsorted(source, source[source_rows])
            np.testing.assert_array_equal(original, source_rows)
            back = np.searchsorted(source_rows, original)
            np.testing.assert_array_equal(back, frame)
            assert abs(view["het_xem_s"] - len(frame) / 15) <= 1e-6
            np.testing.assert_array_equal(source[source_rows][[0, -1]], [entry["dau_s"], entry["het_s"]])
            formula_error = 0.0
            first_play, last_play = play[[0, -1]]
        assert len(source_rows) >= 2 and np.all(np.diff(source_rows) > 0)
        rows[clip] = {"song_anh_co_tep": True, "kieu_dong_ho": kind, "so_khung_kiem_hai_chieu": len(source_rows),
                      "khung_nguon_dau_cuoi_0base": source_rows[[0, -1]].tolist(),
                      "pts_dau_cuoi_s": [number(first_play), number(last_play)],
                      "nguon_dau_cuoi_s": source[source_rows][[0, -1]].tolist(),
                      "sai_so_cong_thuc_player_s": number(formula_error),
                      "gap_nguon_lon_nhat_s": number(np.diff(source[source_rows]).max()),
                      "trung_chi_so_sau_hai_chieu": True}
    return {
        "schema_hop_le": True, "so_phieu_mau_hop_le": len(sheets), "so_doan_dat": len(rows),
        "so_duong_video_khac_nhau": len({x["video"] for x in handoff["doan"].values()}),
        "tong_so_khung_kiem_hai_chieu": sum(x["so_khung_kiem_hai_chieu"] for x in rows.values()),
        "video_mo_lai": 0,
        "gioi_han": "Khung → giây nguồn → đúng khung, và thời gian khung trình phát → đúng hàng nguồn. Kiểm theo bảng khung và chỉ mục cũ. Không xác nhận hình ảnh hoặc độ rõ của biên bằng phép này.",
        "theo_ma_EV": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kiem", action="store_true", help="Tính lại và đối chiếu tệp hiện có, không ghi đè.")
    mode.add_argument("--kiem-phieu", type=Path, nargs=2, metavar=("PHIEU_A", "PHIEU_B"),
                      help="Chỉ kiểm cấu trúc và mốc của hai phiếu đã chấm, không mở khóa riêng.")
    args = parser.parse_args()
    if args.kiem_phieu:
        validate_review_sheets(args.kiem_phieu)
        return
    note(PREVIOUS)
    note(RUN04_REPORT)
    note(SEEK_PROTOCOL)
    note(Path(__file__))
    catalog = raw_video_catalog()
    labels = read_csv(EARLY / "label_inventory.csv")
    players, player_audit = load_players(labels)
    intervals, offsets, sync, cache_inventory = load_caches()
    old, bounds, usable = verify_legacy(labels, intervals, offsets)
    other, disagreements = verify_other_o()
    expressions = scan_expressions(players, labels, intervals, offsets)
    continuous = existing_c()
    machine_events = read_csv(V30 / "v30_m2b_events_log.csv")
    machine_types = {kind: coverage_rows([x for x in machine_events if x["event_kind"] == kind], "session")
                     for kind in sorted({x["event_kind"] for x in machine_events})}
    short = select_short(players, bounds, usable, expressions, disagreements, continuous)
    traces = read_traces({x["phien"] for x in continuous + short} | {x["phien"] for x in bounds})
    handoff, key = make_handoff(short, continuous, traces, intervals, offsets, sync)
    def sheet(which):
        return {"phien_ban": 1, "nguoi_cham": "", "luot": which,
                "doan": [{"ma_doan": clip, "trang_thai": "pending", "su_kien": [], "khoang_loai": []}
                         for clip in handoff[f"thu_tu_{which}"]]}
    sheets = [sheet("A"), sheet("B")]
    packet_checks = verify_packet(handoff, key, players, sheets)
    groups_selected = Counter(x["nhom_chon"] for x in key.values())
    pack = {**coverage_rows(list(key.values()), "phien"), "so_doan_ngan": len(short),
            "so_doan_lien_tuc": len(continuous),
            "tong_giay_danh_nghia_moi_nguoi_cham": sum(x["thoi_luong_danh_nghia_s"] for x in handoff["doan"].values()),
            "tong_giay_video_phat_moi_nguoi_cham": number(sum(x["het_xem_s"] - x["dau_xem_s"] for x in handoff["doan"].values())),
            "tong_giay_tu_khung_nguon_dau_den_cuoi_12_doan": number(sum(x["het_s"] - x["dau_s"] for x in continuous)),
            "so_doan_lien_tuc_co_dong_ho_in_trung_nhung_kiem_khop_so_khung": sum(r["so_moc_in_lap"] > 0 for r in continuous),
            "so_duyet_lien_tuc_phat_ngan_hon_100s": sum(r["thoi_luong_phat_s"] < 100 for r in continuous),
            "so_doan_co_video_hien_co": packet_checks["so_doan_dat"], "chua_co_nhan_moi": len(key),
            "so_doan_co_cache_camera": sum(x["camera_cache"] is not None for x in key.values()),
            "phu_du_ca_EEG_EOG": coverage_rows([r for r in key.values()
                                              if r["song_quanh_toan_doan"] == {"EEG": 1, "EOG": 1}], "phien"),
            "gio_am_doc_lap_chua_xac_nhan": 0,
            "vung_am": {"so_doan_lien_tuc_hieu_chinh": len(continuous), "chua_duyet_la_am": True,
                        "ke_hoach_khoi_lien_tuc_xac_nhan": "Chọn trước khi xem cảnh báo, ≥3 giờ âm hợp lệ trên ≥8 người mới, mỗi người ≥15 phút và không ai quá 25% giờ.",
                        "pha_loai": "Loại khoảng unknown/exclude, gap, quanh sự kiện chính và cả cửa sổ cần thiết chưa quan sát được."},
            "tep_nguon": "Kiểm tồn tại và kích thước tệp, dùng chỉ mục container đã lưu. Không mở lại video hay EDF.",
            "gioi_han_dai_dien": "Đoạn ngắn được chọn theo mục đích chẩn đoán. 12 đoạn liên tục Pack C đã chọn theo tầng cũ; cần giờ âm độc lập mới để ước lượng tỷ lệ báo nhầm."}
    core = {
        "trang_thai": "đã kiểm kê; đủ để chấm thử; chưa đủ để mở thử EEG", "so_luot_huan_luyen": 0,
        "mo_raw_video_luot_nay": 0, "mo_EDF_luot_nay": 0,
        "quy_tac_nhan_da_khoa": {**RULE, "phan_tich_bao_truoc": "0 < mốc bắt đầu - t ≤ 10 giây; sự kiện đang diễn ra ở t tách riêng.",
                                "nguon_1_0": str(RUN04_REPORT.relative_to(POC)),
                                "nguon_1_2": str(SEEK_PROTOCOL.relative_to(POC)),
                                "vai_tro_1_2": "Mốc cơ sở trong giao thức V3-0 cũ, chỉ là phân tích độ nhạy định trước trong gói này."},
        "kiem_schema_va_anh_xa_hai_chieu": packet_checks,
        "video_goc": {**coverage_rows(catalog, "phien"), "so_tep_co_mat": sum(r["co_tep"] for r in catalog),
                      "so_tep_dung_kich_thuoc_cu": sum(r["kich_thuoc_khop_kiem_ke_cu"] for r in catalog),
                      "chi_tiet": catalog},
        "nguon_nhan_5_giay_cu": old, "cac_nguon_O_khac": other,
        "moc_bieu_hien_cu": {"tong_de_xuat": coverage_rows(expressions, "phien"),
                             "da_chap_nhan": coverage_rows([r for r in expressions if r["trang_thai"] == "confirmed"], "phien"),
                             "theo_loai_va_trang_thai": dict(sorted(Counter(
                                 f"{r['loai']}/{r['trang_thai']}" for r in expressions).items())),
                             "so_cap_moc_khop_khung_cu": sum(r["moc_khung_khop"] for r in expressions),
                             "so_moc_cham_moi_doc_lap": 0,
                             "ghi_chu": "Người duyệt chấp nhận hoặc bác mốc do máy gợi ý. Không có hai lượt đặt mốc độc lập."},
        "moc_tu_dong_v30": {"tong": coverage_rows(machine_events, "session"), "theo_loai": machine_types,
                            "ghi_chu": "Mốc do máy gợi ý, không có nhãn hành vi độc lập trong hai phiếu Pack C cũ."},
        "cache_EEG_EOG": cache_inventory, "video_cham_lai_co_bang_khung": player_audit,
        "goi_cham": pack,
        "canh_bao": [
            "Người 1 không có cache sóng ghép trong tập phát triển này. Chỉ dùng video sẵn để tập chấm.",
            "Phiên 4-2 nằm trong gói chấm video; đồng bộ Cam-Sync cũ trượt. Không đưa vào phân tích EEG theo mốc.",
            "Các ca O2 bổ sung của 7-3 và 9-3 có mặt trong kiểm kê rộng hơn, chưa chọn vào gói đoạn ngắn vì thiếu bản phát sạch với bảng PTS đã xác minh cho cửa sổ đích. Có video gốc nhưng không dùng số giây trình phát thô như thời gian nguồn.",
            "Mọi người trong các bộ cũ đều đã tiếp xúc trong phát triển. Gói chấm mù với đầu ra máy không tạo tập người mới.",
            "Gói C: mã xuất cũ bỏ cột mili giây khi in đồng hồ, dẫn tới lặp số và luôn chọn stride 2. Số khung tái lập từ metadata trùng chỉ mục container. Đổi mốc bằng vị trí khung phát chứ không dùng đồng hồ in hay độ dài playback để tính giờ âm.",
        ],
        "SHA256_nguon_du_lieu_va_ma": {str(f.relative_to(POC)): digest for f, digest in sorted(INPUT_HASHES.items())},
    }
    private = {"muc_dich": "Chỉ điều phối, khóa tới khi đã nhận và lưu hai phiếu độc lập.",
               "seed_chon": SEED, "so_doan_moi_nhom": dict(sorted(groups_selected.items())),
               "doan": key, "cum_O2_cu": bounds, "moc_bieu_hien_cu": expressions}
    outputs = {HERE / "bang_chung_kha_thi.json": core, PRIVATE / "khoa_ghep_nhan_cu.json": private,
               BLIND / "danh_sach.json": handoff, BLIND / "phieu_A.json": sheets[0], BLIND / "phieu_B.json": sheets[1]}
    if args.kiem:
        for path, expected in outputs.items():
            actual = json.loads(path.read_text(encoding="utf-8"))
            assert actual == json.loads(json.dumps(expected)), path.name
    else:
        for path, value in outputs.items():
            path.parent.mkdir(exist_ok=True)
            if path.name.startswith("phieu_") and path.exists():
                assert json.loads(path.read_text(encoding="utf-8")) == value, f"Giữ phiếu đã nhập: {path}"
            else:
                write_json(path, value)
    print(f"Kiểm kê {len(catalog)} video, {old['O2']['so_hang']} ô O2 / {old['so_cum']} cụm lịch sử, "
          f"{len(key)} đoạn chấm; {pack['phu_du_ca_EEG_EOG']['so_hang']} đoạn có đủ sóng EEG và EOG lưu sẵn.")
    print(f"Schema và {len(sheets)} phiếu mẫu đạt. {packet_checks['so_doan_dat']} EV, "
          f"{packet_checks['tong_so_khung_kiem_hai_chieu']} khung đối chiếu hai chiều, không mở video.")


if __name__ == "__main__":
    main()
