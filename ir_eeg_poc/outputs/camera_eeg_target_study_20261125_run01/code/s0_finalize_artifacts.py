"""Generate final verified S0 artifacts:
- target_feasibility.csv
- label_manifest.csv (DEV subjects 2..14 only; Person 1 untouched)
- target_contract.json
- holdout_history_audit.md
- TARGET_DECISION.md
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
DATA = ROOT / "data" / "DROZY"
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"


def fix_historical_o_counts():
    o_win_json = ROOT / "outputs" / "eye_learning_20261117_run02" / "current_O_final" / "windows.json"
    o_185_path = ROOT / "outputs" / "teacher_student_current_O_20261118_run01" / "terra" / "coverage_windows.csv"
    post6_path = ROOT / "outputs" / "post_review_20261118_run01" / "data" / "real_windows.json"

    by_key_247 = defaultdict(Counter)
    for w in json.loads(o_win_json.read_text(encoding="utf-8")):
        key = w["key"]
        lbl = f"O{w['label']}"
        by_key_247[key][lbl] += 1

    by_key_185 = defaultdict(Counter)
    with o_185_path.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("eligible", r.get("eeg_eligible", ""))).lower() in ("true", "1", "yes"):
                key = r["key"]
                lbl_val = r.get("label")
                if lbl_val is None or lbl_val == "":
                    lbl_val = r.get("O_label", r.get("human_label", ""))
                by_key_185[key][f"O{lbl_val}"] += 1

    by_key_p6 = defaultdict(Counter)
    for w in json.loads(post6_path.read_text(encoding="utf-8")):
        by_key_p6[w["key"]][f"O{w['label']}"] += 1

    return by_key_247, by_key_185, by_key_p6


def main():
    by_247, by_185, by_p6 = fix_historical_o_counts()

    # Load previous target_feasibility.csv and sync_audit.csv
    with (OUT / "target_feasibility.csv").open(encoding="utf-8-sig", newline="") as fh:
        feas = list(csv.DictReader(fh))
    with (OUT / "sync_audit.csv").open(encoding="utf-8-sig", newline="") as fh:
        sync_map = {r["key"]: r for r in csv.DictReader(fh)}
    with (OUT / "s0_dev_rt_events.csv").open(encoding="utf-8-sig", newline="") as fh:
        rt_events = list(csv.DictReader(fh))

    # Update target_feasibility.csv cleanly
    updated_feas = []
    for r in feas:
        key = r["key"]
        c247 = by_247.get(key, Counter())
        c185 = by_185.get(key, Counter())
        cp6 = by_p6.get(key, Counter())
        r["o247_total"] = sum(c247.values())
        r["o247_detail"] = json.dumps(dict(sorted(c247.items()))) if c247 else ""
        r["o185_total"] = sum(c185.values())
        r["o185_detail"] = json.dumps(dict(sorted(c185.items()))) if c185 else ""
        r["opost6_total"] = sum(cp6.values())
        r["opost6_detail"] = json.dumps(dict(sorted(cp6.items()))) if cp6 else ""

        if key in sync_map:
            sm = sync_map[key]
            r["cam_drift_ms"] = sm["cam_drift_ms"]
            r["pvt_resp_med_ms"] = sm["resp_med_ms"]
            r["pvt_resp_p95_ms"] = sm["resp_p95_ms"]
            r["pvt_resp_uniq"] = sm["resp_uniq"]
            r["cam_and_pvt_resp_sync_ok"] = str(
                sm["cam_ok"] == "True"
                and float(sm["resp_p95_ms"]) <= 30.0
                and float(sm["resp_uniq"]) >= 0.95
            )
            # Count lapse500 with cam_cov >= 0.80 in this session
            sess_ev = [e for e in rt_events if e["key"] == key]
            r["rt_lapse500_0_cam80"] = sum(1 for e in sess_ev if int(e["lapse_500ms"]) == 0 and float(e["cam_cov_30s"]) >= 0.80)
            r["rt_lapse500_1_cam80"] = sum(1 for e in sess_ev if int(e["lapse_500ms"]) == 1 and float(e["cam_cov_30s"]) >= 0.80)
            r["rt_excl_lt_30s"] = sum(1 for e in sess_ev if int(e["lapse_500ms"]) < 0)
            r["rt_excl_cam_cov_lt_80"] = sum(1 for e in sess_ev if int(e["lapse_500ms"]) >= 0 and float(e["cam_cov_30s"]) < 0.80)
        else:
            for col in ["cam_drift_ms", "pvt_resp_med_ms", "pvt_resp_p95_ms", "pvt_resp_uniq",
                        "cam_and_pvt_resp_sync_ok", "rt_lapse500_0_cam80", "rt_lapse500_1_cam80",
                        "rt_excl_lt_30s", "rt_excl_cam_cov_lt_80"]:
                r[col] = ""
        updated_feas.append(r)

    fields = list(dict.fromkeys(k for row in updated_feas for k in row.keys()))
    with (OUT / "target_feasibility.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(updated_feas)

    # Build locked label_manifest.csv for DEV subjects (2..14 ONLY)
    sync_ok_keys = {
        k for k, sm in sync_map.items()
        if sm["cam_ok"] == "True" and float(sm["resp_p95_ms"]) <= 30.0 and float(sm["resp_uniq"]) >= 0.95
    }
    manifest_rows = []
    status_counts = Counter()
    for e in rt_events:
        key = e["key"]
        subj = int(e["subject"])
        assert subj in range(2, 15), "Holdout subject 1 must NEVER appear in DEV label_manifest.csv!"
        stim_s = float(e["stim_s"])
        rt_s = float(e["local_rt"])
        cam_cov = float(e["cam_cov_30s"])
        sync_ok = key in sync_ok_keys
        eeg_ok = e["eeg_in_bounds_30s"] == "True"
        sm = sync_map[key]

        if stim_s < 30.0:
            cam_elig = False
            joint_elig = False
            reason = "excluded_insufficient_30s_history"
        elif cam_cov < 0.80:
            cam_elig = False
            joint_elig = False
            reason = "excluded_video_timestamp_coverage_lt_80pct"
        elif not sync_ok:
            cam_elig = True
            joint_elig = False
            reason = "camera_only_sync_uncertain"
        elif not eeg_ok:
            cam_elig = True
            joint_elig = False
            reason = "camera_only_eeg_out_of_bounds"
        else:
            cam_elig = True
            joint_elig = True
            reason = "eligible_camera_and_eeg"

        status_counts[reason] += 1
        manifest_rows.append({
            "sample_id": f"drozy_{key}_stim{int(e['stim_idx']):03d}",
            "source": "DROZY",
            "split_group": "dev",
            "person_id": f"drozy_{subj:02d}",
            "subject": subj,
            "session": int(e["session"]),
            "key": key,
            "stim_idx": int(e["stim_idx"]),
            "stim_s": e["stim_s"],
            "resp_s": e["resp_s"],
            "history_start_s": round(stim_s - 30.0, 4),
            "history_end_s": round(stim_s, 4),
            "eeg_short_start_s": round(stim_s - 3.0, 4),
            "eeg_short_end_s": round(stim_s, 4),
            "local_rt_s": e["local_rt"],
            "label_source": "DROZY_pvt_rt_BasnerDinges2011_lapse500ms",
            "y_pvt_lapse500": int(rt_s >= 0.500),
            "cui_reference_label": e["cui_label"],
            "kss_session_raw": int(e["kss_raw"]),
            "nominal_fps": e["nominal_fps"],
            "video_ts_cov_30s": e["cam_cov_30s"],
            "cam_offset_ms": sm["cam_med_ms"],
            "pvt_resp_p95_ms": sm["resp_p95_ms"],
            "sync_verified": sync_ok,
            "eligible_camera_s0": cam_elig,
            "eligible_joint_s0": joint_elig,
            "s0_status": reason,
        })

    with (OUT / "label_manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    print("Saved target_feasibility.csv & label_manifest.csv", flush=True)
    print("DEV label_manifest S0 status counts:", dict(status_counts), flush=True)

    # Build locked target_contract.json (exact schema from Plan Section 3.5 & 9)
    contract = {
        "contract_version": "2026-11-25-v1-locked",
        "locked_before_modeling": True,
        "primary_target": {
            "name": "pvt_lapse_500ms",
            "display_name_vi": "Phản ứng chậm PVT (PVT lapse ≥ 500 ms)",
            "scientific_meaning": (
                "Dự đoán nhân quả tại thời điểm xuất hiện kích thích PVT t xem người tham gia có rơi vào "
                "lỗi chậm phản ứng (attentional lapse: local_rt >= 0.500 s) hay không, chỉ từ dữ liệu camera "
                "(hoặc EEG lúc huấn luyện thầy) trong lịch sử [t-30, t) trước khi kích thích xuất hiện. "
                "Đầu ra biểu thị nguy cơ phản ứng chậm theo quy ước PVT lâm sàng (Basner & Dinges, 2011), "
                "KHÔNG phải chẩn đoán giấc ngủ, nhãn O, hay xác suất tai nạn khi lái xe thực."
            ),
            "class_0_meaning": "Phản ứng bình thường trong PVT (0.100 s <= local_rt < 0.500 s)",
            "class_1_meaning": "Phản ứng chậm / PVT lapse (local_rt >= 0.500 s)",
            "sample_and_decision_unit": "Một sự kiện kích thích PVT tại mốc t (t >= 30.0 s kể từ đầu phiên)",
            "label_source": "DROZY/pvt-rt/{subject}-{session}.csv (local_rt = response_time - stimulus_time)",
            "label_source_reference": "Basner & Dinges (2011), Sleep 34(5):581-591; Massoz et al. (2016) DROZY",
            "threshold_seconds": 0.500,
            "false_start_exclusion_seconds": 0.100,
            "ambiguous_handling": (
                "Không có vùng bỏ trống ambiguous nhân tạo vì ngưỡng 500 ms là chuẩn nhị phân lâm sàng cố định; "
                "thay vào đó, báo cáo phân tích lỗi bắt buộc tách riêng các khoảng RT (<350 ms, 350–450 ms, "
                "450–500 ms sát ngưỡng, 500–650 ms, 650–1000 ms, >=1000 ms) để minh bạch hành vi quanh ranh giới."
            ),
            "why_cui_binary_rt_not_selected": (
                "Quy ước tham khảo Cui (local_rt & global_rt_90s < 1.5*alert_rt vs > 2.5*alert_rt theo phiên) "
                "chỉ tạo 8 mẫu lớp 1 trên đúng 2/13 người phát triển (người 7: 4, người 9: 4; 11/13 người có 0 mẫu dương), "
                "không đạt ngưỡng tối thiểu >=3 người/lớp và làm bất khả thi LOPO/OOF."
            ),
        },
        "auxiliary_reference_targets": {
            "kss_session": "Đối chiếu phụ cấp phiên (tương quan giữa tỷ lệ dự đoán lapse cấp phiên và điểm KSS 1–9; giữ đúng đơn vị phiên, không thay thế kết luận chính).",
            "observer_O_historical": "Đối chiếu phụ với tập O lịch sử (247 / 185 đoạn của 6 người) trên các cửa sổ giao thời gian tương ứng; không ép vượt cổng O cũ.",
        },
        "timing_and_causality": {
            "history_seconds_camera": 30.0,
            "history_interval_camera": "[t - 30.0, t)",
            "history_seconds_eeg_long": 30.0,
            "history_interval_eeg_long": "[t - 30.0, t)",
            "eeg_short_window_seconds": 3.0,
            "eeg_short_grid": "10 đoạn không chồng 3 giây trong [t - 30.0, t), gồm đoạn gần nhất [t - 3.0, t)",
            "causal_strict_cutoff": "Mọi khung video và mẫu EEG có thời điểm >= t đều bị loại bỏ hoàn toàn.",
            "time_source_video": "DROZY/timestamps/{key}.txt cột elapsedtime (ms kể từ đầu PVT); không dùng thời gian phát MP4.",
            "time_source_pvt": "DROZY/pvt-rt/{key}.csv (stim_s = stimulus_time - header_start_time).",
            "time_alignment_camera_eeg": "eeg_s = source_s + cam_sync_offset_s (căn ngoại tuyến bằng Cam-Sync và kiểm đối chiếu chéo bằng cạnh rơi PVT-Resp trong EDF).",
            "offline_alignment_disclosure": "Căn đồng hồ bằng Cam-Sync toàn phiên là căn ngoại tuyến; tín hiệu đầu vào mô hình vẫn hoàn toàn nhân quả trong [t-30, t).",
        },
        "quality_and_sync_rules": {
            "sync_criteria_joint": {
                "abs_cam_offset_ms_max": 20.0,
                "cam_p95_abs_ms_max": 30.0,
                "cam_unique_fraction_min": 0.95,
                "pvt_resp_p95_abs_ms_max": 30.0,
                "pvt_resp_unique_fraction_min": 0.95,
                "verified_dev_sessions_pass": 29,
                "excluded_dev_sessions_sync_uncertain": ["4-2", "5-3", "6-3", "8-2"],
            },
            "camera_coverage_min_fraction": 0.80,
            "eye_gap_limit_formula": "2.5 * median_frame_dt (khoảng 167 ms ở 15 fps, 83 ms ở 30 fps); nối tối đa 1 khung thiếu nhưng không tính thời gian thiếu vào thời lượng nhắm.",
            "eeg_qc_policy": "Ghi đơn vị µV; phát hiện đoạn phẳng/bão hòa/mất mẫu/bước nhảy; mốc 150–200 µV chỉ gắn cờ phân tích, không tự động xóa mọi đoạn khó.",
            "rejection_accounting": "Mẫu bị loại do thiếu độ phủ mắt/đồng bộ/nhiễu không được tính là dự đoán đúng; báo riêng độ phủ và hiệu quả trên mẫu đủ điều kiện.",
        },
        "subject_splits": {
            "development_subjects": list(range(2, 15)),
            "n_dev_subjects": 13,
            "holdout_subjects": [1],
            "holdout_status": "held_out_from_new_development_cycle_not_previously_unseen",
            "holdout_audit_file": "holdout_history_audit.md",
            "outer_cv_dev": "Leave-One-Person-Out (LOPO, 13 lượt ngoài trên người 2..14; giữ trọn người gồm mọi phiên/mẫu).",
            "inner_validation": "3-fold StratifiedGroupKFold (chia theo người trên 12 người còn lại trong mỗi lượt ngoài; giữ cân bằng tỷ lệ dương giữa 3 nhóm 4 người).",
            "teacher_oof_protocol": "Trong lượt ngoài giữ X, chia 12 người học thành 4 nhóm 3 người (loại đồng thời X và nhóm chứa Y khỏi mọi bước học/chuẩn hóa/chọn cấu hình/tinh chỉnh DROZY để sinh xác suất OOF cho Y).",
            "session_aggregation_rule": "Không gộp phiên cho chỉ số chính (đơn vị chính là 1 kích thích PVT); chỉ gộp trung bình xác suất cấp phiên cho bảng đối chiếu phụ KSS.",
        },
        "evaluation_and_gates": {
            "primary_metric": "person_balanced_accuracy = 0.5 * (mean_over_pos_subjects(recall_s) + mean_over_neg_subjects(specificity_s))",
            "secondary_metrics": [
                "person_mean_recall",
                "person_mean_fpr",
                "person_mean_brier",
                "pooled_balanced_accuracy",
                "pooled_macro_f1",
                "pooled_brier",
                "pooled_roc_auc",
                "coverage_fraction",
                "bootstrap_95ci_by_person_1000",
            ],
            "threshold_selection": {
                "grid": [round(0.10 + 0.05 * i, 2) for i in range(17)],
                "priority_rule": "Ưu tiên ngưỡng đạt person_recall >= 0.80 và person_fpr <= 0.20 trên validation trong; trong nhóm đạt chọn person_BA cao nhất, hòa chọn person_Brier thấp hơn rồi mô hình đơn giản hơn. Nếu không ngưỡng nào đạt, chọn ngưỡng tối đa person_BA và gắn nhãn 'chưa đạt mức vận hành nghiên cứu'.",
            },
            "gate_teacher_to_S5": {
                "delta_person_ba_min": 0.03,
                "delta_person_brier_max": 0.0,
                "delta_person_recall_min": -0.02,
                "delta_person_fpr_max": 0.02,
                "require_same_direction_both_seeds_for_nn": True,
            },
            "gate_student_C_vs_A": {
                "delta_person_ba_min": 0.03,
                "delta_person_brier_max": 0.0,
                "delta_person_recall_min": -0.02,
                "delta_person_fpr_max": 0.02,
                "require_same_direction_both_seeds_for_nn": True,
            },
            "nn_seeds": [11, 29],
            "distillation_alpha_fixed": 0.3,
        },
        "experiment_budget": {
            "camera_candidates": ["A0_prior", "A_quality_shortcut_audit", "A1_ear_pfld_lr", "A2_eye_prob_lr", "A3_temporal_split_lr", "A4_1dcnn_2seeds"],
            "eeg_candidates": ["E0_long_30s_lr", "E0_short_3s_lr", "E1_cnn_scratch_2seeds", "E2_cnn_cui_pretrain_2seeds"],
            "teacher_candidates": ["B_best_eeg_only", "T_fusion_cam_plus_eeg_oof_lr"],
            "cnn_max_epochs": 50,
            "cnn_early_stop_patience": 8,
            "no_post_hoc_target_switch": True,
        },
    }
    (OUT / "target_contract.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write holdout_history_audit.md
    holdout_md = """# Kiểm tra lịch sử sử dụng Người 1 (Holdout History Audit)

**Kết luận trước mắt:** **Không được gọi Người 1 là “tập kiểm cuối chưa từng được nhìn thấy” (unseen test set).** Trong vòng nghiên cứu mới này, Người 1 được xếp loại chính xác là **“người giữ ngoài vòng phát triển mới” (held out from the new development cycle)**: giữ nguyên không mở tín hiệu, video hay nhãn RT trong toàn bộ các bước S0–S5, chỉ mở một lần duy nhất ở S6 sau khi đã khóa `final_lock.json`, và trình bày rõ giới hạn rằng đây là một phép kiểm bổ sung trên 1 người (không đại diện toàn bộ người dùng mới).

## 1. Bằng chứng đã xác minh từ lịch sử repo (không mở dữ liệu gốc Người 1)

| Thí nghiệm / tài liệu lịch sử | Vai trò của Người 1 | Ảnh hưởng đến lựa chọn trước đây | Nguồn xác minh |
|---|---|---|---|
| Kiểm tra dữ liệu ban đầu (`audit_data.py`, `outputs/preview.html`) | Phiên `1-1` được cắt clip 10–15s và vẽ 5 kênh EEG xem trực tiếp | Dùng để kiểm trực quan tín hiệu và đồng bộ | [audit_data.py](file:///D:/test_cam/ir_eeg_poc/audit_data.py), [01_du_lieu.md](file:///D:/test_cam/ir_eeg_poc/reports/01_du_lieu.md) |
| Nhánh KSS ảnh mặt 5 giây (`outputs/training/`) | **Validation** ở Fold 0 và Fold 2; **Test** ở Fold 1 (234 cửa sổ: Macro-F1 A = 0,484, C = 0,356) | Tham gia trực tiếp chọn mô hình/ngưỡng ở Fold 0, 2 và báo cáo điểm ở Fold 1 | [splits.json](file:///D:/test_cam/ir_eeg_poc/outputs/training/splits.json), [04_danh_gia.md](file:///D:/test_cam/ir_eeg_poc/reports/04_danh_gia.md) |
| Nhánh KSS chuỗi 30 giây (`outputs/sequence_extension/`) | Giữ đúng 3 lượt chia cũ (Validation Fold 0 & 2, Test Fold 1); 5 ảnh phiên `1-1` được soi trực quan trước khi học | Tham gia chọn/đánh giá nhánh chuỗi KSS | [09_thi_nghiem_chuoi_dac_trung.md](file:///D:/test_cam/ir_eeg_poc/reports/09_thi_nghiem_chuoi_dac_trung.md) |
| Thí nghiệm sàng lọc camera & ảnh mắt (`experiments/20261028_*`, `20261030_E4A_*`) | Xuất hiện trong danh sách đánh giá Fold 1 (`fold1_*predictions.json`, `per_subject.json`) | Nằm trong chuỗi đánh giá phát triển KSS trước tháng 11/2026 | `experiments/20261028_camera_screening_v1/`, `experiments/20261030_E4A_eye_from_scratch/` |
| Nhánh nhãn quan sát O (247 / 185 đoạn, thầy O 18/11, duyệt +6 đoạn) | **Không sử dụng** (chỉ dùng 6 người: 2, 4, 6, 7, 9, 11 và +6 đoạn từ 5, 7, 9) | Giữ ngoài hoàn toàn khỏi các vòng nhãn O | [README.md](file:///D:/test_cam/ir_eeg_poc/README.md), [ASTRA_KET_QUA_B.md](file:///D:/test_cam/ir_eeg_poc/outputs/teacher_student_current_O_20261118_run01/astra/ASTRA_KET_QUA_B.md) |
| Nhánh học phụ KSS ngày 18/11 (`improvement_routes_20261118_run01/kss/`) | **Không sử dụng** (đã xác minh `source_audit.json` có 0 bản ghi của Người 1) | Giữ ngoài | [REPORT.md](file:///D:/test_cam/ir_eeg_poc/outputs/improvement_routes_20261118_run01/kss/REPORT.md) |
| Nhánh RT (PVT lapse), luồng mắt Phong (`open_closed_eye`) và tiền huấn luyện EEG Cui | **Chưa từng sử dụng** | Chưa từng nhìn thấy nhãn RT, chuỗi mắt mới hay dự đoán EEG Cui của Người 1 | Xác minh trong vòng này (25/11/2026) |

## 2. Thông tin tồn tại tệp của Người 1 (chỉ từ bảng kiểm kê lịch sử, chưa mở tín hiệu/RT)

Theo bảng kiểm kê sẵn có [sessions.csv](file:///D:/test_cam/ir_eeg_poc/outputs/sessions.csv) và danh sách tệp thư mục:
- Phiên `1-1`, `1-2`, `1-3` đều tồn tại đủ 5 loại tệp (`videos_i8`, `psg`, `timestamps`, `annotations-auto`, `pvt-rt`).
- Bảng lịch sử ghi trạng thái `Cam-Sync` cả 3 phiên là `ok` (1-1 ở 30 fps; 1-2 và 1-3 ở 15 fps).
- **Kỷ luật áp dụng trong S0–S5:** Không đọc nội dung `pvt-rt/1-*.csv`, không chạy giải mã video `1-*.mp4`, không trích luồng mắt Phong hay EEG từ `psg/1-*.edf` của Người 1 trong suốt quá trình chọn mục tiêu, hiệu chỉnh luồng mắt, huấn luyện và chọn mô hình.

## 3. Giới hạn cần công bố trong báo cáo cuối

- Dù Người 1 chưa từng được mở ở bài toán RT/luồng mắt Phong/EEG Cui, dữ liệu video và EEG của Người 1 đã từng tham gia nhánh KSS cũ nên không gọi là “chưa từng xuất hiện trong lịch sử dự án”.
- Một người duy nhất không đủ đại diện cho dân số người dùng mới (khác biệt dáng mắt, kính, độ sáng, thói quen chớp). Để có phép kiểm cuối hoàn toàn độc lập về thống kê, cần bổ sung dữ liệu người mới ngoài DROZY trong giai đoạn tiếp theo.
"""
    (OUT / "holdout_history_audit.md").write_text(holdout_md, encoding="utf-8")

    # Write TARGET_DECISION.md
    decision_md = """# Quyết định chọn mục tiêu nghiên cứu (S0 — Target Decision)

**Cập nhật:** 25/11/2026 · **Trạng thái:** Đã khóa trước khi chạy bất kỳ mô hình so sánh nào (xem hợp đồng máy đọc được tại [target_contract.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/target_contract.json)).

## 1. Quyết định trước mắt và lý do ngắn gọn

- **Mục tiêu chính đã chốt:** Phân loại **phản ứng chậm trong bài kiểm tra cảnh giác tâm vận động (PVT lapse — Psychomotor Vigilance Test lapse, quy ước chuẩn lâm sàng `local_rt ≥ 500 ms` theo Basner & Dinges 2011 và DROZY Massoz et al. 2016)** tại thời điểm xuất hiện kích thích `t`, chỉ dùng dữ liệu lịch sử nhân quả `[t − 30 giây, t)` ngay trước đó.
- **Lý do không chọn quy ước RT nhị phân tham khảo bài Cui (`1,5× / 2,5× alert_rt` theo phiên):** Khảo sát thực tế trên toàn bộ 13 người phát triển (người 2–14) cho thấy quy ước này **không khả thi trên DROZY PVT** — chỉ còn đúng **8 mẫu lớp chậm (lớp 1)** nằm ở **2/13 người** (người 7: 4 mẫu, người 9: 4 mẫu; 11/13 người còn lại có 0 mẫu dương). Con số này dưới ngưỡng tối thiểu 3 người/lớp của kế hoạch và không thể tạo phép chia giữ người (LOPO — *Leave-One-Person-Out*) hay tạo gợi ý ngoài mẫu (OOF — *out-of-fold*).
- **Lý do chọn PVT lapse (`RT ≥ 500 ms`) làm mục tiêu chính thay vì KSS cấp phiên hay nhãn O:**
  1. **Đúng ý nghĩa bài toán theo sự kiện và khớp hướng tiền huấn luyện Cui:** Đo trực tiếp lỗi chậm phản ứng khách quan tại từng kích thích PVT, hoàn toàn nhân quả trước mốc `t`, và gần với bài toán dự đoán phản ứng chậm từ đoạn EEG 3 giây của bộ Cui.
  2. **Chuẩn chuyên môn cố định, không dò ngưỡng theo điểm mô hình:** Mốc `500 ms` là định nghĩa chuẩn quốc tế duy nhất của PVT 10 phút (Basner & Dinges 2011), không phụ thuộc dữ liệu tương lai của phiên (`alert_rt` ngoại tuyến) và được chốt **trước khi huấn luyện bất kỳ mô hình nào**.
  3. **Dữ liệu sạch, đồng bộ chặt và độ phủ cao:** 0 lỗi bản ghi trong 3.093 kích thích của 33 phiên phát triển; 29/33 phiên đạt đồng bộ chặt cả `Cam-Sync` (trôi ≤ 4,2 ms suốt 10 phút) lẫn cạnh đáp ứng `PVT` trong EDF (`p95 ≤ 6,5 ms`, khớp duy nhất 100%).
  4. **Đủ người và cân đối tốt nhất cho phép chia giữ người:** **13/13 người phát triển đều có cả hai lớp** (trên 29 phiên đồng bộ EEG: **2.502 kích thích** đủ độ phủ mốc ảnh ≥ 80%, gồm **2.161 phản ứng bình thường** và **341 phản ứng chậm = 13,6%**; người đóng góp nhiều mẫu dương nhất chỉ chiếm **18,2%** = 62/341, không bị dồn vào một người như nhãn O).
  5. **Phù hợp sinh lý rõ rệt với buồn ngủ tự báo KSS (chưa dùng mô hình):** Tỷ lệ phản ứng chậm tăng đều theo mức KSS của phiên — từ **3,6%** ở KSS = 2 lên **6,0%** (KSS = 3), **14,4%** (KSS = 7), **27,8%** (KSS = 8) và **62,1%** ở KSS = 9.
- **Vai trò của các nhãn còn lại (giữ tách biệt, không trộn vào nhãn chính):**
  - **KSS theo phiên:** Giữ làm **bảng đối chiếu phụ cấp phiên** (xem xác suất dự đoán lapse trung bình cả phiên có đi cùng điểm KSS 1–9 hay không). Không chọn làm chính vì chỉ còn **26 phiên** đồng bộ có nhãn nhị phân (15 thấp, 11 cao; cỡ đơn vị quá nhỏ), không có đáp án theo từng giây/sự kiện, và đã chạy nhiều vòng lịch sử.
  - **Nhãn quan sát O (247 / 185 đoạn):** Giữ nguyên bộ lịch sử để **đối chiếu phụ**, không chọn làm chính vì chỉ có 6 người, riêng Người 4 chiếm **89% mẫu O2 đồng bộ** (49/55), và đã bị sử dụng lặp lại qua nhiều vòng phát triển trước đây.

## 2. Giải thích thuật ngữ chính cho người mới

- **PVT (Psychomotor Vigilance Test):** Bài kiểm tra đo thời gian phản ứng khi một kích thích hình ảnh xuất hiện ngẫu nhiên mỗi 2–10 giây suốt 10 phút; người tham gia bấm chuột nhanh nhất có thể.
- **PVT lapse (lỗi mất tập trung / phản ứng chậm):** Quy ước chuẩn trong nghiên cứu giấc ngủ là khi thời gian từ lúc kích thích hiện ra đến lúc bấm chuột (`local_rt`) đạt **từ 500 mili giây (0,500 giây) trở lên**. Ví dụ một người tỉnh thường bấm sau 0,32 giây; khi lơ mơ hoặc chợp mắt ngắn, họ bấm chậm sau 0,65 giây — đó là 1 lapse.
- **Nhân quả theo thời gian (`[t − 30, t)`):** Nếu kích thích xuất hiện tại giây thứ 120, mô hình chỉ được xem dữ liệu camera và EEG từ giây 90 đến ngay trước giây 120; mọi ảnh và sóng não từ giây 120 trở đi (kể cả phản ứng bấm chuột) đều bị chặn để không “gian lận nhìn tương lai”.
- **Đồng bộ `Cam-Sync` và `PVT` trong EDF:** Tệp tín hiệu sinh lý (EDF) của DROZY ngoài 5 kênh EEG còn ghi 2 kênh đồng bộ phần cứng — `Cam-Sync` đổi mức mỗi khi camera chụp 1 ảnh, và `PVT` tụt áp mạnh mỗi khi người tham gia bấm chuột. Kiểm tra chéo hai kênh này giúp biết chắc khung hình camera, thời điểm kích thích và sóng EEG khớp nhau trong khoảng ~10 mili giây.
- **LOPO (Leave-One-Person-Out):** Khi kiểm tra mô hình trên Người X, toàn bộ các phiên và kích thích của Người X bị tách hẳn khỏi quá trình học, chuẩn hóa số liệu và chọn ngưỡng.

## 3. So sánh định lượng 4 phương án mục tiêu (chỉ trên 13 người phát triển 2–14)

Mọi số liệu dưới đây trích từ [target_feasibility.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/target_feasibility.csv) và [sync_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv). Dữ liệu gốc Người 1 không được mở.

| Tiêu chí theo thứ tự S0 | RT kiểu Cui (`1,5×/2,5× alert_rt`) | **RT chuẩn PVT Lapse (`≥ 500 ms`) — ĐÃ CHỌN** | KSS nhị phân theo phiên (`1–5` vs `7–9`) | Nhãn O lịch sử (247 / 185) |
|---|---|---|---|---|
| **Đơn vị mẫu / dự đoán** | 1 kích thích (`t ≥ 90 s`) | **1 kích thích (`t ≥ 30 s`)** | 1 phiên 10 phút | 1 đoạn 5 giây chồng nhau |
| **Số mẫu phát triển (chỉ camera)** | 2.042 có nhãn / 3.093 (66,0%); 594 `ambiguous` | **2.813 đủ phủ ảnh ≥80% / 3.093** (2.340 lớp 0, **473 lớp 1**) | 29 phiên (15 thấp, 14 cao; bỏ 4 phiên KSS=6) | 247 đoạn (100 O0, 65 O1, 82 O2) |
| **Số mẫu phát triển (giao camera–EEG đồng bộ)** | 1.836 có nhãn (1.828 lớp 0, **8 lớp 1**) | **2.502 kích thích** (2.161 lớp 0, **341 lớp 1 = 13,6%**) | 26 phiên (15 thấp, 11 cao; bỏ 3 phiên KSS=6) | 185 đoạn (85 O0, 45 O1, 55 O2) |
| **Số người có lớp 0 / lớp 1 / cả hai (giao EEG)** | 13 / **2** / **2** | **13 / 13 / 13** | 12 / 9 / 8 | 4 / 4 / 2 (trên 6 người) |
| **Tỷ trọng mẫu dương ở người đông nhất** | 50,0% (4/8) | **18,2% (62/341 — Người 4)** | 18,2% (2/11 phiên) | **66,0% O1+O2 (Người 4), 89,1% O2** |
| **Đạt tiêu chí sàng lọc S0 (≥6 người, ≥3 người/lớp)?** | **KHÔNG ĐẠT** | **ĐẠT TOÀN DIỆN** | Đạt tối thiểu nhưng quá ít đơn vị (26 phiên) | **KHÔNG ĐẠT** (chỉ 6 người, lệch cực mạnh) |

### Vì sao quy ước Cui (`1,5× / 2,5× alert_rt`) không phù hợp trực tiếp với DROZY PVT?
Trong bài Cui (mô phỏng lái xe 90 phút), người buồn ngủ có chuỗi lệch làn chậm kéo dài nhiều lần liên tiếp nên trung bình 90 giây (`global_rt`) dễ vượt `2,5 × alert_rt`. Ngược lại, trên bài PVT 10 phút của DROZY:
- Phân vị 5% của phiên buồn ngủ nặng (như phiên `4-3` KSS = 9 hay `7-3` KSS = 9) đã tăng lên `0,36–0,42 giây`, đẩy ngưỡng `2,5 × alert_rt` lên tới `0,90–1,05 giây`.
- Ngay cả khi thử chẩn đoán đổi `alert_rt` sang mức theo từng người thay vì theo phiên, số mẫu dương trên 29 phiên đồng bộ cũng chỉ tăng lên **22 mẫu trên 3 người** (người 7: 16, người 9: 5, người 5: 1) — vẫn quá ít và quá lệch để học tổng quát.

## 4. Kết quả kiểm tra đồng bộ camera – PVT – EEG (trên 33 phiên phát triển)

- **Khớp giờ mở đầu giữa video và `pvt-rt`:** Chênh lệch giữa cột thời gian lịch (`timestamps`) và thời điểm bắt đầu phiên trong `pvt-rt` bằng **0,0 ms** ở toàn bộ 33 phiên (trục `elapsedtime` của video tính từ chính mốc bắt đầu bài PVT).
- **Kiểm đồng bộ chéo với tệp EDF (`sync_audit.csv`):**
  - **29/33 phiên đạt chuẩn đồng bộ chặt:** `|Cam-Sync offset|` trong khoảng `5,3–8,5 ms` (`p95 ≤ 11,5 ms`, khớp duy nhất `≥ 99,76%`, độ trôi giữa đầu–giữa–cuối phiên chỉ `2,1–4,2 ms`), **đồng thời** cạnh rơi tín hiệu `PVT` khi bấm chuột khớp với `pvt-rt` với `p95 ≤ 6,5 ms` và tỷ lệ khớp duy nhất **100,0%** trên cả 29 phiên.
  - **4/33 phiên bị loại khỏi tập giao camera–EEG do `Cam-Sync` không chắc chắn:** `4-2`, `5-3`, `6-3`, `8-2` (`Cam-Sync p95` từ `195,9 ms` đến `2.709,4 ms`; riêng `8-2` còn có kênh `PVT` bị đảo cực/nhiễu). Bốn phiên này vẫn được báo cáo rõ trong tập mở rộng chỉ camera và không trộn lẫn mẫu số với tập giao camera–EEG.
- **Chất lượng tệp `pvt-rt`:** 0 bản ghi lỗi định dạng, 0 bản ghi trùng, 0 phản ứng sai thứ tự hay bấm sớm `< 100 ms` (`RT` nhỏ nhất = `0,182 s`, trung vị = `0,381 s`, lớn nhất = `4,494 s`).

## 5. Giới hạn và rủi ro cần kiểm soát trong S2–S6

1. **Khác biệt nhịp hình (15 fps vs 30 fps) và ánh sáng:** Do lỗi ghi hình trong tối của DROZY (phiên 2 và 3 của người 1–8 ghi ở 15 fps), tỷ lệ PVT lapse trên tập đồng bộ là **23,5%** ở nhóm 15 fps (`187/797`) so với **9,0%** ở nhóm 30 fps (`154/1.705`). Tuy cả hai nhóm đều có rất nhiều mẫu dương và âm, S3 **bắt buộc** chạy một mốc đối chứng chỉ dùng cờ chất lượng/độ phủ và báo kết quả tách riêng theo 15 fps và 30 fps để phát hiện nguy cơ học đường tắt (shortcut learning).
2. **Độ chồng lấn cửa sổ 30 giây:** Khoảng cách trung vị giữa hai kích thích PVT liên tiếp là `6,34 giây`, nên các cửa sổ camera 30 giây `[t − 30, t)` liền kề có chồng lấn nhau (còn đoạn EEG ngắn 3 giây `[t − 3, t)` gần như không chồng lấn). Vì vậy, mọi phép chia dữ liệu và tính khoảng bất định (bootstrap) đều thực hiện theo **người**, tuyệt đối không coi các kích thích của cùng một người là độc lập.
3. **Phạm vi kết luận:** Mục tiêu này kiểm chứng khả năng dự đoán **PVT lapse tại mốc kích thích** trên dữ liệu ngồi làm bài PVT, chưa chứng minh số lần báo nhầm mỗi giờ trên video lái xe liên tục hay khả năng chạy trên chip ESP32-P4.
4. **Giới hạn tập giữ ngoài (Người 1):** Xem [holdout_history_audit.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/holdout_history_audit.md). Không đổi mục tiêu khỏi `pvt_lapse_500ms` sau khi bước vào S3–S6.
"""
    (OUT / "TARGET_DECISION.md").write_text(decision_md, encoding="utf-8")
    print("Wrote target_contract.json, holdout_history_audit.md, TARGET_DECISION.md successfully!", flush=True)


if __name__ == "__main__":
    main()
