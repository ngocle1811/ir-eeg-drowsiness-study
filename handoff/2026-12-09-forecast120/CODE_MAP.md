# Bản đồ mã và bằng chứng

Đường dẫn dưới đây tính từ gốc repo; mã chép giữ nguyên công thức và tham số lịch sử. Các link `../../` đi từ thư mục bàn giao về gốc repo. Kết quả mới duy nhất trong lượt này là kiểm kê số đếm trong `AUDIT_COUNTS.json`.

| Cần đọc gì | Tệp/hàm chính | Điều phải kiểm |
|---|---|---|
| 10 số đo | [build_data.py](../../ir_eeg_poc/tools/kss_causal_prefix/build_data.py): `series`, `window`, `prefix` | Lấy mẫu `< cutoff`, mốc miệng 720 mẫu, nền cá nhân; `yawn_frac` chỉ là dấu hiệu hình học |
| Công thức Phong gốc | [features.py](../../ir_eeg_poc/plans/20261203_phong_kaggle_full_v2/original/features.py): `FEATURE_SETS`, `ema`; `train.py`: `fit_predict_lr` | 10 số dynamic; cửa sổ và tổng hợp phiên là hai cấp khác nhau |
| Mô hình giữ lại | [audit_common.py](../../ir_eeg_poc/tools/kss_stability/audit_common.py): `fit`, `choose_budget`; `run_audit.py` | `enrolled10`, `train_time=120`, logistic C=.3; ngưỡng chọn trong nhóm học |
| Chạy cửa sổ 120 giây | [feature_engine.py](../../ir_eeg_poc/tools/kss_rolling_runtime/feature_engine.py): `coverage`, `reference_from`, `rolling_vector` | Ba cửa sổ con, chất lượng/biên/gap; trạng thái từ dữ liệu quá khứ |
| Dựng/chấm cửa sổ trượt | [build_rolling.py](../../ir_eeg_poc/tools/kss_rolling_runtime/build_rolling.py), `evaluate.py`, `prepare.py` | Cắt/đổi tương lai, giữ người ngoài học, so ngưỡng theo phiên với ngưỡng theo mốc |
| Demo/live | [live_runtime.py](../../ir_eeg_poc/tools/kss_rolling_runtime/live_runtime.py), `app.py`, `export_replay.py` | Demo PVT dùng điểm đã lưu; chưa suy luận PVT trực tiếp trên webcam |
| Đáp án PVT và đặc trưng mốc | [build_dataset.py](../../ir_eeg_poc/outputs/brow_mouth_eye_forecast_20261206_run01/code/build_dataset.py), `evaluate_tabular.py` | Đồng hồ kích thích/hoàn tất phản ứng; `[t+30,t+60)`; không đưa đáp án tương lai vào input |
| F_MEAN và lịch sử ngữ cảnh | [run_new_candidates.py](../../ir_eeg_poc/outputs/recall_ba_20261206_run02/code/run_new_candidates.py), `build_context_features.py`, `threshold_rules.py` | Cùng tập mẫu khi so với nhánh 120 giây; 10 số/40 giá trị của nhánh này khác enrolled10 |
| Ghép KSS–PVT cũ | [build_data.py](../../ir_eeg_poc/tools/kss_future_combination/build_data.py), `run_primary.py`, `run_stacking.py` | K9 không phải enrolled10; 235 mẫu so với 248; điểm ghép tạo không dùng người cần dự đoán |
| Dự báo sự kiện máy | [core.py](../../ir_eeg_poc/tools/machine_event_forecast/core.py): `events_from_trace`, `eye_features`, `target_rows`; `evaluate.py` | Gợi ý máy, dữ liệu trước t, vùng không rõ, gộp cảnh báo/ghép sự kiện |
| Các thầy cho sự kiện | [common.py](../../ir_eeg_poc/tools/machine_event_forecast_followup/common.py), `build_features.py`, `run_experiment.py`, `run_ecg_corrected.py`, `revised_targets.py` | Bản EEG/EOG/EMG cuối không dùng ECG; sửa nhãn máy không sửa nhãn người |
| Thầy PVT/EEG và mục tiêu phụ | [run_family_b.py](../../ir_eeg_poc/outputs/eeg_teacher_external_20261206_run04/past_distill/run_family_b.py), `future_aux/run_family_a.py`, `normalized_followup/prepare_reference_deltas.py` | Thầy quá khứ khác đáp án phụ EEG tương lai; giữ đúng chia người nhiều tầng |
| Thầy EEG quan hệ pha | [shared.py](../../ir_eeg_poc/tools/eeg_connectivity_future/shared.py), `features.py`, `run.py` | Kết quả ngày 08/12 đã không đạt; không đề xuất lại như chưa thử |
| Thầy gọn KSS 60 giây | [shared.py](../../ir_eeg_poc/tools/kss_short_eeg/shared.py), `prepare.py`, `run.py` | 9 số camera, 3 số EEG; khác 10 số/120 giây |
| Nguồn nhãn và đổi thời gian | [audit.py](../../ir_eeg_poc/tools/event_label_audit/audit.py), [server.py](../../ir_eeg_poc/tools/assisted_event_review/server.py), [kiem_ke.py](../../ir_eeg_poc/plans/20261207_webcam_eeg_next_stage/sol_event/kiem_ke.py) | `approximate` khác `confirmed`; `pending` không phải âm; đồng hồ phát khác thời gian nguồn |

## Bằng chứng đã đóng gói

Trong `evidence/ir_eeg_poc/outputs/`:

- `kss_rolling_runtime_20261209_run01/`: `summary.json`, giao thức, chất lượng, báo cáo và kiểm kỹ thuật.
- `kss_stability_20261208_run03/`, `kss_causal_prefix_20261208_run02/`: kết quả nền và tính đúng theo thời gian.
- `kss_future_combination_20261208_run01/`: bảng 235 mẫu và phép ghép K9/F_MEAN.
- `kss_short_eeg_20261209_run01/`, `eeg_connectivity_future_20261208_run04/`: kết quả thầy gần nhất.
- `machine_event_forecast_20261207_run01/`, `machine_event_forecast_20261207_run02/`: kết quả sự kiện máy, bản cuối và điều kiện chấm.
- Các báo cáo PVT, thầy run04 và cầu nối Phong được trích nguyên tệp để truy nguồn; bản bàn giao 07/12 có thêm bảng cũ.

Danh sách chính xác và mã kiểm từng tệp nằm trong `SNAPSHOT_MANIFEST.json`. Hồ sơ nhãn riêng và bảng mở khóa chấm mù không được sao chép; dùng số đếm tổng hợp ở `AUDIT_COUNTS.json`.

## Giới hạn chạy lại từ bản GitHub

1. Bản GitHub đủ để đọc thiết kế/code/kết quả. Cần dữ liệu được phép sử dụng, trọng số và cache cục bộ để tái tạo thí nghiệm; không có chúng thì không coi việc import hay kiểm cú pháp là tái lập kết quả.
2. `run_extract.py` còn đường dẫn PFLD ở `C:/Users/ADMIN/Downloads/`; YuNet và DROZY nằm cục bộ. Các thư viện số, OpenCV, ONNX Runtime, pyedflib cần môi trường tương thích. Lượt kiểm dùng các môi trường có sẵn, không phát hành một môi trường cài đặt đã kiểm trên máy sạch.
3. Nhiều script dùng tên module phổ thông như `common`, `build_data` và sửa `sys.path`. Chạy từng bộ kiểm ở tiến trình riêng; không import nhiều bộ nghiên cứu trong cùng Python rồi mặc định module đúng.
4. Nhiều script có `OUT`/`RUN` cố định, một số từ chối ghi đè, một số có thể ghi lại. Muốn học lại phải tạo thư mục lượt mới và chốt quy tắc trước; không chạy thẳng chuỗi huấn luyện lịch sử.
5. Bản xuất học bằng toàn bộ người chỉ để thử phần mềm. Muốn tính độ đúng trên dữ liệu nghiên cứu phải dùng đúng dự đoán của mô hình chưa học người đó.

Các mục trên là phát hiện về khả năng tái chạy của bản mã hiện có. Lượt bàn giao giữ nguyên thuật toán lịch sử để agent phản biện, chưa tự sửa kiến trúc hoặc đường xử lý dữ liệu.
