# Kiểm tra lịch sử sử dụng Người 1 (Holdout History Audit)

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
