# Báo cáo tương thích nguồn EEG công khai Cui (S1 — Source Compatibility)

**Cập nhật:** 25/11/2026 · **Kết luận trước mắt:** Bộ dữ liệu công khai **Cui chưa cân bằng v1** (`unbalanced_dataset.mat`, Figshare 16586957, giấy phép CC BY 4.0) **đã xác minh đủ điều kiện** dùng làm nguồn **học trước (pretraining)** cho mạng EEG 5 kênh (`Fz, Cz, C3, C4, Pz`) và kiểm chứng phương pháp trên nguồn ngoài. Không gộp nhãn Cui với nhãn DROZY và không coi Cui là dữ liệu ghép camera–EEG.

## 1. Xác minh nguồn, toàn vẹn tệp và phân bố mẫu

- **Tệp gốc lưu nguyên bản:** `D:\test_cam\ir_eeg_poc\data\external\cui_eeg\unbalanced_dataset.mat` (`264.028.771 byte`).
- **Kiểm toàn vẹn:**
  - MD5 thực tế: `8c779538ba5a0884d8339ee8de8b4407` (**khớp chính xác** MD5 công bố bởi Figshare).
  - SHA-256: `074f6ebb16fddbc07a9ffdb771c7ef43c973e96c48e59d8c9a8facdf2876345b`.
- **Chi tiết lưu trong [external_data_manifest.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/external_data_manifest.csv):** Đã ghi đầy đủ URL, phiên bản, ngày tải, giấy phép CC BY 4.0 và trích dẫn Cui et al. (IEEE TNNLS 2022) & Cao et al. (Scientific Data 2019). Không tải toàn bộ kho Cao 16,6 GB; chỉ tải tài liệu hướng dẫn PDF (`3,88 MB`) để đối chiếu thông số tiền xử lý.
- **Giải tỏa điểm nghi vấn `20 × 384` vs `30 kênh` từ mô tả web:** Mở tệp `.mat` thật xác nhận mảng `EEGsample` có kích thước chính xác **`(2952, 30, 384)`** (`float64`), không có giá trị thiếu/vô hạn (`NaN/Inf = 0`), và có **0 đoạn trùng lắp tuyệt đối** (`2.952/2.952` đoạn duy nhất).
- **Phân bố theo người (`cui_01`–`cui_11`, 11 người):** Tổng **1.731 mẫu tỉnh (`0`)** và **1.221 mẫu buồn ngủ (`1`, chiếm 41,4%)**. Toàn bộ **11/11 người** đều có cả hai lớp (tỷ lệ lớp 1 dao động từ 15,4% ở `cui_02` đến 70,6% ở `cui_03`).

## 2. Xác minh 5 kênh chung, đơn vị điện áp và phổ tần số

Đối chiếu trực tiếp từ mã nguồn tác giả (`LeaveOneOut_acc.py`, dòng 24–25), thứ tự 30 kênh của Cui được xác minh rõ ràng và ánh xạ **chính xác tên kênh** (không thay kênh gần giống) sang 5 kênh của DROZY:

| Thứ tự khóa trong dự án | Kênh DROZY | Chỉ số kênh trong Cui (0-based) | Tên kênh trong mã Cui | Độ lệch chuẩn Cui (µV) | Độ lệch chuẩn mẫu DROZY (µV) |
|---:|---|---:|---|---:|---:|
| 0 | `Fz` | 4 | `Fz` | 10,54 | 30,14 |
| 1 | `Cz` | 14 | `Cz` | 10,76 | 22,92 |
| 2 | `C3` | 13 | `C3` | 9,91 | 21,53 |
| 3 | `C4` | 15 | `C4` | 10,07 | 20,70 |
| 4 | `Pz` | 24 | `PZ` | 10,03 | 19,66 |

Chi tiết khóa trong [channel_mapping.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/channel_mapping.json).

- **Đơn vị điện áp:** Cả hai nguồn đều ở thang **microvolt (`µV`)** (trung vị biên độ tuyệt đối Cui = `5,59 µV`, p95 = `20,18 µV`; mẫu đối chiếu DROZY 1–45 Hz = `8,97 µV`, p95 = `35,61 µV`). Độ lệch chuẩn DROZY lớn hơn khoảng ~2 lần (nhất là ở `Fz`) vì DROZY giữ nguyên sóng gốc chưa tẩy nhiễu chớp mắt EOG bằng ICA, còn nguồn Cao/Cui đã tiền xử lý lọc nhiễu ICA ngoại tuyến. Do đó, bước chuẩn hóa theo từng kênh bằng trung bình/độ lệch chuẩn **chỉ tính trên tập học** là bắt buộc khi chuyển từ Cui sang DROZY.
- **Tần số lấy mẫu & chiều dài đoạn:** Đều là **128 Hz × 3 giây = 384 mẫu/kênh**. Tỷ lệ năng lượng trên 45 Hz của Cui chỉ `1,2%` (khớp lọc thông dải 1–50 Hz của Cao/Cui) và của DROZY sau lọc nhân quả 1–45 Hz là `1,3%`.

## 3. Khác biệt miền dữ liệu và giới hạn phải công bố

1. **Điện cực tham chiếu (reference electrode):** DROZY tham chiếu theo `A1`; bộ gốc Cao (2019) tham chiếu theo cặp `A1 + A2` (linked mastoids). Khác biệt tham chiếu có thể làm thay đổi phân bố biên độ giữa hai bán cầu (`C3` vs `C4`).
2. **Tiền xử lý ngoại tuyến của nguồn Cui:** Bộ dữ liệu tiền xử lý của Cao/Cui sử dụng lọc băng thông và ICA ngoại tuyến trên toàn bộ bản ghi. Do đó, học trước từ Cui chỉ kiểm chứng khả năng chuyển đặc trưng sang DROZY, **không chứng minh luồng xử lý EEG trực tuyến (online)**. Phần đánh giá trên DROZY ở S4 vẫn giữ nghiêm lọc một chiều nhân quả (`sosfilt` 1–45 Hz) chỉ trên quá khứ `[t − 30, t)`.
3. **Khác biệt bài toán và nhãn:** Nhãn Cui xuất phát từ bài mô phỏng lái xe lệch làn 90 phút (quy ước `1,5×/2,5× alert_rt`), khác bài PVT 10 phút của DROZY (`RT ≥ 500 ms`). Khi tinh chỉnh `E2` trên DROZY ở S4, lớp phân loại đầu ra nguồn của Cui được thay bằng đầu phân loại mục tiêu đích và thống kê `BatchNorm1d` được ước lượng lại từ tập học DROZY.
4. **Nhu cầu dữ liệu đích còn thiếu:** Bổ sung Cui chỉ giúp tăng nguồn học trước cho nhánh EEG, **không tăng thêm số người hay cặp camera–EEG–RT của DROZY** (vẫn là 13 người phát triển + 1 người giữ ngoài Người 1).
