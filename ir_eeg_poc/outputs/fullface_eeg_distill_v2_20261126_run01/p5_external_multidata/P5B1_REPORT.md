# Báo cáo Pha P5B-1 — Kiểm định dữ liệu camera sẵn có trên đĩa (MRL Eye 64×64 & UTA-RLDD 5-fold)

**Nhánh:** `exp/v2-p5b1-mrl-uta-camera` (tách từ `v2-p4-distill-result` / `7dc98bc`) · **Không tải thêm dữ liệu ngoài.**

## 1. Kiểm kê thực tế dữ liệu trên đĩa
- **MRL Eye (`data/external/public_eye_20261119/mrl/mrlEyes_2018_01.zip`):** Khớp SHA-256 `17ff89928005cb6e...`; giải mã thành công **84.898/84.898 ảnh** (0 lỗi), 37 người, nhãn đảo chuẩn `1 = nhắm`, `0 = mở`. Giữ nguyên phép chia 26 người học / 6 người chọn / 5 người kiểm (`seed = 20261119`).
  - **Công bố lịch sử bắt buộc:** 5 người kiểm (`s0024, s0027, s0029, s0031, s0033`) **đã từng được xem** ở vòng `public_eye_20261119_run01` (19/11/2026, mạng 32×16 cũ đạt `macro-F1 = 0,7519`, bỏ sót mắt nhắm `32,65%`, báo nhắm sai `11,21%`).
- **UTA-RLDD:**
  - Bộ đặc trưng chớp mắt tác giả (`data/external/public_eye_20261119/uta/author_repo/`): đủ 20 mảng `.npy` (5 fold, `8.661` chuỗi kiểm × 30 lần chớp × 4 thông số, `allow_pickle=False` đạt).
  - Video RGB thô cục bộ (`outputs/uta_temporal_20261120_run01/raw/`): chỉ có **73 tệp (42,01 GB)** thuộc Fold 2 & Fold 3, **KHÔNG phải toàn bộ 60 người**.

## 2. Kết quả MRL Eye 64×64 (`MrlEyeCNN64`, 66.402 tham số) so với đối chứng 32×16 (`TinyEye32x16`, 954 tham số)

*Kiểm tra bất biến 1 mẫu so với cả lô (`BatchNorm2d(track_running_stats=True)`): `max_diff = 7,45×10⁻⁹` (ĐẠT).*

| Mô hình (ngưỡng 0,5) | Tập 6 người chọn (`VAL`) — `macro-F1` | `VAL` bỏ sót mắt nhắm (`miss_closed`) | `VAL` báo nhắm sai (`open_fpr`) | Tập 5 người kiểm (`TEST`, đã từng xem 19/11) — `macro-F1` | `TEST` bỏ sót mắt nhắm | `TEST` báo nhắm sai |
|---|---:|---:|---:|---:|---:|---:|
| Đối chứng `TinyEye32x16` (lịch sử 19/11) | `0,7825` | — | — | `0,7519` | `32,65%` | `11,21%` |
| Đối chứng `TinyEye32x16` (tái chạy 3 seed) | `0,7837` | `9,09%` | `36,51%` | `0,7245` | `34,71%` | `13,35%` |
| `MrlEyeCNN64` seed 11 (epoch 5) | `0,9276` | `6,56%` | `6,88%` | — | — | — |
| **`MrlEyeCNN64` seed 29 (epoch 9 — ĐÃ CHỌN trên VAL)** | **`0,9354`** | **`6,85%`** | **`4,42%`** | **`0,8999`** | **`20,63%`** | **`2,22%`** |
| `MrlEyeCNN64` seed 47 (epoch 9) | `0,9284` | `2,27%` | `13,94%` | — | — | — |

- **Đánh giá cổng sàng lọc trên 6 người chọn (`VAL`):** Chọn mô hình `MrlEyeCNN64` seed 29 theo `macro-F1` cao nhất trên `VAL` (`0,9354` vs `0,7837`) trước khi xem `TEST`. Mức giảm tương đối lỗi bỏ sót mắt nhắm trên `VAL` là **`24,6%`** (chưa chạm ngưỡng cứng `≥ 30%`, dù báo nhắm sai giảm rất mạnh `−32,09` điểm phần trăm; trên `TEST` bỏ sót mắt nhắm giảm tương đối `40,6%` từ `34,71%` xuống `20,63%` và báo nhắm sai chỉ còn `2,22%`).
- **Quyết định trung thực:** Ghi `VAL gate_pass = False` (không đổi sang seed 47 sau khi thấy kết quả), giữ nguyên bộ đọc mắt khóa `open_closed_eye_official.onnx` cho khóa cuối P6, và lưu `MrlEyeCNN64` làm hướng mở rộng có triển vọng rõ rệt cho vòng sau (khi nào thay bộ đọc ảnh trên DROZY sẽ trích lại toàn bộ 33 phiên và đánh giá lại toàn bộ A/T/C theo đúng quy tắc mục 5/P5B).

## 3. Kết quả UTA-RLDD 5-fold đặc trưng chớp mắt (`N = 8.661` chuỗi kiểm, 3 mức `0 / 5 / 10`)

| Mô hình (huấn luyện lại trên 5 fold UTA) | Số tham số | `mean_5fold_macro_f1` (mean 3 seed) | `ΔF1 vs Logistic` | Bỏ sót mức 10 → 0 | Báo nhầm tỉnh 0 → cảnh báo |
|---|---:|---:|---:|---:|---:|
| `blink_stats16_lr` (thống kê 16 chiều) | 51 | `0,4812` | — | `22,53%` | `20,02%` |
| **`BlinkGRU16`** (GRU 1 lớp 16 nút, 3 seed) | `1.107` | **`0,5183`** | **`+0,0371`** | **`12,46%`** | `23,89%` |
| `BlinkTCNGRU32` (cùng họ TCN+GRU+Attn, 3 seed) | `9.955` | `0,5039` | `+0,0227` | `12,55%` | `26,94%` |

- **Giới hạn bắt buộc:** Thí nghiệm này huấn luyện lại từ đầu trên chuỗi đặc trưng chớp mắt **ngoại tuyến** (chuẩn hóa bằng 1/3 cuối video tỉnh biết trước theo `Preprocessing.py` của tác giả UTA, nguồn video RGB màu), **không phải** chuyển mô hình đã khóa từ DROZY sang UTA, **không đồng nhất** nhãn 3 mức `0/5/10` với PVT/KSS DROZY, và **không gọi** thí nghiệm chỉ chớp mắt là xác minh toàn khuôn mặt.

## 4. Nhánh tùy chọn cần tải dữ liệu ngoài (chưa thực hiện — chờ người dùng xác nhận)
- **P5A-2 (`SEED-VIG`):** Cần xác nhận nguồn SJTU BCMI, giấy phép học thuật (không phân phối lại), dung lượng và quyền tải trước khi tạo nhánh `exp/v2-p5a-opt-seedvig`.
- **P5B-2 (`NTHU-DDD` / bổ sung video `UTA-RLDD`):** `NTHU-DDD` yêu cầu thủ tục cấp quyền/biểu mẫu riêng; `UTA-RLDD` bản đầy đủ 60 người khoảng ~111 GB (hiện trên đĩa chỉ có 42 GB Fold 2–3). Chưa tải thêm dữ liệu ngoài nào trong vòng chạy này.
