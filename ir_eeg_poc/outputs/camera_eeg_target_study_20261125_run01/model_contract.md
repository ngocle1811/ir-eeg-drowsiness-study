# Hợp đồng đầu vào – đầu ra mô hình chỉ camera bàn giao cho Phong (`model_contract.md`)

**Cập nhật:** 25/11/2026 · **Phiên bản khóa:** `2026-11-25-v1` (khớp [final_lock.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/final_lock.json)).

## 1. Phạm vi và ý nghĩa đầu ra (đọc trước khi tích hợp)

- **Mô hình bàn giao:** `Camera_A = A3_temporal_split_lr` (hồi quy logistic 20 đặc trưng từ chuỗi mắt 30 giây, lưu tại [final_locked_camera_A.joblib](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/final_locked_camera_A.joblib)). **Chỉ sử dụng camera khi vận hành** — không đọc EEG, không cần bài kiểm tra PVT hay bất kỳ nhãn nào.
- **Ý nghĩa đầu ra (`p_lapse_risk` và `pred_lapse`):** Ước lượng **nguy cơ xảy ra lỗi phản ứng chậm (`PVT lapse ≥ 500 ms`)** tại thời điểm hiện tại `t` dựa trên **30 giây lịch sử nhân quả `[t − 30 s, t)`** ngay trước `t`.
- **Những điều KHÔNG được đặt tên hoặc suy diễn từ đầu ra này:**
  - Không gọi là xác suất gây tai nạn hoặc chẩn đoán giấc ngủ y khoa.
  - Không dùng trực tiếp ngưỡng `0,50` của mô hình này làm ngưỡng cảnh báo nhãn quan sát O hoặc còi báo trên xe thật.
  - Chưa đo tốc độ, bộ nhớ RAM hay sai số lượng tử hóa 8-bit trên bo **ESP32-P4**; mọi kiểm chứng hiện tại thực hiện trên CPU máy tính với mô hình ONNX float32.
  - Chất lượng hiện tại (**`person_BA = 57,0%`** trên tập giao 13 người, **`60,6%`** trên tập camera rộng 33 phiên) là **mốc nghiên cứu có tín hiệu thật nhưng chưa đạt mức vận hành (`recall ≥ 80%, FPR ≤ 20%`)**.

## 2. Yêu cầu dữ liệu từng khung hình từ luồng camera của Phong

Tại mỗi khung hình thu được (nhịp mục tiêu **15 khung/giây** đồng nhất; trên video 30 fps lấy mỗi 2 khung để giữ cùng chu kỳ `d ≈ 66,7 ms`):

| Trường đầu vào từng khung | Kiểu dữ liệu | Quy ước chính xác cần giữ |
|---|---|---|
| `source_s` | `float64` (giây) | Dấu thời gian thu thực của cảm biến camera (tăng nghiêm ngặt, **không** dùng tốc độ phát lại MP4). |
| `face_count` | `int` | Số mặt tìm được (`1` mới hợp lệ; `0` ghi `no_face`, `>1` ghi `multiple_faces`). Bản máy tính khóa YuNet ngưỡng `0,80` (trên ESP32-P4 cần kiểm đối chiếu lại bộ tìm mặt của bo). |
| `p_closed_36`, `p_closed_42` | `float32` trong `[0, 1]` | Điểm xác suất nhắm **thô chưa làm mượt** của hai vùng mắt (nhóm điểm PFLD `36..41` và `42..47`) sau softmax (`lớp 0 = nhắm`, `lớp 1 = mở`), cắt hình vuông `2 × khoảng cách khóe`, xoay theo trục khóe mắt về `32×32`, xám RGB565, chuẩn hóa `(px − 127) / 255`. |
| `ear_36`, `ear_42` | `float32` | Tỷ lệ độ mở mắt hình học **EAR** từ đúng 6 điểm PFLD của từng mắt: `(|p1−p5| + |p2−p4|) / (2 × |p0−p3|)`. |
| `crop_edge_36`, `crop_edge_42` | `bool` | `True` nếu hộp cắt chạm mép ảnh nguồn. Khung chỉ hợp lệ (`valid = True`) khi `face_count == 1`, cả hai mắt có điểm hữu hạn và cả hai cờ chạm biên đều `False`. |

## 3. Xử lý sự kiện, khoảng thiếu và kiểm tra độ phủ trong cửa sổ 30 giây `[t − 30 s, t)`

1. **Quy tắc hai ngưỡng (hysteresis) trên điểm thô `p_closed_pair = 0,5 × (p_closed_36 + p_closed_42)`:**
   - Đang `open` → chuyển sang `closed` khi `p_closed_pair > 0,60`.
   - Đang `closed` → thoát về `open` khi `p_closed_pair < 0,40`.
   - Trong đoạn `[0,40; 0,60]` → giữ nguyên trạng thái trước đó.
   - Bắt đầu chuỗi hoặc sau mỗi lần ngắt khoảng trống → trạng thái khởi đầu là `unknown` (không tự coi là mở hay nhắm).
2. **Ngắt khoảng trống (`gap_limit = 2,5 × d`):**
   - Với nhịp `15 fps` (`d ≈ 66,7 ms`), `gap_limit ≈ 166,7 ms`. Với `30 fps` (`d ≈ 33,3 ms`), `gap_limit ≈ 83,3 ms`.
   - Cho phép nối tính liên tục của một sự kiện qua tối đa **1 khung thiếu** nếu hai phía cùng trạng thái `closed`, nhưng **phần thời gian không quan sát được luôn tính vào `unknown`**, tuyệt đối không cộng vào thời lượng mắt nhắm (`observed_closed_s`).
   - Khoảng trống `≥ 2,5 × d` (mất ≥ 2 khung hoặc mất mặt liên tiếp) bắt buộc ngắt sự kiện và đặt lại trạng thái về `unknown`.
3. **Điều kiện từ chối do thiếu dữ liệu:**
   - Tính `coverage_30s = min(1.0, observed_time_s / 30.0)`.
   - Nếu `coverage_30s < 0,80` (hoặc ít hơn 5 khung trong cửa sổ) → **trả trạng thái `insufficient_eye_data`**, không phát dự đoán và không coi là “tỉnh táo”.

## 4. Đúng thứ tự 20 đặc trưng đầu vào của `A3_temporal_split_lr`

Từ cửa sổ `[t − 30, t)`, tách thành **5 giây cuối `[t − 5, t)`** và **25 giây nền `[t − 30, t − 5)`**, tính đúng 20 số theo thứ tự cố định:

1. `last5_pp_mean` — trung bình `p_closed_pair` trên các khung hợp lệ trong `[t−5, t)`
2. `last5_pp_q90` — phân vị 90% của `p_closed_pair` trong `[t−5, t)`
3. `last5_pp_max` — cực đại `p_closed_pair` trong `[t−5, t)`
4. `last5_closed_frac` — tỷ lệ thời gian nhắm trên thời gian quan sát được trong `[t−5, t)` (theo hysteresis)
5. `last5_longest_closed_s` — thời lượng quan sát được của đợt nhắm dài nhất trong `[t−5, t)` (giây)
6. `base25_pp_mean` — trung bình `p_closed_pair` trong `[t−30, t−5)`
7. `base25_pp_q90` — phân vị 90% của `p_closed_pair` trong `[t−30, t−5)`
8. `base25_closed_frac` — tỷ lệ thời gian nhắm quan sát được trong `[t−30, t−5)`
9. `delta_pp_mean` — `last5_pp_mean − base25_pp_mean`
10. `delta_closed_frac` — `last5_closed_frac − base25_closed_frac`
11. `last5_ear_mean` — trung bình `ear_pair` trong `[t−5, t)`
12. `last5_ear_q10` — phân vị 10% `ear_pair` trong `[t−5, t)`
13. `base25_ear_mean` — trung bình `ear_pair` trong `[t−30, t−5)`
14. `base25_ear_q10` — phân vị 10% `ear_pair` trong `[t−30, t−5)`
15. `delta_ear_mean` — `last5_ear_mean − base25_ear_mean`
16. `hyst_n_long_30s` — số đợt nhắm dài (`observed_closed_s ≥ 0,80 s`) trong toàn bộ 30 giây
17. `hyst_n_completed_30s` — số đợt nhắm hoàn chỉnh (mở → nhắm → mở) trong 30 giây
18. `hyst_longest_30s` — đợt nhắm quan sát dài nhất trong 30 giây (giây)
19. `eye_disagree_last5` — tỷ lệ khung hợp lệ trong `[t−5, t)` mà `(p_closed_36 ≥ 0,5) != (p_closed_42 ≥ 0,5)`
20. `coverage_30s` — tỷ lệ thời gian quan sát được trong 30 giây (`[0,80; 1,00]`)

## 5. Tiền xử lý, ngưỡng quyết định và kiểm tra nạp lại độc lập

- **Điền thiếu và chuẩn hóa:** Dùng đúng vector trung vị `median` và `StandardScaler` (`mean_`, `scale_`) lưu trong `final_locked_camera_A.joblib` (được học duy nhất trên 13 người phát triển 2–14; **không** tự tính lại trung bình/độ lệch chuẩn trên người đang chạy).
- **Dự đoán và ngưỡng đã khóa:** `p_lapse_risk = sigmoid(X_scaled @ coef + intercept)`; `pred_lapse = 1` nếu `p_lapse_risk ≥ 0,50` (ngưỡng chốt từ dự đoán ngoài mẫu trên nhóm phát triển).
- **Kiểm tra nạp lại độc lập:** Chạy `code/s6_standalone_reload_verify.py` (không nhập bất kỳ thư viện EEG hay tệp nhãn nào) đối chiếu 5 vector ví dụ đầu vào/đầu ra trong `s6_final/reference_io_examples.json` — kết quả xác minh lưu tại `s6_final/reload_verification.json`.
