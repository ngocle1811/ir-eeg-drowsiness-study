# Kế hoạch v3.3 — Tập trung Thuần Camera IR trên PC & Duyệt Nhãn Nhanh Gọn (Khi chưa thu thêm EEG mới)

**Ngày lập:** `28/11/2026` · **Kế thừa:** Toàn bộ nền tảng đã đạt chuẩn ở v2.1 và các kết quả đã chạy xong của v3.2 ([REPORT_V32_EXECUTION.md](file:///D:/test_cam/ir_eeg_poc/outputs/v3_2_pc_first_20261128/REPORT_V32_EXECUTION.md)).  
**Định hướng chốt lại:**
- **Trọng tâm duy nhất:** Xây bản **Hệ thống 2 Tầng thuần Camera IR tốt nhất trên PC** (Tầng 1 bắt sự kiện nguy hiểm tức thời `1–2s`; Tầng 2 đánh giá suy giảm tỉnh táo `30–60s` lúc mắt còn mở).
- **Tạm gác (không xóa vĩnh viễn):** Không chạy `SEED-VIG` và không chạy thu mới `V3-4` lúc này vì thiếu cặp dữ liệu đồng bộ `Video IR + EEG có O1/O2`. Nhánh nén xuống chip nhúng `ESP32-P4` để sau cùng.
- **Giữ nguyên kỷ luật khoa học:** Giữ nguyên dữ liệu/mô hình v2.1; chặn cứng Người 1 DROZY trong phát triển; không tự bịa nhãn thay người thật; không tự đẩy dữ liệu bị hạn chế bản quyền lên đám mây.

---

## 1. Việc làm trước mắt (Thứ tự gọn nhất, không làm thừa)

| Thứ tự | Bước | Ai làm | Thời gian dự kiến | Mục tiêu cụ thể |
|---:|---|---|---:|---|
| 1 | **F1a — Tạo trình duyệt nhãn phím tắt cục bộ** | Máy (code sẵn) | `~10 phút` | 1 trang web chạy trên máy bạn: tự phát clip, bấm `1/2/3` hoặc `B/E`, tự lưu CSV, tự qua clip kế. |
| 2 | **F1b — Duyệt Gói C trước, rồi A/B** | Bạn (người thật) | Tùy số đoạn cần tua lại | Ghi nhãn quan sát để tính chỉ số sơ bộ sau khi ghép sự kiện với cảnh báo. |
| 3 | **F1c — Chốt Tầng 1 + Sàng lọc `MediaPipe` + Vá `CausalConv1d`** | Máy | `~20 phút` | Tính chỉ số thật Tầng 1, sửa chống báo lặp gật đầu, so `MediaPipe` vs `PFLD` trên `360` khung IR, vá notebook. |
| 4 | **F2 — Nâng bộ đọc mắt `96×96` + `embedding` (`MRL Eye`)** | Máy (PC / GPU nếu hợp lệ bản quyền) | `1–3 giờ` | Lọc `33` cặp nhãn mâu thuẫn, đọ `CNN64 v3` vs `ResNet18-IR`, lấy `embedding` vùng quanh mắt. |
| 5 | **F3 — Nâng Tầng 2 Camera trên DROZY (dùng bộ máy G1 sẵn có)** | Máy | `~30–60 phút` | Đo công bằng lợi ích của `embedding` mắt + hệ số biểu cảm (nếu `MediaPipe` thắng) so với `A_reg` (`0,8079`). |
| 6 | **F4 — Kiểm ngoài DROZY (V3-3B) + Chạy thật 60 phút trên PC (V3-5)** | Máy + Bạn thử cam | `1–2 ngày` | Kiểm độ bền trên video camera ngoài DROZY và chạy thử trực tiếp bằng camera trên PC của bạn. |

---

## 2. Duyệt nhãn trước khi đánh giá

Mở [hướng dẫn duyệt video](HUONG_DAN_DUYET_VIDEO_IR.md). Chấm **Gói C trước** ở tốc độ 1× để tránh nhớ cảnh báo từ các clip chẩn đoán. Nếu cần, tua lại hoặc xem 0.5× để đặt mốc. Tiếp theo duyệt A, B1 và B2. Dùng nhãn “không nhìn rõ” khi clip bị khuất.

Gói C có 12 clip × 2 phút để thử cách chấm và đo sơ bộ trên các đoạn đã xem. Chỉ tính tỷ lệ bắt đúng khi có sự kiện người chấm xác nhận. Dùng dữ liệu kiểm tách biệt để đánh giá sau khi chốt cấu hình.

---

## 3. Chính sách thực dụng cho bài toán Gật Đầu trên DROZY

Bảng cảnh báo máy có 21 cảnh báo đầu, được gom thành 14 cụm để xem. Hai cụm dài 23,5 giây và 12,6 giây có nhiều cảnh báo. Kiểm tra clip để xác định chúng có phải báo lặp hay nhiều chuyển động khác nhau. Chỉ ghi hành vi quan sát được, như đầu gục rồi ngẩng hoặc cúi giữ đầu thấp.

**Quy tắc xử lý gọn, không sa đà tinh chỉnh quá mức trên vài mẫu:**
- Sau khi bạn duyệt xong `14` cụm Gói B:
  - Nếu **số ca đầu gục rồi ngẩng được xác nhận `< 5` ca**: Không tối ưu sâu bộ gật đầu trên DROZY. Ta khóa **Tầng 1 chính là Nhắm mắt dài (`≥ 1,2s`)**, còn bộ gật đầu chỉ vá 2 lỗi hiển nhiên (thêm **thời gian nghỉ chống báo lặp `cooldown = 3s`** + **chặn cúi giữ tĩnh kéo dài** hoặc yêu cầu đi kèm sụp mí/vận tốc rơi xuống) rồi ghi minh bạch là *"chức năng cảnh báo đầu phụ, kiểm chứng chống báo sai trực tiếp trên thử nghiệm PC 60 phút ở F4"*.
  - Nếu **số ca thật `≥ 5` ca**: Đo `Recall` và `FP/giờ` trước/sau khi thêm lọc cúi tĩnh + chống báo lặp trên Gói B & Gói C.

---

## 4. Lộ trình 4 Giai đoạn & Cổng Quyết định (Đi tiếp / Chưa đạt thì xử lý thế nào)

| Giai đoạn | Làm gì | Vì sao | Cổng ĐI TIẾP | Chưa đạt thì xử lý thế nào? |
|---|---|---|---|---|
| **F1 — V3-0 Nhanh & Sàng lọc mốc IR** | Xây trình duyệt phím tắt → bạn duyệt Gói C rồi A/B → tính chỉ số sơ bộ Tầng 1 sau khi ghép sự kiện → cài `mediapipe` so với `PFLD` trên `360` khung IR → vá `CausalConv1d` vào notebook v3.2. | Khóa chất lượng đầu vào và có số đo thật bằng mắt người cho Tầng 1 trước khi nâng cấp mô hình. | Có đủ nhãn người cho Gói A/B/C; chốt chọn `PFLD` hay `MediaPipe` dựa trên tỷ lệ bám, độ rung và độ trễ thực trên `360` khung IR. | Nếu `MediaPipe` rớt độ bám trên ảnh IR tối/đeo kính → **giữ `PFLD`**, không đổi mù (chỉ cân nhắc `SPIGA` nếu Gói A chứng minh `PFLD` trượt mốc nặng). |
| **F2 — V3-1 Bộ đọc mắt `96×96` + `embedding`** | Trích `96×96` từ `mrlEyes_2018_01.zip` (lọc `33` cặp trùng mâu thuẫn nhãn); so `CNN64 v3` vs `ResNet18-IR` (mở `ConvNeXt-Tiny` nếu còn lỗi kính/tối); hiệu chuẩn nhiệt độ chỉ trên `6` người `VAL`. | Nâng trực tiếp Tầng 1 (giảm nhắm sai khi đeo kính/mắt híp) và tạo vector `embedding` vùng mắt cho Tầng 2. | Trên `6` người `VAL`: vượt cổng ứng viên so `CNN64 v2` (`bỏ sót < 6,85%` và `FPR ≤ 4,42%`, ổn định `3/3 seed`). | Phân tích nhóm lỗi kính/phản xạ/ánh sáng trên `VAL`, chỉnh tăng cường IR; nếu vẫn không thắng thì giữ `CNN64 v2` làm mốc nhẹ, không ép thay. |
| **F3 — V3-2 Tầng 2 Camera nâng cấp trên DROZY** | Trích nhánh `v3_pc_features` riêng cho `33` phiên DEV (chặn Người 1); chạy bảng đối chứng công bằng trên bộ máy G1 (`A_reg` 24 kênh → `+ embedding PCA {8,16}` → `+ blendshapes` nếu F1 thắng; kiểm phụ 1 lần `AUX/KD` đã hiệu chuẩn Thầy). | Kiểm chứng công bằng trên cùng `244` phút & `115` phút mắt mở xem đặc trưng vi mô vùng mắt có nâng điểm so mốc `A_reg` (`0,8079` / `0,7180`) không. | Cải thiện thực chất trên toàn tập hoặc nhóm mắt mở (`AUC`, `pBA`, `Brier` tốt hơn `A_reg`, không làm vỡ `FPR`, giữ sai khác nạp lại `< 1e-6`). | Nếu `embedding` thêm vào bị học vẹt trên 13 người (điểm tụt) → giữ `A_reg` 24 kênh + hồi quy `1000/mean_RT_ms` làm lõi Tầng 2, không cố nhồi thêm chiều. |
| **F4 — Kiểm ngoài (V3-3B) & Chạy thật 60 phút PC (V3-5)** | Kiểm độ bền Tầng 1 ngoài DROZY (`UTA-RLDD` có sẵn + xin `UL-DD`/`NTHU-DDD` nếu được duyệt); ghép bản PC 2 tầng hoàn chỉnh (Tầng 1 + Tầng 2 + từ chối `ABSTAIN` khi mất mặt) chạy thử `60` phút trên PC thật. | Kiểm khả năng chạy ổn định trên PC và tìm lỗi Tầng 1 với người, kính và ánh sáng khác. | Chạy liên tục `60` phút ổn định bộ nhớ, đo rõ `ms/khung` toàn luồng, tách biệt được nói chuyện / cúi nhìn bàn phím với nhắm mắt dài. | Công bố trung thực giới hạn (ví dụ ngưỡng ánh sáng tối thiểu, kính phản xạ mạnh) và sửa trực tiếp lỗi thực tế trước khi đóng gói bàn giao `final_lock_v3_pc.json`. |

---

## 5. Phân biệt rõ Phạm vi & Giới hạn trung thực của bản v3.3

- **Đã xong (không làm lại):** Cổng G0 (hợp đồng, kiểm toán MRL, hồ sơ quyền dữ liệu), cắt toàn bộ clip Gói A/B/C và `360` khung sàng lọc IR, Cổng G1 (`CausalConv1d`, dừng–tiếp tục `checkpoint` sai khác `0,0`, bộ `OOF` 2 tầng sạch `0` vi phạm), Pilot 8 nhánh v3.2 trên `244` phút, và giao thức + mô phỏng sức kiểm V3-4.
- **Tạm gác (ghi rõ là giới hạn mở cho hướng tiếp theo):**
  - Không chứng minh (cũng không bác bỏ hoàn toàn) được lợi ích của Thầy EEG có `O1/O2` đối với Camera vì chưa có tập dữ liệu ghép mới V3-4.
  - Không chạy `SEED-VIG` trừ khi bạn chủ động yêu cầu mở thêm nhánh nghiên cứu EEG riêng.
  - Không lượng tử hóa `INT8` hay đo chip `ESP32-P4` trước khi bản PC ở F4 hoàn chỉnh.
- **Quyền dữ liệu khi chạy F2 (MRL Eye):** Nếu chạy trên PC cục bộ thì hoàn toàn hợp lệ; nếu muốn đẩy tensor `MRL 96×96` lên Kaggle GPU cho nhanh thì xác minh lại điều khoản phân phối của MRL trước khi tải lên.
