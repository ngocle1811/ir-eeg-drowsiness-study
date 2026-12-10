# Quy trình Chấm Nhãn Người Thật và Hợp đồng Đối khớp Sự kiện (V3-0 — Kế hoạch v3.2)

Tài liệu này khóa toàn bộ quy tắc chấm bằng người thật **trước khi bắt đầu chấm** để bảo đảm kết quả đo Tầng 1 (nhắm mắt dài và gật đầu) trung thực, có thể lặp lại và không bị thiên lệch bởi cảnh báo máy.

## 1. Nguyên tắc chống thiên lệch (Bắt buộc)
1. **Chấm mù với cảnh báo máy:** Gói C (`pack_c_continuous_2min/blind_clips/C01..C12.mp4`) là video IR sạch, **không vẽ điểm mốc, không hiện nhãn KSS, không hiện cảnh báo máy**.
2. **Hai người chấm độc lập (`Rater A` và `Rater B`):** Mỗi người chấm riêng vào file riêng (`pack_c_rater_A_blind.csv` và `pack_c_rater_B_blind.csv`), không trao đổi trước khi nộp.
3. **Tách lượt chẩn đoán:** Lớp vẽ mốc 68 điểm (Gói A `overlay/`, Gói B `overlay/`) chỉ mở ở **lượt chẩn đoán nguyên nhân lỗi sau khi chấm xong** để phân tách lỗi mốc với lỗi phân loại.
4. **Phân biệt nhãn chuyển động với suy đoán buồn ngủ:** Người chấm chỉ ghi **hành vi quan sát được** (mắt đóng, đầu gục xuống rồi bật lên, ngáp, nói chuyện, cúi nhìn xuống); không tự suy đoán "người này chắc buồn ngủ".

## 2. Khóa định nghĩa biên sự kiện và khung không rõ
| Loại sự kiện | Điểm bắt đầu (`start_s`) | Điểm kết thúc (`end_s`) | Mẫu đối chứng bắt buộc tách riêng |
|---|---|---|---|
| **Nhắm mắt dài** (`eye_long`) | Khung đầu tiên hai mí mắt khép kín hoàn toàn (không thấy tròng đen). | Khung đầu tiên mí mắt mở tách ra thấy lại tròng đen. Mốc cơ sở `≥ 1,2s`; mốc ứng viên `≥ 1,5s` (chỉ chọn trên tập chỉnh). | Chớp mắt nhanh (`< 0,5s`), nheo mắt do chói/nhìn gần. |
| **Gật đầu** (`head_nod`) | Khung đầu bắt đầu rơi xuống có gia tốc (trán/mũi đi xuống rõ). | Khung đầu giật ngẩng lên hồi vị trí hoặc chạm đáy nếu ngục hẳn kéo dài. Cần phân biệt **diễn tiến chuyển động gục–hồi**. | **Cúi nhìn xuống có chủ đích** (giữ đầu thấp đều, mắt nhìn xuống bàn phím/màn hình), chỉnh tư thế ghế. |
| **Ngáp vs Nói** (Gói A) | Miệng mở rộng kèm hít sâu, kéo dài `≥ 2,0s`. | Miệng khép lại hoàn toàn. | **Nói chuyện / cười** (môi đóng mở nhanh nhịp lặp, không có pha mở rộng giữ). |
| **Khung không rõ** (`unknown`) | Mặt khuất, mờ mạnh, quay ngang quá góc hoặc mất khung hình. | Khi thấy lại rõ hai mắt / khuôn mặt. **Không gán là mở hay nhắm.** | — |

## 3. Quy tắc nối khoảng mất, ghép 1 cảnh báo – 1 sự kiện và chống báo lặp
- **Nối khoảng mất (`gap bridging`):** Phía máy chỉ nối qua tối đa 1 khung thiếu (`< 2,5 × dt`, với 15 Hz là `< 167 ms`) nếu hai bên cùng trạng thái nhắm; thời gian khoảng mất ghi vào `bridged_unknown_s`, **không cộng vào thời gian nhắm quan sát được**. Khoảng mất `≥ 2,5 × dt` cắt sự kiện và đặt về `unknown`.
- **Ghép 1 cảnh báo – 1 sự kiện (`1-to-1 matching`):**
  - Một cảnh báo máy tại `alarm_time_s` (khoảng `[start_m, end_m]`) được ghép với một sự kiện người thật `[start_h, end_h]` nếu khoảng chồng lấn `> 0` hoặc `alarm_time_s` nằm trong `[start_h, end_h + 1,0s]`.
  - Áp dụng ghép 1–1 tối ưu (ưu tiên khoảng cách thời gian nhỏ nhất). Nếu một sự kiện người thật có 2 cảnh báo máy trong cùng sự kiện → cảnh báo đầu là `TP`, cảnh báo thứ 2 ghi nhận riêng là **báo lặp (`duplicate_alarm`)** (quy tắc chống báo lặp khuyến nghị: `cooldown = 3,0s` sau khi kết thúc sự kiện).
  - Một cảnh báo máy không ghép được sự kiện nào → `FP` (báo sai).
  - Một sự kiện người thật không có cảnh báo ghép được → `FN` (bỏ sót).
- **Độ trễ báo động:** Báo cả 2 con số riêng biệt:
  1. `latency_from_onset = alarm_time_s - start_h` (từ lúc bắt đầu nhắm/gật).
  2. `latency_from_threshold = alarm_time_s - (start_h + 1.2)` đối với nhắm mắt (độ trễ sau khi đã đủ ngưỡng 1,2 giây).
- **Tỷ lệ thời gian không phục vụ (`non_service_rate`):** Tổng thời gian trạng thái `unknown` / tổng thời gian clip.

## 4. Phân xử bất đồng giữa 2 người chấm và báo cáo độ đồng thuận
- Tính trước khi phân xử:
  - Độ đồng thuận sự kiện (tỷ lệ ghép trùng `F1_inter_rater` và `Cohen's κ` theo cửa sổ 1 giây).
  - Sai khác biên tuyệt đối trung vị (`|start_A - start_B|`, `|end_A - end_B|`, tính bằng giây).
- Bất đồng lớn hơn `0,3s` ở biên hoặc chỉ 1 người ghi sự kiện → đưa sang lượt **phân xử đồng thuận (`adjudication`)**, ghi rõ nguồn quyết định (`consensus_adjudicated`), không xóa bản ghi gốc của `Rater A` và `Rater B`.

## 5. Giới hạn thống kê của Gói C (24 phút) và ngưỡng mở rộng
- Gói C gồm **12 clip × 2 phút = 24 phút (`0,40 giờ`)** trải đều trên 12 người phát triển (`4 KSS≤3`, `4 KSS 4–6`, `4 KSS≥7`, có cả đoạn 0 cảnh báo máy; lưu đủ trọng số lấy mẫu nghịch đảo trong `pack_c_sampling_manifest.json`).
- **Cảnh báo thống kê (Mục 4 v3.2):** Ngay cả khi đo được `0` báo sai trên `0,40 giờ`, cận trên tin cậy 95% một phía theo phân phối Poisson vẫn là:
  $$\lambda_{\text{upper, 95\%}} = \frac{-\ln(0{,}05)}{0{,}40\text{ giờ}} \approx 7{,}49\text{ báo sai/giờ}$$
- Muốn chứng minh cận trên 95% `≤ 1,0 báo sai/giờ` (ngay cả khi 0 báo sai), cần tối thiểu **3,0 giờ** video sạch không tương quan (và nhiều hơn nữa do tương quan trong cùng một người).
- Vì vậy, **Gói C 24 phút có đúng 1 mục đích: chạy thử hướng dẫn chấm, đo độ đồng thuận 2 người chấm, và ước lượng sơ bộ tỷ lệ sự kiện để tính cỡ mẫu mở rộng cho tập chỉnh/kiểm tách người độc lập.** Không dùng 24 phút để tuyên bố Tầng 1 đã đạt chuẩn báo sai thấp.
- Không dùng `KSS ≤ 3` làm nhãn "chắc chắn không có sự kiện" — mọi đoạn `KSS ≤ 3` vẫn phải được người thật xem đầy đủ.
