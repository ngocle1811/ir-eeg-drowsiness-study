# Quyết định chọn mục tiêu nghiên cứu (S0 — Target Decision)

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
