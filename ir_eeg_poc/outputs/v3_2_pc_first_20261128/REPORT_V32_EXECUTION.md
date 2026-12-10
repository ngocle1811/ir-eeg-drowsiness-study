# Báo cáo Đánh giá Kế hoạch v3.2 và Kết quả Thực thi Cổng G0, V3-0, G1, V3-2 Pilot & Chuẩn bị V3-4

**Ngày thực thi:** `28/11/2026` · **Thư mục đầu ra riêng (giữ nguyên toàn vẹn v2.1 và dữ liệu gốc):** `D:\test_cam\ir_eeg_poc\outputs\v3_2_pc_first_20261128`  
**Rào chắn chống rò rỉ:** Tuyệt đối chỉ dùng 13 người phát triển DROZY (`2..14`), **chặn cứng Người 1** trong toàn bộ bước thực thi; không tự tạo nhãn thay người thật; không tự tải dữ liệu ngoài có giấy phép hay đẩy dữ liệu lên đám mây.

---

## 1. Việc cần làm trước mắt (Tóm tắt điều hành)

### Kết luận về bản Kế hoạch v3.2 (so với v3.1)
- **Có — Kế hoạch v3.2 chặt chẽ hơn v3.1 rất nhiều về cả mặt khoa học lẫn kỹ thuật mã nguồn.** Bản v3.2 đã vá 6 lỗ hổng chí mạng của v3.1 (gồm: lỗi toán học tự triệt tiêu trọng số mắt mở `0,25` trong hàm phạt chưng cất, lỗi xử lý mắt chưa rõ `NaN`, lỗi tính `BCE` trong `autocast`, lỗi cổng MRL cũ chấp nhận báo sai tới `38,51%`, lỗi gộp nhiều thay đổi trong cùng một nhánh đối chứng, và lỗi coi `Private dataset` trên đám mây là đã có quyền pháp lý).
- **Tuy nhiên, v3.2 vẫn còn 4 điểm hở kỹ thuật nhỏ** mà mình đã phát hiện khi đối chiếu thẳng với mã nguồn và dữ liệu thực (chi tiết ở Mục 2.2), trong đó đáng chú ý nhất là: **(i)** mô hình mẫu `FullfaceTCNGRUv3` ở Ô 4 của notebook v3.2 vẫn dùng tích chập 1 chiều hai chiều (`padding=1`, `padding=2, dilation=2`) thay vì tích chập nhân quả đệm trái (`CausalConv1d`); và **(ii)** notebook v3.2 mới là khung hỗ trợ (`training_executed: false`), chưa có bộ huấn luyện hoàn chỉnh (`trainer`), bộ tạo dự đoán ngoài lượt học (`OOF`) đúng ranh giới 2 tầng hay kiểm thử dừng–tiếp tục trạng thái học (`checkpoint`).

### Đã thực hiện xong những gì theo đúng "3 việc tuần này" của v3.2?
1. **Đạt Cổng G0 (Hợp đồng, kiểm toán dữ liệu & hồ sơ quyền dữ liệu):** Đã đo kiểm thực tế sự khác biệt nhãn/cửa sổ giữa v2.1 và v3.2, chẩn đoán định lượng lỗi Người 4 & Người 6, kiểm toán toàn bộ `84.898` ảnh gốc MRL Eye (phát hiện 38 cặp ảnh trùng byte và 33 cặp mâu thuẫn nhãn trong cùng người), và lập hồ sơ giấy phép/riêng tư cho cả 7 nguồn dữ liệu.
2. **Hoàn tất phần chuẩn bị kỹ thuật V3-0:** Đã xuất nhật ký thời điểm đầy đủ cho cả `65` sự kiện mắt nhắm dài (`≥ 1,2s`) và `21` ứng viên gật đầu (`≥ 1,0s`), cắt xong toàn bộ clip video `.mp4` cho **Gói A (`21` clip 5s)**, **Gói B (`21` clip gật đầu 8s + đồ thị)**, **Gói C (`12` clip mù liên tục 2 phút rải 12 người, 2 bảng chấm riêng cho 2 người chấm độc lập)** và trích **360 khung / 30 đoạn sàng lọc bộ mốc IR**. *(Nhãn người thật vẫn giữ nguyên trạng thái `PENDING_HUMAN_REVIEW`, không tự bịa.)*
3. **Đạt Cổng G1 và chạy xong Pilot đối chứng 8 nhánh V3-2 trên 244 phút đồng bộ DROZY:** Đã xây bộ huấn luyện nhân quả hoàn chỉnh, chứng minh sai khác `0,0` khi cắt tương lai, khi dừng–nạp lại–chạy tiếp `checkpoint`, và khi nạp lại chỉ camera trên CPU `float32`; tạo thành công bảng dự đoán ngoài lượt học (`OOF`) 2 tầng sạch tuyệt đối (`481` bản ghi, `0` vi phạm ranh giới cả vòng ngoài lẫn vòng nội bộ); và đo đầy đủ 8 nhánh đối chứng công bằng (`13 người × 3 lượt nội bộ × 3 seed`).
4. **Chuẩn bị V3-4:** Chạy mô phỏng sức kiểm thống kê theo đơn vị người từ phương sai đo thực trên DROZY và khóa giao thức thu thử `3–5` người phát triển.

### 3 việc bạn (người thật) cần làm/quyết định tiếp theo
1. **Duyệt nhãn người thật cho V3-0:** Mở hướng dẫn khóa sẵn `v30_human_review_and_landmarks/V30_LABELING_AND_MATCHING_PROTOCOL.md` và chấm Gói A, Gói B, Gói C (đặc biệt Gói C nên có 2 người chấm mù độc lập).
2. **Nếu muốn sàng lọc đối đầu `MediaPipe` với `PFLD` trên 360 khung IR đã cắt:** Cài `mediapipe` + tải file `face_landmarker.task` cục bộ rồi chạy script có sẵn `compare_ir_landmark_backends.py`. *(Hiện máy PC cục bộ chưa cài `mediapipe` và `torchvision`.)*
3. **Tổ chức thu thử `3–5` người phát triển (V3-4) có điện cực vùng chẩm `O1/O2`:** Làm theo giao thức `v34_pilot_protocol_and_power/V34_PILOT_COLLECTION_PROTOCOL.md` để đo đồng bộ thực `< 30 ms`, chất lượng EEG và cập nhật lại cỡ mẫu chính thức.

---

## 2. Đánh giá chi tiết Kế hoạch v3.2 (Đã chặt chẽ hơn ở đâu? Còn điểm hở nào?)

### 2.1. Các điểm v3.2 đã siết chặt rõ rệt so với v3.1
| Hạng mục | Lỗ hổng ở bản v3.1 | Cách v3.2 đã khắc phục |
|---|---|---|
| **Hàm phạt chưng cất mắt mở (`eyes_open_weighted_kd_loss`)** | Chia cho tổng `(kd_mask * eo_weight * sample_w)` → khi cả lô cùng nhắm mắt (`0,25`), thừa số `0,25` ở tử và mẫu tự triệt tiêu; nhãn mắt `NaN` bị ép thành nhắm; tính `BCE` trong `autocast` dễ lỗi. | Tách mẫu số thành `(valid * sample_w).sum()` để giữ đúng lực giảm `0,25`; bỏ KD khi trạng thái mắt chưa biết (`NaN`); ép `float32` ngoài `autocast`. |
| **Cổng thay thế bộ đọc mắt MRL** | Cổng cũ cho phép tỷ lệ báo nhắm sai (`open_fpr`) lên tới `38,51%`, trong khi `CNN64 v2` đã hạ xuống `4,42%`. | Giữ cổng cũ chỉ để đối chiếu lịch sử; thêm cổng ứng viên mới so trực tiếp với `CNN64 v2` (`miss < 6,85%`, `FPR ≤ 4,42%`), và không loại `CNN64` chỉ vì hụt cổng cũ. |
| **Tăng cường ảnh mắt (`IREyeAugmentDataset`)** | Dùng `np.roll` làm mép ảnh cuộn vòng từ cạnh trái sang cạnh phải; nhầm chiều `H/W` ở đốm chói kính. | Đổi sang đệm mép `np.pad(..., mode="edge")` và sửa đúng tọa độ `(W, H)`. |
| **Ranh giới dự đoán ngoài lượt học (`OOF` — *Out-of-Fold*)** | Chưa khóa cách sinh mục tiêu Thầy riêng trong từng lượt nội bộ của Trò → người kiểm nội bộ có nguy cơ đi vòng qua Thầy. | Khóa nguyên tắc OOF 2 tầng: với mỗi phần học Trò `S` (cả vòng ngoài lẫn vòng nội bộ), chia chéo Thầy chỉ trong `S`, kể cả chuẩn hóa/chọn tham số/hiệu chuẩn. |
| **Hiệu chuẩn nền cá nhân 5 phút** | Chỉ trừ trung vị và chia độ trải tứ phân vị (xóa mất mức nền tuyệt đối), không kiểm nền đã kết thúc hay đã xác nhận chưa. | Giữ cả đặc trưng tuyệt đối + độ lệch nền, sàn chia học trên tập huấn luyện, bắt buộc `prediction_time_s ≥ baseline_end_s`, từ chối nền hỏng để quay về mô hình không nền riêng. |
| **Nhãn người V3-0 & cỡ mẫu V3-4** | Tưởng `m2b_technical_alarms.csv` có sẵn thời điểm; coi 24 phút đủ đo báo sai thấp; coi 20–30 người đủ chứng minh `ΔAUC = 0,015`; đếm sai `4–8` kênh cho 5 vị trí đo. | Yêu cầu xuất nhật ký thời điểm trước cắt clip; chứng minh 24 phút có cận trên Poisson ~`7,5`/giờ nên chỉ dùng thử hướng dẫn chấm; yêu cầu mô phỏng sức kiểm từ lô thử `3–5` người; sửa tối thiểu `5` kênh đo (`O1/O2/Fz/Cz/Pz`) chưa tính tham chiếu/đất. |
| **GPU, `checkpoint` và quyền dữ liệu** | Dùng `ThreadPoolExecutor` giả song song 2 GPU; coi `Private` trên Kaggle/RunPod là đủ quyền; hứa tổng `$10–$30`. | Ghi rõ cần tiến trình riêng, bỏ cam kết chi phí chưa đo, tách rõ **Private ≠ giấy phép** và bắt buộc lập hồ sơ pháp lý từng bộ dữ liệu. |

### 2.2. Bốn điểm hở kỹ thuật còn sót trong v3.2 (đã xác minh và xử lý khi thực thi)
1. **Lỗi không nhân quả trong `FullfaceTCNGRUv3` của notebook v3.2 (`build_v3_kaggle_notebook.py` dòng 258–260):** Ô 4 dùng `nn.Conv1d(..., padding=1)` và `padding=2, dilation=2` — đây là tích chập nhìn cả hai phía (trước và sau) trong cửa sổ 30 giây, trái với nguyên tắc *"cấm lọc hai chiều"* ở Mục 3 v3.2. Trong bộ huấn luyện thực thi `v32_g1_trainer_and_pilot.py`, mình đã thay bằng tích chập đệm trái `CausalConv1d` và kiểm thử cắt tương lai đạt sai khác `0,0`.
2. **Độ lệch mục tiêu hồi quy và định nghĩa cửa sổ dự báo so với v2.1:** V3.2 đề xuất hồi quy `1000 / mean_RT_ms` (khác `mean(1000 / RT_ms)` của v2.1) và bài dự báo `[t-60, t) → [t+30, t+60)` (khác `[t-30, t) → [t, t+60)` của v2.1). Mình đã kiểm toán số liệu thực cả hai ở Cổng G0 bên dưới để tránh so nhầm đơn vị.
3. **Thiếu quy tắc số hóa chi tiết cho V3-0 và thiếu `trainer` thực thi trong notebook:** Mục 4 v3.2 nêu nguyên tắc chấm nhưng chưa có bộ quy tắc ghép 1–1, chống báo lặp và phân xử cụ thể; notebook mới là khung 5 ô hỗ trợ. Cả hai đã được hoàn thiện thành văn bản khóa (`V30_LABELING_AND_MATCHING_PROTOCOL.md`) và mã chạy thực (`v32_g1_trainer_and_pilot.py`).
4. **Hạ tầng cục bộ hiện tại:** Máy PC hiện dùng CPU (`PyTorch 2.13.0+cpu`, không có GPU CUDA) và chưa cài `mediapipe`, `torchvision`, `insightface`, `timm`. Do đó phần so đối đầu trực tiếp `MediaPipe` và huấn luyện `ResNet18/ConvNeXt-Tiny` chưa chạy được ở lượt cục bộ này (đã chuẩn bị sẵn dữ liệu kiểm toán và giao diện script).

---

## 3. Kết quả Cổng G0 — Hợp đồng, Kiểm toán Dữ liệu và Hồ sơ Quyền Dữ liệu

*(Tệp chi tiết: `g0_contract/g0_contract_v32.json`, `g0_contract/G0_DATA_GOVERNANCE_V32.md`, `v31_mrl_audit/v31_mrl_source_audit.json`)*

1. **Kiểm toán phản xạ `PVT` gốc trên 33 phiên phát triển DROZY (`3.093` kích thích):**
   - `0` dòng mất đáp ứng, `0` đáp ứng sớm `< 100 ms`, `510` lần phản ứng chậm `≥ 500 ms`, `48` lần `≥ 1.000 ms`, `3` lần `≥ 3.000 ms` (lớn nhất `4.494 ms`).
   - Khoảng cách trung vị giữa 2 kích thích là **`6,374 giây`**.
2. **So sánh `1000 / mean_RT_ms` (v3.2) với `mean(1000 / RT_ms)` (v2.1) trên 244 phút đồng bộ:**
   - Theo bất đẳng thức Jensen, `mean(1000/RT_ms)` luôn lớn hơn hoặc bằng `1000/mean_RT_ms` (`trung bình 2,6341` so với `2,5428 giây⁻¹`), sai khác trung bình `0,0913`, phân vị 95% là `0,3068` và **lớn nhất lên tới `0,9641 giây⁻¹`** (tương quan Pearson `r = 0,9718`, Spearman `ρ = 0,9832`).
   - `1000 / mean_RT_ms` bám đơn điệu hoàn hảo với ngưỡng nhị phân `mean RT ≥ 450 ms` (`≤ 2,222 giây⁻¹`).
3. **Kiểm tra khả thi cửa sổ dự báo 30 giây `v3.2 [t-60, t) → [t+30, t+60)`:**
   - Do kích thích PVT dày (`~6,4s`), `0/297` cửa sổ bị loại vì `< 3` phản ứng (trung vị **`5` phản ứng/cửa sổ 30s**, so với `9` phản ứng/cửa sổ 60s). Nhóm có đồng bộ đạt `261` cửa sổ camera+sync (`56` dương, `11` người đủ 2 lớp — chưa trừ lọc phủ EEG từng đoạn). Tuy nhiên vì chỉ lấy trung bình trên ~5 phản ứng, nhiễu nhãn sẽ lớn hơn cửa sổ 60 giây, nên giữ song song bảng đối chiếu với định nghĩa v2.1.
4. **So sánh định nghĩa nhóm Mắt Mở trên đúng 244 phút đồng bộ:**
   - Mốc đối chiếu v2 (`last5_closed = 0`, 5 giây cuối mắt mở, độ phủ `≥ 80%`): **`115` phút (`21` dương, `12` người, `5` người đủ 2 lớp)**.
   - Nhóm mắt mở cả cửa sổ 60 giây (khóa quy tắc cho phép chớp mắt tự nhiên `< 500 ms`, không có lần nhắm `≥ 500 ms`, độ phủ `≥ 80%`): **`198` phút (`20` dương, `13` người, `5` người đủ 2 lớp)**. *(Nếu siết `< 400 ms`: `174` phút / `17` dương; nếu cấm tuyệt đối không chớp mắt một khung nào: chỉ còn `31` phút / `7` dương / `2` người đủ 2 lớp — khẳng định bắt buộc phải khóa quy tắc chớp mắt như v3.2 nêu.)*
5. **Chẩn đoán định lượng Người 6 và Người 4 (vì sao báo nhầm `FPR` cao ở v2.1?):**
   - **Người 6 (`6-1`, `KSS = 2` rất tỉnh):** Mốc mắt không bị báo nhắm sai nhiều (`mean p_closed = 0,0139`, chỉ `0,09%` khung `≥ 0,60`), **nhưng độ mở mắt hình học `med_ear = 0,3231` rơi vào phân vị `9,1%` thấp nhất toàn bộ 33 phiên** (mắt tự nhiên híp hơn 91% phiên khác), `med_head_y` ở phân vị `12,1%`, và độ sạch khung `97,89%` (thấp nhất toàn tập). Lệch nền hình học cá nhân này đẩy xác suất `A_net` ở phút tỉnh `6-1/6-2` lên `0,45–0,62` dù thứ hạng trong người vẫn hoàn hảo (`AUC = 1,000`).
   - **Người 4 (`4-1`, `KSS = 4` đã hơi mệt, có sẵn `2/9` phút dương):** Mốc PFLD rất sạch (`eye_clean = 100%`, `auto_r_ear = 0,922`, `auto_r_mar = 0,802`), `med_ear = 0,380` (phân vị `51,5%`), nhưng **`med_head_y` ở phân vị `72,7%` và `med_mar = 0,389`** → mô hình riêng mắt `A0` chỉ chấm `0,222` (`FPR = 0%`), còn `A_net` toàn mặt chấm `0,566` (`FPR = 76,2%`). Đây là lệch nền tư thế đầu/miệng cá nhân ở trạng thái trung gian, không phải lỗi trượt mốc PFLD.
6. **Kiểm toán nguồn `MRL Eye` (`84.898` ảnh gốc, `37` người) cho V3-1:**
   - Độ phân giải gốc 100% ảnh vuông, trung vị **`87×87 px`** (`p25 = 75`, `p75 = 107`, `p90 = 128`, lớn nhất `299`): có **`36,17%`** ảnh đạt `≥ 96 px` (`10,10%` đạt `≥ 128 px`). Vì vậy khi làm V3-1 nên trích bản **`96×96` trực tiếp từ ZIP gốc**, không phóng từ cache `64×64`.
   - **Trùng ảnh:** `0` nhóm trùng giữa hai người khác nhau (phép chia `26/6/5` sạch trùng ảnh), **nhưng có `38` cặp ảnh trùng byte y hệt trong cùng một người, trong đó `33/38` cặp bị gán 2 nhãn trái ngược (`0=nhắm` và `1=mở`)** — cần lọc bỏ hoặc báo rõ trước khi huấn luyện V3-1.
7. **Hồ sơ quyền dữ liệu & giấy phép (`G0_DATA_GOVERNANCE_V32.md`):**
   - Đọc trực tiếp `DROZY-LicenseAgreement-20180718.pdf`: Điều 2 **cấm phân phối toàn bộ hoặc một phần cho bên thứ ba** khi chưa có chấp thuận bằng văn bản của ULg-INTELSIG; Điều 4 chỉ cho phép nghiên cứu; Điều 6 cấm hiển thị ảnh không gắn cờ publishable. Do đó `DROZY` được khóa ở trạng thái **`LOCAL_ONLY_UNTIL_WRITTEN_APPROVAL_OR_LEGAL_CLEARANCE`** — **không tự đẩy lên Kaggle hay RunPod**. Các nguồn `MRL`, `UTA`, `SEED-VIG`, `NTHU`, và `Người mới V3-4` cũng đều được ghi hồ sơ riêng, mặc định xử lý cục bộ khi chưa có xác nhận pháp lý/đồng thuận bằng văn bản.

---

## 4. Kết quả Chuẩn bị V3-0 — Sự kiện M2b, Gói Duyệt Người Thật & Sàng lọc Mốc IR

*(Tệp chi tiết: `v30_human_review_and_landmarks/v30_summary.json`, `v30_m2b_events_log.csv`, `V30_LABELING_AND_MATCHING_PROTOCOL.md`)*

- **Xuất nhật ký thời điểm đầy đủ (`v30_m2b_events_log.csv`):** Khớp chính xác 100% số đếm với `m2b_technical_alarms.csv` của v2.1: **`65` sự kiện nhắm mắt dài `≥ 1,2s`** và **`21` ứng viên gật đầu `≥ 1,0s`** (đều có đầy đủ `session, start_s, end_s, alarm_time_s, coverage`).
  - **Phát hiện thực tế trên 21 ứng viên gật đầu cũ:** Chỉ **`11/21` (`52,4%`)** có diễn tiến chuyển động gục–hồi (bật lại trong 3 giây và thời lượng `≤ 5s`), còn **`10/21` (`47,6%`)** là cúi giữ tĩnh không bật lại — xác nhận trực tiếp nhận định của v3.2 rằng quy tắc "đầu thấp `≥ 1s`" cũ dễ nhầm với cúi nhìn xuống.
- **Đóng gói video cho người thật duyệt (tất cả bảng chấm giữ nguyên `PENDING_HUMAN_REVIEW`, không tự tạo nhãn):**
  - **Gói A (`21` mục P1):** `21` clip `.mp4` 5 giây bản sạch (`pack_a_p1_clips/clean/`) + `21` clip chẩn đoán vẽ 68 điểm mốc & chỉ số (`pack_a_p1_clips/overlay/`).
  - **Gói B (`21` ứng viên gật đầu):** `21` clip `.mp4` 8 giây bản sạch + `21` clip chẩn đoán + `21` biểu đồ `head_y_norm` & `pitch_proxy` (giữ nguyên đối chiếu sang `24` clip / `65` dòng mắt ở `run01/eye_event_audit.csv`).
  - **Gói C (`12 × 2 phút = 24 phút` thử hướng dẫn chấm):** `12` clip `.mp4` sạch hoàn toàn không lộ KSS hay cảnh báo máy, rải trên `12` người khác nhau (`4 KSS≤3`, `4 KSS 4–6`, `4 KSS≥7`; trong đó **`8/12` clip có 0 cảnh báo máy**), lưu đủ trọng số lấy mẫu nghịch đảo, xuất 2 bảng chấm riêng `pack_c_rater_A_blind.csv` và `pack_c_rater_B_blind.csv`. Ghi rõ giới hạn Poisson: ngay cả 0 báo sai trên 24 phút vẫn có cận trên 95% là **`7,49 báo sai/giờ`** (muốn `≤ 1,0/giờ` cần tối thiểu `3,0 giờ` không báo sai).
- **Gói sàng lọc bộ mốc IR (`v30_landmark_screening/`):** Đã trích **`30` đoạn / `360` khung ảnh PNG IR** phủ đủ 13 người phát triển và 5 nhóm điều kiện (bình thường, mở miệng cao, xoay đầu mạnh, lỗi PnP cao, mắt híp/nhắm). Mốc `YuNet + PFLD` đo trên 360 khung này: tỷ lệ bám **`98,06%` (`353/360`)**, độ rung điểm mốc giữa 2 khung liền kề trung vị **`0,01884 × IOD`** (`p95 = 0,05533 × IOD`), sai số chiếu lại PnP trung vị **`3,439 px`** (`p95 = 4,912 px`). Kèm sẵn script đối chiếu `compare_ir_landmark_backends.py` chờ cài `mediapipe` cục bộ.

---

## 5. Kết quả Cổng G1 và Pilot Đối chứng 8 Nhánh Công bằng V3-2 trên DROZY

*(Tệp chi tiết: `g1_v32_pilot/g1_gate_verification.json`, `g1_strict_nested_teacher_oof_audit.json`, `v32_pilot_results.json`)*

### 5.1. Cổng G1 — Toàn bộ kiểm thử kỹ thuật đã ĐẠT (sai khác `0,0`)
- **Tính nhân quả từng bước (`CausalConv1d` đệm trái):** Phá nhiễu dữ liệu tương lai `> t` thành `999,0` → sai khác ở các bước `≤ t` là **`0,0`** (`< 1e-6`).
- **Bất biến 1 mẫu so với cả lô (`eval()`):** `5,96 × 10⁻⁸` cho cả mốc 2 nửa và ứng viên có thứ tự (`< 1e-6`).
- **Lưu checkpoint nguyên tử & dừng–tiếp tục (`save → stop → reload → resume`):** Chạy 6 vòng học liên tục so với chạy 3 vòng → lưu nguyên tử (gồm mô hình, bộ tối ưu, bộ điều chỉnh tốc độ học, bộ sinh ngẫu nhiên Python/NumPy/Torch) → hủy bộ nhớ → nạp lại chạy tiếp 3 vòng → sai khác trọng số **`0,0`**, sai khác xác suất **`0,0`**.
- **Nạp lại độc lập chỉ camera trên CPU `float32` (gỡ sạch đầu phụ, không đọc EEG/EOG/nhãn):** Sai khác **`0,0`**, chịu được đầu vào toàn `NaN` (ra xác suất hữu hạn trong `[0, 1]`).
- **Tạo bảng OOF Thầy EEG 2 tầng sạch tuyệt đối (`B1 + Streaming EA`, 5 kênh EEG):** Đã sinh và kiểm toán **`481` bản ghi OOF** (gồm cả 13 lượt kiểm ngoài, 13×12 lượt refit ngoài trên 12 người, và 13×3×8 lượt nội bộ trên 8 người — đảm bảo 4 người kiểm nội bộ của Trò **không bao giờ** đi vòng qua Thầy) với **`0` vi phạm ranh giới** (thời gian tạo: `92,77s` trên 6 tiến trình CPU).

### 5.2. Phát hiện then chốt từ Kiểm toán Thầy EEG (`B1 + Streaming EA` trên 5 kênh DROZY thiếu `O1/O2`)
- **Độ phân biệt gộp vs trong cùng một người:**
  - Toàn tập `244` phút: `pooled_AUC = 0,7549`, nhưng **`within_person_auc_mean = 0,5115`** (trên 8 người đủ 2 lớp), sai số hiệu chuẩn xác suất **`ECE = 0,1549`**, `person_FPR = 40,16%`.
  - Nhóm mắt mở 5 giây cuối (`115` phút): `pooled_AUC = 0,8060`, nhưng **`within_person_auc_mean = 0,4047`** (trên 5 người đủ 2 lớp), **`ECE = 0,1740`**.
  - Nhóm mắt mở cả phút 60 giây (`198` phút): `pooled_AUC = 0,7795`, **`within_person_auc_mean = 0,4730`**.
  - Đối chiếu riêng `EOG-only` (2 kênh điện nhãn đồ): `pooled_AUC = 0,7175` (toàn tập) và `0,6109` (mắt mở 5s cuối).
- **Kiểm tra tự tương quan cho đối chứng dịch thời gian (Mục 6 dòng 97 v3.2):**
  - Tự tương quan Spearman của xác suất Thầy trong cùng phiên DROZY còn rất cao ở mọi độ trễ: `lag 1 phút = 0,733`, `lag 2 = 0,742`, `lag 3 = 0,637`, `lag 4 = 0,691`, `lag 5 = 0,663`.
  - Khi dịch vòng nửa phiên (~4–5 phút như đối chứng v2), tương quan với Thầy thẳng hàng vẫn là **`ρ = 0,6600`**! Điều này chứng minh dịch vòng trong phiên ngắn 10 phút **chưa phá sạch tín hiệu buồn ngủ chậm**, do đó mình đã bổ sung thêm đối chứng **`C_ctrl_cross_sess`** (hoán vị chéo giữa các phiên khác nhau trong tập huấn luyện).

### 5.3. Bảng tổng hợp 8 nhánh đối chứng công bằng V3-2 (`244` phút đồng bộ, 13 người LOPO × 3 seed `[11, 29, 47]`)
*Lưu ý minh bạch:* Tất cả 8 nhánh dùng cùng 24 kênh camera, cùng bộ chia, cùng 3 seed, cùng ngân sách chọn cấu hình/vòng học trên OOF nội bộ, cùng hàm hồi quy `1000/mean_RT_ms` (trừ `A_cls`), và cùng thời gian chạy thực `13,60 phút` (`815,91s`) cho toàn bộ `624` lượt ngoài trên 8 tiến trình CPU (`~1,31s`/lượt ngoài). Đây là **Pilot phát triển trên 13 người DROZY cũ**, không phải tập kiểm độc lập mới.

| Nhánh đối chứng | Mô tả đúng thành phần | `AUC` toàn tập (`244`p, TB 3 seed) | Theo từng seed `[11, 29, 47]` | Tổ hợp 3 seed *(báo riêng)* | `pBA` / `FPR` / `Brier` *(toàn tập)* | `AUC` Mắt mở 5s cuối (`115`p) | `AUC` Mắt mở 60s (`198`p) | `ΔAUC` vs `A_reg` (95% CI, toàn tập / mắt mở 5s) |
|---|---|---:|---|---:|---|---:|---:|---|
| **`A_cls`** | Chỉ camera, chỉ phân loại (`λ_reg=0`) | `0,7925` | `[0,8299, 0,7686, 0,7790]` | `0,8034` | `0,6260` / `23,6%` / `0,1446` | `0,6840` | `0,6822` | *(Mốc trước hồi quy RT)* |
| **`A_reg`** ⭐ | `A_cls` + hồi quy `1000/mean_RT_ms` | **`0,8079`** | `[0,8492, 0,7764, 0,7980]` | **`0,8213`** | **`0,6575` / `17,7%` / `0,1283`** | **`0,7180`** | `0,6838` | **`+0,0154`** vs `A_cls` `[−0,014, +0,052]` · **EO5: `+0,0339` `[+0,0004, +0,1219]`** |
| **`A_reg_ordered`** | Ứng viên ghép 2 nửa có thứ tự `[h1,h2,h2−h1]` | `0,8004` | `[0,8380, 0,7855, 0,7776]` | `0,8059` | `0,6593` / **`14,0%`** / `0,1308` | `0,6947` | `0,6757` | `−0,0076` `[−0,066, +0,031]` / `−0,0233` `[−0,105, +0,038]` |
| **`C_kd_uniform`** | `A_reg` + KD đồng đều (`1,0 / 1,0`) | `0,7478` | `[0,7617, 0,7496, 0,7320]` | `0,7690` | `0,6519` / `18,8%` / `0,1329` | `0,6224` | `0,5715` | `−0,0601` `[−0,130, −0,012]` / `−0,0956` `[−0,190, −0,030]` |
| **`C_eo_weighted`** | `A_reg` + KD mắt mở (`1,0 / 0,25 / 0`) | `0,7726` | `[0,7702, 0,7604, 0,7872]` | `0,7892` | `0,6416` / `18,8%` / `0,1348` | `0,6628` | `0,6046` | `−0,0353` `[−0,074, +0,001]` / `−0,0552` `[−0,109, +0,006]` |
| **`C_ctrl_shift_in_sess`** | Đối chứng dịch vòng trong phiên (v2) | `0,7755` | `[0,7753, 0,7564, 0,7949]` | `0,7888` | `0,6462` / `18,7%` / `0,1325` | `0,6631` | `0,6168` | `−0,0323` `[−0,067, −0,009]` / `−0,0549` `[−0,116, −0,015]` |
| **`C_ctrl_cross_sess`** | Đối chứng hoán vị chéo phiên (phá sạch drift) | `0,7814` | `[0,8066, 0,7050, 0,8326]` | `0,7847` | `0,6834` / `13,7%` / `0,1175` | `0,6812` | `0,6264` | `−0,0265` `[−0,123, +0,023]` / `−0,0368` `[−0,197, +0,030]` |
| **`C_aux_eeg`** | `A_reg` + giám sát phụ 3 chỉ số EEG | **`0,8108`** | `[0,8465, 0,7776, 0,8082]` | **`0,8257`** | `0,6270` / `19,2%` / `0,1301` | `0,7131` | **`0,6909`** | `+0,0028` `[−0,016, +0,026]` / `−0,0049` `[−0,038, +0,034]` |

**4 bài học khoa học lớn rút ra từ bảng đo thực này:**
1. **Hồi quy `1000 / mean_RT_ms` (`A_reg` vs `A_cls`) là thành phần thực sự mang lại lợi ích rõ ràng cho camera:** Nâng `AUC` nhóm mắt mở 5 giây cuối từ `0,6840` lên **`0,7180` (`+0,0339`, 95% CI `[+0,0004, +0,1219]` > 0)**, giảm `FPR` từ `23,6%` xuống `17,7%`, giảm `Brier` từ `0,1446` xuống `0,1283`.
2. **KD mắt mở (`C_eo_weighted`) giảm hẳn mức kéo tụt so với KD đồng đều (`C_kd_uniform`), NHƯNG cả hai đều vẫn thấp hơn `A_reg` và không vượt đối chứng phá đồng bộ (`C_ctrl_shift_in_sess`, `C_ctrl_cross_sess`).** Nguyên nhân định lượng đã lộ rõ ở Mục 5.2: Thầy `B1+EA` trên 5 kênh DROZY thiếu `O1/O2` đang bị **lệch hiệu chuẩn nặng (`ECE = 0,155–0,174`) và gần như không phân biệt được trong cùng một người (`within_person_auc = 0,40–0,51`)**, đồng thời Trò mới chỉ có 24 kênh hình học (chưa có `embedding` vùng quanh mắt V3-1).
3. **Nhánh phụ độc lập `C_aux_eeg` không làm tụt camera như KD thô** (`0,8108` toàn tập, `0,6909` trên mắt mở cả 60s), nhưng khoảng tin cậy 95% vẫn chứa 0 (`[−0,016, +0,026]`) và `pBA` thấp hơn `A_reg` (`0,6270` vs `0,6575`), nên chưa có bằng chứng thắng trên DROZY.
4. **Kết luận đúng chuẩn v3.2 (Mục 8 dòng 122):** Trong giao thức hiện tại (13 người DROZY, 5 kênh EEG không có `O1/O2`, 24 kênh camera v2, Thầy chưa hiệu chuẩn xác suất), **chưa phát hiện lợi ích của KD/AUX vượt `A_reg`**; khoảng bất định còn rộng nên chưa kết luận đã chạm trần — đây chính là lý do bước tiếp theo phải nâng cả 2 phía (**embedding ảnh quanh mắt V3-1 + hiệu chuẩn Thầy / thu người mới có `O1/O2` V3-4**).

---

## 6. Kết quả Chuẩn bị V3-4 — Mô phỏng Sức kiểm Thống kê và Giao thức Thu Thử 3–5 Người

*(Tệp chi tiết: `v34_pilot_protocol_and_power/v34_power_simulation.json`, `V34_PILOT_COLLECTION_PROTOCOL.md`)*

Từ sai số chuẩn theo cụm người (`cluster SE`) đo thực trên DROZY giữa `C_eo_weighted` và `A_reg` (`SE = 0,0278` trên nhóm mắt mở 5 giây cuối `12` người; `SE = 0,0211` trên toàn tập `13` người):
- **Sức kiểm ở `N = 20–30` người cho mức ích nhỏ `ΔAUC = +0,015` trên nhóm mắt mở:**
  - Nếu dữ liệu có biến thiên tương đương DROZY (`~18` phút/người): sức kiểm ở `N = 20` chỉ là **`10,1%`**, ở `N = 30` là **`13,2%`** (cần **`~324` người** để đạt sức kiểm `80%`).
  - Ngay cả khi phiên dài hơn 45–60 phút giúp giảm `SE` còn `0,75×`: sức kiểm ở `N = 30` cho `ΔAUC = +0,015` vẫn chỉ **`20,4%`** (cần **`~183` người** cho `+0,015`, **`~66` người** cho `+0,025`, và **`~26` người** cho mức ích lớn **`+0,040`** — tại `N = 30`, sức kiểm đạt **`86,1%`** cho `+0,040`!).
- **Hệ quả thiết kế:** Phải chạy **lô thu thử `3–5` người phát triển** trước theo `V34_PILOT_COLLECTION_PROTOCOL.md` để đo tỷ lệ phút dương và phương sai thực trên hệ mới (camera IR `30 fps` + `≥ 5` kênh EEG `O1/O2/Fz/Cz/Pz` + đồng bộ `< 30 ms`), rồi mới khóa cỡ mẫu thu chính thức và kích thước lô kiểm kín cuối cùng.

---

## 7. Phân biệt rõ: Đã hoàn tất · Chưa hoàn tất · Bước tiếp theo

| Hạng mục | Trạng thái | Ghi chú trung thực |
|---|---|---|
| Cổng **G0** (hợp đồng, PVT/RT, mắt mở 60s, P4/P6, MRL audit, hồ sơ quyền dữ liệu) | **ĐÃ HOÀN TẤT** | Chặn cứng Người 1; giữ nguyên v2.1. |
| **V3-0** (nhật ký sự kiện M2b, clip Gói A/B/C, 360 khung sàng lọc mốc IR, quy trình chấm) | **ĐÃ XONG PHẦN KỸ THUẬT** | Nhãn người thật vẫn `PENDING_HUMAN_REVIEW`; chưa so trực tiếp `MediaPipe` do máy chưa cài `mediapipe`. |
| Cổng **G1** (nhân quả, bất biến, OOF 2 tầng sạch, checkpoint dừng–tiếp tục, nạp lại CPU) | **ĐÃ ĐẠT 100%** | Toàn bộ kiểm thử sai khác `0,0`; `481` bản ghi OOF với `0` vi phạm. |
| **V3-2 Pilot** (8 nhánh đối chứng công bằng trên 244 phút DROZY 24 kênh) | **ĐÃ HOÀN TẤT** | Dùng đặc trưng 24 kênh v2; chưa có `embedding` vùng quanh mắt V3-1. |
| **V3-1** (huấn luyện `ResNet18 / ConvNeXt-Tiny` trên MRL `96×96`) | **CHƯA CHẠY** | Cần `torchvision` + GPU (và kiểm tra điều khoản MRL trước khi đẩy mây). |
| **V3-3 / V3-4 / V3-5 / V3-6** | **CHƯA CHẠY** | Đã có giao thức thu thử `3–5` người & mô phỏng sức kiểm; chưa tải `SEED-VIG`/`NTHU`, chưa thu người mới. |
