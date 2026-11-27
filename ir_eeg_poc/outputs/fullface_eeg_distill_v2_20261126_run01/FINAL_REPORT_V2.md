# Báo cáo cuối cùng — Nghiên cứu phát hiện buồn ngủ toàn khuôn mặt hồng ngoại (IR) và kiểm chứng hướng dẫn sinh lý EEG/EOG (Kế hoạch v2.1)

**Mã đợt chạy:** `fullface_eeg_distill_v2_20261126_run01` · **Ngày khóa:** `2026-11-27`  
**Kho GitHub:** `https://github.com/ngocle1811/ir-eeg-drowsiness-study`  
**Nhánh phát hành hiện tại (chưa gộp vào `main`):** `release/v2-p6-final-lock` (gắn mốc `v2-final-locked`)  
**Dữ liệu `run01` gốc và dữ liệu thô:** Giữ nguyên vẹn, không sửa đổi hay ghi đè.

---

## 1. Kết luận cốt lõi & Việc cần làm tiếp (Đọc trước)

### 1.1. Câu trả lời ngắn gọn cho các câu hỏi nghiên cứu chính
1. **Mở rộng từ riêng mắt sang toàn khuôn mặt (mắt + động học mí + miệng + tư thế đầu/lông mày) bằng mạng chuỗi thời gian có thực sự hiệu quả không?**  
   **CÓ — đây là bước tiến rõ ràng và vững chắc nhất của toàn bộ nghiên cứu.** Trên bài toán quyết định chính `M1a-assess` (phân loại trạng thái phản ứng chậm trung bình theo phút `mean RT ≥ 450 ms`, chế độ `Mode 0` — không cần 60 giây hiệu chuẩn cá nhân, `N = 244` phút đồng bộ của 13 người phát triển DROZY):
   - Mô hình chỉ camera toàn khuôn mặt **`A_net`** (`FullfaceTCNGRU`, 24 kênh cốt lõi, không dùng đồng tử, trung bình 3 `seed` `[11, 29, 47]`) nâng diện tích dưới đường cong ROC gộp (`pooled_AUC`) từ **`0,7242`** (đối chứng chỉ mắt `A0_run01_eye`) lên **`0,8186`** (`ΔAUC = +0,0945`, khoảng tin cậy 95% qua 5.000 lần lấy mẫu lại theo người `[+0,0220, +0,2117]`, cận dưới > 0), giảm sai số xác suất `person_Brier` từ `0,1855` xuống `0,1316`.
   - Quy trình chọn mô hình nội bộ `A_best` (chọn `A_net` ở `11/13` lượt ngoài) đạt `pooled_AUC = 0,8213` (`ΔAUC = +0,0972`, 95% CI `[+0,0252, +0,2154]`). Trên tập chỉ camera rộng hơn (`33` phiên, `273` phút), `A_net` thắng `13/13` lượt với `pooled_AUC = 0,8538` (tổ hợp 3 seed sau khóa đạt `0,8559`, `person_BA = 0,7401`, `person_Brier = 0,1148`).
   - Đặc biệt trên nhóm khó **mắt còn mở** (`last5_closed = 0`, `N = 115` phút), `A_net` nâng `AUC` từ `0,5562` (riêng mắt) lên **`0,7261`** (`A_best = 0,7408`). Khi mất liên tục 30% khung hình camera (mất 3 giây mỗi 10 giây), ở ngưỡng phục vụ suy giảm `độ phủ ≥ 50%`, `A_net` vẫn giữ `AUC = 0,8040` so với `0,6549` của riêng mắt.

2. **Tín hiệu điện não đồ (`EEG`) / điện nhãn đồ (`EOG`) và chưng cất kiến thức (`KD`) / giám sát phụ (`AUX`) có giúp mô hình chỉ camera mạnh hơn nữa ở chế độ chính `Mode 0` không?**  
   **KHÔNG — kết quả âm rõ ràng, đáng tin cậy ở chế độ `Mode 0`.**
   - Ở Pha P3, căn chỉnh hiệp phương sai trực tuyến nhân quả (`online-adapt Streaming EA`) giúp nhánh chỉ `EEG` (`B1_eeg_rich_tab`) tăng mạnh từ `0,5914` lên **`0,7549`** (và `0,8060` trên nhóm mắt mở), còn `EEG+EOG` (`B1_psg_full_tab`) đạt **`0,7845`** (`0,8176` mắt mở). Tuy nhiên, khi ghép với camera thành **Thầy ghép có cổng (`T_gated`)**, Thầy không vượt qua camera `A_best` (`0,8213`) trên toàn bộ 244 phút (`T_gated_eeg = 0,8181`, `T_gated_psg = 0,7900`). Cổng chưng cất mềm `KD` nội bộ chỉ mở ở đúng **`1/13` lượt ngoài** (Người 8).
   - Ở Pha P4 (tách cổng độc lập nên vẫn chạy đầy đủ **Trò chỉ camera `C_aux`** bất kể Thầy không thắng): cả họ chính `EEG-only` (`C_aux_eeg = 0,8112`, `C_full_kd_eeg = 0,8107`) lẫn họ phụ `EEG+EOG` (`C_aux_psg = 0,8161`, `C_full_kd_psg = 0,8157`) đều **không vượt cổng lợi ích P4** so với chính `A_net` (`0,8186`), với chênh lệch `ΔAUC` âm nhẹ (`−0,0025` đến `−0,0079`, CI 95% chứa 0) và tương đương đối chứng dịch lệch thời gian (`C_aux_shifted_ctrl = 0,8165`).
   - *Ghi chú cơ chế ở chế độ phụ `Mode 1`:* Khi trừ mốc đầu phiên `[0, 60)` (làm `A_net` giảm xuống `0,7061`), giám sát phụ `AUX` kéo điểm lên `+0,025` đến `+0,035` AUC (`0,7314` / `0,7415`), nhưng vẫn chưa qua cổng P4 và thấp xa `A_net` ở `Mode 0` (`0,8186`).

3. **Mô hình nào được khóa để bàn giao?**  
   Theo nguyên tắc không chọn Trò `C` chỉ vì có `EEG` dạy khi mô hình chỉ camera thuần tốt hơn, sản phẩm khóa cuối cùng là **mô hình chỉ camera thuần `A_net`** (`FullfaceTCNGRU`, 24 kênh toàn khuôn mặt, `Mode 0`, tổ hợp 3 seed `[11, 29, 47]`, dung lượng chỉ **`156,7 KB`**, thời gian suy luận mạng `0,311 ms/phút` trên CPU, **không đọc `EEG`/`EOG`/nhãn**).

### 1.2. Phạm vi đã hoàn tất so với phần chưa hoàn tất (Báo cáo trung thực)
> **Tuyên bố phạm vi:** Nghiên cứu **đã hoàn tất toàn bộ chuỗi P0 → P6 trên dữ liệu sẵn có trên đĩa** (DROZY, Cui, MRL Eye, đặc trưng UTA-RLDD). **Không tuyên bố toàn bộ chương trình mở rộng đã 100% hoàn tất** vì 4 hạng mục sau chưa có dữ liệu/điều kiện thực hiện và được ghi minh bạch:
1. **Nhãn duyệt người thật cho P1 (`p1_human_qc_audit.csv`, 21 mục) và bài sự kiện `M2b` (`run01/eye_event_audit.csv`, 65 mục):** Đều đang ở trạng thái `PENDING_HUMAN_REVIEW` / `NOT_HUMAN_EVALUATED`. Không tự tạo nhãn thay người thật; `M2b` chỉ báo tốc độ cảnh báo kỹ thuật theo giờ.
2. **Đo thực tế trên phần cứng nhúng `ESP32-P4`:** Toàn bộ đo tốc độ và nạp lại thực hiện trên CPU máy tính (`float32`, PC 22 luồng); chưa lượng tử hóa `int8` và chưa đo trên chip `ESP32-P4`.
3. **Tập kiểm độc lập trên người hoàn toàn mới:** Người 1 bị chặn cứng suốt P0–P5 của vòng v2.1, nhưng trong lịch sử đã từng được đánh giá ở `run01` và các vòng KSS trước; hơn nữa trên bài chính `M1a-assess`, Người 1 có `0/26` phút dương (`mean RT` cao nhất chỉ `379,7 ms < 450 ms`). Để đánh giá `AUC`/`BA` độc lập thực sự, cần thu thêm người mới ngoài DROZY.
4. **Hai nhánh tùy chọn cần tải dữ liệu ngoài (`P5A-2 SEED-VIG` và `P5B-2 NTHU-DDD / bổ sung video UTA-RLDD`):** Chưa tải xuống do cần người dùng xác nhận nguồn, dung lượng và giấy phép (xem chi tiết đề xuất ở Mục 12).

### 1.3. Việc bạn nên quyết định tiếp theo
- **Xem báo cáo và kết quả trên nhánh `release/v2-p6-final-lock`** (nhánh `main` vẫn được giữ nguyên tại `36c08b1`). Nếu hài lòng, bạn có thể xác nhận để gộp vào `main`.
- **Nếu muốn đánh giá `M2b` (tỷ lệ phát hiện/báo nhầm sự kiện mắt & gật đầu):** mở gói kiểm duyệt cục bộ trong `p1_fullface/human_review_pack/` và `run01/eye_event_audit.csv` để tự gán nhãn người thật.
- **Nếu muốn chạy tiếp nhánh dữ liệu ngoài (`P5A-2` hoặc `P5B-2`) hoặc nâng cấp bộ đọc mắt `MrlEyeCNN64` sang v3:** xác nhận cụ thể lựa chọn ở Mục 12.

---

## 2. Giải thích nhanh các thuật ngữ chính (Dành cho người mới đọc báo cáo)

- **`LOPO` (Leave-One-Person-Out):** Kiểm tra chéo bỏ ra từng người một. Với 13 người phát triển DROZY (Người 2–14), ta huấn luyện trên 12 người và chấm điểm trên 1 người còn lại, lặp lại 13 lần để mọi dự đoán đều là **dự đoán ngoài mẫu (`OOF` — Out-of-Fold)** trên người mô hình chưa thấy lúc học.
- **Hai lớp `CV` lồng nhau (Nested Cross-Validation):** Trong mỗi lượt bỏ ra 1 người (lượt ngoài — outer fold), ta lại chia 12 người còn lại thành 3 nhóm (lượt nội bộ — inner fold) để chọn cấu hình, số vòng học (`epoch`), ngưỡng quyết định (`threshold`) và xét cổng. Nhờ vậy người đang bị chấm hoàn toàn không dính vào việc chọn tham số.
- **`PVT` & `RT` (Psychomotor Vigilance Task & Reaction Time):** Bài kiểm tra phản xạ chú ý; người tham gia bấm nút khi thấy kích thích, `RT` là thời gian phản ứng (tính bằng mili-giây `ms`). Trong bài chính **`M1a-assess`**, mỗi phút `[a, b)` được gán nhãn buồn ngủ (`y = 1`) nếu trung bình `RT` của các phản ứng nằm trọn trong phút đó `≥ 450 ms` (và có ít nhất 3 phản ứng hợp lệ).
- **`KSS` (Karolinska Sleepiness Scale):** Thang tự chấm buồn ngủ từ 1 (rất tỉnh) đến 9 (rất buồn ngủ) cho cả phiên 10 phút. Trong bài phụ **`M1b-KSS`**, tách tỉnh (`1–5`) với buồn ngủ (`7–9`), bỏ mức giữa `6`. **Không được đánh đồng nhãn `KSS` (cảm nhận chủ quan theo phiên) với nhãn `PVT RT` (hành vi khách quan theo phút).**
- **Các thước đo chất lượng:**
  - `pooled_AUC`: Xác suất mô hình xếp điểm một phút buồn ngủ cao hơn một phút tỉnh trên toàn bộ dự đoán ngoài mẫu gộp (`0,5` là đoán ngẫu nhiên, `1,0` là hoàn hảo). Đây là **chỉ số chính** của `M1a-assess`.
  - `person_BA` (Balanced Accuracy theo người): Trung bình giữa độ nhạy (bắt đúng buồn ngủ) và độ đặc hiệu (không báo nhầm lúc tỉnh), tính cân bằng cho từng người đủ 2 lớp rồi lấy trung bình.
  - `person_FPR`: Tỷ lệ báo nhầm buồn ngủ khi thực tế tỉnh, tính trung bình theo từng người.
  - `person_Brier`: Sai số bình phương trung bình của xác suất dự đoán (càng gần `0` càng tốt, đo độ khớp xác suất).
- **`Mode 0` so với `Mode 1`:** `Mode 0` chạy trực tiếp không cần hiệu chuẩn cá nhân 60 giây đầu phiên; `Mode 1` lấy trung vị 60 giây đầu `[0, 60)` của chính phiên đó làm mốc rồi trừ đi cho các phút sau (đóng băng sau giây 60).
- **`seed` & `bootstrap CI`:** `seed` là mã khởi tạo ngẫu nhiên cho mạng nơ-ron (ta chạy cố định 3 seed `[11, 29, 47]` để tránh ăn may). `95% bootstrap CI` (5.000 lần chọn lại có hoàn lại theo đơn vị **người**) đo độ không chắc chắn: nếu khoảng tin cậy 95% của chênh lệch `ΔAUC` có cận dưới `> 0`, bằng chứng tăng điểm vững chắc hơn nhiều so với trường hợp khoảng tin cậy chứa `0`.
- **`Streaming EA` (`online-adapt`):** Căn chỉnh hiệp phương sai `EEG` theo không gian Euclid, cập nhật dần từng khối 3 giây theo đúng chiều nhân quả (chỉ dùng quá khứ của chính phiên đang đo, không nhìn tương lai). Đây là cơ chế thích nghi trực tuyến theo phiên, khác với `Mode 0` thuần không dùng thống kê phiên.
- **`KD` (Knowledge Distillation) & `AUX` (Auxiliary Supervision):** `KD` là để mô hình Trò chỉ camera bắt chước xác suất mềm của Thầy đa phương thức (`Camera + EEG`); `AUX` là buộc mạng chỉ camera lúc huấn luyện vừa đoán buồn ngủ vừa dự đoán thêm các chỉ số sinh lý `EEG`/`EOG`, đến khi chạy thực tế thì **cắt bỏ hoàn toàn nhánh phụ** để chỉ cần camera.
- **`QC` (Quality Control) & `SHA-256`:** `QC` là kiểm tra chất lượng dữ liệu đầu vào (độ phủ khung mặt, không bão hòa điện cực); `SHA-256` là mã băm mật mã định danh duy nhất một tệp để đảm bảo chạy lại đúng bản mô hình/dữ liệu đã khóa.

---

## 3. Cây nhánh, Commit và Tag GitHub đã lưu

Toàn bộ lịch sử được lưu từng mốc theo đúng bảng nhánh Kế hoạch v2.1 trên remote `https://github.com/ngocle1811/ir-eeg-drowsiness-study` (**chưa gộp vào `main`**, không force-push, không đưa dữ liệu thô / ảnh mặt / mô hình nặng lên Git):

| Thứ tự | Nhánh GitHub | Tách từ nguồn | Commit / Tag mốc | Phạm vi đã xác minh & lưu |
|---|---|---|---|---|
| 0 | `main` | Gốc ban đầu | `36c08b1` (`v1-run01-baseline`) | **Giữ nguyên, chưa gộp** |
| 1 | `codex/plan-v2-1` | `main` (`36c08b1`) | `5128823` | Bản kế hoạch thực hiện v2.1 |
| 2 | `exp/v2-p0-p2-fullface-camera` | `codex/plan-v2-1` (`5128823`) | `9cc3ad4` (P0) → `cfcaa41` (P1) → `b253408` (`v2-p2-camera-baseline`) | Hợp đồng P0, trích 4 luồng IR & QC P1, toàn bộ chuẩn chỉ camera P2 |
| 3 | `exp/v2-p3-eeg-gated-teacher` | `v2-p2-camera-baseline` (`b253408`) | `ac03279` (`v2-p3-teacher-evaluated`) | `EEG`/`EOG` (`B1`/`B2`), tiền huấn luyện Cui 3s, Streaming EA, Thầy `T_gated`, 2 cổng `KD`/`AUX` |
| 4 | `exp/v2-p4-crossmodal-distill` | `v2-p3-teacher-evaluated` (`ac03279`) | `7dc98bc` (`v2-p4-distill-result`) | Trò chỉ camera `C_aux`, `C_full_kd`, đối chứng dịch thời gian, kiểm tra nạp lại độc lập |
| 5 | `exp/v2-p5a-eeg-hardware-cui` | `v2-p3-teacher-evaluated` (`ac03279`) | `db251ef` (`v2-p5a-cui-channels`) | Khảo sát 6 cấu hình điện cực có kiểm soát trên bộ Cui (11 người, 3 giây) |
| 6 | `exp/v2-p5b1-mrl-uta-camera` | `v2-p4-distill-result` (`7dc98bc`) | `d43f6e8` (`v2-p5b1-multidata`) | Kiểm định sẵn trên đĩa: `MRL Eye 64×64` và `UTA-RLDD 5-fold` chuỗi chớp mắt |
| 7 | **`release/v2-p6-final-lock`** | `v2-p5b1-multidata` (`d43f6e8`) + báo cáo P5A-1 | Commit P6 (`v2-final-locked`) | Khóa `final_lock_v2.json`, nạp lại DEV, kiểm 1 lần Người 1, 4 biểu đồ, `FINAL_REPORT_V2.md` |

---

## 4. Tóm tắt xác minh P0 & P1 (Nền tảng dữ liệu và chất lượng)

### 4.1. Pha P0 — Khóa hợp đồng, chống rò rỉ và sổ bằng chứng
- **Rào chắn cứng Người 1 (`code/p0_data_guard.py`):** Chặn cứng mọi lời gọi đọc video/EDF/PVT/timestamp/KSS của Người 1 trong suốt P0–P5; chỉ cho phép mở khi có đồng thời cờ `--holdout-p6-unlock` **và** tệp `p6_final/final_lock_v2.json` đã tồn tại.
- **Tái lập chính xác mốc `run01` trên `M2a-original`:** `N = 2.502` kích thích (`341` dương), `A3 person_BA = 0,5698`, `pooled_AUC = 0,6454`, `person_Brier = 0,2140` (khớp `0,0000` với báo cáo `run01`).
- **Kiểm kê nguồn số liệu (`evidence_registry.csv`):** Xác minh `4,1 ms/khung` là thời gian riêng mô hình `PFLD` qua `cv2.dnn` (còn cả luồng xử lý P1 một luồng đơn đo thực là **`30,21 ms/khung`**, chạy 12 luồng đạt `66,44 khung/giây`). Các con số chẩn đoán mục 6.2 chưa có mã lưu đĩa (`0,768`, `86,2%`, `0,855`, `0,701`, `0,601`, `60,2%`) được gắn nhãn `unverified_diagnostic_hypothesis` và công bố rõ tính chất phát triển lặp lại trên 13 người.
- **Cỡ mẫu thực tế tính lại trên 13 người phát triển (`2–14`, `sample_manifest_v2.csv`):**
  - **Bài chính `M1a-assess` Mode 0:** `244` phút đồng bộ Camera–EEG (`29` phiên, `45` dương = `18,4%`, `8/13` người có đủ 2 lớp; `0` lượt nội bộ nào thiếu lớp); độ nhạy biên phút có `14` phản ứng rơi qua biên làm đổi nhãn `0` phút. Tập chỉ camera rộng (`33` phiên) có `273` phút (`64` dương). Tập `Mode 1` đồng bộ giữ đủ `244` phút (29/29 phiên đạt độ phủ mốc `[0, 60)` `≥ 80%`). Tập con mắt mở (`last5_closed = 0`, độ phủ 5s cuối `≥ 80%`) gồm `115` phút (`21` dương, 12 người).
  - **Các bài phụ:** `M1a-forecast` = `251` phút đồng bộ (`49` dương); `M1b-KSS` = `24` phiên đồng bộ (`14` tỉnh vs `10` buồn ngủ; `25` phiên camera-only); `M2a-original` = `2.502` kích thích; `M2a-compare` (`t ≥ 90s`) = `2.225` kích thích.

### 4.2. Pha P1 — Trích xuất 4 luồng toàn khuôn mặt IR (291.457 khung @ 15 Hz đều)
- **Khớp tuyệt đối luồng mắt cũ của `run01`:** `max_abs_diff_p_closed_pair = 0,0`, `max_abs_diff_ear_pair = 0,0` (ĐẠT `< 1e-6`).
- **Sửa lỗi minh bạch trong `solvePnP`:** Lần trích đầu đặt dấu `-Z` ngược quy ước trục `+Z` của OpenCV khiến `pnp_ok ≈ 0%`; đã sửa sang `+Z` (`SOLVEPNP_EPNP + SOLVEPNP_ITERATIVE`) và tính lại trực tiếp từ 68 điểm mốc đã lưu (`p1_recompute_pnp_from_landmarks.py`), nâng `pnp_ok` lên **`99,809%`** (sai số chiếu lại trung vị ~`2,6–4,0` pixel).
- **Độ phủ kỹ thuật 4 luồng:** mắt `99,809%`, miệng trong khung `99,809%`, `solvePnP` `99,809%`, đồng tử khi mắt mở `100,0%`.
- **Đối chiếu đồng thuận với `DROZY annotations-auto` (chỉ là kiểm tra đồng thuận, không phải nhãn vàng):** `roll r = 0,9571` (`MAE = 0,97°`), `pitch_proxy r = 0,9505`, `yaw_proxy r = 0,9181`, `EAR r = 0,7895`, **`MAR_outer r = 0,6184`** (thấp hơn mốc tham khảo `0,75` — ghi nhận làm giới hạn của luồng miệng).
- **Tương quan nội bộ đồng tử với `EOG-SEM` (0,3–1,5 Hz, trên 13 lượt học 12 người):** Rất yếu (`ρ = 0,0877` ở crop `32×32`, `0,0987` ở crop `64×64` ảnh nguồn).

---

## 5. Bảng tổng hợp `A / B / T / C` trên bài toán chính (`M1a-assess`, Mode 0, `N = 244` phút)

Tất cả các hàng dưới đây đánh giá trên **đúng cùng 244 phút đồng bộ** (`45` dương = `18,4%`, 13 người phát triển DROZY `2–14`, 13 lượt ngoài × 3 lượt nội bộ, 3 seed `[11, 29, 47]` cho mô hình có tính ngẫu nhiên). Kiểm thử bất biến 1 mẫu so với cả lô (`A_net`, `B2`) và kiểm thử nhân quả theo thời gian (`P2` camera, `P3` bộ lọc `EEG`/`EOG`) đều đạt **`0,00e+00`**.

| Họ | Mô hình / Quy trình | Đầu vào lúc chạy thật | `pooled_AUC` (chính) | Theo 3 seed `[11, 29, 47]` | `person_BA` | `person_FPR` | `person_Brier` | `AUC` mắt mở (`N=115`) | Chênh lệch / Ghi chú chính |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| **A** | `A_prior` | Không (tỷ lệ lớp học) | `0,1170` | xác định | `0,5000` | `0,0%` | `0,1753` | `0,1256` | Mốc kiểm tra vô nghĩa |
| **A** | `A_pure_quality_only` | Chỉ độ phủ/thiếu khung | `0,5121` | xác định | `0,4846` | `44,7%` | `0,2759` | `0,5532` | Loại trừ đường tắt chất lượng |
| **A** | `A0_run01_eye` | Chỉ camera (20 đặc trưng mắt cũ) | `0,7242` | xác định | `0,7055` | `21,4%` | `0,1855` | `0,5562` | Đối chứng chỉ mắt |
| **A** | `A1_eye_kin_lr` | Chỉ camera (mắt + AVR + vận tốc) | `0,6965` | xác định | `0,5804` | `20,2%` | `0,1925` | `0,5213` | `ΔAUC vs A0 = −0,0277` |
| **A** | `A2_fullface_late_fusion` | Chỉ camera (ghép muộn 3 luồng) | `0,6521` | xác định | `0,5316` | `11,2%` | `0,2231` | `0,5289` | Thêm đồng tử 64 giảm còn `0,6122` |
| **A** | `A3_fullface_hgb` | Chỉ camera (cây nông toàn mặt) | `0,7238` | `[0,7238, 0,7238, 0,7238]` | `0,6447` | `28,6%` | `0,1616` | `0,6246` | `ΔAUC vs A0 = −0,0003` |
| **A** | **`A_net` (`A4_tcn_gru` 24ch)** ⭐ | **Chỉ camera (chuỗi 24 kênh, không đồng tử)** | **`0,8186`** | **`[0,8620, 0,7696, 0,8243]`** | `0,6524` | **`19,9%`** | **`0,1316`** | **`0,7261`** | **`ΔAUC vs A0 = +0,0945` `[+0,0220, +0,2117]` (KHÓA BÀN GIAO)** |
| **A** | `A4_tcn_gru + pupil64` (28ch) | Chỉ camera (+4 kênh đồng tử) | `0,7796` | `[0,7500, 0,7837, 0,8052]` | `0,6393` | `18,8%` | `0,1482` | `0,6621` | Giảm khi thêm đồng tử → loại đồng tử |
| **A** | **`A_best` (chọn nội bộ P2)** | Chỉ camera (11/13 lượt chọn `A_net`) | **`0,8213`** | **`[0,8624, 0,7685, 0,8331]`** | `0,6700` | `23,1%` | **`0,1254`** | **`0,7408`** | **`ΔAUC vs A0 = +0,0972` `[+0,0252, +0,2154]`** |
| **B** | `B1_eeg_rich_tab (no-EA)` | Chỉ `EEG` 5ch (thô) | `0,5914` | xác định | `0,5830` | `28,4%` | `0,2316` | `0,7376` | Chưa căn chỉnh cá nhân |
| **B** | **`B1_eeg_rich_tab (online-EA)`** | Chỉ `EEG` 5ch (`online-adapt` EA) | **`0,7549`** | xác định | `0,6102` | `34,2%` | `0,1899` | **`0,8060`** | Streaming EA tăng **`+0,1635` AUC** |
| **B** | `B1_eeg_nofz_tab (no-EA)` | `EEG` 4ch bỏ `Fz` (độ nhạy, không phải EEG sạch) | `0,5934` | xác định | `0,5894` | `33,4%` | `0,2428` | `0,7543` | Vẫn còn tương quan EOG `0,06–0,09` |
| **B** | `B1_eog_only_tab` | Chỉ `EOG` 2ch (0,25–15 Hz) | `0,7269` | xác định | `0,6231` | `22,3%` | `0,1594` | `0,6256` | Riêng EOG đã mạnh hơn EEG no-EA |
| **B** | `B1_psg_full_tab (no-EA)` | `EEG+EOG` 7ch (thô) | `0,6711` | xác định | `0,5510` | `29,8%` | `0,2040` | `0,7508` | Họ phụ `PSG-full` (thực tế 7ch) |
| **B** | **`B1_psg_full_tab (online-EA)`** | `EEG+EOG` 7ch (`online-adapt` EA) | **`0,7845`** | xác định | `0,5956` | `38,7%` | `0,1685` | **`0,8176`** | Cao nhất nhóm sinh lý đơn thuần |
| **B** | `B2_eeg_scratch (no-EA / online-EA)` | Chỉ `EEG` 5ch (CNN+GRU 30s) | `0,5800 / 0,5590` | `[0,569–0,606]` / `[0,473–0,622]` | `0,5794 / 0,5780` | `28,9% / 42,2%` | `0,2252 / 0,2508` | `0,6724 / 0,6218` | Mạng sâu yếu hơn `B1` trên 244 phút |
| **B** | `B2_eeg_cui3s (no-EA / online-EA)` | Chỉ `EEG` 5ch (Cui 3s + GRU) | `0,5490 / 0,6068` | `[0,515–0,580]` / `[0,530–0,649]` | `0,5920 / 0,6061` | `32,0% / 41,1%` | `0,2305 / 0,2501` | `0,6910 / 0,7131` | Pretrain Cui 3s + EA nhỉnh hơn scratch |
| **T** | **`T_gated_eeg` (Nested OOF)** | **Camera + `EEG` 5ch** | `0,8181` | `[0,8504, 0,8155, 0,7884]` | `0,5625` | `24,6%` | `0,1463` | `0,7761` | `ΔAUC vs A_best = −0,0032` `[−0,158, +0,097]`; KD mở `1/13` lượt |
| **T** | **`T_gated_psg` (Nested OOF)** | **Camera + `EEG+EOG` 7ch** | `0,7900` | `[0,8038, 0,7929, 0,7734]` | `0,6148` | `35,0%` | `0,1886` | `0,7475` | `ΔAUC vs A_best = −0,0313` `[−0,173, +0,084]`; KD mở `1/13` lượt |
| **T** | `T_gated_nofz` (Nested OOF) | Camera + `no_Fz` 4ch | `0,7059` | `[0,7576, 0,7410, 0,6190]` | `0,6494` | `34,2%` | `0,2367` | `0,6381` | KD mở `0/13` lượt |
| **C** | `C_aux_eeg` (AUX-core EEG) | **Chỉ camera** (học thêm 3 mục tiêu EEG) | `0,8112` | `[0,8457, 0,7907, 0,7973]` | `0,6483` | `17,0%` | `0,1340` | `0,7102` | `ΔAUC vs A_net = −0,0074` `[−0,029, +0,017]` (**KHÔNG ĐẠT P4**) |
| **C** | `C_full_kd_eeg` / `C_selected_eeg` | **Chỉ camera** (KD bật đúng lượt P8) | `0,8107` | `[0,8448, 0,7901, 0,7973]` | `0,6503` | `16,6%` | `0,1341` | `0,7097` | `ΔAUC vs A_net = −0,0079` `[−0,031, +0,016]` (**KHÔNG ĐẠT P4**) |
| **C** | `C_aux_psg` (AUX-core PSG) | **Chỉ camera** (học thêm 4 mục tiêu PSG) | `0,8161` | `[0,8524, 0,8029, 0,7931]` | `0,6524` | `17,4%` | `0,1324` | `0,7258` | `ΔAUC vs A_net = −0,0025` `[−0,038, +0,022]` (**KHÔNG ĐẠT P4**) |
| **C** | `C_full_kd_psg` / `C_selected_psg` | **Chỉ camera** (KD bật đúng lượt P8) | `0,8157` | `[0,8524, 0,8019, 0,7927]` | `0,6565` | `17,4%` | `0,1324` | `0,7261` | `ΔAUC vs A_net = −0,0030` `[−0,039, +0,022]` (**KHÔNG ĐẠT P4**) |
| **C** | `C_aux_shifted_ctrl` (đối chứng) | **Chỉ camera** (mục tiêu EEG dịch vòng 4–5p) | `0,8165` | `[0,8503, 0,7904, 0,8088]` | `0,6350` | `15,9%` | `0,1320` | `0,7190` | Ngang `C_aux_eeg` → củng cố kết luận âm |

![So sánh A/B/T/C trên bài toán chính M1a-assess Mode 0](./p6_final/figures/fig1_m1a_mode0_ABTC_comparison.png)

### 5.1. Biến thiên theo từng người trên 13 người phát triển (`M1a-assess` Mode 0, `N = 244`)
*Lưu ý:* 5 người (`P02, P03, P10, P12, P13`) không có phút nào vượt ngưỡng `450 ms` (`n1 = 0`), nên `AUC` và `BA` trong người của họ ghi đúng là `N/A` (không tự gán `0,5`); ta theo dõi tỷ lệ báo nhầm `FPR` và `Brier` của họ.

| Người | Số phút (`n`, dương `n1`) | `A0_run01_eye` (`AUC` / `FPR` / `Brier`) | `A_net` (mean 3 seed: `AUC` / `BA` / `FPR` / `Brier`) | `C_aux_eeg` (mean 3 seed: `AUC` / `Brier`) |
|---|---:|---|---|---|
| `P02` | `24` (`0`) | `N/A` / `0,0%` / `0,158` | `N/A` / `N/A` / `4,2%` / **`0,031`** | `N/A` / `0,042` |
| `P03` | `25` (`0`) | `N/A` / `0,0%` / `0,054` | `N/A` / `N/A` / `9,3%` / `0,068` | `N/A` / `0,067` |
| `P04` | `17` (`10`) | `0,957` / `0,0%` / `0,089` | `0,743` / `0,536` / `76,2%` / `0,236` | `0,705` / `0,246` |
| `P05` | `14` (`5`) | `0,756` / `0,0%` / `0,228` | **`0,852`** / `0,500` / `0,0%` / `0,256` | `0,815` / `0,253` |
| `P06` | `17` (`1`) | `0,125` / `68,8%` / `0,452` | **`1,000`** / `0,708` / `58,3%` / `0,300` | `0,979` / `0,332` |
| `P07` | `12` (`8`) | `1,000` / `0,0%` / `0,007` | **`1,000`** / `0,750` / `50,0%` / `0,039` | `1,000` / `0,063` |
| `P08` | `18` (`5`) | `0,692` / `84,6%` / `0,189` | `0,692` / `0,515` / `43,6%` / `0,271` | `0,687` / `0,208` |
| `P09` | `18` (`10`) | `0,388` / `75,0%` / `0,378` | **`0,821`** / `0,633` / `0,0%` / `0,244` | `0,842` / `0,258` |
| `P10` | `18` (`0`) | `N/A` / `11,1%` / `0,184` | `N/A` / `N/A` / **`0,0%`** / **`0,009`** | `N/A` / `0,008` |
| `P11` | `27` (`1`) | `0,423` / `11,5%` / `0,153` | `0,141` / `0,462` / `7,7%` / `0,077` | `0,128` / `0,081` |
| `P12` | `9` (`0`) | `N/A` / `0,0%` / `0,082` | `N/A` / `N/A` / **`0,0%`** / **`0,003`** | `N/A` / `0,004` |
| `P13` | `18` (`0`) | `N/A` / `0,0%` / `0,215` | `N/A` / `N/A` / `3,7%` / **`0,046`** | `N/A` / `0,044` |
| `P14` | `27` (`5`) | `0,718` / `27,3%` / `0,224` | **`0,858`** / `0,703` / `6,1%` / `0,132` | `0,836` / `0,136` |

### 5.2. Mắt mở, Mất 30% camera, `Mode 0` vs `Mode 1` và `Streaming EA`
![Tập con mắt mở và thử nghiệm mất 30% camera](./p6_final/figures/fig2_eyes_open_and_camera_loss.png)

![So sánh Mode 0 vs Mode 1 và hiệu quả Streaming EA](./p6_final/figures/fig3_mode0_vs_mode1_and_EA.png)

- **Vì sao `Mode 1` làm giảm `A_net` (`0,8186 → 0,7061`, CI `[−0,2044, −0,0292]`) và giảm `B1` (`0,7549 → 0,5955`)?** Trong bộ DROZY, các phiên thiếu ngủ (`KSS ≥ 7`) đã mệt sẵn ngay từ phút đầu `[0, 60)` chứ không phải trạng thái tỉnh táo chuẩn. Khi lấy `[0, 60)` làm mốc rồi trừ đi, mô hình bị xóa mất mức nền tuyệt đối phân biệt giữa phiên tỉnh và phiên buồn ngủ.
- **Mất 30% khung camera liên tục (bỏ 3 giây trong mỗi 10 giây, 3 seed hỏng `[101, 202, 303]`):** Độ phủ trung bình giảm còn `68,1%`. Ở chính sách chặt (`độ phủ ≥ 80%`), tỷ lệ từ chối là `100%` (`0/244` phút); ở chính sách suy giảm có cảnh báo (`độ phủ ≥ 50%`), phục vụ `100%` (`244/244` phút) và chỉ camera `A_net` vẫn giữ `AUC = 0,8040` (`person_BA = 0,6201`), vượt cả `A0` (`AUC = 0,6549`, `pBA = 0,5000`) lẫn `T_gated_eeg` có `EEG` nguyên vẹn (`AUC = 0,7578`, `pBA = 0,5338`).

---

## 6. Tổng hợp trạng thái mọi Cổng (Gates) trong Kế hoạch v2.1

| Cổng / Mốc | Điều kiện khóa trước | Kết quả đo thực tế | Trạng thái | Hệ quả thực thi |
|---|---|---|---|---|
| **P0 — Hợp đồng & Chống rò rỉ** | Khóa nhãn/chia người, `0` lượt thiếu lớp, chặn cứng Người 1 | Đạt toàn bộ; tái lập `run01` chính xác (`0,5698`) | **ĐẠT** | Sang P1 |
| **P1 — Trích 4 luồng & QC** | Khớp mắt cũ `< 1e-6`, kiểm độ phủ 4 luồng & đồng thuận auto | Khớp mắt `0,0`; 4 luồng `99,81%`; `MAR r = 0,618` (báo giới hạn); nhãn người chờ duyệt | **ĐẠT (có giới hạn MAR & chờ nhãn người)** | Sang P2 |
| **P2 — Đối chứng chỉ camera** | Bất biến & nhân quả `< 1e-5`, đo `A0–A4/A_best` đủ 3 seed | Bất biến & nhân quả `0,0`; `A_net = 0,8186`, `A_best = 0,8213` (`+0,095` vs `A0`, CI > 0) | **ĐẠT** | Khóa 24 kênh cốt lõi, sang P3 |
| **P3.2 — Cổng KD nội bộ** | Trên OOF nội bộ 12 người mỗi lượt ngoài: `ΔAUC ≥ +0,015`, `ΔBA ≥ +0,020`, 3/3 seed dương, `ΔFPR ≤ +0,020`, `ΔBrier ≤ 0` | `T_gated_eeg`: **`1/13` lượt** (P8); `T_gated_psg`: **`1/13` lượt** (P8); `T_gated_nofz`: `0/13` | **MỞ 1/13 LƯỢT (P8), TẮT 12/13 LƯỢT** | P4 chỉ bật `KD` đúng lượt P8, 12 lượt còn lại rơi sạch về `C_aux`; hoãn căn chỉnh tầng ẩn |
| **P3.3 — Cổng AUX-core** *(độc lập KD)* | Tín hiệu đồng bộ, đạt QC, mục tiêu liên tục hữu hạn & khác hằng | 4/4 mục tiêu hữu hạn 100%, `std > 0,15` | **MỞ (CỐ ĐỊNH)** | P4 chạy đủ `C_aux_eeg`, `C_aux_psg`, `C_aux_shifted_ctrl` |
| **P3.3 — Cổng AUX-evidence** *(mở dò mục tiêu mới)* | `median(\|ρ\|) ≥ 0,15` VÀ `p_Holm < 0,05` theo phép kiểm bảo toàn cấu trúc thời gian | Phiên ≤ 9 phút có xu hướng thời gian → `p = undefined`, dấu tương quan cá nhân trái chiều (`4+/8-`, `7+/5-`, `5+/7-`) | **KHÔNG MỞ** | Không dò thêm biến thể mục tiêu phụ |
| **P4 — Cổng lợi ích Trò `C` vs `A_net`** | `M1a-assess` Mode 0: `ΔAUC ≥ +0,015`, `ΔBA ≥ +0,020`, 3/3 seed > 0, `ΔFPR ≤ +0,020`, `ΔBrier ≤ 0` | `C_selected_eeg`: `ΔAUC = −0,0079`, `ΔBA = −0,0022`; `C_selected_psg`: `ΔAUC = −0,0030`, `ΔBA = +0,0041` | **KHÔNG ĐẠT (kết quả âm hợp lệ)** | Không chọn Trò `C`; giữ thuần camera `A_net` khóa ở P6 |
| **P5B-1 — Cổng sàng lọc `MRL 64×64` trên 6 người `VAL`** | Giảm tương đối bỏ sót mắt nhắm `≥ 30%` và `Δopen_fpr ≤ +2pp` trên `VAL` | `macro-F1` tăng `0,7837 → 0,9354`, `open_fpr` giảm `−32,1pp`, nhưng giảm bỏ sót nhắm trên `VAL` đạt `24,6% < 30%` (trên `TEST`: giảm `40,6%`) | **KHÔNG ĐẠT NGƯỠNG CỨNG `VAL`** | Giữ nguyên bộ đọc mắt khóa cho P6; lưu `MrlEyeCNN64` làm ứng viên v3 |
| **P6 — Khóa & Kiểm tra nạp lại DEV** | Nạp lại độc lập chỉ camera `< 1e-6`, không đọc `EEG`/`EOG`/nhãn trước khi mở Người 1 | `max_diff = 0,0`, bất biến `1,49e-8`, chịu `NaN`, `0,311 ms/phút` | **ĐẠT TRƯỚC KHI MỞ NGƯỜI 1** | Cho phép kiểm bổ sung đúng 1 lần trên Người 1 |

---

## 7. Kết quả các bài toán phụ (Tách biệt hoàn toàn khỏi bài chính)

1. **`M1a-forecast` (`N = 251` phút đồng bộ, dùng 30s trước dự báo phút kế tiếp, Mode 0):**
   - Camera `A_net` đạt `pooled_AUC = 0,7898` (`[0,7948, 0,7798, 0,7947]`), `person_BA = 0,6282`, `Brier = 0,1644` so với chỉ mắt `A0` (`AUC = 0,6732`, `pBA = 0,5927`). Sinh lý `B1_eeg = 0,4847`, `B1_psg = 0,5801`.
2. **`M1b-KSS` (`N = 24` phiên đồng bộ, gộp 18 đoạn 30s, bỏ KSS = 6 — lưu ý cỡ mẫu nhỏ):**
   - Mode 0: `A_net` `AUC = 0,7929`, `pBA = 0,8163`, `Brier = 0,1711` (so với `A0` `AUC = 0,8429`, `pBA = 0,6932`; `B1_eeg = 0,6643`; `B1_psg = 0,7000`). Trên 25 phiên camera sạch khi khóa bộ đánh giá phụ `Aux_M1b_KSS`, tổ hợp 3 seed OOF đạt `AUC = 0,8831`, `pBA = 0,8990`.
   - Mode 1: `A_net` `AUC = 0,9262`, `pBA = 0,8854`, `Brier = 0,1118` (`B1_eeg = 0,7357`, `B1_psg = 0,7643`).
3. **`M2a-original` (`N = 2.502` kích thích PVT đơn, Mode 0 — nơi duy nhất đặt mốc `57,0%` của `run01`):**
   - `A0_run01_eye`: `person_BA = 0,5767` (`AUC = 0,6454`, khớp `run01` `57,0%`); `A3_fullface_hgb`: `person_BA = 0,6079` (`AUC = 0,6706`, nhưng `FPR = 54,6%`); `A_net`: `person_BA = 0,5549` (`AUC = 0,6489`, `Brier = 0,1857` cải thiện rõ so với `0,2140`).
   - Trên `M2a-compare` (`t ≥ 90s`, `N = 2.225`): `A3_fullface_hgb` đạt `AUC = 0,6817` (Mode 0) và `0,6868` (Mode 1).
4. **`M2b-eye/head` (Đo kỹ thuật — `NOT_HUMAN_EVALUATED` do thiếu nhãn người thật):**
   - 10 phiên tỉnh (`KSS ≤ 3`, 1,67 giờ): `0,0` cảnh báo mắt nhắm dài ≥ 1,2s/giờ và `0,0` cảnh báo gật đầu/giờ.
   - 9 phiên trung gian (`KSS 4–6`, 1,50 giờ): `0,67` cảnh báo mắt/giờ và `4,0` gật đầu/giờ.
   - 14 phiên buồn ngủ (`KSS ≥ 7`, 2,33 giờ): `27,43` cảnh báo mắt/giờ và `6,43` gật đầu/giờ.

---

## 8. Kết quả Pha P5 trên dữ liệu sẵn có trên đĩa (`P5A-1` & `P5B-1`)

![P5A-1 khảo sát điện cực trên bộ Cui và biểu đồ riêng M2a-original person_BA](./p6_final/figures/fig4_p5a1_cui_channels_and_m2a_orig.png)

### 8.1. `P5A-1`: Khảo sát có kiểm soát 6 cấu hình điện cực EEG trên bộ Cui (11 người LOPO, 2.952 đoạn 3 giây)
*Giới hạn bắt buộc:* Đo ảnh hưởng cấu hình kênh **trên bộ Cui (3 giây đã tẩy ICA ngoại tuyến) với hai thuật toán 3 giây này**, **KHÔNG** gọi là trần phần cứng DROZY và không dùng `Streaming EA` hay nối thành 30 giây trên Cui.
- Thêm hai điện cực vùng chẩm (`O1/O2`) vào 5 kênh kiểu DROZY (`Fz, Cz, C3, C4, Pz`) giúp `B1` phổ 3 giây tăng từ `0,6770` lên **`0,7196`** (**`ΔAUC = +0,0426`**, 95% CI `[+0,0075, +0,0685]`) và vượt trội rõ rệt đối chứng cùng số lượng 7 kênh thêm hai kênh trán `F3/F4` (`0,6461`, **`ΔAUC = +0,0734`**, CI `[+0,0337, +0,1042]`).
- Trên `EEGNet 3 giây` (3 seed): `7ch+O1/O2` (`1.673` tham số) đạt `AUC = 0,7174` / `pBA = 0,7063`, cao hơn nhẹ `5ch` (`0,7123` / `0,6947`) và `7ch+F3/F4` (`0,7022` / `0,6857`, cùng `1.673` tham số), nhưng khoảng tin cậy 95% vẫn chứa 0. Cấu hình 4 kênh cực tiểu `O1/O2/Fp1/Fp2` tụt mạnh ở cả hai mô hình (`0,6089` và `0,6417`).

### 8.2. `P5B-1`: Dữ liệu camera sẵn có trên đĩa (`MRL Eye 64×64` & `UTA-RLDD 5-fold`)
- **`MRL Eye 64×64`** (84.898 ảnh, 37 người chia `26/6/5`; **công bố 5 người kiểm đã từng được xem ngày 19/11/2026**): `MrlEyeCNN64` (60.530 tham số, seed 29 chọn trên `VAL`) nâng `VAL macro-F1` từ `0,7837` lên **`0,9354`**, giảm báo nhắm sai từ `36,51%` xuống `4,42%`, giảm bỏ sót mắt nhắm từ `9,09%` xuống `6,85%` (giảm tương đối `24,6%` < ngưỡng cứng `30%` → không thay bộ đọc mắt cho P6). Khi kiểm 1 lần trên 5 người `TEST`, đạt `macro-F1 = 0,8999` (so với `0,7245`), bỏ sót mắt nhắm giảm tương đối **`40,6%`** (`34,71% → 20,63%`), báo nhắm sai còn `2,22%`.
- **`UTA-RLDD 5-fold` đặc trưng chớp mắt ngoại tuyến** (`8.661` chuỗi kiểm × 30 chớp × 4 thông số, 3 mức `0/5/10`, nguồn video RGB — trên đĩa chỉ có 73 video Fold 2–3 = 42,01 GB, không đủ 60 người): Huấn luyện lại trên 5 fold UTA cho thấy mạng chuỗi vượt hồi quy thống kê (`blink_stats16_lr` `macro-F1 = 0,4812` → `BlinkGRU16 = 0,5183`, `BlinkTCNGRU32 = 0,5039`, giảm bỏ sót mức 10→0 từ `22,53%` xuống `12,46%`, đánh đổi tăng báo nhầm mức 0 từ `20,02%` lên `23,9–26,9%`). Đây là kiểm chứng tính phù hợp kiến trúc trên chớp mắt RGB ngoại tuyến, **không phải** chuyển mô hình đã khóa từ DROZY hay xác minh toàn khuôn mặt.

---

## 9. Pha P6 — Mô hình chỉ camera đã khóa, Kiểm tra nạp lại & Kiểm bổ sung 1 lần trên Người 1

### 9.1. Hồ sơ mô hình bàn giao đã khóa (`p6_final/final_lock_v2.json`)
- **Mô hình chính (hỗ trợ `M1a-assess` Mode 0 — `mean RT ≥ 450 ms` theo phút):**
  - Tên: `A_net_FullfaceTCNGRU_24ch_Mode0_3seed_ensemble` (`cfg1_d30_wd5e3`, `dropout = 0,30`, `wd = 5e-3`, `lr = 1e-3`, `epochs = {11: 8, 29: 6, 47: 8}`, ngưỡng tổ hợp `0,55`).
  - Đường dẫn cục bộ (không đưa file nhị phân lên GitHub):  
    `D:\test_cam\ir_eeg_poc\outputs\fullface_eeg_distill_v2_20261126_run01\p6_final\final_locked_camera_anet_m1a_v2.pt`
  - Dung lượng: **`156,7 KB`** · `SHA-256`: `60a7004bd8e1f0ce732977811347bfb868429245ccbaf40454cac59dc3cfb4ac`
  - Đầu vào: 2 nửa 30 giây `[b-60, b-30)` và `[b-30, b)`, mỗi nửa 15 bước × 2 giây × **24 kênh toàn khuôn mặt cốt lõi** (mắt + AVR, miệng, tư thế đầu/lông mày, độ phủ; **không đồng tử, không `EEG`/`EOG`, không nhãn**).
  - Chính sách độ phủ & dự phòng: bình thường khi cả 2 nửa `độ phủ ≥ 80%`; vận hành suy giảm kèm cảnh báo khi `50% ≤ độ phủ < 80%` (đã thử chịu tải mất 30% khung: `AUC = 0,8040`); **từ chối (`ABSTAIN`)** khi `độ phủ < 50%`.
  - Kiểm tra nạp lại độc lập trên 13 người phát triển (`p6_final/reload_verification_v2.json`, hoàn tất **trước khi mở Người 1**): **ĐẠT** (`max_diff = 0,0` trên 5 mẫu tham chiếu, 1 phiên liên tục `10-1` 9 phút và toàn bộ 273 phút; bất biến 1 mẫu vs cả lô `1,49×10⁻⁸`; chịu được khung thiếu `NaN`; suy luận mạng CPU tổ hợp 3 seed `0,311 ms/phút`).
  - Bài toán **KHÔNG** thuộc đầu ra của mô hình chính này: `M1b-KSS` (có tệp khóa riêng bên dưới), `M2b` (bộ đếm quy tắc riêng, chưa có nhãn người), và triển khai chip `ESP32-P4` (chưa đo).
- **Bộ đánh giá phụ khóa riêng cho `M1b-KSS` (Mode 0, 18 đoạn 30s):**
  - Đường dẫn cục bộ: `D:\test_cam\ir_eeg_poc\outputs\fullface_eeg_distill_v2_20261126_run01\p6_final\final_locked_aux_kss_m1b_v2.pt` (`156,3 KB`, `SHA-256`: `d0db2236daed1c77670a9e67767dcc6ed11467710e50383456476684d0624494`, ngưỡng `0,63`).

### 9.2. Kết quả kiểm bổ sung ĐÚNG 1 LẦN sau khóa trên Người 1 (Không sửa tham số sau khi xem)
> **Công bố lịch sử bắt buộc:** Người 1 bị chặn cứng suốt P0–P5 của vòng v2.1 (đến tận sau khi `final_lock_v2.json` và `reload_verification_v2.json` đạt mới trích xuất 3 video `1-1, 1-2, 1-3`), nhưng **Người 1 đã từng được đánh giá ở `run01` (S6) và các vòng KSS cũ**. Vì vậy đây là **đợt kiểm bổ sung sau khóa**, không phải tập kiểm cuối hoàn toàn độc lập chưa từng thấy.

1. **Bài chính `M1a-assess` Mode 0 trên Người 1 (`p6_final/holdout_person1_results_v2.json`):**
   - Tổng số phút hợp lệ: **`26/27` phút** (1 phút `1-3 [240, 300)` bị loại do độ phủ nửa đầu `73,9% < 80%`; `0` kích thích rơi qua biên phút).
   - **Tình trạng 1 lớp (cần báo trung thực):** Cả 26 phút của Người 1 đều có nhãn `y = 0` (**`n0 = 26, n1 = 0`**) — ngay cả ở phiên `1-3` (`KSS = 7`), trung bình phản ứng PVT mỗi phút của Người 1 chỉ là `294,7 ms` (phút chậm nhất `379,7 ms < 450 ms`). Do chỉ có 1 lớp, **`AUC` và `BA` là không xác định (`undefined`)** — không tự gán `0,5`.
   - **Các chỉ số đo được trung thực (tổ hợp 3 seed tại ngưỡng khóa `0,55`):**
     - Toàn Người 1 (`26` phút): `FPR = 7,69%` (`2/26` phút báo dương, cả 2 đều nằm trong phiên mệt nhất `1-3`), `Brier = 0,0411`, xác suất trung bình `0,1220`. Trên 9 phút mắt mở: `FPR = 0,0%`, `Brier = 0,0097`.
     - Theo từng seed riêng: `seed 11` (`FPR = 0,0%`, `Brier = 0,0213`), `seed 29` (`FPR = 7,69%`, `Brier = 0,0603`), `seed 47` (`FPR = 7,69%`, `Brier = 0,0492`).
     - **Tính đơn điệu sinh lý đáng chú ý (mô tả):** Dù không nhìn nhãn `KSS` hay `RT`, xác suất buồn ngủ trung bình do mô hình chỉ camera dự đoán tăng đều theo mức độ mệt qua cả 3 phiên ở **cả 3/3 seed**:
       - `1-1` (`KSS = 3`, `mean RT = 263,2 ms`): `p = 0,0460` (`0/9` báo dương, `Brier = 0,0021`)
       - `1-2` (`KSS = 6`, `mean RT = 333,8 ms`): `p = 0,1225` (`0/9` báo dương, `Brier = 0,0184`)
       - `1-3` (`KSS = 7`, `mean RT = 294,7 ms`, max `379,7 ms`, 3 lần gật đầu): `p = 0,2068` (`2/8` báo dương, `Brier = 0,1105`)
     - Tương quan Spearman liên tục giữa xác suất dự đoán và `mean RT` thực của 26 phút là **`ρ = +0,5590`**.
2. **Bộ đánh giá phụ `M1b-KSS` khóa riêng trên Người 1 (Cảnh báo: chỉ còn 2 phiên nhị phân sau khi bỏ `KSS = 6` — KHÔNG suy rộng!):**
   - `1-1` (`KSS = 3`, nhãn 0): `p = 0,0219` (`[0,020, 0,023, 0,023]`) → dự đoán `0`.
   - `1-2` (`KSS = 6`, bỏ khỏi nhị phân): `p = 0,5351` (`[0,528, 0,583, 0,495]`) — nằm đúng ở vùng trung gian.
   - `1-3` (`KSS = 7`, nhãn 1): `p = 0,7162` (`[0,673, 0,756, 0,720]`) → dự đoán `1` (ngưỡng khóa `0,63`).
3. **`M2b` đếm cảnh báo kỹ thuật trên Người 1 (`NOT_HUMAN_EVALUATED`):**
   - `1-1` (`KSS = 3`): `0` nhắm mắt dài ≥1,2s/giờ, `0` gật đầu/giờ.
   - `1-2` (`KSS = 6`): `6,0` nhắm mắt dài/giờ (1 lần), `6,0` gật đầu/giờ (1 lần).
   - `1-3` (`KSS = 7`): `0` nhắm mắt dài/giờ, **`18,0` gật đầu/giờ (3 lần)** — minh họa thực tế rằng ở người vẫn cố giữ mắt mở, tín hiệu đầu vẫn bắt được biểu hiện buồn ngủ.

---

## 10. Thời gian chạy thực tế, bộ nhớ và kiểm tra 10 tiêu chí Mục 7

### 10.1. Thời gian tường máy & lưu trữ đo thực trên CPU (Windows, 22 luồng logic, Python 3.12.10, PyTorch 2.13.0+cpu)
| Pha | Tác vụ chính | Thời gian tường máy đo thực |
|---|---|---:|
| P1 (DEV) | Trích xuất 4 luồng IR cho 33 phiên DROZY @ 15 Hz (16 luồng) + sửa `solvePnP` | `28,1 phút` (`1.667,6 s` + `16,1 s` tính lại PnP) |
| P2 | Toàn bộ chuẩn chỉ camera (`A0–A4/A_best`, Mode 0 & 1, rộng, mất 30%, 4 bài phụ) | `254,5 phút` (`15.271,2 s`) |
| P3 | `EEG`/`EOG` (`B1`/`B2`), tiền huấn luyện Cui 3s, Streaming EA, Thầy có cổng & 2 cổng | `399,3 phút` (`23.955,5 s`) |
| P4 | Trò chỉ camera (`C_aux`, `C_full_kd`, đối chứng dịch, Mode 1, nạp lại độc lập) | `47,8 phút` (`2.867,6 s`) |
| P5A-1 | Khảo sát 6 cấu hình điện cực Cui (11 người LOPO, `B1` + `EEGNet 3s` × 3 seed) | `176,5 phút` (`10.591,3 s`) |
| P5B-1 | `MRL Eye 64×64` vs `32×16` + `UTA-RLDD 5-fold` × 3 seed | `27,2 phút` (`1.632,8 s`) |
| P6 | Khóa mô hình + nạp lại DEV (`7,3 phút`) + trích Người 1 (`12,3 phút`) + kiểm & vẽ (`3,1 s`) | `19,6 phút` (`1.177,6 s`) |
| **Tổng lưu trữ cục bộ** | Toàn bộ thư mục đầu ra (gồm dấu vết `.npz`, cache `.joblib`/`.pt`, ảnh duyệt cục bộ — đều gitignored) | **`566,9 MB`** (riêng checkpoint khóa chỉ `156,7 KB`) |

### 10.2. Danh sách kiểm tra 10 điều kiện Mục 7 Kế hoạch v2.1
- [x] **P0 có hợp đồng, nguồn bằng chứng, ngân sách và manifest tính lại:** `contract_v2.json`, `evidence_registry.csv`, `run_budget_v2.json`, `sample_manifest_v2.csv`, `exclusion_report_v2.csv`, `split_manifest_v2.json`.
- [x] **Không dùng dữ liệu Người 1 trong phát triển; công bố đúng lịch sử:** Rào chắn cứng `p0_data_guard.py` hoạt động suốt P0–P5; công bố đầy đủ lịch sử `run01` và các vòng KSS cũ.
- [x] **Phân biệt `assess`/`forecast`, phút/phiên/kích thích/sự kiện, `EEG`/`EEG+EOG`:** Tách bảng và nhãn rõ ràng ở mọi pha, không đánh đồng.
- [x] **Tập so sánh cùng ID; thiếu lớp, thiếu ảnh, thiếu nhãn người và thiếu mốc được báo:** Cùng 244 phút `M1a-assess`; người thiếu lớp ghi `N/A`/`undefined`; báo tỷ lệ từ chối 100% ở mất 30% ảnh (`cov ≥ 80%`); ghi rõ `M2b` & P1 thiếu nhãn người.
- [x] **Đủ seed/lượt cho nhánh kết luận; cổng KD nội bộ tách khỏi quyền thử AUX-core:** Đủ 3 seed `[11, 29, 47]`; KD chỉ mở 1/13 lượt nhưng AUX-core vẫn chạy đầy đủ.
- [x] **Không coi số cửa sổ là số quan sát độc lập; báo dấu tương quan và bất định theo người:** 5.000 lần bootstrap theo **người** (`0%` lượt lỗi), báo `median(ρ)`, dấu từng người (`4+/8-`, `7+/5-`, `5+/7-`) và `p = undefined` cho AUX-evidence.
- [x] **Cui chỉ dùng 3 giây; `no_Fz` không được gọi là EEG sạch:** Chỉ học/đánh giá 3 giây trên Cui; công bố rõ tương quan còn lại giữa các kênh `no_Fz` với EOG-V (`0,062–0,091`).
- [x] **`C` so với `A_net` và `A_best`; không thay extractor mà bỏ qua đánh giá lại:** Đã so đầy đủ; giữ bộ đọc mắt khóa ở P6 vì MRL `64×64` chưa đạt ngưỡng `VAL ≥ 30%` và việc thay extractor phải tạo nhánh trích lại toàn bộ DROZY.
- [x] **Mô hình cuối chạy từ camera, không đọc `EEG`/`EOG`/nhãn; kiểm tra thời gian và nạp lại đạt:** `reload_verification_v2.json` đạt `max_diff = 0,0` trước khi mở Người 1; nhân quả `0,00e+00`.
- [x] **Báo rõ đạt/chưa đạt/chưa thực hiện:** Công bố trung thực các kết quả âm (P3 Thầy, P4 Trò, P5B-1 cổng `VAL`) và các phần chưa làm (nhãn người M2b/P1, ESP32-P4, tải ngoài P5A-2/P5B-2).

---

## 11. Hướng dẫn chạy lại tái lập (PowerShell trên Windows)

Chạy từ thư mục gốc `D:\test_cam` bằng môi trường Python sẵn có `D:\test_cam\ir_eeg_poc\.venv\Scripts\python.exe` (tất cả mã nguồn nằm trong `ir_eeg_poc\outputs\fullface_eeg_distill_v2_20261126_run01\code\`):

```powershell
$PY = "D:\test_cam\ir_eeg_poc\.venv\Scripts\python.exe"
$CODE = "D:\test_cam\ir_eeg_poc\outputs\fullface_eeg_distill_v2_20261126_run01\code"

# 1. P0: Xác minh rào chắn Người 1, dựng hợp đồng, manifest và ngân sách CPU
& $PY "$CODE\p0_data_guard.py"
& $PY "$CODE\p0_build_contract.py"

# 2. P1: Trích xuất 4 luồng toàn khuôn mặt IR cho 33 phiên DEV (Người 2..14) và kiểm QC
& $PY "$CODE\p1_extract_fullface_ir.py" --workers 12
& $PY "$CODE\p1_audit_fullface.py"

# 3. P2: Toàn bộ chuẩn chỉ camera (A0-A4, A_net, A_best, Mode 0/1, mất 30%, bài phụ)
& $PY "$CODE\p2_run_camera_suite.py"

# 4. P3: Trích EEG/EOG nhân quả + Streaming EA + Cui 3s + Thầy có cổng & 2 cổng KD/AUX
& $PY "$CODE\p3_extract_eeg_psg.py"
& $PY "$CODE\p3_run_eeg_and_teacher.py"

# 5. P4: Trò chỉ camera (C_aux, C_full_kd, đối chứng dịch thời gian) & kiểm nạp lại
& $PY "$CODE\p4_run_distill.py"

# 6. P5 sẵn trên đĩa: P5A-1 (Cui 6 cấu hình) và P5B-1 (MRL 64x64 & UTA 5-fold)
& $PY "$CODE\p5a1_cui_channel_ablation.py"
& $PY "$CODE\p5b1_mrl_uta_suite.py"

# 7. P6: Khóa mô hình trên 13 người DEV + kiểm nạp lại -> rồi mới trích & kiểm 1 lần Người 1 + vẽ 4 biểu đồ
& $PY "$CODE\p6_lock_and_verify.py"
& $PY "$CODE\p1_extract_fullface_ir.py" --holdout-p6-unlock --workers 3
& $PY "$CODE\p6_eval_person1_and_figures.py"
```

---

## 12. Đề xuất tải dữ liệu ngoài cho hai nhánh tùy chọn (Chờ người dùng xác nhận)

Theo đúng quy tắc Kế hoạch v2.1, hai nhánh tải dữ liệu ngoài **chưa được thực hiện tự động**. Nếu bạn muốn tiếp tục mở rộng sau vòng v2.1 này, vui lòng xác nhận từng mục cụ thể dưới đây:

| Nhánh tùy chọn | Bộ dữ liệu & Nguồn chính thức | Quyền truy cập & Giấy phép | Dung lượng ước tính (cần xác minh khi tải) | Mục đích khoa học cụ thể |
|---|---|---|---|---|
| **`P5A-2`** (`exp/v2-p5a-opt-seedvig`) | **SEED-VIG** — SJTU BCMI Lab (`https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html`) | Yêu cầu đăng ký/đồng ý điều khoản học thuật BCMI (không phân phối lại dữ liệu gốc) | Khoảng `1–3 GB` (cần kiểm dung lượng thực trước khi tải; không lấy con số 1–2 GB trong bản v2 cũ làm số đã xác minh) | Kiểm chứng bộ 17 kênh `EEG` có vùng chẩm/thái dương liên tục 2 giờ (23 người) kèm nhãn `PERCLOS` theo thời gian thực để đánh giá `Streaming EA` và so sánh có kiểm soát với mốc tham khảo cùng giao thức. |
| **`P5B-2`** (`exp/v2-p5b-opt-video`) | **(a) NTHU-DDD** (NTHU Computer Vision Lab, có điều kiện **IR đêm/kính**) và/hoặc **(b) Bổ sung phần còn thiếu của UTA-RLDD** (`https://sites.google.com/view/utarldd/home`, video **RGB màu**, 60 người) | `NTHU-DDD` yêu cầu biểu mẫu xin cấp quyền từ NTHU; `UTA-RLDD` cấp quyền học thuật qua trang tác giả (không phân phối lại video gốc) | `NTHU-DDD`: vài chục GB tùy phần chọn; `UTA-RLDD` bản đầy đủ ~`111 GB` (trên đĩa hiện đã có `42,01 GB` gồm 73 tệp Fold 2–3, tức còn thiếu khoảng ~`69 GB` cho Fold 1, 4, 5) | Kiểm tra tính khái quát ngoài DROZY cho bộ đọc mắt (`MrlEyeCNN64` + trích lại toàn khuôn mặt) trong điều kiện ánh sáng IR đa dạng (kính, ban đêm ở NTHU-DDD) và tăng cỡ mẫu người trên video RGB (UTA-RLDD), luôn tách biệt nhãn gốc từng bộ. |
