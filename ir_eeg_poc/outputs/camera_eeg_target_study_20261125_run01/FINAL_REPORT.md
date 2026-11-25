# Báo cáo tổng kết nghiên cứu: Mô hình chỉ camera nhận biết phản ứng chậm PVT và đánh giá hỗ trợ từ điện não đồ (EEG)

**Ngày hoàn thành:** 25/11/2026 · **Thư mục chạy mới:** `D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/` · **Phạm vi:** Huấn luyện và đánh giá trên máy tính (CPU, số thực 32-bit); chưa đo bộ nhớ, tốc độ hay lượng tử hóa 8-bit trên bo ESP32-P4.

---

## 1. Tóm tắt kết quả trước mắt và quyết định chốt

1. **Mục tiêu đã khóa trước khi học (S0):** Chọn bài toán phân loại **phản ứng chậm trong bài kiểm tra cảnh giác tâm vận động (`PVT lapse`: thời gian phản ứng `local_rt ≥ 500 ms` theo chuẩn lâm sàng Basner & Dinges 2011)** tại mốc xuất hiện kích thích `t`, chỉ dùng lịch sử nhân quả `[t − 30 giây, t)` ngay trước `t`.
   - **Vì sao không dùng quy ước RT tham khảo từ bài Cui (`1,5× / 2,5× alert_rt`)?** Khảo sát thực tế trên 13 người phát triển (người 2–14) cho thấy quy ước đó chỉ còn đúng **8 mẫu lớp chậm** nằm ở **2/13 người** (11/13 người có 0 mẫu dương), không thể chia theo người (LOPO) hay tạo gợi ý ngoài mẫu (OOF).
   - **Vì sao chọn `PVT lapse ≥ 500 ms` thay vì KSS cấp phiên hay nhãn O?** Đủ cả hai lớp ở **13/13 người phát triển** (`2.502` kích thích đồng bộ camera–EEG gồm `2.161` bình thường và `341` phản ứng chậm; người đông nhất chỉ chiếm `18,2%`), đồng bộ phần cứng kiểm chứng chéo trong khoảng `~10 ms`, có đơn vị theo từng sự kiện (khác KSS chỉ có 26 phiên đồng bộ) và không bị tập trung cực đoan như nhãn O lịch sử (Người 4 chiếm 89% O2).
2. **Camera đạt được gì (S2 & S3)?**
   - Luồng đọc mắt máy tính tái lập theo mã Phong (YuNet ngưỡng khóa `0,80` → PFLD → cắt vuông 32×32 → `open_closed_eye`) đạt **99,81% khung đọc sạch** trên 33 phiên phát triển (`291.599` khung nhịp 15 Hz đồng nhất, 0 mặt giả, 0 lỗi chạm biên).
   - Mô hình chỉ camera tốt nhất được chọn trung thực bằng kiểm định nội bộ 12 người là **`A3_temporal_split_lr`** (hồi quy logistic 20 đặc trưng tách **5 giây cuối** so với **25 giây nền**, kết hợp xác suất nhắm mắt Phong và tỷ lệ mở mắt hình học **EAR** từ PFLD):
     - Trên tập giao đồng bộ (`2.502` mẫu, 13 người): độ đúng cân bằng theo người (**`person_BA`**) = **`57,0%`** (`recall = 44,3%`, `FPR = 30,4%`, `Brier = 0,2140`, `pooled_AUC = 0,6454`), vượt rõ mốc đoán tỷ lệ lớp `A0` (`50,0%`) và mốc thuần chất lượng khung hình `A_pure_quality_only` (`49,4%`, loại trừ đường tắt từ độ phủ/thiếu ảnh).
     - Trên tập chỉ camera rộng hơn gồm cả 4 phiên chưa chắc đồng bộ EEG (`2.813` mẫu, 33 phiên): **`person_BA = 60,6%`** (`recall = 62,5%`, `FPR = 41,3%`, `Brier = 0,2012`, `pooled_AUC = 0,6742`).
     - Tỷ lệ dự đoán dương tăng đơn điệu theo mức chậm RT thật (từ `20,0%` khi `RT < 0,35 s` lên `73,5%` khi `RT ≥ 1,00 s`), ổn định trên cả `15 fps` (`AUC = 0,642`) và `30 fps` (`AUC = 0,629`), và tương quan có ý nghĩa với điểm KSS cả phiên (`Spearman ρ = +0,522`, `p = 0,0018` trên 33 phiên).
   - **Giới hạn trung thực:** Chưa có mô hình nào đạt ngưỡng vận hành nghiên cứu (`recall ≥ 80%` với `FPR ≤ 20%`). Đây là kết quả nghiên cứu có tín hiệu thật nhưng **chưa đạt mức vận hành**.
3. **EEG và dữ liệu công khai Cui thêm được gì (S1 & S4)?**
   - **Mức 1 (trên bộ công khai Cui 5 kênh `Fz, Cz, C3, C4, Pz`, 11 người giữ ngoài lần lượt):** Mạng tích chập 5 kênh đã sửa lỗi chuẩn hóa (`BatchNorm1d(track_running_stats=True)`, kiểm thử bất biến mẫu đơn so với lô lệch tối đa `2,38×10⁻⁷`) đạt `person_BA = 65,5%` (seed 11) và `69,1%` (seed 29), vượt hồi quy logistic phổ (`64,6%`).
   - **Mức 2 (chỉ EEG trên DROZY, 13 người, `2.502` mẫu):** `E0-long` (30s) đạt `50,4%`, `E0-short` (10 đoạn 3s) đạt `52,7%`, `E1` (CNN học từ đầu) đạt `52,6% / 51,4%`, còn `E2` (CNN học trước từ Cui) đạt **`55,5%` ở seed 11** nhưng rơi xuống **`49,0%` ở seed 29** (**hai seed trái chiều**, không ổn định). Ngoài ra, phân tích nhiễu phát hiện kênh `Fz` tương quan mạnh với điện mắt `EOG-V` (`|r| = 0,750`): trên nửa mẫu ít nhiễu EOG, `pooled_AUC` giảm từ `0,735` xuống `0,632`.
   - **Mức 3 (thầy ghép camera–EEG `T` so với `Camera_A` trên đúng `2.502` mẫu):** Ở cả 3 cấu hình thầy EEG (`E0-short`, `E2` seed 11 và `E2` seed 29), **thầy ghép `T` đều làm giảm `person_BA` của camera** (`52,0%–53,2%` so với `57,0%`, tức **`−3,8` đến `−5,0` điểm phần trăm**), làm tăng báo nhầm `FPR` thêm `5,8–20,5` điểm phần trăm và làm xấu kết quả trên **11/13 người** (chỉ cải thiện 2/13 người là P4 và P6), dù có làm giảm nhẹ sai số Brier (`0,214 → 0,184–0,204`).
4. **Quyết định dừng S5 (truyền kiến thức) theo đúng điều kiện kế hoạch:** Vì không có thầy EEG nào đạt cổng đầu vào S5 (`Δperson_BA ≥ +3,0` điểm phần trăm, `ΔFPR ≤ +2,0` điểm phần trăm, cùng chiều ở cả 2 seed), **dừng nhánh truyền kiến thức S5**, không dò tham số để ép vượt cổng, và **giữ mô hình chỉ camera `A3_temporal_split_lr`** làm kết quả chính.
5. **Kiểm tra một lần sau khi khóa trên Người 1 (S6):**
   - **Trạng thái độc lập đã xác minh ([holdout_history_audit.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/holdout_history_audit.md)):** Người 1 từng tham gia validation/test ở các vòng KSS lịch sử năm trước nên được gọi chính xác là **“người giữ ngoài vòng phát triển mới”**, không gọi là “chưa từng được nhìn thấy”. Trong toàn bộ S0–S5, dữ liệu gốc Người 1 không hề được mở.
   - Sau khi khóa [final_lock.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/final_lock.json), đánh giá một lần trên 3 phiên Người 1 (`274` kích thích đủ điều kiện, **chỉ có 8 mẫu dương = 2,9%**): `ROC-AUC = 0,6184`, `Brier = 0,1687`, `FPR = 12,0%` (`0/94` báo nhầm ở phiên tỉnh `1-1` KSS = 3!), nhưng tại ngưỡng khóa `0,50` chỉ bắt được `1/8` mẫu dương (`recall = 12,5%`, `BA = 50,2%`). Xác suất trung bình dự đoán tăng đúng chiều theo mức buồn ngủ của 3 phiên (`0,320` ở KSS 3 → `0,425` ở KSS 6 → `0,435` ở KSS 7).
   - **Kiểm tra nạp lại độc lập (`s6_standalone_reload_verify.py`):** Đạt tuyệt đối trên 5 mẫu tham chiếu (sai khác xác suất lớn nhất `5,67×10⁻⁷`, khớp 5/5 quyết định, xác nhận không đọc EEG hay tệp nhãn).

---

## 2. Giải thích thuật ngữ chính (cho người mới)

- **PVT lapse (`RT ≥ 500 ms`):** Trong bài kiểm tra phản ứng 10 phút (PVT), mỗi lần thời gian bấm chuột từ lúc tín hiệu xuất hiện kéo dài từ 0,500 giây trở lên được gọi là một *lỗi chậm phản ứng* (lapse).
- **Nhân quả theo thời gian (`[t − 30, t)`):** Để dự đoán tại giây `t`, mô hình chỉ nhận dữ liệu camera/EEG trong 30 giây trước `t`, tuyệt đối không lấy bất kỳ khung ảnh hay sóng não nào từ `t` trở đi.
- **LOPO (Leave-One-Person-Out):** Giữ trọn toàn bộ các phiên của 1 người ra ngoài tập học, chuẩn hóa và chọn ngưỡng; lặp qua cả 13 người phát triển để đo khả năng tổng quát hóa sang người mới.
- **Độ đúng cân bằng theo người (`person_BA`):** Trung bình của hai con số: (a) trung bình tỷ lệ bắt đúng mẫu dương (*recall*) trên những người có mẫu dương, và (b) trung bình tỷ lệ nhận đúng mẫu âm (`1 − FPR`) trên những người có mẫu âm. Cách tính này tránh việc một người có rất nhiều mẫu che lấp những người khác.
- **Brier score:** Trung bình bình phương sai số `(p_dự_đoán − nhãn_0_1)²`; càng gần 0 càng tốt (đo độ sát của xác suất, nhưng Brier thấp chưa tự bảo đảm ngưỡng quyết định tốt trên từng người).
- **Seed:** Số khởi tạo ngẫu nhiên cho mạng nơ-ron (`11` và `29`). Nếu hai seed cho kết luận trái chiều, lợi ích chưa được coi là ổn định.

---

## 3. Dữ liệu thực sự dùng được và kiểm tra nguồn (S0 & S1)

### 3.1. Bộ dữ liệu đích DROZY
- Tổng quy hoạch: `14` người × `3` phiên = `42` ô. Có dữ liệu thực: `36` phiên (`6` ô thiếu trong bản phát hành gốc DROZY: `7-1, 9-1, 10-2, 12-2, 12-3, 13-3`).
- **Nhóm phát triển (13 người, 2–14):** `33` phiên, `3.093` kích thích PVT (0 bản ghi lỗi, 0 trùng lặp, 0 bấm sớm `< 100 ms`; `RT` từ `0,182 s` đến `4,494 s`, trung vị `0,381 s`).
  - **Kiểm đồng bộ chéo `Cam-Sync` + cạnh rơi `PVT-Resp` ([sync_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv)):** `29/33` phiên đạt chuẩn chặt (`|offset| ≤ 8,5 ms`, `Cam-Sync p95 ≤ 11,5 ms`, độ trôi suốt 10 phút `≤ 4,2 ms`, cạnh bấm chuột `PVT-Resp p95 ≤ 6,5 ms`, khớp duy nhất `100%`). Bốn phiên loại khỏi tập giao EEG do `Cam-Sync` bất ổn: `4-2, 5-3, 6-3, 8-2`.
  - **Thống kê loại mẫu ([exclusion_report.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/exclusion_report.csv)):**
    - Loại do chưa đủ 30 giây đầu phiên (`t < 30 s`): `141` mẫu (`120` lớp 0, `21` lớp 1).
    - Loại do độ phủ quan sát mắt 30 giây `< 80%` (chủ yếu do khoảng trống dấu thời gian gốc ở các phiên 15 fps): `139` mẫu (`104` lớp 0, `35` lớp 1).
    - **Tập chỉ camera đủ điều kiện (33 phiên):** `2.813` mẫu (`2.359` bình thường, `454` chậm = `16,1%`).
    - **Tập giao camera–EEG đồng bộ (29 phiên, dùng cho so sánh có cặp A/B/T):** **`2.502` mẫu** (`2.161` bình thường, `341` chậm = `13,6%`, **13/13 người đều có đủ hai lớp**).
- **Người giữ ngoài vòng phát triển mới (Người 1, chỉ mở ở S6):** `3` phiên (`1-1, 1-2, 1-3`), cả 3 đều đồng bộ tốt (`Cam-Sync p95 ≤ 11,1 ms`, `PVT-Resp p95 ≤ 6,0 ms`); `290` kích thích tổng → loại `12` (`t < 30 s`) và `4` (độ phủ `< 80%`) → còn **`274` mẫu** (`266` bình thường, **`8` chậm**).

### 3.2. Bộ EEG công khai Cui (bản chưa cân bằng v1 — S1)
- Tải nguyên bản `unbalanced_dataset.mat` (`264.028.771 byte`, khớp MD5 Figshare `8c779538ba5a0884d8339ee8de8b4407`, giấy phép CC BY 4.0); chi tiết lưu tại [external_data_manifest.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/external_data_manifest.csv), [channel_mapping.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/channel_mapping.json) và [source_compatibility.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/source_compatibility.md).
- Xác minh mảng `EEGsample` kích thước `(2952, 30, 384)` (0 thiếu, 0 trùng), 11 người (`1.731` tỉnh / `1.221` buồn ngủ), ánh xạ đúng 5 kênh chung `Fz(4), Cz(14), C3(13), C4(15), Pz(24)` ở thang `µV`, 128 Hz × 3 giây.
- **Giới hạn miền dữ liệu đã công bố:** Nguồn gốc Cao (2019) tham chiếu `A1 + A2` và đã lọc băng thông + tẩy nhiễu ICA ngoại tuyến; DROZY tham chiếu `A1` và dùng lọc nhân quả một chiều 1–45 Hz (`sosfilt`) trên tín hiệu thô. Nhãn lái xe 90 phút của Cui khác bài PVT 10 phút của DROZY nên không bao giờ gộp nhãn.

---

## 4. Kiểm tra luồng mắt Phong (S2) và gói chờ người thật duyệt

- **Khóa 3 mô hình ONNX (`models_locked/`):** YuNet (`ebafce4e...`), PFLD (`1dced238...`), `open_closed_eye_official.onnx` (`4daa1000...`). Đối chiếu 60 khung DROZY `2-1` với mã Phong cho sai khác xác suất lớn nhất `2,72×10⁻⁸` và sai khác EAR bằng `0,0`. Chạy PFLD và Eye qua `cv2.dnn` tăng tốc 18 lần với sai khác ≤ `2,38×10⁻⁷` so với ONNX Runtime.
- **Kiểm thử quy tắc hai ngưỡng (`0,60 / 0,40`) và ngắt khoảng trống sửa đổi (`gap_limit = 2,5 × d`):** Đạt toàn bộ các phép thử đơn vị 15 fps (`166,7 ms`) và 30 fps (`83,3 ms`) cho 0, 1, 2 khung thiếu, mất mặt liên tiếp và khởi đầu ở vùng trung gian (`unknown`), đồng thời phục hồi chính xác đợt nhắm hồi quy `1,40 s` ở phiên `4-2` (`289,13–290,53 s`).
- **Chọn ngưỡng YuNet (`0,80` vs `0,85` trên 8 đoạn phát triển đa dạng, `3.324` khung):** Ngưỡng `0,80` đạt `3.319/3.324` khung sạch (phục hồi 13 khung mất mặt ở `7-3` và `9-3` so với `0,85`) với **0 mặt giả**.
- **Gói duyệt mắt bằng mắt người (chưa có nhãn người duyệt, giữ tách biệt hoàn toàn):** Đã xuất **24 đoạn** dài 8 giây ở nhịp gốc 15/30 fps (16 đoạn nhóm chẩn đoán từ người 2–9, 8 đoạn nhóm kiểm lại riêng người từ người 10–14) kèm ảnh cắt mắt, đồ thị và bảng trống [eye_event_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/eye_event_audit.csv) (65 dòng) cùng [HUONG_DAN_DUYET_MAT_S2.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s2_eye_audit/human_review_pack/HUONG_DAN_DUYET_MAT_S2.md). Vì người thật chưa chấm gói 24 đoạn này, chưa công bố tỷ lệ bắt nhắm dài trên nhãn sự kiện mắt của người duyệt.

---

## 5. Kết quả chi tiết Camera (S3), EEG (S4) và So sánh có cặp A – B – T

![So sánh tổng thể các mô hình Camera, EEG và Thầy ghép](s6_final/figures/fig1_model_comparison.png)

### 5.1. Mô hình chỉ camera trên nhóm phát triển (13 người LOPO, cùng giao thức kiểm định nội bộ 3 lượt 12 người)

| Mô hình camera | Tập giao đồng bộ (`N = 2.502`, `341` dương) — `person_BA` [95% CI] | `Rec / FPR` | `Brier` | `AUC` | Tập camera rộng (`N = 2.813`, `454` dương) — `person_BA` | `AUC` rộng |
|---|---:|---:|---:|---:|---:|---:|
| `A0_prior` (chỉ tỷ lệ lớp) | `0,5000` `[0,500; 0,500]` | `0,0% / 0,0%` | `0,1286` | `0,2362` | `0,5000` | `0,2301` |
| `A_pure_quality_only` (chỉ cờ chất lượng) | `0,4942` | `2,2% / 3,4%` | `0,2522` | `0,3633` | `0,4968` | `0,3878` |
| `A_quality_plus_disagree` (+ bất đồng 2 mắt) | `0,5695` | `38,4% / 24,5%` | `0,2483` | `0,5983` | `0,5716` | `0,6117` |
| `A1_ear_pfld_lr` (16 đặc trưng EAR PFLD) | `0,5565` `[0,525; 0,593]` | `42,0% / 30,7%` | `0,1988` | `0,6497` | `0,5619` | `0,6665` |
| `A2_eye_prob_lr` (16 đặc trưng điểm mắt Phong) | `0,5421` | `53,5% / 45,0%` | **`0,1899`** | **`0,6732`** | `0,5162` | **`0,6898`** |
| **`A3_temporal_split_lr` (5s cuối / 25s nền) — ĐÃ CHỌN** | **`0,5698`** | `44,3% / 30,4%` | `0,2140` | `0,6454` | **`0,6058`** | `0,6742` |
| `A4_1dcnn` (seed 11 / seed 29) | `0,5432` / `0,5521` | `37,9% / 29,2%` · `35,1% / 24,7%` | `0,2505` / `0,2523` | `0,6315` / `0,5806` | `0,5838` / `0,5809` | `0,6789` / `0,6384` |

- **Ghi nhận sửa lỗi kỹ thuật trong S3:** Ở lần chạy thử đầu, `A4` chọn epoch theo cực đại trên 1 lượt 4 người nên bị thổi phồng `val_pBA` (`0,651`) dù điểm ngoài mẫu thấp hơn và Brier kém (`0,304`). Sau khi đồng nhất cùng phép kiểm định nội bộ 3 lượt 12 người (dừng sớm theo hàm mất mát trên tập con tách riêng), `A3_temporal_split_lr` thắng trung thực cả ở kiểm định nội bộ (`0,5787`) lẫn ngoài mẫu (`0,5698`).

### 5.2. Mô hình EEG (Mức 1 trên Cui và Mức 2 trên DROZY)

| Mức & mô hình EEG | `person_BA` | `person_Rec` | `person_FPR` | `person_Brier` | `pooled_AUC` | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| **Cui (Mức 1, 11 người, 5 kênh):** `E0_cui_logpower_lr` | `0,6460` | `68,8%` | `39,6%` | `0,2521` | `0,6413` | Mốc phổ trên Cui |
| **Cui (Mức 1, 11 người, 5 kênh):** `CNN_cui` (seed 11 / 29) | **`0,6551` / `0,6911`** | `63,2%` / `70,7%` | `32,2%` / `32,5%` | `0,2281` / `0,2332` | `0,6802` / `0,6642` | Cả 2 seed vượt mốc phổ |
| **DROZY (Mức 2, 13 người, `N=2.502`):** `E0_long_30s_lr` | `0,5043` | `42,2%` | `41,4%` | `0,2127` | `0,6800` | `pooled_BA = 0,665` nhưng `person_BA ≈ 0,50` (lệch nền cá nhân) |
| **DROZY:** `E0_short_3s_grid_lr` | `0,5270` | `52,7%` | `47,3%` | `0,2203` | `0,6589` | Tốt hơn `E0-long` `+2,3` đpt |
| **DROZY:** `E1_cnn_scratch_last3s` (seed 11 / 29) | `0,5259` / `0,5138` | `69,2%` / `79,4%` | `64,0%` / `76,6%` | `0,2364` / `0,2141` | `0,6623` / `0,6840` | Trung bình 2 seed = `0,5199` |
| **DROZY:** `E2_cnn_cui_last3s` (seed 11 / 29) | `0,5550` / `0,4903` | `73,9%` / `66,5%` | `62,9%` / `68,4%` | `0,2001` / `0,2160` | `0,6643` / `0,6599` | **Hai seed trái chiều** (`+2,9` vs `−2,4` đpt so với `E1`) |

### 5.3. So sánh có cặp Camera A – EEG B – Thầy ghép T và cổng S5 (`N = 2.502`)

![Độ đúng cân bằng theo từng người phát triển: Camera A so với Thầy tốt nhất](s6_final/figures/fig2_per_person_A_vs_teacher.png)

| Nhánh so sánh có cặp (`N = 2.502`) | `person_BA` | `ΔBA vs A` | `person_Rec` | `person_FPR` | `person_Brier` | `pooled_AUC` | Qua cổng S5? |
|---|---:|---:|---:|---:|---:|---:|---|
| **`A` (`A3_temporal_split_lr`, chỉ camera)** | **`0,5698`** | — | `44,3%` | `30,4%` | `0,2140` | `0,6454` | Mốc giữ lại |
| `T` ghép `A + E0_short` (xác định) | `0,5195` | `−5,03 đpt` | `53,1%` | `49,2%` (`+18,8 đpt`) | `0,2040` | `0,6751` | **KHÔNG ĐẠT** |
| `T` ghép `A + E2_cui` (seed 11) | `0,5238` | `−4,60 đpt` | `40,9%` | `36,1%` (`+5,8 đpt`) | `0,2002` | `0,6242` | **KHÔNG ĐẠT** |
| `T` ghép `A + E2_cui` (seed 29) | `0,5322` | `−3,76 đpt` | `57,3%` | `50,9%` (`+20,5 đpt`) | `0,1839` | `0,6875` | **KHÔNG ĐẠT** |
| `C` (Trò truyền kiến thức S5) | *Dừng theo cổng* | — | — | — | — | — | Dừng sạch ở S4 |

**Phân tích vì sao thầy EEG giảm `person_BA` trên 11/13 người:**
- Khi tổng hợp toàn bộ 13 người, EEG có thêm tín hiệu xếp hạng tổng thể (`AUC` tăng từ `0,645` lên `0,675–0,688`, `Brier` giảm từ `0,214` xuống `0,184–0,204`). Tuy nhiên, do chênh lệch nền điện não giữa các cá nhân lớn và nhiễu chớp mắt EOG lọt vào `Fz` (`|r| = 0,75`), khi áp ngưỡng cố định chọn từ nhóm học sang người mới, thầy ghép gây bùng nổ báo nhầm trên nhiều người (ví dụ P7 giảm `−17,6` đpt, P8 giảm `−14,3` đpt, P14 giảm `−13,9` đpt), chỉ giúp 2 người là P4 (`+3,5` đpt) và P6 (`+10,6` đpt).

---

## 6. Bảng đối chiếu phụ (KSS phiên & O lịch sử — tách khỏi kết luận chính)

1. **Đối chiếu phụ với KSS cấp phiên:** Trung bình xác suất dự đoán `A3_temporal_split_lr` cả phiên tương quan dương có ý nghĩa thống kê với điểm tự báo KSS `1–9` (`Spearman ρ = +0,387, p = 0,038` trên 29 phiên đồng bộ; `ρ = +0,522, p = 0,0018` trên 33 phiên).
2. **Đối chiếu phụ với tập O lịch sử 247 đoạn ([auxiliary_O_crosscheck.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/auxiliary_O_crosscheck.json), ghép kích thích PVT gần nhất trong ±5 giây, 62/247 không có kích thích đồng bộ đủ gần để trống):**
   - `O0` (`n = 85`): tỷ lệ PVT lapse thật = `7,1%` (`RT` trung vị `0,342 s`), `A3` cho xác suất trung bình `0,543` (`64,7%` ≥ 0,5).
   - `O1` (`n = 45`): tỷ lệ PVT lapse thật = `33,3%` (`RT` trung vị `0,377 s`), `A3` cho xác suất trung bình `0,689` (`100,0%` ≥ 0,5).
   - `O2` (`n = 55`): tỷ lệ PVT lapse thật = `63,6%` (`RT` trung vị `0,556 s`), `A3` cho xác suất trung bình `0,690` (`96,4%` ≥ 0,5).
   - Kết quả khẳng định `O` và `PVT lapse` có liên hệ chặt nhưng **không đồng nhất**: không được lấy trực tiếp ngưỡng `0,50` của bài toán RT áp thành ngưỡng cảnh báo O.

---

## 7. Đánh giá một lần trên Người 1 sau khi khóa (S6) và giới hạn kết luận

| Phiên Người 1 | KSS | FPS | Số mẫu hợp lệ | Mẫu dương thật (lapse ≥ 500 ms) | Xác suất trung bình `A3` | Số gọi dương (`≥ 0,50`) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1-1` | 3 | 30,3 | 94 | 0 | `0,3196` | **0** (`0,0%` báo nhầm) | `0,1061` |
| `1-2` | 6 | 15,4 | 96 | 7 | `0,4252` | 18 | `0,1999` |
| `1-3` | 7 | 14,9 | 84 | 1 | `0,4349` | 15 | `0,2028` |
| **Tổng Người 1** | — | — | **274** | **8 (`2,9%`)** | — | **33 (`TP=1, FN=7, TN=234, FP=32`)** | **`0,1687`** |

- **Chỉ số tổng Người 1:** `ROC-AUC = 0,6184`, `Brier = 0,1687`, `FPR = 12,0%`, `Recall = 12,5%`, `BA = 50,2%`.
- **Giới hạn bắt buộc phải công bố:**
  1. Người 1 chỉ có **8 mẫu phản ứng chậm** (rất ít để ước lượng chính xác *recall*) và đã từng xuất hiện ở các vòng KSS lịch sử — do đó đây là **một phép kiểm bổ sung ngoài vòng phát triển mới**, **không phải tập kiểm cuối độc lập đại diện cho toàn bộ người dùng**.
  2. Mô hình camera hiện chỉ nhận thông tin vùng mắt (điểm nhắm Phong + EAR PFLD); nhiều lần phản ứng chậm trong bài PVT xảy ra ngay cả khi mắt chưa nhắm rõ (giới hạn biểu diễn của riêng vùng mắt).
  3. Chưa có nhãn duyệt bằng mắt người cho gói 24 đoạn sự kiện mắt S2 (đã xuất đầy đủ tư liệu sẵn sàng cho người duyệt).
  4. Chưa đo tốc độ, RAM, sai số 8-bit hay bộ tìm mặt thực tế trên bo **ESP32-P4**, và chưa đo tỷ lệ báo nhầm theo giờ trên video lái xe liên tục.

---

## 8. Danh mục tệp bàn giao đầy đủ

- **S0 (Mục tiêu & lịch sử):** [TARGET_DECISION.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/TARGET_DECISION.md) · [target_contract.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/target_contract.json) · [target_feasibility.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/target_feasibility.csv) · [label_manifest.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/label_manifest.csv) · [holdout_history_audit.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/holdout_history_audit.md)
- **S1 (Nguồn EEG Cui):** [external_data_manifest.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/external_data_manifest.csv) · [channel_mapping.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/channel_mapping.json) · [source_compatibility.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/source_compatibility.md)
- **S2 (Luồng mắt & chất lượng):** [eye_protocol.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/eye_protocol.json) · [eye_event_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/eye_event_audit.csv) · [HUONG_DAN_DUYET_MAT_S2.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s2_eye_audit/human_review_pack/HUONG_DAN_DUYET_MAT_S2.md) · [sync_audit.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/sync_audit.csv) · [eeg_qc_summary.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/eeg_qc_summary.csv) · [exclusion_report.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/exclusion_report.csv)
- **S3–S5 (Thí nghiệm & dự đoán):** [split_manifest.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/split_manifest.json) · [run_budget.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/run_budget.json) · [protocol.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/protocol.json) · [results.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/results.json) · [predictions.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/predictions.csv) · [metrics_by_person.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/metrics_by_person.csv) · [changed_predictions.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/changed_predictions.csv) · [camera_results.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s3_camera/camera_results.json) · [eeg_only_results.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s4_eeg/eeg_only_results.json)
- **S6 (Khóa, kiểm cuối & bàn giao):** [final_lock.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/final_lock.json) · [model_contract.md](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/model_contract.md) · [final_locked_camera_A.joblib](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/final_locked_camera_A.joblib) · [holdout_person1_results.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/holdout_person1_results.json) · [holdout_person1_predictions.csv](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/holdout_person1_predictions.csv) · [reload_verification.json](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/s6_final/reload_verification.json) · [s6_standalone_reload_verify.py](file:///D:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s6_standalone_reload_verify.py)
