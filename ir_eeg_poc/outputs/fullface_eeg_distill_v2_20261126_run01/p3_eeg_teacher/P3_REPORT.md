# Báo cáo Pha P3 — EEG, EEG+EOG (PSG-full), Streaming EA nhân quả, Thầy có cổng & Hai cổng độc lập KD / AUX

**Nhánh:** `exp/v2-p3-eeg-gated-teacher` (tách từ `v2-p2-camera-baseline` / `b253408`) · **Phạm vi:** 13 người phát triển DROZY (2–14), 29 phiên đồng bộ (`N = 244` phút `M1a-assess`, `45` dương); Người 1 bị chặn cứng.
**Kiểm thử bắt buộc đã đạt:**
- Nhân quả bộ lọc một chiều EEG (1–45 Hz) và EOG riêng (0,25–15 Hz giữ trọn dải SEM 0,3–1,5 Hz): sai khác tối đa khi nhiễu toàn bộ tương lai `≥ 180s` bằng `0,00e+00`.
- Bất biến dự đoán 1 mẫu so với cả lô (`B2EEGNetGRU30s` với `BatchNorm1d(track_running_stats=True)` + `LayerNorm`): `max_diff = 0,00e+00`.
- Tiền huấn luyện Cui: chỉ học trước encoder **3 giây** trên 5 kênh `Fz, Cz, C3, C4, Pz` (không nối thành 30 giây, không Streaming EA trên Cui); AUC trên 2 người chọn Cui = `0,9031 / 0,8692 / 0,8634` (3 seed `[11, 29, 47]`).

## 1. Bảng kết quả nhánh sinh lý `B` và Thầy ghép `T` trên bài chính (`M1a-assess`, Mode 0, `N = 244` phút)

> **Lưu ý tách họ bắt buộc:** Họ chính là **`EEG-only`** (5 kênh `Fz, Cz, C3, C4, Pz`); họ phụ là **`EEG+EOG`** (giữ mã `PSG-full`, thực tế chỉ 7 kênh gồm 5 EEG + `EOG-V/H`, không đại diện toàn bộ đa ký giấc ngủ). Bỏ `Fz` (`no_Fz`, 4 kênh) là kiểm tra độ nhạy với nhiễu EOG, **không phải chứng nhận EEG sạch** (tương quan trung bình cả phiên với EOG-V là `0,120` ở Fz và vẫn còn `0,062–0,091` ở Cz/C3/C4/Pz).

| Mô hình / Nhánh | Họ & Chế độ | `pooled_AUC` | Theo 3 seed `[11, 29, 47]` | `person_BA` | `person_FPR` | `person_Brier` | `AUC` mắt mở (`N=115`) |
|---|---|---:|---|---:|---:|---:|---:|
| *Camera đối chứng `A_net` (P2)* | *Camera Mode 0* | *`0,8186`* | *`[0,8620, 0,7696, 0,8243]`* | *`0,6524`* | *`19,9%`* | *`0,1316`* | *`0,7261`* |
| *Camera đối chứng `A_best` (P2)* | *Camera Mode 0* | *`0,8213`* | *`[0,8624, 0,7685, 0,8331]`* | *`0,6700`* | *`23,1%`* | *`0,1254`* | *`0,7408`* |
| `B1_eeg_rich_tab_m0_noEA` | EEG-only, Mode 0 (no-EA) | `0,5914` | xác định | `0,5830` | `28,4%` | `0,2316` | `0,7376` |
| **`B1_eeg_rich_tab_m0_onlineEA`** | **EEG-only, Mode 0 (`online-adapt` EA)** | **`0,7549`** | **xác định** | `0,6102` | `34,2%` | `0,1899` | **`0,8060`** |
| `B1_eeg_rich_tab_m1_EA` | EEG-only, Mode 1 (mốc `[0,60)`) | `0,5955` | xác định | `0,5579` | `24,7%` | `0,1927` | `0,5451` |
| `B1_eeg_nofz_tab_m0` | `no_Fz` 4ch, Mode 0 (no-EA) | `0,5934` | xác định | `0,5894` | `33,4%` | `0,2428` | `0,7543` |
| `B1_eog_only_tab_m0` | EOG-only 2ch (0,25–15 Hz), Mode 0 | `0,7269` | xác định | `0,6231` | `22,3%` | `0,1594` | `0,6256` |
| `B1_psg_full_tab_m0_noEA` | EEG+EOG 7ch, Mode 0 (no-EA) | `0,6711` | xác định | `0,5510` | `29,8%` | `0,2040` | `0,7508` |
| **`B1_psg_full_tab_m0_onlineEA`** | **EEG+EOG 7ch, Mode 0 (`online-adapt` EA)** | **`0,7845`** | **xác định** | `0,5956` | `38,7%` | `0,1685` | **`0,8176`** |
| `B1_psg_full_tab_m1_EA` | EEG+EOG 7ch, Mode 1 (mốc `[0,60)`) | `0,5874` | xác định | `0,5293` | `24,8%` | `0,1952` | `0,5365` |
| `B2_eeg_scratch_m0_noEA` | EEG-only CNN+GRU, Mode 0 (no-EA) | `0,5800` | `[0,5690, 0,6061, 0,5648]` | `0,5794` | `28,9%` | `0,2252` | `0,6724` |
| `B2_eeg_scratch_m0_onlineEA` | EEG-only CNN+GRU, Mode 0 (`online-adapt`) | `0,5590` | `[0,6223, 0,5821, 0,4725]` | `0,5780` | `42,2%` | `0,2508` | `0,6218` |
| `B2_eeg_cui_pretrain_m0_noEA` | EEG-only Cui-3s+GRU, Mode 0 (no-EA) | `0,5490` | `[0,5147, 0,5527, 0,5797]` | `0,5920` | `32,0%` | `0,2305` | `0,6910` |
| `B2_eeg_cui_pretrain_m0_onlineEA` | EEG-only Cui-3s+GRU, Mode 0 (`online-adapt`) | `0,6068` | `[0,5301, 0,6413, 0,6490]` | `0,6061` | `41,1%` | `0,2501` | `0,7131` |
| `B2_eeg_nofz_m0` | `no_Fz` 4ch CNN+GRU, Mode 0 | `0,6102` | `[0,5984, 0,5999, 0,6324]` | `0,5898` | `40,0%` | `0,2449` | `0,6479` |
| `B2_psg_full_gru_m0_noEA` | EEG+EOG 7ch CNN+GRU, Mode 0 | `0,6221` | `[0,4957, 0,6935, 0,6772]` | `0,6081` | `27,2%` | `0,2165` | `0,6591` |
| **`T_gated_eeg` (Nested OOF)** | **Thầy ghép `A_best + B_best_eeg`** | **`0,8181`** | `[0,8504, 0,8155, 0,7884]` | `0,5625` | `24,6%` | `0,1463` | **`0,7761`** |
| **`T_gated_psg` (Nested OOF)** | **Thầy ghép `A_best + B_best_psg`** | **`0,7900`** | `[0,8038, 0,7929, 0,7734]` | `0,6148` | `35,0%` | `0,1886` | `0,7475` |
| `T_gated_nofz` (Nested OOF) | Thầy ghép `A_best + B_best_nofz` | `0,7059` | `[0,7576, 0,7410, 0,6190]` | `0,6494` | `34,2%` | `0,2367` | `0,6381` |

### Nhận xét chính về nhánh sinh lý `B` và Thầy `T`
1. **Hiệu quả lớn của Streaming EA nhân quả (`online-adapt`) trên đặc trưng bảng `B1`:** Căn chỉnh hiệp phương sai nhân quả theo từng khối 3 giây không chồng (khởi tạo từ tập học, reset mỗi phiên) đẩy `B1_eeg_rich_tab` từ `0,5914` lên **`0,7549`** (`+0,1635` AUC) và `B1_psg_full_tab` từ `0,6711` lên **`0,7845`**, đặc biệt đạt **`0,8060` (EEG)** và **`0,8176` (PSG)** trên tập con **mắt mở** (`N = 115`). Lưu ý đây là chế độ `online-adapt` có dùng thống kê hiệp phương sai quá khứ của chính phiên đang đo (không gọi là không dùng dữ liệu cá nhân). Ngược lại, Mode 1 (trừ mức nền `[0, 60)`) giảm mạnh xuống `0,5955` giống hiện tượng ở P2 vì phiên buồn ngủ đã mệt từ phút đầu.
2. **Mạng sâu `B2_eegnet_gru_30s` yếu hơn `B1` trên 244 phút:** Cỡ mẫu 244 phút là nhỏ đối với mạng tích chập + GRU đầu-cuối (`AUC = 0,55–0,62`), nên quy trình chọn nội bộ chọn `B1_eeg_rich_tab_m0_onlineEA` ở `13/13` lượt ngoài cho `B_best_eeg` và `B1_psg_full_tab_m0_onlineEA` ở `11/13` lượt cho `B_best_psg`.
3. **Thầy ghép có cổng `T` không vượt `A_best` trên toàn tập `M1a-assess`:**
   - `T_gated_eeg` vs `A_best`: `ΔAUC = −0,0032` (95% CI 5.000 lần bootstrap theo người: `[−0,1583, +0,0973]`), `person_BA` giảm (`0,5625` vs `0,6700`). Dù trên tập **mắt mở** `T_gated_eeg` tăng từ `0,7408` lên `0,7761` (`+0,0353`), theo quy tắc khóa mục 5/P3.2 không được dùng riêng tập mắt mở để mở cổng chính.
   - `T_gated_psg` vs `A_best`: `ΔAUC = −0,0313` (95% CI `[−0,1725, +0,0835]`).
   - Khi mất 30% camera (có EEG nguyên vẹn): `T_gated_eeg` đạt `AUC = 0,7578` (`pBA = 0,5338`), `T_gated_psg` đạt `AUC = 0,7326` (`pBA = 0,5888`), thấp hơn cả `A_net` chỉ camera trên mất 30% ảnh (`0,8040`) — và không suy luận sang lợi ích cho Trò `C`.
4. **Bài phụ (chỉ báo bảng riêng, không đổi cổng chính):**
   - `M1b-KSS` (`N = 24` phiên): `B1_eeg` đạt `AUC = 0,6643` (Mode 0) và `0,7357` (Mode 1); `B1_psg` đạt `0,7000` (Mode 0) và `0,7643` (Mode 1).
   - `M1a-forecast` (`N = 251` phút): `B1_eeg` Mode 0 đạt `AUC = 0,4847`, `B1_psg` đạt `0,5801`.

## 2. Kết quả HAI CỔNG ĐỘC LẬP chuyển sang P4

### 2.1. Cổng KD (P3.2 — chỉ áp dụng cho `C_full_kd`, kiểm từng lượt ngoài trên OOF nội bộ 12 người)
- **`T_gated_eeg`:** **ĐẠT ở `1/13` lượt ngoài** (chỉ lượt Người 8: vì ở lượt này `A_best` nội bộ chọn `A0_run01_eye` có `AUC = 0,7090`, nên `T_gated_eeg` tăng `ΔAUC = +0,1004`, `ΔBA = +0,0331`, `ΔFPR = −0,3160`, `ΔBrier = −0,0713` ở cả 3/3 seed). **TẮT ở `12/13` lượt ngoài còn lại.**
- **`T_gated_psg`:** **ĐẠT ở `1/13` lượt ngoài** (chỉ lượt Người 8: `ΔAUC = +0,1452`, `ΔBA = +0,0617`, `ΔFPR = −0,2804`, `ΔBrier = −0,0916` ở cả 3/3 seed). **TẮT ở `12/13` lượt ngoài còn lại.**
- **`T_gated_nofz`:** **ĐẠT `0/13` lượt ngoài.**
- **Hệ quả khóa cho P4:** Quy trình `C_full_kd_eeg` và `C_full_kd_psg` chỉ bật mất mát chưng cất mềm (`lambda_kd = 0,25`) ở đúng lượt Người 8 (dùng `q_teacher_nested_oof` không chứa Người 8 lẫn nhóm nhận gợi ý), và rơi sạch về `C_aux` tương ứng ở 12 lượt tắt; giữ đủ 13/13 lượt trong bảng đánh giá!

### 2.2. Cổng AUX (P3.3 — HOÀN TOÀN ĐỘC LẬP VỚI CỔNG KD)
- **AUX-core (được phép cố định không cần Thầy thắng):** **MỞ (ĐẠT QC)** — cả 3 mục tiêu EEG (`log((theta+alpha+eps)/(beta+eps))`, `std log-power theta`, `std log-power alpha`) và mục tiêu thứ 4 của PSG (`log EOG SEM 0,3–1,5 Hz`) đều hữu hạn 100%, biến thiên khác 0 (`std = [0,4933, 0,1978, 0,1582, 1,0167]`). P4 sẽ chạy đầy đủ `C_aux_eeg`, `C_aux_psg` và đối chứng dịch lệch thời gian `C_aux_shifted_control`!
- **AUX-evidence (điều kiện mở biến thể mục tiêu phụ bổ sung, so với `mean(1/RT)` trên `M1a` ở 12 người có ≥10 phút hợp lệ):**
  - `Set1_ratio_theta_alpha_beta`: `median(|ρ|) = 0,1835`, nhưng `median(ρ) = −0,0635` (**4 dương / 8 âm**, trái chiều cá nhân); sau loại mức nền phiên `median(ρ_demeaned) = +0,0780`.
  - `Set2_burstiness_theta_alpha`: `median(|ρ|) = 0,2560`, `median(ρ) = +0,1248` (**7 dương / 5 âm**); sau loại mức nền phiên `median(ρ_demeaned) = +0,0213`.
  - `Set3_eog_sem_power`: `median(|ρ|) = 0,4974`, `median(ρ) = −0,1920` (**5 dương / 7 âm**); sau loại mức nền phiên `median(ρ_demeaned) = −0,1747`.
  - Do mỗi phiên chỉ có tối đa 9 phút kèm xu hướng mệt mỏi theo thời gian, phép kiểm hoán vị khối giữ phụ thuộc thời gian không đủ tin cậy (`p = undefined`) → theo mục 5/P3.3, **KHÔNG mở biến thể mục tiêu phụ dò tìm thêm**, giữ chặt **AUX-core** cố định.
