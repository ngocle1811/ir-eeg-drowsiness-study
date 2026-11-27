# Nhật ký quyết định — Nhánh `exp/v2-p0-p2-fullface-camera`

- **Nhánh nguồn:** `codex/plan-v2-1` (commit `5128823850733b6c0a205573135c67cbaaae783d`, tách từ `main` tại `36c08b13ea7cf1708413b591171f8db807a0d2b5`).
- **Thư mục đầu ra cục bộ:** `D:/test_cam/ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/`.
- **Giả thuyết nhánh P0–P2:** Đặc trưng toàn khuôn mặt (mắt + động học mí AVR + miệng MAR/diện tích + tư thế đầu/lông mày + đồng tử nếu hữu ích nội bộ) và mạng chuỗi thời gian (`A4_fullface_tcn_gru`) có thể cải thiện dự đoán trạng thái chậm phản ứng cấp phút (`M1a-assess`, Mode 0) so với chỉ dùng mắt đơn thuần.
- **Công bố minh bạch về dữ liệu & lịch sử:**
  - Người 1 bị chặn cứng tại bộ nạp (`p0_data_guard.py`) trong toàn bộ P0–P5; đồng thời công bố rõ Người 1 đã từng được đánh giá ở `run01` và các vòng KSS trước đó.
  - Các số chẩn đoán trong mục 6.2 không có mã/đầu ra lưu trên đĩa được gắn nhãn `unverified_diagnostic_hypothesis` trong `evidence_registry.csv` (trừ `4.1 ms` xác minh là thời gian riêng PFLD `cv2.dnn`, không phải toàn bộ pipeline).
- **Quy mô thực tế tính lại ở P0 (13 người phát triển 2–14):**
  - **Bài chính `M1a-assess` (Mode 0, phút `[60,120)…[540,600)`, nhãn nghiêm ngặt cả kích thích và phản ứng trong phút, ≥3 phản ứng, `mean RT ≥ 450 ms`):**
    - Tập giao đồng bộ Camera–EEG (`29` phiên): **`244` phút** (`199` âm, **`45` dương = 18.4%**), **`8/13` người** có đủ 2 lớp (những người chỉ có 1 lớp không gán AUC = 0,5 mà ghi không xác định; AUC gộp OOF vẫn hợp lệ).
    - Tập chỉ camera rộng (`33` phiên): **`273` phút** (`64` dương).
    - Độ nhạy biên phút: có `14` kích thích xuất hiện trong phút nhưng phản ứng kết thúc sau biên phút (trung vị RT = `0.4145 s`, có `2` phản ứng ≥ 500 ms), làm đổi nhãn ở `0` phút so với quy tắc `stim_in_minute` (sẽ báo cáo song song độ nhạy).
    - Tập con mắt mở (`last5_closed = 0`, độ phủ 5s cuối ≥ 80%): `115` phút (`21` dương) ở `M1a-assess`; `1323` kích thích (`149` dương) ở `M2a-PVT`.
  - **Bài phụ `M1a-forecast` (tập giao Mode 0):** `251` phút (`49` dương).
  - **Bài phụ `M1b-KSS` (bỏ KSS=6, 18 đoạn 30s trong `[60,600)`, ≥80% hợp lệ):** `24` phiên đồng bộ (`14` lớp 0 vs `10` lớp 1).
  - **Bài phụ `M2a-PVT`:** `M2a-original` (Mode 0, t ≥ 30s) = `2502` mẫu (`341` dương, khớp tái lập `run01` `A3 person_BA = 0.5698`, `AUC = 0.6454`); `M2a-mode-compare` (Mode 1, t ≥ 90s) = `2225` mẫu (`309` dương).
  - **Bài phụ `M2b-eye/head`:** Thiếu nhãn duyệt người thật (`65/65` dòng `PENDING_HUMAN_REVIEW`); chỉ báo cáo đo kỹ thuật và ghi rõ chưa đánh giá theo nhãn người.
- **Khóa phép chia `split_manifest_v2.json`:** Giữ nguyên 13 lượt ngoài từ `run01`. Chính sách chia nội bộ: `reused_run01_inner_folds_verified_2class_for_M1a_assess` (số mẫu dương nhỏ nhất ở lượt chọn nội bộ = `10`, ở lượt mục tiêu Teacher OOF = `6`).
- **Ngân sách CPU đo thực tế (`run_budget_v2.json`):**
  - Toàn pipeline P1 đo thực trên 12 luồng song song: `66.44 fps` (~`73.15 phút` cho 33 phiên uniform 15 Hz); một luồng đơn là `30.21 ms/khung` (so với `4.1 ms` chỉ riêng PFLD).
  - 1 lượt học `A_net` (30 epoch, M1a) = `3.448 s`; 1 lượt `B2_eegnet_gru_30s` (25 epoch, M1a) = `9.141 s`.
  - Tổng dự kiến toàn bộ P1–P6 (kể cả P5 dữ liệu sẵn có trên đĩa): ~`305.9 phút` (`5.1 giờ` tường máy).
- **Trạng thái P0:** **ĐẠT** — đủ điều kiện đi tiếp sang P1 (hợp đồng chạy được, chống rò rỉ đạt, bài chính có đủ 2 lớp trên mọi lượt học/chọn nội bộ).

---

## Cập nhật P1 — Trích xuất 4 luồng toàn khuôn mặt & kiểm tra chất lượng

- **Đầu ra cục bộ (gitignored):** 33 tệp `p1_fullface/traces/{key}.npz` (291.457 khung @ uniform 15 Hz, người 2–14; tuyệt đối không có Người 1) và 22 ảnh kiểm duyệt cục bộ trong `p1_fullface/human_review_pack/`.
- **Khớp luồng mắt legacy với `run01`:** `max_abs_diff_p_closed_pair = 0.0`, `max_abs_diff_ear_pair = 0.0` (ĐẠT `< 1e-6`).
- **Sửa lỗi kỹ thuật `solvePnP` (lưu vết minh bạch):** Lần trích đầu tiên dùng dấu `-Z` trong mô hình 3D 6 điểm (ngược quy ước trục `+Z` vào cảnh của OpenCV), dẫn tới `pnp_ok ≈ 0%`. Đã sửa thành `+Z` với `SOLVEPNP_EPNP + SOLVEPNP_ITERATIVE` trong `p1_extract_fullface_ir.py` và tính lại trực tiếp từ 68 điểm mốc đã lưu (`p1_recompute_pnp_from_landmarks.py`), đạt `pnp_ok = 99,81%` (sai số chiếu lại trung vị ~2,6–4,0 pixel).
- **Độ phủ kỹ thuật 4 luồng:** mắt `99,809%`, miệng trong khung `99,809%`, `solvePnP` `99,809%`, đồng tử khi mắt mở `100,0%` (32×32 và 64×64 ảnh nguồn). Đây là chẩn đoán kỹ thuật, không thay thế nhãn duyệt người thật (`p1_human_qc_audit.csv` đang ở trạng thái `PENDING_HUMAN_REVIEW`).
- **Đối chiếu đồng thuận với `DROZY annotations-auto` (không phải chuẩn tuyệt đối):** `roll r = 0,9571` (`MAE = 0,97°`), `pitch_proxy r = 0,9505`, `yaw_proxy r = 0,9181`, `ear_pair r = 0,7895` (`MAE = 0,059`), `mar_outer r = 0,6184` (`MAE = 0,033`, thấp hơn mức tham khảo 0,75 — cần lưu ý giới hạn khi diễn giải nhánh miệng).
- **Tương quan nội bộ đồng tử với EOG dải 0,3–1,5 Hz (13 lượt học 12 người, không nhìn người ngoài):** trung bình `Spearman ρ = 0,0877` (crop 32×32) và `0,0987` (crop 64×64 nguồn) — tương quan rất yếu; giữ biến thể phụ 64×64 khóa sẵn để so sánh nội bộ ở P2.
- **Trạng thái P1:** **ĐẠT** — đủ điều kiện sang P2.

---

## Cập nhật P2 — Đối chứng chỉ camera (hoàn tất nhánh `exp/v2-p0-p2-fullface-camera`)

- **Kiểm thử bất biến & nhân quả:** `FullfaceTCNGRU` single-vs-batch `max_diff = 0.00e+00`; cắt tương lai tại `t = 180s` `max_diff = 0.00e+00`.
- **Kết quả chính `M1a-assess` Mode 0 (tập giao `N = 244` phút, 45 dương):**
  - `A_pure_quality_only`: `AUC = 0,5121`, `person_BA = 0,4846` (không có đường tắt chất lượng).
  - `A0_run01_eye`: `AUC = 0,7242`, `person_BA = 0,7055`, `Brier = 0,1855`, mắt mở `AUC = 0,5562`.
  - **`A_net` (24 kênh cốt lõi, 3 seed `[11, 29, 47]`):** `AUC = 0,8186` (`[0,8620, 0,7696, 0,8243]`), `ΔAUC vs A0 = +0,0945` (95% CI `[+0,0220, +0,2117]`, cận dưới > 0), `person_BA = 0,6524`, `FPR = 19,9%`, `Brier = 0,1316`, mắt mở `AUC = 0,7261`.
  - **`A_best` (chọn nội bộ từng lượt ngoài):** `AUC = 0,8213` (`ΔAUC = +0,0972`, 95% CI `[+0,0252, +0,2154]`), `person_BA = 0,6700`, `Brier = 0,1254`, mắt mở `AUC = 0,7408`.
  - Thêm đồng tử 64×64 làm giảm điểm (`A4`: `0,8186 → 0,7796`), nên khóa 24 kênh cốt lõi cho P3–P4.
  - Trên tập camera rộng (`33` phiên, `273` phút): `A_net`/`A_best` đạt `AUC = 0,8538`, `person_BA = 0,6816`, `Brier = 0,1215`.
- **Mode 1 vs Mode 0:** Mode 1 làm giảm `A_net` trên `M1a` (`0,8186 → 0,7061`, CI âm) vì `[0, 60)` ở phiên buồn ngủ đã mang trạng thái mệt, trừ mốc xóa mức nền giữa phiên.
- **Mất 30% camera (3 seed `[101, 202, 303]`):** ở ngưỡng sạch `≥ 80%` từ chối `100%`; ở ngưỡng suy giảm `≥ 50%` phục vụ `100%`, `A_net` giữ `AUC = 0,8040` (`pBA = 0,6201`) so với `A0` (`AUC = 0,6549`, `pBA = 0,5000`).
- **M2b:** Chưa có nhãn duyệt người thật (`NOT_HUMAN_EVALUATED`); ghi nhận kỹ thuật `0,0` cảnh báo/giờ ở 10 phiên `KSS ≤ 3` so với `27,43` cảnh báo mắt/giờ ở 14 phiên `KSS ≥ 7`.
- **Trạng thái P0–P2:** **ĐẠT** — gắn tag `v2-p2-camera-baseline` và tách nhánh `exp/v2-p3-eeg-gated-teacher`.

---

## Cập nhật P3 — EEG, EEG+EOG, Thầy ghép có cổng & Hai cổng độc lập (`exp/v2-p3-eeg-gated-teacher`)

- **Nhánh nguồn:** `v2-p2-camera-baseline` (`b253408`).
- **Kiểm thử bắt buộc:** nhân quả bộ lọc EEG/EOG `max_diff = 0.00e+00`; `B2EEGNetGRU30s` single-vs-batch invariance `max_diff = 0.00e+00`.
- **Kết quả chính `M1a-assess` Mode 0 (`N = 244` phút):**
  - `B1_eeg_rich_tab` tăng mạnh từ `0,5914` (no-EA) lên **`0,7549`** với `online-adapt` Streaming EA nhân quả (mắt mở `0,8060`). `B1_psg_full_tab` đạt `0,6711` (no-EA) → **`0,7845`** (`online-adapt` EA, mắt mở `0,8176`). `B1_eog_only_tab` đạt `0,7269`.
  - Mạng sâu `B2_eegnet_gru_30s` trên 244 phút yếu hơn `B1` (`0,549–0,622`, trong đó Cui 3s pretrain + online-EA đạt `0,6068` > scratch online-EA `0,5590`).
  - Thầy ghép có cổng Nested OOF không thắng camera `A_best` (`0,8213`) trên toàn tập: `T_gated_eeg = 0,8181` (`ΔAUC = −0,0032`, 95% CI `[−0,1583, +0,0973]`, `pBA = 0,5625`, mắt mở `0,7761`), `T_gated_psg = 0,7900` (`ΔAUC = −0,0313`), `T_gated_nofz = 0,7059`.
- **Trạng thái hai cổng độc lập:**
  - **Cổng KD (P3.2):** `T_gated_eeg` đạt **`1/13` lượt ngoài** (Người 8), `T_gated_psg` đạt **`1/13` lượt ngoài** (Người 8), `T_gated_nofz` đạt `0/13`. P4 chỉ bật KD ở đúng lượt đạt cổng và fallback `C_aux` ở 12 lượt tắt.
  - **Cổng AUX (P3.3 — độc lập KD):** **AUX-core MỞ** (chạy cố định `C_aux_eeg`, `C_aux_psg`, và `C_aux_shifted_control`); **AUX-evidence KHÔNG mở thêm biến thể dò tìm** (chuỗi phiên ≤ 9 phút có xu hướng thời gian, `p = undefined`, dấu tương quan cá nhân phân tán).
- **Trạng thái P3:** **HOÀN TẤT** — gắn tag `v2-p3-teacher-evaluated` và tách nhánh `exp/v2-p4-crossmodal-distill`.

---

## Cập nhật P4 — Trò chỉ camera & Cổng lợi ích P4 (`exp/v2-p4-crossmodal-distill`)

- **Nhánh nguồn:** `v2-p3-teacher-evaluated` (`ac03279`).
- **Kết quả bài chính `M1a-assess` Mode 0 (`N = 244` phút, 3 seed `[11, 29, 47]`, so trực tiếp `A_net = 0,8186`, `pBA = 0,6524`):**
  - Họ chính `EEG-only`: `C_aux_eeg = 0,8112` (`ΔAUC = −0,0074`, CI `[−0,0293, +0,0165]`), `C_full_kd_eeg` (bật KD ở 1/13 lượt P8) = `0,8107` (`ΔAUC = −0,0079`), `C_selected_eeg = 0,8107` → **KHÔNG ĐẠT Cổng P4**.
  - Họ phụ `EEG+EOG`: `C_aux_psg = 0,8161` (`ΔAUC = −0,0025`, CI `[−0,0382, +0,0221]`), `C_full_kd_psg = 0,8157` (`ΔAUC = −0,0030`) → **KHÔNG ĐẠT Cổng P4**.
  - Đối chứng cơ chế dịch lệch thời gian `C_aux_shifted_ctrl = 0,8165` (tương đương `C_aux_eeg`), củng cố kết luận âm ở Mode 0.
  - Chế độ phụ Mode 1 (không đổi cổng chính): `m1_C_aux_eeg = 0,7314` (`+0,0253` vs `A_net` Mode 1 `0,7061`), `m1_C_aux_psg = 0,7415` (`+0,0354`), đều chưa đạt cổng P4 và thấp xa `A_net` Mode 0.
- **Kiểm tra chạy độc lập chỉ camera:** ĐẠT (`head_aux` đã gỡ sạch, `max_diff = 0,0` trên 5 mẫu tham chiếu và 1 phiên liên tục 9 phút, không đọc EEG/EOG/nhãn).
- **Quyết định:** Giữ kết quả âm trung thực của P4, hoãn căn chỉnh tầng ẩn, giữ ứng viên chỉ camera thuần **`A_net` (24 kênh, Mode 0)** cho khóa cuối P6. Gắn tag `v2-p4-distill-result`.

---

## Cập nhật P5B-1 — Kiểm định MRL Eye 64×64 & UTA-RLDD 5-fold (`exp/v2-p5b1-mrl-uta-camera`)

- **Nhánh nguồn:** `v2-p4-distill-result` (`7dc98bc`). Không tải thêm dữ liệu ngoài.
- **MRL Eye 64×64 (phép chia 26/6/5, công bố 5 người kiểm đã xem ngày 19/11/2026):**
  - `MrlEyeCNN64` (chọn seed 29 trên 6 người chọn): `VAL macro-F1 = 0,9354` (vs `0,7837` của 32×16), `miss_closed = 6,85%` (giảm tương đối `24,6%`, chưa đạt ngưỡng cứng `≥ 30%` nên `VAL gate_pass = False`), `open_fpr` giảm mạnh từ `36,51%` xuống `4,42%`.
  - Kiểm 1 lần trên 5 người `TEST`: `macro-F1 = 0,8999` (vs `0,7245`), `miss_closed = 20,63%` (giảm `40,6%` so với `34,71%`), `open_fpr = 2,22%` (vs `13,35%`).
  - Không thay bộ đọc mắt khóa cho P6; giữ làm ứng viên mở rộng v3 nếu trích lại toàn bộ 33 phiên DROZY.
- **UTA-RLDD 5-fold đặc trưng chớp mắt ngoại tuyến (`8.661` chuỗi kiểm, 3 mức `0/5/10`):**
  - `blink_stats16_lr = 0,4812` → `BlinkGRU16 = 0,5183` (`+0,0371`, giảm bỏ sót 10→0 từ `22,53%` xuống `12,46%`), `BlinkTCNGRU32 = 0,5039` (`+0,0227`, bỏ sót 10→0 `12,55%`), đánh đổi tăng báo nhầm tỉnh 0 từ `20,02%` lên `23,9–26,9%`.
- **Trạng thái P5B-1:** **HOÀN TẤT** — gắn tag `v2-p5b1-multidata`. Nhánh tùy chọn tải video ngoài **P5B-2** chưa tải, chờ xác nhận người dùng.
