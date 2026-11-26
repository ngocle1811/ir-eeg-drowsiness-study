# Báo cáo Pha P2 — Đối chứng chỉ camera (toàn khuôn mặt & chuỗi thời gian)

**Nhánh:** `exp/v2-p0-p2-fullface-camera` · **Phạm vi:** 13 người phát triển DROZY (2–14); Người 1 bị chặn cứng tại bộ nạp.
**Kiểm thử bắt buộc đã đạt trước đánh giá:**
- Bất biến dự đoán 1 mẫu so với cả lô (`FullfaceTCNGRU` dùng `LayerNorm`, không dùng `BatchNorm` tắt running stats): sai khác tối đa `0,00e+00`.
- Kiểm thử nhân quả theo thời gian (thay toàn bộ khung `≥ t` bằng nhiễu cực lớn): sai khác đặc trưng ở `< t` tối đa `0,00e+00`.

## 1. Kết quả trước mắt ở bài toán chính (`M1a-assess`, Mode 0, `N = 244` phút đồng bộ, `45` dương = 18,4%)

| Mô hình chỉ camera | `pooled_AUC` (chính) | Theo 3 seed `[11, 29, 47]` | `person_BA` | `person_FPR` | `person_Brier` | `AUC` mắt mở (`N=115`) | `ΔAUC vs A0` [95% CI 5000 boot] |
|---|---:|---|---:|---:|---:|---:|---|
| `A_prior` (tỷ lệ lớp học) | `0,1170` | xác định | `0,5000` | `0,0%` | `0,1753` | `0,1256` | — |
| `A_pure_quality_only` (chỉ độ phủ/thiếu) | `0,5121` | xác định | `0,4846` | `44,7%` | `0,2759` | `0,5532` | Loại trừ đường tắt chất lượng |
| `A0_run01_eye` (20 đặc trưng mắt cũ) | `0,7242` | xác định | `0,7055` | `21,4%` | `0,1855` | `0,5562` | Mốc đối chứng mắt |
| `A1_eye_kin_lr` (mắt + AVR + vận tốc) | `0,6965` | xác định | `0,5804` | `20,2%` | `0,1925` | `0,5213` | `−0,0277` `[−0,1236, +0,0666]` |
| `A2_fullface_late_fusion` (3 luồng OOF) | `0,6521` | xác định | `0,5316` | `11,2%` | `0,2231` | `0,5289` | `−0,0720` `[−0,1821, +0,0698]` |
| `A2_late_fusion + pupil64` (4 luồng) | `0,6122` | xác định | `0,5385` | `4,8%` | `0,2051` | `0,5147` | Giảm khi thêm đồng tử |
| `A3_fullface_hgb` (cây nông) | `0,7238` | `[0,7238, 0,7238, 0,7238]` | `0,6447` | `28,6%` | `0,1616` | `0,6246` | `−0,0003` `[−0,0921, +0,1143]` |
| **`A_net` (`A4_fullface_tcn_gru` 24 kênh)** | **`0,8186`** | **`[0,8620, 0,7696, 0,8243]`** | `0,6524` | **`19,9%`** | **`0,1316`** | **`0,7261`** | **`+0,0945` `[+0,0220, +0,2117]`** (cận dưới > 0) |
| `A4_tcn_gru + pupil64` (28 kênh) | `0,7796` | `[0,7500, 0,7837, 0,8052]` | `0,6393` | `18,8%` | `0,1482` | `0,6621` | `+0,0555` `[−0,0304, +0,1841]` |
| **`A_best` (chọn nội bộ từng lượt ngoài)** | **`0,8213`** | **`[0,8624, 0,7685, 0,8331]`** | `0,6700` | `23,1%` | **`0,1254`** | **`0,7408`** | **`+0,0972` `[+0,0252, +0,2154]`** (cận dưới > 0) |

- **Diễn giải trung thực:**
  1. `A_net` (mạng chuỗi toàn khuôn mặt 24 kênh, không dùng đồng tử) và quy trình chọn nội bộ `A_best` (chọn `A_net` ở `11/13` lượt, `A2` ở lượt Người 5, `A0` ở lượt Người 8) đều tăng mạnh `pooled_AUC` thêm **`+0,0945` đến `+0,0972`** so với chỉ dùng mắt `A0_run01_eye`, với cận dưới khoảng tin cậy 95% bootstrap theo người `> 0` (`+0,0220` và `+0,0252`, `0%` lượt bootstrap bị loại), đồng thời giảm sai số xác suất `person_Brier` từ `0,1855` xuống `0,1254–0,1316`.
  2. Trên tập con **mắt mở** (`last5_closed = 0`, 115 phút, 21 dương), `A_net` đạt `AUC = 0,7261` và `A_best = 0,7408` so với `0,5562` của riêng mắt `A0`, cho thấy chuỗi miệng/đầu/động học mí giúp phát hiện trạng thái chậm ngay cả khi mắt chưa nhắm trong 5 giây cuối.
  3. **Giới hạn đánh đổi:** `person_BA` của `A_net` (`0,6524`) và `A_best` (`0,6700`) trên 244 phút vẫn thấp hơn `A0_run01_eye` (`0,7055`, CI chứa 0) do chọn ngưỡng cắt trên dự đoán mạng nơ-ron còn bảo thủ; riêng trên tập chỉ camera rộng hơn (33 phiên, `273` phút, `64` dương), `A_net`/`A_best` vượt `A0` ở cả ba chỉ số (`AUC 0,8538` vs `0,7443`, `person_BA 0,6816` vs `0,6668`, `person_Brier 0,1215` vs `0,1776`, mắt mở `AUC 0,7832`).
  4. **Nhánh Đồng tử 64×64:** Thêm 4 kênh đồng tử làm giảm `AUC` ở cả `A2` (`0,6521 → 0,6122`) lẫn `A4` (`0,8186 → 0,7796`), phù hợp với kết quả P1 rằng đồng tử ước lượng từ ảnh IR tương quan yếu với EOG-SEM. Vì vậy 24 kênh cốt lõi (không đồng tử) là cấu hình chính chuyển sang P3–P4.

## 2. So sánh Mode 0 vs Mode 1 (cùng 244 phút `M1a-assess`), mất 30% camera và các bài phụ

1. **Mode 1 (trừ trung vị `[0, 60)` của chính phiên đó, đóng băng sau giây 60):**
   - Với các mô hình tuyến tính (`A1`: `0,6965 → 0,7489`, `A2`: `0,6521 → 0,7509`), trừ mốc đầu phiên có xu hướng tăng điểm (nhưng CI 95% vẫn chứa 0).
   - Với mạng chuỗi `A_net`, Mode 1 làm **giảm `pooled_AUC`** từ `0,8186` xuống `0,7061` (`ΔAUC = −0,1126`, CI `[−0,2044, −0,0292]`), dù `within_person_AUC` (trên 8 người đủ 2 lớp) đạt `0,7517`. Nguyên nhân vật lý: ở DROZY nhiều phiên buồn ngủ đã mệt sẵn ngay từ phút đầu `[0, 60)` (không phải mốc tỉnh táo), nên trừ `[0, 60)` xóa mất mức nền tuyệt đối giữa phiên tỉnh và phiên buồn ngủ.
2. **Thử mất 30% khung camera theo thời gian (bỏ khối liên tục 3 giây trong mỗi 10 giây, 3 seed hỏng `[101, 202, 303]`):**
   - Độ phủ trung bình giảm còn `~68%`: ở ngưỡng sạch chặt `≥ 80%`, tỷ lệ từ chối là `100%` (`0/244` phút); ở ngưỡng vận hành suy giảm `≥ 50%`, tỷ lệ phục vụ `100%` (`244/244` phút) và `A_net` giữ được `pooled_AUC = 0,8040` (`person_BA = 0,6201`), trong khi `A0_run01_eye` giảm còn `AUC = 0,6549` và tụt `person_BA = 0,5000` (recall 0% do nhạy cảm với biến độ phủ).
3. **Các bài phụ (không dùng thay thế bài chính):**
   - **`M1a-forecast` (`N = 251`, Mode 0, dùng 30s trước dự báo phút kế tiếp):** `A_net` đạt `AUC = 0,7898` (`[0,7948, 0,7798, 0,7947]`), `person_BA = 0,6282`, `Brier = 0,1644` so với `A0` (`AUC = 0,6732`, `pBA = 0,5927`).
   - **`M1b-KSS` (`N = 24` phiên, gộp 18 đoạn 30s):** Mode 0 `A_net` đạt `AUC = 0,7929`, `pBA = 0,8163`, `Brier = 0,1711` (so với `A0` `AUC = 0,8429`, `pBA = 0,6932`); Mode 1 `A_net` đạt `AUC = 0,9262`, `pBA = 0,8854`, `Brier = 0,1118` (lưu ý cỡ mẫu nhỏ chỉ 24 phiên).
   - **`M2a-original` (`N = 2.502` kích thích, Mode 0):** `A0_run01_eye` đạt `AUC = 0,6454`, `pBA = 0,5767` (khớp mốc `run01` ~57,0%); `A_net` đạt `AUC = 0,6489`, `pBA = 0,5549`, `Brier = 0,1857` (so với `0,2140`). Trên `M2a-compare` (`t ≥ 90s`, `N = 2.225`), `A3_fullface_hgb` đạt `AUC = 0,6817` (Mode 0) và `0,6868` (Mode 1).
   - **`M2b-eye/head` (đo kỹ thuật, `NOT_HUMAN_EVALUATED` do thiếu nhãn người duyệt):** 10 phiên tỉnh (`KSS ≤ 3`, 1,67 giờ) có `0,0` cảnh báo nhắm dài ≥ 1,2s/giờ và `0,0` cảnh báo gật đầu/giờ; 9 phiên trung gian (`KSS 4–6`, 1,50 giờ) có `0,67` cảnh báo mắt/giờ và `4,0` gật đầu/giờ; 14 phiên buồn ngủ (`KSS ≥ 7`, 2,33 giờ) có `27,43` cảnh báo mắt/giờ và `6,43` gật đầu/giờ.
