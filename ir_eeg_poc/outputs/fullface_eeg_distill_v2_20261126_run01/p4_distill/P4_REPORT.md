# Báo cáo Pha P4 — Trò chỉ camera (`C_aux`, `C_full_kd`, đối chứng dịch lệch thời gian & kiểm tra chạy độc lập)

**Nhánh:** `exp/v2-p4-crossmodal-distill` (tách từ `v2-p3-teacher-evaluated` / `ac03279`) · **Phạm vi:** 13 người phát triển DROZY (2–14), bài chính `M1a-assess` Mode 0 (`N = 244` phút đồng bộ, 45 dương); Người 1 bị chặn cứng.
**Nguyên tắc công bằng:** Toàn bộ nhánh Trò dùng **chính xác cùng kiến trúc `A_net`** (`FullfaceTCNGRU`, 24 kênh toàn khuôn mặt cốt lõi), cùng đầu vào, cùng 13 lượt ngoài × 3 lượt nội bộ, cùng 3 seed `[11, 29, 47]`, cùng 2 cấu hình chọn nội bộ (`cfg0`, `cfg1`) và cùng phần mất mát chính (`BCE + 0,25 × MSE(1/RT)`). Mọi trọng số hướng dẫn phụ (`lambda_aux = 0,25`, `lambda_kd = 0,25`, nhiệt độ `1,0`) khóa trước khi chạy.

## 1. Bảng so sánh Trò chỉ camera `C` so với `A_net` và `A_best` (`M1a-assess`, Mode 0, `N = 244` phút)

| Nhánh / Mô hình chỉ camera | Họ hướng dẫn huấn luyện | `pooled_AUC` (mean 3 seed) | Theo 3 seed `[11, 29, 47]` | `person_BA` | `person_FPR` | `person_Brier` | `AUC` mắt mở (`N=115`) | `ΔAUC vs A_net` [95% CI 5000 boot] | `ΔBA vs A_net` | Cổng P4 |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|
| *`A_net` (P2, đối chứng cùng kiến trúc)* | *Không hướng dẫn phụ* | *`0,8186`* | *`[0,8620, 0,7696, 0,8243]`* | *`0,6524`* | *`19,9%`* | *`0,1316`* | *`0,7261`* | *Mốc so trực tiếp* | *—* | *—* |
| *`A_best` (P2, quy trình chọn nội bộ)* | *Không hướng dẫn phụ* | *`0,8213`* | *`[0,8624, 0,7685, 0,8331]`* | *`0,6700`* | *`23,1%`* | *`0,1254`* | *`0,7408`* | *Mốc bàn giao* | *—* | *—* |
| `C_aux_eeg` (AUX-core EEG) | EEG-only (3 mục tiêu) | `0,8112` | `[0,8457, 0,7907, 0,7973]` | `0,6483` | `17,0%` | `0,1340` | `0,7102` | `−0,0074` `[−0,0293, +0,0165]` | `−0,0042` | **KHÔNG ĐẠT** |
| `C_full_kd_eeg` (KD bật 1/13 lượt: P8) | EEG-only (AUX + KD có ĐK) | `0,8107` | `[0,8448, 0,7901, 0,7973]` | `0,6503` | `16,6%` | `0,1341` | `0,7097` | `−0,0079` `[−0,0308, +0,0162]` | `−0,0022` | **KHÔNG ĐẠT** |
| **`C_selected_eeg`** (chọn nội bộ họ chính) | **EEG-only (chọn nội bộ)** | **`0,8107`** | `[0,8448, 0,7901, 0,7973]` | `0,6503` | `16,6%` | `0,1341` | `0,7097` | `−0,0079` `[−0,0308, +0,0162]` | `−0,0022` | **KHÔNG ĐẠT** |
| `C_aux_psg` (AUX-core EEG+EOG) | EEG+EOG (4 mục tiêu) | `0,8161` | `[0,8524, 0,8029, 0,7931]` | `0,6524` | `17,4%` | `0,1324` | `0,7258` | `−0,0025` `[−0,0382, +0,0221]` | `−0,0001` | **KHÔNG ĐẠT** |
| `C_full_kd_psg` (KD bật 1/13 lượt: P8) | EEG+EOG (AUX + KD có ĐK) | `0,8157` | `[0,8524, 0,8019, 0,7927]` | `0,6565` | `17,4%` | `0,1324` | `0,7261` | `−0,0030` `[−0,0391, +0,0221]` | `+0,0041` | **KHÔNG ĐẠT** |
| **`C_selected_psg`** (chọn nội bộ họ phụ) | **EEG+EOG (chọn nội bộ)** | **`0,8157`** | `[0,8524, 0,8019, 0,7927]` | `0,6565` | `17,4%` | `0,1324` | `0,7261` | `−0,0030` `[−0,0391, +0,0221]` | `+0,0041` | **KHÔNG ĐẠT** |
| `C_aux_shifted_ctrl` (đối chứng cơ chế) | EEG dịch vòng lệch 4–5 phút | `0,8165` | `[0,8503, 0,7904, 0,8088]` | `0,6350` | `15,9%` | `0,1320` | `0,7190` | `−0,0021` `[−0,0337, +0,0227]` | `−0,0175` | Đối chứng |

### Chế độ phụ Mode 1 (trừ mốc `[0, 60)` — báo tách biệt, không đổi kết luận cổng chính)
- `A_net` Mode 1: `AUC = 0,7061`, `person_BA = 0,6420`, `Brier = 0,1572`.
- `m1_C_aux_eeg`: `AUC = 0,7314` (`ΔAUC = +0,0253`, 95% CI `[−0,0025, +0,0464]`, `ΔBA = +0,0114`, `Brier = 0,1513`) — **KHÔNG ĐẠT** cổng P4 (chưa đủ `ΔBA ≥ 0,020` và CI chạm 0).
- `m1_C_aux_psg`: `AUC = 0,7415` (`ΔAUC = +0,0354`, 95% CI `[−0,0053, +0,0675]`, `ΔBA = −0,0148`, `Brier = 0,1497`) — **KHÔNG ĐẠT** cổng P4.
- **Nhận xét cơ chế:** Ở Mode 1 (khi camera mất thông tin mức nền tuyệt đối do trừ `[0, 60)`), đầu phụ sinh lý giúp bù lại `+0,025` đến `+0,035` AUC; nhưng ở **Mode 0** (chính, khi `A_net` đã khai thác tốt chuỗi toàn khuôn mặt đạt `0,8186`), giám sát phụ sinh lý không giúp tăng thêm điểm (`ΔAUC = −0,0025` đến `−0,0079`), và đối chứng dịch lệch thời gian (`C_aux_shifted_ctrl = 0,8165`) cũng cho kết quả tương đương `C_aux_eeg` (`0,8112`).

## 2. Kết luận hai câu hỏi tách biệt và kiểm tra chạy độc lập chỉ camera

1. **Câu hỏi 1 — Hướng dẫn sinh lý (AUX-core / KD có điều kiện) có giúp cùng kiến trúc `A_net` ở Mode 0 không?**
   - **KHÔNG (kết quả âm hợp lệ).** Cả họ chính `EEG-only` lẫn họ phụ `EEG+EOG` đều không vượt Cổng P4 (`ΔAUC` âm nhẹ `−0,003` đến `−0,008`, khoảng tin cậy 95% chứa 0). Nhánh căn chỉnh tầng ẩn (`h_teacher`) được **hoãn** đúng quy tắc mục 5/P4 vì KD cơ bản chỉ bật ở 1/13 lượt.
2. **Câu hỏi 2 — Ứng viên chỉ camera nào được chọn để khóa bàn giao?**
   - Theo nguyên tắc không chọn `C` chỉ vì có EEG dạy khi mô hình chỉ camera thuần tốt hơn, mô hình chỉ camera **`A_net` (`A4_fullface_tcn_gru` 24 kênh, Mode 0)** tiếp tục là ứng viên bàn giao tốt nhất từ phát triển nội bộ (`AUC = 0,8186` trên tập giao 244 phút; `0,8538` trên tập camera rộng 273 phút; chọn thắng ở 11/13 lượt của `A_best` trên tập giao và 13/13 lượt trên tập rộng).
3. **Kiểm tra chạy độc lập chỉ camera (`standalone_camera_only_reload_verify`):** **ĐẠT TUYỆT ĐỐI.**
   - Đã bỏ hoàn toàn đầu phụ `head_aux` (`aux_weights_present = False`, `max_aux_head_strip_diff = 0,00e+00`), nạp lại checkpoint chỉ camera mà không truy cập bất kỳ tệp EDF/EEG/EOG hay nhãn nào.
   - Sai khác trên 5 mẫu tham chiếu = `0,0`, trên toàn bộ 1 phiên liên tục (`2-1`, 9 phút) = `0,0`, bất biến 1 mẫu so với cả lô = `7,45×10⁻⁹`, chịu được khung thiếu/NaN toàn phần (trả xác suất hữu hạn trong `[0, 1]`).
