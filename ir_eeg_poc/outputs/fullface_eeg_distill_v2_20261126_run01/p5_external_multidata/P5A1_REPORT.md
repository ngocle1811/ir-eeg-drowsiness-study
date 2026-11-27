# Báo cáo Pha P5A-1 — Khảo sát có kiểm soát cấu hình điện cực EEG trên bộ công khai Cui

**Nhánh:** `exp/v2-p5a-eeg-hardware-cui` (tách từ `v2-p3-teacher-evaluated` / `ac03279`) · **Dữ liệu sẵn có trên đĩa (không tải mới):** `unbalanced_dataset.mat` (`2.952` đoạn **3 giây**, 11 người LOPO, 30 kênh, đã lọc & tẩy ICA ngoại tuyến).
**Phạm vi kết luận bắt buộc:** Kết quả dưới đây đo **ảnh hưởng của cấu hình điện cực trên bộ Cui với hai thuật toán 3 giây này (`B1` phổ + `EEGNet 3 giây`)**; **KHÔNG** gọi là trần phần cứng của DROZY và **KHÔNG** suy ra chính xác EEG DROZY sẽ tăng bao nhiêu nếu thêm điện cực chẩm. Không nối 10 hàng Cui thành 30 giây và không chạy Streaming EA nhân quả trên Cui.

## 1. Bảng so sánh 6 cấu hình điện cực (11 người LOPO, 3 seed `[11, 29, 47]` cho `EEGNet 3 giây`)

| Cấu hình kênh | Số kênh | `B1` phổ 3s — `AUC` (`pBA`, `Brier`, số đặc trưng) | `EEGNet 3s` (mean 3 seed) — `AUC` `[s11, s29, s47]` | `EEGNet 3s` `pBA` / `Brier` | Số tham số `EEGNet 3s` |
|---|---:|---|---:|---:|---:|
| `30ch_full` (đủ 30 kênh) | 30 | `0,7463` (`0,6925`, `0,2294`, 240) | `0,7041` `[0,7077, 0,7017, 0,7030]` | `0,6857` / `0,2281` | `1.857` |
| `27ch_no_occipital` (bỏ `O1, Oz, O2`) | 27 | `0,7487` (`0,6803`, `0,2284`, 216) | `0,7368` `[0,7455, 0,7009, 0,7639]` | `0,7028` / `0,2105` | `1.833` |
| `4ch_O1_O2_Fp1_Fp2` | 4 | `0,6089` (`0,6386`, `0,2511`, 32) | `0,6417` `[0,6290, 0,6381, 0,6579]` | `0,6605` / `0,2366` | `1.649` |
| `5ch_drozy` (`Fz, Cz, C3, C4, Pz`) | 5 | `0,6770` (`0,6771`, `0,2378`, 40) | `0,7123` `[0,7234, 0,7011, 0,7123]` | `0,6947` / `0,2239` | `1.657` |
| **`7ch_drozy_plus_O1_O2`** (`+ O1, O2`) | **7** | **`0,7196`** (`0,6792`, `0,2223`, 56) | **`0,7174`** `[0,7159, 0,7166, 0,7197]` | **`0,7063`** / **`0,2222`** | **`1.673`** |
| `7ch_drozy_plus_F3_F4_ctrl` (đối chứng 7ch) | 7 | `0,6461` (`0,6500`, `0,2525`, 56) | `0,7022` `[0,7243, 0,6985, 0,6837]` | `0,6857` / `0,2278` | `1.673` |

## 2. Kiểm chứng so sánh có kiểm soát (5.000 lần bootstrap theo 11 người)

1. **Thêm chẩm `O1/O2` vào 5 kênh DROZY (`7ch_drozy_plus_O1_O2` vs `5ch_drozy`):**
   - `B1` phổ 3s: **`ΔAUC = +0,0426`**, 95% CI **`[+0,0075, +0,0685]`** (cận dưới > 0).
   - `EEGNet 3s`: `ΔAUC = +0,0051` (`[−0,0205, +0,0272]`), `ΔpBA = +0,0116` (`[−0,0246, +0,0492]`) — cùng chiều dương nhưng CI chứa 0.
2. **Tách lợi ích vị trí chẩm khỏi lợi ích tăng số kênh (`7ch_drozy_plus_O1_O2` vs `7ch_drozy_plus_F3_F4_ctrl`, cùng 7 kênh, cùng 56 đặc trưng / 1.673 tham số):**
   - `B1` phổ 3s: **`ΔAUC = +0,0734`**, 95% CI **`[+0,0337, +0,1042]`** (cận dưới > 0!), `ΔpBA = +0,0291`.
   - `EEGNet 3s`: `ΔAUC = +0,0152` (`[−0,0073, +0,0389]`), `ΔpBA = +0,0205` (`[−0,0008, +0,0427]`).
   - Kết quả đối chứng chỉ ra rằng trên bộ Cui với cấu hình ít kênh kiểu DROZY (5 kênh), bổ sung vùng chẩm (`O1/O2`) vượt trội so với bổ sung hai kênh trán (`F3/F4`) cùng số lượng.
3. **Bỏ vùng chẩm khi đã có 30 kênh (`30ch_full` vs `27ch_no_occipital`):**
   - `B1`: `ΔAUC = −0,0025` (`[−0,0301, +0,0210]`); `EEGNet 3s`: `ΔAUC = −0,0326` (`[−0,0668, +0,0069]`). Khi phủ dày 27 kênh (vẫn còn `P3, Pz, P4, T5, T6`), dư thừa không gian khiến việc bỏ `O1/Oz/O2` không làm tụt điểm rõ rệt.
4. **Cấu hình ít kênh `4ch_O1_O2_Fp1_Fp2` vs `5ch_drozy`:**
   - Thấp hơn ở cả hai thuật toán (`B1 ΔAUC = −0,0680`, `EEGNet 3s ΔAUC = −0,0706`), không hỗ trợ ý tưởng thay thế hoàn toàn 5 kênh trung tâm/đỉnh bằng 4 kênh chẩm+trán cực.
