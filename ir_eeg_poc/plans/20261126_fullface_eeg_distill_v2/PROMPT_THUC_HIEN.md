# Kế hoạch thực hiện chi tiết (v2): Hệ thống nhận diện buồn ngủ Chỉ Camera lúc chạy thật, có EEG/PSG dạy lúc huấn luyện (trên PC)

**Ngày lập:** 26/11/2026 · **Đường dẫn chính thức để giao cho agent / đoạn chat khác:** `D:\test_cam\ir_eeg_poc\plans\20261126_fullface_eeg_distill_v2\PROMPT_THUC_HIEN.md` · **Thư mục đầu ra mới:** `D:\test_cam\ir_eeg_poc\outputs\fullface_eeg_distill_v2_20261126_run01\` (nếu đã tồn tại thì tăng `run02`, tuyệt đối không ghi đè).

> **Chỉ dẫn dành cho Agent / đoạn chat thực thi:**
> 1. Làm việc tại `D:\test_cam`, đọc bắt buộc [AGENTS.md](file:///d:/test_cam/AGENTS.md) trước khi viết báo cáo cho người dùng.
> 2. Môi trường Python đã kiểm chứng: `D:\test_cam\ir_eeg_poc\.venv\Scripts\python.exe` (Python `3.12.10`, PyTorch `2.13.0+cpu`, OpenCV `5.0.0`, scikit-learn `1.9.0`, scipy, pyedflib, onnxruntime, av). Chạy hoàn toàn trên **CPU** (chưa ép thu nhỏ lên ESP32-P4).
> 3. **Kỷ luật Git / GitHub bắt buộc:** Tuyệt đối **không chạy thử nghiệm trực tiếp trên `main`**. Trước mỗi quyết định lớn (P0–P2, P3, P4, P5A tùy chọn, P5B tùy chọn, P6), **bắt buộc tạo nhánh (branch) riêng theo Mục 4** và đẩy nhánh lên GitHub sau khi qua bước kiểm tra an toàn `.gitignore` (cấm đẩy dữ liệu thô DROZY/Cui/MRL/UTA, video, ảnh mặt gốc, file > 10 MB).
> 4. **Kỷ luật khoa học tuyệt đối:** Khóa cứng Người 1 trong suốt P0–P5; không rò rỉ dữ liệu tương lai; không dùng `BatchNorm(track_running_stats=False)` xuyên mẫu; tách bạch tuyệt đối `EEG (5 kênh)` với `PSG (EEG + EOG)`; không đổi cổng quyết định sau khi xem điểm; nếu một nhánh không đạt cổng thì ghi nhận trung thực và chuyển nhánh đúng theo kế hoạch.

---

## 1. Bức tranh tổng thể & Mục tiêu trước mắt

### Mục tiêu kép của kế hoạch
1. **Ràng buộc bắt buộc của đề tài:** Khi chạy thực tế (*inference*), mô hình **chỉ nhận dữ liệu từ 1 camera** (không đeo mũ EEG). Tín hiệu **EEG** (và nhánh mở rộng có tách bạch rõ sang **PSG** gồm EEG + điện mắt EOG) chỉ dùng **lúc huấn luyện trên PC** để tạo Thầy đa phương thức (`T`) và truyền tri thức sang Trò chỉ camera (`C`).
2. **Ưu tiên số 1 — Giúp nhánh EEG thực sự cải thiện được Camera:** Khắc phục triệt để 4 nguyên nhân gốc khiến EEG thất bại trong [run01](file:///d:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/FINAL_REPORT.md): (a) lệch nền cá nhân gây mất `10–14 đpt person_BA`, (b) CNN EEG cũ chỉ nhìn 3 giây cuối trên 8/12 người học, (c) ghép xác suất tuyến tính cố định không xét tình huống, và (d) chưng cất xác suất nhị phân yếu vào hồi quy tuyến tính.
3. **Ưu tiên số 2 — "Bảo hiểm" đường nâng hiệu năng khả thi:** Thiết kế song song để **dù ở kịch bản cuối cùng 5 kênh EEG DROZY có thắng hay không thắng được Camera Toàn Khuôn Mặt**, hệ thống cuối cùng vẫn chắc chắn đạt được:
   - Hiệu năng mô hình Chỉ Camera tăng vọt rõ rệt so với mốc `57,0%` của `run01`.
   - Bằng chứng khoa học rõ ràng về **những vùng EEG thật sự vượt Camera** (cảnh báo sớm lúc mắt còn mở, độ bền khi camera bị che khuất 30%, tăng điểm KSS khi ghép song song) và **định lượng chính xác trần phần cứng thiếu kênh chẩm** trên bộ Cui 30 kênh / tùy chọn SEED-VIG 17 kênh.
   - Đường mở rộng dữ liệu (MRL Eye có sẵn + UTA-RLDD / NTHU-DDD) tái sử dụng `100%` trọng số cho cả nhánh Chỉ Camera lẫn nhánh Chưng cất.

### Sơ đồ luồng tổng thể (từ P0 đến P6)

```mermaid
flowchart TD
    M["main (Mốc chuẩn: mã nguồn hiện có + run01 + Plan v2)"] --> B1["Branch 1: exp/v2-p0-p2-fullface-camera (P0–P2: Trích xuất 68 điểm IR thật + Camera Toàn Mặt 4 luồng)"]
    B1 --> B2["Branch 2: exp/v2-p3-eeg-gated-teacher (P3: EEG Burstiness + Streaming EA + EEGNet-GRU 30s + Thầy có cổng T_gated)"]
    B2 --> B3["Branch 3: exp/v2-p4-crossmodal-distill (P4: Truyền tri thức C_aux_eeg, C_aux_psg, C_full_kd -> Chỉ Camera lúc chạy)"]
    B3 --> B4A["Branch 4A (Tùy chọn): exp/v2-p5a-eeg-hardware-seedvig (P5A: Cui 30ch vs 4ch chẩm vs 5ch DROZY + tùy chọn SEED-VIG)"]
    B3 --> B4B["Branch 4B (Tùy chọn): exp/v2-p5b-multidata-camera (P5B-1: MRL 84.898 ảnh IR + UTA 60 người có sẵn; nhánh con P5B-2 nếu tải thêm NTHU-DDD)"]
    B4A --> B5["Branch 5: release/v2-p6-final-lock (P6: Khóa final_lock_v2.json, kiểm 1 lần trên Người 1 & xuất báo cáo)"]
    B4B --> B5
```

### Phát hiện kỹ thuật quan trọng đã xác minh trong mã nguồn hiện có
Trong [s2_bench_and_extract.py](file:///d:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/code/s2_bench_and_extract.py#L134-L147), tệp `pfld.onnx` đang khóa tại `models_locked/` **đã chạy sạch `99,81%` khung ảnh hồng ngoại IR của DROZY (`4,1 ms/khung` bằng `cv2.dnn`) và trả ra ĐỦ 68 ĐIỂM TOÀN KHUÔN MẶT** (viền hàm, lông mày, mũi, 2 mắt, miệng trong/ngoài). Trước đây `run01` đã vứt bỏ 56/68 điểm và chỉ giữ 12 điểm mắt. Nhờ tái sử dụng đúng luồng `YuNet(0,80) → PFLD(68 điểm) → Cắt mắt 32×32`, ta thu được toàn bộ 4 luồng khuôn mặt trực tiếp từ video IR thật mà **không lệ thuộc `annotations-auto`** và **không cần cài thêm thư viện ngoài**.

---

## 2. Giải thích các thuật ngữ chính (cho người mới)

- **Branch (nhánh Git):** Một "bản sao làm việc độc lập" tách ra từ nhánh mốc `main` trong lịch sử Git/GitHub. Mỗi quyết định thử nghiệm lớn nằm trên một nhánh riêng để dễ so sánh, quay lui bất kỳ lúc nào mà không làm hỏng bản chuẩn `main`.
- **Tự hiệu chuẩn nhân quả 60 giây đầu (*Causal 60s Enrollment Calibration* — Mode 1):** Lấy `60 giây` đầu tiên của phiên tỉnh táo ban đầu của mỗi người làm mốc gốc cá nhân (ví dụ: mắt mở tự nhiên `EAR = 0,28`, nền sóng Alpha `2,1`), rồi trừ/chia các đo đạc về sau cho mốc đó. Chính 60 giây làm mốc bị loại khỏi phần tính điểm kiểm tra để bảo đảm 100% công bằng, không nhìn tương lai.
- **Chế độ không hiệu chuẩn (*Zero-Calibration* — Mode 0):** Chỉ dùng các đặc trưng tự triệt tiêu khác biệt cơ địa mà không cần 60 giây đầu phiên.
- **Độ bùng phát sóng EEG (*Burstiness / Spindle Dynamics*):** Đo độ dao động và đỉnh đột biến (`std`, `q90 − q50`, `max − median`) của sóng Alpha/Theta qua 10 đoạn 3 giây liên tiếp để bắt các đợt *Alpha spindles* và *Theta bursts*, tự khử lệch độ dày hộp sọ giữa các người.
- **Căn chỉnh Euclid trực tuyến (*Causal Streaming Euclidean Alignment — Streaming EA*):** Tích lũy dần ma trận hiệp phương sai sóng não $\bar{R}_t$ từ quá khứ đến hiện tại `t` và chuẩn hóa bằng $\bar{R}_t^{-1/2} X_t$ mà **không nhìn tương lai** (khắc phục lỗi `BatchNorm(track_running_stats=False)` xuyên mẫu của bài Cui 2022).
- **Tỷ số Biên độ / Vận tốc chớp mắt (*AVR — Amplitude-Velocity Ratio*):** Biên độ đóng/mở mí chia cho vận tốc đỉnh. Đơn vị là *giây*, tự triệt tiêu kích thước mắt to/nhỏ của từng người; khi buồn ngủ mí di chuyển chậm nên `AVR` tăng lên.
- **Chuyển động đảo mắt chậm (*SEMs — Slow Eye Movements*):** Nhãn cầu đảo chậm `0,3–1,5 Hz` khi não bắt đầu lơ mơ ngay cả lúc mắt chưa nhắm.
- **Ghép có cổng theo tình huống (*Regime / Uncertainty-Gated Fusion*):** Bộ trộn tự động điều chỉnh trọng số giữa Camera và EEG theo độ rõ của camera và trạng thái mắt (nhắm vs mở).
- **Giám sát phụ đa nhiệm (*Auxiliary Multi-Task Supervision* — LUPI):** Khi huấn luyện, mạng Camera có thêm "đầu phụ" dự đoán chữ ký sinh lý liên tục từ EEG/PSG (chuẩn hóa theo từng người học) để ép tầng ẩn học vi biểu cảm mệt mỏi; khi chạy thật, **xóa hoàn toàn đầu phụ**, chỉ dùng 1 camera.
- **Tốc độ phản ứng nghịch đảo (`1/RT`):** Nghịch đảo thời gian bấm chuột (*lần/giây*), là thước đo độ tỉnh táo nhạy nhất trong bài PVT theo Basner & Dinges (2011).
- **Chưng cất lồng nhau ngoài mẫu (*Nested Out-Of-Fold — Nested OOF*):** Khi giữ Người `X` để chấm ngoài, gợi ý Thầy dành cho Người `Y` trong tập học luôn do bản Thầy **chưa từng thấy cả `X` lẫn `Y`** tạo ra.

---

## 3. Hợp đồng mục tiêu, chỉ số và quy tắc chống rò rỉ (P0 — Khóa trước khi học)

### 3.1. Kỷ luật khoa học bắt buộc
1. **Không sửa tệp gốc / kết quả lịch sử `run01`.**
2. **Khóa cứng Người 1 trong suốt P0–P5** (`assert subj != 1` trong mọi script). Giữ nguyên phép chia người [split_manifest.json](file:///d:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/split_manifest.json) trên 13 người phát triển (Người 2–14). Người 1 chỉ mở đúng 1 lần ở P6 sau khi khóa `final_lock_v2.json`.
3. **Tách bạch nguồn Thầy:** Báo cáo riêng **`EEG-only` (5 kênh `Fz, Cz, C3, C4, Pz`)** với **`PSG-full` (5 kênh EEG + `EOG-V` + `EOG-H`)**; không bao giờ gọi PSG là EEG thuần.
4. **Báo cáo song song 2 chế độ:** **Mode 0 (Zero-Cal)** và **Mode 1 (60s-Cal)** ở mọi bảng kết quả chính.
5. **Đa hạt giống:** Mọi mạng nơ-ron chạy đủ **3 seeds cố định `[11, 29, 47]`**, báo cáo trung bình và từng seed, không chọn 1 seed đẹp nhất.

### 3.2. Bộ 4 bài toán đánh giá chuẩn (khóa trước)

| Mã bài toán | Đơn vị & Định nghĩa nhãn | Quy mô trên 13 người đồng bộ | Vai trò | Thước đo chính |
|---|---|---:|---|---|
| **M1a (Chính — Xu hướng 1 phút)** | **Khối 1 phút không chồng lấn** (`phút 1..9`): (i) nhị phân `mean RT ≥ 450 ms` (báo kèm `≥ 500 ms` đối chiếu Massoz 2016); (ii) hồi quy tốc độ **`mean 1/RT`** | `253` khối 1 phút (`50` mẫu `≥ 450 ms` = `19,8%`; `29` mẫu `≥ 500 ms` = `11,5%`) | Khử nhiễu bấm chuột ngẫu nhiên, giữ nhãn khách quan chuẩn Massoz (2016, 2018) & Basner (2011) | `ROC-AUC`, `Balanced Accuracy (BA)`, `Brier`; `Pearson r`, `within-person Spearman ρ` cho `1/RT` |
| **M1b (Chính — Mức buồn ngủ KSS)** | **Cấp phiên 10 phút:** `KSS 1–5` (tỉnh) vs `KSS 7–9` (buồn ngủ — chuẩn Euro NCAP `KSS ≥ 7`), bỏ `KSS = 6` | `26` phiên đồng bộ (`15` tỉnh, `11` buồn ngủ) | Chuẩn Euro NCAP; **1 phiên = 1 đơn vị chấm** (không nhân bản thành nghìn cửa sổ) | `LOPO ROC-AUC`, `BA`, `Accuracy`, `Brier` + `Bootstrap 95% CI` theo người |
| **M2a (Đối chiếu `run01` & Cảnh báo sớm)** | **Kích thích đơn `PVT lapse ≥ 500 ms`**, lịch sử `[t−30s, t)`, bắt buộc tách 3 góc nhìn: **(1) Toàn bộ**, **(2) Nhóm Mắt Mở (`last5_closed = 0`)**, **(3) Che khuất 30% camera** | `2.502` mẫu (`341` dương = `13,6%`); `1.346` mẫu mắt mở (`158` dương) | So công bằng 1-đối-1 với mốc `57,0%` của `run01` và chứng minh vùng bổ trợ thật của EEG | `person_BA`, `within_person_AUC`, `pooled_AUC`, `person_Rec`, `person_FPR`, `Brier` |
| **M2b (Tầng phản xạ nhanh 1–5s)** | **Ngủ gật ngắn (*Microsleep*: nhắm liên tục `≥ 1,2 s`)** + gật đầu mạnh trên video liên tục | `33` phiên phát triển (~5,5 giờ) + gói 24 đoạn S2 của `run01` | Đo độ trễ phản ứng khẩn cấp `< 1,5 s` và **số đợt báo nhầm / giờ** ở phiên tỉnh `KSS ≤ 3` | Số đợt báo nhầm / giờ trên phiên `KSS ≤ 3`, độ trễ phát hiện đợt nhắm dài |

---

## 4. Chiến lược quản lý nhánh Git / GitHub theo từng quyết định lớn (BẮT BUỘC)

### 4.1. Nguyên tắc bất biến
- **Kho Git đặt tại gốc `D:\test_cam`**, đẩy lên tài khoản GitHub của người dùng (`ngocle1811` / `ngocminhtrue@gmail.com`, **khuyến nghị đặt kho là `Private`** để bảo vệ đề tài và dữ liệu trung gian).
- **Nhánh `main` chỉ giữ mốc chuẩn sạch:** Toàn bộ hiện trạng trước khi chạy v2 (mã nguồn, báo cáo, `plans/`, kết quả nhẹ của `run01` và tệp `PROMPT_THUC_HIEN.md` này) được commit làm mốc gốc trên `main`. **Cấm tuyệt đối chạy thử nghiệm trực tiếp trên `main`.**
- **Mỗi quyết định lớn — đặc biệt là mọi nhánh tùy chọn (tải dữ liệu mới, đổi kiến trúc lớn, đổi nguồn học trước, khóa cuối) — PHẢI tạo 1 branch riêng TRƯỚC KHI chạy**, ghi 1 tệp ngắn `DECISION_LOG.md` (10–20 dòng: *quyết định gì, tách từ nhánh nào, vì sao, điều kiện gộp/giữ*) rồi mới viết code/chạy thí nghiệm.

### 4.2. Bảng định danh nhánh chuẩn theo từng quyết định

| STT | Quyết định lớn | Tên nhánh bắt buộc | Tách từ nhánh | Thẻ (Tag) khi hoàn tất & đẩy GitHub | Khi nào gộp (merge) vào `main`? |
|---:|---|---|---|---|---|
| 0 | Mốc hiện tại (`run01` + Plan v2) | `main` | *(gốc)* | `v1-run01-baseline` | Đã là `main` |
| 1 | Chuyển Camera sang Toàn Khuôn Mặt 4 luồng + Tự hiệu chuẩn 60s + 2 tầng (P0–P2) | `exp/v2-p0-p2-fullface-camera` | `main` | `v2-p2-camera-baseline` | Chỉ gộp nếu qua cổng P2 (`vượt A0_run01_eye` trên ≥ 2 bài toán chính) |
| 2 | Nâng cấp EEG 30s (`Burstiness + Streaming EA + EEGNet-GRU`) & Thầy có cổng `T_gated` (P3) | `exp/v2-p3-eeg-gated-teacher` | `exp/v2-p0-p2-fullface-camera` | `v2-p3-teacher-verified` | Gộp sau khi kiểm định sạch `T vs A` & kiểm định `no_Fz` |
| 3 | Truyền tri thức EEG/PSG → Trò Chỉ Camera `C_aux / C_full` (P4) | `exp/v2-p4-crossmodal-distill` | `exp/v2-p3-eeg-gated-teacher` | `v2-p4-distill-result` | Gộp sau khi xác minh nạp lại độc lập `0 đọc EEG` và chốt bảng `A vs T vs C` |
| 4A | **Tùy chọn 1:** Kiểm chứng trần phần cứng EEG trên Cui 30ch vs 4ch chẩm vs 5ch DROZY (P5A cơ bản, `0 GB`) | `exp/v2-p5a-eeg-hardware-cui` | `exp/v2-p3-eeg-gated-teacher` | `v2-p5a-cui-channels` | Luôn giữ làm nhánh bằng chứng phần cứng (gộp báo cáo khi hoàn tất) |
| 4A+ | **Tùy chọn 1 mở rộng (nếu quyết định tải SEED-VIG ~1–2 GB):** Kiểm chứng thêm 17 kênh SEED-VIG | `exp/v2-p5a-opt-seedvig` | `exp/v2-p5a-eeg-hardware-cui` | `v2-p5a-seedvig` | Tách nhánh riêng TRƯỚC KHI tải SEED-VIG; chỉ gộp nếu tải sạch và chạy xong |
| 4B | **Tùy chọn 2:** Nâng trần Camera bằng dữ liệu sẵn có trên đĩa (`MRL 84.898 ảnh IR + UTA 60 người`, `0 GB` — P5B-1) | `exp/v2-p5b1-mrl-uta-camera` | `exp/v2-p4-crossmodal-distill` | `v2-p5b1-multidata` | Gộp nếu vượt cổng 5B-1 (giảm ≥ 30% lỗi nhận nhắm MRL & kiểm sạch trên UTA/DROZY) |
| 4B+ | **Tùy chọn 2 mở rộng (nếu quyết định tải NTHU-DDD / UTA video):** Học trước đa nguồn video IR | `exp/v2-p5b2-opt-nthu-video` | `exp/v2-p5b1-mrl-uta-camera` | `v2-p5b2-video-pretrain` | Bắt buộc tách nhánh riêng TRƯỚC KHI tải dữ liệu ngoài; không làm ảnh hưởng nhánh 5B-1 |
| 5 | Khóa mô hình thắng cuộc cuối & Mở Người 1 duy nhất 1 lần (P6) | `release/v2-p6-final-lock` | nhánh thắng cuộc từ P4/P5B | `v2-final-locked` | Gộp vào `main` sau khi qua kiểm định nạp lại độc lập & hoàn tất `FINAL_REPORT_V2.md` |

### 4.3. Quy trình kiểm tra an toàn bắt buộc trước MỌI lệnh `git commit` và `git push`
1. **Kiểm tra đúng nhánh:** Chạy `git branch --show-current` — xác nhận không đứng trên `main` khi đang thử nghiệm.
2. **Kiểm tra tuyệt đối không lọt dữ liệu nhạy cảm / nặng:**
   - Kiểm `git status --short` xác nhận **KHÔNG có** bất kỳ tệp nào trong `ir_eeg_poc/data/`, `.venv*/`, `*.mp4`, `*.edf`, `*.mat`, `*.zip`, `*.npy`, `*.npz`, `*.pt`, `*.onnx`, `*.joblib`, `human_review_pack/`, `reference_demo/*.png`, `experiments/*/artifacts/`.
   - Kiểm mọi tệp được staged đều **nhỏ hơn `10 MB`** (chỉ commit mã nguồn `.py`, báo cáo `.md`, cấu hình `.json`, bảng tổng hợp `.csv`, biểu đồ tổng hợp `figures/*.png` không chứa ảnh khuôn mặt gốc DROZY).
3. **Đẩy nhánh ngay sau khi hoàn tất mỗi pha:**
   ```powershell
   git push -u origin <tên-nhánh>
   git tag -a <tên-tag> -m "<tóm tắt số liệu chính của pha>"
   git push origin <tên-tag>
   ```

---

## 5. Chi tiết từng pha thực hiện (P0 → P6)

### Pha P0 — Khóa hợp đồng & tạo nhánh `exp/v2-p0-p2-fullface-camera` (~10 phút)
- **Làm gì:**
  1. Từ `main`, tạo nhánh `git checkout -b exp/v2-p0-p2-fullface-camera`.
  2. Tạo thư mục đầu ra `outputs/fullface_eeg_distill_v2_20261126_run01/` (cùng các thư mục con `code/`, `p1_fullface/`, `p2_camera/`, `p3_eeg_teacher/`, `p4_distill/`, `p5_external_multidata/`, `p6_final/`).
  3. Ghi `contract_v2.json` khóa toàn bộ bài toán `M1a/M1b/M2a/M2b`, 3 seeds `[11, 29, 47]`, ngân sách thử nghiệm, và `DECISION_LOG.md`.
  4. Xác minh SHA-256 của 3 tệp ONNX tại `outputs/camera_eeg_target_study_20261125_run01/models_locked/`, xác minh tái sử dụng [label_manifest.csv](file:///d:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/label_manifest.csv) và [split_manifest.json](file:///d:/test_cam/ir_eeg_poc/outputs/camera_eeg_target_study_20261125_run01/split_manifest.json), khẳng định 0 tệp của Người 1 bị mở.
- **Điều kiện đi tiếp P0 → P1:** `contract_v2.json` hợp lệ, đang đứng đúng nhánh `exp/v2-p0-p2-fullface-camera`, Người 1 bị khóa.

---

### Pha P1 — Trích xuất Camera Toàn Khuôn Mặt 4 luồng từ luồng ảnh IR thật (~10–15 phút CPU)
- **Vì sao làm:** Kiểm chứng chẩn đoán đã chứng minh chỉ riêng **Miệng + Tư thế đầu** (không dùng mắt) đạt `within_person_AUC = 0,652` trên PVT đơn và `AUC = 0,768` trên 1 phút `≥ 450 ms`. Cần trích xuất trực tiếp từ video IR qua `YuNet(0,80) → PFLD(68 điểm)` để chạy được trên camera thật.
- **Làm gì (`p1_extract_fullface_ir.py` & `p1_audit_fullface.py`):**
  - Chạy song song đa luồng (`cv2.dnn`, 4–6 tiến trình) qua 33 phiên phát triển (Người 2–14), lưu `p1_fullface/traces/{key}.npz` (cục bộ, không push `.npz` lên GitHub) gồm **4 luồng từng khung hình**:
    1. **Luồng 1 — Mắt & Động học mí:** `p_closed_36/42/pair`, `ear_36/42/pair`, kích thước mắt, cờ chạm biên (đối chiếu khớp tuyệt đối `run01` với sai khác `≤ 10⁻⁶`).
    2. **Luồng 2 — Tâm đồng tử & Đảo mắt chậm quang học (từ ảnh cắt mắt IR `32×32`):** Khi `p_closed < 0,40`, tính trọng tâm vùng đồng tử tối `(gx, gy)` chuẩn hóa `[-1, +1]` và năng lượng băng thông `0,3–1,5 Hz` (chỉ báo SEMs quang học) + độ đứng yên ánh nhìn (*gaze stillness*).
    3. **Luồng 3 — Miệng & Ngáp:** Từ PFLD điểm `48..67`, tính `mar_inner`, `mar_outer`, tỷ lệ diện tích miệng / khoảng cách hai mắt (`IOD`).
    4. **Luồng 4 — Tư thế đầu 3D & Độ chùng cơ mặt:** Từ PFLD điểm `0..35` chuẩn hóa theo `IOD`, tính `pitch_proxy`, `roll_rad`, `yaw_proxy`, `head_y_norm`, `eyebrow_height_norm` (khoảng cách lông mày–mắt), và góc `solvePnP` có cờ hợp lệ riêng.
  - **Kiểm định chất lượng bắt buộc ngay cuối P1:**
    1. Tỷ lệ khung đọc sạch `≥ 99%`.
    2. Tương quan `MAR` và `pitch/roll` giữa PFLD với `annotations-auto` trên 33 phiên đạt `r ≥ 0,75`.
    3. **Kiểm chứng chéo Luồng 2 (đồng tử quang học `32×32`) với điện mắt thật `EOG-H / EOG-V`:** Chỉ giữ Luồng 2 cho P2 nếu tương quan trung vị trong phiên có ý nghĩa rõ (`|r| ≥ 0,20` hoặc năng lượng băng SEM tương quan dương có ý nghĩa với EOG-SEM); nếu yếu do ảnh `32×32` quá nhỏ thì **loại thẳng Luồng 2**, không bơm nhiễu vào mô hình.
- **Nếu chưa đạt:** Nếu PFLD bị hụt cằm khi hộp mặt `1,2×`, mở rộng lề dưới của hộp cắt mặt đúng 1 lần rồi trích lại và kiểm chứng lại.

---

### Pha P2 — Xây dựng mốc Chỉ Camera mạnh (`A_tab` & `A_net`) & Tầng 1 Microsleep (~15–20 phút CPU)
- **Làm gì (`p2_train_camera_suite.py`):**
  - Tạo chuỗi 15 bước × 2 giây `[N, C_cam, 15]` (cho mạng nơ-ron) và bảng tóm tắt `5s cuối vs 25s nền + PERCLOS + AVR + ngáp + gật đầu` (cho mô hình bảng), chạy đủ cả **Mode 0 (Zero-Cal)** và **Mode 1 (60s-Cal, loại 60 giây đầu dùng làm mốc khỏi tập chấm!)**.
  - Đánh giá cùng giao thức 13 lượt LOPO ngoài × 3 nhóm nội bộ trên cả `M1a, M1b, M2a, M2b`:
    1. **`A0_run01_eye`:** Tái lập chính xác `A3_temporal_split_lr` của `run01`.
    2. **`A1_eye_kin_lr`:** Chỉ mắt nâng cấp **chuẩn hóa thích nghi nhân quả Massoz + vận tốc chớp mắt AVR**.
    3. **`A2_fullface_late_fusion`:** 3 bộ phân loại tuyến tính tách riêng theo vùng (**Mắt+AVR**, **Miệng**, **Đầu+Lông mày**, thêm **Đồng tử** nếu qua P1) rồi ghép muộn chuẩn hóa (chống quá khớp 54 đặc trưng trên 12 người).
    4. **`A3_fullface_hgb`:** *HistGradientBoostingClassifier* độ sâu nông (`max_depth=3`, `min_samples_leaf=30`).
    5. **`A4_fullface_tcn_gru` (`A_net`, 3 seeds `[11, 29, 47]`):** Mạng chuỗi PC gọn (`Conv1d k=3,5` → `LayerNorm` → `Causal GRU 32 nút` → `Attention Pooling` → `h_cam 32 chiều` → đầu phân loại + đầu hồi quy `1/RT`), huấn luyện **ensemble đủ 3 lượt nội bộ phủ trọn 12 người học**.
    6. **Tầng 1 phản xạ nhanh (`M2b_microsleep`):** Quy tắc hai ngưỡng (`0,60/0,40`, `gap_limit = 2,5×d`) bắt nhắm dài `≥ 1,2 s` + gật đầu nhanh, đo số đợt báo nhầm / giờ trên phiên tỉnh `KSS ≤ 3`.
- **Cổng đi tiếp P2 → P3 & Git Checkpoint:**
  - Có ít nhất 1 ứng viên Toàn khuôn mặt vượt `A0_run01_eye` trên **≥ 2/3 bài toán (`M1a`, `M1b`, `M2a within_person_AUC`)**, và `A_pure_quality_only` vẫn ~`0,50`.
  - **Commit sạch trên `exp/v2-p0-p2-fullface-camera` → đẩy GitHub → gắn tag `v2-p2-camera-baseline`.**

---

### Pha P3 — Nâng cấp EEG (`B`) & Thầy có cổng (`T_gated`) trên nhánh `exp/v2-p3-eeg-gated-teacher` (~25–30 phút CPU)
- **Chuẩn bị nhánh:** Tạo `git checkout -b exp/v2-p3-eeg-gated-teacher` từ `exp/v2-p0-p2-fullface-camera` + ghi `DECISION_LOG.md`.
- **1. Đặc trưng EEG nhân quả v2 (`p3_extract_eeg_v2.py`):**
  - Giữ lọc nhân quả `sosfilt 1–45 Hz`, `128 Hz`, 10 đoạn × 3 giây trong `[t−30s, t)`:
    - **6 dải tần mịn DE** (`1–4, 4–8, 8–10, 10–13, 13–20, 20–30 Hz`) + tỷ số bất biến (`theta/beta`, `low-alpha/high-alpha`, `(theta+alpha)/beta`).
    - **Độ bùng phát (*Burstiness / Spindles*):** `std`, `q90 − q50`, `max − median` qua 10 đoạn 3 giây.
    - **Đạo trình lưỡng cực (*Bipolar*):** `Cz−Pz`, `C3−C4`, `C3−Pz`, `C4−Pz`, `Fz−Pz` (khử lệch điện cực tham chiếu `A1`).
    - **Căn chỉnh Euclid trực tuyến (*Causal Streaming EA*):** Cập nhật hiệp phương sai $\bar{R}_t$ nhân quả (Mode 0) hoặc dùng 60 giây đầu phiên 1 (Mode 1) → tọa độ tiếp tuyến Riemann (*Log-Euclidean*).
  - Trích tách biệt khối **`PSG_EOG`** (`EOG-V`, `EOG-H`: SEM `0,3–1,5 Hz`, chớp mắt `1,5–8 Hz`).
- **2. Mô hình EEG (`B`) phủ đủ 12 người học (3 seeds `[11, 29, 47]`):**
  - `B1_eeg_rich_tab`: Ridge / L2 Logistic trên đặc trưng kháng lệch hộp sọ (báo đủ Mode 0 và Mode 1).
  - `B2_eegnet_gru_30s`: Khối không-thời gian kiểu **EEGNet** có `GroupNorm/LayerNorm` nhân quả đọc từng đoạn 3s → **Causal GRU 32 nút** gom trọn 30s (`10` đoạn) → `h_eeg (32 chiều)`.
  - `B2_cui_pretrain`: Học trước khối 3s trên **Cui 5 kênh** (áp dụng đồng nhất **Streaming EA** trên cả Cui và DROZY), sau đó tinh chỉnh trên DROZY.
  - `B_psg_full`: Nhánh riêng có thêm `EOG-V/H` (báo tách cột).
- **3. Thầy ghép có cổng theo tình huống (`T_gated_eeg` & `T_gated_psg`):**
  - Bộ cổng nhẹ học hoàn toàn từ dự đoán lồng nhau **inner-OOF**, nhận `[z_cam, z_eeg, last5_closed_frac, coverage_30s, |p_cam − 0,5|, eeg_max_abs_uV]` để tự tăng trọng số EEG khi mắt mở hoặc camera kém.
  - Bắt buộc chạy thêm kiểm định **`EEG_no_Fz` (4 kênh `Cz, C3, C4, Pz`)** để công bố minh bạch phần tín hiệu não sạch không dính `EOG-V` ở `Fz`.
- **Cổng P3 → P4 & Git Checkpoint:**
  - **Cổng 1 (Cho `C_full_kd`):** `T_gated` vượt `Camera_A` `≥ +2,0 đpt AUC` hoặc `≥ +2,5 đpt BA` trên ≥ 1 bài toán chính (`M1a`, `M1b`, `M2a`), **hoặc** `≥ +4,0 đpt within_person_AUC` ở nhóm **Mắt Mở**, cùng chiều `≥ 2/3` seeds, `ΔFPR ≤ +2,0 đpt`.
  - **Cổng 2 (Cho `C_aux` — giám sát phụ liên tục, độc lập ngưỡng nhị phân):** Chỉ số sinh lý liên tục từ EEG/PSG tương quan trong từng người với `1/RT` hoặc `KSS` đạt `|median within-person ρ| ≥ 0,15` (`p < 0,05`).
  - **Commit + push nhánh `exp/v2-p3-eeg-gated-teacher` + tag `v2-p3-teacher-verified`.**

---

### Pha P4 — Truyền tri thức sang Trò Chỉ Camera (`C` vs `A_net`) trên nhánh `exp/v2-p4-crossmodal-distill` (~20–25 phút CPU)
- **Chuẩn bị nhánh:** Tạo `git checkout -b exp/v2-p4-crossmodal-distill` từ `exp/v2-p3-eeg-gated-teacher` + ghi `DECISION_LOG.md`.
- **So sánh có cặp 100% công bằng (cùng kiến trúc `A_net`, cùng 3 seeds `[11, 29, 47]`, cùng 13 lượt LOPO, lúc kiểm tra `0%` EEG/PSG):**
  1. **`A_net` (Đối chứng):** Camera Toàn Mặt thuần ($\lambda_{\text{aux}} = \lambda_{\text{kd}} = 0$).
  2. **`C_aux_eeg`:** Thêm đầu hồi quy phụ lúc huấn luyện dự đoán chữ ký **EEG thuần** liên tục chuẩn hóa theo từng người học (`Burstiness + (Theta+Alpha)/Beta`, $\lambda_{\text{aux}} = 0,25$ khóa trước); **xóa đầu phụ lúc kiểm tra**.
  3. **`C_aux_psg`:** Thêm đầu hồi quy phụ lúc huấn luyện dự đoán chữ ký **PSG (`EEG + EOG SEMs 0,3–1,5 Hz`)**; **xóa đầu phụ lúc kiểm tra**.
  4. **`C_full_kd` (chỉ chạy nếu P3 qua Cổng 1):** Kết hợp `C_aux` + nhãn mềm **Nested OOF** có cổng tin cậy $g_i$ + căn chỉnh vector ẩn **Cosine/Contrastive Alignment** (`h_cam ↔ h_teacher`).
- **Cổng chốt `C` thắng `A_net` & Git Checkpoint:**
  - `C` vượt `A_net` cùng chiều trên **cả `3/3` seeds** (hoặc trung bình tăng `≥ +1,5 đpt AUC` / `≥ +2,0 đpt BA` trên bài toán chính, hoặc `≥ +2,5 đpt within_person_AUC` ở nhóm **Mắt Mở**), `ΔFPR ≤ +2,0 đpt`, không xấu `Brier`.
  - Chạy kiểm thử nạp lại độc lập xác nhận `C` **không đọc tệp EEG/EDF** (sai khác `< 10⁻⁶`).
  - **Commit + push nhánh `exp/v2-p4-crossmodal-distill` + tag `v2-p4-distill-result`.**

---

### Pha P5 — Hai nhánh tùy chọn chiến lược (Mỗi nhánh tùy chọn PHẢI tách branch riêng!)

#### Nhánh 5A — Định lượng trần phần cứng EEG (`exp/v2-p5a-eeg-hardware-cui` & tùy chọn `exp/v2-p5a-opt-seedvig`)
- **Bước 5A-1 (`0 GB`, nhánh `exp/v2-p5a-eeg-hardware-cui` tách từ `exp/v2-p3-eeg-gated-teacher`):**
  - Chạy đúng thuật toán EEG nhân quả của P3 (`B1/B2 + Streaming EA`) trên bộ **Cui sẵn có (11 người LOPO)** với 3 cấu hình điện cực: **(i) 30 kênh đầy đủ**, **(ii) 4 kênh gọn vùng chẩm–trán `O1, O2, Fp1, Fp2`**, **(iii) 5 kênh trung tâm giống DROZY `Fz, Cz, C3, C4, Pz`**.
  - Tạo bảng định lượng chính xác mức suy hao do thiếu kênh chẩm → cơ sở khoa học vững chắc cho thảo luận và đề xuất nâng cấp thiết bị.
  - Commit + push + tag `v2-p5a-cui-channels`.
- **Bước 5A-2 (Tùy chọn tải `SEED-VIG` ~1–2 GB — BẮT BUỘC tách nhánh riêng `exp/v2-p5a-opt-seedvig` TRƯỚC KHI tải):**
  - Chỉ chạy khi người dùng duyệt tải SEED-VIG hoặc link công khai chính thức truy cập sạch. Chạy cùng `B1/B2 + Streaming EA` trên 17 kênh SEED-VIG để so trực tiếp với mốc SOTA `CBraMod (ICLR 2025)` (`r = 0,646`, `RMSE = 0,259`).

#### Nhánh 5B — Nâng trần Camera bằng dữ liệu nhiều người (`exp/v2-p5b1-mrl-uta-camera` & tùy chọn `exp/v2-p5b2-opt-nthu-video`)
- **Bước 5B-1 (`0 GB`, nhánh `exp/v2-p5b1-mrl-uta-camera` tách từ `exp/v2-p4-crossmodal-distill`):**
  - **MRL Eye (`84.898` ảnh mắt IR, 37 người — đã có sẵn trên ổ đĩa):** Huấn luyện mạng đọc mắt PC đủ sức (`ResNet-mini / MobileNet-style 64×64`, giữ nguyên phép chia 26 học / 6 chọn / 5 kiểm) để vượt mốc cũ `75,2%` macro-F1 (cổng: giảm `≥ 30%` lỗi nhận mắt nhắm trên 5 người kiểm).
  - **UTA-RLDD (`60` người — đặc trưng chớp mắt đã có sẵn):** Kiểm chứng khả năng tổng quát hóa kiến trúc chuỗi `TCN/GRU + Tự hiệu chuẩn` của P2 sang **60 người thật**.
  - Commit + push + tag `v2-p5b1-multidata`.
- **Bước 5B-2 (Tùy chọn tải thêm video IR — BẮT BUỘC tách nhánh riêng `exp/v2-p5b2-opt-nthu-video` TRƯỚC KHI tải):**
  - Chỉ chạy khi được người dùng duyệt sau khi xem kết quả P4 và 5B-1. Tải có chọn lọc **NTHU-DDD** (36 người IR) hoặc 24 người **UTA-RLDD** để học trước bộ trích xuất Toàn khuôn mặt rồi tinh chỉnh + chưng cất trên DROZY.

---

### Pha P6 — Khóa cuối, kiểm 1 lần trên Người 1 & xuất báo cáo (`release/v2-p6-final-lock`) (~10 phút CPU)
- **Chuẩn bị nhánh:** Tạo `git checkout -b release/v2-p6-final-lock` từ nhánh thắng cuộc cuối cùng.
- **Làm gì:**
  1. Khóa tệp `final_lock_v2.json` chọn đúng 1 mô hình **Chỉ Camera** mạnh nhất (`C` nếu thắng cổng P4, hoặc `A` Toàn Khuôn Mặt nâng cấp nếu `C` chưa thắng).
  2. Mở dữ liệu Người 1 (`1-1, 1-2, 1-3`) **đúng 1 lần duy nhất**, trích xuất 4 luồng toàn mặt và chấm 1 lần trên `M1a, M1b, M2a, M2b` (không sửa bất kỳ tham số nào sau khi xem Người 1!).
  3. Chạy `p6_standalone_verify.py` xác minh nạp lại độc lập trên 5 mẫu tham chiếu với **0 đọc EEG/nhãn** (`sai khác < 10⁻⁶`).
  4. Xuất báo cáo cuối `FINAL_REPORT_V2.md` kèm 4 biểu đồ PNG tổng hợp (chỉ đồ thị số liệu, không nhúng ảnh mặt DROZY) cho đề tài:
     - *Hình 1:* Tiến hóa `run01 (57%) → Full-Face A → Thầy T_gated → Trò C`.
     - *Hình 2:* Vùng bổ trợ của EEG (Nhóm Mắt Mở & Che khuất 30% Camera).
     - *Hình 3:* Hiệu quả Tự hiệu chuẩn 60s & Streaming EA trên từng người (13 người).
     - *Hình 4:* Đường cong phần cứng điện cực từ P5A (`30 kênh` vs `4 kênh chẩm–trán` vs `5 kênh DROZY`).
  5. Chạy kiểm tra an toàn Git → commit → đẩy nhánh `release/v2-p6-final-lock` → gắn tag `v2-final-locked` → gộp về `main` khi người dùng xác nhận xong.

---

## 6. Bảng phân định rõ: Đã chứng minh vs Đề xuất vs Điều chưa biết

- **Đã chứng minh bằng số liệu trên máy (`run01` + 3 kịch bản chẩn đoán):**
  - `pfld.onnx` đang có sẵn trả đủ 68 điểm toàn khuôn mặt trên video IR DROZY (`99,81%` khung sạch, `4,1 ms/khung`).
  - Miệng + Góc đầu tự nó đạt `AUC = 0,768` trên 1 phút `≥ 450 ms`; Tự hiệu chuẩn EAR + AVR đạt `Acc = 86,2%` trên 1 phút `≥ 500 ms`; EEG hiệu chuẩn 60s ghép Camera A3 tăng KSS LOPO từ `AUC 0,806 → 0,855`; EEG `E2_grid10` vượt Camera A3 ở nhóm **Mắt Mở** (`pooled_AUC 0,701` vs `0,552`, `within_subj_AUC 0,635` vs `0,611`); `EEG Burstiness` đạt `within_subj_AUC = 0,601` không cần hiệu chuẩn; `EOG SEMs` đạt `person_BA = 60,2%`.
- **Đề xuất thực thi mới:** Trích 4 luồng IR từ PFLD 68 điểm, `Full-Face TCN/GRU`, `EEGNet-GRU 30s + Streaming EA`, `T_gated`, Giám sát phụ liên tục + Chưng cất có cổng (`C_aux_eeg`, `C_aux_psg`, `C_full_kd`), P5A (Cui 30/4/5 kênh), P5B-1 (MRL/UTA), và quy trình quản lý nhánh Git/GitHub theo quyết định lớn.
- **Điều chưa biết trước khi chạy:** Tương quan thật của đồng tử quang học `32×32` với `EOG-H/V`; mức tăng cuối cùng của `C_aux / C_full` trên nền `Full-Face Camera` mạnh; và việc có cần mở nhánh tải ngoài P5A-2 / P5B-2 hay không.
