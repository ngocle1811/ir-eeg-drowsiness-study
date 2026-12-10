# Kế hoạch v3.1 — Bản Tốt Nhất Trên PC Trước (Hệ thống 2 Tầng Camera IR + Thầy EEG + Chiến lược GPU Kaggle / Thuê Ngoài Hiệu Quả Cao)

**Ngày cập nhật:** `2026-11-27` (bản **v3.1 — PC-First**)  
**Định hướng đã chốt cùng người dùng:**
1. **Làm bản TỐT NHẤT về chất lượng và độ tin cậy khoa học trên PC trước** — gác lại toàn bộ ràng buộc chip nhúng `ESP32-P4` sang pha tối ưu triển khai sau cùng (khi bản PC đã đạt chuẩn).
2. **Không ngại thuê thêm GPU khi thực sự tăng chất lượng hoặc rút ngắn mạnh thời gian**, nhưng **tuyệt đối không đốt thời gian và tiền vào những chỗ vô ích** (như train mạng video khổng lồ trên 13 người DROZY hay dò lưới mù quáng).
3. **Kế thừa trọn vẹn:** Kết quả xác minh v2.1 (`release/v2-p6-final-lock`, tag `v2-final-locked`), đánh giá kiểm định độc lập sau v2.1, và phân tích kiến trúc 2 tầng từ *Side Question: Xây Dựng Hệ Thống EEG*.

**Notebook Kaggle mục tiêu:** `https://www.kaggle.com/code/b22dcvt377lminhngc/notebookeaeec6f960/edit`

---

## 1. Vì sao bỏ ràng buộc `ESP32-P4` ở v3.1 là bước ngoặt giúp TĂNG MẠNH cả Camera lẫn Thầy `EEG`?

Ở v2.1, toàn bộ đường ống camera bị "bó tay" bởi các mô hình siêu nhỏ cho chip nhúng (`YuNet` 230 KB, `PFLD` 68 điểm 2,9 MB có `MAR r = 0,618`, bộ đọc mắt `open_closed_eye_official.onnx` chỉ `46 KB` cỡ ảnh `32×16`, và mạng chuỗi `A_net` chỉ `156 KB`).

Khi ưu tiên **làm bản tốt nhất trên PC trước**, ta mở khóa được **3 nâng cấp cực mạnh mà v2.1 không thể có**:

1. **Nâng cấp "đôi mắt" và khuôn mặt từ chỉ 68 điểm thô → Đặc trưng vi mô giàu thông tin (*Rich Visual Front-End*):**
   - Thay bộ đọc mắt tí hon `32×16` (`46 KB`) bằng mạng ảnh hiện đại cỡ PC (**`ConvNeXt-Tiny` / `EfficientNet-B0` / `ResNet18`**, ~`5–28M` tham số, tiền huấn luyện ImageNet, tinh chỉnh trên ảnh cắt vùng **mắt + quanh mắt (`periocular` 128×128)** của `MRL Eye` + `NTHU-DDD` IR đêm/kính). Trên PC có GPU (hoặc CPU hiện đại), mạng này vẫn chạy mượt theo thời gian thực nhưng nhìn ra được **độ sụp mí vi mô, ánh mắt đờ đẫn, nếp mí trên, hướng nhìn** mà `EAR` 6 điểm và ảnh `32×16` bỏ sót hoàn toàn!
   - Thay hoặc đối chứng `PFLD 68 điểm` (`MAR r = 0,618`) bằng bộ tìm mốc/hình thái khuôn mặt chuẩn PC (kiểm chứng trực tiếp trên khung hồng ngoại DROZY giữa **MediaPipe Face Landmarker 478 điểm 3D + 52 Blendshapes**, **SPIGA / 2D-FAN**, và **InsightFace** — chọn bộ có độ khớp cao nhất trên ảnh xám IR!).
   - *Tác động trực tiếp đến Thầy `EEG`:* Như đã phân tích trong *Side Question: Xây Dựng Hệ Thống EEG*, Thầy `EEG` **chỉ có thể dạy Trò Camera những gì có dấu vết trên ảnh khuôn mặt**. Khi Trò Camera được cấp **embedding ảnh vùng mắt + mặt (`periocular/face micro-texture`)** thay vì chỉ 24 số hình học thô, Thầy `EEG` mới thực sự có "kênh thông tin thị giác đủ rộng" để truyền kiến thức lúc mắt còn mở!
2. **Nâng cấp Thầy `EEG` đúng chuẩn nghiên cứu PC:**
   - Không bị giới hạn bởi mạng quá nhỏ; có thể kết hợp **`B1_eeg (online-EA)`** (vốn đã đạt `AUC = 0,8060` ở nhóm mắt mở DROZY!) với các bộ mã hóa `EEG` hiện đại (**`EEGConformer` / `CBraMod` / `LaBraM` fine-tune có kiểm soát**) trên `SEED-VIG` (17 kênh có vùng chẩm `O1/O2`, 23 người × 2 giờ) và trên bộ người mới có `O1/O2`.
3. **Nén sang `ESP32-P4` sau (Pha V3-6 — Tách riêng hoàn toàn):**
   - Một khi **bản PC tốt nhất** đã chứng minh xong trên người hoàn toàn mới (biết rõ trần chất lượng là bao nhiêu và thành phần nào thực sự đóng góp điểm), ta mới **chưng cất từ bản PC xuống bản nhẹ `ESP32-P4` (`INT8`)**. Làm theo thứ tự `PC tốt nhất → Nén nhúng` tránh hoàn toàn cảnh mất hàng tháng tối ưu nhúng một mô hình chưa đủ tốt!

---

## 2. Kiến trúc Đích v3.1 — Hệ thống Cảnh báo Buồn ngủ 2 Tầng (*Two-Tier DMS* trên PC)

| Tầng hệ thống | Mục tiêu & Tốc độ | Thành phần chuẩn PC (v3.1) | Vai trò của Thầy `EEG` |
|---|---|---|---|
| **Tầng 1 — An toàn tức thời** *(1–2 giây)* | Bắt sự kiện nguy hiểm rõ ràng: **nhắm mắt dài (`≥ 1,2–1,5s`)** và **gật đầu (`≥ 1,0s`)**. | **Thuần Camera IR:** Bộ tìm mặt + mốc 3D chuẩn PC + bộ đọc mắt **`ConvNeXt-Tiny / ResNet18` (ảnh 96×96–128×128)** + giải mã sự kiện nhân quả có đánh giá trên **nhãn người thật**. | **KHÔNG dùng `EEG`.** Sự kiện rõ trên hình ảnh; tập trung giảm tối đa bỏ sót và báo nhầm kính/tối. |
| **Tầng 2 — Cảnh báo sớm suy giảm tỉnh táo** *(30–60 giây + dự báo trước 30–60s)* | Phát hiện **mệt âm ỉ, phản xạ chậm dần (`1/RT` & `mean RT ≥ 450 ms`)**, **trọng tâm lúc MẮT CÒN MỞ**. | **Mạng chuỗi đa luồng chuẩn PC (`Visual Embedding + 3D Blendshapes/Kinematics → TCN-Transformer`) + Hiệu chuẩn nền 2–5 phút lúc TỈNH TÁO** (xử lý dứt điểm lệch nền kiểu Người 6). | **ĐÂY là nơi kiểm chứng công bằng Thầy `EEG`:** dùng Thầy `EEG` (ưu tiên dữ liệu có **`O1/O2`**) dạy Trò Camera bằng **điểm mềm liên tục + trọng số cao lúc mắt mở (`Eyes-Open-Weighted KD`)**. |

---

## 3. Chiến lược GPU Thực dụng: Chỗ nào dùng Kaggle Miễn phí — Chỗ nào ĐÁNG Thuê GPU — Chỗ nào TUYỆT ĐỐI KHÔNG ĐỐT TIỀN

### 3.1. Hạ tầng Kaggle Miễn phí (Cập nhật 2026)
- **GPU:** **`NVIDIA T4 x2`** (2 × 16 GB VRAM = 32 GB; Tesla P100 đã ngừng từ 15/09/2026). Chạy song song 2 GPU vẫn chỉ trừ **`1:1`** vào quỹ **30 giờ/tuần**!
- **Giới hạn cần nhớ:** Tối đa **12 giờ/lần chạy** (luôn dùng **Save & Run All** để không bị ngắt sau 20 phút); `/kaggle/working` `~19,5–20 GB`; **Private Dataset `200 GB`** (tối đa 50 tệp ở thư mục gốc mỗi dataset).

### 3.2. Bảng Quyết định GPU Từng Bước (Tối đa hóa Chất lượng / Tránh Phung phí Thời gian)

| Pha v3.1 | Việc huấn luyện / xử lý | Nên chạy ở đâu? | Thời gian ước tính | Chi phí dự kiến | Đánh giá hiệu quả (ROI) |
|---|---|---|---:|---:|---|
| **V3-0** | Duyệt người thật (21 clip P1 + 21 clip gật đầu + 12 đoạn liên tục 2 phút); soi lỗi P4/P6; so sánh **MediaPipe 478 / SPIGA / PFLD** trên ảnh IR DROZY | **Máy PC cục bộ** | `1–2 ngày` *(gồm thời gian người duyệt)* | `\$0` | **CỰC CAO** — tránh xây nhà trên móng lỗi |
| **V3-1** | Train **Bộ đọc mắt & vùng quanh mắt chuẩn PC** (`ConvNeXt-Tiny` + `ResNet18` trên `MRL 84.898 ảnh` + `NTHU-DDD IR` kính/đêm, tăng cường IR, calibration nhiệt độ, 3 seed) | **Kaggle `T4 x2` Miễn phí** *(hoặc **RTX 4090 thuê** nếu gộp thêm nhiều bộ crop ~200K+ ảnh)* | Kaggle `T4 x2`: **`1,5–3 giờ`** *(RTX 4090: ~`35 phút`)* | **`\$0`** trên Kaggle *(hoặc ~`\$1` nếu thuê 4090)* | **CỰC CAO** — nâng trực tiếp cả Tầng 1 và "đôi mắt" Tầng 2 |
| **V3-2** | Trích lại toàn bộ 33 phiên DEV DROZY bằng front-end PC mới (embedding ảnh + blendshapes 3D) → **Pilot Tầng 2 (`A_net v3` + `C_eo_soft` trọng số mắt mở + đối chứng)** | **Trích cục bộ → Train Kaggle `T4 x2`** | **`0,5–1,2 giờ`** *(chạy song song 2 seed trên `T4 x2`)* | **`\$0`** | **CAO** — kiểm nhanh thiết kế trước khi thu dữ liệu mới |
| **V3-3A** | **Thầy `EEG` chuẩn PC trên `SEED-VIG`** (23 người × 2 giờ, 17 kênh có chẩm `O1/O2`, nhãn `PERCLOS` liên tục): so `B1 Streaming EA` vs `EEGConformer` vs **Fine-tune `CBraMod`/`LaBraM`** (23-fold LOPO × 3 seed) | `B1`/`EEGConformer`: **Kaggle `T4 x2`** (`2–3 giờ`).<br>Nếu **full fine-tune `CBraMod`/`LaBraM`**: **NÊN THUÊ `1× RTX 4090 / A100`**! | Kaggle T4 cho `CBraMod` 23-fold: `35–60 giờ` *(vượt hạn mức tuần, chờ lâu!)*.<br>Trên **RTX 4090 / A100**: chỉ **`5–10 giờ`**! | Kaggle: `\$0` (nhánh nhẹ)<br>Thuê 4090/A100 cho Foundation Model: **`\$5–\$18`** | **ĐÁNG THUÊ** nếu làm nhánh `CBraMod`/`LaBraM` — tiết kiệm cả tuần chờ đợi! |
| **V3-3B** | **Tiền huấn luyện Visual Micro-Drowsiness Encoder** trên crop mặt/mắt IR (`NTHU-DDD` IR + `UTA-RLDD` 60 người đã cắt crop cục bộ `~8–15 GB`, **không đẩy 111 GB video thô!**) | **Kaggle `T4 x2`** (`4–8 giờ`) hoặc **Thuê `1× RTX 4090`** (`1,5–2,5 giờ`) | `1,5–8 giờ` tùy chọn | **`\$0`** (Kaggle) hoặc **`\$2–\$4`** (4090) | **CAO** — dạy backbone nhận diện mệt mỏi vi mô ngoài DROZY |
| **V3-4** | **Bộ dữ liệu 20–30 người hoàn toàn mới** (phiên 30–60 phút, **5 phút đầu tỉnh táo** + IR + `PVT` + `EEG` có **`O1/O2`**, khóa cứng 6–8 người cuối kiểm độc lập): Nested LOPO đầy đủ cho `A_net v3`, Hiệu chuẩn nền tỉnh, Thầy `EEG`, Trò `C_eo_soft` | **Kaggle `T4 x2`** (`2–5 giờ`) hoặc **Thuê `1× RTX 4090`** (`< 1,5 giờ`) | `1,5–5 giờ` | **`\$0`** (Kaggle) hoặc **`\$1–\$3`** (4090) | **QUAN TRỌNG NHẤT** — bằng chứng quyết định của cả dự án |

> **💰 Tóm tắt ngân sách thuê GPU (nếu bạn chọn thuê để nhanh & đạt chất lượng cao nhất):**
> - Dùng **Kaggle `T4 x2` miễn phí** cho mọi bước nhẹ/trung bình (`V3-1`, `V3-2`, `V3-4` với tổng ~`5–10 giờ`, dư xa 30 giờ/tuần).
> - Chỉ cần thuê **RunPod / Vast.ai `1× RTX 4090` (24 GB VRAM, ~`\$0,40–\$0,60/giờ`)** hoặc **`1× A100 80GB` (~`\$1,2–\$1,8/giờ`)** cho 2 việc nặng thật sự đáng tiền: **(a)** Full fine-tune `CBraMod`/`LaBraM` trên `SEED-VIG` 23-fold và **(b)** Pretrain Visual Micro-Drowsiness Encoder trên `NTHU-DDD + UTA-RLDD` crop. **Tổng chi phí trọn dự án chỉ khoảng `\$10–\$30`** mà tiết kiệm được nhiều ngày chạy máy!

### 3.3. ⛔ 3 Việc TUYỆT ĐỐI KHÔNG NÊN LÀM (Tránh Phung phí Thời gian & Tiền GPU)
1. **Không đốt hàng chục giờ GPU dò 20–50 kiến trúc trên 13 người DROZY cũ (`244` phút):** Cỡ mẫu chỉ 13 người là nút thắt thống kê, chạy càng nhiều cấu hình càng chỉ học vẹt trên 13 người này. Khóa tối đa `2–3` cấu hình/nhánh trên DROZY.
2. **Không đẩy `111 GB` video 1080p thô (`UTA-RLDD`) lên mây để train 3D-CNN/VideoMAE toàn khung hình:** 90% khung hình là nền xe/phòng vô ích. Luôn cắt sẵn vùng mặt/mắt căn chỉnh (`112×112`–`224×224`) ngay trên PC (nhẹ hơn 20–50 lần, học sạch và nhanh gấp 10 lần!).
3. **Không nhảy vào train v3 trước khi làm V3-0 (duyệt nhãn người thật & kiểm bộ mốc trên ảnh IR):** Nếu bộ mốc cũ `PFLD` đang trượt miệng (`MAR r = 0,618`) hay bộ đọc mắt đang lỗi trên Người 6, train mô hình sau to đến đâu cũng là "rác vào → rác ra".

---

## 4. Lộ trình Chi tiết 6 Giai đoạn (PC-First → Độc lập Người Mới → Tối ưu Nhúng Sau)

### Giai đoạn V3-0 — Khóa nền & Kiểm định Chất lượng Thực tế (Cục bộ PC — Ưu tiên SỐ 1, `0 giờ GPU`)
1. **Chốt mốc v2.1 (tùy chọn):** Gộp `release/v2-p6-final-lock` vào `main` kèm ghi chú rõ là mốc nghiên cứu v2.1, tạo nhánh mới `exp/v3-pc-first-audit`.
2. **Tạo và hoàn thành Gói duyệt Video bằng Người thật (1 lần duyệt đủ cho cả P1 và Tầng 1 M2b):**
   - **Gói A (21 mục P1):** Xuất **clip 5 giây** (thay vì ảnh tĩnh!) có vẽ chồng điểm mốc + `EAR/MAR/yaw/pitch` quanh 21 mục `p1_human_qc_audit.csv` để người thật xác nhận lỗi mốc và phân biệt *ngáp* với *nói chuyện*.
   - **Gói B (Sự kiện Mắt & Gật đầu M2b):** Giữ 24 clip mắt (`eye_event_audit.csv`) **+ xuất toàn bộ 21 sự kiện gật đầu** từ `m2b_technical_alarms.csv` (clip 8 giây kèm đồ thị `head_y_norm`).
   - **Gói C (Đoạn liên tục không thiên lệch):** Chọn ngẫu nhiên phân tầng **12 đoạn video liên tục 2 phút** (24 phút, trải đều `KSS ≤ 3 / 4–6 / ≥ 7`, **gồm cả đoạn máy không cảnh báo**) để đo **Recall, FP/giờ và độ trễ thật** của Tầng 1.
3. **Chẩn đoán lỗi Người 4 & Người 6:** Xem thẳng video + phân bố đặc trưng `6-1` (`KSS=2`) và `4-1`/`4-3` để phân tách: *lỗi mốc*, *lỗi mắt híp*, hay *lệch nền cá nhân*.
4. **Đọ bộ trích mốc khuôn mặt chuẩn PC trên ảnh hồng ngoại DROZY:** Chạy thử trên 33 phiên DEV để so sánh độ phủ và độ đồng thuận `EAR / MAR / Head Pose` của **MediaPipe Face Landmarker (478 điểm 3D + 52 blendshapes)** và **SPIGA / 2D-FAN** so với `PFLD` cũ (`MAR r = 0,618`). Chỉ chọn bộ nào chứng minh chạy ổn định trên **ảnh xám hồng ngoại IR** (không tụt độ phủ trong tối/đeo kính!).

### Giai đoạn V3-1 — Nâng cấp Bộ Đọc Mắt & Vùng Quanh Mắt Chuẩn PC (Kaggle `T4 x2`, `1,5–3 giờ GPU`)
- **Mục tiêu:** Đạt cổng cứng trên 6 người `VAL` của `MRL Eye` (giảm tương đối `closed_miss_rate ≥ 30%`, `Δopen_fpr ≤ +2pp`), đồng thời tạo **embedding thị giác vùng mắt (`128–256` chiều)** cho Tầng 2!
- **Mô hình đọ sức (khóa tối đa 3 kiến trúc chuẩn PC):**
  1. `MrlEyeCNN64 v3` (nhẹ, ~66K tham số — làm đối chứng nâng cấp từ v2.1).
  2. **`ResNet18-IR`** (ImageNet pretrained → 1 kênh IR, ảnh `96×96` hoặc `128×128`, ~11M tham số).
  3. **`ConvNeXt-Tiny-IR`** (hoặc `EfficientNet-B0-IR`, ~5–28M tham số — ưu tiên độ bền trước chói kính/tối/mắt híp).
- **Kỹ thuật bắt buộc:** Tăng cường ảnh IR sát thực tế (độ sáng/tương phản IR, nhiễu cảm biến, đốm chói gọng kính, mờ chuyển động, dịch khung cắt `±8%` mô phỏng lệch mốc), `Focal/Weighted BCE`, và hiệu chuẩn nhiệt độ (`Temperature Scaling`) **chỉ trên 6 người `VAL`**, kiểm 1 lần trên 5 người `TEST` (công bố lịch sử đã xem 19/11/2026).

### Giai đoạn V3-2 — Hoàn thiện Tầng 1 (nhãn người thật) & Pilot Tầng 2 + Thầy `EEG` Mắt Mở trên DROZY (Kaggle `T4 x2`, `~1 giờ GPU`)
- **Trích lại 33 phiên DEV DROZY cục bộ** bằng bộ mốc PC thắng V3-0 + bộ đọc mắt/embedding `V3-1` (lưu thành bản `v3_pc_features`, **không ghi đè v2.1**; chặn cứng Người 1).
- **Chấm Tầng 1 (`M2b` nhắm mắt dài & gật đầu)** trên chính bộ nhãn người thật của Gói B + Gói C (từ V3-0).
- **Chạy Pilot Tầng 2 trên Kaggle `T4 x2` (2 GPU song song):**
  - `A_net v3` (chuỗi 24 kênh + blendshapes 3D + **embedding vùng quanh mắt nén PCA/linear** từ V3-1) so trực tiếp với mốc v2.1 (`0,8186` toàn tập / `0,7261` mắt mở).
  - **`C_eo_soft` (Trò chỉ camera học từ Thầy `EEG` trọng số mắt mở):** Dùng trực tiếp xác suất mềm + điểm liên tục của `B1_eeg (online-EA)` (`AUC = 0,8060` mắt mở) với trọng số `w = 1,0` ở phút mắt mở và `w = 0,25` ở phút mắt nhắm rõ + hồi quy `1/RT`. Luôn có đối chứng dịch lệch thời gian `C_eo_shifted`.
  - *Ghi nhãn trung thực:* Kết quả trên 13 người DROZY cũ là **Pilot chọn kiến trúc**, chưa phải bằng chứng cuối cùng.

### Giai đoạn V3-3 — Kiểm chứng Đa bộ Dữ liệu Công khai (Cần duyệt tải nguồn ngoài; Kaggle `T4 x2` hoặc Thuê `RTX 4090`)
- **Nhánh V3-3A — `SEED-VIG` (`EEG-only`, 17 kênh có chẩm `O1/O2`, 23 người × 2 giờ, `~1–3 GB` Private):**
  - Hoàn thiện **Thầy `EEG` mạnh nhất trên PC** (`B1 Streaming EA` + `EEGConformer` + tùy chọn thuê `4090/A100` để fine-tune `CBraMod`/`LaBraM` trong `5–10 giờ`).
  - Chứng minh bằng số liệu trên chuỗi dài 2 giờ: lợi ích thực sự của điện cực chẩm `O1/O2` và độ ổn định của `Streaming EA` trên thang liên tục `PERCLOS`. *(Lưu ý: `SEED-VIG` không có video mặt công khai nên chỉ dùng cho Thầy `EEG`.)*
- **Nhánh V3-3B — `NTHU-DDD` (IR đêm/kính) & `UTA-RLDD` (60 người RGB, trích crop mặt/mắt cục bộ `~8–15 GB` Private):**
  - Pretrain bộ trích đặc trưng vi mô vùng mắt/khuôn mặt (`ConvNeXt-Tiny` / `ResNet18`) và đo độ bền **Tầng 1** dưới điều kiện đeo kính/ban đêm IR ngoài DROZY. Giữ riêng hệ nhãn của từng bộ dữ liệu.

### Giai đoạn V3-4 — Thu Bộ Dữ liệu Người Hoàn toàn Mới & Kiểm chứng Độc lập Thật sự (Điểm Quyết định!)
*Đây là bước không thể thay thế bằng bất kỳ GPU nào để chứng minh cả hệ 2 tầng PC lẫn vai trò của Thầy `EEG`:*

1. **Giao thức thu chuẩn (20–30 người hoàn toàn mới, ngoài DROZY):**
   - **Camera IR thật** (`15–30 fps`, ghi timestamp từng khung chính xác).
   - **Phiên dài 30–60 phút gồm 2 phần bắt buộc:**
     - **5 phút đầu xác nhận TỈNH TÁO (`KSS ≤ 3`):** Dùng làm **mốc hiệu chuẩn nền tỉnh táo cá nhân (*Known-Alert Calibration*)** — giải quyết triệt để lỗi báo nhầm kiểu Người 6!
     - **25–55 phút sau:** Tác vụ đơn điệu (`PVT` liên tục hoặc lái xe mô phỏng có đo `RT`/lệch làn) tạo chuyển trạng thái mượt từ *tỉnh → mắt mở chậm phản xạ → nhắm mắt dài/gật đầu*.
   - **Tín hiệu `EEG` đồng bộ `< 30 ms` (nếu mục tiêu chứng minh Thầy `EEG`):** Tối thiểu **4–8 kênh BẮT BUỘC có điện cực vùng chẩm `O1, O2`** + `Fz/Cz/Pz`.
2. **Phép chia khóa cứng trước khi xem dữ liệu:**
   - Khóa cứng **6–8 người cuối** trong bộ rào chắn dữ liệu làm **Tập Kiểm Độc Lập Thật Sự (*True Unseen Holdout*)**.
   - **14–22 người phát triển:** Chạy Nested LOPO trên GPU (Kaggle `T4 x2` hoặc `RTX 4090`) so sánh:
     1. `A_net v3` (không hiệu chuẩn) vs **`A_net v3 + Hiệu chuẩn 5 phút tỉnh táo`** (mục tiêu đưa `person_FPR ≤ 12–15%` đều giữa mọi người, không còn ca đột biến `58–76%`).
     2. `A_net v3` vs **`C_eo_soft` (Trò camera học từ Thầy `EEG` có `O1/O2`)** trên toàn tập, **nhóm mắt còn mở** và **dự báo sớm 30–60s (`forecast`)**.
   - Khóa bản PC tốt nhất vào `final_lock_v3_pc.json` → kiểm tra nạp lại độc lập chỉ camera (`< 1e-6`, không đọc `EEG`/`EOG`/nhãn) → **mở khóa đúng 1 lần duy nhất** trên 6–8 người Kiểm Độc Lập!

### Giai đoạn V3-5 — Tối ưu & Đóng gói Bản PC Hoàn chỉnh (Chạy mượt thời gian thực trên PC)
- Chạy trọn hệ **2 tầng song song** trên PC (`Camera IR → Tìm mặt & Mốc 3D → Bộ đọc mắt/Embedding PC → Tầng 1 cảnh báo 1–2s + Tầng 2 điểm suy giảm tỉnh táo 30–60s + Trạng thái ABSTAIN khi mất mặt`).
- Đo độ trễ thực tế trên PC (CPU và GPU PC nếu có), kiểm thử chạy liên tục 60 phút không rò rỉ bộ nhớ, và xuất bộ báo cáo + mã tái lập v3.1.

### Giai đoạn V3-6 (ĐỂ SAU CÙNG — Chỉ làm sau khi Bản PC đã đạt chuẩn!) — Tối ưu Xuống Phần Cứng Nhúng (`ESP32-P4` / Edge)
- Khi và chỉ khi bản PC ở V3-4/V3-5 đã chứng minh hoạt động tốt trên người hoàn toàn mới:
  - Dùng chính **bản PC v3 đã khóa** làm Thầy chưng cất (*Model Compression / Knowledge Distillation PC → Edge*) xuống mạng nhẹ hơn + lượng tử hóa `INT8` (`ESP-DL` / `TFLite Micro`).
  - Đo lại đầy đủ FPS, RAM/PSRAM và độ lệch `AUC`/`Recall`/`FP/hr` trên chip `ESP32-P4` so với bản PC chuẩn.

---

## 5. Quy tắc Bảo mật, Lưu trữ & Đẩy Dữ liệu lên GPU (Kaggle / RunPod)

1. **Private tuyệt đối:** Mọi Kaggle Dataset (`b22dcvt377lminhngc/...`) hoặc ổ đĩa thuê RunPod/Vast.ai đều phải để **Private**, xóa sạch ổ thuê ngay sau khi tải trọng số/bảng kết quả về PC.
2. **Chỉ đẩy tensor/crop đã tiền xử lý:**
   - Gói `MRL`: `mrl_decoded_64_and_32x16.npz` (`376 MB`) — có thể tạo thêm bản `96×96` từ `mrlEyes_2018_01.zip` (`326 MB`) ngay trên máy.
   - Gói `DROZY DEV`: chỉ tensor số `.npz` (`~85–155 MB`, chặn cứng Người 1).
   - Gói `Người mới V3-4`: **tuyệt đối không đẩy video khuôn mặt thô** lên mây nếu chưa có chấp thuận bằng văn bản; chỉ trích **tensor đặc trưng ẩn danh (`.npz`)** trên PC trước khi đẩy lên GPU.
3. **Không commit lên GitHub:** `kaggle.json`, video/ảnh mặt gốc, tệp trọng số `.pt`/`.onnx`, hoặc dữ liệu thô (`DROZY/Cui/MRL/UTA/SEED-VIG/NTHU`). Chỉ lưu trên GitHub mã nguồn, cấu hình, báo cáo `.md`, bảng `.json`/`.csv` và biểu đồ tổng hợp.

---

## 6. Bảng Cổng Quyết định v3.1 (Đạt → Đi tiếp / Chưa đạt → Xử lý)

| Cổng | Điều kiện ĐẠT | Chưa đạt thì xử lý thế nào? |
|---|---|---|
| **V3-0 (Duyệt người + So mốc IR)** | Hoàn tất nhãn người cho Gói A/B/C; chốt bộ tìm mốc có độ phủ & đồng thuận cao nhất trên ảnh IR DROZY. | Sửa lỗi trích xuất có hệ thống trước khi chạy V3-1/V3-2. |
| **V3-1 (Bộ đọc mắt chuẩn PC)** | Trên 6 người `VAL` MRL: giảm tương đối `closed_miss_rate ≥ 30%` VÀ `Δopen_fpr ≤ +2pp` (kèm ổn định 3/3 seed). | Phân tích nhóm lỗi kính/tối/mắt híp trên `VAL` và bổ sung tăng cường IR / `NTHU-DDD` IR trước khi thay bộ đọc mắt. |
| **V3-2 (Pilot DROZY v3)** | Đo đủ 3 seed trên cùng 244 phút & 115 phút mắt mở + đối chứng dịch thời gian. | Chỉ dùng để chọn kiến trúc `A_net v3` và `C_eo_soft` mang sang V3-4, **không** dùng để tuyên bố thắng cuối. |
| **V3-4 (20–30 Người Mới — Cổng Quyết định)** | Hiệu chuẩn 5 phút tỉnh giảm chênh lệch `FPR` xuống `≤ 12–15%`; Trò `C_eo_soft` vượt `A_net v3` theo cổng lợi ích (`ΔAUC ≥ +0,015`, `ΔBA ≥ +0,020`, 3/3 seed > 0, đặc biệt trên mắt mở) → kiểm 1 lần trên 6–8 người giữ kín. | Nếu có đủ `O1/O2` + 20–30 người mà Trò `C` vẫn hòa `A_net v3`: kết luận trung thực rằng **hệ 2 tầng thuần camera PC + hiệu chuẩn nền tỉnh** đã chạm trần thị giác và bàn giao bản PC thuần camera! |
