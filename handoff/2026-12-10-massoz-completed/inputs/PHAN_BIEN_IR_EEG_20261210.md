# Phản biện độc lập: dự báo suy giảm tỉnh táo từ camera, có học từ thầy EEG/PVT

- **Kho:** `ngocle1811/ir-eeg-drowsiness-study`
- **Nhánh:** `codex/research-review-20261210`
- **Commit thực tế đã đọc:** `7933c91d643432b68812e28debac077253e3d4da`. Đã xác nhận bằng `git rev-parse HEAD` sau khi clone; khớp commit bàn giao.
- **Ngày review:** 10/12/2026.
- **Phạm vi:** chỉ đọc và đề xuất. Tôi không sửa nhãn hay kết quả, không huấn luyện mô hình và không dùng dữ liệu kiểm độc lập.

**Các thuật ngữ dùng trong báo cáo:**

| Thuật ngữ | Nghĩa |
|---|---|
| BA (độ đúng cân bằng) | Trung bình của tỷ lệ bắt được khoảng chậm và tỷ lệ nhận đúng khoảng không chậm. |
| AUC | Xác suất một khoảng chậm được chấm điểm cao hơn một khoảng không chậm. 0,5 là ngẫu nhiên. |
| AUC trong phiên | AUC tính riêng trong từng phiên có cả hai lớp, rồi lấy trung bình. Chỉ số này loại bỏ khác biệt giữa các phiên. |
| Nhóm "quá khứ chưa chậm" | Các thời điểm có trung bình phản ứng ở [t−60, t) dưới 450 ms. Chỉ trong nhóm này mới có "báo trước" thật sự. |
| Mốc bối cảnh (NUISANCE) | Mô hình chỉ dùng hai số: giây t trong phiên và số thứ tự phiên. Ở DROZY, số thứ tự phiên gắn với mức thiếu ngủ. |
| LOPO | Mỗi lượt giữ nguyên một người ngoài toàn bộ khâu học và chọn ngưỡng. |
| Thiếu không ngẫu nhiên | Mẫu bị loại vì một lý do có liên quan đến chính nhãn. |

---

## 1. Kết luận ngắn

**Kiểm quy trình: vững.**
- Tách người ở nhiều tầng là đúng.
- Chuẩn hóa và điền thiếu chỉ học từ nhóm học.
- Ngưỡng được chọn ở vòng trong.
- Có kiểm xóa và đầu độc dữ liệu tương lai cho camera, mắt và EEG.
- Code trong `tools/` khớp mã băm SHA-256 với code đã sinh kết quả.
- Tôi tự dựng lại nhãn PVT từ tệp phản ứng gốc, và quy tắc trong code đúng như mô tả.

**Kết quả "camera dự báo phản ứng chậm 30–60 giây tới": yếu hơn cách hồ sơ đang đọc.** Chưa đủ để gọi là dự báo. Ba bằng chứng có sẵn trong chính bảng kết quả:
1. Camera 36 số thua mốc bối cảnh về khả năng xếp hạng: AUC 0,673 so với 0,782, chênh **+0,109 [0,016; 0,250]** nghiêng về mốc bối cảnh. Mô hình KSS cố định theo phiên (điểm không đổi trong phiên) đạt BA 74,1%, cao hơn camera.
2. Ở nhóm quá khứ chưa chậm, AUC của camera là **0,523** trên 217 khoảng. Trên tập mở rộng 419 khoảng nó còn **0,424**, tức thấp hơn ngẫu nhiên. 19 trong 24 lần bắt đúng nằm ở nhóm vốn đã chậm.
3. Học lại không có 4 phiên lệch đồng bộ thì AUC trên 189 khoảng còn **0,499**.

Dữ liệu phù hợp với giải thích sau hơn là với "báo trước": camera nhận ra người hoặc phiên đang thiếu ngủ (đặc trưng là độ lệch so với phiên tỉnh đầu tiên), và nhận ra trạng thái chậm đang kéo dài.

**Học từ thầy: kết quả âm có đối chứng tốt. Đây là phần bảo vệ được.**
- Bốn thầy đều có khoảng chênh BA chứa 0.
- Có đủ các đối chứng: không thầy, xáo, dịch trong phiên, tỷ trọng thầy được chọn 0, làm mềm nhãn.
- Tôi bổ sung một lý giải cơ chế: AUC trong phiên của các thầy chỉ khoảng 0,46–0,51. Thầy gần như không mang thông tin về thời điểm trong phiên, nên không có gì để truyền cho việc báo trước.

**Triển khai thực tế: chưa có bằng chứng.**
- Bảng đo ESP32-P4 (`deployment/board_measurements_template.csv`) chỉ có dòng tiêu đề.
- Chưa có phép đo webcam thật hay toàn luồng trên phần cứng.

**Có nhiều thí nghiệm nhưng chưa có xác nhận độc lập.** 231 tổ hợp phương pháp và tập chấm đều tái dùng cùng 13 người đã phát triển.

---

## 2. Trả lời thẳng câu hỏi nghiên cứu

| Tầng | Mức hiện tại | Giữ, hạ hay sửa |
|---|---|---|
| Kiểm quy trình (dữ liệu quá khứ, tách người, ngưỡng) | Đạt mức bảo vệ được trong đồ án. | Giữ. Bổ sung các tệp bằng chứng còn thiếu trên GitHub (F10). |
| Kết quả âm của học từ thầy | Bảo vệ được như kết quả thăm dò có đối chứng. | Giữ. Thêm lý giải "thầy không có thông tin trong phiên" (F6). |
| Camera 36 số dự báo PVT | Thăm dò. Chưa vượt mốc bối cảnh, gần ngẫu nhiên khi xét báo trước. | **Hạ mức:** trình bày là "phát hiện trạng thái chậm hoặc thiếu ngủ cấp phiên", chưa phải "báo trước". **Sửa trước khi tin:** cần phép so giá trị tăng thêm so với thời gian và phiên (cải thiện 1). |
| Camera 43 số và sự kiện mắt | Thăm dò yếu. Nhãn chủ yếu do máy sinh; đặc trưng tính từ chính tín hiệu sinh nhãn. | Hạ mức. Không dùng 10/28 làm số chính. |
| KSS 120 giây | Thăm dò. Nhãn gần như trùng với việc phiên có dùng mốc của phiên trước hay không. | Hạ mức (F8). |
| Massoz | Chưa có kết quả cuối. Là bài toán khác với bài gốc. | Không kết luận thắng thua. |
| UL-DD | Chỉ là kế hoạch. Theo nguồn công khai đã đọc, chỉ có nhãn KSS. | Không xác nhận được đích PVT. |
| Triển khai thực tế | Không có số đo. | Không tuyên bố. |

**Tách các đích.**
- **KSS** là điểm tự báo cho cả phiên, được ghi trước phiên.
- **PVT** là thời gian phản ứng trong 30–60 giây tới.
- **O/nhận xét** là nhận xét của người quan sát.
- **Sự kiện mắt** ở đây là sự kiện do máy đề xuất. 44 sự kiện "người" đều là người chấp nhận ranh giới do máy đề xuất (`tools/forecast120_rescue/prepare_events.py:45`, nguồn `human_accepted_machine_boundaries`), không phải hai người chấm độc lập.
- **Ngủ sinh lý** chưa được đo trong phần nào.
- **Vùng chưa xem đang bị tính là âm:** `make_labels` gán 0 cho mọi dòng thuộc đoạn theo dõi sạch không gần sự kiện (`prepare_events.py:12`).

---

## 3. Bảng phát hiện theo mức nghiêm trọng

Mức chắc chắn: **Cao** nghĩa là tôi tính lại hoặc đọc trực tiếp từ bảng hay code. **TB** nghĩa là có bằng chứng nhưng cơ chế cần kiểm.

### A. Lỗi hoặc vấn đề đã chứng minh

**F1 — Mức: cao. Camera 36 không vượt mốc bối cảnh thí nghiệm. Chắc chắn: cao.**
- **Bằng chứng (trích từ `outputs/forecast36_diagnosis_20261210_run01/main/results.json`):**
  - `CONTROL_NUISANCE_LR` (định nghĩa ở `prepare_pvt.py:41`) đạt AUC 0,782, AUC theo người 0,860, AUC trong phiên 0,755.
  - `CAM36_LR` chỉ đạt 0,673, 0,733 và 0,667.
  - Chênh AUC +0,109 [0,016; 0,250] (`main/paired_differences.csv`).
  - `TEACHER_KSS` đạt 26/47 với 12/170 báo nhầm, BA 74,1%, dù điểm không đổi trong phiên.
  - Tôi dựng lại nhãn từ `camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv` cho mọi khoảng đủ điều kiện, t = 120–540 (264 khoảng). Tỷ lệ chậm: phiên 1 là 3/88, phiên 2 là 30/88, phiên 3 là 46/88. Theo KSS: KSS ≤5 là 9/120, KSS ≥6 là 70/144.
- **Ảnh hưởng:** điểm tổng hợp chủ yếu phản ánh mức thiếu ngủ của phiên. "66,7% BA" chưa chứng minh camera có thông tin dự báo riêng.
- **Cách kiểm:** chạy cải thiện 1. Lưu ý số thứ tự phiên không có khi chạy thật, nhưng giây t trong phiên (thời gian làm nhiệm vụ) thì có.

**F2 — Mức: cao. Chưa có khả năng báo trước chuyển chậm. Chắc chắn: cao.**
- **Bằng chứng:**
  - `within_session_diagnostics.csv`: AUC nhóm quá khứ chưa chậm của `CAM36_LR` là 0,523. Mốc bối cảnh đạt 0,750.
  - `expanded/results.json`: cùng chỉ số trên tập mở rộng là 0,424.
  - Báo trước khoảng mới chuyển chậm: 5/18 trên tập chính, 10/36 trên tập mở rộng.
  - Tại t = 120: bắt 1/4, báo nhầm 3/23.
  - Quy tắc "kéo dài" (quá khứ chậm thì tương lai chậm), tính từ số trong `BAO_CAO_CAN_CU.md` §2 (29 khoảng chậm kéo dài, 11 khoảng hồi phục): bắt 29/47, báo nhầm 11/170, BA 77,6%.
- **Ảnh hưởng:** câu "dự báo phản ứng chậm 30–60 giây tới" dễ bị hiểu là báo trước. Thực tế nhãn tự tương quan mạnh, và camera bắt chủ yếu trạng thái đã có.
- **Cách sửa:** báo cáo chỉ số trên nhóm quá khứ chưa chậm và AUC trong phiên như **chỉ số chính** của luận điểm "báo trước".

**F3 — Mức: cao. Kết quả trên tập mở rộng 419 khoảng không được nêu trong báo cáo chính. Chắc chắn: cao.**
- **Bằng chứng:**
  - `expanded/results.json`, `CAM36_LR`: bắt 47/95, báo nhầm 75/324, BA 63,2%, BA theo người 59,3%, AUC 0,616, AUC nhóm quá khứ chưa chậm 0,424.
  - `BAO_CAO_CAN_CU.md` §6 chỉ nêu phần chấm lại trên đúng 217 thời điểm cũ.
- **Ảnh hưởng:** con số chính (66,7%, 0,673) đến từ tập có chọn lọc thuận lợi hơn.
- **Cách sửa:** báo cả hai tập trong đồ án và nói rõ tập nào là chính.

**F4 — Mức: cao. Phễu chọn mẫu loại nhiều khoảng chậm. Chắc chắn: cao về số đếm, TB về cơ chế.**
- **Bằng chứng về số đếm:**
  - Dựng lại từ tệp phản ứng gốc: 264 khoảng (33 phiên, 13 người), 79 khoảng chậm.
  - Tập chính giữ 217/47. Trong 47 khoảng bị loại có **32 khoảng chậm (68%)**, so với 21,7% chậm ở phần được giữ.
  - Mất nhiều nhất ở người 4 (−9), người 5 (−9), người 6 (−8), người 8 (−4).
  - Kể cả tập mở rộng không đòi EEG, lưới 60 giây chỉ còn 224 khoảng với 50 khoảng chậm (`BAO_CAO_KIEM_CHUNG.txt` §2).
- **Bằng chứng về lý do loại** (`brow_mouth_eye_forecast_20261206_run01/code/build_dataset.py`, hàm `prepare`): sync, thiếu EEG cache, độ phủ camera hoặc mắt dưới 0,8, ít hơn 3 phản ứng.
- **Ảnh hưởng:**
  - Đây là thiếu không ngẫu nhiên.
  - Nếu mất mặt hoặc mắt là do buồn ngủ (cúi đầu, nhắm mắt), hệ thống thật sẽ không có điểm đúng lúc cần, còn tập chấm thì đã bỏ đi các lúc đó.
  - Tập chính camera-only còn bị yêu cầu có EEG của thầy quyết định.
- **Cách kiểm:** cải thiện 2b.

**F5 — Mức: TB. Biểu diễn 36 số được chọn sau khi xem kết quả ngoài, và 6 số mắt đã đủ thay. Chắc chắn: cao.**
- **Bằng chứng:**
  - `forecast120_research_20261209_run01/representation/results.json`: 8 biến thể trên cùng 217 khoảng có BA từ 57,2% đến 66,7%. Bản 36 số với hồi quy logistic là cao nhất và được dùng làm mốc so cho toàn lô chẩn đoán.
  - `EYE6` so với `CAM36`: chênh BA −0,3 [−10,0; +10,1], chênh AUC +0,052 [−0,065; +0,195].
  - Bản 36 hơn bản 10 số +8,9 điểm BA [3,0; 15,1]. Phép đảo dấu có hiệu chỉnh cho p = 0,094 (báo cáo tự nêu).
- **Ảnh hưởng:** 66,7% là ước lượng lạc quan. Chưa có căn cứ rằng 30 số miệng, đầu và lông mày có ích. Lợi ích đến từ đổi biểu diễn (chủ yếu thêm mắt), không đến từ thầy.
- **Cách sửa:** khóa ứng viên đơn giản nhất trước khi xác nhận, theo cải thiện 1.

**F6 — Mức: TB. Thầy hầu như không mang thông tin về thời điểm trong phiên. Chắc chắn: cao.**
- **Bằng chứng:**
  - AUC trong phiên của thầy (`BAO_CAO_CAN_CU.md` §7, `within_session_diagnostics.csv`): EEG 0,483, EOG 0,461, PVT 0,510, KSS 0,500.
  - Dịch vòng hướng dẫn trong phiên cho kết quả bằng hướng dẫn đúng: 25/47 so với 24/47.
- **Ảnh hưởng:** chưng cất chỉ có thể truyền thông tin cấp phiên, thứ camera đã có qua mốc nền cá nhân. Đây là lý do cơ chế cho kết quả âm. Mở rộng lưới thầy, tỷ trọng hay mô hình trên cùng dữ liệu khó đổi được kết luận.
- **Cách sửa:** dừng mở rộng nhánh thầy cho đích này.

**F7 — Mức: TB. Sự kiện mắt: nhãn và đặc trưng cùng sinh từ một tín hiệu, và vùng chưa xem bị tính là âm. Chắc chắn: cao.**
- **Bằng chứng về tính vòng tròn:**
  - Nhãn máy là đoạn có `p_closed_pair ≥ 0,20` và đỉnh ≥ 0,35 (`tools/machine_event_forecast/core.py:43-60`).
  - 13 số mắt của camera 43 gồm `mean(p≥0,2)`, `mean(p≥0,35)`, giá trị max, giá trị p cuối… của chính `p_closed_pair` (`core.py:62-79`).
  - Trong 123 sự kiện tham chiếu có 98 sự kiện máy.
- **Bằng chứng về vùng chưa xem:** khoảng thời gian chưa ai xem được gán 0 (`prepare_events.py:12`).
- **Bằng chứng về độ tập trung:** 44 sự kiện thuộc người 4 (40), người 7 (2), người 9 (2). Trong 28 sự kiện được chấm, 25 thuộc người 4.
- **Bằng chứng về chính sách báo:** `alarm_gap_comparisons.csv` cho `CAM43_LR` bắt 10/28 → 7/28 (nối ngắt ≤3 s) → 6/28 (gộp đợt ≤10 s). Báo nhầm 3,9 → 2,9 → 2,4 lần mỗi giờ "âm theo máy".
- **Ảnh hưởng:** con số đo khả năng dự đoán lại bộ gán nhãn máy của một người, không phải dự báo nhắm mắt do buồn ngủ ở người mới.
- **Cách sửa:** chỉ trình bày như phép thử khả thi. Nếu giữ đích này, cần nhãn hai người độc lập trên các khoảng được chọn liên tục (đề xuất đã có ở `BAO_CAO_KIEM_CHUNG.txt` mục 4 phần đề xuất).

**F8 — Mức: TB. KSS 120 giây: nhãn gần trùng với loại mốc nền. Chắc chắn: cao.**
- **Bằng chứng:**
  - `kss_rolling_runtime_20261209_run01/references.json` lấy mốc nền từ phiên sớm nhất của mỗi người.
  - Đối chiếu KSS trong `s0_dev_rt_events.csv`: phiên tự làm mốc gồm 2 cao và 12 thấp; phiên dùng mốc của phiên trước gồm 18 cao và 4 thấp (tính cả người 1 theo bảng của tác tử phụ; 13 người tôi tự kiểm).
  - Một quy tắc không cần nhìn mặt, "báo nếu không phải phiên mốc", đã đạt 18/20 phiên cao với 4/16 phiên thấp.
  - `summary.json`: mô hình học trên cửa sổ trượt đạt 16/20 cao với 1/16 thấp khi tính "có báo ít nhất một lần", nhưng tại giây 120 chỉ đạt 4/20.
- **Ảnh hưởng:** kết quả KSS không tách được "mặt buồn ngủ" khỏi "phiên này khác ngày tỉnh". Triển khai thật cần một phiên hiệu chỉnh lúc tỉnh.
- **Cách sửa:** thêm mốc so "chỉ loại mốc nền". Báo cáo kết quả riêng theo loại mốc.

**F9 — Mức: TB. Tài liệu mâu thuẫn và có văn bản kết quả viết sẵn. Chắc chắn: cao.**
- **Bằng chứng:**
  - `outputs/massoz_forecast120_20261210_run01/TRANG_THAI_SO_SANH.md:3` ghi "chưa khởi chạy huấn luyện", trong khi `execution_v1` và `SNAPSHOT_STATUS.json` cho thấy người 2–12 đã xong, người 13–14 đang chạy.
  - `execution_v1/report.py:59` chứa sẵn câu "Đã chạy xong cả 13 lượt", và hàm này ghi đè README.
  - `plans/20261210_ul_dd_evaluation_update/protocol_draft.json` gọi bản chuyển Massoz là "chưa khóa".
  - `ir_eeg_poc/README.md:7` còn nói "mô hình tốt nhất là mốc 247 cửa sổ" (nhánh cũ).
- **Ảnh hưởng:** người đọc dễ lấy trạng thái cũ, hoặc lấy câu viết sẵn làm kết quả.
- **Cách sửa:** gắn nhãn "lịch sử" cho tài liệu cũ. `report.py` chỉ được ghi câu "đã xong" khi có `training_completion.json`.

**F10 — Mức: thấp đến TB. Bằng chứng trên GitHub không đủ để tính lại. Chắc chắn: cao.**
- **Bằng chứng:**
  - Báo cáo chẩn đoán dẫn tới 4 tệp không có trong repo: `common217_reaction_audit_v2.csv` (hai lần), `all217_camera_prefix_checks.csv`, `learning/design.json`.
  - Báo cáo cứu nhãn thiếu `dien_bien_bon_phien.png`.
  - Không có `predictions.npz`, `common217.npz` hay `folds/`, nên không tính lại được AUC hay khoảng bất định từ GitHub.
  - `final_verification.json` ghi "32 link đã kiểm". Điều đó đúng ở máy gốc nhưng không đúng ở bản xuất.
- **Ảnh hưởng:** người ngoài chỉ kiểm được số học tổng hợp.
- **Cách sửa:** xuất bảng dự báo theo mẫu (mã mẫu, người, t, y, điểm, ngưỡng). Bảng này không chứa ảnh hay tín hiệu gốc.

**F11 — Mức: thấp. Lỗi điều phối của Massoz. Chắc chắn: cao.**
- **Bằng chứng:** `execution_v1/train.py:91` gọi `torch.set_num_interop_threads` trong worker dùng lại, gây lỗi ở lượt chạy gốc (`EXECUTION_NOTE.md`). Lỗi chỉ được vá ở khâu điều phối (`resume_pending.py`).
- **Ảnh hưởng:** có rủi ro trộn lượt cũ và lượt mới. `complete()` chỉ kiểm tệp có tồn tại; tệp kết quả từng lượt không ghi mã code hay cờ cũ/mới.
- **Cách sửa:** ghi mã băm code và cờ cũ/mới vào từng tệp kết quả lượt. Chạy lại một lượt cũ để so.

### B. Rủi ro cần kiểm

**R1 — Mức: cao. Nhãn ở 4 phiên lệch đồng bộ kích thích. Chắc chắn: TB.**
- **Bằng chứng:**
  - `sync_audit.csv`, các phiên 5-2, 7-3, 8-3, 9-3: lệch mốc kích thích ở phân vị 95 là 677, 151, 33, 862 ms, trong khi lệch mốc phản ứng chỉ 2–5 ms.
  - EDF có nhiều cạnh lên hơn số kích thích trong CSV (ví dụ 112 so với 94).
  - Bốn phiên này chứa 21/47 khoảng chậm. Học lại không có chúng thì AUC còn 0,499 (`matched_cohort_metrics.csv`).
- **Ảnh hưởng:** thời gian phản ứng được tính bằng mốc phản ứng trừ mốc kích thích, cả hai lấy từ CSV. Nếu mốc kích thích trong CSV lệch thì vài phản ứng "dài" có thể là lỗi đo. Đồng thời tín hiệu học của mô hình phụ thuộc vào vài phiên.
- **Cách kiểm:** cải thiện 2a. Không sửa nhãn trong lượt này.

**R2 — Mức: TB. Mốc nền cá nhân lấy từ phiên tỉnh. Chắc chắn: cao về cơ chế.**
- **Bằng chứng:**
  - `references.json`: mốc nền lấy từ 120 giây đầu của phiên sớm nhất. Người 7 và 9 không có phiên 1 nên dùng phiên 2.
  - `CONTROL_FROZEN36_TREE` (giữ nguyên vector camera đầu phiên cho cả phiên) đạt 27/47 với 19 báo nhầm, BA 73,1%, cao hơn camera động.
- **Ảnh hưởng:** mốc nền có tính nhân quả theo thời gian thật, nhưng là nguồn chính của thông tin cấp phiên. Triển khai cần một phiên hiệu chỉnh lúc tỉnh, và với người 7, 9 ý nghĩa mốc nền khác những người còn lại.
- **Cách kiểm:** báo cáo riêng theo loại mốc nền. Thêm đối chứng "không mốc nền".

**R3 — Mức: TB. Kiểm xóa tương lai chưa phủ khâu dò điểm mặt và xác suất mắt. Chắc chắn: TB.**
- **Bằng chứng:**
  - Các kiểm ở `camera.py:38-49` và `prepare.py:152-165` chỉ thay dữ liệu sau t trong vết điểm mặt và xác suất mắt đã tính sẵn (`p1_fullface/traces`, `eye_cache`).
  - Nếu bộ dò điểm mặt hoặc bộ đọc mắt có làm mượt hai chiều khi sinh vết, các phép kiểm này không phát hiện được.
- **Cách kiểm:** chạy lại bộ dò trên video bị cắt tại t cho 5–10 thời điểm, rồi so từng khung.

**R4 — Mức: TB. Thống kê với 13 người. Chắc chắn: cao.**
- **Bằng chứng:**
  - `analyze.py` dùng bootstrap phân vị theo người (20.000 lần), có điều kiện trên dự báo đã học và không học lại.
  - Với 13 cụm, khoảng loại này thường hẹp hơn thực tế.
  - Có hơn 200 phép so, chỉ nhóm 4 thầy chính được hiệu chỉnh.
- **Cách sửa:** với các phép so khóa trước, dùng kiểm hoán vị đảo dấu theo người (2¹³ = 8.192 tổ hợp, tính được chính xác). Báo thêm số người cải thiện và số người xấu đi.

**R5 — Mức: TB. Chuỗi mắt của tác giả Massoz chưa chứng minh chỉ dùng quá khứ, và có thể trùng người với dữ liệu học của bộ đọc mắt. Chắc chắn: TB.**
- **Bằng chứng:**
  - `execution_v1/data.py:91-93` giả định hàng j ứng với thời điểm (j+1)/30 giây.
  - `published_sequence_audit.json`: phiên 2-2 chỉ có 9.401 khung nguồn (15 fps) nhưng tệp vẫn có 18.000 hàng. Không có tài liệu mô tả cách lấy mẫu lại.
  - Bộ đọc mi mắt của tác giả học trên ảnh của 11 người thuộc chính tập dữ liệu buồn ngủ (`TRANG_THAI_SO_SANH.md` mục 3).
- **Ảnh hưởng:** nhánh chuỗi tác giả không dùng để khẳng định hệ thống chỉ biết quá khứ (hồ sơ cũng đã nói vậy).
- **Cách kiểm:** quét độ trễ (tương quan chéo) giữa chuỗi tác giả và hình học mi mắt; xác định 11 người đó là ai.

**R6 — Mức: thấp. Ngưỡng chọn từ mô hình vòng trong học trên khoảng 8 người, rồi áp cho mô hình học trên 12 người. Chắc chắn: cao.**
- **Bằng chứng:** `engine.py:279-290`.
- **Ảnh hưởng:** phân bố điểm của hai mô hình khác nhau. Báo nhầm thực tế 30/170 (17,6%), vẫn trong ngân sách. Với Massoz, ngưỡng còn lấy từ các checkpoint dừng sớm trên chính người vòng trong, nên so với hồi quy logistic không đối xứng.
- **Cách sửa:** báo FPR thực tế theo người (đã có), và nói rõ điểm này trong phần giới hạn.

### C. Thiếu bằng chứng

| Hạng mục | Tình trạng |
|---|---|
| Phần cứng ESP32-P4 và webcam thật | Không có số đo (template rỗng). Chưa có phép chạy toàn luồng. |
| Kết quả cuối Massoz | `final_results_present: false`. Người 13–14 đang chạy tại mốc chép. |
| UL-DD | Kế hoạch chưa khóa (`locked: false`, `final_selected_endpoint: null`). Theo bản tóm tắt arXiv (https://arxiv.org/abs/2507.13403v1, tác tử phụ đã đọc), dữ liệu có KSS mỗi 4 phút, không nêu PVT hay EEG. Gói dữ liệu được cấp chưa được kiểm kê. |
| Kiểm nhãn từng khoảng và kiểm 217 đặc trưng camera | Tệp được dẫn không có trên GitHub (F10). |
| Nhãn mắt độc lập | Không có. |

---

## 4. Trả lời các câu kiểm phương pháp

**Đầu vào camera có chỉ dùng thông tin trước t không?**
Có, với các khâu đã kiểm:
- Đặc trưng cửa sổ dùng làm mượt mũ một chiều và phân vị trong cửa sổ (`tools/kss_causal_prefix/build_data.py:17-40`).
- Mốc miệng lấy từ 720 mẫu hợp lệ đầu phiên; điểm chỉ được xuất khi mốc đã sẵn sàng trước t (`camera.py:25-28`).
- Mốc cá nhân lấy từ phiên sớm hơn.
- Có kiểm cắt và đầu độc tương lai: 87 điểm ở `causal_feature_checks.json`. `final_verification.json` ghi 217 bộ 30 số khớp chính xác.
- EEG, ECG và EMG dùng `sosfilt` một chiều, có kiểm đầu độc (`prepare_pvt.py:64-67`).

Chưa phủ khâu sinh vết điểm mặt và xác suất mắt (R3).

**Nhãn PVT có dựng đúng không?**
Đúng như mô tả: kích thích từ t+30, phản ứng xong trước t+60, phản ứng ≥100 ms, ít nhất 3 phản ứng, trung bình ≥450 ms (`prepare.py:9-13`, `prepare_pvt.py:48-49`). Tôi dựng lại độc lập từ tệp gốc:
- Quy tắc "phản ứng phải xong trước t+60" chỉ loại 13 kích thích trên 264 khoảng.
- Thời gian phản ứng trung bình của 13 kích thích đó là 0,413 s, không chậm hơn mức chung, và chỉ đổi 1 nhãn (phiên 14-3, t = 360). Vì vậy quy tắc này không tạo lệch có hệ thống.
- Mỗi khoảng có 3–8 phản ứng, phần lớn 4–5. Nhãn nhạy với từng phản ứng: 28/217 khoảng đổi nhãn khi bỏ một phản ứng (hồ sơ đã nêu).
- Lý do loại mẫu: xem F4.
- Mốc thời gian kích thích ở 4 phiên: xem R1.

**Rò rỉ giữa các tầng?**
Không thấy:
- Người được giữ ngoài không có mặt trong khâu học, chuẩn hóa, điền thiếu, ngưỡng hay chọn tỷ trọng (`engine.py:71-77`, `206`, `222-248`, `279-306`).
- Có 6.474 phép kiểm tập rời nhau.
- Bộ đọc mắt ResNet18 dùng trọng số học từ MRL (bộ dữ liệu ngoài), nên không rò rỉ.

Rủi ro trùng người chỉ nằm ở nhánh chuỗi tác giả Massoz (R5).

**So 10, 36, 6 số mắt và 43 số có công bằng không?**
- 10, 30, 36 số và 6 số mắt dùng cùng 217 mẫu, cùng cách chia, cùng chính sách ngưỡng, cùng đầu vào khi chạy (đều cần mốc cá nhân). So được với nhau.
- 43 số dùng cho đích sự kiện mắt, với nhãn, ngưỡng (ngân sách báo mỗi giờ âm theo máy) và tập chấm khác. **Không so ngang** với 36 số.
- Lợi ích 10 → 36 đến từ thay biểu diễn (chủ yếu thêm mắt), không đến từ thầy.

**Ba hệ thầy, trò, camera + PVT thật có bị lẫn không?**
Code và báo cáo tách đúng. Thầy PVT đạt 35/47. Camera dùng PVT thật khi chạy đạt 31/47 với 29/170 báo nhầm, chênh BA +7,7 [3,0; 12,9]; hệ này cần PVT khi chạy nên không phải sản phẩm. Trò học PVT đạt 24/47.

Các đối chứng đã có: không thầy, xáo 5 lần, dịch vòng trong phiên, tỷ trọng bằng 0 được phép chọn, làm mềm nhãn, mốc bối cảnh. Còn thiếu: **camera kết hợp bối cảnh so với chỉ bối cảnh** (cải thiện 1).

**Các chỉ số đã báo đủ chưa?**
- Đã có BA gộp, BA theo người (63,7%), AUC, số đếm bắt, bỏ sót và báo nhầm, tại t = 120, và khoảng mới chuyển chậm.
- Nhánh PVT không đổi tỷ lệ sai theo cửa sổ thành số lần mỗi giờ.
- Nhánh sự kiện mắt báo theo "giờ âm theo máy" và có nói rõ mẫu số. Tuy vậy, tính trên toàn thời gian theo dõi thì có 49 lần báo, phần lớn không được chấm.

**Khoảng bất định đã đủ chưa?**
- Có lấy lại nguyên người.
- Chưa tính bất định do chọn phương pháp, và 13 cụm là ít (R4). Hồ sơ tự nêu cả hai điểm này.

**Kết quả nào còn đứng sau các đối chứng?**
- 36 hơn 10 số (khoảng không chứa 0, nhưng có chọn sau khi xem kết quả).
- PVT quá khứ dùng trực tiếp có thêm thông tin.
- Kết quả âm của học từ thầy.

Không còn đứng: "camera có thông tin dự báo vượt bối cảnh phiên".

**Massoz giữ gì, đổi gì so với bài gốc?**
- **Giữ:** kiến trúc CNN 1 chiều nhiều thang thời gian, tốc độ học, dropout, seed.
- **Đổi:**
  - Đích thành PVT [t+30, t+60) với trung bình thô ≥450 ms. Bài gốc dùng trung bình điều hòa đã chuẩn hóa quanh thời điểm hiện tại và bỏ vùng 400–500 ms.
  - Đầu vào 120 giây chia hai nửa.
  - Bỏ tăng cường dữ liệu và cân bằng mẫu; số epoch 60/10 thay vì 200/20.
  - Cách chia đổi thành LOPO trên 13 người.
  - Hình học mi mắt lấy từ điểm mặt.

`protocol.json` ghi đúng `not_original_Massoz_reproduction: true`. Không so ngang với số trong bài gốc.

**UL-DD có đúng loại đáp án không?**
Theo nguồn công khai thì không: chỉ có KSS. UL-DD không xác nhận được đóng góp dự báo PVT. Kế hoạch cũng tự nêu điều này (`KE_HOACH_DANH_GIA_UL_DD.md`).

**Code, báo cáo và trạng thái có nhất quán không?**
- Code nhánh chẩn đoán khớp mã băm.
- Tài liệu trạng thái mâu thuẫn nhau (F9). Link bằng chứng thiếu (F10).

**Phần cứng và webcam đã kiểm đến đâu?**
Chưa có.

---

## 5. Kết luận được dữ liệu hỗ trợ và kết luận đang nói quá

| Kết luận | Đánh giá | Căn cứ |
|---|---|---|
| Quy trình chỉ dùng quá khứ và tách người, với các khâu đã kiểm | **Được hỗ trợ** | Kiểm cắt và đầu độc, kiểm tập rời nhau, mã băm khớp |
| Học từ 4 thầy chưa cải thiện camera 36 | **Được hỗ trợ** (thăm dò) | Khoảng chênh BA của cả 4 thầy chứa 0; xáo và dịch trong phiên cho kết quả tương đương |
| PVT quá khứ chứa thông tin cho PVT tương lai | **Được hỗ trợ** | Chênh BA +7,7 [3,0; 12,9]; quy tắc kéo dài đạt BA 77,6% |
| Thêm 6 số mắt vào biểu diễn cải thiện so với 10 số | **Hỗ trợ một phần** | +8,9 [3,0; 15,1], nhưng chọn sau 8 biến thể; p = 0,094 sau hiệu chỉnh |
| "Camera dự báo phản ứng chậm trong 30–60 giây tới" | **Nói quá** nếu hiểu là báo trước | Thua mốc bối cảnh về AUC; nhóm quá khứ chưa chậm có AUC 0,52 (tập chính) và 0,42 (tập mở rộng) |
| "Camera 36 đạt BA 66,7%" là hiệu năng đại diện | **Nói quá** | Tập mở rộng cho 63,2%, BA theo người 59,3%; 32/79 khoảng chậm bị loại trước khi chấm |
| 36 số là cấu hình tốt hơn 6 số mắt | **Không được hỗ trợ** | Chênh khoảng 0, khoảng rộng ±10 điểm |
| Camera 43 bắt 10/28 sự kiện mắt | **Nói quá** | Phụ thuộc chính sách báo (7/28, 6/28); 25/28 sự kiện thuộc một người; nhãn và đặc trưng cùng nguồn; vùng chưa xem bị tính âm |
| KSS 120 giây phân biệt phiên buồn ngủ từ mặt | **Nói quá** | Quy tắc chỉ dựa vào loại mốc nền đã đạt 18/20 với 4/16 |
| EEG "không có ích" | **Hồ sơ không nói vậy, và đúng là không nên nói** | Chỉ là các bộ đặc trưng và mô hình đã thử |
| Có xác nhận độc lập hoặc sẵn sàng triển khai | **Không được hỗ trợ** | Chưa có người mới, chưa có phần cứng |

---

## 6. Đề xuất: tối đa ba cải thiện, xếp theo giá trị kỳ vọng trên chi phí

**Đã thử và không đề xuất lại:** thầy EEG mới (đổi đặc trưng, lịch sử 120 giây, cây), RBF, tỷ trọng thầy, xáo nhiều seed, dịch trong phiên, tăng cửa sổ của cùng người, quan sát dài (nhánh Phong), đổi định nghĩa nhãn (400/500 ms, trung vị), bỏ nhãn nhạy khỏi tập học.

**Nhận định chung:**
- **Chưa có cải thiện thuật toán nào đủ căn cứ.** Nút thắt nằm ở thiết kế đánh giá và dữ liệu, không nằm ở mô hình.
- Không nên thêm biểu diễn mắt hay thời gian phức tạp hơn, hay thêm thầy, trước khi qua được cổng của cải thiện 1.
- Nếu cần chọn, **giữ camera đơn giản**: 6 số mắt, hoặc 36 số đã khóa, cộng thời gian trong phiên.

### Cải thiện 1. Kiểm giá trị tăng thêm so với bối cảnh

Giá trị cao nhất, chi phí thấp nhất.

- **Điểm nghẽn có bằng chứng:** F1, F2, F3. Toàn bộ luận điểm "dự báo" chưa được tách khỏi mức thiếu ngủ của phiên, thời gian làm nhiệm vụ và tính kéo dài của trạng thái chậm.
- **Thay đổi cụ thể:** khóa trước một danh sách ngắn, không thêm biến thể:
  - Mốc B0: chỉ t trong phiên. Có sẵn khi chạy thật.
  - Mốc B1: t cộng số thứ tự phiên. Chỉ là cận bối cảnh.
  - Mốc B2: vector camera cố định từ đầu phiên.
  - Hai cấu hình thử: `EYE6 + t` và `CAM36 + t`, cùng hồi quy logistic C = 0,3, cùng cách chia, cùng chính sách ngưỡng 20%.
  - Chấm trên **cả hai tập**: 217 khoảng và tập mở rộng 419 khoảng, đều khai báo trước.
- **Vì sao có thể giúp:** đây là phép phân biệt giả thuyết. Hoặc camera có tín hiệu theo thời điểm, hoặc nó chỉ thay cho bối cảnh. Câu trả lời quyết định có nên đầu tư thu dữ liệu cho đích PVT hay không.
- **Chỉ số chính** (khóa trước):
  1. Chênh AUC trên nhóm quá khứ chưa chậm, `CAM + t` so với B0.
  2. Chênh AUC trong phiên, trên các phiên có cả hai lớp.
- **Chỉ số phụ:** số đếm bắt, báo nhầm, khoảng mới chuyển chậm và BA theo người, ở ngân sách 20%.
- **Kiểm định:** hoán vị đảo dấu theo người, tính chính xác, cộng bootstrap theo người.
- **Đối chứng tối thiểu:** B0, B1, B2, và `CAM` khi trộn thứ tự thời gian trong phiên (giữ phân bố, phá thứ tự).
- **Dữ liệu và chi phí:**
  - Dùng các tệp đã có ở máy gốc: `common217.npz`, `expanded_eyeok.npz`. Không cần nhãn mới.
  - Vài giờ CPU.
- **Tiêu chí thành công:**
  - Cả hai chỉ số chính đều dương trên **cả hai tập**.
  - Khoảng 95% theo người không chứa 0, và p đảo dấu < 0,05 cho chỉ số 1.
  - Ít nhất 8/13 người cải thiện.
  - Không dồn vào một người: bỏ từng người ra vẫn dương.
- **Điều kiện dừng:**
  - Nếu không đạt: ghi kết luận "đặc trưng camera hiện tại chưa cho thấy thông tin dự báo vượt thời gian và phiên trên DROZY".
  - Khi đó chuyển đóng góp chính sang "quy trình kiểm chặt cộng kết quả âm của học từ thầy cộng phát hiện trạng thái cấp phiên".
  - Dừng mọi biến thể đặc trưng và thầy trên 13 người này.
  - Không thử thêm cấu hình để "cứu".

### Cải thiện 2. Kiểm hợp lệ của nhãn và phễu chọn mẫu

Chi phí thấp, cần dữ liệu gốc ở máy.

- **Điểm nghẽn có bằng chứng:** R1 (21/47 khoảng chậm nằm ở 4 phiên lệch kích thích; bỏ chúng thì AUC còn 0,499) và F4 (32/79 khoảng chậm bị loại trước khi chấm).
- **Thay đổi cụ thể:**
  - **(2a) So từng kích thích ở mọi phiên.** So thời gian phản ứng trong CSV với thời gian phản ứng từ kênh PVT trong EDF (cạnh lên → cạnh xuống). Liệt kê các phản ứng ≥ 1 s và xem chúng có trùng với kích thích không có cạnh EDF trong vòng 50 ms hay không. Báo tỷ lệ khoảng chậm có ít nhất một phản ứng nghi lệch.
  - **(2b) Bảng phễu 264 → 217.** Lập bảng theo lý do loại × nhãn × người. Ước lượng xem lỗi mất mặt hoặc mất mắt có tập trung ở khoảng chậm không.
  - **(2c) Chấm theo "ý định chạy" trên toàn 264 khoảng.** Khoảng thiếu camera được tính là không báo. Quy tắc này khóa trước.
- **Vì sao có thể giúp:** nếu nhãn ở 4 phiên là lỗi đo, kết quả chính đang dựa trên nhiễu. Nếu mất dữ liệu tập trung lúc buồn ngủ, hiệu năng thực tế thấp hơn bảng hiện tại. Cả hai đều quyết định cách viết giới hạn.
- **Cách chấm công bằng:**
  - **Không sửa nhãn lịch sử.**
  - Nếu (2a) cho thấy lệch, báo cáo song song hai bộ nhãn. Quy tắc dùng mốc thời gian EDF phải được khóa **trước** khi nhìn điểm mô hình, và áp như nhau cho mọi phương pháp.
  - Không bỏ mẫu khó.
- **Tiêu chí:**
  - Nếu dưới 5% khoảng chậm có phản ứng nghi lệch: coi nhãn đạt, đóng câu hỏi nhãn.
  - Nếu từ 5% trở lên: nêu là giới hạn chính và chạy lại một lần cải thiện 1 trên bộ nhãn song song.
  - Nếu (2c) làm BA giảm trên 5 điểm: đưa con số đó vào đồ án như hiệu năng thực tế ước lượng.
- **Điều kiện dừng:** sau một lượt. Không lặp lại để tìm định nghĩa nhãn đẹp hơn.

### Cải thiện 3. Xác nhận độc lập với đúng loại đáp án

Giá trị cao nhất, chi phí cao. Chỉ làm sau khi có kết quả của cải thiện 1 và 2.

- **Điểm nghẽn có bằng chứng:** toàn bộ 231 tổ hợp tái dùng 13 người. UL-DD theo nguồn công khai chỉ có KSS, nên không kiểm được đích PVT. Người 1 cũng đã được dùng ở các nhánh KSS (`holdout_history_audit.md`, `references.json`).
- **Thay đổi cụ thể:**
  - **(3a) Kiểm kê UL-DD trước** (vài giờ). Xác nhận gói dữ liệu có thời gian phản ứng hay không. Nếu chỉ có KSS, dùng UL-DD **cho một đóng góp khác, ghi rõ là khác**: phát hiện KSS cấp đoạn, với mô hình và ngưỡng khóa trước. Không đổi sang KSS chỉ để có điểm, và không chọn mô hình trên UL-DD.
  - **(3b) Nếu cải thiện 1 qua cổng:** thu một tập nhỏ có PVT. Gợi ý: 8–12 người mới, mỗi người một phiên hiệu chỉnh lúc tỉnh và một phiên thiếu ngủ hoặc làm khuya, PVT 10 phút liên tục. Video IR hoặc webcam đồng hồ với log kích thích (ví dụ cảm biến quang trên màn hình, hoặc log cùng đồng hồ). Chấm bằng mô hình, ngưỡng và tiêu chí đã khóa từ cải thiện 1.
- **Đối chứng tối thiểu:** mốc chỉ dùng t trong phiên, và mốc chỉ dùng loại phiên (tỉnh hay thiếu ngủ).
- **Tiêu chí thành công:**
  - BA theo người và chênh AUC trong phiên so với mốc t đều dương, với khoảng theo người không chứa 0.
  - Báo cả số đếm và kết quả tại t = 120.
  - Với 8–12 người, khoảng sẽ vẫn rộng. Nên gọi đây là **xác nhận khả thi**, không phải chứng minh hiệu quả.
- **Điều kiện dừng:** nếu cải thiện 1 không qua cổng, không thu dữ liệu PVT cho luận điểm báo trước. Khi đó tập mới, nếu có, nên nhắm đích "phát hiện trạng thái hiện tại". Nếu chọn đích nhắm mắt, cần hai người chấm độc lập trên các khoảng chọn liên tục, có cả khoảng không có sự kiện.

### Kế hoạch ưu tiên

| Bước | Việc | Thời gian ước lượng | Đi tiếp nếu | Dừng hoặc chuyển nếu |
|---|---|---|---|---|
| 0 | Ghi tệp khóa trước cho cải thiện 1 và 2 (mốc, chỉ số, kiểm định, ngưỡng thành công). Sửa trạng thái tài liệu (F9). | ½ ngày | Tệp khóa có mã băm và ngày | — |
| 1 | Cải thiện 2a và 2b: kiểm nhãn và phễu | 1–2 ngày | Biết bộ nhãn nào dùng cho bước 2; có bảng phễu | Lệch ≥5%: chạy bước 2 trên cả hai bộ nhãn, không chọn bộ đẹp hơn |
| 2 | Cải thiện 1 cộng 2c: giá trị tăng thêm và chấm theo ý định chạy | 1 ngày | Đạt cổng trên cả hai tập | Không đạt: viết kết luận hạ mức, dừng biến thể trên DROZY, chuyển sang bước 4 |
| 3 | Kiểm kê UL-DD (3a) | Vài giờ | Có PVT: thiết kế xác nhận PVT | Chỉ có KSS: khóa nhánh KSS riêng hoặc bỏ |
| 4 | Viết đồ án | — | Đóng góp chính = quy trình kiểm chặt + kết quả âm có đối chứng + giới hạn đo được | — |
| 5 | Thu dữ liệu độc lập có PVT (3b) | Nhiều tuần | Chỉ khi bước 2 đạt cổng | — |

---

## 7. Đã kiểm và chưa thể kiểm

### Đã kiểm trong lượt review này

- Clone đúng nhánh và commit `7933c91`. Chạy `verify_pack.py`: `passed`, không lỗi. Bộ này chỉ kiểm mã băm, cú pháp, link chính và số học tổng hợp.
- Đọc theo thứ tự: README, METHODS_RESULTS, CODE_EVIDENCE_MAP, SNAPSHOT_STATUS, REPRODUCIBILITY, VALIDATION và TEST_RESULTS.
- Đọc code dòng theo dòng:
  - `tools/forecast36_diagnosis/engine.py`, `prepare.py`, `run.py`, `analyze.py`
  - `tools/forecast120_research/common.py`, `prepare_pvt.py`, `camera.py`
  - Hàm `prepare` của `build_dataset.py`
  - Hàm `series` và `window` của `kss_causal_prefix/build_data.py`
  - `machine_event_forecast/core.py` (nhãn và đặc trưng mắt)
  - `forecast120_rescue/prepare_events.py` (gán nhãn sự kiện)
  - Hàm `author_window` và `run_fold` của Massoz
- So mã băm của 10 tệp code chẩn đoán với `final_verification.json`: khớp cả ở `tools/` và `code_snapshot/`.
- **Tự tính lại từ tệp phản ứng gốc:** nhãn PVT trên 264 khoảng; ảnh hưởng của quy tắc cắt ở biên t+60; phân bố khoảng chậm theo phiên và theo KSS; phễu 264 → 217 theo người.
- Trích và đối chiếu số từ `main/results.json`, `expanded/results.json`, `paired_differences.csv`, `within_session_diagnostics.csv`, `matched_cohort_metrics.csv`, `learning_results.csv`, `representation/results.json`, `alarm_gap_comparisons.csv`, `sync_audit.csv`, `published_sequence_audit.json`, `protocol_draft.json`.
- Kiểm các link tương đối trong 6 báo cáo chính.
- **Nhờ hai tác tử phụ đọc song song**, và tôi kiểm lại các điểm then chốt:
  - Nhánh Massoz `execution_v1` và kế hoạch UL-DD. Tác tử phụ đọc bản tóm tắt arXiv của UL-DD; các trang Zenodo và Nature không tải được.
  - Nhánh cứu nhãn mắt và KSS chạy trượt.

### Chưa thể kiểm

- **Chạy lại huấn luyện hoặc dự báo.** Repo không có `common217.npz`, `predictions.npz`, `folds/`, video, EDF hay trọng số. Vì vậy **chưa tính lại được AUC hay khoảng bất định**; mọi AUC và khoảng ở trên là số đã lưu.
- **Các bộ kiểm đơn vị trong `TEST_RESULTS.json`.** Không chạy được vì môi trường của tôi thiếu SciPy. Tôi không coi kết quả đã lưu của chúng là đã tái lập.
- So từng kích thích giữa CSV và EDF (R1). Cần EDF.
- Lý do loại cụ thể của từng khoảng trong phễu 264 → 217. Cần `inventory.json` hoặc dữ liệu gốc.
- Bộ dò điểm mặt và bộ đọc mắt có nhìn trước hay không (R3).
- Kết quả cuối Massoz; chuỗi tác giả có nhân quả hay không; trùng người với bộ đọc mi mắt.
- Nội dung gói UL-DD được cấp.
- Phần cứng ESP32-P4 và webcam thực tế.
- Các tệp bằng chứng bị thiếu ở F10.

**Không gọi bất kỳ phần nào ở trên là tái lập toàn bộ thí nghiệm.** Đọc JSON, chạy `verify_pack.py` và dựng lại nhãn chỉ kiểm được tính nhất quán, cùng một phần quy tắc dữ liệu.

**Tài liệu khoa học:** các đề xuất dựa trên bằng chứng trong repo, không dựa trên tài liệu mới. Nguồn ngoài duy nhất được đọc là bản tóm tắt arXiv của UL-DD (link ở mục 3C), và chỉ dùng để xác định loại nhãn của bộ dữ liệu này.
