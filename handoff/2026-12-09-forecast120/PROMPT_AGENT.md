# Prompt giao agent đề xuất phương hướng

Bạn là người phản biện và lập kế hoạch nghiên cứu cho đồ án camera dự báo suy giảm tỉnh táo. Hãy đọc mã và bằng chứng trước khi đề xuất. Viết tiếng Việt cho người mới học: nói việc làm và lý do trước, giải thích thuật ngữ ngay lần đầu, dùng ví dụ theo giây/số người/số sự kiện. Phân biệt đã đo, giả thuyết và điều chưa biết. Không khen xã giao.

Repo: https://github.com/ngocle1811/ir-eeg-drowsiness-study

**Checkout đúng nhánh `codex/forecast120-teacher-handoff-20261209`, không đọc mỗi `main`.** Điểm vào: `handoff/2026-12-09-forecast120/README.md`. Bản này nối từ gói báo cáo ngày 07/12. Nếu chỉ có GitHub thì vẫn lập kế hoạch được từ mã và bằng chứng nhẹ; không tự nhận đã chạy lại các phép thử đòi dữ liệu cục bộ chưa được cung cấp.

## Mong muốn của tôi

Tôi giữ nhánh camera **120 giây, 10 số đo**, vì muốn có quyết định từ đoạn quan sát thực tế thay vì dựa vào kết quả tổng hợp cả phiên khoảng 10 phút của Phong. Tôi muốn nghiên cứu xem nhánh này có thể dự báo **phản ứng chậm trong tương lai hoặc một sự kiện nhắm mắt kéo dài sắp xảy ra** hay không. Tôi cũng muốn đánh giá đầy đủ các nguồn “thầy” có thể có ích cho camera để có luận cứ bảo vệ đồ án.

Mục tiêu cuối khi chạy là **chỉ cần camera**. EEG/PVT hay nguồn khác có thể giúp lúc huấn luyện; nếu bạn đề xuất dùng chúng cả lúc chạy, phải xếp thành phép chẩn đoán hệ nhiều cảm biến riêng. Đừng hứa chứng minh mọi thầy đều hữu ích. Hãy thiết kế phép so để có thể kết luận giúp, không giúp hoặc chưa đủ dữ liệu một cách có căn cứ.

## Những tệp phải đọc

1. `AGENTS.md`; `handoff/2026-12-09-forecast120/AUDIT_VA_CAU_HOI.md`, `AUDIT_COUNTS.json`, `CODE_MAP.md`, `VALIDATION.md` và `SNAPSHOT_MANIFEST.json`.
2. `ir_eeg_poc/tools/kss_causal_prefix/{build_data.py,run_extract.py}`; `ir_eeg_poc/tools/kss_stability/{audit_common.py,run_audit.py}`; `ir_eeg_poc/tools/kss_rolling_runtime/{feature_engine.py,build_rolling.py,evaluate.py,live_runtime.py}`.
3. `ir_eeg_poc/tools/kss_future_combination/{build_data.py,common.py,run_primary.py,run_stacking.py}` và đường xử lý PVT ở `ir_eeg_poc/outputs/brow_mouth_eye_forecast_20261206_run01/code/`, `ir_eeg_poc/outputs/recall_ba_20261206_run02/code/`.
4. `ir_eeg_poc/tools/machine_event_forecast/`, `machine_event_forecast_followup/`, `event_label_audit/`, `assisted_event_review/`; kiểm nguồn và quy tắc mốc thời gian, vùng chưa rõ, phần đã nhắm trước khi dự báo.
5. `ir_eeg_poc/tools/kss_short_eeg/`, `eeg_connectivity_future/`; mã thầy cũ ở `ir_eeg_poc/outputs/eeg_teacher_external_20261206_run04/` và `ir_eeg_poc/plans/20261203_phong_kaggle_full_v2/original/`.
6. Các báo cáo cuối trong `handoff/2026-12-09-forecast120/evidence/`; báo cáo 06–07/12 ở `handoff/2026-12-07/evidence/`. Dùng bản `final_results` khi có; không lấy thử nghiệm đã bị thay thế làm kết quả cuối.

Đọc có chọn lọc theo bản đồ mã, nhưng phải dẫn `đường_dẫn:hàm` hoặc dòng cụ thể cho nhận xét quan trọng. Tìm thêm nghiên cứu gốc nếu cần cho ý tưởng mới, dẫn đường dẫn bài và nêu phần áp dụng được/không được. Nếu không truy cập nguồn được, nói rõ; không bịa trích dẫn.

## Các sự thật phải giữ

- `enrolled10` học ở giây 120, gọi `frozen120` trong runtime, đang **phân loại KSS tự báo đầu phiên**, chưa phải mô hình dự báo tương lai. Nó lấy trung bình ba đoạn `[0,60)`, `[30,90)`, `[60,120)` thành 10 số miệng/đầu/lông mày. Không có xác suất nhắm mắt trực tiếp. Mốc cá nhân chưa được xác nhận là tỉnh.
- Bản giữ lại nhận ra 14/20 phiên KSS cao, báo ở 3/15 phiên thấp đủ dữ liệu, một phiên thấp không có đầu ra. Không dùng điểm này để chứng minh báo trước sự kiện. Dùng trượt cả phiên làm 14/16 phiên thấp có ít nhất một lần báo; ứng viên trượt mới chỉ bắt 4/20 ở giây 120.
- Có 38 mốc `eye_closed/confirmed` cũ do người chấp nhận gợi ý máy, tập trung ở một người. Có 88 ô O2 dài 5 giây nhưng 87 ô thuộc người 4. Biên ô không phải khởi đầu sự kiện. Lịch sử duyệt mới có 30 “yes” đều còn `approximate`, độ phủ `pending`; không có nhãn chấm mù mới. Không phủ nhận công sức nhãn cũ, cũng không nâng chúng thành bộ xác nhận độc lập.
- PVT cũ tại `t=120` có 28 mẫu, 4 chậm, 2 mới chuyển chậm; ghép với chất lượng đầu vào 10 số còn 27 mẫu (4 chậm). Mọi mốc chung còn 217 mẫu (47 chậm, 18 mới chậm) trên 13 người. Đây là phần giao đếm lại, không phải mô hình đã học, cũng chưa phải tập tối đa có thể dựng từ gốc.
- F_MEAN có bộ số đo khác, và bảng 248 mẫu khác bảng 235 mẫu. Ghép điểm K9 trước đây chưa giúp ổn định. Giữ số mẫu chung khi so sánh; không ghép số đẹp ở những bảng khác nhau.
- Đích sự kiện máy cũ có 70 sự kiện/6 người. Trò EEG/EOG/EMG bắt 6/70 nhưng đều ở một người. Chưa chứng minh ích lợi truyền sang người khác. Các họ EEG/PVT quá khứ, học phụ EEG tương lai, EOG, trừ nền, quan hệ pha và thầy gọn 60 giây đã được thử; phải đọc thất bại trước khi đề xuất lại.

## Việc bạn cần làm

**A. Chọn bài toán tương lai đáng làm nhất.** So sánh ít nhất: (i) PVT chậm ở `[t+30,t+60)`; (ii) mới chuyển từ không chậm sang chậm; (iii) nhắm hai mắt liên tục ≥1 giây, khởi đầu sau `t`. Chọn một đích chính và một đích phụ, nói rõ giá trị đồ án và dữ liệu còn thiếu. Đừng đồng nhất PVT chậm, KSS cao, nhắm mắt và ngủ vi thể. Chỉ định chính xác độ dài lịch sử, khoảng cách, vùng đáp án, nhịp phát điểm và khi nào được biết đáp án. Giải thích bằng ví dụ tại giây 120.

**B. Đề xuất cầu nối từ 10 số/120 giây.** Xác định phần tái dùng và phần phải học mới. Giữ nguyên 10 số làm mốc; nếu thêm mắt, xu hướng hoặc thứ tự ba đoạn 60 giây thì là phép so camera riêng. Kiểm tác động của nền phiên đầu, trạng thái làm trơn, thiếu khung và phiên mới chưa có nền. Không dùng toàn phiên để chuẩn hóa quyết định đầu phiên. Nếu báo trước nhắm mắt 5–10 giây, không giữ máy móc nhịp 30 giây: chỉ 9/70 sự kiện máy cũ có cơ hội trúng khoảng đó trên lưới 30 giây. Đó không phải tỷ lệ dự báo của mô hình.

**C. Lập bảng mọi họ thầy khả thi, rồi chọn ít họ đáng thử.** Bao gồm: thầy camera mạnh hơn; EEG; EOG làm đối chứng mắt; PVT quá khứ; KSS làm mục tiêu phụ; EMG; ECG nếu vượt kiểm chất lượng; tổ hợp có điều kiện. Với mỗi họ ghi đầu vào, khoảng thời gian, đáp án học, số mẫu chung, lợi ích dự kiến, rủi ro học nhầm lịch phiên/nhiễu mắt, chi phí và điều kiện dừng. PVT tương lai dùng làm nhãn khác với thầy dùng PVT quá khứ. Nếu cho thầy nhìn tương lai chỉ trong huấn luyện, tách thành một thiết kế đặc quyền riêng, không tuyên bố thầy đó chạy trực tiếp được tại `t`.

**D. Thiết kế bằng chứng thầy giúp.** Tách hai câu hỏi: thầy có dự báo tốt hơn camera không; trò chỉ camera có học được lợi ích đó không. Cùng tập người/mốc/đích, cùng đầu vào và sức chứa trò, cùng ngân sách chọn cấu hình. Tối thiểu so camera không thầy, làm mềm nhãn không thầy, thầy camera, thầy cần kiểm, đối chứng xáo. Điểm thầy dạy mỗi người phải do thầy chưa học người ấy tạo ra; không chỉ giữ ngoài người ở lớp đánh giá cuối. Chọn ngưỡng bên trong phần học, không chỉnh theo đáp án của người được giữ riêng để kiểm. Giữ toàn bộ người cùng một nhóm, xử lý cửa sổ chồng nhau và kiểm cắt/đổi dữ liệu tương lai.

**E. Đặt tiêu chí đánh giá trước kết quả.** Với PVT, báo số bắt/bỏ sót/báo sai, mới chuyển chậm và hồi phục, so cả đối chứng “giữ trạng thái phản ứng quá khứ” nhưng chỉ xem đó là chẩn đoán nếu sản phẩm không có PVT. Với nhắm mắt, khóa số giây báo trước tối thiểu, ghép một đợt báo với một sự kiện, giờ âm đủ điều kiện, vùng đang diễn ra/không rõ và tỷ lệ không có dự đoán. Báo kết quả theo người, khoảng bất định, bỏ riêng người đóng góp nhiều nhất; không coi cửa sổ chồng nhau là mẫu độc lập. Khớp ngân sách báo sai ở nhóm chọn ngưỡng và báo mức thực tế ở nhóm kiểm, không ép bằng nhãn kiểm. Phân biệt thử phát triển với xác nhận trên người mới chưa dùng phát triển.

**F. Trả kế hoạch thực hiện có cổng đi tiếp/dừng.** Nêu gói tối thiểu 3–7 ngày và phần xác nhận 2–4 tuần; tệp/hàm cần sửa, đầu ra từng bước, ngân sách số biến thể/lượt học, kiểm thử cần có, dữ liệu/nhãn tối thiểu cần thêm. Nếu dữ liệu không đủ, đề xuất cách bảo vệ đồ án bằng kết quả âm và giới hạn, thay vì tiếp tục dò nhiều thầy đến khi có một ô tăng điểm.

## Đầu ra mong muốn

1. Kết luận hướng ưu tiên bằng ngôn ngữ dễ hiểu, kèm lý do và mức chắc chắn.
2. Bảng đích dự báo, bảng thầy, bảng phép so; mỗi phương án có tiêu chí chọn/bỏ.
3. Sơ đồ thời gian tại `t=120` và phương án khi cập nhật các mốc tiếp theo.
4. Kế hoạch theo bước đủ cụ thể để agent lập trình thực hiện sau; chỉ rõ tệp, số đếm phải kiểm và điểm quyết định cần tôi chọn.
5. Những câu được phép viết trong báo cáo sau từng mức bằng chứng; những câu chưa có cơ sở để viết.

**Lượt này hãy phản biện và đề xuất phương hướng, chưa huấn luyện hàng loạt, chưa sửa nhãn, chưa thay mô hình đang giữ hoặc tự tạo dữ liệu.** Có thể kiểm kê chỉ đọc và chạy kiểm thử nhẹ. Không coi các số mẫu trong gói là cam kết đủ dữ liệu cho mọi thầy. Nếu bác bỏ một hướng tôi thích, giải thích bằng bằng chứng và đề xuất bước nhỏ có thể kiểm chứng tiếp.
