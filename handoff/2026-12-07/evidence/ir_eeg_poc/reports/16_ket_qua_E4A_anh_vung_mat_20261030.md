# Kết quả E4A: học KSS từ ảnh hai mắt trong 30 giây

Ngày thực hiện **30/10/2026, Asia/Bangkok (UTC+7)**. Cấu hình `E4A_eye_from_scratch_v1.0.0`. Đây là nghiên cứu thăm dò trên DROZY đã dùng nhiều lần; **không phải kiểm tra độc lập mới**.

## 1. Đã biết thêm điều gì và chưa biết gì?

**Đã chạy đầy đủ nhánh E4A học từ đầu bằng KSS:** ảnh hai mắt E30, 3 lượt ngoài × 3 seed (ba số điều khiển khởi tạo ngẫu nhiên/thứ tự học: 11, 29, 47). So trên đúng **558 đoạn 30 giây, 14 người, 31 phiên**, gồm **292 đoạn nhãn thấp và 266 đoạn nhãn cao**. Ảnh mắt không làm mất thêm đoạn nào trong 558 đoạn cũ.

E30 đạt **54.5% độ đúng cân bằng**, G30 **58.0%**, logistic **60.6%**. Đây là điểm gộp trên 558 đoạn cho từng seed rồi trung bình các seed. E30 − G30 = **-3.5 điểm phần trăm**, khoảng 95% theo người **[-13.1; +5.0]**. **Chưa đủ bằng chứng phân biệt ảnh mắt với G30 theo chỉ số chính.** Không được kết luận hai cách tương đương.

**Phát hiện về đầu vào:** kỹ thuật cắt mắt giữ đúng ảnh nguồn và đủ vùng quanh các điểm mắt; bề ngang mắt gốc ở trung vị chỉ khoảng 9,6–9,8 pixel (điểm ảnh). Ảnh phóng không tạo thêm chi tiết bờ mi. Chưa có nhãn mở/đóng do người xác nhận trong các tệp tìm thấy, nên **chưa đánh giá được độ chính xác EAR đối với trạng thái mắt**.

**Điểm yếu cần đọc cùng điểm tổng:** E30 tìm ra 76.4% đoạn nhãn cao nhưng báo cao nhầm 67.4% đoạn nhãn thấp. Trong lượt ngoài 1, cả ba seed đều báo cao cho toàn bộ 188 đoạn. Chưa có cơ sở chọn E30 làm hệ thống cảnh báo thực tế từ kết quả này.

**Chưa biết:** nguyên nhân chính của lỗi KSS; hiệu quả trên người/camera mới; khả năng nhận từng sự kiện ngủ gật; tốc độ toàn hệ thống trên ESP32-P4. Ảnh nhỏ, điểm mặt, nhãn theo phiên và cách học đều là giả thuyết cần đối chứng, chưa phải nguyên nhân đã chứng minh.

## 2. Đã chạy phần nào của E4; phần nào chưa chạy?

Đã kiểm kê nhãn mắt và nguồn cũ; xem 14 ảnh phát triển vùng cắt từ người học; khóa một quy tắc cắt; tạo ảnh cho 591 mốc có nhãn/video; kiểm kỹ thuật; nhật ký phủ dữ liệu ghi 93 ảnh đã xem; chạy thử nhỏ 32 đoạn học và 16 đoạn chọn trong 2 vòng; chạy **9 lượt chọn bên trong ở seed 11**, rồi **9 lượt học lại/chấm ngoài ở seed 11, 29, 47**. Điểm thử nhỏ không được dùng trong kết luận.

Tái sử dụng **21 bản chấm cũ**: G30 9 bản, logistic 3 bản và I30 9 bản đối chiếu phụ; không học lại các đối chứng để tìm điểm đẹp. Điều kiện tái sử dụng được kiểm riêng và các trọng số được chạy lại kiểm dự đoán ở bước xác minh cuối.

**Chưa chạy:** nhánh học trước (pretraining — học công việc khác trước khi học KSS), dữ liệu MRL/DMD hoặc bộ ngoài, điện não đồ (EEG), đầu vào miệng/góc đầu, lượng tử hóa và triển khai/đo ESP32-P4. Không tuyên bố đã xong toàn E4 hoặc E3–E8.

## 3. Mỗi mô hình nhận gì và dự đoán nhãn gì?

**KSS (Karolinska Sleepiness Scale)** là mức buồn ngủ người tham gia tự báo từ 1 đến 9, được gán theo phiên: **1–5 → thấp (0), 7–9 → cao (1), bỏ 6**. Một đoạn nhãn cao vẫn có thể có mắt mở; nhãn này không nói từng ảnh mắt đóng hay từng lần ngủ gật. Mọi mô hình bên dưới dự đoán cùng nhãn KSS này.

| Mô hình | Đầu vào cho một đoạn 30 giây | Cách xử lý |
|---|---|---|
| E30, ảnh hai mắt | 150 thời điểm × 2 ảnh xám 16×32; 2 dấu thiếu mỗi thời điểm | Bộ ảnh dùng chung biến mỗi mắt thành 8 số; ghép 16 số + 2 dấu thiếu, chuyển thành 16 số rồi xử lý thời gian |
| G30, đối chứng chính | 150 thời điểm × (EAR trái, EAR phải, 2 dấu thiếu) | Chuyển 4 số thành 16 số rồi dùng cùng bộ thời gian |
| Logistic, đối chứng đơn giản | 16 thống kê EAR trên 30 giây | Bộ phân loại học trọng số cho các thống kê |
| I30, đối chiếu phụ | 150 ảnh mặt 64×64 và dấu thiếu | Bộ ảnh toàn mặt khác E30; cùng bộ thời gian |

**EAR (Eye Aspect Ratio)** là tỷ lệ mở mắt hình học: trung bình hai khoảng dọc mí chia bề ngang mắt, không có đơn vị. Logistic lấy mỗi mắt 8 số: trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất, phân vị 10%/50%/90% và tỷ lệ thiếu. Phân vị 10% là mức khoảng 10% số đo nằm bên dưới. Đây chưa là bộ đếm chớp mắt hoặc phép đo thời gian mắt đóng đã kiểm chứng.

E30 dùng **CNN (Convolutional Neural Network — mạng tích chập)**, tức các bộ lọc nhỏ học mẫu ảnh. Hai mắt dùng chung bộ lọc 1→4→8→8 kênh; từng ảnh 16×32 qua ba lớp lọc rồi lấy trung bình không gian, còn 8 số. Giữ thứ tự mắt trái/phải khi ghép; không cần lật ảnh. Các số trung gian học bằng KSS, **không gọi là xác suất mắt đóng**.

Bộ thời gian giữ nguyên thiết kế G30/I30: hai lớp tích chập một chiều 16→8→16, bộ lọc dài 5, bước 2; trung bình rồi phân loại. Một vị trí sau hai lớp nhìn tối đa 13 mẫu, khoảng 2,6 giây. Trung bình trên cả 30 giây chưa chứng minh học được mọi quan hệ dài 30 giây. Đệm đối xứng bên trong chỉ đọc cửa sổ quá khứ đã có.

Mạng xuất hai điểm thô rồi đổi thành điểm lớp cao trong 0–1. Điểm 0,8 chưa có nghĩa xác suất buồn ngủ ngoài đời đúng 80%. Ngưỡng phân loại chọn từ người validation, không chỉnh bằng người chấm ngoài.

## 4. Ảnh mắt thực tế và kiểm tra vùng cắt

**Phát triển quy tắc:** chỉ xem ảnh của nhóm học ở lượt ngoài 0, lượt trong 0: người **1, 4, 5, 6, 9, 12, 13**; lấy một ảnh ở giữa mỗi phiên có nhãn, tổng 14 ảnh. Sau khi xem, giữ nguyên một quy tắc ban đầu và khóa trước khi quét độ phủ/học. Không dùng điểm dự đoán của người ngoài để chỉnh vùng cắt.

**Cắt bằng điểm tự động cùng khung:** mắt trái là điểm 42–47, mắt phải 36–41, đếm từ 0. Tâm là trung điểm hai khóe; gọi w là khoảng cách hai khóe theo pixel. Chiều cao hộp h = max(4, làm tròn lên w), chiều rộng = 2h. Hộp phải ở trong ảnh, chứa cả sáu điểm mắt và w ≥ 2 pixel; không xoay hoặc làm trơn. Hộp 2:1 đổi thành 32×16 bằng nội suy tuyến tính, giữ tỷ lệ hình. **Không dùng điểm manual để cắt.**

| Số đo từ điểm tự động, trên các mẫu mắt hợp lệ của 591 mốc | Trái | Phải |
|---|---|---|
| Bề ngang mắt trung vị (pixel) | 9.62 | 9.80 |
| Bề ngang, phân vị 10%–90% (pixel) | 8.30–10.67 | 8.43–10.91 |
| Độ cao bao sáu điểm mí trung vị (pixel) | 4.02 | 4.16 |

Độ cao trên là độ cao tọa độ tự động, chưa là độ mở thật do người xác nhận. Những thống kê này tính trên ảnh lấy mẫu 5 lần/giây, khác nhóm 710 ảnh manual thưa ở kiểm định cũ.

![Ảnh thật phủ các phiên: vùng video, pixel mắt gốc phóng 8 lần và đầu vào mạng](../experiments/20261030_E4A_eye_from_scratch/artifacts/review/coverage_03.jpg)

**Quan sát tạm của AI:** đã xem đủ 8 bảng, 93 ảnh = 3 ảnh mỗi phiên, phủ 14 người và 31 phiên. Hộp nằm ở vùng mắt; chưa thấy mất khóe/mí rõ trong bảng để kết luận cắt sai. Một số ảnh rất mờ/khe mắt hẹp, như 4-2; mẫu cuối 14-3 có góc đầu khó và mắt trái khó thấy. Không ép chúng thành mở/đóng. Chưa có xác nhận độc lập về kính, che khuất hoặc bờ mi của toàn bộ video. 93 ảnh chọn có chủ đích để phủ phiên, không phải mẫu ngẫu nhiên cho tỷ lệ cắt đúng.

Kiểm tự động đã đối chiếu **177.300 dòng truy vết mắt**, **88.650 mốc lấy ảnh**, **174.832 giá trị EAR hợp lệ** từ nguồn; giải mã đủ **435.282 khung** của 31 phiên có nhãn; lấy lại độc lập một khung mỗi phiên và so pixel hai vùng cắt với cache. Tất cả 31 khung kiểm lại khớp. Chứa điểm tự động và khớp pixel xác nhận kỹ thuật, chưa xác nhận điểm đặt đúng bờ mi. Độ biến thiên bộ lọc Laplace trong bảng chỉ là số mô tả độ tương phản/nhòe, không dùng làm ngưỡng loại ảnh hoặc chứng nhận chất lượng.

Các mẫu thiếu chỉ do dấu ảnh/khung không hợp lệ đã có ở đợt trước: **2.468 mẫu-mắt**, tương ứng 1.234 thời điểm của hai mắt. Không phát sinh hộp mới bị loại do w nhỏ, ngoài ảnh hoặc không chứa điểm trong lần này.

**Nhãn mắt tách khỏi KSS:** tọa độ manual, nhận xét chất lượng điểm và KSS không phải nhãn mở/đóng. Không tìm thấy tệp nhãn mở/đóng đã được người xác nhận trong phạm vi kiểm kê workspace/tên tệp Downloads; bản duyệt chỉ lưu trong trình duyệt chưa xuất không được coi đã kiểm kê. [Kiểm kê nhãn](../experiments/20261030_E4A_eye_from_scratch/artifacts/eye_label_inventory.json). [Trang 93 ảnh chờ xác nhận](../experiments/20261030_E4A_eye_from_scratch/artifacts/review_index.html) và [bảng nhập riêng từng mắt](../experiments/20261030_E4A_eye_from_scratch/artifacts/human_eye_review_queue.csv) cho phép mở/đóng/không xác định, mờ, che, cắt sai, thiếu ảnh. Nhãn mắt đang để trống, không đi vào mô hình E4A. [Nhật ký AI đã xem](../experiments/20261030_E4A_eye_from_scratch/artifacts/coverage_visual_review.json) ghi rõ chưa được con người xác nhận.

## 5. Dữ liệu thực dùng, phần bị loại, độ phủ và chia người

Nguồn cũ có 36 video/42 ô người–phiên; 6 ô thiếu video không tạo mốc giả. Bỏ 5 phiên KSS=6 (95 mốc), còn 31 phiên và 591 mốc có nhãn/video. Tập chung E0–E2 có 558 đoạn; giữ nguyên đầy đủ trong E4A. Các phiên 4-2, 5-3, 6-3 vẫn dùng được cho camera dù đồng bộ EEG trước đây không chắc; E4A không đọc EEG.

| Phạm vi | Số đoạn | Độ phủ trên 591 | Độ phủ trên 558 cũ |
|---|---|---|---|
| Mốc đủ nhãn/video | 591 | 100,0% | không áp dụng |
| Ảnh hai mắt đạt điều kiện riêng | 562 | 95.1% | 558/558 |
| Giao chính thức dùng so mọi cách | 558 | 94.4% | 100,0% |
| Bị loại khỏi giao | 33 | 5.6% | không mất thêm |

Chốt trước học: từng mắt có ≥90% mẫu hợp lệ và không thiếu liên tục quá 1 giây; mỗi khung không quá cũ 0,1 giây. Tập chính còn phải đạt tập giao cũ, gồm kiểm tra cả 5 giây cuối, nên 4 đoạn ảnh mắt riêng đạt vẫn không thêm vào phép so này. 33 đoạn bị loại hoàn toàn theo quy tắc cũ; không loại thêm ảnh khó theo điểm mô hình hoặc nhận xét AI. [Bảng từng mốc và lý do](../experiments/20261030_E4A_eye_from_scratch/artifacts/windows.csv) giữ cả các mốc loại. Các lý do có thể chồng nhau nên không cộng số lần vi phạm thành số đoạn.

| Lý do cũ trên 33 đoạn bị loại | Số lần |
|---|---|
| G30:missing_run_over_1s | 1 |
| G30:valid_fraction_below_90pct | 28 |
| G5:valid_fraction_below_90pct | 24 |
| I30:missing_run_over_1s | 1 |
| I30:valid_fraction_below_90pct | 28 |
| I5:valid_fraction_below_90pct | 24 |

Ví dụ chấm ở 60 giây: chỉ dùng ảnh trong **[30,60)**, tức từ 30 giây và trước 60 giây. Lấy 150 mốc 30,1; 30,3; …; 59,9 giây. Với mỗi mốc, chọn ảnh gốc gần nhất ở quá khứ; ảnh mắt và EAR dùng đúng chỉ số khung đó. Thời điểm thật lấy từ tệp timestamp — dấu thời gian của ảnh — không lấy chỉ số khung chia tốc độ danh nghĩa. Không dùng ảnh tương lai để sửa vùng cắt.

**Train** là người cho học trọng số; **validation** là người chọn số vòng/ngưỡng; **test ngoài** là người chấm sau khi khóa lựa chọn. **Fold** là một lượt chia người. Giữ nguyên cả danh sách người ngoài, danh sách đoạn và 3 nhóm học/chọn bên trong mỗi lượt; mọi nhóm cần thiết đủ hai lớp.

| Lượt ngoài | Người chấm ngoài | Đoạn phát triển thấp/cao | Đoạn chấm thấp/cao |
|---|---|---|---|
| 0 | 3, 8, 10, 14 | 180/191 | 112/75 |
| 1 | 1, 2, 6, 11 | 198/172 | 94/94 |
| 2 | 4, 5, 7, 9, 12, 13 | 206/169 | 86/97 |

Xem [toàn bộ chỉ số chia người](../experiments/20261030_E4A_eye_from_scratch/artifacts/splits.json) và [số người/đoạn của 24 nhóm cũ](../experiments/20261028_camera_screening_v1/artifacts/split_counts.csv). Một người không xuất hiện ở cả nhóm học và nhóm chấm của cùng lượt.

## 6. Điều kiện giữ giống nhau và khác biệt còn lại

Giữ cùng 558 đoạn, nhãn theo phiên, khung ảnh, nhịp 5 lần/giây, lịch sử 30 giây, cách chia người, quy tắc chọn ngưỡng và ngân sách sàng lọc. **Epoch** là một vòng qua các đoạn học; **seed** là số điều khiển khởi tạo ngẫu nhiên/thứ tự học để có thể chạy lại. Chọn bằng seed 11; giữ cả 11, 29, 47 khi chấm, không chọn riêng seed tốt.

Mỗi ứng viên ảnh mắt chỉ có một cấu trúc. Tối đa 30 epoch, dừng nếu độ đúng cân bằng/Macro-F1 validation không cải thiện 5 vòng; giữ epoch tốt đầu tiên. Chọn ngưỡng 0,10–0,90 bước 0,05; hòa thì Macro-F1, gần 0,5 rồi ngưỡng nhỏ hơn. Trung vị ba epoch tốt nhất được làm tròn để học lại; ngưỡng cuối chọn từ dự đoán validation ghép ngoài nhóm học. Cùng số vòng/ngưỡng cho ba seed cuối mỗi lượt.

| Lượt | Epoch tốt nhất của 3 nhóm trong | Epoch học lại E30 | Ngưỡng KSS cao E30 |
|---|---|---|---|
| 0 | 20, 5, 21 | 20 | 0.50 |
| 1 | 1, 1, 8 | 1 | 0.45 |
| 2 | 8, 8, 4 | 8 | 0.50 |

Chuẩn hóa ảnh E30 chỉ học một trung bình/độ lệch chuẩn trên pixel mắt hợp lệ của train tương ứng. Ảnh thiếu thành 0 sau chuẩn hóa, thêm dấu thiếu và triệt dãy số ảnh thiếu sau bộ ảnh; không mặc định thiếu là mắt đóng hoặc nhãn thấp. G30 điền EAR thiếu bằng trung bình train rồi chuẩn hóa, giữ dấu thiếu. Logistic điền trung vị và chuẩn hóa từ train. Cân bằng lớp tính từ số đoạn train. Không dùng người ngoài để học bất kỳ thống kê nào. Thuật toán cập nhật trọng số Adam, tốc độ cập nhật 0,001 và 32 đoạn mỗi lô giữ như đợt trước; không tăng cường ảnh.

| Khác biệt | E30 | G30 | I30 |
|---|---|---|---|
| Đầu vào ảnh | 2 mắt 16×32 mỗi thời điểm | 2 EAR + 2 dấu thiếu | 1 mặt 64×64 mỗi thời điểm |
| Bộ xử lý ảnh | Dùng chung hai mắt, mỗi mắt 8 số | Không có | Toàn mặt thành 16 số; bộ lọc khác |
| Lớp chuyển sang 16 số | 18→16 | 4→16 | 17→16 |
| Tham số | 2562 | 1418 | 3194 |
| Bộ thời gian | 16→8→16 | 16→8→16 | 16→8→16 |

Vì bộ ảnh, vùng cắt và số tham số khác nhau, kết quả là so **hai hệ thống đầu vào cụ thể** trong ngân sách này; chưa tách riêng hiệu ứng thông tin ảnh khỏi khả năng học của bộ ảnh. E30 vẫn phụ thuộc điểm tự động để tìm vùng mắt; không phải hệ thống đã bỏ khâu tìm điểm. I30 nhìn thêm vùng mặt ngoài mắt nên chỉ là đối chiếu phụ.

Cho phép dùng lại G30/logistic/I30 vì không đổi 558 đoạn, chỉ số chia, EAR, người học và chuẩn hóa của chúng; kiểm toán 21 bản chấm/trọng số. [Bằng chứng tái sử dụng](../experiments/20261030_E4A_eye_from_scratch/artifacts/baseline_reuse_audit.json). Nếu mất thêm đoạn hoặc đổi tập học/chuẩn hóa thì không tự động giữ đối chứng cũ; mã hiện dừng khi phát hiện mất đoạn chung.

## 7. Kết quả chính, ghép cặp và độ dao động

**Độ đúng cân bằng** = trung bình tỷ lệ nhận đúng hai lớp: đúng 80% thấp và 60% cao thì được 70%. Luôn đoán một lớp được 50% khi có đủ hai lớp. **Macro-F1** là trung bình điểm F1 hai lớp, cân đối độ đúng của các lần báo và mức tìm đủ mẫu; thang 0–1, không phải tỷ lệ ảnh đúng. Tỷ lệ tìm ra cao tính trên 266 đoạn KSS cao; báo cao nhầm tính trên 292 đoạn KSS thấp.

**Bảng chính:** gộp cả ba nhóm người chấm để có đủ 558 đoạn cho từng seed, rồi trung bình ba seed. Logistic có một dự đoán cố định, không tạo ba bản độc lập. Điểm chính này khớp cách tính chênh lệch ghép cặp.

| Cách | Đúng cân bằng (%) | Macro-F1 | Tìm ra cao (%) | Báo cao nhầm (%) | Độ phủ 591 (%) |
|---|---|---|---|---|---|
| E30 | 54.5 | 0.516 | 76.4 | 67.4 | 94.4 |
| G30 | 58.0 | 0.575 | 44.5 | 28.4 | 94.4 |
| logistic | 60.6 | 0.601 | 69.2 | 47.9 | 94.4 |
| I30 | 49.6 | 0.395 | 7.4 | 8.2 | 94.4 |

Ví dụ quy đổi từ tỷ lệ ở bảng, **không phải hai nhóm mới thật gồm 100 đoạn**:

- **E30:** trong 100 đoạn nhãn cao, mô hình tìm ra khoảng **76.4**; trong 100 đoạn nhãn thấp, báo cao nhầm khoảng **67.4**.
- **G30:** trong 100 đoạn nhãn cao, mô hình tìm ra khoảng **44.5**; trong 100 đoạn nhãn thấp, báo cao nhầm khoảng **28.4**.
- **logistic:** trong 100 đoạn nhãn cao, mô hình tìm ra khoảng **69.2**; trong 100 đoạn nhãn thấp, báo cao nhầm khoảng **47.9**.

**Cách gộp khác:** báo cáo 15 dùng trung bình không trọng số của các lượt/seed. Giữ cột đó ở bảng dưới để đối chiếu; khác biệt với bảng chính do mỗi lượt có số đoạn và tỷ lệ lớp khác nhau, không phải học lại đối chứng. “±” là độ lệch chuẩn giữa các lượt/seed, không phải khoảng tin cậy trên người mới.

| Cách | Trung bình lượt/seed ± độ lệch chuẩn (%) | Điểm gộp từng seed: trung bình ± độ lệch chuẩn (%) |
|---|---|---|
| E30 | 55.5 ± 6.6 | 54.5 ± 2.6 |
| G30 | 57.2 ± 8.2 | 58.0 ± 1.4 |
| logistic | 58.9 ± 2.4 | 60.6 ± 0.0 |
| I30 | 48.7 ± 1.8 | 49.6 ± 0.4 |

**Từng lượt ngoài và seed của E30** (mọi mô hình có bảng đầy đủ trong [results.csv](../experiments/20261030_E4A_eye_from_scratch/artifacts/results.csv)):

| Lượt | Seed | Số đoạn | Đúng cân bằng (%) | Macro-F1 | Tìm ra cao (%) | Báo nhầm (%) |
|---|---|---|---|---|---|---|
| 0 | 11 | 187 | 67.6 | 0.603 | 98.7 | 63.4 |
| 0 | 29 | 187 | 52.0 | 0.437 | 82.7 | 78.6 |
| 0 | 47 | 187 | 56.5 | 0.527 | 74.7 | 61.6 |
| 1 | 11 | 188 | 50.0 | 0.333 | 100.0 | 100.0 |
| 1 | 29 | 188 | 50.0 | 0.333 | 100.0 | 100.0 |
| 1 | 47 | 188 | 50.0 | 0.333 | 100.0 | 100.0 |
| 2 | 11 | 183 | 51.3 | 0.435 | 16.5 | 14.0 |
| 2 | 29 | 183 | 55.5 | 0.552 | 50.5 | 39.5 |
| 2 | 47 | 183 | 66.8 | 0.669 | 73.2 | 39.5 |

**Bảng nhầm lẫn:** thứ tự cột [báo thấp, báo cao]. Với mạng, cộng ba seed để giữ số nguyên: mỗi đoạn được chấm 3 lần, **không phải 1.674 đoạn độc lập**. Logistic chỉ một lần, 558 đoạn.

| Cách | Nhãn thật thấp → [thấp, cao] | Nhãn thật cao → [thấp, cao] | Số lần chấm cùng tập |
|---|---|---|---|
| E30 | [286, 590] | [188, 610] | 3 |
| G30 | [627, 249] | [443, 355] | 3 |
| logistic | [152, 140] | [82, 184] | 1 |
| I30 | [804, 72] | [739, 59] | 3 |

**Ghép cặp:** mỗi cặp cùng người, cùng đoạn, cùng seed; logistic được ghép cùng một dự đoán cho cả ba seed ảnh. Chênh = E30 trừ đối chứng, tính bằng **điểm phần trăm**: 60% → 63% là +3 điểm. Lấy mẫu lại theo người (bootstrap) 2.000 lần: mỗi lần lấy 14 người có hoàn lại, giữ mọi phiên/đoạn và cả ba seed đi cùng. Tính điểm gộp từng seed rồi trung bình; khoảng 95% là phân vị 2,5% và 97,5%.

| Cặp | Chênh đúng cân bằng (điểm %) | Khoảng 95% theo người | Dao động chênh lượt/seed: TB ± SD | Chênh Macro-F1 [khoảng 95%] |
|---|---|---|---|---|
| E30 − G30 | -3.5 | [-13.1; +5.0] | -1.7 ± 9.6 | -0.060 [-0.168; +0.054] |
| E30 − logistic | -6.1 | [-22.2; +10.6] | -3.4 ± 5.7 | -0.085 [-0.248; +0.084] |
| E30 − I30 | +5.0 | [-6.0; +17.8] | +6.8 ± 7.3 | +0.120 [-0.023; +0.248] |

- E30 − G30: **chưa đủ bằng chứng phân biệt theo độ đúng cân bằng; không chứng minh tương đương**. Lấy mẫu có hai lớp 2000/2.000; bỏ và ghi nhận 0 lần thiếu lớp.
- E30 − logistic: **chưa đủ bằng chứng phân biệt theo độ đúng cân bằng; không chứng minh tương đương**. Lấy mẫu có hai lớp 2000/2.000; bỏ và ghi nhận 0 lần thiếu lớp.
- E30 − I30: **chưa đủ bằng chứng phân biệt theo độ đúng cân bằng; không chứng minh tương đương**. Lấy mẫu có hai lớp 2000/2.000; bỏ và ghi nhận 0 lần thiếu lớp.

Ba khoảng chưa điều chỉnh việc xem nhiều cặp. Quy tắc thực dụng chốt trước là cần cân nhắc lợi ích khoảng 3 điểm phần trăm cùng tỷ lệ tìm ra cao, báo nhầm và độ phủ; một thứ hạng trung bình chưa đủ chọn hệ thống.

![Điểm gộp và khoảng chênh theo người](../experiments/20261030_E4A_eye_from_scratch/artifacts/results_plot.png)

**Từng người:** bảng dưới là trung bình các seed. Với người chỉ có một lớp, số có dấu * là tỷ lệ nhận đúng lớp có mặt, **không phải độ đúng cân bằng hai lớp**. Không điền lớp vắng bằng 0. [Bảng đầy đủ từng người/từng seed](../experiments/20261030_E4A_eye_from_scratch/artifacts/per_subject.csv) giữ tỷ lệ cao và báo nhầm riêng.

| Người | Đoạn thấp/cao | E30 (%) | G30 (%) | Logistic (%) | I30 (%) |
|---|---|---|---|---|---|
| 1 | 20/18 | 50.0 | 58.3 | 55.6 | 50.0 |
| 2 | 18/19 | 50.0 | 50.0 | 94.4 | 50.0 |
| 3 | 55/0 | 40.6* | 100.0* | 98.2* | 100.0* |
| 4 | 18/34 | 51.5 | 66.2 | 80.6 | 51.5 |
| 5 | 19/26 | 68.6 | 50.6 | 38.5 | 50.0 |
| 6 | 37/19 | 50.0 | 50.0 | 52.8 | 50.0 |
| 7 | 10/18 | 50.9 | 85.2 | 60.0 | 45.0 |
| 8 | 19/19 | 71.1 | 75.4 | 68.4 | 50.0 |
| 9 | 0/19 | 59.6* | 42.1* | 100.0* | 66.7* |
| 10 | 19/18 | 32.4 | 33.3 | 60.5 | 50.0 |
| 11 | 19/38 | 50.0 | 46.5 | 48.7 | 50.0 |
| 12 | 19/0 | 64.9* | 100.0* | 36.8* | 100.0* |
| 13 | 20/0 | 61.7* | 100.0* | 5.0* | 1.7* |
| 14 | 19/38 | 53.9 | 52.2 | 26.3 | 50.0 |

**Chi phí đo trên máy tính:** CPU (bộ xử lý trung tâm) Intel Core Ultra 7 155H, PyTorch CPU, 4 luồng. Các mốc đối chứng là phép đo ngày 28/10 được tái sử dụng; E30 đo ngày 30/10. Khác thời điểm/chạy nền có thể ảnh hưởng tốc độ; không coi khác biệt nhỏ là thứ hạng phần cứng chắc chắn.

| Cách | Tham số | Tổng học chọn (giây) | Tổng học lại (giây) | Trung vị/đoạn (ms) | Bộ nhớ tiến trình lấy mẫu cao nhất (MiB) |
|---|---|---|---|---|---|
| E30 | 2562 | 90.51 | 86.88 | 0.990 | 602.8 |
| G30 | 1418 | 2.95 | 1.55 | 0.274 | 854.0 |
| logistic | 17 | không tách riêng | 0.06 | 0.295 | 822.2 |
| I30 | 3194 | 201.58 | 80.36 | 3.937 | 934.0 |

E30 chạy thử nhỏ mất 0.382 giây cho 2 vòng; ngoại suy bảo thủ 13.3 phút và giữ nguyên ngân sách trước xem điểm ngoài. Thực tế tổng thời gian hàm học chọn + học lại là 2.96 phút, chưa gồm chuẩn bị/kiểm định/phân tích; không phải thời gian toàn công việc. Chuẩn bị và giải mã/cắt ảnh mất 51.13 giây.

E30 có **10,248 byte trọng số float32** (số thực 32-bit, 4 byte/số); đầu vào cả đoạn gồm ảnh và dấu thiếu cần **615,600 byte** ở float32. MiB = 2²⁰ byte; ms = mili giây = 0,001 giây. Bộ nhớ tiến trình bao gồm Python, thư viện, cache và trạng thái các lượt trước; không phải bộ nhớ riêng của mạng hoặc yêu cầu bộ nhớ trên bo. Đỉnh bộ nhớ tiến trình do hệ điều hành ghi từ đầu tiến trình E30 là 659.0 MiB; số trong bảng là cao nhất ở các lần lấy mẫu trong hàm học.

Đo mạng từ ảnh mắt cắt sẵn → chuẩn hóa → bộ ảnh → bộ thời gian → điểm KSS; mỗi bản chấm khởi động trước 3 lần, đo 15 đoạn riêng lẻ. Thời gian **không gồm** giải mã video, tìm mặt, tìm 68 điểm hoặc cắt ảnh trực tiếp. Logistic đo từ 16 thống kê đã có; chi phí tính thống kê cũ khoảng 0,123 ms/đoạn theo lô, chưa phải toàn luồng. Chi phí tìm mặt/điểm **chưa được đo** và có thể chi phối; không suy tốc độ hoặc bộ nhớ ESP32-P4.

## 8. Ví dụ dự đoán sai truy về được khung gốc

Sau chấm, với mỗi cách chọn một đoạn sai ở mọi seed, ưu tiên điểm xa ngưỡng nhất. Chọn có chủ đích để xem lỗi; không dùng các ví dụ này chỉnh mô hình. “Sai” ở đây là khác KSS của phiên, không chứng minh trạng thái ngủ/tỉnh ở ảnh.

| Cách | Đoạn / KSS / nhãn thật | Điểm cao theo seed | Ngưỡng | Dự đoán |
|---|---|---|---|---|
| E30 | 10-1@0540 / 3 / thấp | 0.997, 0.997, 1.000 | 0.50, 0.50, 0.50 | cao, cao, cao |
| G30 | 6-2@0570 / 3 / thấp | 0.913, 0.901, 0.946 | 0.55, 0.55, 0.55 | cao, cao, cao |
| logistic | 13-2@0510 / 3 / thấp | 0.975 | 0.30 | cao |
| I30 | 5-3@0030 / 8 / cao | 0.273, 0.435, 0.433 | 0.50, 0.50, 0.50 | thấp, thấp, thấp |

![Ba khung mỗi ví dụ sai; ảnh video có hộp mắt và pixel mắt phóng](../experiments/20261030_E4A_eye_from_scratch/artifacts/error_examples.jpg)

[Truy vết lỗi](../experiments/20261030_E4A_eye_from_scratch/artifacts/error_examples.json) lưu nguồn video/điểm/thời gian, ba chỉ số khung gốc, thời điểm thực và hai hộp cắt cho từng đoạn. [Bảng truy vết mọi khung lấy mẫu](../experiments/20261030_E4A_eye_from_scratch/artifacts/eye_frame_trace.csv) có người, phiên, khung từ 0, dòng nguồn từ 1, thời điểm yêu cầu/thực, hộp, kích thước gốc và lý do thiếu. Ảnh chỉ minh họa 3/150 thời điểm, không thay nhãn mắt.

## 9. Giới hạn và đúng một bước tiếp theo

- Chỉ 14 người đã được nghiên cứu nhiều lần; thêm seed hoặc đoạn không tăng người độc lập. Khoảng lấy mẫu lại không tính đủ bất định khi đổi tập học/thiết kế và không biến DROZY thành kiểm tra độc lập mới.
- KSS theo phiên chưa là nhãn trạng thái mắt, nhãn từng sự kiện hoặc dự báo sớm. Không đổi báo nhầm theo đoạn thành số lần báo mỗi giờ.
- Chỉ một mô hình nhỏ học từ đầu; chưa biết bộ ảnh khác/học trước sẽ thế nào. Ngưỡng từ mô hình validation có thể lệch thang sau học lại; giữ ngưỡng khóa theo quy trình.
- Mắt nhỏ, góc khó và điểm tự động chưa được xác nhận độc lập toàn bộ. Kiểm kỹ thuật và ảnh AI không đủ kết luận EAR sai hoặc ảnh ít chi tiết là nguyên nhân chính.
- 5 mẫu/giây có thể bỏ lỡ biến đổi ngắn. Không có dữ liệu người/camera mới, EEG, nhánh học trước hoặc số đo P4 trong đợt này.

**Đúng một bước tiếp theo được đề xuất:** con người rà soát 93 ảnh trong hàng chờ, xác nhận riêng trạng thái và chất lượng từng mắt, giữ “không xác định” khi mơ hồ. Đây là một đợt kiểm định đầu vào; chỉ sau khi có nhãn đủ tin mới đo độ chính xác EAR/trạng thái ảnh trên phần đã xác nhận. Việc con người duyệt **chưa được thực hiện trong E4A**.

## 10. Tệp bàn giao, lệnh chạy lại và kiểm tra

Mọi đầu ra mới nằm trong [thư mục E4A có ngày](../experiments/20261030_E4A_eye_from_scratch/README.md). Không sửa dữ liệu, mã, cấu hình, trọng số, dự đoán hoặc báo cáo cũ. Dấu vân tay SHA-256 nhận ra thay đổi nội dung; tệp lớn như video/ảnh/cache bảo toàn theo kích thước và thời điểm sửa, không tuyên bố đã băm toàn bộ video.

**Kiểm tra đã đạt:** tính lại độc lập 5,580 dòng dự đoán bằng sklearn (thư viện tính chỉ số); chạy lại cả 30 bản trọng số mới/cũ, chênh điểm lớn nhất 0.0; tính lại 6.000 phép lấy mẫu ghép cặp theo người; kiểm 67 liên kết nội bộ không hỏng. Giữ nguyên 6,217 tệp cũ theo kích thước/thời điểm sửa và 1,319 tệp theo SHA-256, không có tệp cũ thay đổi.

- Cấu hình và mã: [cấu hình](../experiments/20261030_E4A_eye_from_scratch/protocol.json), [bản khóa](../experiments/20261030_E4A_eye_from_scratch/artifacts/frozen_protocol.json), [cắt/đọc ảnh](../experiments/20261030_E4A_eye_from_scratch/data.py), [mạng](../experiments/20261030_E4A_eye_from_scratch/networks.py), [học/chọn/chấm](../experiments/20261030_E4A_eye_from_scratch/training.py), [kiểm đầu vào](../experiments/20261030_E4A_eye_from_scratch/checks.py), [phân tích](../experiments/20261030_E4A_eye_from_scratch/analysis.py), [xác minh độc lập](../experiments/20261030_E4A_eye_from_scratch/verify.py).
- Nguồn và chia người: [chỉ mục nguồn](../experiments/20261030_E4A_eye_from_scratch/artifacts/master_windows.json), [chia người](../experiments/20261030_E4A_eye_from_scratch/artifacts/splits.json), [đoạn hợp lệ/loại](../experiments/20261030_E4A_eye_from_scratch/artifacts/windows.csv), [đối chứng dùng lại](../experiments/20261030_E4A_eye_from_scratch/artifacts/baseline_reuse_audit.json).
- Dự đoán và số liệu: [dự đoán từng đoạn](../experiments/20261030_E4A_eye_from_scratch/artifacts/predictions.csv), [dự đoán ghép cặp](../experiments/20261030_E4A_eye_from_scratch/artifacts/paired_predictions.csv), [từng lượt/seed](../experiments/20261030_E4A_eye_from_scratch/artifacts/results.csv), [điểm gộp từng seed](../experiments/20261030_E4A_eye_from_scratch/artifacts/pooled_metrics.csv), [từng người/seed](../experiments/20261030_E4A_eye_from_scratch/artifacts/per_subject.csv), [chênh và khoảng](../experiments/20261030_E4A_eye_from_scratch/artifacts/paired_comparisons.json), [chi phí](../experiments/20261030_E4A_eye_from_scratch/artifacts/resources.json), [tổng hợp](../experiments/20261030_E4A_eye_from_scratch/artifacts/summary.json).
- Dấu khóa và nhật ký: [khóa vùng cắt](../experiments/20261030_E4A_eye_from_scratch/artifacts/crop_rule_locked.json), [khóa lựa chọn](../experiments/20261030_E4A_eye_from_scratch/artifacts/selection_complete.json), [bắt đầu chấm ngoài](../experiments/20261030_E4A_eye_from_scratch/artifacts/evaluation_started.json), [chuẩn bị](../experiments/20261030_E4A_eye_from_scratch/artifacts/prepare.log), [kiểm đầu vào](../experiments/20261030_E4A_eye_from_scratch/artifacts/check.log), [thử nhỏ](../experiments/20261030_E4A_eye_from_scratch/artifacts/pilot.log), [chọn](../experiments/20261030_E4A_eye_from_scratch/artifacts/selection.log), [chấm](../experiments/20261030_E4A_eye_from_scratch/artifacts/evaluation.log), [môi trường](../experiments/20261030_E4A_eye_from_scratch/artifacts/environment.json).
- Kiểm tra bàn giao: [xác minh cuối](../experiments/20261030_E4A_eye_from_scratch/artifacts/verification.json), [bảo toàn tệp cũ](../experiments/20261030_E4A_eye_from_scratch/artifacts/preservation_check.json), [tệp tạo mới](../experiments/20261030_E4A_eye_from_scratch/artifacts/created_files.json).

Chạy lại trong thư mục đầu ra **mới chưa tồn tại**; runner dừng nếu lỗi. Không dùng runner tổng ở gốc vì có thể ghi đè đợt cũ. Bước preview dừng để người chạy xem ảnh và ghi nhận xét thực trước khi khóa; không tự sao nhận xét AI cũ làm một lượt duyệt mới.

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
& '.\experiments\20261030_E4A_eye_from_scratch\run_experiment.ps1' -OutputName 'artifacts_rerun_01'
```

