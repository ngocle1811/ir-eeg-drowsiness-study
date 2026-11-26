# Kế hoạch thực hiện v2.1: Chỉ camera khi vận hành, EEG/EOG hỗ trợ lúc huấn luyện

**Cập nhật sau review:** 26/11/2026. Thay thế nội dung v2 tại chính đường dẫn này.
**Tệp giao thực thi:** D:/test_cam/ir_eeg_poc/plans/20261126_fullface_eeg_distill_v2/PROMPT_THUC_HIEN.md
**Đầu ra:** D:/test_cam/ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/; nếu tồn tại thì tăng run02, run03, không ghi đè.
**Trạng thái:** Kế hoạch nghiên cứu; việc sửa tài liệu không có nghĩa đã chạy thí nghiệm hay xác nhận cải thiện.

## 1. Việc làm trước mắt và các ý tưởng được giữ

1. P0: xác minh dữ liệu, nguồn số liệu, thời gian đầu vào–nhãn và phép chia người; khóa cấu hình trước khi xem điểm mô hình mới.
2. P1–P2: kiểm tra mắt, miệng, đầu và đồng tử trên video hồng ngoại thật; xây đối chứng camera từ đơn giản đến mạng chuỗi.
3. P3: thử EEG đủ lịch sử 30 giây, đặc trưng biến thiên phổ, căn chỉnh theo thời gian và Thầy ghép theo tình huống.
4. P4: giữ **hai đường độc lập**: chưng cất dự đoán của Thầy và học thêm mục tiêu sinh lý liên tục. Thầy chưa thắng không tự động chặn đường thứ hai.
5. P5: tùy ngân sách, kiểm tra cấu hình điện cực và dữ liệu camera ngoài. Nếu thay bộ đọc ảnh, phải đánh giá lại những mô hình phụ thuộc nó.
6. P6: khóa ứng viên chỉ camera, kiểm tra nạp lại, đánh giá bổ sung Người 1 và báo cáo cả kết quả đạt, chưa đạt, chưa đo.

**Mục tiêu bắt buộc:** mô hình bàn giao chỉ nhận một camera và trạng thái tính từ lịch sử camera của chính phiên đó. Không cần EEG, EOG, nhãn, hay một phiên tỉnh táo đã biết khi vận hành.

**Các giả thuyết được bảo toàn:**
- Miệng, đầu, động học mí và có thể đồng tử bổ sung thông tin ngoài trạng thái mở/nhắm mắt.
- Hiệu chuẩn đầu phiên và EEG 30 giây có thể giảm một phần khác biệt cá nhân, tăng khả năng mô tả diễn biến.
- Thầy có cổng có thể tận dụng EEG khi camera kém hoặc mắt vẫn mở.
- Giám sát phụ liên tục có thể giúp camera ngay cả khi Thầy phân loại chưa thắng.
- Học trước từ Cui, MRL hoặc video ngoài và khảo sát vị trí điện cực có thể giúp tìm giới hạn và hướng mở rộng.

Đây là giả thuyết, không bảo đảm camera tăng điểm hoặc EEG có ích. run01 đã dừng trước chưng cất: không gọi chưng cất tuyến tính là nguyên nhân thất bại đã được chứng minh. Kết quả âm vẫn có giá trị nếu phép đo và đối chứng hợp lệ.

## 2. Quy tắc và thuật ngữ dùng trong kế hoạch

Đọc [AGENTS.md](../../../AGENTS.md) trước khi thực thi và báo cáo. Viết tiếng Việt dễ hiểu; giải thích thuật ngữ lần đầu.

| Thuật ngữ | Nghĩa và giới hạn |
|---|---|
| EEG / EOG | Điện não / điện mắt. EEG-only dùng Fz, Cz, C3, C4, Pz. Nhánh EEG+EOG thêm EOG-V/H; giữ mã PSG-full để tương thích nhưng ở đây chỉ có bảy kênh, không đại diện toàn bộ xét nghiệm đa ký giấc ngủ. |
| A, B, T, C | Camera đối chứng, EEG riêng, Thầy ghép, Trò chỉ camera. Trò nhận hướng dẫn phụ trong huấn luyện. |
| RT / PVT / KSS | Thời gian phản ứng tính bằng giây / bài kiểm tra cảnh giác qua phản ứng / thang tự đánh giá buồn ngủ 1–9. Nhãn phản ứng chậm, KSS và nhắm mắt kéo dài không đồng nhất. |
| 1/RT | Tốc độ phản ứng nghịch đảo, đơn vị 1/giây. mean(1/RT) khác 1/mean(RT). |
| LOPO | Lần lượt giữ toàn bộ dữ liệu một người ra ngoài để chấm. 13 người phát triển tạo 13 lượt ngoài. |
| Nhóm học / chọn / chấm | Học trọng số / chọn cấu hình, ngưỡng, thời điểm dừng / đo kết quả chưa dùng cho các quyết định đó trong lượt tương ứng. |
| Seed | Số khởi tạo ngẫu nhiên. Dùng đủ [11, 29, 47]; ba lần khởi tạo không phải ba nhóm người độc lập. |
| AUC | Khả năng xếp mẫu dương cao hơn mẫu âm; 0,5 là mức xếp hạng ngẫu nhiên trong điều kiện phù hợp. |
| BA / FPR / Brier | Độ đúng cân bằng hai lớp / tỷ lệ báo dương sai trong mẫu âm / sai số xác suất bình phương, thấp hơn tốt hơn. |
| Điểm phần trăm | Từ 60% lên 62% là tăng 2 điểm phần trăm; trên thang 0–1 là +0,020. |
| OOF / Nested OOF | Dự đoán cho người không tham gia học bản mô hình tạo dự đoán đó / lồng thêm vòng loại trừ để cả người chấm ngoài và người nhận gợi ý đều không bị dùng học Thầy. |
| Bootstrap theo người | Lấy mẫu lại cả người cùng mọi phiên của họ để ước lượng khoảng bất định; không coi các cửa sổ chồng nhau là người độc lập. |
| Giám sát phụ / chưng cất | Học thêm chỉ số sinh lý liên tục / học từ xác suất dự đoán của Thầy. Chưng cất không chỉ dùng quyết định sau ngưỡng. |
| Kiểm tra chất lượng (QC) | Kiểm tra tín hiệu, ảnh, thời gian, giá trị thiếu và độ tin cậy của phép đo. |
| Học trước (pretraining) | Học biểu diễn từ nguồn ngoài rồi điều chỉnh trên DROZY; không gộp các nhãn khác nghĩa. |
| AVR / PERCLOS / SEM | Biên độ mí chia vận tốc đỉnh (giây) / tỷ lệ thời gian mắt nhắm theo định nghĩa khóa / chuyển động mắt chậm. Chỉ báo ảnh chưa tự chứng minh sự kiện sinh lý. |
| Burstiness / EA | Đặc trưng biến thiên phổ qua nhiều đoạn / căn chỉnh Euclid bằng thống kê hiệp phương sai. Không mặc định chúng khử mọi khác biệt hộp sọ hay mọi nhiễu mắt. |

### 2.1. Bất biến

- Không sửa dữ liệu gốc, báo cáo, mô hình hay kết quả run01.
- Không mở dữ liệu gốc Người 1 trong P0–P5; chặn ngay tại bộ nạp dữ liệu, không chỉ lọc sau khi đã đọc.
- Người 1 **đã được đánh giá trong run01 và các vòng trước**. Khóa lại trong v2 không biến người này thành tập kiểm chưa từng quan sát. P6 là kiểm tra bổ sung sau khóa của vòng v2.
- Mọi phép chuẩn hóa, chọn đặc trưng, ngưỡng, mục tiêu phụ, bộ cổng và dừng sớm phải tuân thủ phép chia người.
- Không dùng BatchNorm với track_running_stats=False làm đầu ra một người phụ thuộc các mẫu khác trong lô chấm. Kiểm tra dự đoán một mẫu so với cùng mẫu trong các lô khác.
- Tách nhánh EEG-only và EEG+EOG từ dữ liệu, tên mô hình tới bảng kết quả. Bỏ Fz là kiểm tra độ nhạy với nhiễu, không phải chứng nhận EEG sạch.
- Chạy CPU trên PC; chưa suy luận khả năng chạy ESP32-P4 từ kết quả PC.
- Môi trường dự kiến D:/test_cam/ir_eeg_poc/.venv/Scripts/python.exe. Phiên bản ghi trong v2 là thông tin lịch sử; P0 ghi lại Python, PyTorch, OpenCV, scikit-learn, scipy, pyedflib, onnxruntime và av thực tế.
- Không đổi tiêu chí chính sau khi xem điểm. Khi cần thay hợp đồng sau đó, tạo lượt nghiên cứu mới, nêu dữ liệu phát triển đã được xem, không diễn giải lại như kế hoạch đăng ký trước.

## 3. P0 — Hợp đồng đánh giá, thời gian và dữ liệu

### 3.1. Đơn vị và bài toán

**Bài toán chính duy nhất để quyết định lợi ích:** M1a-assess, Mode 0, nhãn mean RT ≥ 450 ms, AUC gộp các dự đoán ngoài mẫu ở cấp phút. Đây là lựa chọn thực nghiệm của v2.1; không gọi ngưỡng trung bình phút 450 ms là chuẩn PVT lapse hay chuẩn vận hành đã được chứng nhận.

BA, FPR và Brier là các điều kiện bổ sung. Mode 1 và các bài phụ phải báo đầy đủ nhưng không được dùng để cứu một kết quả không đạt ở tiêu chí chính.

| Mã | Đầu vào, thời điểm xuất và nhãn | Vai trò |
|---|---|---|
| M1a-assess | Các phút [60,120), [120,180), …, [540,600). Tại cuối phút b, dùng đúng camera/EEG trong [b−60,b), chia hai đoạn 30 giây. Nhãn từ các kích thích có cả thời điểm xuất hiện và phản ứng nằm trong phút đó; tối thiểu 3 phản ứng hợp lệ. mean RT ≥ 0,450 giây; kèm mục tiêu mean(1/RT). | Đánh giá trạng thái trong phút vừa qua, **không phải dự báo phút kế tiếp**. Mỗi phút chỉ có một nhãn và một dự đoán. |
| M1a-forecast (thăm dò tùy ngân sách) | Tại đầu phút a ≥ 60, dùng [a−30,a) dự báo nhãn phút [a,a+60) theo cùng quy tắc tạo nhãn. | Bài dự báo riêng. Không trộn kết quả với assess; không dùng mở cổng chính. |
| M1b-KSS | Một phiên một nhãn: 1–5 so với 7–9, bỏ 6. Nhánh chuyên biệt gộp xác suất các đoạn 30 giây không chồng trong [60,600) bằng trung bình; chỉ có một mất mát cấp phiên. Cần ≥80% đoạn hợp lệ. | Đối chiếu cấp phiên. Không sao chép một nhãn phiên thành hàng trăm mẫu độc lập. Không tuyên bố đạt Euro NCAP chỉ vì dùng ngưỡng KSS 7. |
| M2a-PVT | Tại kích thích t, dùng [t−30,t), nhãn local RT ≥ 0,500 giây theo manifest cũ. | Dự báo phản ứng của kích thích sắp diễn ra; không đồng nghĩa dự báo khởi phát ngủ hay cảnh báo sớm trước bao nhiêu giây. |
| M2b-eye/head | Video liên tục ở nhịp gốc hoặc nhịp khóa, phát hiện nhắm mắt kéo dài ≥1,2 giây; gật đầu là sự kiện riêng có định nghĩa quan sát. | Đánh giá sự kiện và độ trễ theo nhãn người. Không tự gọi các sự kiện này là microsleep sinh lý. |

**Cách dùng encoder 30 giây cho phút:** encoder là bộ biến đổi tín hiệu thành đặc trưng. Với M1a-assess, cùng mô hình xử lý hai nửa phút, trung bình hai xác suất để tạo một xác suất phút; đầu hồi quy cũng gộp ở cấp phút. Tính mất mát huấn luyện và thước đo ở cấp phút. Thầy và Trò dùng cùng phép gộp; mục tiêu phụ liên tục cũng gộp đúng cùng phút. Không dùng nhãn nửa phút như thể đã được đo riêng.

Mỗi nửa phút cần ≥80% độ phủ camera và tín hiệu sinh lý hợp lệ để vào bảng ghép sạch; ghi riêng số mẫu chỉ camera. Khóa quy tắc QC sinh lý ở P0 từ thông số thiết bị/nhóm học, không chọn bằng điểm người chấm. Quy tắc “phản ứng kết thúc trong phút” có thể loại một số phản ứng dài ở biên phút: phải đếm số lượng và phân bố RT bị loại. Báo thêm phân tích độ nhạy gán nhãn theo thời điểm kích thích với phản ứng hoàn tất sau biên (nhãn chỉ có khi phản ứng đã xảy ra), giữ nguyên dự đoán trước biên; không dùng phân tích phụ này đổi cổng chính.

**Quy mô phải tính lại, không ép khớp v2:**
- run01 ghi 13 người phát triển (2–14), 33 phiên video, 29 phiên đạt đồng bộ chặt; loại 4-2, 5-3, 6-3, 8-2 khỏi so sánh ghép EEG.
- M2a có mốc lịch sử 2.502 mẫu đồng bộ, 341 dương. Số 253 phút, 26 phiên KSS và 1.346 mẫu mắt mở trong v2 cần tái lập bằng manifest trước khi dùng; quy tắc mới có thể đổi số mẫu.
- Ghi số người, phiên, đơn vị chấm, hai lớp và lý do loại theo từng bài toán/chế độ. Nếu lượt học chỉ có một lớp thì bài toán đó chưa chạy được theo phép chia hiện tại.
- Bài chính chỉ đi tiếp khi các lượt học/chọn có thể tạo đánh giá hai lớp hợp lệ. Nếu không, dừng kết luận chính, vẫn làm QC và nhánh thăm dò; sửa hợp đồng dựa trên tính khả thi nhãn trước khi xem điểm.
- Có người chấm ngoài chỉ một lớp: không gán AUC người đó bằng 0,5; ghi không xác định. AUC chính gộp ngoài mẫu vẫn tính được nếu toàn bộ có hai lớp, kèm số người đủ lớp cho AUC trong người.
- Thêm mốc đoán tỷ lệ lớp từ tập học. Ví dụ 29/253 phút dương thì đoán tất cả âm đạt 88,5% Accuracy; 86,2% Accuracy riêng lẻ chưa chứng minh tốt.

### 3.2. Hiệu chuẩn: giữ hai chế độ nhưng không giả định phiên đầu tỉnh táo

| Chế độ | Quy tắc |
|---|---|
| Mode 0, chính | Không yêu cầu 60 giây làm mốc cá nhân. Chuẩn hóa camera bằng thống kê tập học và đặc trưng hình học phù hợp; không dùng thống kê toàn phiên chấm. EEG có thể có biến thể EA thích nghi từ quá khứ, phải gắn nhãn online-adapt và báo đối chứng không EA; không gọi biến thể thích nghi là không sử dụng dữ liệu cá nhân. |
| Mode 1, phụ | Dùng [0,60) của **từng phiên** làm mốc không nhãn; không gọi đó là tỉnh táo. Camera chỉ lấy mốc camera; EEG/EOG chỉ dùng cho B/T hoặc hướng dẫn lúc học. Đóng băng mốc sau giây 60. Không phụ thuộc phiên 1, vì có người thiếu phiên đó. |

- Mốc hợp lệ khi ≥80% khoảng thời gian có phép đo sử dụng được; cách tính độ phủ và tín hiệu nhiễu phải khóa trong contract. Không tìm một phút đẹp hơn ở tương lai để thay mốc.
- Thiếu mốc: ghi rõ dùng mô hình Mode 0 dự phòng trong hệ vận hành. Báo riêng Mode 1 trên tập đủ mốc và chính sách dự phòng trên toàn tập.
- So Mode 0/Mode 1 trên **cùng ID mẫu và cùng khoảng thời gian**. Với M2a, bảng so chế độ chỉ dùng t ≥ 90 giây để lịch sử 30 giây không đụng phần hiệu chuẩn.
- Giữ bảng M2a-original ở Mode 0 theo đúng tập run01 để đối chiếu 57,0% person_BA; bảng đó tách khỏi bảng chế độ mới. Các mô hình A/T/C trong mỗi bảng dùng cùng tập giao hợp lệ, không loại mẫu theo kết quả dự đoán.
- Một nhánh enrollment tỉnh táo có giám sát chỉ là thí nghiệm mở rộng nếu sau này có quy trình vận hành tương ứng; không gộp với Mode 1 này.

### 3.3. Chia người, chọn cấu hình và chống rò rỉ

1. Giữ 13 lượt LOPO ngoài của split_manifest.json run01. Bên trong mỗi lượt, chỉ dùng 12 người còn lại để chia 3 nhóm chọn nội bộ. Có thể điều chỉnh nhóm nội bộ theo nhãn bài mới **trước khi học**, phải lưu manifest mới và lý do; không thay người chấm ngoài.
2. Chọn kiến trúc, mục tiêu phụ, chuẩn hóa, trọng số mất mát, ngưỡng quyết định và điều kiện mở nhánh trên dữ liệu nội bộ. Không xem điểm người chấm ngoài để quyết định có chạy Trò cho chính người đó hay không.
3. Chọn số vòng học bằng ba lượt nội bộ, sau đó học lại trên đủ 12 người ở mỗi seed với số vòng đã chọn. Không mặc định một mô hình chỉ học 8/12 người là mô hình đã học đủ 12 người. Nếu dùng tổ hợp mô hình thay thế, phải khóa và áp dụng công bằng cho A/T/C.
4. Ngưỡng phân loại: tối đa hóa BA trên dự đoán nội bộ ngoài mẫu; hòa thì ưu tiên FPR thấp hơn, rồi ngưỡng gần 0,5 hơn. Không chọn ngưỡng theo người chấm. Nếu có hiệu chỉnh xác suất, chỉ học nội bộ và tính vào ngân sách.
5. Nested OOF cho Thầy: khi X chấm ngoài và Y nhận gợi ý, mọi thành phần học được của Thầy (camera, EEG, bộ cổng, hiệu chỉnh, chuẩn hóa) đều không dùng nhãn hay dữ liệu học của X/Y. Thống kê thích nghi không nhãn trên quá khứ Y chỉ được dùng nếu đúng chế độ triển khai đã khóa. Áp dụng cùng nguyên tắc khi chọn cấu hình Trò trong vòng nội bộ.
6. Bộ đọc ảnh học trước từ bên ngoài chỉ được dùng nếu kiểm tra nguồn không chứa người chấm DROZY. Những bước học/tinh chỉnh từ DROZY phải ở trong lượt chia người.
7. Kiểm tra nhân quả bằng cắt bản ghi tại thời điểm dự đoán và thay dữ liệu tương lai: đầu ra trước đó phải không đổi. Không lọc hai chiều, nội suy từ khung tương lai hoặc chuẩn hóa bằng cả phiên.
8. Chấm mô hình trên người ngoài không dùng EEG, kể cả để bỏ các mẫu camera khó. Tập giao dùng đánh giá nghiên cứu có thể dựa QC nguồn đã khóa nhưng phải báo riêng độ phủ và bảng camera rộng hơn.

### 3.4. Thống kê và ý nghĩa của “đạt”

- Báo từng seed và trung bình thước đo ba seed; không lấy điểm của một tổ hợp ba seed thay cho trung bình ba lần chạy. Nếu triển khai tổ hợp, đánh giá riêng.
- So sánh có cặp theo cùng ID. Khoảng tin cậy 95% cho chênh lệch: 5.000 lần bootstrap theo người, giữ mọi phiên/phút của người được lấy lại, cùng mẫu lấy lại cho hai mô hình và mọi seed. Không xác định khi không đủ hai lớp; báo tỷ lệ lượt bootstrap bị loại, không che bất ổn.
- Đây là ước lượng bất định trên 13 người phát triển, không đo hết biến động do học lại mô hình và không thay thế một bộ người mới.
- Khóa EEG-only là họ so sánh chính; EEG+EOG là họ phụ. Trong mỗi họ, nội bộ chọn một quy trình C so với A_net; báo thêm từng ứng viên để không che thất bại. Nếu tuyên bố riêng nhiều ứng viên đều có ý nghĩa thống kê, phải hiệu chỉnh nhiều phép so sánh hoặc gọi chúng là thăm dò.
- KSS chỉ 1–3 phiên/người: không giả định hàng trăm nhãn KSS độc lập và không dùng tương quan KSS từng người để mở cổng C_aux.
- **Qua cổng kỹ thuật** nghĩa là đạt các ngưỡng vận hành nghiên cứu đã chọn; **có bằng chứng tăng trên tập phát triển** cần thêm khoảng tin cậy chênh lệch AUC có cận dưới >0. Nếu khoảng còn chứa 0, ghi “ước lượng tăng nhưng chưa đủ chắc”, không gọi đã chứng minh.
- Mọi số ngưỡng trong tài liệu là lựa chọn nghiên cứu v2.1, không phải bảo đảm thống kê hoặc tiêu chuẩn an toàn.

### 3.5. Nhóm mắt mở và thử mất camera

- Mắt mở: dùng luồng mắt đối chứng đã khóa để xác định last5_closed = 0 với ≥80% độ phủ trong 5 giây cuối. Cùng một tập con cho A/B/T/C; không xác định bằng nhãn EEG hoặc theo từng mô hình mới.
- “Mất 30% camera” mặc định là **mất khung theo thời gian**, không phải che 30% diện tích ảnh. Trên lưới 15 Hz, trong mỗi đoạn 10 giây bỏ một khối liên tục 3 giây; vị trí do seed hỏng dữ liệu [101, 202, 303] quyết định, độc lập nhãn, dùng cùng mặt nạ cho mọi mô hình.
- Đặt mặt nạ trên chuỗi khung toàn phiên trước khi tạo cửa sổ để các cửa sổ chồng nhau chịu cùng hỏng dữ liệu. Không lấp bằng khung tương lai. Chạy lại đặc trưng và cờ thiếu; báo tỷ lệ cửa sổ mô hình từ chối dự đoán và khả năng giữ dự đoán.
- Tập chấm sạch được khóa trước. Không âm thầm loại mẫu hỏng để làm đẹp kết quả. Báo điểm trên tập có dự đoán chung kèm tỷ lệ phục vụ; không tuyên bố bền hơn nếu chỉ vì từ chối nhiều hơn.
- Đây là thử độ bền với mất ảnh. Che vùng mắt/mặt trong pixel là thí nghiệm khác, cần mặt nạ và ngân sách riêng. Kết quả của T có EEG khi mất camera không chứng minh C chỉ camera cũng được lợi.

## 4. Git, đầu ra và ngân sách

### 4.1. Quản lý phiên bản

Kho tại D:/test_cam. Bản sửa tài liệu v2.1 không khởi chạy P0–P6, không tự commit/push. Khi thực thi nghiên cứu, không chạy thử nghiệm trực tiếp trên main; giữ mốc sạch hiện có, không reset hoặc ghi đè công việc người dùng.

| Pha | Nhánh | Nhánh nguồn | Tag hoàn tất |
|---|---|---|---|
| P0–P2 | exp/v2-p0-p2-fullface-camera | main hoặc mốc sạch đã ghi | v2-p2-camera-baseline |
| P3 | exp/v2-p3-eeg-gated-teacher | P0–P2 | v2-p3-teacher-evaluated |
| P4 | exp/v2-p4-crossmodal-distill | P3 | v2-p4-distill-result |
| P5A-1 | exp/v2-p5a-eeg-hardware-cui | P3 | v2-p5a-cui-channels |
| P5A-2 | exp/v2-p5a-opt-seedvig | P5A-1 | v2-p5a-seedvig |
| P5B-1 | exp/v2-p5b1-mrl-uta-camera | P4 | v2-p5b1-multidata |
| P5B-2 | exp/v2-p5b2-opt-nthu-video | P5B-1 | v2-p5b2-video-pretrain |
| P6 | release/v2-p6-final-lock | nhánh ứng viên cuối; lấy báo cáo P5A nếu có | v2-final-locked |

- Mỗi nhánh có DECISION_LOG.md: tách từ đâu, giả thuyết, ngân sách, tiêu chí, thay đổi, trạng thái đạt/chưa đạt. Nếu nhánh/tag đã tồn tại, không ghi đè; thêm hậu tố lượt chạy.
- Commit/push mã và báo cáo cả khi kết quả âm; tag “hoàn tất” không có nghĩa mô hình thắng. Gộp mã có kiểm tra và báo cáo đầy đủ; đưa mô hình thành mặc định chỉ theo tiêu chí chọn cuối. Gộp main khi người dùng xác nhận theo quy trình dự án.
- Trước mỗi commit: xem nhánh, staged diff và danh sách tệp. Trước push: kiểm mọi commit sắp đẩy, không chỉ working tree. .gitignore không bảo vệ tệp đã được theo dõi.
- Không đưa lên GitHub: dữ liệu DROZY/Cui/MRL/UTA, video, ảnh mặt/ảnh mắt gốc, EDF/MAT/ZIP/NPY/NPZ/PT/ONNX/joblib, môi trường Python, human_review_pack hay tệp ≥10 MB. Chỉ đưa mã, cấu hình không bí mật, báo cáo và số liệu/biểu đồ tổng hợp đã kiểm tra.
- Kiểm remote và quyền riêng tư; ưu tiên kho private. Không tự tạo kho hoặc đổi remote chỉ từ tên tài khoản/email trong bản cũ. Nếu push bị chặn, ghi lỗi và tiếp tục công việc cục bộ đã được phép.
- Thư mục chạy có code/, p1_fullface/, p2_camera/, p3_eeg_teacher/, p4_distill/, p5_external_multidata/, p6_final/. Git không quản lý các tệp nặng bị bỏ qua: mỗi đầu ra cần mã băm nguồn/cấu hình/mô hình để tránh dùng nhầm giữa nhánh.

### 4.2. Ngân sách và đo thời gian

Không dùng các ước lượng 10–30 phút/pha của v2 như cam kết. P0 chạy đo thời gian kỹ thuật trên tập nhỏ thuộc nhóm học, không xem điểm ngoài; ghi số luồng CPU, bộ nhớ, số mô hình và mọi tầng chia lồng nhau.

Ví dụ 13 lượt ngoài × 3 lượt nội bộ × 3 seed × 2 chế độ = 234 lượt học cho một cấu hình, chưa tính học lại và Thầy lồng nhau. Không suy thời gian từ một lượt học đơn.

- Ưu tiên: QC → A_tab/B1 → A_net/B2 → C_aux cố định → T/KD có điều kiện → P5.
- Tối đa mỗi họ A_net, B2 và C dùng 2 cấu hình đã liệt kê trong contract; C_aux mặc định chỉ một trọng số 0,25 sau chuẩn hóa mất mát. Không mở lưới tham số vô hạn.
- Giới hạn cấu hình là số lựa chọn siêu tham số trong từng phương pháp đã đăng ký, không phải bỏ các đối chứng EEG/EEG+EOG, Mode 0/1 hoặc seed. Lập bảng số lượt cụ thể để không nhân ngân sách ngoài dự kiến.
- P0 ghi ngân sách giờ CPU và danh sách biến thể chính/phụ trong run_budget_v2.json dựa trên đo thực tế. Hoàn tất đủ seed/lượt của nhánh chính trước khi mở nhánh tùy chọn; nếu không đủ, báo nhánh chưa hoàn tất, không chọn seed đẹp để kết luận.
- Lưu cache theo mã băm dữ liệu, phiên bản bộ trích xuất và phép chia; không dùng cache chuẩn hóa/học từ người chấm cho lượt khác.

## 5. Các pha thực hiện

### P0 — Khóa hợp đồng

Tạo nhánh P0–P2 và đầu ra mới. Xuất:
- contract_v2.json: bài chính, định nghĩa thời gian, nhãn, chế độ, số mẫu, tập con, công thức chỉ số, ngưỡng và quy tắc dự phòng.
- split_manifest_v2.json; sample_manifest_v2.csv; exclusion_report_v2.csv.
- evidence_registry.csv: mỗi số liệu nền gắn tệp nguồn, script, mã băm, đơn vị chấm, phép chia và trạng thái tái lập.
- environment_v2.json; run_budget_v2.json; DECISION_LOG.md.

Xác minh mã băm SHA-256 ba ONNX từ models_locked/ và eye_protocol.json run01; không thay bản khóa. Tái lập M2a-original trên đầu ra lịch sử trước, giải thích sai khác nếu có. Không ép kết quả phút mới khớp số cũ.

**Đi tiếp:** hợp đồng có thể chạy, chống rò rỉ qua kiểm tra, bài chính có lớp hợp lệ. Nếu thiếu nhãn người cho M2b, tiếp tục các pha khác; M2b chỉ xuất đo kỹ thuật cho đến khi có nhãn.

### P1 — Bốn luồng toàn khuôn mặt

Giữ YuNet 0,80 → PFLD 68 điểm → mắt 32×32. Mã cũ thật sự trả 68 điểm; 99,81% “khung sạch” trong run01 là kết quả luồng mắt, không chứng nhận đúng toàn bộ miệng/cằm/đầu.

| Luồng | Đặc trưng và giới hạn |
|---|---|
| Mắt | p_closed_36/42/pair, EAR (tỷ lệ hình học mở mắt), vận tốc, AVR, kích thước/cờ biên. Luồng legacy phải khớp run01 trong 1e−6 trên cùng khung. AVR tính từ nhịp khung gốc trước khi gộp 2 giây; vận tốc từ ảnh 15 Hz có độ phân giải hạn chế. |
| Đồng tử | Trọng tâm vùng tối trong mắt khi p_closed <0,40; chuẩn hóa theo khóe mắt, bù chuyển động đầu; năng lượng 0,3–1,5 Hz và độ đứng yên. Có cờ độ tin cậy; vùng tối có thể là mi, bóng hoặc phản sáng. |
| Miệng | MAR trong/ngoài (tỷ lệ mở miệng), diện tích miệng chia **bình phương** khoảng cách hai mắt IOD để vô thứ nguyên; độ dài đợt mở miệng. Mở miệng không tự đồng nghĩa ngáp. |
| Đầu/lông mày | pitch/yaw proxy, roll, head_y/IOD, khoảng lông mày–mắt/IOD; góc solvePnP kèm thông số camera/mô hình mặt và sai số chiếu lại. Đây là ước lượng hình học, không đo trực tiếp độ chùng cơ. |

**QC:** lưu tỷ lệ thiếu theo luồng/người/phiên. Mục tiêu ≥99% chạy được là chẩn đoán kỹ thuật, không đủ làm nhãn đúng.
- Chọn trước tập xem ảnh đa dạng về kính, quay đầu, ngáp, tối và mất mặt; giữ riêng phần điều chỉnh và phần kiểm lại. Người duyệt chấm sai vị trí/cắt thiếu và sự kiện; không xem dự đoán buồn ngủ khi chấm.
- Tương quan với annotations-auto là kiểm tra đồng thuận, không phải chuẩn đúng tuyệt đối. Báo sai số, độ lệch và ví dụ thất bại; r≥0,75 chỉ là mục tiêu tham khảo.
- So đồng tử với EOG trên dữ liệu học nội bộ, cùng cửa sổ và xử lý nhiễu; không lấy tương quan từ toàn bộ 13 người để chọn đặc trưng cho mọi lượt. Tương quan thấp không ép bỏ toàn bộ ý tưởng: cho một biến thể phụ đã khóa và so có/không đồng tử bằng nội bộ.
- Nếu ảnh 32×32 quá nhỏ, cho đúng một biến thể lấy đồng tử từ crop 64×64 **trên ảnh nguồn**, không chỉ phóng ảnh 32×32; khóa trước khi chấm. Không dùng EOG khi camera vận hành để quyết định giữ khung.
- Nếu cần mở lề dưới để thấy cằm, giữ nguyên extractor legacy cho đối chứng; crop mới là phiên bản riêng, không đồng thời đòi mắt mới khớp tuyệt đối run01.
- Nếu một luồng chưa đạt, dùng cờ thiếu và chạy các luồng đạt. Không bịa giá trị hoặc chặn cả nghiên cứu chỉ vì đồng tử chưa dùng được. Mọi lựa chọn phiên bản có học từ DROZY phải ở trong phép chia; thay thiết kế sau khi xem ngoài mẫu làm kết quả tương ứng trở thành thăm dò.

Đầu ra: p1_extract_fullface_ir.py, p1_audit_fullface.py, traces cục bộ, QC và danh sách lỗi cần duyệt.

### P2 — Đối chứng camera và phát hiện nhắm mắt dài

Chuỗi 30 giây gồm 15 bước × 2 giây; đặc trưng sự kiện mắt tính ở nhịp cao rồi mới gộp. Giữ so sánh:
1. A0_run01_eye: tái lập A3_temporal_split_lr trên M2a-original. Với bài mới, dùng cùng họ đặc trưng nhưng học lại theo nhãn mới, không gán mốc 57% cho M1a.
2. A1_eye_kin_lr: mắt + AVR + hiệu chuẩn nhân quả.
3. A2_fullface_late_fusion: bộ phân loại theo mắt, miệng, đầu; thêm đồng tử nếu chọn nội bộ. Bộ ghép chỉ học từ dự đoán nội bộ ngoài mẫu.
4. A3_fullface_hgb: mô hình cây tăng cường nông, max_depth=3, min_samples_leaf=30 là cấu hình ban đầu.
5. A4_fullface_tcn_gru = A_net: tích chập theo thời gian rồi GRU 32 nút (mạng gom lịch sử), LayerNorm, attention pooling (gộp có trọng số) trong cửa sổ đã quan sát; đầu phân loại và hồi quy 1/RT. Khóa trọng số mất mát đầu chính/hồi quy và chuẩn hóa mục tiêu trong nhóm học.
6. A_prior và A_pure_quality_only: mốc tỷ lệ lớp và mô hình chỉ dùng độ phủ/cờ chất lượng để kiểm đường tắt.

A_best là quy trình chọn ứng viên camera tốt nhất bằng nội bộ, không phải tên mô hình thắng sau khi nhìn người ngoài. A_net là đối chứng cùng kiến trúc bắt buộc cho C. Báo cả hai.

Nếu mô hình chỉ dùng chất lượng có tín hiệu, điều tra fps/phiên/mất ảnh và nhãn; không tự kết luận có rò rỉ, cũng không ép điểm về 0,50. Báo kiểm soát và giới hạn.

**M2b riêng:** giữ hai ngưỡng mắt 0,60/0,40 và gap_limit=2,5×d, với d là khoảng cách khung danh định. Nhắm liên tục ≥1,2 giây tính trên thời gian quan sát hợp lệ; không nối qua khoảng thiếu dài. Người duyệt xác định đợt nhắm/gật độc lập, ghép cảnh báo một-một với sự kiện theo quy tắc khóa trước. Báo độ trễ từ đầu sự kiện, tỷ lệ phát hiện, phân bố độ trễ và số báo nhầm/giờ trên thời lượng được chấm đầy đủ. Mục tiêu <1,5 giây tính cả xử lý và chờ đủ 1,2 giây; không coi đó là kết quả đã đạt. 24 clip chọn lọc chưa đủ để ước lượng báo nhầm trên hàng giờ; thiếu nhãn thì chỉ báo số cảnh báo/giờ, kể cả phiên KSS≤3.

**Đi tiếp P3:** chỉ cần luồng camera có thể tái lập và phép đánh giá sạch. Camera toàn mặt chưa thắng vẫn được đi tiếp với đối chứng tốt nhất nội bộ; ghi đúng kết quả âm. Không dùng điều kiện “thắng 2/3 bài” để chặn thử EEG hoặc C_aux.

### P3 — EEG, Thầy có cổng và hai đường mở P4

#### P3.1. Đặc trưng và mô hình

- DROZY: EEG lọc một chiều sosfilt 1–45 Hz, hạ xuống 128 Hz có chống chồng phổ; giữ trạng thái lọc theo thời gian và xử lý khởi động. Mười đoạn 3 giây cho một lịch sử 30 giây.
- EEG phổ: DE (entropy vi phân của tín hiệu lọc theo giả định đã ghi) hoặc log-power cho 1–4, 4–8, 8–10, 10–13, 13–20, 20–30 Hz. Các tỷ số theta/beta, low-alpha/high-alpha, (theta+alpha)/beta tính từ **công suất**, không chia trực tiếp các giá trị DE; khóa epsilon từ nhóm học.
- Burstiness: std, q90−q50, max−median trên mười giá trị **log-power** từng dải. Việc lấy log có thể giảm ảnh hưởng hệ số biên độ cố định; không bảo đảm khử mọi khác biệt cá nhân và không gọi là phát hiện spindle đã xác nhận.
- Bipolar: Cz−Pz, C3−C4, C3−Pz, C4−Pz, Fz−Pz. Các đạo trình phụ thuộc tuyến tính: nếu dùng ma trận hiệp phương sai cần chọn cơ sở độc lập hoặc regularization trước nghịch đảo/log ma trận.
- Streaming EA trên DROZY: Mode 0 khởi tạo bằng ma trận từ nhóm học; cập nhật bằng khối 3 giây không chồng đã kết thúc trước khối đang biến đổi. Không đếm một khối nhiều lần vì nhiều cửa sổ chồng. Reset mỗi phiên. Mode 1 dùng ma trận [0,60) cố định. Khóa shrinkage/epsilon nội bộ và báo có/không EA. EA là biến thể riêng, không phải thay thế trực tiếp việc sửa BatchNorm.
- Nếu dùng tọa độ log ma trận hiệp phương sai, ghi rõ công thức Log-Euclidean, ma trận tham chiếu và cách vector hóa; không dùng lẫn tên các phép ánh xạ hình học.
- EOG có luồng lọc riêng đủ giữ dải 0,3–1,5 Hz; không lấy tín hiệu đã lọc EEG thông cao 1 Hz để đo toàn dải SEM. Báo EOG-only như đối chứng nguồn tín hiệu khi đủ ngân sách.

Mô hình: B1_eeg_rich_tab (Ridge/L2 Logistic), B2_eegnet_gru_30s (encoder EEGNet 3 giây + GRU 32), B2_cui_pretrain, B_psg_full. Giữ ba seed cho mạng; phiên bản không ngẫu nhiên không giả tạo ba kết quả.

**Cui:** tệp hiện có chỉ chứa EEGsample (2952,30,384), subindex và substate. Không có thời gian/phiên xác minh chuỗi. Chỉ học trước encoder **3 giây**, thay đầu ra khi chuyển DROZY và học phần GRU từ chuỗi DROZY. Không ghép mười hàng Cui thành lịch sử 30 giây, không gọi thứ tự hàng là Streaming EA nhân quả. Chuẩn hóa nguồn từ nhóm học; nếu căn chỉnh theo người trên toàn bản ghi chấm thì đó là điều kiện ngoại tuyến riêng, không thuộc kết quả chính. Dữ liệu Cui đã xử lý ngoại tuyến: học trước hợp lệ nhưng không chứng minh luồng nguồn là trực tuyến.

Thầy T_gated_eeg / T_gated_psg ghép dự đoán camera và sinh lý bằng cổng nhẹ với z_cam, z_eeg, tỷ lệ mắt nhắm 5 giây cuối, độ phủ 30 giây, |p_cam−0,5| và biên độ EEG. Độ xa 0,5 chỉ là chỉ báo tự tin, không phải độ chắc chắn đã hiệu chỉnh. Cổng được học Nested OOF. Chạy thêm no_Fz (Cz,C3,C4,Pz), báo tương quan nhiễu và hạn chế còn lại.

#### P3.2. Cổng KD — chỉ dành cho C_full_kd

Trong **mỗi lượt ngoài**, đánh giá T với A_best bằng dự đoán nội bộ ngoài mẫu trên M1a-assess Mode 0. Tính delta = T−A trên cùng mẫu. Mở KD khi **đồng thời**:
- Trung bình ba seed: ΔAUC ≥ +0,020 **VÀ** ΔBA ≥ +0,020.
- ΔAUC >0 và ΔBA >0 ở **cả 3/3 seed**.
- ΔFPR ≤ +0,020 ở từng seed; trung bình ΔBrier ≤0.

Đây là cổng phân bổ thử nghiệm, không phải kiểm định ý nghĩa thống kê. Báo riêng điểm ngoài của T theo mục 3.4. Nếu không đạt, KD tắt trong lượt đó; quy trình C_full_kd dùng C_aux tương ứng nếu có, nếu không dùng A_net. Ghi đủ lượt bật/tắt, không loại lượt không đạt khỏi bảng. Không lấy một nhóm mắt mở hoặc bài phụ để mở lại cổng chính.

#### P3.3. Cổng AUX — độc lập hoàn toàn với KD

**Không yêu cầu T thắng.** Giữ hai mức:

**AUX-core, thử nghiệm cố định được phép:** nếu tín hiệu đồng bộ, QC và mục tiêu liên tục hợp lệ, chạy một C_aux_eeg và một C_aux_psg đã khóa ngay cả khi tương quan yếu. Mục tiêu EEG mặc định là log((theta+alpha+epsilon)/(beta+epsilon)) và std log-power theta/alpha qua mười đoạn; PSG thêm log năng lượng EOG trong dải SEM. Chuẩn hóa mục tiêu bằng thống kê nhóm học, chuẩn hóa mất mát theo số chiều hợp lệ. Không chia cho độ lệch chuẩn gần 0; bỏ chiều hằng bằng quy tắc nhóm học. Nếu không còn mục tiêu hợp lệ thì bỏ AUX có ghi lý do.

**AUX-evidence, điều kiện để mở một biến thể mục tiêu phụ bổ sung:** khóa trước danh sách tối đa ba bộ mục tiêu, đơn vị tính và thống kê. Dùng 1/RT, không dùng KSS từng người. Với M1a dùng cùng các phút hợp lệ và mean(1/RT); phân tích theo kích thích M2a là bảng riêng, không lấy 91–270 kích thích làm cỡ mẫu cho bài phút.

- Tính ρ Spearman có dấu theo người trên nhóm học nội bộ; cần ít nhất 10 đơn vị hợp lệ có biến thiên ở cả hai đại lượng. Báo cả số phiên và số đơn vị; không chọn người có tương quan đẹp.
- Nếu chưa có giả thuyết chiều đủ chắc, thống kê khóa là median(|ρ_person|) ≥0,15. Báo cả median(ρ), |median(ρ)| và dấu từng người; chúng không tương đương. Không suy ra quan hệ cùng chiều ở người mới chỉ từ trị tuyệt đối.
- Đòi thêm p<0,05 đã hiệu chỉnh Holm trên các bộ mục tiêu được thử, theo phép kiểm cho **chính thống kê đã khóa**. Không lấy p thường của spearmanr rồi coi các cửa sổ là độc lập.
- Hoán vị phải bảo toàn phụ thuộc thời gian và ranh giới phiên: chỉ dùng hoán vị khối/dịch chuỗi trong phiên nếu điều kiện gần ổn định và độ dài chuỗi cho phép; chọn độ dài khối từ nhóm học, ít nhất bằng lịch sử đầu vào, ghi giả định và phân tích độ nhạy. Xu hướng thời gian mạnh hoặc chuỗi quá ngắn làm phép kiểm không đáng tin thì ghi p không xác định, không ép qua cổng.
- Tương quan gộp nhiều phiên của một người có thể do khác biệt phiên; báo thêm liên hệ sau khi loại mức nền phiên như kiểm tra độ nhạy, không gán liên hệ giữa phiên thành biến động tức thời.
- Không đạt hoặc không tính được p: vẫn giữ AUX-core; không mở biến thể dò thêm. Mức 0,15 là điều kiện thực nghiệm, không tự chứng minh ý nghĩa thống kê.

Như vậy ý tưởng giám sát phụ được bảo vệ, nhưng cơ hội dò mục tiêu sinh lý được giới hạn. Tương quan không chứng minh camera có thể tái tạo tín hiệu đó; lợi ích cuối phải đo ở P4.

### P4 — Trò chỉ camera và tiêu chuẩn công nhận lợi ích

Các nhánh dùng cùng A_net, đầu vào, phép chia, seed, ngân sách chọn và phần mất mát chính:
- A_net: không hướng dẫn phụ.
- C_aux_eeg: AUX-core EEG, lambda_aux=0,25 sau chuẩn hóa mục tiêu/mất mát.
- C_aux_psg: AUX-core EEG+EOG, báo riêng.
- C_full_kd_eeg / C_full_kd_psg: chỉ bật khi cổng KD của nguồn tương ứng đạt; học xác suất mềm Nested OOF, có/không AUX theo cấu hình đã khóa.

**KD cơ bản:** dùng BCE với xác suất mềm ở nhiệt độ 1, lambda_kd=0,25; trọng số tin cậy mặc định g=1. Cổng tin cậy theo mẫu là một biến thể nội bộ riêng, phải định nghĩa từ thông tin Thầy/đầu vào và học nội bộ; không cho nó biết đúng/sai của người chấm.

**Giữ ý tưởng căn chỉnh tầng ẩn nhưng chưa bật mặc định:** các Thầy OOF được học độc lập có thể hoán vị/xoay tọa độ 32 chiều. Không ép vector camera khớp trực tiếp mọi h_teacher như thể cùng hệ tọa độ. Chỉ thử sau KD cơ bản, dùng ánh xạ riêng theo Thầy hoặc quan hệ khoảng cách trong cùng một Thầy; chọn và học ánh xạ trong nhóm học, ghi công thức cosine/contrastive và ngân sách. Thiếu điều kiện thì hoãn nhánh này, không bỏ ý tưởng khỏi chương trình.

**Đối chứng để hiểu cơ chế:** trên ngân sách đã khóa, thêm một C_aux dùng mục tiêu phụ dịch lệch thời gian trong phiên đủ dài (bảo toàn độ trơn nhưng phá ghép đúng), đánh dấu giới hạn vì trạng thái chậm có thể vẫn tương quan. Đối chứng này giúp kiểm tra hiệu quả chỉ do nhiệm vụ phụ chung; không phải cổng buộc dừng AUX-core.

**Cổng P4 về lợi ích:** đánh giá ngoài mẫu của quy trình C đã chọn nội bộ so với A_net, chỉ M1a-assess Mode 0, cùng tập. Cần đồng thời:
- Trung bình ΔAUC ≥ +0,015 **VÀ** trung bình ΔBA ≥ +0,020.
- ΔAUC >0 và ΔBA >0 cả 3/3 seed.
- ΔFPR ≤ +0,020 từng seed **VÀ** trung bình ΔBrier ≤0.

Báo khoảng tin cậy chênh lệch AUC theo mục 3.4. Đạt ngưỡng nhưng chưa chắc thống kê: ghi ứng viên triển vọng, không khẳng định cải thiện chắc chắn. Bài phụ/Mode 1 có thể có tín hiệu riêng nhưng không đổi kết luận cổng chính.

**Hai kết luận khác nhau:** C thắng A_net chứng minh lợi ích so với cùng kiến trúc trong giới hạn nghiên cứu; chưa chứng minh C là camera tốt nhất. Luôn so thêm với A_best/A_tab để chọn bàn giao. Không chọn C chỉ vì có EEG dạy nếu mô hình camera đơn giản tốt hơn.

Kiểm tra chạy độc lập từ khung camera và trạng thái camera: bỏ đầu phụ, chặn đọc EDF/EEG/EOG, nhãn và cache đặc trưng chứa sinh lý. So ít nhất 5 mẫu tham chiếu và một đoạn liên tục với đầu ra trước xuất, sai khác <1e−6 trong cùng môi trường số học; kiểm reset/mất khung/thiếu mốc. Nếu khác môi trường số học, định trước dung sai thích hợp và kiểm cả quyết định, không nới sau khi thấy lỗi.

### P5A — Cấu hình điện cực và nguồn ngoài

**P5A-1, không tải thêm:** Cui 11 người LOPO, B1 phổ 3 giây và encoder EEGNet 3 giây; không dùng GRU 30 giây hay khẳng định Streaming EA trên Cui.
- Giữ so sánh 30 kênh, 4 kênh O1/O2/Fp1/Fp2 và 5 kênh giống DROZY.
- Thêm kiểm tra có kiểm soát: 30 so với 27 kênh bỏ O1/Oz/O2; 5 kênh DROZY so với chính 5 kênh đó thêm O1/O2. Nếu muốn tách lợi ích vị trí khỏi số kênh, thêm hai kênh không chẩm đã khóa trước làm đối chứng số lượng.
- Cùng tập, phép chia, ngân sách chọn và quy tắc chuẩn hóa; báo tham số mô hình vì đổi số kênh có thể đổi năng lực mạng.
- Kết luận “ảnh hưởng cấu hình kênh trên Cui với thuật toán này”; không gọi là trần phần cứng DROZY hay suy ra chính xác EEG DROZY sẽ tăng bao nhiêu khi thêm chẩm.

**P5A-2, tùy chọn SEED-VIG:** trước tải phải xác minh nguồn, quyền truy cập, giấy phép, dung lượng thực và phạm vi tải được người dùng cho phép; không coi 1–2 GB là số đã xác minh. Tách nhánh trước tải. Kiểm tín hiệu liên tục/thời gian rồi mới xét Streaming EA. Các số CBraMod r=0,646/RMSE=0,259 trong v2 chỉ là mốc cần kiểm nguồn và giao thức: nhãn, người chia, thang đo, kênh và tiền xử lý phải tương thích trước khi so trực tiếp.

### P5B — MRL, UTA và video ngoài

**P5B-1, dữ liệu sẵn trên đĩa:**
- Kiểm kê thực tế MRL Eye và đặc trưng UTA; không suy “đã có toàn bộ video” từ việc có đặc trưng.
- MRL: giữ phép chia 26 người học / 6 người chọn / 5 người kiểm nếu manifest xác nhận. Học mạng mắt 64×64; mục tiêu giảm ≥30% lỗi bỏ sót mắt nhắm so với đối chứng trên **6 người chọn**, kèm mức tăng báo nhắm sai không quá 2 điểm phần trăm. Khóa rồi mới kiểm 5 người một lần; thất bại thì báo, không dùng họ để dò tiếp. Ghi lịch sử nếu tập kiểm đã được xem từ trước.
- Báo macro-F1 (trung bình F1 hai lớp), bỏ sót mắt nhắm và báo nhắm sai riêng; không lấy mốc macro-F1 75,2% để suy ra mức giảm lỗi nhắm.
- UTA-RLDD là video **RGB màu**, 60 người theo nguồn công bố. Nếu chỉ có đặc trưng chớp mắt, chỉ kiểm nhánh chuỗi chớp mắt. Học lại trên UTA với chia theo người đo khả năng áp dụng kiến trúc, khác với chuyển mô hình đã khóa từ DROZY sang UTA; báo rõ loại thí nghiệm.
- Nhãn UTA ba mức không đồng nhất PVT hoặc cách chia KSS của DROZY; không tự gộp nhãn. Không gọi thí nghiệm chỉ chớp mắt là xác minh toàn khuôn mặt.

**P5B-2, tùy chọn tải video:** giữ lựa chọn NTHU-DDD có điều kiện IR được kiểm kê và UTA RGB. Tải có chọn lọc sau kết quả P4/P5B-1 và phạm vi được người dùng cho phép. Giữ metadata điều kiện ánh sáng, người, nhãn và giấy phép. Học trước bộ phận có đầu vào tương thích; không hứa tái sử dụng 100% trọng số, nhất là khi khác kênh ảnh/đặc trưng/đầu ra.

**Bắt buộc khi thay bộ đọc ảnh:** tạo phiên bản mới, trích lại đặc trưng liên quan, chạy lại A_net/A_best và các nhánh C/T được dùng kết luận theo cùng chia người và cổng. Có thể tái sử dụng EEG thô không đổi nhưng không tái dùng dự đoán Thầy có camera cũ làm bằng chứng cho camera mới. P5B là phần mở rộng đã đăng ký, không xóa kết quả P4 ban đầu.

### P6 — Khóa, kiểm bổ sung và báo cáo

1. Chọn loại mô hình và chế độ bằng quy trình nội bộ đã khóa, cân nhắc A_best, A_net và C; không chọn mô hình theo Người 1. Học bản cuối trên 13 người phát triển, ghi seed hoặc quy tắc tổ hợp cố định.
2. final_lock_v2.json gồm mô hình/đặc trưng, hash, phiên bản thư viện, chuẩn hóa, ngưỡng, cách gộp, trạng thái hiệu chuẩn, dự phòng và bài toán thực sự được hỗ trợ. Một mô hình chính không mặc nhiên có đầu ra hợp lệ cho mọi bài phụ; khóa riêng các bộ đánh giá phụ nếu có.
3. Hoàn tất kiểm tra nạp lại trên mẫu phát triển trước khi mở Người 1.
4. Chạy một đợt đánh giá Người 1 sau khóa trong vòng v2. Báo “đã được đánh giá ở run01 và lịch sử trước; giữ ngoài huấn luyện/chọn v2”. Không gọi đây là kiểm cuối hoàn toàn độc lập. Không thay tham số sau khi xem; lỗi phần mềm cần sửa phải lưu cả lần lỗi và lý do chạy lại.
5. Báo từng bài có nhãn/đủ lớp; KSS sau bỏ 6 có thể chỉ còn hai phiên, không suy rộng từ con số đẹp trên hai phiên. M2b thiếu nhãn thì để chưa đo.
6. Xuất FINAL_REPORT_V2.md, bảng theo người/seed, dự đoán ngoài mẫu, cổng bật/tắt, thời gian/bộ nhớ và giới hạn; không công bố mặt gốc trong báo cáo đẩy GitHub.

Biểu đồ:
- A/T/C trên **cùng bài toán, chế độ và đơn vị**. Mốc 57% chỉ thuộc biểu đồ M2a-original person_BA, không nối vào AUC phút.
- Mắt mở và mất camera: kèm độ phủ, số mẫu và phân biệt Thầy với Trò.
- Mode 0/Mode 1 và EA có/không trên cùng tập mẫu.
- Cấu hình kênh nếu P5A đã chạy; không chạy thì ghi chưa thực hiện, không bắt buộc vẽ kết quả.

Không có ứng viên cải thiện vẫn bàn giao đối chứng có thể tái lập và kết quả âm; không dùng một bài phụ để đổi tên thành thành công chính. Để kiểm độc lập trên người mới, cần đợt dữ liệu mới ngoài những người đã dùng phát triển.

## 6. Bằng chứng nền, số liệu cần kiểm lại và nguồn

### 6.1. Đã có nguồn trong repo

- [FINAL_REPORT run01](../../outputs/camera_eeg_target_study_20261125_run01/FINAL_REPORT.md): camera person_BA khoảng 57,0% trên 2.502 mẫu M2a; Thầy chưa qua cổng; chưng cất dừng trước thực thi; Người 1 đã được đánh giá.
- [Mã trích xuất cũ](../../outputs/camera_eeg_target_study_20261125_run01/code/s2_bench_and_extract.py): đầu ra PFLD 68 điểm; chất lượng miệng/đầu chưa suy ra từ tỷ lệ luồng mắt sạch.
- [Tương thích Cui](../../outputs/camera_eeg_target_study_20261125_run01/source_compatibility.md): đoạn 3 giây, khác tham chiếu/tiền xử lý/nhãn; không chứng minh nguồn xử lý trực tuyến.
- [Lịch sử Người 1](../../outputs/camera_eeg_target_study_20261125_run01/holdout_history_audit.md): đọc cùng báo cáo cuối run01 vì bản kiểm lịch sử này được viết trước khi S6 run01 mở Người 1.

### 6.2. Giữ làm giả thuyết từ chẩn đoán, chưa nâng thành bằng chứng xác nhận

Các số bản v2 dẫn nhưng cần tìm script, dự đoán và giao thức trong evidence_registry:
- Miệng+đầu AUC 0,768 ở phút ≥450 ms; AUC trong người 0,652 ở kích thích đơn.
- EAR+AVR hiệu chuẩn Accuracy 86,2% ở phút ≥500 ms.
- Camera+EEG hiệu chuẩn KSS AUC 0,806 → 0,855.
- E2_grid10 mắt mở: pooled AUC 0,701 so với 0,552; within-person AUC 0,635 so với 0,611.
- Burstiness within-person AUC 0,601; EOG SEM person_BA 60,2%.
- Tốc độ 4,1 ms/khung cần ghi rõ đo PFLD riêng hay cả pipeline và điều kiện máy.

Không tìm được nguồn thì giữ nhãn “chưa xác minh”, không xóa ý tưởng được gợi ra từ chúng và không dùng chúng làm thành tích v2.1. Đã xem các chẩn đoán trên 13 người thì phải công bố nghiên cứu có tính phát triển lặp lại, dù từng lượt LOPO được làm đúng.

### 6.3. Nguồn ngoài liên quan tới các sửa đổi

- [UTA-RLDD, nguồn chính thức](https://sites.google.com/view/utarldd/home): RGB, nhãn và phép chia công bố.
- [Nghiên cứu ý nghĩa tương quan chuỗi sinh lý](https://pmc.ncbi.nlm.nih.gov/articles/PMC11752447/): phụ thuộc thời gian ảnh hưởng cỡ mẫu hiệu dụng.
- [Tài liệu scipy.stats.spearmanr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html): giới hạn p xấp xỉ; hoán vị vẫn phải đáp ứng giả định trao đổi mẫu.
- [Nghiên cứu microsleep hành vi](https://pubmed.ncbi.nlm.nih.gov/23008180/): định nghĩa nghiên cứu có thêm hành vi đáp ứng, không chỉ ngưỡng nhắm mắt tùy chọn.

## 7. Kiểm tra trước khi tuyên bố hoàn tất

- [ ] P0 có hợp đồng, nguồn bằng chứng, ngân sách và manifest tính lại.
- [ ] Không dùng dữ liệu Người 1 trong phát triển; công bố đúng lịch sử.
- [ ] Phân biệt assess/forecast, phút/phiên/kích thích/sự kiện, EEG/EEG+EOG.
- [ ] Tập so sánh cùng ID; thiếu lớp, thiếu ảnh, thiếu nhãn người và thiếu mốc được báo.
- [ ] Đủ seed/lượt cho nhánh được kết luận; cổng KD nội bộ tách khỏi quyền thử AUX-core.
- [ ] Không coi số cửa sổ là số quan sát độc lập; báo dấu tương quan và bất định theo người.
- [ ] Cui chỉ dùng 3 giây khi chưa có trình tự thời gian; no_Fz không được gọi là EEG sạch.
- [ ] C so với A_net và A_best; thay extractor phải đánh giá lại phần phụ thuộc.
- [ ] Mô hình cuối chạy từ camera, không đọc EEG/EOG/nhãn; kiểm tra thời gian và nạp lại đạt.
- [ ] Báo rõ đạt/chưa đạt/chưa thực hiện; không cam kết tăng điểm, trần phần cứng hoặc đạt chuẩn vận hành khi chưa có bằng chứng.
