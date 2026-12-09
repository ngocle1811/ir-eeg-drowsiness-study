# Hiện trạng và câu hỏi cho hướng dự báo 120 giây

## Việc trước mắt

Giữ bản KSS 120 giây làm mốc đã có, rồi thiết kế nhánh dự báo riêng dùng cùng bộ 10 số đo. Ưu tiên để agent đánh giá **PVT tương lai** làm đích chính vì có thời điểm phản ứng; đồng thời xem **khởi đầu nhắm hai mắt kéo dài** có đủ nhãn và số người để làm đích sự kiện phụ hay chưa. Đây là đề xuất thứ tự khảo sát, chưa khóa đề cương hoặc tuyên bố hướng nào sẽ thành công.

Không yêu cầu tìm cho ra một số đẹp. Câu hỏi có thể bảo vệ trong đồ án là: “Với cùng camera và cùng giới hạn thời gian quan sát, thầy nào cung cấp thông tin thêm, thông tin đó có truyền được sang camera và cải thiện có giữ được ở người ngoài nhóm học không?” Kết quả không cải thiện vẫn có giá trị nếu phép so đủ công bằng và nêu đúng giới hạn.

## 1. Bản 120 giây hiện tại thực sự làm gì?

Trong mã, mốc `t` là thời điểm xuất dự đoán tính bằng giây từ đầu phiên. Ở `t=120`, bộ trích tính ba đoạn `[0,60)`, `[30,90)`, `[60,120)`, mỗi đoạn dài 60 giây, rồi lấy trung bình thành 10 số. Dấu `)` nghĩa là không lấy mẫu đúng ở đầu mút phải.

| Tên trong code | Ý nghĩa cần diễn giải đúng |
|---|---|
| `mar_p95` | Mức mở miệng ở phân vị 95%, tức phần lớn mẫu thấp hơn mức này |
| `yawn_frac` | Tỷ lệ mở miệng vượt mốc tham chiếu; chưa phải nhãn ngáp thật |
| `pitch_std`, `nod_rate` | Dao động cúi/ngẩng và số lần vượt ngưỡng hình học mỗi phút; chưa phải gật do buồn ngủ được người xác nhận |
| `yaw_std`, `roll_std` | Dao động quay/nghiêng đầu |
| `motion`, `scale_std` | Chuyển động tâm và thay đổi kích thước khung mặt |
| `brow_std`, `brow_p95` | Dao động lông mày và mức cao so với trung vị |

10 số này **không có đầu vào xác suất nhắm mắt trực tiếp**. Không nhầm chúng với 10 số của F_MEAN, vốn thuộc một đường xử lý khác có mắt, miệng, lông mày và 40 số có ngữ cảnh.

Mốc cá nhân là trung vị ba cửa sổ hợp lệ đầu ở phiên sớm nhất; phiên sau dùng lại mốc đó. Mốc miệng dùng 720 mẫu hợp lệ đầu phiên, ở tốc độ mục tiêu 12 mẫu/giây thường gần một phút nhưng có thể muộn hơn nếu mất mặt. Mốc không được xác nhận là lúc tỉnh. Lấy nền và quan sát 120 giây có thể trùng thời gian; không mặc định cần 240 giây.

Trò hiện tại là hồi quy logistic, một mô hình học cách kết hợp các số thành điểm phân loại, dùng `C=0.3`. Khi chấm một người, mô hình và ngưỡng được học bằng người khác. Nhãn KSS thấp ≤5/cao ≥6 là tự báo đầu phiên. Không có đáp án KSS thật mỗi 30 giây.

Kết quả chạy thử 09/12: `frozen120` bắt 14/20 phiên cao, báo ở 3/15 phiên thấp hợp lệ; còn một phiên thấp không có dự đoán ở mốc đầu. Dùng bản đó trượt suốt phiên khiến 14/16 phiên thấp có ít nhất một lần báo. Ứng viên học trên nhiều cửa sổ 120 giây chỉ bắt 4/20 ở mốc đầu, dù giảm số phiên thấp từng báo xuống 1/16. Không thay bản giữ lại bằng ứng viên chỉ vì nhìn tốt ở chỉ số cả phiên.

Phong có các cửa sổ 60 giây nhưng nhánh KSS cả phiên tổng hợp nhiều cửa sổ của gần 10 phút. Điểm cả phiên không phải độ đúng tại phút thứ nhất, cũng chưa phải dự báo một sự kiện tương lai. Chia cửa sổ không tự làm bài toán thiếu thực tế; phần cần đổi là dữ liệu được phép biết lúc xuất điểm và đáp án muốn báo trước.

## 2. Nhãn nhắm mắt tìm thấy

Đã đối chiếu lại 60 mã kiểm nội dung trong hồ sơ kiểm kê nhãn ngày 07/12: đủ 60 tệp, không tệp nào đổi. Không mở lại video để gán nhãn mới.

| Nguồn | Những gì đang có | Phạm vi sử dụng |
|---|---|---|
| Nhãn quan sát mỗi 5 giây | 462 hàng hoàn tất, trong đó 88 O2; 87/88 hàng O2 thuộc người 4 | Chọn vùng cần xem. Không lấy biên ô 5 giây làm thời điểm bắt đầu nhắm mắt |
| Mốc biểu hiện cũ người duyệt chấp nhận | 38 `eye_closed/confirmed` và 2 `yawn/confirmed`, chung 2 phiên của 1 người | Có giá trị kiểm quy trình; do người chấp nhận gợi ý máy, chưa có hai lượt đặt mốc độc lập. Cần kiểm riêng thời lượng ≥1 giây, đồng bộ và trùng sự kiện |
| Gợi ý máy v3.0 | 65 nhắm mắt ≥1,2 giây và 21 gật đầu | Nhãn máy, không tự nâng thành nhãn người |
| Lịch sử duyệt có hỗ trợ máy hiện tại | 57 bản lưu, thực tế chỉ 1 đoạn đã thao tác; 30 lựa chọn “yes”, đều `approximate`, độ phủ `pending` | 57 bản lưu không phải 57 sự kiện; chưa có mốc `confirmed` dài ≥1 giây ở nguồn này |
| Lịch sử chấm mù hiện tại | 0 bản lưu | Không có nhãn chấm mù mới từ công cụ này |
| Phép dự báo sự kiện máy run01 | 70 sự kiện đủ điều kiện theo giao thức cũ, từ 6 người | Đích thay thế để phát triển, chưa chứng minh dự báo ngủ thật |

Không có cơ sở từ các nguồn trên để coi các vùng chưa xem là “không sự kiện”, hoặc gọi nhắm mắt là ngủ vi thể được xác nhận bằng điện sinh lý. Muốn đo số báo nhầm mỗi giờ phải có thời gian quan sát đủ điều kiện, được xác nhận không có sự kiện đích, và loại vùng không rõ.

## 3. Số mẫu có thể ghép cho PVT

PVT (Psychomotor Vigilance Task) là bài kiểm phản ứng bấm nút theo kích thích. Đích đang dùng trong repo: phản ứng trung bình ≥450 mili giây, có ít nhất 3 phản ứng hợp lệ trong `[t+30,t+60)`. Đây là quy tắc dự án, không đồng nhất với mọi định nghĩa “lapse” trong tài liệu. Phải đọc `build_dataset.py` để giữ đúng quy tắc chọn kích thích/phản ứng và thời điểm phản ứng hoàn tất.

Ví dụ ở giây 120: bộ trích 10 số xem `[0,120)`; đáp án PVT nằm trong `[150,180)`. PVT tương lai là đáp án để dạy/chấm, không được vào đầu vào camera khi chạy.

| Tập đang đếm | Tổng mẫu | Chậm | Không chậm | Mới chuyển chậm | Người |
|---|---:|---:|---:|---:|---:|
| Tập PVT đã ghép K9/K4 cũ, mọi mốc | 235 | 51 | 184 | 20 | 13 |
| Tập đó, chỉ `t=120` | 28 | 4 | 24 | 2 | 13 |
| Giao với 10 số 120 giây có đủ chất lượng, mọi mốc chung | 217 | 47 | 170 | 18 | 13 |
| Giao đó, chỉ `t=120` | 27 | 4 | 23 | 2 | 13 |

“Mới chuyển chậm” ở đây là PVT quá khứ dưới ngưỡng, vùng tương lai đạt ngưỡng; không phải khởi phát buồn ngủ sinh lý. Số đếm được tính trực tiếp bằng [audit_available_evidence.py](audit_available_evidence.py), chưa có mô hình mới hoặc điểm cải thiện nào. Tập 217 là phần giao với tập 235 cũ, chưa phải tập tối đa có thể dựng từ dữ liệu gốc.

Tập PVT cũ lấy mốc mỗi 60 giây; không có mẫu ở giây 150. Nhịp webcam 30 giây không đồng nghĩa đã có tập PVT huấn luyện ở nhịp 30 giây. Nếu tạo thêm mốc, các vùng quan sát/đáp án có thể chồng nhau: không coi chúng là người hoặc sự kiện độc lập mới.

Mốc F_MEAN 248 mẫu: bắt 36/51 vùng chậm, báo ở 57/197 vùng dưới ngưỡng. Mốc F_MEAN đã học lại trên tập chung 235 mẫu: 35/51 và 64/184. Ghép điểm K9 có học: 35/51 và 65/184. Phải học/chấm lại mốc so sánh trên tập của phép thử 120 giây, không dùng các mẫu số khác nhau để kết luận tốt lên.

## 4. Lịch sử 120 giây không buộc nhịp cảnh báo 30 giây

Đích PVT có vùng chấm dài 30 giây; đích nhắm mắt bắt đầu trong 5–10 giây đòi hỏi xem riêng nhịp phát điểm. Ví dụ máy tính ở 120 rồi 150, sự kiện bắt đầu ở 140: điểm 120 quá sớm 20 giây, điểm 150 đã trễ. Cần agent cân nhắc cập nhật 1–2 giây cho đích sự kiện trong khi vẫn giữ lịch sử 120 giây, cùng chi phí tính và điều kiện ghép cảnh báo.

Trên 70 sự kiện máy cũ, 66 bắt đầu sau giây 120. Chỉ 9/70 sự kiện, thuộc 2 người, có một mốc trong `120,150,...,600` đi trước khởi đầu 5–10 giây. Đây chỉ là kiểm khả năng gặp thời điểm, **không phải** 9 sự kiện đã dự báo đúng hoặc tập đủ điều kiện cho mô hình mới. Cần dựng lại độ phủ 120 giây, điều kiện nhãn và dữ liệu chung với thầy.

Bộ trích hiện tại còn dùng mốc cá nhân, mốc miệng cố định đầu phiên và trạng thái làm trơn tích lũy từ phần đã xem. Vì vậy “cửa sổ 120 giây gần nhất” không đồng nghĩa toàn bộ hệ thống quên sạch mọi dữ liệu trước cửa sổ. Agent phải ghi rõ các trạng thái giữ lại và chỉ dùng thông tin đã có tại `t`.

## 5. Những thử nghiệm thầy đã có, tránh lặp không cần thiết

“Thầy” là mô hình tạo thông tin hướng dẫn khi học. “Chưng cất” (distillation) là để mô hình trò học thêm từ điểm hoặc biểu diễn của thầy. Không đồng nhất việc thêm cảm biến lúc chạy với việc truyền kiến thức cho camera.

| Họ thử trước | Kết quả hoặc giới hạn cần đọc |
|---|---|
| Thầy EEG/PVT quá khứ, EEG+PVT, EOG+PVT, EEG tương lai chỉ làm mục tiêu phụ, trừ mốc cá nhân | Có ở run04 ngày 06/12. Chưa chứng minh camera triển khai tốt hơn ổn định. Đọc báo cáo và mã gốc trước khi đề xuất lại |
| Khép mắt máy, lịch sử dài, EEG/EOG/EMG | Trò từ ba thầy bắt 6/70, đều thuộc người 14; bỏ người này khỏi bảng chấm còn 0/41. Camera phi tuyến bắt 5/70 ở ba người nhưng vẫn bỏ sót nhiều. Các tỷ lệ báo nhầm thực tế khác nhau |
| ECG, tín hiệu điện tim | Có thử, phát hiện khó khăn tìm đỉnh; bản cuối không dùng ECG trong tổ hợp chính. Chỉ mở lại nếu giải quyết được chất lượng tín hiệu |
| Thầy EEG thêm quan hệ pha giữa kênh | Trò trên PVT 248 mẫu đạt BA theo người 65,39%, thấp hơn F_MEAN 70,05%; bắt mới chậm 11/20 so với 12/20. BA là trung bình độ nhận đúng hai lớp, ở đây có cân bằng theo người |
| KSS 60 giây, camera + ba số EEG | Dùng EEG thật lúc chấm: BA theo phiên 65,48% so với camera 61,43%, khoảng chênh lệch 95% còn chứa 0. Trò chỉ camera học từ EEG: 51,43%, kém camera không thầy và đối chứng xáo. Không phải kết quả của 10 số/120 giây |

EEG là điện não; EOG là tín hiệu điện liên quan mắt; EMG là điện cơ. Bỏ kênh trán Fz giúp làm phép đối chứng ảnh hưởng mắt, chưa bảo đảm sạch nhiễu. Đối chứng xáo là ghép sai có kiểm soát tín hiệu/điểm thầy trong nhóm học để xem lợi ích có cần đúng quan hệ người–thời điểm không.

## 6. Khung quyết định dành cho agent

Agent cần trả lời sáu câu hỏi bằng kế hoạch cụ thể:

1. Đích chính nên là PVT chậm, chuyển sang chậm, hay khởi đầu nhắm mắt? Chọn một đích chính, một đích phụ, nêu số người/sự kiện cần và điều kiện không đủ để đi tiếp.
2. Giữ nguyên 10 số/120 giây làm mốc nào? Có cần thêm nhánh thời gian giữ thứ tự ba cửa sổ hoặc thêm mắt như phép so riêng? Không âm thầm đổi đầu vào rồi gọi cải thiện là do thầy.
3. Từng nguồn camera mạnh, EEG, EOG, PVT quá khứ, KSS phụ, EMG và ECG có dữ liệu phù hợp và vai trò gì? Thầy nào chỉ nên kiểm nguồn thông tin trước, thầy nào mới đáng truyền sang trò? Tổ hợp chỉ mở sau bằng chứng đơn nguồn.
4. So camera không thầy, làm mềm nhãn không thầy, thầy camera, thầy thật và thầy xáo như thế nào để cùng người, cùng mốc, cùng số đầu vào trò và cùng quy tắc ngưỡng? Thầy có tương lai chỉ được dùng ở vai trò đặc quyền lúc huấn luyện và phải báo riêng.
5. Mỗi lượt giữ nguyên toàn bộ người ngoài huấn luyện/chọn ngưỡng; điểm thầy dạy một người phải được tạo bởi thầy chưa học người đó. Chuẩn hóa, nền, lọc tín hiệu và chọn ngưỡng không được dùng phần tương lai hoặc người chấm. Kiểm bằng cắt/đổi dữ liệu sau `t`.
6. Làm gì trong 3–7 ngày và 2–4 tuần? Khóa trước số biến thể, chi phí, tiêu chí dừng và cách báo kết quả không cải thiện. Độ đúng trên người đã dùng phát triển, dù giữ ngoài từng lượt học, không phải xác nhận độc lập trên người mới.

Với PVT: báo cả bắt chậm, báo sai, mới chuyển chậm, hồi phục, tỷ lệ thiếu dự đoán và khoảng bất định tính theo người. Với sự kiện: báo tỷ lệ bắt trước ít nhất số giây đã khóa, số báo không khớp mỗi giờ đủ điều kiện, thời gian báo trước, gộp/ghép một cảnh báo–một sự kiện, vùng đang diễn ra, biên cắt và vùng không rõ. Không đổi ngưỡng theo nhãn người chấm để ép hai cách có cùng tỷ lệ báo sai.

Đây là yêu cầu để chuẩn bị nghiên cứu có thể bảo vệ, không phải lời hứa hệ thống đã dùng được để bảo đảm an toàn lái xe.
