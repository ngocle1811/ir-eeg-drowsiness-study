# 08 — Kế hoạch bổ sung dữ liệu, giải thích cho người mới

Phương án được Astra phản biện ngày 21/10/2026. Bản này viết lại cách giải thích, giữ các con số và điều kiện nghiên cứu. Những ngưỡng đề xuất là quy tắc của đợt thử này, chưa phải tiêu chuẩn chung.

## 1. Việc cần làm trước mắt

**Quay thử với 5 người bằng camera IR đang có. Chỉ thu nhiều hơn khi video dùng được và có cả mức buồn ngủ thấp lẫn cao tự nhiên.** IR là hồng ngoại; anh đã cho biết camera là OV5647 NoIR. Chưa xác nhận phiên bản module, board kết nối, tốc độ quay thực tế và cách tìm mặt.

Mỗi người tham gia **2 buổi ×30 phút +5 phút kiểm tra kỹ thuật**, tổng 65 phút. Năm người là **5 giờ 25 phút**. Đợt thử nhỏ này gọi là **pilot**: tìm lỗi và xem cách thu có khả thi trước khi bỏ nhiều công sức.

Nếu đợt thử đạt yêu cầu, mới thu **24 người khác**, không tính 5 người thử. Chia 24 người thành ba nhóm:

| Nhóm | Số người | Dữ liệu dùng để làm gì? |
|---|---:|---|
| Nhóm học — **train** | 12 | Cho mô hình học mối liên hệ giữa ảnh và nhãn buồn ngủ. |
| Nhóm chọn cách làm — **validation** | 4 | So sánh cách huấn luyện và chọn mức điểm để quyết định buồn ngủ cao. |
| Nhóm kiểm tra cuối — **test** | 8 | Đo kết quả sau khi đã chốt cách làm. Không dùng để sửa mô hình. |

Một người chỉ thuộc một nhóm, kể cả khi quay nhiều buổi. Toàn đợt chính là **26 giờ** tham gia. Chưa tuyển ngay 24 người khi chưa biết đợt thử có đạt không.

Có thể thử thêm video công khai UTA-RLDD. Cho mạng học từ nguồn khác trước rồi học tiếp bài toán của mình gọi là **tiền huấn luyện — pretraining**. Chưa biết video RGB của UTA có giúp camera IR không; đây là phép thử có điều kiện, không phải bước bắt buộc trước tự thu.

## 2. Vì sao cần thêm dữ liệu, và A/B/C là gì?

Mô hình (model) ở đây là chương trình học từ dữ liệu để dự đoán mức buồn ngủ. Hiện có 14 người và 3.211 đoạn dài 5 giây. Nhiều đoạn cùng một người hoặc cùng buổi giống nhau; 3.211 đoạn không tương đương 3.211 người độc lập. Cần thêm người để biết mô hình dùng được cho người chưa từng gặp hay không.

| Tên | Cách hoạt động |
|---|---|
| **A** | Camera học trực tiếp từ ảnh và nhãn buồn ngủ. |
| **B** | Dùng EEG, tức điện não đồ: tín hiệu điện đo ở da đầu. |
| **C** | Cùng mạng camera như A, nhưng lúc học được nhận thêm gợi ý từ B. Khi sử dụng chỉ cần camera. |

Kết quả cũ: Macro-F1 A≈0,527, C≈0,513; C hơn A ở 2/6 cặp chạy. Macro-F1 là điểm tổng hợp chất lượng hai lớp, không phải phần trăm dự đoán đúng; giải thích thêm ở phần 12. B cũng chưa mạnh. Giữ A làm mốc so sánh, chưa mặc định C tốt hơn.

**Đã làm:** đọc các bản nghiên cứu, kiểm tra nguồn và đối chiếu code. **Chưa làm theo kế hoạch này:** thu mới, viết bộ đọc video mới, huấn luyện hoặc đo kết quả mới. Chưa có cơ sở hứa tăng điểm.

Video IR tự thu không có EEG vẫn dùng để đánh giá A/C trên người mới. Nó không tạo thêm cặp EEG–video cho B, và không đo được B trên nhóm người mới.

## 3. Những từ cần biết trước khi đọc quy trình

| Từ | Cách hiểu trong kế hoạch |
|---|---|
| **Nhãn** | Thông tin mẫu thuộc nhóm nào, ví dụ thấp/cao. Nhãn khác dự đoán do mô hình tạo ra. |
| **KSS** | Thang người tham gia tự đánh giá buồn ngủ từ 1–9. Quy ước hiện tại: 1–5 thấp, 7–9 cao; mức 6 giữ lại nhưng không dùng phân loại hai nhóm. |
| **Khung hình — frame** | Một ảnh trong video. 30 fps là 30 ảnh mỗi giây. |
| **Đoạn 5 giây — cửa sổ** | Đơn vị đầu vào của mô hình. Ví dụ [0,5) và [5,10) là hai đoạn không chồng nhau. |
| **Cắt mặt — crop** | Tìm vùng mặt trong ảnh gốc rồi cắt vùng ấy để đưa vào mô hình. |
| **Dấu thời gian — timestamp** | Thời điểm gắn với ảnh hoặc sự kiện, giúp nối đúng video với lần trả lời KSS. |
| **Kiểm tra chất lượng — QC** | Kiểm tra ảnh, cắt mặt, thời gian và nhãn có đủ tốt để dùng không. |
| **Dữ liệu phát triển — development** | Dữ liệu được phép dùng để thử và chỉnh cách làm. Không gồm nhóm kiểm tra cuối. |

KSS là tự báo tại lúc hỏi, không xác nhận chính xác từng giây trước đó. Nhắm mắt theo yêu cầu, tỷ lệ nhắm mắt và giai đoạn ngủ cũng không phải cùng loại nhãn KSS.

## 4. Sáu bước: làm gì, khi nào đi tiếp, khi nào dừng

### Bước 1 — Kiểm tra cách quay

Kiểm tra ghi video ổn định, cắt đúng mặt và dấu thời gian phù hợp. Với dữ liệu cũ được phép dùng để phát triển, ghép nhiều ảnh mặt thành một bảng để nhìn nhanh chất lượng theo người và theo nhãn.

Thử một cách phân loại đơn giản chỉ dựa vào độ sáng hoặc fps để kiểm tra nguy cơ học nhầm điều kiện ghi. Ví dụ, nếu video buồn ngủ thường tối còn video tỉnh thường sáng, mô hình có thể nhận độ sáng thay cho dấu hiệu buồn ngủ. Đây gọi là **học đường tắt — shortcut**. Bảng fps–nhãn hiện có gợi ý cần kiểm tra, chưa chứng minh mô hình đã học đường tắt.

### Bước 2 — Quay thử 5 người

Dùng lịch ở phần 6. Chỉ chuyển sang thu chính khi đạt đồng thời:

- Ít nhất **4/5 người** có dữ liệu qua kiểm tra chất lượng ở phần 8.
- Ít nhất **2 người** có mức cao; mỗi người trong số đó có ít nhất **2 đoạn 60 giây dùng được**, mỗi đoạn đi kèm một lần tự báo KSS cao.
- Ít nhất **3 người** có mức thấp; mỗi người trong số đó có ít nhất **2 đoạn 60 giây dùng được**, mỗi đoạn đi kèm một lần tự báo KSS thấp.
- Với từng mức thấp/cao, đều có dữ liệu phòng sáng và phòng mờ. Trong mỗi điều kiện ánh sáng của mức đó phải có ít nhất **2 người** đóng góp.

Một người có thể đóng góp cả thấp lẫn cao ở các thời điểm khác nhau; không cần hai nhóm người tách biệt. Phần 7 giải thích cách nối một lần trả lời KSS với đoạn 60 giây.

Đây là điều kiện thực dụng để tránh thu nhiều nhưng chỉ có một trạng thái hoặc một điều kiện sáng, chưa bảo đảm đủ dữ liệu cho kết luận chắc chắn.

### Bước 3 — Nếu chưa đạt, sửa cách thu trước

Nếu video lỗi hoặc thiếu mức cao tự nhiên, chưa tuyển đợt chính. Sửa camera, ánh sáng hoặc hướng dẫn trên nhóm thử rồi đánh giá lại. Có thể thu hẹp mục tiêu sang kiểm tra camera hoặc nhận diện mở/đóng mắt.

Không kéo dài buổi để ép đủ nhãn, yêu cầu thiếu ngủ, thay người vô hạn hoặc gọi video tối là nhãn cao. Diễn nhắm mắt không bù được dữ liệu buồn ngủ tự nhiên còn thiếu.

### Bước 4 — Chuẩn bị code và thử học trước

Code hiện yêu cầu có EEG, nên cần phần đọc video mới và thông tin đi kèm. Phần này gọi là **importer**: chuyển các tệp thành dạng chương trình huấn luyện hiểu được.

Khi có dữ liệu phát triển phù hợp, so A học từ đầu với A đã học trước từ UTA. Chỉ thử UTA khi xác nhận tải được tệp và được phép sử dụng. Giới hạn công chuẩn bị nguồn ban đầu là **một ngày làm việc**; vướng truy cập thì hoãn nhánh UTA, vẫn tiếp tục phần IR.

### Bước 5 — Thu chính và kiểm tra giữa chừng

Trong 24 người mới có 16 người để học/chọn cách làm, 8 người kiểm tra cuối. Sau **8 người đầu của nhóm phát triển**, kiểm tra lại nhãn.

Tạm dừng nếu có ít hơn **3 người** đạt ít nhất **2 đoạn cao dùng được**, hoặc mức cao chỉ có ở một điều kiện ánh sáng. Chỉ tiếp tục khi điều kiện dữ liệu và ngân sách đều đáp ứng; lúc này vẫn chưa dùng nhóm kiểm tra cuối để chỉnh mô hình.

### Bước 6 — Chốt cách làm trước kiểm tra cuối

Trong nhóm 4 người chọn cách làm, mỗi mức thấp/cao cần ít nhất **2 người** đóng góp, và mỗi mức phải có dữ liệu cả sáng lẫn mờ. Nếu thiếu, chưa đủ cơ sở chọn mức điểm phân loại đáng tin; không lấy nhóm kiểm tra cuối để bù.

Chốt mô hình, xử lý ảnh và **ngưỡng phân loại**, tức mức điểm từ đó quyết định cao. Sau đó mới đánh giá trên 8 người kiểm tra cuối. Không xem điểm rồi sửa mô hình và tiếp tục gọi đó là kiểm tra độc lập.

Hai buổi ngắn có thể chưa thấy buồn ngủ cao. Đợt thử nhằm kiểm tra chính khả năng này, không bảo đảm mọi điều kiện tiếp tục sẽ đạt.

## 5. Nguồn bổ sung nào phù hợp?

| Nguồn | Vai trò và trạng thái |
|---|---|
| **Tự quay IR** | Ưu tiên kiểm tra đúng camera và điều kiện của mình. Có OV5647 NoIR, cần xác nhận module/board/fps/cách tìm mặt; chưa có EEG tự thu. |
| **[UTA-RLDD](https://sites.google.com/view/utarldd/home)** | Ưu tiên công khai: video RGB toàn mặt, ba mức tự báo. RGB là ảnh màu thông thường. Đã đọc trang và thấy link Drive; chưa kiểm tra tệp thực tế và đầy đủ quyền sử dụng. |
| **[MRL Eye](https://mrl.cs.vsb.cz/eyedataset.html)** | Ảnh mắt IR mở/đóng, chỉ cho bài toán mắt phụ. Đã đọc mô tả và thấy link tải; chưa kiểm tra bộ tệp và điều khoản. |
| **[SEED-VIG](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html)** | Gói mô tả có EEG/EOG/PERCLOS; EOG là tín hiệu điện liên quan chuyển động mắt, PERCLOS là chỉ số tỷ lệ thời gian mắt gần nhắm kín. Chưa xác nhận video mặt phù hợp, cần hồ sơ truy cập. Không chọn vòng đầu. |
| **[S³VE/SACD](https://github.com/SPIresearch/SACD)** | Nhãn giai đoạn ngủ, khác KSS. Repo liệt kê EEG và các số đặc trưng đã trích từ video IR; cần xét duyệt email. Chưa xác nhận quyền, tệp hoặc video gốc phù hợp. Không chọn vòng đầu. |

Hiện mới kiểm tra thông tin công khai, chưa nguồn nào được xác nhận đã truy cập và kiểm tra bộ tệp. NTHU/YawDD chưa đủ xác minh trong đợt nghiên cứu này; xem bản Luna1.

Giữ riêng các bài toán: ảnh mắt đóng không tự thành KSS cao, giai đoạn ngủ không tự thành mức buồn ngủ khi ngồi trước camera. Không ghép EEG người ở nguồn này với video người ở nguồn khác, hoặc ảnh mắt rời thành video giả. RGB chuyển xám vẫn khác ảnh do camera IR thu.

## 6. Mỗi buổi quay làm gì?

Người trưởng thành tham gia tự nguyện. Trước ghi hình, thống nhất việc đồng ý tham gia, quyền rút dữ liệu, thời hạn lưu và người được xem. Thông tin định danh thật cất riêng.

Hai buổi cách **2–7 ngày**: một lúc tỉnh sau giấc ngủ thường lệ, một gần giờ ngủ quen thuộc. Không yêu cầu thay đổi giấc ngủ/caffeine/thuốc; ghi thực tế. Hai buổi là hai cơ hội quan sát, không tự gán một buổi thấp, một buổi cao.

Ngồi làm cùng hoạt động quan sát đơn điệu; camera chính diện khoảng **60 cm**, ngang mắt. Không lái thật. Có người giám sát; dừng khi muốn nghỉ, khó chịu, ngủ gật lặp lại hoặc KSS 9. Không kéo dài để đủ nhãn; bố trí nghỉ/di chuyển an toàn.

| Phút từ đầu buổi | Việc thực hiện |
|---|---|
| 0–5 | Nhật ký ngủ/caffeine, kiểm tệp/đồng hồ/camera, hỏi KSS nền. Đồng ý tham gia phải xong trước ghi hình. |
| 5–15 | Quan sát dưới ánh sáng thứ nhất; hỏi KSS phút 10 và 15. |
| 15–17 | Đổi ánh sáng, chờ ổn định; không gắn nhãn đoạn chuyển. |
| 17–27 | Quan sát dưới ánh sáng thứ hai; hỏi KSS phút 22 và 27. |
| 27–30 | Kết thúc, nghỉ, xác nhận tệp và bản ghi sự kiện. |

Ghi giờ hỏi/trả lời thật, không sửa cho khớp lịch. Mỗi buổi có phòng sáng và mờ; một nửa người bắt đầu sáng, còn lại bắt đầu mờ, buổi hai đảo thứ tự. Giữ thiết lập đèn IR, màn hình và camera ổn định theo quy trình chốt. Có máy đo thì ghi lux, tức đơn vị độ rọi; không có thì ghi trạng thái đèn, không bịa lux.

Lập bảng KSS theo ánh sáng và người. Cân lịch không bảo đảm cân trạng thái: vẫn phải xem mức cao có thật sự xuất hiện ở cả sáng/mờ không.

Sau buổi đầu thêm **5 phút kỹ thuật** nếu còn thoải mái: ba đoạn một phút ở chính diện/trái/phải khoảng 20°, một phút chớp/đóng mắt ngắn theo yêu cầu, một phút chuyển vị trí/kiểm tệp. Toàn phần ghi **scripted=true**, nghĩa là diễn theo yêu cầu. Không dùng để học/kiểm tra KSS hoặc chứng minh nhận buồn ngủ tự nhiên theo góc.

**Chưa PVT vòng đầu.** PVT là bài kiểm tra phản ứng bằng cách bấm khi thấy kích thích. Nếu thêm, tách lịch/giờ công và kiểm trễ màn hình–thiết bị bấm–phần mềm trước diễn giải phản ứng; xem [PC-PVT](https://link.springer.com/article/10.3758/s13428-013-0339-9). Chưa kiểm tra độ chính xác thời gian thì chỉ thăm dò, không thay KSS.

## 7. Nối câu trả lời KSS với đoạn video như thế nào?

Lưu KSS gốc 1–9, giờ hiện câu hỏi/trả lời, người tham gia có không chắc hoặc vừa đổi trạng thái không. Dùng bảng mô tả thống nhất. Bản Việt tự dịch phải ghi chưa kiểm định và kiểm tra cách hiểu ở đợt thử.

Lấy **60 giây kết thúc 10 giây trước khi hỏi**. Ví dụ hỏi lúc **10:00** thì lấy **08:50 đến trước 09:50**. Trả lời KSS 7 thì đoạn này liên kết với nhóm cao; không gán cho toàn buổi.

Tên lưu là **weak_kss_association**, tức liên kết yếu với KSS: giả định trạng thái gần lúc hỏi liên quan câu trả lời, chưa xác nhận cao ở từng giây. Công thức với giờ hỏi q: **[q−70s,q−10s)**; dấu ngoặc cuối nghĩa là không gồm thời điểm kết thúc.

Không dùng liên kết nếu trả lời sau hơn **20 giây**, không chắc, báo vừa đổi trạng thái, bị gián đoạn hoặc đoạn cắt qua đổi ánh sáng/hoạt động. KSS 6 không ép về thấp/cao. Thiếu nhãn giữ **null**, nghĩa là chưa có giá trị, thay vì điền 0.

Trên dữ liệu phát triển, thử thêm cách chỉ lấy 30 giây trước khoảng cách 10 giây với câu hỏi. Đây là kiểm tra kết luận có quá phụ thuộc cách nối nhãn không. Nếu kết luận đảo, báo chưa ổn định; không chọn cách nối bằng test cuối.

Một đoạn 60 giây chia tối đa **12 đoạn 5 giây không chồng**. Đánh giá chính lấy trung bình điểm xác suất mô hình trên các đoạn 5 giây của cùng đoạn 60 giây; cần ít nhất **10 đoạn 5 giây hợp lệ**. Báo số người/phút/đoạn còn dùng được và lý do loại theo nhãn/ánh sáng; không loại vì đoán sai.

Điểm chính 60 giây không so trực tiếp với điểm 5 giây ở báo cáo 04. A/C phải đo cùng người, đoạn hợp lệ và cách lấy trung bình; báo thêm điểm 5 giây để thấy khác biệt giao thức.

Nhãn mắt/PERCLOS là phụ, không phải nguồn xác nhận độc lập về buồn ngủ cho model cũng nhìn mắt. Chưa đo thời điểm bắt đầu buồn ngủ hoặc ngủ vi thể, tức những lần ngủ rất ngắn.

## 8. Video đạt chất lượng nghĩa là gì?

Thử mục tiêu **640×480/30 fps** nếu phần cứng/phần mềm hỗ trợ; đo fps thật. Giữ video gốc trước cắt mặt và thu nhỏ 32×32. Các ngưỡng dưới là đề xuất: kiểm tra ở đợt thử, sau đó chốt trước thu chính.

| Nội dung | Điều kiện và cách hiểu |
|---|---|
| Thời gian | Không có dấu thời gian đi lùi mà chưa giải thích được. |
| Mất hình | Mục tiêu dưới **1%**. Khoảng trống trên **0,2 giây** làm đoạn liên quan không hợp lệ; không nhân bản ảnh che lỗi. |
| Ảnh cho mô hình | Mỗi đoạn 5 giây đủ **5 ảnh khác nhau** tại thời điểm yêu cầu; ảnh gần nhất lệch không quá **0,10 giây**. |
| Cắt mặt | Cắt đúng ít nhất **90% thời gian quan sát ở từng điều kiện**; xem trực quan đầu/giữa/cuối và mẫu ngẫu nhiên. |

Lưu số thứ tự frame, **PTS** (thời điểm phát của frame trong tệp), timestamp thiết bị nếu có, giờ máy nhận frame, mất/trùng frame, **UTC** (giờ chuẩn quốc tế) đầu/cuối. Ghi frame nhận và KSS bằng cùng một đồng hồ tiến liên tục không bị chỉnh giờ hệ thống làm nhảy, gọi là **monotonic**.

Giờ máy nhận ảnh chưa chắc là lúc cảm biến thu ảnh. Kiểm một dấu mốc đầu/cuối để phát hiện thời gian bị lệch dần, ghi sai số chưa biết; chưa coi giờ nhận là giờ phơi sáng chính xác.

Không đạt thì sửa ghi hình/bộ tìm mặt ở đợt thử. Bộ tìm mặt còn gọi là **detector**. Thông tin cắt mặt sẵn của dataset không chứng minh camera ngoài đời cũng tìm được mặt.

**Chấm mắt chỉ tùy chọn**, không phải điều kiện bắt đầu KSS:

- Đợt thử: tối đa **20 phút video**, trong đó **4 phút** có hai người chấm độc lập; tổng trần **4 giờ công**, gồm giải quyết bất đồng.
- Đợt chính: chỉ cân nhắc tối đa **60 phút video**, **12 phút** chấm kép, trần **12 giờ công** sau khi biết tốc độ thật từ đợt thử.

Người chấm không xem KSS/model; ghi mở/đóng/che/không chắc. Đo phút công/phút video; vượt ngân sách thì giảm phần phụ, không yêu cầu chấm toàn video hoặc có PERCLOS trước học KSS.

## 9. Số người, số đoạn và ngân sách

Năm người thử mã P01–P05 chỉ phát triển quy trình, không tính vào 24 người mới hoặc test. Chia người trước trích frame và biến đổi ảnh để tăng dữ liệu (**augmentation**); mọi biến thể vẫn cùng nhóm với người gốc. Nếu biết một người trùng giữa nhiều nguồn, phải gộp họ khi chia nhóm.

Khuyến khích đa dạng kính/ngoại hình/tuổi trưởng thành trong khả năng, chưa tuyên bố đại diện dân số.

| Giai đoạn | Giờ tham gia tối đa | Đoạn 60 giây tối đa | Đoạn 5 giây tối đa |
|---|---:|---:|---:|
| Thử 5 người | 5 giờ 25 phút | 40 | 480 |
| Học 12 người | 13 giờ | 96 | 1.152 |
| Chọn cách làm 4 người | 4 giờ 20 phút | 32 | 384 |
| Kiểm tra cuối 8 người | 8 giờ 40 phút | 64 | 768 |
| Chính 24 người | 26 giờ | 192 | 2.304 |
| Cả hai đợt 29 người | 31 giờ 25 phút | 232 | 2.784 |

Mỗi người: **2 buổi ×4 câu hỏi nối nhãn ×60 giây =480 giây**, tối đa 8 phút có liên kết KSS, chia thành **96 đoạn 5 giây**. KSS đầu buổi ghi nền, không tự tạo thêm đoạn nhãn.

Đây là trần trước loại lỗi/KSS 6/không chắc, không hứa đủ lớp. Chọn 24 người để cân công sức và số người kiểm tra; chưa tính cỡ mẫu bảo đảm phát hiện một mức cải thiện cụ thể. Nhiều đoạn cùng người không thay người độc lập.

**Ngân sách nhỏ, thay cho đợt chính:** dừng sau thử; hoặc chốt model bằng dữ liệu cũ/nhóm thử rồi thu **8 người mới chỉ kiểm tra khả thi**, thêm **8 giờ 40**, tổng **14 giờ 05**. Không dùng tám người này chỉnh model hoặc coi tương đương phương án 24 người.

### Dung lượng dự kiến

Toàn kế hoạch **31 giờ 25 =113.100 giây**. Phải đo cách nén thực tế ở đợt thử rồi tính lại.

| Giả định | Dung lượng |
|---|---:|
| Video nén **2 Mb/s**, trung bình 2 triệu bit/giây | **28,275 GB** |
| Video nén 4 Mb/s | **56,55 GB** |
| 30 fps, 50 byte mỗi dòng timestamp | Khoảng **0,170 GB** cho 3.393.000 frame |
| Ảnh xám thô 1 byte/điểm ảnh, 640×480×30 fps | Khoảng **1,042 TB** |

Dùng GB/TB thập phân. Mb là megabit, khác MB là megabyte; 8 bit bằng 1 byte. Hai bản gốc kiểm sao chép bằng mã nhận diện tệp (**checksum**) và vùng làm việc bằng 25% một bản cần khoảng **64 GB** ở 2 Mb/s; dự trù **75 GB trống**, hoặc **150 GB** ở 4 Mb/s. UTA tính riêng; số phút trích không cho biết dung lượng phải tải.

### Tổng công việc

Ngoài giờ tham gia, dự toán thêm 10 phút thiết lập/sao lưu mỗi buổi: **58 buổi →9 giờ 40**. Kiểm lại 10% video ở tốc độ bình thường khoảng **3 giờ 09**. Tổng vận hành khoảng **44 giờ 14**, chưa tuyển người/lập trình/phân tích/chấm mắt tùy chọn. Tính lại công thật sau thử, chưa cam kết tự động toàn ngân sách.

## 10. Code cần chuẩn bị gì?

Hiện prepare.py:43 luôn mở EEG dạng EDF, định dạng tệp chứa tín hiệu sinh lý; train.py:50 luôn đọc mảng EEG. Chưa thể thả dữ liệu **chỉ có video — video-only** vào rồi chạy như cũ. Cần bộ đọc video và bảng mô tả từng tệp (**manifest**); cách tổ chức các trường của bảng gọi là **schema**.

| Thông tin | Trường cần giữ khi lập trình |
|---|---|
| Nguồn, người, buổi, nhóm chia | dataset_id, subject_id, session_id, split |
| Tệp và loại cảm biến | Đường dẫn video/timestamp; modality là RGB hay IR |
| Nhãn và độ không chắc | label_type, label_value, giờ bắt đầu/kết thúc nhãn, uncertainty |
| Quy trình/chất lượng | scripted, ánh sáng, cách crop, QC, protocol_version, consent_version |
| Có EEG không | Video mới: **has_eeg=false**, **eeg_path=null** |

protocol_version là phiên bản cách thu; consent_version là phiên bản bản đồng ý tham gia. Không điền EEG giả để chạy qua. Kiểm chia người, nối nhãn/thời gian và việc chỉ dùng gợi ý EEG ở mẫu có EEG thật trước học.

## 11. So sánh thế nào để biết cái gì giúp mô hình?

### Thử học trước từ UTA

Nếu tệp/quyền phù hợp, dùng **30 người UTA: 24 học/6 chọn bản học tốt**. Đây là người ở nguồn công khai, khác 24 người IR tự thu. Mỗi người tối đa **3 lớp ×2 phút =6 phút**, tổng **180 phút**, tối đa **2.160 đoạn 5 giây** trước kiểm chất lượng. Chốt vị trí lấy trước, không chọn theo điểm model.

Giữ ba lớp UTA. Lớp low-vigilant bao KSS 6–7, cắt ngang quy ước mình bỏ 6 nhưng giữ 7 cao; không gộp tùy ý thành nhãn hai lớp.

Dùng cùng mạng camera nhỏ (**CNN**, mạng học các mẫu hình từ ảnh), đầu vào **5 ảnh 32×32** trong 5 giây. Một bộ thiết lập: **12 epoch**, nghĩa là 12 lượt qua dữ liệu học; **batch 64**, tối đa 64 đoạn mỗi nhóm xử lý trước một lần cập nhật; **seed 11/29**, hai số cố định điều khiển ngẫu nhiên để chạy lại và kiểm độ dao động.

Chọn bản trọng số lưu lại (**checkpoint**) bằng nhóm chọn cách làm nguồn. Đây là thử nghiệm nhỏ, không phải đánh giá UTA đầy đủ.

### Bốn trường hợp cần đo

Trên phần IR được phép học và DROZY dùng làm phát triển, so:

| Trường hợp | Điểm bắt đầu | Gợi ý EEG khi học |
|---|---|---|
| A-random | Trọng số ngẫu nhiên, chưa học trước | Không |
| C-random | Cùng khởi tạo A-random của lần chạy tương ứng | Chỉ mẫu có cặp EEG–video thật |
| A-pretrain | Mạng học trước UTA, thay đầu phân loại sang KSS | Không |
| C-pretrain | Cùng phần mạng và đầu mới với A-pretrain của lần tương ứng | Chỉ mẫu có cặp EEG–video thật |

Phần mạng trích đặc điểm ảnh gọi là **backbone**; đầu phân loại đổi đặc điểm thành điểm thấp/cao. Trong mỗi cặp A/C giữ cùng cấu trúc, khởi tạo, dữ liệu, thứ tự nhóm học và ngân sách. Chỉ khác phần phạt sai lúc học (**loss**) được thêm gợi ý EEG ở C.

**Chuẩn hóa** đưa ảnh/tín hiệu về thang phù hợp; trung bình/độ lệch chuẩn dùng cho việc này chỉ tính từ nhóm học. Video-only thì cả A/C chỉ học nhãn, không có loss EEG. Hai mô hình cùng được hưởng dữ liệu camera mới.

B là **teacher**, tức mô hình hướng dẫn. Chỉ học trên cặp EEG–video thật thuộc nhóm học. Tạo gợi ý cho người nào thì dùng bản B học từ những người khác; gọi là **out-of-fold, OOF**, để tránh chỉ lặp lại nhãn đã học trên chính người ấy. Chuẩn hóa/chọn thiết lập B cũng chỉ trong phần học; nhóm chọn cách làm và test không tham gia teacher.

- **A-pretrain so A-random:** học trước có giúp camera không?
- **C so A cùng cách khởi đầu:** EEG có giúp thêm không?

Bỏ pretrain nếu không cải thiện khả năng phát hiện cao ở cùng giới hạn báo nhầm trên nhóm chọn cách làm IR qua cả hai seed. Chưa rõ thì giữ A đơn giản. Loại so sánh tách tác dụng từng thành phần này gọi là **ablation**, tức thí nghiệm đối chứng thành phần.

## 12. Thế nào là kết quả tốt?

| Chỉ số | Ý nghĩa |
|---|---|
| **Recall cao** | Tìm được bao nhiêu trong các đoạn nhãn cao. Tìm 70/100 là 70%. |
| **Tỷ lệ báo nhầm — FAR** | Bao nhiêu đoạn nhãn thấp bị gọi cao. Báo nhầm 20/100 đoạn thấp là 20%. |
| **Macro-F1** | Tính F1, kết hợp khả năng tìm đúng và độ đúng của dự đoán, cho từng lớp rồi trung bình. Không phải phần trăm chính xác thông thường. |
| **Balanced accuracy** | Trung bình tỷ lệ tìm đúng của hai lớp; tránh lớp nhiều mẫu che lớp ít. |
| **Bảng đúng/sai — confusion matrix** | Đếm thấp→thấp, thấp→cao, cao→thấp và cao→cao. |

Dùng nhóm chọn cách làm để chọn ngưỡng tìm được nhiều đoạn cao nhất với **FAR≤20%**; hòa thì Macro-F1 cao hơn. Mục tiêu thử **recall cao≥70%**. Nghĩa là mong tìm ít nhất 70/100 đoạn cao, báo nhầm không quá 20/100 đoạn thấp.

Đây là lựa chọn thử nghiệm, không chuẩn bảo đảm an toàn. Chưa đạt thì báo chưa đạt, không nới bằng test. FAR theo đoạn thấp = **FP/(FP+TN)**, với FP là thấp bị báo cao, TN là thấp báo đúng thấp. Không phải số chuông báo mỗi giờ.

Báo các điểm, bảng đúng/sai, đường đánh đổi recall–FAR khi đổi ngưỡng và kết quả từng người/ánh sáng. Không chỉ đưa điểm trung bình che nhóm làm kém.

### Giữ kiểm tra cuối độc lập

Trước xem test, chốt model/ngưỡng/cách học/nhãn/QC/danh sách người. Lưu **hash**, mã nhận diện nội dung tệp, để biết có đổi phiên bản không.

Người giữ test chỉ QC theo quy tắc; không đưa video/nhãn cho nhóm mô hình để chỉnh. Test không dùng kể cả học trước không nhãn, tính trung bình/độ lệch chuẩn hoặc chọn thang số khi đổi mô hình sang 8-bit. Bước chọn thang này là **calibration cho lượng tử hóa**, khác học trọng số.

Mở một lần cho các phép so đã định trước, không chọn lại model theo điểm. Test cũ đã xem chỉ là dữ liệu phát triển minh bạch, không gọi là kiểm tra độc lập mới.

### Tám người vẫn còn ít

Báo số người/phút mỗi lớp, số người có cả hai lớp và chênh lệch A/C theo cặp. Ước lượng độ không chắc bằng **bootstrap theo người**: lấy mẫu lại danh sách người nhiều lần, giữ toàn bộ buổi/đoạn của mỗi người cùng nhau, tính lại kết quả. Không coi các đoạn 5 giây là người độc lập.

Khoảng 95% từ cách tính này chỉ thăm dò với 8 người, chưa đủ kết luận chắc chắn. Độ dao động giữa các seed (**SD**) không phải khoảng tin cậy về người mới (**CI**).

Test thiếu lớp thì chỉ số cần lớp ấy không xác định đầy đủ; ghi giới hạn, không thay người theo điểm. Test IR KSS không tự chứng minh đo PERCLOS, giai đoạn ngủ, hoặc dùng tốt khi lái thật.

## 13. Lịch, người làm và đầu ra

Đây là vai trò công việc; có thể kiêm nhiệm nếu vẫn tổ chức giữ test độc lập.

| Dự kiến | Công việc |
|---|---|
| Tuần 1 | Phụ trách thu kiểm thiết bị/đồng ý, quay thử; người QC xem ảnh/nhãn và đo công. Nhóm nghiên cứu quyết đi tiếp theo phần 4. |
| Tuần 2 nếu đạt | Người dữ liệu làm importer/manifest, kiểm nhánh UTA; người mô hình kiểm chương trình bằng dữ liệu phát triển sẵn có. |
| Tuần 3–4 nếu đủ ngân sách | Thu 16 người học/chọn cách làm, kiểm lại sau 8 người; huấn luyện và chọn cấu hình/ngưỡng trên nhóm này. |
| Tuần 5 | Chốt cấu hình, thu/giữ tám test; người đánh giá độc lập mở và báo cáo. |

Lịch phụ thuộc tuyển người/khả năng thấy cao tự nhiên, không cam kết đủ nhãn theo tuần. Giả định bố trí được laptop, ổ lưu, chỗ ngồi/đèn và người giám sát. Cấu hình module, fps/cách tìm mặt còn phải kiểm. P4 chưa là điều kiện thu; chưa đo tốc độ xử lý/RAM trên chip.

Giữ các đầu ra: quy trình và bản đồng ý; bảng mô tả tệp/danh sách chia người; bản ghi chất lượng, lượng dùng được, giờ công; bảng đối chứng mô hình; biên bản mở test.

## 14. Tài liệu để tra thêm

- [Phản biện Astra](research_astra_phan_bien.md): lý do đổi thứ tự và giảm công thu.
- [Luna1 — nguồn công khai](research_luna_1_nguon_cong_khai.md): chi tiết nguồn, nhãn, truy cập và các ứng viên chưa chọn.
- [Luna2 — tự thu](research_luna_2_tu_thu.md): phương án dài hơn, PVT và nguồn phương pháp.
- [Đối chiếu pipeline](research_doi_chieu_pipeline.md): pipeline là chuỗi xử lý từ dữ liệu đến học; tài liệu chỉ rõ ràng buộc code.
- [Báo cáo kết quả cũ](06_ket_luan.md): các số đã chạy thật.

Nếu lịch thu, cách nối nhãn hoặc ngân sách khác giữa các bản, dùng kế hoạch 08 này. Các bản nghiên cứu giữ lại để hiểu căn cứ và phương án đã cân nhắc.
