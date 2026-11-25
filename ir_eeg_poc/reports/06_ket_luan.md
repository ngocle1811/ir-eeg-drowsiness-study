# Kết luận: đã làm được gì, còn hạn chế gì và cần bổ sung gì?

**Dùng cho buổi họp:** đọc phần 1 để nắm kết luận và việc cần chốt; phần 5 giải thích các hạn chế; phần 6 nêu trình tự bổ sung. Số liệu chi tiết và căn cứ nằm ở các phần còn lại.

Kết quả thí nghiệm được ghi trong báo cáo gốc ngày **12/10/2026**. Bản diễn giải cập nhật ngày **25/10/2026**, giờ Asia/Bangkok, dựa trên kết quả và kế hoạch đang lưu trong repo. **Lần sửa tài liệu này không chạy lại mô hình, không thu thêm dữ liệu và không tạo số đo mới.**

## 1. Những điều cần trình bày và chốt trong buổi họp

### Kết luận hiện tại

1. **Đã chạy được một thí nghiệm nhỏ bằng dữ liệu thật.** Dữ liệu gồm video hồng ngoại (**IR — infrared**) và điện não đồ (**EEG — tín hiệu điện đo ở da đầu**) của bộ DROZY. Đã kiểm tra dữ liệu, ghép thời gian video–EEG, huấn luyện và đánh giá trên người không xuất hiện trong phần học của lượt đánh giá đó.
2. **Camera có dấu hiệu phân biệt được hai nhóm nhãn buồn ngủ, nhưng kết quả còn yếu và dao động nhiều.** Trung bình mô hình camera nhận ra khoảng **40 trong 100 đoạn được gán nhãn buồn ngủ cao**, đồng thời gọi nhầm khoảng **27 trong 100 đoạn nhãn thấp thành cao**. Đây là diễn giải từ trung bình các lượt chạy, chưa phải tỷ lệ đã xác nhận khi sử dụng thực tế.
3. **Cho camera học thêm gợi ý từ EEG chưa giúp cải thiện ổn định.** Cách này chỉ có điểm tổng hợp tốt hơn camera thông thường ở **2/6 cặp chạy**. Trung bình nó báo nhầm ít hơn nhưng cũng bỏ sót nhiều đoạn nhãn cao hơn. Chưa có cơ sở chọn nó làm phương án tốt hơn.
4. **Đã chuyển đổi được hai bản mô hình sang định dạng hướng tới ESP32-P4 trên máy tính.** Chưa chạy trên bo mạch P4, nên chưa biết tốc độ, bộ nhớ cần dùng hoặc chất lượng toàn bộ hệ thống với camera thật.
5. **Bằng chứng hiện có phù hợp để quyết định bước nghiên cứu tiếp theo.** Chưa đủ để khẳng định hệ thống cảnh báo buồn ngủ đáng tin cậy khi lái xe, xác định đúng thời điểm bắt đầu buồn ngủ hoặc đã hoạt động trên P4.

### Việc nên chốt

- **Giữ mô hình camera A làm mốc so sánh.** Mô hình C có EEG hướng dẫn tiếp tục là phương án cần kiểm tra, chưa mặc định tốt hơn A.
- **Ưu tiên kiểm tra ảnh, nhãn và cách thu bằng camera thật trước khi tăng độ phức tạp mô hình.** Các điểm này đang giới hạn việc diễn giải kết quả; làm mạng lớn hơn chưa chắc giải quyết được.
- **Nếu bổ sung dữ liệu, bắt đầu bằng đợt quay thử 5 người.** Chỉ thu đợt chính khi video đạt chất lượng và thực sự có cả mức buồn ngủ thấp lẫn cao. Phần 6 ghi điều kiện đi tiếp và cách xử lý nếu chưa đạt.
- **Tách hai câu hỏi để đánh giá:** “dự đoán có đủ tốt không?” và “chạy trên P4 có đúng, đủ nhanh, đủ bộ nhớ không?”. Cần bằng chứng riêng cho từng câu hỏi.

## 2. Thí nghiệm đang giải quyết bài toán nào?

### Nhãn thấp/cao có nghĩa gì?

**Nhãn** là thông tin dùng làm đáp án để mô hình học và để chấm kết quả. Ở đây nhãn lấy từ **KSS — Karolinska Sleepiness Scale**, thang người tham gia tự đánh giá mức buồn ngủ từ 1 đến 9:

| KSS gốc | Quy ước trong thí nghiệm |
|---|---|
| 1–5 | Nhóm buồn ngủ thấp, mã số 0. Không đồng nghĩa hoàn toàn không buồn ngủ. |
| 7–9 | Nhóm buồn ngủ cao, mã số 1. |
| 6 | Không dùng trong phép phân loại hai nhóm hiện tại. |
| Thiếu hoặc ngoài phạm vi hợp lệ | Không coi là nhãn thấp/cao hợp lệ. |

**KSS của DROZY là nhãn theo phiên ghi, không phải đáp án cho từng giây.** Ví dụ một phiên có KSS 7 thì mọi đoạn 5 giây được giữ lại trong phiên ấy đều mang nhãn cao. Điều đó không chứng minh người đó buồn ngủ cao ở mọi giây, nhắm mắt ở mọi đoạn hoặc đã ngủ.

Vì vậy, bài toán đã đo là **phân loại đoạn video/EEG theo nhóm KSS của phiên**. Chưa phải nhận diện thời điểm bắt đầu buồn ngủ, phát hiện ngủ vi thể (những lần ngủ rất ngắn), hoặc xác định giai đoạn giấc ngủ.

### Ba mô hình A, B, C khác nhau thế nào?

**Mô hình** là chương trình có các giá trị được học từ dữ liệu để đưa ra dự đoán.

| Tên | Dữ liệu dùng khi học | Dữ liệu cần khi sử dụng | Mục đích |
|---|---|---|---|
| **A — camera thông thường** | Ảnh mặt IR và nhãn KSS thấp/cao. | Chỉ ảnh camera. | Làm mốc để biết riêng camera đạt tới đâu. |
| **B — mô hình EEG** | Các số mô tả tín hiệu EEG và cùng nhãn KSS. | EEG. | Đánh giá cách phân loại từ EEG và tạo gợi ý cho C. |
| **C — camera học thêm từ EEG** | Cùng ảnh và nhãn như A, thêm điểm dự đoán do B tạo trong phần dữ liệu học. | Chỉ ảnh camera; không cần đeo EEG khi sử dụng. | Kiểm tra EEG có giúp camera học tốt hơn hay không. |

A và C dùng cùng **CNN — mạng nơ-ron tích chập, loại mạng học các đặc điểm trong ảnh**. Mỗi đầu vào gồm **5 ảnh mặt trong 5 giây**, mỗi ảnh **32×32 điểm ảnh**. Năm ảnh được đưa vào theo thứ tự qua 5 kênh đầu vào; đây chưa phải mô hình phân tích chuyển động liên tục của cả video.

B dùng 5 kênh EEG, tạo 25 số mô tả mức mạnh của các dải dao động và tổng năng lượng tín hiệu. Sau đó **hồi quy logistic — bộ phân loại biến các số đầu vào thành điểm xác suất** dự đoán thấp/cao. B chưa phải mạng EEG phức tạp và chưa được xử lý nhiễu chuyên sâu.

C học bằng cách trộn **70% nhãn KSS và 30% điểm dự đoán từ EEG**. Ví dụ nhãn cao có giá trị 1, B dự đoán 0,6 thì giá trị hướng dẫn là `0,7 × 1 + 0,3 × 0,6 = 0,88`. Đây là giá trị dùng lúc học, không phải xác nhận người đó có “88% khả năng thực sự buồn ngủ”. Điểm của B cũng chưa được chứng minh phản ánh xác suất thực tế chính xác.

Cách dùng một mô hình hướng dẫn mô hình khác gọi là **truyền kiến thức (knowledge distillation)**. Trong bản này EEG chỉ cung cấp gợi ý khi học; C không nhận EEG của nhóm chọn cấu hình hoặc nhóm kiểm tra cuối để dự đoán.

**B cũng học từ KSS.** Vì vậy EEG ở đây là nguồn tín hiệu bổ sung, chưa phải đáp án sinh lý độc lập để sửa mọi sai số của nhãn KSS.

## 3. Dữ liệu đã sử dụng và cách kiểm tra kết quả

### Lượng dữ liệu thực sự dùng được

| Nội dung | Số lượng và ý nghĩa |
|---|---|
| Người tham gia | **14 người**. |
| Các vị trí người × phiên trong bảng kiểm kê | 42 vị trí, tương ứng 14 người × 3 phiên dự kiến. |
| Phiên thực sự có dữ liệu | **36 phiên**; 6 vị trí không có dữ liệu. Theo tài liệu gốc, 5 phiên mất do sự cố sao lưu, 1 phiên không được thực hiện. |
| Phiên dùng sau lọc | **28 phiên**. Có 4 phiên đồng bộ không chắc chắn và 5 phiên không đạt quy tắc KSS; một phiên nằm trong cả hai nhóm nên tổng loại là 8. |
| Đoạn dùng để học/đánh giá | **3.211 đoạn**, mỗi đoạn 5 giây, các đoạn không chồng nhau. |
| Nhãn của các đoạn | **1.836 thấp**, **1.375 cao**. |
| Đoạn bị loại thêm khi tạo đầu vào | **123 đoạn**, do không lấy đủ khoảng EEG tương ứng hoặc khoảng trống thời gian/ảnh không đáp ứng quy tắc. |

**3.211 đoạn không tương đương 3.211 quan sát độc lập về người mới.** Nhiều đoạn thuộc cùng người và cùng phiên nên có nhiều đặc điểm chung. Sau lọc, chỉ **9/14 người có cả hai nhóm nhãn**; bốn người chỉ có thấp và một người chỉ có cao. Chia video thành nhiều đoạn hơn không thay thế được việc bổ sung người.

Đã kiểm tra tệp nén đọc và giải nén được bằng **CRC — mã kiểm tra phát hiện lỗi dữ liệu trong tệp nén**. Mã **SHA-256 — mã nhận diện nội dung tệp** cũng đã được lưu để nhận ra đúng bản dữ liệu. Chưa có mã đối chiếu do tác giả công bố, nên chưa xác nhận bản cục bộ giống từng byte với bản trên máy chủ nguồn.

### Đồng bộ video và EEG là gì, đã kiểm đến đâu?

Đồng bộ là xác định đoạn EEG nào tương ứng với đoạn video nào. Chương trình dùng **dấu thời gian (timestamp)** của ảnh và **Cam-Sync — kênh tín hiệu đổi mức khi camera ghi ảnh** trong tệp tín hiệu sinh lý, rồi tính độ lệch thời gian giữa hai nguồn.

Đã loại các phiên không đạt quy tắc đồng bộ khỏi cả A/B/C để ba mô hình được so trên cùng dữ liệu. Tuy nhiên, kiểm tra hiện tại mới cho thấy mức nhất quán theo quy tắc đã đặt; **chưa chứng minh mọi ảnh đều khớp EEG tuyệt đối hoặc sai lệch không tăng dần theo thời gian**. Điều này cần xem thêm trước khi khẳng định gợi ý EEG tương ứng đúng với từng đoạn ảnh.

### Chia người để tránh biết trước dữ liệu kiểm tra

Mỗi lượt chia có ba nhóm:

- **Nhóm học (train):** dùng để điều chỉnh các giá trị của mô hình.
- **Nhóm chọn cấu hình (validation):** dùng chọn bản mô hình và ngưỡng quyết định cao/thấp. Ngưỡng là mức điểm mà từ đó mô hình gọi một đoạn là cao.
- **Nhóm kiểm tra cuối (test):** dùng đo kết quả sau khi đã chốt lựa chọn trong lượt đó.

Trong một lượt, **toàn bộ các phiên và các đoạn của một người chỉ thuộc một nhóm**. Có 3 lượt chia theo người (**fold**); mỗi người nằm trong nhóm kiểm tra ở một lượt. A/C chạy mỗi lượt với hai **seed 11 và 29 — số cố định điều khiển các bước ngẫu nhiên khi học**, nên mỗi mô hình có 6 kết quả. B và đối chứng có 3 kết quả.

Hai seed dùng lại cùng các nhóm người của mỗi lượt, nên **6 kết quả không phải 6 bộ dữ liệu độc lập**. Khác biệt giữa chúng giúp thấy độ dao động của quá trình học, chưa đủ để xác định chắc hiệu quả trên dân số người mới.

Đã lưu kiểm tra việc không lẫn người giữa các nhóm. Các số để **chuẩn hóa — đưa ảnh/EEG về thang số phù hợp cho mô hình** chỉ được tính từ nhóm học. Gợi ý EEG cho một người trong nhóm học được tạo bằng B học trên những người học khác; cách này gọi là **OOF — out-of-fold**, giúp tránh B chỉ trả lại đáp án của dữ liệu nó vừa học. Không có người kiểm tra cuối tham gia bước này.

## 4. Kết quả nói lên điều gì?

### Đọc các chỉ số trước khi đọc bảng

Tất cả các chỉ số dưới đây chấm theo **nhãn KSS đã gán cho đoạn 5 giây**, không theo thời điểm buồn ngủ đã được xác nhận riêng.

| Chỉ số | Cách hiểu |
|---|---|
| **Macro-F1** | Tính F1 riêng cho thấp và cao rồi lấy trung bình. F1 kết hợp khả năng tìm được mẫu của một lớp và mức đúng của các dự đoán mang lớp đó. Điểm từ 0 đến 1, cao hơn tốt hơn; **0,527 không có nghĩa là đúng 52,7% tổng số đoạn**. |
| **Balanced accuracy — độ đúng cân bằng giữa hai lớp** | Trung bình tỷ lệ nhận đúng của lớp thấp và lớp cao. Ví dụ nhận đúng 80% đoạn thấp và 40% đoạn cao thì chỉ số là 60%. Luôn đoán một lớp cho chỉ số 50% khi tập đánh giá có đủ hai lớp. |
| **Recall cao — tỷ lệ nhận ra nhãn cao** | Trong các đoạn thật sự mang nhãn cao, bao nhiêu đoạn được dự đoán cao. Nhận ra 40/100 nghĩa là 40%, còn 60 đoạn bị bỏ sót. |
| **Tỷ lệ báo nhầm (false alarm rate)** | Trong các đoạn mang nhãn thấp, bao nhiêu đoạn bị dự đoán cao. Báo nhầm 27/100 đoạn thấp nghĩa là 27%. **Không phải số lần còi báo mỗi giờ**, cũng không phải tỷ lệ sai trong mọi cảnh báo đã phát. |
| **SD — độ lệch chuẩn giữa các lượt chạy** | Mô tả mức phân tán của các điểm đã đo. Dấu ± không phải khoảng bảo đảm điểm của người mới sẽ nằm bên trong, cũng không phải **khoảng tin cậy — khoảng ước lượng thể hiện độ không chắc chắn theo một phương pháp thống kê**. |

### Kết quả tổng hợp

| Phương án | Macro-F1 trung bình ± SD | Độ đúng cân bằng | Nhận ra nhãn cao | Báo nhầm trong nhãn thấp | Số kết quả |
|---|---:|---:|---:|---:|---:|
| Đối chứng `majority` — luôn đoán lớp nhiều nhất trong nhóm học | 0,333 ± 0,034 | 50,0% | 33,3% | 33,3% | 3 |
| **A — chỉ camera** | **0,527 ± 0,098** | **56,4%** | **39,8%** | **27,0%** | 6 |
| **B — EEG** | **0,571 ± 0,071** | **57,8%** | **42,1%** | **26,5%** | 3 |
| **C — camera học thêm gợi ý EEG** | **0,513 ± 0,125** | **56,1%** | **30,9%** | **18,7%** | 6 |

Đây là **trung bình các chỉ số của từng lượt chạy**, không phải gộp mọi dự đoán rồi tính một tỷ lệ chung. Với đối chứng, có lượt luôn đoán cao, có lượt luôn đoán thấp; các giá trị trung bình 33,3% không có nghĩa nó biết phân biệt một phần ba số đoạn cao trong từng lượt.

![Kết quả từng lượt đánh giá đã chạy](../outputs/evaluation.png)

### Camera A có học được gì không?

**Có dấu hiệu ban đầu:** trung bình A vượt đối chứng ở Macro-F1 và độ đúng cân bằng. Tuy nhiên, độ đúng cân bằng 56,4% chỉ cao hơn mốc đối chứng 50% khoảng **6,4 điểm phần trăm**. Khả năng nhận ra nhãn cao trung bình chỉ 39,8%, tức vẫn bỏ sót khoảng 60/100 đoạn cao khi diễn giải theo tỷ lệ trung bình.

Kết quả thay đổi nhiều khi đổi nhóm người: ở một lượt A đạt độ đúng cân bằng khoảng 72,6%, nhưng ở lượt khác chỉ khoảng 44,8%. Vì vậy **không nên lấy riêng lượt tốt nhất làm chất lượng đại diện**.

Thí nghiệm chưa xác định được mô hình dựa chủ yếu vào dấu hiệu buồn ngủ hay vào khác biệt điều kiện ghi. Mục tiêu tiếp theo là kiểm tra nguyên nhân và đo lại trên người/camera mới.

### EEG có giúp camera tốt hơn không?

**Chưa thấy lợi ích ổn định của cách truyền kiến thức đang dùng.** So từng cặp cùng lượt chia và cùng seed, C hơn A về Macro-F1 ở 2/6 cặp. Chênh lệch trung bình `C − A` khoảng **−0,014 điểm Macro-F1**.

So các tỷ lệ trung bình:

- Nhận ra nhãn cao giảm từ **39,8% xuống 30,9%**, tức giảm khoảng **8,9 điểm phần trăm**.
- Báo nhầm trong nhãn thấp giảm từ **27,0% xuống 18,7%**, tức giảm khoảng **8,2 điểm phần trăm** khi tính từ số chưa làm tròn.

Với mục tiêu cảnh báo, báo nhầm ít hơn chỉ là một mặt; **bỏ sót nhiều hơn cũng phải được tính đến**. Các ngưỡng hiện được chọn riêng bằng Macro-F1 trên nhóm chọn cấu hình, nên chưa phải phép so sánh A/C tại cùng một giới hạn báo nhầm.

Có nhiều khả năng cần kiểm tra: B chưa đủ tốt, nhãn phiên chưa sát từng đoạn, EEG có nhiễu hoặc cách trộn cố định 70/30 chưa phù hợp. **Đây là các nguyên nhân có thể có, chưa phải nguyên nhân đã được thí nghiệm chứng minh.** Kết quả hiện tại không chứng minh mọi cách dùng EEG đều có hại, cũng không chứng minh EEG sẽ có ích với mạng hoặc dữ liệu khác.

![Chênh lệch Macro-F1 giữa C và A theo từng cặp chạy](../outputs/distillation_delta.png)

B có điểm trung bình cao hơn A/C nhưng vẫn chỉ nhận ra khoảng 42/100 đoạn cao theo trung bình các lượt. Do đó chưa thể coi B là mô hình hướng dẫn đáng tin cậy chỉ vì nó dùng tín hiệu sinh lý.

## 5. Những hạn chế cần bổ sung để kết luận chắc hơn

### 5.1. Ít người, phân bố nhãn theo người chưa đầy đủ

**Vấn đề:** chỉ có 14 người; 5 người không có đủ cả hai nhóm nhãn sau lọc. Những khác biệt giữa cá nhân và phiên có thể ảnh hưởng mạnh tới điểm số.

**Hệ quả:** chưa biết kết quả có giữ được khi gặp nhiều người mới, kính, góc mặt hoặc điều kiện quay khác. Thêm đoạn từ cùng video chưa giải quyết được thiếu người độc lập.

**Cần bổ sung:** thu người mới, báo số người và thời lượng dùng được của từng lớp; giữ mọi phiên của cùng người trong cùng nhóm. Đọc cả bảng đúng/sai theo người, không chỉ trung bình. Khi ước lượng độ không chắc, có thể dùng **bootstrap theo người — lấy mẫu lại danh sách người nhiều lần và giữ các đoạn của một người đi cùng nhau**. Với số người ít, kết quả này vẫn chỉ mang tính thăm dò.

### 5.2. Nhãn KSS theo phiên chưa trả lời được câu hỏi “bắt đầu buồn ngủ lúc nào?”

**Vấn đề:** một nhãn áp dụng cho cả phiên, trong khi trạng thái có thể thay đổi. Mô hình sai với nhãn phiên chưa chắc là sai với trạng thái thực ở đúng giây đó; điều ngược lại cũng có thể xảy ra.

**Hệ quả:** chỉ số hiện tại đo mức phù hợp với KSS của phiên. Chưa đo được độ trễ từ lúc buồn ngủ bắt đầu đến lúc hệ thống cảnh báo.

**Cần bổ sung:** nếu vẫn làm bài toán KSS, hỏi gần thời gian quan sát hơn và lưu giờ hỏi/trả lời, mức không chắc chắn, khoảng video liên kết. Đây vẫn là **nhãn liên kết yếu**, chưa phải đáp án chính xác từng giây. Nếu chuyển sang phát hiện thời điểm bắt đầu hoặc ngủ vi thể, cần định nghĩa sự kiện và quy trình gán nhãn phù hợp riêng.

**Không gộp các loại nhãn:** đóng mắt, ngáp, tỷ lệ thời gian mắt gần nhắm kín (**PERCLOS**), KSS và giai đoạn ngủ là các thông tin khác nhau. Diễn nhắm mắt theo yêu cầu có thể kiểm tra bộ tìm mắt, nhưng không thay thế dữ liệu buồn ngủ tự nhiên.

### 5.3. Nguy cơ học điều kiện ghi thay vì dấu hiệu cần nhận biết

**Vấn đề:** nhãn có thể đi kèm khác biệt độ sáng, hoạt động hoặc nhịp ghi hình. Trong dữ liệu đang dùng, nhóm thấp có 434 đoạn từ video 15 ảnh/giây và 1.402 đoạn từ video 30 ảnh/giây; nhóm cao tương ứng là 677 và 698 đoạn. **fps — số ảnh mỗi giây** vì vậy có phân bố khác nhau giữa hai nhóm.

**Hệ quả:** mô hình có thể dựa vào đặc điểm đi kèm điều kiện ghi, gọi là **học đường tắt (shortcut learning)**. Tuy nhiên CNN không được cấp trực tiếp thông tin fps, và các con số trên **chưa chứng minh nó đã sử dụng fps hoặc độ sáng để đoán**.

**Cần bổ sung:** trên dữ liệu được phép phát triển, thử đối chứng chỉ dùng độ sáng/fps/thông tin điều kiện; so kết quả theo người và điều kiện. Khi thu mới, cần có cả thấp và cao ở phòng sáng lẫn mờ, ghi rõ thiết lập camera. Nếu mức cao chỉ có trong tối, cần sửa cách thu trước khi tin kết quả phân loại.

### 5.4. Cắt mặt nhờ dữ liệu có sẵn thuận lợi hơn camera thật

**Vấn đề:** ảnh đầu vào hiện được cắt bằng **landmarks — các điểm mốc khuôn mặt** do bộ dữ liệu cung cấp. Chưa kiểm chứng bộ tự tìm mặt trên camera IR thật và trên P4.

**Hệ quả:** điểm của mạng sau khi đã có ảnh mặt chưa đại diện cho toàn bộ hệ thống. Camera thật có thể mất mặt, cắt lệch hoặc làm mờ mắt.

**Cần bổ sung:** xem bảng ảnh cắt theo người/lớp/đầu–giữa–cuối phiên; kiểm kính, góc nghiêng và mất mặt. Đánh giá **detector — bộ tự tìm vùng mặt** với camera thật. Khi không có mặt hoặc ảnh không đủ chất lượng, cần báo thiếu dữ liệu thay vì coi là tỉnh táo.

**Lưu ý với các tệp đang mở:** theo README gốc, `annotations-manual/.../annot-s2.txt` là tọa độ 68 điểm mặt 2 chiều, `annot-s3.txt` là tọa độ 3 chiều, còn `annot-timestamps.txt` ghi phiên và thời gian ảnh được đánh dấu. **Đây không phải nhãn buồn ngủ theo thời điểm.** Chương trình chuẩn bị hiện dùng điểm 2 chiều tự động trong `annotations-auto` để cắt mặt.

### 5.5. Đầu vào nhỏ và lấy ít ảnh, chưa đo chớp mắt liên tục

**Vấn đề:** mỗi đoạn 5 giây chỉ lấy 5 ảnh, mỗi ảnh 32×32. Cấu trúc hiện tại có thứ tự thời gian thô nhưng bỏ qua nhiều ảnh giữa các lần lấy mẫu; chi tiết mắt cũng bị giảm khi thu nhỏ.

**Hệ quả:** chưa thể gọi đây là bộ đo thời gian nhắm mắt, chớp mắt hoặc PERCLOS đã kiểm chứng. Chưa biết tăng độ phân giải hay thêm thông tin thời gian sẽ cải thiện bao nhiêu.

**Cần bổ sung:** giữ video gốc và dấu thời gian; trên nhóm phát triển, thử riêng từng thay đổi như ảnh lớn hơn, vùng mắt hoặc nhiều ảnh theo thời gian. So với A trong cùng điều kiện dữ liệu và cùng mục tiêu báo nhầm. Chỉ giữ thay đổi có lợi ích rõ và đo lại chi phí bộ nhớ/tốc độ; chưa cần tăng mọi thứ cùng lúc.

### 5.6. Gợi ý EEG còn yếu, chưa biết yếu ở khâu nào

**Vấn đề:** B dùng đặc trưng năng lượng đơn giản; chưa làm sạch sâu nhiễu do mắt, cơ, chuyển động hoặc tiếp xúc điện cực. Ghép thời gian vẫn có giới hạn. C chỉ thử một tỷ lệ trộn 70/30.

**Hệ quả:** chưa phân biệt được “EEG không cung cấp thông tin hữu ích”, “B chưa khai thác được thông tin”, “nhiễu/nhãn/đồng bộ làm mất thông tin” và “C chưa học tốt từ gợi ý”.

**Cần bổ sung:** xem tín hiệu nhiễu và các lỗi của B trước; thử cách xử lý EEG hoặc tỷ lệ trộn trên nhóm chọn cấu hình. Giữ A/C cùng dữ liệu, cùng **khởi tạo — các giá trị ban đầu của mạng trước khi học** và thời lượng học để biết thay đổi có thật sự do hướng dẫn EEG. Nếu C vẫn không cải thiện ở cùng giới hạn báo nhầm, tiếp tục dùng A làm phương án chính là hợp lý.

**Giới hạn của video mới không có EEG:** dùng được để học/đánh giá camera A/C, nhưng không tạo thêm cặp EEG–video và không đo được B trên người mới. Muốn kiểm tra B hoặc cải thiện hướng dẫn bằng EEG mới thì cần dữ liệu EEG thật, đồng thời với video và ghép thời gian đáng tin.

### 5.7. Chỉ số theo đoạn chưa phải chất lượng cảnh báo khi sử dụng

**Vấn đề:** kết quả hiện được tính cho từng đoạn 5 giây. Chưa đánh giá quy tắc phát cảnh báo liên tục, thời gian giữ cảnh báo, số cảnh báo sai mỗi giờ hoặc xử lý lúc mất mặt.

**Hệ quả:** tỷ lệ báo nhầm 27% không cho biết cứ mỗi giờ người dùng sẽ nghe bao nhiêu tiếng còi. Điểm F1 tốt hơn cũng chưa bảo đảm phát hiện được nhiều trạng thái cao ở mức báo nhầm chấp nhận được.

**Cần bổ sung:** chốt mục tiêu sử dụng và giới hạn báo nhầm trước; so khả năng nhận ra cao tại cùng giới hạn ấy. Sau khi chốt mô hình, thử trên video liên tục để đo cảnh báo theo sự kiện và thời gian. Nếu chưa có nhãn thời điểm đáng tin, phải ghi rõ chưa đánh giá được độ trễ bắt đầu buồn ngủ.

### 5.8. Chưa có bằng chứng hệ thống chạy được trên P4

**Vấn đề:** mới chuyển đổi và mô phỏng trên máy tính. Chưa có số đo bộ nhớ, tốc độ hay chất lượng tìm mặt trên bo mạch.

**Hệ quả:** tệp mô hình nhỏ chưa bảo đảm toàn bộ camera–tìm mặt–xử lý ảnh–dự đoán chạy được trong tài nguyên P4. Cũng chưa có bằng chứng tài nguyên P4 đang là nguyên nhân làm điểm dự đoán thấp.

**Cần bổ sung:** chạy đầu vào chuẩn đã lưu trên bo mạch trước, đối chiếu kết quả máy tính–chip; sau đó mới nối camera và đo toàn bộ quá trình. Phần 7 ghi rõ đã có gì và còn thiếu gì.

## 6. Hướng bổ sung đề xuất, theo thứ tự thực hiện

**Trạng thái:** các việc dưới đây là bước tiếp theo, chưa phải kết quả đã đạt. Phương án thu dữ liệu được tóm tắt từ [kế hoạch 08](08_ke_hoach_bo_sung_du_lieu.md); xem tài liệu đó để tra lịch từng buổi và ngân sách đầy đủ.

### Bước 1 — Kiểm tra dữ liệu đang có và chốt mục tiêu

**Làm gì:** xác định vòng tiếp theo vẫn phân loại nhóm KSS hay chuyển sang bài toán sự kiện. Xem ảnh cắt mặt, EEG nhiễu, nhãn theo người/độ sáng/fps và sai lệch thời gian đầu–giữa–cuối phiên. Chạy đối chứng điều kiện ghi trên dữ liệu phát triển.

**Vì sao:** cần biết điểm yếu đến từ dữ liệu/nhãn hay từ mô hình trước khi đầu tư thu lớn hoặc thay mạng.

**Khi nào đi tiếp:** có quy tắc chọn/loại dữ liệu rõ, lỗi lớn đã xử lý hoặc ghi nhận; biết điều kiện nào còn thiếu để thiết kế buổi thu. Nếu ảnh cắt sai hoặc thời gian chưa đáng tin thì sửa những khâu đó trước.

Dữ liệu kiểm tra cũ đã được xem kết quả. Nếu dùng nó để tìm lỗi hoặc chọn cách làm mới, phải gọi là **dữ liệu phát triển**; lần đánh giá độc lập tiếp theo cần người mới được giữ riêng.

### Bước 2 — Quay thử 5 người bằng camera IR đang có

**Làm gì:** theo kế hoạch 08, thử **5 người**, mỗi người **2 buổi × 30 phút và thêm 5 phút kiểm tra kỹ thuật**, tổng thời gian tham gia tối đa **5 giờ 25 phút**. Đợt nhỏ này gọi là **pilot — thử quy trình trước khi thu lớn**. Camera được ghi trong kế hoạch là OV5647 NoIR; vẫn cần xác nhận phiên bản cụm camera (module), bo kết nối, nhịp quay thực tế và khả năng tìm mặt. Chưa mặc định camera đó nối/chạy được trên P4.

Thu trong điều kiện ngồi quan sát, có mức sáng và mờ, ghi KSS và giờ hỏi/trả lời thật. Không lái xe thật, không yêu cầu thiếu ngủ hoặc diễn buồn ngủ để bù nhãn; người tham gia được dừng khi muốn nghỉ.

**Điều kiện dự kiến để chuyển sang thu chính:**

- Ít nhất **4/5 người** có video đạt kiểm tra chất lượng.
- Ít nhất **2 người** có mức cao; mỗi người có ít nhất **2 đoạn 60 giây dùng được**, gắn với hai lần tự báo KSS cao.
- Ít nhất **3 người** có mức thấp; mỗi người có ít nhất **2 đoạn 60 giây dùng được**, gắn với hai lần tự báo KSS thấp.
- Trong từng mức thấp/cao, cả sáng và mờ đều có dữ liệu, mỗi điều kiện có ít nhất **2 người** đóng góp. Một người có thể đóng góp cả thấp lẫn cao.

Kiểm tra chất lượng (**QC — quality control**) dự kiến gồm: dấu thời gian hợp lệ; mất ảnh dưới 1%; khoảng trống trên 0,2 giây làm đoạn liên quan không hợp lệ; cắt đúng mặt ít nhất 90% thời gian ở từng điều kiện; mỗi đoạn 5 giây có đủ 5 ảnh khác nhau, lệch thời điểm yêu cầu không quá 0,10 giây. Đây là ngưỡng đề xuất cho đợt thử, cần kiểm tra tính khả thi rồi chốt trước thu chính, không phải tiêu chuẩn chung.

**Nếu chưa đạt:** sửa ghi hình/tìm mặt/cách hỏi trên nhóm thử; nếu thiếu cao tự nhiên thì chưa tuyển đợt chính. Có thể thu hẹp vòng này sang kiểm tra kỹ thuật camera hoặc mở/đóng mắt, nhưng phải đổi tên mục tiêu và nhãn tương ứng.

### Bước 3 — Làm rõ nhãn mới và sửa chương trình để nhận video không có EEG

**Làm gì với nhãn:** kế hoạch 08 đề xuất mỗi lần hỏi KSS liên kết với **60 giây video kết thúc 10 giây trước lúc hỏi**. Ví dụ hỏi ở phút 10:00 thì lấy 08:50 đến trước 09:50. Loại liên kết nếu trả lời chậm hơn 20 giây, không chắc, vừa đổi trạng thái, bị gián đoạn hoặc khoảng video cắt qua đổi điều kiện.

Đây vẫn là giả định liên kết gần thời gian, **không xác nhận nhãn từng giây**. KSS 6 được lưu nhưng không ép về thấp/cao. Thiếu nhãn để trống, không điền thành thấp. Thử độ nhạy với cách lấy 30 giây trên nhóm phát triển; không chọn khoảng liên kết bằng điểm kiểm tra cuối.

**Làm gì với chương trình:** hiện `prepare.py` luôn mở tệp EEG và `train.py` luôn đọc EEG. Cần viết bộ đọc video cùng bảng mô tả tệp, người, phiên, thời gian, loại nhãn và chất lượng. Video không EEG phải được ghi rõ là không có EEG; không tạo tín hiệu giả để chạy qua chương trình.

Khi học chung, cả A/C đều được dùng dữ liệu camera mới. C chỉ nhận hướng dẫn EEG ở những mẫu có cặp EEG–video thật và đồng bộ. Trên video không EEG, C học từ nhãn như A.

**Khi nào đi tiếp:** đọc đúng dữ liệu mới, kiểm lại chia người và nối nhãn/thời gian, các mẫu không EEG không nhận gợi ý EEG giả. Mọi thay đổi này hiện vẫn cần triển khai.

### Bước 4 — Nếu quay thử đạt, thu 24 người mới và giữ riêng nhóm kiểm tra

| Nhóm đề xuất | Số người | Vai trò |
|---|---:|---|
| Học | 12 | Điều chỉnh mô hình. |
| Chọn cấu hình | 4 | Chọn mô hình, xử lý ảnh và ngưỡng phân loại. |
| Kiểm tra cuối | 8 | Đánh giá sau khi đã chốt các lựa chọn. |

Không tính 5 người quay thử vào 24 người này. Thời gian tham gia tối đa của đợt chính là **26 giờ**; cộng đợt thử là **31 giờ 25 phút**, chưa gồm tuyển người, lập trình, kiểm dữ liệu và phân tích. Đây là ngân sách dự kiến, **chưa phải cỡ mẫu được tính để bảo đảm chứng minh một mức cải thiện cụ thể**.

Sau 8 người đầu của nhóm phát triển, tạm dừng nếu có ít hơn 3 người đạt ít nhất 2 đoạn cao dùng được, hoặc mức cao chỉ xuất hiện ở một điều kiện ánh sáng. Nhóm chọn cấu hình cũng cần mỗi lớp có ít nhất 2 người đóng góp và có cả sáng/mờ. Thiếu thì sửa kế hoạch phát triển; không dùng nhóm kiểm tra cuối để bù hoặc chọn cách làm.

Nếu ngân sách nhỏ, kế hoạch 08 có phương án chốt bằng dữ liệu phát triển rồi thu 8 người mới chỉ để kiểm tra khả thi. Phương án này trả lời được ít hơn đợt 24 người, không coi là bằng chứng tương đương.

### Bước 5 — So sánh đúng câu hỏi, chỉ giữ phần bổ sung có ích

Thực hiện lần lượt trên nhóm phát triển:

| Câu hỏi | Phép so sánh đề xuất |
|---|---|
| Dữ liệu/khởi tạo mới có giúp camera không? | A học từ đầu so với A đã học trước trên nguồn phù hợp. |
| EEG có giúp thêm không? | C so với A, giữ cùng dữ liệu, mạng, khởi tạo và thời lượng học trong từng cặp. |
| Thêm chi tiết mắt hoặc thời gian có giúp không? | Thay từng thành phần, so với A ở cùng mục tiêu báo nhầm, đồng thời đo chi phí xử lý. |

**Học trước (pretraining)** là cho mạng học từ nguồn khác rồi học tiếp bài toán của mình. Theo kế hoạch 08, có thể cân nhắc UTA-RLDD nếu xác nhận truy cập được tệp và quyền dùng; nhánh này chưa được thực hiện. Ảnh màu thông thường (**RGB**) khác ảnh IR; chuyển RGB sang xám không biến nó thành dữ liệu hồng ngoại. Không gộp các loại nhãn khác nhau thành KSS thấp/cao tùy ý.

**Mục tiêu thử đề xuất:** trên nhóm chọn cấu hình, chọn ngưỡng tìm được nhiều đoạn cao nhất với tỷ lệ báo nhầm trong nhãn thấp **không quá 20%**; mong muốn nhận ra **ít nhất 70%** đoạn cao. Nghĩa là tìm ít nhất 70/100 đoạn cao và báo nhầm không quá 20/100 đoạn thấp. Đây là mục tiêu nghiên cứu, chưa phải mức đã đạt hoặc chuẩn bảo đảm an toàn. Chưa đạt thì báo chưa đạt, không nới bằng dữ liệu kiểm tra cuối.

Kế hoạch mới lấy trung bình điểm trên các đoạn 5 giây của cùng khoảng liên kết 60 giây để đánh giá chính, yêu cầu ít nhất 10 đoạn 5 giây hợp lệ. **Điểm 60 giây không so trực tiếp với điểm 5 giây của thí nghiệm cũ**; cần báo thêm kết quả 5 giây và ghi rõ đơn vị đánh giá.

Trước khi xem nhóm kiểm tra cuối, chốt mô hình, ngưỡng, quy tắc nhãn và xử lý ảnh. Không dùng dữ liệu nhóm này kể cả để học trước, tính số chuẩn hóa hoặc chọn thang chuyển đổi sang **8-bit — cách biểu diễn số bằng ít mức hơn, giải thích ở phần 7**. Báo kết quả theo người/điều kiện và mức không chắc chắn; 8 người kiểm tra vẫn còn ít.

## 7. ESP32-P4: đã kiểm tra được gì và còn phải đo gì?

### Những việc đã làm trên máy tính

- Xuất **ONNX — định dạng trao đổi mô hình giữa các công cụ**, kiểm cấu trúc và so đầu ra với mô hình gốc.
- Dùng **ESP-PPQ — công cụ chuyển đổi/lượng tử hóa cho hệ sinh thái ESP-DL** với cấu hình đích `esp32p4`, tạo tệp `.espdl` cho **ESP-DL — thư viện chạy mạng trên chip Espressif**.
- Thử **lượng tử hóa 8-bit — biểu diễn trọng số và các giá trị tính toán bằng ít mức số hơn**; trọng số là các giá trị mạng học được. Cách này có thể giảm tài nguyên nhưng gây sai lệch do làm tròn/giới hạn thang số. Cấu hình `w8a8` nghĩa là cả trọng số và giá trị trung gian dùng 8-bit.
- Chọn thang số bằng ảnh nhóm học; bước này gọi là **calibration cho lượng tử hóa**, khác việc học lại trọng số. So hai cách đặt phép chuẩn hóa trong/ngoài mô hình trên nhóm chọn cấu hình, rồi mới đánh giá nhóm kiểm tra.
- Lưu các cặp **đầu vào–đầu ra chuẩn (test vectors)** từ ảnh thật để sau này chạy cùng đầu vào trên bo mạch và đối chiếu.

**Phạm vi:** chỉ chuyển đổi A và C của lượt chia 0, seed 11; không phải toàn bộ các bản mô hình đã học. Kết quả dưới đây là mô phỏng ESP-PPQ trên máy tính với **1.159 đoạn của nhóm kiểm tra lượt 0**, giữ ngưỡng đã chọn từ nhóm chọn cấu hình.

| Mô hình | Macro-F1 số thực → 8-bit | Độ đúng cân bằng số thực → 8-bit | Số đoạn đổi nhãn sau chuyển đổi |
|---|---:|---:|---:|
| A | 0,704 → 0,703 | 72,6% → 72,4% | 4/1.159 |
| C | 0,725 → 0,724 | 71,8% → 71,7% | 8/1.159 |

**Diễn giải:** hai bản đã thử giảm ít về điểm tổng hợp sau chuyển đổi trên máy tính. Đây chưa phải kết quả chung của cả ba lượt chia, chưa chứng minh đầu ra trên chip giống mô phỏng và chưa có nghĩa từng quyết định đều giữ nguyên.

Cả hai bản được chọn dùng `external_normalization`, tức xử lý chuẩn hóa bên ngoài mạng trước khi đưa dữ liệu vào. Khi chạy trên bo mạch phải làm đúng phép xử lý và thứ tự dữ liệu được lưu, không tự tính lại số chuẩn hóa từ camera hoặc dữ liệu kiểm tra.

### Kích thước mô hình khác bộ nhớ khi chạy

Mỗi mạng camera có **3.890 tham số — các giá trị được học để tạo dự đoán**. Tệp ONNX đầy đủ là **17.155 byte**; bản ONNX được chọn để triển khai với chuẩn hóa ngoài mạng là **16.762 byte**; tệp ESP-DL là **15.456 byte**. Tệp ESP-DL được xuất có kèm đầu vào–đầu ra kiểm tra nên lớn hơn bản bỏ phần này.

Các số đó là dung lượng tệp để lưu. **RAM — bộ nhớ làm việc khi chương trình chạy** còn phải chứa ảnh, kết quả trung gian, vùng tính toán tạm, bộ đệm camera, bộ tìm mặt và chương trình điều khiển. Không thể lấy tệp khoảng 15 KB làm số RAM cần cho toàn hệ thống.

### Thời gian đã đo không phải tốc độ P4

Trên **CPU — bộ xử lý trung tâm của laptop**, thời gian tính riêng CNN dùng số thực có trung vị **A ≈ 0,095 mili giây**, **C ≈ 0,096 mili giây**, qua 100 lần đo sau các lần chạy khởi động. Trung vị là giá trị giữa khi sắp các lần đo theo thứ tự; **1 mili giây = 1/1.000 giây**.

Đo này bắt đầu khi ảnh đầu vào đã có sẵn. Nó không gồm lấy ảnh, tìm/cắt mặt, đổi kích thước hoặc thu đủ khoảng quan sát 5 giây. Không dùng số laptop để suy tốc độ P4 hoặc thời gian cảnh báo từ lúc buồn ngủ bắt đầu.

### Các bước phải làm trên bo mạch

| Thứ tự | Việc cần làm | Điều kiện đi tiếp / nếu chưa đạt |
|---|---|---|
| 1 | Xác nhận bo mạch, camera, giao tiếp và **bộ công cụ phát triển (toolchain)**; biên dịch/nạp chương trình chạy mô hình. | Nạp và chạy được bản tối thiểu. Nếu lỗi, xử lý hỗ trợ phần cứng/phần mềm trước khi đo tốc độ. |
| 2 | Chạy cùng các đầu vào chuẩn trên máy tính và P4, so đầu ra và quyết định cao/thấp. | Sai lệch nằm trong giới hạn đã đặt. Nếu không, kiểm thứ tự dữ liệu, chuẩn hóa, thang 8-bit và phiên bản công cụ. |
| 3 | Đo thời gian tính và RAM lớn nhất khi chỉ chạy mô hình. | Có số đo thật và cách đo được lưu. Chưa đo thì để trống, không suy từ kích thước tệp. |
| 4 | Nối camera, tìm/cắt mặt, xử lý ảnh và dự đoán liên tục; thử mất mặt, kính, góc nghiêng. | Đo riêng từng khâu và toàn bộ quá trình. Nếu vượt tài nguyên hoặc mất mặt nhiều, tối ưu khâu gây lỗi rồi đánh giá lại chất lượng. |
| 5 | Thử quy tắc cảnh báo trên chuỗi video liên tục. | Báo cảnh báo sai theo thời gian, khả năng nhận ra cao và các khoảng không đủ dữ liệu. Chỉ đo độ trễ sự kiện khi có nhãn thời điểm phù hợp. |

**Chưa thực hiện các phép đo P4 này trong kết quả gốc.** Hướng dẫn, quy ước đầu vào–đầu ra và bảng ghi số đo đã có trong [thư mục triển khai](../deployment/README.md).

## 8. Căn cứ để kiểm tra lại và phạm vi của báo cáo

### Các tệp kết quả chính

| Cần tra gì? | Tệp |
|---|---|
| Phiên nào có/thiếu/bị loại? | [Bảng phiên](../outputs/sessions.csv), [tổng hợp kiểm dữ liệu](../outputs/audit_summary.json). |
| Số đoạn và phân bố thấp/cao | [Tổng hợp chuẩn bị](../outputs/prepare.json), [bảng từng đoạn](../outputs/windows.csv). |
| Điểm trung bình và chênh lệch C–A | [Tổng hợp huấn luyện](../outputs/training/summary.json). |
| Kết quả từng lượt và theo người | [Báo cáo đánh giá](04_danh_gia.md), [điểm theo người](../outputs/training/per_subject.csv). |
| Dự đoán từng đoạn để tìm lỗi | [Bảng dự đoán](../outputs/training/predictions.csv). |
| Chuyển đổi 8-bit và các ô P4 chưa đo | [Kết quả triển khai](../outputs/deployment/results.json), [hướng dẫn triển khai](../deployment/README.md). |
| Kế hoạch thu dữ liệu chi tiết | [Kế hoạch 08](08_ke_hoach_bo_sung_du_lieu.md). |
| Ràng buộc của code khi bổ sung dữ liệu | [Đối chiếu chương trình](research_doi_chieu_pipeline.md). |

### Điều đã kiểm tra trong thí nghiệm gốc

Đã lưu các kiểm tra chia người không giao nhau; B tạo gợi ý chỉ từ người thuộc nhóm học; chuẩn hóa ảnh bằng nhóm học; A/C cùng cấu trúc và thời lượng học; nhãn KSS và khoảng thời gian đầu vào; đầu ra ONNX so với mô hình gốc và việc xuất ESP-DL. Nhật ký nằm trong [test_pipeline.log](../outputs/test_pipeline.log). Những kiểm tra này giúp phát hiện lỗi chương trình theo phạm vi đã viết; không thay thế thử nghiệm với người/camera/bo mạch mới.

Các điểm chất lượng trong báo cáo dùng dữ liệu thật. Có một kiểm tra hàm ghép thời gian dùng vài con số giả để kiểm hành vi của hàm; các con số đó không được đưa vào đánh giá chất lượng mô hình.

Thí nghiệm gốc chạy trên CPU laptop, không dùng **GPU — bộ xử lý thường dùng để tăng tốc học máy**. Thời gian đã lưu: kiểm dữ liệu **20,61 giây** không gồm giải nén; chuẩn bị đầy đủ **24,65 giây**; toàn bộ huấn luyện/đánh giá **12,86 giây**, với cấu hình dùng 4 luồng xử lý CPU. Đây là thời gian của bộ thử nhỏ, chịu ảnh hưởng dữ liệu đã được lưu sẵn và tải máy; không phải thời gian dự kiến cho đợt dữ liệu lớn hơn. Phiên bản thư viện và mã nhận diện code/cấu hình đã được lưu; thời gian giải nén ở `archive_check.json`.

### Nguồn và giới hạn của việc tham khảo

Mô tả dữ liệu và các tệp đánh dấu mặt có trong [README DROZY cục bộ](../data/DROZY/README.md). Các tài liệu gốc để tra cứu: [DROZY](https://orbi.uliege.be/handle/2268/191620), [InterpretableCNN](https://github.com/cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN), [SACD](https://github.com/SPIresearch/SACD), [ESP-DL](https://github.com/espressif/esp-dl) và [hướng dẫn lượng tử hóa](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html).

Bản thử này chỉ tham khảo nguyên lý từ các nghiên cứu: chưa chạy mạng EEG InterpretableCNN, chưa tái hiện đầy đủ cấu trúc và cách huấn luyện SACD. SACD giải bài toán giai đoạn ngủ, khác nhóm KSS đang dùng. **Không coi kết quả này là tái lập kết quả các bài báo đó.** Các phần đơn giản hóa được ghi trong [báo cáo mô hình](03_mo_hinh.md).

Lưu ý khi bảo quản bản diễn giải: `final_report.py` hiện có lệnh sinh lại `06_ket_luan.md` từ mẫu ngắn cũ; chạy lại tệp đó có thể ghi đè nội dung giải thích trong bản này.
