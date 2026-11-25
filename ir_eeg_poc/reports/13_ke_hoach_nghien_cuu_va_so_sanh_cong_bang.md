# Chọn hướng nghiên cứu và so sánh công bằng hai cách dự đoán buồn ngủ

Ngày nghiên cứu: **28/10/2026**, giờ Việt Nam/Thái Lan (UTC+7). Tài liệu dành cho người mới học; các ngưỡng và cấu hình ghi là **đề xuất** chưa phải kết quả đã chạy.

## 1. Việc nên làm trước mắt

**Chưa nên bỏ một trong hai hướng chỉ vì điểm hiện tại. Nên sửa phép so sánh, thử thêm một hướng nhận dấu hiệu mắt/miệng rồi theo dõi theo thời gian, và kiểm tra camera thật ngay từ đầu.** Chưa có bằng chứng để khẳng định hướng mới sẽ thắng trên dữ liệu của bạn.

Thứ tự tôi đề xuất:

1. Chốt mục tiêu đang đo là **phân loại mức tự báo buồn ngủ KSS**, chưa gọi là phát hiện chính xác từng lần ngủ gật hoặc dự báo tai nạn.
2. Tạo một danh sách đoạn video chung và chia người chung để hai cách được chấm đúng cùng bài.
3. So ảnh với số đo hình học khi **chưa dùng EEG**, lần lượt với lịch sử 5 giây và 30 giây.
4. Thử hướng bổ sung: nhận mắt mở/đóng và dấu hiệu miệng từ ảnh cắt nhỏ, rồi tổng hợp theo thời gian. Dùng MRL Eye và DMD vào đúng công việc chúng có nhãn.
5. Chỉ sau đó mới hỏi EEG có giúp thêm không. Giữ đối chứng camera không EEG ở mọi phép thử này.
6. Song song, chạy thử đường lấy ảnh OV5647 NoIR → xử lý → mô hình trên ESP32-P4. Chưa cần tối ưu từng mili giây, nhưng phải phát hiện sớm đường triển khai không khả thi.

**Nếu chỉ đủ sức làm một đợt:** làm bước 1–3 và kiểm tra phần cứng cơ bản. Nếu làm thêm được một nhánh, ưu tiên bộ nhận trạng thái mắt thay vì tăng độ phức tạp EEG ngay.

Đọc mục 2–4 để hiểu lựa chọn; mục 5–8 là quy trình thực hiện; mục 9 là phần cứng; mục 10 là lịch và điều kiện đi tiếp. Link tải và cách sử dụng từng bộ dữ liệu nằm trong [tài liệu dữ liệu bổ sung](14_du_lieu_bo_sung_va_kiem_ke_DMD.md).

## 2. Hai cách hiện tại thực sự khác nhau ở đâu?

**Mô hình** là bộ tính toán đã học từ dữ liệu. **Mạng nơ-ron** là một loại mô hình; cấu trúc mạng quy định nó đọc đầu vào như thế nào. Vì vậy đổi ảnh thành số đo mắt vừa đổi thông tin đầu vào, vừa có thể cần đổi cấu trúc mạng.

| Yếu tố | Hướng I: học từ ảnh | Hướng G: học từ số đo mắt |
|---|---|---|
| Mã chính | `models.py`, `prepare.py`, `train.py` | `sequence_features.py`, `sequence_train.py` |
| Đầu vào camera | 5 ảnh mặt, mỗi ảnh 32×32 điểm ảnh, rải trong 5 giây | 150 thời điểm trong 30 giây, lấy 5 lần/giây |
| Thông tin | Cường độ ảnh toàn mặt | Hai EAR, tức tỷ lệ mở mắt theo hình học, cộng hai kênh đánh dấu thiếu |
| Mạng | TinyCamera, tích chập trên ảnh (CNN) | TinySequence, tích chập trên chuỗi thời gian |
| Dữ liệu được chấm | 3.211 đoạn 5 giây | 486 đoạn 30 giây |
| Bản chỉ học nhãn | A | A_seq |
| Bản học thêm EEG | C | C_seq |
| Bộ EEG hướng dẫn | B, đặc trưng EEG 5 giây | B_seq, trung bình sáu bộ đặc trưng EEG 5 giây |
| Khâu trước mô hình | Cắt mặt bằng điểm mặt có sẵn trong DROZY | Tính số đo từ điểm mặt tự động có sẵn trong DROZY |

**EEG (electroencephalography)** là điện não đồ, tín hiệu điện đo qua điện cực ở da đầu. Trong dự án, EEG chỉ cung cấp gợi ý lúc học cho C/C_seq; lúc sử dụng hai bản này vẫn chỉ cần camera. B/B_seq là mô hình tham khảo dùng EEG, không phải cùng loại sản phẩm camera để so ngang chi phí triển khai.

KSS (Karolinska Sleepiness Scale) là mức người tham gia tự báo, từ 1 đến 9. Quy tắc hiện tại: 1–5 là thấp, 7–9 là cao, bỏ mức 6 khỏi bài toán hai nhóm. DROZY cung cấp KSS theo phiên: một đoạn 30 giây nhãn cao **không có nghĩa** mắt đóng suốt 30 giây đó.

Các số đã lưu, chỉ để mô tả hiện trạng:

| Bản đã chạy | Macro-F1, từ 0 đến 1 | Độ đúng cân bằng |
|---|---:|---:|
| A: ảnh, không EEG | 0,527 | 56,4% |
| C: ảnh, có EEG lúc học | 0,513 | 56,1% |
| A_seq: mắt, không EEG | 0,361 | 45,1% |
| C_seq: mắt, có EEG lúc học | 0,366 | 45,7% |
| Mắt + miệng, thử bổ sung không EEG | 0,468 | 54,7% |

Macro-F1 cân đối khả năng dự đoán đúng và tìm đủ ví dụ ở hai lớp; 0,527 không phải 52,7% ảnh đúng. **Độ đúng cân bằng** là trung bình tỷ lệ nhận đúng từng lớp; luôn đoán một lớp sẽ đạt 50% khi tập chấm có cả hai lớp. Các số trên là trung bình các lượt chia/khởi tạo trong báo cáo cũ, không phải kết quả mới của kế hoạch này.

Nguồn đã đối chiếu: [kết quả ảnh](../outputs/training/summary.json), [kết quả chuỗi](../outputs/sequence_extension/training/summary.json), [thử thêm miệng/đầu](../outputs/mouth_pose_review/ablation/summary.json), [cấu hình ảnh](../config.json), [cấu hình chuỗi](../sequence_config.json).

**Kết luận được phép rút ra:** EEG chưa cho lợi ích ổn định trong cách cài đặt hiện tại; miệng đáng thử tiếp nhưng tăng cả báo nhầm; góc đầu hiện chưa được xác nhận tốt. **Chưa được rút ra:** ảnh luôn tốt hơn hình học, EEG vô ích, hoặc điểm mặt là nguyên nhân duy nhất gây điểm thấp.

Kiểm định gần nhất thấy mắt trong DROZY chỉ rộng khoảng 9–10 điểm ảnh ở trung vị. Chênh tọa độ dưới một điểm ảnh vẫn làm EAR đổi đáng kể. Tuy vậy, manual chỉ thưa theo thời gian và chưa là tham chiếu được xác nhận độc lập; không thể thay vài điểm manual vào rồi coi đã sửa cả chuỗi. Xem [báo cáo kiểm định 12](12_kiem_dinh_landmark_manual_auto_20261027.md).

## 3. Những hướng khác đáng thử, và vì sao

Tài liệu nghiên cứu cung cấp cơ sở để chọn ứng viên, **không cung cấp một bảng xếp hạng có thể chuyển nguyên điểm sang dự án này**. Khác người, nhãn, camera và cách chia dữ liệu có thể thay đổi kết luận.

### 3.1. Hướng H — nhận dấu hiệu cụ thể rồi theo dõi theo thời gian: ưu tiên nhất

Luồng đề xuất: **ảnh camera → tìm mặt/vùng mắt → dự đoán trạng thái mắt và chất lượng ảnh → tổng hợp 30 giây → dự đoán KSS thấp/cao**. Chỉ thêm miệng sau khi nhận mắt hoạt động được.

Ví dụ: thay vì chỉ tính EAR = 0,19, bộ nhận ảnh mắt cho điểm mắt đóng 0,8 và dấu “ảnh nhìn rõ”. Bộ theo dõi thời gian nhìn xem điểm này tăng trong bao lâu, có nhiều lần đóng kéo dài không, và có bao nhiêu thời gian bị che. Điểm 0,8 chưa được coi là xác suất đúng 80% nếu chưa kiểm tra độ phù hợp giữa điểm và tần suất đúng.

Lý do thử: EAR phụ thuộc vị trí các điểm rất nhỏ; học trực tiếp ảnh mắt có thể khai thác hình ảnh bờ mi mà công thức tỷ lệ bỏ mất. Ngược lại, ảnh quá mờ hoặc mắt chỉ vài điểm ảnh vẫn thiếu thông tin; phóng lớn không tạo ra chi tiết thật.

**Kế hoạch cụ thể:**

1. Học một CNN nhỏ phân biệt mắt mở/đóng trên **MRL Eye**, có ảnh hồng ngoại và nhãn mắt. Tiền huấn luyện (pretraining) nghĩa là học công việc này trước khi học bài toán KSS của mình.
2. Dùng DMD kiểm tra trạng thái chuyển tiếp, chớp mắt và miệng; giữ `opening`, `closing`, `undefined` riêng khi chưa chốt cách ánh xạ. Không mặc định cả ba là nhắm mắt.
3. Khóa bộ nhận mắt trong thử đầu; dùng đầu ra trên DROZY để tạo chuỗi. **Khóa** nghĩa là không cập nhật trọng số bộ nhận mắt khi học bộ KSS, giúp giảm số thứ phải học bằng 14 người.
4. Thử bộ tổng hợp đơn giản trước: trung bình điểm mắt đóng, tỷ lệ thời gian ảnh hợp lệ, các độ dài đoạn mắt đóng, rồi **hồi quy logistic** — bộ phân loại học trọng số cho các con số này.
5. Nếu chuỗi có ích nhưng tổng hợp đơn giản chưa đủ, thử **TCN (Temporal Convolutional Network)**, mạng tích chập theo thời gian, để học kiểu biến đổi. Chỉ đọc dữ liệu đã xảy ra tại lúc phát dự đoán.
6. Thêm bộ nhận miệng và dấu che khuất; đối chiếu với bản mắt trên đúng các đoạn cũ. Miệng mở một ảnh chưa đủ kết luận ngáp, nên nhận ngáp cần diễn biến nhiều ảnh hoặc nhãn khoảng sự kiện.

MRL Eye hỗ trợ tác vụ mắt, DMD hỗ trợ hành vi; đây là lý do chọn dữ liệu chứ chưa là chứng cứ H sẽ thắng. Cơ sở: [MRL Eye](https://mrl.cs.vsb.cz/eyedataset.html), [DMD chính thức](https://dmd.vicomtech.org/), [nghiên cứu TCN](https://arxiv.org/abs/1803.01271).

**Điều kiện đi tiếp:** bộ nhận mắt phải hoạt động trên người và ảnh hồng ngoại ngoài phần nó đã học; phải có bảng lỗi theo kính, góc mặt và che khuất. Nếu chỉ tốt trên MRL nhưng kém trên DROZY/camera thật, sửa vùng cắt và bổ sung ảnh mục tiêu trước khi thêm mạng KSS lớn.

### 3.2. Ảnh từng thời điểm + mạng thời gian: nâng cấp hướng I

TinyCamera hiện xếp 5 ảnh thành 5 kênh; nó chưa phải mạng video học diễn biến dài một cách đầy đủ. Đề xuất **một CNN dùng chung cho từng ảnh → một vector ngắn mỗi thời điểm → mạng thời gian**. Vector là một dãy số, ví dụ 16 số mô tả ảnh ở thời điểm đó.

Thử CNN nhỏ tự học trước; sau đó mới đối chứng với một bộ mã hóa ảnh đã học trước như MobileNetV3-Small. **Bộ mã hóa (encoder)** là phần biến ảnh thành dãy số. MobileNetV3 có cơ sở thiết kế tiết kiệm tính toán trên CPU di động, nhưng tốc độ trên điện thoại không chứng minh tốc độ trên P4. [Bài gốc MobileNetV3](https://arxiv.org/abs/1905.02244).

Giữ ảnh mặt 64×64 làm cấu hình khởi đầu mới, đối chiếu 32×32 riêng sau đó; không đổi kích thước, cửa sổ, dữ liệu ngoài và EEG cùng một lần. Nếu ảnh toàn mặt tốt nhưng vùng mắt yếu, cần kiểm tra mô hình có dựa vào nền, độ sáng hay điều kiện ghi hay không.

### 3.3. Kết hợp ảnh và số đo: chỉ làm sau khi từng phần có ích

Ghép vector ảnh với số đo mắt/miệng và dấu thiếu vào cùng bộ thời gian. Ảnh giữ thông tin phong phú, số đo bổ sung cấu trúc dễ giải thích. Đối chứng bắt buộc gồm ảnh riêng, số đo riêng và kết hợp, trên cùng dữ liệu và ngân sách chọn cấu hình.

Đây là giả thuyết thiết kế của kế hoạch, chưa phải kết quả của dự án. Nếu kết hợp chỉ tăng điểm rất ít mà tăng nhiều thời gian/bộ nhớ, ưu tiên cách đơn giản hơn.

### 3.4. Cải thiện EEG và truyền kiến thức: giữ làm nhánh có điều kiện

Truyền kiến thức (knowledge distillation) là cho mô hình camera học thêm từ đầu ra của mô hình khác. Có cơ sở nghiên cứu cho việc học từ thông tin chỉ có lúc huấn luyện. SACD đã nghiên cứu EEG → video hồng ngoại cho **phân loại giai đoạn ngủ**, khác bài toán KSS của bạn. [Generalized distillation](https://arxiv.org/abs/1511.03643), [SACD](https://arxiv.org/abs/2208.05814).

Đề xuất giữ EEG đặc trưng năng lượng + logistic làm mốc; chỉ thử **EEGNet**, một mạng gọn dành cho tín hiệu EEG, khi dữ liệu/kênh/nhãn đã thống nhất và có nguồn bổ sung phù hợp. Bài EEGNet không chứng minh mạng đó sẽ thắng trên DROZY. [EEGNet](https://arxiv.org/abs/1611.08024).

EEG có thể lớn hơn mô hình camera vì nó chạy trên máy tính lúc học. Nhưng một thầy có điểm cao trên dữ liệu khác vẫn có thể hướng dẫn sai trên DROZY. Phải đo trên bài toán và người chưa học của DROZY trước khi cho nó hướng dẫn camera.

### 3.5. Những việc chưa nên ưu tiên

Chưa bắt đầu bằng Transformer video lớn, mạng video 3D lớn hoặc sinh dữ liệu EEG giả để ghép với video người khác. Chúng tăng chi phí và số giả định khi nút thắt nhãn, đầu vào và phép đo còn chưa giải quyết. Một mô hình lớn trên máy tính có thể dùng làm đối chứng về năng lực sau này, nhưng không được gọi là mô hình đã phù hợp P4.

Không lấy ngưỡng EAR hoặc PERCLOS phổ biến trên mạng làm chân lý. **PERCLOS** thường đo tỷ lệ thời gian mắt đóng ít nhất khoảng 80%; định nghĩa và cách loại chớp mắt phải được ghi rõ. Bộ phân loại mở/đóng mắt không tự đo đúng mức che 80%. Nếu chưa kiểm định, gọi đại lượng của mình là “tỷ lệ thời gian được dự đoán mắt đóng”, không tự đặt tên PERCLOS chuẩn. [Tài liệu NHTSA](https://www.nhtsa.gov/document/drowsy-driver-warning-system-heavy-vehicle-drivers).

## 4. Chốt đúng bài toán trước khi viết thêm mô hình

| Câu hỏi | Nhãn cần có | Hiện có thể kết luận đến đâu? |
|---|---|---|
| Người có tự báo KSS cao không? | KSS theo thời điểm/phiên được mô tả rõ | DROZY hỗ trợ phân loại theo nhãn phiên |
| Mắt có đóng, người có ngáp không? | Nhãn ảnh hoặc khoảng hành vi | DMD/MRL hỗ trợ từng phần; không phải KSS |
| Có một đợt ngủ gật lúc nào? | Nhãn sự kiện có thời điểm và quy tắc xác nhận | Chưa có đủ tham chiếu để đánh giá đầy đủ |
| Có sắp buồn ngủ trong 30 giây tới không? | Trạng thái tương lai có mốc thời gian | Nhãn phiên hiện tại không đủ để chứng minh dự báo sớm |

**Mục tiêu nghiên cứu chính đề xuất:** đánh giá camera trên người chưa học cho nhãn KSS thấp/cao của DROZY. **Mục tiêu kỹ thuật song song:** nhận mắt/miệng trên ảnh mục tiêu và chạy cả đường xử lý trên P4. Chỉ nâng tuyên bố sang cảnh báo sự kiện khi có nhãn sự kiện tương ứng.

## 5. Quy tắc chung để so sánh công bằng

### 5.1. Chia người trước, rồi mới tạo đoạn và học

**Train** là nhóm người cho mô hình học. **Validation** là nhóm người dùng chọn cấu hình/ngưỡng. **Test** là nhóm người dùng chấm sau khi chọn xong. Một người có nhiều phiên, nhiều camera, nhiều đoạn vẫn chỉ thuộc một nhóm trong một lượt đánh giá.

Không chia ngẫu nhiên từng ảnh: nếu một ảnh của người 1 vào train và ảnh gần đó vào test, mô hình có thể nhận lại người/điều kiện thay vì tổng quát hóa. Tăng số đoạn chồng nhau không làm 14 người thành nhiều người độc lập hơn.

Dữ liệu DROZY đã được xem điểm nhiều lần. **Mọi thử tiếp trên 14 người phải ghi là nghiên cứu phát triển/thăm dò**, kể cả chia lại hay dùng đánh giá lồng nhau. Chia lại không làm bộ dữ liệu trở thành bộ kiểm tra hoàn toàn mới.

Quy trình đề xuất cho nghiên cứu thăm dò:

1. Giữ ba danh sách người test ngoài từ [splits cũ](../outputs/training/splits.json) để dễ đối chiếu lịch sử. Không sao chép chỉ số hàng vì danh sách đoạn mới khác.
2. Trong mỗi phần người còn lại, tạo ba lượt train/validation theo người. Một lượt chia gọi là **fold**. Chọn cấu hình bằng trung bình ba lượt bên trong, không dùng điểm test ngoài để chỉnh riêng lượt đó.
3. Kiểm tra từng nhóm có đủ hai lớp sau lọc. Nếu một lượt trong thiếu lớp, điều chỉnh số lượt/quy tắc chia dựa trên nhãn và số người, ghi lại trước huấn luyện; không tìm lượt cho điểm đẹp.
4. Chốt cấu hình bằng các lượt bên trong. Lấy trung vị số epoch tốt nhất làm số vòng học lại; chọn ngưỡng từ các dự đoán validation bên trong được ghép lại, mỗi người chỉ được dự đoán bởi mô hình chưa học họ. Học lại trên toàn bộ nhóm phát triển ngoài, rồi mới chấm người test ngoài. Áp cùng quy tắc cho mọi ứng viên; việc học lại có thể đổi thang điểm, nên phải báo chất lượng ngưỡng thực tế khi chấm, không sửa bằng nhãn test.
5. Kết quả cuối đáng tin hơn cần **người mới chưa dùng chọn thiết kế**, ưu tiên quay bằng OV5647 NoIR. Không đưa dữ liệu những người đó vào tiền huấn luyện, kể cả không nhãn.

Đánh giá lồng nhau trên dữ liệu ít người vẫn có bất định lớn. Bài [Varoquaux](https://arxiv.org/abs/1706.07581) giải thích hạn chế này; không dùng con số minh họa của bài để tuyên bố một cỡ mẫu cụ thể là đủ cho dự án.

### 5.2. Tạo một “đề thi chung” theo thời gian

Lưu `master_windows` với nguồn, người, phiên, thời điểm đầu/cuối, nhãn gốc, ảnh thật được chọn, trạng thái EEG và lý do thiếu. **Dấu thời gian (timestamp)** là thời điểm của ảnh/tín hiệu, không thay bằng số khung chia cho tốc độ danh nghĩa nếu video có mất ảnh.

Đề xuất chấm tại các mốc cách nhau 30 giây, từ khi đủ dữ liệu. Ví dụ tại t = 60 giây:

| Cấu hình | Lịch sử được phép nhìn | Nhịp lấy mẫu | Số thời điểm yêu cầu |
|---|---|---:|---:|
| Ngắn | [55,60) giây | 5 lần/giây | 25 |
| Dài | [30,60) giây | 5 lần/giây | 150 |

Cả hai dự đoán cùng nhãn tại mốc chấm. Hướng ảnh và hướng hình học trong cùng một hàng phải lấy từ **cùng chỉ số khung hình gốc**, không chỉ cùng tên phiên. Chọn ảnh ở quá khứ/hiện tại, không lấy ảnh sau mốc dự đoán; không làm trơn bằng dữ liệu tương lai. Khoảng [a,b) bao gồm a, không bao gồm b.

Đây là so sánh 5 giây với 30 giây tại cùng thời điểm, không so 3.211 đoạn với 486 đoạn rồi kết luận về cấu trúc mạng. Cần báo số đoạn còn lại thực tế; **không hứa vẫn giữ đúng 486** sau các kiểm tra chung mới.

Tách ba tập mục đích:

- **Tập camera:** nhãn/video hợp lệ, không bắt buộc EEG. Dùng chọn hệ thống camera.
- **Tập ghép camera–EEG:** tập con có tín hiệu EEG đồng bộ thật. Dùng so có/không có hướng dẫn EEG; bản không EEG cũng chỉ học/chấm cùng tập con trong phép thử này.
- **Tập giao hợp lệ giữa các cách xử lý:** dùng so chất lượng dự đoán trên đoạn mà mọi cách đều có đầu vào. Đồng thời phải báo kết quả trên toàn bộ tập camera và tỷ lệ bỏ dự đoán của từng cách, vì chỉ lấy tập giao có thể bỏ mất những ca khó của một hướng.

Không ghi mất mặt thành “không buồn ngủ”. Trạng thái thiếu đầu vào phải là “chưa đủ dữ liệu”; báo riêng bao nhiêu thời gian hệ thống không trả lời.

### 5.3. Cái gì phải giống, cái gì được khác?

| Phải cố định trong một cặp so sánh | Lý do |
|---|---|
| Người, phiên, đoạn, nhãn, mốc chấm | Tránh một cách được làm bài dễ hơn |
| Lịch sử và nhịp lấy mẫu khi so cách biểu diễn | Tránh lợi thế do nhìn lâu/nhiều ảnh hơn |
| Ảnh gốc, vùng mặt chung và quy tắc tiền xử lý | Tránh nhầm lợi ích mạng với lợi ích cắt ảnh |
| Dữ liệu ngoài và quyền truy cập nhãn ngoài | Tránh một cách đã học thêm nhưng cách kia chưa được học |
| Cách cân bằng lớp, chỉ số chọn và số cấu hình được thử | Tránh ưu ái cách được chỉnh nhiều hơn |
| Quy tắc chọn ngưỡng và xử lý thiếu | Tránh “tăng điểm” bằng đổi cách ra quyết định |

**Không cần ép mạng ảnh và mạng chuỗi giống hệt nhau.** Chúng nhận đầu vào khác bản chất. Có thể dùng cùng bộ thời gian sau khi chuyển đầu vào thành vector, nhưng phần biến ảnh thành vector khác phần đưa EAR vào. Phải ghi rõ đây là so cách biểu diễn + phần xử lý tương ứng, không khẳng định đã tách sạch mọi ảnh hưởng kiến trúc.

Hai góc so sánh đều cần: **kiểm soát nghiên cứu** giữ nhiều yếu tố chung nhất; **lựa chọn hệ thống** cho mỗi hướng dùng cấu hình tốt nhất trong cùng ngân sách và đo toàn bộ chi phí P4. Không đánh giá chi phí chỉ bằng số tham số mạng cuối: tìm 68 điểm mặt có thể đắt hơn chính TinySequence.

Trong thử cũ dùng điểm mặt DROZY; báo riêng “đầu vào điểm có sẵn”. Khi thử triển khai, chạy bộ tìm mặt/điểm thực trên cùng video và học/chấm lại với đầu ra của nó. PFLD — mạng định vị điểm mặt — hiện chưa được đo như một bộ chạy thật của hệ thống này.

## 6. Các kịch bản thử theo thứ tự

**Chỉ chuyển sang nhóm sau khi nhóm trước cho đầu vào và phép đo đáng tin. Không chạy toàn bộ mọi tổ hợp ngay.**

| Mã | Câu hỏi | Các bản so sánh | Giữ chung | Điều rút ra được |
|---|---|---|---|---|
| E0 | Khi chấm chung thì kết quả lịch sử ra sao? | Trung bình 6 điểm ảnh 5 giây trong một đoạn 30 giây so với chuỗi 30 giây | Người/mốc/đoạn giao hợp lệ | Mốc đối chiếu lịch sử; chưa tách được kiến trúc và cách học |
| E1 | Ảnh hay EAR, với cùng lịch sử? | I5, G5, I30, G30 | 5 lần/giây, cùng đoạn, không EEG, chưa dữ liệu ngoài mới | Tách ảnh hưởng thời lượng khỏi hướng biểu diễn |
| E2 | Hình học cần mạng phức tạp không? | Thống kê EAR + logistic so với EAR + mạng thời gian | Cùng cửa sổ dài, đầu vào và nhóm người | Có cần học diễn biến phức tạp không |
| E3 | Thông tin miệng/đầu giúp gì? | Mắt; mắt+miệng; mắt+đầu; mắt+miệng+đầu | Bộ thời gian, cửa sổ, danh sách chấm, không EEG | Giá trị từng nhóm số đo trong chất lượng đo hiện có |
| E4 | Nhận ảnh mắt trực tiếp có tốt hơn EAR? | G30 so với bộ mã hóa ảnh mắt học KSS từ đầu; rồi so bộ ảnh mắt có/không học trước MRL | Cùng người/mốc/cửa sổ; cùng kiến trúc cho cặp học trước | Tách đổi cách biểu diễn khỏi lợi ích học trước |
| E5 | Dữ liệu ngoài có giúp không? | Từng ứng viên học từ đầu / học MRL / MRL+DMD | Cùng cấu trúc cho từng cặp, cùng phần DROZY | Lợi ích dữ liệu và học trước đối với từng hướng |
| E6 | EEG có đóng góp thật không? | Không EEG / gợi ý EEG thật / đối chứng làm mềm nhãn | Cùng mạng camera, trọng số ban đầu, dữ liệu camera, teacher | Lợi ích tăng thêm do thông tin EEG |
| E7 | Có chạy được cả hệ thống không? | Bản máy tính / bản số nguyên 8-bit / chạy bo | Cùng đầu vào và mô hình đã khóa | Mức giảm chất lượng, thời gian, bộ nhớ và độ phủ |
| E8 | Có dùng được cho người/camera mới không? | Tối đa 2 ứng viên đã khóa | Người mới, cùng mốc chấm, không chỉnh sau xem điểm | Bằng chứng bước đầu về khả năng dùng ngoài DROZY |

### E0: làm nhanh để nối kết quả cũ, không dùng quyết định cuối

Với đoạn [30,60), ghép sáu dự đoán ảnh ở [30,35), …, [55,60), lấy trung bình điểm; chọn ngưỡng riêng cho cách gộp này bằng validation. So với dự đoán chuỗi đúng [30,60). Chỉ dùng checkpoint và dự đoán đúng lượt người ngoài nhóm học. Không lấy ngưỡng cũ của đoạn 5 giây mặc định áp vào trung bình 30 giây.

Cách này giúp biết chênh cũ có giảm khi thống nhất đơn vị chấm không. Nó **không tương đương** huấn luyện một mạng nhìn chung 30 giây, và hai mạng cũ vẫn đã học trên tập đầu vào khác nhau.

### E1–E3: so hai hướng cũ có kiểm soát

I5/I30 dùng CNN nhỏ xử lý từng ảnh mặt 64×64 rồi đưa vector vào bộ thời gian. G5/G30 dùng EAR hai mắt và dấu thiếu, đưa qua lớp chuyển đổi nhỏ vào bộ thời gian cùng thiết kế. Chọn bộ thời gian hai lớp tích chập gọn làm khởi điểm; nếu dùng tích chập với khoảng cách giãn giữa các mẫu, phải kiểm tra khả năng xuất/chạy trên P4 trước khi tăng độ dài.

Lưu ý: I5 mới không phải TinyCamera cũ. Đặt tên và kết quả mới riêng; E0 giữ vai trò nối với lịch sử. Khi so I5 với I30, chỉ đổi số thời điểm trong lịch sử, giữ bộ mã hóa và thiết kế bộ thời gian. Khi so G5 với G30 cũng làm tương tự.

Mốc logistic dùng các số thống kê trên train: trung bình, độ phân tán, các mức thấp/cao của EAR và tỷ lệ thiếu. Chưa gọi là đo chớp mắt chính xác ở 5 lần/giây. Nếu logistic tương đương mạng thì chọn logistic cho bước đầu vì dễ kiểm tra lỗi.

E3 chỉ thêm miệng khi kiểm tra một tập ảnh/đoạn có nhãn người xem; thêm đầu khi ước lượng đầu được kiểm tra phù hợp. “Góc quay không vượt giới hạn” chưa chứng minh góc thật đúng. Khi thêm kênh làm tăng số tham số, báo rõ; có thể thêm đối chứng tăng độ rộng mạng chỉ-mắt để xem lợi ích có đơn thuần do tăng khả năng học không.

### E4–E5: thử hướng mới mà không nhầm lợi ích dữ liệu

Bản ảnh mắt học từ đầu trong E4 là bộ mã hóa ảnh mắt + bộ thời gian học KSS trực tiếp; đầu ra giữa mạng **không được gọi là xác suất mắt đóng**, vì chưa học nhãn mắt. Khi so có/không tiền huấn luyện MRL, dùng cùng kiến trúc và cùng chính sách học tiếp trên DROZY. Bản H dùng bộ nhận mắt đã khóa + thống kê/logistic là một đối chứng hệ thống riêng, không gộp với cặp trên để quy toàn bộ lợi ích cho MRL. Nếu muốn huấn luyện bộ mắt chỉ bằng DROZY, phải tạo nhãn mắt riêng trên người train; KSS không thay được nhãn đó.

Nếu H học MRL còn G không học gì từ nguồn ngoài, kết quả cho biết **gói phương pháp + dữ liệu nào tốt hơn**, không chứng minh ảnh mắt tốt hơn EAR một cách thuần túy. Vì vậy cần các cặp trong E4–E5.

Một đối chứng hữu ích cho G: dùng cùng tập ảnh mắt ngoài để học ánh xạ EAR → trạng thái mắt thay vì ngưỡng cố định; cùng người/tập ngoài và cùng quyền dùng nhãn. Tuy nhiên hai cách vẫn khai thác dữ liệu khác nhau; không gọi là hoàn toàn đồng nhất.

Khi E5 có lợi, cho cả bản camera không EEG và có EEG của **cùng ứng viên** bắt đầu từ cùng trọng số học trước. Không để một bản dùng MRL+DMD còn bản còn lại học từ đầu rồi quy chênh lệch cho EEG.

Sau khi chốt ứng viên, thử nhịp 5 so với 15 lần/giây bằng cùng camera và cùng mốc chấm; cả hai hướng phải được hưởng thay đổi này. 5 lần/giây cách nhau 200 mili giây, dễ bỏ qua sự kiện ngắn. 15 lần/giây cách nhau khoảng 67 mili giây, vẫn phải kiểm tra sai số thời lượng trên video có nhãn; không mặc định là đủ cho mọi chớp mắt. Ghi video gốc ở nhịp thật ổn định, giảm mẫu khi phân tích; không tạo thêm khung giả để tuyên bố có thêm thông tin.

### E6: thiết kế riêng để kiểm tra lợi ích EEG

Trong một phép so sánh, teacher là bộ EEG chung cho tất cả bản camera liên quan, dùng đúng khoảng thời gian đang xét và cùng nhóm người. Không cho hướng I dùng EEG 5 giây trong khi G dùng EEG 30 giây rồi coi là cùng điều kiện.

Tạo gợi ý **ngoài nhóm học (out-of-fold)**: gợi ý cho người A phải do teacher chưa học người A tạo ra. Chọn cấu hình teacher trong phần người được phép học, không dùng nhãn người đang được giữ ngoài để tùy chỉnh teacher riêng cho họ. Teacher không học EEG/nhãn của test ngoài.

So tối thiểu ba bản camera:

| Bản | Mục tiêu học | Ý nghĩa |
|---|---|---|
| C0 | Nhãn KSS gốc | Mốc không EEG |
| C1 | Trộn KSS với điểm EEG ngoài nhóm học | Kiểm tra lời gợi ý EEG |
| C2 | Trộn KSS với giá trị trung tính 0,5, cùng hệ số như C1 | Kiểm tra việc làm nhãn bớt cứng có giải thích lợi ích không |

Ví dụ với nhãn cao = 1 và hệ số 0,3: teacher cho 0,6 thì mục tiêu C1 = 0,7×1 + 0,3×0,6 = 0,88; C2 = 0,85. C0 dùng 1. Có thể thêm đối chứng tráo gợi ý theo khối người/phiên trong train, nhưng phải mô tả quy tắc, không xem các cửa sổ tương quan là mẫu độc lập.

**Loss** là hàm phạt khi dự đoán lệch mục tiêu; giữ cách tính/trọng số lớp như nhau cho các bản trên. Cặp C0/C1 dùng cùng mạng, trọng số ban đầu, thứ tự dữ liệu và phép biến đổi ảnh ngẫu nhiên. **Seed** là số điều khiển các lựa chọn ngẫu nhiên để chạy lại; dùng cùng seed giúp ghép cặp, không tạo người mới.

Hệ số thử ban đầu: 0; 0,1; 0,3, chọn trong validation. Nếu 0 được chọn, kết luận là chưa có lợi ích EEG theo thiết kế này. Ghi riêng chi phí thử hệ số; không tuyên bố bằng ngân sách nếu C1 được chỉnh nhiều hơn C0 mà không công khai.

Nếu C1 không hơn C0/C2 ổn định, giữ camera không EEG cho triển khai và hoãn nhánh distillation. Teacher chưa mạnh không phải chứng minh distillation không bao giờ giúp; đây là quy tắc ưu tiên công sức cho đợt này.

## 7. Ngân sách huấn luyện và cách tránh thử quá nhiều

Đây là cấu hình khởi đầu đề xuất, có thể sửa **trước khi chấm ngoài**, không phải thông số tối ưu đã biết:

| Nội dung | Đề xuất |
|---|---|
| Sàng lọc E1 | 4 cấu hình mô hình I5/G5/I30/G30; không thêm EEG hoặc dữ liệu ngoài |
| Số cấu hình tinh chỉnh mỗi ứng viên | 4: hai mức tốc độ học 0,001/0,0003 × hai độ rộng bộ thời gian 8/16 |
| Tốc độ học | Độ lớn mỗi lần cập nhật trọng số; không phải tốc độ xử lý ảnh |
| Vòng học tối đa | 30 epoch; một epoch là một lượt qua tập học |
| Dừng sớm | Dừng khi chỉ số validation không cải thiện 5 epoch liên tiếp; lưu bản tốt nhất |
| Ngẫu nhiên | Chọn cấu hình bằng seed 11; đánh giá cấu hình đã chọn bằng 11, 29, 47; giữ cả ba, không chọn seed đẹp nhất |
| Bộ thống kê/logistic | Chỉ thử độ điều chuẩn 0,1 / 1 / 10; ghi ngân sách riêng vì không có cùng vòng học với mạng |
| Dữ liệu mỗi lần cập nhật | Cùng danh sách đoạn; dùng cách tích lũy cập nhật nếu mô hình ảnh không chứa được cùng số đoạn trong RAM |
| Trọng số cân bằng lớp | Tính từ train; không từ toàn bộ dữ liệu |
| Điểm chốt cấu hình | Độ đúng cân bằng trên validation; hòa thì Macro-F1; tiếp tục hòa thì chọn bản nhỏ hơn |

Với 4 ứng viên E1 × 4 cấu hình × 3 lượt validation trong × 3 lượt ngoài = **144 lượt huấn luyện lựa chọn** ở một seed. Cộng 4 × 3 × 3 = **36 lượt học lại** để chấm ba seed là khoảng **180 lượt**, chưa kể các nhánh sau. Đây là số lượt, **không phải số giờ**; cần chạy thử một lượt ít dữ liệu để đo thời gian trước khi cam kết ngân sách máy.

Nếu quá tốn, chạy sàng lọc bằng một cấu hình cố định cho bốn ứng viên, chỉ mở tìm kiếm bốn cấu hình cho hai ứng viên chọn bằng validation. Ghi rõ đã thay đổi ngân sách; không giả vờ kết quả đó là toàn bộ thiết kế 180 lượt. Hai hướng phải được cùng cơ hội trong bước sàng lọc.

Chuẩn hóa — đưa số về thang phù hợp — chỉ học trung bình/độ lệch từ train. Các bước chọn kênh EEG, lọc ngoại lệ, cân bằng lớp, chọn ngưỡng mắt và chuyển sang 8-bit cũng không được học bằng dữ liệu test. Tăng cường dữ liệu nghĩa là biến đổi ảnh để học, như đổi độ sáng; chỉ dùng ở train, và không dùng phép lật ảnh mà quên đổi ý nghĩa trái/phải của điểm mặt.

## 8. Chấm bằng gì và quyết định chọn thế nào?

### 8.1. Báo một bộ số chung, không chỉ một phần trăm

| Chỉ số | Cách đọc bằng ví dụ |
|---|---|
| Độ đúng cân bằng — chỉ số chính | Nhận đúng 80% thấp và 60% cao → trung bình 70% |
| Macro-F1 — chỉ số phụ | Tổng hợp cân đối hai lớp, thang 0–1; không phải độ chính xác phần trăm |
| Recall lớp cao | Trong 100 đoạn nhãn cao, tìm ra 75 → 75% |
| Tỷ lệ báo cao nhầm | Trong 100 đoạn nhãn thấp, báo cao 10 → 10%; chưa phải 10 lần báo/giờ |
| Độ phủ | Trong 100 đoạn cần dự đoán, trả lời 92 → 92%; 8 đoạn còn lại phải báo thiếu riêng |
| Tốc độ/bộ nhớ | Thời gian từ ảnh đến kết quả, RAM cao nhất, dung lượng mô hình trên đúng bo |

Chấm chính trên cùng danh sách đoạn và ghép cặp dự đoán giữa các bản. Báo cả điểm gộp theo đoạn và bảng từng người. Thêm trung bình theo người cho từng lớp: người chỉ có lớp thấp chỉ đóng góp tỷ lệ đúng thấp, người chỉ có lớp cao chỉ đóng góp tỷ lệ đúng cao. Không tự điền tỷ lệ lớp không có bằng 0 rồi gọi là chất lượng người đó.

Chọn ngưỡng phân loại trên validation với cùng lưới 0,1–0,9, bước 0,05 cho các ứng viên mới. Sau đó khóa ngưỡng trên test. Không bắt mọi mô hình dùng cùng ngưỡng 0,5 vì thang điểm có thể khác; **công bằng là cùng quy tắc chọn**, không nhất thiết cùng giá trị số.

Báo thêm một cách vận hành đề xuất: chọn ngưỡng đạt tỷ lệ báo cao nhầm không quá 10% trên validation, trong các ngưỡng đạt thì lấy recall cao tốt nhất. 10% là mức thử nghiên cứu, không phải tiêu chuẩn an toàn; không đạt thì ghi “không có cấu hình đáp ứng”. Trên test báo tỷ lệ thực, không chỉnh ngưỡng để ép về 10%.

### 8.2. Thể hiện độ không chắc chắn

Giữ tất cả các phiên/đoạn của một người thành một cụm. Có thể dùng **bootstrap theo người**: lấy lại mẫu các người có hoàn lại nhiều lần, luôn giữ cặp dự đoán hai cách, rồi tính chênh lệch điểm. Đề xuất 2.000 lần và khoảng 95%, ghi cách xử lý lần lấy mẫu thiếu một lớp; không bỏ âm thầm.

Với 14 người, khoảng này chỉ hỗ trợ mô tả thăm dò, không khắc phục việc đã xem dữ liệu nhiều lần hay phụ thuộc giữa các lượt huấn luyện. Độ lệch giữa ba seed chỉ nói độ nhạy do khởi tạo, không thay khoảng bất định khi gặp người mới. Không gọi ba fold × ba seed là chín tập người kiểm tra độc lập.

### 8.3. Quy tắc lựa chọn thực dụng

Đề xuất trước khi chạy: coi tăng **3 điểm phần trăm độ đúng cân bằng** là mức đáng xem xét nâng độ phức tạp; ví dụ 60% lên 63%. Đây là ngưỡng lợi ích do dự án đặt, không phải quy luật thống kê. Luôn xem kèm recall, báo nhầm và độ phủ.

- Nếu cách mới tăng không rõ, dao động nhiều hoặc khoảng chênh lệch chứa cả tăng/giảm: ghi chưa phân biệt được; chọn cách đơn giản hơn cho nguyên mẫu, giữ nhánh còn lại nghiên cứu.
- Nếu cách mới tăng ổn định nhưng không chạy được P4: giữ làm mô hình tham khảo trên máy tính, thu nhỏ/truyền kiến thức rồi đo lại; chưa chọn nó làm bản triển khai.
- Nếu mọi cách quanh mốc 50% cân bằng: quay về chất lượng nhãn/ảnh, mức mất thông tin và dữ liệu người mới; không mặc định cứ tăng số tầng là giải được.
- Nếu một cách đạt điểm tốt bằng cách bỏ nhiều đoạn khó: chưa coi là thắng khi chưa xem độ phủ và lỗi trên toàn luồng.

Một đợt cảnh báo là một sự kiện liên tục, khác một cửa sổ nhãn cao. Muốn báo “báo nhầm/giờ” hay “phát hiện chậm bao nhiêu giây”, phải có video liên tục, nhãn sự kiện phù hợp và quy tắc gộp cảnh báo/giãn cách cố định. Không suy chúng từ KSS theo phiên của DROZY.

## 9. Có nên nghĩ đến ESP32-P4 và OV5647 NoIR ngay không?

**Có. Dùng phần cứng làm ràng buộc thiết kế từ đầu, đồng thời cho phép nghiên cứu mô hình trên máy tính.** Tránh dành nhiều tuần cho đầu vào không thể thu hoặc phép tính chưa có đường chạy trên bo. Cũng không ép mạng nhỏ nhất ngay đến mức không biết camera có đủ thông tin hay không.

Phân biệt ba việc:

| Việc | Làm ở đâu | Cần kiểm tra khi nào? |
|---|---|---|
| Huấn luyện camera và teacher EEG | Máy tính; teacher không phải chạy P4 | Trong nghiên cứu mô hình |
| Thu ảnh, tìm mặt, đo mắt, tạo dự đoán | Camera + P4 nếu đó là sản phẩm mục tiêu | Chạy thử cơ bản ngay, đo đầy đủ với ứng viên |
| Thu nhỏ/lượng tử hóa và tối ưu tốc độ | Máy tính chuyển đổi, bo đo thực | Sau khi có mốc chất lượng, trước chốt ứng viên |

### 9.1. Những gì tài liệu chính thức xác nhận, và chưa xác nhận

Espressif có driver OV5647 trong `esp_cam_sensor`, và P4 có đường thu ảnh MIPI-CSI — giao tiếp truyền ảnh từ cảm biến — cùng xử lý ảnh ISP. Điều này cho thấy có đường triển khai phần mềm, **không xác nhận module cụ thể của bạn cắm vào bo bất kỳ là chạy**. Cần đúng chân cáp, nguồn, xung, cấu hình cảm biến và phiên bản phần mềm. [Danh sách cảm biến](https://github.com/espressif/esp-video-components/blob/master/esp_cam_sensor/README.md), [driver camera P4](https://docs.espressif.com/projects/esp-idf/en/stable/esp32p4/api-reference/peripherals/camera_driver.html).

NoIR là không có bộ lọc chặn hồng ngoại; camera nhận cả ánh sáng nhìn thấy lẫn hồng ngoại. Nó không phải camera nhiệt, và trong tối vẫn cần nguồn sáng phù hợp. Ảnh ban ngày có thể khác ảnh hồng ngoại chủ động ban đêm. Đổi RGB sang xám không làm phổ ánh sáng thành IR. [Giải thích camera NoIR của Raspberry Pi](https://www.raspberrypi.com/documentation/accessories/camera.html).

ESP-DL là thư viện chạy mô hình của Espressif; bảng toán tử có giới hạn theo kiểu phép tính và độ chính xác. Kiểm tra mô hình xuất thực tế, không suy rằng “CNN nhỏ” chắc chắn chuyển đổi được. **INT8** là biểu diễn số nguyên 8-bit để giảm chi phí lưu/tính; cần đo mức giảm chất lượng. [Bảng toán tử ESP-DL](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md).

Báo cáo phần cứng có sẵn ngày 26/10 chưa xác nhận bo và chưa đo tốc độ. Lượt nghiên cứu này không đo lại bo; không đưa con số mili giây hay RAM đã đạt.

### 9.2. Việc cần làm ngay với camera, trước thu dữ liệu lớn

Xác nhận model bo, RAM ngoài thực có, module camera, cáp, ống kính, khoảng cách tới mặt và cách chiếu sáng. Ghi thử cùng người ở sáng/mờ, có/không kính và quay đầu. Ghi video cùng dấu thời gian, số ảnh mất, vùng mắt có bao nhiêu điểm ảnh thực, hiện tượng nhòe và phản xạ kính.

Không chỉ hỏi “video có 1.280×720 không”; cần hỏi mắt trên ảnh ấy có đủ rõ không. Ví dụ hai video cùng độ phân giải nhưng một người ngồi xa gấp đôi có thể cho vùng mắt nhỏ hơn nhiều. Thử vùng cắt mắt 32×64 hay mặt 64×64 là cấu hình đầu vào mô hình; nó không bảo đảm ảnh gốc chứa từng ấy chi tiết.

Giữ camera, khoảng cách và ánh sáng mục tiêu trong dữ liệu phát triển. Nếu phải đổi chúng sau này, ghi phiên bản và đánh giá lại vì mô hình có thể thấy một loại ảnh khác.

### 9.3. Ngân sách nguyên mẫu đề xuất

Đợt đầu đặt mục tiêu đường xử lý đủ **5 mẫu hợp lệ/giây**, cập nhật kết quả mỗi giây với lịch sử trượt 30 giây. Mỗi giây thêm dữ liệu mới, bỏ dữ liệu cũ; không phải cứ chờ thêm 30 giây mới dự đoán. Tuy nhiên lúc khởi động vẫn phải tích đủ lịch sử hoặc báo “chưa đủ dữ liệu”. Thử 15 mẫu/giây khi cần mô tả sự kiện mắt ngắn.

Mức 5 mẫu/giây cho ngân sách trung bình 200 mili giây/mẫu, nhưng hàng đợi, xử lý song song và độ trễ lớn bất thường vẫn phải đo. Đây là mục tiêu thử, không là bằng chứng P4 đã đạt.

Đo toàn bộ: lấy ảnh → đổi định dạng/cắt → tìm mặt/điểm hoặc mắt → nhận dấu hiệu → bộ thời gian → quyết định. Ghi thời gian trung vị và p95; p95 = 95% mẫu không chậm hơn mức đó. Ghi thêm RAM trong/ngoài cao nhất, bộ đệm ảnh, dung lượng mô hình, ảnh mất và số lần treo.

Ví dụ về bộ nhớ, chưa tính phần phụ: giữ 150 ảnh xám 64×64 ở 8-bit cần 614.400 byte, khoảng 600 KiB; giữ 150 vector ×16 số 32-bit cần 9.600 byte, khoảng 9,4 KiB. Xử lý từng ảnh rồi giữ vector có thể giảm bộ nhớ lịch sử, nhưng còn bộ đệm camera và bộ nhớ trung gian mạng. Không lấy kích thước trọng số làm tổng RAM.

Hiệu chỉnh chuyển sang 8-bit dùng ảnh train đại diện cả sáng/mờ/kính, không dùng test. So bản số thực và INT8 trên cùng đoạn, ngưỡng được khóa theo quy trình validation. Chạy ổn định ít nhất 30 phút làm cửa kiểm tra kỹ thuật ban đầu; nếu lỗi, sửa rồi chạy lại trước thu lớn. Mức 30 phút là đề xuất, chưa là kiểm chứng độ tin cậy sản phẩm.

## 10. Lộ trình có đầu ra và điểm dừng rõ

Ước lượng dưới đây là ngày làm việc chủ động, chưa tính chờ cấp dữ liệu, tuyển người hay thời gian máy chạy. Người mới có thể cần lâu hơn; đi tiếp theo điều kiện đạt, không theo lịch cứng.

| Giai đoạn | Công việc và lý do | Đầu ra phải có | Đi tiếp khi nào; chưa đạt làm gì |
|---|---|---|---|
| 1, khoảng 1–2 ngày | Khóa nhãn, chia người, định nghĩa mốc chấm | `protocol`, danh sách người, manifest phiên | Không lẫn người và có hai lớp trong các lượt phù hợp; thiếu thì sửa cách chia trước học |
| 2, khoảng 2–4 ngày | Tạo đề thi chung, kiểm ảnh/EEG; kiểm camera thật song song | Bảng đoạn hợp lệ/loại, kiểm ghép thời gian, video thử | Không dùng ảnh tương lai, nắm rõ độ phủ; sai ghép thì sửa và tạo lại |
| 3, khoảng 3–5 ngày | E0–E2, tìm xem thông tin và thời lượng có giúp | Dự đoán từng đoạn, bảng lỗi từng người, chi phí học | Có mốc tái tạo được; mô hình sụp về một lớp thì kiểm nhãn/chuẩn hóa trước thử tiếp |
| 4, khoảng 4–7 ngày | Kiểm bộ đọc DMD/MRL, E3–E5 cho 1–2 ứng viên | Bảng nhãn nguồn, bộ nhận mắt, so có/không học ngoài | Bộ mắt có ích trên dữ liệu mục tiêu; nếu không, sửa ảnh/nhãn, hoãn miệng/đầu |
| 5, khoảng 2–4 ngày | E6 với một cấu hình camera ổn định | So C0/C1/C2, kiểm teacher ngoài nhóm học | Có lợi ích thì giữ; không thì triển khai camera không EEG |
| 6, khoảng 3–5 ngày | E7, đo toàn đường trên bo | Nhật ký thời gian/RAM/ảnh mất, so INT8 | Đạt yêu cầu nguyên mẫu; chậm thì giảm chi phí từng khâu và chấm lại |
| 7, theo khả năng tuyển người | E8 trên dữ liệu mới | Báo cáo người mới và khác biệt camera | Không thay mô hình theo kết quả này rồi gọi nó vẫn là test độc lập |

Các tên `protocol`, `master_windows`, manifest ở trên là **đầu ra cần tạo khi thực hiện**, chưa có bộ huấn luyện so sánh mới trong lượt lập kế hoạch này. Manifest là bảng chỉ mục nói mỗi tệp thuộc ai, thời gian nào, nhãn gì và dùng cho phần nào.

Về tự thu, dùng kế hoạch [08](08_ke_hoach_bo_sung_du_lieu.md) làm nền: thử nhỏ 5 người để tìm lỗi, sau đó mới cân nhắc 24 người khác với 12 người học, 4 người chọn cấu hình, 8 người chấm cuối. Những số này là ngân sách thực dụng, không phải tính toán chứng minh đủ cỡ mẫu. Cần nhiều người có cả thấp/cao, nhiều buổi và điều kiện ánh sáng giao nhau giữa các nhãn; không để “tối = buồn ngủ”.

Mỗi lần hỏi KSS phải lưu thời điểm và quy tắc gán cho đoạn lân cận; không tự kéo nhãn cho cả buổi. Nếu không thu được KSS cao tự nhiên, không đổi nhắm mắt diễn thành buồn ngủ thật. Có thể tiếp tục kiểm tra kỹ thuật và nhận hành vi trên xe đứng yên/môi trường phù hợp; không yêu cầu lái xe buồn ngủ để có dữ liệu.

## 11. Những tệp cần bổ sung khi thực hiện kế hoạch

Tạo thư mục thí nghiệm mới để lưu phiên bản quy tắc, mô hình và dữ liệu đã chọn; tránh ghi đè kết quả cũ khi chạy các lệnh `all` hiện có.

| Phần cần xây | Vì sao cần |
|---|---|
| Bộ đọc nguồn theo loại nhãn | Code cũ đang yêu cầu EEG; phải nhận được cả video không EEG mà không tạo EEG giả |
| Bảng định danh `(dataset, người, phiên, camera)` | Số người 5 ở DMD không phải người 5 ở DROZY; cùng người DMD ở gaze/drowsiness phải cùng nhóm |
| Bộ tạo đoạn dùng chung | Bảo đảm ảnh, EAR, EEG và nhãn nhìn cùng khoảng thời gian |
| Cấu hình riêng cho từng kịch bản | Biết chính xác thứ gì đã đổi, số lần thử và dữ liệu ngoài nào đã dùng |
| Lưu dự đoán từng đoạn, không chỉ điểm tổng | Ghép cặp các cách, tìm ca lỗi và tính bất định theo người |
| Kiểm tra tự động rò rỉ người/thời gian | Phát hiện sai sót chia dữ liệu, ảnh tương lai và dùng nhầm người test |
| Nhật ký cả đường xử lý trên bo | Tránh báo tốc độ một mạng nhỏ nhưng bỏ chi phí tìm mặt/điểm |

Tiêu chí hoàn thành một lượt: có cấu hình, mã phiên bản/dấu vân tay dữ liệu, danh sách người/đoạn, lịch sử học, ngưỡng chọn từ validation, dự đoán ghép cặp, bảng lỗi và chi phí. Không bắt đầu lượt mới chỉ để tìm điểm đẹp hơn trước khi giải thích lượt hiện tại.

## 12. Việc đã làm và điều còn chưa biết

**Đã làm trong lượt nghiên cứu này:** đọc mã/cấu hình và kết quả hai hướng; đối chiếu kiểm định điểm mặt; tra nguồn gốc phương pháp/dữ liệu/phần cứng; đọc danh mục đến cuối của 19 gói DMD và phân tích 33 tệp JSON nhãn. Bằng chứng cục bộ: [tổng hợp kiểm kê](../outputs/research_plan_20261028/local_facts.json), [chi tiết DMD](../outputs/research_plan_20261028/dmd_inventory.json), [mã kiểm kê](../outputs/research_plan_20261028/inspect_dmd.py).

**Chưa làm:** huấn luyện các kịch bản đề xuất, giải mã/kiểm hình ảnh toàn bộ DMD, tải bộ dữ liệu ngoài mới, thu người mới, đo bo. Chưa biết hướng nào thắng sau phép thử công bằng, mức tăng có ổn định trên người mới không, hoặc tốc độ thực trên module/bo của bạn.

Lựa chọn khởi đầu của kế hoạch là **giữ hai hướng cũ làm đối chứng; ưu tiên kiểm tra nhãn, vùng mắt và hướng nhận dấu hiệu theo thời gian; EEG là nhánh tăng thêm cần chứng minh lợi ích; phần cứng được kiểm tra từ đầu và chốt bằng đo toàn đường thực tế**.


---

Cập nhật ngày **05/11/2026 (UTC+7)**: đọc [kế hoạch hợp nhất mắt–miệng, DMD và các nhánh thực hiện](18_ke_hoach_hop_nhat_mat_mieng_du_lieu_20261105.md). Bản mới đối chiếu kết quả đã có, ưu tiên kiểm miệng song song với mắt, kiểm DMD trước và thực hiện các nhánh không cần nhãn mới. Phần nội dung phía trên là hồ sơ tại ngày viết, được giữ nguyên. Công cụ chấm đã được đóng gói theo bàn giao 05/11; protocol và các gói A/B đang dùng giữ nguyên.
