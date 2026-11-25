# Đối chiếu nghiên cứu phát hiện buồn ngủ từ mắt

Ngày đọc nguồn: **19/11/2026**. Phạm vi: repo tác giả, bài nghiên cứu gốc, trang bộ dữ liệu; chỉ khảo sát tài liệu, chưa chạy lại mô hình hoặc tải các gói video. Số đo bên ngoài là tác giả công bố, không phải kết quả đã tái lập trên DROZY.

## Việc nên ưu tiên

Ưu tiên nguồn dữ liệu thật có nhiều người, có sẵn nhãn và định danh người trước khi sinh thêm video. Hai lựa chọn phục vụ hai việc khác nhau:

- **UTA-RLDD:** học và kiểm tra quan hệ giữa diễn biến chớp mắt với mức buồn ngủ. Nhãn theo video, dựa trên tự đánh giá; không đổi trực tiếp thành nhãn O từng 5 giây của dự án.
- **MRL Eye hoặc mEBAL2:** học/kiểm bộ đọc mắt. MRL hợp cảm biến hồng ngoại và dễ tiếp cận hơn; mEBAL2 có chuỗi chớp mắt, nhiều người hơn nhưng cần xin quyền tải. Không coi nhận mắt nhắm tốt là đã nhận buồn ngủ tốt.

Đây là thứ tự đề xuất sau khảo sát, chưa phải quyết định mở thêm huấn luyện. Không có bằng chứng từ tài liệu rằng nạp một repo sẽ tự sửa được 26 lỗi O1 của người 6.

## Những repo đáng đối chiếu

### 1. Early-Drowsiness-Detection — gần bài toán mắt theo thời gian nhất

[Repo tác giả](https://github.com/rezaghoddoosian/Early-Drowsiness-Detection), [bài gốc, mục 4–5](https://crystal.uta.edu/~athitsos/publications/ghoddoosian_amfg2019.pdf).

Phương pháp đo bốn đại lượng mỗi lần chớp: thời lượng, biên độ, tốc độ mở mắt và tần suất. Mạng nhớ chuỗi HM-LSTM xử lý **30 lần chớp**, không phải 30 giây. Có dùng đoạn đầu của video tỉnh để chuẩn hóa riêng từng người, kể cả người kiểm; đoạn chuẩn hóa bị loại khỏi chấm điểm. Vì vậy kết quả có điều kiện là đã có mẫu tỉnh tham chiếu.

Kết quả công bố: **65,2% đúng theo cả video**, **54% theo chuỗi chớp** trên ba mức; người quan sát đạt 57,8% theo video. Dùng 5 nhóm người luân phiên kiểm, 12 người/nhóm. Nhãn chung của video được gán cho chuỗi con. Tác giả cũng nêu mức trung gian khó và dữ liệu không phải cảnh lái xe thực tế. Đây là mốc nghiên cứu năm 2019, không phải trần kết quả hiện nay. Repo có đặc trưng chia nhóm và checkpoint; môi trường gốc TensorFlow 1.8, không cắm trực tiếp vào dự án hiện tại.

### 2. TUT/FSATI — chỉ mắt, kiểm người chưa dùng để học

[Repo tác giả](https://github.com/ajayioo/tut_fsati_fatigue_data), [bài năm 2026](https://www.mdpi.com/1424-8220/26/19/6193).

Dùng một phần NTHU: **65.929 khung, 4 người, 27 luồng video**, trong đó 36.023 buồn ngủ và 29.906 không buồn ngủ. Mỗi lượt học 3 người, kiểm người còn lại. Đầu vào là tỷ lệ độ mở mắt (EAR), trung bình trượt, thay đổi EAR và cờ đóng mắt; chuỗi 10/20/30 khung, khoảng 0,33–1 giây ở 30 khung/giây.

Cấu hình Random Forest 30 khung được báo cáo: đúng **55,6% ± 1,2 điểm phần trăm**, phát hiện **70,1%** mẫu buồn ngủ, F1 lớp buồn ngủ **0,618**. F1 kết hợp tỷ lệ phát hiện và độ đúng của những lần báo có. Đây không phải cấu hình cao nhất về mọi chỉ số; hồi quy logistic có độ chính xác trung bình cao nhất. Mạng LSTM không thắng ổn định. Số người nhỏ; nhiều khung chồng nhau không biến thành nhiều người độc lập. Repo có mã và bảng đặc trưng, nên đáng dùng để đối chiếu cách đánh giá, chưa phải giải pháp đủ tốt cho sản phẩm.

### 3. mEBAL2 — bộ đo chớp mắt, không phải bộ đo mức O

[Repo/dữ liệu của nhóm tác giả](https://github.com/BiDAlab/mEBAL2), [bài gốc, mục 5](https://arxiv.org/html/2309.07880v2).

180 người; bộ sự kiện gồm 10.550 chớp và 10.550 không chớp, có RGB và hồng ngoại gần (NIR). Bài dùng cách giữ riêng từng người. Nhận chớp mắt theo chuỗi bằng OE-ConvLSTM đạt **99,09%** trong bộ chuẩn; bộ đọc một ảnh học/kiểm NIR đạt **93,94%** ở cấu hình gộp hai camera NIR. Khi chuyển sang dữ liệu khác HUST-LEBW, cấu hình OE-ConvNet học RGB+NIR có F1 mắt trái/phải **0,8399/0,8295**. Các con số khác đơn vị và cấu hình, không trừ trực tiếp để tính mức giảm.

Điểm có ích là dữ liệu mắt có nhãn của nhiều người và phép kiểm chuyển sang nguồn khác. Tỷ lệ sự kiện 50/50 là cách chọn bộ chuẩn, không phải tần suất chớp tự nhiên. Kho mã GitHub chủ yếu là trang giới thiệu và thủ tục dữ liệu; chưa xác nhận có gói mã huấn luyện/trọng số đầy đủ dùng ngay. Thành công ở đây chưa chứng minh chuyển thành O1/O2 tốt.

### 4. YOLOv11n-DrowsinessDetection — ví dụ cần đọc kỹ con số cao

[Repo](https://github.com/JordanCodeGit/YOLOv11n-DrowsinessDetection).

Repo công bố đúng **97,7%**, phát hiện **93,6%** ảnh mắt nhắm; bỏ 17/264 ảnh nhắm ở tập kiểm. Dữ liệu NITYMED được tự gán nhãn bằng EAR; mẫu mơ hồ EAR 0,20–0,28 bị bỏ. Sau giảm bớt lớp mở có 13.175 ảnh mở/2.635 ảnh nhắm; chia 70/20/10 theo lớp rồi tăng cường ảnh nhắm ở phần học.

Tài liệu không chứng minh tách người giữa học/kiểm. Nhãn dùng để chấm vẫn là nhãn tạo từ bộ đo mắt, chưa phải nhãn buồn ngủ độc lập. Vì thế con số này cho thấy khả năng bắt chước nhãn mắt đã chọn, chưa chứng minh xử lý được các đoạn ranh giới như O1 của dự án. Cơ chế cảnh báo có thêm luật theo thời gian, nhưng bảng trên không đo tỷ lệ bỏ sót buồn ngủ hay báo nhầm mỗi giờ của toàn hệ thống.

### 5. RT-BENE — nguồn đối chiếu bộ đọc mắt ngoài môi trường dễ

[Repo tác giả RT-GENE/RT-BENE](https://github.com/Tobias-Fischer/rt_gene), [dữ liệu Zenodo](https://zenodo.org/records/3685316), [poster tác giả](https://www.tobiasfischer.info/publications/cortacero-2019-ICCVW-poster.pdf).

Có hơn 200.000 ảnh mắt được gán nhãn và hơn 10.000 ảnh mắt nhắm. Có mã người, cách chia 3 nhóm và nhãn bất đồng 0,5 để loại khỏi chấm. Poster công bố F1 khoảng **0,66** trên RT-BENE, so với trên 0,9 ở các bộ dễ hơn. Đây là nhận trạng thái mắt trong môi trường tự nhiên, không phải mức buồn ngủ. Mã và mô hình tham khảo hữu ích cho kiểm khâu đọc mắt; dữ liệu/mã RT-BENE có điều khoản **CC BY-NC-SA 4.0, không cho dùng thương mại**.

### 6. DriveGuard — ví dụ phụ về khoảng cách giữa demo và sử dụng

[Repo](https://github.com/IsmailDayah/DriveGuard).

Không phải hệ chỉ dùng mắt: có cả tỷ lệ mở miệng. Tác giả tự báo đúng **95%** khi luân phiên giữ riêng 4 người, nhưng trên 44 người ngoài bộ ghi đạt **86,1%**, và **23,1 cảnh báo nhầm/giờ**. Hành vi được diễn; dữ liệu riêng không công khai. Máy tính xử lý ảnh, ESP32 nhận tín hiệu điều khiển cảnh báo, không phải mô hình thị giác chạy hết trên ESP32. Không lấy kết quả này làm bằng chứng hơn hệ mắt của dự án. Ví dụ cho thấy cần đo báo nhầm theo thời gian, không chỉ tỷ lệ đúng từng khung. Chưa tái lập các số công bố.

## Dữ liệu nằm ở đâu, phân bổ và dùng vào việc gì

| Dữ liệu và trang gốc | Quy mô/phân bổ được công bố | Nhãn và cách dùng phù hợp | Truy cập đã kiểm trong lượt này |
| --- | --- | --- | --- |
| [UTA-RLDD](https://sites.google.com/view/utarldd/home) | 60 người, 180 video, khoảng 30 giờ; **mỗi người có một video mỗi mức**, tức 60 video/mức; 51 nam/9 nữ. 5 nhóm × 12 người; học 4 nhóm, kiểm 1 nhóm. | Video RGB khoảng 10 phút, tự đánh giá dựa KSS: tỉnh 1–3, trung gian 6–7, buồn ngủ 8–9. Nhãn cho cả video, không phải từng 5 giây. Hợp nghiên cứu diễn biến chớp mắt; chuyển RGB sang IR vẫn cần kiểm. | Trang chính có liên kết Google Drive; dung lượng công bố 111,3 GB. Chưa tải/kiểm archive hoặc xác nhận mọi quyền tái sử dụng. Chỉ 36/60 người đồng ý công bố ảnh mặt. |
| [MRL Eye](https://mrl.cs.vsb.cz/eyedataset.html) | 84.898 ảnh mắt IR của 37 người, 33 nam/4 nữ, 3 loại cảm biến. | Mở/nhắm; có mã người, kính, phản xạ, ánh sáng. Hợp học bộ đọc mắt. Trang không đưa ra cách chia người chuẩn hoặc chuỗi thời gian đủ cho bài toán O. | Trang chính có nút tải. Chưa kiểm gói tải/điều khoản đầy đủ; không mặc định quyền thương mại. |
| [mEBAL2](https://github.com/BiDAlab/mEBAL2) | 180 người, 21.100 sự kiện cân bằng chớp/không chớp; mỗi sự kiện có 19 khung × 2 mắt × 3 camera, khoảng 2,4 triệu ảnh cắt. | Chớp mắt và thông tin chú ý trong học trực tuyến; không phải O hoặc buồn ngủ lái xe. Có lợi thế dữ liệu nhiều người và chuỗi ngắn NIR. | Cần ký giấy phép, gửi email cơ quan/thông tin và nhận quyền tải. Chưa đăng ký hoặc gửi email. |
| [NTHU-DDD](https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/) | 36 người, khoảng 9,5 giờ IR; chia 18 học/4 đánh giá chọn cấu hình/14 kiểm cuối; ngày/đêm, kính/không kính/kính râm. | Hành vi được yêu cầu diễn, có nhãn trạng thái và nhãn mắt ở phần học/đánh giá. Hợp kiểm chịu thay đổi điều kiện, không mặc nhiên thay buồn ngủ tự nhiên. | Trang bộ dữ liệu trả lỗi 502. Đối chiếu qua [tài liệu ban tổ chức](https://www2.securecms.com/ICIP2016/DriverDrowsiness_IEEEICIP2016_ChallengeSpecialSession.pdf) và [bài dùng dữ liệu](https://www.mdpi.com/2078-2489/12/1/3). Cần đăng ký/giấy phép; tài liệu cũ nêu nhãn tập kiểm cuối không công khai. Không khẳng định hiện tải được đầy đủ. |
| [NITYMED](https://datasets.esdalab.ece.uop.gr/) | 21 người, 11 nam/10 nữ; video đêm trong xe, 25 khung/giây; hai nhóm ngáp và microsleep, tức những lần ngủ gục rất ngắn. | Dùng kiểm mắt trong ánh sáng khó và hành vi đóng mắt. Danh mục video không phải nhãn O0/O1/O2 theo 5 giây. Không thấy cách chia người chuẩn ở trang mô tả. | Trang nêu CC Attribution, yêu cầu tên/cơ quan/email để truy cập; bản 720p khoảng 700 MB, full HD khoảng 1,6 GB. Chưa điền biểu mẫu. |

Lưu ý nguồn NITYMED tự ghi tổng 130 video nhưng hai nhóm liệt kê 107+21=128. Chưa kiểm archive nên giữ bất nhất này, không tự sửa số hay suy ra hai video còn lại. NIR là dải hồng ngoại gần; ảnh từ camera RGB thiếu sáng không tự trở thành ảnh IR chỉ vì chuyển sang xám.

## Đối chiếu với tình hình dự án

Theo [quyết định sau duyệt](../outputs/post_review_20261118_run01/main/QUYET_DINH.md), mốc raw16 + logistic nhị phân có 26/65 O1 không cảnh báo, 0/82 O2 không cảnh báo và 25/100 O0 cảnh báo nhầm. Các thử nghiệm gần đây chưa vượt mốc theo ưu tiên đã chọn. Điều đó không có nghĩa đã thử hết mọi cách học.

Ba khác biệt cần giữ rõ:

1. **Độ phủ người:** UTA mỗi người đủ ba mức; bộ 247 đoạn của dự án có 76/82 O2 thuộc người 4. Cân trọng số không bổ sung người mới. Bộ dữ liệu lớn hơn cũng có lệch giới/điều kiện, nên không chỉ đếm tổng ảnh.
2. **Nhãn mục tiêu:** mắt mở/nhắm, sự kiện chớp, tự đánh giá KSS cả video và O do người dùng chấm từng 5 giây là bốn đáp án khác nhau. Không dùng điểm 99% nhận chớp làm mục tiêu 99% nhận O, cũng không đổi KSS thành O để làm đẹp số.
3. **Quy mô phép học trước:** 24 khung đã duyệt từ một clip khác căn bản dữ liệu mắt của 37 hoặc 180 người. Kết quả âm hiện tại bác bỏ cấu hình đã thử, chưa bác bỏ toàn bộ hướng học trước bằng nhãn mắt. Đồng thời, tài liệu chưa chứng minh bộ đọc mắt là nguyên nhân của 26 lỗi O1.

## Hướng hành động có giới hạn, chưa thực hiện

- **Nếu ưu tiên cảnh báo buồn ngủ:** đối chiếu phương pháp UTA trên bộ dữ liệu nguồn với nhãn gốc và tách người; tận dụng đặc trưng chớp có sẵn để giảm chi phí nếu phù hợp quyền sử dụng. Mục đích là biết cách biểu diễn mắt có học được trên dữ liệu nhiều người hay không trước khi chuyển vào DROZY. Phải công khai điều kiện có/không có mẫu tỉnh tham chiếu. Chuẩn hóa EAR tương đối đã thử trong dự án; không coi đổi tên bước này là phương pháp mới.
- **Nếu cần bộ đọc mắt chạy camera:** dùng MRL hoặc mEBAL2 làm nguồn nhãn thật; chỉ chọn mô hình thay bộ đo hiện tại nếu giảm lỗi đọc mắt trên ảnh IR của người giữ riêng. Sau đó mới kiểm lợi ích xuống cảnh báo O. Không mặc định bộ đo tốt hơn sẽ sửa được nhãn O trung gian.
- **Chưa ưu tiên sinh thêm video:** dữ liệu sinh hiện có vẫn dùng được cho biến đổi ánh sáng/crop/mắt khép khi có nhãn phù hợp. Nhưng nguồn công khai thật đã có nhiều người hơn rất nhiều; nên kiểm nguồn này trước. Ảnh sinh thêm không tự giải quyết bất đồng O–KSS hoặc bù được người thật trong tập kiểm.

Khi đánh giá tiếp, giữ số bỏ sót O1/O2 và báo nhầm O0 theo từng người; bổ sung số lần cảnh báo nhầm/giờ và độ trễ từ lúc xuất hiện dấu hiệu rõ đến cảnh báo khi có video liên tục được chấm sự kiện. Không tính cảnh báo nhầm/giờ bằng cách nhân tỷ lệ sai trên các đoạn 5 giây được chọn rời rạc. Cấu hình mới phải được chọn trên người phát triển rồi kiểm bằng người khác; các kết quả tốt ngoài mạng chưa phải cam kết mức đạt trên phần cứng hoặc trên người mới.
