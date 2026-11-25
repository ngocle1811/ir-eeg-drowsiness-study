# Sau khi duyệt E4A: nhãn, cảnh báo sớm và kế hoạch tiếp theo

Ngày đối chiếu: 31/10/2026 (UTC+7). Đây là kết quả kiểm tệp nhãn và nghiên cứu để điều chỉnh kế hoạch; **chưa chạy thêm huấn luyện hoặc thử trên ESP32-P4**. Kết quả E cũ được giữ nguyên. Hai agent nghiên cứu độc lập phụ trách khoa học giấc ngủ và triển khai phần cứng; công cụ phiên này không có lựa chọn mô hình Luna.

## 1. Quyết định trước mắt

**Tiếp tục dự án, nhưng chưa chạy thẳng E4B → E5 → E6.** Thứ tự hợp lý là: sử dụng nhãn mắt vừa duyệt để kiểm đầu vào; đánh giá thêm ngưỡng ưu tiên không bỏ sót; kiểm tra camera/P4 song song; sau đó mới quyết định học trước bằng MRL hoặc nguồn khác. Chuẩn bị dữ liệu cho cảnh báo khi có dấu hiệu nhẹ ngay từ bây giờ. Chưa huấn luyện một mô hình “báo trước 60 giây” bằng nhãn KSS cấp phiên hiện có.

Không bắt buộc xây hai thiết bị hoặc hai hệ thống hoàn toàn riêng. Có thể dùng chung camera, vùng mắt và phần xử lý ảnh. **Cần tách câu hỏi đánh giá:** nhận ra trạng thái đang có khác với dự báo trạng thái tương lai. Phần quyết định bật/tắt cảnh báo nằm sau mô hình và cũng cần được kiểm tra.

## 2. Tệp bạn xuất: đã kiểm tra, không thay nhãn

Đã đọc `C:\Users\ADMIN\Downloads\E4A_nhan_mat_2026-10-31T15-37-58.691Z.json` và lưu bản sao nguyên nội dung trong [human_review_original.json](../outputs/research_next_steps_20261031/human_review_original.json). [Kết quả kiểm đầy đủ](../outputs/research_next_steps_20261031/human_review_audit.json).

| Nội dung | Kết quả |
|---|---:|
| Ảnh có nhãn đã lưu cho cả hai mắt | 93/93 |
| Người / phiên được phủ | 14 / 31 |
| Mắt trái | 85 mở, 8 đóng, 0 không xác định |
| Mắt phải | 85 mở, 8 đóng, 0 không xác định |
| Đánh dấu mờ | 6 mắt trái, 6 mắt phải |
| Đánh dấu cắt sai / bị che / thiếu ảnh | 0 / 0 / 0 ở mỗi bên |
| Kính chưa đánh giá | 83 ảnh |
| Góc mặt chưa đánh giá | 85 ảnh |

Mã ảnh, người/phiên, chỉ số khung, thời điểm, video nguồn và hộp cắt đều khớp danh sách gốc. Dấu vân tay nguồn khớp; bản sao JSON có SHA-256 `e8c3b6870494b6104a54b601203c589fc17e2e4631b1b5c5db7a9a0ca4577ed5`. SHA-256 là mã nhận biết thay đổi nội dung tệp. Có 4 bản nháp và 17 bản lịch sử; chúng không phải 21 ảnh bổ sung và không có khác biệt nội dung chung với bản đã lưu trong 4 bản nháp.

**Bạn đã hoàn thành phần trạng thái mắt.** Giao diện cho phép bỏ trống kính/góc mặt, nên các ô đó không làm mất nhãn mắt đã duyệt. Tuy nhiên, hiện chưa thể lập kết luận đáng tin theo nhóm có kính/góc khó. Nếu cần bổ sung, dùng lại [trang duyệt mắt](../outputs/eye_state_review_20261031/duyet_mat.html) và nạp tệp JSON đã xuất; không cần gán lại toàn bộ trạng thái mắt.

Đây là 93 thời điểm, không phải 186 thời điểm độc lập: hai mắt của cùng một ảnh có liên quan. Tám ảnh đóng thuộc sáu người; có hai ảnh đóng bị đánh dấu mờ. Ba ảnh mỗi phiên chưa đủ đại diện cả video. “Không đánh dấu cắt sai trong mẫu này” không chứng minh mọi vùng mắt đều đúng hoặc điểm hình học đủ chính xác.

Năm ghi chú của bạn có các nhận xét như mắt mở nhỏ/lờ đờ. Giữ nguyên chúng như nhận xét quan sát, không chuyển thành nhãn KSS hay “sắp ngủ”. Mắt đang mở vẫn có thể đi cùng cảm giác buồn ngủ; một ảnh mắt đóng cũng có thể chỉ là chớp mắt.

**Bước kiểm đầu vào tiếp theo:** đối chiếu EAR, tức tỷ lệ mở mắt tính từ các điểm quanh mí, với nhãn người duyệt trên đúng khung; xem riêng các ảnh đóng/mờ/có ghi chú và thêm một mẫu mắt mở ngẫu nhiên. Không chọn ngưỡng EAR trên cả 93 ảnh rồi báo độ chính xác ngay trên chính 93 ảnh đó. Chưa có bộ nhận mắt độc lập thì chưa thể báo độ chính xác nhận mắt từ E30: E30 được học KSS thấp/cao, không được học nhãn mở/đóng.

## 3. Bài toán hiện tại thực sự làm gì?

Luồng E4A: **ảnh của 30 giây đã qua → điểm nghiêng về nhóm KSS cao → so với ngưỡng → dự đoán thấp/cao**. KSS (Karolinska Sleepiness Scale) là mức buồn ngủ người tham gia tự báo từ 1 đến 9. Phép thử hiện tại chia 1–5 thành thấp, 7–9 thành cao, bỏ 6. Mô hình không xuất chính xác người đó ở mức 6, 7 hay 8; điểm 0,8 cũng không có nghĩa KSS=8.

Đúng là có thể gắn cảnh báo vào dự đoán hiện tại. Nhưng **E4A mới đánh giá phân loại dữ liệu đã ghi, chưa kiểm chứng một hệ thống báo động trực tiếp**. Trong DROZY, KSS được hỏi ở đầu bài kiểm tra phản ứng 10 phút, không đo lại ở từng khung hình. Vì vậy, nói chính xác là dự đoán *nhãn mức buồn ngủ của phiên* từ đoạn video. Chưa biết chính xác thời điểm thực chuyển mức. [Bài DROZY gốc, mục 3](https://orbi.uliege.be/bitstream/2268/191620/1/2016_WACV-copyrighted.pdf).

| Câu hỏi | Ví dụ đầu ra | Cần nhãn gì? |
|---|---|---|
| Nhận trạng thái hiện tại | Đoạn này giống nhóm KSS cao | KSS phù hợp khoảng được quan sát; hiện mới có cấp phiên |
| Nhận dấu hiệu nhẹ để cảnh báo sớm hơn về mức độ | Đã có dấu hiệu cần chú ý | Nhãn mức nhẹ/chuyển tiếp đáng tin; không bỏ hết mức này khỏi việc đánh giá |
| Dự báo tương lai | Một phút nữa có đạt KSS ≥7 không? | KSS tương lai gắn thời điểm; hoặc một sự kiện tương lai được định nghĩa riêng |

Hai hàng đầu có thể triển khai theo cùng hướng nhận diện, với chính sách cảnh báo khác nhau. Hàng cuối cần bài học và phép chấm mới. Chỉ hạ ngưỡng mô hình thấp/cao chưa biến nó thành mô hình dự báo.

## 4. Nên cảnh báo ở mức nào? Chốt phần nào ngay được?

**Đề xuất nghiên cứu của tôi: xem mức 6 là mức cần chú ý để khảo sát cảnh báo nhẹ; giữ ≥7 là đích “cao” của dự án. Không đợi đến 8–9 mới bắt đầu nghiên cứu cảnh báo.** Đây là lựa chọn mục tiêu để thử, không phải ngưỡng bảo đảm an toàn hay khuyến cáo lái xe cho mọi người.

KSS 5 là trung tính; 6 biểu hiện một phần dấu hiệu buồn ngủ; 7 là buồn ngủ nhưng chưa cần cố giữ tỉnh; 8–9 thể hiện nhu cầu cố giữ tỉnh tăng. Nghiên cứu của Anderson và cộng sự trên 16 người làm ca thấy KSS ≥6 liên hệ với nguy cơ lệch làn trong 15 phút tiếp theo. Đó là cơ sở khảo sát dấu hiệu nhẹ, **không chứng minh camera nhận ra KSS 6 chính xác hoặc luôn có đủ một phút từ mức 6 đến mức 7**. Ngưỡng và kết quả của nghiên cứu vẫn cần kiểm chứng độc lập. [Nghiên cứu 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10636256/).

Chốt ba mục riêng để không lẫn nhau:

1. **Nhãn mục tiêu:** kết quả cũ vẫn là 1–5 so với 7–9. Bổ sung đánh giá riêng các phiên KSS 6. Nếu học mục tiêu “cần chú ý từ 6”, tạo thí nghiệm mới với nhãn 1–5 so với 6–9, và báo riêng kết quả mức 6, 7, 8–9. Các bản đối chứng cũng phải học/chấm theo nhãn mới. Không chỉ thay tên đầu ra cũ.
2. **Ngưỡng điểm để bật cảnh báo:** chọn bằng nhóm người dùng chọn cấu hình (validation), không đọc nhóm chấm cuối rồi chỉnh. Điểm mô hình chỉ là điểm số cho đến khi kiểm tra được mức phù hợp với xác suất thật; không tự chuyển thành điểm KSS.
3. **Khoảng thời gian muốn báo trước:** chưa chốt là yêu cầu đã đạt. Chỉ sau khi kiểm dữ liệu theo thời gian mới chọn khoảng dự báo phù hợp. 60 giây có thể là mục tiêu thăm dò đầu tiên, nhưng cần ghi rõ lý do kỹ thuật và giới hạn nhãn.

“Phần học” nghĩa là đưa cho mô hình các ví dụ cùng đáp án để nó chỉnh các trọng số bên trong. Ví dụ ảnh mắt + đáp án mở/đóng dạy nhận mắt; đoạn video + KSS dạy nhận mức buồn ngủ; video đến lúc 10:00 + nhãn lúc 10:01 mới dạy dự báo một phút. Đây là ba đáp án khác nhau, dù có thể chia sẻ phần xử lý ảnh.

## 5. Muốn báo trước một phút cần thiết kế thế nào?

Ví dụ giả định có nhãn đủ thời gian: lúc **10:00**, dùng ảnh **09:59:30–10:00**, rồi dự đoán nhãn tại **10:01**. Ba mốc khác nhau: lịch sử đầu vào 30 giây, thời điểm quyết định 10:00, khoảng dự báo 60 giây.

“Có sự kiện trong phút tới” là đích khác: sự kiện có thể đến sau 5 giây. Nó không bảo đảm báo trước tròn một phút. Khi chấm chuyển sang mức cao, chỉ xét các thời điểm ban đầu chưa ở mức cao và có nhãn tương lai đủ; báo riêng các ca đã cao lúc bắt đầu, không tính chúng là dự báo chuyển mức thành công.

Đề xuất chuẩn bị một đợt thu nhỏ trong điều kiện ngồi hoặc mô phỏng có giám sát, trước hết để biết có thu được nhãn phù hợp không:

- Ghi video liên tục, thời điểm thật, chất lượng/mất mặt, KSS lặp lại và thời điểm trả lời; xác định câu hỏi KSS nói về khoảng nào. Tần suất hỏi có thể ảnh hưởng người tham gia và không nên chọn chỉ để tạo nhiều nhãn.
- Nếu nhãn KSS cách nhau một phút, chỉ gọi kết quả là dự báo lần đánh giá kế tiếp; thời điểm chuyển thật nằm trong một khoảng chưa biết. Không điền tuyến tính giữa hai điểm KSS rồi coi đó là nhãn thật từng giây.
- Nếu chọn phản ứng chậm, đóng mắt kéo dài hoặc EEG làm đích, giữ đúng tên đích đó. EEG là điện não đồ; cần người/quy tắc chấm tương ứng trước khi gọi một đoạn là ngủ gật. Các nhãn này không tự biến thành KSS.
- Kiểm có bao nhiêu người thực sự chuyển mức, bao nhiêu thời gian không có sự kiện, độ lệch đồng bộ và lượng dữ liệu thiếu. Nếu chỉ có người luôn thấp hoặc luôn cao, chưa đủ để đánh giá báo trước chuyển mức.
- Tách người dùng phát triển khỏi người chấm cuối; khóa nhãn, khoảng dự báo, khoảng ghép cảnh báo với sự kiện và quy tắc gộp cảnh báo trước khi chấm. Đo cả tỷ lệ sự kiện được báo trước, thời gian báo trước, báo nhầm mỗi giờ và tỷ lệ thời gian hệ thống đang cảnh báo. Không chỉ lấy trung bình thời gian báo trước của các ca thành công rồi bỏ ca trượt.
- So với cách đơn giản “trạng thái tương lai giống hiện tại”, cách chỉ dùng mức hiện tại và cách luôn cảnh báo. Với nguồn nhãn phù hợp mới khảo sát thêm 30/120 giây; không chọn khoảng cho điểm đẹp sau khi xem bộ chấm cuối.

Bộ UTA-RLDD có 60 người và ba mức tỉnh/giảm tỉnh táo/buồn ngủ, hữu ích để nghiên cứu dấu hiệu nhẹ. Dù tiêu đề ghi “Early Drowsiness Detection”, đây không tự động là bộ chuẩn cho dự báo chính xác một phút trước chuyển mức. [Bài gốc 2019](https://arxiv.org/abs/1904.07312). SEED-VIG có chuỗi nhãn tỷ lệ thời gian mắt khép (PERCLOS), nhưng dự báo nhãn đó không phải dự báo KSS; cần kiểm quyền truy cập và dữ liệu camera thực có trước khi chọn. [Nguồn chính thức](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html).

## 6. Ưu tiên không bỏ sót: thay cách chọn, vẫn đo báo nhầm

Yêu cầu của bạn hợp lý về mục tiêu: đặt khả năng tìm đủ trường hợp cao lên trước. **Recall cao** nghĩa là trong 100 đoạn có nhãn cao, hệ thống tìm được bao nhiêu đoạn. Đề xuất đợt phân tích bổ sung đặt đích thăm dò recall ≥90% trên nhóm chọn ngưỡng, rồi trong các ngưỡng đạt đích chọn mức ít báo nhầm hơn. 90% chỉ là điểm xuất phát nghiên cứu, không phải chuẩn an toàn; khi chấm người khác có thể không đạt.

Không cần ép báo nhầm về rất thấp ngay. Nhưng vẫn phải đo để biết bộ cảnh báo có phân biệt được trạng thái không. E30 đã có một lượt **báo cao cả 188/188 đoạn**, bắt được mọi đoạn cao nhưng cũng báo nhầm mọi đoạn thấp. Điều này chưa cho thấy phát hiện sớm tốt. [Kết quả E4A](16_ket_qua_E4A_anh_vung_mat_20261030.md).

| Bản hiện tại, cùng 558 đoạn | Tìm được đoạn cao | Báo cao nhầm trên đoạn thấp |
|---|---:|---:|
| E30 — ảnh mắt | 76,4% | 67,4% |
| G30 — chuỗi tỷ lệ mở mắt | 44,5% | 28,4% |
| Logistic — thống kê tỷ lệ mở mắt | 69,2% | 47,9% |

Các tỷ lệ là kết quả cũ ở ngưỡng đã khóa, gộp 558 đoạn mỗi lần khởi tạo rồi lấy trung bình. Chúng **chưa so các mô hình tại cùng mục tiêu recall**. Phân tích bổ sung cần dùng dự đoán validation để chọn ngưỡng mới cho từng mô hình, giữ dự đoán chấm ngoài độc lập với lựa chọn đó; báo là nghiên cứu thăm dò vì DROZY đã được xem nhiều lần. Ngưỡng thay đổi không sửa được khả năng phân biệt nếu mô hình đã cho điểm gần giống nhau ở hai lớp.

Độ phủ là tỷ lệ thời gian/đoạn hệ thống đủ đầu vào để trả lời. E4A chấm 558/591 mốc, khoảng 94,4%. Chưa biết các mốc không trả lời chứa bao nhiêu trường hợp nguy hiểm; không được coi mất mặt là tỉnh. Với dữ liệu liên tục mới đo được số đợt cảnh báo mỗi giờ và thời lượng cảnh báo; tỷ lệ báo nhầm theo đoạn hiện tại không chuyển thẳng thành số lần còi kêu mỗi giờ.

## 7. MRL đang không vào được: xử lý cụ thể

Lúc kiểm tra khoảng 23:33 ngày 31/10 (UTC+7), cả trang HTTP/HTTPS, đường ZIP chính thức và PDF tại máy chủ MRL đều hết thời gian chờ trong phép HEAD từ máy này; công cụ web cũng không mở trực tiếp được trang/PDF. Đây là kết quả truy cập tại thời điểm kiểm tra, chưa xác định nguyên nhân hoặc chứng minh máy chủ ngừng vĩnh viễn. [Nhật ký truy cập](../outputs/research_next_steps_20261031/mrl_access.json).

- [Trang MRL chính thức](https://mrl.cs.vsb.cz/eyedataset.html) vẫn có nội dung được công cụ tìm kiếm lập chỉ mục: 84.898 ảnh mắt hồng ngoại, 37 người, nhãn mở/đóng. Nhãn mắt không phải nhãn buồn ngủ tương lai.
- [ZIP chính thức](https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip) hiện chưa xác minh tải được; không yêu cầu bạn bấm lại như thể chắc chắn hoạt động.
- [OpenVINO: mô hình nhận mắt mở/đóng](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/open-closed-eye-0001/README.md) là trang tham khảo chính thức của dự án mã nguồn đã mở được. Đây là mô hình có sẵn, không phải bản tải thay thế đầy đủ MRL. Tài liệu dùng mỗi ảnh thứ mười để chấm; không lấy điểm công bố làm bằng chứng tổng quát hóa sang người mới hay P4. Cấu trúc khác E30 nên dùng nó cũng không còn là phép E4B cùng kiến trúc.
- [Một bản đóng gói lại trên Hugging Face](https://huggingface.co/datasets/oliveirabruno01/litbench-mrl-eye) mở được để xem. Trang có nhóm dữ liệu `raw` khoảng 4 nghìn dòng và nhiều nhóm khác; **chưa xác minh đây là toàn bộ MRL, quyền phân phối, ảnh trùng hay cách chia người**. Chưa chọn nó cho thí nghiệm. Tên tệp và mã băm có thể hỗ trợ kiểm nguồn, không tự chứng minh bản sao đúng.

**Quyết định:** E4B theo đúng kế hoạch “học trước MRL” chờ nguồn được xác minh. Trong lúc đó có thể kiểm nhãn ảnh và đồng bộ DMD đang có trên máy. Bản DMD đã kiểm kê là RGB, nhãn mở/đóng/chuyển tiếp/chớp/ngáp, không phải KSS; chuyển sang xám không tạo ảnh hồng ngoại. Nếu dùng DMD thay cho MRL thì đặt thí nghiệm khác, ghi rõ thay nguồn, không báo là đã hoàn thành E4B-MRL. [Kiểm kê DMD cục bộ](14_du_lieu_bo_sung_va_kiem_ke_DMD.md).

## 8. ESP32-P4 + OV5647 NoIR: giảm độ trễ như thế nào?

Edge AI nghĩa là chạy mô hình ngay trên thiết bị gần camera, ở đây là P4. “Học” thường làm trên máy tính; trên bo chủ yếu chạy mô hình đã học để đưa ra kết quả. Cần đo cả đường **camera → tìm mắt → xử lý ảnh → mô hình → quyết định cảnh báo**, không chỉ thời gian mạng cuối.

**Có cơ sở để thử triển khai, chưa có số đo chứng minh hệ thống đạt tốc độ mong muốn.** Driver chính thức có OV5647, ví dụ chế độ dữ liệu thô 800×640 ở 50 khung/giây; đây là chế độ khai báo của cảm biến, không bảo đảm toàn ứng dụng chạy 50 lần/giây. Phải kiểm đúng bo, bộ nhớ, module, cáp, nguồn, định dạng và ảnh thực tế. [Driver Espressif](https://github.com/espressif/esp-video-components/blob/master/esp_cam_sensor/sensors/ov5647/ov5647.c).

NoIR thường là không có bộ lọc chặn hồng ngoại, không tự đồng nghĩa ảnh đơn sắc hoặc nhìn rõ mắt khi không có đủ ánh sáng. Chưa xác nhận module và bố trí đèn cụ thể của bạn. Đường ảnh thô qua bộ xử lý tín hiệu ảnh (ISP) đến đầu vào mô hình cần kiểm riêng. [Tài liệu ISP của P4](https://docs.espressif.com/projects/esp-idf/en/stable/esp32p4/api-reference/peripherals/isp.html).

### Các loại thời gian không được đánh đồng

| Thời gian | Ví dụ dễ hình dung |
|---|---|
| Lịch sử đầu vào | Mô hình xem lại 30 giây vừa qua |
| Nhịp lấy mẫu | 5 mẫu/giây, mỗi mẫu cách nhau 0,2 giây |
| Nhịp cập nhật kết quả | Có thể thử mỗi 1 giây sau khi đủ lịch sử; đợt cũ chấm cách 30 giây |
| Thời gian tính và chờ ảnh | Tìm mắt + mạng + hàng đợi; phải đo trên bo |
| Thời gian xác nhận cảnh báo | Nếu đợi 3 kết quả liên tiếp, cách 1 giây, sẽ thêm 2 giây từ kết quả đầu đến kết quả thứ ba |
| Thời gian báo trước thật | Từ cảnh báo đến lúc xuất hiện đích tương lai đã được xác nhận; hiện chưa đo được |

Ví dụ cửa sổ trượt: lúc 10:00 xem 09:59:30–10:00; lúc 10:00:01 xem 09:59:31–10:00:01. **Không cần chờ thêm 30 giây giữa hai kết quả.** Lần khởi động đầu vẫn cần đủ lịch sử, và lịch sử dài có thể làm điểm phản ứng chậm với thay đổi mới. Nhịp cập nhật một giây chỉ giảm chờ lịch tính; chưa bảo đảm phát hiện buồn ngủ trong một giây. Nhịp mới cần chấm lại hành vi cảnh báo trên dòng dữ liệu liên tục.

### Cách tối ưu nên thử trước

1. **Đưa camera lên trước**, xem đủ rõ bờ mí trong điều kiện dự định dùng. Chọn chế độ cảm biến đã hỗ trợ và đo số ảnh thực nhận, ảnh rơi, độ cũ ảnh. Giảm độ phân giải chỉ khi mắt vẫn đủ chi tiết; E4A đã có mắt rất nhỏ nên không mặc định thu nhỏ càng nhiều càng tốt.
2. **Đo tìm mặt/vùng mắt.** E4A dùng 68 điểm có sẵn của DROZY, chưa trả chi phí tìm điểm trực tiếp. Đây là công đoạn có thể chi phối tốc độ. Ví dụ của [ESP-WHO](https://github.com/espressif/esp-who) hỗ trợ tìm mặt, nhưng không mặc định thay được bộ 68 điểm và quy tắc cắt E4A. Đổi vùng cắt phải kiểm lại chất lượng và mô hình.
3. **Tính đặc trưng ảnh mới một lần rồi lưu vòng 30 giây.** Đặc trưng là dãy số tóm tắt ảnh. Ở E30 hiện tại, hai mắt tạo 16 số mỗi thời điểm; 150×16 số cần khoảng 9,6 KB nếu mỗi số dùng 4 byte, chưa gồm mọi bộ nhớ khác. Mỗi giây chạy lại phần xử lý thời gian trên dãy mới nhất. Phải đối chiếu kết quả với cách tính cả đoạn; chưa tối ưu bằng lưu trạng thái các lớp thời gian vì bước nhảy/biên cửa sổ có thể làm sai phép tính.
4. **Chuyển sang INT8**, nghĩa là biểu diễn số nguyên 8 bit, bằng công cụ ESP-DL/ESP-PPQ rồi đo sai số và tốc độ. Tài liệu hiện có hỗ trợ phép tích chập theo thời gian mà E30 dùng; vẫn phải kiểm toàn mô hình và chuẩn hóa. Dữ liệu hiệu chuẩn lấy từ phần phát triển, không dùng người chấm cuối để chỉnh. [Các phép toán hỗ trợ](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md), [hướng dẫn chuyển mô hình](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html).
5. **Giới hạn hàng đợi ảnh**, giữ dấu thời gian thật và dấu thiếu. Mạng tính nhanh nhưng đang xử lý ảnh cũ vài giây thì vẫn cảnh báo trễ. Không ghép hai người vào một lịch sử hoặc coi mất mắt là tỉnh. Khi khởi động/đổi người/mất ảnh dài, phải báo chưa đủ dữ liệu và khôi phục lịch sử theo quy tắc.
6. **Đo thời gian đầu-cuối và thời gian phát hiện sự kiện riêng.** Ghi trung vị, mức 95% lượt không vượt quá, trường hợp chậm nhất và bộ nhớ đỉnh; thử cả khi bật ghi/truyền/hiển thị. Với nhánh lấy 5 mẫu/giây, công việc cần hoàn thành bền vững với khoảng 200 ms mỗi mẫu và có dư năng lực, không để hàng đợi tăng. Đây là ngân sách cần kiểm, không phải tốc độ P4 đã đạt.

Số **0,990 ms** trong E4A là đo mạng trên máy tính với ảnh mắt đã chuẩn bị, không phải độ trễ camera-P4-cảnh báo. Nếu cần bắt chớp mắt ngắn, 5 mẫu/giây có thể bỏ lỡ một lần đóng 100 ms nằm giữa hai mẫu. Giữ 5 Hz cho phép so cũ; nghiên cứu sự kiện mắt nhanh dùng nhịp cao hơn và nhãn thời gian riêng, không lặng lẽ đổi E4A.

[Ghi chú phần cứng đầy đủ](../outputs/research_next_steps_20261031/edge_evidence.md) có các chế độ camera, nguồn chính thức, điều kiện chuyển mô hình và từng chặng đo. Chưa có cơ sở chốt P4 cần bao nhiêu mili giây hoặc cần cảnh báo trước bao lâu chỉ từ tên chip/camera.

## 9. Điều chỉnh thứ tự các E

Các tên “bổ sung” dưới đây là đề xuất mới, chưa phải thí nghiệm đã chạy. Giữ số E cũ để truy vết; số nhỏ không có nghĩa mọi bước phải làm tuần tự tuyệt đối.

| Ưu tiên | Việc làm | Khi nào đi tiếp / nếu chưa đạt |
|---|---|---|
| Đã làm trong lượt này | Kiểm tệp nhãn mắt và truy cập MRL | 93 nhãn mắt khớp nguồn; nhãn kính/góc còn thiếu; MRL chưa tải được |
| 1 — bổ sung kiểm định E4A | Đối chiếu nhãn người với EAR trên đúng ảnh; bổ sung mẫu đóng/chuyển tiếp và xem lỗi E30 báo toàn cao | Lỗi nguồn/mã: sửa ở đợt mới rồi chạy lại cặp liên quan. Mẫu thiếu: ghi giới hạn và bổ sung, không tự tạo nhãn từ EAR |
| 2 — bổ sung chính sách cảnh báo | Giữ nhãn cũ, chọn ngưỡng ưu tiên recall bằng validation; so E30/G30/logistic tại cùng mục tiêu; báo độ phủ | Nếu chỉ đạt bằng báo gần như liên tục, cải thiện đầu vào/mô hình, chưa chọn triển khai |
| Song song từ bây giờ — phần đầu E7 | Đưa ảnh camera thật vào P4, kiểm vùng mắt, đo thời gian từng công đoạn | Camera/ảnh mắt không đủ: giải quyết trước khi tăng độ phức tạp mô hình |
| Song song — thiết kế nhãn nhẹ/tương lai | Kiểm các phiên KSS 6; chuẩn bị thu nhỏ có mốc thời gian và phân nhóm người | Nhãn phiên không đủ: tiếp tục nhận trạng thái, chưa tuyên bố dự báo |
| 3 — E4B có điều kiện | Cùng mạng ảnh mắt, học KSS từ đầu so với học mắt trên MRL rồi học KSS | Chỉ chạy khi dữ liệu/nhãn/quyền dùng và phép chia người đã kiểm. MRL chưa có: làm kiểm DMD, không bịa nhánh MRL |
| E3 nếu cần | Thử giá trị thêm của miệng/đầu khi chất lượng đo đạt | Không buộc chạy mọi tổ hợp; kiểm từng thông tin giúp gì |
| E5 sau đó | Đo tác dụng thêm dữ liệu ngoài, mỗi cặp giữ cấu trúc và dữ liệu đích chung | Không đồng thời đổi nhãn, cấu trúc, camera và dữ liệu rồi quy công cho một yếu tố |
| E6 sau khi có đối chứng camera đủ rõ | So camera không EEG / có hướng dẫn EEG / đối chứng làm mềm nhãn | EEG chỉ lúc học, lúc chạy vẫn camera; chưa ưu tiên nếu đầu vào camera còn yếu |
| E7 đầy đủ + E8 | Đo bản số nguyên/chạy bo; khóa tối đa hai ứng viên và chấm người/camera mới | Chưa đạt thì quay về đúng công đoạn lỗi. Dữ liệu dùng chỉnh thiết kế không còn là bộ chấm cuối độc lập |

**Chốt trước quy trình và tiêu chí; nhìn kết quả ở từng cửa quyết định.** Không cần hỏi lại mọi thay đổi nhỏ, nhưng cũng không khóa cứng danh sách mọi lần học từ nay đến cuối. Mục tiêu cảnh báo mới ảnh hưởng nhãn và cách chấm của các đợt mới; nó không làm các phép E cũ vô nghĩa và không cho phép đổi nhãn cũ để điểm đẹp hơn.

## 10. Nguồn nghiên cứu và trạng thái công việc

[Ghi chú khoa học giấc ngủ](../outputs/research_next_steps_20261031/sleep_evidence.md) có tám nguồn và giới hạn áp dụng. Các bài dự báo 7 phút/va chạm chỉ là tham khảo về cách đặt đích: chưa tái lập và chưa đủ cơ sở chọn con số hiệu năng làm yêu cầu cho dự án. [Kho mã của bài về điện tim không tiếp xúc](https://github.com/InomedisInc/early-drowsiness-detection) đã mở được, nhưng dùng điện tim từ điện cực ghế, không phải mô hình chỉ camera chạy thẳng trên P4; tài liệu kho và bài còn có khác biệt mô tả nên chưa dùng làm nền triển khai.

Đã làm: kiểm 93 nhãn và nguồn, giữ bản sao, đối chiếu kết quả E cũ, nghiên cứu tài liệu, kiểm truy cập MRL và viết kế hoạch. Chưa làm: sửa nhãn của người dùng, huấn luyện lại, tải toàn bộ dữ liệu ngoài, xác nhận chính sách báo sớm, đo trên bo thật. Báo cáo này cập nhật kế hoạch; các báo cáo 13–16 giữ nguyên như hồ sơ lịch sử.


---

Cập nhật ngày **05/11/2026 (UTC+7)**: đọc [kế hoạch hợp nhất mắt–miệng, DMD và các nhánh thực hiện](18_ke_hoach_hop_nhat_mat_mieng_du_lieu_20261105.md). Bản mới đối chiếu kết quả đã có, ưu tiên kiểm miệng song song với mắt, kiểm DMD trước và thực hiện các nhánh không cần nhãn mới. Phần nội dung phía trên là hồ sơ tại ngày viết, được giữ nguyên. Công cụ chấm đã được đóng gói theo bàn giao 05/11; protocol và các gói A/B đang dùng giữ nguyên.
