# LUNA1 — Nguồn công khai cho PoC camera IR/EEG

Ngày: **21/10/2026**, Asia/Bangkok. Vai trò Luna, dùng model mặc định. Đã đọc báo cáo 01–06, `config.json` và [đối chiếu pipeline](research_doi_chieu_pipeline.md). Đây là nghiên cứu tài liệu và đề xuất; **chưa tải dataset, chưa gửi liên hệ, chưa chạy thí nghiệm mới, chưa sửa code**.

## Quyết định đề xuất

Ưu tiên một thử nghiệm tiền huấn luyện **UTA-RLDD → tinyCNN hiện tại**, rồi so sánh A/C cùng khởi tạo. Đây là lựa chọn thực dụng vì có video toàn mặt, định danh người và nhãn ba trạng thái; hiệu quả chuyển RGB→IR vẫn chưa biết. **MRL Eye** đứng sau, dành cho tác vụ mắt IR riêng. **SEED-VIG không bổ sung cặp camera–EEG** theo gói dữ liệu được mô tả; **S³VE chưa phù hợp ngân sách và nhãn mục tiêu**. Không có nguồn nào dưới đây đã được xác nhận sẽ cải thiện F1 hiện tại.

Baseline trong [báo cáo 06](06_ket_luan.md): A=0,527, B=0,571, C=0,513; C thắng 2/6 cặp. Dữ liệu chỉ 14 người, 28 phiên, 3.211 cửa sổ; 5 người chỉ có một lớp theo đối chiếu parent. Camera IR đã có, EEG chưa có. Vì vậy, tăng dữ liệu camera và kiểm tra lợi ích EEG là hai câu hỏi phải đo riêng.

## Bốn ứng viên đã xác minh nội dung nguồn

“Đã xác minh” dưới đây nghĩa là đọc được trang mô tả/bài nghiên cứu/repo gốc, **không có nghĩa đã nhận quyền hoặc kiểm tra archive**. Điều kiện sử dụng chưa công bố rõ được để là chưa rõ.

| Nguồn | Người, cảm biến, nhãn | Đồng bộ và quyền truy cập | Quyết định cho A/C |
|---|---|---|---|
| **UTA-RLDD** | 60 người, 180 video RGB, khoảng 30 giờ. Tự ghi bằng điện thoại/webcam. Nhãn tự báo cáo theo video: alert/low vigilant/drowsy. | Không có EEG trong mô tả. Trang tác giả trỏ Google Drive; tổng dung lượng công bố 111,3 GB. Chưa kiểm tra quyền đọc thư mục hoặc tệp. Không thấy giấy phép tái sử dụng chuẩn; chỉ 36/60 người cho phép công bố ảnh mặt. [Trang tác giả](https://sites.google.com/view/utarldd/home). | **Ưu tiên 1** cho tiền huấn luyện biểu diễn toàn mặt, chung cho A/C. Không tăng số cặp distillation. |
| **MRL Eye** | 37 người, 84.898 ảnh mắt **IR**, ba loại sensor. Nhãn mở/đóng mắt; có metadata kính, phản xạ, ánh sáng. | Trang phòng lab có liên kết tải. Không mô tả EEG hoặc chuỗi timestamp để dựng cửa sổ 5 giây. Không thấy điều khoản giấy phép cụ thể trên trang đã đọc. [MRL chính thức](https://mrl.cs.vsb.cz/eyedataset.html). | **Ưu tiên 2**, chỉ khi thử nhánh crop mắt riêng. Ảnh mắt khác crop toàn mặt 32×32 hiện tại; không ghép ảnh rời thành video giả. |
| **SEED-VIG** | 23 người theo bài có đồng tác giả phát triển dữ liệu. EEG/EOG và eye tracking trong mô phỏng lái xe; nhãn PERCLOS liên tục. Gói mô tả gồm đặc trưng EEG, EEG trán, EOG, nhãn; không liệt kê video mặt RGB/IR. [Mô tả chính thức](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html), [bài của nhóm tác giả, mục II-A](https://weilongzheng.github.io/publication/wu2020multimodal/wu2020multimodal.pdf). | Các đặc trưng được căn theo mẫu/nhãn; chưa có kiểm chứng timestamp camera vì không có video mặt được xác nhận. Cần hồ sơ và license; không phải tải tự do tức thì. | **Không chọn cho A/C vòng đầu**. Có thể nghiên cứu EEG riêng về sau, nhưng chưa thể dùng như teacher KSS của DROZY. |
| **S³VE / SACD** | Bài công bố 105 người, 154.573 clip, hơn 1.100 giờ **IR+EEG đồng bộ**, nhãn sleep stage. Bối cảnh ngủ bệnh viện khác người ngồi trước camera. [Bài gốc](https://arxiv.org/html/2208.05814v1). | Repo liệt kê EEG, **IR video features**, labels, pretrained weights; cần email thông tin cơ quan/mục đích và được duyệt để nhận mã Baidu. Chưa xác nhận cấp raw video hoặc license tái sử dụng. [Repo tác giả](https://github.com/SPIresearch/SACD). | Có đúng cặp đa phương thức trong nghiên cứu gốc, nhưng **loại khỏi vòng đầu**: sai tác vụ, đặc trưng có sẵn không phải đầu vào 5×32×32, trọng số encoder không mặc nhiên nạp được vào tinyCNN. |

SEED hiện hướng dẫn điền license, gửi hồ sơ, rồi nhận liên kết/mật khẩu sau duyệt ở [trang truy cập](https://bcmi.sjtu.edu.cn/home/seed/downloads.html). [Form chính thức](https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form/) yêu cầu email cơ quan và upload license. Liên kết license được form trỏ tới không đọc được trong phiên; vì vậy **chưa xác minh toàn văn điều khoản hiện hành**, không lấy hướng dẫn email cũ làm quy trình hiện tại.

## Hai ứng viên dừng ở bước sàng lọc

- **NTHU-DDD:** [trang dataset gốc](https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/) trả 502 khi thử HTTPS/HTTP và trang index. Không xác nhận được tại nguồn gốc số người, loại camera từng điều kiện, diễn hành vi, schema nhãn và license trong phiên này. Chưa xếp vào nguồn sẵn triển khai; không thay bằng bản Kaggle đổi nhãn “drowsy/notdrowsy”. Nếu kiểm tra lại được, cần xác nhận protocol trước khi cân nhắc chuyển học.
- **YawDD:** [trang tác giả](https://www.site.uottawa.ca/~shervin/yawning/) xác nhận chuyển sang IEEE DataPort, tải miễn phí với tài khoản IEEE miễn phí. Trang DataPort bị robots chặn, PDF tác giả thử mở trả 404; chưa xác minh đủ số người, modality, nhãn, đồng bộ và license. Không dùng các số từ snippet làm bằng chứng đã kiểm tra dữ liệu. Chưa đưa vào kế hoạch huấn luyện.

Giữ phạm vi ở bốn nguồn xác minh và hai nguồn còn thiếu bằng chứng; không cần khảo sát thêm trước khi Astra phản biện.

## Những phép chuyển nhãn cần bác bỏ

UTA dùng mã **0/5/10** cho ba lớp, không phải điểm KSS cá nhân. Theo trang tác giả, alert dựa mức 1–3, low vigilant mức 6–7, drowsy mức 8–9. Không gom low vigilant thành thấp hoặc cao: nó cắt ngang quy tắc DROZY bỏ KSS6, giữ KSS7 cao. Đề xuất giữ nguyên ba lớp ở tiền huấn luyện; thay đầu phân loại khi fine-tune.

MRL gán trạng thái mắt, không gán KSS. Một ảnh nhắm mắt không đủ xác nhận buồn ngủ cao, microsleep hoặc giai đoạn ngủ. SEED gán PERCLOS, không phải KSS; dữ liệu EEG/EOG không thay cho video mặt. S³VE gán giai đoạn ngủ, không phải mức tự đánh giá tỉnh/buồn ngủ. Hành vi được yêu cầu diễn, nếu nguồn nào có, phải giữ cờ riêng và không làm test chứng minh buồn ngủ tự nhiên.

Đổi RGB sang xám chỉ đổi biểu diễn màu, không tạo cảm biến IR. Thứ tự ưu tiên trên là **suy luận lựa chọn kỹ thuật**, chưa phải kết quả chuyển miền. Không ghép EEG của SEED/S³VE với video UTA, MRL hoặc camera tự thu; không sinh EEG giả.

## Thí nghiệm đầu tiên đề xuất, chưa thực hiện

1. **Giới hạn nguồn:** sau khi quyền sử dụng phù hợp được xác nhận, lấy một phần UTA có định danh người. Ngân sách khởi đầu 30 người: 24 train, 6 validation nguồn; tối đa 2 phút liên tục/video/lớp/người, vị trí đoạn chốt trước. Khoảng 2.160 cửa sổ 5 giây trước QC; đây là ngân sách CPU thực dụng, **không phải power calculation**. Chưa biết dung lượng phần video cần lấy; không giả định phải lấy toàn bộ 111,3 GB.
2. **Giữ kiến trúc:** cắt toàn mặt, xám, năm frame đúng thứ tự trong 5 giây, 32×32. Dùng cùng ba Conv/ReLU/pooling của PoC; đầu tiền huấn luyện ba lớp. Chia người trước trích frame. Chọn checkpoint bằng validation nguồn; chỉ thử một recipe cố định, không tìm kiếm nhiều backbone. Ngân sách gợi ý 12 epoch, batch64, CPU4 threads theo config, chưa cam kết runtime.
3. **Tạo cặp công bằng:** lưu checkpoint tiền huấn luyện theo seed11/29; thay đầu ba lớp bằng đầu KSS hai lớp. Trong từng seed, A và C nhận **bản sao cùng trọng số backbone và cùng đầu mới**. Chạy bốn ô A-random, C-random, A-pretrain, C-pretrain, cùng dữ liệu fine-tune, normalization, batch order và ngân sách. Nếu dùng camera tự thu để fine-tune, cả A/C cùng được dùng phần development đó.
4. **Tách tác dụng:** A-pretrain−A-random đo ích lợi khởi tạo cho camera; C-pretrain−A-pretrain đo phần thêm của EEG với cùng khởi tạo. Distillation vẫn chỉ dùng cặp DROZY thật, teacher OOF theo người. Nguồn video-only không có loss EEG. Importer/schema và các kiểm tra bắt buộc dẫn chiếu [memo pipeline](research_doi_chieu_pipeline.md); đây chưa là tính năng code sẵn chạy.
5. **Khóa đánh giá:** DROZY đã xem là development khi tiếp tục lựa chọn; không đổi tên test cũ thành độc lập. Chốt recipe/ngưỡng trước khi mở **test người mới** trên camera IR. Không dùng ảnh người test kể cả tiền huấn luyện không nhãn. Báo Macro-F1, recall cao, báo nhầm và chênh lệch A/C theo người; kết quả nguồn RGB không thay cho kết quả IR mục tiêu. Nếu chưa có test mới, chỉ báo kết quả thăm dò development.

Mô hình triển khai vẫn giữ 3.890 tham số sau thay đầu hai lớp; tiền huấn luyện không tự thêm chi phí suy luận. Khả năng ONNX/ESP-DL hiện có được mô tả ở [báo cáo 05](05_trien_khai.md), nhưng phải chuyển đổi/kiểm tra lại trọng số mới. Chưa có số đo RAM/latency P4 hay detector IR; không suy từ runtime laptop.

## Điểm cần Astra phản biện

Ưu tiên UTA dựa trên độ phù hợp **đầu vào toàn mặt và khả năng thử gọn**, dù lệch phổ RGB→IR; MRL khớp IR nhưng lệch vùng ảnh. Cần phản biện liệu lợi ích mong đợi có đáng chi phí chuẩn bị nguồn hay nên ưu tiên ngay IR tự thu có nhãn. Với thiết bị hiện có, video IR mới giúp kiểm tra camera và so sánh A/C ở miền đích, nhưng không tạo thêm cặp EEG hoặc cho phép đánh giá B trên người mới. Nếu license hoặc crop nguồn chưa rõ, giữ nhánh này ở trạng thái đề xuất; không hứa tăng F1 hay mở rộng tìm kiếm vô hạn.
