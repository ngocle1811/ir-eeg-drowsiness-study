# Các phép kiểm giao diện còn cần xác nhận

Trạng thái: CHƯA CHẠY TRONG TRÌNH DUYỆT THẬT. Công cụ điều khiển trình duyệt của phiên triển khai dừng với thông báo không xác định được URL hiện tại trên Windows đủ chắc chắn để áp dụng chính sách. Không có ảnh chụp giao diện thật được tạo. Kiểm cú pháp JavaScript và kiểm logic bằng mô phỏng không thay cho các bước dưới đây.

Mục đích: xác nhận điều khiển phát, bố cục và thao tác thật. Dùng bản sao gói trong thư mục verification, ghi “DỮ LIỆU GIẢ KIỂM PHẦN MỀM” trong mọi ghi chú kiểm tra. Không dùng kho sẽ đưa cho A/B để thử nhãn. Không điền các bản hoàn tất giả trên bộ video thật. Để thử đầy đủ luồng khóa mức/đối chiếu, dùng bộ dữ liệu giả trong tests/test_annotation.py.

| Việc làm | Điều kiện đạt | Trạng thái |
|---|---|---|
| Mở BAT_DAU.vbs, sau đó mở thêm lần nữa | Trang hiện đúng người, dùng lại tiến trình; không hiện cửa sổ chương trình phụ | Chưa kiểm qua thao tác hai lần bấm; tiến trình/khóa đã kiểm bằng lệnh |
| Màn 1366×768, phóng trang 100% | Đọc được chữ, video/form sử dụng được, không mất nút; Tab có viền rõ | Chưa kiểm |
| Cùng màn, phóng trang 125% | Có thể cuộn đến mọi điều khiển, không phải cuộn ngang | Chưa kiểm |
| Màn 1920×1080 ở 100% và 125% | Video rõ, ba cột hợp lý, không chồng form | Chưa kiểm |
| Phát, dừng, phát lại, xem 25 giây trước | Đúng mục tiêu/bối cảnh, dừng ở cuối mục tiêu khi chấm mức | Chưa kiểm |
| Tua bằng thanh thời gian, đổi tốc độ 0,25/0,5/1 | Ảnh đổi đúng vị trí, không báo xác nhận khung khi đang tua | Chưa kiểm |
| Xác nhận khung gốc, bước trước/sau rồi I/O | Chờ ảnh tải xong mới lấy được biên, hai biên thuộc ảnh đang hiển thị | Chưa kiểm; giải mã khung qua máy chủ đã kiểm |
| Phóng mắt/miệng, bấm tâm, đặt lại | Không lệch giao diện, đặt lại đầy đủ khung | Chưa kiểm |
| Nhập ghi chú có dấu, bấm 1/2/3/U/R/Space trong ô | Chỉ nhập chữ, không chọn nhãn/điều khiển phát | Chưa kiểm thật; logic chặn phím đã kiểm mô phỏng |
| Chọn unknown không lý do, hoàn thành đoạn chưa chọn mức | Lỗi sát ô, giữ nguyên bản nhập | Chưa kiểm thật; điều kiện và logic đã kiểm tự động |
| Lưu, đổi đoạn, đóng/mở và xuất/nhập qua nút | Còn nhãn, đúng người, thông báo lưu khớp máy chủ | Chưa kiểm qua nút; toàn bộ chu trình qua máy chủ đã kiểm |
| Tạo sự kiện/nháp dở, đổi đoạn/phiên, mở lại | Không mất nháp; một sự kiện xuyên mốc 5 giây không bị nhân đôi | Chưa kiểm thật; kho và logic đã kiểm |
| Nhập hai bản giả hoàn tất, xem bất đồng và ghi kết luận | Hai nhãn cạnh nhau, xem được video, kết luận giữ riêng | Chưa kiểm thật; bộ tính và kho đã kiểm bằng dữ liệu giả |

Khi kiểm xong, ghi tên trình duyệt, phiên bản, kích thước vùng hiển thị, mức phóng, ngày kiểm và ảnh chụp thực tế. Không đổi cột “chưa kiểm” thành “đạt” chỉ vì mã nguồn có chức năng.
