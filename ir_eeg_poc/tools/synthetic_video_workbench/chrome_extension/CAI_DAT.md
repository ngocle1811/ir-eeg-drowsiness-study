# Nối Flow trong hồ sơ Chrome đang dùng

Không nhập lại tài khoản vào cửa sổ có dòng “Chrome is being controlled by automated test software”. Google có thể từ chối đăng nhập ở cửa sổ đó. Tiện ích này dùng tab Flow bạn đã đăng nhập trong Chrome thường, không đọc hay chuyển cookie, mật khẩu hoặc các hồ sơ khác.

1. Mở Chrome thường, chọn **đúng hồ sơ đang có Google AI Pro** và mở Flow như bạn vẫn dùng.
2. Trong chính hồ sơ đó, mở `chrome://extensions`, bật **Developer mode** (chế độ nhà phát triển), bấm **Load unpacked** (tải tiện ích đã giải nén).
3. Chọn thư mục `D:\test_cam\ir_eeg_poc\tools\synthetic_video_workbench\chrome_extension`. Nếu dùng tệp ZIP tải từ tool, giải nén rồi chọn thư mục có `manifest.json`.
4. Mở `http://127.0.0.1:8766`, bấm **Nối tab Flow đang dùng** để lấy mã 6 số.
5. Quay về tab Flow, bấm tiện ích **Xưởng IR · Kết nối tab Flow**, nhập mã và chọn **Kết nối tab này**.

Mã dùng một lần trong 3 phút. Đã kiểm khởi động lại máy chủ mà vẫn giữ kết nối trong phiên Chrome hiện có. Máy chủ chỉ lưu mã băm của khóa ghép nối riêng của tool, ngoài repo và ngoài báo cáo; không lưu khóa đăng nhập Google. Bản ghép nối khôi phục có thời hạn 8 giờ. Khi đóng phiên Chrome, hết hạn khôi phục hoặc tab chuyển khỏi Flow, có thể cần nối lại bằng mã; tài khoản Google không cần đăng nhập lại. Có nút **Ngắt kết nối** trong tiện ích.

Quyền tiện ích: `activeTab` chỉ cho tab bạn chọn, `scripting` để thao tác giao diện của tab đó, `storage` giữ mã kết nối trong phiên Chrome và duy nhất địa chỉ máy chủ `http://127.0.0.1:8766`. Không có quyền cookies, history, passwords, debugger hoặc đọc mọi website.

Tiện ích không phải sản phẩm Google và chưa được đưa lên Chrome Web Store. Bạn cần tự xem và đồng ý nạp tiện ích cục bộ. Tool không tự cài vào hồ sơ đang có tài khoản. Đây là cầu dùng giao diện đang được phép truy cập; không tắt/chặn/che cơ chế bảo vệ của Google, không tự xử lý CAPTCHA, không gọi API nội bộ Flow.

**Mức kiểm ngày 11/11/2026:** đã tạo mới bằng chữ và ảnh mẫu cảnh được người dùng cho phép, đọc giá thật, nối đúng mã tài sản, tải và giải mã đầu ra 1280×720 / 8 giây. Đã kiểm lỗi Flow vẽ lại các ô cũ và xử lý chờ trong tab nền. Chưa kiểm khung đầu/khung cuối, vai trò động tác hoặc API trả phí. Nếu Flow đổi giao diện hoặc hiện thử thách xác minh thật, tool dừng và giữ tiến độ.

Khi mã tiện ích trên máy được cập nhật, mở popup trong đúng tab Flow và bấm **Áp dụng bản cập nhật · giữ kết nối** lúc tool đã dừng gửi và không còn khoản giữ chỗ. Popup đóng thì mở lại một lần. Chỉ khóa ghép nối của app được chuyển tạm tối đa 5 phút để nạp lại tiện ích, rồi xóa bản chuyển tạm; không đọc/chuyển khóa đăng nhập Google. Quyền tiện ích không tăng. Không làm bước cập nhật giữa một lần tạo video chưa rõ kết quả.

Sau khi nối, trở lại trang chính của tool. Trạng thái được cập nhật tự động; không cần làm lại các bước cài đặt mỗi lần. Giữ Chrome, tab Flow và máy chủ tool chạy trong lúc tạo. Tiện ích chỉ dùng cổng 8766 ở bản này.
