# Công cụ chấm diễn biến video cục bộ

Người chấm: dùng gói portable tại `outputs/temporal_annotation_20261104/bundles/`, đọc `HUONG_DAN.html`, giải nén rồi mở `BAT_DAU.vbs` (hoặc `BAT_DAU.cmd`). Không cần cài Python/Node cho người nhận. Gói có mã A/B cố định, kho SQLite riêng và cùng bộ dữ liệu.

Phần giao diện thật chưa được xác nhận qua trình duyệt trong phiên triển khai, do công cụ điều khiển dừng vì không xác định được URL. Xem `KIEM_TRA_GIAO_DIEN_THU_CONG.md`; không coi kiểm logic mô phỏng là kiểm trực quan.

## Phát triển từ thư mục dự án

Yêu cầu Python 3.12, PyAV 18.1.0. Pillow chỉ cần cho tạo bảng ảnh kiểm dữ liệu; Node chỉ dùng nếu chạy phép kiểm logic JavaScript, không phải phụ thuộc của ứng dụng.

```text
python tools/temporal_annotation/prepare.py --no-packages
python tools/temporal_annotation/package.py
python tools/temporal_annotation/launcher.py --bundle outputs/temporal_annotation_20261104/bundles/review_A
```

`prepare.py` chỉ đọc DROZY, giải mã mọi khung của bộ được chọn, tạo bản xem H264 với thời điểm khung theo cột elapsedtime nguồn, kiểm lại số khung và tất cả thời điểm sau mã hóa. Không nội suy ảnh. `package.py` tải bản Python embedded chính thức nếu chưa có trong build_cache, chép PyAV đã có và tạo ba ZIP. Chỉ tải chương trình vào máy, không tải video ra ngoài. Mọi dữ liệu điều phối ngoài thư mục được máy chủ người chấm phục vụ.

```text
python -m unittest discover -s tools/temporal_annotation/tests -v
node --check tools/temporal_annotation/web/app.js
node tools/temporal_annotation/tests/test_frontend.cjs
python tools/temporal_annotation/verify_delivery.py
python tools/temporal_annotation/verify_http_roundtrip.py
```

Phép kiểm dùng nhãn giả trong thư mục tạm/verification riêng, không tạo bản chấm hoàn tất giả trên bộ video thật. `verify_delivery.py` dùng runtime kèm gói với PATH trống; kiểm tại cùng máy Windows, không thay cho máy Windows mới hoàn toàn. `verify_http_roundtrip.py` cần portable_checks.json còn đúng đường dẫn bản sao kiểm tra, tạo đúng một bản nháp trống có ghi chú dữ liệu giả để kiểm lưu/khôi phục, không phải nhãn thật.

Cấu trúc: core.py giữ quy tắc dữ liệu, transaction SQLite, lịch sử, backup, import/export và đối chiếu; server.py chỉ phục vụ đường dẫn cho phép trên 127.0.0.1; launcher.py giữ khóa tiến trình của kho; web/ không phụ thuộc thư viện bên ngoài. Bộ thử cố định sáu phiên bốn người, luyện tập một người riêng. Đọc selection.json của gói điều phối để biết giới hạn chia người: chưa có tập cuối chưa từng được sử dụng trên toàn dự án cũ.

Trước khi thay dữ liệu/hướng dẫn phải tạo phiên bản/bộ mới; không chỉnh manifest hoặc reviewer.json trên kho đã có nhãn. Sửa mã ứng dụng tương thích: tắt chương trình, giữ bản sao work, chỉ thay app/runtime, giữ dữ liệu và danh tính. Chưa có bộ chuyển đổi tự động giữa các schema không tương thích; import từ chối thay vì đoán.
