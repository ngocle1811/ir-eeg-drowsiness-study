> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](execution_v1/BAO_CAO_SO_SANH.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Trạng thái phép so Massoz–camera36

**Chưa có kết quả thực nghiệm và chưa khởi chạy huấn luyện.** Mã mạng đã được chuyển sang Python để kiểm tra, nhưng đầu vào chưa vượt qua điều kiện dùng cho phép so dự báo chỉ nhận quá khứ. Không có tác vụ huấn luyện chạy nền.

Người viết quyển có thể dùng [bảng và đoạn văn đã chuẩn bị](VIET_QUYEN_TRUOC.md). Để trống kết quả Massoz.

## Những việc thực sự đã làm thêm

1. Xác minh dữ liệu trùng nhau bằng mã kiểm tra nội dung Git (bao gồm kích thước và toàn bộ byte của tệp): 36/36 tệp phản ứng DROZY tương ứng với tệp trong kho tác giả; trong đó đủ cả 29 phiên dùng cho 217 mẫu của đồ án. Các mã người 9,10,11,12,13,14 ở DROZY lần lượt ứng với 11,12,13,14,16,21 ở kho Massoz; các mã 1–8 giữ nguyên. Đây là cập nhật mới so với báo cáo trước còn ghi chưa xác minh trùng người.
2. Tải 29 chuỗi mí mắt tương ứng và trọng số bộ đo mí từ commit đã khóa. Đối chiếu kích thước và mã nội dung của từng tệp với GitHub. Mỗi chuỗi có 18.000 hàng, 2 cột và không có số không hữu hạn. Không tải hoặc dùng trọng số mô hình buồn ngủ để chấm.
3. Đọc lại toàn văn, mục 5.1–5.2: bộ đo mí được học có dùng ảnh của 11 người trong chính tập buồn ngủ; 2 người khác chọn mô hình và 3 người chấm bộ đo mí. Bộ đo mí này được dùng chung cho các lượt chia người của mạng buồn ngủ. Vì vậy việc chỉ giữ người ngoài khi học mạng dự báo không đủ chứng minh toàn hệ thống chưa từng học hình ảnh của họ. Danh tính tương ứng của 16 người ở bộ đo mí chưa được xác minh.
4. Chuyển đồ thị tính của trọng số bộ đo mí sang PyTorch; so với phép tính NumPy độc lập trên 3 đầu vào số giả lập. Sai khác đầu ra lớn nhất khoảng 0,000000612. Đây là kiểm phép tính, **không phải kiểm độ chính xác đọc mắt trên ảnh thật**, và chưa đối chiếu trực tiếp đầu ra Torch7.
5. Viết mã cấu trúc Massoz nhiều thang và bản dự kiến Forecast120 dùng hai đoạn 60 giây chung bộ trích. Kiểm hình dạng đầu ra và đường truyền đạo hàm, không cập nhật trọng số, không học nhãn. Bản dự kiến có 284.177 tham số; không phải mô hình đã được huấn luyện.

Minh chứng: [ánh xạ 29 phiên](development_session_mapping.json), [đối chiếu 36 tệp](rt_identity_all_ids.json), [tệp tải và mã kiểm tra](download_manifest.json), [kiểm chuỗi mí](published_sequence_audit.json), [kiểm mã chuyển](port_verification.json).

## Chỗ còn thiếu trước một phép so công bằng

| Đường triển khai | Đã có | Còn thiếu và ảnh hưởng |
|---|---|---|
| Dùng chuỗi mí tác giả phát hành | Đủ 29 chuỗi, dữ liệu phản ứng trùng hoàn toàn, quy ước chỉ số 30 mẫu/giây trong mã tác giả | Tệp chuỗi không chứa ánh xạ từng giá trị về khung nguồn hay cách xử lý mất khung. Video gốc có phiên khoảng 15 và 30 khung/giây trong khi mọi chuỗi đều đủ 18.000 giá trị. Chưa kiểm được việc tạo giá trị sát t có lấy ảnh sau t hay không. Tương quan với điểm nhắm hiện có chỉ hỗ trợ tính tương ứng, không chứng minh tính nhân quả theo thời gian. |
| Tự đo lại từ video bằng trọng số tác giả | Có trọng số, mã kiến trúc và kiểm phép tính | Chưa phục hồi giá trị trung bình ảnh dùng để chuẩn hóa đúng trọng số này. Mã xây dữ liệu tính trung bình từ tập học; con số 0,458956... trong dataset-load.lua thuộc một khai báo có chú thích khác và không được hàm preprocess sử dụng. Không tự coi đó là trung bình đã xác minh. Cách cắt/chuẩn hóa ảnh và chất lượng đầu ra trên ảnh thật cũng cần đối chiếu. |
| Khẳng định toàn hệ thống đánh giá người chưa từng được học | Có cách chia người cho mạng dự báo | Bộ đo mí có dùng ảnh trong tập buồn ngủ và được chia riêng; chưa có ánh xạ danh tính để loại trùng. Phải giới hạn kết luận ở mạng dự báo với bộ đo cố định, hoặc xây bộ đo từ nguồn độc lập. |

Bài gốc còn nêu khả năng nội suy hoặc ngoại suy vị trí mắt khi phát hiện lỗi; không có căn cứ mặc định cách tạo chuỗi phát hành chỉ dùng các khung quá khứ. Không khẳng định chuỗi đã nhìn tương lai; hiện là **chưa kiểm được**, khác với lỗi đã chứng minh.

[Massoz 2018, mục 4.1, 5.1–5.2 và 6.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/); [mã xây đầu vào bộ đo mí](https://github.com/QMassoz/mts-drowsiness/blob/1b17171090311f7171d0ac37f9e9081700fb1d07/datasets/ieye2eld/dataset-build.lua).

## Bước tiếp theo và điều kiện đi tiếp

- Chọn đầu vào có thể truy về đúng khung nguồn và chứng minh không dùng ảnh sau t. Có thể cần tái trích từ video bằng một bộ đo khác đã kiểm; khi đó phải ghi rõ phần thay đổi so với Massoz.
- Kiểm ảnh mắt thật và xác định quy tắc mất khung, chuẩn hóa, đối tượng đã tham gia học bộ đo.
- Sau khi đạt mới khóa một cấu hình học và chạy phép so trên đúng giao các mẫu, cùng nhãn, cùng người và cùng quy tắc ngưỡng với camera36.
- Nếu chỉ chạy trên chuỗi tác giả ngay lúc này, đó là phép thăm dò trên biểu diễn xử lý sẵn; chưa đủ làm bằng chứng dự báo chỉ nhận quá khứ. Lượt này chưa chạy phép đó để tránh lẫn với phép so chính.

Những điểm thiếu trên nằm ở giao thức nghiên cứu và nguồn đầu vào, không phải yêu cầu xin phép từ skill. Không tự sửa nhãn, dữ liệu gốc, các kết quả cũ hoặc gọi lại prepare.py.

