> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Massoz 2018: phần đã đọc và có thể áp dụng

Nguồn chính: [Massoz, Verly & Van Droogenbroeck, Sensors 2018, 18(9), 2801](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/), DOI 10.3390/s18092801. Đã tái sử dụng phần đọc phương pháp, nhãn, đánh giá ở lượt trước và đối chiếu mã công khai trong lượt này. Không chỉ dựa vào phần tóm tắt của bài.

Mã được xác minh tại [commit 1b171710…](https://github.com/QMassoz/mts-drowsiness/commit/1b17171090311f7171d0ac37f9e9081700fb1d07), ngày 23/08/2018; mã cây thư mục là 1ef144712dda3bd6bba1b7638e9836a4ee11348b. Hai mã này khác nhau. [Bản lưu nguồn](massoz_source_version.json), [README tác giả](massoz_code/README.md), [mã chia lượt](massoz_code/crossval_main.lua). Chỉ lưu mã để đọc, không thực thi hoặc tải trọng số.

## Khác biệt quan trọng

| Thành phần | Massoz nguyên bản | Dự án hiện tại |
|---|---|---|
| Mục tiêu | Đặc trưng buồn ngủ quanh hiện tại, nhiều thang thời gian | Phản ứng chậm trong [t+30,t+60) |
| Quan sát | 60 giây chuỗi khoảng cách mí, 30 mẫu/giây, 1.800 giá trị mỗi mắt | 120 giây camera: 30 số mặt/đầu, thêm 6 số mắt từ 60 giây cuối |
| Mắt | Khoảng cách liên tục giữa mí, đơn vị pixel trong vùng mắt | Điểm phân loại nhắm mắt của ResNet18; bộ nhớ hiện có lấy khoảng 5 mẫu/giây |
| Đầu ra | Bốn thang 5, 15, 30, 60 giây | Một đích tương lai 30–60 giây |
| Nhãn | Phản ứng đã chuẩn hóa theo tốc độ nghịch đảo; dùng trung bình điều hòa ở các thang dài | Trung bình cộng thời gian phản ứng thô ≥450 mili giây |
| Chấm | Loại vùng nhãn 400–500 mili giây khi tính phân loại rõ hai lớp | Giữ cả vùng gần 450 nếu đủ điều kiện phản ứng |
| Chia người | 29 lượt; mỗi lượt 23 người học, 5 chọn mô hình, 1 đánh giá | 13 lượt giữ một người; chia nhóm người bên trong để chọn ngưỡng |

Các thang 5/15/30/60 không phải bốn mốc dự báo tương lai. Trong mã, các nhãn dài lấy vùng [t−15,t+3], [t−30,t+3], [t−60,t+3]; nhãn tức thời gắn với phản ứng tương ứng. Quy tắc chọn phản ứng giao cửa sổ cũng khác dự án. Không mang trực tiếp các nhãn này sang đích tương lai. [Mã tạo dữ liệu](massoz_code/datasets/eld2multid/dataset-build.lua).

Tên hàm có chữ median nhưng phép tính là **trung bình điều hòa = số phản ứng / tổng các nghịch đảo thời gian phản ứng**. Đây không phải trung vị, nên biến thể median450 trong dự án không tái hiện nhãn Massoz. Chuẩn hóa phản ứng có dạng 1 / (1/RT − tốc độ trung bình PVT1 của người đó + tốc độ trung bình quần thể). Mã tính mốc quần thể từ toàn bộ 29 người trước khi chia; không bê quy tắc này sang phép so dùng nhãn thô của dự án.

Bài đánh giá 82 lượt PVT của 29 người; phần phát hành rộng hơn có 88 lượt của 32 người ở mức chuỗi mí/phản ứng. Không có căn cứ coi chúng là đúng các hàng hoặc đúng tập người DROZY đang dùng. Bài còn có đối chứng 24 đặc trưng mắt, tức 6 loại tính ở 4 độ dài, dùng SVM tuyến tính (mô hình phân lớp bằng ranh giới tuyến tính). Đây là nguồn tham khảo cho đối chứng gọn, chưa được chạy ở đây.

Vì khác nhãn, dữ liệu và vùng được chấm, **không đặt 94,22% của bài cạnh 24/47 của dự án rồi kết luận hơn/kém**: 24/47 chỉ là tỷ lệ phát hiện lớp chậm, chưa phải độ đúng chung.

## Dữ liệu hiện có đủ đến đâu?

Có video mắt, mốc từng khung, phản ứng gốc, đặc trưng và chia người để chuẩn bị một biến thể dự báo. **Chưa có đầu vào khoảng cách mí tương đương bài gốc.** Điểm nhắm 0,9 không thể diễn giải thành mí cách nhau 0,9 pixel, cũng không thể lấy 1−điểm nhắm để coi là khoảng cách mí.

Các phiên trong lô kiểm có khoảng cách giữa khung nguồn điển hình 33 hoặc 66–67 mili giây, tương ứng xấp xỉ 30 hoặc 15 khung/giây. Nội suy thành 30 mẫu/giây không tạo thêm thông tin chuyển động mí; chuỗi điểm hiện có khoảng 5 mẫu/giây càng không thay thế được chuỗi gốc. Cần quy tắc mất khung/nội suy được chốt và báo riêng giới hạn nguồn 15 khung/giây.

Bộ đo khoảng cách mí của tác giả dùng ảnh mắt xám 24×24 và học hồi quy. README nêu thiếu dữ liệu MPIE để học lại nguyên bản; có trọng số công khai nhưng chưa được kiểm chạy ở máy này. Có thể nghiên cứu dùng bộ đo cố định đó hoặc một bộ đo hình học đã kiểm tra; phương án sau phải ghi là điều chỉnh.

Phần dự báo từ chuỗi có mã và dữ liệu công khai để nghiên cứu tái hiện, nhưng môi trường Torch7/CUDA cũ cần dựng hoặc chuyển mã và đối chiếu đầu ra. Tái hiện bài gốc và điều chỉnh cho dự báo là hai công việc riêng; **cả hai đều chưa huấn luyện trong lượt này**. [Thiết kế phép so sau kiểm chứng](PHUONG_AN_SO_SANH.md).
