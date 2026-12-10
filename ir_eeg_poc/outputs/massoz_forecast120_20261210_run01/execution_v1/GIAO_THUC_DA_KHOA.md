# Giao thức phép so đã khóa trước kết quả

Mục tiêu là so camera36 với hai biến thể dự báo dựa trên cấu trúc nhiều thang của Massoz 2018. Đây không phải tái hiện kết quả phân loại quanh hiện tại của bài gốc.

## Đầu vào và phần thay đổi

- **GEOMETRIC120, phép so chính có kiểm tra quá khứ:** lấy trung bình hai khoảng cách Euclid giữa cặp điểm mí trên–dưới của mỗi mắt. Chuẩn hóa kích thước theo 70 / độ rộng lớn nhất của bộ điểm mặt, dựa trên công thức hình học trong mã xây dữ liệu tác giả. Dùng bộ định vị điểm mặt đã khóa của dự án. Đây không phải bộ hồi quy khoảng cách mí bằng mạng CNN của Massoz.
- **AUTHORSEQ120, phép đối chiếu bổ sung:** dùng chính chuỗi mí tác giả công bố, ghép phiên qua toàn bộ nội dung tệp phản ứng. Chưa có ánh xạ từng giá trị về khung gốc, và bộ đọc mí có thể đã học ảnh của người được chấm. Kết quả nhánh này chỉ là thăm dò trên biểu diễn xử lý sẵn; không đủ chứng minh dự báo chỉ dùng quá khứ của toàn hệ thống.
- Không cần đoán trung bình ảnh của trọng số bộ đọc mí: hai nhánh trên không thực thi bộ đọc ảnh đó. Không dùng trọng số mạng buồn ngủ đã học sẵn.
- Hình học lấy mốc từng khung từ bảng nguồn thật; lưới 30 lần/giây giữ quan sát gần nhất không muộn hơn mốc lưới và không cũ quá 0,10 giây. Quan sát thực của bộ điểm phần lớn khoảng 15 lần/giây. Giữ lại giá trị trên lưới không tạo thêm thông tin.
- Cửa sổ quan sát [t−120,t); tách hai đoạn 60 giây. Dùng chung bộ trích gồm các nhánh 5/15/30/60 giây, nối biểu diễn theo thứ tự, rồi một đầu phân loại nhãn tương lai. Kiến trúc có 284.177 tham số, khởi tạo mới.
- Hai mắt được trừ trung vị riêng trong [0,120) của đúng phiên tham chiếu cá nhân camera đang dùng. Không coi phiên tham chiếu là tỉnh táo. Mốc này đã sẵn có trước mọi thời điểm chấm.
- Mỗi đoạn 60 giây cần ít nhất 80% vị trí đủ quan sát và không khoảng mất nào quá 2 giây. Giá trị thiếu được điền bằng trung bình của nhóm học; trung bình và độ lệch chuẩn cũng chỉ tính trên nhóm học.

Sau quy tắc chất lượng, còn 215/217 thời điểm: 47 chậm, 168 không chậm và 18 mới chuyển chậm. Hai thời điểm mất chuỗi dài là F30_6-1_t480 và F30_6-1_t540. Cả ba nhánh được học và chấm trên cùng danh sách 215; không chọn mẫu theo kết quả mô hình.

## Nhãn, chia người và học

Giữ nguyên nhãn và nhật ký phản ứng của nghiên cứu: trung bình phản ứng hợp lệ ≥450 mili giây trong [t+30,t+60). Không xóa phản ứng dài hoặc thay nhãn. Các bất đồng với bộ dò cạnh kích thích bằng ngưỡng cố định chưa chứng minh CSV sai; không dùng chúng để tự sửa dữ liệu. Tập đạt quy tắc đồng bộ nghiêm cũ chỉ làm phân tích độ nhạy riêng.

13 lượt, mỗi lượt giữ một người ngoài; 12 người còn lại chia ba nhóm như camera36. Ngưỡng tối đa hóa tỷ lệ phát hiện với báo nhầm trên vòng trong ≤20%, hòa thì ưu tiên ít báo nhầm và ngưỡng cao hơn.

Camera: hồi quy logistic C=0,3 và cân bằng lớp/người đúng mã cũ, học lại trên 215 mẫu. Hai mạng: một cấu hình Adam, tốc độ học 0,0016029, lô 32, dropout 0,7; khởi tạo gốc 106, được xác định theo danh sách người học. Không dò cấu hình hoặc chọn một lần khởi tạo đẹp.

Tối đa 60 vòng; dừng khi 10 vòng liên tiếp không giảm sai số trên nhóm chọn mô hình bên trong. Mô hình cuối học toàn nhóm học ngoài với số vòng là trung vị ba số vòng tốt nhất bên trong. Người chấm ngoài không được dùng chọn số vòng hoặc ngưỡng. Giới hạn 60/10 khác bài gốc 200/20, được khóa trước kết quả vì đây là phép so thăm dò nhỏ trên CPU.

## Kiểm tra và cách diễn giải

217 phép tái tạo sau khi xóa dữ liệu tương lai đều khớp chuỗi hình học. Chạy lại bộ định vị trên riêng từng ảnh của 48 ảnh đã kiểm: toàn bộ điểm lưu khớp chính xác. Đã xem hai trang ảnh điểm mí; có xu hướng khoảng cách giảm khi mí hạ, nhưng mắt gần khép vẫn có thể cho khoảng cách 2–4 pixel. Đây là giới hạn của ước lượng hình học, không phải nhãn người thật. Không khẳng định đo chính xác chớp mắt hoặc ngủ sinh lý.

Báo riêng phát hiện chậm, báo nhầm, mới chuyển chậm, khả năng xếp hạng (AUC), độ đúng cân bằng, từng người và số mất đầu vào. Khoảng bất định 95% lấy lại nguyên người 10.000 lần, ghép cặp trên cùng mẫu. Phân tích đồng bộ nghiêm chỉ đổi hàng được chấm và hàng chọn ngưỡng theo cùng quy tắc cho mọi nhánh; không được mô tả thành đã học lại trên dữ liệu lọc.

13 người đã tham gia phát triển nhiều lần, một lần khởi tạo và ít mẫu chậm: đây là kết quả thăm dò. Khác đầu vào, bộ đọc mắt, hiệu chỉnh và lịch sử khiến chênh lệch không thể quy riêng cho kiến trúc. Không dùng kết quả để tuyên bố vượt Massoz nguyên bản hoặc mức 94,22% công bố.

[Bài Massoz 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/); [mã tác giả tại phiên bản đã khóa](https://github.com/QMassoz/mts-drowsiness/tree/1b17171090311f7171d0ac37f9e9081700fb1d07).
