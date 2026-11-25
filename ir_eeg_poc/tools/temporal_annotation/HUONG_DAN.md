# Bắt đầu: giải nén → mở → chấm → xuất JSON

1. Nhận đúng review_A.zip hoặc review_B.zip; hai người giữ gói riêng. Chọn “Giải nén tất cả” vào thư mục thường có quyền ghi, ví dụ Documents/Chấm video A. Không chạy ngay bên trong ZIP và không dùng thư mục đồng bộ chung cho hai máy.
2. Mở BAT_DAU.vbs bằng hai lần bấm. Nếu máy không cho chạy VBS, dùng BAT_DAU.cmd. Gói có Python và bộ giải mã kèm theo, không cần cài Python/Node, không cần Internet hoặc quyền quản trị. Mục tiêu Windows 64 bit + Chrome/Edge. Nếu báo lỗi, xem work/startup_error.txt. Không đổi reviewer.json để đổi người chấm.
3. Trình duyệt hiện người chấm, kiểm video/dữ liệu thời gian/quyền ghi. Chọn Hướng dẫn, đọc protocol_v0 rồi đến phiên “Luyện tập”. Luyện tập được thảo luận, không tính vào báo cáo độc lập. Chưa có nhãn người thật hoặc đáp án chuẩn được điền sẵn.
4. Trong bộ thử, chọn phiên rồi chấm theo thứ tự thời gian. Video hiển thị rõ đoạn mục tiêu 5 giây và tối đa 25 giây bối cảnh trước. Chọn O0/O1/O2 hoặc Không xác định kèm lý do, ghi chú nếu cần. Chọn mức sẽ dừng video và tự lưu nháp sau một khoảng ngắn. “Xác nhận hoàn thành” là thao tác riêng. “Lưu và sang đoạn tiếp” giữ nháp nếu chưa xác nhận, không tự hoàn thành. Màu chữ chỉ hỗ trợ: đọc cả thông báo lưu. Chỉ coi đã lưu khi có “Đã lưu ra ổ đĩa”.
5. Đọc định nghĩa ba mức trong hướng dẫn; không coi O0 là chắc chắn tỉnh. Một lần ngáp không tự động thành mức cao. KSS là thang buồn ngủ Karolinska: điểm tự báo đầu phiên khác điểm do người xem ước lượng. Đợt này tắt lượt 1–9 vì chưa có hướng dẫn đủ rõ.
6. Hoàn thành hết mức trong sáu phiên bộ thử rồi bấm “Khóa và nộp mức”. Ứng dụng tạo bản mức bất biến và mở lượt sự kiện. Ở lượt này xem toàn phiên, tìm biên, bấm “Xác nhận khung gốc”, chờ dòng xác nhận rồi lấy đầu/cuối. Khung gốc được giải mã từ MP4 nguồn, không phải ảnh ước đoán bằng cộng 1/tốc độ khung. Giây nguồn và giây MP4 được lưu riêng.
7. Sự kiện mắt gần khép kín/ngáp/gật đầu có thể cắt qua ranh 5 giây hoặc chồng nhau. Chọn bên mắt theo người được quay, độ chắc, ứng viên/xác nhận, hai cờ bị cắt đầu/cuối nếu cần. Nhấn “Lưu sự kiện”. Danh sách chỉ hiện sự kiện giao đoạn đang xem; chuyển đoạn không tạo bản trùng. Có nút sửa, hủy và hoàn tác, vẫn giữ lịch sử. Khung thiếu, mờ/che/quay/mất mặt ghi riêng, không suy thành mắt đóng.
8. Sau khi xem, xác nhận “Khoảng đã rà sự kiện” và chất lượng. Chỉ xác nhận phần đã thực sự xem; mặc định các ô lấy đoạn đang chọn. “Không nhìn được” khác “chưa rà”; không có hàng sự kiện chưa chứng minh không có sự kiện. Có thể mở lại một khoảng để sửa. Khi phạm vi sai, sửa đúng bản ghi cũ trước khi tạo xác nhận khác chồng lên nó.
9. Cuối buổi vào “Xuất / nhập”, chọn “Xuất tiến độ đang làm”. Tệp mới luôn nằm trong work/exports; liên kết tải thêm một bản qua trình duyệt. Khi xong cả mức và phạm vi rà của sáu phiên, chọn “Xuất bản hoàn tất độc lập”. Chỉ chuyển tệp JSON vừa tạo cho điều phối bằng kênh bạn tự chọn, không cần gửi lại video/HTML. Ứng dụng không tự gửi tệp cho ai.
10. Để nghỉ, chờ báo đã lưu và bấm “Tắt ứng dụng”. Đóng tab riêng không tắt chương trình lưu. Có thể dùng TAT_UNG_DUNG.vbs nếu đã đóng tab. Mở BAT_DAU.vbs để tiếp tục đúng phiên/đoạn. Mở thêm lần nữa dùng lại tiến trình của cùng kho, không tạo tiến trình thứ hai ghi chung.

## Sao lưu, đổi máy và lỗi lưu

Nhãn chính nằm trong work/annotations.sqlite3. Sau thao tác lưu có bản sao SQLite nhất quán ở work/backups, giữ tối đa 12 mốc theo phút; nhiều thao tác cùng phút dùng cùng một mốc. Bản JSON xuất là bản sao trao đổi quan trọng. Nếu lỗi ổ đĩa/mất kết nối, giao diện giữ bản nhập và báo chưa xác nhận lưu; không chuyển đoạn trước khi xử lý được. Kiểm dung lượng và quyền ghi, thử lưu lại. Nếu tab khác đã sửa nhãn, giữ lại ghi chú đang nhập rồi tải lại để xem bản mới; ứng dụng từ chối ghi đè lần sửa cũ.

Đổi máy: giải nén lại đúng gói A hoặc B vào thư mục mới, mở ứng dụng, chọn JSON tại Xuất/nhập; đọc phần xem trước đúng bộ/người/phiên bản rồi nhập. Nhập lại cùng bản không tạo trùng. Kho đã có nhãn khác sẽ báo xung đột; không tự chọn “bản mới nhất”. Giữ tệp xung đột để điều phối kiểm tra. Khi khôi phục toàn bộ tệp SQLite từ work/backups, tắt ứng dụng trước, giữ một bản sao work cũ, rồi thay annotations.sqlite3 bằng bản sao đã chọn (đây là bản do cơ chế backup SQLite tạo ra, không phải copy cơ sở dữ liệu đang mở).

## Người điều phối

Mở gói coordinator bằng BAT_DAU.vbs, nhập hai tệp hoàn tất A/B qua màn Xuất/nhập. Sau kiểm tra đúng bộ/phiên bản, chọn bản A, bản B và “Đối chiếu”. Bản tiến độ chưa hoàn tất được lưu nhưng không mở báo cáo đồng thuận độc lập. Có bảng A/B, chưa chấm/không xác định, tỷ lệ khớp, mức lệch và chỉ số đồng thuận có trọng số (weighted kappa). Khi dữ liệu ít hoặc chỉ một mức, chỉ số có thể không tính được hoặc không ổn định.

Sự kiện ghép một-một theo cùng loại/cùng bên, ưu tiên tỷ lệ giao/hợp thời gian lớn nhất (temporal IoU). Có thể chỉnh ngưỡng giao/hợp và dung sai biên; đây là tham số kỹ thuật, không phải chuẩn y khoa. Báo riêng ứng viên, chỉ A/B, lệch đầu/cuối. Bấm một mục để xem video, hai nhãn và ghi người kết luận, lý do, nội dung, trạng thái thống nhất/chưa giải quyết/không xác định. Nhãn độc lập không đổi. “Xuất báo cáo và kết luận” tải báo cáo JSON mới; bản lưu kết luận chính vẫn ở SQLite và bản sao của kho điều phối.

Thư mục private chỉ có ở gói điều phối, chứa bảng nối mã và điểm tự báo dùng khi chọn mẫu. Máy chủ không phục vụ private, mã nguồn, runtime, database hoặc video gốc trực tiếp qua URL. Gói A/B không chứa thư mục private. Không lấy bản đã cùng thảo luận để tính lại đồng thuận độc lập.

## Giới hạn phải nhớ

Đây là công cụ chấm thử, chưa chứng minh nhãn có giá trị khoa học/y khoa. Chỉ kiểm ghép video với dấu thời gian nguồn; chưa kiểm lại đồng bộ với điện não (EEG) trong nhiệm vụ này. Bản video xem đổi nén H264 và thời điểm trình chiếu theo nguồn, không thêm/bớt khung; video gốc giữ nguyên trong media. Phần thiếu khung là chưa quan sát được; không nội suy ảnh. Điểm kết thúc hợp lệ dùng dấu thời gian quan sát cuối, không suy thêm thời lượng sau khung cuối. Đoạn cuối ngắn được giữ để rà sự kiện.

Bộ này là phần phát triển theo lượt chia người số 0 của dự án cũ. Dự án cũ dùng nhiều lượt chia luân phiên; chưa có tập đánh giá cuối chưa từng sử dụng được xác lập trên toàn dự án. Không tuyên bố bộ này là kiểm định cuối, không tự tạo bộ học/dự báo từ nhãn.

## Chạy phát triển

Từ thư mục dự án, với Python 3.12 và PyAV 18.1.0 đã cài:

    python tools/temporal_annotation/launcher.py --bundle outputs/temporal_annotation_20261104/bundles/review_A

Kiểm tra phần mềm bằng dữ liệu giả riêng:

    python -m unittest discover -s tools/temporal_annotation/tests -v

Tạo lại dữ liệu và gói: chạy prepare.py rồi package.py trong tools/temporal_annotation. Không đổi dataset/protocol trên kho có nhãn. Cập nhật mã ứng dụng: tắt ứng dụng, sao lưu work, chỉ thay app và runtime tương thích, giữ reviewer.json, dataset, media, work. Thay dữ liệu/hướng dẫn cần bộ hoặc phiên bản mới cùng quy trình chuyển đổi có kiểm tra; không sửa ý nghĩa nhãn cũ.
