# Kế hoạch so sánh hai luồng camera và cải tiến công cụ sinh–duyệt dữ liệu

Ngày lập 12/11/2026, giờ Việt Nam. Workspace `D:\test_cam`.

Đây là kế hoạch bàn giao để Codex thực hiện. Các thay đổi phần mềm, phép học và số đo mới trong tài liệu đều là việc cần làm. Các kết quả cũ được dẫn nguồn ở cuối để đối chiếu.

## 1. Làm trước mắt

1. Gửi Phong danh sách thông tin ưu tiên ở mục 3. Có thể nhận từng phần ngay khi có.
2. Cho Codex thực hiện đợt đầu gồm kiểm kê hiện trạng, chốt thiết kế phép so, cải tiến lưu trữ và giao diện duyệt, rồi chạy kiểm kỹ thuật bằng dữ liệu hiện có.
3. Dùng kết quả để chọn những đoạn cần duyệt thêm hoặc tình huống cần sinh bổ sung. Lô có sẵn được ưu tiên khai thác trước khi mở rộng.
4. Khi nhận đúng mô hình và đầu ra của Phong, nối vào cùng bộ video, kiểm chất lượng rồi đo trên bo.

Thiếu PFLD chỉ làm phần chạy/so PFLD chờ đầu vào. Kiểm kê, nhãn chung, nhánh ảnh, thiết kế đánh giá và cải tiến tool vẫn làm được. Thiếu bo chỉ làm số đo trên bo chờ thiết bị. Mỗi phần có trạng thái và lý do riêng.

Mục tiêu cần trả lời gồm ba câu hỏi.

- Luồng nào nhận biểu hiện và phục vụ cảnh báo tốt hơn trong giới hạn tài nguyên thực tế?
- Dữ liệu sinh có giúp giảm lỗi trên người thật được giữ ngoài phần học không?
- Những tình huống nào cần bổ sung tiếp, bằng video thật, video sinh hay biến đổi cục bộ?

## 2. Phạm vi và các phương án cần so

### 2.1. Hai luồng chính

| Phương án | Đường xử lý phần mắt | Việc cần xác minh |
|---|---|---|
| Luồng tọa độ | Camera → bộ tìm mặt thực tế của Phong → PFLD → độ mở mắt và dấu thiếu → xử lý theo thời gian | Đúng phiên bản PFLD, số/thứ tự điểm, chất lượng điểm và cách chọn ngưỡng |
| Luồng ảnh | Camera → YuNet → vùng mắt → ảnh đầu vào nhỏ → mô hình nhận mắt → xử lý theo thời gian | Cách cắt đang dùng, kích thước, thứ tự mắt, chuẩn hóa và chất lượng ảnh |

“Luồng” nghĩa là các bước chạy nối tiếp để tạo đầu ra. YuNet tìm mặt và vị trí một số điểm trên mặt. PFLD định vị nhiều điểm mốc chi tiết hơn. Mô hình mắt đọc vùng ảnh đã cắt để nhận trạng thái.

Bảng của Phong có thử cả YuNet và bộ tìm mặt của ESP. Codex phải xác nhận cấu hình hiện đang chạy. Nếu hai luồng dùng hai bộ tìm mặt khác nhau, phép so chính đo cả hai hệ thống hoàn chỉnh và ghi rõ mọi khác biệt. Kết quả đó chưa cho biết riêng cách đọc tọa độ hay ảnh gây ra chênh lệch bao nhiêu.

Có thể thêm đối chứng nhỏ dùng ảnh mắt cắt theo PFLD khi cần giải thích nguyên nhân. Giữ mô hình ảnh và cách chấm chung trong lượt kiểm độ nhạy với vùng cắt. Nếu đổi cách cắt làm thay phân bố đầu vào, thực hiện lượt học tương ứng trên cùng nhóm người và ngân sách chọn cấu hình trước khi kết luận về phương án cuối. Đối chứng này chỉ mở khi giúp trả lời một câu hỏi cụ thể.

### 2.2. Bắt đầu từ mắt, sau đó đến mục tiêu toàn hệ thống

Trước hết so mở/nhắm/không rõ, lỗi quan sát và diễn biến nhắm theo thời gian. Phần miệng và đầu được kiểm riêng khi đủ nhãn và đầu ra. YuNet hiện có hai khóe miệng trong công cụ, còn tọa độ môi trong cần nguồn trích phù hợp.

Khi so toàn hệ thống, hai phương án phải có cùng phạm vi nhiệm vụ. Nếu một bên có mắt–miệng–đầu còn bên kia chỉ có mắt, ghi rõ đó là hai cấu hình hệ thống khác nhau. Muốn đo riêng lợi ích phần mắt, dùng cùng phần miệng/đầu và quy tắc cảnh báo cho cả hai.

Mục tiêu dự báo kế thừa kế hoạch hiện tại, gồm một đoạn O2 dài 5 giây cũng được tính. O2 là mức biểu hiện buồn ngủ theo người quan sát trong quy tắc nhãn của dự án. Mặc định khảo sát dùng 60 giây lịch sử, dự báo có O2 trong 30 giây tiếp theo, cập nhật mỗi 5 giây. Khả năng báo trước bao nhiêu giây phải được đo. KSS là điểm buồn ngủ tự báo theo phiên. Nhãn biểu hiện, O2 và KSS được lưu theo đúng ý nghĩa của từng loại.

### 2.3. Hai phép so độc lập

| Câu hỏi | Thiết kế |
|---|---|
| Cách ghép nào tốt hơn? | Hai luồng dùng cùng nguồn học/phát triển, cùng người và video đánh giá, cùng định nghĩa đầu ra, cùng cơ hội chọn cấu hình |
| Dữ liệu sinh có giúp không? | Trong từng luồng, so dùng dữ liệu thật với dùng thật cộng sinh, kiểm trên cùng dữ liệu người thật giữ lại |

Với luồng tọa độ, dữ liệu bổ sung có thể dùng chọn ngưỡng hoặc học bộ xử lý theo thời gian nếu nhiệm vụ có nhãn phù hợp. Việc học lại PFLD là một nhiệm vụ khác, chưa được đề xuất trong đợt này. Với luồng ảnh, dữ liệu có nhãn mắt phù hợp có thể dùng học bộ nhận mắt. Ngân sách học được quy định theo tác vụ, không ép các cách khác bản chất phải có cùng số vòng học.

## 3. Thông tin nên lấy từ Phong và lý do

### 3.1. Gói nhận sớm để tránh ghép sai

| Ưu tiên | Phong cung cấp | Vì sao cần | Có thể làm gì khi còn thiếu? |
|---|---|---|---|
| 1 | Cấu hình đang chạy hiện tại, bộ tìm mặt đang chọn, tên và tệp PFLD, phiên bản mã hoặc commit, thư viện chạy và cách khởi động | Xác định chính xác hệ thống cần so, tái hiện được kết quả | Chuẩn bị bộ đọc đầu ra và chạy nhánh ảnh |
| 1 | Tệp mô hình gốc nếu có, tệp chạy trên ESP nếu có, giấy phép/nguồn, kích thước và định dạng đầu vào/đầu ra | Tệp đã chuyển cho bo có thể khác bản máy tính, cần đối chiếu đúng phiên bản | Nhận tệp đầu ra xuất sẵn để kiểm đường ghép |
| 1 | Số điểm thật, sơ đồ đánh số, gốc chỉ số 0 hay 1, định nghĩa trái/phải, ảnh có lật gương không | 68 điểm ở hai bản mô hình có thể khác thứ tự, nhầm bên làm sai phép đo/cắt | Trường chưa biết được ghi rõ, chưa gán ý nghĩa từng điểm |
| 1 | Tọa độ theo ảnh gốc, ảnh thu nhỏ, hộp mặt hay chuẩn hóa 0–1; phép đổi ngược sau cắt/đệm/xoay | Ví dụ điểm x=80 trong ảnh 320 pixel cần đổi đúng sang ảnh camera trước khi cắt | Kiểm bằng ảnh và điểm mẫu trước khi xử lý cả bộ |
| 1 | Một gói khung ảnh gốc và đầu ra cùng khung, gồm mã khung, thời gian chụp, hộp mặt, điểm, trạng thái hợp lệ và tuổi kết quả | Kiểm chắc ảnh và điểm khớp nhau, phát hiện dùng lại điểm cũ | Dùng gói nhỏ trước, nhận video đầy đủ sau |
| 1 | Các bước chuẩn bị ảnh cho từng mô hình, gồm đổi kích thước, giữ tỷ lệ/đệm viền, RGB/BGR/xám, giá trị số, chuẩn hóa | Cùng tệp mô hình nhưng chuẩn bị ảnh khác có thể cho kết quả khác | Hoàn thiện phần lưu phiên bản và bảng so đầu vào |

“Tuổi kết quả” là thời gian kể từ khung đã thực sự chạy mô hình. Ví dụ camera đang ở giây 10,2 nhưng điểm được tính ở giây 10,0 thì tuổi điểm là 0,2 giây.

Gợi ý gói thử ban đầu là 3–5 clip ngắn khoảng 10–20 giây, có nhìn thẳng, chớp/nhắm có chủ ý, quay đầu và chuyển động miệng. Quay tại chỗ trong điều kiện kiểm soát. Đây là gói kiểm kỹ thuật, chưa là số người hay số video đủ đánh giá chất lượng. Nếu xuất từng khung thuận tiện hơn, gửi một tập nhỏ trước. Cần có ảnh gốc để cắt và kiểm, ảnh đã vẽ điểm chỉ là minh họa bổ sung.

### 3.2. Gói để đo tốc độ và chốt triển khai

| Thông tin | Lý do |
|---|---|
| Bo ESP32-P4 cụ thể, RAM/PSRAM, tần số chạy, ESP-IDF/ESP-DL và cấu hình biên dịch | Tốc độ phụ thuộc môi trường chạy, cần ghi để tái hiện |
| Camera thực tế, kích thước, định dạng ảnh, tốc độ lấy ảnh, lật/xoay, ánh sáng và xử lý màu | So độ rõ mắt và tính chi phí chuyển ảnh đúng camera |
| Detector/PFLD chạy mỗi bao nhiêu khung, theo dõi mặt bằng cách nào, khi nào tìm lại, xử lý mất mặt | Phân biệt tốc độ camera, số lần mô hình chạy và số kết quả mới |
| Nhật ký thời gian từng bước và thời gian từ chụp đến đầu ra trên cùng khung | Xác định phần chậm và độ trễ thật, kể cả hàng đợi |
| Cách đo các số 141 ms, 88 ms, 23–25 ms, số mẫu, phần đã tính vào và cấu hình tương ứng | Tránh cộng những số đo thuộc các điều kiện khác nhau |
| Bộ nhớ cao nhất khi chạy toàn luồng, lỗi thiếu bộ nhớ, số khung mất, thời gian chạy ổn định | Một cấu hình nhanh vẫn cần chạy được với camera và các mô hình cùng lúc |
| Cách nạp mô hình mắt mới và đầu vào/đầu ra mà firmware nhận được | Chuẩn bị đúng gói để Phong nối phần của bạn |

Có thể gửi trước mã hiện có và log thô. Codex chuyển chúng thành bảng thống nhất sau khi hiểu định nghĩa. Chưa cần Phong làm một báo cáo trình bày hoàn chỉnh mới bắt đầu.

## 4. Việc Codex làm theo từng giai đoạn

### Giai đoạn 1 — Kiểm kê và xác nhận trạng thái thực

**Làm gì và vì sao**

- Đọc `AGENTS.md`, bảng tiến độ và các báo cáo có đầu ra thật. Đối chiếu ngày sửa và chứng cứ trước khi dùng trạng thái.
- Xác định lượt tool đang dùng từ `tools/synthetic_video_workbench/latest_run.txt`. Đọc kho SQLite ở chế độ chỉ đọc hoặc tạo bản chụp nhất quán bằng cơ chế sao lưu SQLite trước khi phân tích.
- Kiểm số clip, nguồn, quyết định người duyệt, phạm vi nhãn thời gian, vùng cắt đã kiểm, mô hình đã có và những nguồn từng được dùng phát triển.
- Kiểm các tác vụ sinh đang gửi/đợi kết quả. Hoạt động đọc và thử phần mềm phải độc lập với hàng đợi trả phí đang chạy.
- Lập bảng từng đầu việc sẵn sàng/chờ đầu vào và điều thiếu cụ thể. Giữ cả nguồn thật và sinh, ghi quan hệ clip cha/ảnh tham chiếu/nhân vật.

**Đầu ra** là bảng kiểm kê có đường dẫn nguồn và trạng thái từng nhiệm vụ. Ghi riêng những số trong báo cáo cũ khác kho hiện tại.

**Đi tiếp** khi xác định được nguồn dữ liệu và phiên bản mô hình có thể dùng. Thiếu Phong thì ghi đúng phần chờ và tiếp tục phần độc lập.

### Giai đoạn 2 — Chốt quy tắc so sánh trước khi xem điểm mới

- Định nghĩa hai luồng theo cấu hình thực. Chốt đầu ra mắt trước, phép so ngáp/đầu và dự báo sau theo nhãn có sẵn.
- Chọn video theo người, tình huống và nguồn nhãn trước khi xem luồng nào xử lý được. Giữ cả khung mất mặt, điểm lỗi và cắt lỗi trong danh mục chung.
- Tách người/nhóm nguồn thành phần học, phần phát triển dùng chọn cấu hình và phần đánh giá. Mọi biến thể cùng nguồn đi cùng nhóm. Kiểm quan hệ nguồn sinh kế thừa người thật để tránh trùng nhóm.
- Dữ liệu DROZY đã được dùng nhiều lần mang trạng thái khảo sát phát triển. Đánh giá cuối độc lập cần người/camera chưa dùng chọn thiết kế.
- Dùng cùng nhịp lấy mẫu và lịch sử trong phép so chất lượng có kiểm soát. Sau đó đo riêng mỗi cấu hình vận hành thật với lịch chạy/tốc độ thực tế.
- Ngưỡng và cấu hình chọn trên phần phát triển. Áp quy tắc chọn chung, ưu tiên giảm bỏ sót và báo cả báo nhầm. Ghi mọi lần thử và dùng các số khởi tạo 11, 29, 47 cho các mô hình học khi phù hợp kế hoạch gốc. Số khởi tạo điều khiển tính ngẫu nhiên để chạy lại được.
- Bộ nhãn chung dựa vào nguồn và phán đoán con người. Đầu ra của một nhánh có thể đề xuất mốc nhưng phải giữ nguồn gợi ý, mức duyệt và giới hạn độc lập của nhãn.
- Đánh giá chung trên toàn nguồn có nhãn, kèm tỷ lệ thiếu kết quả. Bảng chỉ trên những mẫu cả hai xử lý được được ghi là phân tích bổ sung.

**Đầu ra** là quy định thí nghiệm có phiên bản, danh mục mẫu và nhóm chia. Các tham số chưa có cơ sở được ghi là lựa chọn khảo sát. Nếu số người/nhãn không đủ, hoàn tất kiểm kỹ thuật và mô tả giới hạn thay vì chốt phương án thắng.

### Giai đoạn 3 — Nối hai bộ xử lý và kiểm đầu vào

- Tái sử dụng cách cắt, chuẩn hóa và mô hình mắt hiện có sau khi xác minh tệp. Dữ liệu thật hiện có dùng vùng cắt 68 điểm của E4A, dữ liệu sinh dùng `YuNet5_area_v1`. Hai cách này cần được khai báo riêng.
- Viết bộ chuyển đổi đầu ra của Phong sang bản ghi chung. Nhận được cả chế độ chạy mô hình trên video và chế độ đọc đầu ra Phong đã xuất.
- Bản ghi chung giữ mã clip/khung, thời gian chụp, phiên bản mô hình, hộp mặt, tọa độ và hệ tọa độ, trạng thái thiếu/lỗi, thời điểm chạy mô hình, tuổi kết quả và thời gian xử lý nếu đo được.
- Với ảnh cắt, giữ hộp trên ảnh nguồn, phép xoay/đổi tỷ lệ, kích thước, cách đổi màu, nội suy, chuẩn hóa và thứ tự mắt. Có mẫu ảnh nguồn và ảnh thực đi vào mô hình để đối chiếu.
- Vẽ điểm trên ảnh gốc, thử các trường hợp mất mặt, ngoài biên và lật gương. Đối chiếu giá trị đầu vào/đầu ra mẫu từ Phong.
- Nếu chưa có bộ PFLD đúng phiên bản, hiện “chưa có đầu ra PFLD”. Các điểm có sẵn trong DROZY vẫn được ghi đúng nguồn của bộ dữ liệu.
- Bộ đọc thông tin điểm chịu trách nhiệm kiểm đủ số điểm và thứ tự. Điểm thiếu hoặc lỗi được giữ thiếu, nhãn quan sát tiếp tục tồn tại độc lập.

**Đi tiếp** khi ảnh, tọa độ và thời gian khớp, cách cắt tái hiện được. Sai hệ tọa độ hay thứ tự mắt thì sửa trước khi học tiếp trên đầu vào đó.

### Giai đoạn 4 — Cải tiến tool để duyệt chung và kiểm riêng từng luồng

**Hiện trạng đã kiểm trong mã**

`core.py` hiện có `set_crop`, `save_review`, `coverage`, `export`. Clip giữ một `crop_contract` và cờ `crop_contract_verified`; quyết định review cũng gắn với cách cắt đó. `set_crop` nhận `fixed_boxes` hoặc `full_frame`. Kho lưu dùng bản ghi JSON có phiên bản và lịch sử trong SQLite. Thiết kế mới phải bổ sung khả năng lưu nhiều cấu hình chạy trên cùng clip và kế thừa lịch sử đã có.

**Thay đổi cần làm**

1. Lưu đánh giá nội dung theo clip/đoạn, gắn thời gian và nguồn. Nhãn biểu hiện chung vẫn có thể là cặp mắt nếu bằng chứng chỉ đến mức đó.
2. Lưu kết quả trích và duyệt đầu vào theo clip, phiên bản luồng, phiên bản cách cắt, mã nhận diện mô hình và phạm vi khung/đoạn. Mã băm SHA-256 nhận diện nội dung tệp để biết đúng phiên bản.
3. Hai quyết định vùng mắt đã nhận ngày 12/11 tiếp tục có hiệu lực đúng hai clip, cách cắt và ảnh mẫu đã xác nhận. Từ phạm vi đó, chỉ đưa thêm các mẫu cần thiết vào hàng chờ.
4. Tái sử dụng một lời nhận xét về nội dung cho cả hai nhánh khi nguồn/phạm vi khớp. Kiểm mới tập trung vào đầu vào hoặc nội dung chưa đủ nhãn.
5. Màn hình chính hiện việc cần người làm tiếp. Trang chi tiết cho xem video gốc cùng thời điểm, điểm PFLD và ảnh mắt YuNet, kèm nhãn nguồn đã có. Phần vắng dữ liệu hiển thị rõ lý do.
6. Khi tạo nhãn tham chiếu mới, người duyệt xem nội dung nguồn trước. Điểm dự đoán được xem sau hoặc ghi rõ quá trình có gợi ý máy. Giữ khả năng lưu nhận xét/nháp khi chưa xác định mốc.
7. Tách trạng thái đủ để duyệt nội dung, đủ để kiểm đầu vào của từng luồng, đủ để học một tác vụ, và đủ để đánh giá dự báo. Trạng thái nào thiếu phải kèm lý do ngắn và việc cần bổ sung.
8. Mỗi yêu cầu sinh mới ghi tình huống còn thiếu, chứng cứ hoặc câu hỏi cần thử, nhóm đối chứng, nguồn/nhân vật, mục đích dùng và quy tắc dừng/mở rộng. Phân biệt “thiếu ví dụ” với “đã đo thấy lỗi”.
9. Xuất một danh mục chung để so hai luồng, có hàng thất bại và lý do. Danh mục đủ điều kiện học được tính riêng theo tác vụ/luồng. Trạng thái đã xuất ở một nhánh không được làm mất khả năng xuất nhánh còn lại.
10. Các bản ghi cũ đọc được với trường mới là “chưa biết” khi thiếu bằng chứng. Cập nhật có phiên bản, kiểm xung đột khi hai cửa sổ cùng lưu, có giao dịch nguyên tử và khôi phục khi thao tác lỗi giữa chừng.

**Chỗ sửa dự kiến**

| Tệp hiện có | Phạm vi cần xem |
|---|---|
| `tools/synthetic_video_workbench/core.py` | Cấu hình cắt, duyệt, độ phủ, xuất dữ liệu và trạng thái |
| `tools/synthetic_video_workbench/storage.py` | Tái sử dụng bản ghi có phiên bản, giao dịch và lịch sử |
| `tools/synthetic_video_workbench/review.py` | Đề xuất quan sát, bằng chứng thời gian và phạm vi nhãn |
| `tools/synthetic_video_workbench/automation.py`, `feedback.py` | Lý do sinh, tình huống thiếu, cách tiếp tục theo nhận xét |
| `tools/synthetic_video_workbench/web.py`, `cli.py` | API và lệnh dùng cùng quy tắc nghiệp vụ |
| `tools/synthetic_video_workbench/static/auto.js`, `app.js`, `session.js` và `templates/home.html` | Màn hình chính, trang chi tiết, lưu/khôi phục phiên duyệt |
| `tools/temporal_annotation/assisted_review.py` | Tái sử dụng cách quản lý nhận xét, mốc và phạm vi nguồn khi phù hợp |
| `tools/measure_features_05.py`, `feature_review_05.py`, `report_features_05.py` | Nối phép đo và kết quả duyệt đã có vào phép so mới |

Codex kiểm lại mã hiện tại trước sửa. Tên trường lưu mới là lựa chọn triển khai, ưu tiên mở rộng cấu trúc hiện có thay vì tạo một hệ thống song song.

### Giai đoạn 5 — Chạy thử nhỏ bằng dữ liệu đang có

- Lấy nhóm tình huống đủ nhãn để kiểm đường xử lý, ưu tiên mắt mở/nhắm, quay đầu, nhìn xuống và vùng khó quan sát. Chỉ dùng loại nhãn đã có bằng chứng.
- Chạy hai luồng trên cùng danh mục. Nếu thiếu đầu ra Phong, hoàn tất nhánh có sẵn và xuất danh sách đầu vào còn thiếu cho nhánh kia.
- Dùng mô hình lịch sử chỉ khi nhóm người học của mô hình phù hợp với phần đánh giá. Nếu không xác minh được nhóm học, ghi phép chạy là minh họa kỹ thuật.
- Báo số ảnh nhắm nhận đúng/tổng ảnh nhắm, số ảnh mở gọi nhầm/tổng ảnh mở, số thiếu kết quả/tổng khung có nhãn, kết quả từng người/tình huống.
- Với sự kiện, chốt cách ghép đoạn dự đoán và đoạn tham chiếu trước khi chấm. Báo sai số đầu/cuối và độ đầy đủ của nhãn. Phần ngoài sự kiện chưa được chấm không đủ để tính báo nhầm/giờ.
- Kết quả hiện có trên 54 cặp ảnh chỉ có 5 cặp nhắm. Giữ mẫu số này khi dẫn lại, tránh biến số khung lớn thành số người hay số sự kiện độc lập.

**Đầu ra** gồm dự đoán từng mẫu, bảng lỗi có liên kết video và danh sách thiếu theo mục tiêu. Đi tiếp bằng bổ sung đúng nhãn/nguồn cần thiết hoặc chạy lượt học nếu tập con đã đủ điều kiện.

### Giai đoạn 6 — Sinh bổ sung và kiểm lợi ích

- Dùng lô hiện có để kiểm nhãn và khả năng học trước. Với lô mới, xác định một số ít tình huống cụ thể, có đối chứng phù hợp, chẳng hạn ngáp/nói hoặc mắt mở/nhắm ở cùng góc.
- Quy mô lô bám số ô cần bù và ngân sách hiện được phép. 240 yêu cầu cũ là thư viện tham khảo. Mỗi clip thêm phải có mục đích trong danh sách thiếu.
- Clip có động tác khác yêu cầu vẫn giữ nhận xét thực tế và xem xét dùng theo mục tiêu phù hợp. Việc hoàn thành yêu cầu sinh và khả năng dùng clip trong nghiên cứu là hai trường riêng.
- Nhãn nội dung xuất phát từ video đầu ra đã duyệt. Nhãn thời gian đủ cho tác vụ mới được đưa vào học. Các clip chỉ duyệt chất lượng ảnh vẫn dùng để kiểm kỹ thuật.
- Giữ KSS/O của video sinh ở trạng thái chưa có nhãn thật theo quy tắc dự án. Học nhận biểu hiện từ video sinh có thể được khảo sát trước, rồi kiểm tác động đến O2 bằng dữ liệu thật.
- Trong từng luồng, chạy đối chứng thật và thật+sinh. Giữ phần người thật, cách chia nguồn, nhiệm vụ và ngân sách chọn cấu hình tương ứng. Nếu dùng biến đổi cục bộ, ghi riêng đóng góp để biết lợi ích đến từ đâu.
- Các cấu hình được chấm trên cùng nguồn thật ngoài phần học. Báo cải thiện, suy giảm và trường hợp thiếu bằng chứng. Nếu thêm sinh tăng lỗi trên nguồn thật, sửa loại dữ liệu hoặc cách trộn trước khi mở rộng.

**Đi tiếp** khi biết lô dữ liệu đã bổ sung được gì. Kết luận “chưa có lợi ích rõ” vẫn là một kết quả hoàn chỉnh của phép thử.

### Giai đoạn 7 — Ghép thời gian và đo trên ESP32-P4 cùng Phong

- Khi đủ đầu vào, tiếp tục nhiệm vụ 06, 07 và 10 của kế hoạch gốc. Với phép so phần mắt, giữ phần còn lại tương ứng giữa hai luồng. Với phép so hệ thống hoàn chỉnh, công bố cấu hình và nguồn thông tin của từng bên.
- Gửi Phong mô hình đã chọn, phiên bản, hướng dẫn chuẩn bị ảnh, mẫu đầu vào/đầu ra chuẩn và cách diễn giải kết quả. Đối chiếu đầu ra sau chuyển đổi với bản máy tính.
- Đo từ thời điểm chụp khung đến quyết định, gồm chuyển ảnh, tìm mặt, PFLD nếu dùng, cắt, mô hình mắt, hàng đợi và xử lý thời gian. Ghi cả thời điểm phát âm thanh khi có cảnh báo thật trong chương trình.
- Báo trung vị và p95. Trung vị là mức ở giữa danh sách thời gian; p95 là mức mà 95% mẫu không chậm hơn. Ghi thời gian làm nóng và số mẫu, số phiên đo.
- Báo riêng tốc độ camera, số lần detector/PFLD/mô hình mắt chạy mỗi giây, số quyết định mới mỗi giây, tuổi kết quả, khung mất và bộ nhớ cao nhất. FPS là số khung mỗi giây, cần ghi rõ đang đếm loại khung nào.
- Giữ phép đo chất lượng ở nhịp chung và phép đo vận hành ở lịch chạy thật. Khi thay bộ tìm mặt, phải tính cả chi phí và ảnh hưởng của thay đổi đó.
- Cảnh báo sớm dùng số bỏ sót O2, báo nhầm mỗi giờ trên vùng có nhãn đủ, phân bố độ sớm và thời gian mất quan sát. Điểm nhận mắt tốt hơn chưa tự xác nhận dự báo O2 tốt hơn.

**Chốt phương án** dựa trên chất lượng, tốc độ, bộ nhớ, độ phủ và khả năng chạy ổn định cùng nhau. Nếu chưa có giới hạn vận hành được chốt, trình bảng đánh đổi cùng ứng viên đề xuất và bằng chứng, ghi rõ tiêu chí còn cần quyết định.

### Giai đoạn 8 — Cập nhật kế hoạch và bàn giao

- Cập nhật nhiệm vụ 04, 05, 06 và 10 với phép so hai luồng và quy tắc dùng dữ liệu sinh, giữ mục tiêu O2 đơn lẻ.
- Kiểm `tools/build_early_warning_plans_20261110.py` trước khi tạo lại `XEM_KE_HOACH.html`. Xác định nguồn sinh trang để tránh cập nhật bị lần dựng sau ghi đè. Bảo toàn nội dung prompt và liên kết đang dùng.
- Trạng thái hiện tại có nguồn thống nhất từ bảng tiến độ và chứng cứ. Trang HTML ghi rõ ngày cập nhật, tránh tiếp tục hiện tất cả “chưa bắt đầu” từ bản ngày 10/11.
- Bàn giao lệnh chạy, phiên bản, nguồn, mô hình, danh mục dữ liệu, kết quả kiểm, các lỗi còn tồn tại và việc tiếp theo cụ thể.

## 5. Kiểm tra phần mềm và dữ liệu trước khi giao

Các kiểm dưới đây tập trung vào lỗi có thể làm mất nhận xét hoặc làm phép so sai.

| Trường hợp | Kết quả cần đạt |
|---|---|
| Mở dữ liệu cũ sau nâng cấp | Nhận xét, quyết định, nguồn, chi phí và lịch sử vẫn truy cập được với đúng ý nghĩa |
| Một clip có hai cấu hình cắt | Duyệt một cấu hình chỉ cập nhật đúng phạm vi của cấu hình ấy |
| Đổi mô hình hoặc cách cắt | Kết quả mới có phiên bản riêng, xác nhận cũ tiếp tục gắn với phiên bản cũ |
| Một nhánh mất mặt/điểm lỗi | Danh mục so vẫn có hàng đó và lý do, mẫu số được giữ |
| Hai cửa sổ cùng lưu | Phát hiện xung đột hoặc hợp nhất theo quy tắc rõ, giữ nháp và lịch sử |
| Lỗi sau một phần thao tác | Giao dịch khôi phục nhất quán, thử lại không nhân đôi dữ liệu |
| Xuất dữ liệu nhiều lần hoặc từng nhánh | Nhãn và nhóm chia nhất quán, không mất nhánh còn lại |
| Clip chưa có nhãn thời gian đủ | Lưu/duyệt nội dung được, trạng thái đủ học theo tác vụ phản ánh đúng phần thiếu |
| Video sinh và clip phái sinh | Quan hệ nguồn được giữ khi chia người, bộ đánh giá cuối dùng nguồn thật phù hợp |
| Mở giao diện cũ hoặc phiên trình duyệt cũ | Cơ chế phiên/lưu đã sửa ngày 12/11 tiếp tục hoạt động |

Tái sử dụng bộ kiểm hiện có tại `tools/synthetic_video_workbench/tests`. Bổ sung kiểm hồi quy cho nhiều cấu hình cắt, tương thích dữ liệu cũ, xuất đủ hàng lỗi, xung đột lưu và phạm vi xác nhận. Kiểm hồi quy là phép thử để bảo đảm thay đổi mới không làm hỏng hành vi cần giữ.

Lệnh cơ sở từ `D:\test_cam` sau khi mã được sửa và đã xác minh môi trường.

```powershell
& '.\ir_eeg_poc\.venv\Scripts\python.exe' -m pytest '.\ir_eeg_poc\tools\synthetic_video_workbench\tests' -q
node --check '.\ir_eeg_poc\tools\synthetic_video_workbench\static\auto.js'
node --check '.\ir_eeg_poc\tools\synthetic_video_workbench\static\app.js'
node --check '.\ir_eeg_poc\tools\synthetic_video_workbench\static\session.js'
```

Kiểm giao diện trên bản dữ liệu thử được tạo từ bản chụp nhất quán, gồm thao tác lưu thật, tải lại, đổi clip và đối chiếu nguồn. Dữ liệu giả chỉ phục vụ kiểm phần mềm. Bảng chất lượng mô hình phải dùng dữ liệu và nhãn thật đã ghi nguồn. Khi nghiệm thu thay đổi với lượt đang chạy, chọn thời điểm không có giao dịch cần bảo toàn và dùng cơ chế sao lưu/khôi phục phù hợp.

## 6. Những lựa chọn mặc định của kế hoạch này

- Đợt đầu ưu tiên so phần mắt vì nhãn và mô hình mắt đã có. Miệng/đầu tiếp tục được chuẩn bị theo mục tiêu gốc.
- Dữ liệu hiện có phục vụ lượt kiểm nhỏ và khảo sát, chưa có cỡ mẫu cam kết cho kết luận cuối.
- Hai luồng chính được mô tả ở mục 2. Cấu hình phần cứng của Phong là đầu vào còn chờ xác nhận.
- Việc sinh có mục tiêu được phép tiếp tục trong phạm vi người dùng đã cho phép. Kế hoạch không đặt điều kiện phải thắng phép so đầy đủ hoặc phải có bo mới được tạo một clip cần thiết.
- Quyền dùng dịch vụ, ảnh tham chiếu và ngân sách lấy từ bằng chứng hiện tại. Những con số chi phí trong báo cáo cũ phải được đối soát trước lần gửi mới. Kế hoạch này không tự xác nhận số dư tài khoản.
- Các bước đã được người dùng cho phép tiếp tục trong phạm vi đó, không hỏi lại từng bước kỹ thuật thông thường. Chỉ yêu cầu thông tin khi một đầu vào thật sự thiếu và chỉ để phần phụ thuộc chờ.

## 7. Prompt giao trực tiếp cho Codex

Sao chép đoạn sau vào Codex đang mở workspace `D:\test_cam`. Tệp kế hoạch này là tài liệu chính của lượt thực hiện.

```text
Làm việc tại D:\test_cam. Đọc AGENTS.md và toàn bộ tệp
ir_eeg_poc/plans/20261112_so_sanh_hai_luong/KE_HOACH_GIAO_CODEX.md.

Thực hiện kế hoạch để so sánh công bằng luồng tọa độ của Phong với luồng ảnh mắt,
đồng thời cải tiến tool sinh và duyệt dữ liệu đang có. Bắt đầu bằng giai đoạn 1–5
và phần cập nhật kế hoạch ở giai đoạn 8. Tiếp tục giai đoạn 6–7 khi đầu vào thực
tế đủ và thuộc phạm vi đã được cho phép. Hãy làm phần độc lập đến hoàn tất,
chỉ để từng phần có phụ thuộc thật sự thiếu ở trạng thái chờ.

Đối chiếu TASK_STATUS.csv, báo cáo thực hiện và lượt được latest_run.txt trỏ tới.
Kiểm mã hiện tại trước sửa. Tái sử dụng storage/version/history, review, export,
giao diện và bộ kiểm đang có. Ưu tiên dữ liệu hiện có và kết quả duyệt đã lưu.

Chốt thiết kế phép so trước khi xem điểm mới. Hai luồng dùng chung nguồn video,
nhãn và nhóm chia người. Giữ mẫu lỗi/mất quan sát trong mẫu số chung.
Đánh giá lợi ích thật+sinh trong từng luồng bằng dữ liệu người thật giữ lại.
Nhãn nội dung dùng chung khi khớp nguồn/phạm vi, kiểm vùng cắt theo từng phiên bản.
Trạng thái đủ để học phải theo tác vụ, tránh một cờ chung khóa mọi công việc.

PFLD phải là đúng phiên bản được Phong bàn giao hoặc có xác nhận tương đương.
Thiếu mô hình thì làm bộ đọc đầu ra và nhánh ảnh trước. Ghi đúng nguồn điểm DROZY.
Mẫu số 54 cặp với 5 cặp nhắm của phép so cũ tiếp tục mang giới hạn đã báo.
Giữ mục tiêu O2 đơn lẻ và nhãn KSS/biểu hiện/O theo đúng định nghĩa.

Mọi sửa đổi dữ liệu có phiên bản, giao dịch, lịch sử và cách khôi phục.
Thử trên bản chụp nhất quán trước khi áp dụng vào lượt tool đang dùng.
Quyền sinh, phạm vi ảnh và ngân sách kế thừa bằng chứng đã có. Đối soát tác vụ
đang gửi trước thao tác phát sinh chi phí. Kiểm phần mềm dùng provider giả lập.

Tự kiểm mã, dữ liệu và giao diện theo mục 5. Báo việc đã làm cùng đường dẫn,
lệnh chạy, kết quả kiểm, phép so đã thực hiện và giới hạn. Kết thúc lượt bằng
bảng thông tin còn cần từ Phong, phần nào phụ thuộc và việc người dùng cần làm.
Mọi số chất lượng/tốc độ phải có nguồn đo thực và cấu hình tương ứng.
```

## 8. Nguồn đã đối chiếu khi soạn

Các đường dẫn dưới đây tính từ `D:\test_cam\ir_eeg_poc`. Codex đọc trạng thái mới nhất tại lúc thực hiện.

- `plans/20261110_canh_bao_som/XEM_KE_HOACH.html` và `TASK_STATUS.csv`.
- `plans/20261110_canh_bao_som/04_SINH_VIDEO_VA_DUYET.md`.
- `plans/20261110_canh_bao_som/05_MAT_MIENG_DAU_CHAT_LUONG.md`.
- `plans/20261110_canh_bao_som/06_KET_HOP_CAMERA.md`.
- `plans/20261110_canh_bao_som/07_DU_BAO_O2_VA_CANH_BAO.md`.
- `plans/20261110_canh_bao_som/10_KIEM_THUC_TE_VA_TRIEN_KHAI.md`.
- `plans/20261110_canh_bao_som/11_HOP_DONG_NHAN_VA_DANH_GIA.md`.
- `reports/13_ke_hoach_nghien_cuu_va_so_sanh_cong_bang.md`.
- `outputs/flow_eye_review_20261107_run01/KET_QUA_KIEM_TRA.md`.
- `outputs/feature_quality_05_20261111_run01/KET_QUA.md` và `feature_contract.json`.
- `outputs/feature_quality_05_20261112_run01/KET_QUA.md`, `readiness_by_task.json`, `next_stage_handoff.json`.
- `tools/synthetic_video_workbench/README.md`, `core.py`, `storage.py`, `review.py`, `web.py` và danh mục bộ kiểm.
- `tools/review_flow_eyes.py`.

Phần của Phong hiện có bảng tiến độ do người dùng cung cấp. Chưa có mã, tệp mô hình hoặc mẫu đầu ra của Phong được xác minh trong lượt lập kế hoạch này.


## 9. Tiếp nhận thực hiện ngày 12/11/2026

Đã làm phần độc lập của giai đoạn 1–5 và cập nhật giai đoạn 8. Xem [báo cáo có số đo và giới hạn](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [đầu vào còn chờ Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md). Luồng Phong và đo bo chờ đúng đầu vào; phép so thật+sinh chờ nhãn và nguồn thật giữ lại phù hợp. Chưa chọn phương án thắng hoặc học mới. Hai xác nhận vùng cắt đã có tiếp tục đúng phạm vi.
