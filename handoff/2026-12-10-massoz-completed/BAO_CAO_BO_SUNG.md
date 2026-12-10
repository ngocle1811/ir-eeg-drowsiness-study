# Bổ sung kết quả và phạm vi kết luận sau phản biện

Ngày 10/12/2026. Phản biện đầu vào đọc commit `7933c91`; xem [bản gốc](inputs/PHAN_BIEN_IR_EEG_20261210.md). Tài liệu này đối chiếu với kết quả hoàn tất ở máy và bổ sung bằng chứng, không coi mọi khuyến nghị trong phản biện là công việc đã thực hiện.

## Việc có thể làm ngay khi viết quyển

**Giữ kết quả hiện có, nhưng gọi đúng là nghiên cứu thăm dò dự báo phản ứng chậm; chưa khẳng định hệ thống báo trước buồn ngủ hiệu quả.** Đóng góp bảo vệ được là quy trình tách người và kiểm quá khứ, các đối chứng học từ thầy, cùng phân tích đo được các giới hạn. Kết quả âm nghĩa là chưa tìm được lợi ích ổn định trong thiết kế này, không có nghĩa EEG hay thông tin mí mắt vô ích trong mọi bài toán.

Nên có ba bảng riêng:

| Bảng trong quyển | Các số cần giữ | Lý do |
|---|---|---|
| Học từ thầy, 217 khoảng | Camera: 24/47 chậm, 30/170 báo nhầm, 5/18 mới chuyển; học từ EEG: 26/47, 34/170, vẫn 5/18; kèm khoảng chênh độ đúng cân bằng của cả bốn thầy | Tăng hai phát hiện đồng thời tăng bốn báo nhầm, chưa cải thiện báo trước chuyển chậm |
| Giới hạn camera và bối cảnh | Camera 217: AUC 0,673; mốc chỉ dùng thời gian và thứ tự phiên: 0,782. Camera 419: 47/95, 75/324, 10/36; AUC 0,616 | Thể hiện kết quả bất lợi, ảnh hưởng tập được chọn, và chưa chứng minh giá trị tăng thêm của camera |
| Biến thể dựa trên Massoz, 215 khoảng | Bảng ba nhánh bên dưới | Cùng tập học/chấm trong phép so mới; không trộn mẫu số với bảng 217 |

PVT là bài đo thời gian phản ứng. EEG là điện não đồ; ở nhánh học từ thầy, EEG chỉ dùng để hỗ trợ lúc học, không có khi camera vận hành. AUC đo khả năng xếp điểm nguy cơ của khoảng chậm cao hơn khoảng không chậm, với 0,5 là mức không phân biệt. Độ đúng cân bằng (BA) là trung bình tỷ lệ nhận đúng hai lớp. “Mới chuyển chậm” ở đây là quá khứ 60 giây chưa chậm nhưng khoảng tương lai chậm theo ngưỡng trung bình 450 mili giây; không phải nhãn xác định bắt đầu ngủ.

Nguồn và mã tính: [báo cáo thầy cũ](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/BAO_CAO_CAN_CU.md), [kết quả 419 khoảng](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/expanded/results.json), [bảng dự báo tính lại](evidence/main_predictions.csv), [bảng mở rộng](evidence/expanded_predictions.csv).

## Kết quả hoàn tất của phép so Massoz

Cùng **215 khoảng, 13 người, 29 phiên**, gồm 47 chậm, 168 không chậm và 18 mới chuyển chậm. Quan sát `[t−120,t)`, dự báo `[t+30,t+60)`. Camera được học lại trên đúng tập chung; hai khoảng không chậm bị loại theo quy tắc thiếu đầu vào đã khóa trước học.

| Nhánh | Phát hiện chậm | Báo nhầm | Mới chuyển chậm | BA | AUC gộp |
|---|---:|---:|---:|---:|---:|
| Camera 36 số | 24/47 | 27/168 | 5/18 | 67,5% | 0,677 |
| Mạng dựa trên Massoz, đầu vào hình học mí | 16/47 | 16/168 | 1/18 | 62,3% | 0,599 |
| Cùng loại mạng, chuỗi mí tác giả công bố | 28/47 | 35/168 | 7/18 | 69,4% | 0,750 |

Chênh BA so với camera: hình học **−5,2 điểm phần trăm**, khoảng bất định 95% **[−15,0; +4,3]**; chuỗi tác giả **+1,9**, khoảng **[−11,7; +15,2]**. Cả hai khoảng chứa 0, chưa xác lập ưu thế ổn định. Riêng hình học phát hiện mới chuyển chậm kém hơn camera trong lượt thử: chênh **−22,2 điểm phần trăm [−38,9; −7,1]**. Đây là bất định khi lấy lại nguyên người từ dự báo đã lưu, không gồm học lại hoặc đổi khởi tạo.

**Bảng này “ổn” đến đâu?** Có giá trị so các biến thể trên cùng đích và cùng các khoảng đủ đầu vào. Chưa đủ làm bảng thắng/thua với Massoz nguyên bản, xác nhận trên người mới hoặc chứng minh bộ đọc ảnh nào đo mí chính xác hơn. Hai nhánh thay đầu vào rồi học lại mạng; điểm dự báo cuối cùng còn chịu ảnh hưởng biểu diễn, quá trình học, hiệu chỉnh cá nhân và ngưỡng.

Nhánh chuỗi tác giả phát hiện thêm ròng 4 khoảng chậm so với camera nhưng tăng 8 báo nhầm. So với hình học, chuỗi tác giả tăng 12 phát hiện và 19 báo nhầm. Không được gọi chỉ phần tăng phát hiện là “cải thiện bộ đọc”. Ngưỡng dùng cùng quy tắc chọn trong nhóm học, nhưng tỷ lệ báo nhầm bên ngoài thực tế khác nhau; chưa có phép so ở cùng một tỷ lệ báo nhầm ngoài đã định trước.

Nguồn: [kết quả và biểu đồ đầy đủ](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md), [khoảng chênh](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/paired_differences.csv).

## Phần “báo trước” cần được nhìn riêng

| Phép đo | Camera | Hình học mí | Chuỗi tác giả |
|---|---:|---:|---:|
| AUC trong nhóm quá khứ chưa chậm, 175 khoảng của phép so 215 | 0,525 | 0,481 | 0,637 |
| AUC trung bình trong 13 phiên có cả hai lớp | 0,651 | 0,534 | 0,646 |
| Số phát hiện đúng vốn đã chậm trước đó / tất cả phát hiện đúng | 19/24 | 15/16 | 21/28 |

Đây là các chỉ số đã có, được đưa ra rõ hơn và tính lại từ CSV; không phải thử cấu hình mới. Chuỗi tác giả có tín hiệu đáng khảo sát ở nhóm quá khứ chưa chậm, nhưng AUC trong phiên không cao hơn camera ở ước lượng điểm. Chưa có căn cứ quy ưu thế AUC gộp cho việc theo dõi diễn biến trong phiên tốt hơn.

Ở bảng thầy 217 khoảng, AUC camera trong nhóm quá khứ chưa chậm là **0,523**; ở tập mở rộng 419 là **0,424**. Điểm 0,424 thấp hơn 0,5 không tự chứng minh kém ngẫu nhiên về thống kê. Phản biện đúng khi yêu cầu giảm mức khẳng định báo trước; chưa có thí nghiệm camera cộng thời gian so với chỉ thời gian để xác định giá trị tăng thêm.

AUC trong phiên của các thầy EEG/EOG/PVT/KSS lần lượt khoảng **0,483/0,461/0,510/0,500**. Điều này phù hợp với giả thuyết các thầy hiện tại thiếu thông tin phân biệt thời điểm trong phiên. Không đủ để nói chắc “EEG không có gì để truyền”: còn mô hình thầy, chất lượng đầu vào, nhãn, cỡ mẫu và thiết kế đánh giá.

Nguồn: [chuyển trạng thái](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/transitions.csv), [trong phiên](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/within_session.csv), [chẩn đoán thầy](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/within_session_diagnostics.csv).

## Đối chiếu các điểm phản biện

| Điểm | Xử lý hoặc kết luận hiện tại |
|---|---|
| F1–F2: bối cảnh và báo trước | Đồng ý hạ mức kết luận. Đã nêu riêng AUC nhóm quá khứ chưa chậm và trong phiên. Chưa chạy camera cộng thời gian; không đánh dấu đã giải quyết. |
| F3: thiếu kết quả 419 | Đã bổ sung bảng và dự báo 419, không chỉ phần giao với 217. |
| F4: phễu 264→217, mất 32/79 khoảng chậm | Ghi nhận số đếm do reviewer dựng lại. Lượt này chưa tự dựng phễu đầy đủ theo từng nguyên nhân; chưa quy mất mẫu cho buồn ngủ. Chưa chấm toàn 264 theo quy tắc thiếu camera là không báo. |
| F5: chọn 36 sau khi xem các biến thể | Giữ giới hạn phát triển lặp lại; không coi 13 người là xác nhận độc lập, không chọn tiếp cấu hình theo bảng mới. |
| F6: thầy ít thông tin trong phiên | Thêm bằng chứng nhưng diễn đạt như giải thích phù hợp dữ liệu, không kết luận cơ chế chắc chắn hay EEG vô ích. |
| F7–F8: nhãn sự kiện mắt, mốc nền KSS | Vẫn mở; không dùng các đích này thay nhãn PVT để nâng kết quả. Mốc sớm nhất cũng không mặc định là tỉnh táo. |
| F9: trạng thái tài liệu và câu hoàn tất | Đã bổ sung kết quả cuối, chỉ mục hiện hành, nhãn lịch sử và điều kiện kiểm trước sinh báo cáo. Mã gốc đã kiểm `final_verification.passed`; bản xuất mới còn kiểm tệp hoàn tất, 39 hồ sơ lượt, mã giao thức và ba nhánh. |
| F10: thiếu bằng chứng trên Git | Đã bổ sung hai CSV kiểm 217, `learning/design.json`, biểu đồ bị thiếu, 10 bảng dự báo, mã tính lại chỉ số và khoảng bất định. Không cần công khai ảnh, tín hiệu hoặc trọng số để tính lại các chỉ số đã xuất. |
| F11: lỗi điều phối | Đã có kiểm cuối tái nạp 26 mô hình, sai khác dự báo 0; bổ sung bảng nguồn của 39 lượt. Mã học và giao thức không đổi. Bảng nguồn là dựng sau từ hồ sơ, không giả thành nhật ký được ghi lúc học. Chưa học lại một lượt để kiểm tính lặp lại toàn huấn luyện. |
| R1: đồng bộ | Giữ giới hạn. Kiểm 69 phản ứng ở 16 trường hợp thấy nhãn khớp nhật ký; tín hiệu PVT trôi nền có thể làm bộ dò ngưỡng bắt sai. Không chứng minh CSV sai, không sửa nhãn. Đối chứng bỏ nhóm tương đương C chưa khả thi đầy đủ. |
| R2: mốc cá nhân | Mốc được kiểm có trước thời điểm dự báo, nhưng chưa tách được thông tin cấp phiên. Chưa thêm đối chứng không mốc. |
| R3: toàn luồng có chỉ dùng quá khứ | Nhánh hình học mới đã kiểm cắt chuỗi và chạy lại bộ định vị trên 48 khung nguồn. Không suy thành kiểm đầy đủ toàn bộ luồng camera36/điểm mắt ở mọi thời điểm. |
| R4: 13 người và nhiều phép so | Đã cho phép tính lại các khoảng đã công bố, vẫn là bất định có điều kiện trên dự báo cố định. Chưa có xác nhận độc lập hay kiểm định mới được khóa trước. |
| R5: chuỗi tác giả | Vẫn chỉ là đối chiếu bổ sung: chưa xác minh mốc nguồn từng giá trị và danh tính người học bộ đọc. |
| R6: ngưỡng và dừng sớm | Giữ giới hạn: mạng dùng cùng nhóm chọn số vòng và ngưỡng; hồi quy logistic không có bước chọn số vòng tương ứng. Không có người ngoài trong bước chọn, nhưng quy trình chọn bên trong chưa hoàn toàn đối xứng. |

Phần đồng bộ cần đọc [kiểm chứng A/B và dữ liệu gốc](../../ir_eeg_poc/outputs/massoz_precomparison_audit_20261210_run01/BAO_CAO_BO_SUNG.md). Việc bỏ bốn phiên làm AUC giảm sau học lại không tự xác định nguyên nhân là lỗi đồng hồ: thành phần dữ liệu học cũng đổi mạnh. Kiểm trên 187 khoảng của Massoz chỉ lọc hàng chấm/chọn ngưỡng, khác thí nghiệm học lại 189 khoảng của camera cũ.

## Có nên dùng lại bộ đọc mí tác giả?

**Đáng đánh giá tính khả thi trước; chưa có căn cứ cam kết sẽ giải quyết vấn đề dự báo.** Cần tách bốn việc:

| Việc | Có phải học mới? | Hiện trạng và điểm quyết định |
|---|---|---|
| Cho bộ đọc đã học sẵn đo ảnh | Không | Đã có trọng số và mã chuyển phép tính. Còn phải khôi phục đúng cắt ảnh, độ sáng, thứ tự mắt/đơn vị đầu ra, và kiểm bằng ảnh có người đánh dấu mí. |
| Thay chuỗi đầu vào rồi học lại bộ dự báo tương lai | Có | Chỉ đáng làm khi bộ đọc đo đúng và có mốc khung nguồn. Đây vẫn là biến thể dự báo 120 giây, không phải bài gốc. |
| Học lại bộ đọc ảnh từ đầu | Có | Cần dữ liệu/nhãn mí, danh sách người và cách xử lý như bản gốc. Không suy thời gian từ mạng dự báo; nguồn dữ liệu/bộ tạo ảnh còn thiếu. |
| Tái hiện nguyên bản toàn bài Massoz | Có công việc riêng | Khác nhãn, số người, thang thời gian và chia dữ liệu. Không bắt buộc để trình bày trung thực kết quả đồ án hiện có. |

Điểm cụ thể cần agent kiểm: `dataset-load.lua` có khai báo giá trị `0.45895628600413`, nhưng đường tạo dữ liệu dùng `remove_globalmean_inputs()` từ nhóm học. Sự có mặt của hằng số không chứng minh nó được dùng cho trọng số công bố. Cần truy luồng gọi và dữ liệu lưu; không thử nhiều giá trị rồi chọn giá trị làm điểm PVT đẹp nhất. [Mã tải dữ liệu tại commit tác giả](https://github.com/QMassoz/mts-drowsiness/blob/1b17171090311f7171d0ac37f9e9081700fb1d07/datasets/ieye2eld/dataset-load.lua), [mã tạo dữ liệu](https://github.com/QMassoz/mts-drowsiness/blob/1b17171090311f7171d0ac37f9e9081700fb1d07/datasets/ieye2eld/dataset-build.lua).

Kiểm chuyển mã hiện có **không** chạy Torch7 gốc để đối chiếu, **không** xác nhận độ đúng trên ảnh thật: [port_verification.json](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/port_verification.json). Đừng gọi đây là tái hiện bộ đọc thành công.

Chi phí đã đo cho mạng dự báo: một lượt giữ ngoài một người gồm ba lần học bên trong và một lần học cuối. Thời gian trung vị khoảng **8,51 phút** với hình học, **7,96 phút** với chuỗi tác giả. Cộng thời gian các lượt lần lượt **107,23** và **103,81 phút**; các người chạy đồng thời tối đa bốn nên đây **không phải thời gian chờ toàn việc**. Không gồm trích ảnh/chuỗi, phục hồi chuẩn hóa, người chấm hoặc học bộ đọc ảnh. Chưa có số đo để hứa thời gian cho bộ đọc mới. [Số đo từng lượt](evidence/training_elapsed.csv).

Bộ đọc tốt hơn có thể khắc phục đo mí thô. Nó không tự giải quyết thiếu người mới, nhãn PVT nhạy, bối cảnh phiên, mất dữ liệu, hay mối liên hệ yếu giữa mí hiện tại và phản ứng tương lai. Vì vậy có thể viết quyển trước theo kết quả đã có; một thử nghiệm bộ đọc cần có tiêu chí đi tiếp/dừng được chốt trước khi xem điểm dự báo.

## Đoạn kết luận có thể đưa vào quyển

> Nghiên cứu xây dựng và kiểm tra các mô hình dự báo phản ứng chậm từ lịch sử camera, với phân chia dữ liệu theo người và lựa chọn ngưỡng trong nhóm học. Trên tập phát triển được sử dụng nhiều lần, học từ thầy chưa cho thấy lợi ích ổn định. Phép so trên 215 khoảng cho thấy biến thể dựa trên Massoz dùng chuỗi mí tác giả có khả năng phát hiện chậm cao hơn ở ước lượng điểm, đồng thời tăng báo nhầm và chưa có ưu thế chắc chắn về độ đúng cân bằng. Phân tích theo trạng thái quá khứ và theo phiên cho thấy phần lớn phát hiện đúng thuộc trạng thái chậm kéo dài. Do đó kết quả hiện tại là bằng chứng thăm dò, chưa xác nhận khả năng báo trước buồn ngủ ở người mới hoặc hiệu quả triển khai thực tế.

Không đặt độ đúng 94,22% trong [Massoz 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) ngang tỷ lệ bắt 24/47 hay 28/47: khác chỉ số, đích, tập người và quy tắc nhãn.
