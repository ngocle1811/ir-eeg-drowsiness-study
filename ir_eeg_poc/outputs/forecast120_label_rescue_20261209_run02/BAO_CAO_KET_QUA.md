**Kết quả tận dụng nhãn cũ cho dự báo từ 120 giây camera — 09/12/2026**

Đã quét lại dữ liệu, cứu nhãn và chạy các phép thử, không yêu cầu người dùng dò lại hoặc chấm thêm. Nhánh 120 giây / 10 số và nhãn gốc được giữ nguyên. Lượt mở rộng này hoàn tất 21 nhóm kết quả, 560 cặp nhóm–phương pháp và 1312 dòng bảng nếu tính cả các tập con; các dòng có liên quan với nhau, không phải từng ấy thí nghiệm độc lập.

**Điều có thể dùng ngay trong đồ án**

**Cập nhật sau kiểm tra hình diễn biến:** số 10/28 ở nhánh mắt phụ thuộc cách bắt đầu lại cảnh báo khi thiếu đầu vào. Giữ nguyên mô hình/ngưỡng và nối khoảng ngắt tối đa 3 giây còn 7/28; gộp các đợt cách nhau tối đa 10 giây còn 6/28. Camera 10 số tương ứng giảm từ 3/28 xuống 0/28. Trong 7 sự kiện còn bắt được, 6 thuộc người 4 và 1 thuộc người 9; khi gộp 10 giây, tương ứng là 5 và 1. Cần trình bày cả kiểm tra này, không chỉ trích số 10/28.

Giữ câu hỏi chính: “Với 120 giây camera quá khứ và chuẩn cá nhân đã có, mô hình dự báo được phản ứng chậm hoặc sự kiện mắt trong tương lai đến mức nào, và thông tin hướng dẫn khi học có giúp không?”. Đây là câu hỏi đã được thực nghiệm; chưa thể đổi thành khẳng định “mọi loại thầy đều giúp”.

Kết quả có tín hiệu rõ nhất ở nhánh mắt là camera 43 số báo trước 5–30 giây: bắt 10/28 sự kiện người chấm đủ điều kiện, camera 10 số tuyến tính bắt 3/28. Tuy nhiên, cả 7 lần tăng thêm đều thuộc người 4. Đây là kết quả thay biểu diễn camera, chưa phải lợi ích truyền kiến thức từ thầy, chưa chứng minh dự báo ngủ sinh lý hoặc dùng ổn định trên người mới.

Học nhận xét người dùng vẫn có giá trị kiểm tra giả thuyết, nhưng chưa cải thiện rõ đích phản ứng chậm. Camera 10 số dùng cây bắt 53/95 đoạn chậm và báo ở 66/327 đoạn không chậm; thêm mô hình phụ học nhận xét buồn ngủ mới nhất cho 51/95 và 66/327. Nhận xét có điểm phân loại cao cũng không đủ chứng minh dự báo động: giữ nguyên đặc trưng đầu phiên vẫn tái hiện kết quả.

Việc làm trước mắt đã được cụ thể hóa bằng báo cáo này: dùng PVT tương lai làm đích định lượng chính; trình bày sự kiện mắt như phép thử bổ sung có giới hạn rõ; giữ kết quả không cải thiện của các thầy trong bảng đối chứng. Không cần tiếp tục dò nhãn thủ công để sử dụng các kết quả hiện có. Chưa tích hợp các mô hình nghiên cứu mới vào bản chạy camera thực tế.

![Tóm tắt kết quả](ket_qua_tong_hop.png)

**1. Đã tìm thấy gì, và sửa kết luận cũ ở đâu**

Quét 129 tệp cơ sở dữ liệu, kể cả thư mục làm việc bị bỏ qua bởi Git. Bản sao lưu và dữ liệu thử được kiểm kê riêng, không cộng thành nhãn mới. Đối chiếu bản xuất với lịch sử lưu trực tiếp trong SQLite tìm thêm năm nhận xét chưa có trong bản xuất chuẩn hóa.

| Nguồn | Số lượng thực tìm lại | Cách dùng và điều không được suy ra |
| --- | --- | --- |
| Sự kiện mắt người đã chấp nhận | 44, thuộc người 4, 7, 9 | Có 30 sự kiện dài ít nhất 1 giây. Biên phần lớn được chấp nhận từ gợi ý máy; không tự đổi bên mắt chưa rõ thành xác nhận hai mắt |
| Mức quan sát O đã hoàn thành | 471 đoạn 5 giây: O0 276, O1 101, O2 94 | Sau bỏ người 1 và người 5 dùng luyện tập còn 282 đoạn ở sáu người, rồi mới lọc lịch sử camera đủ 120 giây |
| Nhận xét bằng lời | 102, thay cho 97 ở lượt đầu | Diễn giải bằng quy tắc có giữ nguyên câu gốc; đây là nhãn yếu do trợ lý suy từ văn bản, không phải người vừa xác nhận nhãn mới |
| Quyết định “yes” đã xem gần đây | 30 chớp mắt ngắn ở clip EV001 | Ánh xạ về phiên 10-1, khoảng giây 180–300 bằng mã khung nguồn và bảng thời gian gốc; trạng thái bao phủ vẫn pending, biên vẫn approximate |

Kết luận trước “nhãn mắt dùng được chỉ ở một người” là thiếu. Bản cũ mới nhìn 38 sự kiện; tổng hợp hiện có 44, bao gồm hai sự kiện ngắn bổ sung và bốn sự kiện từ người 7, 9. Mặc dù vậy, 26/30 sự kiện dài vẫn thuộc người 4. Số nhãn nhiều hơn không đồng nghĩa đã cân bằng nhiều người.

Năm nhận xét mới tìm lại gồm ba câu đủ rõ về vẻ buồn ngủ để thêm vào phép thử nhãn yếu; một câu lưỡng lự; một câu nhắc giây 569 trong ô được chọn 590–595 nên không dùng làm đáp án tương lai. Có lưu lý do theo từng câu. Không chuyển “chưa xem”, “không rõ” hoặc “trông bình thường” thành nhãn âm của mọi hành vi.

Các tệp nguồn, trạng thái xác nhận, cờ forecast_training_eligible cũ và bên mắt đều giữ nguyên. Việc tạo cặp quá khứ–tương lai là giao thức thăm dò mới có tài liệu riêng, không phải sửa ngầm tính hợp lệ của bản nhãn cũ.

Bằng chứng: annotation_inventory.json, database_census.json, human_eye_events.json, observer_labels.json, observation_notes.json, live_notes_crosscheck.json, recent_blink_mapping.json và note_usage_audit.json.

**2. “Dự báo tương lai” được tính như thế nào**

Tại giây t, camera 10 số vẫn lấy trung bình ba cửa sổ 60 giây chồng nhau: [t−120,t−60), [t−90,t−30), [t−60,t). Sau đó trừ chuẩn cá nhân đã có; giữ cách chuẩn hóa miệng từ quá khứ của nhánh gốc. Ví dụ tại giây 300, ảnh dùng để tính đầu vào kết thúc trước giây 300; không nhìn ảnh giây 301 trở đi. Đây là quan sát trượt 120 giây sau khi sẵn sàng, không có nghĩa chỉ dự báo đúng một lần tại giây 120.

Camera 43 số giữ riêng thứ tự ba bộ 10 số thành 30 số, rồi thêm 13 số tóm tắt mắt trong 10 giây gần nhất. Tất cả vẫn kết thúc trước t. Nó cần bộ đọc mắt khi chạy và có nhiều đầu vào hơn, nên không được ghi là “cùng camera 10 nhưng thầy giúp”. Camera 43 của lượt này cũng khác camera 36 của lượt trước, vốn thêm sáu số mắt trong 60 giây.

Các đích tách riêng:

- PVT (Psychomotor Vigilance Test, bài đo thời gian phản ứng): trung bình phản ứng ít nhất 450 mili giây, tức 0,45 giây, trong khoảng sau t 30–60 giây. Cần ít nhất ba phản ứng hợp lệ; kích thích xuất hiện từ t+30, phản ứng kết thúc trước t+60, phản ứng không dưới 100 mili giây. Đây là quy ước của bài toán hiện tại, không phải chẩn đoán buồn ngủ.
- Mức O: O0 chưa thấy cụm biểu hiện rõ; O1 có dấu hiệu gợi ý; O2 biểu hiện mạnh theo hướng dẫn quan sát thử. Dự báo O≥1 hoặc O2 của một ô 5 giây đã được chấm, bắt đầu ít nhất 30 hoặc 60 giây sau thời điểm xuất điểm. O0 không khẳng định người đó chắc chắn tỉnh.
- Nhận xét vẻ buồn ngủ hoặc chớp mắt nhiều: dự báo nội dung được diễn giải của khoảng đã xem, không suy ra thời điểm chính xác bắt đầu buồn ngủ.
- Sự kiện mắt dài: bắt đầu một lần khép mắt kéo dài ít nhất 1 giây, với báo trước 5–10, 5–30 hoặc 30–60 giây tùy phép thử. Một giây là mức lọc kỹ thuật, không tự chứng minh ngủ thoáng qua.
- Chớp mắt ngắn: khép ít nhất 0,12 giây, báo trước 1–5 giây. Bao gồm chớp thông thường, không được dùng làm bằng chứng dự báo buồn ngủ.

Người 1 bị loại khỏi mọi phép thử đặc trưng/mô hình. Người 5 bị loại khỏi các mô hình học nhãn quan sát do là người luyện chấm; vẫn có thể có trong tập PVT hoặc sự kiện tự động phù hợp giao thức cũ.

Chia kiểm tra theo toàn người: khi chấm người A, dữ liệu người A không tham gia học mô hình hay chọn ngưỡng đó. Việc chọn ngưỡng và tạo đáp án mềm từ thầy đều được làm lại trong các nhóm người học bên trong. Điều này tránh trộn người trong phép học, nhưng toàn bộ người đã được dùng nhiều lần để phát triển lựa chọn nghiên cứu; chưa có nhóm xác nhận độc lập.

Với đích dạng ô/cửa sổ, ngưỡng chọn bằng người học với giới hạn báo ở tối đa 20% ô âm. Giới hạn đó có thể bị vượt trên người giữ ngoài. BA (balanced accuracy) là trung bình tỷ lệ bắt được dương và tỷ lệ giữ đúng âm. BA cân theo người tính mỗi người có trọng lượng ngang nhau trong từng loại đáp án; dùng để thấy kết quả có bị người nhiều nhãn chi phối hay không.

**3. Nhánh sự kiện: đã cứu cả những phiên bị điều kiện cảm biến loại nhầm**

Tập sự kiện thừa hưởng trước đây chỉ có 10.918 thời điểm do yêu cầu đầu vào sinh lý. Điều đó loại toàn bộ phiên 4-2, nơi có nhiều sự kiện người đã chấm. Đã dựng lại tập dùng điều kiện camera, có 14.885 thời điểm ở 33 phiên, 13 người. Không yêu cầu có điện não để camera được dự báo. Có 2.314 hàng thiếu ít nhất một đặc trưng mắt gần đây; giá trị điền thiếu chỉ tính từ người học.

Tham chiếu hỗn hợp gồm sự kiện bộ đọc mắt tự tìm và sự kiện người đã chấp nhận, không phải tất cả đã được người duyệt. Vùng chưa đủ quan sát, sự kiện đang diễn ra và vùng bảo vệ quanh sự kiện không được tự coi là âm. Với nhãn người, chỉ chấm bắt được bao nhiêu dương đã biết; không tính độ báo nhầm thật vì chưa có đủ giờ âm người duyệt.

Mỗi sự kiện cần ít nhất bốn thời điểm dự báo hợp lệ trong khoảng báo trước. Các điểm bật báo cách nhau không quá ba giây được gộp thành một đợt; chỉ thời điểm bắt đầu đợt được chấm, một đợt khớp tối đa một sự kiện. Đợt bật quá sớm rồi kéo dài không tự nhận nhiều lần đúng. Đã sửa cách chấm nhãn người để loại thời điểm đang nằm trong một sự kiện người đã biết; danh sách và mẫu số dưới đây là bản sau sửa.

| Đích | Mô hình | Bắt tham chiếu hỗn hợp | Bắt nhãn người đủ điều kiện | Báo / giờ âm máy | Tổng đợt báo | Đợt chưa chấm được |
| --- | --- | --- | --- | --- | --- | --- |
| Nhắm ≥1 giây, trước 5–10 giây | Camera 10 tuyến tính | 0/89 | 0/21 | 0.68 | 2 | 0 |
| Nhắm ≥1 giây, trước 5–10 giây | Camera 43 tuyến tính | 0/89 | 0/21 | 0.00 | 4 | 4 |
| Nhắm ≥1 giây, trước 5–10 giây | Camera 43 cây | 0/89 | 0/21 | 3.40 | 11 | 1 |
| Nhắm ≥1 giây, trước 5–30 giây | Camera 10 tuyến tính | 3/123 | 3/28 | 3.89 | 23 | 12 |
| Nhắm ≥1 giây, trước 5–30 giây | Camera 43 tuyến tính | 14/123 | 10/28 | 3.89 | 49 | 21 |
| Nhắm ≥1 giây, trước 5–30 giây | Camera 43 cây | 0/123 | 0/28 | 4.38 | 12 | 3 |
| Nhắm ≥0,12 giây, trước 1–5 giây | Camera 10 tuyến tính | 9/1253 | 2/55 | 3.26 | 49 | 34 |
| Nhắm ≥0,12 giây, trước 1–5 giây | Camera 43 tuyến tính | 52/1253 | 11/55 | 5.43 | 266 | 204 |
| Nhắm ≥0,12 giây, trước 1–5 giây | Camera 43 cây | 75/1253 | 12/55 | 3.80 | 251 | 169 |

Bảng dùng ngân sách chọn ngưỡng năm đợt không khớp trên một giờ âm máy trong người học; thử cả mức mười đã lưu ở all_comparisons.csv. Hai cách tính mẫu số sự kiện người và tham chiếu hỗn hợp có điều kiện quan sát khác nhau; không xem chúng là hai bộ nhãn hoàn hảo đồng nhất.

Ở nhắm dài trước 5–30 giây, hai mô hình tuyến tính cùng có 8 đợt báo trong 2,054 giờ được máy coi là âm, tức 3,894 đợt/giờ âm máy. Tuy nhiên, tổng đợt báo tăng từ 23 lên 49; số đợt chưa chấm được tăng từ 12 lên 21. Vì vậy không thể diễn đạt là tăng phát hiện mà “không tăng gánh nặng cảnh báo” ngoài thực tế. Không được coi 21 đợt chưa chấm đó đều đúng hoặc đều sai.

| Người | Sự kiện người đủ điều kiện | Camera 10 bắt | Camera 43 bắt |
| --- | --- | --- | --- |
| 4 | 25 | 2 | 9 |
| 7 | 2 | 0 | 0 |
| 9 | 1 | 1 | 1 |

Kiểm tra bổ sung sau khi xem hình: cách gộp gốc đặt lại đợt cảnh báo ở mỗi khoảng mất đầu vào, nên một trạng thái nguy cơ kéo dài có thể sinh nhiều lần bắt đầu. Giữ nguyên điểm và ngưỡng, đã chạy hai quy tắc thận trọng hơn:

| Mô hình | Quy tắc gộp | Bắt nhãn người | Tổng đợt báo | Báo trên vùng âm máy |
| --- | --- | --- | --- | --- |
| CAM10_LR | original_reset_at_missing | 3/28 | 23 | 8 |
| CAM10_LR | bridge_up_to3s | 0/28 | 8 | 4 |
| CAM10_LR | merge_up_to10s | 0/28 | 7 | 4 |
| CAM43_LR | original_reset_at_missing | 10/28 | 49 | 8 |
| CAM43_LR | bridge_up_to3s | 7/28 | 28 | 6 |
| CAM43_LR | merge_up_to10s | 6/28 | 20 | 5 |

original_reset_at_missing là cách gộp gốc; bridge_up_to3s nối các điểm bật báo cách nhau tối đa 3 giây kể cả khi giữa chúng mất đầu vào; merge_up_to10s gộp đến 10 giây. Quy tắc 10 giây còn gộp cả các đoạn điểm thấp ngắn, nên đây là kiểm độ nhạy của chính sách cảnh báo, không phải so mô hình mới đã chọn ngưỡng lại. Không tự gán âm cho thời gian thiếu dữ liệu.

Với chớp ngắn, camera 43 tuyến tính giảm từ 11/55 xuống 9/55 rồi 2/55; bản cây giảm từ 12/55 xuống 11/55 rồi 3/55. Gộp 10 giây cũng có thể gom các chớp thật gần nhau. Số lần bắt được phải đi cùng quy tắc phát cảnh báo và không được diễn đạt như năng lực dự báo ổn định bất kể chính sách.

Camera 43 bắt 10/28, tức 35,7%, với thời gian báo trước trung vị của các lần khớp là 17,68 giây. Bỏ người 4 khỏi phần chấm, hai mô hình đều chỉ còn 1/3; phép này không học lại mô hình. Đây là hạn chế quan trọng nhất của kết quả có vẻ tốt.

Đối chứng dịch vòng điểm dự báo trong cùng phiên được chạy 200 lần, giữ nội dung điểm nhưng phá vị trí tương đối với sự kiện. Camera 43 có 10 lần khớp thật; trung vị sau dịch là 6, khoảng 2,5–97,5% là khoảng 3–10; 10/200 lượt dịch đạt ít nhất 10. Camera 10 có 3 lần khớp, trung vị dịch 2. Đối chứng này có điều kiện trên tín hiệu đã có, không là kiểm định xác nhận độc lập hoặc ngưỡng ý nghĩa sau khi đã thử nhiều nhánh.

Trên tập cũ trước khi bỏ điều kiện cảm biến, nhánh 30–60 giây có camera 43 bắt 5/8 nhãn người; trung vị sau dịch cũng là 5 và 51,5% lượt dịch đạt ít nhất 5. Do đó không có bằng chứng thuyết phục về lợi thế đúng thời điểm ở khoảng xa hơn này.

Ở chớp ngắn 1–5 giây, camera 43 cây bắt 12/55 nhãn người đủ điều kiện; camera 43 tuyến tính 11/55. Trong 26 sự kiện ngắn gần đây của người 10 đủ điều kiện, hai mô hình tương ứng bắt 3 và 4. Nhãn gần đây đã thực sự được đưa vào phép chấm; mức bắt còn thấp và biên vẫn xấp xỉ. Không gọi đó là dự báo ngủ.

Kiểm bộ đọc mắt trên nhãn người cho thấy nó chồng lấp 22/30 sự kiện dài. Đây là độ phủ ở những sự kiện được chọn, không chứng minh biên khởi đầu đúng. Có kiểm thêm 76 cặp ảnh đã chấm, nhưng chỉ sáu cặp mắt đóng; không dùng tập ảnh ít và được chọn này để quảng bá độ chính xác tổng quát.

![Diễn biến trên cả bốn phiên có nhãn mắt dài](dien_bien_bon_phien.png)

**4. Nhận xét “buồn ngủ”, “bình thường” và “chớp mắt nhiều” đã được dùng ra sao**

Đã chạy đích O≥1, O2 và nhận xét buồn ngủ, mỗi loại ở hai mức báo trước 30 và 60 giây. Sau phát hiện năm ghi chú mới, đã chạy lại hai đích nhận xét và mô hình phụ học từ nhận xét; kết quả cũ từ 97 ghi chú giữ để truy nguyên, không dùng thay bản 102 ghi chú.

| Đích tương lai | Mô hình camera 10 | Bắt dương | Báo sai | BA gộp | BA cân theo người |
| --- | --- | --- | --- | --- | --- |
| O ≥ 1, trước 30 giây | cây | 104/133 | 23/76 | 73.97% | 49.58% |
| O2, trước 30 giây | cây | 78/81 | 48/128 | 79.40% | 62.50% |
| O ≥ 1, trước 60 giây | cây | 98/126 | 21/73 | 74.51% | 48.99% |
| O2, trước 60 giây | cây | 2/77 | 8/122 | 48.02% | 56.61% |
| Nhận xét buồn ngủ, trước 30 giây | tuyến tính | 15/16 | 0/15 | 96.88% | 83.33% |
| Nhận xét buồn ngủ, trước 60 giây | tuyến tính | 12/13 | 0/14 | 96.15% | 91.67% |

Ở O≥1 trước 30 giây, 209 ô gồm 133 dương và 76 âm ở sáu người. Camera 10 cây đạt BA gộp 73,97%, nhưng cân theo người còn 49,58%. Ở O2, dương tập trung mạnh vào người 4. Ví dụ “bắt 22/22 ô O2 mới” chỉ là 22 ô đích thuộc một người có ô quá khứ đã chấm thấp hơn, không phải 22 lần khởi phát độc lập. Không cộng các ô lân cận thành nhiều người hoặc nhiều sự kiện mới.

Với 102 ghi chú, còn 31 khoảng đủ dùng trước 30 giây: 16 được diễn giải có vẻ buồn ngủ, 15 không có vẻ buồn ngủ. Camera 10 tuyến tính bắt 15/16 và không báo ở 15/15 âm. Nhưng dùng nguyên đặc trưng camera 120 giây đầu tiên đủ chất lượng của mỗi phiên, không cập nhật tiếp, cũng đạt 15/16 và 0/15. Mô hình chỉ dùng thời gian đã trôi và thứ tự phiên đạt 16/16, 0/15. Ở trước 60 giây, camera cập nhật và camera giữ nguyên đều đạt 12/13, 0/14. Các số này phù hợp với ảnh hưởng phiên, người và cách chọn khoảng chấm; chưa chứng minh mô hình nhận ra chuyển biến sắp xảy ra.

“Chớp mắt nhiều” được tách thành đích riêng, không đổi thành buồn ngủ. Đã đọc nguyên văn, kiểm câu nói nhiều/lặp lại hoặc nói rõ không chớp, loại các phạm vi dài trộn nhiều trạng thái và câu có mốc thời gian ngoài ô. Sau ghép camera, trước 30 giây có 20 dương của người 4, 7 và đúng một âm của người 11; trước 60 giây có 17 dương và một âm. Đã thực sự chạy các mô hình camera và thầy trên hai tập này để kiểm tra giới hạn: camera 10 tuyến tính và cây đều bắt 0/20, báo sai 1/1 ở trước 30 giây; trước 60 giây là 0/17, 1/1.

Đây là sự suy biến của cách chia dữ liệu: khi giữ người 11 ngoài, phần học không còn ví dụ âm; khi giữ người nhiều dương ngoài, các nhóm bên trong quá ít và thiếu lớp. Không thể dùng tỷ lệ đó để kết luận hành vi không dự báo được nói chung. Tệp frequent_blink_note_audit.json ghi từng câu, lý do giữ/loại, số lần khép do máy đếm trong phạm vi tương ứng và phạm vi quá khứ. Nhãn “trông bình thường” không được lén dùng làm “không chớp”.

Thông tin sinh lý không có đủ ở mọi ô quan sát. Ví dụ O≥1 trước 30 giây:

| Nguồn | Số hàng đủ toàn bộ đầu vào | Tổng hàng |
| --- | --- | --- |
| Mắt gần đây | 167 | 209 |
| EEG | 110 | 209 |
| EOG | 110 | 209 |
| EMG | 110 | 209 |
| ECG | 110 | 209 |
| PVT | 110 | 209 |
| KSS | 148 | 209 |

Đó là số hàng đủ mọi giá trị của từng nguồn, không phải số người. Mô hình điền thiếu từ phần học. Vì thế kết quả thầy trên nhãn quan sát còn chịu giới hạn bao phủ nguồn, bên cạnh mất cân bằng nhãn và cách chọn khoảng.

**5. Các thầy được thử và tác dụng thực đo được**

“Thầy” là mô hình được dùng thêm thông tin trong lúc học; “trò” là mô hình cuối chỉ nhận camera. Nếu cho trò thêm đặc trưng mắt mới lúc chạy, đó là thay đầu vào, phải báo riêng. Các nguồn đã thử xuyên hai lượt gồm camera mạnh, EEG (điện não), EOG (điện mắt), EMG (điện cơ), ECG (điện tim), PVT quá khứ và KSS (Karolinska Sleepiness Scale, điểm buồn ngủ tự báo theo phiên), cùng các tổ hợp. KSS theo phiên không phải nhãn thời điểm sắp nhắm mắt.

Trên PVT, các thầy học cùng đích tương lai rồi cung cấp điểm mềm cho trò. Điểm mềm là mức tin cậy liên tục thay vì chỉ 0/1; ở cấu hình này mục tiêu học của trò trộn 75% đáp án PVT và 25% điểm thầy. Có đối chứng làm mềm nhãn không dùng thông tin thầy và xáo điểm thầy để kiểm liệu thay đổi chỉ do việc học bớt cứng. Thầy được dựng lại trong từng nhóm học để không dùng đáp án người đang kiểm.

Kết quả dưới đây từ lượt trước trên cùng 217 cửa sổ, 13 người, giữ để đánh giá các nguồn sinh lý đầy đủ và so cùng trò cây:

| Cùng trò cây, cùng 217 cửa sổ | Bắt chậm / 47 | Báo sai / 170 | Δ BA, điểm % | Khoảng 95% của Δ |
| --- | --- | --- | --- | --- |
| Camera 10, cây | 21/47 | 43/170 | +0.00 | [+0.00; +0.00] |
| Trò học camera mạnh | 22/47 | 41/170 | +1.65 | [+0.00; +4.19] |
| Trò học EEG | 24/47 | 43/170 | +3.19 | [-0.56; +7.56] |
| Trò học EOG | 21/47 | 48/170 | -1.47 | [-6.23; +3.10] |
| Trò học EMG | 22/47 | 42/170 | +1.36 | [+0.00; +3.57] |
| Trò học ECG | 19/47 | 40/170 | -1.25 | [-4.94; +1.62] |
| Trò học PVT | 22/47 | 44/170 | +0.77 | [-2.85; +3.24] |
| Trò học KSS | 21/47 | 40/170 | +0.88 | [-2.57; +4.07] |
| Trò học EEG + PVT | 23/47 | 41/170 | +2.72 | [-1.13; +5.61] |
| Trò học camera + EEG | 23/47 | 42/170 | +2.42 | [-0.29; +5.65] |
| Trò học EEG + EOG + EMG | 26/47 | 49/170 | +3.55 | [-0.43; +6.87] |

EEG giúp tăng từ 21 lên 24/47 đoạn chậm và giữ 43/170 báo sai ở phép so này; tăng BA 3,19 điểm phần trăm nhưng khoảng bất định còn từ −0,56 đến +7,56. Các tổ hợp có thể tăng bắt dương kèm tăng báo sai. Chưa nguồn nào đạt bằng chứng ổn định vượt camera, làm mềm nhãn và xáo thầy qua các kiểm tra. Kết quả này không có nghĩa EEG hoặc những nguồn khác vô ích trong mọi dữ liệu/mô hình.

Ở lượt cứu nhãn, đã thêm hai đường thử: dự báo trực tiếp nhãn quan sát tương lai bằng chín nguồn EYE, EEG, EOG, EMG, ECG, PVT, KSS, tổ hợp PHYSIO và đối chứng thời gian/thứ tự phiên; đồng thời học mô hình phụ từ O/nhận xét để hỗ trợ đích PVT. EYE là tóm tắt mắt gần đây; PHYSIO là tổ hợp các đầu vào sinh lý trong bộ dữ liệu. Thời gian/thứ tự phiên là đối chứng, không là bằng chứng thầy sinh lý.

Trong đường hỗ trợ PVT, mô hình phụ học dự đoán mức O hoặc vẻ buồn ngủ hiện tại từ camera 10 số của người học. Điểm phụ được tạo bằng mô hình chưa học người nhận điểm, rồi ghép vào trò dự báo PVT. Khi dùng thật vẫn chỉ cần camera, nhưng mô hình có thêm các điểm suy ra, không phải y nguyên công thức trộn đáp án mềm. Đáp án tương lai vẫn là PVT, không trộn nhãn O với nhãn phản ứng chậm.

| Cùng trò cây, cùng 422 cửa sổ | Bắt chậm / 95 | Báo sai / 327 | BA gộp | BA cân theo người |
| --- | --- | --- | --- | --- |
| Không học nhãn quan sát phụ | 53/95 | 66/327 | 67.80% | 65.33% |
| Học mức O | 48/95 | 69/327 | 64.71% | 63.68% |
| Học nhận xét buồn ngủ mới nhất | 51/95 | 66/327 | 66.75% | 69.60% |
| Học cả O và nhận xét | 47/95 | 74/327 | 63.42% | 67.08% |
| Đối chứng: xáo đáp án các nhãn phụ | 52/95 | 58/327 | 68.50% | 57.70% |

Ở mô hình phụ học nhận xét, thay đổi BA gộp so với camera là −1,05 điểm phần trăm, khoảng bất định [−3,16; +1,72]. BA cân theo người có tăng, nhưng đó là thước đo khác; tổng bắt dương không tăng và so đối chứng xáo chưa chứng minh lợi ích chắc. Mô hình kết hợp O + nhận xét còn giảm bắt và tăng báo sai. Bản mới nhất dùng đủ 102 nhận xét; kết quả từ 97 nhận xét vẫn nằm trong thư mục cũ để kiểm lại.

Trong 36 cửa sổ có phản ứng quá khứ chưa chậm nhưng tương lai chậm, camera 10 cây và mô hình phụ nhận xét đều bắt 9/36. Ở đúng giây 120 của tập mở rộng, camera bắt 0/5 đoạn chậm, báo 3/23 âm; học nhận xét bắt 1/5, báo 4/23. Chỉ một trường hợp tăng thêm không đủ để chọn mô hình mới theo kết quả này.

Đối chiếu thay biểu diễn của lượt trước: camera 36 tuyến tính ở tập 217 cửa sổ bắt 24/47 và báo 30/170, so với camera 10 tuyến tính 19/47 và 42/170. Đây là gợi ý mất thông tin khi nén trung bình 10 số; nó vẫn là nghiên cứu thăm dò và không được tính là công của thầy.

**6. Kiểm chứng đã hoàn tất, và giới hạn còn lại**

Đã tính lại số đếm từ tệp dự đoán cho 21 nhóm; đối chiếu 76 dấu vân tay nguồn, không nguồn đã ghi nhận nào bị đổi. Bốn kiểm tra hành vi đạt: vùng chưa biết/đang có sự kiện không thành âm; ghép một đợt báo với tối đa một sự kiện và dùng đúng đầu đợt; loại thời điểm đang có sự kiện người; sửa giả dữ liệu/đáp án người giữ ngoài không làm thay đổi điểm từ mô hình phụ.

Đã kiểm lại 32 phương pháp đối chứng giữ nguyên đầu phiên/thời gian, ánh xạ khung nguồn của cả 30 chớp mới và 99 thời điểm camera trải từ đầu, giữa đến cuối các phiên. Cắt bỏ hoặc thay giá trị ảnh tương lai không làm đổi đặc trưng trước mốc kiểm. Danh sách người học/chấm và người nhận điểm thầy không giao nhau ở các nhóm được lưu.

Những kiểm tra này xác nhận hành vi mã, phép đếm, nguồn và thứ tự thời gian trong phạm vi đã kiểm. Chúng không biến nhãn máy thành nhãn người hoặc biến dữ liệu đã dùng phát triển thành xác nhận độc lập. Khoảng 95% được lấy lại mẫu theo toàn người 3.000 lần trên dự đoán cố định, không học lại; chưa khử ảnh hưởng thử nhiều nhánh và chọn sau khi xem số liệu.

Đã đề nghị ba tác vụ agent ở vòng trước, nhưng cả ba lượt CLI bị hệ thống trả upstream_request_rejected trước khi nghiên cứu; không có kết quả kiểm định độc lập từ agent khác. Lượt này do tác nhân chính thực hiện và kiểm bằng mã. Không trình bày các nhánh chạy song song như thể ba người đánh giá độc lập.

Các thử nghiệm đều dùng dữ liệu cục bộ. Công cụ tìm tài liệu ngoài trả lỗi route_not_found nên báo cáo không bổ sung trích dẫn mạng chưa kiểm được. Không có dữ liệu gửi lên dịch vụ ngoài, không commit/push hay triển khai mô hình. Không đo tốc độ toàn bộ đường video trên ESP32-P4 và không suy tốc độ đó từ tốc độ mô hình nhỏ.

**7. Phương án trình bày đồ án từ bằng chứng hiện có**

Luồng minh họa có thể dùng ngay: nhận 120 giây quá khứ → tạo 10 số camera theo nhánh hiện có → xuất điểm nguy cơ phản ứng chậm 30–60 giây sau → lưu điểm, thời điểm và chất lượng đầu vào. Giữ đầu dự báo sự kiện mắt 5–30 giây thành nhánh nghiên cứu bổ sung; hình diễn biến bốn phiên đã có để minh họa việc xuất điểm trước sự kiện bằng dữ liệu ghi sẵn. Đây là mô phỏng theo thời gian của dữ liệu đã có, chưa phải bản webcam được xác nhận.

Các đóng góp có thể bảo vệ bằng bằng chứng:

- Tận dụng được nhãn người rải rác, cả lịch sử lưu chưa xuất; theo dõi nguồn và thời gian, không đánh đồng các loại nhãn.
- Dựng phép dự báo đúng chiều thời gian và so thầy–trò trên cùng người/cửa sổ/đích; phân biệt thông tin thầy với việc thay đầu vào camera.
- Phát hiện một điều kiện cảm biến đã làm mất phiên có nhãn người; sửa điều kiện đủ dữ liệu cho nhánh camera.
- Thực hiện các đối chứng bộc lộ ảnh hưởng người/phiên, mất thứ tự thời gian, thiếu ví dụ âm và số lần báo không chấm được.
- Ghi rõ tín hiệu khả quan của camera có diễn biến mắt và giới hạn tập trung ở một người; báo trung thực các thầy chưa chứng minh cải thiện.

Câu kết luận phù hợp: “Trên dữ liệu phát triển hiện có, quy trình dự báo từ 120 giây quá khứ đã được triển khai và kiểm tra; bổ sung diễn biến camera cho tín hiệu dự báo sự kiện mắt, nhưng khả năng khái quát và lợi ích chuyển kiến thức từ các nguồn thầy chưa được xác nhận.” Không thể bảo vệ câu “đã chứng minh mọi thầy đều giúp” hoặc “đã dự báo buồn ngủ thật” bằng các số hiện tại.

Nếu về sau có dữ liệu người mới, dùng giao thức và mô hình đã chọn trước khi xem đáp án để xác nhận. Đó là công việc tương lai, không là điều kiện buộc người dùng làm thêm ngay để nhận kết quả lượt này. Không tiếp tục chọn vô hạn cấu hình trên cùng nhóm người rồi gọi cấu hình cao nhất là xác nhận.

**8. Tệp giao và cách kiểm lại**

- BAO_CAO_KET_QUA.md / .txt: bản báo cáo này.
- all_comparisons.csv: toàn bộ phép so lượt cứu nhãn, có cột phiên bản ưu tiên và phạm vi chấm; không cộng các mẫu số giữa các dòng.
- teacher_pvt_reference.csv: bảng tham chiếu thầy PVT và thay biểu diễn từ lượt trước.
- ket_qua_tong_hop.png / .svg: hình tổng hợp; dien_bien_bon_phien.png: các phiên có nhãn mắt dài, gồm cả phiên mô hình bỏ sót.
- final_summary.json, verification.json, verify.log, final_causal_checks.json: kết luận máy đọc được và kiểm chứng.
- note_usage_audit.json, frequent_blink_note_audit.json, human/note_interpretations_latest.json: từng nhận xét gốc, diễn giải và khả năng dùng.
- event_sensitivity.json, event_person_supplement.json: đối chứng dịch thời gian và bỏ người nhiều sự kiện khỏi phần chấm.
- alarm_gap_sensitivity.json, alarm_gap_comparisons.csv: 18 phép chấm lại với điểm/ngưỡng cố định, kiểm tác động bắt đầu lại cảnh báo sau khoảng mất đầu vào và cách gộp đợt báo.
- Mỗi nhóm trong human/, auxiliary_latest_*/, events/ và events_cameraonly/ có predictions.npz, results.json, giao thức và nhật ký chia người/ngưỡng. predictions.npz là tệp mảng số, đọc bằng NumPy; all_comparisons.csv dễ xem hơn.
- code_and_runtime_manifest.json: dấu vân tay mã, đầu ra, nguồn và phiên bản Python/thư viện. Chưa có thời gian chạy toàn hệ thống được đo.

Mã ở ir_eeg_poc/tools/forecast120_rescue/. Có thể kiểm lại mà không huấn luyện bằng:

```powershell
& .\ir_eeg_poc\.venv\Scripts\python.exe ir_eeg_poc\tools\forecast120_rescue\verify.py
& .\ir_eeg_poc\.venv\Scripts\python.exe ir_eeg_poc\tools\forecast120_rescue\build_report.py
```

Các lệnh học từ chối ghi đè dự đoán đã hoàn tất. Lượt này phụ thuộc các tệp camera/sinh lý cục bộ và nguồn của lượt trước; không là gói có thể chạy trên máy trống chỉ với mã Python. Trình tự xử lý và các nguồn đầu vào được lưu trong mã/giao thức; giữ nguyên các tệp lịch sử 97 ghi chú nếu cần tái lập đúng phép so trung gian, không thay chúng bằng bản 102 ghi chú mà vẫn giữ tên kết quả cũ.
