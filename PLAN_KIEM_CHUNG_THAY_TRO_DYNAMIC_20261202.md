# Kiểm chứng vì sao trò dynamic được lợi từ thầy

Ngày lập: 02/12/2026. Cập nhật cùng ngày theo mục tiêu đồ án: so các họ camera trước, rồi đo lợi ích thầy trên nhiều họ trò. Trạng thái thực hiện: đã chạy 23 nhánh thích nghi trên dữ liệu thật, ba seed cho mạng chuỗi, kiểm bổ sung người 1 và nạp lại 29 mô hình. Hai quy trình tái lập nguyên nguồn Phong chưa xác nhận được do thiếu đúng đầu vào. Báo cáo: [FINAL_REPORT.md](ir_eeg_poc/outputs/dynamic_teacher_audit_20261202_run01/FINAL_REPORT.md). Mục 10 bổ sung và thay giới hạn 15 nhánh của bản đầu; các mục sau mô tả thiết kế, kết quả và sai khác thực tế nằm ở báo cáo.

## 1. Câu trả lời cần nhận và giới hạn công việc

Phải trả lời bốn câu: (1) lợi ích có còn sau khi sửa thang điều chuẩn và làm đối chứng mạnh hơn; (2) lợi ích đến từ camera bổ sung, PVT, EEG hay cách huấn luyện; (3) chuyển động đầu có đang tạo kết quả khó diễn giải; (4) trên cùng bài toán, trò có thầy có hơn các phương án camera đã có không.

Không đặt trước kết luận “10 đặc trưng yếu nên cần thầy”. Hiện chỉ có điểm được tác giả báo cáo tốt hơn một số đối chứng, chưa có bằng chứng vượt camera 13 đặc trưng hoặc các phương án lịch sử trên cùng phép chấm. Bộ head_brow cũng được báo cáo tăng, nên dynamic không phải trường hợp duy nhất.

Đây là nhánh kiểm chứng có giới hạn, bổ sung cho PLAN_CAMERA_FAIR_PC_ESP_20261130.md. Yêu cầu hiện tại cho phép xem lại thầy–trò trong phạm vi này; không tự mở lại toàn bộ chiến dịch EEG, tải dữ liệu mới, học ResNet mới hoặc triển khai phần cứng. Không sửa kết quả lịch sử.

## 2. Những bằng chứng phải giữ đúng

- Nguồn Phong: commit 49b6bbe7af103aac383b3a7d609eb7e997941aec; bản kiểm tại tmp_kss_audit_20261202/training/kss.
- Dynamic gồm 10 số: mar_p95, yawn_frac, pitch_std, nod_rate, yaw_std, roll_std, motion, scale_std, brow_std, brow_p95. Đây là thống kê cửa sổ 60 giây; kết quả chính của nguồn được chấm theo cả phiên khoảng 10 phút.
- Ba số camera thêm trong all13: pitch_mean, yaw_mean, brow_mean. Bỏ chúng có thể giảm phụ thuộc tư thế nhưng chưa chứng minh bền hơn trên camera mới.
- Đã xác nhận nhân sample_weight thêm N phiên tương đương tăng C thêm N lần; cả trò có/không thầy chịu tác động. Chưa biết tác động lên điểm thật. C điều khiển mức hạn chế trọng số mô hình; C lớn hơn nghĩa là hạn chế yếu hơn.
- Có dữ liệu DROZY gốc trên máy; chưa xác nhận đủ đúng mô hình trích đặc trưng hoặc bộ đặc trưng của Phong. Không viết rằng máy không có DROZY. Không thay bằng mô hình gần giống rồi gọi là tái lập chính xác.
- Hồ sơ outputs/assisted_review_20261108/user_review_20261109/receipt.json ghi 18 head_nod bị người dùng bác bỏ, lý do ordinary_head_motion_or_camera_view. Đây là nhãn lịch sử cho đề xuất cũ, chưa phải tỷ lệ sai của mã Phong hoặc toàn DROZY.
- MRL CNN64/ResNet18 đạt điểm cao ở mắt mở/nhắm trên tập chọn mô hình. Không đặt điểm đó vào bảng KSS hay suy rằng chính ResNet18 đã được thầy EEG hướng dẫn rồi thất bại.

## 3. Bước 0 — Khóa đầu vào và kiểm lại kết quả gốc

1. Kiểm kê mô hình, đặc trưng, phiên bản thư viện, nhãn KSS và các dự đoán từng phiên đã có. Ưu tiên dùng lại tệp; không huấn luyện lại bộ mắt MRL.
2. Tách bảng tái lập nguồn 14 người/36 phiên khỏi bảng so sánh chung. Nếu đủ đúng đầu vào, chạy lại hai quy trình nguồn: dynamic có thầy và không thầy, lưu dự đoán từng phiên và cấu hình từng lượt. So với 0,894/0,844; sai khác phải giải thích trước khi nói đã tái lập.
3. Nếu thiếu đầu vào, ghi chính xác tệp thiếu và kết quả nào không tái lập được. Chỉ tiếp tục bản dựng gần đúng khi ghi nhãn rõ, dùng chung đầu vào cho mọi nhánh; không dùng nó phủ định số gốc.
4. Tận dụng kiểm tra đại số trọng số đã có, thêm kiểm tổng trọng số và người không giao nhau khi ghép bộ chạy. Không lặp lại các kiểm tra đã đạt nếu mã không thay đổi.

Đi tiếp khi đầu vào có nguồn xác định và so sánh có thể chạy công bằng. Nếu chưa đủ, kết luận phần tái lập là chưa xác nhận; hoàn thành các phân tích mã/nhãn còn làm được, không kéo dài tìm kiếm vô hạn.

## 4. Phép chấm chung cho toàn bộ câu hỏi

- Bài chính duy nhất: KSS <=5 / >=6, một dự đoán mỗi phiên. KSS là mức buồn ngủ tự báo theo phiên; không coi nó là nhãn từng lần gật hoặc mắt đóng.
- Dùng người 2–14 để phát triển và đánh giá chéo bỏ từng người. Trong phần học của mỗi lượt ngoài, chia ba nhóm người bên trong để chọn C. Người 1 không dùng chọn; chỉ chấm một lần sau khi khóa nếu đủ đầu vào, ghi là người giữ ngoài vòng mới đã từng được xem trong lịch sử.
- Thầy tạo hướng dẫn cho một người phải học không có người đó; ở lượt chọn nội bộ cũng không được chứa người kiểm nội bộ. Chuẩn hóa và mọi bước lựa chọn đều nằm đúng phần học.
- Giữ cùng video, nhịp trích, khoảng thời gian và điều kiện thiếu mặt. Mọi nhánh dùng thêm sinh lý chấm trên tập giao đồng bộ chung; camera không bị chấm trên tập dễ hơn. Ghi riêng số phiên bị loại và lý do.
- Mức nền cá nhân: lấy khoảng [0,120) giây của phiên sớm nhất có dữ liệu. Trong phép so mới, chấm mọi phiên trên [120,600) để không chấm lại đoạn dùng làm nền. Không khẳng định nền là tỉnh nếu chưa được xác nhận. Giữ cùng cách lấy nền cho mọi nhánh. Bảng nguồn vẫn giữ giao thức gốc riêng.
- Chuẩn hóa trọng số trò để tổng bằng số phiên học, sau cân bằng lớp và chia đều trọng số phiên cho các đoạn. Không để tăng số đoạn tự tăng sức nặng của phiên.
- Chọn C trong {0.003, 0.03, 0.3, 3, 30}, cùng ngân sách cho mọi trò logistic. Không mở rộng lưới vì điểm kiểm ngoài chưa đẹp. Ngưỡng phân loại cố định 0,5 trong phép so cơ chế.
- Với nhánh chia đoạn: cố định K=2 cửa sổ; alpha=0,5. Đây là thiết kế lấy từ thí nghiệm đã xem, nên kết quả là kiểm chứng thăm dò trên dữ liệu cũ. Không gọi là kiểm định xác nhận hoàn toàn độc lập.
- Nhãn thầy cho đoạn dùng cùng công thức kss_split của nguồn, đánh dấu rõ là nhãn ước lượng. Các nhánh thầy dùng cùng cách ghép và C=0,3; không chọn thầy riêng để ép tăng điểm.

## 5. Bước 1 — Tách cách học và nguồn hướng dẫn, 8 nhánh chính

Mọi trò trong bảng này nhận cùng 10 đặc trưng dynamic.

| Mã | Huấn luyện | Câu hỏi |
|---|---|---|
| D0 | Không thầy, một mẫu mỗi phiên, nhãn KSS cứng | Mốc sau chuẩn hóa trọng số và chọn C |
| D1 | Không thầy, chia đoạn K=2, nhãn KSS phiên cho đoạn | Chia đoạn có giúp không? |
| D2 | Như D1, nhãn làm mềm cố định 0,1/0,9 | Hạn chế quá tự tin có đủ không? |
| T10 | Chia đoạn, thầy chỉ camera dynamic10 | Thầy camera cùng thông tin có giúp không? |
| T13 | Như T10, thầy camera all13 | Ba đặc trưng mặt thêm có giúp không? |
| TP | Như T13, thêm PVT | Phản xạ bổ sung có giúp không? |
| TE | Như T13, thêm EEG | Điện não bổ sung có giúp không? |
| TPE | Như T13, thêm PVT và EEG | Hai nguồn cùng nhau có giúp không? |

Thầy T10/T13 dùng một nhóm camera. TP/TE dùng nhóm [camera + nguồn bổ sung]. TPE trung bình hai nhóm [camera+PVT] và [camera+EEG], giống cấu trúc nguồn. Mọi thầy đều hồi quy KSS để tạo nhãn đoạn. Hiệu số giữa nhánh là đóng góp trong thiết kế này, không phải phần trăm thông tin sinh lý tuyệt đối.

Nếu làm mềm nhãn đã ngang thầy: kết luận chưa chứng minh cần thông tin thầy. Nếu T13 hơn T10 nhưng TP/TE không hơn T13: lợi ích phù hợp với camera bổ sung hơn là bằng chứng EEG/PVT. Nếu TP/TE/TPE hơn đối chứng camera tương ứng: có dấu hiệu nguồn bổ sung giúp, vẫn phải xét bất định theo người.

Không suy rằng smoothing cố định không thắng thì mọi cơ chế điều chuẩn đã bị loại. Một đối chứng chỉ kiểm giả thuyết trong phạm vi đã chọn.

## 6. So sánh camera — thực hiện trước phân tích thầy, 5 nhánh ngoài D0

| Mã | Ứng viên | Quy tắc |
|---|---|---|
| C13 | Logistic all13, không thầy | Cùng chuẩn hóa, nền, danh sách phiên và chọn C như D0 |
| CE | Bộ đặc trưng mắt đã có + logistic | Học lại theo KSS phiên, không dùng điểm MRL mở/nhắm làm điểm KSS |
| C24 | Chuỗi camera 24 kênh, gộp thành trung bình và độ lệch chuẩn + logistic | Đối chứng cùng nguồn thông tin với CS để tách lợi ích đặc trưng khỏi bộ học chuỗi |
| CS | Một mô hình camera chuỗi 24 kênh đã có | Chốt kiến trúc trước; học KSS theo phiên bằng cách gộp đầu ra trong phiên; ghi là bản thích nghi nếu khác mục tiêu nguồn |
| CI | Đặc trưng ảnh mắt học bởi một CNN64/ResNet18 MRL đã lưu, gộp theo thời gian + logistic | Khóa bộ trích trước bằng bằng chứng MRL; không chọn bộ mắt bằng KSS kiểm ngoài; giảm chiều chỉ học trong nhóm huấn luyện |

CS chỉ chọn tối đa hai mức điều chuẩn và số vòng học trong phần nội bộ, dùng ba seed 11/29/47 (seed là mã khởi tạo). Báo cả ba; không lấy riêng lần tốt nhất. Không thêm mục tiêu EEG/PVT vào CS ở phép so camera này. Dùng bộ mắt cố định có sẵn; không chạy mọi tổ hợp bộ mắt x mô hình. CI dùng một bộ trích ảnh đã khóa, không học lại CNN/ResNet trong vòng này; dùng PCA 8 chiều nếu cần nén, PCA chỉ khớp trên người học. CI là bản thích nghi cho KSS, không phải tái lập nguyên các mạng ảnh I5/I30/E30 cũ.

So theo cặp người/phiên với D0 và các trò có thầy. Kết quả này trả lời khả năng dự đoán KSS theo phiên, không quyết định mô hình nào bắt sự kiện tức thời hoặc dự đoán phản xạ tốt hơn. Nếu thiếu mã/đầu vào của CS, ghi thiếu và dừng nhánh; không thay bằng mạng mới tùy ý.

## 7. Bước 3 — Kiểm nghi ngại đầu, tối đa 4 nhánh thêm

Chạy D1 và TPE trong hai phiên bản: bỏ riêng nod_rate; bỏ toàn bộ sáu đặc trưng đầu khỏi trò. Giữ nguyên cấu hình thầy, công thức nhãn và ngân sách chọn C để đo việc trò có cần đầu vào đầu hay không. Đây không phải phép loại mọi thông tin đầu khỏi toàn hệ; thầy vẫn có thể truyền ảnh hưởng ấy qua nhãn. Không mở thêm bảng cấu hình nếu chưa rõ.

Dùng lại 18 đề xuất gật bị bác bỏ: nối mã phiên/video và thời gian gốc, khử bản sao, rồi đối chiếu nod_rate và điểm trò trên cửa sổ chứa chúng. Ghi điểm tăng/giảm, quyết định KSS và loại chuyển động quan sát được. Nhãn bác bỏ gật không tự biến cả phiên thành KSS thấp; phân biệt sai ý nghĩa sự kiện với sai dự đoán KSS.

Chỉ bổ sung tối đa 10 đoạn có ngữ cảnh nếu nhãn cũ không đủ đối chiếu. Ưu tiên lỗi phân loại và chuyển động đầu mạnh, gồm cả mẫu không có cảnh báo để tránh chỉ nhìn một loại. Đề xuất của máy giữ riêng với nhãn người. Không đòi người dùng duyệt lại đoạn đã có nhãn hợp lệ. Mẫu chọn để chẩn đoán không dùng suy tỷ lệ báo sai toàn bộ DROZY.

Nếu bỏ đầu không giảm điểm đáng kể: chưa có bằng chứng cần giữ nhóm đầu. Nếu bỏ đầu làm giảm: nhóm đầu có giá trị dự đoán trong dữ liệu này, nhưng chưa chứng minh nó đo gật do buồn ngủ. Nếu lợi ích tập trung ở vài người/phiên chuyển động chủ động: báo rõ sự phụ thuộc và chưa khuyến nghị cảnh báo sự kiện dựa riêng vào đầu.

## 8. Cách kết luận và điểm dừng

- Chỉ số chính: balanced accuracy, trung bình tỷ lệ nhận đúng hai lớp, theo phiên. Chỉ số phụ: AUC (khả năng xếp hạng), log-loss (phạt xác suất sai), lỗi từng nhóm và từng người. Không đổi chỉ số chính sau khi thấy điểm.
- Báo chênh lệch ghép cặp và khoảng bất định 95% bằng lấy mẫu lại theo người (bootstrap), giữ các phiên cùng người đi chung. Khoảng này là ước lượng trên dự đoán chéo có sẵn; không xem nó là bảo đảm chính xác với 13 người.
- Không dùng p của hoán vị nhãn để chứng minh thầy hơn camera; không coi các cấu hình hoặc seed là người/thí nghiệm độc lập. Không cần chạy hàng trăm lượt hoán vị để cố đạt p nhỏ.
- Không kết luận hơn chắc nếu khoảng chênh lệch vẫn chứa 0. Nếu tăng chỉ một phiên hoặc phụ thuộc rõ một người, gọi là tín hiệu mong manh. Không có khác biệt chắc không đồng nghĩa tương đương.
- Giới hạn cập nhật: 8 nhánh cơ chế + 5 camera + 4 bỏ đầu + 6 nhánh ghép cặp ở mục 10 = tối đa 23 nhánh thiết kế; tách hai quy trình tái lập nguồn. Số lượt khớp mô hình bên trong phải ước lượng trước chạy bằng một lượt nhỏ, không hứa thời gian chưa đo. Tăng từ 15 vì mục tiêu mới cần kiểm nhiều họ trò, không chỉ giải thích dynamic.
- Sau bảng này dừng việc dò cấu hình. Không thử tiếp đến khi thầy thắng. Thông tin thiếu hoặc cỡ mẫu chưa phân xử được là kết luận hợp lệ, phải ghi rõ phần đã biết.

## 9. Đầu ra cuối cùng, dễ đọc

Một báo cáo ngắn mở đầu bằng bốn câu trả lời: có tái lập được không; lợi ích còn sau đối chứng không; nguồn nào có bằng chứng đóng góp; có hơn camera khác trên cùng bài toán không. Kèm một bảng điểm và tối đa 5 ví dụ lỗi, không đổ toàn bộ nhật ký vào phần kết luận.

Tệp kèm: run_manifest.json (nguồn/cấu hình/phiên bản), predictions.csv (dự đoán từng người/phiên/nhánh), comparison.csv (điểm và chênh lệch), head_review_mapping.csv (liên kết nhãn cũ), limitations.md (phần chưa xác nhận). Kết quả mới đặt trong outputs/dynamic_teacher_audit_20261202_run01; không ghi đè dữ liệu hoặc mô hình cũ.

Kết luận khởi điểm trước khi chạy: dynamic rút bớt thông tin camera, đổi cách học và được thầy hướng dẫn; cả ba yếu tố có thể góp phần. Chưa biết yếu tố quyết định, chưa chứng minh camera giàu thông tin đã chạm trần, và chưa chứng minh trò dynamic có thầy tốt hơn các phương án camera đã thử trên cùng điều kiện.

## 10. Bổ sung cho cấu trúc đồ án và độ đầy đủ của đối chứng

### 10.1. Thứ tự nghiên cứu

Sau bước 0, thực hiện bảng camera D0/C13/CE/C24/CS/CI trước. Sau đó chạy mục 5 về cơ chế dynamic; cuối cùng chạy phép ghép cặp nhiều họ trò và mục 7 về đầu. Có thể mô tả trong đồ án thành ba câu hỏi: camera nào phù hợp; thầy giúp trò nào; yếu tố nào giải thích kết quả trong phạm vi dữ liệu.

Không chọn trò có mức tăng đẹp nhất sau khi nhìn kiểm ngoài rồi chỉ báo trò đó. Cấu hình tốt nhất trong mỗi họ phải được chọn ở vòng nội bộ. Bảng ngoài báo mọi họ và giới hạn; không tuyên bố điểm lớn nhất trong nhiều họ là ước lượng không thiên lệch của hệ được chọn. Nếu báo hệ tự chọn họ, phải đưa cả bước chọn họ vào vòng nội bộ. Không ép chọn người thắng nếu khoảng bất định chưa phân xử.

### 10.2. Bảng lịch sử và phạm vi đưa vào phép so mới

| Họ lịch sử | Đưa vào đâu | Có chạy lại tất cả bản cũ không? |
|---|---|---|
| Logistic đầu/mày/miệng Phong, dynamic10/all13 | D0/C13 và bảng cơ chế | Có các đại diện trực tiếp, không dò mọi tập con đặc trưng |
| Thống kê mắt, raw16/G30/Temporal28 | CE đại diện thống kê; CS đại diện học thời gian | Không gộp nhãn O cũ với KSS; bảng lịch sử giữ số gốc |
| Đặc trưng toàn mặt 24 kênh với logistic, cây và mạng chuỗi | C24/CS | Bỏ cây khỏi phép chính để giữ ngân sách; ghi đây là phạm vi chọn đại diện, không kiểm hết mọi thuật toán |
| TinyCamera/I5/I30/E30 học từ ảnh | Bảng lịch sử và CI đại diện đặc trưng ảnh đã học | CI không tái lập các kiến trúc cũ; không kết luận nguyên nhân thất bại của từng mạng cũ từ CI |
| CNN64 v2/v3, ResNet18 MRL | Bảng mắt mở/nhắm riêng ở kế hoạch 30/11; một bộ trích khóa cho CI | Không huấn luyện lại mọi bộ mắt; không dùng điểm MRL thay điểm KSS |
| A_net v2.1, A_cls/A_reg v3.2, học thêm phản xạ | CS là bản thích nghi KSS; kết quả PVT giữ bảng riêng | Phép PVT và học mục tiêu phản xạ nằm ở kế hoạch 30/11, chưa được kế hoạch KSS này chạy lại |
| KSS học phụ, EEG hướng dẫn cũ, nhãn O/UTA | Bảng lịch sử đúng nhãn/nguồn và phân tích giới hạn | Không đem điểm khác nhãn vào bảng thắng/thua mới |

Lập experiment_inventory.csv trước chạy: tên họ, mã nguồn, mô hình đã lưu, nhãn, đơn vị chấm, nguồn chia người, nguồn dữ liệu học trước, trạng thái tái sử dụng, đại diện mới hoặc lý do loại. Không coi có bảng này là đã tái lập các kết quả.

### 10.3. Kiểm thầy có giúp họ trò khác không, thêm tối đa 6 nhánh

Giữ ba họ định trước C13, CS, CI; mỗi họ thêm hai phiên bản học cùng các đoạn K=2: (a) nhãn KSS phiên cứng; (b) nhãn đoạn TPE như bảng cơ chế. D1/TPE đã tạo cặp tương ứng cho dynamic. Cả hai bản của mỗi cặp nhận cùng đầu vào, cùng cách chuẩn hóa, trọng số phiên, ngân sách chọn cấu hình và thời gian quan sát; mạng dùng cùng seed theo cặp. TPE tạo cùng nhãn ngoài nhóm học cho mọi họ, không sinh thầy được tối ưu riêng cho họ đang yếu.

Trò chuỗi nhận chuỗi của đúng đoạn; trò ảnh dùng đặc trưng ảnh của đúng đoạn. Khi chấm phiên, gộp điểm thô (logit) các đoạn theo cùng quy tắc trọng số đã khóa, rồi đổi thành xác suất; áp cùng cách gộp cho bản có/không thầy. Bảng này có thể khác bảng D0/C13/CS/CI học theo phiên; không so chéo hai giao thức để quy công cho thầy. D1/TPE phải được báo thêm dưới cùng quy tắc gộp này từ dự đoán đã có, không huấn luyện thêm.

Bảng bắt buộc gồm: họ trò; điểm không thầy; điểm có thầy; chênh lệch ghép cặp và khoảng bất định; kết quả từng người; sai số xác suất; chi phí suy luận. Tách rõ “trò này được lợi so với chính nó” với “trò có thầy vượt camera tốt nhất”.

Nếu không thấy tăng ở CS/CI, chỉ kết luận không tăng với bộ thầy và cách hướng dẫn đã thử. Không gọi đây là bằng chứng mọi cách thầy–trò đều vô ích với CNN/ResNet. Nếu muốn phân tích vì sao, dùng các dự đoán sẵn có để xem thầy sai ở đâu, thầy/trò có bất đồng hữu ích không, bản có thầy sửa lỗi nào và tạo lỗi nào. Chỉ phép thay đổi có đối chứng mới hỗ trợ giải thích nguyên nhân; các tương quan lỗi chỉ gợi ý. Không mở thêm cấu hình sau khi thấy kiểm ngoài.

### 10.4. Mức giải thích đủ cho đồ án

Phần chính cần bảng so sánh camera, bảng tăng/giảm khi thêm thầy và 2–3 đối chứng cơ chế quan trọng. Đưa công thức chi tiết, toàn bộ cấu hình, nhật ký và từng người vào phụ lục. Được viết kết quả âm hoặc chưa đủ bằng chứng; không đặt mục tiêu bắt buộc tìm một trò được thầy giúp. Lợi thế nhẹ/nhanh có thể là lý do chọn trò nếu đo thực, ngay cả khi điểm thấp hơn camera mạnh nhất.

Các nguồn tham khảo phương pháp đã đọc ngày 02/12/2026:

- Mirzadeh et al., Improved Knowledge Distillation via Teacher Assistant, AAAI 2020: https://arxiv.org/abs/1902.03393. Chênh lệch khả năng biểu diễn thầy–trò có thể làm truyền kiến thức kém; không suy tự động nguyên nhân tương tự cho 10/13 đặc trưng.
- Furlanello et al., Born Again Neural Networks, ICML 2018: https://proceedings.mlr.press/v80/furlanello18a.html. Trò cùng cấu trúc thầy cũng có thể được lợi; có đối chứng thay đổi nội dung hướng dẫn. Bác bỏ việc mặc định trò mạnh thì không cần thầy.
- Han et al., Seeing your sleep stage: cross-modal distillation from EEG to infrared video, 2022: https://arxiv.org/abs/2208.05814. Ví dụ truyền EEG sang video hồng ngoại, nhưng mục tiêu là giai đoạn ngủ và bộ S3VE riêng, không phải KSS DROZY hoặc gật đầu khi lái xe.
- Hinton et al., Distilling the Knowledge in a Neural Network, 2015: https://arxiv.org/abs/1503.02531. Đặt lợi ích triển khai của mô hình trò bên cạnh chất lượng; không coi điểm của thầy là đáp án đúng tuyệt đối.

Đây là tham khảo bài báo, chưa phải đối chiếu quy định chấm đồ án của trường hoặc kết luận rằng đề tài đạt yêu cầu công bố.
