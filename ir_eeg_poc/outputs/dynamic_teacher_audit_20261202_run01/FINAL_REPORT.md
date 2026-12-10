# Kết quả kiểm chứng thầy–trò dynamic, 02/12/2026

Đã chạy đủ 23 nhánh thiết kế của kế hoạch cập nhật, kiểm tra chéo theo 13 người và ba khởi tạo cho mỗi nhánh mạng chuỗi. Đã chấm bổ sung người 1 sau khóa cấu hình; lưu và nạp lại 29 mô hình cuối. Đây là phép thử thích nghi dùng đầu vào chung, KHÔNG phải tái lập chính xác repo Phong.

## 1. Câu trả lời trước mắt

1. Chưa xác nhận được kết quả gốc 0,894/0,844 của Phong: thiếu đúng mô hình trích và bộ đặc trưng gốc. Không coi những điểm mới dưới đây là phép bác bỏ số của Phong.
2. Trên phép thử chung lần này, không tái hiện lợi ích của thầy cho dynamic: bản không thầy chia đoạn D1 đạt 85,0%, bản TPE có camera/PVT/EEG hướng dẫn đạt 61,7%. Chênh lệch -23,3 điểm phần trăm, khoảng lấy mẫu lại theo người [-43,0; -4,2]. Đây là kết quả thăm dò của QUY TRÌNH đã thử trên tập nhỏ, chưa phải bằng chứng mọi cách dùng EEG đều có hại.
3. Không có căn cứ chọn dynamic có thầy thay camera khác. Camera all13 không thầy C13 đạt 91,7%; nhóm mắt CE 86,7%; mạng chuỗi CS 81,7%; đặc trưng ảnh CNN CI 75,0%. Không lấy thứ hạng này làm xác nhận mô hình thắng trên người/camera mới.
4. Hiệu quả thầy phụ thuộc họ trò và thước đo. All13: đúng cân bằng giảm 91,7 → 85,0% nhưng log-loss tốt hơn 0,463 → 0,343. Nhánh ảnh: đúng cân bằng tăng nhẹ 71,7 → 73,3%, khoảng chênh lệch chứa 0; log-loss tốt hơn. Nhánh chuỗi: cùng 76,7% đúng cân bằng, AUC/log-loss không tốt hơn. Vì vậy không thể dùng một câu “thầy giúp” cho mọi thước đo.
5. Bỏ nhóm đầu khỏi trò không thầy cho 93,3% ở tập phát triển, nhưng chỉ đúng 2/3 phiên người 1; C13 đúng 3/3. Chưa chọn mô hình bỏ đầu làm hệ cuối. Chỉ bỏ nod_rate không giúp trong lần này.

## 2. Dữ liệu và khác biệt cần biết trước khi đọc điểm

- Phát triển: 25 phiên của người 2–14 theo cờ joint_sync_ok trong sync_audit.csv hiện có; 15 phiên KSS thấp và 10 phiên KSS cao. Danh sách được cố định bằng chất lượng đồng bộ trước huấn luyện, không chọn theo điểm. Khác số phiên của một số báo cáo lịch sử; không sửa cờ để ép đủ 29/36 phiên.
- Một dự đoán mỗi phiên, nhãn KSS <=5 / >=6; đây là mức buồn ngủ người tự báo cho cả phiên. Không dùng nó làm đáp án từng lần nhắm/gật.
- Tất cả dùng khoảng [120,600) giây; cửa sổ 60 giây, bước trượt 30 giây; nền camera lấy đầu phiên sớm nhất có dữ liệu. Loại thời gian đầu khỏi chấm. Nền không mặc nhiên được xác nhận tỉnh.
- Dùng luồng 15Hz đã trích trước đây, không phải bộ trích 12Hz của Phong. Bề rộng/hộp mặt cho motion/scale được xấp xỉ từ phạm vi điểm mặt do hộp gốc không lưu. MAR và mày dùng tín hiệu từ bộ trích đang có. Đây là khác biệt vật chất, đặc biệt khi diễn giải nhóm đầu.
- EEG/PVT dùng công thức privileged.py của nguồn trên dữ liệu gốc; nền sinh lý từ phiên đồng bộ sớm nhất. KSS đoạn chỉ là nhãn ước lượng của thầy, không phải tự báo thật từng đoạn.
- Mạng chuỗi dùng cấu trúc TCN-GRU nhân quả đã có, thích nghi cho KSS. Nhánh ảnh dùng bộ CNN64 MRL seed11 cố định, ảnh cắt ở 1Hz, 64 số mô tả, nén PCA8 chỉ trong phần học. Không tái học ResNet, không tái lập nguyên I5/I30/E30, không chấm lại PVT/O/MRL như thể cùng nhãn.
- Mỗi lượt ngoài giữ một người; ba nhóm bên trong chọn cấu hình. Thầy tạo nhãn cho một người không học người đó hoặc người kiểm của vòng tương ứng. Tổng trọng số học bằng số phiên; chọn C trong lưới đã khóa. Không dùng EEG/PVT lúc suy luận của trò.
- Nhiều nhánh và dữ liệu đã được dùng nghiên cứu trước: mọi kết luận là thăm dò. Khoảng bất định không được hiệu chỉnh cho việc xem nhiều so sánh, không phải bảo đảm trên dân số mới.

## 3. Bảng điểm trên cùng 25 phiên

Đúng cân bằng là trung bình tỷ lệ nhận đúng hai nhóm, càng cao càng tốt. AUC đo khả năng xếp hạng hai nhóm, không phải phần trăm đoán đúng. Log-loss phạt xác suất sai, càng thấp càng tốt. Điểm CS là tổ hợp trung bình xác suất của ba khởi tạo 11/29/47; từng khởi tạo được lưu riêng, không tính thành người độc lập.

| Nhánh | Đúng cân bằng | AUC | Log-loss | Phiên sai / 25 |
|---|---:|---:|---:|---:|
| D1_no_head | 93.3% | 0.953 | 0.379 | 2 |
| C13_pair_base | 91.7% | 0.973 | 0.463 | 2 |
| C13 | 91.7% | 0.920 | 0.347 | 2 |
| CE | 86.7% | 0.860 | 0.370 | 3 |
| D1 | 85.0% | 0.860 | 0.556 | 4 |
| C13_pair_T | 85.0% | 0.987 | 0.343 | 3 |
| TPE_no_head | 83.3% | 0.953 | 0.379 | 4 |
| D2 | 83.3% | 0.893 | 0.497 | 4 |
| D1_no_nod | 81.7% | 0.860 | 0.529 | 5 |
| CS | 81.7% | 0.880 | 0.421 | 4 |
| D0 | 81.7% | 0.913 | 0.582 | 4 |
| CS_pair_base | 76.7% | 0.873 | 0.434 | 5 |
| CS_pair_T | 76.7% | 0.853 | 0.453 | 5 |
| CI | 75.0% | 0.687 | 0.729 | 6 |
| CI_pair_T | 73.3% | 0.727 | 0.598 | 6 |
| T13 | 73.3% | 0.867 | 0.478 | 6 |
| TE | 71.7% | 0.800 | 0.635 | 7 |
| CI_pair_base | 71.7% | 0.640 | 0.656 | 7 |
| T10 | 71.7% | 0.807 | 0.579 | 7 |
| TP | 70.0% | 0.827 | 0.562 | 7 |
| C24 | 68.3% | 0.827 | 0.745 | 7 |
| TPE_no_nod | 66.7% | 0.793 | 0.624 | 8 |
| TPE | 61.7% | 0.787 | 0.578 | 9 |

D0: dynamic học theo phiên. D1: dynamic chia đoạn. D2: D1 làm mềm nhãn cố định. T10/T13: thầy chỉ camera 10/13 số. TP/TE/TPE: thầy camera thêm PVT/EEG/cả hai. C13/CE/C24/CS/CI: camera 13 số/mắt/thống kê24kênh/mạngchuỗi/đặctrưngảnh. Các bản pair_base/pair_T là cặp không/có thầy với cùng cách chia đoạn và gộp điểm. Không lấy bản học phiên đối chiếu chéo bản chia đoạn để quy công cho thầy.

## 4. Chênh lệch ghép cặp theo người

3.000 lần lấy mẫu lại 13 người; các phiên cùng người đi cùng nhau. Đây là khoảng bất định trên dự đoán kiểm tra chéo cố định, chưa phản ánh đầy đủ mọi biến động của việc học lại trên bộ người mới. Khoảng chứa 0 không chứng minh tương đương. Khoảng [0,0] của CS là do hai bản đưa ra cùng quyết định đúng/sai trên tất cả 25 phiên; xác suất khác nhau.

| Nhánh − đối chứng | Chênh lệch điểm % | Khoảng bất định 95% |
|---|---:|---:|
| D1 − D0 | +3.3 | [-14.0; +17.1] |
| D2 − D1 | -1.7 | [-20.5; +13.3] |
| T10 − D1 | -13.3 | [-31.2; +0.0] |
| T13 − T10 | +1.7 | [-6.7; +7.5] |
| TP − T13 | -3.3 | [-25.0; +22.2] |
| TE − T13 | -1.7 | [-16.3; +19.2] |
| TPE − T13 | -11.7 | [-32.8; +6.2] |
| TPE − D1 | -23.3 | [-43.0; -4.2] |
| C13_pair_T − C13_pair_base | -6.7 | [-21.9; +7.1] |
| CI_pair_T − CI_pair_base | +1.7 | [-13.6; +13.3] |
| CS_pair_T − CS_pair_base | +0.0 | [+0.0; +0.0] |
| D1_no_head − D1 | +8.3 | [+0.0; +22.7] |
| TPE_no_head − TPE | +21.7 | [+3.8; +42.9] |

## 5. Đã giải thích được gì về cơ chế?

- Chia đoạn D1 hơn D0 về điểm trung bình 3,3 điểm nhưng khoảng chứa 0. Làm mềm nhãn D2 không tăng đúng cân bằng trong lần thử, dù AUC và log-loss tốt hơn. Không kết luận mọi cách làm mềm đều vô ích.
- Không có bằng chứng ở đây rằng thêm ba số mặt, PVT hay EEG giúp dynamic tốt hơn đối chứng D1. Các nhánh thầy đã chuẩn hóa trọng số và chọn lại C, nên chưa tái hiện được hiện tượng nguồn để gán một nguyên nhân chắc chắn.
- Phân tích thêm trên toàn nhóm phát triển, thầy được học ngoài người nhận nhãn: TPE đổi hướng nhãn 7/175 đoạn (pha nhãn thành 0,5/0,5), các thầy khác đổi 6–9 đoạn. Đây là mức thay đổi nhãn, không phải số nhãn đoạn sai vì không có đáp án thật theo đoạn. Một số thay đổi nhỏ có thể ảnh hưởng chọn C; chưa tách riêng được đóng góp của bước chọn C và nội dung hướng dẫn.
- C13 và CI có log-loss tốt hơn khi có thầy, phù hợp khả năng thầy thay đổi độ tự tin; không đủ để gọi là cải thiện chắc về phân loại hoặc quy riêng công cho EEG. Các phép chỉ camera/thêm PVT/EEG hiện chưa xác nhận được nguồn sinh lý mang lợi ích.
- Không xác nhận giả thuyết “trò camera khác đã chạm trần nên không cần thầy”. Chưa xác định nguyên nhân kết quả nguồn Phong khi thiếu đầu vào để tái lập.

## 6. Kiểm lại lo ngại chuyển động đầu

Đã nối đủ 18 đề xuất gật bị người dùng bác bỏ với video nguồn bằng SHA-256, giữ nhãn người nguyên bản. Có 12 mục nằm trong phạm vi chấm chung. Bốn mục bác bỏ nằm trong ba cửa sổ 60 giây có đếm chuyển động đầu ở vị trí khác trong cửa sổ; KHÔNG có lần vượt ngưỡng mới nằm chính trong 18 khoảng thời gian bị bác bỏ. Vì vậy không được nói mã mới mắc lại 18 lỗi ấy, hoặc suy tỷ lệ báo sai toàn DROZY từ chúng.

Bỏ toàn bộ nhóm đầu làm thay đổi điểm nhiều hơn bỏ riêng bộ đếm gật. Tuy nhiên phần motion/scale hiện là xấp xỉ, tập chỉ có 25 phiên và kết quả ngoài người 1 không giữ thứ hạng cao nhất. Kết luận phù hợp: nhóm đầu nhạy với cách biểu diễn và cần thận trọng; chưa chứng minh mọi thông tin đầu đều vô ích hay chính chuyển động chủ động gây điểm sai.

## 7. Người 1 và mô hình lưu

Cấu hình cuối dùng giá trị xuất hiện nhiều nhất trong các lựa chọn nội bộ ở nhóm phát triển, khóa vào final_lock.json trước chấm người 1. Đây là người giữ ngoài vòng phát triển mới, đã được xem trong lịch sử; chỉ ba phiên nên không chứng minh tổng quát hóa.

C13, CE, CS, D1 và TPE đều đúng 3/3 phiên; D1_no_head đúng 2/3; CI đúng 2/3 vì gọi phiên 1-1 thành cao. Không dùng kết quả này chọn lại C, ngưỡng hoặc kiến trúc.

Đã lưu 20 mô hình logistic và 9 mô hình chuỗi (3 nhánh x 3 seed), huấn luyện lại/nạp lại so đầu ra đạt sai khác <1e-6. Đo thử phần bộ phân loại khoảng 0,18–1,47 ms/phiên trên CPU trong lần chạy này; không gồm đọc video, tìm mặt, trích đặc trưng hoặc CNN ảnh, không phải tốc độ toàn hệ và không phải số đo ESP.

## 8. Việc chưa làm được và phạm vi kết luận

Hai quy trình tái lập nguyên nguồn Phong không thực hiện được do thiếu đúng mô hình/bộ đặc trưng đầu vào. Không có kết quả mới trên camera/người mới hoặc ESP. Không học lại tất cả bộ mắt MRL và không tái chạy mọi thí nghiệm PVT/O lịch sử; experiment_inventory.csv nêu rõ đại diện và phần chỉ đối chiếu lịch sử.

Lần chạy này đủ cho báo cáo nghiên cứu một kết quả âm có điều kiện: với dữ liệu/biểu diễn và quy trình đã khóa, chưa thấy thầy giúp dynamic; tác động thầy khác nhau giữa trò và thước đo. Chưa đủ để giải thích dứt điểm tại sao nguồn Phong báo tăng, hoặc chọn hệ dùng thật. Dừng việc dò cấu hình theo kế hoạch, giữ C13 làm mốc camera đơn giản để kiểm tiếp; chưa mặc định mô hình cao điểm nhất là thắng chắc.

## 9. Tệp để kiểm tra lại

- run_manifest.json: nguồn, khác biệt và mã băm.
- experiment_inventory.csv: các họ lịch sử và phạm vi tái sử dụng.
- predictions.csv / predictions_by_seed.csv: dự đoán từng phiên và từng seed.
- comparison.csv / paired_differences.csv / per_person.csv: điểm, chênh lệch và lỗi theo người.
- teacher_label_changes.csv: phần nhãn thầy thay đổi, không phải nhãn đoạn thật.
- head_review_mapping.csv: liên kết 18 nhãn bác bỏ và khoảng thời gian.
- final_lock.json / holdout_predictions.csv: khóa cấu hình và kiểm bổ sung người 1.
- models/ / model_reload_and_timing.csv / verification.json: mô hình, kiểm nạp lại và kiểm tính toàn vẹn.
- code/: chương trình đã dùng; không sửa mã hoặc mô hình lịch sử.
