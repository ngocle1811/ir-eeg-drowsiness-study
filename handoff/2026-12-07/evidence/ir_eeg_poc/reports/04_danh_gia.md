# Bước 4 — Đánh giá đã chạy

Đầu vào: checkpoint được chọn bằng validation; test gồm người chưa có trong train hoặc validation của lượt đó. Mỗi ô là số đo thật trên các cửa sổ test.

|Lượt|Mô hình|Seed|Macro-F1|Balanced accuracy|Recall cao|Báo nhầm thấp→cao|TN,FP,FN,TP|
|---|---|---|---|---|---|---|---|
|0|B|0|0.4729|0.4938|0.2073|0.2198|543,153,367,96|
|0|majority|0|0.2855|0.5000|1.0000|1.0000|0,696,0,463|
|0|A|11|0.7044|0.7258|0.8294|0.3779|433,263,79,384|
|0|C|11|0.7251|0.7182|0.4449|0.0086|690,6,257,206|
|0|A|29|0.6000|0.6388|0.8251|0.5474|315,381,81,382|
|0|C|29|0.6302|0.6712|0.8683|0.5259|330,366,61,402|
|1|B|0|0.6401|0.6410|0.4915|0.2095|464,123,238,230|
|1|majority|0|0.3575|0.5000|0.0000|0.0000|587,0,468,0|
|1|A|11|0.5055|0.5487|0.2030|0.1056|525,62,373,95|
|1|C|11|0.4709|0.5528|0.1175|0.0119|580,7,413,55|
|1|A|29|0.4715|0.5343|0.1453|0.0767|542,45,400,68|
|1|C|29|0.4446|0.5198|0.1111|0.0716|545,42,416,52|
|2|B|0|0.5998|0.6000|0.5653|0.3653|351,202,193,251|
|2|majority|0|0.3568|0.5000|0.0000|0.0000|553,0,444,0|
|2|A|11|0.4147|0.4477|0.1667|0.2712|403,150,370,74|
|2|C|11|0.3541|0.4373|0.0428|0.1682|460,93,425,19|
|2|A|29|0.4628|0.4899|0.2185|0.2387|421,132,347,97|
|2|C|29|0.4529|0.4649|0.2680|0.3382|366,187,325,119|

Macro-F1: tính F1 cho thấp và cao rồi lấy trung bình; tránh lớp đông che lớp ít. Balanced accuracy: trung bình recall hai lớp. Recall cao = TP/(TP+FN), ví dụ 80/100 là nhận ra 80 trong 100 cửa sổ cao. Tỷ lệ báo nhầm = FP/(TN+FP), chỉ mẫu thấp; không phải 1−precision. Confusion matrix có hàng nhãn thật thấp/cao, cột dự đoán thấp/cao. Ngưỡng chọn bằng validation, không phải ngưỡng đã hiệu chuẩn cho ứng dụng thực.

Chi tiết theo người: `outputs/training/per_subject.csv` và JSON. Nếu người test chỉ có một lớp thì recall/FAR của lớp không tồn tại là null, balanced accuracy chỉ tính lớp hiện diện nên cần đọc cùng confusion matrix. `predictions.csv` lưu từng cửa sổ với subject/session/KSS/timestamp/xác suất.

Mean/std dưới đây là trung bình và độ lệch chuẩn mô tả giữa các lần chạy; không phải khoảng tin cậy. Các cửa sổ cùng phiên có tương quan; 3 folds và 2 seeds không phải 6 dataset độc lập. Nhãn phiên, mẫu nhỏ, điều kiện PVT/ánh sáng khác nhau nên kết quả không đại diện lái xe thực tế. Không dùng test để sửa tham số sau báo cáo này.

- majority: Macro-F1 0.3332 ± 0.0338; balanced accuracy 0.5000.
- A: Macro-F1 0.5265 ± 0.0975; balanced accuracy 0.5642.
- B: Macro-F1 0.5709 ± 0.0712; balanced accuracy 0.5782.
- C: Macro-F1 0.5129 ± 0.1252; balanced accuracy 0.5607.

C−A theo cặp: [{"fold": 0, "seed": 11, "delta_macro_f1": 0.020759012066364546, "delta_balanced_accuracy": -0.007598185248628431}, {"fold": 0, "seed": 29, "delta_macro_f1": 0.030107705588259037, "delta_balanced_accuracy": 0.03237413420719437}, {"fold": 1, "seed": 11, "delta_macro_f1": -0.03467316103475637, "delta_balanced_accuracy": 0.004113338866320038}, {"fold": 1, "seed": 29, "delta_macro_f1": -0.026925765386892564, "delta_balanced_accuracy": -0.01453865082485184}, {"fold": 2, "seed": 11, "delta_macro_f1": -0.060638615517451366, "delta_balanced_accuracy": -0.010399866412524605}, {"fold": 2, "seed": 29, "delta_macro_f1": -0.00994982857857546, "delta_balanced_accuracy": -0.024953977485623002}].

Baseline đoán lớp đông nhất chỉ đếm nhãn train. So sánh A với baseline là dấu hiệu ban đầu, không chứng minh mô hình nhìn thấy cơ chế sinh lý buồn ngủ.

<!-- per-person -->
## Theo từng người (trung bình 2 seed A/C)

|Người|Fold test|Cửa sổ test|Macro-F1 A|Macro-F1 C|
|---|---:|---:|---:|---:|
|1|1|234|0.484|0.356|
|2|1|235|0.671|0.649|
|3|0|347|0.450|0.457|
|4|2|229|0.337|0.325|
|5|2|212|0.354|0.354|
|6|1|233|0.462|0.476|
|7|2|205|0.429|0.339|
|8|0|233|0.504|0.429|
|9|2|118|0.264|0.245|
|10|0|232|0.338|0.333|
|11|1|353|0.279|0.281|
|12|2|114|0.500|0.500|
|13|2|119|0.136|0.130|
|14|0|347|0.398|0.723|

Một số người chỉ có một nhóm KSS hợp lệ. Macro-F1 luôn tính hai nhãn nên cần đọc confusion matrix và nhãn hiện diện; không so trực tiếp bảng người với bảng test tổng để kết luận ai buồn ngủ hơn. B và đối chứng cũng có đầy đủ metric theo người trong per_subject.csv.

<!-- beginner-explanation -->
Giải thích dễ hiểu: Ví dụ confusion matrix [[80,20],[30,70]]: trong 100 mẫu thấp có 20 báo nhầm cao; trong 100 mẫu cao nhận ra 70 và bỏ sót 30. Recall cao = 70%, báo nhầm = 20%, balanced accuracy = (80%+70%)/2 = 75%. Đây chỉ là ví dụ giải thích phép tính, không phải kết quả PoC. Bảng metric phía trên và CSV là số đã chạy thật.
