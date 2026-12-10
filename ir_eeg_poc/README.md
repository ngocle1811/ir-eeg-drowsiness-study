> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../handoff/2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Nhận diện trạng thái buồn ngủ từ video hồng ngoại

Cập nhật ngày **19/11/2026**, gồm kết quả sau lượt duyệt nhãn và phép thử dữ liệu mắt công khai MRL/UTA.

Dự án dùng video hồng ngoại (IR) trong bộ dữ liệu DROZY để nghiên cứu dấu hiệu buồn ngủ. Luồng chính hiện dùng **raw16 và hồi quy logistic nhị phân**. Mỗi 5 giây, chương trình dùng 30 giây lịch sử để quyết định có cảnh báo cho **5 giây vừa kết thúc** hay không. Ví dụ, tại giây 145, dữ liệu đầu vào là khoảng 115–145 giây và nhãn dùng để chấm thuộc khoảng 140–145 giây. Bài toán này nhận diện trạng thái vừa quan sát, còn dự báo tương lai chưa được đánh giá.

Mô hình tốt nhất hiện là mốc phát triển trên 247 cửa sổ. Các phép thử sau khi người dùng xác nhận dữ liệu và hai hướng MRL/UTA chưa đủ điều kiện thay mốc. Mạng chuỗi có cải thiện trên dữ liệu UTA, nhưng chưa ổn định và chưa được chuyển sang nhãn O. Có thể phát lại kết quả trên laptop từ các điểm mặt do DROZY cung cấp. Khâu định vị mắt trực tiếp từ camera IR và toàn luồng trên bo ESP32-P4 chưa được xác minh.

## Bắt đầu trên Windows

Mở PowerShell. Cần thư mục dự án, môi trường Python, dữ liệu DROZY đã chuẩn bị và các tệp kết quả/mô hình đã lưu. Nếu chỉ có mã nguồn, cần nhận thêm dữ liệu và các tệp được liệt kê bên dưới.

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
$py = '.\.venv\Scripts\python.exe'
& $py -m tools.current_eye_infer --key 2-1 --end 45 --heldout 2
```

Ví dụ đọc phiên `2-1` đến giây 45. Kết quả dạng JSON có `status: ok`, `p_alert` khoảng **0,05969** và `alarm: false`, phù hợp nhãn O0. Lệnh dùng mô hình đã lưu và chạy dự đoán ngay, không huấn luyện. Tham số `--heldout 2` yêu cầu dùng bản đã học khi giữ riêng toàn bộ người 2.

| Cần xem hoặc làm | Vị trí |
| --- | --- |
| Mã phát lại dự đoán | [tools/current_eye_infer.py](tools/current_eye_infer.py) |
| Đầu vào nguồn | [data/DROZY](data/DROZY), gồm dấu thời gian và tọa độ điểm mặt tự động |
| Mô hình raw16, cấu hình và dự đoán theo cửa sổ | [outputs/eye_alarm_20261117_run01/decision](outputs/eye_alarm_20261117_run01/decision) |
| Dữ liệu đã chuẩn bị cho 247 cửa sổ | [current_O_final](outputs/eye_learning_20261117_run02/current_O_final) |
| Dữ liệu đã duyệt và kết quả hai phép thử mới | [manifest](outputs/post_review_20261118_run01/data/manifest.json) · [kết quả](outputs/post_review_20261118_run01/experiments/FINAL_RESULTS.md) |
| Mã và cấu hình nhánh KSS lịch sử | [run.py](run.py) · [config.json](config.json) · [sequence_config.json](sequence_config.json) |
| Tài liệu về ESP32-P4 | [deployment](deployment/README.md) |

Môi trường đã chạy là Python **3.12.10**, PyTorch **2.13.0+cpu**, NumPy **2.5.4**, scikit-learn **1.9.0**, OpenCV **5.0.0**, pyedflib **0.1.42**, joblib **1.5.3** và imageio-ffmpeg **0.6.0**. [requirements.txt](requirements.txt) liệt kê thư viện của cả nhánh lịch sử, gồm công cụ xuất mô hình. Chỉ môi trường `.venv` hiện có đã được kiểm tra; chưa xác minh một cài đặt sạch trên máy khác. Cấu hình KSS cũ cần trỏ tới bản DROZY cục bộ của máy đó.

Nếu máy chưa có `.venv`, có thể tạo môi trường cho các lệnh mắt, duyệt và A/B trước; chưa cần cài bộ xuất P4:

```powershell
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -m pip install numpy==2.5.4 scipy==1.17.1 opencv-python-headless==5.0.0.93 scikit-learn==1.9.0 joblib==1.5.3 pyedflib==0.1.42 imageio-ffmpeg==0.6.0
```

### Bản đồ thư mục

```text
ir_eeg_poc/
  data/DROZY/             Video, tọa độ, dấu thời gian, EEG và KSS nguồn
  tools/                 Lệnh mắt hiện tại, duyệt nhãn và các phép thử
  outputs/               Dữ liệu dẫn xuất, mô hình, dự đoán, cấu hình đã chốt
  reports/               Báo cáo giải thích và lịch sử nghiên cứu
  deployment/            Hướng dẫn nhánh ảnh mặt cũ hướng tới P4
  run.py, sequence_*.py  Trình chạy các nhánh KSS lịch sử
```

## Dữ liệu và nhãn

DROZY có video IR và điện não đồ (EEG, tín hiệu điện đo ở da đầu). Bộ dữ liệu có 14 người, 36 phiên có dữ liệu trong 42 vị trí dự kiến. Số phiên/cửa sổ dùng được thay đổi theo điều kiện từng nhánh. Các đoạn của cùng một người có đặc điểm chung và lịch sử 30 giây có thể chồng nhau.

| Nhãn | Đơn vị | Dùng cho |
| --- | --- | --- |
| O0, O1, O2 | Một đoạn 5 giây được người quan sát chấm | O0 là mức không cảnh báo. O1 và O2 là hai mức đều cần cảnh báo. Giữ nhãn gốc để đếm riêng lỗi O1 và O2. |
| Trạng thái cặp mắt | Một khung hình | Mở, nhắm hoặc chưa rõ. Nếu hai mắt khác trạng thái, giữ chưa rõ. Nhãn máy đề xuất và nhãn người xác nhận có nguồn riêng. |
| KSS (Karolinska Sleepiness Scale) | Một phiên, người tham gia tự chấm từ 1 đến 9 | Nhánh KSS lịch sử chia 1–5 thấp, 7–9 cao và bỏ mức 6. Điểm ở cấp phiên được gán cho các đoạn hợp lệ cùng phiên. |

Một cặp mắt nhắm trong một khung có thể là một lần chớp. Từ nhãn cặp mắt không thể suy ra nhãn riêng từng mắt, mức O hay điểm KSS. Nhãn O cũng không cho biết chính xác mốc bắt đầu một sự kiện ngủ ngắn.

Luồng chính dùng 247 cửa sổ đủ điều kiện so sánh chung từ người **2, 4, 6, 7, 9 và 11**. Mỗi lượt dùng toàn bộ người còn lại để học và giữ riêng một người để chấm. Cách này gọi là **LOPO** (leave-one-person-out). Khi có bước chọn ngưỡng hoặc cấu hình, nhóm dùng để chọn gọi là *validation*. Các kết quả O ở đây dùng dữ liệu phát triển đã xem hoặc dùng lại. Người 1 vẫn được giữ riêng trong các phép thử O nêu ở đây.

Khi tích hợp camera thật, phần đầu cần là **ảnh IR → tìm mặt → định vị điểm mắt → EAR**. Trong bản ngoại tuyến hiện tại, tọa độ do DROZY cung cấp thay cho bộ định vị đó. Lệnh raw16 không tự phát hiện mắt từ video bất kỳ; video gốc chủ yếu phục vụ xem nhãn, còn dự đoán phát lại dùng tọa độ và dấu thời gian.

## Luồng chính và cấu hình tốt nhất

```mermaid
flowchart LR
    A["Dấu thời gian và 68 điểm mặt tự động có sẵn của DROZY"] --> B["Tính độ mở EAR cho từng mắt"]
    B --> C["30 giây lịch sử, 5 mẫu mỗi giây"]
    C --> D["16 thống kê raw16"]
    D --> E["Điền thiếu và chuẩn hóa theo nhóm học"]
    E --> F["Hồi quy logistic nhị phân"]
    F --> G["p_alert ≥ 0,5 thì cảnh báo cho 5 giây vừa kết thúc"]
    H["Nhãn O do người quan sát chấm"] --> I["Chấm lỗi O0 / O1 / O2 theo người giữ riêng"]
    G --> I
```

**EAR** (eye aspect ratio) là tỷ lệ khoảng cách giữa mí trên và mí dưới so với chiều ngang mắt. Raw16 dùng 8 giá trị cho mỗi mắt: trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất, phân vị 10%, trung vị, phân vị 90% và tỷ lệ thiếu ở nguồn. Phân vị 10% là giá trị mà khoảng 10% số đo nằm dưới hoặc bằng. Từ 150 mốc lấy mẫu trong 30 giây, mô hình nhận 16 số tóm tắt. EAR thấp chỉ là tín hiệu hình học và có thể chịu ảnh hưởng của tư thế hoặc sai số điểm mặt.

| Thành phần | Cấu hình |
| --- | --- |
| Cửa sổ | 30 giây lịch sử; 5 mẫu/giây; chấm mỗi 5 giây. |
| Chọn khung nguồn | Lưới `0,1 + 0,2 × k` giây. Lấy ảnh gần nhất tại hoặc trước mốc, không cũ quá 0,1 giây; ảnh phải thuộc lịch sử đang xét. |
| Chất lượng mắt | Mỗi mắt có ít nhất 90% mốc hợp lệ, không quá 5 mốc thiếu liên tiếp (1 giây). Nếu không đạt, lệnh phát lại trả thiếu dữ liệu thay vì coi là tỉnh. |
| Dữ liệu thiếu | Kiểm chất lượng đầu vào trước; điền đặc trưng thiếu bằng trung vị từ nhóm học. |
| Chuẩn hóa | Trừ trung bình và chia độ lệch chuẩn theo trọng số; cả hai tính từ nhóm học của lượt đó. |
| Trọng số mẫu | Ban đầu mỗi cửa sổ nhận trọng số nghịch với số cửa sổ của người đó. Sau đó cân bằng tổng trọng số hai lớp và đưa tổng trọng số về số mẫu học. |
| Bộ phân loại | Hồi quy logistic, tức đổi tổng có trọng số của các đặc trưng thành điểm từ 0 đến 1. `C=1` điều khiển mức phạt hệ số lớn, `solver=lbfgs` là phương pháp tìm hệ số, tối đa 2.000 vòng, `random_state=0`. |
| Quyết định | Học O0 đối lại O1/O2, cảnh báo nếu `p_alert >= 0.5`. Điểm này chưa được hiệu chỉnh thành xác suất rủi ro ngoài đời. |

[Quy trình chuẩn bị dữ liệu](tools/prepare_eye_learning_20261116.py) · [Hàm tính raw16 và mô hình ba lớp](tools/eye_current_O_train_20261116.py) · [Mô hình nhị phân và quy tắc cân trọng số](tools/alarm_decision_sol_20261117.py).

## Kết quả của mốc raw16

Số mẫu là số **cửa sổ 5 giây được chấm**, mỗi cửa sổ có lịch sử đầu vào 30 giây. Trong ma trận nhầm lẫn bên dưới, hàng là nhãn thật **O0 rồi O1/O2**; cột là quyết định **không cảnh báo rồi cảnh báo**.

| Tập chấm | Số mẫu O0 / O1 / O2 | Bỏ sót O1 | Bỏ sót O2 | Báo nhầm O0 | Ma trận nhị phân | Brier |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 247 cửa sổ gốc | 100 / 65 / 82 | 26/65 | 0/82 | 25/100 | `[[75,25],[26,121]]` | 0,1816 |
| 185 cửa sổ đủ căn thời gian EEG | 85 / 45 / 55 | 26/45 | 0/55 | 10/85 | `[[75,10],[26,74]]` | 0,1713 |

Mốc 185 dùng cho so sánh trên dữ liệu đã căn EEG. Chênh lệch số lỗi giữa hai dòng chịu ảnh hưởng của tập cửa sổ và không đo hiệu quả cải tiến. Trên 247 cửa sổ, 25 báo nhầm O0 tập trung ở người 4, còn 26 bỏ sót O1 thuộc người 6. Có 76/82 cửa sổ O2 thuộc người 4. Điều đó giới hạn khả năng suy rộng kết quả sang người mới.

- **Độ đúng** 79,35% là 196 quyết định đúng trên 247 cửa sổ. **Độ đúng cân bằng** 78,66% là trung bình tỷ lệ đúng riêng của hai nhóm thật: 75/100 O0 và 121/147 O1/O2.
- **Macro-F1** 0,7861 là trung bình điểm F1 của hai nhóm. F1 kết hợp tỷ lệ tìm được trong số mẫu thật của lớp và tỷ lệ đúng trong số mẫu được dự đoán vào lớp đó. Macro-F1 là một điểm tổng hợp trên thang 0–1.
- **Brier** là trung bình của `(p_alert - nhãn_nhị_phân)²`, càng thấp càng tốt. Ví dụ dự đoán 0,8 cho cửa sổ cần cảnh báo có sai số bình phương 0,04.
- Tỷ lệ phát cảnh báo là **39/65 (60%)** trong nhóm O1 và **82/82 (100%)** trong nhóm O2. Mô hình chỉ xuất quyết định nhị phân, nên tỷ lệ 100% này chỉ nói rằng các cửa sổ O2 đã được cảnh báo.

[Mốc 247 và 185 theo người](outputs/improvement_routes_20261118_run01/main/baselines.json) · [Kết quả quyết định cảnh báo](outputs/eye_alarm_20261117_run01/decision/KET_QUA.md).

### Kết quả sau khi xác nhận 30 bản ghi

Ảnh chụp dữ liệu cố định gồm **6 cửa sổ thật** (3 O0, 1 O1, 2 O2) và **24 cặp mắt từ video sinh** (18 mở, 6 nhắm). Vùng ảnh mắt (ROI) được cắt quanh trung điểm hai khóe, dùng khoảng cách khóe mắt để đặt hộp tỷ lệ 2:1 rồi đổi về 32×16 điểm ảnh mỗi mắt. Ảnh được kiểm tra nằm trong vùng nguồn hợp lệ. Bản dữ liệu đã chốt lưu một xác nhận vùng cắt qua giao diện và 23 xác nhận tọa độ đã lưu qua tin nhắn rõ ràng của người dùng. Các xác nhận vùng cắt được ghi riêng với nhãn trạng thái mắt. [Danh mục dữ liệu](outputs/post_review_20261118_run01/data/manifest.json) · [Xác nhận qua tin nhắn](outputs/post_review_20261118_run01/data/chat_crop_confirmation.json).

**A — Thêm sáu cửa sổ thật vào phần học.** Hai nhánh chấm trên cùng dữ liệu với 7 lượt giữ riêng từng người. Có 8 lượt học mới và 6 mô hình cũ được dùng lại. Thứ tự lỗi trong bảng là **bỏ sót O1 / bỏ sót O2 / báo nhầm O0**.

| Phần chấm | Số mẫu O0 / O1 / O2 | Học trên dữ liệu gốc → học có thêm 6 | Brier gốc → mở rộng |
| --- | --- | --- | --- |
| Toàn bộ 253 | 103 / 66 / 84 | 26/0/25 → 27/0/24 | 0,1773 → 0,1609 |
| 247 gốc | 100 / 65 / 82 | 26/0/25 → 27/0/24 | 0,1816 → 0,1647 |
| 6 mới | 3 / 1 / 2 | 0/0/0 → 0/0/0 | 0,0021 → 0,0016 |

Brier giảm nhưng bỏ sót thêm một O1, nên nhánh mở rộng chưa đạt điều kiện thay mốc. Cả hai nhánh xử lý đúng sáu cửa sổ mới. [Kết quả A](outputs/post_review_20261118_run01/experiments/A/results.json) · [Kiểm tra nạp lại 14 mô hình](outputs/post_review_20261118_run01/main/verify_A.json).

**B — Học trước từ 24 cặp mắt đã duyệt.** Học trước (pretraining) là cho bộ trích ảnh học mở/nhắm trước, rồi học tiếp mức O trên dữ liệu thật. So với cùng mạng ảnh khởi tạo ngẫu nhiên, mỗi cặp dùng cùng người giữ riêng và cùng seed, tức giá trị điều khiển ngẫu nhiên để chạy lại. Nguồn video sinh liên quan người 2 và 4. Tập chấm giữ nguyên **80 cửa sổ thật** của người **6, 7, 9, 11**, gồm **46 O0, 28 O1 và 6 O2**. Có 16 lượt học O và 8 lượt học trước.

Học trước dùng **100 lần cập nhật**, mỗi lô 32 cặp gồm 16 mở và 16 nhắm lấy có lặp, bộ tối ưu Adam với tốc độ học 0,001. Hai vector ảnh mắt được lấy trung bình để học nhãn **cặp mắt**, không nhân thành hai nhãn mắt riêng. Sau đó học O trong 15 vòng, lô 32, Adam 0,001, cân trọng số theo lớp, cho phép cập nhật toàn bộ mạng. Hai nhánh có cùng khởi tạo và thứ tự lô; chỉ bước học trước khác nhau. Chuẩn hóa ảnh lấy từ pixel mắt thật hợp lệ trong phần học. Toàn bộ 24 khung sinh thuộc **một clip 8 giây**, nên không tương đương 24 ví dụ từ những người độc lập.

| Seed | Nhánh | Bỏ sót O1 | Bỏ sót O2 | Báo nhầm O0 | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| — | Raw16 lịch sử trên đúng 80 cửa sổ | 26 | 0 | 0 | 0,2908 |
| 11 | Mạng ảnh đối chứng | 26 | 5 | 1 | 0,3058 |
| 11 | Mạng ảnh học trước | 27 | 6 | 1 | 0,2373 |
| 29 | Mạng ảnh đối chứng | 24 | 4 | 5 | 0,3049 |
| 29 | Mạng ảnh học trước | 26 | 4 | 1 | 0,2835 |

Cả hai seed đều chưa đạt mục tiêu giảm ít nhất 3 bỏ sót O1 mà vẫn giữ hoặc giảm hai loại lỗi còn lại. Điểm Brier giảm nhưng cả hai bản học trước vẫn bỏ sót O2. Mỗi seed chấm lại cùng 80 cửa sổ, với chỉ 6 O2. [Kết quả và cấu hình A/B](outputs/post_review_20261118_run01/experiments/FINAL_RESULTS.md) · [Kiểm tra độc lập B](outputs/post_review_20261118_run01/main/verify_B.json).

### Dữ liệu công khai MRL/UTA — lượt 19/11/2026

Đã hoàn thành **17 lượt học**: 2 bộ đọc ảnh mắt MRL và 15 mô hình chớp mắt UTA, theo [kế hoạch](plans/20261119_public_eye_data/PROMPT_THUC_HIEN.md). Terra thực hiện, Sol tổng hợp, Astra nạp lại mô hình và tính lại dự đoán. Hai nguồn đo hai loại nhãn khác nhau, đều chưa cung cấp kết quả O mới trên DROZY.

**MRL:** đọc đủ 84.898 ảnh, chia 26 người học / 6 người chọn mô hình / 5 người kiểm, không có ảnh trùng khác người theo pixel xám. CNN nhỏ có các lớp 1→4→8→8, ảnh 32×16, đầu phân loại Linear 8→2, Adam 0,001, tối đa 15 vòng học, seed 11/29; cân trọng số theo người rồi lớp. Chọn seed 29, vòng 12 bằng macro-F1 trên 6 người chọn. Trên 5.229 ảnh kiểm: nhận đúng **555/824 ảnh nhắm (67,35%)**, **3.911/4.405 ảnh mở (88,79%)**, macro-F1 **0,7519**. Dưới ngưỡng 95% mỗi lớp nên không chạy bước ghép xác suất mắt vào O. Chưa xác định lỗi do giới hạn mô hình nhỏ/cỡ ảnh, khác biệt người hay các mẫu nhãn khó; không suy ra dữ liệu thật không có ích.

**UTA:** giữ 5 cặp học/kiểm đặc trưng tác giả cung cấp. Mỗi chuỗi gồm **30 lần chớp × 4 đại lượng**, không phải 30 giây. Đối chứng lấy trung bình, độ lệch chuẩn, nhỏ nhất và lớn nhất mỗi đại lượng thành 16 số rồi dùng logistic C=1. Mạng nhớ chuỗi GRU có đầu vào 4, trạng thái nhớ 16 và đầu phân loại 3 lớp; Adam 0,001, lô 64, 30 vòng học, seed 11/29. Chuẩn hóa bổ sung chỉ lấy từ phần học. Không chỉnh dữ liệu chuẩn hóa ngoại tuyến sẵn có, không suy đoán độ dài đệm, chỉ chấm theo chuỗi.

| UTA, cùng 8.661 chuỗi kiểm | Macro-F1 trung bình đều 5 lượt chia | Trung gian bị đoán tỉnh | Mức cao bị đoán tỉnh | Tỉnh bị cảnh báo |
| --- | ---: | ---: | ---: | ---: |
| Logistic thống kê | 0,4823 | 1.293/3.494 (37,0%) | 796/3.519 (22,6%) | 317/1.648 (19,2%) |
| GRU, seed 11 | 0,5281 | 787/3.494 (22,5%) | 370/3.519 (10,5%) | 416/1.648 (25,2%) |
| GRU, seed 29 | 0,5077 | 875/3.494 (25,0%) | 425/3.519 (12,1%) | 403/1.648 (24,5%) |

GRU giảm bỏ sót ở cả hai seed nhưng tăng báo nhầm. Mức tăng macro-F1 là 0,0458 và 0,0253; điều kiện đã chốt cần ≥0,03 ở cả hai seed nên chưa đạt. Đây là sàng lọc kỹ thuật, không chứng minh GRU vô ích. Nhãn UTA 0/5/10 theo video và chuẩn hóa theo mẫu tỉnh biết trước không được đổi thành O; các mảng thiếu mã người/thời điểm từng hàng, và bốn tập học thiếu 13 chuỗi so với hợp phần kiểm khác. Không tự chuyển mô hình sang DROZY, không mở thêm thí nghiệm hoặc người 1. **Mốc O vẫn 26/65 bỏ sót O1, 0/82 bỏ sót O2, 25/100 báo nhầm O0.**

[Kết luận Astra](outputs/public_eye_20261119_run01/astra/KET_LUAN.md) · [Tổng hợp Sol](outputs/public_eye_20261119_run01/sol/TONG_HOP.md) · [So sánh các cách đã chạy](outputs/public_eye_20261119_run01/sol/HISTORY.md) · [Kiểm MRL](outputs/public_eye_20261119_run01/astra/B_verified.json) · [Kiểm 15 mô hình UTA](outputs/public_eye_20261119_run01/astra/C_verified.json).

## Những hướng đã thử

CNN là mạng nơ-ron tích chập, dùng các bộ lọc học được trên ảnh (2D) hoặc chuỗi thời gian (1D). Trong đối chiếu O ba lớp trên 247 cửa sổ, raw16 gốc đạt độ đúng cân bằng **59,2%** và Macro-F1 **0,596**. Phiên bản cân trọng số theo người rồi lớp có ma trận ba lớp `[[71,25,4],[26,27,12],[0,20,62]]` theo thứ tự O0/O1/O2 và đạt **62,72%** độ đúng cân bằng ba lớp. Từ phiên bản đó, chuyển sang quyết định nhị phân giảm báo nhầm O0 từ 29 xuống 25, giữ bỏ sót O1/O2 ở 26/0. Đây là hai bài toán chấm riêng. [So sánh năm cấu hình](outputs/eye_learning_20261117_run02/BAO_CAO.md) · [Thử quyết định nhị phân](outputs/eye_alarm_20261117_run01/decision/KET_QUA.md).

| Hướng | Cách làm và vì sao chưa chọn |
| --- | --- |
| Hiệu chỉnh độ mở theo từng mắt | So mức mở tương đối với raw16 gốc. Độ đúng cân bằng ba lớp giảm từ 59,2% xuống 56,8% trên cùng 247 cửa sổ. |
| CNN chuỗi EAR và CNN ảnh mắt E30 | Mạng chuỗi nhận hai EAR và hai dấu thiếu. E30 dùng ba tầng tích chập 2D (4/8/8 kênh), ghép đặc trưng hai mắt và dấu thiếu, rồi hai tầng tích chập 1D và trung bình theo thời gian. Trong phép thử năm cấu hình, các mạng dùng 15 vòng qua tập học, lô 32 mẫu, Adam với tốc độ học 0,001, seed 11/29/47 và trọng số lớp. Độ đúng cân bằng trung bình của chuỗi gốc, chuỗi tương đối và E30 lần lượt 47,4%, 49,8%, 52,1%. |
| Thêm diễn biến thời gian vào raw16 | Thêm 12 đặc trưng như chuỗi EAR thấp dài nhất và thay đổi ở 5 giây cuối. Theo quy tắc chọn lớp xác suất lớn nhất, lỗi 26/0/29 thành 27/0/31 trên cùng 247 cửa sổ. [Kết quả](outputs/eye_alarm_20261117_run01/temporal/KET_QUA.md) |
| Học trước từ nhãn máy | Dùng 321 cặp mắt có nhãn yếu từ nguồn người 2/4/6, giữ riêng 7/9/11. Chỉ có 9 cửa sổ thật để chấm, không seed nào đạt tiêu chí. Lượt B mới dùng riêng 24 cặp xác nhận, trên 80 cửa sổ. [Kết quả](outputs/eye_alarm_20261117_run01/synthetic/KET_QUA.md) |
| SVM với ranh giới phi tuyến | Bộ phân loại SVM dùng kernel RBF (ranh giới cong), `C=1`, `gamma=1/16`. Trên 247 đoạn với quyết định ba lớp rồi cảnh báo, lỗi O1/O2/O0 là 33/6/26, kém mốc ba lớp 26/0/29 ở hai loại bỏ sót. [Kết quả](outputs/eye_new_directions_20261117_run01/astra/ASTRA_KET_LUAN.md) |
| Tăng nhịp lấy mẫu và thêm diễn biến mắt | Tính thống kê từ các khung nguồn 15/30 lần mỗi giây thay vì 5 mẫu/giây không sửa 26 lỗi O1. Trong phép ba lớp, chỉ thay thống kê nguồn làm lỗi 26/0/29 thành 26/0/32. Đây không phải so với mốc nhị phân 26/0/25. [Kết quả](outputs/eye_fullrate_20261118_run02/KET_QUA.md) |
| Hiệu chỉnh bằng nhãn đầu phiên | Trên riêng 30 đoạn cuối người 6, mô hình ba lớp giảm bỏ sót O1 từ 12 xuống 3 nhưng báo nhầm O0 tăng từ 0 lên 9. Chưa có lợi ích tổng thể để chọn; không so trực tiếp số này với tập 247. [Kết quả](outputs/eye_person_calibration_20261117_run01/ASTRA_KET_LUAN.md) |
| KSS làm mục tiêu học phụ | Hai đầu dự đoán dùng chung 8 đặc trưng học được. KSS phụ ở cấp phiên chỉ dùng trong phần học. Trên 247 cửa sổ, seed 11 giảm 0 lỗi O1, seed 29 giảm 1; Brier tăng ở cả hai. Nguồn KSS có 620 cửa sổ từ 33 phiên của 13 người ngoài người 1, gồm cả người từng được dành riêng trong thử nghiệm lịch sử. [Kết quả](outputs/improvement_routes_20261118_run01/kss/REPORT.md) |
| Thêm EEG và dùng công suất tương đối | So trên cùng 185 cửa sổ đã căn thời gian. Khi bỏ 5 đặc trưng tổng công suất, chỉ EEG có lỗi 32/36/25 → 37/42/33; mắt + EEG có 32/14/4 → 31/14/8. Mốc raw16 cùng tập là 26/0/10. Kết quả áp dụng cho biểu diễn và cách ghép đã thử. [Kết quả](outputs/improvement_routes_20261118_run01/eeg/KET_QUA_EEG.md) |
| Thêm 24 cửa sổ thật ở vòng trước | Phần thêm có 23 O0, 1 O1, 0 O2. Trên 247 cửa sổ chấm cố định, lỗi từ 26/0/25 thành 26/0/30. Đây là phép thử riêng với A thêm 6 cửa sổ ở vòng mới. [Tổng hợp vòng trước](outputs/improvement_routes_20261118_run01/synthesis/TONG_HOP.md) |

### Nhánh lịch sử phân loại KSS

```mermaid
flowchart LR
    A["Ảnh mặt IR hoặc chuỗi EAR"] --> B["Mạng chỉ camera A"]
    D["EEG đã căn thời gian và nhãn KSS theo phiên"] --> E["Hồi quy logistic B"]
    E -->|Gợi ý lúc học| F["Mạng camera C"]
    A --> F
    B --> G["Dự đoán KSS thấp / cao"]
    F --> G
```

Ở bản ảnh, A và C dùng TinyCamera với 5 ảnh mặt xám 32×32 trong 5 giây. B dùng 25 đặc trưng từ 5 kênh EEG. C học cùng nhãn KSS với A nhưng trộn 30% điểm do B dự đoán cho những người không nằm trong phần học của chính lượt B tạo gợi ý. Đó là cách mô hình thầy hướng dẫn mô hình trò. Khi dự đoán, C chỉ cần đầu vào camera. Cấu hình gốc gồm 3 lượt chia theo người, seed 11/29, 12 vòng học, lô 64, tốc độ học 0,001, thử `C` của B ở 0,1/1/10 và ngưỡng 0,3–0,7, bước 0,1.

EEG dùng các kênh Fz/Cz/C3/C4/Pz ở 512 mẫu/giây. Mỗi kênh tạo 4 log tỷ lệ năng lượng dải delta 0,5–4 Hz, theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz và 1 log tổng năng lượng 0,5–30 Hz, tổng 25 số. Hz là số dao động mỗi giây; log là phép biến đổi để thu gọn độ chênh giữa các giá trị. Welch ước lượng phổ bằng các đoạn con dài 2 giây. Đặc trưng được chuẩn hóa chỉ bằng dữ liệu học. Đây chưa phải EEG đã được loại sạch nhiễu mắt/cơ.

Camera và EEG được ghép bằng dấu thời gian cùng tín hiệu Cam-Sync trong tệp EEG, không dùng thời gian phát MP4 để ghép. Vòng O ngoại tuyến cho phép căn đồng hồ bằng dấu cả phiên, nhưng chỉ trích tín hiệu của lịch sử đã căn. Điều kiện đồng bộ cũ yêu cầu trị tuyệt đối độ lệch trung vị tối đa 20 mili giây, 95% sai lệch không quá 30 mili giây (0,03 giây), tỷ lệ cạnh ghép khác nhau ít nhất 95%. Phiên 4-2 không đạt và bị loại; phép O có EEG còn 185 đoạn. Bản chuỗi cũ lấy trung bình sáu vector 5 giây; thầy O mới tính Welch trực tiếp 30 giây. Không dùng hai cách như cùng một bộ đặc trưng lưu sẵn.

Bản chuỗi TinySequence nhận 30 giây, 5 mẫu/giây, bước cửa sổ 30 giây. Bốn kênh là hai EAR và hai dấu thiếu. Mạng dùng hai tầng CNN 1D (8 rồi 16 kênh, bộ lọc dài 5, bước 2), lấy trung bình theo thời gian rồi phân loại thấp/cao. Tỷ lệ mở miệng và ước lượng góc đầu phục vụ xem lại. Ảnh che miệng và góc chưa kiểm chứng giới hạn việc dùng các dấu hiệu đó để học.

| Phép thử KSS | Số cửa sổ | Macro-F1 A / B / C | Độ đúng cân bằng A / B / C |
| --- | ---: | --- | --- |
| Ảnh mặt 5 giây | 3.211 | 0,527 / 0,571 / 0,513 | 56,4% / 57,8% / 56,1% |
| Chuỗi 30 giây | 486 | 0,361 / 0,601 / 0,366 | 45,1% / 60,3% / 45,7% |

Ở bản ảnh, C tốt hơn A theo Macro-F1 trong 2/6 cặp chạy. Ở bản chuỗi, mức tăng trung bình khoảng 0,0055 và 4/6 cặp bằng nhau. Hai bảng dùng khoảng quan sát và tập cửa sổ khác nhau. Chúng trả lời câu hỏi về KSS theo phiên, còn cảnh báo O được chấm ở các bảng riêng bên trên. [Mô hình A/B/C](reports/03_mo_hinh.md) · [Kết luận bản ảnh](reports/06_ket_luan.md) · [Thí nghiệm chuỗi](reports/09_thi_nghiem_chuoi_dac_trung.md) · [Giải thích các nút thắt](reports/10_giai_thich_pipeline_va_nut_that.md).

## Chạy lại và kiểm tra

Các lệnh dưới đây chạy từ `D:\test_cam\ir_eeg_poc` với biến `$py` như phần bắt đầu.

```powershell
# Phát lại một cửa sổ O2 và một O1 bị bỏ sót.
& $py -m tools.current_eye_infer --key 4-3 --end 460 --heldout 4
& $py -m tools.current_eye_infer --key 6-1 --end 145 --heldout 6

# Kiểm các mô hình đã lưu; không học lại.
& $py -m tools.alarm_decision_sol_20261117 --verify-only
& $py outputs/post_review_20261118_run01/experiments/verify_and_report.py
```

Hai ví dụ trả lần lượt `p_alert` khoảng **0,97314** và **0,05909**. Đầu ra thứ hai cho thấy một cửa sổ O1 bị bỏ sót. Lệnh yêu cầu mốc kết thúc trên lưới 5 giây, giữ riêng đúng người trong khóa phiên và từ chối người 1. Có thể chỉ định bộ xử lý và mô hình raw16 đã lưu bằng `--model`, hoặc lưu JSON bằng `--out`. Nếu không đủ dữ liệu mắt theo quy tắc chất lượng, chương trình trả `insufficient_eye_data`. Mô hình mặc định là bản của một lượt giữ riêng người, chưa có bản đã xác nhận để sử dụng rộng rãi.

Phép A cũng lưu [bản raw16 học đủ 247 đoạn gốc](outputs/post_review_20261118_run01/experiments/A/baseline_hold5.joblib), vì tập gốc không có người 5. Có thể dùng bản này để thử kỹ thuật trên phiên mới bằng `--model`; nó chưa được xác nhận cho triển khai sản phẩm. Các chỉ số LOPO bên trên là kết quả của các mô hình giữ riêng người, **không phải** chấm lại mô hình học đủ 247 đoạn trên chính dữ liệu đã học.

```powershell
& $py -m tools.current_eye_infer --key 5-2 --end 360 --model outputs/post_review_20261118_run01/experiments/A/baseline_hold5.joblib
```

```powershell
# Học lại raw16 nhị phân lịch sử vào thư mục mới.
& $py -m tools.alarm_decision_sol_20261117 --out outputs/eye_alarm_decision_reproduce_01

# Chuẩn bị bản sao lần chạy mới, chưa huấn luyện.
& $py -m tools.run_reviewed_experiments --out outputs/post_review_prepare_01 --prepare-only

# Chạy A rồi B, nạp lại mô hình để kiểm và tạo báo cáo.
& $py -m tools.run_reviewed_experiments --out outputs/post_review_reproduce_01
```

Đặt `--out` của trình chạy A/B là thư mục con trực tiếp chưa tồn tại của `outputs`. Dùng `--stage A` nếu chỉ chạy phép thêm sáu cửa sổ thật. Trình chạy cần bộ dữ liệu đã chốt, mã trong thư mục thí nghiệm và các tệp đã lưu của mốc 247. Kết quả đầy đủ gồm `FINAL_RESULTS.md`, `results.json` và `verification.json`. Lệnh kiểm A/B ở trên tính lại kết quả từ mô hình đã lưu và cập nhật các tệp tổng hợp; lệnh chuẩn bị chỉ sao chép dữ liệu và mã. [Mã trình chạy](tools/run_reviewed_experiments.py).

Để tái lập nhánh KSS cũ, xem `& $py run.py --help` và [README lịch sử](reports/history/README_before_20261118.md). Các bước `audit`, `prepare`, `train`, `export`, `verify` và `report` phục vụ KSS. Chạy nhánh cũ trong bản sao riêng nếu cần giữ đầu ra gốc, vì trình chạy có thể ghi đè dữ liệu dẫn xuất và báo cáo cũ.

### Giao diện duyệt dữ liệu

```powershell
& $py tools/quick_eye_review.py
```

Mở [giao diện duyệt cục bộ cổng 8770](http://127.0.0.1:8770). Với video thật, xem đủ ngữ cảnh 30 giây và chấm O cho 5 giây cuối. Với ảnh sinh, xác nhận nhãn cặp mắt và vị trí khóe. Nhãn chưa rõ hoặc vùng cắt chưa xác nhận cần được xử lý trước khi dùng để học. Máy có thể đề xuất nhãn, còn quyết định của người duyệt được lưu riêng. [Hướng dẫn duyệt](outputs/improvement_routes_20261118_run01/quick_review/HUONG_DAN.md).

[Xưởng chuẩn bị và duyệt video IR sinh](tools/synthetic_video_workbench/README.md) là ứng dụng riêng ở cổng **8766**. Clip sinh ngắn có thể cung cấp khung cho bài toán mắt mở/nhắm. Muốn dùng trực tiếp để học O theo luồng chính, cần đủ 30 giây lịch sử liên tục cùng nhãn O hợp lệ.

## Giới hạn khi đưa lên camera

- Luồng phát lại dùng tọa độ 68 điểm tự động có sẵn của DROZY. Camera thực cần bộ tìm mặt và định vị điểm mắt đã được kiểm dưới ánh sáng IR, với kính, góc nghiêng và lúc mất mặt. Khâu này chưa có trong lệnh phát lại.
- Nhánh KSS cũ có tệp ONNX (định dạng trao đổi mô hình) và ESP-DL 8-bit (định dạng cho thư viện chạy mạng của Espressif), đã kiểm trên bộ xử lý laptop. Việc giảm độ chính xác biểu diễn số xuống 8 bit có thể làm đổi quyết định. Chưa đo tốc độ, bộ nhớ hay đầu ra toàn luồng trên P4. [Báo cáo triển khai](reports/05_trien_khai.md).
- Một đợt báo có thể trải qua nhiều cửa sổ liên tiếp. Số cửa sổ báo nhầm chưa cho biết số **đợt** báo nhầm mỗi giờ. Cần video liên tục có nhãn phù hợp để đo số đợt, thời gian thiếu dữ liệu và độ trễ từ mốc sự kiện. Kết quả hiện dùng cho phát triển và chưa có đánh giá cuối độc lập.

## Tài liệu tra cứu

- [Bản đồ dự án lịch sử](HUONG_DAN_CAU_TRUC_DU_AN.md) và [README trước ngày 18/11](reports/history/README_before_20261118.md).
- [Mô tả DROZY và điểm mặt](data/DROZY/README.md) và [kiểm tra dữ liệu, dấu thời gian, đồng bộ](reports/01_du_lieu.md).
- [Giải thích pipeline KSS](reports/10_giai_thich_pipeline_va_nut_that.md) và [sơ đồ tương tác](outputs/pipeline_explained/pipeline.html).
- [Tổng hợp bốn hướng cải thiện](outputs/improvement_routes_20261118_run01/synthesis/TONG_HOP.md) và [kết quả sau xác nhận dữ liệu](outputs/post_review_20261118_run01/experiments/FINAL_RESULTS.md).
