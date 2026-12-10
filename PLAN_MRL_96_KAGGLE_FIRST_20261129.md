# Kế hoạch huấn luyện bộ đọc mắt MRL 96 × 96 trước trên Kaggle GPU

Ngày lập: **29/11/2026**. Áp dụng riêng cho F2 trong kế hoạch v3.3 của repo `D:/test_cam`.

**Quyết định: triển khai F2 song song với duyệt Gói C → A/B, không chờ duyệt xong mới học MRL.** Bộ này học phân biệt ảnh mắt mở và nhắm bằng nhãn MRL có sẵn. Nhãn video A/B/C vẫn cần khi đánh giá nhắm kéo dài, gật đầu và quyết định thay mô hình trong hệ thống camera.

**Việc làm ngay:** tạo bộ dữ liệu sạch 96 × 96 trên PC, hoàn thiện chương trình huấn luyện và kiểm chạy ngắn. Có đường chạy GPU Kaggle bên dưới; bước tải ảnh lên Kaggle phụ thuộc căn cứ cho phép xử lý dữ liệu trên dịch vụ này. Tạo tài khoản, kiểm GPU và thử chương trình bằng dữ liệu giả có thể làm trước.

Đây là kế hoạch triển khai, **chưa phải notebook huấn luyện đã hoàn thiện hoặc kết quả học**. Các tên tệp mới bên dưới là đầu ra cần tạo; mã có sẵn được chỉ rõ ở mục 2.

## 1. Thứ tự thực hiện và điều kiện đi tiếp

| Bước | Làm gì và ai làm | Khi nào đi tiếp | Nếu chưa đạt |
|---|---|---|---|
| M0 | Người triển khai khóa danh sách người, quy ước nhãn, cách lọc trùng và phép so; kiểm quyền đưa MRL lên Kaggle song song. | Có cấu hình và danh sách tệp nguồn rõ ràng. | Sửa hợp đồng dữ liệu; chưa rõ quyền tải lên thì vẫn làm M1/M2 trên PC. |
| M1 | Máy đọc ảnh gốc, lọc trùng/mâu thuẫn, tạo ảnh 96 × 96 và bản 64 × 64 đối chứng. | Nhãn khớp từng ảnh, không lẫn người giữa các tập, có báo cáo số lượng trước/sau. | Dừng ở bước chuẩn bị, sửa lỗi và tạo lại gói mới. |
| M2 | Người triển khai tạo notebook MRL riêng, chạy thử vài lô ảnh và kiểm lưu/nạp/tiếp tục học. | Thực sự có cập nhật trọng số, kết quả hữu hạn, nạp lại đúng; có cấu hình chạy GPU. | Sửa mã trước khi dùng nhiều giờ GPU. |
| M3 | Bạn tạo Dataset và Notebook riêng tư trên Kaggle; gắn đúng phiên bản dữ liệu. | Quyền tải lên đã rõ, dữ liệu qua kiểm tra, notebook nhận GPU và đúng số ảnh. | Thiếu quyền dữ liệu: giữ trên PC. Thiếu GPU: kiểm trạng thái tài khoản/hạn mức. |
| M4 | Máy chạy hai ứng viên với seed 11 trước, đo tốc độ và chất lượng trên tập chọn mô hình. | Có kết quả đủ để quyết định tiếp tục; thời gian phù hợp hạn mức còn lại. | Lỗi kỹ thuật thì sửa; chất lượng kém thì xem nhóm lỗi, chưa mở thêm nhiều mạng. |
| M5 | Máy chạy tiếp seed 29 và 47 cho phép so đã khóa, tổng hợp kết quả rồi tải về PC. | Có báo cáo từng seed, từng người, từng điều kiện và mô hình nạp được. | Giữ bộ cũ nếu không thắng; không chạy mãi tới khi có một lần điểm đẹp. |
| M6 | Sau khi có nhãn video, so bộ mắt mới/cũ trong cùng hệ thống camera. | Đo được bắt đúng sự kiện, báo sai mỗi giờ, độ trễ và thời gian không đọc được mắt. | Chỉ gọi là ứng viên MRL; chưa thay bộ đang dùng. |

Trong lúc máy làm M4/M5, bạn có thể duyệt video. Thứ tự xem **C trước A/B** vẫn giữ để hạn chế nhớ gợi ý của máy.

## 2. Những gì đã có và những gì phải xây thêm

### 2.1. Nguồn đã xác nhận trên máy

| Thành phần | Đường dẫn |
|---|---|
| ZIP ảnh gốc, khoảng 342 MB theo đơn vị thập phân | `D:/test_cam/ir_eeg_poc/data/external/public_eye_20261119/mrl/mrlEyes_2018_01.zip` |
| Bảng ánh xạ tên ảnh, người và nhãn | `D:/test_cam/ir_eeg_poc/data/external/public_eye_20261119/mrl/image_index.csv` |
| Chia người 26 học / 6 chọn / 5 kiểm | `D:/test_cam/ir_eeg_poc/outputs/public_eye_20261119_run01/terra/mrl_split.json` |
| Báo cáo kiểm nguồn | `D:/test_cam/ir_eeg_poc/outputs/v3_2_pc_first_20261128/v31_mrl_audit/v31_mrl_source_audit.json` |
| Mô hình CNN64 cũ | `D:/test_cam/ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p5_external_multidata/models/mrl_cnn64_locked.pt` |
| Dữ liệu đã xử lý của v2 | `D:/test_cam/ir_eeg_poc/outputs/fullface_eeg_distill_v2_20261126_run01/p5_external_multidata/models/mrl_decoded_64_and_32x16.npz` |

MRL cung cấp ảnh hồng ngoại và nhãn mở/nhắm cùng thông tin kính, phản xạ, ánh sáng, cảm biến. Đó là nhãn trạng thái mắt, không phải nhãn buồn ngủ. [Nguồn chính thức MRL](https://mrl.cs.vsb.cz/eyedataset.html).

Báo cáo cục bộ ghi 84.898 ảnh, 37 người, 38 nhóm trùng byte, trong đó 33 nhóm mâu thuẫn nhãn. Khoảng **63,83% ảnh có cạnh dưới 96 điểm ảnh**. Chuyển ảnh gốc về 96 × 96 vẫn hợp lý để thử, nhưng ảnh nhỏ không có thêm chi tiết thật sau phóng to.

### 2.2. Notebook cũ chưa đủ để bấm chạy học

`D:/test_cam/ir_eeg_poc/plans/20261127_v3_two_tier_dms_eeg_kaggle/build_v3_kaggle_notebook.py` có mô hình và hàm hỗ trợ. Hàm `inspect_v3_1_mrl_if_attached()` hiện đọc dữ liệu 64 × 64 và trả trạng thái `schema_checked_not_trained`, nghĩa là **đã kiểm cấu trúc, chưa huấn luyện**.

Cần tạo bộ riêng tại `D:/test_cam/ir_eeg_poc/plans/20261129_mrl96_kaggle_first/`, gồm:

- `prepare_mrl96.py`: tạo dữ liệu sạch và báo cáo kiểm tra, không tự tải lên mạng.
- `train_mrl96.py`: học, chọn vòng tốt nhất, đo chất lượng, tiếp tục học từ bản lưu.
- `build_notebook.py` và `mrl96_kaggle_train.ipynb`: notebook có thể chạy từ đầu đến cuối trong phiên Kaggle mới, dùng chung mã huấn luyện với PC.
- `run_config.json`: thông số được khóa trước khi xem điểm.
- `README_RUN.md`: lệnh thật sau khi các chương trình đã được triển khai và kiểm chứng.

Không coi các tên này là tệp đã tồn tại. Khi bắt đầu triển khai, tạo nhánh `codex/mrl96-kaggle-first`, giữ nguyên các thay đổi đang có của người dùng; chỉ đưa mã/tài liệu vào Git, giữ dữ liệu và mô hình nặng ở đầu ra cục bộ.

## 3. Chuẩn bị dữ liệu để học nhanh mà vẫn so sánh được

### 3.1. Lọc ảnh và kiểm nhãn

1. Đọc ảnh trực tiếp từ ZIP, nối với bảng chỉ mục bằng `zip_member`; không dựa vào thứ tự tệp tình cờ.
2. Tính dấu vân tay tệp và điểm ảnh đã giải mã để tìm ảnh giống hệt. Kiểm tra byte giống nhau chưa bắt hết ảnh lưu khác cách nhưng cùng điểm ảnh.
3. **Loại toàn bộ ảnh trong nhóm trùng có nhãn mâu thuẫn khỏi bản dữ liệu làm việc.** Không chọn một nhãn bằng phỏng đoán; không xóa ảnh nguồn. Nhóm trùng cùng nhãn giữ một đại diện theo quy tắc cố định. Nếu phát hiện trùng giữa các người/tập, dừng để xử lý trước học.
4. Với đúng 33 cặp mâu thuẫn và 5 cặp cùng nhãn như kiểm toán byte cũ, số dự kiến là `84.898 − 66 − 5 = 84.827` ảnh. **Đây là phép tính dự kiến**, số cuối có thể thấp hơn khi kiểm điểm ảnh hoặc ảnh hỏng; báo số thực và lý do từng ảnh bị loại.
5. Đặt `y_closed = 1 − eye_state_0_closed_1_open`: nhãn đích `1 = nhắm`, `0 = mở`. Đối chiếu **từng dòng** bằng tên ảnh. Chỉ so tổng số nhãn nhắm chưa chứng minh các dòng khớp nhau; kiểm toán cũ mới so tổng này.
6. Đổi về ảnh xám một kênh, tạo 96 × 96 và 64 × 64 độc lập từ ảnh gốc. Khóa thư viện/cách nội suy; lưu kích thước nguồn. Xem một bảng ảnh mẫu để bắt lỗi xoay, đảo nhãn hoặc hỏng ảnh, không cần chấm lại toàn bộ MRL.

### 3.2. Chia theo người và giữ năm người kiểm trên PC

**TRAIN** là tập học trọng số; **VAL** là tập chọn cấu hình/ngưỡng; **TEST** là tập kiểm sau khi chốt. Giữ nguyên danh sách 26/6/5 trong `mrl_split.json`; mọi ảnh của một người thuộc cùng một tập. Không chia ngẫu nhiên từng ảnh.

Sáu người VAL: `s0004, s0001, s0035, s0037, s0013, s0002`. Năm người TEST: `s0031, s0033, s0029, s0027, s0024`.

Gói Kaggle vòng đầu **chỉ chứa TRAIN + VAL**. Giữ TEST trên PC để tránh vô tình dùng chọn mô hình. Theo kế hoạch v3.2, kết quả năm người TEST đã được xem từ 19/11; đánh giá mới trên họ là đánh giá lịch sử/thăm dò, không gọi là tập kiểm độc lập chưa từng xem.

### 3.3. Gói dữ liệu cần tạo

Thư mục đề xuất: `D:/test_cam/kaggle_staging/mrl96_dev_v1/`. Chỉ đặt những tệp được phép đưa lên Kaggle trong thư mục này.

| Tệp dự kiến | Nội dung |
|---|---|
| `mrl96_dev.npz` | `X96` kiểu số nguyên 8 bit, `y_closed`, `subjects`, `sample_ids`, `split`; chỉ TRAIN/VAL. |
| `mrl64_dev.npz` | Cùng danh sách ảnh và nhãn, ảnh 64 × 64 để chạy đối chứng. |
| `metadata_dev.csv` | Mã ảnh, người, kính, ánh sáng, phản xạ, cảm biến, kích thước gốc; có thể nối chính xác với hai tệp ảnh. |
| `split.json` | Danh sách người và quy tắc chia; không chứa ảnh TEST. |
| `manifest.json` | Phiên bản dữ liệu, SHA-256 (dấu vân tay kiểm tệp), số ảnh từng tập/lớp, quy tắc lọc/đổi kích thước/nhãn. |
| `audit_summary.json` | Kết quả kiểm nhãn, trùng, ảnh hỏng và số người. |

Lưu toàn bộ bảng ảnh bị loại và hồ sơ quyền trên PC. Bản đưa lên mây chỉ cần tham chiếu hồ sơ quyền, không cần chứa thư từ cá nhân.

Để ước lượng: 84.898 ảnh × 96 × 96 × 1 byte ≈ **782 MB trước nén**, chưa tính siêu dữ liệu; chỉ TRAIN/VAL sẽ nhỏ hơn. Không hứa gói mới chỉ 376 MB như bản 64 cũ. Chuyển sang số thực khi lấy từng lô học, không lưu toàn bộ ảnh dưới dạng float32 khiến dung lượng tăng khoảng bốn lần.

## 4. Phép so và cấu hình vòng đầu

### 4.1. Giữ số thử nghiệm nhỏ

| Mô hình | Vai trò |
|---|---|
| CNN64 v2 đã lưu | Mốc đang có; chấm lại trên đúng các ảnh VAL sạch với tiền xử lý cũ. |
| CNN64 v3, đầu vào 64 × 64 | Đối chứng huấn luyện mới trên dữ liệu sạch. |
| ResNet18, đầu vào một kênh 96 × 96 | Ứng viên chính; dùng trọng số đã học trước trên ImageNet nếu nguồn và tệp trọng số sẵn có. |

Chưa mở ConvNeXt ở lượt đầu. Nếu ResNet18 còn lỗi kính/tối có hệ thống và còn ngân sách, lập lượt bổ sung có câu hỏi cụ thể. So CNN64 với ResNet18 là so hai gói mô hình; **không quy mọi cải thiện riêng cho kích thước 96**, vì cả kiến trúc và cách khởi tạo đều khác.

ResNet18 xuất thêm **embedding**, tức dãy 128 số mô tả ảnh mắt, để dùng thử cho Tầng 2 sau này. Chất lượng mở/nhắm tốt chưa chứng minh dãy số này giúp đánh giá tỉnh táo. Không trích hoặc tải dữ liệu DROZY trong công việc MRL này.

### 4.2. Thông số khởi đầu đề xuất

Các giá trị sau là điểm bắt đầu cần ghi vào cấu hình trước khi học, không phải cấu hình đã được chứng minh tối ưu.

| Thông số | Giá trị/quy tắc |
|---|---|
| Seed — mã khởi tạo ngẫu nhiên | Chạy `11` trước; hoàn thiện phép so với `11, 29, 47`. Ba seed không phải ba nhóm người mới. |
| Batch size — số ảnh trong một lần cập nhật | Bắt đầu 128; nếu thiếu bộ nhớ GPU thì 64 rồi 32. Ghi lại thay đổi trước lượt đầy đủ. |
| Epoch — một vòng đi qua tập học | Tối đa 20; ít nhất 3 vòng, dừng nếu điểm chọn không cải thiện 5 vòng liên tiếp. |
| Bộ tối ưu trọng số | AdamW; tốc độ học khởi đầu `0,001` cho CNN, `0,0001` cho phần ResNet đã học trước và `0,001` cho đầu phân loại mới; weight decay `0,0001`. |
| Hàm phạt sai dự đoán | BCEWithLogitsLoss, dành cho phân loại hai lớp; chưa thêm cân bằng lớp hoặc Focal ở lượt đầu. |
| Tăng biến thiên ảnh khi học | Sáng/tương phản, nhiễu nhẹ, mờ và dịch có đệm; mức cố định trong cấu hình. VAL không tăng biến thiên ngẫu nhiên. Chói giả phải xem mẫu để tránh che mất trạng thái mắt. |
| Cách chọn vòng tốt nhất | Trên VAL, ưu tiên tỷ lệ bỏ sót thấp nhất trong điều kiện FPR không quá 4,42%; nếu hòa chọn FPR thấp hơn, rồi vòng sớm hơn. |
| Ngưỡng mở/nhắm | Chọn trên VAL theo quy tắc trên, lưu cả kết quả tại ngưỡng 0,5 để đối chiếu. Không dùng TEST để chọn. |
| Nguồn trọng số và chuẩn hóa | Khóa tên phiên bản ImageNet, mã băm tệp, cách chuyển 3 kênh thành 1 kênh và chuẩn hóa đầu vào; dùng đúng cùng phép xử lý khi chạy camera. Thiếu trọng số phải báo rõ, không âm thầm đổi sang học từ đầu. |

Hiệu chuẩn nhiệt độ là điều chỉnh mức tự tin của xác suất, không làm mô hình tự phân biệt tốt hơn. Chỉ làm sau khi chọn mô hình, trên VAL; sau đó chốt lại ngưỡng và báo kết quả là phát triển. Khi trích embedding/chấm điểm phải chuyển mô hình sang chế độ đánh giá, không cập nhật thống kê bằng VAL/TEST.

### 4.3. Chạy ngắn và khống chế thời gian

Trước lượt đầy đủ, dùng một phần TRAIN có cả hai lớp, chạy 50–100 lô để kiểm đường dữ liệu và thời gian; phần này không dùng kết luận chất lượng. Sau đó chạy một vòng đầy đủ để ước lượng:

`thời gian dự kiến ≈ tổng thời gian mỗi vòng của các lượt × số vòng + đọc dữ liệu + đánh giá + lưu`.

Chạy đầy đủ CNN và ResNet với seed 11 trước; nếu kỹ thuật ổn và ngân sách phù hợp, chạy hai seed còn lại cho cả hai để có phép so ba lần. Nếu phải dừng sớm vì thời gian, báo chưa đủ phép so, không lấy một seed đẹp làm kết quả chính.

Đặt mỗi đoạn chạy tối đa khoảng **45 phút**, có lưu để tiếp tục ở ranh giới vòng học. Tổng giờ GPU phụ thuộc đo thực và hạn mức tài khoản, không coi dự kiến 1–3 giờ trong kế hoạch cũ là cam kết. Một GPU đủ chạy thử; nếu có hai GPU, sau khi đường một GPU đạt mới chạy hai tác vụ độc lập. Hai GPU không tự gộp bộ nhớ và bật GPU thứ hai không tự tăng tốc chương trình.

## 5. Điều kiện đưa MRL lên Kaggle

Ngày 29/11/2026, trang MRL chính thức cho tải bộ dữ liệu và dẫn người liên hệ, nhưng phần nội dung đọc được **không nêu rõ quyền đưa bản sao hoặc ảnh dẫn xuất lên dịch vụ xử lý bên thứ ba**. Trong ZIP cục bộ có `annotation.txt` mô tả nhãn và bảng thống kê; tệp nhãn không có điều khoản này. Vì vậy chưa xác nhận được quyền tải lên chỉ từ những nguồn đã kiểm. [Trang MRL](https://mrl.cs.vsb.cz/eyedataset.html).

Điều này phù hợp trạng thái đang có trong [hồ sơ quyền dữ liệu của repo](/D:/test_cam/ir_eeg_poc/outputs/v3_2_pc_first_20261128/g0_contract/G0_DATA_GOVERNANCE_V32.md): giữ cục bộ hoặc xác minh điều khoản trước tải lên. Không kết luận rằng MRL cấm Kaggle; cũng không suy quyền tải lên từ việc có bản MRL do người khác đăng trên Kaggle. **Private chỉ giới hạn người truy cập, không tự cấp quyền đối với dữ liệu.**

Để mở M3, lưu một trong hai căn cứ: điều khoản chính thức cho phép cách xử lý này, hoặc trả lời bằng văn bản từ bên có quyền cấp phép. Nếu cần hỏi tác giả, dùng mục liên hệ trên trang MRL; nội dung có thể là:

> May I upload MRL Eye images, or resized 96×96 grayscale versions, to a private Kaggle Dataset for non-commercial research training on Kaggle GPUs? Access would be restricted to my account, with no public redistribution. Please clarify whether storing these files on Kaggle and downloading the trained model are permitted, and any retention or attribution requirements.

Đây là mẫu thư để bạn sử dụng, chưa được gửi. Ghi rõ phạm vi lưu trữ, thời hạn và bên xử lý theo câu trả lời. Chưa rõ thì tiếp tục chuẩn bị/chạy trên PC theo hồ sơ hiện có; đổi sang Colab hay tải thẳng từ URL trong notebook vẫn là xử lý ngoài máy, không giải quyết điều kiện này.

## 6. Cách đưa lên Kaggle và chạy GPU

Các bước dữ liệu thật dưới đây thực hiện **sau M1/M2 và điều kiện ở mục 5**. Tên nút có thể thay đổi theo giao diện. Hướng dẫn bật GPU nằm tại [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks); loại GPU và số giờ còn lại phải xem trong tài khoản của bạn.

### 6.1. Cách dùng giao diện web, ưu tiên cho lần đầu

1. Đăng nhập Kaggle. Kiểm tra tài khoản có chọn GPU được không; hoàn thành bước xác minh nếu giao diện yêu cầu. Chưa cần tải MRL lên để kiểm phần này.
2. Vào Datasets, tạo bộ mới tên `mrl-eye-96-dev-v1`; chọn **Private**. Tải đúng các tệp M1 trong thư mục staging, không tải cả repo. Khai báo nguồn/giấy phép theo căn cứ thực tế, không tự gán CC0 hay quyền phân phối rộng hơn.
3. Đợi Kaggle xử lý xong, kiểm lại danh sách tệp và quyền riêng tư. Ghi địa chỉ và số phiên bản dữ liệu vào nhật ký.
4. Tạo notebook riêng tư, nhập `mrl96_kaggle_train.ipynb` **đã hoàn thiện ở M2**, dùng Add Input/Add Data gắn bộ dữ liệu vừa tạo.
5. Trong Settings → Accelerator, chọn GPU đang được cấp; T4 ×2 nếu có là một lựa chọn, không bắt buộc. Kiểm lại quyền riêng tư của cả notebook lẫn dữ liệu.
6. Chạy ô kiểm môi trường. Cần thấy `torch.cuda.is_available()` bằng `True`, tên GPU, phiên bản PyTorch/torchvision, đường dẫn đầu vào và số ảnh. Nếu chưa có GPU, dừng lượt lớn; không âm thầm chạy trên CPU.
7. Nạp trọng số ImageNet: ưu tiên tệp đã lưu được phép sử dụng; nếu cần tải từ nguồn chính thức thì bật Internet cho bước tải. Ghi mã băm và nguồn. Khi tắt Internet phải bảo đảm trọng số có trong đầu vào, không trông chờ bộ nhớ đệm của phiên trước.
8. Chạy chế độ kiểm ngắn, rồi cấu hình seed 11. Chỉ đọc đầu vào dưới `/kaggle/input`; lưu kết quả dưới `/kaggle/working/mrl96_outputs`. Đây là đường dẫn máy Kaggle, không phải ổ D của PC.
9. Dùng Save Version và chế độ thực thi toàn bộ notebook cho lượt cần lưu kết quả. Quick Save chỉ lưu mã, không chứng minh đã chạy hoặc đã lưu mô hình. Notebook phải tự dựng lại môi trường, gắn dữ liệu và tiếp tục từ bản lưu được chỉ định trong phiên mới.
10. Khi lượt hoàn tất, tải mô hình, cấu hình, bảng điểm và nhật ký về PC; kiểm nạp được rồi mới chạy lượt tiếp theo hoặc đóng phiên. Dừng phiên GPU khi không dùng.

Không chạy lại toàn bộ từ đầu chỉ để tải kết quả. Nếu dùng hai GPU cho hai tác vụ, mỗi tác vụ có thư mục, seed và GPU riêng; bộ chạy phải đợi cả hai kết thúc, thu mã lỗi và lưu kết quả trước khi notebook kết thúc.

### 6.2. Cách dùng dòng lệnh khi muốn tải từ PC

CLI là công cụ điều khiển bằng dòng lệnh. Cài Kaggle CLI và đăng nhập theo hướng dẫn chính thức, giữ thông tin đăng nhập ngoài repo. Các lệnh dưới đây là bước tải dữ liệu, **không phải chương trình huấn luyện**; chỉ chạy khi thư mục staging thực sự đã được tạo.

```powershell
kaggle datasets init -p "D:\test_cam\kaggle_staging\mrl96_dev_v1"
```

Sửa `dataset-metadata.json` vừa sinh: tên bộ dữ liệu, `id` dạng `TEN_TAI_KHOAN/mrl-eye-96-dev-v1` và giấy phép đúng căn cứ. Không để nguyên giấy phép mẫu nếu không khớp. Sau đó:

```powershell
kaggle datasets create -p "D:\test_cam\kaggle_staging\mrl96_dev_v1" --dir-mode zip
```

Lệnh tạo mặc định là riêng tư; không thêm `--public`. Kiểm lại trạng thái trên web. Nếu đã có bộ này, dùng lệnh tạo phiên bản mới thay vì tạo lại. [Kaggle CLI về Datasets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md).

Lần đầu vẫn ưu tiên nhập notebook và chọn GPU trên web. Sau khi xác minh chạy được mới tự động hóa `kernels push`; lệnh này có thể **khởi chạy ngay**, không chỉ tải mã. Muốn chỉ lưu mã dùng `--no-run` theo tài liệu phiên bản CLI đang dùng. [Kaggle CLI về Notebooks](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## 7. Lưu kết quả để không mất công khi hết phiên

**Checkpoint** là bản lưu trạng thái học để có thể tiếp tục. Mỗi vòng lưu `last.pt`, cùng `best.pt` của vòng được chọn. Bản tiếp tục phải chứa trọng số, bộ tối ưu, lịch tốc độ học nếu có, trạng thái tính toán độ chính xác hỗn hợp nếu dùng, trạng thái ngẫu nhiên, số vòng, cấu hình và mã băm dữ liệu. Chỉ lưu trọng số là chưa đủ để tiếp tục đúng.

Ghi qua tệp tạm rồi thay tệp đích để tránh bản lưu dở. Lưu ở ranh giới vòng; kiểm dừng–tiếp tục trên cùng môi trường trước lượt lớn. Lần đầu ưu tiên cấu hình tái lập được; nếu dùng CUDA với phép tính không xác định hoàn toàn, ghi rõ dung sai và không hứa sai khác tuyệt đối bằng 0.

Một tệp còn ở ổ làm việc của phiên đang chạy chưa phải bản sao bền vững. Sau mỗi đoạn chạy chủ động kết thúc và lưu phiên bản có đầu ra, tải về hoặc gắn đầu ra đã lưu làm đầu vào lượt tiếp theo. Phiên mới đọc bản lưu từ đầu vào, ghi kết quả mới sang ổ làm việc. Không hứa phục hồi được nếu phiên bị thu hồi trước khi đầu ra được giữ lại.

Đầu ra cần tải về `D:/test_cam/ir_eeg_poc/outputs/mrl96_kaggle_first_20261129/`, trong thư mục riêng từng mô hình/seed:

- `best.pt`, `last.pt`, cấu trúc mạng và `preprocess.json` để nạp đúng ảnh.
- `run_config.json`, phiên bản thư viện, mã dữ liệu/mã nguồn và thông tin GPU.
- `history.csv`, `metrics_val.json`, dự đoán VAL theo mã ảnh, bảng điểm theo người và nhóm kính/ánh sáng/phản xạ/cảm biến.
- `threshold.json`, tham số hiệu chuẩn nếu có, báo cáo thời gian đọc/học/chấm/lưu.
- `report.md` ghi đạt/chưa đạt, giới hạn và đề xuất bước sau.

Về PC, nạp cùng mô hình với cùng tiền xử lý, so dự đoán trên một danh sách ảnh cố định với bản Kaggle theo dung sai đã định. Nếu sai khác lớn, sửa đường nạp/tiền xử lý trước khi ghép vào camera.

## 8. Khi nào coi là đạt mục tiêu MRL

**Bỏ sót mắt nhắm** là số ảnh mắt nhắm bị dự đoán mở chia cho tổng ảnh nhắm. **FPR** ở đây là số ảnh mắt mở bị dự đoán nhắm chia cho tổng ảnh mở. Ví dụ, 44 ảnh mở bị nhận nhầm trong 1.000 ảnh mở tương ứng 4,4%; không có nghĩa là 44 cảnh báo sai trong một giờ video.

Đo lại CNN64 v2 trên đúng VAL sạch; giữ cả mốc ngưỡng cũ và phép chọn ngưỡng chung. Các số 6,85% bỏ sót và 4,42% FPR là mốc lịch sử của kế hoạch, có thể thay đổi sau lọc ảnh. Không so mô hình mới trên tập sạch với mô hình cũ trên tập khác rồi kết luận thắng.

Ứng viên được ưu tiên khi giảm bỏ sót so bộ cũ trên cùng tập và giữ FPR ≤ 4,42%, báo rõ đạt/chưa đạt cổng lịch sử `bỏ sót < 6,85%`. Xem kết quả từng seed trong cả ba seed, từng người và nhóm điều kiện. Không chỉ chọn một lần tốt nhất hoặc một điểm trung bình che việc một nhóm kính bị kém đi. Báo độ không chắc chắn theo người nếu tính khoảng tin cậy; ba seed không thay thế được thêm người kiểm.

Nếu không thắng, giữ CNN64 v2 và ghi nguyên nhân quan sát được. Nếu thắng MRL, kết luận **có ứng viên bộ đọc mắt tốt hơn trong phép đánh giá phát triển này**. Việc thay hệ thống camera vẫn qua M6; không dùng MRL để tuyên bố đã chứng minh nhận buồn ngủ hoặc giảm cảnh báo sai theo giờ.

## 9. Danh sách bàn giao trước khi bạn bấm chạy

- [ ] Có dữ liệu 96/64 sạch, đúng nhãn từng dòng và đúng chia người; TEST không nằm trong gói phát triển Kaggle.
- [ ] Có notebook MRL hoàn chỉnh, thử được từ phiên sạch, không còn chỉ kiểm cấu trúc rồi báo hoàn tất.
- [ ] Đã kiểm một lượt cập nhật trọng số, lưu/nạp và tiếp tục từ bản lưu; đường GPU chưa đo thật phải ghi chưa đo.
- [ ] Có căn cứ xử lý MRL trên Kaggle; Dataset và Notebook đều riêng tư.
- [ ] Cấu hình seed 11 và quy tắc chọn mô hình đã khóa; có phép đo thời gian trước khi chạy đủ ba seed.
- [ ] Có cách giữ đầu ra qua hết phiên, tải về PC và xác minh mô hình.

**Trạng thái khi lập kế hoạch:** đã đối chiếu dữ liệu nguồn, danh sách người, mô hình cũ, mã notebook hiện tại và tài liệu Kaggle. Chưa tạo dữ liệu 96 mới, chưa triển khai trainer MRL riêng, chưa tải dữ liệu hoặc khởi chạy GPU. Bước tiếp theo cụ thể là M1/M2; việc xác minh quyền ở M0 tiến hành song song.
