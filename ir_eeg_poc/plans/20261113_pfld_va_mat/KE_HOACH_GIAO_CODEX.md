# Chạy PFLD đã nhận, kiểm hai cách đọc mắt và chọn dữ liệu cần bổ sung

Ngày lập 13/11/2026. Workspace `D:\test_cam`.

Đây là kế hoạch thực hiện tiếp, chưa phải báo cáo đã chạy. Lượt soạn tài liệu chỉ đọc hiện trạng và kiểm lại mã băm tệp. Các kết quả mới phải được tạo khi Codex nhận prompt thực hiện.

## 1. Việc cần làm ngay và kết quả người dùng cần nhận

Thực hiện một lượt khảo sát nhỏ bằng video, mô hình và quyết định duyệt đã có. Chạy PFLD Phong gửi trên máy tính, nối vào công cụ so sánh hiện tại, chỉ ra lỗi mắt và lập danh sách bổ sung có lý do. Không đợi mua bo, không đợi Phong gửi đủ ảnh hoặc mã trước khi bắt đầu.

Lượt này cần trả lời:

1. Tệp PFLD đã nhận có cho điểm bám đúng vùng mắt trên các nguồn đang có không?
2. Trên cùng khung hình, cách đọc tọa độ và cách đọc ảnh mắt có những lỗi nào, đặc biệt khi quay đầu?
3. Lỗi nào cần sửa xử lý ảnh, lỗi nào cần người duyệt nhãn và lỗi nào có cơ sở để bổ sung dữ liệu?

Kết thúc bằng một trang xem video gốc, điểm và ảnh mắt đúng thời điểm; bảng kết quả có mẫu số; hàng chờ duyệt tối thiểu; đề xuất việc tiếp theo bên công cụ tạo video. Có thể hoàn tất lượt khảo sát với kết luận thiếu nhãn để chấm một phần, nhưng vẫn phải giao đầu ra kỹ thuật và danh sách thiếu cụ thể.

Trong lượt này không gửi yêu cầu sinh trả phí, không huấn luyện lại PFLD, không triển khai firmware. Chuẩn bị đề xuất sinh cho lượt sau. Đây là giới hạn của lượt khảo sát, không thay đổi các quyền đã có ở công việc khác.

## 2. Nguồn sự thật và phần thay đổi so với kế hoạch cũ

Đọc `AGENTS.md` áp dụng và các tệp dưới đây, đường dẫn tính từ `D:\test_cam\ir_eeg_poc`:

- `plans/20261112_so_sanh_hai_luong/KE_HOACH_GIAO_CODEX.md`.
- `plans/20261110_canh_bao_som/12_PHAM_VI_MAT_VA_GOC_NHIN.md` và `TASK_STATUS.csv`.
- Các kế hoạch 04, 05, 06, 07, 10 của cùng thư mục.
- `outputs/two_stream_20261112_run01/KET_QUA.md`, `experiment_contract.json`, `stage_status.json`, `CAN_PHONG_CUNG_CAP.md`, danh mục mẫu và mô hình.
- `outputs/feature_quality_05_20261112_run01/crop_review_registry.json` cùng nguồn được các báo cáo liên kết.
- `tools/synthetic_video_workbench/latest_run.txt`, README và mã hiện hành, nhất là `comparison.py`, `storage.py`, `core.py`, `web.py`, giao diện comparison và bộ kiểm.

Nếu truy cập được lịch sử chat, đọc các quyết định gần nhất trong chat **Triển khai công cụ tạo video IR**, ID `01a1c50d-cd08-7d63-806d-54983a5b7787`. Tài liệu phạm vi ngày 13/11 là nguồn đã ghi quyết định để tiếp tục nếu không có công cụ đọc chat. Không gửi tin nhắn hay điều khiển công việc bên chat đó.

Ưu tiên mắt. Gật/rũ và góc/tốc độ đầu không là đầu vào trực tiếp cảnh báo trong bản hiện tại. Đổi góc chỉ là điều kiện kiểm độ nhìn rõ và lỗi mắt. Phần thêm miệng, ngữ cảnh tư thế và dự báo là các câu hỏi tiếp theo, không mở rộng thành nhiều mô hình trong lượt này.

Trạng thái đã biết:

| Nội dung | Bằng chứng và giới hạn |
|---|---|
| Đã nhận PFLD | `D:\pfld.onnx`, 2.913.155 byte. SHA-256 `1dced238bd58395ab37b0a500338a33938ff0ec4e424752d4d86987e3b87b339`. SHA-256 là mã nhận diện nội dung tệp. |
| Kiểm cấu trúc trước đây | Đầu vào float `[batch,3,112,112]`, đầu ra `[batch,136]`, chạy được trên CPU với ảnh toàn số 0. Codex kiểm lại và lưu bằng chứng của lượt mới. |
| Ý nghĩa đầu ra | 136 số phù hợp với 68 cặp tọa độ. Chỉ kích thước này chưa chứng minh thứ tự điểm, độ chính xác hoặc khớp bản ESP. |
| Nguồn tham khảo | Phong chỉ tới `https://github.com/github-luffy/PFLD_68points_Pytorch`. Phong chưa chắc tệp tải lâu trước đây có đúng nguồn/phiên bản đó. |
| Bộ tìm mặt trên ESP | Ảnh chat có tên `human_face_detect_mnp_s8_v1.espdl`. Chưa đủ để tái hiện toàn bộ cấu hình tìm mặt của Phong. |
| Kiểm trên video | Chưa coi việc kiểm ảnh toàn số 0 là chạy thành công trên mặt thật. Chưa có phép so mới giữa PFLD và mô hình ảnh mắt. |

Kế hoạch này cập nhật yêu cầu vận hành của lượt tiếp: được chạy cấu hình tham khảo với mô hình đã nhận; trạng thái khớp hệ thống Phong vẫn chưa xác minh. Không tự tạo xác nhận của Phong để vượt ràng buộc cũ.

## 3. Giai đoạn A — Tiếp nhận, kiểm kê và lưu trạng thái đầu lượt

1. Kiểm tệp, mã băm, môi trường ONNX Runtime đang có và các đầu vào/đầu ra của mô hình. ONNX Runtime là thư viện chạy tệp mô hình ONNX. Không cài lại môi trường nếu hiện tại đã chạy được.
2. Tạo thư mục kết quả mới, đề xuất `outputs/pfld_eye_20261113_run01`. Nếu đã tồn tại, đọc trạng thái để tiếp tục an toàn hoặc dùng run02; không ghi đè kết quả cũ.
3. Lưu bản mô hình dùng cho lượt mới ở vị trí quản lý trong workspace, kèm mã băm đối chiếu với bản gốc. Giữ nguyên `D:\pfld.onnx`.
4. Đọc lượt workbench thực tế từ `latest_run.txt`. Dùng SQLite chỉ đọc hoặc bản sao lưu nhất quán. Kiểm các tác vụ sinh đang chạy và không can thiệp hàng đợi.
5. Kiểm nguồn thật, nguồn sinh, quan hệ người/clip cha/ảnh tham chiếu, nhãn đã duyệt, phạm vi xác nhận vùng cắt và các mô hình mắt có thể dùng. Con số 49 clip, 9 thiếu nhận xét và số dư 90 credit là ảnh chụp cũ, không mặc định còn đúng.
6. Tách nhãn nội dung mắt, duyệt chất lượng vùng cắt, mức O của người quan sát và KSS tự báo. Nhãn cặp mắt không tự biến thành hai nhãn độc lập cho từng mắt.

Đầu ra: `inventory.json`, `model_manifest.json`, nguồn bản chụp và `stage_status.json`. Thiếu một nguồn thì giữ lý do và tiếp tục với nguồn sẵn có.

## 4. Giai đoạn B — Chốt phép thử trước khi xem điểm mới

### Hai cấu hình chính

| Tên rõ nghĩa | Đường xử lý và vai trò |
|---|---|
| Ảnh mắt hiện có | Video → YuNet → cách cắt mắt đã có → mô hình ảnh mắt lịch sử. Giữ đúng chuẩn hóa, thứ tự mắt và phạm vi đã kiểm. |
| Tọa độ PFLD tham khảo | Cùng video và kết quả YuNet → chuẩn bị ảnh mặt tham khảo GitHub → PFLD đã nhận → tọa độ mắt → độ mở và trạng thái thiếu. Chưa xác nhận tương đương ESP của Phong. |

Hai nhánh dùng chung kết quả tìm mặt được lưu, cùng khung và thời gian nguồn. Điều này giúp kiểm hai cách xử lý phía sau YuNet. Nó không đo chênh lệch bộ tìm mặt ESP với YuNet và không loại bỏ ảnh hưởng của mô hình/cách cắt khác nhau. Ghi rõ cả lỗi tìm mặt chung.

Không gọi phép so mô hình lịch sử A/B trên 54 cặp là phép so PFLD với ảnh mắt. Nếu dùng lại 54 cặp, giữ rõ 49 mở và 5 nhắm theo báo cáo cũ, kiểm lại nguồn và không biến chúng thành tập đánh giá cuối độc lập.

### Chọn mẫu và chia nguồn

1. Chọn mẫu từ nguồn và nhãn đã có trước khi xem kết quả mới. Đầu tiên dùng 12–24 khung để kiểm ánh xạ điểm, có nguồn thật/sinh và góc nhìn khác nhau nếu tìm được. Đây là kiểm kỹ thuật, không dùng để chọn phương án thắng.
2. Sau kiểm kỹ thuật, chọn khoảng 6–12 đoạn ngắn từ clip đã có cho lượt khảo sát. Đây là giới hạn khối lượng ban đầu, không phải cỡ mẫu đủ kết luận khoa học. Ưu tiên nhiều người độc lập và các tình huống trong bảng dưới. Nếu thiếu nhóm, báo thiếu thay vì chọn đủ số bằng mẫu gần trùng.
3. Bao gồm mở, nhắm/chớp có nhãn; quay trái/phải; nhìn xuống nếu còn thấy mắt; một mắt khuất/mất mặt; trở lại sau mất quan sát. Chọn các nhóm từ bằng chứng hiện có, không dùng nội dung prompt sinh làm nhãn thật.
4. Lưu mã nguồn, người/nhóm liên thông, điểm bắt đầu/kết thúc, lý do chọn, phạm vi nhãn, mã khung và thời gian thực từ video trong `sample_manifest.csv` trước chạy chấm.
5. Hai ca đã duyệt vùng cắt chỉ được kế thừa đúng clip, mô hình/cách cắt và sáu khung mẫu đã xác nhận. Thêm PFLD hoặc thay cách cắt là đầu vào mới, không kế thừa xác nhận vùng cắt cũ.
6. Mọi đoạn/biến thể cùng người hoặc cùng nguồn liên thông nằm cùng nhóm. Không chọn ngưỡng trên khung của cùng đoạn rồi gọi khung còn lại là đánh giá độc lập. Các nguồn đã dùng thiết kế từ trước giữ nhãn khảo sát phát triển.

Lưu thiết kế trong `experiment_contract.json` có phiên bản mới. Giữ nguyên hợp đồng đông cứng của lượt ngày 12/11; không sửa lịch sử để khớp kết quả mới.

## 5. Giai đoạn C — Chuẩn bị ảnh và kiểm tọa độ trên ảnh thật

Đọc mã nguồn tham khảo, lưu commit nếu xác định được, ngày lấy và mã băm các tệp dùng làm căn cứ. Không chỉ dùng tên repo để khẳng định tệp ONNX là đúng mô hình trong repo.

Nguồn bước đầu: [camera.py](https://github.com/github-luffy/PFLD_68points_Pytorch/blob/master/camera.py). Tại lần đọc 13/11, mã mẫu mở rộng hộp mặt thành vuông theo hệ số 1,1, đệm đen khi vượt biên, thu về 112×112, đổi BGR sang RGB, chia 256 và sắp chiều NCHW. NCHW là thứ tự số ảnh, kênh màu, chiều cao, chiều rộng. Mẫu repo dùng bộ tìm mặt khác, nên phải chuyển đúng định nghĩa hộp YuNet sang cách cắt tham khảo. Đây là giả định triển khai cần kiểm bằng ảnh thật.

Các việc bắt buộc:

- Ghi chính xác quy tắc làm tròn, biên hộp, hệ số nới, kiểu thu ảnh, màu, phép chia và phép đổi điểm về ảnh gốc. Không tự đổi /256 thành /255 mà không tạo phiên bản và lý do.
- Giữ ảnh mặt đầu vào, hộp mặt, vùng đệm, điểm thô và điểm trên ảnh nguồn để truy ngược. Kiểm mặt sát biên, ảnh lật và ảnh có kích thước khác nhau.
- Vẽ điểm kèm số thứ tự trên ảnh gốc ở các mẫu kỹ thuật. Đối chiếu sơ đồ điểm trong mã/tài liệu với hình thật. Chưa rõ trái/phải giải phẫu thì dùng tên nhóm chỉ số hoặc vị trí trên ảnh và ghi chưa xác minh, không đoán từ tên biến.
- Chỉ diễn giải nhóm điểm mắt khi có căn cứ thứ tự. Nếu cần giả định theo sơ đồ 68 điểm trong nguồn tham khảo, ghi rõ đó là giả định và bằng chứng hình ảnh hỗ trợ, tách khỏi xác nhận của Phong. Nếu điểm không bám cấu trúc mắt, dừng riêng phép tính mắt, xuất hình lỗi và tiếp tục kiểm nhánh ảnh.
- Đầu ra có 68 điểm hoặc nằm trong ảnh không chứng minh mắt nhìn được. PFLD có thể trả tọa độ khi mắt bị khuất. Không tự tạo điểm tin cậy nếu mô hình không có đầu ra đó.
- Không tìm cấu hình cho điểm chấm đẹp nhất trên nhóm sẽ báo đánh giá. Nếu ảnh cho thấy chuẩn bị ảnh có vấn đề, sửa trong nhóm kỹ thuật/phát triển, ghi thử nghiệm và khóa phiên bản mới trước chấm.

Đầu ra: bộ xử lý có thể chạy lại, `preprocessing_contract.json`, các ảnh đối chiếu và `technical_check.json` với phần đã xác minh, giả định và chưa biết.

## 6. Giai đoạn D — Cho phép cấu hình tham khảo trong công cụ hiện có

Mã được đọc khi soạn kế hoạch có ràng buộc trong `Comparison.extraction` tại `comparison.py`: kết quả tọa độ trạng thái ok phải có `phong_equivalence_evidence`. Codex kiểm lại mã hiện hành rồi chỉnh theo ý nghĩa dữ liệu, không điền chuỗi giả để vượt kiểm.

Yêu cầu hành vi:

1. Phân biệt tệp mô hình đã nhận, cấu hình tham khảo, cấu hình đã kiểm kỹ thuật trên máy tính và cấu hình đã đối chiếu với Phong. Tên trường cụ thể do Codex chọn phù hợp cấu trúc sẵn có.
2. Cho phép lưu điểm thô và xem kết quả tham khảo mà chưa có xác nhận ESP. Phép tính cần sơ đồ điểm chỉ được mở khi sơ đồ có căn cứ được lưu. Thống kê chất lượng cần nhãn và phạm vi thích hợp. Đối chiếu ESP mới cần bằng chứng của Phong.
3. Mỗi cấu hình có phiên bản, mã băm mô hình và chuẩn bị ảnh, nguồn sơ đồ điểm, trạng thái tương đương và phạm vi sử dụng. Không coi trạng thái thiếu tương đương ESP là lỗi trích điểm, cũng không coi trích được điểm là đã đủ học.
4. Giữ các kiểm thực chất về hình dạng tọa độ, số hữu hạn, phép đổi về ảnh nguồn, đồng bộ khung và tuổi kết quả. Lỗi/mất mặt vẫn có hàng trong danh mục chung.
5. Giữ dữ liệu cũ và lịch sử duyệt. Xác nhận đầu vào gắn với đúng dấu vân tay kết quả trích; đổi nội dung phải xét lại phạm vi xác nhận. Kết quả tham khảo không tự được xuất thành tập học đã duyệt.
6. Mở rộng trang comparison hiện có. Người dùng xem video gốc trước; bật điểm và dự đoán sau. Nếu đã xem gợi ý máy, giữ dấu vết đó trong nhãn. Cho lưu nháp/nhận xét khi chưa xác định mốc thời gian.
7. Hiển thị rõ nguyên nhân thiếu: chưa có nhãn, chưa rõ điểm, không nhìn được mắt, lỗi trích hoặc chưa đối chiếu ESP. Không dùng một thông báo “chờ Phong” chung cho mọi trường hợp.

Thử trên bản sao dữ liệu trước. Chỉ áp dụng phần thêm đã kiểm vào lượt đang dùng bằng giao dịch và có sao lưu. Không ghi đè sửa đổi phát sinh từ người dùng hay chat khác trong lúc làm, không khởi động lại dịch vụ sinh nếu không cần.

## 7. Giai đoạn E — Chạy, chấm phần đủ nhãn và giải thích lỗi

### Từ tọa độ thành thông tin mắt

Nếu xác minh được sáu điểm quanh mỗi mắt, có thể dùng EAR, tức tỷ số khoảng cách dọc mí so với bề ngang mắt, làm phép đo ban đầu. Lưu công thức, thứ tự điểm và điều kiện mẫu số khác 0. EAR nhỏ không tự động là nhắm và EAR không phải xác suất.

Ưu tiên quy tắc đã có nguồn và đã kiểm trong dự án nếu phù hợp. Nếu cần chọn ngưỡng mới, chỉ chọn trên phần phát triển có nhãn, ghi danh sách cấu hình và ngân sách thử trước. Không tự dùng ngưỡng phổ biến trên mạng như chân lý. Nếu thiếu nhóm nhãn độc lập để chọn rồi kiểm ngưỡng, vẫn giao chuỗi EAR và bảng chất lượng điểm, ghi chưa đủ để so chính xác phân loại ngoài phần phát triển.

Luồng ảnh giữ cấu hình lịch sử trước. Kiểm nhóm người từng dùng học/chọn mô hình có trùng phần chấm không. Mẫu trùng vẫn có thể dùng kiểm kỹ thuật nhưng không tính như kết quả ngoài phần học. Hai nhánh không bị ép dùng cùng giá trị ngưỡng vì thang đầu ra khác nhau.

### Nhịp ảnh và khoảng thiếu

- Để kiểm sự kiện ngắn, ưu tiên giải mã đầy đủ khung trong các đoạn ngắn đã chọn. Nếu giảm nhịp do tài nguyên, dùng cùng nhịp cho hai nhánh, ghi phần có thể bỏ lỡ; không kết luận thời lượng chớp từ ba ảnh mẫu rời rạc.
- Dùng thời gian nguồn và mã khung thực tế. Lưu thời điểm khung được suy luận nếu dùng lại đầu ra. Không âm thầm giữ điểm cũ như điểm mới.
- Mở/nhắm/chưa biết và độ nhìn rõ là các trường riêng. Khi mất quan sát, không cộng nối hai đoạn thành một lần nhắm liên tục. Nếu nhãn chỉ ở mức cặp mắt, chấm đúng mức cặp và nêu cách gộp đã khóa.
- Một mắt khuất không tự xác nhận mắt đó nhắm. Đánh giá mắt còn lại chỉ trong phạm vi đầu ra và nhãn hỗ trợ. Không ép mô hình cặp mắt thành mô hình từng mắt.

### Báo cáo

1. Bảng theo từng nguồn thật/sinh, người/nhóm và tình huống. Nêu số người, clip, đoạn và khung riêng, không coi các khung liên tiếp là mẫu độc lập.
2. Với nhãn đủ: số nhắm nhận đúng/tổng nhắm, số mở gọi nhầm nhắm/tổng mở; đồng thời số thiếu/chưa biết trong từng lớp và trên toàn nhóm. Báo bảng chỉ trên vùng nhìn rõ như phân tích bổ sung, giữ độ phủ toàn nguồn để thấy đánh đổi từ chối đánh giá.
3. Với sự kiện có nhãn đủ: cách ghép sự kiện đã khóa, sai số đầu/cuối và giới hạn thời gian. Chỉ báo nhầm mỗi giờ khi vùng âm tính đã được duyệt đủ. Nếu chưa đủ, giao hàng chờ nhãn và không bịa mẫu số.
4. Thời gian xử lý trên máy tính: cấu hình máy, thư viện, nhịp ảnh, thời gian làm nóng, số mẫu; báo từng bước, tổng, trung vị và p95 nếu đo được. Trung vị là giá trị giữa, p95 là mức 95% lần đo không chậm hơn. Không gọi đó là tốc độ ESP. Khi dùng chung kết quả tìm mặt, ghi rõ cách tính thời gian tìm mặt vào từng hệ thống giả định.
5. Mỗi lỗi có đường dẫn mở đúng đoạn/khung, nhãn nguồn, ảnh cắt, điểm, trạng thái và nguyên nhân có bằng chứng. Phân loại chưa biết nguyên nhân khi chưa đủ căn cứ.

Nếu nghi ngờ khác biệt đến từ vùng cắt, chỉ thêm đối chứng ảnh mắt cắt theo PFLD khi nó trả lời lỗi cụ thể. Giữ mô hình ảnh cố định để kiểm độ nhạy vùng cắt, ghi đây chưa phải đánh giá một mô hình đã được học phù hợp với cách cắt mới. Không mở rộng tự động thành nhiều lượt học.

## 8. Giai đoạn F — Nối kết quả với kế hoạch tạo video

Lập bảng quyết định cho mỗi nhóm lỗi:

| Bằng chứng | Việc tiếp theo |
|---|---|
| Chuẩn bị ảnh/đổi tọa độ/cắt sai | Sửa phần xử lý, chạy lại cùng mẫu và lưu phiên bản; chưa cần sinh mới. |
| Nhãn mắt hoặc mốc còn thiếu | Tạo hàng chờ người duyệt trên video có sẵn; ghi đúng phạm vi cần xác nhận. |
| Mắt bị khuất thật | Kiểm cơ chế chưa biết/mất quan sát, độ phủ và việc ngắt thời lượng. |
| Đầu vào hợp lệ, nhãn rõ, mô hình sai | Ghi lỗi đo được và kiểm nguồn hiện có trước khi đề xuất dữ liệu bổ sung. |
| Tình huống quan trọng chưa có mẫu | Ghi thiếu độ phủ, chưa gọi đó là lỗi mô hình đã đo. |

Đề xuất tối đa ba nhóm bổ sung ưu tiên cho đợt kế tiếp. Mỗi nhóm có ví dụ lỗi hoặc khoảng trống, nguồn có thể tái dùng, lý do chọn dữ liệu thật/sinh/biến đổi cục bộ, cặp đối chứng, nội dung cần duyệt, quy mô nhỏ đề xuất và điều kiện dừng. Ví dụ mở và nhắm ở cùng góc còn nhìn rõ, cộng mẫu khuất để kiểm từ chối đánh giá.

Không sửa clip chỉ vì trông “diễn”. Nêu rõ nếu nhịp mí, nhịp chuyển động, độ nhìn rõ hay thứ tự sự kiện làm sai tác vụ cụ thể. Không sinh gật/rũ theo các nhóm đã bỏ. Chi phí nếu chưa có số hiện hành thì ghi chưa xác minh.

Phép thử học thật so với thật+sinh là bước sau. Chỉ đề nghị chạy khi đã có nhãn phù hợp, chia nhóm nguồn, mô hình nền và tập người thật giữ ngoài phần học. Lượt này chuẩn bị điều kiện và danh mục đầu vào, không cần huấn luyện mới để hoàn thành khảo sát.

## 9. Kiểm tra trước khi bàn giao

Chỉ bổ sung kiểm hồi quy cho hành vi thực sự thay đổi:

- Cấu hình tham khảo lưu/chạy được nhưng không tự được coi là khớp Phong hoặc đủ học; cấu hình đã xác minh vẫn cần bằng chứng thực.
- Chuẩn bị ảnh và đổi điểm đúng trên ảnh có kích thước biết trước, sát biên/đệm/lật; kiểm ít nhất một đối chiếu tính tay độc lập, không chỉ kiểm bằng chính hàm đang thử.
- Hai nhánh khớp mã khung/thời gian, giữ hàng lỗi, không dùng nhãn sai phạm vi hoặc xác nhận vùng cắt của phiên bản khác.
- Mất quan sát không nối thành nhắm dài; mô hình không có điểm tin cậy thì không xuất điểm giả.
- Dữ liệu cũ, lịch sử, nháp, xung đột lưu và đường xuất vẫn hoạt động khi thay cấu trúc liên quan. Chạy bộ kiểm hiện có phù hợp và kiểm rộng hơn khi thay đổi dùng chung đòi hỏi.
- Kiểm giao diện bằng dữ liệu thử tách biệt, xem ảnh/video giải mã được, đúng thời điểm, lưu thật rồi tải lại. Không ghi quyết định người thật bằng tài khoản máy vào dữ liệu nghiên cứu.

Không gọi dịch vụ trả phí để kiểm phần mềm. Kiểm kỹ thuật tự động và nhận xét của Codex phải được ghi là nguồn máy, không thay thế xác nhận nội dung của người dùng.

## 10. Cập nhật tiến độ và gói bàn giao

Các đầu ra đề xuất trong thư mục kết quả mới, có thể tái sử dụng định dạng hiện có:

- `KET_QUA.md`, `XEM_KET_QUA.html`, `HUONG_DAN_CHAY.md`.
- Kiểm kê, danh mục mô hình, hợp đồng chuẩn bị ảnh, quy định phép so và mẫu đã khóa.
- Kết quả từng khung, thống kê, bảng lỗi có liên kết, ảnh đối chiếu, danh sách nhãn còn thiếu.
- `DE_XUAT_BO_SUNG_DU_LIEU.md`, `CAN_PHONG_DOI_CHIEU.md`, `stage_status.json`, kết quả kiểm và bản sao lưu cần thiết.

Trang báo cáo ưu tiên người mới học: đã làm được gì, xem kết quả ở đâu, phần nào cần duyệt và việc nên làm tiếp. Giải thích thuật ngữ khi dùng.

Cập nhật `TASK_STATUS.csv` và phần hiện trạng kế hoạch 04/05/06/10, đồng bộ phạm vi 12 và cách dựng `XEM_KE_HOACH.html`. Đánh dấu PFLD đã nhận, đang/đã chạy cấu hình tham khảo theo bằng chứng. Giữ số đo cũ với nhãn lịch sử. Trong báo cáo ngày 12/11, chỉ thêm chú thích có ngày và liên kết lượt mới nếu cần; không sửa kết quả hoặc hợp đồng cũ.

Cập nhật tài liệu `CAN_PHONG_CUNG_CAP.md` bằng ghi chú tiếp nhận có ngày hoặc trỏ tới bảng mới. Phân biệt:

| Trạng thái | Nội dung |
|---|---|
| Đã có để bắt đầu | Tệp ONNX, repo tham khảo, video và công cụ hiện có. |
| Chờ để đối chiếu hệ thống Phong | Chuẩn bị ảnh thực tế, sơ đồ điểm, ảnh gốc và đầu ra cùng khung, cấu hình tìm mặt và bản mô hình trên ESP. Không chặn lượt tham khảo. |
| Chờ để đo thiết bị | Bo/camera, thư viện và log thực tế. Người dùng không cần mua bo để hoàn tất lượt này. |
| Cần người duyệt/nguồn thật | Nhãn mắt theo đoạn, độ nhìn rõ và người độc lập nếu còn thiếu. Đây không phải mọi thứ đều cần Phong. |

## 11. Điều kiện hoàn tất lượt thực hiện

- Có bằng chứng chạy PFLD trên ảnh mặt từ nguồn đang có, hoặc hồ sơ lỗi tái hiện được nếu tệp không hoạt động với cấu hình tham khảo. Không dừng ở kiểm cấu trúc mô hình.
- Có danh mục chung và đầu ra hai nhánh ở phạm vi thực hiện được; các phần không chấm được có lý do gắn với nhãn/cấu hình cụ thể.
- Người dùng xem được ảnh nguồn, điểm và ảnh mắt đúng thời điểm, biết đâu là giả định và đâu đã xác minh.
- Có kết quả đo chỉ trên phạm vi đủ căn cứ, hàng chờ duyệt tối thiểu và đề xuất dữ liệu tiếp theo.
- Có kiểm phần mềm tương ứng, lịch sử dữ liệu được bảo toàn và tiến độ không còn ghi thiếu tệp PFLD đã nhận.
- Báo riêng phần hoàn tất, phần cần người dùng duyệt và phần chờ Phong. Không chốt phương án thắng toàn hệ thống hoặc lợi ích cảnh báo O2 khi chưa có bằng chứng.

Nếu gặp thiếu đầu vào, hoàn tất các phần độc lập còn lại. Nếu ràng buộc cũ đang chặn cấu hình tham khảo đã được phép, sửa đúng phạm vi và kiểm lại. Không biến toàn bộ lượt làm thành chờ Phong.


## 12. Tiến độ thực hiện ngày 13/11/2026

Đã hoàn tất phần triển khai A–F theo phạm vi khảo sát với dữ liệu sẵn có. Xem [báo cáo và giới hạn](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/pfld_eye_20261113_run01/stage_status.csv) và [trang đối chiếu](../../outputs/pfld_eye_20261113_run01/XEM_KET_QUA.html). PFLD đã nhận và chạy tham khảo trên máy tính. Phần cần duyệt nhãn, ngưỡng chưa có căn cứ và đối chiếu ESP được ghi rõ. Kết quả kiểm phần mềm và giao diện được lưu cùng lượt, có sao lưu trước áp dụng.
