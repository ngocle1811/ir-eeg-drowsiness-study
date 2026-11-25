# Hoàn thiện phần mắt có thể làm ngay, chốt kết quả để nhìn lại dự án

Ngày soạn 15/11/2026. Đây là kế hoạch thực hiện tiếp, chưa phải kết quả của các bước dưới đây.

## 1. Mục tiêu và điểm dừng

Hoàn thiện một bản thử trên máy tính có thể chạy lại từ ảnh/video đến vùng mắt, điểm dự đoán mở/nhắm và trạng thái thiếu quan sát. Đo đúng phần đủ nhãn, kết luận phần nào dùng tiếp được và phần nào cần dữ liệu mới. Ưu tiên lợi ích cho nhận trạng thái mắt và chuỗi thời gian, theo yêu cầu mới nhất của người dùng.

Lỗi điểm vàng không bám mí là một hạng mục trong công việc này. Giữ kết luận rõ về nó, chỉ sửa tiếp khi có lỗi kỹ thuật xác định hoặc bằng chứng cho thấy sửa điểm sẽ giúp đầu ra cần dùng. Không ép điểm khép theo dự đoán nhắm, không coi cắt đúng khóe là đã sửa đường mí.

Lượt thực hiện kết thúc khi có chương trình chạy lại, kết quả trên nguồn đã chọn, báo cáo so sánh và danh sách đầu vào còn thiếu cụ thể. Hoàn tất lượt này không đồng nghĩa hệ thống đã đạt yêu cầu vận hành.

## 2. Đọc có chọn lọc và dùng lại kết quả

Làm tại `D:\test_cam`, đọc `AGENTS.md` và hướng dẫn áp dụng. Dùng Python hiện có tại `ir_eeg_poc\.venv\Scripts\python.exe`. Chỉ đọc sâu mã/tệp liên quan khi cần giải quyết việc cụ thể. Không đọc lại toàn bộ lịch sử chat, không chạy lại các phép thử đã có kết quả hợp lệ.

Thứ tự nguồn cần đọc, các đường dưới đây tính từ `D:\test_cam\ir_eeg_poc`.

1. `outputs/project_status_20261115_run01/TONG_QUAN_VA_CHOT_GIAI_DOAN.md` để nắm trạng thái, rồi `camera_smoke.json` để biết bốn ảnh camera đã chạy.
2. `outputs/face_eye_recovery_20261115_run01/decision.json`, `protocol.json`, `reader_selections.json`, `reader_runs.json`, `verification.json`. Đây là nguồn cấu hình và kết quả gần nhất.
3. `outputs/eye_crop_localizer_20261115_run01/samples.json`, `onnx_export.json` và `eye_crop_ensemble.onnx` khi cần tọa độ hoặc nạp bộ cắt.
4. `outputs/synthetic_eye_addition_20261115_run01/weak_synthetic_samples.json`, cùng dữ liệu/chuẩn hóa liên quan nếu thực hiện phép học bổ sung.
5. `outputs/eye_detail_ab_20261109_run01/samples.json`, `approved_review_export.json`; `outputs/real_data_03_20261111_run02/review_export.json`, `review_receipt.json`, `quality_review.json` để kiểm nhãn thật đã nhận.
6. `plans/20261110_canh_bao_som/11_HOP_DONG_NHAN_VA_DANH_GIA.md` và `12_PHAM_VI_MAT_VA_GOC_NHIN.md` để giữ đúng ý nghĩa nhãn và xử lý mất quan sát.

Mã có thể tái sử dụng nằm trong `tools/face_eye_recovery_20261115.py`, `eye_crop_localizer_20261115.py`, `project_closeout_20261115.py` và các công cụ thời gian/duyệt hiện có. Đọc báo cáo PFLD/ELG/Dlib cũ khi cần trả lời câu hỏi về điểm mí, không chạy lại các mô hình đó hàng loạt.

Các kết quả phải giữ đúng nghĩa:

- YuNet ngưỡng 0,85 đã được chọn trên nhóm phát triển. Bộ cắt có đầu vào ở 159/159 ảnh tọa độ, sai số bốn khóe trung bình khoảng 0,823 điểm ảnh. Đây chưa phải sai số đường mí.
- 86/87 ảnh thật có nhãn trạng thái đã có vùng cắt. Còn thiếu khung 6-3/0.
- Bản cơ bản đạt 2/3 nhắm và 1/27 mở báo nhầm ở nhóm 3,8,10,14. Bản biến đổi ảnh khó đạt 3/3 nhưng chưa được quy tắc chọn cấu hình chọn cho nhóm đó.
- Bản ảnh khó tăng báo nhầm ở người 11. Không chọn mô hình khác nhau theo người chỉ để lấy kết quả tốt.
- 321 cặp ảnh sinh là nhãn do trợ lý quan sát. Nhãn được người dùng chấp nhận ở mức sự kiện/đoạn có phạm vi khác nhãn từng khung và tọa độ mí.
- Bốn ảnh camera đã chạy được, chưa có nhãn để chấm. Bản quay màn hình không đủ để đo chớp ngắn.

## 3. Thực hiện theo thứ tự

### A. Khóa phạm vi và tìm dữ liệu còn dùng được

Tạo thư mục kết quả mới `outputs/eye_closeout_<ngay>_runNN`, giữ kết quả cũ. Lưu cấu hình và danh mục nguồn trước khi xem dự đoán mới.

Kiểm nguồn nhãn đã bàn giao, ưu tiên bốn sự kiện mắt của người 7 và 9, 114 ảnh kế thừa nhãn sự kiện của người 4, các ca mở/báo nhầm và các đoạn đổi góc/khuất đã có. Không mặc định những nguồn này đều chưa được dùng học. Đối chiếu người, phiên, khung, thời gian, nhóm nguồn và phạm vi nhãn với dữ liệu của cả bộ cắt và bộ đọc.

Xuất một bảng ngắn gồm nguồn, nhãn gì, ai/máy xác nhận, đã dùng học/chọn/chấm ở đâu, dùng được cho phép đo nào. Tách dữ liệu chưa từng dùng, dữ liệu chẩn đoán đã xem và phần chưa rõ. Giữ người 1 theo quy định dự trữ hiện hành, không tự mở để cải thiện điểm.

Chọn tối đa 12 đoạn ngắn, tổng khoảng 3 phút cho lượt đầu, từ nguồn sẵn có. Ưu tiên mở–nhắm–mở có sự kiện đã xác nhận, mở dễ báo nhầm, đổi góc và mất quan sát–trở lại. Không bắt người dùng duyệt lại toàn bộ chín đoạn cũ. Chọn theo nhãn và khoảng trống tình huống trước khi xem đầu ra mới. Thiếu một loại thì ghi thiếu, không tự tạo nhãn để đủ bảng.

**Đi tiếp** khi đã có danh mục và quy định cách chấm. Thiếu nhãn vẫn chạy phần kỹ thuật B–C, giữ các số đo độ đúng chưa có căn cứ là chưa đánh giá được.

### B. Chốt bản chạy chung và kết luận riêng về điểm mí

Đóng gói một lệnh chạy ảnh hoặc video bằng mã hiện có. Chuỗi chuẩn gồm YuNet 0,85 → EyeCropNet đã lưu → hai ảnh mắt → bộ đọc. Dùng nguyên chuẩn hóa lưu cùng trọng số. Mỗi đầu ra ghi phiên bản, mã khung, thời gian nguồn, hộp cắt, điểm mô hình và lý do thiếu.

Giữ hai ứng viên bộ đọc đã lưu là `matched_baseline` và `hard_50pct`. Dùng ba lần khởi tạo 11, 29, 47 và trung bình như thí nghiệm cũ. Chọn bộ trọng số phù hợp với phép chia người trước khi chấm, ghi rõ một mô hình cố định được dùng cho một tập nguồn. Bộ nạp phải kiểm và lưu danh sách người học của trọng số. Không đưa ảnh thuộc người đã học vào bảng độc lập, không trộn kết quả các bộ trọng số thành thành tích của một mô hình duy nhất. Ngưỡng trạng thái giữ 0,5 trong lượt này.

Đối với điểm mí, thực hiện một kiểm kê gọn từ dữ liệu tọa độ và nhãn trạng thái đã có:

- Đếm những ảnh có cả tọa độ mí thật và nhãn nhắm/mở đúng khung, theo người. Nhãn tọa độ riêng không tự tạo nhãn trạng thái độc lập.
- Dùng số đo/ảnh chồng điểm đã lưu để kết luận lỗi còn ở đâu. Có thể đo lại phần giao nhãn mới tìm thấy, không chấm lại toàn bộ mô hình.
- Nếu phát hiện lỗi xử lý ảnh/đổi tọa độ xác định được, sửa và kiểm hồi quy đúng lỗi đó. Nếu thiếu nhãn hoặc chưa có bằng chứng điểm mí tốt hơn sẽ giúp nhánh đang dùng, kết luận “chưa giải quyết đường mí; hiện dùng bộ đọc ảnh” và dừng nhánh này trong lượt.

Giao diện phân biệt khóe mắt với đường mí, điểm dự đoán với nhãn chuẩn. Không vẽ một đường mí khép giả dựa trên kết quả bộ đọc. Lượt này không mở thêm huấn luyện ELG/PFLD hoặc tìm mô hình mới chỉ để hoàn thiện hình vẽ.

### C. Chạy video, đo lỗi và xử lý mất quan sát

Giải mã đầy đủ khung của các đoạn đã khóa, dùng thời gian nguồn thực tế. Hai ứng viên dùng chung khung và vùng cắt. Tái sử dụng dữ liệu đã giải mã khi mã nhận dạng tệp và cấu hình khớp.

Xuất đầu ra thô trước. Phân biệt “trích được vùng mắt” với “mắt thực sự nhìn rõ”. Điều kiện hình học hợp lệ chưa chứng minh khe mắt không bị kính/che/mờ. Dùng cờ chất lượng đã có căn cứ, giữ phần chưa xác minh riêng. Không đặt ngưỡng từ chối sau khi xem lỗi để làm đẹp độ chính xác. Mô hình hiện đọc cặp mắt, không suy thêm kết quả từng mắt.

Mất mặt, nhiều mặt, vùng cắt lỗi, thời gian ngắt hoặc chất lượng không đủ theo quy tắc đã khóa phải được giữ là chưa biết. Ngắt đoạn nhắm khi mất quan sát. Không giữ điểm cũ như dự đoán khung mới, không nối hai đoạn qua khoảng thiếu. Quy định khoảng ngắt thời gian từ nhịp nguồn và lưu trước khi tính sự kiện. Đầu ra trực tuyến chỉ dùng khung hiện tại và quá khứ.

Đo trên đúng phạm vi có nhãn:

- Theo khung/cặp mắt khi có nhãn mức đó, báo nhắm đúng/tổng nhắm, mở báo nhầm/tổng mở, số thiếu theo từng lớp. Không gán mọi khung trong sự kiện là nhãn tay độc lập.
- Theo sự kiện khi nhãn cho phép, báo sự kiện bắt/bỏ sót, chênh lệch mốc đầu/cuối và độ bất định của nhãn. Ghi quy tắc ghép dự đoán–sự kiện trước khi chấm. Chưa đủ nhãn mốc thì chỉ báo quan sát có giới hạn.
- Theo thời gian, báo phần có dự đoán, phần chưa biết và lý do. Báo nhầm mỗi giờ chỉ trên khoảng đã có nhãn âm tính đủ, không lấy toàn video chưa duyệt làm mẫu số.
- Theo từng người/nguồn và kính/góc nếu có bằng chứng. Ảnh liên tiếp không được coi là các người hoặc sự kiện độc lập.

Chạy ca kỹ thuật mất ảnh rồi có lại để kiểm không nối sai sự kiện. Dữ liệu giả lập lỗi phần mềm giữ riêng với kết quả video thật. Sửa lỗi tích hợp xác định được và kiểm lại phần chịu ảnh hưởng. Chưa có nhãn chọn bộ lọc thời gian thì giữ đầu ra thô, không thêm nhiều kiểu làm mượt để thử lấy điểm đẹp.

Xuất video ngắn hoặc trang đối chiếu xem cùng thời điểm ảnh nguồn, vùng cắt, dự đoán và nhãn nếu có. Với camera hiện có, tận dụng bốn ảnh đã chạy; chỉ chạy phần bổ sung có câu hỏi cụ thể. Bản quay màn hình phục vụ kiểm kỹ thuật, không dùng để suy thời lượng chớp thật.

### D. Một phép học bổ sung nhỏ nếu dữ liệu chứng minh đáng làm

Đây là bước có điều kiện. B–C vẫn phải hoàn tất nếu bước này không đủ căn cứ.

Chỉ thực hiện khi A tìm thấy nhãn thật đã bàn giao phù hợp, chưa được khai thác trong lượt học gần nhất, và có cách chia người giữ riêng được. Ưu tiên kiểm 114 ảnh kế thừa sự kiện người 4 và sự kiện người 7/9, không mặc định có thể đưa tất cả vào học.

Câu hỏi duy nhất là “thêm phần nhãn thật này có giúp bộ đọc với bộ cắt hiện tại không?”. So bản cơ bản với bản cơ bản + dữ liệu bổ sung. Giữ kiến trúc, ngưỡng, cách chuẩn hóa và quy trình học cố định, tái học cả hai bên khi cần để phép so công bằng. Cân bằng người/sự kiện để một đoạn nhiều ảnh không lấn át. Giữ nhãn kế thừa sự kiện riêng với nhãn từng ảnh.

Giới hạn một phép so hai cấu hình, tối đa hai cách chia người và ba lần khởi tạo tương ứng, tức tối đa 12 lượt học nhỏ. Chốt cách lấy mẫu và trọng số nguồn trước khi chạy. Giữ toàn bộ nguồn sinh liên quan người 2/4/6 cùng phía học, loại mọi nguồn trùng nhóm chấm. Báo rõ ảnh hưởng việc người đó từng tham gia bộ cắt. Nếu không thể chia hợp lệ thì bỏ phép học, ghi lý do và hoàn thành các phần khác.

Tái sử dụng nhóm chẩn đoán cũ phải ghi đúng là chẩn đoán. Không đổi tên thành bộ kiểm cuối. Không mở lượt điều chỉnh thứ hai dựa trên điểm nhóm chấm. Khi có nhóm chọn đủ hợp lệ, ứng viên chỉ được chọn nếu tăng số nhắm đúng mà không tăng số mở báo nhầm và không giảm độ phủ trên nhóm đó. Đây là quy tắc so trong lượt, không phải tiêu chuẩn an toàn vận hành. Nếu nhóm chọn quá ít hoặc kết quả đánh đổi, giữ bản cơ bản làm mốc và bàn giao cả kết quả âm tính.

### E. Đóng gói và chốt phần còn thiếu

Đo thời gian của chuỗi thực tế trên máy tính, tách giải mã/tìm mặt/định vị/cắt/bộ đọc/xử lý thời gian, có thời gian tổng, số mẫu, cấu hình máy và bộ nhớ đo được. Trung vị là mức giữa các lần đo; p95 là mức mà 95% lần đo không chậm hơn. Không cộng các số đo từ các thí nghiệm khác máy/cách chạy hoặc suy thành tốc độ ESP.

Chỉ kiểm tra phần mềm phù hợp với thay đổi. Tận dụng kết quả xuất ONNX đã xác minh, không bắt buộc xuất lại mọi mô hình hoặc xây lại ứng dụng duyệt. Cần lệnh nạp trọng số và chạy lại thực sự, kèm đối chiếu đầu ra trên mẫu cố định.

Rà điều kiện của nhiệm vụ 06–07 bằng nhãn đã bàn giao. Nêu được nguồn nào đủ để thử chuỗi thời gian, nguồn nào thiếu quá khứ/tương lai/nhãn O2 hoặc người giữ riêng. Lượt này bàn giao khả năng tiếp tục và đầu vào cụ thể; chưa mở học cảnh báo O2, KSS, EEG hoặc firmware. Nhiệm vụ hiện tại tập trung kết thúc phần mắt có thể làm ngay.

## 4. Giới hạn công việc và cách dùng tài nguyên

- Không sinh/mua video mới, gọi dịch vụ trả phí, tải dữ liệu cá nhân ra ngoài hoặc triển khai lên bo trong lượt này.
- Không đổi nhãn hoặc lịch sử duyệt cũ, không biến nhận xét máy thành xác nhận người. Chỉ dùng nguồn đã bàn giao, không tự đọc dữ liệu người chấm chưa cho dùng.
- Không huấn luyện lớn, tìm thêm kiến trúc, quét nhiều tham số hoặc thử lại hướng PFLD/ELG/Dlib đã có kết luận nếu chưa có bằng chứng mới.
- Việc thông thường, sửa lỗi rõ và thử nhỏ trong phạm vi này được thực hiện đến cùng. Gặp thiếu đầu vào thì làm phần độc lập còn lại, không dừng cả lượt để hỏi xác nhận.
- Tổng hợp hàng cần duyệt tối thiểu theo tác động đến quyết định, ưu tiên tối đa 6 đoạn. Ghi rõ đây là hàng ưu tiên, không xóa hoặc giấu phần thiếu còn lại. Không yêu cầu người dùng duyệt thêm trong khi các việc tự làm được còn dang dở.
- Tra cứu thêm chỉ khi có vấn đề cụ thể chưa được hồ sơ hiện có giải đáp. Cập nhật tiến độ ngắn khi có phát hiện/đổi hướng quan trọng. Tránh nhắc lại toàn bộ lịch sử hoặc tạo thêm tài liệu trùng nhau.

## 5. Bàn giao và điều kiện hoàn tất

Một trang `XEM_KET_QUA.html` và báo cáo ngắn `KET_LUAN.md` trả lời ngay bốn câu hỏi: bộ cắt có dùng tiếp được không; bộ đọc chọn được chưa; video/mất quan sát đã kiểm đến đâu; lỗi điểm mí còn gì và có đáng đầu tư tiếp lúc này không.

Kèm các tệp tối thiểu, có thể dùng định dạng sẵn có:

- `protocol.json`, `model_manifest.json`, danh mục nguồn/nhãn và phép chia người.
- Kết quả theo khung/sự kiện, bảng so sánh theo người và các ca lỗi có ảnh/video.
- Lệnh chạy lại, trọng số tham chiếu bằng đường dẫn và mã nhận dạng tệp, thông số chuẩn hóa.
- Số đo tốc độ, kết quả kiểm phần mềm tương ứng và `decision.json` nêu giữ/thay/chưa đủ căn cứ.
- `CAN_BO_SUNG.md` chỉ liệt kê dữ liệu/nhãn/thông tin camera thật sự còn thiếu và câu hỏi mỗi mục sẽ giải đáp.

Cập nhật nhiệm vụ 04/05/06/10 trong kế hoạch tổng theo bằng chứng mới, có bản sao trước sửa. Không đánh dấu hoàn tất toàn dự án hoặc hiệu quả cảnh báo chỉ vì kiểm phần mềm đạt.

Thành công của lượt là có kết quả thực nghiệm trung thực, bản chạy lại được và quyết định có căn cứ. Nếu ứng viên không cải thiện thì kết luận dừng nhánh thử đó cũng là đầu ra hợp lệ. Không dừng ở việc viết lại kế hoạch.
