# Prompt gửi agent phản biện: có đáng khôi phục bộ đọc mí Massoz?

Bạn đã phản biện repo `ngocle1811/ir-eeg-drowsiness-study` tại commit `7933c91d643432b68812e28debac077253e3d4da`, nhánh `codex/research-review-20261210`. Hãy cập nhật đúng nhánh này, ghi lại commit thực tế đã đọc, rồi đánh giá độc lập câu hỏi dưới đây. **Không tự huấn luyện, đổi nhãn, dò cấu hình hoặc bắt đầu triển khai.** Tôi đang viết quyển và cần quyết định việc nào đáng làm tiếp. Không cần tán thành agent trước hoặc bảo vệ kết luận cũ của bạn.

## Đọc bằng chứng mới trước khi trả lời

1. `handoff/2026-12-10-massoz-completed/README.md`, `BAO_CAO_BO_SUNG.md`, `EVIDENCE_SCOPE.md`.
2. Bản phản biện cũ của bạn: `handoff/2026-12-10-massoz-completed/inputs/PHAN_BIEN_IR_EEG_20261210.md`. Đây là nhận xét ở mốc trước, không phải lệnh tự triển khai mọi đề xuất.
3. `ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md`, `GIAO_THUC_DA_KHOA.md`, `training_completion.json`, `final_verification.json`, `transitions.csv`, `within_session.csv`, `strict_sensitivity.csv`.
4. Mã `data.py`, `train.py`, `resume_pending.py`, `analyze.py`, `massoz_models.py`; `port_verification.json`, `published_sequence_audit.json`, `development_session_mapping.json` ở thư mục cha. Đọc `PUBLICATION_AMENDMENTS.json` để phân biệt mã báo cáo sửa sau với mã học giữ nguyên.
5. Đoạn agent trước nói mà tôi muốn bạn phản biện nằm nguyên văn tại `handoff/2026-12-10-massoz-completed/inputs/READER_NOTE.txt`. Nội dung cốt lõi: chuỗi mí tác giả có dấu hiệu hữu ích hơn hình học; đã có mã/trọng số bộ đọc nhưng dòng AUTHORSEQ chỉ dùng chuỗi công bố, chưa chạy bộ đọc trên video; còn chuẩn hóa ảnh và nguồn người học chưa xác minh; có thể thử bộ đọc cố định trên ảnh có người đánh dấu trước, không cần học mới ở bước đó.
6. Đọc kỹ bài gốc [Massoz 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) và [mã tác giả tại commit cố định](https://github.com/QMassoz/mts-drowsiness/tree/1b17171090311f7171d0ac37f9e9081700fb1d07). Nếu không truy cập được, nói phần nào chưa đọc; không suy diễn từ bản tóm tắt rồi khẳng định đã kiểm toàn bài.

Kết quả cuối đã có đủ 13 người, 29 phiên, 215 khoảng. Camera: 24/47 chậm, 27/168 báo nhầm, 5/18 mới chuyển; hình học: 16/47, 16/168, 1/18; chuỗi tác giả: 28/47, 35/168, 7/18. Chênh BA của chuỗi tác giả so camera +1,9 điểm phần trăm, khoảng 95% [−11,7; +15,2]. Không tiếp tục dùng kết luận “Massoz chưa chạy xong” của snapshot cũ.

Có bảng dự báo CSV đủ tính lại các số. Hãy chạy `verify_predictions.py`; nếu có NumPy chạy `verify_bootstrap.py`. Ghi rõ bạn đã tính lại được gì, thay vì chỉ đọc kết quả kiểm đã lưu. Không cần video hay trọng số cho bước này. Phần dữ liệu nguồn/trọng số chưa công bố phải được ghi là chưa kiểm được ở máy của bạn.

## Câu hỏi cần trả lời bằng bằng chứng

**1. Phép so hiện tại dùng được ở mức nào?**

- Nó hợp lệ như so biến thể trên cùng đích/cùng tập đến đâu, và chưa hợp lệ cho những tuyên bố nào: tái hiện nguyên bản, đo mí tốt hơn, dự báo khởi phát, thắng Massoz hay xác nhận người mới?
- Đánh giá tăng phát hiện cùng tăng báo nhầm, AUC nhóm quá khứ chưa chậm, AUC trong phiên, bất định theo người, 13 người dùng phát triển lặp lại và bất đối xứng chọn vòng/ngưỡng. Đừng chỉ nhìn AUC gộp 0,750.
- Chuỗi tác giả gợi ý nút thắt ở đo mí đến mức nào? Những giải thích thay thế nào còn phù hợp: chuẩn hóa, lấy mẫu lại, nguồn học trùng người, thông tin cấp phiên, biểu diễn, học/ngưỡng? Bằng chứng nào phân biệt được chúng?

**2. “Tái hiện bộ đọc” thực tế gồm việc gì? Tách bốn phương án.**

A. Giữ trọng số công khai, phục hồi xử lý ảnh và chỉ chạy suy luận (đưa ảnh qua mạng đã học).

B. Sau khi A đạt kiểm chất lượng, tạo chuỗi từ khung video có thời gian truy vết rồi học lại bộ dự báo tương lai theo giao thức đã khóa.

C. Học lại hoặc tinh chỉnh bộ hồi quy khoảng cách mí bằng ảnh và nhãn độc lập.

D. Tái hiện nguyên bản cả bài Massoz, gồm nhãn/chuẩn hóa phản ứng và chia dữ liệu gốc.

Với mỗi phương án, nêu đã có gì, thiếu gì, có cần học không, giải quyết được hạn chế nào và không giải quyết được hạn chế nào. Không gộp tất cả thành câu “phải huấn luyện lại Massoz”.

**3. Có khôi phục đúng bộ đọc từ mã/trọng số hiện có được không?**

- Truy luồng cắt mắt, chuẩn hóa hình học, ảnh xám 24×24, thang sáng, trái/phải, đơn vị khoảng cách, thứ tự xử lý và dữ liệu huấn luyện. Bảng phép tính chuyển PyTorch so với tham chiếu NumPy chưa phải đối chiếu Torch7 gốc hoặc kiểm ảnh thật.
- Kiểm `datasets/ieye2eld/dataset-load.lua`: có hằng số `0.45895628600413`; nó có thực sự được gọi với checkpoint này không? `dataset-build.lua` trừ trung bình lấy từ `LS_kinect:remove_globalmean_inputs()` rồi lưu `train.mean`. Hằng số là đúng, không dùng, hay chưa đủ chứng cứ? Không tự chốt chỉ vì thấy con số.
- Các bộ tạo ảnh/dữ liệu raw bị thiếu và yêu cầu MPIE ảnh hưởng việc suy luận với trọng số sẵn khác gì học lại từ đầu?
- Có xác định được 11 người dùng học bộ đọc và ánh xạ sang người đang chấm không? Trùng người ở bộ đọc cố định giới hạn tuyên bố người hoàn toàn mới thế nào? Nếu chưa biết thì phải giữ giới hạn đó.
- Khôi phục bộ đọc từ từng khung có thể giải quyết thiếu nguồn thời gian của AUTHORSEQ đến đâu? Tương quan chéo/độ trễ giống nhau không tự chứng minh chuỗi tác giả nhân quả; bộ đọc mới cũng không mặc nhiên tái tạo đúng chuỗi đã công bố.

**4. Đề xuất phép kiểm nhỏ nhất để quyết định đi tiếp hoặc dừng.**

Nếu đáng thử A, mô tả cụ thể nhóm ảnh đại diện từ nhiều người/phiên, mắt mở/khép một phần/gần đóng, chất lượng kém; người thật đánh dấu mí thế nào; hai bộ đo dùng cùng ảnh/đơn vị ra sao. Nêu phép đo sai số và độ nhất quán người chấm, nguồn thời gian, kiểm chỉ dùng quá khứ; phân biệt ảnh kiểm bộ đọc với người mới dùng xác nhận dự báo. Tiêu chí cần chốt trước khi chấm; không chọn ảnh/chuẩn hóa theo điểm dự báo đẹp. Nếu khó xác định ngưỡng chất lượng tuyệt đối, nêu cách thiết lập có cơ sở, đừng đặt số tùy ý.

Chỉ sau khi bộ đọc đạt kiểm mới cân nhắc B. Nếu đề xuất thay giao thức (ví dụ tách nhóm chọn số vòng và ngưỡng), phải ghi đây là thí nghiệm mới, áp dụng nhất quán cho các nhánh, không âm thầm so với bảng cũ. Phần camera cộng thời gian so với chỉ thời gian trong phản biện cũ có ưu tiên cao hơn thử bộ đọc không? Hãy giải thích theo điểm nghẽn, không theo số điểm mong muốn.

**5. Có phải chờ học lâu không?**

Tách công phục hồi/kiểm ảnh, thời gian trích chuỗi, học bộ dự báo và học bộ đọc. Xem `evidence/training_elapsed.csv` và `training_elapsed_summary.json`: nhánh AUTHORSEQ có trung vị 7,96 phút/lượt người (ba nhóm học bên trong và học cuối), tổng thời gian cộng các lượt khoảng 103,81 phút trên CPU, tối đa bốn người đồng thời. Đây không phải thời gian chờ toàn việc và không đo học bộ đọc ảnh. Nếu không có số đo cho bước mới, đưa cách đo thử và khoảng ước lượng có giả định; đừng hứa thời gian GPU hoặc toàn quy trình bằng suy đoán.

## Cách trả lời tôi

Mở đầu bằng lựa chọn có lý do: **viết theo kết quả hiện có**, **chỉ kiểm bộ đọc sẵn trước**, hoặc **đáng đầu tư tái hiện/học lại sâu hơn**. Có thể đề xuất viết quyển song song với phép kiểm nhỏ, nhưng phải chốt ưu tiên.

Sau đó dùng một bảng ngắn cho bốn phương án A–D: ích lợi kỳ vọng, bằng chứng, thiếu gì, chi phí đã đo/ước lượng/chưa biết, rủi ro và điều kiện dừng. Cho 3–5 việc theo thứ tự, nêu rõ đề xuất chứ chưa làm. Kết thúc bằng đoạn 5–7 câu tôi có thể đưa vào quyển và danh sách các tuyên bố không được đưa vào.

Viết tiếng Việt dễ hiểu, giải thích thuật ngữ ngay lần đầu, dẫn tệp/dòng hoặc nguồn gốc cho nhận định quan trọng. Tách “đã kiểm”, “giả thuyết” và “chưa biết”. Đừng khẳng định thay bộ đọc sẽ cứu được dự báo, cũng đừng bác bỏ chỉ vì chưa phải tái hiện nguyên bản. Không tự huấn luyện hay sửa dữ liệu trong lượt đánh giá này.
