> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

Bạn là người phản biện độc lập về học máy và nghiên cứu dự báo suy giảm tỉnh táo. Hãy review phương pháp, code và kết quả của tôi, rồi đề xuất những cải thiện thực sự hữu ích. Không mặc định học từ thầy EEG phải có ích; không tìm cách làm đẹp kết quả.

Kho: https://github.com/ngocle1811/ir-eeg-drowsiness-study
Nhánh bắt buộc: codex/research-review-20261210
Không review riêng main. Ghi commit thực tế bạn đọc ở đầu báo cáo.

1. Đọc đúng hồ sơ và mốc thời gian

Đọc lần lượt trong handoff/2026-12-10-research-review/:
- README.md
- METHODS_RESULTS.md
- CODE_EVIDENCE_MAP.md
- SNAPSHOT_STATUS.json
- REPRODUCIBILITY.md và VALIDATION.json

Sau đó đọc code và bảng gốc được dẫn, đặc biệt forecast36_diagnosis_20261210_run01, forecast120_research_20261209_run01, forecast120_label_rescue_20261209_run02, Massoz execution_v1 và kế hoạch UL-DD ngày 10/12. Dùng MANIFEST.json để truy nguồn tệp. Các bàn giao 07/12, 09/12 và báo cáo chuẩn bị Massoz có thể đã cũ; không lấy chúng phủ nhận kết quả mới hơn. Phép chạy đang dở chỉ được đánh giá theo trạng thái đã chép, không suy diễn kết quả cuối.

2. Trả lời thẳng câu hỏi nghiên cứu

Những gì đã làm đủ vững ở mức nào: kiểm quy trình, kết quả thăm dò, đóng góp có thể bảo vệ trong đồ án, hay bằng chứng triển khai thực tế? Chỉ rõ phần có thể giữ, phần phải hạ mức kết luận, phần cần sửa trước khi tin kết quả. Phân biệt “có nhiều thí nghiệm” với “có xác nhận độc lập”.

Tách rõ KSS (tự báo buồn ngủ), PVT (bài đo phản ứng), O/nhận xét người quan sát, sự kiện mắt và ngủ sinh lý. Không đồng nhất nhãn máy, người chấp nhận gợi ý máy và hai người chấm độc lập. Không coi vùng chưa xem là âm.

3. Kiểm phương pháp bằng code và bằng chứng

- Đầu vào camera có thực sự chỉ dùng thông tin sẵn có trước t, kể cả lấy nền cá nhân, chuẩn hóa, điền thiếu, lọc tín hiệu, đồng bộ và trích đặc trưng? Các phép kiểm xóa tương lai đã chứng minh đến đâu?
- Nhãn PVT [t+30,t+60), ngưỡng trung bình 450 mili giây và tối thiểu ba phản ứng được dựng đúng không? Kiểm thời điểm kích thích/hoàn tất phản ứng, độ nhạy nhãn và lý do loại mẫu.
- Có giữ toàn bộ người ngoài học, tạo điểm thầy, chọn tham số và ngưỡng không? Có rò rỉ thông tin giữa các tầng chia người, giữa phiên hoặc qua mô hình trích đã học trước không?
- So camera 10, 36, sáu số mắt và 43 số có cùng mẫu, thời gian quan sát, đầu vào khi chạy, độ phủ và chính sách ngưỡng không? Lợi ích đến từ thay biểu diễn hay từ thầy?
- Thầy tự dự báo, trò chỉ camera và camera được dùng PVT thật khi chạy là ba hệ khác nhau. Kiểm đối chứng không thầy, hướng dẫn xáo, dịch trong phiên, tỷ trọng bằng 0 và bối cảnh thời gian/phiên.
- Kiểm độ đúng cân bằng (BA), khả năng xếp hạng (AUC), số phát hiện/bỏ sót/báo nhầm, kết quả cân theo người, tại t=120 và mới chuyển chậm. Không đổi tỷ lệ sai trên cửa sổ thành báo nhầm mỗi giờ.
- Khoảng bất định có lấy lại nguyên người không? Có xét chọn phương pháp sau nhiều phép thử và giới hạn do chỉ có 13 người? Kết quả nào còn đứng được sau các đối chứng?
- Massoz giữ gì và đổi gì so với bài gốc? Phân biệt chuỗi tác giả với đầu vào hình học có kiểm quá khứ; không so ngang các con số khác bài toán. UL-DD có đúng loại đáp án để xác nhận đóng góp dự kiến không?
- Code, báo cáo và trạng thái có mâu thuẫn không? Phần nào chạy lại được từ GitHub, phần nào thiếu dữ liệu/trọng số? Kiểm phần cứng và webcam thực tế đến đâu?

4. Đề xuất tối đa ba cải thiện có giá trị

Trước khi đề xuất, xem các hướng đã thử để tránh lặp lại. Với mỗi cải thiện, nêu: điểm nghẽn có bằng chứng; thay đổi cụ thể; vì sao có thể giúp; đối chứng tối thiểu; dữ liệu và chi phí cần thêm; cách chấm công bằng; tiêu chí thành công và điều kiện dừng. Ưu tiên phép thử nhỏ phân biệt được giả thuyết trước khi mở mô hình lớn hoặc lưới tham số rộng.

Đánh giá xem nên giữ camera đơn giản, cần thêm biểu diễn mắt/thời gian, sửa thiết kế đánh giá, hay thu dữ liệu độc lập có đáp án phù hợp. Đây là các câu hỏi để bạn cân nhắc, không phải kết luận được áp đặt. Không đề nghị đổi nhãn, bỏ mẫu khó hoặc chọn ngưỡng trên tập chấm để tăng điểm. Nếu chưa có cải thiện thuật toán đủ căn cứ, hãy nói rõ và chỉ ra bước xác nhận hữu ích nhất.

5. Đầu ra tôi cần

- Kết luận ngắn về mức độ vững của công trình hiện tại.
- Bảng phát hiện theo mức nghiêm trọng: bằng chứng ở đường dẫn/hàm/dòng hoặc bảng; ảnh hưởng; cách sửa/kiểm; mức chắc chắn. Tách lỗi đã chứng minh, rủi ro cần kiểm và thiếu bằng chứng.
- Bảng kết luận được dữ liệu hỗ trợ và kết luận đang nói quá.
- Tối đa ba cải thiện xếp theo giá trị kỳ vọng/chi phí, kèm một kế hoạch thực hiện ưu tiên với điều kiện đi tiếp hoặc dừng.
- Danh sách phần đã kiểm và phần chưa thể kiểm; không gọi kiểm cú pháp hoặc đọc JSON là tái lập toàn bộ thí nghiệm.

Viết tiếng Việt rõ ràng, giải thích thuật ngữ lần đầu. Nếu dùng tài liệu khoa học để đề xuất mới, đọc nguồn gốc, dẫn link và giải thích khác biệt với bài toán này. Mỗi nhận xét quan trọng phải có bằng chứng cụ thể. Chỉ review và đề xuất trong lượt này; không tự sửa nhãn/kết quả lịch sử, mở huấn luyện lớn, dùng tập kiểm độc lập để chọn mô hình hoặc tuyên bố hiệu quả chưa đo được.
