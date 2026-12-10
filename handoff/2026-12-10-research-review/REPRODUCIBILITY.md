> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Chạy lại và phạm vi kiểm tra

Việc làm ngay từ GitHub là kiểm tính toàn vẹn bản chép, đọc code và đối chiếu số liệu tổng hợp. **Không cần và không nên chạy thẳng các script huấn luyện lịch sử chỉ để mở báo cáo.**

## 1. Lấy đúng nhánh

```powershell
git clone --branch codex/research-review-20261210 https://github.com/ngocle1811/ir-eeg-drowsiness-study.git
cd ir-eeg-drowsiness-study
git rev-parse HEAD
python -X utf8 -B handoff/2026-12-10-research-review/verify_pack.py
```

`verify_pack.py` dùng thư viện chuẩn Python: đối chiếu SHA-256, đọc cú pháp Python/JSON, kiểm các link chính, đối chiếu phép tính BA/tổng số mẫu từ kết quả đã lưu và tìm mẫu khóa truy cập thông dụng. Nó không học mô hình, không mở webcam, không tải dữ liệu, không sửa kết quả. Không nhận diện được mọi loại bí mật bằng một phép quét mẫu.

## 2. Phần được đưa lên

- Code và tài liệu phương pháp trong tools/plans; code nghiên cứu nằm trong các thư mục outputs được chọn.
- Báo cáo, giao thức, số đo tổng hợp, bảng đối chứng và kiểm tra chia người đã lưu; ba hình biểu đồ tổng hợp đã xem.
- Bộ bàn giao mới, prompt, danh sách tệp có mã kiểm và trạng thái chép.
- Lịch sử đã có từ nhánh nền 09/12. Các nhánh v2 khác có link commit cố định trong bản đồ.

Phần xuất mới không gồm video/ảnh người tham gia, EEG/tín hiệu gốc, mảng dữ liệu và trọng số, cơ sở nhãn riêng, văn bản nhận xét từng người, bảng mở khóa chấm mù, tài liệu toàn văn tải từ bên thứ ba, môi trường Python cục bộ hoặc khóa truy cập. Một số kết quả tổng hợp vẫn dùng mã người/phiên nghiên cứu để giải thích phép chia; đây không phải danh tính thật.

`MANIFEST.json` mô tả tệp được chép trong lượt này; không tự băm chính nó và các báo cáo kiểm được tạo sau. Tệp kế thừa không có trong danh sách được truy qua commit nền. Manifest ngày 07/12/09/12 thuộc snapshot lịch sử của chúng, không phải danh mục xác nhận code hiện tại chưa bao giờ đổi.

Tệp tham chiếu cũ `v3_2_pc_first_20261128/v2_ref_snapshot/code/p5b1_mrl_uta_suite.py` được đổi cách mã hóa ký tự từ UTF-16 sang UTF-8 để đọc/chạy bằng Python; nội dung code không đổi. Manifest giữ cả mã kiểm nguồn và mã kiểm bản xuất, ghi rõ phép chuyển này. Tệp nguồn trên workspace vẫn được giữ nguyên.

## 3. Giới hạn tái lập

1. Cần quyền sử dụng dữ liệu DROZY/MRL/UTA/Cui và các dữ liệu liên quan, trọng số bộ đọc, cache và phiên bản môi trường thích hợp để tái tạo thí nghiệm. Repo công khai không cung cấp quyền tải hoặc phân phối lại các dữ liệu này.
2. Một số script chứa đường dẫn Windows tuyệt đối và `OUT` cố định. Nếu chạy nghiên cứu mới phải dùng thư mục kết quả mới; không ghi đè kết quả đã công bố. Chưa chuẩn hóa toàn dự án thành một gói chạy trên máy sạch.
3. Các module nghiên cứu có tên trùng như `common`, `prepare`, `engine`; chạy từng bộ kiểm bằng tiến trình Python riêng để tránh dùng nhầm module từ bộ khác.
4. Có script đọc dữ liệu hoặc khởi chạy công việc khi import/thực thi. Đọc phần đầu/cuối và kiểm phụ thuộc trước; kiểm cú pháp ở lượt xuất không thực thi chúng.
5. Một số báo cáo lịch sử dẫn đến nhãn riêng, ảnh gốc, dữ liệu nhị phân hoặc tài liệu không được phân phối. Những link đó có thể không mở được từ GitHub. Các đường dẫn chính trong bản bàn giao mới được kiểm riêng; không tuyên bố mọi link lịch sử đều đầy đủ.
6. Mã chuyển bộ đọc Massoz có phụ thuộc tiện ích/nguồn tác giả không phân phối lại ở đây. Tham khảo commit tác giả được ghi trong giao thức. Kiểm phép tính chuyển mã không thay kiểm độ đúng trên ảnh thật.

## 4. Kiểm tra thực hiện trong lượt đóng gói

`VALIDATION.json` chứa kết quả mới của lượt xuất: số tệp, mã kiểm, cú pháp, link chính và tính nhất quán số liệu tổng hợp. `TEST_RESULTS.json` ghi lệnh và kết quả các bộ kiểm logic sẵn có đã chạy từ bản chép. Cả hai phải được đọc với phạm vi này.

Các `verification.json`/`final_verification.json` trong outputs là bằng chứng từ các lượt nghiên cứu trước. Không gọi toàn bộ chúng là đã chạy lại ngày đóng gói. Lượt này không huấn luyện lại, không tái trích dữ liệu và không thực hiện kiểm chứng độc lập trên người mới.
