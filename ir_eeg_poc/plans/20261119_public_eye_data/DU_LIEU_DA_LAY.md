# Dữ liệu đã lấy để thực hiện kế hoạch

Ngày **19/11/2026**. Đã tải thật và kiểm cấu trúc; **chưa huấn luyện mô hình mới**. Tổng32 tệp tải khoảng **384 MB** thập phân, chưa tính chỉ mục/audit. Tệp tải nguyên gốc được giữ riêng tại:

`D:\test_cam\ir_eeg_poc\data\external\public_eye_20261119\`

## MRL Eye — đủ gói ảnh, chưa giải nén

- Nguồn: [trang phòng nghiên cứu](https://mrl.cs.vsb.cz/eyedataset.html), [ZIP tải trực tiếp](https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip).
- Tệp cục bộ: `mrl/mrlEyes_2018_01.zip`, **341.866.898 byte**.
- Kiểm toàn bộ CRC của ZIP đạt; lập chỉ mục đủ **84.898 ảnh PNG, 37 người**. Nhãn trong tên tệp: 0=nhắm, 1=mở.
- Đếm thực tế: **41.946 nhắm, 42.952 mở**. Cân bằng tổng nhưng lệch theo người: s0004 và s0008 không có ảnh mở, s0006 chỉ có1 ảnh mở. Không chia ngẫu nhiên từng ảnh.
- Đã giải mã32 ảnh lấy đều theo danh sách, đều đọc được; kích thước thay đổi và là ảnh vuông trong mẫu kiểm. Chưa giải mã toàn bộ84.898 ảnh. Khi tạo cache để học phải kiểm toàn bộ.
- Chỉ mục `mrl/image_index.csv` có mã người, nhãn, kính, phản xạ, ánh sáng và cảm biến. `data_audit.json` có bảng đếm từng người.
- SHA-256 của ZIP: `17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc`.
- Đây là nhãn mắt, không phải nhãn O hoặc KSS. Trang mô tả có liên kết tải công khai nhưng chưa xác nhận giấy phép thương mại đầy đủ. Không mặc định được phân phối lại ảnh mặt/ảnh mắt khi phát hành sản phẩm.

## UTA — đã lấy đặc trưng và mã tham khảo, chưa lấy video thô

- Nguồn: [repo tác giả](https://github.com/rezaghoddoosian/Early-Drowsiness-Detection), [trang dữ liệu](https://sites.google.com/view/utarldd/home).
- Chốt phiên bản `2bafc985c46526fa0dfe3a93bb96fcee1d8d7ac4`; lưu mã/README/LICENSE tại `uta/author_repo/`. Không thực thi mã tải về.
- **20 mảng NumPy**, tổng **41.870.504 byte**, gồm X/Y học và X/Y kiểm cho5 fold, tức5 nhóm luân phiên được giữ ngoài học. Mỗi đầu vào có30 lần chớp ×4 đại lượng. Tất cả mảng nạp được khi tắt pickle và không có NaN/vô cực.
- 28 tệp mã/dữ liệu được đối chiếu đúng mã Git blob của phiên bản đã chốt. `download_manifest.json` còn lưu SHA-256 từng tệp và URL đầy đủ.

| Nhóm kiểm | Chuỗi học | Chuỗi kiểm | Tỉnh0 | Trung gian5 | Buồn ngủ10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.379 | 1.269 | 228 | 494 | 547 |
| 2 | 6.605 | 2.043 | 465 | 835 | 743 |
| 3 | 6.465 | 2.196 | 449 | 771 | 976 |
| 4 | 7.186 | 1.462 | 211 | 584 | 667 |
| 5 | 6.957 | 1.691 | 295 | 810 | 586 |
| Tổng **các phần kiểm** | Không cộng phần học lặp | **8.661** | **1.648** | **3.494** | **3.519** |

Các phần học chồng người giữa những lượt nên không cộng chúng thành số mẫu độc lập. 60 video/mức của toàn bộ nguồn không có nghĩa số chuỗi chớp/mức bằng nhau.

Hai điểm đã kiểm cần giữ trong thực hiện:

1. `Preprocessing.py` dùng một phần ba **cuối** video tỉnh làm chuẩn, trong khi bài mô tả phần đầu. Các mảng sẵn có không chứng minh cách chuẩn hóa dùng được trực tiếp theo thời gian thực; chỉ dùng chúng cho phép so sánh ngoại tuyến với điều kiện công khai.
2. Kiểm bằng nội dung X kèm nhãn: không thấy hàng trùng hoàn toàn giữa học/kiểm của chính một fold. Nhưng phần học fold1/2/4/5 thiếu13 chuỗi so với hợp các phần kiểm khác; fold3 khớp. Giữ nguyên gói gốc và ghi giới hạn, không tự vá. Không có đủ mã người/thời điểm từng hàng để xác minh toàn bộ từ video nguồn.

Không tải toàn bộ111 GB video UTA; các mảng này **không phải video**, không có ảnh để tiền huấn luyện CNN mắt và không có EEG. Có thể dùng ngay cho phép kiểm biểu diễn chớp trong kế hoạch. Không đổi mã0/5/10 thành nhãn O thật của dự án.

## Các nguồn chưa lấy

mEBAL2 cần ký giấy phép và xin quyền tải; NTHU có thủ tục cấp dữ liệu, trang gốc gặp lỗi trong khảo sát; NITYMED cần biểu mẫu thông tin. Chưa gửi email, ký biểu mẫu hoặc nhập thông tin người dùng. Không cần các nguồn đó để bắt đầu hai hướng đã chọn. Chưa tải mô hình/pickle bên thứ ba hoặc cài TensorFlow1.8.

## Chạy lại kiểm dữ liệu

Từ `D:\test_cam`:

```powershell
& '.\ir_eeg_poc\.venv\Scripts\python.exe' '.\ir_eeg_poc\plans\20261119_public_eye_data\prepare_data.py' --audit-only
```

Để tải lại nếu thiếu tệp, bỏ `--audit-only`. Helper giữ tệp hiện có, kiểm kích thước/mã Git của nguồn UTA, tải MRL theo các khoảng byte có kiểm độ dài rồi kiểm CRC ZIP. Không sửa nhãn, không tự huấn luyện. Manifest gốc ghi nguồn và mã kiểm để đối chiếu; khi thực hiện thí nghiệm phải xác minh SHA-256 lại trước học theo bước A.

Giao Codex thực hiện [PROMPT_THUC_HIEN.md](PROMPT_THUC_HIEN.md); không cần chép toàn bộ báo cáo nghiên cứu vào tin nhắn.
