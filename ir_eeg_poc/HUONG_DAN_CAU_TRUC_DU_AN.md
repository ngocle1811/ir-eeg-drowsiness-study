# Hướng dẫn cấu trúc dự án cho người mới

Bản hướng dẫn được đối chiếu với các thư mục, mã nguồn và kết quả đang lưu ngày **27/10/2026**, giờ Việt Nam/Thái Lan (UTC+7). Việc viết tài liệu này không chạy lại thí nghiệm.

## 1. Bắt đầu ở đâu?

Bạn chưa cần đọc hết code. Hãy mở theo thứ tự:

1. [Báo cáo 10: giải thích luồng xử lý và nút thắt](reports/10_giai_thich_pipeline_va_nut_that.md): hiểu các bộ phận nối với nhau thế nào.
2. [Kết luận bản gốc](reports/06_ket_luan.md): hiểu việc đã làm được và giới hạn.
3. [Báo cáo bản chuỗi](reports/09_thi_nghiem_chuoi_dac_trung.md): hiểu thí nghiệm mới khác gì.
4. [Đồ thị mắt và EEG](outputs/sequence_extension/feature_timeline.html): xem dữ liệu cụ thể. EEG là điện não đồ, tín hiệu điện đo ở da đầu.
5. Sau đó đọc mục 5–8 dưới đây để tìm đúng file code và kết quả cần xem.

**Đích nghiên cứu:** kiểm tra xem camera hồng ngoại (IR — infrared) có phân loại được hai nhóm buồn ngủ theo nhãn dữ liệu hay không; đồng thời thử dùng EEG hướng dẫn camera trong lúc học. Khi dự đoán, mô hình camera A hoặc C chỉ cần dữ liệu camera. Đây là bản kiểm chứng khả thi (PoC — proof of concept), chưa phải hệ thống cảnh báo hoàn chỉnh trên xe.

**Nhãn** là đáp án dùng để học/chấm mô hình. Nhãn hiện lấy từ KSS (Karolinska Sleepiness Scale), thang tự đánh giá buồn ngủ 1–9: 1–5 là thấp, 7–9 là cao, bỏ mức 6. KSS của DROZY gắn với **cả phiên ghi**, không xác nhận từng giây nhắm mắt, ngáp hoặc ngủ.

## 2. Bản đồ thư mục

```text
D:\test_cam\
├── AGENTS.md                         Hướng dẫn cách trợ lý giải thích trong repo
└── ir_eeg_poc\                       Thư mục dự án chính
    ├── README.md                     Giới thiệu và lệnh chạy
    ├── HUONG_DAN_CAU_TRUC_DU_AN.md     Tài liệu bạn đang đọc
    ├── *.py                          Mã nguồn Python thực hiện các bước
    ├── config.json                   Cấu hình thí nghiệm ảnh 5 giây
    ├── sequence_config.json          Cấu hình thí nghiệm chuỗi 30 giây
    ├── requirements*.txt             Danh sách thư viện
    ├── archive_check.json            Kết quả kiểm tra file nén dữ liệu
    ├── data\DROZY\                   Dữ liệu gốc đã giải nén
    ├── outputs\                      Dữ liệu đã xử lý và kết quả được tạo ra
    │   ├── training\                 Mô hình/kết quả bản ảnh 5 giây
    │   ├── deployment\               Mô hình bản ảnh đã chuyển định dạng
    │   ├── smoke_training\           Kết quả chạy thử ít dữ liệu
    │   ├── smoke_export\             Kết quả thử chuyển định dạng
    │   ├── feature_timeline\         Số liệu đồ thị minh họa ban đầu
    │   ├── sequence_extension\       Toàn bộ kết quả bản chuỗi 30 giây
    │   │   ├── sessions\             Số đo của từng phiên
    │   │   ├── overlays\             Ảnh vẽ điểm mắt/miệng để kiểm tra
    │   │   ├── pilot_overlays\       Ảnh kiểm tra thử ban đầu
    │   │   ├── training\             Mô hình/kết quả học bản chuỗi
    │   │   └── deployment\           Mô hình chuỗi đã chuyển định dạng
    │   ├── pipeline_explained\       Sơ đồ giải thích và bằng chứng đối chiếu
    │   └── proposal_work\            File làm việc khi soạn đề cương Word
    ├── reports\                      Báo cáo, kế hoạch và đề cương
    ├── references\                   Tài liệu nguồn đã lưu để đối chiếu
    ├── deployment\                   Hướng dẫn bước tiếp theo trên bo P4
    ├── .venv\                        Môi trường Python riêng
    ├── __pycache__\                  File Python tự tạo để nạp code nhanh hơn
    └── .gitignore                    Quy tắc bỏ qua file khi lưu bằng Git
```

Đọc cây này theo năm vai trò: **`data` cung cấp nguyên liệu → `.py` xử lý theo `.json` → `outputs` lưu sản phẩm → `reports` diễn giải → `deployment` hướng dẫn thử trên thiết bị**. `references` giải thích căn cứ tham khảo.

Có nhiều file lặp cùng công dụng, chỉ khác người/phiên hoặc lượt học. Tài liệu liệt kê từng file mã nguồn và từng nhóm file kết quả; ký hiệu `*` nghĩa là phần tên thay đổi. Ví dụ `sync_*.npz` bao gồm `sync_1-1.npz`, `sync_1-2.npz`… Không cần đọc lại cùng một giải thích cho hàng chục phiên. Các file nội bộ của thư viện trong `.venv` không được liệt kê từng cái.

## 3. Hai thí nghiệm cần phân biệt

| Nội dung | Bản gốc: ảnh 5 giây | Bản mở rộng: chuỗi 30 giây |
|---|---|---|
| Cấu hình | `config.json` | `sequence_config.json` |
| Đầu vào camera của mạng | 5 ảnh mặt mức xám 32×32 điểm ảnh | 150 thời điểm, mỗi thời điểm có hai tỷ lệ mở mắt và hai dấu thiếu dữ liệu |
| Cách tạo đầu vào | Cắt mặt từ ảnh dựa vào điểm mặt có sẵn | Tính tỷ lệ mắt từ điểm mặt có sẵn; lấy mẫu 5 lần/giây |
| Mạng camera | `TinyCamera` trong `models.py` | `TinySequence` trong `sequence_train.py` |
| Bộ dữ liệu đã xử lý | `outputs/windows.npz`: 3.211 đoạn | `outputs/sequence_extension/sequences.npz`: 486 đoạn |
| Kết quả học | `outputs/training/` | `outputs/sequence_extension/training/` |
| Báo cáo | 01–06 | 09 |

**Đặc trưng (feature)** là số mô tả dữ liệu: ví dụ tỷ lệ độ mở mắt, hoặc năng lượng một dải dao động EEG. Ảnh gốc và chuỗi tỷ lệ mắt là hai kiểu đầu vào khác nhau.

Hai bản đều dùng điểm mặt được cung cấp sẵn trong DROZY. Chưa có bằng chứng bộ tự tìm mặt/điểm mặt chạy được trên camera P4 thật. Bản chuỗi có vẽ miệng và góc đầu, nhưng **chỉ mắt và dấu thiếu được đưa vào mạng học**.

Tên mô hình cũng cần phân biệt:

| Tên | Vai trò |
|---|---|
| `A`, `A_seq` | Camera học trực tiếp từ nhãn KSS; làm mốc so sánh. |
| `B`, `B_seq` | Bộ phân loại EEG bằng hồi quy logistic, tức cách biến các số EEG thành điểm dự đoán thấp/cao; dùng thêm để tạo gợi ý cho C. |
| `C`, `C_seq` | Camera học từ KSS và gợi ý của EEG; khi dự đoán chỉ dùng camera. |

Đây là các phương án để **so sánh**. Không phải chạy camera qua A rồi B rồi C nối tiếp. EEG cũng học nhãn KSS nên không tự trở thành đáp án sinh lý độc lập.

## 4. Các file quản lý ở đầu dự án

Đường dẫn trong các bảng sau tính từ `ir_eeg_poc/`, trừ khi ghi khác.

| File | Làm gì? | Khi nào cần xem/sửa? |
|---|---|---|
| `../AGENTS.md` | Quy định cách trao đổi bằng tiếng Việt, giải thích cho người mới. | Khi muốn hiểu quy ước làm việc với trợ lý; không điều khiển mô hình. |
| `README.md` | Giới thiệu dự án, cách cài và chạy bản gốc, các giới hạn. | Khi bắt đầu hoặc cần lệnh chạy. |
| `HUONG_DAN_CAU_TRUC_DU_AN.md` | Bản đồ file và cách đọc dự án. | Khi chưa biết thông tin nằm ở đâu. |
| `config.json` | Đường dẫn DROZY/ZIP; đoạn 5 giây, 5 ảnh 32×32; quy tắc đồng bộ; thông số học và chuyển định dạng. | Khi có chủ đích đổi thí nghiệm gốc. Đổi đầu vào cần tạo lại dữ liệu và học lại. |
| `sequence_config.json` | Đoạn 30 giây; lấy mẫu 5 lần/giây; hai đặc trưng mắt; quy tắc thiếu dữ liệu và thông số học. | Khi đổi thí nghiệm chuỗi. File này không thay thế `config.json`; bản chuỗi vẫn dùng một số dữ liệu/quy tắc gốc. |
| `requirements.txt` | Các thư viện trực tiếp cần dùng, như NumPy tính mảng số, OpenCV đọc ảnh/video, scikit-learn học EEG, ONNX chuyển mô hình. | Khi cài môi trường theo README. PyTorch được hướng dẫn cài riêng trong README. |
| `requirements-lock.txt` | Bản ghi các phiên bản thư viện của môi trường đã dùng, gồm cả thư viện có sẵn trên máy. | Khi đối chiếu môi trường; không đồng nghĩa mọi thư viện trong đó đều là phụ thuộc tối thiểu. |
| `archive_check.json` | Kích thước ZIP, số phần tử, kết quả kiểm tra hỏng dữ liệu khi giải nén và mã nhận diện SHA-256. | Khi cần xác nhận bản dữ liệu cục bộ. Không phải cấu hình để sửa. |
| `.gitignore` | Bảo Git, công cụ quản lý phiên bản, bỏ qua `data`, `outputs`, môi trường và bộ nhớ đệm Python. | Khi quản lý code bằng Git. Bị bỏ qua không có nghĩa file không quan trọng hay đã được sao lưu. |
| `.venv/` | Trình chạy Python và thư viện của dự án; trên Windows có `Scripts/python.exe`. | Dùng để chạy đúng môi trường, không sửa thư viện bằng tay để đổi thuật toán. |
| `__pycache__/*.pyc` | Bản trung gian Python tạo tự động từ các file `.py`. | Thường không cần mở; sửa `.py` gốc. |

Bản chuỗi có dùng thêm Playwright để kiểm tra trình duyệt, trong khi `requirements.txt` hiện liệt kê phụ thuộc của bản gốc. Không coi danh sách đó là cam kết cài sạch được mọi bước mở rộng trên máy khác; đối chiếu thêm bản ghi môi trường của `sequence_extension/`. README cũng ghi rõ chưa xác minh một lần cài sạch thứ hai.

## 5. Từng file mã nguồn bản gốc

**Mã nguồn** là công thức/thao tác thực hiện công việc; **mô hình đã học** là các giá trị được tạo sau khi chạy công thức học. Vì vậy `models.py` và `A_fold0_seed11.pt` có vai trò khác nhau.

| File | Việc thực hiện | Đầu vào → đầu ra tiêu biểu |
|---|---|---|
| `common.py` | Việc dùng chung: đọc cấu hình, xác định đường dẫn, lưu JSON/CSV, tìm mốc thời gian gần nhất, tính chỉ số đánh giá, ghi báo cáo. | `config.json` và các mảng số → hàm tiện ích được file khác gọi. |
| `run.py` | Điều phối các bước bản gốc, chạy file Python con, lưu nhật ký và dừng nếu bước con báo lỗi. | Tên bước như `audit`, `prepare`, `train` → log và `outputs/commands.jsonl`. |
| `audit_data.py` | Kiểm kê phiên, kiểm tra file, số ảnh/video/điểm mặt, nhãn KSS và độ khớp thời gian EEG–video; có tùy chọn giải nén. Tạo ví dụ xem video cùng EEG. | `data/DROZY/` → `sessions.*`, `audit_summary.json`, `sync_*.npz`, `preview.*`, báo cáo 01. |
| `prepare.py` | Từ phiên đạt điều kiện, tạo đoạn 5 giây, cắt 5 ảnh mặt và tính 25 đặc trưng EEG; ghi lý do đoạn bị loại. `crop_face()` là chỗ thay cách tìm/cắt mặt; `eeg_features()` tính số mô tả EEG. | `sessions.json` + dữ liệu gốc → `windows.npz`, `windows.csv/json`, `prepare.json`, báo cáo 02. |
| `models.py` | Định nghĩa `TinyCamera`, mạng nơ-ron tích chập (CNN — loại mạng dùng bộ lọc học các mẫu trong ảnh). | Định nghĩa cách tính đầu ra từ ảnh; bản thân file chưa chứa trọng số đã học. |
| `train.py` | Chia người thành nhóm học/chọn cấu hình/kiểm tra cuối; học A, B, C; tạo gợi ý EEG từ người khác; lưu mô hình, lịch sử và dự đoán. | `windows.npz` + cấu hình → `outputs/training/`, báo cáo 03–04. |
| `export_models.py` | Chuyển mạng camera sang ONNX rồi định dạng ESP-DL; thử biểu diễn 8-bit và đối chiếu dự đoán trên máy tính. | Mô hình đã học → `outputs/deployment/` hoặc `smoke_export/`, báo cáo 05. |
| `test_pipeline.py` | Kiểm tra tự động các quy tắc quan trọng: không lẫn người giữa các nhóm, chuẩn hóa đúng nguồn, gợi ý EEG đúng nhóm, chuyển mô hình đủ điều kiện… | Code và kết quả đã có → thông báo đạt/lỗi trong log. Đạt không chứng minh chất lượng cảnh báo ngoài đời. |
| `final_report.py` | Tổng hợp kết quả đã lưu, vẽ hình đánh giá/đồng bộ/ảnh cắt, ghi môi trường và mã nhận diện nguồn; tạo lại báo cáo 06 và phần giải thích ở báo cáo 01–05. | Kết quả bản gốc → hình trong `outputs/`, `environment_actual.json`, `source_hashes.json`, báo cáo. |
| `fetch_references.py` | Lấy và lưu bản tài liệu tham khảo, mã phiên bản nguồn; đối chiếu thông tin dung lượng nguồn DROZY. | Nguồn trực tuyến và thông tin ZIP cục bộ → `references/`. Không phải chương trình học mô hình. |
| `plot_feature_timeline.py` | Tính số mô tả mắt/miệng và EEG để giải thích bằng đồ thị từ điểm mặt có sẵn. Không huấn luyện. | Dữ liệu một phiên → `outputs/feature_timeline/camera_features.csv`, `eeg_features.csv`, `features.json`. |

Luồng bản gốc:

```text
audit_data.py → prepare.py → train.py → export_models.py
                                      ↓
                         test_pipeline.py → final_report.py
```

`run.py all --extract` điều phối kiểm tra/giải nén, chạy thử ít dữ liệu, rồi các bước đầy đủ. **Chạy lại có thể ghi đè kết quả và báo cáo cũ**. Chỉ muốn tìm hiểu cấu trúc thì đọc file và mở HTML, chưa cần chạy lại.

## 6. Từng file mã nguồn bản chuỗi

| File | Làm gì? | Kết quả chính |
|---|---|---|
| `sequence_run.py` | Điều phối các bước mới; lưu thời gian, mã kết thúc và log. Không chạy lại toàn bộ bản gốc. | `outputs/sequence_extension/commands.jsonl`, các log `*_verified_run.log`. |
| `sequence_features.py` | Kiểm lại đặc trưng cũ; tính tỷ lệ mắt/miệng, ước lượng góc đầu, đặc trưng EEG; tạo ảnh kiểm tra; ghép chuỗi 30 giây và loại đoạn thiếu. Chỉ chọn ảnh ở quá khứ/hiện tại của mốc yêu cầu để tránh dùng thông tin tương lai. | `sessions/`, `overlays/`, `sequences.npz`, `windows.*`, các bảng chất lượng. Các chế độ là `pilot`, `all`, `build`. |
| `sequence_train.py` | Định nghĩa mạng `TinySequence`, chuẩn hóa đầu vào, học A_seq/B_seq/C_seq, tái dùng danh sách người của cách chia cũ và lưu môi trường. | `sequence_extension/training/`, `environment.json`, `requirements-lock.txt`. |
| `sequence_export.py` | Chuyển mô hình chuỗi của lượt chia 0, seed 11 sang ONNX/ESP-DL và đối chiếu trên máy tính. | `sequence_extension/deployment/`. |
| `sequence_verify.py` | Kiểm tra tự động công thức, ghép thời gian, thứ tự chuỗi, xử lý thiếu, chia người và tính nhất quán kết quả. | `verification.json` và log; có 10 kiểm tra trong kết quả đang lưu. |
| `sequence_viewer.py` | Tạo trang HTML chứa dữ liệu đã xuất để chọn phiên và xem đồ thị ngoại tuyến. | `feature_timeline.html`, `viewer_manifest.json`. |
| `sequence_browser_check.py` | Dùng trình duyệt Chromium qua Playwright, thư viện tự thao tác trình duyệt, mở trang và thử điều khiển. | `browser_verification.json`, ảnh chụp `viewer_verified_*.png`. |
| `sequence_report.py` | Đọc các kết quả mới, tính các số tổng hợp, vẽ hình và viết báo cáo tiếng Việt. | Báo cáo 09, `sequence_results.png`, `report_facts.json`, `report_link_check.json`. |

Luồng mới: **kiểm tra thử ảnh → trích số đo toàn bộ → ghép chuỗi → học → xuất mô hình/kiểm tra → xem đồ thị và tạo báo cáo**. Một số bước đọc kết quả gốc như danh sách người và phiên hợp lệ, nên không thể chỉ sao chép các file `sequence_*.py` sang thư mục rỗng rồi chạy độc lập.

Riêng `sequence_features.py` đối chiếu cấu hình mới với `frozen_config.json` và dừng nếu khác. Khi muốn đổi cấu hình, cần bố trí thư mục kết quả riêng và cập nhật đường dẫn liên quan có chủ đích; không xóa bản chụp cấu hình chỉ để ép chạy tiếp trên kết quả cũ.

## 7. `data/DROZY/`: từng loại dữ liệu gốc

Tên `1-3` nghĩa là **người số 1, phiên số 3**, không phải giây 1–3. Các file cùng mã phiên thuộc các nguồn thông tin khác nhau của phiên đó.

| File/thư mục | Nội dung và công dụng |
|---|---|
| `README.md` | Mô tả chính thức đi cùng bộ dữ liệu: định dạng, kênh tín hiệu, phiên bị thiếu. |
| `DROZY-LicenseAgreement-20180718.pdf` | Thỏa thuận sử dụng bộ dữ liệu. |
| `KSS.txt` | 14 dòng theo người, 3 cột theo phiên; chứa điểm tự đánh giá buồn ngủ. Không phải nhãn cho từng ảnh. |
| `kinect-intrinsics.yaml` | Thông số bên trong camera Kinect, mô tả phép chiếu và méo ảnh; được dùng trong phần ước lượng góc đầu của bản chuỗi. Không áp nguyên thông số này cho camera thật khác loại. |
| `videos_i8/<phiên>.mp4` | Video cường độ hồng ngoại 8-bit; nguyên liệu để xem ảnh và cắt mặt. Có 36 video. |
| `timestamps/<phiên>.txt` | Dấu thời gian (timestamp) của từng ảnh; gồm ngày giờ và thời gian đã trôi qua tính bằng mili giây. 1.000 mili giây = 1 giây. Dùng ghép ảnh với EEG. |
| `psg/<phiên>.edf` | File tín hiệu sinh lý đa kênh (PSG — polysomnography), chứa EEG, kênh đồng bộ camera và các kênh khác. EDF là định dạng lưu tín hiệu, không chỉ riêng EEG. |
| `annotations-auto/<phiên>-s2.txt` | 68 điểm mặt tự động theo từng ảnh trong tọa độ 2 chiều; dùng cắt mặt, tính mắt/miệng và phần hiển thị góc đầu. `s2` là dạng 2D, không phải phiên 2. |
| `annotations-auto/<phiên>-s3.txt` | 68 điểm mặt dạng tọa độ 3 chiều. Có trong dữ liệu gốc; không phải đầu vào học trực tiếp của hai mạng camera hiện tại. |
| `interpIndices/<phiên>.txt` | Chỉ dẫn nội suy khi ảnh thiếu trên lưới thời gian 30 ảnh/giây: lấy chỉ số ảnh nào, trộn theo tỷ lệ nào. Có trong bước kiểm tra; không có nghĩa chương trình đã tạo ảnh thật cho mọi thời điểm thiếu. |
| `pvt-rt/<phiên>.csv` | Mốc xuất hiện kích thích và mốc người tham gia bấm chuột trong bài kiểm tra duy trì chú ý (PVT — Psychomotor Vigilance Test). Hiệu hai mốc là thời gian phản ứng. Code kiểm tra đọc giờ bắt đầu, không dùng đây làm nhãn chính cho mô hình. |
| `pvt-rt/._2-3.csv` | File phụ có tiền tố `._`, không phải phiên dữ liệu mới; code sử dụng `2-3.csv`. |

`annotations-manual/` có các thư mục theo **người**, như `1/`, `2/`… Mỗi người có:

| File/thư mục con | Nội dung |
|---|---|
| `annot-timestamps.txt` | Phiên/ngày giờ ứng với các mẫu được đánh dấu thủ công. |
| `annot-s2.txt` | Tọa độ 68 điểm mặt 2 chiều do đánh dấu thủ công. |
| `annot-s3.txt` | Tọa độ 68 điểm mặt 3 chiều của các mẫu thủ công. |
| `nir/<số>.png` | Ảnh cường độ hồng ngoại của mẫu đánh dấu. |
| `depth/<số>.png` | Ảnh độ sâu tương ứng; giá trị mô tả khoảng cách. |

**Điểm mặt thủ công không phải nhãn buồn ngủ.** Bản chuỗi dùng `annotations-auto` theo từng ảnh, không dùng bộ mẫu thủ công này để học/đánh giá. Theo README DROZY, bản phát hành bỏ bộ ảnh thô toàn phiên; các ảnh mẫu thủ công vẫn có ở thư mục riêng.

## 8. `outputs/`: sản phẩm của bản gốc

### 8.1. File ngay dưới `outputs/`

| File/nhóm file | Dùng làm gì? |
|---|---|
| `audit.log`, `audit_data.log` | Nhật ký kiểm tra dữ liệu đang lưu. `run.py` hiện đặt tên theo script là `audit_data.log`; đừng suy tên ngắn `audit.log` luôn là lần mới nhất. |
| `prepare.log`, `train.log` | Nhật ký chuẩn bị dữ liệu và học bản đầy đủ. |
| `export.log`, `export_models.log` | Nhật ký các lần chuyển định dạng đang lưu; runner hiện dùng `export_models.log`. |
| `prepare_smoke.log`, `train_smoke.log`, `export_smoke.log`, `export_models_smoke.log` | Nhật ký chạy thử ít dữ liệu. Smoke là phép chạy nhỏ để phát hiện lỗi kỹ thuật; điểm của nó không đại diện chất lượng mô hình đầy đủ. |
| `test_pipeline.log`, `final_report.log` | Nhật ký kiểm tra tự động và tạo báo cáo. |
| `commands.jsonl` | Mỗi dòng là một lệnh đã chạy, mã kết thúc, thời gian và log liên quan. Mã 0 nghĩa là lệnh kết thúc không báo lỗi; không có nghĩa mô hình dự đoán tốt. |
| `sessions.csv`, `sessions.json` | Bảng 42 vị trí người × phiên, gồm cả vị trí thiếu; đường dẫn, KSS, đồng bộ và cột `usable` quyết định có dùng được không. CSV thuận tiện xem bảng, JSON thuận tiện để chương trình đọc. |
| `audit_summary.json` | Tóm tắt: 36 phiên có dữ liệu, 28 phiên hợp lệ, danh sách thiếu/đồng bộ không chắc/nhãn bị loại. |
| `sync_<phiên>.npz` | Dấu thời gian video, cạnh tín hiệu đồng bộ EEG, sai lệch và độ dịch thời gian của một phiên. |
| `sync_30s_bins.csv` | Tóm tắt sai lệch ghép thời gian theo khoảng 30 giây để xem thay đổi dọc phiên. Không phải bộ chuỗi đầu vào học mới. |
| `sync_diagnostics.png` | Hình chẩn đoán sự khớp thời gian. |
| `preview.html` | Trang xem ví dụ video và EEG phiên 1-1; cần các file ảnh/video liên quan ở đúng vị trí. |
| `preview_10_15s.mp4`, `preview_eeg.png` | Clip từ giây 10 đến 15 và hình EEG minh họa cùng khoảng. |
| `windows.npz` | Mảng dữ liệu cho bản gốc: 3.211 đoạn, mỗi đoạn 5 ảnh mặt, 25 số EEG, nhãn và mã người; kèm mã nhận diện cấu hình. |
| `windows.csv`, `windows.json` | Danh mục các đoạn: người/phiên, giây bắt đầu–kết thúc, nhãn, chỉ số ảnh… Không chứa toàn bộ ảnh như NPZ. |
| `rejected_windows.csv` | Đoạn bị loại cùng lý do; dùng tìm hiểu vì sao dữ liệu không được giữ hết. |
| `prepare.json` | Tổng số đoạn, số nhãn thấp/cao, dạng mảng và thời gian chuẩn bị. |
| `windows_smoke.npz/csv/json`, `rejected_windows_smoke.csv`, `prepare_smoke.json` | Các sản phẩm tương ứng của lần chạy thử nhỏ. |
| `face_crops.png` | Ví dụ mặt sau khi cắt/thu nhỏ để kiểm bằng mắt. |
| `evaluation.png`, `evaluation.svg` | Hình đánh giá bản gốc; PNG là ảnh điểm ảnh, SVG là hình vector phóng to ít bị vỡ nét. |
| `distillation_delta.png` | Chênh lệch điểm C so với A để xem EEG có giúp camera hay không. |
| `environment_actual.json` | Phiên bản/đường dẫn thư viện thực sự được nạp khi tạo báo cáo môi trường. |
| `source_hashes.json` | Mã nhận diện nội dung các file nguồn giúp đối chiếu phiên bản đã dùng. |

### 8.2. Cách đọc `audit.log` đang mở

Ví dụ một dòng thật:

```text
1-1 ok KSS 3 frames 17865 sync_p95_ms 6.44
```

- `1-1`: người 1, phiên 1.
- `ok`: các kiểm tra về ánh xạ ảnh và đồng bộ của script đã đạt.
- `KSS 3`: nhãn phiên thuộc nhóm thấp theo quy ước thí nghiệm.
- `frames 17865`: đọc được 17.865 khung hình, tức ảnh trong video.
- `sync_p95_ms 6.44`: 95% sai lệch thời gian tuyệt đối khi ghép ảnh với mốc EEG không lớn hơn khoảng 6,44 mili giây theo cách tính hiện tại. Đây là độ lệch đồng bộ, không phải thời gian mạng chạy.

`ok` **chưa đồng nghĩa phiên được dùng để học**: ví dụ KSS 6 có thể đồng bộ tốt nhưng vẫn bị loại theo quy tắc nhãn. Xem cột `usable` trong `sessions.csv` để biết quyết định cuối. `sync_uncertain` là đồng bộ chưa chắc theo ngưỡng đã đặt; `missing_files` là thiếu file cần thiết.

### 8.3. `outputs/training/`: mô hình và bằng chứng học

Trước khi đọc tên file:

- **Train — nhóm học:** dữ liệu dùng điều chỉnh giá trị của mô hình.
- **Validation — nhóm chọn cấu hình:** dùng chọn bản mô hình và ngưỡng dự đoán.
- **Test — nhóm kiểm tra cuối:** dùng chấm sau khi đã chọn. Trong mỗi lượt, một người chỉ ở một trong ba nhóm.
- **Fold — lượt chia:** `fold0`, `fold1`, `fold2` là ba lượt thay đổi nhóm người.
- **Seed — số điều khiển ngẫu nhiên:** `seed11` và `seed29` giúp lặp lại quá trình học; không phải mã người.

| File/nhóm file | Công dụng |
|---|---|
| `splits.json` | Danh sách người và chỉ số đoạn thuộc từng nhóm trong mỗi lượt. Cần xem khi kiểm tra tránh lẫn người. |
| `A_fold<lượt>_seed<số>.pt` | Bản đã học của mạng camera A, gồm trọng số và thông tin cần để nạp lại. Ví dụ `A_fold0_seed11.pt`. |
| `C_fold<lượt>_seed<số>.pt` | Tương tự cho camera C có EEG hướng dẫn trong lúc học. |
| `A_*_history.json`, `C_*_history.json` | Lịch sử qua từng epoch, tức một lượt đi qua toàn bộ nhóm học; có loss, mức phạt dùng để điều chỉnh mô hình, và điểm nhóm chọn cấu hình. |
| `B_fold<lượt>.joblib` | Bộ phân loại EEG đã học cùng bộ chuẩn hóa, tức phép đưa số về thang phù hợp. |
| `B_fold<lượt>.json` | Thông tin lựa chọn của bộ EEG trong lượt tương ứng. |
| `teacher_oof_fold<lượt>.csv/json` | Điểm EEG hướng dẫn camera và thông tin cách tạo. OOF (out-of-fold) nghĩa là gợi ý cho người học được tạo bởi bộ EEG học trên những người khác, giảm việc bộ EEG chỉ nhớ lại dữ liệu của chính người đó. |
| `predictions.csv` | Dự đoán từng đoạn: nhãn thật theo quy ước, điểm dự đoán và kết quả thấp/cao. Dùng truy tìm đoạn bị sai. |
| `results.csv`, `results.json` | Chỉ số đánh giá từng mô hình/lượt chia/seed. |
| `per_subject.csv`, `per_subject.json` | Chỉ số theo người, giúp thấy người nào dễ/khó hơn. |
| `summary.json` | Tổng hợp các lượt, trong đó có so sánh C−A. Mở khi cần số tổng quan. |
| `environment.json` | Môi trường lúc chạy học. |

Không cộng số lượt/seed rồi coi đó là từng ấy bộ người độc lập: hai seed của một fold dùng lại cùng nhóm người.

### 8.4. `outputs/deployment/`: file mô hình đã chuyển đổi

**ONNX** là định dạng trao đổi mô hình giữa công cụ. **ESP-DL** là thư viện của Espressif để chạy mạng trên chip. **Lượng tử hóa 8-bit** là biểu diễn nhiều giá trị của mô hình bằng số nguyên ít mức hơn để thuận tiện triển khai, có thể làm thay đổi dự đoán.

Trong bảng, `<M>` là `A` hoặc `C`.

| File/nhóm file | Công dụng |
|---|---|
| `<M>.onnx` | Mạng camera xuất sang ONNX. File ở gốc và file trong từng phương án chuẩn hóa có thể nhận đầu vào khác nhau; đọc contract trước khi dùng. |
| `<M>.espdl` | File mô hình hướng tới ESP-DL trên chip, đã tạo bằng công cụ trên máy tính. |
| `<M>.json` | Thông số lượng tử hóa các thành phần của mạng. Không phải cấu hình huấn luyện `config.json`. |
| `<M>.info` | Mô tả cấu trúc, kích thước, thứ tự chiều và thang số của mô hình đã chuyển. |
| `<M>_ppq_graph.pt` | Cấu trúc xử lý của công cụ lượng tử hóa ESP-PPQ đã lưu; không phải checkpoint camera thông thường. |
| `<M>_inference_contract.json` | Quy ước để dự đoán (inference): chuẩn hóa ra sao, đầu vào/đầu ra thế nào, ngưỡng nào, file chuyển đổi nào được chọn. Đọc trước khi triển khai. |
| `<M>_int8_predictions.csv` | Dự đoán bằng mô phỏng số nguyên 8-bit trên máy tính để so với bản số thực. |
| `calibration_indices.npy` | Chỉ số mẫu thuộc nhóm học dùng tìm thang biểu diễn 8-bit; đây là hiệu chỉnh lượng tử hóa (calibration), không phải nhóm kiểm tra cuối. |
| `input_train_example.npy` | Một đầu vào ví dụ từ nhóm học để đối chiếu. |
| `results.json` | Kết quả chuyển đổi, đối chiếu số thực/8-bit và thông tin đánh giá. |
| `embedded_normalization/` | Phương án đưa phép chuẩn hóa vào trong mạng. |
| `external_normalization/` | Phương án chuẩn hóa bên ngoài rồi đưa số đã chuẩn hóa vào mạng. |

Mỗi thư mục phương án có `A`/`C` với `.onnx`, `.espdl`, `.json`, `.info`, `_ppq_graph.pt`; thêm `_quantizer_input.onnx`, là mạng đầu vào cho công cụ lượng tử hóa. Hai cách chuẩn hóa có thể tương đương về công thức nhưng **không được cấp tùy ý cùng một dạng số đầu vào**. Dùng đúng `selected_onnx` và thông tin trong contract.

`smoke_training/` và `smoke_export/` có các nhóm file tương tự nhưng thuộc lần chạy thử nhỏ. `smoke_export/A_error.txt`, `C_error.txt` là thông báo lỗi đã lưu từ các lần thử; cần đối chiếu `results.json` và log tương ứng để biết trạng thái, không kết luận chỉ từ việc file tồn tại.

## 9. `outputs/sequence_extension/`: từng nhóm file bản chuỗi

### 9.1. Dữ liệu, kiểm tra và báo cáo ở gốc thư mục

| File/nhóm file | Công dụng |
|---|---|
| `frozen_config.json` | Bản chụp cấu hình đã cố định cho lần thử để tra lại sau này. Không phải file cấu hình gốc để tự ý sửa kết quả cũ. |
| `original_artifact_hashes.json` | Mã nhận diện các file kết quả gốc để kiểm tra chúng có bị thay đổi không. |
| `legacy_audit.json` | Đối chiếu số đo/công thức của đồ thị cũ; có phát hiện một số mốc cũ chọn ảnh ở tương lai so với mốc yêu cầu. |
| `pilot_review.json` | Ghi nhận lần xem thử một ít ảnh trước khi mở rộng trích dữ liệu. Pilot nghĩa là bước thử quy mô nhỏ để phát hiện vấn đề. Đây là ghi nhận sớm. |
| `scope_review_before_training.json` | Quyết định phạm vi cuối trước khi học: thấy tay che miệng nên chỉ dùng hai tỷ lệ mắt và dấu thiếu. Đọc cùng file trên; không lấy ghi nhận sớm rằng miệng có vẻ dùng được làm phạm vi học cuối. |
| `eye_min_all_sessions.png`, `mouth_max_all_sessions.png` | Ảnh ghép các ví dụ mắt có tỷ lệ nhỏ nhất/miệng có tỷ lệ lớn nhất của nhiều phiên để phát hiện lỗi. Cực trị số đo không tự là nhãn nhắm mắt/ngáp đúng. |
| `session_quality.csv` | Chất lượng/số đo hợp lệ theo phiên; hợp lệ về số không chứng minh điểm mặt đúng ngoài thực tế. |
| `excluded_sessions.csv` | Phiên không dùng và lý do. |
| `windows.csv`, `windows.json` | Danh mục 486 đoạn 30 giây được giữ. |
| `rejected_windows.csv`, `rejected_windows.json` | Đoạn 30 giây bị loại và nguyên nhân. |
| `sequences.npz` | Mảng chuỗi camera, đặc trưng EEG và thông tin nhãn/người dùng để học. Không phải 150 ảnh mặt cho mỗi đoạn. |
| `prepare_summary.json` | Tổng hợp tạo chuỗi: số đoạn giữ/loại, dạng mảng, điều kiện và thống kê dữ liệu. |
| `feature_timeline.html` | Trang đồ thị tương tác ngoại tuyến đang mở trong IDE; được tạo bằng `sequence_viewer.py`. File chứa sẵn số liệu để vẽ. |
| `viewer_manifest.json` | Thông tin các phiên/dữ liệu được đưa vào trang xem. |
| `browser_verification.json` | Kết quả mở trang thật và thao tác trình duyệt. |
| `viewer_verified_60_90s.png`, `viewer_verified_session_1_3.png` | Ảnh chụp trang khi kiểm tra khoảng/phiên cụ thể. |
| `verification.json` | Kết quả kiểm tra tự động code và dữ liệu. |
| `sequence_results.png` | Hình kết quả so sánh các mô hình chuỗi. |
| `report_facts.json` | Các số tổng hợp đưa vào báo cáo: thời lượng, lý do loại, chênh lệch A_seq/C_seq… |
| `report_link_check.json` | Kiểm tra đường dẫn tham chiếu trong báo cáo. |
| `sources.json` | Nguồn tài liệu và mục đích sử dụng trong phần mở rộng. |
| `environment.json`, `requirements-lock.txt` | Môi trường và phiên bản thư viện được ghi cho bản chuỗi. |
| `hardware_audit.json` | Ghi nhận kiểm tra phần cứng/công cụ tại thời điểm đã lưu; chưa xác nhận bo P4 và chưa có số đo trên bo. Không phải dò thiết bị trực tiếp ở thời điểm bạn đang đọc. |
| `commands.jsonl` | Lịch sử lệnh chạy các bước mới, mã kết thúc và thời gian. |
| `run_history.json` | Bản lịch sử chạy được lưu trong thư mục mở rộng; đối chiếu thêm `commands.jsonl`, không mặc định file này chứa mọi lần chạy về sau. |
| `extract.log`, `build.log`, `train.log`, `export.log`, `environment_capture.log` | Nhật ký trích dữ liệu, ghép chuỗi, học, chuyển đổi và ghi môi trường. |
| `environment_verified_run.log`, `verify_verified_run.log`, `report_verified_run.log` | Nhật ký các lần chạy bước tương ứng qua runner mới. Các bước khác có thể tạo thêm `<tên bước>_verified_run.log`. Chữ `verified` trong tên không tự chứng minh mọi nội dung đều đúng. |

### 9.2. `sessions/<phiên>/`: mỗi phiên có năm file

Ví dụ `sessions/1-1/` và `sessions/1-3/` cùng cách tổ chức:

| File | Công dụng |
|---|---|
| `camera_features.csv` | Bảng theo thời gian: tỷ lệ mắt/miệng, ước lượng góc đầu, thông tin ảnh được chọn và cờ hợp lệ. |
| `eeg_features.csv` | Bảng đặc trưng EEG theo đoạn để đối chiếu và hiển thị. |
| `eeg_5s_vectors.npy` | Mảng 25 đặc trưng cho các đoạn EEG 5 giây; dùng ghép sáu đoạn liên tiếp thành thông tin EEG cho đoạn 30 giây. |
| `features.json` | Số liệu và thông tin để dựng đồ thị phiên. |
| `audit.json` | Thống kê/kiểm tra quá trình trích dữ liệu phiên đó. |

### 9.3. `overlays/<phiên>/` và `pilot_overlays/`

Overlay nghĩa là vẽ chồng điểm/đường lên ảnh gốc để xem công thức có đang đo đúng vị trí mắt/miệng không. Không phải nhãn sự kiện đã được xác nhận.

| File | Công dụng |
|---|---|
| `normal.png` | Một ảnh tham khảo thông thường được chương trình chọn. |
| `eye_min.png`, `eye_max.png` | Ảnh tại tỷ lệ mắt nhỏ/lớn để xem các trường hợp cực trị. |
| `mouth_max.png` | Ảnh có tỷ lệ miệng lớn, giúp phát hiện cả trường hợp tay che miệng. |
| `missing_previous_context.png` | Ảnh trước đó để tham khảo khi mốc cần xem thiếu dữ liệu; không thay nó làm bằng chứng rằng mốc thiếu đã được quan sát. Một số phiên không có file này. |
| `index.json` | Mốc thời gian/chỉ số và thông tin đi cùng từng ảnh. |

`pilot_overlays/` là bộ ảnh thử ban đầu; `overlays/` chứa các bộ tương tự theo nhiều phiên.

### 9.4. `training/` của bản chuỗi

Nhóm file giống mục 8.3, nhưng tên mạng có `_seq`: `A_seq_fold0_seed11.pt`, `C_seq_fold0_seed11.pt`, lịch sử `_history.json`, `B_seq_fold*.joblib/json`, `teacher_oof_fold*.csv/json`, `splits.json`, `predictions.csv`, `results.csv/json`, `per_subject.csv/json`, `summary.json`.

Hai nhóm bổ sung:

| File | Công dụng |
|---|---|
| `normalizer_fold<lượt>.json` | Các số chuẩn hóa đầu vào camera được tính từ nhóm học của lượt đó; dùng lại khi dự đoán. |
| `per_subject_seed_mean.csv` | Chỉ số theo người đã lấy trung bình giữa các seed; không phải có thêm người được thu. |

### 9.5. `deployment/` của bản chuỗi

Có `A_seq` và `C_seq` với `.onnx`, `.espdl`, `.json`, `.info`, `_ppq_graph.pt`, `_quantizer_input.onnx`, `_inference_contract.json`, `_int8_predictions.csv`; ý nghĩa tương ứng mục 8.4. Thêm:

| File | Công dụng |
|---|---|
| `calibration_indices.npy` | Chỉ số mẫu nhóm học dùng hiệu chỉnh biểu diễn 8-bit. |
| `results.json` | Kết quả chuyển đổi và mô phỏng mô hình chuỗi. |
| `README.md` | Hướng dẫn nối mô hình chuỗi với đầu vào đúng trên P4. |
| `board_measurements.csv` | Bảng chờ điền số đo trên bo; hiện chỉ có tiêu đề, chưa có số đo. |

Đầu vào ONNX là `[1,4,150]`, mô hình ESP-DL thực có thứ tự `[1,150,4]`. **4 là bốn kênh** gồm mắt trái, mắt phải và hai dấu thiếu; **150 là số mốc thời gian trong 30 giây**. Không suy thứ tự chiều chỉ bằng việc hai file cùng tên mạng; xem contract và `.info`.

## 10. Các thư mục minh họa và soạn đề cương

### 10.1. `outputs/feature_timeline/`

Ba file `camera_features.csv`, `eeg_features.csv`, `features.json` là dữ liệu minh họa ban đầu do `plot_feature_timeline.py` tạo. Chúng khác các file cùng tên nằm trong `sequence_extension/sessions/<phiên>/`. Xem bản chuỗi ở `sequence_extension/feature_timeline.html` và báo cáo 09 để hiểu các sửa đổi về chọn mốc thời gian.

### 10.2. `outputs/pipeline_explained/`

| File/nhóm file | Công dụng |
|---|---|
| `pipeline.html` | Sơ đồ tương tác giải thích luồng xử lý. |
| `pipeline.dataflow.json` | Bản mô tả các thành phần và đường nối cho sơ đồ. |
| `check_evidence.py` | Đối chiếu các khẳng định/số liệu với dự đoán, cách chia người và code đã lưu; không huấn luyện. |
| `evidence_checked.json` | Kết quả đối chiếu bằng chứng. |
| `pipeline.visual-check.html`, `pipeline.visual-check.json` | Trang/kết quả hỗ trợ kiểm tra cách sơ đồ hiển thị. |
| `pipeline.visual-check.<kích thước>.dark.png`, `*.light.png` | Ảnh kiểm tra sơ đồ với nền tối/sáng ở kích thước 1440×900 và 2048×1320. |

### 10.3. `outputs/proposal_work/`

Đây là nơi làm việc để **soạn tài liệu Word**, không tham gia tính dự đoán camera. File Word để đọc nằm trong `reports/`.

| File/thư mục | Công dụng |
|---|---|
| `artifact.md` | Ghi yêu cầu biên soạn, mẫu tham khảo, quy tắc giữ hình thức và cách kiểm tra. |
| `build_proposal.py` | Tạo bản đề cương đầu từ tài liệu mẫu. |
| `rewrite_proposal.py` | Viết lại đề cương theo phạm vi/tên đề tài được điều chỉnh. |
| `render_with_word.py` | Dùng Microsoft Word chuyển tài liệu sang PDF để kiểm tra hình thức. |
| `reference_inventory.json` | Kiểm kê cấu trúc/thành phần tài liệu tham khảo. |
| `reference_styles.json`, `final_styles.json`, `rewrite_styles.json` | Bản ghi kiểu trình bày của tài liệu nguồn và các bản đã soạn. |
| `fidelity_check.json`, `rewrite_fidelity.json` | Kết quả đối chiếu mức giữ cấu trúc/hình thức theo yêu cầu. |
| `rewrite_preview.md` | Nội dung xem trước của bản viết lại. |
| `reference_render/` | PDF và ảnh từng trang của mẫu Word tham khảo. |
| `pdf_reference/` | Ảnh từng trang của tài liệu PDF tham khảo. |
| `final_render_v1/`, `final_render_v2/` | PDF và ảnh từng trang của các lượt dựng bản đề cương đầu. |
| `rewrite_render_v1/`, `rewrite_render_v2/` | PDF và ảnh từng trang của các lượt dựng bản viết lại. |
| `rewrite_fidelity_render/`, `template_fidelity_final/` | Đối chiếu hai tài liệu: `summary.json` là tóm tắt, `text_a.txt`/`text_b.txt` là văn bản trích, `text_diff.txt` là khác biệt; `a_render/` và `b_render/` là ảnh hai bản; `diff_pages/diff-page-*.png` là ảnh khác biệt trang. |
| `four_chapters/update_four_chapters.py` | Điều chỉnh bản đề cương sang bố cục bốn chương. |
| `four_chapters/before.docx`, `updated.docx` | Bản trước và sau khi điều chỉnh trong khu làm việc. |
| `four_chapters/verification.json` | Kết quả kiểm tra lần chỉnh bốn chương. |
| `four_chapters/render/`, `render_compact/`, `render_final/`, `render_spacing/` | Các lượt kiểm tra cách chia trang/độ giãn; chứa `updated.pdf` và ảnh trang. |

Mẫu tên `page-1.png`, `page-2.png`… luôn là ảnh của từng trang để xem có tràn chữ, bảng bị cắt hay khoảng trắng bất hợp lý không. Số `v1`, `v2` biểu thị lượt chỉnh tài liệu, không phải phiên bản mô hình học máy.

## 11. `reports/`, `references/` và `deployment/`

### 11.1. Từng báo cáo trong `reports/`

| File | Câu hỏi nó trả lời |
|---|---|
| `01_du_lieu.md` | Có dữ liệu gì, phiên nào thiếu, video và EEG khớp thời gian tới đâu? |
| `02_thi_nghiem.md` | Tạo đoạn 5 giây, ảnh/đặc trưng và chia nhóm dữ liệu theo quy tắc nào? |
| `03_mo_hinh.md` | A/B/C được xây dựng và học ra sao? |
| `04_danh_gia.md` | Các mô hình dự đoán tốt tới đâu trên các lượt chia người? |
| `05_trien_khai.md` | Chuyển đổi mô hình được tới bước nào, phần nào chưa đo trên P4? |
| `06_ket_luan.md` | Kết luận bản gốc, giới hạn và việc nên làm tiếp; có giải thích các chỉ số cho người mới. |
| `07_de_cuong_chi_tiet.md` | Định hướng/nội dung đề cương nghiên cứu. Kế hoạch không tự là chức năng đã chạy. |
| `08_ke_hoach_bo_sung_du_lieu.md` | Đề xuất dùng dữ liệu công khai hoặc tự thu, thứ tự thử và điều kiện đi tiếp. Chưa phải kết quả thu mới. |
| `09_thi_nghiem_chuoi_dac_trung.md` | Thí nghiệm chuỗi 30 giây: dữ liệu, công thức, quyết định chỉ dùng mắt, kết quả và giới hạn. |
| `10_giai_thich_pipeline_va_nut_that.md` | Diễn giải luồng xử lý (pipeline — chuỗi các bước), vai trò từng mô hình và nút thắt cần xử lý. |
| `research_luna_1_nguon_cong_khai.md` | Ghi chú nghiên cứu các nguồn dữ liệu công khai có thể bổ sung. |
| `research_luna_2_tu_thu.md` | Ghi chú đề xuất tự thu bằng camera IR. |
| `research_doi_chieu_pipeline.md` | So kế hoạch bổ sung dữ liệu với code đang có để tìm chỗ cần thay. |
| `research_astra_phan_bien.md` | Phản biện các đề xuất, cân nhắc thứ tự và phạm vi trước khi tổng hợp kế hoạch 08. |
| `De_cuong_IR_EEG_ESP32_P4.docx` | Bản đề cương Word theo hướng IR/EEG/P4. |
| `De_cuong_IoT_camera_ho_tro_EEG.docx` | Bản đề cương Word theo hướng camera có EEG hỗ trợ huấn luyện và kết nối thiết bị qua mạng (IoT — Internet of Things). |
| `De_cuong_IoT_camera_ho_tro_EEG_4_chuong.docx` | Bản đề cương Word theo bố cục bốn chương. Đây là tài liệu kế hoạch, không chứng minh đã có chức năng IoT chạy thật. |

### 11.2. Từng file trong `references/`

| File | Công dụng |
|---|---|
| `SACD_README.md` | Bản README đã lưu của nghiên cứu tham khảo về dùng thông tin EEG hỗ trợ camera; lưu tài liệu không có nghĩa đã tái lập nghiên cứu đó. |
| `InterpretableCNN_README.md` | Bản README của mô hình EEG tham khảo; mạng đó chưa phải bộ EEG logistic đang chạy trong dự án này. |
| `ESP-DL_operator_support_state.md` | Bản danh sách phép tính mà ESP-DL hỗ trợ tại phiên bản đã đối chiếu; dùng xem mạng có thuận lợi chuyển đổi không. |
| `source_versions.json` | Địa chỉ nguồn, mã phiên bản/commit và kết quả đối chiếu đã lưu. Commit là mã nhận diện một phiên bản code trong Git. |

### 11.3. Hai file trong `deployment/` ở đầu dự án

| File | Công dụng |
|---|---|
| `README.md` | Hướng dẫn bước cần làm khi có bo ESP32-P4 thật: nạp mô hình, kiểm tra đầu vào/đầu ra, đo bộ nhớ và thời gian. |
| `board_measurements_template.csv` | Mẫu bảng chờ điền số đo thật trên bo; chưa chứa kết quả đo. |

**Phân biệt đường dẫn:** `deployment/` chứa hướng dẫn; `outputs/deployment/` chứa sản phẩm mô hình bản ảnh; `outputs/sequence_extension/deployment/` chứa sản phẩm bản chuỗi. Hiện chưa có mã chương trình thiết bị (firmware) hoàn chỉnh để thu camera, tự tìm mặt, dự đoán, cảnh báo và gửi dữ liệu qua mạng trên P4.

## 12. Đọc phần mở rộng của file

| Đuôi | Hiểu nhanh | Cách xem |
|---|---|---|
| `.py` | Mã nguồn Python. | Mở bằng IDE. |
| `.md` | Văn bản có định dạng Markdown. | Mở chế độ xem trước trong IDE. |
| `.json` | Thông tin có cấu trúc, có thể là cấu hình hoặc kết quả tùy đường dẫn. | Mở như văn bản. |
| `.jsonl` | Mỗi dòng là một bản JSON riêng, tiện nối thêm lịch sử. | Đọc từng dòng. |
| `.csv` | Bảng dữ liệu văn bản. | IDE hoặc Excel; chọn UTF-8 nếu tiếng Việt bị lỗi. |
| `.txt`, `.log`, `.info`, `.yaml` | Văn bản; vai trò cụ thể theo tên file. | IDE; `.log` thường là nhật ký. |
| `.npy` | Một mảng số lưu theo định dạng NumPy. | Dùng Python/NumPy, không đọc như văn bản. |
| `.npz` | Nhiều mảng NumPy đóng chung, có thể được nén. | Dùng Python; xem ví dụ dưới. |
| `.pt` | File lưu của PyTorch/công cụ liên quan; có thể là mô hình hoặc cấu trúc lượng tử hóa. | Dùng đúng chương trình tạo/đọc file đó. |
| `.joblib` | Đối tượng Python đã lưu, ở đây là bộ EEG đã học. | Dùng code nạp mô hình tương ứng. |
| `.onnx`, `.espdl` | Mô hình được đóng gói theo định dạng triển khai. | Công cụ chuyên dụng hoặc code trong dự án. |
| `.edf` | Tín hiệu sinh lý đa kênh. | Đọc bằng thư viện như pyEDFlib trong code. |
| `.html` | Trang xem đồ thị/sơ đồ. | Mở trình duyệt. |
| `.mp4`, `.png`, `.svg` | Video, ảnh điểm ảnh, ảnh vector. | Trình phát/trình xem ảnh hoặc trình duyệt. |
| `.docx`, `.pdf` | Tài liệu đề cương/bản dựng. | Word hoặc trình đọc PDF. |
| `.pyc` | Code trung gian Python tự tạo. | Không cần mở để học cấu trúc. |

Ví dụ chỉ **đọc** các mảng của bản gốc từ PowerShell, đứng trong `D:\test_cam\ir_eeg_poc`:

```powershell
& '.\.venv\Scripts\python.exe' -c "import numpy as np; z=np.load('outputs/windows.npz'); print([(k, z[k].shape) for k in z.files])"
```

Ví dụ đọc nhật ký cuối, không chạy lại thí nghiệm:

```powershell
Get-Content -Encoding UTF8 .\outputs\train.log -Tail 15
```

## 13. Nếu muốn làm tiếp, cần gì và sửa ở đâu?

| Mục tiêu trước mắt | Cần xem/làm gì? | Khi nào đi tiếp? |
|---|---|---|
| Hiểu kết quả đang có | Báo cáo 06/09/10, đồ thị, `summary.json` và `predictions.csv`. | Khi phân biệt được dữ liệu đầu vào, nhãn và số đo đánh giá; chưa cần học lại. |
| Tìm lý do dữ liệu bị loại | `sessions.csv`, `audit_summary.json`, `rejected_windows*`, `session_quality.csv`, ảnh overlay. | Khi biết lỗi thuộc thiếu file, đồng bộ, nhãn hay điểm mặt; sửa đúng khâu rồi tạo lại dữ liệu nếu cần. |
| Thay cách cắt mặt/đo mắt | `prepare.py: crop_face()` hoặc các hàm hình học trong `sequence_features.py`. | Kiểm ảnh và số đo trước; chưa đạt thì sửa khâu trích dữ liệu, chưa vội học mạng phức tạp hơn. |
| Thử mô hình/cấu hình khác | `models.py`, `train.py`, `sequence_train.py` và hai file cấu hình. | Chọn bằng nhóm validation; các kết quả đã xem là dữ liệu nghiên cứu đã tái dùng, không tự coi lần tối ưu mới có bộ test độc lập mới. |
| Chạy lại từ dữ liệu gốc | Python/thư viện đúng, ZIP hoặc thư mục DROZY, đủ ổ đĩa; đọc README và sao lưu kết quả cần giữ. | Chỉ chạy đầy đủ sau bước nhỏ không báo lỗi; vẫn phải kiểm chất lượng dữ liệu và kết quả. |
| Thử trên ESP32-P4 | Bo/camera cụ thể, công cụ biên dịch ESP-IDF, ESP-DL tương thích, contract, bộ tìm mặt/điểm mặt thật và chương trình thiết bị. | Kiểm đầu vào chuẩn cho kết quả đúng trước; sau đó đo thời gian/bộ nhớ thật. Chưa khớp thì sửa chuyển đổi/tiền xử lý trước khi nối cảnh báo. |
| Bổ sung dữ liệu camera tự thu | Kế hoạch 08, quy trình thu/nhãn, kiểm chất lượng ảnh và cách đọc dữ liệu mới. | Chỉ mở rộng sau đợt thu thử đạt điều kiện. Code hiện tại gắn với DROZY và đọc EEG; không mặc định chỉ bỏ video mới vào là chạy được. |
| Bổ sung cảnh báo/máy chủ IoT | Đề cương và thiết kế phần mềm/phần cứng bổ sung. | Xác định rõ chức năng chưa có và bằng chứng cần đo; các HTML hiện tại là trang xem cục bộ, không phải máy chủ nhận dữ liệu từ P4. |

Thứ tự học code dễ theo nhất: **`config.json` → `common.py` → `run.py` → `audit_data.py` → `prepare.py` → `models.py` → `train.py`**. Sau đó đọc phần chuỗi. Bạn sẽ hiểu mỗi bước cần gì và tạo ra gì trước khi đi sâu vào công thức mạng.
