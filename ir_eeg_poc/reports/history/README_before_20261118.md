# Bản kiểm chứng IR + EEG → camera trên ESP32-P4

Người mới bắt đầu: xem [hướng dẫn cấu trúc dự án và công dụng từng nhóm file](../../HUONG_DAN_CAU_TRUC_DU_AN.md), gồm bản đồ thư mục, từng file mã nguồn và thứ tự nên đọc.

Kế hoạch nghiên cứu ngày 28/10/2026: [so sánh công bằng hai hướng và các hướng nên thử thêm](../../reports/13_ke_hoach_nghien_cuu_va_so_sanh_cong_bang.md), kèm [link dữ liệu camera/EEG và kiểm kê DMD trong Downloads](../../reports/14_du_lieu_bo_sung_va_kiem_ke_DMD.md). Đây là kế hoạch; chưa huấn luyện hoặc đo bo theo các kịch bản mới.

Thử nghiệm nhỏ chạy CPU, làm việc hoàn toàn cục bộ. Dữ liệu thật là ZIP `C:\Users\ADMIN\Downloads\DROZY.zip`. Không có cloud/dashboard. Không dùng dữ liệu giả để báo hiệu năng.

Đọc trước [báo cáo cuối](../../reports/06_ket_luan.md), sau đó mở [video và EEG cùng phiên](../../outputs/preview.html). Kết quả chỉ có ý nghĩa cho phân loại KSS theo phiên trong DROZY; chưa phải hệ thống cảnh báo trên xe.

**Dành cho người mới học:** [Giải thích toàn bộ luồng: TinyCamera, TinySequence, PFLD, EEG và các nút thắt](../../reports/10_giai_thich_pipeline_va_nut_that.md), kèm [sơ đồ tương tác](../../outputs/pipeline_explained/pipeline.html). Tài liệu đối chiếu mã và kết quả đã lưu, phân biệt việc đã làm với khâu chưa triển khai.

## Các báo cáo theo bước

1. [Kiểm tra ZIP, phiên, timestamp và đồng bộ](../../reports/01_du_lieu.md): bảng chi tiết [sessions.csv](../../outputs/sessions.csv).
2. [Chuẩn bị cửa sổ và quy tắc chia dữ liệu](../../reports/02_thi_nghiem.md).
3. [Mô hình A/B/C và cách EEG hướng dẫn camera](../../reports/03_mo_hinh.md).
4. [Đánh giá theo người, seed và confusion matrix](../../reports/04_danh_gia.md).
5. [ONNX, ESP-DL 8-bit và phần chưa đo trên P4](../../reports/05_trien_khai.md).
6. [Kết luận và việc nên làm tiếp](../../reports/06_ket_luan.md).

Kế hoạch bổ sung ngày 21/10/2026: [hai chiến lược dữ liệu và thứ tự thử đã được Astra phản biện](../../reports/08_ke_hoach_bo_sung_du_lieu.md). Ưu tiên pilot camera IR 5 người; bản này là kế hoạch, chưa có kết quả thu hoặc huấn luyện mới.

## Chạy trên laptop hiện tại

Trong PowerShell:

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
& '.\.venv\Scripts\python.exe' run.py all --extract
```

Lệnh chạy lần lượt: kiểm tra/giải nén, luồng nhỏ, toàn bộ cửa sổ, huấn luyện, xuất/đánh giá 8-bit, kiểm tra chống lẫn người và tạo báo cáo. Mỗi lệnh có log UTF-8 trong outputs, mã trả về và thời gian trong `outputs/commands.jsonl`. Khi có lỗi, runner dừng và hiển thị cuối log; không thay dữ liệu thiếu bằng dữ liệu giả. Rerun ghi đè artifact/báo cáo của lần chạy trước, giữ ZIP gốc.

Có thể chạy từng bước:

```powershell
& '.\.venv\Scripts\python.exe' run.py audit --extract
& '.\.venv\Scripts\python.exe' run.py smoke
& '.\.venv\Scripts\python.exe' run.py prepare
& '.\.venv\Scripts\python.exe' run.py train
& '.\.venv\Scripts\python.exe' run.py export
& '.\.venv\Scripts\python.exe' run.py verify
& '.\.venv\Scripts\python.exe' run.py report
```

Muốn xem tiến độ từ cửa sổ PowerShell khác: `Get-Content .\outputs\train.log -Tail 12` hoặc file log tên script tương ứng. Smoke là chạy ít mẫu để tìm lỗi kỹ thuật; điểm smoke không đưa vào bảng kết luận.

## Cài lại môi trường riêng

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
py -3.12 -m venv .venv_clean
& '.\.venv_clean\Scripts\python.exe' -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
& '.\.venv_clean\Scripts\python.exe' -m pip install -r requirements.txt
& '.\.venv_clean\Scripts\python.exe' run.py all --extract
```

`requirements.txt` ghi đúng các thư viện trực tiếp đã chạy; `requirements-lock.txt` chụp toàn bộ môi trường hiện tại (kể cả thư viện có sẵn trên laptop), không cần cài toàn bộ lock đó để bắt đầu. Môi trường đã dùng `.venv` kế thừa thư viện hệ thống để dùng PyTorch CPU có sẵn; phiên bản import thực và đường dẫn nằm trong `outputs/environment_actual.json`. Chưa thử một cài đặt sạch thứ hai, nên đó là hướng dẫn tái tạo, không phải kết quả đã xác minh trên máy khác.

## Đổi thí nghiệm

Sửa [config.json](../../config.json): cửa sổ 5 giây, stride 5 giây, 5 ảnh 32×32; 3 folds, seed 11/29, 12 epoch. Nhãn thấp/cao cố định theo yêu cầu. Cache lưu hash config; sau khi sửa chạy lại prepare/train/export. Không nhìn điểm test rồi sửa tham số và coi test cũ còn độc lập. Muốn thử thuật toán mới: chọn bằng validation, dùng một test giữ riêng mới hoặc đánh giá nested theo người.

Train = người cho mô hình học; validation = người dùng để chọn cách học/ngưỡng; test = người dành cho đo cuối. Fold = một lượt chia. Seed = số cố định điều khiển ngẫu nhiên để có thể chạy lại. Logit = điểm thô mạng xuất; softmax đổi hai điểm thành xác suất thấp/cao. Xác suất này chưa được hiệu chuẩn thành rủi ro ngoài đời.

## Những tệp quan trọng

- `archive_check.json`: checksum SHA-256, CRC và thời gian giải nén.
- `outputs/sessions.csv`: 42 ô subject/session, kể cả phiên thiếu.
- `outputs/sync_*.npz`: timestamp/cạnh EEG/sai lệch từng khung.
- `outputs/windows.csv`, `windows.npz`: cửa sổ, ghép EEG, ảnh nhỏ và đặc trưng.
- `outputs/training/splits.json`: danh sách người và index train/validation/test của 3 lượt.
- `outputs/training/teacher_oof_*`: B chỉ học trên người train; xác suất hướng dẫn C trên người train được giữ ngoài fold teacher.
- `outputs/training/predictions.csv`, `per_subject.csv`, `results.csv`: mọi dự đoán/metric; A/C có cùng tập test và kiến trúc.
- `outputs/training/*history.json`, `*.pt`, `B_*.joblib`: lịch sử validation, trọng số, scaler và ngưỡng đã chọn.
- `outputs/deployment/A.espdl`, `C.espdl`, `*_inference_contract.json`: file được chọn bằng validation; [hướng dẫn P4](../../deployment/README.md).
- `outputs/deployment/embedded_normalization`, `external_normalization`: hai cách chuyển đổi tương đương toán học; root `.onnx` là camera đầy đủ, `selected_onnx` trong contract là graph chuyển đổi được chọn.
- `references/source_versions.json`: nguồn chính thức và commit đã đọc; dữ liệu DROZY không được gửi đi.

Chưa có mặt IR tự tìm trên P4: bản này dùng landmarks có sẵn để cắt mặt. Hàm `crop_face(frame, landmarks, detector)` trong prepare.py có điểm thay detector. Detector thực phải trả hộp mặt cùng hệ tọa độ camera, kiểm tra tốc độ, chất lượng crop và ảnh IR thực; cần huấn luyện/đánh giá lại nếu cách crop hoặc camera thay đổi.

## Nguồn

- [DROZY, dữ liệu và bài báo](https://orbi.uliege.be/handle/2268/191620); README và thỏa thuận sử dụng nằm trong data/DROZY.
- [InterpretableCNN](https://github.com/cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN): tham khảo; chưa chạy mạng EEG này.
- [SACD](https://github.com/SPIresearch/SACD): tham khảo nguyên lý EEG→IR; không tái lập sleep staging/S³VE.
- [ESP-DL](https://github.com/espressif/esp-dl), [lượng tử hóa chính thức](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html): công cụ ESP-PPQ thật, target esp32p4, CPU.
