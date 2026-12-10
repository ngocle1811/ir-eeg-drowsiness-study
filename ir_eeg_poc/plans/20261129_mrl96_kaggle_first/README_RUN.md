# Hướng dẫn chạy MRL 96×96 trên Kaggle GPU bằng lệnh (`kaggle.json`)

Thư mục này chứa trọn bộ mã nguồn tự chạy cho giai đoạn **F2 / V3-1**:
- `prepare_mrl96.py`: kiểm toán trùng byte + điểm ảnh trên PC và chấm lại mốc `CNN64 v2` trên đúng `19.875` ảnh `VAL` sạch (`6,58%` bỏ sót / `4,36%` FPR ở ngưỡng `0,49`).
- `train_mrl96.py`: bộ huấn luyện dùng chung PC & Kaggle GPU (tải thẳng `mrlEyes_2018_01.zip` vào `/kaggle/tmp/`, kiểm `SHA-256`, lọc 71 ảnh trùng/mâu thuẫn nhãn, loại cứng 5 người `TEST`, chạy `smoke test` 50 lô, lưu nguyên tử `best.pt` và `last.pt` để dừng–tiếp tục).
- `build_notebook.py` → `mrl96_kaggle_train.ipynb`: notebook Kaggle độc lập, sẵn sàng đẩy lên bằng CLI.
- `kernel-metadata.json`: cấu hình đẩy notebook **Private**, bật **GPU** và bật **Internet** cho tài khoản `b22dcvt377lminhngc/mrl96-eye-v31-train`.

## Bước 1 — Kiểm thử cục bộ trên PC (0 giờ GPU)
```powershell
& D:\test_cam\ir_eeg_poc\.venv\Scripts\python.exe D:\test_cam\ir_eeg_poc\plans\20261129_mrl96_kaggle_first\train_mrl96.py --self-test
& D:\test_cam\ir_eeg_poc\.venv\Scripts\python.exe D:\test_cam\ir_eeg_poc\plans\20261129_mrl96_kaggle_first\build_notebook.py
```

## Bước 2 — Đặt `kaggle.json` đúng vị trí an toàn ngoài repo
1. Mở `https://www.kaggle.com/settings` → mục **API** → bấm **Create New Token** để tải `kaggle.json`.
2. Đặt tệp đó tại: `C:\Users\ADMIN\.kaggle\kaggle.json` (**tuyệt đối không đặt vào `D:\test_cam\` và không commit lên GitHub**).

## Bước 3 — Đẩy notebook lên Kaggle chạy GPU (lượt đầu `seed 11`), theo dõi và kéo kết quả về PC
```powershell
# Kiểm tra xác thực (không in khóa bí mật)
& D:\test_cam\ir_eeg_poc\.venv\Scripts\kaggle.exe kernels list --mine

# Đẩy notebook riêng tư lên và bắt đầu chạy GPU trên Kaggle
& D:\test_cam\ir_eeg_poc\.venv\Scripts\kaggle.exe kernels push -p D:\test_cam\ir_eeg_poc\plans\20261129_mrl96_kaggle_first

# Xem trạng thái chạy (running / complete / error)
& D:\test_cam\ir_eeg_poc\.venv\Scripts\kaggle.exe kernels status b22dcvt377lminhngc/mrl96-eye-v31-train

# Sau khi status = complete, kéo toàn bộ trọng số .pt và báo cáo về PC
& D:\test_cam\ir_eeg_poc\.venv\Scripts\kaggle.exe kernels output b22dcvt377lminhngc/mrl96-eye-v31-train -p D:\test_cam\ir_eeg_poc\outputs\mrl96_kaggle_first_20261129\round1_seed11
```

## Bước 4 — Chạy tiếp `seed 29, 47` (sau khi `seed 11` ổn định)
1. Trong `run_config.json`, đổi `"seeds_round1": [11]` → `[29, 47]` (hoặc chạy tiếp từ `kernel_sources` nếu muốn gộp), chạy lại `build_notebook.py` rồi chạy `kaggle kernels push`.
2. Kéo kết quả về thư mục riêng trên PC và kiểm nạp lại trên CPU trước khi đánh giá ở M6.
