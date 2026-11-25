# Tiếp tục trên ESP32-P4

Hiện đã xuất/kiểm tra trên laptop; chưa build, flash hoặc đo trên board. Không có camera/board được xác nhận trong phiên làm việc này. Không suy latency/RAM từ kích thước model hoặc từ laptop.

Đầu vào là 5 ảnh mặt mức xám 32×32, lấy ở 0,5; 1,5; 2,5; 3,5; 4,5 giây trong cửa sổ 5 giây. Cửa sổ quan sát và thời gian tính là hai số riêng. Graph chỉ nhận ảnh, không nhận EEG.

## Bước board có thể thực hiện khi có thiết bị

1. Cài ESP-IDF ≥5.3 và ESP-DL tương thích ESP-PPQ 1.3.11. Snapshot ESP-DL đã đối chiếu ở `references/source_versions.json`. Mở terminal ESP-IDF, dùng [example test/profile chính thức](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html) và thay file mẫu bằng `outputs/deployment/A.espdl` hoặc `C.espdl`. Lần đầu dùng file có test vectors, để kiểm tra PC/chip có đồng ý không.
2. Theo example, thêm file model vào CMake với alignment mà ESP-DL yêu cầu. Đổi target thành P4, chọn flash/PSRAM đúng board. Trong thư mục example:

```powershell
idf.py set-target esp32p4
idf.py menuconfig
idf.py build
idf.py -p COM_PORT flash monitor
```

Thay COM_PORT bằng cổng USB thật của board. Đây là lệnh hướng dẫn, chưa chạy trên máy hiện tại. Không chỉ ra một cổng giả để flash. Chưa có firmware camera riêng trong PoC này vì chưa biết camera/BSP/chân nối.

3. Gọi `model->test()` và giữ log pass/fail. Nếu fail, kiểm tra phiên bản target/layout/exponent và đầu ra từng tầng; chưa đi tiếp với cảnh báo buồn ngủ.
4. Gọi `model->profile_memory()` và `model->profile_module()` theo example. Đo thêm heap internal và PSRAM trước/sau tạo model và điểm thấp nhất khi chạy, stack high-water mark. Số planner của model không bao gồm toàn bộ hệ thống/camera.
5. Sau khi test vector đạt, cấp ảnh thật. Đọc `*_inference_contract.json`: dùng đúng train_mean/train_std, thứ tự 5 ảnh, và preprocessing được chọn. Đọc shape/layout/exponent thực từ `.info` và tensor board. Với profile external, chuẩn hóa ngoài mạng rồi lượng tử hóa `q = clip(round_even(z / 2^exponent), -128, 127)`. Không mặc định input NCHW hoặc NHWC: graph có thể có Transpose trước Conv. Dùng contract cùng `.info`, không thay root ONNX cho graph selected mà giữ preprocessing cũ.
6. Đầu ra 2 logits đã lượng tử hóa: dequantize theo exponent của output, softmax, so với threshold trong contract. Không so một byte int8 trực tiếp với ngưỡng xác suất. Test một input đã biết trước khi phát cảnh báo.
7. Tìm mặt IR thực rồi crop cùng quy tắc của PoC. Dataset landmarks không tồn tại ngoài đời. Có thể thay detector qua giao diện `crop_face`; chưa có detector đã chứng minh trên P4 trong bản này.
8. Sau 10 lần warmup, đo tối thiểu 100 lần: capture, face detection, crop/resize/quantize, CNN, toàn bộ thời gian xử lý sau ảnh cuối. Lưu từng lần, trung vị/p95, clock, core, firmware commit, camera resolution/fps và các bộ đệm. Không cộng 5 giây quan sát vào benchmark CNN rồi gọi đó là inference latency. KSS không cho nhãn onset nên không đo được độ trễ cảnh báo onset.

Mẫu CSV [board_measurements_template.csv](board_measurements_template.csv) chỉ có header; không có số đo giả. Điền sau khi chạy và tạo báo cáo bổ sung.

File `.espdl` ở root deployment được chọn trên validation bằng sai lệch xác suất nhỏ nhất, không chọn bằng test. Việc xuất và mô phỏng 8-bit thành công mới chứng minh được đường chuyển đổi trên PC; P4 thực, RAM/latency và camera IR vẫn chưa được chứng minh.
