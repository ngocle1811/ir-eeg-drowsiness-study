# Bước 5 — Kiểm tra triển khai

Đầu vào: checkpoint A/C của fold 0, seed 11, chọn sẵn làm ví dụ chuyển đổi, không chọn theo điểm test. Xuất ONNX static batch=1, opset 18, kiểm tra cấu trúc bằng onnx.checker, chạy ONNX Runtime trên test fold 0 và so với PyTorch.

Kết quả thực: xem `outputs/deployment/results.json`, tóm tắt dưới đây.

```json
[
  {
    "model": "A",
    "fold": 0,
    "seed": 11,
    "window_seconds": 5,
    "threshold": 0.7,
    "parameters": 3890,
    "onnx_bytes": 17155,
    "onnx_opset": 18,
    "onnx_operators": [
      "Conv",
      "Div",
      "Flatten",
      "Gemm",
      "GlobalAveragePool",
      "Relu",
      "Sub"
    ],
    "unsupported_against_reviewed_table": [],
    "onnx_probability_max_abs_diff": 5.662441253662109e-07,
    "float_metrics": {
      "macro_f1": 0.7043896545552175,
      "balanced_accuracy": 0.7257500434448003,
      "high_recall": 0.8293736501079914,
      "false_alarm_rate": 0.37787356321839083,
      "confusion_matrix": [
        [
          433,
          263
        ],
        [
          79,
          384
        ]
      ],
      "windows": 1159
    },
    "target": "esp32p4",
    "quant_type": "w8a8",
    "calibration_windows": 128,
    "calibration_subjects": [
      2,
      4,
      7,
      9,
      11,
      12,
      13
    ],
    "board_tested": false,
    "board_latency_ms": null,
    "board_peak_ram_bytes": null,
    "face_detector_tested_on_board": false,
    "cpu_float_single_window_ms": {
      "median": 0.094600000011269,
      "p95": 0.15278500577551313,
      "iterations": 100,
      "excludes": "capture,face_detection,crop,resize,waiting_for_5s_window"
    },
    "deployment_profile": "external_normalization",
    "profile_validation_comparison": [
      {
        "profile": "external_normalization",
        "probability_mae": 0.010526344439341235
      },
      {
        "profile": "embedded_normalization",
        "probability_mae": 0.19082650443709104
      }
    ],
    "profile_selection": "minimum_validation_probability_mae; no test labels used",
    "profile_onnx_checks": [
      {
        "profile": "embedded_normalization",
        "onnx_validation_max_probability_diff": 6.556510925292969e-07,
        "operators": [
          "Conv",
          "Div",
          "Flatten",
          "Gemm",
          "GlobalAveragePool",
          "Relu",
          "Sub"
        ]
      },
      {
        "profile": "external_normalization",
        "onnx_validation_max_probability_diff": 6.556510925292969e-07,
        "operators": [
          "Conv",
          "Flatten",
          "Gemm",
          "GlobalAveragePool",
          "Relu"
        ]
      }
    ],
    "espdl_operators": [
      "Conv",
      "Flatten",
      "Gemm",
      "GlobalAveragePool",
      "Transpose"
    ],
    "selected_deployment_onnx_bytes": 16762,
    "espdl_status": "exported_and_cpu_simulated",
    "espdl_bytes": 15456,
    "int8_metrics": {
      "macro_f1": 0.7027035088347233,
      "balanced_accuracy": 0.7243132618356048,
      "high_recall": 0.8293736501079914,
      "false_alarm_rate": 0.3807471264367816,
      "confusion_matrix": [
        [
          431,
          265
        ],
        [
          79,
          384
        ]
      ],
      "windows": 1159
    },
    "int8_probability_mean_abs_diff": 0.008160656818885411,
    "int8_probability_max_abs_diff": 0.06340321898460388,
    "changed_predictions": 4,
    "seconds": 5.4786164999968605
  },
  {
    "model": "C",
    "fold": 0,
    "seed": 11,
    "window_seconds": 5,
    "threshold": 0.5,
    "parameters": 3890,
    "onnx_bytes": 17155,
    "onnx_opset": 18,
    "onnx_operators": [
      "Conv",
      "Div",
      "Flatten",
      "Gemm",
      "GlobalAveragePool",
      "Relu",
      "Sub"
    ],
    "unsupported_against_reviewed_table": [],
    "onnx_probability_max_abs_diff": 5.960464477539063e-08,
    "float_metrics": {
      "macro_f1": 0.7251486666215821,
      "balanced_accuracy": 0.7181518581961719,
      "high_recall": 0.4449244060475162,
      "false_alarm_rate": 0.008620689655172414,
      "confusion_matrix": [
        [
          690,
          6
        ],
        [
          257,
          206
        ]
      ],
      "windows": 1159
    },
    "target": "esp32p4",
    "quant_type": "w8a8",
    "calibration_windows": 128,
    "calibration_subjects": [
      2,
      4,
      7,
      9,
      11,
      12,
      13
    ],
    "board_tested": false,
    "board_latency_ms": null,
    "board_peak_ram_bytes": null,
    "face_detector_tested_on_board": false,
    "cpu_float_single_window_ms": {
      "median": 0.0961500008997973,
      "p95": 0.12215000024298202,
      "iterations": 100,
      "excludes": "capture,face_detection,crop,resize,waiting_for_5s_window"
    },
    "deployment_profile": "external_normalization",
    "profile_validation_comparison": [
      {
        "profile": "external_normalization",
        "probability_mae": 0.002203023661921056
      },
      {
        "profile": "embedded_normalization",
        "probability_mae": 0.011029363731923616
      }
    ],
    "profile_selection": "minimum_validation_probability_mae; no test labels used",
    "profile_onnx_checks": [
      {
        "profile": "embedded_normalization",
        "onnx_validation_max_probability_diff": 5.960464477539063e-08,
        "operators": [
          "Conv",
          "Div",
          "Flatten",
          "Gemm",
          "GlobalAveragePool",
          "Relu",
          "Sub"
        ]
      },
      {
        "profile": "external_normalization",
        "onnx_validation_max_probability_diff": 5.960464477539063e-08,
        "operators": [
          "Conv",
          "Flatten",
          "Gemm",
          "GlobalAveragePool",
          "Relu"
        ]
      }
    ],
    "espdl_operators": [
      "Conv",
      "Flatten",
      "Gemm",
      "GlobalAveragePool",
      "Transpose"
    ],
    "selected_deployment_onnx_bytes": 16762,
    "espdl_status": "exported_and_cpu_simulated",
    "espdl_bytes": 15456,
    "int8_metrics": {
      "macro_f1": 0.7244924412247252,
      "balanced_accuracy": 0.717438122191604,
      "high_recall": 0.44924406047516197,
      "false_alarm_rate": 0.014367816091954023,
      "confusion_matrix": [
        [
          686,
          10
        ],
        [
          255,
          208
        ]
      ],
      "windows": 1159
    },
    "int8_probability_mean_abs_diff": 0.0016468590811679238,
    "int8_probability_max_abs_diff": 0.02464824914932251,
    "changed_predictions": 8,
    "seconds": 5.145819099998334
  }
]
```

Đã gọi ESP-PPQ thật với target esp32p4, w8a8 (trọng số và activation 8-bit), CPU; calibration chỉ lấy cửa sổ train. Export test input/output từ ảnh train thật. Khi thành công, đánh giá lại bằng TorchExecutor của ESP-PPQ trên chính test fold 0, giữ nguyên ngưỡng từ validation float. Đây là mô phỏng lượng tử hóa trên laptop, chưa đo/chứng minh firmware trên chip cho cùng kết quả. Chưa chuyển đổi tất cả checkpoint của 3 folds/2 seeds.

Các phép toán được đối chiếu bảng hỗ trợ chính thức ESP-DL; chuyển đổi thực còn kiểm tra ràng buộc graph. File .espdl có cấu trúc và padding nên kích thước không đơn giản bằng số tham số × 1 byte. Kích thước tệp là flash/storage, khác RAM chạy: còn activation, input 5 ảnh, scratch buffer, planner, camera buffer, detector, runtime/RTOS. Không dùng kích thước tệp làm số đo RAM. `.info` và contract ghi layout để kiểm tra trước khi cấp input trên board.

Cửa sổ quan sát 5 giây là thời gian thu dữ liệu. `cpu_float_single_window_ms` chỉ là thời gian tính CNN trên CPU sau khi ảnh đã có sẵn, không phải thời gian ESP32-P4; không gồm camera/tìm mặt. Chưa có số đo P4, không suy từ thông số CPU laptop. Nhãn KSS theo phiên không cho biết thời điểm buồn ngủ bắt đầu, nên không thể đo độ trễ phát hiện onset.

Chưa xác nhận board P4/camera trong phiên này; chưa có ESP-IDF ở PATH. Bước firmware/camera/đo latency/RAM thực đang bị chặn bởi thiết bị/toolchain. `deployment/README.md` có quy trình tiếp tục và mẫu CSV đo board; các ô chưa đo để trống. Không có cloud/dashboard trong bản thử nghiệm.

Hai đường chuyển đổi có cùng trọng số và cùng phép chuẩn hóa: nằm trong ONNX hoặc tính bên ngoài trước input. Cả hai được calibration bằng train; chọn đường có sai lệch xác suất trung bình nhỏ nhất trên validation, rồi mới đánh giá test. Không thay threshold theo test. Contract của file .espdl được chọn có thể khác root ONNX: dùng selected_onnx và board_preprocess trong contract. Mean/std không được fit lại. Đây là lựa chọn cho triển khai, không thay mô hình A/C hoặc ngân sách huấn luyện.

<!-- beginner-explanation -->
Giải thích dễ hiểu: ONNX là định dạng trao đổi mạng để công cụ khác đọc; .espdl là định dạng model ESP-DL chạy trên chip. Lượng tử hóa 8-bit biểu diễn số bằng ít mức hơn (int8 có 256 giá trị), giúp tiết kiệm nhưng có làm tròn/bão hòa và có thể đổi dự đoán gần ngưỡng. Calibration dùng ảnh train để chọn thang lượng tử, khác huấn luyện lại trọng số. Ví dụ file model 16 KB không có nghĩa chỉ cần 16 KB RAM: còn ảnh đầu vào, kết quả giữa các tầng và camera. Số RAM/latency chip chưa đo được ghi rõ là chưa đo.
