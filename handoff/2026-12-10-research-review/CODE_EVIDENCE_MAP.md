> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Bản đồ đọc code và đối chiếu bằng chứng

Đọc hàng đầu tiên trước, sau đó đi theo câu hỏi cần kiểm. Đường dẫn đều từ gốc repo. Các báo cáo/JSON là kết quả đã lưu của lượt nghiên cứu, không phải tất cả được chạy lại lúc xuất GitHub.

| Câu hỏi | Code | Bằng chứng |
|---|---|---|
| Camera 36 số và các thầy thực sự đạt gì? | [engine.py](../../ir_eeg_poc/tools/forecast36_diagnosis/engine.py), [prepare.py](../../ir_eeg_poc/tools/forecast36_diagnosis/prepare.py), [analyze.py](../../ir_eeg_poc/tools/forecast36_diagnosis/analyze.py) | [Báo cáo căn cứ](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/BAO_CAO_CAN_CU.md), [kết quả chính](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/main/results.json), [kiểm cuối](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/final_verification.json) |
| 10 số, thứ tự cửa sổ và sáu số mắt khác nhau thế nào? | [camera.py](../../ir_eeg_poc/tools/forecast120_research/camera.py), [run_representation.py](../../ir_eeg_poc/tools/forecast120_research/run_representation.py), [run_extensions.py](../../ir_eeg_poc/tools/forecast120_research/run_extensions.py) | [Báo cáo 120 giây](../../ir_eeg_poc/outputs/forecast120_research_20261209_run01/BAO_CAO_KIEM_CHUNG.txt), [các biểu diễn](../../ir_eeg_poc/outputs/forecast120_research_20261209_run01/representation/results.json) |
| Dựng nhãn và tách người nhiều tầng đúng không? | [prepare_pvt.py](../../ir_eeg_poc/tools/forecast120_research/prepare_pvt.py), [common.py](../../ir_eeg_poc/tools/forecast120_research/common.py), [bộ dựng nhãn nguồn](../../ir_eeg_poc/outputs/brow_mouth_eye_forecast_20261206_run01/code/build_dataset.py) | [giao thức PVT](../../ir_eeg_poc/outputs/forecast120_research_20261209_run01/pvt/protocol.json), [kiểm nhóm người](../../ir_eeg_poc/outputs/forecast120_research_20261209_run01/pvt/nested_scope_audit.json) |
| EEG dài hơn, cách xáo, tỷ trọng thầy và lựa chọn mẫu? | [eeg_history.py](../../ir_eeg_poc/tools/forecast36_diagnosis/eeg_history.py), [supplement.py](../../ir_eeg_poc/tools/forecast36_diagnosis/supplement.py), [learning.py](../../ir_eeg_poc/tools/forecast36_diagnosis/learning.py) | [bảng căn cứ](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/BANG_CAN_CU.csv), [các phép so ghép cặp](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/all_paired_differences.csv) |
| KSS 120 giây khác dự báo PVT thế nào? | [bộ đặc trưng chạy trượt](../../ir_eeg_poc/tools/kss_rolling_runtime/feature_engine.py), [audit_common.py](../../ir_eeg_poc/tools/kss_stability/audit_common.py) | [báo cáo chạy trượt](../../ir_eeg_poc/outputs/kss_rolling_runtime_20261209_run01/KET_QUA_VA_CACH_DUNG.md), [bản tóm tắt](../../ir_eeg_poc/outputs/kss_rolling_runtime_20261209_run01/summary.json) |
| Các sự kiện mắt, nhận xét yếu và báo động có bị đánh đồng? | [prepare_human.py](../../ir_eeg_poc/tools/forecast120_rescue/prepare_human.py), [run_events.py](../../ir_eeg_poc/tools/forecast120_rescue/run_events.py), [alarm_gap_sensitivity.py](../../ir_eeg_poc/tools/forecast120_rescue/alarm_gap_sensitivity.py) | [báo cáo nhãn](../../ir_eeg_poc/outputs/forecast120_label_rescue_20261209_run02/BAO_CAO_KET_QUA.md), [độ nhạy gộp báo động](../../ir_eeg_poc/outputs/forecast120_label_rescue_20261209_run02/alarm_gap_comparisons.csv) |
| Nhánh Phong và quan sát lâu hơn? | [Phong gốc đã dùng](../../ir_eeg_poc/plans/20261203_phong_kaggle_full_v2/original/features.py), [kế hoạch nhánh dài](../../ir_eeg_poc/plans/20261209_phong_long_context_side01/PLAN.md) | [báo cáo](../../ir_eeg_poc/outputs/phong_long_context_20261209_side01/BAO_CAO_KET_QUA.md), [kết luận](../../ir_eeg_poc/outputs/phong_long_context_20261209_side01/KET_LUAN_DE_XUAT.md) |
| Massoz có cùng bài toán và đầu vào hợp lệ không? | [kiến trúc chuyển sang Python](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/massoz_models.py), [data.py](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/data.py), [train.py](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/train.py) | [giao thức thực thi](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/GIAO_THUC_DA_KHOA.md), [ghi nhận sửa điều phối](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/EXECUTION_NOTE.md), [mốc chép](SNAPSHOT_STATUS.json) |
| Kế hoạch xác nhận độc lập có đúng đích? | [kế hoạch UL-DD](../../ir_eeg_poc/plans/20261210_ul_dd_evaluation_update/KE_HOACH_DANH_GIA_UL_DD.md), [giao thức nháp](../../ir_eeg_poc/plans/20261210_ul_dd_evaluation_update/protocol_draft.json) | Chưa có dự đoán hoặc kết quả UL-DD trong bản này |

## Các nhánh lịch sử đã công khai

Các link dùng commit cố định để tránh nhánh thay đổi trong khi review. Đây là phần lịch sử liên quan, không thay kết quả dự báo 120 giây mới.

| Nội dung | Commit/nhánh nguồn |
|---|---|
| Camera toàn mặt v2 | [b253408 — p0–p2](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/b2534089a7666190628e5c4db405edbf69416bcd) |
| Thầy EEG v2 | [ac03279 — p3](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/ac03279e289a0b1e04540c5e0a48f69dde936378) |
| Học trò và truyền hướng dẫn v2 | [7dc98bc — p4](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/7dc98bc1a9bc8af3cd9fb9c81c45df52e0242569) |
| Chốt v2 và báo cáo cuối | [55092bf — p6](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/55092bfac3bf57eed15f8ef4aa9d00eb3dcb4090) |
| Bàn giao báo cáo 07/12 | [8bb7b8b](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/8bb7b8b190ceb8bb780916fab391f13c0f20dd13) |
| Bàn giao hướng dự báo 09/12 | [b81b244](https://github.com/ngocle1811/ir-eeg-drowsiness-study/tree/b81b244431e19bcab7d873d021897e9fcfd9ea3d) |
