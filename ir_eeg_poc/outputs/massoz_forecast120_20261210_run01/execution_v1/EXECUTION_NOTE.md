# Ghi nhận sửa bộ điều phối thực thi

Ngày 10/12/2026, khi người đầu tiên đã hoàn tất, kiểm mã và một phép thử riêng xác nhận PyTorch 2.13.0+cpu không cho gọi `set_num_interop_threads(1)` lần thứ hai trong cùng tiến trình. Hàm `run_fold()` đã khóa gọi thiết lập này khi bắt đầu mỗi người, trong khi `ProcessPoolExecutor` tái dùng tiến trình cho người tiếp theo.

Cách khắc phục chỉ thay bộ điều phối: `resume_pending.py` chạy mỗi người còn thiếu trong một tiến trình Python mới, tối đa bốn người cùng lúc kể cả các lượt cũ còn chạy. Giữ các lượt người 2–5 của tiến trình gốc, chạy tiếp người 6–14. Không đổi `train.py`, `data.py`, kiến trúc, nhãn, tập mẫu, quy tắc ngưỡng, số vòng hay số khởi tạo. Không chạy lại các kết quả đã hoàn tất và không chọn cấu hình theo điểm chấm.

Tiến trình gốc sau đó kết thúc với mã 1 và đúng lỗi `cannot set number of interop threads after parallel work has started or set_num_interop_threads called` tại `train.py:91`. Trước khi thoát, cả người 2, 3, 4, 5 đều hoàn tất ba nhánh. Lỗi xảy ra lúc bắt đầu người kế tiếp, không phải lỗi số trong mô hình đang học. Các lượt 6–14 được bộ tiếp tục xử lý; không gọi lại bộ điều phối gây lỗi.

Bộ tiếp tục kiểm mã băm nguồn trước khi khởi chạy và sau khi đủ kết quả; `verify_results.py` kiểm lại mã học đã khóa và tái tạo dự báo từ mô hình lưu. Nhật ký từng người tiếp tục ở `execution_logs/`; trạng thái ở `resume_progress.json`. Chỉ khi đủ 39 kết quả người–nhánh và 26 tệp trọng số mạng mới tạo `training_completion.json` để mở bước tổng hợp, kiểm cuối và xuất báo cáo.

Sau khi đủ 39 kết quả, bước phân tích chạy xong nhưng bước kiểm cuối nạp nhầm tệp `analyze.py` của thư mục công cụ camera do trùng tên mô-đun. Đã sửa riêng `verify_results.py` để nạp đúng tệp phân tích mới bằng đường dẫn đầy đủ; chạy lại bước kiểm và xuất báo cáo, không huấn luyện lại.
