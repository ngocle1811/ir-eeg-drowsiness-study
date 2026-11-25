# Từ điển dữ liệu và schema v1

Việc cần làm: trao đổi bằng JSON xuất từ ứng dụng. Không sửa các mã/dấu nhận biết bằng tay. Không có CSV làm bản sao chính vì mất lịch sử, khoảng rà và các cờ biên.

Schema là quy định cấu trúc bản ghi. Phiên bản hiện tại schema_version=1, app_version=0.1.0, protocol_version=protocol_v0, time_map_version=source_elapsed_v1. Mã băm SHA-256 là dấu nhận biết nội dung, không chứng minh nhãn đúng.

| Thành phần | Trường và ý nghĩa |
|---|---|
| Dataset | dataset_id; manifest_version; dataset_hash là SHA-256 của JSON chuẩn hóa bỏ chính dataset_hash; protocol_sha256; source_hashes(video,timestamps,interp_indices); player_sha256; map_sha256; task_assignments; observer_tasks mặc định rỗng |
| Reviewer | reviewer_id A/B/COORD cố định; workspace_id UUID, là mã duy nhất cho kho. Cả hai gói cùng dataset_hash, khác workspace_id |
| Session | id giả danh; role pilot/practice; duration giây nguồn hợp lệ; sync_status; đường dẫn tương đối source_file và player_file |
| Time map | decoded_id bắt đầu 0 theo thứ tự giải mã; interp_index bắt đầu 1, kiểm từ miền chỉ số thực; source_seconds=elapsedtime/1000; original_pts giây MP4 gốc; original_pts_ticks và original_time_base để giải mã; player_pts giây trong MP4 xem; missing_ranges và leading_unobserved |
| Rating | id UUID; task_id (mã phiên + đoạn); session_id; reviewer_id; scale_type observation hoặc kss_observer_estimate; value O0/O1/O2 hoặc số 1–9 hoặc unknown hoặc null; unknown_reason; target_start/end; context_start/end; status draft/completed; needs_review; notes; future_exposure; revision; created_at/updated_at UTC; protocol_version; sync_status; forecast_training_eligible=false |
| Event | id UUID; session_id; reviewer_id; type eye_closed/yawn/head_nod/blur/eye_occluded/face_turned/face_missing; side left/right/both/unknown/not_applicable; start/end giây nguồn; onset_frame/offset_frame chỉ số giải mã 0; onset_mp4/offset_mp4 giây bản xem; onset_original_mp4/offset_original_mp4 giây nguồn nén; confidence uncertain/clear; uncertain_onset/offset; left_censored/right_censored; status candidate/confirmed/cancelled; duration_seconds; notes; revision; created_at/updated_at UTC |
| Coverage | id UUID; session_id; start/end giây nguồn; status reviewed/unobservable/unreviewed/cancelled; quality adequate/limited/unobservable; reviewer_id; revision; created_at/updated_at UTC. Các hàng coverage là reviewed_ranges. Khoảng chưa có hàng là chưa rà. Thống kê phạm vi dùng hợp các khoảng reviewed/unobservable, không đếm chồng hai lần; không kết luận vùng không nhìn được là không sự kiện |
| Submission | id UUID bất biến; schema/app/protocol version; dataset_id/hash; reviewer_id; workspace_id; exported_at UTC; phase progress/observation/final; snapshots records, history, exposure, progress; observation_locked; checksum là SHA-256 JSON chuẩn hóa bỏ checksum |
| Adjudication | id UUID; submission_ids hai bản nộp A/B; source_record_ids; reference_key; session_id; author; reason; value nội dung kết luận; status agreed/unresolved/unknown; revision; created_at/updated_at UTC. Bảng riêng, không cập nhật bản gốc A/B |
| History | seq tăng dần trong SQLite; id,kind,previous,current (nội dung JSON), action save/undo, at UTC. Hủy là lần sửa status=cancelled; không xóa vật lý nhãn |
| Exposure | thứ tự seq, session_id, pass, task_id, source_seconds, action open/play/replay/context, at UTC. Ghi việc mở lượt sự kiện; future_exposure vẫn giữ khi quay lại chấm mức |

Tất cả khoảng là [start,end), đơn vị giây từ mốc đầu thí nghiệm PVT được ghi trong elapsedtime. Yêu cầu 0≤start<end≤duration; không lẫn giây video với thời điểm sửa UTC (ISO 8601, ví dụ 2026-11-04T03:15:00Z). Null/chưa chấm khác unknown. Unknown cần lý do, có thể completed vì đã hoàn thành quyết định không xác định.

Khóa mức tạo snapshot bản nộp observation rồi ghi trạng thái khóa. Mở lại không xóa snapshot và giữ dấu tiếp xúc tương lai. Bản final phải đủ mức và phạm vi rà (kể cả không nhìn được) của bộ thử; điều này không chứng minh hình ảnh đầy đủ hoặc nhãn đủ tin cậy. Không tự suy nhãn tương lai âm tính.

Ghi SQLite trong transaction: một lần lưu nguyên vẹn hoặc báo lỗi, kiểm expected_revision chống hai tab ghi đè. Import xem trước rồi kiểm lại trong lúc nhập; trùng ID + checksum thì không nhân đôi, cùng ID khác checksum hoặc cùng nhãn khác nội dung thì từ chối. Kho A không nhập B; điều phối lưu snapshot trong submissions, không hợp nhất vào records nhãn. Phiên bản/dataset/hash sai bị từ chối, không ép chuyển đổi. Sao lưu dùng Connection.backup của SQLite.

Nguồn kỹ thuật đã tham khảo: Python sqlite3 Connection.backup (https://docs.python.org/3.12/library/sqlite3.html#sqlite3.Connection.backup), PyAV containers (https://pyav.org/docs/stable/api/container.html), requestVideoFrameCallback (https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback), Python embedded Windows (https://docs.python.org/3.12/using/windows.html#the-embeddable-package). Trình phát không tự bảo đảm từng khung: nút biên chỉ mở sau khi ảnh gốc đã giải mã và hiển thị.
