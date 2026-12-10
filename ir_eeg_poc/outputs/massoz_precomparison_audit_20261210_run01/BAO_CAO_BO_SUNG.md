> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Bổ sung Massoz và hai kiểm chứng A/B — 10/12/2026

**Kết luận dùng ngay:** Có thêm bằng chứng rằng quy tắc kiểm mốc kích thích cần được rà lại. Chưa tách được tác động của đồng bộ khỏi tác động mất mẫu/thay thành phần học. Các nhãn trong lô nhỏ tính đúng từ nhật ký phản ứng; điều đó không chứng minh mọi mốc đo vật lý đều đúng. Kết luận về lợi ích chưa ổn định của thầy trong báo cáo cũ vẫn giữ nguyên.

Đã hoàn tất phần được phép làm không cần huấn luyện: kiểm mã và dự báo A/B, chuẩn bị C, đối chiếu 16 trường hợp với dữ liệu gốc, đọc bài và mã Massoz. **Không huấn luyện, không chạy prepare.py, không sửa dữ liệu nguồn hoặc kết quả cũ.**

## Những bằng chứng đã có và phần được bổ sung

| Nội dung | Tình trạng hiện tại | Minh chứng và phần còn thiếu |
|---|---|---|
| A/B: học lại sau lọc, chấm cùng tập | Đã có đầy đủ cho phép so này | [Mã lượt cũ](../forecast36_diagnosis_20261210_run01/code_snapshot/run.py), [bảng cũ](../forecast36_diagnosis_20261210_run01/matched_cohort_metrics.csv). Mới đối chiếu thành viên từng lượt, dự báo và ngưỡng; không học lại. |
| A/B: cùng người ở vòng chọn ngưỡng | Đã kiểm tra | [Kiểm tra tái sử dụng](check_reuse.py), [ngưỡng từng người](A_threshold_audit.csv). Mới chọn lại ngưỡng A chỉ từ các hàng đạt đồng bộ của người học. |
| C: bỏ nhóm khác tương đương | Chưa kiểm chứng hiệu quả | [Danh sách từng lượt](C_manifests.json), [khả năng cân bằng](C_feasibility.csv). Ghép đầy đủ không khả thi; **chưa thực hiện vì cần huấn luyện**, và còn phải xử lý thiết kế đối chứng. |
| Đổi nhãn, xáo hướng dẫn, EEG 120 giây, mở rộng mẫu | Đã có trong phạm vi các cấu hình cũ | [Kiểm tra cuối cũ](../forecast36_diagnosis_20261210_run01/final_verification.json), mã hiện tại khớp bản lưu. Không chạy lại các thử nghiệm này. |
| Nhãn và thời gian toàn tập | Đã có một phần bằng chứng gốc | [Đồng bộ](../camera_eeg_target_study_20261125_run01/sync_audit.csv), [nhãn 217 hàng](../forecast36_diagnosis_20261210_run01/common217_reaction_audit_v2.csv). Mới truy ngược 69 phản ứng của 16 trường hợp. |
| Xem mắt gắn đúng trường hợp dự báo | Mới hoàn tất lô nhỏ, nhận xét máy | [16 trường hợp đã chốt](B_selection_locked.json), [nhận xét](B_case_assessments.json). Gói ảnh cũ có một đoạn giao với lô này; phiếu cũ vẫn chờ người duyệt. Chưa kiểm toàn bộ video. |
| Massoz nguyên bản và khả năng điều chỉnh | Đã đọc bài, đối chiếu mã | [Ghi chú Massoz](MASSOZ_DA_DOC.md), [thiết kế so sánh](PHUONG_AN_SO_SANH.md). Chưa triển khai bộ đo khoảng cách mí, chưa học mô hình Massoz. |

Phạm vi tìm kiếm gồm công cụ hiện tại, các thư mục outputs và handoff; [danh sách tìm được](search_sync_evidence.txt). Các báo cáo lỗi camera trước đây chủ yếu đối chiếu số và điểm dự báo, không thay thế duyệt ảnh nguồn. Tệp duyệt giao diện KSS cũng không phải kiểm đúng/sai bộ đọc mắt.

## Kiểm chứng A — Đồng bộ hay mất mẫu chậm?

Tập đánh giá chung có **189 khoảng, 26 chậm, 163 không chậm, 14 mới chuyển chậm**. Mỗi lượt giữ một người ngoài cả học và chọn ngưỡng. A học từ dữ liệu ban đầu; B đã học lại sau loại nhóm không đạt đồng bộ. Chỉ tái sử dụng dự báo của hai lượt này.

| Cách chấm | Phát hiện chậm | Báo nhầm | Mới chuyển chậm | AUC |
|---|---:|---:|---:|---:|
| A, ngưỡng đã lưu | 11/26 | 29/163 | 3/14 | 0,669 |
| B, ngưỡng đã lưu | 2/26 | 29/163 | 1/14 | 0,499 |
| A, cùng tập chọn ngưỡng đạt đồng bộ với B | 11/26 | 28/163 | 3/14 | 0,669 |
| B, cùng tập chọn ngưỡng | 2/26 | 29/163 | 1/14 | 0,499 |

AUC đo khả năng xếp hạng điểm; 0,5 là mức ngẫu nhiên theo chỉ số này, không phải tỷ lệ phát hiện. Ngưỡng vẫn tối đa hóa phát hiện trong điều kiện báo nhầm ≤20% ở vòng người học; không ép đạt 20% trên người đánh giá. [Số liệu](A_metrics.csv), [từng dự báo](A_common_predictions.csv).

Chênh lệch không đồng đều giữa người: 9 phát hiện mất đi tập trung ở người 4 (6→1), 14 (3→0) và 6 (1→0). Chỉ 8 người có khoảng chậm trong tập 189. [Bảng theo người](A_by_person.csv).

**C không cân bằng đầy đủ:** Không lượt ngoài nào trong 13 lượt có thể bỏ nguyên nhóm phiên khác mà khớp số khoảng và số chậm; cũng không lượt nào khớp số chậm/không chậm theo cùng người. Nếu chỉ ghép từng khoảng theo hai lớp, làm được 11/13 lượt, nhưng nhóm bỏ trải ra 7–9 người và 8–11 phiên, khác B chỉ 3–4 người/phiên. Hai lượt còn lại: giữ người 4 thì cần bỏ 21 khoảng chậm nhưng chỉ có 17 ứng viên; giữ người 14 thì chỉ có 20. Trong 39 nhóm học vòng trong, chỉ 24 nhóm đủ ghép số lượng hai lớp.

Đã lưu danh sách ứng viên yếu hơn ở nơi khả thi; **không coi chúng là đối chứng tương đương hoặc kết quả C**. Kết quả hiện tại chứng minh thay tập học làm giảm điểm trên tập chung, chưa xác định nguyên nhân là đồng bộ.

## Kiểm chứng B — Đối chiếu dữ liệu gốc

Lô đã khóa trước khi xem ảnh gồm **16 khoảng của 10 người**: 4 phát hiện đúng, 4 bỏ sót, 4 báo nhầm, 4 nhận đúng không chậm; có 4 nhãn nhạy và đủ bốn phiên bị loại. Đây là lô tìm nguyên nhân, không dùng để ước lượng độ đúng toàn bộ dữ liệu.

- **Nhãn:** 69 phản ứng khớp nhật ký gốc; 16/16 nhãn khớp phép tính trung bình ≥450 mili giây, chọn kích thích từ t+30, phản ứng hoàn tất trước t+60, ít nhất 3 phản ứng và mỗi phản ứng ≥100 mili giây. Không xóa phản ứng dài. Ví dụ 6-2 tại t=480 có trung bình 453,2 mili giây, rất gần ngưỡng.
- **Mắt và đặc trưng:** xem 48 khung ảnh cùng vùng mắt đúng hình học bộ đọc; tất cả chỉ số khung và mốc giây khớp bảng thời gian nguồn. Sáu số mắt tái tính khớp hoàn toàn. Tái sử dụng kiểm chứng 217 bộ 30 số camera chỉ dùng quá khứ và kiểm tín hiệu EEG đã có. Độ phủ mắt trong lô là 95,6–99,9%; độ phủ không nói bộ đọc nhận đúng mí.
- **Thời gian:** 48 mốc camera lệch cạnh đồng bộ gần nhất tối đa 11,64 mili giây; mốc phản ứng trong lô lệch tối đa 5,36 mili giây. Tuy nhiên 3 mốc kích thích thuộc hai khoảng ở 7-3 và 9-3 lệch lần lượt khoảng 160,5; 1.204,1; 1.562,9 mili giây.
- **Phát hiện bổ sung:** [sóng PVT gốc](media/PVT_trigger_discrepancies.png) tăng chậm qua +2000 trước mốc kích thích trong nhật ký. Vì mã kiểm đồng bộ dùng lần vượt ngưỡng này, nó có thể bắt biến thiên nền thay cho kích thích. Đây là bằng chứng trực tiếp về bất nhất giữa nhật ký và cách dò cạnh; chưa xác nhận đồng hồ hay camera lệch hơn một giây, cũng chưa xác định nhật ký sai.
- **Ảnh cần xem thêm:** một số ảnh có điểm nhắm cao nhưng mí còn khó phân biệt hé nhỏ với khép, như 5-1, 6-2, 9-3 và 10-1. Ghi “chưa đủ bằng chứng”, chưa gọi là lỗi nhãn hoặc lỗi bộ đọc chắc chắn. Ảnh thưa không xác nhận chớp, thời lượng nhắm hay ngủ sinh lý.

[69 phản ứng và sai lệch](B_reactions.csv) · [48 khung và điểm mắt](B_frames.csv) · [phân loại từng trường hợp](B_case_assessments.json).

Các nhóm nhận xét có thể giao nhau: bất nhất thời gian có bằng chứng; nhãn nhạy nhưng tính đúng quy tắc; dự báo sai chưa tìm ra nguyên nhân; trạng thái mí chưa đủ rõ. Tất cả là **nhận xét của máy**, không có nhãn mới do người thật xác nhận. Đã xem lại gói ảnh cũ S2C07: có vùng bàn tay che mắt/không tìm thấy mặt; không nâng các gợi ý của gói đó thành nhãn người.

## Việc còn thiếu và kết luận dùng trong đồ án

Trước một lượt học tiếp, cần chốt cách xác định mốc kích thích khi tín hiệu nền trôi, kiểm lại nhóm phiên nghi vấn và thiết kế lại C. Không tự đổi ngưỡng dò cạnh dựa trên điểm mô hình. Nếu đổi tập đủ điều kiện, tạo phiên bản dữ liệu mới và áp dụng giống nhau cho mọi mô hình. So Massoz với camera 36 số theo [phương án riêng](PHUONG_AN_SO_SANH.md).

> Trên dữ liệu phát triển, việc loại các phiên không đạt tiêu chí đồng bộ hiện tại làm giảm khả năng phát hiện phản ứng chậm dù chấm trên cùng tập. Tuy nhiên, phép loại này đồng thời thay đổi mạnh thành phần mẫu, và chưa xây dựng được đối chứng cân bằng đầy đủ. Đối chiếu dữ liệu gốc cho thấy nhãn trong lô kiểm tra khớp quy tắc tính, đồng thời phát hiện hạn chế của cách xác định mốc kích thích bằng ngưỡng cố định. Do đó chưa có căn cứ quy kết kết quả cho riêng lỗi đồng bộ, sai nhãn hoặc việc thầy không có thông tin hữu ích. Lợi ích ổn định của học từ thầy vẫn chưa được chứng minh.

Không dùng lô đã xem để chỉnh mô hình rồi gọi lần chấm lại là xác nhận độc lập. 13 người của nghiên cứu đã được dùng phát triển nhiều lần; cần người mới để xác nhận khả năng khái quát.

Tính toàn vẹn và các điều kiện không huấn luyện được ghi tại [kiểm tra cuối](final_verification.json).
Một lưu ý về độ nhạy nhãn: trường hợp 9-3 tại t=540 chỉ có 3 phản ứng. Bỏ một phản ứng sẽ còn 2, không đủ điều kiện tạo nhãn thay thế; phép bỏ ở đây chỉ mô tả độ nhạy số học.
