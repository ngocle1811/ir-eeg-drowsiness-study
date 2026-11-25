# Nguồn đối chiếu và giới hạn

Tra cứu ngày 10/11/2026. Phần mô tả dịch vụ có thể thay đổi, kiểm lại trước khi thực sự sinh. Kế hoạch và prompt là đề xuất của trợ lý, không là tuyên bố nhà cung cấp đã kiểm cho bài toán buồn ngủ.

- [Kết quả mắt 09/11](../../outputs/eye_detail_ab_20261109_run01/KET_QUA.md): nguồn số liệu A/B và giới hạn một người của nhãn mới.
- [Quyết định người dùng](../../outputs/assisted_review_20261108/user_review_20261109/KET_QUA_VA_GOC_QUAY.md): nguồn duyệt mắt và bác bỏ gật đầu.
- [Tóm tắt nghiên cứu trước](../../reports/19_tom_tat_ket_qua_va_huong_tiep_20261106.md): thử mắt/miệng và DMD.
- [Điều kiện DMD](../../outputs/dmd_continuation_20261106_run01/READINESS.md): chưa thay hồ sơ kiểm chất lượng bằng phán đoán AI.
- [Prompt H3 cũ](../../outputs/research_execution_20261105/preparation/H3_PROMPT_VA_DUYET.md): kế thừa tách prompt khỏi nhãn và kiểm vùng cắt; bộ mới mở rộng đầu/chất lượng cho mục tiêu hiện tại.
- [Flow — tạo video](https://support.google.com/flow/answer/16353334?hl=en): đầu vào văn bản/tham chiếu/khung và lựa chọn tính năng.
- [Veo — hướng dẫn prompt](https://deepmind.google/models/veo/prompt-guide/): chủ thể, hành động, khung, ánh sáng.
- [DROZY](https://www.drozy.ulg.ac.be/): KSS theo người/phiên và dấu thời gian nguồn; không có KSS thật mỗi 5 giây từ tệp này.
- [Nghiên cứu dữ liệu sinh](https://research.nvidia.com/publication/2018-04_training-deep-networks-synthetic-data-bridging-reality-gap-domain-randomization): bằng chứng ở phát hiện vật thể, không bảo đảm hiệu quả ở buồn ngủ.

`source_snapshot.json` giữ dấu băm tài liệu cục bộ đã tham chiếu, giúp nhận biết khi nguồn đổi.
