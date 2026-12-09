"""Vietnamese evidence report, with all registered arms and the unsuccessful follow-up."""
import json
from pathlib import Path
from run_evaluation import OUT,sha,dump

NAMES={
 'enrolled9_without_yawn':'9 đặc trưng, trừ mức nền cá nhân',
 'enrolled10':'10 đặc trưng, trừ mức nền cá nhân',
 'absolute10':'10 đặc trưng tuyệt đối, không trừ nền cá nhân',
 'absolute_plus_enrolled20':'Giữ cả 10 giá trị tuyệt đối và 10 độ lệch so với nền',
 'schedule_only':'Chỉ biết thứ tự phiên (đối chứng)',
 'schedule_plus_enrolled10':'Thứ tự phiên + 10 độ lệch camera (đối chứng)',
 'schedule_plus_absolute_enrolled20':'Thứ tự phiên + 20 giá trị camera (đối chứng)',
}

def main():
    def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
    r=read('results.json');f=read('pooled_time_results.json');qc=read('verification.json')
    fq=read('pooled_time_verification.json');cache=read('cache_comparison.json');checks=read('data_checks.json')
    solver=read('solver_audit.json');historical=read('historical_k9_replay.json');diag=read('diagnostics.json')
    extraction=read('extraction_manifest.json')
    lines=[
      'KẾT QUẢ KIỂM KSS ĐẦU PHIÊN VÀ HƯỚNG TIẾP — 08/12/2026',
      '',
      'VIỆC CẦN QUYẾT ĐỊNH TRƯỚC MẮT',
      'Giữ nhánh KSS cao/thấp để nghiên cứu cảnh báo phòng ngừa, nhưng chưa coi đây là phương án dự phòng đã được kiểm chứng. Không đưa mô hình mới hoặc ngưỡng mới vào công cụ cảnh báo thật trong lượt này.',
      'Ở mốc 2 phút, khôi phục đủ đặc trưng miệng giảm báo nhầm từ 2 xuống 1 trong 16 phiên KSS thấp, vẫn nhận đúng 12/20 phiên KSS cao. Giữ thêm giá trị tuyệt đối nhận đúng 15/20, nhưng báo nhầm 3/16. Lợi ích nhỏ và không lặp lại ở mốc 3 phút.',
      'Đã thử thêm một mô hình dùng chung mốc 2 và 3 phút; phương án này làm kết quả mốc 2 phút kém đi nên không chọn thay thế. Đây là kết quả đã chạy, không phải đề xuất chưa làm.',
      '',
      '1. CÂU HỎI, NHÃN VÀ THỜI GIAN',
      'Chỉ phân hai lớp: KSS ≤5 và KSS ≥6. KSS là điểm buồn ngủ do người tham gia tự báo. Không yêu cầu phân riêng KSS 6 với 8–9. Ngưỡng chia nhãn KSS=6 được giữ nguyên; ngưỡng trên điểm mô hình được chọn bằng người trong nhóm huấn luyện.',
      '36 phiên thuộc 14 người; 20 phiên KSS cao, 16 phiên KSS thấp. KSS trong DROZY được hỏi trước bài kiểm tra phản ứng PVT. PVT là bài đo tốc độ bấm nút khi tín hiệu xuất hiện. Mỗi phiên chỉ có một nhãn KSS; không biết KSS thật từng giây trong video.',
      '120 và 180 giây là thời gian quan sát camera trước khi đưa ra quyết định. Chúng KHÔNG phải số giây báo trước khi ngủ gật hoặc trước khi KSS tăng. Kết quả này ước lượng nhãn đầu phiên từ đoạn camera tiếp theo; chưa chứng minh cảnh báo trước một biến cố tương lai.',
      'Nhánh này không dùng nhãn khép mắt do máy gợi ý. Quyền giả định nhãn mắt đúng trong thử nghiệm trước không biến những nhãn đó thành nhãn người thật và không ảnh hưởng bảng KSS này.',
      '',
      '2. QUY TRÌNH ĐÃ CHẠY',
      'Video trước mốc cần dự đoán → lấy khoảng 12 mẫu/giây → tìm mặt bằng YuNet khoảng 6 lần/giây → tìm 68 điểm khuôn mặt bằng PFLD → tính 10 đặc trưng miệng, đầu, lông mày → gộp các cửa sổ 60 giây, bước dịch 30 giây → chuẩn hóa bằng nhóm học → mô hình hồi quy logistic → áp dụng ngưỡng đã chọn trong nhóm học.',
      'Hồi quy logistic là mô hình nhỏ biến các dấu hiệu đầu vào thành một điểm cho lớp KSS cao. Điểm này chưa được kiểm chứng như xác suất rủi ro an toàn ngoài thực tế.',
      'Mức nền miệng: trung vị 720 mẫu hợp lệ đầu tiên của phiên hiện tại. Mức nền cá nhân: trung vị ba cửa sổ hợp lệ đầu tiên của phiên sớm nhất của người đó. Không mặc định phiên lấy nền là tỉnh táo. Các phép thử tuyệt đối vẫn dùng mức nền miệng để tính tỷ lệ mở miệng, chỉ bỏ phép trừ mức nền cá nhân trên cả bộ đặc trưng.',
      f"Đã trích lại {sum(v['samples'] for v in extraction['results']):,} mẫu từ 3 phút đầu của đủ 36 phiên. Mức nền miệng hoàn thành sau {min(v['ready_s'] for v in checks['mouth_reference']):.3f}–{max(v['ready_s'] for v in checks['mouth_reference']):.3f} giây; mức nền cá nhân hoàn thành tại 120 giây cho cả 14 người. Không phiên nào bị loại khỏi hai mốc đánh giá.",
      'yawn_frac là tỷ lệ mẫu có tỷ số mở miệng lớn hơn mức nền miệng +0,15; tên cột chứa chữ yawn nhưng không phải ngáp đã được xác nhận. Không thêm xác suất mắt giả để chạy các công thức.',
      'Lần lượt giữ riêng từng người để chấm; học trên 13 người còn lại. Bên trong nhóm học lại chia ba nhóm theo người để chọn ngưỡng. Người được chấm không đi vào việc học, chuẩn hóa hoặc chọn ngưỡng. Chỉ cho phép dùng dữ liệu nền quá khứ không nhãn của chính người đó.',
      'Lượt này khôi phục công thức đặc trưng camera của Phong, nhưng dùng mô hình và cách đánh giá đầu phiên đã nêu. Không tái lập nguyên phương pháp học thầy–trò toàn phiên của kết quả lịch sử; không quy mọi chênh lệch với BA89,375% lịch sử chỉ cho thời lượng video.',
      'Mô hình cố định C=0,3; không quét nhiều kiến trúc để chọn kết quả đẹp. protocol.json được ghi trước trích đầy đủ và học. Thử dùng chung hai mốc có pooled_time_protocol.json riêng, ghi sau khi thấy giới hạn vòng chính nhưng trước khi học phương án mới.',
      '',
      '3. KẾT QUẢ VÒNG CHÍNH',
      'BA (balanced accuracy) là trung bình của tỷ lệ nhận đúng lớp cao và tỷ lệ nhận đúng lớp thấp. Ví dụ 12/20 cao và 15/16 thấp cho BA=(60%+93,75%)/2=76,875%. Bảng này tính mỗi phiên một đơn vị; không phải tỷ lệ báo nhầm mỗi giờ.',
      'Cột BA theo người cho mỗi người trọng số ngang nhau trong từng lớp trước khi lấy trung bình hai lớp, nhằm giảm ảnh hưởng của người có nhiều phiên hơn. Cột BA theo phiên là thước đo chính đã chọn trước lượt thử.',
    ]
    for t in ('120','180'):
        lines+=['',f'Mốc {int(t)//60} phút — cùng 36 phiên /14 người:',
            'Phương án | Cao nhận đúng /20 | Báo nhầm trên thấp /16 | BA theo phiên | BA theo người']
        for name in NAMES:
            v=r['checkpoints'][t]['arms'][name]['optimized']
            lines.append(f"{NAMES[name]} | {v['tp']}/20 | {v['fp']}/16 | {100*v['pooled_ba']:.3f}% | {100*v['person_ba']:.3f}%")
        lines+=['Ngưỡng cố định 0,5 (kiểm độ nhạy với cách chọn ngưỡng; không chọn hậu nghiệm để thay bảng chính):']
        for name in NAMES:
            v=r['checkpoints'][t]['arms'][name]['fixed_05']
            lines.append(f"  {NAMES[name]}: đúng cao {v['tp']}/20; báo nhầm {v['fp']}/16; BA {100*v['pooled_ba']:.3f}%.")
    lines += [
      '',
      '4. THỨ TỰ PHIÊN CÓ GIẢI THÍCH HẾT KHÔNG?',
      'Chỉ đoán phiên 2–3 là KSS cao đã nhận đúng 19/20 phiên cao, báo nhầm 5/16 phiên thấp, BA=81,875%. Đây là đối chứng chẩn đoán ảnh hưởng của lịch gây thiếu ngủ trong thí nghiệm; không phải đầu vào có thể dùng làm cảnh báo ngoài thực tế.',
      'Ở phút thứ 2, camera 10 đặc trưng và camera 20 giá trị sửa đúng 4/6 phiên mà quy tắc thứ tự đoán sai: 3-2, 3-3, 6-2, 7-2 đều có KSS thấp. Cả hai vẫn bỏ sót 13-1 có KSS cao và báo cao nhầm ở 13-2 có KSS thấp. Điều này cho thấy camera có thể phản ánh khác biệt mà thứ tự phiên không mô tả được, nhưng vẫn bỏ sót nhiều phiên cao khác.',
      'Ghép thứ tự phiên với 20 giá trị camera tại phút 2: đúng cao18/20, báo nhầm3/16, BA85,625%. So với thứ tự phiên đơn thuần, giảm hai báo nhầm nhưng thêm một bỏ sót. Phần tăng BA là3,75 điểm phần trăm; khoảng bất định95% từ−4,76 đến+12,50 điểm, có chứa0. Ở phút3, ghép lại kém đối chứng. Chưa đủ bằng chứng camera cải thiện ổn định vượt ảnh hưởng lịch thí nghiệm.',
      'Không được suy ngược rằng camera chắc chắn chỉ học lịch thí nghiệm: người tham gia có thể thực sự buồn ngủ hơn do lịch thiếu ngủ. Vấn đề là bộ dữ liệu nhỏ chưa tách chắc được hai khả năng. Chỉ có6 phiên đi ngược quy tắc thứ tự; trong đó chỉ1 phiên cao.',
      '',
      '5. NGUYÊN NHÂN VÀ GIỚI HẠN ĐÃ KIỂM',
      'Khôi phục trích xuất không giải thích việc mô hình10 kém ở phút3: nhánh9 trích lại cho đúng toàn bộ quyết định của nhánh9 cũ ở cả hai mốc. Sai khác điểm lớn nhất khoảng0,00102 ở phút2 và0,00066 ở phút3.',
      'Thêm dấu hiệu mở miệng có ích ở phút2 cho một phiên thấp, nhưng ở phút3 làm mất ba lần nhận đúng phiên cao so với nhánh9. Chỉ11/36 phiên có giá trị mở miệng khác0 ở phút2,13/36 ở phút3. Không thể xem mỗi lần thêm dấu hiệu là tăng thông tin hữu ích ổn định.',
      'Mức nền không chắc là lúc tỉnh: 9-2 và13-1, hai phiên lấy nền sớm nhất, đều KSS6. Giữ thêm giá trị tuyệt đối sửa trường hợp9-2 tại phút2 nhưng vẫn bỏ sót13-1; phút3 lại đổi chiều. Với hai trường hợp này chưa đủ kết luận rằng bỏ phép trừ nền sẽ giải quyết được vấn đề.',
      'Mô hình tuyệt đối đơn thuần báo nhầm9/16 ở phút2; vì vậy bỏ toàn bộ chuẩn hóa theo người không phải giải pháp tốt trong phép thử này. Ghép tuyệt đối+độ lệch có đánh đổi tốt hơn tại phút2 nhưng không ổn định ở phút3.',
      'Có36 nhãn phiên, không phải hàng chục nghìn nhãn độc lập. Các mẫu video chỉ giúp mô tả36 phiên. Thêm đặc trưng hoặc dùng nhiều mốc không tạo thêm người hay thêm nhãn tự báo độc lập.',
      'Các người này đã xuất hiện trong quá trình phát triển trước đây. Việc giữ riêng người trong từng lượt học là cần thiết nhưng không biến họ thành tập người mới hoàn toàn. Các khoảng bất định là thăm dò, tính từ5.000 lần lấy lại mẫu theo người trên các dự đoán đã có; không học lại mô hình mỗi lần và không hiệu chỉnh cho việc thử nhiều phương án.',
      '',
      '6. THỬ THÊM MÔ HÌNH DÙNG CHUNG HAI MỐC — ĐÃ HOÀN THÀNH',
      'Dùng cả đầu vào120 và180 giây của nhóm huấn luyện cho một mô hình20 giá trị. Tổng trọng số hai mốc của một phiên vẫn bằng một phiên. Cả hai mốc của người đang được chấm đều bị loại khỏi học và chọn ngưỡng. Đây vẫn là36 nhãn,72 lượt mô tả có liên hệ với nhau.',
    ]
    for t,v in f['checkpoints'].items():
        q=v['optimized'];lines.append(f"Mốc {int(t)//60} phút: nhận đúng {q['tp']}/20 cao, báo nhầm {q['fp']}/16 thấp, BA={100*q['pooled_ba']:.3f}%. Sửa các lỗi {', '.join(v['fixed_errors']) or 'không có'}; tạo lỗi mới {', '.join(v['new_errors']) or 'không có'} so với mô hình20 học riêng từng mốc.")
    lines += [
      'Kết luận vòng thêm: không chọn thay thế. Tại mốc chính2 phút, đúng cao giảm15→13 và báo nhầm tăng3→4. Mốc3 phút giảm được một báo nhầm nhưng không bù được sự giảm ở mốc chính. Không tiếp tục quét thêm biến thể trong lượt này.',
      '',
      '7. HƯỚNG TIẾP VÀ ĐIỀU KIỆN ĐI TIẾP',
      'Ứng viên gọn để giữ làm mốc nghiên cứu: quyết định KSS hai lớp tại120 giây với10 đặc trưng trừ nền. Nếu muốn ưu tiên ít bỏ sót hơn, giữ thêm ứng viên20 giá trị, nhưng phải chấp nhận số báo nhầm đã đo là3/16 thay vì1/16. Đây là hai ứng viên kiểm tiếp, chưa có mô hình được duyệt để cảnh báo thật.',
      'Trước khi ghép lại với dự báo PVT, cần kiểm ứng viên đã khóa trên dữ liệu độc lập có KSS thấp lẫn cao tại cùng thời điểm/lịch tương đương, gồm cả người bắt đầu đã cao và người hồi tỉnh. Nếu chỉ dùng dữ liệu cũ, chỉ gọi kết quả là thăm dò; không coi tiếp tục chỉnh ngưỡng trên chính36 phiên là xác nhận mới.',
      'Để kiểm sự thay đổi trong phiên cần KSS hỏi đúng các mốc liên quan; để kiểm phản ứng tương lai cần camera và thời gian trả lời PVT đồng bộ. Chỉ quay biểu cảm không cung cấp hai loại nhãn đó. Lượt này không yêu cầu người dùng duyệt video hay quay thêm; phần dữ liệu bổ sung là nhu cầu xác nhận về sau, chưa được thực hiện.',
      'Nhánh dự báo tương lai giữ mốc F_MEAN và kết luận lượt trước: trên235 cửa sổ có51 đoạn phản ứng chậm tương lai, nhận đúng35 và báo nhầm64/184. Mục tiêu là phản ứng trung bình≥450ms trong[t+30,t+60), không phải ngủ gật được xác nhận. Không thay nhánh này bằng KSS để tuyên bố đã dự báo tương lai tốt hơn.',
      'Lượt này đã trả lời hai hướng đáng thử: khôi phục đủ đặc trưng và giữ dấu hiệu tuyệt đối. Cả hai cho tín hiệu nhỏ tại2 phút, chưa đạt cải thiện chắc chắn hoặc ổn định. Thêm thầy EEG/EOG chưa được chạy lại vì chưa giải quyết các giới hạn nhãn, lịch thí nghiệm và số người nêu trên.',
      '',
      '8. KIỂM CHỨNG, TÍNH NGUYÊN VẸN VÀ TÁI HIỆN',
      f"6 kiểm thử tình huống đạt; {qc['raw_prefix_causal_checks']} phép cắt/đổi dữ liệu tương lai đạt; {qc['formula_checks']} cửa sổ khớp đúng công thức camera gốc. Bản trích10 giây độc lập khớp hoàn toàn đoạn tương ứng trong bản180 giây.",
      f"Vòng chính:{qc['outer_folds']} lượt giữ riêng người,{qc['inner_split_replays']} ranh giới học/chọn ngưỡng,{qc['threshold_replays']} ngưỡng và{qc['metric_replays']} bảng số được kiểm lại. Vòng thêm:{fq['outer_folds']} lượt giữ riêng người,{fq['inner_folds']} ranh giới bên trong,{fq['threshold_replays']} ngưỡng và{fq['metrics_replays']} bảng được kiểm lại.",
      f"{qc['protected_files_unchanged']} tệp nguồn, đầu vào, báo cáo cũ và mã nền còn khớp mã kiểm nội dung SHA-256.36 tệp trích mới cũng khớp hồ sơ. Vòng thêm giữ nguyên{fq['earlier_run_files_unchanged']} tệp kết quả đã có của vòng chính.",
      'Trọng số YuNet/PFLD khớp mã kiểm của nguồn lịch sử. Phiên bản thư viện xử lý ảnh khác;180 cửa sổ trích lại không hoàn toàn trùng từng số thực với bộ nhớ đặc trưng cũ. Chênh lớn nhất0,001414 độ ở độ dao động nghiêng đầu; yawn_frac và nod_rate trùng hoàn toàn. Không gọi đây là bản tái tạo từng bit của quy trình lịch sử.',
      f"Có cảnh báo độ chính xác số trong2 phép học đối chứng thứ tự (lặp lại ở hai mốc). Đã kiểm bằng bộ giải Newton cho đúng cùng hàm mục tiêu và trọng số; mọi phép học Newton hội tụ, sai khác điểm lớn nhất{solver['maximum_probability_difference']:.3g}, không đổi quyết định nào. Kết quả gốc được giữ nguyên.",
      '784 phép học vòng chính +56 vòng thêm;112 phép học bổ sung chỉ để kiểm tính ổn định số. Những lần học này không phải các tập dữ liệu độc lập. Tất cả phân tích do một assistant thực hiện; sáu tiến trình trích video không phải sáu agent độc lập.',
      '',
      'Tệp chính: protocol.json; data_checks.json; cache_comparison.json; historical_k9_replay.json; results.json; diagnostics.json; solver_audit.json; verification.json; pooled_time_protocol.json; pooled_time_results.json; pooled_time_verification.json; summary.json.',
      'Mã: D:/test_cam/ir_eeg_poc/tools/kss_causal_prefix/.',
      'Báo cáo kết hợp KSS/PVT trước: D:/test_cam/ir_eeg_poc/outputs/kss_future_combination_20261208_run01/KET_QUA_VA_HUONG_TIEP.txt.',
      'Tài liệu nghiên cứu và kiểm nhãn trước: D:/test_cam/ir_eeg_poc/plans/20261208_current_kss_future_pvt_review/.',
    ]
    report='\n\n'.join(lines)+'\n'
    # Keep numeric terms readable in the longer Vietnamese report.
    for a,b in [('cao18/20','cao 18/20'),('nhầm3/16','nhầm 3/16'),('BA85,625%','BA 85,625%'),('là3,75','là 3,75'),
                ('định95%','định 95%'),('từ−4,76','từ −4,76'),('đến+12,50','đến +12,50'),('chứa0','chứa 0'),
                ('phút3','phút 3'),('có6 phiên','có 6 phiên'),('chỉ1 phiên','chỉ 1 phiên'),('khoảng0,','khoảng 0,'),
                ('và0,','và 0,'),('Chỉ11/36','Chỉ 11/36'),('phút2','phút 2'),(',13/36',', 13/36'),('khác0','khác 0'),
                ('đều KSS6','đều KSS 6'),('sót13-1','sót 13-1'),('nhầm9/16','nhầm 9/16'),('Có36','Có 36'),
                ('tả36','tả 36'),('có36','có 36'),('chính36','chính 36'),('từ5.000','từ 5.000'),('mô hình20','mô hình 20'),
                ('mô hình10','mô hình 10'),('nhánh9','nhánh 9'),('vào120','vào 120'),('và180','và 180'),('là36','là 36'),
                (',72 lượt',', 72 lượt'),('chính2','chính 2'),('giảm15','giảm 15'),('tăng3','tăng 3'),('tại120','tại 120'),
                ('với10','với 10'),('viên20','viên 20'),('là3/16','là 3/16'),('vì1/16','vì 1/16'),('trên235','trên 235'),
                ('có51','có 51'),('đúng35','đúng 35'),('nhầm64','nhầm 64'),('trong[t','trong [t'),('BA89,375%','BA 89,375%'),
                ('chính:196','chính: 196'),('người,588','người, 588'),('ngưỡng,196','ngưỡng, 196'),('và28','và 28'),
                ('thêm:14','thêm: 14'),('người,42','người, 42'),('trong,14','trong, 14'),('và4 bảng','và 4 bảng'),
                ('hồ sơ.36','hồ sơ. 36'),('nguyên17','nguyên 17'),('khác;180','khác; 180'),('nhất0,','nhất 0,'),
                ('trong2','trong 2'),('nhất8.','nhất 8.'),('kiểm lại.36','kiểm lại. 36'),('+56','+ 56'),(';112','; 112')]:
        report=report.replace(a,b)
    (OUT/'KET_QUA_VA_HUONG_TIEP.txt').write_text(report,encoding='utf-8')
    summary=dict(status='complete',date='2026-12-08',scope='Binary pre-session KSS from causal early camera prefixes',
        sessions=36,people=14,high=20,low=16,raw_samples=sum(v['samples'] for v in extraction['results']),
        primary_checkpoint_s=120,secondary_checkpoint_s=180,proven_future_lead_seconds=None,
        main_tables={t:{n:v['optimized'] for n,v in rr['arms'].items() if n in NAMES} for t,rr in r['checkpoints'].items()},
        followup_tables={t:v['optimized'] for t,v in f['checkpoints'].items()},
        conclusions=['Mouth feature helps one negative at120s but loses3positive detections at180s',
            'Absolute+enrolled20 trades extra sensitivity for false positives at120s and degrades at180s',
            'Camera corrects4of6 schedule-discordant sessions at120s but misses high sessions elsewhere',
            'Schedule-plus-camera20 BA gain at120s=3.75pp,95%conditional interval includes0; not consistent at180s',
            'Shared-time follow-up not adopted:120s gets worse',
            'No new external validation or prospective lead-time claim'],
        decision='Retain fixed120s enrolled10 and absolute+enrolled20 as exploratory candidates; no model promotion; future F_MEAN baseline unchanged',
        next_priority='Independent people and schedule-discordant state labels before further teacher/fusion tuning',
        no_manual_review_required=True,independent_agents_used=False,
        research_fits=840,numerical_audit_fits=112,
        verification=qc,followup_verification=fq,
        report_sha=sha(OUT/'KET_QUA_VA_HUONG_TIEP.txt'))
    dump(OUT/'summary.json',summary)
    dump(OUT/'status.json',dict(status='complete',remaining_required_work=[],model_promoted=False,
        summary=str(OUT/'summary.json'),report=str(OUT/'KET_QUA_VA_HUONG_TIEP.txt')))
    print('Wrote',OUT/'KET_QUA_VA_HUONG_TIEP.txt',flush=True)

if __name__=='__main__':main()
