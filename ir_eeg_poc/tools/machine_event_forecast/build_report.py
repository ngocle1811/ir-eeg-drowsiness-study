from core import *
import html
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'camera':'Chỉ camera','camera_eog':'Camera + điện nhãn đồ',
    'camera_eeg_all':'Camera + EEG đủ 5 kênh','camera_eeg_no_fz':'Camera + EEG bỏ kênh trán',
    'camera_eeg_no_fz_shuffled':'Camera + EEG bỏ kênh trán, xáo'}

def main():
    r=read(RUN/'results.json'); a=read(RUN/'data_audit.json')
    v=read(RUN/'verification.json'); wave=read(RUN/'wave_cache_verification.json')
    assert v['all_passed'] and wave['all_passed']
    table=[]
    for m,x in r['methods'].items():
        q=x['operating_points']['5']
        table.append([NAMES[m],f"{q['hits']}/{q['events']}",str(q['false_alarms']),
            f"{q['false_alarms_per_proxy_hour']:.2f}",str(q['unknown_observation_alarms']),
            str(q['ongoing_alarms']+q['excluded_event_or_guard_alarms'])])
    text=[
        'DỰ BÁO SỚM VỚI NHÃN MÁY — PHÉP THỬ NGÀY 07/12/2026',
        '',
        'Đã thực hiện theo yêu cầu không duyệt thêm: dùng sự kiện do máy tạo làm đáp án giả định. Kết quả chưa đạt cảnh báo sớm ổn định. Không cần coi các gợi ý là nhãn người thật để chạy phép thử này; phiếu A/B và lịch sử duyệt được giữ nguyên.',
        '',
        'Ở mức thử cho phép tối đa 5 đợt báo không khớp mỗi giờ âm máy trong nhóm chọn ngưỡng, camera báo trước được 5/70 đợt đủ điều kiện, bỏ sót 65. Thời gian báo trước trung vị 3,722 giây, từ 2,021 tới 6,594 giây. Chỉ 1/70 đợt được báo trước ít nhất 5 giây. Toàn bộ 5 đợt thuộc người 14; bỏ người này khỏi bảng chấm còn 0/41. Đây chưa phải kết quả dùng được trên người khác.',
        '',
        'Camera phát 11 đợt cảnh báo: 5 khớp sự kiện máy, 2 không khớp trên phần thời gian âm máy, 1 thiếu quan sát tương lai và 3 thuộc vùng bảo vệ hoặc sự kiện không đủ điều kiện chấm. Không giấu 4 đợt ngoài phạm vi chấm vào số báo đúng hoặc số báo nhầm. Hai đợt không khớp trên khoảng 2,562 giờ âm máy tương ứng 0,78/giờ; đó không phải giờ âm đã được người xem xác nhận.',
        '',
        'Khi chọn ngưỡng chặt hơn với mục tiêu tối đa 1 báo không khớp/giờ ở nhóm trong, cả 5 nhánh đều không báo trước được đợt nào trên người giữ ngoài. Số báo nhầm bằng 0 trong trường hợp máy không phát cảnh báo không phải bằng chứng máy hoạt động tốt.',
        '',
        'Bảng dưới dùng ngưỡng được chọn với mức 5/giờ ở nhóm trong; tỷ lệ thực tế trên người giữ ngoài có thể khác. Các nhánh được chấm trên cùng mốc và cùng 70 sự kiện:',
        'Phương án | Bắt được | Báo không khớp | /giờ âm máy | Báo ở vùng chưa đủ quan sát | Báo đang diễn ra/vùng loại',
        *[' | '.join(row) for row in table],
        '',
        'EEG là điện não đồ; điện nhãn đồ (EOG) ghi tín hiệu điện liên quan đến mắt. Bỏ Fz nghĩa là bỏ kênh điện cực ở vùng trán cùng mọi đặc trưng phụ thuộc kênh đó. EEG xáo lấy tín hiệu từ người khác trong nhóm học, cùng thứ tự phiên và giây tương đối, để làm đối chứng. Trong công thức và hai mức chọn ngưỡng đã thử, thêm EEG/EOG chưa tạo được cảnh báo sớm hữu ích. Không suy rộng thành mọi phương pháp EEG đều vô ích.',
        '',
        'ĐÃ CHẠY NHỮNG GÌ',
        'Giữ công thức gợi ý cũ: điểm cặp mắt từ 0,20, đỉnh từ 0,35, trạng thái ảnh sạch và khoảng mẫu không quá 0,20 giây. Quét toàn bộ cache của 33 phiên thuộc người 2–14, không mở người 1 để học. Có 3.111 gợi ý ngắn/dài, trong đó 150 đợt có hai biên quan sát được và dài ít nhất 1 giây. Không cộng trùng từ các clip giao nhau.',
        '29 phiên có phần dữ liệu điện sinh lý phù hợp; tạo 12.323 mốc đầu vào đủ camera + EEG + EOG. Bốn phiên không đủ đồng bộ/cache cho phép so chung được loại. Chỉ 70 đợt thuộc 6 người có ít nhất 8 mốc dự báo dùng được trong 10 giây trước sự kiện và đủ tương lai để chấm. Phân bố: người 4 có 7 đợt, người 5 có 2, người 7 có 21, người 9 có 3, người 11 có 8, người 14 có 29. Có 80/150 đợt không vào mẫu số chính; không tính chúng là đã bắt được.',
        'Tại mỗi giây t, đầu vào là 10 giây trước t. Đáp án là một đợt máy dài từ 1 giây bắt đầu trong khoảng lớn hơn t tới t+10 giây. Ví dụ dự báo ở giây 100 có thể khớp đợt bắt đầu ở 106; đó là báo trước 6 giây, không phải luôn báo trước 10 giây. Đã nhắm tại t được giữ riêng. Phần tương lai chỉ dùng tạo đáp án và kiểm khả năng chấm, không đưa vào đặc trưng.',
        'Dùng 13 số đo mắt quá khứ; EEG dùng công suất 6 băng tần ở từng kênh; EOG dùng 3 băng tần mỗi kênh. Một công thức hồi quy logistic cố định, C=1, có chuẩn hóa học riêng từ nhóm học; không quét nhiều loại mô hình. Tổng cộng 260 lượt khớp: 13 người giữ ngoài × 5 nhánh × (3 nhóm trong + 1 lần học cuối của lượt). Các nhánh EEG nhận EEG khi dự đoán; đây chưa phải mô hình camera đã học từ thầy EEG.',
        'Mỗi lượt giữ trọn một người ngoài việc học và chọn ngưỡng. Các người còn lại chia 3 nhóm để chọn ngưỡng từ dự đoán chưa học trên chính nhóm đó. Nhãn máy, bộ đọc mắt và dữ liệu DROZY đều thuộc bối cảnh phát triển đã sử dụng trước; phép chia người này không biến dữ liệu thành một bộ kiểm độc lập mới.',
        'Gộp các điểm báo cách nhau không quá 3 giây thành một đợt, không nối qua chỗ thiếu đầu vào. Một đợt báo chỉ ghép một sự kiện; báo kéo dài liên tục không được tính là bắt mọi sự kiện về sau. Thời gian âm loại vùng 10 giây trước và sau đợt đích, vùng không rõ và mất đầu vào. 2,562 giờ là tổng mốc 1 giây đủ điều kiện quy ra giờ, không phải đo giờ âm liên tục do người xác nhận.',
        '',
        'KIỂM ĐỘ NHẠY VÀ ĐỘ CHẮC CHẮN',
        'Giữ nguyên dự đoán/ngưỡng rồi đổi thời lượng đích sang 1,2 giây: camera vẫn bắt 5/56. Bỏ người 4 khỏi bảng chấm: 5/63. Bỏ người 14: 0/41. Đây là chấm lại cùng dự đoán; không gọi là học lại toàn bộ khi loại người đó.',
        'Lấy mẫu lại theo toàn bộ người cho tỷ lệ bắt của camera khoảng mô tả 95% từ 0 tới 15,15%; dữ liệu dương tập trung và kết quả rất không ổn định. Khoảng lấy mẫu lại bằng 0–0 của nhánh không phát cảnh báo không chứng minh tỷ lệ thật ngoài quần thể bằng 0.',
        'Điểm xếp hạng theo từng giây có thể nhìn khá hơn kết quả phát báo: camera khoảng 0,747 và camera+EOG khoảng 0,852 về AUC (khả năng xếp điểm dương cao hơn âm). Chỉ số này không cho biết phát báo có đúng lúc hay không; không dùng nó thay tỷ lệ sự kiện bắt được ở mức báo nhầm đã chọn.',
        '',
        'KIỂM TRA ĐÃ ĐẠT',
        '8 kiểm thử tình huống: không lấy camera tương lai, không nối qua mất khung, ranh giới 10 giây, sự kiện đang diễn ra, biên bị cắt, gộp cảnh báo, tách người và xáo không lấy người kiểm. 40 phép cắt dữ liệu thật cho đặc trưng camera không đổi. 18 kiểm tra kết quả đạt, gồm tái tính số đếm, tái tạo điểm từ mô hình đã lưu, kiểm tách người và 41 tệp nguồn không đổi.',
        'Đã đọc lại EEG/EOG gốc của phiên 2-1: lọc lại khớp cache chính xác; thay toàn bộ tín hiệu sau giây 120 không thay phần trước đó, sai khác tối đa bằng 0. Kiểm này xác minh mã xử lý và ánh xạ cache ở phiên được thử; không xác nhận thời điểm ngủ hoặc độ trễ phần cứng cho mọi phiên.',
        '',
        'HƯỚNG TIẾP TỪ KẾT QUẢ',
        'Giữ đây là mốc thử thất bại có thể chạy lại, chưa đưa thành cảnh báo sử dụng. Điểm đáng kiểm tiếp là đặc trưng quá khứ dài hơn và mức thay đổi so với nền cá nhân chỉ dùng dữ liệu đã xảy ra; phải ghi thành một lượt phát triển mới, giữ đối chứng camera và phần kiểm theo người. Chưa có lý do dùng kết quả này để mở thêm nhiều thầy EEG hoặc chỉ hạ ngưỡng tới khi bắt được nhiều.',
        'Bạn không cần duyệt thêm để tiếp tục những thử nghiệm dùng cùng giả định nhãn máy. Tuy nhiên, chưa thể gọi chúng là xác nhận báo trước ngủ gật thật. Lượt webcam của bạn không có EEG và không được ghép vào phép so này. Mô hình F_MEAN dự báo phản ứng PVT cũ và các dự báo đã lưu được giữ riêng, không bị thay thế.',
        '',
        'Tệp đi kèm: protocol.json; machine_events.json; rows.json; features.npz; predictions.npz; fold_models/; threshold_selection.json; fit_audit.json; shuffle_mappings/; results.json; verification.json; wave_cache_verification.json.',
        'Mã chạy lại: tools/machine_event_forecast/build_data.py, evaluate.py, test_forecast.py, verify_results.py, verify_wave_cache.py, build_report.py.',
        '']
    (RUN/'KET_QUA_VA_HUONG_TIEP.txt').write_text('\n'.join(text),encoding='utf-8')
    short=['Camera','Camera + EOG','Camera + EEG','Camera + EEG bỏ Fz','Camera + EEG xáo']
    vals=[r['methods'][m]['operating_points']['5']['hits'] for m in NAMES]
    fig,ax=plt.subplots(figsize=(10,4.8))
    bars=ax.barh(short[::-1],vals[::-1],color=['#a0adb4']*4+['#216b67'])
    ax.set_xlim(0,70); ax.set_xlabel('Số đợt báo trước được / 70 đợt máy đủ điều kiện')
    ax.set_title('Phép thử với nhãn máy: chưa đạt cảnh báo sớm ổn định',loc='left',pad=16)
    for bar,value in zip(bars,vals[::-1]):
        ax.text(value+.7,bar.get_y()+bar.get_height()/2,f'{value}/70',va='center')
    ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.27,right=.98,top=.85,bottom=.30)
    fig.text(.27,.055,'Ngưỡng chọn ở nhóm trong với mức tối đa 5 báo không khớp/giờ âm máy.\nCả 5 đợt bắt được thuộc người 14. Chưa có xác nhận nhãn độc lập.',fontsize=9)
    fig.savefig(RUN/'forecast_comparison.png',dpi=160,bbox_inches='tight'); plt.close(fig)
    body=''.join('<p>'+html.escape(line)+'</p>' for line in text if line)
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><title>Dự báo sớm với nhãn máy</title><style>body{margin:0;background:#f2f5f4;color:#19342e;font:17px/1.65 Segoe UI,Arial,sans-serif}main{max-width:1050px;margin:auto;padding:30px;background:white}img{width:100%;height:auto}p{margin:0 0 18px}p:first-of-type{font-size:28px;font-weight:700}</style><main><img src="forecast_comparison.png" alt="Chỉ camera bắt 5/70 đợt, các nhánh khác 0/70">'+body+'</main></html>'
    (RUN/'BAO_CAO.html').write_text(page,encoding='utf-8')
    metadata=dict(state='completed',role='exploratory_machine_target_not_human_validation',
        human_decisions_created=0,manual_review_required_for_this_run=False,
        model_promoted=False,early_warning_ready=False,training_fits=260,
        source_files_unchanged=41,semantic_tests_passed=8,verification_checks_passed=18,
        camera_prefix_checks_passed=40,wave_cache_prefix_passed=True,
        key_result=dict(eligible_events=70,camera_hits_at_relaxed_budget=5,
            hits_all_from_person=14,median_lead_s=3.722,hits_at_least_5s=1),
        artifacts=['KET_QUA_VA_HUONG_TIEP.txt','BAO_CAO.html','results.json','forecast_comparison.png'],
        code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    write(RUN/'status.json',metadata)
    write(PLAN/'machine_event_forecast_delivery.json',dict(
        user_override='Proceed without further review using machine-derived labels as an explicit assumption.',
        results_run=str(RUN),state='completed',human_review_records_unchanged=True,
        original_independent_validation_plan_not_claimed_complete=True,
        result='Not ready: camera 5/70, all from person 14; EEG comparisons did not improve event warning.'))
    print('REPORTS COMPLETE',RUN)

if __name__=='__main__':
    main()
