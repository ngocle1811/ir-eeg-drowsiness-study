"""Render a plain-language report from verified numerical results."""
from common import *

def pct(v):return f'{100*v:.2f}'.replace('.',',')+'%'
def pp(v):return f'{100*v:+.2f}'.replace('.',',')

def main():
    r=json.loads((OUT/'final_results.json').read_text(encoding='utf-8'))
    v=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
    assert r['status']=='verified_complete' and v['status']=='passed'
    diagnostic=json.loads((OUT/'diagnostic_controls.json').read_text(encoding='utf-8'))
    ds=loadz(OUT/'state_dataset.npz');dm=ds['t']==120
    dc=rates(ds['label'][dm],ds['test'][dm]>=2,ds['subject'][dm])
    assert dc==diagnostic['state_protocol_index_ge2']
    dd=loadz(OUT/'paired_dataset.npz')
    dt=np.array([int(key.split('-')[1]) for key in dd['keys']])
    assert rates(dd['y'],dt>=2,dd['subjects'])==diagnostic['future_protocol_index_ge2']
    assert rates(dd['y'],dd['kss_y'].astype(bool),dd['subjects'])==diagnostic['future_true_recorded_KSS']
    names={'K9_state':'KSS cao/thấp, dùng ngưỡng chọn theo KSS',
           'F_future_ba':'F_MEAN: dự báo PVT tương lai',
           'OR9_own':'Báo khi KSS hoặc F_MEAN báo',
           'OR9_matched':'Ghép hai nhánh, chọn theo cùng mức báo nhầm trong nhóm học',
           'Stack_ba':'Ghép có học từ hai điểm số',
           'Stack_recall_near_ba':'Ghép có học, ngưỡng ưu tiên bắt thêm',
           'Stack_matched':'Ghép có học, cùng mức báo nhầm trong nhóm học',
           'Current_state':'Camera đoán phản ứng hiện tại',
           'PVT_persistence':'Đối chứng: lấy phản ứng đã đo gần đây làm dự đoán tương lai'}
    lines=['KẾT QUẢ KSS VÀ DỰ BÁO PVT TƯƠNG LAI — 08/12/2026',
        '', 'QUYẾT ĐỊNH',
        'Đã thực hiện phép thử theo kế hoạch và một vòng thử cách ghép khác sau khi xem lỗi. Giữ F_MEAN làm mốc dự báo tương lai. KSS hai lớp có thể bổ sung các cảnh báo phòng ngừa, nhưng chưa chứng minh ghép hai nhánh tốt hơn ở mức báo nhầm tương đương. Chưa đưa mô hình ghép nào vào sử dụng chính thức.',
        'Không yêu cầu phân biệt KSS 6 với 8–9. Nhãn vẫn chỉ thấp <=5 và cao >=6. Ngưỡng chia nhãn này khác ngưỡng điểm máy dùng để phát cảnh báo.',
        '', '1. ĐÃ LÀM GÌ',
        'Đọc lại dữ liệu đã có; kiểm mốc thời gian; tạo bảng chung; học/chấm trên người được giữ ngoài; kiểm KSS ở bốn thời điểm; so nhánh hiện tại, tương lai, ghép bằng quy tắc và ghép có học; kiểm riêng các đoạn mới chuyển chậm và trở về dưới ngưỡng.',
        f"Đã thực hiện {r['base_model_fits']} lần học mô hình nền và {r['meta_model_fits']} lần học mô hình ghép. Không thêm thầy điện não trong lượt này. Không có agent độc lập; kiểm chứng bằng mã kiểm riêng trong cùng phiên làm việc.",
        'KSS là thang người tham gia tự báo mức buồn ngủ từ 1 đến 9. PVT là bài bấm nút khi thấy kích thích. RT là thời gian từ kích thích đến khi bấm; 1.000 mili giây bằng một giây.',
        '', '2. ĐẦU VÀO VÀ MỐC THỜI GIAN',
        'Bảng dự báo có 235 đoạn của 29 phiên/13 người: 51 đoạn phản ứng chậm, 184 đoạn còn lại. Từ danh mục 248 đoạn cũ, loại 13 đoạn ở phút đầu của phiên lấy nền cá nhân vì chưa có đủ nền KSS. Cả 13 đoạn bị loại đều thuộc nhóm không chậm; không bỏ mất đoạn dương nào.',
        'F_MEAN được học lại trên đúng 235 đoạn để đối chiếu công bằng. Do đó số mới không dùng thay số 70,05% trên 248 đoạn trong báo cáo cũ. Kết quả và dự đoán cũ được giữ nguyên.',
        'Đáp án không đổi: RT trung bình >=450 ms trong [t+30,t+60), có ít nhất ba phản ứng hợp lệ. Ví dụ dự đoán ở giây120, đích là phản ứng giây150–180. F_MEAN nhận camera 60 giây trước điểm xuất và mốc tham chiếu đã hoàn tất. KSS nhận các cửa sổ của phần phiên đã quan sát cùng nền của phiên sớm nhất. Cả hai không dùng video phía sau điểm xuất.',
        'Bảng dự báo kế thừa nhịp lấy điểm một phút của dữ liệu cũ; bảng KSS được dựng theo bước30 giây. Đây chưa là phép đo báo động chạy liên tục mỗi30 giây, chưa có số lượt báo nhầm/giờ hoặc độ trễ xử lý thật.',
        '', '3. BẢN PHONG TRONG LƯỢT NÀY KHÁC GÌ',
        'K9 là bản thử bắt nguồn từ nhóm dynamic của Phong: giữ chín biến camera đã trừ nền cá nhân, bỏ riêng yawn_frac (tỷ lệ mở miệng theo ngưỡng nền). Lý do bỏ: mã cũ cần720 mẫu hợp lệ đầu cho nền miệng, nhưng chỉ có dữ liệu từng khung của một phiên Phong tại máy; không thể xác nhận mốc sẵn có của nền đó trên35 phiên còn lại.',
        'K9 gồm độ mở miệng, dao động tư thế/chuyển động đầu và lông mày. Lấy trung bình những cửa sổ đã kết thúc tại t. Nền gồm ba cửa sổ hợp lệ đầu của phiên sớm nhất; ở phiên đầu chỉ dùng sau khi nền hoàn tất, bình thường là giây120. Phiên sau được dùng nền đã có của chính người đó, không dùng nhãn KSS của người đang chấm.',
        'K9 được kiểm quan hệ thời gian ở cấp cửa sổ đã lưu và đối chiếu mã nguồn; chưa kiểm lại toàn bộ ảnh gốc. K4 là đối chứng bốn biến miệng/lông mày từ chuỗi có mốc giờ đã lưu, không trừ nền cá nhân; đã kiểm cắt chuỗi gốc trước xử lý. Nền ngưỡng miệng K4 chỉ dùng60 giây đầu đã quan sát.',
        'Cách học K9 trong lượt này là hồi quy logistic cố định, không thầy, khác phép chọn cấu hình/học theo đoạn của Phong trước đây. Vì cả biến và cách học có thay đổi, không lấy chênh lệch với89,375% lịch sử để quy hoàn toàn cho việc phải cảnh báo sớm hơn. K4 cũng khác nguồn đặc trưng và chuẩn hóa; kết quả thấp của nó không chứng minh chỉ riêng việc bỏ đầu là nguyên nhân.',
        '', '4. KSS HAI LỚP — MỖI PHIÊN MỘT ĐÁP ÁN',
        'Cùng36 phiên/14 người,20 phiên KSS cao và16 phiên KSS thấp. KSS được hỏi trước bài; các số dưới đây đo nhận diện nhãn đầu phiên từ video đã xem tới mốc đó, không là KSS thật được hỏi lại ở mốc đó.',
        'Thời gian đã xem | Bắt KSS cao /20 | Báo nhầm KSS thấp /16 | BA theo phiên']
    for t in ['120','180','300','600']:
        m=r['state_checkpoint_results'][t]['K9']['optimized']
        lines.append(f"{int(t)//60} phút | {m['tp']}/20 | {m['fp']}/16 | {pct(m['pooled_ba'])}")
    lines.extend(['BA (độ chính xác cân bằng) là trung bình tỷ lệ bắt đúng nhóm cao và nhận đúng nhóm thấp. Ngưỡng chọn bên trong nhóm học, không dùng nhãn người giữ ngoài để chọn.',
        'Các mốc120/180/300/600 giây được đăng ký trước. Mốc5 phút cho điểm cao nhất quan sát được nhưng không được chọn thành mốc tối ưu đã xác nhận trên chính bảng này. Bản K9 ở2 phút còn bỏ sót8/20 phiên cao. Vì vậy nó là ứng viên cho nhánh dự phòng, chưa là dự phòng đã đủ tin cậy ngoài thực tế.',
        'K4 đạt BA theo phiên50,00% /63,75% /70,00% /64,38% ở2/3/5/10 phút. Không chọn K4 thay K9 trong lượt này.',
        '', '5. SO CÁC CÁCH CẢNH BÁO TRÊN CÙNG ĐÍCH PVT TƯƠNG LAI',
        'Tất cả dòng dưới chấm cùng51 đoạn chậm và184 đoạn không chậm. Kể cả dòng KSS cũng đang được chấm bằng phản ứng tương lai; đây không phải bảng độ đúng của KSS.',
        'Phương án | Bắt chậm /51 | Báo không khớp /184 | BA theo người | Bắt đoạn mới chậm /20'])
    for name in names:
        m=r['main'][name]['metrics'];g=r['main'][name]['groups']['newly_slow']
        lines.append(f"{names[name]} | {m['tp']}/51 | {m['fp']}/184 | {pct(m['person_ba'])} | {g['tp']}/20")
    lines.extend(['BA theo người tính các tỷ lệ riêng rồi lấy trung bình để người có nhiều đoạn không lấn át người ít đoạn. Nó khác BA theo phiên ở bảng KSS và khác BA gộp toàn bộ đoạn.',
        'Quy tắc lấy phản ứng đã đo gần đây làm dự báo là đối chứng nghiên cứu: chỉ dùng những lần bấm đã kết thúc trước t. Khi sản phẩm chỉ có camera, không tự có được đầu vào PVT này.',
        'Đối chứng luôn đoán nhóm không chậm bỏ sót51/51 và không báo nhầm, BA50%. Kết quả đó cho thấy im lặng không phải thành công.',
        '', '6. VÌ SAO CHƯA GIỮ BẢN GHÉP',
        'Ghép bằng quy tắc báo nếu một trong hai nhánh báo sửa được9 đoạn F_MEAN bỏ sót nhưng tạo32 đoạn báo không khớp mới. Chỉ3 trong9 đoạn sửa đúng là mới chuyển chậm;6 đoạn vốn đã chậm. Bắt đoạn mới chậm tăng12/20 lên15/20, đồng thời báo nhầm ở nhóm trở về dưới ngưỡng tăng6/12 lên9/12.',
        'Đây là bằng chứng hai nhánh có bổ sung thông tin trên dữ liệu đang xét, nhưng tăng số bắt không tự chứng minh ích lợi tổng thể. Nhắc phòng ngừa theo KSS có thể hợp mục tiêu trạng thái, song vẫn bị chấm là báo không khớp nếu đích PVT tương lai không chậm. Hai mục tiêu phải có hai cách chấm riêng.',
        'Khi chọn hai ngưỡng ghép với cùng mức báo nhầm như F_MEAN trong nhóm học, kết quả trên người giữ ngoài còn32/51 và69 báo nhầm. Mức báo nhầm được khớp trong nhóm chọn ngưỡng, không được phép điều chỉnh lại theo nhãn người giữ ngoài; vì vậy mức thật ở nhóm chấm có thể khác.',
        'Sau khi xem lỗi, đã đăng ký một vòng ghép có học: một mô hình logistic nhận hai điểm K9 và F_MEAN, không thêm biến hay dò nhiều kiến trúc. Điểm dùng học mô hình ghép được tạo bằng các mô hình chưa học người tương ứng, kể cả trong từng nhóm chọn ngưỡng. Kết quả35/51,65 báo nhầm; đoạn mới chậm còn9/20. Các ngưỡng ưu tiên bắt thêm hoặc cùng mức báo nhầm cũng chưa hơn mốc.',
        '', '7. MỨC CHẮC CHẮN',
        'Lấy mẫu lại5.000 lần theo trọn người, dùng chung người lấy lại cho hai cách đang so. Đây là khoảng bất định có điều kiện trên dự đoán đã lưu, chưa tính toàn bộ việc chọn hướng sau nhiều thí nghiệm và chưa hiệu chỉnh nhiều phép so.'])
    for name in ['OR9_own','Stack_ba']:
        z=r['paired_bootstrap'][name]['person_ba']
        lines.append(f"{names[name]} trừ F_MEAN: chênh BA {pp(z['estimate'])} điểm phần trăm; khoảng95% từ {pp(z['ci95'][0])} đến {pp(z['ci95'][1])}.")
    lines.extend(['Cả hai khoảng còn chứa0. Chưa đủ bằng chứng kết hợp tăng BA ổn định. Đây đều là người và dữ liệu đã dùng phát triển; không gọi là kiểm độc lập trên người mới.',
        '', '8. ĐỐI CHỨNG LỊCH THÍ NGHIỆM VÀ KSS TỰ BÁO THẬT',
        'Đây là kiểm tra chẩn đoán sau kết quả chính, không học thêm mô hình hay sửa ngưỡng. Quy tắc chỉ dựa vào số thứ tự phiên: phiên1 thấp, phiên2–3 cao. Trên36 phiên, bắt19/20 phiên KSS cao, báo nhầm5/16 phiên thấp; BA theo phiên81,875%. Không dùng camera mà vẫn đạt điểm cao vì lịch DROZY tăng thiếu ngủ qua các phiên. Bản K9 ở2 phút chưa vượt đối chứng đơn giản này.',
        'Khi dùng cùng quy tắc số phiên cho PVT tương lai, bắt48/51 đoạn chậm nhưng báo nhầm99/184 đoạn còn lại, BA theo người72,22%. Không được chọn nó làm hệ thống cảnh báo thực tế: số phiên của một giao thức thiếu ngủ không tương đương nguy cơ của người dùng ngoài thí nghiệm. Nó cho thấy cấu trúc dữ liệu có thể làm kết quả dự báo đẹp mà chưa theo dõi đúng dao động bên trong phiên.',
        'Nếu dùng KSS tự báo thật trước phiên thay cho KSS ước lượng từ camera, bắt42/51 đoạn chậm, báo không khớp74/184, BA theo người69,26%. Ngay nhãn KSS thật cũng không quyết định chắc chắn phản ứng trong30–60 giây tới. Đây không phải hiệu năng camera và không là trần toán học của mọi cách dùng KSS.',
        'Hai đối chứng này củng cố yêu cầu kiểm các đoạn mới chuyển chậm, các đoạn hồi phục và khả năng trên người/bối cảnh khác, thay vì chỉ tăng điểm gộp của cả thí nghiệm. Số đã được đếm lại từ các mảng lưu; xem diagnostic_controls.json.',
        '', '9. HƯỚNG TIẾP THEO',
        'Giữ F_MEAN làm mốc tương lai. Giữ K9 hai lớp như ứng viên cảnh báo trạng thái, có thông báo và cách chấm riêng; không ép hai nhánh thành một cảnh báo chung chỉ để tăng số bắt. Chưa đổi giao diện hoặc đưa ngưỡng mới vào công cụ chạy thật trong lượt này.',
        'Nếu ưu tiên bắt thêm bất chấp báo nhầm, quy tắc OR có số liệu đánh đổi rõ ở trên; không tự gọi nó là cải thiện toàn diện. Nếu ưu tiên cùng gánh nặng báo nhầm, chưa có ứng viên mới đủ căn cứ thay mốc.',
        'Nút thắt tiếp theo là chất lượng nhánh KSS ở phần đầu phiên và xác nhận trên người khác. Muốn đánh giá đúng Phong đầy đủ phải có hoặc dựng lại các chuỗi đặc trưng gốc để kiểm mốc nền miệng, rồi đối chiếu cùng cách học. Không dùng nguyên mô hình học trên toàn bộ người cũ để chấm lại chính họ.',
        'Muốn xác nhận dự báo cần thêm các đoạn mới chuyển chậm và các đoạn hồi phục trên người chưa dùng phát triển, có camera/PVT đồng bộ; muốn xác nhận KSS thay đổi trong phiên cần điểm tự báo đúng mốc. Dữ liệu hiện có vẫn cho phép nghiên cứu, nhưng thêm nhiều thầy vào cùng20 đoạn mới chậm chưa giải quyết sự thiếu chắc chắn này.',
        'Lượt này dừng mở thêm biến thể sau vòng ghép có học như giao thức đã ghi trước vòng đó. Không biến việc hết thử thành tuyên bố mô hình đã tốt; chỉ hoàn tất phạm vi phân tích hiện tại.',
        '', '10. KIỂM CHỨNG VÀ TỆP TRA CỨU',
        f"6 kiểm thử tình huống đạt. Kiểm riêng đã đếm lại{len(v['prediction_arms_recounted'])} nhánh dự báo, phát lại{v['thresholds_replayed']} ngưỡng, kiểm{v['primary_fit_boundaries']} ranh giới học/chấm chính và{v['stack_nested_boundaries']} ranh giới học ghép; đối chiếu8 bảng KSS theo mốc. Có108 phép cắt dữ liệu/đổi phần tương lai ở bước dựng dữ liệu.",
        f"{len(v['integrity'])} tệp đầu vào và mã nền trong hồ sơ đầu lượt còn khớp SHA-256 (mã kiểm nội dung tệp). Không sửa dữ liệu gốc, nhãn người thật, cơ sở chấm video hoặc dự đoán cũ.",
        'protocol.json và followup_protocol.json: quy tắc ghi trước từng vòng học.',
        'data_checks.json: phần giữ/loại, mốc nền và kiểm dữ liệu quá khứ.',
        'state_results.json: toàn bộ kết quả KSS, cả ngưỡng0,5 và ngưỡng chọn trong nhóm học.',
        'primary_results.json và stack_results.json: kết quả, ngưỡng và danh sách người từng lượt.',
        'final_results.json: bảng chính, khoảng bất định và từng đoạn đổi quyết định.',
        'diagnostic_controls.json: đối chứng số phiên và KSS tự báo thật, chỉ dùng chẩn đoán.',
        'verification.json: kiểm đếm, ngưỡng, ranh giới và tính nguyên vẹn.',
        'Mã chạy: D:/test_cam/ir_eeg_poc/tools/kss_future_combination/.',
        'Các tệp còn lại cùng thư mục với báo cáo này.'])
    report='\n\n'.join(lines)+'\n'
    (OUT/'KET_QUA_VA_HUONG_TIEP.txt').write_text(report,encoding='utf-8')
    dump(OUT/'summary.json',dict(status='completed_and_verified',date_local='2026-12-08',
        new_base_model_fits=r['base_model_fits'],new_meta_model_fits=r['meta_model_fits'],semantic_tests=6,
        decision='retain_F_MEAN_forecast_baseline; KSS_binary_precaution_candidate_separate; no_fusion_promoted',
        report=str(OUT/'KET_QUA_VA_HUONG_TIEP.txt'),independent_agents=0,new_people_evaluated=0,
        diagnostic_controls_recounted=3,
        trained_on_machine_eye_event_labels=False,code_sha256={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        artifacts_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='summary.json'}))
    print('REPORT',OUT/'KET_QUA_VA_HUONG_TIEP.txt',flush=True)

if __name__=='__main__':main()
