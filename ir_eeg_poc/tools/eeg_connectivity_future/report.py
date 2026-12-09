from shared import *
from verify import independent_counts
import csv,shutil

LABELS={
 'F_MEAN':'Camera tham chiếu F_MEAN',
 'F_SMOOTH':'Camera làm mềm nhãn, không thầy',
 'F_POWER24':'Camera học thầy công suất EEG cũ',
 'F_POWER_IC36':'Camera học thầy EEG thêm quan hệ pha',
 'F_POWER_IC36_SHUFFLE':'Đối chứng xáo phần quan hệ pha',
 'F_POWER_EOG17':'Camera học thầy EEG cộng tín hiệu mắt EOG',
 'T_POWER24':'Thầy công suất EEG trực tiếp',
 'T_POWER_IC36':'Thầy EEG thêm quan hệ pha trực tiếp',
 'T_POWER_IC36_SHUFFLE':'Thầy đối chứng xáo quan hệ pha',
 'T_POWER_EOG17':'Thầy EEG cộng tín hiệu mắt trực tiếp'}

def main():
    r=read(OUT/'results.json'); v=read(OUT/'verification.json')
    assert v['status']=='passed'
    assert not r['screens']['ba']['passed'] and not r['screens']['recall_near_ba']['passed']
    d,*_=B.load_inputs(); scores=load(OUT/'scores.npz'); s=d['subjects']; y=d['y']
    assert d['PVT_names'][0]=='mean_rt_s'
    past=d['PVT'][:,0]>=.45
    masks=dict(newly_slow=(~past)&(y==1),already_slow=past&(y==1),
               recovered=past&(y==0),stayed_below=(~past)&(y==0))
    assert sum(m.astype(int) for m in masks.values()).tolist()==[1]*248
    groups={}; changes={}
    for policy in ['ba','recall_near_ba']:
        groups[policy]={}
        for a in r['evaluations']:
            p=scores[f'{a}_{policy}_prediction']
            groups[policy][a]={name:independent_counts(y[m],p[m],s[m]) for name,m in masks.items()}
        base=scores[f'F_MEAN_{policy}_prediction']; pred=scores[f'F_POWER_IC36_{policy}_prediction']
        types=dict(corrected_positive=(y==1)&(base==0)&(pred==1),
                   lost_positive=(y==1)&(base==1)&(pred==0),
                   corrected_negative=(y==0)&(base==1)&(pred==0),
                   lost_negative=(y==0)&(base==0)&(pred==1))
        changes[policy]={k:d['sample_ids'][m].tolist() for k,m in types.items()}
    diagnostic=dict(group_definition='Past completed-response mean RT in [t-60,t) vs future mean RT in [t+30,t+60), both threshold .45 s; descriptive groups, no new model selection.',
        group_sizes={k:int(m.sum()) for k,m in masks.items()},groups=groups,changes=changes,
        past_completed_response_min=float(np.expm1(d['PVT'][:,3]).min()))
    dump(OUT/'diagnostics.json',diagnostic)
    with (OUT/'per_sample.csv').open('w',encoding='utf-8-sig',newline='') as f:
        rows=[]
        for i in range(len(y)):
            row=dict(sample_id=d['sample_ids'][i],person=int(s[i]),session=d['keys'][i],
                prediction_at_s=int(d['t'][i]),target_start_s=int(d['t'][i])+30,
                target_end_s=int(d['t'][i])+60,actual_future_slow=int(y[i]),
                past_mean_rt_s=float(d['PVT'][i,0]),group=next(k for k,m in masks.items() if m[i]))
            for a in LABELS:
                row[a+'_score']=float(scores[a+'_probability'][i])
                for policy in ['ba','recall_near_ba']:
                    row[a+'_'+policy]=int(scores[f'{a}_{policy}_prediction'][i])
            rows.append(row)
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    comp=r['paired_comparisons']['ba']['F_POWER_IC36_vs_F_MEAN']
    lines=[
      'KSS, PHONG VÀ THẦY EEG CHO DỰ BÁO PHẢN ỨNG TƯƠNG LAI — 08/12/2026',
      '', 'VIỆC NÊN LÀM TRƯỚC MẮT',
      'Giữ KSS hai phút làm nhánh trình diễn phòng ngừa. Giữ Phong cả phiên làm mốc đối chiếu phương pháp và nghiên cứu thầy–trò. Giữ dự báo phản ứng tương lai như phần nghiên cứu có cùng nguồn camera nhưng đáp án riêng. Chưa ghép các điểm thành một cảnh báo chung, chưa thay mô hình F_MEAN.',
      'Đã làm thêm đúng một họ phép thử EEG theo yêu cầu mới. Kết quả không đạt điều kiện thay thế đã ghi trước khi học. Dừng mở rộng họ này trong đợt hoàn thiện 3–7 ngày; dành thời gian còn lại cho bản chạy lại video có nhật ký, báo cáo và kiểm dữ liệu ngoài nhóm phát triển nếu có.',
      '', '1. SỬA CÁCH HIỂU VỀ 60 GIÂY, HAI PHÚT VÀ TƯƠNG LAI',
      'Phong dùng cửa sổ 60 giây để tính số đo; đây không phải bằng chứng kết quả KSS đã công bố sẵn có ở giây 60. Ba cửa sổ đầu chồng nhau thường kết thúc ở giây 60, 90, 120 để lấy nền cá nhân. Bảng KSS Phong đầy đủ dùng tổng hợp cả phiên, thường khoảng 600 giây. KSS là thang tự báo buồn ngủ 1–9; giữ chia lớp thấp <=5 và cao >=6.',
      'Bản hai phút là phép thử camera phân loại nhãn KSS của phiên từ dữ liệu có đến giây 120. Nó không tự bao gồm mô hình PVT tương lai. KSS trong DROZY được hỏi trước bài, nên gọi chính xác là nhận diện nhãn KSS đầu phiên từ phần video đã xem; chưa có KSS thật tại từng giây để xác nhận trạng thái tức thời.',
      'F_MEAN là mô hình dự báo PVT riêng. PVT là bài bấm nút khi thấy kích thích; thời gian phản ứng đo từ lúc kích thích đến lúc bấm. Camera [t-60,t) dự đoán thời gian phản ứng trung bình >=450 mili giây ở [t+30,t+60), có ít nhất ba phản ứng hợp lệ đã hoàn tất. Ví dụ xuất ở giây 120: dùng camera giây 60–120 và mốc tham chiếu đã có; chấm phản ứng giây 150–180.',
      'Khoảng 30 giây là khoảng cách đến đầu vùng đáp án tương lai, không phải đã chứng minh báo trước ngủ gật 30 giây. Các mẫu được lấy theo nhịp một phút; số báo nhầm theo đoạn ở đây không phải số báo động mỗi giờ của một hệ thống chạy liên tục.',
      '', '2. TRÌNH BÀY THÀNH MỘT HƯỚNG NGHIÊN CỨU',
      'Câu hỏi chung: từ camera, có thể ước lượng nguy cơ buồn ngủ để nhắc phòng ngừa và có dự đoán được suy giảm phản ứng trong khoảng tương lai không?',
      'Luồng chung: camera -> kiểm chất lượng và mốc thời gian -> các số đo hành vi đã quan sát -> hai mục tiêu được chấm riêng. Nhánh trạng thái trả lời nhãn KSS cao/thấp của phiên; nhánh tương lai trả lời phản ứng ở vùng chấm sau điểm xuất. Hai nhánh dùng chung nguồn dữ liệu, không bắt buộc dùng cùng một tập đặc trưng hay một bộ trọng số.',
      'Nhóm Phong nhấn vào miệng, đầu, lông mày. F_MEAN dùng mắt, miệng, lông mày với 10 số đo gốc và bộ cây dùng 40 giá trị có ngữ cảnh. Không mô tả hai nhánh như có cùng 10 đầu vào. Các mô hình thầy EEG chỉ tham gia lúc học trò camera, trừ khi đang đánh giá riêng thầy trực tiếp bằng EEG thật.',
      'Phong cả phiên và bản hai phút nằm trong cùng phần KSS: mốc cả phiên so với lựa chọn ra quyết định sớm hơn trong phiên. Chúng khác cả cách học/chuẩn hóa/ngưỡng, nên chênh lệch điểm không cô lập chỉ thời lượng hay EEG. Không cần bật đồng thời hai mô hình KSS thành hai cảnh báo trong demo.',
      'Nếu chỉ được giữ một đầu ra chạy trong demo 3–7 ngày, giữ nhánh KSS hai phút. Phần tương lai vẫn được trình bày bằng thí nghiệm và thời tuyến đối chiếu. Một chỉ số KSS cao không bảo đảm người đó sẽ phản ứng chậm hoặc tăng lên KSS 8–9; tình huống hồi phục là lý do phải kiểm đáp án tương lai riêng.',
      '', '3. EEG ĐÃ ĐƯỢC THỬ TRƯỚC ĐÂY CHƯA?',
      'Có. Lượt 06/12 đã thử: thầy công suất EEG quá khứ; thầy PVT quá khứ; thầy EEG+PVT; điện mắt EOG+PVT; xáo EEG; trừ mốc EEG đầu phiên; và bài học phụ dự đoán EEG tương lai. EEG tương lai chỉ làm đáp án phụ khi huấn luyện, không đi vào mô hình lúc dự đoán.',
      'Trên cùng 248 đoạn: F_MEAN bắt 36/51, báo nhầm 57/197, BA theo người 70,05%; trò EEG cũ 34/51 và 49/197, BA 69,20%; trò EEG+PVT 33/51 và 49/197, BA 68,97%; trò EEG trừ mốc 36/51 và 61/197, BA 69,43%. Không nhánh nào qua toàn bộ tiêu chí.',
      'Mạng nhỏ học thêm EEG tương lai sau trừ mốc từng tăng BA từ 55,91% lên 60,37%, nhưng còn bỏ sót 29/51 và khoảng bất định của mức tăng chứa 0. Đây là dấu hiệu thăm dò, không phải đã chứng minh EEG hữu ích ổn định. Lượt 06/12 có báo cáo hai Sol và Astra; lượt 08/12 này do cùng một agent thực hiện và kiểm bằng mã riêng, không có agent độc lập.',
      'Trong bài KSS của Phong, so cùng cấu hình cho không thầy và thầy camera+EEG đều 86,875%, 16/20 phiên cao được nhận ra và 1/16 phiên thấp báo nhầm. Quy trình Phong đầy đủ 89,375%, 17/20 và 1/16 có chọn cấu hình khác, chưa chứng minh riêng EEG tạo phần tăng. Bản xuất M1 có sẵn dùng thầy camera+PVT, không dùng EEG.',
      '', '4. PHÉP THỬ MỚI ĐÃ THỰC HIỆN',
      'Lý do: công suất từng kênh chỉ đo cường độ dao động, có thể bỏ qua quan hệ theo pha giữa hai kênh. Thử thêm trị tuyệt đối phần ảo của coherency: một số đo quan hệ pha theo dải tần. Nó không chứng minh liên kết thần kinh thật và không bảo đảm loại hết nhiễu mắt hay ảnh hưởng điện cực tham chiếu.',
      'Dữ liệu cố định: 248 đoạn / 29 phiên / 13 người; 51 đoạn chậm và 197 đoạn còn lại. Bốn kênh Cz/C3/C4/Pz, 30 giây EEG trước t, lọc một chiều như mã cũ. Thêm 36 số đo từ sáu cặp kênh và sáu dải 1–4, 4–8, 8–10, 10–13, 13–20, 20–30 Hz. Các đặc trưng cũ đã có hiệp phương sai toàn dải; đây là thử quan hệ pha theo dải, không phải lần đầu dùng quan hệ giữa kênh.',
      'Bốn thầy: công suất 24 số đo; công suất+36 quan hệ pha; công suất+quan hệ pha đã xáo giữa người trong phần học nhưng giữ thứ tự phiên; công suất+17 số đo điện mắt EOG. Cùng hồi quy logistic C=0,3. Trò camera học 70% nhãn PVT và 30% điểm thầy, rồi ghép điểm 50/50 với cây camera giữ nguyên. Không dò nhiều tham số.',
      'Mỗi người chấm được giữ ngoài toàn bộ quá trình học của lượt đó. Bên trong phần học, thầy tạo điểm cho một người cũng chưa học người ấy; không được dùng người chấm của lớp chia ngoài hoặc lớp chia trong. Chuẩn hóa và chọn ngưỡng chỉ dùng nhóm học tương ứng. Quy tắc được ghi trong protocol.json trước đặc trưng mới và các lần học.',
      'Đã hoàn tất 1.148 lần học thầy và 208 lần học trò = 1.356 mô hình. Đối chứng cũ, cách làm mềm nhãn và F_MEAN được dùng lại sau kiểm đúng nguồn và tái tạo chính xác. Hai lần chạy đầu dừng ngay sau một mô hình thầy vì hàm đọc lại trọng số chưa mô phỏng đúng phép làm tròn float32; sửa hàm kiểm, giữ tham số và cách học. Vì vậy ngoài 1.356 mô hình của lượt hoàn tất có hai lần học thầy bị hủy sớm khi kiểm kỹ thuật.',
      '', '5. KẾT QUẢ CHÍNH — TRÒ CHỈ DÙNG CAMERA',
      'BA theo người là độ đúng cân bằng: lấy trung bình tỷ lệ bắt đúng lớp chậm theo người và tỷ lệ nhận đúng lớp không chậm theo người. Mỗi người có ảnh hưởng ngang nhau trong từng lớp; BA này không giống tỷ lệ đúng gộp tất cả đoạn.',
      'Phương án | Bắt chậm /51 | Báo nhầm /197 | BA theo người | Bắt mới chuyển chậm /20']
    for a in ['F_MEAN','F_SMOOTH',*['F_'+x for x in ARMS]]:
        m=r['evaluations'][a]['ba']['metrics']; q=m['pooled']; g=groups['ba'][a]['newly_slow']
        lines.append(f"{LABELS[a]} | {q['tp']}/51 | {q['fp']}/197 | {m['person_ba']*100:.2f}% | {g['tp']}/20")
    lo,hi=comp['interval_95']['ba']
    lines.extend([
      f"Thầy mới làm BA của trò giảm {abs(comp['delta']['ba'])*100:.2f} điểm phần trăm so với F_MEAN; thêm ba bỏ sót và giảm năm báo nhầm. Khoảng 95% của chênh lệch BA: {lo*100:.2f} đến {hi*100:.2f} điểm, lấy mẫu lại 2.000 lần theo trọn người với cùng mẫu cho hai phương án. Khoảng này có điều kiện trên dự đoán đã lưu; chưa tính việc đã thử nhiều hướng trên nhóm phát triển và chưa phải xác nhận bên ngoài.",
      f"Các đoạn dương mới được cứu: {len(changes['ba']['corrected_positive'])}; các đoạn dương mất đi: {len(changes['ba']['lost_positive'])}. Không cải thiện khả năng bắt các đoạn mới chuyển chậm: 11/20 so với 12/20 của F_MEAN. Ở 12 đoạn từ chậm trở về dưới ngưỡng, thầy mới và F_MEAN cùng báo nhầm 6/12.",
      'Đối chứng thêm tín hiệu mắt EOG có cùng số gộp 36/51 và 57/197 với F_MEAN, nhưng các đoạn đổi khác nhau và BA theo người khác một chút. Nó chưa chứng minh thầy tạo lợi ích. Không lấy riêng số bắt nhiều hơn của một thầy trực tiếp để kết luận trò camera sẽ tốt hơn.',
      '', '6. NGƯỠNG PHỤ VÀ THẦY TRỰC TIẾP',
      'Ngưỡng phụ ưu tiên bắt thêm trong vùng BA gần tối ưu, chọn trong nhóm học; không dùng để chọn lại phương án sau khi xem kết quả.'] )
    for a in ['F_MEAN','F_SMOOTH',*['F_'+x for x in ARMS]]:
        m=r['evaluations'][a]['recall_near_ba']['metrics']; q=m['pooled']
        lines.append(f"{LABELS[a]}: bắt {q['tp']}/51; báo nhầm {q['fp']}/197; BA {100*m['person_ba']:.2f}%.")
    lines.append('Thầy trực tiếp nhận EEG thật khi chấm, chỉ dùng chẩn đoán nguồn thông tin; không phải hệ thống camera:')
    for a in ['T_'+x for x in ARMS]:
        m=r['evaluations'][a]['ba']['metrics']; q=m['pooled']
        lines.append(f"{LABELS[a]}: bắt {q['tp']}/51; báo nhầm {q['fp']}/197; BA {100*m['person_ba']:.2f}%.")
    lines.extend([
      'Thầy thêm quan hệ pha không hơn công suất cũ về BA trực tiếp (55,48% so với 56,10%), cũng không hơn đối chứng xáo (59,23%). Như vậy trong cấu hình này chưa thấy nguồn thông tin EEG bổ sung đủ tốt để dạy trò; vấn đề không chỉ nằm ở bước truyền kiến thức sang camera. Không suy ra mọi phương pháp EEG hoặc dữ liệu EEG đều vô ích.',
      'Cả quy tắc ngưỡng chính và phụ đều không qua điều kiện cải thiện đã đăng ký. Không có mô hình mới được đưa vào sử dụng chính thức.',
      '', '7. KIỂM CHỨNG, GIỚI HẠN VÀ NGUỒN',
      f"Đã đọc lại {v['saved_model_replays']} mô hình với sai khác xác suất tối đa {v['max_replay_error']}; kiểm {v['scaler_checks']} bộ đổi thang; {v['soft_target_ancestor_checks']} quan hệ thầy–người học; {v['shuffle_scopes']} phạm vi xáo; độc lập đếm lại {v['metric_cells']} ô kết quả và chọn lại {v['thresholds_independently_enumerated']} ngưỡng. Có tám kiểm thử tình huống về công thức quan hệ pha và đầu vào sai.",
      'Đặc trưng công suất cũ tái tạo đúng toàn bộ 248 mẫu, sai khác 0. Kiểm cắt tương lai và thay tương lai ở hai mốc mỗi phiên: 116 phép đối chiếu đều không đổi đặc trưng quá khứ. Thầy công suất, trò công suất, cách ghép và các đối chứng cũ tái tạo chính xác cả xác suất lẫn quyết định.',
      'Chẩn đoán số học riêng: điều kiện độ dốc mục tiêu <1e-5 không đạt ở 744/1.356 mô hình dùng cách học float32 kế thừa; lớn nhất 1,79e-4. Không có cảnh báo không hội tụ từ bộ giải. Không gọi đây là bằng chứng nghiệm tối ưu chính xác; không nới ngưỡng chẩn đoán để biến thành đạt, không đổi điểm hay học lại nhằm cải thiện kết quả. Phép tái tạo dự đoán và kiểm ranh giới dữ liệu vẫn đạt. Xem objective_gradient_diagnostic.json và verification.json.',
      'Tất cả người DROZY đã từng tham gia phát triển trước đây. Giữ người ngoài trong từng lần học không biến họ thành người kiểm mới độc lập. Chỉ 20 đoạn mới chuyển chậm, nhiều đoạn cùng phiên và cùng người; không coi 248 đoạn là 248 người độc lập. Nhãn PVT là phản ứng đo thật; nhãn KSS là tự báo; nhãn máy khép mắt không thay cho hai loại đáp án này.',
      'Bảng kết hợp KSS–PVT trước đó dùng 235 đoạn do yêu cầu có nền KSS, với 184 đoạn không chậm; bảng này dùng 248 đoạn và 197 đoạn không chậm. Không trộn mẫu số hay đổi bảng cũ bằng số mới. Không dùng kết quả này để tuyên bố ngủ gật thật hoặc bảo đảm an toàn khi lái xe.',
      f"{len(v['protected'])} tệp nguồn, dự đoán cũ và tệp EEG gốc khớp mã kiểm nội dung trước/sau. Không sửa nguồn hoặc dự đoán cũ. Lần truy cập tìm tài liệu web mới trong lượt này gặp route_not_found; không có kết quả tra cứu web mới thành công để viện dẫn. Căn cứ hiện tại là công thức triển khai đã kiểm và hồ sơ thí nghiệm đã lưu, không phải một tổng quan tài liệu mới hoàn tất.",
      '', 'TỆP ĐỌC TIẾP',
      str(OUT/'summary.json'), str(OUT/'protocol.json'),str(OUT/'results.json'),
      str(OUT/'diagnostics.json'),str(OUT/'verification.json'),str(OUT/'per_sample.csv'),
      str(PREV/'report/BAO_CAO_THAY_EEG_RUN04.txt'),
      str(POC/'plans/20261207_webcam_eeg_next_stage/sol_kss/KSS_REVIEW.txt'),
      str(POC/'plans/20261208_kss_precautionary_next_stage/BO_SUNG_SAU_THU_EEG_20261208.txt'),
      '', 'TRẠNG THÁI THỰC HIỆN',
      'Đã hoàn thành phép thử EEG, phân tích và báo cáo. Bản demo thống nhất, xuất mô hình và tích hợp cảnh báo webcam vẫn là việc tiếp theo trong kế hoạch; chưa triển khai các phần đó trong lượt này.'
    ])
    (OUT/'KET_QUA_VA_HUONG_TIEP.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    addendum='''BỔ SUNG KẾ HOẠCH SAU PHÉP THỬ EEG — 08/12/2026

Yêu cầu mới của người dùng cho phép thử thêm thầy. Vì vậy điều tạm dừng thêm thầy trong kế hoạch trước đã được mở lại có giới hạn: một họ thầy EEG thêm quan hệ pha, ghi quy tắc trước khi chạy. Phép thử nay đã hoàn tất và không qua điều kiện thay thế; không mở tiếp nhiều cấu hình trong đợt 3–7 ngày.

Giữ một hướng nghiên cứu: camera đánh giá nguy cơ buồn ngủ và kiểm khả năng dự báo suy giảm phản ứng. Dùng chung nguồn camera, thời gian và kiểm chất lượng; chấm KSS và PVT riêng. Không tuyên bố hai nhánh có cùng bộ đặc trưng hoặc đã được tích hợp phần mềm.

Thứ tự trình bày:
1. Phong: phương pháp KSS theo phiên và nghiên cứu thầy–trò; 60 giây là cửa sổ số đo, bảng cả phiên thường quan sát khoảng 600 giây. Có EEG lúc học ở một số cấu hình, không phải mọi bản xuất đều có EEG.
2. KSS hai phút: ứng viên ra quyết định phòng ngừa sớm trong phiên, giữ 10 số đo, nhãn <=5/>=6. Không cần bật cả Phong cả phiên và bản hai phút thành hai cảnh báo trong demo.
3. PVT tương lai: phần kiểm chứng mở rộng, dùng quá khứ trước t để dự đoán vùng t+30 đến t+60. Đây là câu hỏi khác KSS của phiên; không coi KSS cao là bằng chứng chắc chắn tương lai chậm.
4. Vai trò EEG: bảng cùng cấu hình có/không thầy và các đối chứng; báo cả thử thành công lẫn thất bại. Không gắn kết luận có ích cho EEG chỉ vì một nhánh có điểm khá.

Việc tiếp theo theo ưu tiên:
- Khóa bản KSS 120 giây và cách trích/nền/ngưỡng đã chốt; chuẩn bị bản phát lại video có nhật ký và kiểm tái tạo trước khi tích hợp webcam.
- Demo chỉ phát cảnh báo chính theo KSS 120 giây, khi có đủ dữ liệu. Mô hình đang ước lượng nhãn KSS đầu phiên, không đo được điểm KSS thật tức thời. Đầu ra thấp không khẳng định tỉnh táo.
- Nếu minh họa nhánh tương lai, tách rõ điểm dự đoán ở t với đáp án chỉ mở khi kết thúc t+60. Không ghép hai điểm bằng điều kiện một trong hai báo thì báo: phép ghép trước đã làm tăng báo nhầm.
- Hoàn thiện báo cáo từ các dự đoán đã lưu. Nếu còn thời gian và có dữ liệu mới phù hợp, kiểm kỹ thuật trên người chưa dùng phát triển với camera/PVT đồng bộ và KSS đúng mốc. Một người quay thử chưa xác nhận hiệu năng trên người mới.
- Nếu demo chưa tái tạo đúng, sửa thời gian/đặc trưng/chất lượng trước; không đổi mô hình hoặc ngưỡng chỉ để màn hình có cảnh báo đẹp.

Kết quả thầy mới: trò camera bắt 33/51, báo nhầm 52/197, BA theo người 65,39%; F_MEAN 36/51, 57/197, BA 70,05%. Đoạn mới chuyển chậm 11/20 so với 12/20. Không thay F_MEAN và không đưa thầy mới vào cảnh báo chính.

Đã làm: thí nghiệm mới, kiểm và phân tích. Chưa làm trong lượt này: demo, xuất mô hình mới, tích hợp suy luận vào công cụ webcam. Kế hoạch cũ và các kết quả lịch sử được giữ nguyên để truy vết.
'''
    plan=POC/'plans/20261208_kss_precautionary_next_stage/BO_SUNG_SAU_THU_EEG_20261208.txt'
    plan.write_text(addendum,encoding='utf-8')
    summary=dict(status='completed_verified_with_numerical_diagnostic_limit',date_local='2026-12-08',
       decision='No promotion; keep KSS120 precautionary demo plan and F_MEAN future research baseline.',
       cohort=read(OUT/'protocol.json')['cohort'],screens=r['screens'],
       primary={a:r['evaluations'][a]['ba']['metrics'] for a in LABELS},
       future_groups=diagnostic['group_sizes'],newly_slow={a:groups['ba'][a]['newly_slow'] for a in LABELS},
       teacher_fits=1148,student_fits=208,aborted_initial_replay_probe_fits=2,
       numerical_diagnostic=dict(strict_gradient_1e5_passed=False,failed_fits=744,max=v['max_objective_gradient']),
       comparison=comp,independent_agents=False,web_refresh='failed_route_not_found',
       plan_addendum=str(plan),demo_implemented=False)
    dump(OUT/'summary.json',summary)
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'): shutil.copyfile(p,snapshot/p.name)
    dep=snapshot/'dependencies';dep.mkdir(exist_ok=True)
    for p in [PREV/'past_distill/run_family_b.py',R2/'code/run_new_candidates.py',
              R2/'code/threshold_rules.py',R1/'code/evaluate_tabular.py']:
        shutil.copyfile(p,dep/p.name)
    dump(OUT/'source_manifest.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    protected={p:sha(p)==h for p,h in read(OUT/'protected_before.json').items()}
    assert all(protected.values())
    dump(OUT/'final_integrity.json',dict(status='passed',protected=protected,plan_sha=sha(plan)))
    dump(OUT/'status.json',dict(status='complete',stage='reported_and_verified',promoted=False,
        numerical_diagnostic_limit=True,independent_agents=False))
    dump(OUT/'artifact_manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*')
        if p.is_file() and p.name!='artifact_manifest.json'})
    print('REPORT',OUT/'KET_QUA_VA_HUONG_TIEP.txt',flush=True)
    print('CHANGES',changes,flush=True)
    print('PLAN',plan,flush=True)

if __name__=='__main__': main()
