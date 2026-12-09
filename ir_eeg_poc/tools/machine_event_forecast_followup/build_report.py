from common import *
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'camera10_lr':'Camera cũ: 10 giây','camera_long_lr':'Camera: lịch sử dài, tuyến tính',
 'camera_long_hgb':'Camera: lịch sử dài, phi tuyến','eeg_teacher':'Thầy điện não EEG','eog_teacher':'Thầy tín hiệu mắt EOG',
 'emg_teacher':'Thầy điện cơ EMG','fusion_lr':'Ghép camera + EEG/EOG/EMG',
 'late_fusion':'Trung bình điểm camera và ba thầy','camera_student':'Học trò camera từ ba thầy',
 'camera_student_shuffled':'Học trò với điểm thầy bị xáo','camera_long_lr_rank':'Camera: điểm so với quá khứ',
 'fusion_lr_rank':'Ghép tín hiệu: điểm so với quá khứ','camera_student_rank':'Học trò: điểm so với quá khứ',
 'ecg_diagnostic':'Điện tim ECG: chỉ chẩn đoán'}

def main():
    results=read(RUN/'final_results.json');revised=read(RUN/'final_revised_results.json')
    verified=read(RUN/'verification.json');assert verified['all_passed']
    names=['camera10_lr','camera_long_hgb','camera_student','camera_student_shuffled','fusion_lr','eeg_teacher','eog_teacher','emg_teacher']
    stats=[results[m]['operating_points']['5'] for m in names]
    yy=np.arange(len(names))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.3,1]},constrained_layout=True)
    early=np.array([q['hits_at_least_5s'] for q in stats]);late=np.array([q['hits'] for q in stats])-early
    ax.barh(yy,early,color='#16746a',label='Báo trước ≥5 giây')
    ax.barh(yy,late,left=early,color='#d49a3b',label='Báo trước <5 giây')
    ax.set_yticks(yy,[NAMES[m] for m in names]);ax.invert_yaxis();ax.set_xlim(0,8)
    ax.set_xlabel('Số sự kiện bắt được / cùng 70 sự kiện')
    ax.legend(loc='lower right',fontsize=9)
    for y,q in zip(yy,stats):ax.text(q['hits']+.1,y,f"{q['hits']}/70",va='center')
    fa=[q['false_alarms_per_proxy_hour'] for q in stats]
    bx.barh(yy,fa,color='#677a88');bx.set_yticks(yy,['']*len(names));bx.invert_yaxis();bx.set_xlim(0,15)
    bx.set_xlabel('Đợt báo không khớp / giờ âm máy')
    for y,q in zip(yy,fa):bx.text(q+.15,y,f'{q:.2f}',va='center')
    fig.suptitle('Cùng cách chọn ngưỡng trong nhóm học: mục tiêu 5 báo không khớp/giờ\nNhãn máy giả định đúng; kết quả trên người giữ ngoài có thể vượt mục tiêu.',fontsize=12)
    fig.savefig(RUN/'so_sanh_du_bao.png',dpi=160);plt.close(fig)
    lines=['TRUY NGUYÊN DỰ BÁO SỚM VÀ THỬ CÁC THẦY — 07/12/2026','',
      'KẾT LUẬN TRƯỚC MẮT',
      'Đã truy nguyên, đọc tài liệu, thử thầy mới và chạy chưng cất thật sang học trò camera. Chưa có cảnh báo sớm đủ ổn định. Điểm đáng tiếp tục nhất là cách mô hình hóa diễn biến camera theo thời gian; thêm nhiều thầy chưa giải quyết được khả năng dùng trên người khác.',
      'Camera phi tuyến dùng lịch sử dài bắt 5/70 sự kiện, trải trên người 7, 9, 11; 4/70 được báo trước ít nhất 5 giây. Nhánh cũ cũng bắt 5/70 nhưng đều ở người 14, chỉ 1/70 báo trước ít nhất 5 giây. Đổi lại, báo không khớp tăng từ 0,78 lên 3,90 lần/giờ. Đây là dấu hiệu đáng theo, chưa phải kết quả tốt: vẫn bỏ sót 65/70 sự kiện.',
      'Học trò camera nhận kiến thức của EEG/EOG/EMG bắt 6/70, có 3 lần báo trước ít nhất 5 giây, báo không khớp 2,73/giờ. Đối chứng xáo điểm thầy bắt 2/70, báo không khớp 1,95/giờ. Cả 6 lần của học trò đều thuộc người 14; bỏ người đó khỏi phép chấm còn 0/41. Chưa chứng minh lợi ích chuyển sang người khác, cũng không phải phép so ở cùng tỷ lệ báo nhầm thực tế.',
      '',
      'VÌ SAO LƯỢT TRƯỚC HẦU NHƯ KHÔNG BÁO?',
      '1. Có tín hiệu xếp hạng nhưng chưa đủ tách ở mức ít báo nhầm. Tất cả 70 sự kiện của các nhánh EEG/EOG cũ không vượt ngưỡng báo. Một số lượt chọn ngưỡng lớn hơn 1, tức không phát báo. Hạ cố định xuống 0,5 bắt được thêm nhưng tạo khoảng 70–90 báo không khớp/giờ ở các nhánh camera/EEG. Việc quét ngưỡng này chỉ để chẩn đoán, không dùng chọn ngưỡng triển khai.',
      'Điểm mô hình được học với trọng số cân bằng lớp và người, không phải xác suất đã hiệu chỉnh. Điểm 0,99 không có nghĩa 99% sẽ ngủ gật. Ngưỡng cao phản ánh khó phân tách và khó chuyển điểm giữa người, không tự nó chứng minh lỗi phần mềm.',
      '2. Dữ liệu dương độc lập ít và lệch người. 70 sự kiện chính chỉ nằm ở 6 người; người 14 có 29, người 7 có 21. Hàng trăm mốc 1 giây gần nhau không phải hàng trăm tình huống độc lập. Tổng thời gian âm máy chỉ 2,562 giờ; một báo sai đã tương ứng khoảng 0,39/giờ. AUC gộp của camera cũ khoảng 0,747 nhưng trung bình AUC từng người có mốc dương chỉ khoảng 0,566. AUC là khả năng xếp điểm dương trên âm, không phải tỷ lệ sự kiện báo trước đúng.',
      '3. Chỗ thiếu dữ liệu và điều kiện tạo đáp án làm giảm phạm vi chấm. Trong 80/150 sự kiện dài chưa vào mẫu số: 21 thiếu lịch sử camera đạt yêu cầu, 21 thiếu cache/đầu vào điện sinh lý chung, 38 bị điều kiện quan sát tương lai hoặc sự kiện đang diễn ra. Giữ những chỗ chưa biết là chưa biết.',
      'Đã sửa riêng một điều kiện quá chặt trong bản thử mới: một sự kiện tương lai đã nhìn trọn đủ để xác nhận đáp án có sự kiện, dù chỗ khác của khoảng tương lai bị mất hình. Khôi phục 70 mốc dương và 7 sự kiện, thành 77 sự kiện; 25 mốc đang diễn ra được phân loại rõ hơn. Mặt nạ thời gian âm không đổi. Không sửa đáp án lịch sử hoặc phiếu người dùng.',
      '4. Chỉ kéo dài lịch sử chưa đủ. Hồi quy tuyến tính với lịch sử dài chỉ bắt 1/70. Dùng mô hình cây tăng cường phi tuyến trên cùng đặc trưng bắt 5/70 ở ba người; loại người 14 khỏi phép chấm vẫn còn 5/41. Kết quả gợi ý cần mô hình hóa quan hệ giữa các biểu hiện, không chỉ cộng thêm số trung bình.',
      '5. Chưa thấy bằng chứng lệch hàng giây là nguyên nhân chính. Audit đồng bộ đã có của 29 phiên cho độ lệch camera ở phân vị 95% từ 7,45 đến 11,47 mili giây; độ trôi tối đa 4,23 mili giây. Đây là kiểm tra nhật ký đã có, không phải chứng nhận đồng bộ vật lý tuyệt đối. Kiểm tra cắt tương lai của bộ lọc và đặc trưng cũng đạt.',
      '6. Đích đang dùng là sự kiện khép mắt theo máy, chưa phải thời điểm ngủ gật có chuyên gia xác nhận. Phát hiện khép mắt đúng lúc xảy ra không bảo đảm có dấu hiệu 5–10 giây trước đó. Đáp án huấn luyện hiện cho phép bất kỳ báo trước nào từ hơn 0 tới 10 giây; vì vậy còn thưởng cả báo sát sự kiện, chưa tối ưu trực tiếp yêu cầu ít nhất 5 giây.',
      '',
      'ĐÃ THỬ NHỮNG GÌ',
      'EEG là điện não đồ; EOG là tín hiệu điện liên quan mắt; ECG là điện tim; EMG là điện cơ. Thầy học dự báo đích máy từ từng nguồn sinh lý; học trò học từ nhãn máy và điểm mềm của thầy, nhưng khi dự đoán chỉ nhận camera. Mỗi điểm mềm cho người học được tạo bởi thầy chưa học trên người đó.',
      'Giữ nguyên 12.323 mốc chung và 70 sự kiện cho phép so chính. Dùng 10 giây đầu vào, thêm tổng hợp từ các mốc quá khứ 20/60 giây, tức có thể bao phủ tới 70 giây tín hiệu camera/EEG. Nhánh tim dùng đoạn 60 giây và lịch sử tổng hợp tới 120 giây. Có cờ độ phủ; không lấp dữ liệu bằng tương lai. EEG dùng thành phần phổ tương đối của Cz/C3/C4/Pz, bỏ Fz vùng trán; không khẳng định đã loại mọi ảnh hưởng từ mắt.',
      'Giữ trọn từng người ngoài nhóm học; ba nhóm người bên trong chọn ngưỡng. Cố định một hồi quy logistic và một mô hình cây tăng cường nông, không dò một lưới tham số. Có thầy đơn, ghép đầu vào, trung bình điểm, học trò chưng cất, đối chứng xáo điểm thầy, và biến thể so điểm hiện tại với 120 giây quá khứ. 3.380 lượt khớp gồm các tầng chia người, phép sửa chất lượng và phép đổi đáp án; không phải 3.380 mô hình độc lập được chọn lấy tốt nhất.',
      'Đã xem sóng tim: bản tìm đỉnh ban đầu đếm đôi ở một số đoạn. Bản sửa loại được các đỉnh phụ rõ tại các đoạn kiểm tra 2-2, 7-3, 14-3, nhưng các phiên 4-1/4-3/12-1 còn hình dạng khó kết luận, 6-1 có đoạn tín hiệu yếu. Vì vậy ECG chỉ giữ ở mức chẩn đoán; kết quả ghép và học trò cuối dùng EEG/EOG/EMG, không dùng ECG. Các thử ban đầu còn lưu nhưng đã đánh dấu thay thế.',
      '',
      'BẢNG CHÍNH — MỨC CHỌN NGƯỠNG 5/GIỜ TRONG NHÓM HỌC',
      'Phương án | Bắt /70 | Báo trước ≥5 giây | Báo không khớp/giờ | Số người có báo đúng']
    for m,v in results.items():
        q=v['operating_points']['5'];nperson=sum(a['hits']>0 for a in q['by_person'])
        lines.append(f"{NAMES[m]} | {q['hits']}/70 | {q['hits_at_least_5s']}/70 | {q['false_alarms_per_proxy_hour']:.2f} | {nperson}")
    lines += ['', 'Giờ âm là thời gian theo nhãn máy, không phải người đã xác nhận không có sự kiện. Mục tiêu 5/giờ chỉ dùng chọn ngưỡng trong nhóm học; ghép trực tiếp tín hiệu vượt lên 12,10/giờ trên người giữ ngoài. Khi dùng mục tiêu chặt 1/giờ, tất cả nhánh đều bắt 0/70; riêng học trò vẫn có 1 báo không khớp. Không coi im lặng là thành công.',
      'Số báo ngoài phạm vi chấm cũng được giữ lại. Camera phi tuyến và học trò không được chấm chỉ bằng báo đúng/báo sai; bảng chi tiết final_results.json tách báo trong sự kiện đang diễn ra, thiếu tương lai, vùng bảo vệ và báo lặp.',
      '', 'PHÉP SỬA ĐÁP ÁN — CHẤM TRÊN 77 SỰ KIỆN',
      'Không trộn các mẫu số. Học lại cùng cách chia người:']
    for m,v in revised.items():
        q=v['revised']['5']
        lines.append(f"{NAMES[m]}: {q['hits']}/77; ≥5 giây {q['hits_at_least_5s']}/77; báo không khớp {q['false_alarms_per_proxy_hour']:.2f}/giờ.")
    lines += ['Camera phi tuyến bắt 8/77, trong đó 7 thuộc 70 sự kiện cũ và 1 thuộc số khôi phục; bỏ người 14 vẫn còn cả 8. Tuy nhiên chỉ 2/77 báo trước ít nhất 5 giây và báo không khớp 5,85/giờ. Sửa điều kiện dữ liệu giúp dùng thêm bằng chứng nhưng chưa chữa được cảnh báo sớm.',
      '', 'ĐỘ CHẮC CHẮN',
      'Lấy mẫu lại theo toàn bộ người, giữ nguyên dự đoán: phần tăng tỷ lệ báo trước ≥5 giây của camera phi tuyến so với camera cũ có khoảng mô tả 95% từ khoảng -2,07 đến +14,29 điểm phần trăm. Khoảng này còn chứa 0. So học trò với thầy xáo cũng chỉ là tín hiệu thăm dò, phụ thuộc một người và một cách xáo. Dữ liệu phát triển đã được dùng nhiều lần; không gọi đây là bộ kiểm độc lập hoặc chứng minh lợi ích chắc chắn.',
      '', 'HƯỚNG TIẾP DO ASTRA ĐỀ XUẤT — CHƯA CHẠY',
      'Ưu tiên 1: giữ camera phi tuyến làm nhánh đối chứng mạnh hơn; đổi mục tiêu huấn luyện để yêu cầu thời gian báo trước tối thiểu 5 giây, chẳng hạn sự kiện bắt đầu trong 5–15 giây tới. Phân biệt rõ các sự kiện đang diễn ra và vùng 0–5 giây. Chấm cùng số đợt báo, thời gian báo trước và số người có kết quả; không chỉ xem AUC.',
      'Ưu tiên 2: thử một nền cá nhân cố định lấy từ đoạn đầu đã xảy ra, có kiểm tra đủ quan sát; so với nền trượt hiện tại. Đo thay đổi của mắt và EEG so với nền. Đoạn đầu không được mặc định là tỉnh táo; gọi đó là nền tham chiếu, không phải nhãn tỉnh.',
      'Ưu tiên 3: thêm thầy quan hệ giữa kênh EEG và diễn biến thời gian, dựa trên lý do trong tài liệu 2018/2019. Cần một thầy thể hiện lợi ích trên nhiều người ở cùng ngân sách báo sai trước khi đưa vào học trò. Giữ thầy xáo và kiểm việc học trò chỉ dùng camera khi chạy.',
      'Thầy PVT — bài kiểm phản ứng tâm vận động — hoặc thang tự báo buồn ngủ KSS có thể hỗ trợ học trạng thái suy giảm tỉnh táo ở thang thời gian dài hơn. Đây là đích khác, chưa được thử trong lượt này và không được gán thành đáp án khép mắt hoặc ngủ thật. Mô hình PVT/F_MEAN cũ giữ nguyên.',
      'Tiêu chí đi tiếp: báo trước ≥5 giây trên nhiều người có sự kiện; cải thiện vẫn còn khi bỏ người đóng góp chính; báo không khớp trên người giữ ngoài không vượt ngân sách đã chọn; số báo ngoài phạm vi chấm và tỷ lệ thiếu dữ liệu không tăng bị che giấu. Những tiêu chí này là cổng nghiên cứu, chưa phải tiêu chuẩn an toàn triển khai.',
      'Chưa cần bạn quay thêm hoặc duyệt từng gợi ý để thực hiện các thử nghiệm dùng giả định nhãn máy. Khi cần khẳng định báo trước ngủ thật, đích đó sẽ cần nguồn xác nhận phù hợp; lượt hiện tại chưa giải quyết câu hỏi ấy.',
      '', 'KIỂM CHỨNG VÀ PHẠM VI',
      '10 kiểm thử tình huống đạt. 13 nhóm kiểm chứng kết quả đạt: tách người trong 3.380 lượt khớp, 156 bộ điểm thầy chéo, tái tạo dự đoán/métric, đối chứng camera cũ khớp chính xác, cắt tương lai của tín hiệu/đặc trưng. 228 tệp được bảo vệ và 29 EDF gốc không đổi. Không sửa dữ liệu duyệt người, không tự tích duyệt, không thay mô hình đang dùng.',
      'Phiên này không có công cụ tạo agent con Sol. Các nhánh được assistant hiện tại thực hiện; những tiến trình tính toán chạy đồng thời không phải agent độc lập. Không có phản biện Sol riêng. Kết luận mang vai trò tổng hợp Astra, không giả lập việc nhiều agent đã duyệt.',
      '', 'TỆP ĐỂ ĐỌC VÀ CHẠY LẠI',
      'NGHIEN_CUU_TAI_LIEU.txt: bảy nhóm tài liệu đã đọc, đường dẫn và giới hạn áp dụng.',
      'final_results.json / final_revised_results.json: kết quả chính cuối cùng và phép đổi đáp án.',
      'final_provenance.json: nguồn từng nhánh, phân biệt thử đầu và bản thay thế.',
      'root_cause_audit.json / exclusion_detail.json / revised_target_audit.json: nguyên nhân định lượng.',
      'verification.json / ecg_visual_review.json: kiểm chứng và xem sóng.',
      'Mã: tools/machine_event_forecast_followup/. Không thay bất kỳ mã hay dự báo cũ.']
    text='\n'.join(lines)+'\n'
    (RUN/'KET_LUAN_ASTRA.txt').write_text(text,encoding='utf-8')
    rowshtml=''.join('<tr><td>'+html.escape(NAMES[m])+'</td>'+''.join(f'<td>{s}</td>' for s in (
        f"{v['operating_points']['5']['hits']}/70",v['operating_points']['5']['hits_at_least_5s'],
        f"{v['operating_points']['5']['false_alarms_per_proxy_hour']:.2f}"))+'</tr>' for m,v in results.items())
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kết luận dự báo sớm</title><style>body{font:17px/1.65 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#183c36;background:#f8faf9}h1{line-height:1.2}img{width:100%}table{width:100%;border-collapse:collapse;background:white}td,th{border-bottom:1px solid #cbd8d5;padding:10px;text-align:left}pre{white-space:pre-wrap;font:inherit;background:white;padding:24px;border:1px solid #cbd8d5}</style><h1>Đã tìm được hướng đáng theo; chưa đủ cảnh báo sớm ổn định</h1><p>Camera phi tuyến bắt đúng ở ba người. Học trò từ thầy vẫn phụ thuộc một người. Nhãn máy được dùng theo giả định bạn đã cho phép.</p><img src="so_sanh_du_bao.png" alt="So sánh phát hiện và báo không khớp"><table><tr><th>Phương án</th><th>Bắt</th><th>Trước ≥5 giây</th><th>Báo không khớp/giờ</th></tr>'+rowshtml+'</table><p><a href="NGHIEN_CUU_TAI_LIEU.txt">Tài liệu nghiên cứu</a> · <a href="verification.json">Kiểm chứng</a> · <a href="final_results.json">Số liệu đầy đủ</a></p><pre>'+html.escape(text)+'</pre></html>'
    (RUN/'BAO_CAO.html').write_text(page,encoding='utf-8')
    status=dict(state='completed_local_analysis',early_warning_ready=False,model_promoted=False,
        local_experiments_complete=True,unfulfilled_request='Independent Sol-agent execution unavailable in this session',
        independent_sol_agents=False,primary_events=70,revised_events=77,fits=3380,
        final_result='Camera temporal nonlinear probe improves spread and lead time, not overall event recall; teacher student remains concentrated in person14.',
        files=['KET_LUAN_ASTRA.txt','BAO_CAO.html','NGHIEN_CUU_TAI_LIEU.txt','final_results.json','final_revised_results.json','verification.json'])
    write(RUN/'status.json',status)
    write(RUN/'summary.json',status)
    agent=read(RUN/'agent_execution.json')
    for x in agent['workstreams']:x['status']='completed locally; not independent agent execution'
    write(RUN/'agent_execution.json',agent)
    print(RUN/'KET_LUAN_ASTRA.txt')

if __name__=='__main__':main()
