import os
from collections import Counter
from pathlib import Path

import numpy as np

from utils import HERE,ROOT,SOURCE,read,save,sha
from analysis import MODELS

def report(out):
    summary=read(out/'summary.json');prep=read(out/'prepare_summary.json');resources=read(out/'resources.json')['models']
    pooled=read(out/'pooled_metrics.json');runs=read(out/'results.json');selected=read(out/'selected_configurations.json')
    models=summary['models'];pairs=summary['paired'];errors=read(out/'error_examples.json');splits=read(out/'splits.json')
    review=read(out/'coverage_visual_review.json')
    if (out/'report_path.json').exists():
        own=read(out/'report_path.json');target=ROOT/own['path'];assert sha(target)==own['sha256'],'Report edited externally; refuse overwrite'
    else:
        base=ROOT/'reports/16_ket_qua_E4A_anh_vung_mat_20261030.md';target=base;n=2
        while target.exists():target=base.with_stem(base.stem+f'_{n:02d}');n+=1
    rel=lambda p:Path(os.path.relpath(p,target.parent)).as_posix()
    link=lambda name,p:f'[{name}]({rel(p)})'
    al=lambda name,p:link(name,out/p)
    pm=lambda m,k:models[m]['pooled'][k]['mean']
    f=lambda v,n=1:f'{v:.{n}f}'
    pct=lambda x:f(100*x)
    ci=lambda v:'['+'; '.join(f'{100*x:+.1f}' for x in v)+']'
    numeric=[];s=[]
    def add(x):s.append(x)
    def tab(header,rows,record=False):
        add('| '+' | '.join(header)+' |\n|'+'|'.join(['---']*len(header))+'|')
        for row in rows:
            line='| '+' | '.join(map(str,row))+' |';add(line)
            if record:numeric.append(line)
        add('')
    mainpair=pairs[0]
    uncertain=mainpair['bootstrap_CI95_BA'][0]<=0<=mainpair['bootstrap_CI95_BA'][1]
    conclusion='**Chưa đủ bằng chứng phân biệt ảnh mắt với G30 theo chỉ số chính.** Không được kết luận hai cách tương đương.' if uncertain else '**Khoảng chênh lệch theo người không chứa 0 trong phép thăm dò này; vẫn cần kiểm chứng trên người mới.**'
    add('# Kết quả E4A: học KSS từ ảnh hai mắt trong 30 giây\n')
    add('Ngày thực hiện **30/10/2026, Asia/Bangkok (UTC+7)**. Cấu hình `E4A_eye_from_scratch_v1.0.0`. Đây là nghiên cứu thăm dò trên DROZY đã dùng nhiều lần; **không phải kiểm tra độc lập mới**.\n')
    add('## 1. Đã biết thêm điều gì và chưa biết gì?\n')
    add(f'**Đã chạy đầy đủ nhánh E4A học từ đầu bằng KSS:** ảnh hai mắt E30, 3 lượt ngoài × 3 seed (ba số điều khiển khởi tạo ngẫu nhiên/thứ tự học: 11, 29, 47). So trên đúng **558 đoạn 30 giây, 14 người, 31 phiên**, gồm **292 đoạn nhãn thấp và 266 đoạn nhãn cao**. Ảnh mắt không làm mất thêm đoạn nào trong 558 đoạn cũ.\n')
    add(f'E30 đạt **{pct(pm("E30","balanced_accuracy"))}% độ đúng cân bằng**, G30 **{pct(pm("G30","balanced_accuracy"))}%**, logistic **{pct(pm("logistic","balanced_accuracy"))}%**. Đây là điểm gộp trên 558 đoạn cho từng seed rồi trung bình các seed. E30 − G30 = **{100*mainpair["delta_pooled_BA"]:+.1f} điểm phần trăm**, khoảng 95% theo người **{ci(mainpair["bootstrap_CI95_BA"])}**. {conclusion}\n')
    add('**Phát hiện về đầu vào:** kỹ thuật cắt mắt giữ đúng ảnh nguồn và đủ vùng quanh các điểm mắt; bề ngang mắt gốc ở trung vị chỉ khoảng 9,6–9,8 pixel (điểm ảnh). Ảnh phóng không tạo thêm chi tiết bờ mi. Chưa có nhãn mở/đóng do người xác nhận trong các tệp tìm thấy, nên **chưa đánh giá được độ chính xác EAR đối với trạng thái mắt**.\n')
    add(f'**Điểm yếu cần đọc cùng điểm tổng:** E30 tìm ra {pct(pm("E30","high_recall"))}% đoạn nhãn cao nhưng báo cao nhầm {pct(pm("E30","false_alarm_rate"))}% đoạn nhãn thấp. Trong lượt ngoài 1, cả ba seed đều báo cao cho toàn bộ 188 đoạn. Chưa có cơ sở chọn E30 làm hệ thống cảnh báo thực tế từ kết quả này.\n')
    add('**Chưa biết:** nguyên nhân chính của lỗi KSS; hiệu quả trên người/camera mới; khả năng nhận từng sự kiện ngủ gật; tốc độ toàn hệ thống trên ESP32-P4. Ảnh nhỏ, điểm mặt, nhãn theo phiên và cách học đều là giả thuyết cần đối chứng, chưa phải nguyên nhân đã chứng minh.\n')
    add('## 2. Đã chạy phần nào của E4; phần nào chưa chạy?\n')
    add(f'Đã kiểm kê nhãn mắt và nguồn cũ; xem 14 ảnh phát triển vùng cắt từ người học; khóa một quy tắc cắt; tạo ảnh cho 591 mốc có nhãn/video; kiểm kỹ thuật; nhật ký phủ dữ liệu ghi {review["samples"]} ảnh đã xem; chạy thử nhỏ 32 đoạn học và 16 đoạn chọn trong 2 vòng; chạy **9 lượt chọn bên trong ở seed 11**, rồi **9 lượt học lại/chấm ngoài ở seed 11, 29, 47**. Điểm thử nhỏ không được dùng trong kết luận.\n')
    add('Tái sử dụng **21 bản chấm cũ**: G30 9 bản, logistic 3 bản và I30 9 bản đối chiếu phụ; không học lại các đối chứng để tìm điểm đẹp. Điều kiện tái sử dụng được kiểm riêng và các trọng số được chạy lại kiểm dự đoán ở bước xác minh cuối.\n')
    add('**Chưa chạy:** nhánh học trước (pretraining — học công việc khác trước khi học KSS), dữ liệu MRL/DMD hoặc bộ ngoài, điện não đồ (EEG), đầu vào miệng/góc đầu, lượng tử hóa và triển khai/đo ESP32-P4. Không tuyên bố đã xong toàn E4 hoặc E3–E8.\n')
    add('## 3. Mỗi mô hình nhận gì và dự đoán nhãn gì?\n')
    add('**KSS (Karolinska Sleepiness Scale)** là mức buồn ngủ người tham gia tự báo từ 1 đến 9, được gán theo phiên: **1–5 → thấp (0), 7–9 → cao (1), bỏ 6**. Một đoạn nhãn cao vẫn có thể có mắt mở; nhãn này không nói từng ảnh mắt đóng hay từng lần ngủ gật. Mọi mô hình bên dưới dự đoán cùng nhãn KSS này.\n')
    tab(['Mô hình','Đầu vào cho một đoạn 30 giây','Cách xử lý'],[
      ['E30, ảnh hai mắt','150 thời điểm × 2 ảnh xám 16×32; 2 dấu thiếu mỗi thời điểm','Bộ ảnh dùng chung biến mỗi mắt thành 8 số; ghép 16 số + 2 dấu thiếu, chuyển thành 16 số rồi xử lý thời gian'],
      ['G30, đối chứng chính','150 thời điểm × (EAR trái, EAR phải, 2 dấu thiếu)','Chuyển 4 số thành 16 số rồi dùng cùng bộ thời gian'],
      ['Logistic, đối chứng đơn giản','16 thống kê EAR trên 30 giây','Bộ phân loại học trọng số cho các thống kê'],
      ['I30, đối chiếu phụ','150 ảnh mặt 64×64 và dấu thiếu','Bộ ảnh toàn mặt khác E30; cùng bộ thời gian']])
    add('**EAR (Eye Aspect Ratio)** là tỷ lệ mở mắt hình học: trung bình hai khoảng dọc mí chia bề ngang mắt, không có đơn vị. Logistic lấy mỗi mắt 8 số: trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất, phân vị 10%/50%/90% và tỷ lệ thiếu. Phân vị 10% là mức khoảng 10% số đo nằm bên dưới. Đây chưa là bộ đếm chớp mắt hoặc phép đo thời gian mắt đóng đã kiểm chứng.\n')
    add('E30 dùng **CNN (Convolutional Neural Network — mạng tích chập)**, tức các bộ lọc nhỏ học mẫu ảnh. Hai mắt dùng chung bộ lọc 1→4→8→8 kênh; từng ảnh 16×32 qua ba lớp lọc rồi lấy trung bình không gian, còn 8 số. Giữ thứ tự mắt trái/phải khi ghép; không cần lật ảnh. Các số trung gian học bằng KSS, **không gọi là xác suất mắt đóng**.\n')
    add('Bộ thời gian giữ nguyên thiết kế G30/I30: hai lớp tích chập một chiều 16→8→16, bộ lọc dài 5, bước 2; trung bình rồi phân loại. Một vị trí sau hai lớp nhìn tối đa 13 mẫu, khoảng 2,6 giây. Trung bình trên cả 30 giây chưa chứng minh học được mọi quan hệ dài 30 giây. Đệm đối xứng bên trong chỉ đọc cửa sổ quá khứ đã có.\n')
    add('Mạng xuất hai điểm thô rồi đổi thành điểm lớp cao trong 0–1. Điểm 0,8 chưa có nghĩa xác suất buồn ngủ ngoài đời đúng 80%. Ngưỡng phân loại chọn từ người validation, không chỉnh bằng người chấm ngoài.\n')
    add('## 4. Ảnh mắt thực tế và kiểm tra vùng cắt\n')
    add('**Phát triển quy tắc:** chỉ xem ảnh của nhóm học ở lượt ngoài 0, lượt trong 0: người **1, 4, 5, 6, 9, 12, 13**; lấy một ảnh ở giữa mỗi phiên có nhãn, tổng 14 ảnh. Sau khi xem, giữ nguyên một quy tắc ban đầu và khóa trước khi quét độ phủ/học. Không dùng điểm dự đoán của người ngoài để chỉnh vùng cắt.\n')
    add('**Cắt bằng điểm tự động cùng khung:** mắt trái là điểm 42–47, mắt phải 36–41, đếm từ 0. Tâm là trung điểm hai khóe; gọi w là khoảng cách hai khóe theo pixel. Chiều cao hộp h = max(4, làm tròn lên w), chiều rộng = 2h. Hộp phải ở trong ảnh, chứa cả sáu điểm mắt và w ≥ 2 pixel; không xoay hoặc làm trơn. Hộp 2:1 đổi thành 32×16 bằng nội suy tuyến tính, giữ tỷ lệ hình. **Không dùng điểm manual để cắt.**\n')
    tab(['Số đo từ điểm tự động, trên các mẫu mắt hợp lệ của 591 mốc','Trái','Phải'],[
      ['Bề ngang mắt trung vị (pixel)',f(prep['eye_span_px']['left']['median'],2),f(prep['eye_span_px']['right']['median'],2)],
      ['Bề ngang, phân vị 10%–90% (pixel)',f"{prep['eye_span_px']['left']['q10']:.2f}–{prep['eye_span_px']['left']['q90']:.2f}",f"{prep['eye_span_px']['right']['q10']:.2f}–{prep['eye_span_px']['right']['q90']:.2f}"],
      ['Độ cao bao sáu điểm mí trung vị (pixel)',f(prep['eye_landmark_height_px']['left']['median'],2),f(prep['eye_landmark_height_px']['right']['median'],2)]],True)
    add('Độ cao trên là độ cao tọa độ tự động, chưa là độ mở thật do người xác nhận. Những thống kê này tính trên ảnh lấy mẫu 5 lần/giây, khác nhóm 710 ảnh manual thưa ở kiểm định cũ.\n')
    add(f'![Ảnh thật phủ các phiên: vùng video, pixel mắt gốc phóng 8 lần và đầu vào mạng]({rel(out/"review/coverage_03.jpg")})\n')
    if review['samples']==93:
        add('**Quan sát tạm của AI:** đã xem đủ 8 bảng, 93 ảnh = 3 ảnh mỗi phiên, phủ 14 người và 31 phiên. Hộp nằm ở vùng mắt; chưa thấy mất khóe/mí rõ trong bảng để kết luận cắt sai. Một số ảnh rất mờ/khe mắt hẹp, như 4-2; mẫu cuối 14-3 có góc đầu khó và mắt trái khó thấy. Không ép chúng thành mở/đóng. Chưa có xác nhận độc lập về kính, che khuất hoặc bờ mi của toàn bộ video. 93 ảnh chọn có chủ đích để phủ phiên, không phải mẫu ngẫu nhiên cho tỷ lệ cắt đúng.\n')
    else:
        add(f'Nhật ký lần chạy này ghi **{review["samples"]} ảnh phủ dữ liệu đã được xem**. Có sẵn 93 ảnh để rà soát; không coi việc tạo ảnh là đã duyệt. Không sao nhận xét của lần bàn giao cũ thành một lượt quan sát mới.\n')
    add('Kiểm tự động đã đối chiếu **177.300 dòng truy vết mắt**, **88.650 mốc lấy ảnh**, **174.832 giá trị EAR hợp lệ** từ nguồn; giải mã đủ **435.282 khung** của 31 phiên có nhãn; lấy lại độc lập một khung mỗi phiên và so pixel hai vùng cắt với cache. Tất cả 31 khung kiểm lại khớp. Chứa điểm tự động và khớp pixel xác nhận kỹ thuật, chưa xác nhận điểm đặt đúng bờ mi. Độ biến thiên bộ lọc Laplace trong bảng chỉ là số mô tả độ tương phản/nhòe, không dùng làm ngưỡng loại ảnh hoặc chứng nhận chất lượng.\n')
    add('Các mẫu thiếu chỉ do dấu ảnh/khung không hợp lệ đã có ở đợt trước: **2.468 mẫu-mắt**, tương ứng 1.234 thời điểm của hai mắt. Không phát sinh hộp mới bị loại do w nhỏ, ngoài ảnh hoặc không chứa điểm trong lần này.\n')
    add('**Nhãn mắt tách khỏi KSS:** tọa độ manual, nhận xét chất lượng điểm và KSS không phải nhãn mở/đóng. Không tìm thấy tệp nhãn mở/đóng đã được người xác nhận trong phạm vi kiểm kê workspace/tên tệp Downloads; bản duyệt chỉ lưu trong trình duyệt chưa xuất không được coi đã kiểm kê. '+al('Kiểm kê nhãn','eye_label_inventory.json')+'. '+al('Trang 93 ảnh chờ xác nhận','review_index.html')+' và '+al('bảng nhập riêng từng mắt','human_eye_review_queue.csv')+' cho phép mở/đóng/không xác định, mờ, che, cắt sai, thiếu ảnh. Nhãn mắt đang để trống, không đi vào mô hình E4A. '+al('Nhật ký AI đã xem','coverage_visual_review.json')+' ghi rõ chưa được con người xác nhận.\n')
    add('## 5. Dữ liệu thực dùng, phần bị loại, độ phủ và chia người\n')
    add('Nguồn cũ có 36 video/42 ô người–phiên; 6 ô thiếu video không tạo mốc giả. Bỏ 5 phiên KSS=6 (95 mốc), còn 31 phiên và 591 mốc có nhãn/video. Tập chung E0–E2 có 558 đoạn; giữ nguyên đầy đủ trong E4A. Các phiên 4-2, 5-3, 6-3 vẫn dùng được cho camera dù đồng bộ EEG trước đây không chắc; E4A không đọc EEG.\n')
    tab(['Phạm vi','Số đoạn','Độ phủ trên 591','Độ phủ trên 558 cũ'],[
      ['Mốc đủ nhãn/video',591,'100,0%','không áp dụng'],['Ảnh hai mắt đạt điều kiện riêng',562,pct(562/591)+'%','558/558'],
      ['Giao chính thức dùng so mọi cách',558,pct(558/591)+'%','100,0%'],['Bị loại khỏi giao',33,pct(33/591)+'%','không mất thêm'] ],True)
    add('Chốt trước học: từng mắt có ≥90% mẫu hợp lệ và không thiếu liên tục quá 1 giây; mỗi khung không quá cũ 0,1 giây. Tập chính còn phải đạt tập giao cũ, gồm kiểm tra cả 5 giây cuối, nên 4 đoạn ảnh mắt riêng đạt vẫn không thêm vào phép so này. 33 đoạn bị loại hoàn toàn theo quy tắc cũ; không loại thêm ảnh khó theo điểm mô hình hoặc nhận xét AI. '+al('Bảng từng mốc và lý do','windows.csv')+' giữ cả các mốc loại. Các lý do có thể chồng nhau nên không cộng số lần vi phạm thành số đoạn.\n')
    reasons=Counter(x for r in read(out/'windows.json') if not r['common_valid'] for x in r['old_exclusion_reasons'])
    tab(['Lý do cũ trên 33 đoạn bị loại','Số lần'],sorted(reasons.items()))
    add('Ví dụ chấm ở 60 giây: chỉ dùng ảnh trong **[30,60)**, tức từ 30 giây và trước 60 giây. Lấy 150 mốc 30,1; 30,3; …; 59,9 giây. Với mỗi mốc, chọn ảnh gốc gần nhất ở quá khứ; ảnh mắt và EAR dùng đúng chỉ số khung đó. Thời điểm thật lấy từ tệp timestamp — dấu thời gian của ảnh — không lấy chỉ số khung chia tốc độ danh nghĩa. Không dùng ảnh tương lai để sửa vùng cắt.\n')
    add('**Train** là người cho học trọng số; **validation** là người chọn số vòng/ngưỡng; **test ngoài** là người chấm sau khi khóa lựa chọn. **Fold** là một lượt chia người. Giữ nguyên cả danh sách người ngoài, danh sách đoạn và 3 nhóm học/chọn bên trong mỗi lượt; mọi nhóm cần thiết đủ hai lớp.\n')
    tab(['Lượt ngoài','Người chấm ngoài','Đoạn phát triển thấp/cao','Đoạn chấm thấp/cao'],[
      [r['fold'],', '.join(map(str,r['test_subjects'])),f"{sum(1 for i in r['development'] if read_cached_label(out,i)==0)}/{sum(1 for i in r['development'] if read_cached_label(out,i)==1)}",
        f"{sum(1 for i in r['test'] if read_cached_label(out,i)==0)}/{sum(1 for i in r['test'] if read_cached_label(out,i)==1)}"] for r in splits])
    add('Xem '+al('toàn bộ chỉ số chia người','splits.json')+' và '+link('số người/đoạn của 24 nhóm cũ',SOURCE/'split_counts.csv')+'. Một người không xuất hiện ở cả nhóm học và nhóm chấm của cùng lượt.\n')
    add('## 6. Điều kiện giữ giống nhau và khác biệt còn lại\n')
    add('Giữ cùng 558 đoạn, nhãn theo phiên, khung ảnh, nhịp 5 lần/giây, lịch sử 30 giây, cách chia người, quy tắc chọn ngưỡng và ngân sách sàng lọc. **Epoch** là một vòng qua các đoạn học; **seed** là số điều khiển khởi tạo ngẫu nhiên/thứ tự học để có thể chạy lại. Chọn bằng seed 11; giữ cả 11, 29, 47 khi chấm, không chọn riêng seed tốt.\n')
    add('Mỗi ứng viên ảnh mắt chỉ có một cấu trúc. Tối đa 30 epoch, dừng nếu độ đúng cân bằng/Macro-F1 validation không cải thiện 5 vòng; giữ epoch tốt đầu tiên. Chọn ngưỡng 0,10–0,90 bước 0,05; hòa thì Macro-F1, gần 0,5 rồi ngưỡng nhỏ hơn. Trung vị ba epoch tốt nhất được làm tròn để học lại; ngưỡng cuối chọn từ dự đoán validation ghép ngoài nhóm học. Cùng số vòng/ngưỡng cho ba seed cuối mỗi lượt.\n')
    tab(['Lượt','Epoch tốt nhất của 3 nhóm trong','Epoch học lại E30','Ngưỡng KSS cao E30'],[
      [r['fold'],', '.join(map(str,r['inner_best_epochs'])),r['refit_epochs'],f(r['threshold'],2)] for r in selected],True)
    add('Chuẩn hóa ảnh E30 chỉ học một trung bình/độ lệch chuẩn trên pixel mắt hợp lệ của train tương ứng. Ảnh thiếu thành 0 sau chuẩn hóa, thêm dấu thiếu và triệt dãy số ảnh thiếu sau bộ ảnh; không mặc định thiếu là mắt đóng hoặc nhãn thấp. G30 điền EAR thiếu bằng trung bình train rồi chuẩn hóa, giữ dấu thiếu. Logistic điền trung vị và chuẩn hóa từ train. Cân bằng lớp tính từ số đoạn train. Không dùng người ngoài để học bất kỳ thống kê nào. Thuật toán cập nhật trọng số Adam, tốc độ cập nhật 0,001 và 32 đoạn mỗi lô giữ như đợt trước; không tăng cường ảnh.\n')
    tab(['Khác biệt','E30','G30','I30'],[
      ['Đầu vào ảnh','2 mắt 16×32 mỗi thời điểm','2 EAR + 2 dấu thiếu','1 mặt 64×64 mỗi thời điểm'],
      ['Bộ xử lý ảnh','Dùng chung hai mắt, mỗi mắt 8 số','Không có','Toàn mặt thành 16 số; bộ lọc khác'],
      ['Lớp chuyển sang 16 số','18→16','4→16','17→16'],
      ['Tham số',2562,1418,3194],['Bộ thời gian','16→8→16','16→8→16','16→8→16']],True)
    add('Vì bộ ảnh, vùng cắt và số tham số khác nhau, kết quả là so **hai hệ thống đầu vào cụ thể** trong ngân sách này; chưa tách riêng hiệu ứng thông tin ảnh khỏi khả năng học của bộ ảnh. E30 vẫn phụ thuộc điểm tự động để tìm vùng mắt; không phải hệ thống đã bỏ khâu tìm điểm. I30 nhìn thêm vùng mặt ngoài mắt nên chỉ là đối chiếu phụ.\n')
    add('Cho phép dùng lại G30/logistic/I30 vì không đổi 558 đoạn, chỉ số chia, EAR, người học và chuẩn hóa của chúng; kiểm toán 21 bản chấm/trọng số. '+al('Bằng chứng tái sử dụng','baseline_reuse_audit.json')+'. Nếu mất thêm đoạn hoặc đổi tập học/chuẩn hóa thì không tự động giữ đối chứng cũ; mã hiện dừng khi phát hiện mất đoạn chung.\n')
    add('## 7. Kết quả chính, ghép cặp và độ dao động\n')
    add('**Độ đúng cân bằng** = trung bình tỷ lệ nhận đúng hai lớp: đúng 80% thấp và 60% cao thì được 70%. Luôn đoán một lớp được 50% khi có đủ hai lớp. **Macro-F1** là trung bình điểm F1 hai lớp, cân đối độ đúng của các lần báo và mức tìm đủ mẫu; thang 0–1, không phải tỷ lệ ảnh đúng. Tỷ lệ tìm ra cao tính trên 266 đoạn KSS cao; báo cao nhầm tính trên 292 đoạn KSS thấp.\n')
    add('**Bảng chính:** gộp cả ba nhóm người chấm để có đủ 558 đoạn cho từng seed, rồi trung bình ba seed. Logistic có một dự đoán cố định, không tạo ba bản độc lập. Điểm chính này khớp cách tính chênh lệch ghép cặp.\n')
    tab(['Cách','Đúng cân bằng (%)','Macro-F1','Tìm ra cao (%)','Báo cao nhầm (%)','Độ phủ 591 (%)'],[
      [m,pct(pm(m,'balanced_accuracy')),f(pm(m,'macro_f1'),3),pct(pm(m,'high_recall')),pct(pm(m,'false_alarm_rate')),pct(558/591)] for m in MODELS],True)
    add('Ví dụ quy đổi từ tỷ lệ ở bảng, **không phải hai nhóm mới thật gồm 100 đoạn**:\n')
    for m in ['E30','G30','logistic']:
        add(f'- **{m}:** trong 100 đoạn nhãn cao, mô hình tìm ra khoảng **{pct(pm(m,"high_recall"))}**; trong 100 đoạn nhãn thấp, báo cao nhầm khoảng **{pct(pm(m,"false_alarm_rate"))}**.')
    add('\n**Cách gộp khác:** báo cáo 15 dùng trung bình không trọng số của các lượt/seed. Giữ cột đó ở bảng dưới để đối chiếu; khác biệt với bảng chính do mỗi lượt có số đoạn và tỷ lệ lớp khác nhau, không phải học lại đối chứng. “±” là độ lệch chuẩn giữa các lượt/seed, không phải khoảng tin cậy trên người mới.\n')
    tab(['Cách','Trung bình lượt/seed ± độ lệch chuẩn (%)','Điểm gộp từng seed: trung bình ± độ lệch chuẩn (%)'],[
      [m,f"{100*models[m]['fold_seed']['balanced_accuracy']['mean']:.1f} ± {100*models[m]['fold_seed']['balanced_accuracy']['std']:.1f}",
       f"{100*pm(m,'balanced_accuracy'):.1f} ± {100*models[m]['pooled']['balanced_accuracy']['std']:.1f}"] for m in MODELS],True)
    add('**Từng lượt ngoài và seed của E30** (mọi mô hình có bảng đầy đủ trong '+al('results.csv','results.csv')+'):\n')
    tab(['Lượt','Seed','Số đoạn','Đúng cân bằng (%)','Macro-F1','Tìm ra cao (%)','Báo nhầm (%)'],[
      [r['fold'],r['seed'],r['metrics']['windows'],pct(r['metrics']['balanced_accuracy']),f(r['metrics']['macro_f1'],3),pct(r['metrics']['high_recall']),pct(r['metrics']['false_alarm_rate'])] for r in runs if r['model']=='E30'],True)
    add('**Bảng nhầm lẫn:** thứ tự cột [báo thấp, báo cao]. Với mạng, cộng ba seed để giữ số nguyên: mỗi đoạn được chấm 3 lần, **không phải 1.674 đoạn độc lập**. Logistic chỉ một lần, 558 đoạn.\n')
    tab(['Cách','Nhãn thật thấp → [thấp, cao]','Nhãn thật cao → [thấp, cao]','Số lần chấm cùng tập'],[
      [m,models[m]['confusion_sum'][0],models[m]['confusion_sum'][1],models[m]['confusion_repeats']] for m in MODELS],True)
    add('**Ghép cặp:** mỗi cặp cùng người, cùng đoạn, cùng seed; logistic được ghép cùng một dự đoán cho cả ba seed ảnh. Chênh = E30 trừ đối chứng, tính bằng **điểm phần trăm**: 60% → 63% là +3 điểm. Lấy mẫu lại theo người (bootstrap) 2.000 lần: mỗi lần lấy 14 người có hoàn lại, giữ mọi phiên/đoạn và cả ba seed đi cùng. Tính điểm gộp từng seed rồi trung bình; khoảng 95% là phân vị 2,5% và 97,5%.\n')
    tab(['Cặp','Chênh đúng cân bằng (điểm %)','Khoảng 95% theo người','Dao động chênh lượt/seed: TB ± SD','Chênh Macro-F1 [khoảng 95%]'],[
      [f'E30 − {r["second"]}',f'{100*r["delta_pooled_BA"]:+.1f}',ci(r['bootstrap_CI95_BA']),
       f'{100*r["fold_seed_delta_mean"]:+.1f} ± {100*r["fold_seed_delta_std"]:.1f}',
       f'{r["delta_pooled_macro_f1"]:+.3f} [{r["bootstrap_CI95_macro_f1"][0]:+.3f}; {r["bootstrap_CI95_macro_f1"][1]:+.3f}]'] for r in pairs],True)
    for r in pairs:
        text='chưa đủ bằng chứng phân biệt theo độ đúng cân bằng; không chứng minh tương đương' if r['bootstrap_CI95_BA'][0]<=0<=r['bootstrap_CI95_BA'][1] else 'khoảng chênh không chứa 0 trong phép thăm dò này, cần kiểm chứng người mới'
        add(f'- E30 − {r["second"]}: **{text}**. Lấy mẫu có hai lớp {r["bootstrap_valid"]}/2.000; bỏ và ghi nhận {r["bootstrap_missing_class_skipped"]} lần thiếu lớp.')
    add('\nBa khoảng chưa điều chỉnh việc xem nhiều cặp. Quy tắc thực dụng chốt trước là cần cân nhắc lợi ích khoảng 3 điểm phần trăm cùng tỷ lệ tìm ra cao, báo nhầm và độ phủ; một thứ hạng trung bình chưa đủ chọn hệ thống.\n')
    add(f'![Điểm gộp và khoảng chênh theo người]({rel(out/"results_plot.png")})\n')
    add('**Từng người:** bảng dưới là trung bình các seed. Với người chỉ có một lớp, số có dấu * là tỷ lệ nhận đúng lớp có mặt, **không phải độ đúng cân bằng hai lớp**. Không điền lớp vắng bằng 0. '+al('Bảng đầy đủ từng người/từng seed','per_subject.csv')+' giữ tỷ lệ cao và báo nhầm riêng.\n')
    persons=read(out/'per_subject.json');pr=[]
    for person in range(1,15):
        rr=[r for r in persons if r['model']=='E30' and r['subject']==person];cm=rr[0]['confusion_matrix'];counts=[sum(cm[0]),sum(cm[1])];row=[person,f'{counts[0]}/{counts[1]}']
        for mode in MODELS:
            q=[r for r in persons if r['model']==mode and r['subject']==person]
            key='balanced_accuracy' if q[0]['balanced_accuracy'] is not None else 'mean_recall_present_classes'
            row.append(pct(np.mean([r[key] for r in q]))+('*' if key!='balanced_accuracy' else ''))
        pr.append(row)
    tab(['Người','Đoạn thấp/cao','E30 (%)','G30 (%)','Logistic (%)','I30 (%)'],pr,True)
    add('**Chi phí đo trên máy tính:** CPU (bộ xử lý trung tâm) Intel Core Ultra 7 155H, PyTorch CPU, 4 luồng. Các mốc đối chứng là phép đo ngày 28/10 được tái sử dụng; E30 đo ngày 30/10. Khác thời điểm/chạy nền có thể ảnh hưởng tốc độ; không coi khác biệt nhỏ là thứ hạng phần cứng chắc chắn.\n')
    tab(['Cách','Tham số','Tổng học chọn (giây)','Tổng học lại (giây)','Trung vị/đoạn (ms)','Bộ nhớ tiến trình lấy mẫu cao nhất (MiB)'],[
      [r['model'],r['parameters'],f(r['inner_training_seconds'],2) if r['inner_training_seconds'] is not None else 'không tách riêng',f(r['refit_training_seconds'],2),f(r['single_window_ms_median'],3),f(r['process_sampled_peak_working_set_bytes']/2**20,1)] for r in resources],True)
    pilot=read(out/'pilot.json');er=next(r for r in resources if r['model']=='E30')
    add(f'E30 chạy thử nhỏ mất {pilot["seconds"]:.3f} giây cho 2 vòng; ngoại suy bảo thủ {pilot["estimated_conservative_full_seconds"]/60:.1f} phút và giữ nguyên ngân sách trước xem điểm ngoài. Thực tế tổng thời gian hàm học chọn + học lại là {(er["inner_training_seconds"]+er["refit_training_seconds"])/60:.2f} phút, chưa gồm chuẩn bị/kiểm định/phân tích; không phải thời gian toàn công việc. Chuẩn bị và giải mã/cắt ảnh mất {prep["seconds"]:.2f} giây.\n')
    add(f'E30 có **{er["float32_weight_bytes"]:,} byte trọng số float32** (số thực 32-bit, 4 byte/số); đầu vào cả đoạn gồm ảnh và dấu thiếu cần **{er["input_float32_bytes"]:,} byte** ở float32. MiB = 2²⁰ byte; ms = mili giây = 0,001 giây. Bộ nhớ tiến trình bao gồm Python, thư viện, cache và trạng thái các lượt trước; không phải bộ nhớ riêng của mạng hoặc yêu cầu bộ nhớ trên bo. Đỉnh bộ nhớ tiến trình do hệ điều hành ghi từ đầu tiến trình E30 là {er["process_lifetime_peak_working_set_bytes"]/2**20:.1f} MiB; số trong bảng là cao nhất ở các lần lấy mẫu trong hàm học.\n')
    add('Đo mạng từ ảnh mắt cắt sẵn → chuẩn hóa → bộ ảnh → bộ thời gian → điểm KSS; mỗi bản chấm khởi động trước 3 lần, đo 15 đoạn riêng lẻ. Thời gian **không gồm** giải mã video, tìm mặt, tìm 68 điểm hoặc cắt ảnh trực tiếp. Logistic đo từ 16 thống kê đã có; chi phí tính thống kê cũ khoảng 0,123 ms/đoạn theo lô, chưa phải toàn luồng. Chi phí tìm mặt/điểm **chưa được đo** và có thể chi phối; không suy tốc độ hoặc bộ nhớ ESP32-P4.\n')
    add('## 8. Ví dụ dự đoán sai truy về được khung gốc\n')
    add('Sau chấm, với mỗi cách chọn một đoạn sai ở mọi seed, ưu tiên điểm xa ngưỡng nhất. Chọn có chủ đích để xem lỗi; không dùng các ví dụ này chỉnh mô hình. “Sai” ở đây là khác KSS của phiên, không chứng minh trạng thái ngủ/tỉnh ở ảnh.\n')
    tab(['Cách','Đoạn / KSS / nhãn thật','Điểm cao theo seed','Ngưỡng','Dự đoán'],[
      [r['model'],f"{r['window_id']} / {r['kss']} / {'cao' if r['label'] else 'thấp'}",', '.join(f'{p:.3f}' for p in r['probabilities']),
       ', '.join(f'{p:.2f}' for p in r['thresholds']),', '.join('cao' if p else 'thấp' for p in r['predictions'])] for r in errors],True)
    add(f'![Ba khung mỗi ví dụ sai; ảnh video có hộp mắt và pixel mắt phóng]({rel(out/"error_examples.jpg")})\n')
    add(al('Truy vết lỗi','error_examples.json')+' lưu nguồn video/điểm/thời gian, ba chỉ số khung gốc, thời điểm thực và hai hộp cắt cho từng đoạn. '+al('Bảng truy vết mọi khung lấy mẫu','eye_frame_trace.csv')+' có người, phiên, khung từ 0, dòng nguồn từ 1, thời điểm yêu cầu/thực, hộp, kích thước gốc và lý do thiếu. Ảnh chỉ minh họa 3/150 thời điểm, không thay nhãn mắt.\n')
    add('## 9. Giới hạn và đúng một bước tiếp theo\n')
    add('- Chỉ 14 người đã được nghiên cứu nhiều lần; thêm seed hoặc đoạn không tăng người độc lập. Khoảng lấy mẫu lại không tính đủ bất định khi đổi tập học/thiết kế và không biến DROZY thành kiểm tra độc lập mới.\n- KSS theo phiên chưa là nhãn trạng thái mắt, nhãn từng sự kiện hoặc dự báo sớm. Không đổi báo nhầm theo đoạn thành số lần báo mỗi giờ.\n- Chỉ một mô hình nhỏ học từ đầu; chưa biết bộ ảnh khác/học trước sẽ thế nào. Ngưỡng từ mô hình validation có thể lệch thang sau học lại; giữ ngưỡng khóa theo quy trình.\n- Mắt nhỏ, góc khó và điểm tự động chưa được xác nhận độc lập toàn bộ. Kiểm kỹ thuật và ảnh AI không đủ kết luận EAR sai hoặc ảnh ít chi tiết là nguyên nhân chính.\n- 5 mẫu/giây có thể bỏ lỡ biến đổi ngắn. Không có dữ liệu người/camera mới, EEG, nhánh học trước hoặc số đo P4 trong đợt này.\n')
    add('**Đúng một bước tiếp theo được đề xuất:** con người rà soát 93 ảnh trong hàng chờ, xác nhận riêng trạng thái và chất lượng từng mắt, giữ “không xác định” khi mơ hồ. Đây là một đợt kiểm định đầu vào; chỉ sau khi có nhãn đủ tin mới đo độ chính xác EAR/trạng thái ảnh trên phần đã xác nhận. Việc con người duyệt **chưa được thực hiện trong E4A**.\n')
    add('## 10. Tệp bàn giao, lệnh chạy lại và kiểm tra\n')
    add('Mọi đầu ra mới nằm trong '+link('thư mục E4A có ngày',HERE/'README.md')+'. Không sửa dữ liệu, mã, cấu hình, trọng số, dự đoán hoặc báo cáo cũ. Dấu vân tay SHA-256 nhận ra thay đổi nội dung; tệp lớn như video/ảnh/cache bảo toàn theo kích thước và thời điểm sửa, không tuyên bố đã băm toàn bộ video.\n')
    if (out/'verification.json').exists() and read(out/'verification.json').get('passed'):
        v=read(out/'verification.json')
        add(f'**Kiểm tra đã đạt:** tính lại độc lập {v["verified_prediction_rows"]:,} dòng dự đoán bằng sklearn (thư viện tính chỉ số); chạy lại cả {v["checkpoint_replays"]} bản trọng số mới/cũ, chênh điểm lớn nhất {v["max_checkpoint_probability_difference"]}; tính lại 6.000 phép lấy mẫu ghép cặp theo người; kiểm {v["internal_links_checked"]} liên kết nội bộ không hỏng. Giữ nguyên {v["original_metadata_files_checked"]:,} tệp cũ theo kích thước/thời điểm sửa và {v["original_content_hash_files_checked"]:,} tệp theo SHA-256, không có tệp cũ thay đổi.\n')
    groups=[('Cấu hình và mã',[(HERE/'protocol.json','cấu hình'),(out/'frozen_protocol.json','bản khóa'),(HERE/'data.py','cắt/đọc ảnh'),(HERE/'networks.py','mạng'),(HERE/'training.py','học/chọn/chấm'),(HERE/'checks.py','kiểm đầu vào'),(HERE/'analysis.py','phân tích'),(HERE/'verify.py','xác minh độc lập')]),
      ('Nguồn và chia người',[(out/'master_windows.json','chỉ mục nguồn'),(out/'splits.json','chia người'),(out/'windows.csv','đoạn hợp lệ/loại'),(out/'baseline_reuse_audit.json','đối chứng dùng lại')]),
      ('Dự đoán và số liệu',[(out/'predictions.csv','dự đoán từng đoạn'),(out/'paired_predictions.csv','dự đoán ghép cặp'),(out/'results.csv','từng lượt/seed'),(out/'pooled_metrics.csv','điểm gộp từng seed'),(out/'per_subject.csv','từng người/seed'),(out/'paired_comparisons.json','chênh và khoảng'),(out/'resources.json','chi phí'),(out/'summary.json','tổng hợp')]),
      ('Dấu khóa và nhật ký',[(out/'crop_rule_locked.json','khóa vùng cắt'),(out/'selection_complete.json','khóa lựa chọn'),(out/'evaluation_started.json','bắt đầu chấm ngoài'),(out/'prepare.log','chuẩn bị'),(out/'check.log','kiểm đầu vào'),(out/'pilot.log','thử nhỏ'),(out/'selection.log','chọn'),(out/'evaluation.log','chấm'),(out/'environment.json','môi trường')]),
      ('Kiểm tra bàn giao',[(out/'verification.json','xác minh cuối'),(out/'preservation_check.json','bảo toàn tệp cũ'),(out/'created_files.json','tệp tạo mới')])]
    for name,entries in groups:add('- '+name+': '+', '.join(link(label,p) for p,label in entries)+'.')
    add('\nChạy lại trong thư mục đầu ra **mới chưa tồn tại**; runner dừng nếu lỗi. Không dùng runner tổng ở gốc vì có thể ghi đè đợt cũ. Bước preview dừng để người chạy xem ảnh và ghi nhận xét thực trước khi khóa; không tự sao nhận xét AI cũ làm một lượt duyệt mới.\n')
    add("```powershell\nSet-Location 'D:\\test_cam\\ir_eeg_poc'\n& '.\\experiments\\20261030_E4A_eye_from_scratch\\run_experiment.ps1' -OutputName 'artifacts_rerun_01'\n```\n")
    content='\n'.join(s)+'\n';target.write_text(content,encoding='utf-8')
    save(out/'report_numeric_rows.json',numeric);save(out/'report_path.json',dict(path=target.relative_to(ROOT).as_posix(),sha256=sha(target)))

_labels=None
def read_cached_label(out,i):
    global _labels
    if _labels is None:_labels=[r['label'] for r in read(out/'master_windows.json') if r['common_valid']]
    return _labels[i]
