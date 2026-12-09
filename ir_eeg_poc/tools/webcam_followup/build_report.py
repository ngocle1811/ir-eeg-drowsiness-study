"""Build a Vietnamese, evidence-linked report from the saved experiment results."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import html
import json
from pathlib import Path
import numpy as np
from quality_sequence import save,sha


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def pct(x):return f'{x*100:.2f}%'.replace('.',',')
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main(out):
    ab=read(out/'ablation/source_results.json');aw=read(out/'ablation/webcam_scores.json')
    hd=read(out/'head_motion/source_results.json');hw=read(out/'head_motion/webcam_scores.json')
    quality={m:read(out/'quality'/m/'summary.json') for m in ('camera_check','practice','pvt')}
    gates=read(out/'evidence/eye_gate_summary.json')
    allrows=[]
    for family,source,web in [('Bớt đặc trưng',ab['recipes'],aw['all_candidate_diagnostics_not_for_selection']),
                              ('Thêm đầu',hd['recipes'],hw['all_candidate_diagnostics_not_for_selection'])]:
        for name,m in source.items():
            if name=='frozen_all_blend':continue
            w=web[name]
            allrows.append([family,name,pct(m['person_ba']),f"{m['fn']}/51",f"{m['fp']}/197",
                            pct(w['ba']),f"{w['tp']}/2",f"{w['fp']}/7"])
    assert len(allrows)==30
    brief=[
        'KẾT QUẢ CẢI TIẾN WEBCAM — 07/12/2026',
        'Việc cần làm trước: mở D:\\test_cam\\MO_QUAY_BO_SUNG.cmd. Giữ mã P001 và đeo kính như thường.',
        'Quay theo thứ tự: kiểm camera 2 phút → tập bấm SPACE 1 phút → PVT tự nhiên 10 phút (lần này tập trung, hạn chế nói/hát) → Kiểm nói/hát/tay 4 phút. Tổng thời gian ghi 17 phút, chưa tính nghỉ.',
        'Bài PVT đo phản ứng: bấm SPACE khi vòng tròn đỏ xuất hiện. Không cố tạo buồn ngủ, không cần diễn ngáp.',
        'Giữ camera ngang mắt, mặt khoảng 1/3–1/2 chiều cao khung và đủ rõ qua kính; ánh sáng dễ chịu, không cố gây chói. Chờ kiểm tệp đạt sau từng lượt.',
        'Nếu có gián đoạn hoặc ngáp tự nhiên, ghi lại ở hộp ghi chú sau lượt. Mọi video giữ nguyên. Không tự xóa đoạn khó.',
        'Tệp mới lưu tại D:\\test_cam\\ir_eeg_poc\\outputs\\webcam_followup_20261207. Chương trình không ghi âm.',
        '',
        'ĐÃ LÀM',
        'So 30 cấu hình (gồm đối chứng): bỏ miệng, chỉ dùng mắt, đổi độ phức tạp mô hình, thêm chuyển động đầu; học/chọn ngưỡng theo người trên cùng 248 cửa sổ của 13 người trong DROZY.',
        'Ngưỡng và cách chọn bản dựa trên DROZY; dự đoán webcam được ghi ra trước bước đọc đáp án webcam. Không sửa nhãn, không chỉnh ngưỡng để khớp chín cửa sổ.',
        'Chưa có bản mới đủ cơ sở thay ba mô hình đã khóa. Kết quả webcam cao nhất vẫn là mốc đã biết 60,71% trên 9 cửa sổ (2 chậm, 7 còn lại); không phải độ chính xác phát hiện buồn ngủ.',
        'Đã thêm kiểm tra tay theo từng vùng mắt/miệng, phát lại 3.900 mẫu ảnh bằng MediaPipe và lưu chuỗi ảnh miệng 48×64 điểm ảnh, 5 mẫu/giây.',
        'Ở PVT, 15/3.000 mẫu bị gắn cờ có thể có tay che miệng; một mẫu khác thiếu hình học. Quanh giây 165, cả ba mẫu đã đối chiếu bị đánh dấu miệng chưa rõ. Đây là cờ rủi ro nhìn thấy, chưa có tỷ lệ đúng toàn bộ video.',
        'Đã chia mô tả chuyển động miệng theo từng đoạn 4 giây, có trạng thái chưa rõ. Không còn diễn giải một đoạn 170 giây như một lần há miệng; chưa có mô hình đã được kiểm chứng để phân biệt ngáp với nói/hát.',
        'Kiểm phản xạ kính hiện chỉ tìm vùng sáng bão hòa; không có mẫu chạm ngưỡng ở ba lượt này. Không kết luận kính không phản xạ hoặc đã xử lý hết che mắt.',
        '39 kiểm thử phần mềm đạt; 24 tệp gốc và 3 tệp dự báo gốc giữ nguyên. Đã kiểm tính chỉ dùng quá khứ ở 65 mốc của chuỗi miệng và 257 cửa sổ đặc trưng đầu.',
        '',
        'VÌ SAO CẦN QUAY THÊM',
        'Lượt tập trung giúp đo khả năng dự báo phản ứng khi ít bị chia sự chú ý. Lượt nói/hát/tay riêng giúp đo báo nhầm và thời gian chương trình không nhìn rõ.',
        'Hướng dẫn trên màn hình chỉ là hành động được yêu cầu, không tự trở thành nhãn đúng. Cần xem lại khoảng thực sự làm hành động; nếu không rõ thì giữ chưa rõ.',
        'Một buổi mới của P001 kiểm được việc lặp lại trên cùng người, chưa chứng minh dùng tốt cho người khác. Sau lượt này nên có thêm lượt tập trung vào ngày khác, rồi mở rộng người tham gia.',
        'Muốn đo bắt đúng ngáp thật cần dữ liệu ngáp thật. Không dùng há miệng theo yêu cầu để thay ngáp thật. YawDD có nói/hát/ngáp, nhưng nguồn chính thức yêu cầu tài khoản IEEE miễn phí để tải; chưa tải/huấn luyện bộ này.',
        '',
        'Mở DOC_KET_QUA.html cùng thư mục để xem bảng 30 cấu hình, ảnh đối chiếu, giới hạn và lệnh chạy lại.'
    ]
    (out/'DOC_KET_QUA.txt').write_text('\n\n'.join(brief)+'\n',encoding='utf-8')
    body='<h1>Đã thử 30 cấu hình; chưa nâng được mốc webcam đáng tin cậy</h1><p class="sub">P001 · 07/12/2026 · Kết quả phát triển, chưa phải xác nhận trên người mới</p>'
    body+='<section class="callout"><h2>Việc bạn làm tiếp</h2><p>Mở <a href="../../../MO_QUAY_BO_SUNG.cmd"><strong>MO_QUAY_BO_SUNG.cmd</strong></a>. Giữ mã <strong>P001</strong>, tiếp tục đeo kính.</p>'
    body+=table(['Thứ tự','Lượt','Thời gian','Mục đích'],[
        [1,'Kiểm camera', '2 phút','Chỉnh ảnh rõ; chờ kiểm tệp đạt.'],
        [2,'Làm quen PVT','1 phút','Bấm SPACE khi vòng tròn đỏ hiện.'],
        [3,'PVT tự nhiên — lần này tập trung, hạn chế nói/hát','10 phút','Đo phản ứng trong điều kiện ít bị chia chú ý.'],
        [4,'Kiểm nói/hát/tay','4 phút','Làm theo 8 đoạn hướng dẫn, lưu tách với PVT.']])
    body+='<p><strong>Tổng thời gian ghi: 17 phút</strong>, chưa tính nghỉ. Đặt camera ngang mắt, mặt khoảng 1/3–1/2 chiều cao khung; giữ vị trí ổn định, ánh sáng dễ chịu. Không cố thiếu ngủ, gây chói, dụi mắt hoặc diễn ngáp. Nếu ngáp tự nhiên thì cứ để xảy ra và ghi chú sau lượt.</p><p>Tệp mới ở <code>D:\\test_cam\\ir_eeg_poc\\outputs\\webcam_followup_20261207</code>. Chương trình không ghi âm. Hướng dẫn xuất hiện trên màn hình được lưu với giờ thực tế, nhưng không tự trở thành nhãn hành vi.</p></section>'
    body+='<h2>1. Đã kéo được kết quả lên chưa?</h2><p><strong>Chưa có bản mới đủ cơ sở thay mô hình chính.</strong> Ba bản gốc giữ nguyên. Mốc webcam cao nhất đã biết vẫn là <strong>60,71%</strong>: bắt được 1/2 đoạn phản ứng chậm và nhận đúng 5/7 đoạn còn lại. Có hai mô hình thử cũng đạt 60,71% trên chín đoạn nhưng không vượt mốc này; xem bảng đầy đủ bên dưới. Chín đoạn của cùng một người không đủ để kết luận hiệu quả tổng quát.</p>'
    body+='<p>PVT là bài bấm phím để đo thời gian phản ứng. Mỗi “cửa sổ” ở đây là một lần dự báo: dùng 60 giây hình ảnh đã qua, bỏ cách 30 giây rồi chấm phản ứng trong 30 giây tiếp theo. Ví dụ dùng hình giây 0–60 để dự báo giây 90–120. Đáp án chậm là phản ứng trung bình từ 450 mili giây (0,45 giây) trở lên, với ít nhất 3 phản hồi hợp lệ. Giữ nguyên quy tắc này ở mọi bản.</p>'
    body+='<p>BA (balanced accuracy, độ chính xác cân bằng) là trung bình tỷ lệ nhận đúng hai nhóm. BA dự báo phản ứng ở đây không phải điểm nhận diện ngáp hay buồn ngủ. Với chỉ hai đoạn chậm, bắt đúng thêm một đoạn làm độ nhạy tăng 50 điểm phần trăm và BA tăng 25 điểm phần trăm nếu nhóm còn lại không đổi.</p>'
    # The highest historical webcam package used 219 source rows; the new experiment uses all 248.
    body+='<p>Các phép thử mới cùng học trên <strong>248 cửa sổ của 13 người</strong>, trong đó 51 cửa sổ chậm và 197 cửa sổ còn lại. Đối chứng tương ứng là H30_reference_full248, vốn đạt 46,43% trên webcam. Mốc 60,71% lịch sử thuộc H30_paired219, học trên nhóm 219 cửa sổ; không dùng chênh lệch giữa hai nhóm học để tuyên bố một cải tiến.</p>'
    show=['all_blend','no_mouth_blend','eyes_only_base_lr0.03']
    rows=[]
    labels={'all_blend':'Đối chứng đủ mắt–miệng–lông mày','no_mouth_blend':'Bỏ miệng','eyes_only_base_lr0.03':'Chỉ mắt, mô hình đơn giản'}
    for n in show:
        m=ab['recipes'][n];w=aw['all_candidate_diagnostics_not_for_selection'][n]
        rows.append([labels[n],pct(m['person_ba']),f"{m['fn']}/51",f"{m['fp']}/197",pct(w['ba']),f"{w['tp']}/2",f"{w['fp']}/7"])
    for n,label in [('head_base_lr0.03','Thêm chuyển động đầu, giảm lỗi đếm gộp'),('head_without_mouth_lr0.3','Thêm đầu và bỏ miệng')]:
        m=hd['recipes'][n];w=hw['all_candidate_diagnostics_not_for_selection'][n]
        rows.append([label,pct(m['person_ba']),f"{m['fn']}/51",f"{m['fp']}/197",pct(w['ba']),f"{w['tp']}/2",f"{w['fp']}/7"])
    body+=table(['Cấu hình','BA theo người ở DROZY','Bỏ sót nguồn','Báo nhầm nguồn','BA webcam','Bắt được chậm webcam','Báo nhầm webcam'],rows)
    body+='<p>BA theo người cho người có nhiều đoạn và người có ít đoạn ảnh hưởng công bằng hơn: tính tỷ lệ theo từng người trong mỗi nhóm rồi lấy trung bình. Số lỗi đếm gộp vẫn được ghi riêng. Nhánh thêm đầu có bản giảm từ 15 xuống 12 bỏ sót và từ 57 xuống 50 báo nhầm ở nguồn; tuy vậy BA theo người giảm và bản đó báo chậm cả 9/9 đoạn webcam. Đây là lý do chưa chọn bản ấy.</p>'
    body+='<h2>2. Cách so sánh để tránh tăng điểm do đã nhìn đáp án</h2><p>Mỗi lượt giữ riêng toàn bộ một người để chấm; 12 người còn lại được chia tiếp để học và chọn ngưỡng. Chuẩn hóa số đo và cân trọng số chỉ dùng phần học. Thử 24 cấu hình mắt/miệng/lông mày trước, rồi thêm 6 cấu hình dùng chuyển động đầu. Nhánh đầu dùng 32 số tóm tắt vị trí mũi tương đối, độ nghiêng đường nối hai mắt và khoảng cách hai mắt trong 60 giây/10 giây đã qua. Đây là đại lượng hình học hai chiều, không phải góc đầu 3D hoặc nhãn gật ngủ.</p>'
    body+=table(['Quy trình chọn mô hình','BA theo người ở nguồn','Bỏ sót/51','Báo nhầm/197'],[
        ['Đối chứng gốc',pct(ab['recipes']['all_blend']['person_ba']),15,57],
        ['Chọn trong 24 cấu hình bằng phần học bên trong',pct(ab['nested_selection']['person_ba']),ab['nested_selection']['fn'],ab['nested_selection']['fp']],
        ['Chọn nhánh đầu bằng phần học bên trong',pct(hd['nested']['person_ba']),hd['nested']['fn'],hd['nested']['fp']]])
    body+='<p>Khi tự chọn cấu hình mà vẫn giữ người chấm ở ngoài, cả hai quy trình chưa vượt đối chứng theo BA theo người. Tệp dự đoán webcam được lưu trước bước ghép đáp án. Không chỉnh ngưỡng theo chín đoạn của P001. Bộ DROZY đã dùng trong nhiều vòng nghiên cứu; toàn bộ kết quả này vẫn là phát triển. Khoảng bất định lấy mẫu lại theo cả người được lưu trong JSON, không coi 248 cửa sổ là 248 người độc lập.</p>'
    body+='<h2>3. Đã thêm kiểm tay che theo từng vùng</h2><p>Đã chạy bộ tìm bàn tay và điểm mặt MediaPipe trên <strong>3.900 mẫu ảnh</strong> ở tốc độ 5 mẫu/giây, dùng đúng mốc máy nhận khung hình. Mỗi mắt và miệng có hộp riêng. Nếu hình bàn tay chồng đáng kể lên hộp thì gắn cờ “có thể bị che”, chuyển phần quan sát đó sang chưa rõ. Không coi chưa rõ là mắt mở hay tỉnh.</p>'
    qrows=[]
    for m,label in [('camera_check','Kiểm camera'),('practice','Tập'),('pvt','PVT')]:
        q=quality[m];g=gates[m];mr=q['regions']['mouth']
        qrows.append([label,q['rows'],mr['hand_samples'],f"{mr['observed_unknown_s']:.2f} giây",g['unknown_pairs'],f"{g['unknown_supported_s']:.2f} giây"])
    body+=table(['Lượt','Số mẫu','Mẫu miệng có cờ tay','Thời gian miệng chưa rõ','Mẫu cặp mắt chưa rõ','Thời gian mắt chưa rõ'],qrows)
    body+='<p>Khoảng giây 165 của PVT, cả ba mẫu 164,758; 164,972 và 165,159 giây bị gắn cờ tay che miệng. Bộ hình học cũ cho miệng hợp lệ ở các mẫu này. Phần mắt vẫn còn được giữ nếu chưa có cờ ở mắt. Ảnh đối chiếu cho thấy mắt có lúc hẹp/nhắm thật; không tự kết luận điểm nhắm mắt cao là sai chỉ vì tay che miệng.</p>'
    body+='<p>Thời gian “chưa rõ” trong bảng là ước tính từ mẫu ảnh: một mẫu chỉ được tính là còn đại diện đến mẫu kế tiếp, tối đa 0,30 giây. Không phải thời lượng che được người chấm xác nhận. Ở ảnh tập giây 47,564, tay đang chỉnh kính và máy gắn cờ một mắt; mức che thật còn cần duyệt.</p>'
    body+='<p><strong>Chưa đo độ đúng của bộ che mặt.</strong> Hình bao bàn tay chỉ là xấp xỉ; tay không được tìm thấy không chứng minh vùng đó nhìn rõ. Trong bản thử này không có mẫu cặp mắt có điểm nhắm cao nào được chuyển thành chưa rõ chỉ nhờ bộ lọc mới; chưa có bằng chứng giảm báo nhắm mắt nhầm. Kiểm phản xạ kính mới chỉ tìm ánh sáng bão hòa và chưa gắn cờ mẫu nào. Phản xạ không bão hòa, gọng kính và che một phần vẫn có thể lọt.</p>'
    body+='<figure><img src="evidence/pvt_regions.jpg" alt="Khung PVT có hộp mắt và miệng, vùng bàn tay và mốc giây"><figcaption>Hộp đỏ: có cờ rủi ro. Hộp xanh: chưa phát hiện vấn đề, không phải nhãn đã xác nhận nhìn rõ. Ảnh được chọn để tìm lỗi, không phải mẫu ngẫu nhiên để tính độ chính xác.</figcaption></figure>'
    body+='<h2>4. Miệng đã chuyển sang chuỗi ảnh và hình dạng mới</h2><p>Đã trích ảnh miệng <strong>48 × 64 điểm ảnh</strong>, điểm môi và diễn biến mức mở hàm. Độ mở mới đo khe giữa hai môi chia chiều ngang miệng. Chia thành đoạn 4 giây, chỉ xuất khi đã nhận đủ dữ liệu quá khứ. Mỗi đoạn được mô tả là ít chuyển động, đổi hình miệng, giữ hình mở hoặc chưa rõ; các tên này chưa phải nhãn nói, hát hay ngáp.</p>'
    body+=table(['Lượt','Đổi hình miệng','Ít chuyển động','Chưa rõ','Giữ hình mở'],[
        [label]+[quality[m]['windows_by_descriptor'].get(k,0) for k in ('changing_mouth_shape','little_mouth_motion','unknown_observation','sustained_open_shape')]
        for m,label in [('camera_check','Kiểm camera'),('practice','Tập'),('pvt','PVT')]])
    body+='<p>Trong khoảng 400,97–571,44 giây từng bị bản cũ gộp thành một đoạn 170,47 giây, khoảng <strong>94,49% mẫu quan sát dùng được</strong> có tỷ lệ khe môi mới dưới 0,05. Các ảnh lấy mẫu cho thấy nhiều lúc môi khép hoặc hé nhỏ. Điều này cho thấy tín hiệu hình học mới có ích để nghiên cứu lỗi gộp đoạn. Ngưỡng 0,05 ở đây chỉ mô tả số đo; chưa là chuẩn phân loại môi khép.</p>'
    body+='<p>Việc chuyển sang đoạn 4 giây tránh diễn giải một chuỗi dài như một lần há miệng, nhưng bản thân chia đoạn không chứng minh nhận diện hành vi tốt hơn. Còn thiếu ngáp thật có nhãn để đo bỏ sót. Chưa học mạng phân biệt ngáp và nói/hát; các tệp đã chuẩn bị đầu vào và chỗ lưu nhãn. Chưa đưa đặc trưng mới vào ba mô hình đã khóa.</p>'
    body+='<figure><img src="evidence/pvt_mouth_sequences.jpg" alt="Chuỗi ảnh miệng mỗi đoạn bốn giây, gồm ít chuyển động, đổi hình và bị tay che"><figcaption>Ảnh liên tiếp cho phép xem mở–khép và phần bị che. Các đoạn 164–168 và 572–576 giây được giữ là chưa rõ. Không lấy lời kể hoặc dự đoán máy làm nhãn từng khung.</figcaption></figure>'
    body+='<h2>5. Những giải pháp tiếp theo và điều kiện để đi tiếp</h2>'
    body+=table(['Hướng','Đã làm / tình trạng','Điều cần có để tiếp tục'],[
        ['Bớt miệng, đổi mô hình, thêm đầu','Đã so trên cùng người và cửa sổ; chưa thay bản gốc.','Không tiếp tục thử hàng loạt để khớp 9 đoạn. Thu phiên mới đã chốt cách chấm.'],
        ['Độ rõ ảnh / tay / kính','Đã thêm cờ rủi ro riêng từng vùng, có ảnh đối chiếu.','Duyệt đoạn tay/kính ở lượt 4 phút; tính cả che bị bỏ sót và cờ nhầm.'],
        ['Chuỗi ảnh miệng','Đã trích chuỗi và số đo mới; chưa học phân loại hành vi.','Ngáp thật và nói/hát/không ngáp có nhãn theo thời gian, tách người học và người chấm.'],
        ['Mạng chuỗi nhỏ','Đề xuất so mạng tích chập thời gian (TCN) hoặc mạng nhớ chuỗi (GRU) với số đo đơn giản.','Cùng dữ liệu, cùng người chấm, cùng giới hạn độ trễ; đo bỏ sót ngáp, báo nhầm nói/hát và tỷ lệ chưa rõ.'],
        ['Thích nghi webcam / hồng ngoại','Hai loại ảnh vẫn khác; mô hình nguồn có thể sai khi đổi camera.','Thu webcam có nhãn; khi mục tiêu là camera NoIR phải kiểm riêng camera đó.'],
        ['Điện não đồ (EEG) hỗ trợ học','Chưa thử thêm trong lượt này; webcam mới không có EEG đồng bộ.','Dữ liệu EEG và video cùng thời gian; so camera đơn thuần và camera học thêm EEG trên cùng tập.'],
        ['Đánh giá trên nhiều người','Hiện chỉ có webcam của P001.','Sau khi quy trình ổn, thu nhiều người ở phiên mới; giữ nguyên người chấm khỏi phần chỉnh tham số.'],
        ['Hiệu chỉnh độ trễ phản ứng','Nhật ký vẫn theo đồng hồ máy; chưa đo chuẩn màn hình/bàn phím.','Giữ máy/cách bấm nhất quán; muốn đo tuyệt đối cần phép đo độ trễ phần cứng.']])
    body+='<p><strong>YawDD</strong> được tác giả mô tả có im lặng, nói/hát và ngáp, kèm nhiều điều kiện kính/ánh sáng. <a href="https://www.site.uottawa.ca/~shervin/yawning/">Trang tác giả</a> hiện dẫn sang <a href="https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset">IEEE DataPort</a> và yêu cầu tài khoản IEEE miễn phí để tải. Chưa tải bộ này trong lượt chạy. Trang dữ liệu ghi giấy phép Creative Commons Attribution và yêu cầu xem quyền chia sẻ ảnh riêng của từng người. Không tải từ bản sao không rõ nguồn và chưa đưa ảnh người tham gia lên dịch vụ ngoài.</p>'
    body+='<p>Bước cần bạn làm ngay là lượt ghi mới ở đầu báo cáo. Một phiên mới của P001 kiểm khả năng lặp lại trên cùng người, chưa thay việc chấm người khác. Nếu chỉ có đoạn không ngáp thì đo được báo nhầm ở nhóm này; chưa tính được tỷ lệ bắt đúng ngáp. Nếu phiên mới không có đoạn phản ứng chậm, báo riêng kết quả nhóm không chậm và không tính BA đủ hai nhóm.</p>'
    body+='<h2>6. Kiểm tra phần mềm và dữ liệu</h2><p><strong>39 kiểm thử phần mềm đạt</strong>: 27 kiểm bộ ghi cũ, 8 kiểm chất lượng/chuỗi, 1 kiểm trọn đường ghi hành vi bằng camera giả và 3 kiểm đặc trưng đầu. Kiểm mốc chuyển hướng dẫn, không sinh PVT trong lượt hành vi, không tự coi hướng dẫn là nhãn, không điền đoạn mất hình thành tỉnh, không dùng khung tương lai.</p><p>Đã kiểm 65 mốc cắt trên số đo chuỗi miệng và dựng lại đặc trưng đầu từ tiền tố dữ liệu ở 248 cửa sổ nguồn + 9 cửa sổ webcam. Các kiểm chuỗi miệng dùng mảng đã trích, không phải chạy lại toàn bộ mô hình ảnh ở mọi tiền tố. Đối chứng dự báo gốc được tái tạo khớp. <strong>24 tệp nguồn và 3 tệp dự báo gốc không đổi.</strong> Các kiểm này bảo vệ tính đúng của quy trình, không chứng minh độ đúng nhận diện ngoài đời.</p>'
    body+='<h2>7. Bảng đầy đủ 30 cấu hình</h2><p>Tên kỹ thuật để truy lại mô hình: <code>lr</code> là hồi quy logistic, <code>tree</code> là tập cây quyết định, <code>blend</code> là trung bình hai điểm. <code>base</code> dùng số tóm tắt 60 giây; <code>context</code> thêm phần gần đây và thay đổi so với phút đầu. Con số sau lr điều khiển mức phạt hệ số lớn. Không chọn bản thắng theo cột webcam.</p>'
    body+=table(['Nhóm','Mã cấu hình','BA theo người nguồn','Bỏ sót nguồn','Báo nhầm nguồn','BA webcam','Bắt chậm webcam','Báo nhầm webcam'],allrows)
    body+='<h2>Tệp để kiểm lại</h2><ul>'
    for name,label in [('ablation/source_results.json','Kết quả bớt đặc trưng trên nguồn'),('head_motion/source_results.json','Kết quả thêm đầu trên nguồn'),('ablation/webcam_scores.json','Chấm webcam — 24 cấu hình'),('head_motion/webcam_scores.json','Chấm webcam — nhánh đầu'),('quality/quality_protocol.json','Quy tắc kiểm tay/ảnh/chuỗi đã lưu trước chạy'),('evidence/eye_gate_summary.json','Cặp mắt còn dùng được và chưa rõ'),('integrity_checks.json','Đối chiếu dữ liệu gốc và kiểm thử'),('CHAY_LAI.txt','Lệnh chạy lại vào thư mục mới'),('DOC_KET_QUA.txt','Bản chữ và hướng dẫn quay')]:
        body+=f'<li><a href="{name}">{label}</a></li>'
    body+='</ul><p>Nguồn bộ điểm mặt/bàn tay: <a href="https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python">MediaPipe Hand Landmarker</a>. Mã kiểm toàn bộ, giá trị băm SHA-256 (dấu vân tay của tệp) và địa chỉ mô hình lưu ở <a href="assets/sources.json">assets/sources.json</a>. Không thay kết luận của báo cáo cũ; bản này là lượt nghiên cứu tiếp theo.</p>'
    style='''body{font:17px/1.65 system-ui,sans-serif;margin:0;background:#f1f5f9;color:#1d2d42}main{max-width:1090px;margin:auto;background:white;padding:38px}h1{font-size:30px;line-height:1.3}h2{font-size:23px;margin-top:38px;color:#15456b}p{overflow-wrap:anywhere}.sub{color:#526579}.callout{background:#edf6fa;padding:18px 24px;border-left:5px solid #167e97;border-radius:8px}.callout h2{margin-top:0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th,td{padding:11px;border:1px solid #cad7e2;text-align:left;vertical-align:top}th{background:#eaf1f7}tbody tr:nth-child(even){background:#f8fafc}a{color:#075fa8}img{max-width:100%;height:auto}figure{margin:24px 0}figcaption{font-size:14px;color:#53657c}code{font-size:.9em;overflow-wrap:anywhere}li{margin:7px 0}@media(max-width:640px){main{padding:16px}h1{font-size:25px}h2{font-size:21px}.callout{padding:14px}table{min-width:690px}}@media print{main{padding:0}table{font-size:11px}h2{break-after:avoid}tr,figure{break-inside:avoid}.scroll{overflow:visible}}'''
    style+='''@media(max-width:640px){.callout table{min-width:0}.callout thead{display:none}.callout tbody,.callout tr,.callout td{display:block}.callout tr{margin-bottom:14px}.callout td{border-bottom:0}.callout td:first-child{display:none}.callout td:nth-child(2){font-weight:700}.callout td:nth-child(3)::before{content:"Thời gian: ";font-weight:700}.callout td:last-child{border-bottom:1px solid #cad7e2}}'''
    (out/'DOC_KET_QUA.html').write_text('<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Kết quả cải tiến webcam — 07/12/2026</title><style>'+style+'</style></head><body><main>'+body+'</main></body></html>',encoding='utf-8')
    commands=r'''CHẠY LẠI VÀO THƯ MỤC MỚI — KHÔNG GHI ĐÈ THƯ MỤC KẾT QUẢ ĐÃ CHỐT

Mở PowerShell tại D:\\test_cam. Môi trường Python đang dùng đã có thư viện cần thiết.
$py = 'D:\\test_cam\ir_eeg_poc\.venv\Scripts\python.exe'
$dest = 'D:\\test_cam\ir_eeg_poc\outputs\webcam_improvement_replay_01'
$assets = 'D:\\test_cam\ir_eeg_poc\outputs\webcam_improvement_20261207_run01\assets'

& $py -X utf8 ir_eeg_poc/tools/webcam_followup/run_ablation.py --output "$dest/ablation"
& $py -X utf8 ir_eeg_poc/tools/webcam_followup/run_pose_extension.py --output "$dest/head_motion" --ablation "$dest/ablation"
& $py -X utf8 ir_eeg_poc/tools/webcam_followup/quality_sequence.py --output "$dest/quality" --assets $assets
& $py -X utf8 ir_eeg_poc/tools/webcam_followup/build_evidence.py --output $dest
& $py -X utf8 -m unittest discover -s ir_eeg_poc/tools/webcam_followup -p "test_*.py" -v
& $py -X utf8 ir_eeg_poc/tools/webcam_pvt_capture/verify_capture.py

Các lệnh phân tích đang trỏ đến ba lượt cũ của P001. Không tự quét hoặc tự đưa bản ghi mới vào phần học.
Các tệp cấu hình và dự đoán mở ở chế độ tạo mới, nên sẽ dừng nếu có nguy cơ ghi đè.
MediaPipe được chạy ngoại tuyến. Không tải hoặc gửi video của người dùng lên mạng.
Mô hình cây và hồi quy thử được lưu bằng joblib; đây là mô hình thí nghiệm, chưa thay mô hình chính.
'''
    (out/'CHAY_LAI.txt').write_text(commands,encoding='utf-8')
    notes=dict(checked_on='2026-12-07',source_urls=[
        'https://www.site.uottawa.ca/~shervin/yawning/',
        'https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset',
        'https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python'],
        retrieval='Direct HTTPS from the official pages after the web-search tool returned route_not_found.',
        yawdd=dict(local_downloaded=False,account_required='Free IEEE account stated by author page',
            behaviors_described=['silent','talking','singing','yawning'],
            release_notes='322 first-set videos, 29 second-set videos, per-participant public screenshot permissions; source-level claims, local annotations not audited.'),
        video_uploaded=False)
    if (out/'research_sources.json').exists():
        assert read(out/'research_sources.json')==notes
    else:
        save(out/'research_sources.json',notes)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
