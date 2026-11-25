import os
from collections import Counter
from pathlib import Path

import numpy as np

from utils import ROOT,HERE,CFG,read,sha,save

REPORT_NAME='15_ket_qua_dot_1_so_sanh_cong_bang_20261028.md'


def report(out):
    s=read(out/'summary.json');q=read(out/'prepare_summary.json');res=read(out/'resources.json')
    runs=read(out/'results.json');pooled=read(out/'pooled_metrics.json');counts=read(out/'split_counts.json')
    sessions=read(out/'session_inventory.json');selected=read(out/'selected_configurations.json')
    e0=read(out/'E0_summary.json');audit=read(out/'legacy_audit.json');pilot=read(out/'pilot.json')
    path=ROOT/'reports'/REPORT_NAME
    if out.name=='artifacts':
        assert path.relative_to(ROOT).as_posix() not in read(out/'protected_before.json'), 'Never overwrite an earlier report'
    def link(p,label):
        return f"[{label}]({os.path.relpath(p,path.parent).replace(os.sep,'/')})"
    def artifact(name,label=None):
        return link(out/name,label or name)
    def logfile(name,label):
        return link(out/name if (out/name).exists() else HERE/name,label)
    def pct(v):return f'{100*v:.1f}%'
    def pp(v):return f'{100*v:+.1f}'
    names=['I5','G5','I30','G30','logistic','majority']
    model=s['models']
    avg=lambda m,k='balanced_accuracy':model[m]['fold_seed'][k]['mean']
    ci_unclear=all(not p['distinguishable_exploratory'] for p in s['paired'])
    next_step='Thực hiện một đợt đánh dấu và kiểm tra **trạng thái mắt mở/đóng cùng chất lượng vùng mắt** trên ảnh DROZY, giữ phân nhóm người hiện có. Đây là một công việc nhằm đo trực tiếp độ tin cậy của đầu vào mắt trước khi thay mô hình KSS. Nhãn KSS theo phiên chưa chỉ ra mắt ở từng ảnh; các đối chứng hiện tại chưa phân xử được nguyên nhân sai. Đợt này chưa thực hiện việc đánh dấu đó.'
    if not ci_unclear:
        next_step='Thực hiện **một phép kiểm tra chuyển sang bộ tìm mặt/điểm chạy thật** trên cùng video và cùng phân nhóm người, rồi chấm lại ứng viên đơn giản và ứng viên có chênh lệch đáng chú ý ở bảng ghép cặp. Lý do: kết quả hiện dùng điểm mặt có sẵn; chưa biết lợi ích có giữ được khi phải tự tìm mặt/điểm từ ảnh. Đợt này chưa thực hiện bước đó.'
    lines=[
    '# Kết quả đợt 1: so sánh công bằng camera học từ ảnh và số đo mắt',
    '',
    '**Ngày thực hiện: 28/10/2026, giờ Asia/Bangkok (UTC+7).** Cấu hình `camera_screening_v1.0.0`. Toàn bộ là **nghiên cứu thăm dò trên DROZY đã dùng nhiều lần**, không phải một bộ kiểm tra độc lập mới. Không dùng điện não đồ (EEG), dữ liệu ngoài, học trước từ bộ khác hoặc triển khai lên ESP32-P4 trong các mô hình mới.',
    '',
    '## 1. Kết luận thực tế: đã biết gì, chưa biết gì?',
    '',
    f'**Đã chạy đủ đợt sàng lọc E0, E1 và E2.** Bốn mạng mới được so trên đúng **{q["common_windows"]} đoạn của {q["common_subjects"]} người, {q["common_sessions"]} phiên**, cùng mốc chấm; độ phủ là **{pct(q["coverage"])}**. Mỗi mốc chấm cách nhau 30 giây. Mỗi mạng trong bốn mạng mới đều được học/chấm với ba seed 11, 29, 47. Seed là số cố định điều khiển khởi tạo và thứ tự học; ba seed vẫn dùng lại cùng những người đó.',
    '',
    '**Độ đúng cân bằng** là trung bình tỷ lệ nhận đúng hai lớp. Ví dụ nhận đúng 80/100 đoạn nhãn thấp và 60/100 đoạn nhãn cao thì được 70%. Chỉ số này là tiêu chí chính; luôn đoán một lớp được 50% khi tập chấm có đủ hai lớp.',
    '',
    f'- Ảnh 5 giây **I5: {pct(avg("I5"))}**; số đo mắt 5 giây **G5: {pct(avg("G5"))}**.',
    f'- Ảnh 30 giây **I30: {pct(avg("I30"))}**; số đo mắt 30 giây **G30: {pct(avg("G30"))}**.',
    f'- Thống kê mắt 30 giây + hồi quy logistic — bộ phân loại học trọng số cho các con số đầu vào —: **{pct(avg("logistic"))}**; luôn đoán lớp phổ biến trong phần học: **{pct(avg("majority"))}**.',
    '',
    'Các số trên là trung bình các lượt chia người và seed, không phải tỷ lệ đúng của một người mới bất kỳ. '+
    ('**Chưa phân biệt được rõ theo chỉ số chính** ảnh với số đo mắt, 30 với 5 giây, hoặc mạng chuỗi với logistic: cả năm khoảng chênh lệch độ đúng cân bằng ở mục 7 đều chứa 0. Điều này không chứng minh hai cách tương đương; dữ liệu hiện chưa phân xử được. Không chọn người thắng chỉ từ thứ hạng trung bình.' if ci_unclear else
     '**Một số cặp có chênh lệch thăm dò**, nhưng cần đọc hướng chênh lệch và khoảng dao động ở mục 7; không suy từ thứ hạng điểm trung bình thành một kết luận chắc chắn cho người mới.'),
    '',
    f'**Điều cần chú ý khi dùng:** logistic có điểm trung bình cao nhất nhưng báo cao nhầm **{pct(avg("logistic","false_alarm_rate"))}** trên các đoạn nhãn thấp. I30 chỉ tìm ra **{pct(avg("I30","high_recall"))}** các đoạn nhãn cao; ở lượt ngoài 0 và 1, cả ba seed đều chỉ trả lớp thấp. Do đó chưa có cơ sở chọn một cách làm hệ thống cảnh báo thực tế.',
    '',
    '**Chưa biết:** khả năng tìm từng sự kiện ngủ gật, nguyên nhân chính gây dự đoán sai, độ tin cậy trên người/camera mới và tốc độ toàn hệ thống trên P4. EAR (Eye Aspect Ratio) là tỷ lệ mở mắt theo hình học; chưa có đối chứng chứng minh EAR sai là nguyên nhân duy nhất.',
    '',
    'Bước tiếp theo duy nhất được đề xuất tại mục 10; đây là đề xuất, chưa phải việc đã chạy.',
    '',
    '## 2. Đã chạy những gì; phần nào chưa chạy?',
    '',
    f'1. Đọc mã, cấu hình và trọng số cũ; xác nhận quy tắc nhãn, nhóm người, nguồn điểm mặt và cách lấy ảnh. Đã kiểm tra {len(audit["checkpoints"])} checkpoint — tệp lưu trọng số và cấu hình mô hình — khớp cấu hình/nhóm học. '+artifact('legacy_audit.json','Bằng chứng kiểm tra hiện trạng')+'.',
    f'2. Tạo bảng chỉ mục chung, giải mã lại đủ video của 31 phiên camera đủ nhãn, đối chiếu khung hình/thời gian/EAR. Chạy thử nhỏ 2 vòng học mỗi mạng trên 32 đoạn học và 16 đoạn chọn. Điểm thử nhỏ không đưa vào kết luận. '+artifact('preflight.json','Kiểm tra trước khi học')+' và '+artifact('pilot.json','thời gian thử nhỏ')+'.',
    '3. **E0:** chạy lại mô hình ảnh A và chuỗi A_seq cũ ở seed 11/29; ghép đúng sáu khối 5 giây, chọn ngưỡng gộp bằng người dành để chọn. Không ghép đoạn gần đúng.',
    '4. **E1:** 4 ứng viên × 3 lượt ngoài × 3 lượt trong = **36 lượt học chọn** ở seed 11; sau khi khóa lựa chọn, học lại 4 × 3 × 3 seed = **36 lượt mạng** để chấm ngoài.',
    '5. **E2:** logistic có 3 mức điều chuẩn × 3 lượt trong × 3 lượt ngoài = **27 lần khớp mô hình chọn**, rồi **3 lần học lại**. Có thêm 3 mốc lớp phổ biến, một cho mỗi lượt ngoài. Tổng kết quả mới gồm **42 bản chấm ngoài**, trong đó 36 là mạng.',
    '',
    '**Chưa chạy:** miệng/góc đầu, bộ dữ liệu DMD hoặc bộ ngoài khác, tiền huấn luyện — học tác vụ khác trước khi học KSS —, hướng dẫn bằng EEG, lượng tử hóa sang số nguyên 8-bit, tìm mặt/điểm chạy thật trên P4, hoặc đo P4. Không có phần E0–E2 còn treo.',
    '',
    '## 3. Mỗi cách nhận gì và trả ra gì?',
    '',
    '**KSS (Karolinska Sleepiness Scale)** là mức buồn ngủ người tham gia tự báo từ 1 đến 9, có theo cả phiên. Quy tắc: 1–5 → thấp (0); 7–9 → cao (1); bỏ mức 6. Giá trị 0 ở phiên 7-1 có nghĩa không có phép đo, không phải tỉnh táo nhất.',
    '',
    '**EAR (Eye Aspect Ratio)** là tỷ lệ mở mắt theo hình học, không có đơn vị: tổng hai khoảng cách dọc mí mắt chia hai lần bề ngang mắt. EAR không phải xác suất buồn ngủ, cũng chưa phải nhãn mắt đóng.',
    '',
    '| Cách | Đầu vào cho một lần chấm | Xử lý và đầu ra |',
    '|---|---|---|',
    '| I5 | 25 ảnh mặt xám 64×64 trong 5 giây trước mốc chấm; dấu ảnh thiếu | Mạng tích chập (CNN) nhỏ biến từng ảnh thành 16 số; bộ thời gian trả điểm lớp cao |',
    '| I30 | 150 ảnh cùng quy tắc, trong 30 giây | Cùng cấu trúc và số tham số như I5, chỉ tăng số thời điểm |',
    '| G5 | 25 thời điểm; mỗi thời điểm 2 EAR và 2 dấu thiếu | Lớp chuyển 4 số thành 16 số; cùng bộ thời gian như hướng ảnh |',
    '| G30 | 150 thời điểm, cùng các kênh như G5 | Cùng cấu trúc và số tham số như G5 |',
    '| Logistic | 16 số thống kê EAR trong 30 giây | Học trọng số để đổi các số thống kê thành điểm lớp cao |',
    '| Lớp phổ biến | Chỉ đếm nhãn trong nhóm học | Luôn trả lớp có nhiều đoạn học hơn; hòa thì chọn thấp |',
    '',
    '**CNN (Convolutional Neural Network)** là mạng tích chập, học mẫu ảnh bằng các bộ lọc nhỏ. Bộ xử lý thời gian ở đây có hai lớp tích chập một chiều: học các mẫu lân cận theo thời gian rồi lấy trung bình. Mỗi vị trí sau hai lớp phụ thuộc tối đa 13 thời điểm đầu vào, khoảng 2,6 giây ở nhịp 5 lần/giây; tổng hợp toàn cửa sổ không đồng nghĩa mô hình đã học mọi quan hệ dài 30 giây.',
    '',
    '**Hồi quy logistic** là bộ phân loại học trọng số cho các con số đầu vào. Với mỗi mắt, lấy trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất, các phân vị 10%/50%/90% và tỷ lệ thiếu: 8 số mỗi mắt × 2 mắt = 16. Phân vị 10% là mức mà khoảng 10% số đo nằm bên dưới. **Không gọi các số này là bộ đếm chớp mắt hoặc PERCLOS đã kiểm chứng**; PERCLOS là đại lượng thời gian mắt đóng có định nghĩa và kiểm định riêng.',
    '',
    'Mạng trả hai điểm thô, được đổi thành điểm lớp cao trong khoảng 0–1; chọn ngưỡng để ra thấp/cao. Điểm 0,8 chưa có nghĩa xác suất buồn ngủ ngoài đời đúng 80%. **I5/I30 là mạng mới, không phải TinyCamera cũ.**',
    '',
    '## 4. Dữ liệu thực dùng, phần bị loại và cách chia người',
    '',
    f'Đã đối chiếu 42 ô người–phiên: có 36 video; 6 ô không có dữ liệu ghi hình. Trong 36 video, 5 phiên có KSS=6 bị loại, tương ứng {q["excluded_KSS_rows"]} mốc chấm. Còn **31 phiên, {q["camera_label_eligible_windows"]} mốc chấm đủ nhãn**, gồm cả ba phiên **4-2, 5-3, 6-3** trước bị loại do đồng bộ EEG không chắc. Camera không cần EEG nên đưa lại ba phiên này; chúng đóng góp **{q["expanded_windows"]} đoạn hợp lệ**.',
    '',
    'Các ô thiếu video: '+', '.join(x['key'] for x in sessions if not x['video'])+'. Các phiên có video nhưng KSS=6: '+', '.join(x['key'] for x in sessions if x['video'] and x['label']<0)+'. Không có đoạn video thì không tự tạo mốc chấm giả để tăng mẫu số độ phủ.',
    '',
    f'Chốt trước học: mỗi kênh có ít nhất 90% số đo hợp lệ, không thiếu liên tục quá 1 giây; khung gốc không quá cũ 0,10 giây so với thời điểm lấy mẫu; điểm hữu hạn và trong ảnh; hộp mặt tối thiểu 8×8; EAR trong khoảng kiểm tra số học 0–1,5. Đây là điều kiện cấu trúc/chất lượng, **không xác nhận tọa độ chính xác hay mắt mở/đóng**. Sau lọc còn **{q["common_windows"]} đoạn: {q["low_windows"]} thấp, {q["high_windows"]} cao**. Loại chất lượng **{q["quality_excluded_windows"]}/{q["camera_label_eligible_windows"]} = {pct(1-q["coverage"])}**.',
    '',
    '| Điều kiện riêng từng hướng | Đoạn đạt | Độ phủ trên 591 mốc có nhãn/video |',
    '|---|---:|---:|']
    master=read(out/'master_windows.json');eligible=[r for r in master if r['label']>=0]
    for m in ['I5','G5','I30','G30']:
        n=sum(r['validity'][m] for r in eligible)
        lines.append(f'| {m} | {n} | {pct(n/len(eligible))} |')
    lines += [f'| Tập giao dùng chấm mọi cách | {q["common_windows"]} | {pct(q["coverage"])} |','',
    'Độ phủ là số mốc trả lời được chia số mốc có video/nhãn để chấm. Các điểm chính đều dùng tập giao; các mốc ngoài tập giao được ghi là không đủ điều kiện, không gán thành thấp. Bảng trên cho biết phần bị mất do yêu cầu ghép cặp, không che phần khó. Các dấu thiếu trong đoạn còn hợp lệ vẫn được đưa vào mạng/logistic.',
    '',
    '| Lý do loại theo hướng/cửa sổ | Số lần xuất hiện |','|---|---:|']
    for reason,n in q['exclusion_reason_counts'].items():
        lines.append(f'| `{reason}` | {n} |')
    lines+=['','Một đoạn có thể vi phạm nhiều điều kiện/hướng nên không cộng các hàng thành số đoạn loại. Danh sách từng mốc và lý do có trong '+artifact('master_windows.csv','bảng chỉ mục chung')+'.',
    '',
    '**Dấu thời gian (timestamp)** là thời điểm thật được lưu cho khung hình. Ví dụ chấm lúc 60 giây: bản ngắn nhìn [55,60), bản dài [30,60); dấu “)” nghĩa không lấy khung ở đúng 60 giây. Lấy mẫu tại giữa mỗi khoảng 0,2 giây: 30,1; 30,3; …; 59,9. Tại từng mốc mẫu, lấy khung gốc gần nhất ở quá khứ, không lấy khung sau mốc mẫu. Ảnh và EAR lấy đúng cùng chỉ số khung. 25 mẫu ngắn là 25 mẫu cuối của bản dài. Không làm trơn bằng dữ liệu tương lai.',
    '',
    'Chỉ chấm các bội số 30 giây không vượt thời gian khung cuối của phiên. Phần dư ở cuối chưa đủ một mốc trọn vẹn được ghi riêng trong kiểm kê phiên; không suy có thêm ảnh từ tốc độ danh nghĩa của video.',
    '',
    '**Train** là phần người cho học trọng số; **validation** là người dùng chọn số vòng học/ngưỡng; **test ngoài** là người dùng chấm sau khi khóa lựa chọn. **Fold** là một lượt chia. Giữ nguyên người test ngoài của ba lượt cũ, ánh xạ bằng mã người:',
    '',
    '| Lượt ngoài | Người test ngoài | Người phát triển | Đoạn phát triển: thấp/cao | Đoạn test: thấp/cao |',
    '|---|---|---:|---|---|']
    for f in read(out/'splits.json'):
        dev=next(r for r in counts if r['fold']==f['fold'] and r['group']=='development');te=next(r for r in counts if r['fold']==f['fold'] and r['group']=='test')
        lines.append(f'| {f["fold"]} | {", ".join(map(str,f["test_subjects"]))} | {dev["people"]} | {dev["windows"]}: {dev["low"]}/{dev["high"]} | {te["windows"]}: {te["low"]}/{te["high"]} |')
    lines += ['',
    'Trong mỗi phần phát triển, chia 3 lượt bên trong theo người bằng GroupKFold: lần lượt giữ ra một nhóm để chọn, nhóm còn lại để học; mỗi người phát triển được dự đoán ngoài nhóm học đúng một lần. Mọi nhóm cần thiết có đủ thấp/cao. Xem '+artifact('split_counts.csv','số người/đoạn/hai lớp của toàn bộ 24 nhóm')+' và '+artifact('splits.json','danh sách/chỉ mục đầy đủ')+'. Không dùng chỉ số hàng cũ.',
    '',
    'Mỗi mạng có đúng một cấu trúc định trước; tối đa 30 epoch — một epoch là một vòng qua toàn bộ đoạn học — và dừng nếu chỉ số chọn không cải thiện 5 vòng. Chọn epoch bằng độ đúng cân bằng trên validation, hòa dùng Macro-F1 — điểm F1 trung bình hai lớp, thang 0–1, giải thích kỹ ở mục 6. Chọn ngưỡng trên lưới 0,10–0,90, bước 0,05. Lấy trung vị ba epoch tốt nhất để học lại trên toàn bộ người phát triển. Ghép các điểm validation ngoài nhóm học để chọn ngưỡng cuối; áp cùng số vòng/ngưỡng cho cả ba seed cuối. Đổi thang điểm sau học lại là một giới hạn; không sửa ngưỡng bằng nhãn test.',
    '',
    '| Lượt | Cách | Epoch học lại / C logistic | Ngưỡng đã khóa |','|---|---|---:|---:|']
    for r in selected:
        lines.append(f'| {r["fold"]} | {r["model"]} | {r.get("refit_epochs",r.get("C"))} | {r["threshold"]:.2f} |')
    lines += ['',
    'C là mức điều chuẩn logistic: giới hạn độ lớn trọng số để tránh học quá sát người đã gặp; chỉ thử 0,1/1/10, chọn bằng trung bình ba lượt trong. Chuẩn hóa ảnh/EAR, điền thiếu, cân bằng lớp và chuẩn hóa thống kê logistic đều chỉ khớp trên phần train tương ứng. Mạng điền EAR thiếu bằng trung bình train rồi chuẩn hóa thành 0, giữ kênh dấu thiếu; ảnh thiếu cũng thành 0 sau chuẩn hóa, kèm dấu thiếu. Logistic điền thiếu bằng trung vị train và chuẩn hóa bằng train. Trọng số lớp tính từ số đoạn train; không lấy thống kê nhãn test.',
    '',
    '## 5. Điều kiện giống nhau và khác biệt còn lại',
    '',
    '| Yếu tố | Đã giữ / khác biệt được công khai |','|---|---|',
    '| Người/nhãn/mốc/đoạn | Chung 558 đoạn, cùng ba lượt ngoài và ba lượt trong; KSS theo phiên |',
    '| Nhịp/lịch sử | 5 lần/giây cho mọi hướng; chỉ đổi 5 ↔ 30 giây khi xét thời lượng |',
    '| Ảnh gốc/điểm mặt | Chung khung video, điểm tự động có sẵn gồm 68 điểm; không chạy mới PFLD, một mạng tìm điểm mặt |',
    '| Học/chọn | Một cấu trúc mỗi ứng viên; cùng Adam — thuật toán cập nhật trọng số —, tốc độ học 0,001, 32 đoạn/cập nhật, 30 vòng tối đa, chờ 5 vòng, cùng quy tắc ngưỡng |',
    '| Xử lý thiếu | Có dấu thiếu và thống kê chỉ học từ train; điều kiện chất lượng chốt trước học |',
    '| Bộ thời gian | Cùng hai lớp tích chập một chiều (Conv1d) 16→8→16, kích thước bộ lọc 5, bước 2; lấy trung bình rồi phân loại |',
    '| Phần đầu vào | Ảnh có CNN 1→4→8→16 và lớp chuyển có dấu thiếu; hình học chỉ lớp chuyển 4→16 |',
    '| Tham số | I5/I30: 3.194; G5/G30: 1.418; logistic: 17 hệ số kể cả hệ số chặn, ngoài thống kê chuẩn hóa |',
    '| Quyền dùng dữ liệu | Mô hình mới chỉ dùng DROZY + KSS; không EEG, nhãn mắt ngoài hoặc trọng số đã học trước |',
    '',
    'Đây là so **cách biểu diễn và phần xử lý tương ứng**, chưa tách sạch ảnh hưởng số tham số hay thông tin toàn mặt với hai tỷ lệ mắt. I5/I30 giữ cùng cấu trúc; G5/G30 cũng vậy. CNN ảnh vẫn nhìn toàn mặt nên có thể khai thác thông tin ngoài mắt; đây là khả năng, chưa có kiểm tra che vùng chứng minh.',
    '',
    '## 6. Bảng kết quả chính và chi phí',
    '',
    '**Macro-F1**: tính điểm F1 riêng cho mỗi lớp rồi trung bình, thang 0–1; F1 kết hợp việc tìm đủ đoạn của lớp với việc các dự đoán lớp đó có đúng không. Macro-F1=0,50 không đồng nghĩa 50% đoạn đúng. **Tìm ra lớp cao** = số đoạn cao được báo cao / tổng đoạn cao. **Báo cao nhầm** = số đoạn thấp bị báo cao / tổng đoạn thấp. Các cột tỷ lệ dưới đây tính bằng %.',
    '',
    '| Cách | Đúng cân bằng, trung bình ± độ lệch (điểm %) | Macro-F1 | Tìm ra cao (%) | Báo cao nhầm (%) | Độ phủ (%) |',
    '|---|---:|---:|---:|---:|---:|']
    for m in names:
        v=model[m]['fold_seed']
        lines.append(f'| {m} | {100*v["balanced_accuracy"]["mean"]:.1f} ± {100*v["balanced_accuracy"]["std"]:.1f} | {v["macro_f1"]["mean"]:.3f} | {100*v["high_recall"]["mean"]:.1f} | {100*v["false_alarm_rate"]["mean"]:.1f} | {100*q["coverage"]:.1f} |')
    lines += ['',
    'Mạng: trung bình/độ lệch mô tả trên 3 lượt ngoài × 3 seed; logistic và lớp phổ biến: 3 lượt ngoài, không tạo ba lần chạy ngẫu nhiên giả. Dấu ± không phải khoảng tin cậy và không biến các lần chạy thành người độc lập. Nhóm người và số đoạn từng lượt khác nhau; vì vậy trung bình các lượt khác cách gộp đủ 558 đoạn ở bảng sau.',
    '',
    '| Cách | Đúng cân bằng khi gộp đoạn, TB các seed (%) | Trung bình theo người và theo lớp (%) |',
    '|---|---:|---:|']
    for m in names:
        lines.append(f'| {m} | {100*model[m]["pooled"]["balanced_accuracy"]["mean"]:.1f} | {100*model[m]["pooled"]["subject_macro_balanced_accuracy"]["mean"]:.1f} |')
    lines += ['',
    'Mốc lớp phổ biến đạt 50% trong từng lượt vì chỉ đoán một lớp. Khi gộp cả ba lượt, nó có thể khác 50% vì từng lượt chọn lớp phổ biến khác nhau theo phần học; khi ấy toàn bộ dự đoán gộp không còn là một lớp duy nhất.',
    '',
    'Cột theo người: tính tỷ lệ đúng lớp thấp riêng từng người có lớp thấp rồi trung bình; làm tương tự lớp cao; cuối cùng trung bình hai lớp. Người chỉ có một lớp không bị gán tỷ lệ lớp còn thiếu bằng 0. Cách này giảm việc người có nhiều đoạn lấn át người có ít đoạn.',
    '',
    '![Độ đúng cân bằng của các đối chứng mới]('+os.path.relpath(out/'balanced_accuracy.png',path.parent).replace(os.sep,'/')+')',
    '',
    '**Bảng nhầm lẫn:** mỗi hàng dưới là 558 đoạn, gộp ba nhóm người test ngoài của một seed. TN = thấp nhận đúng; FP = thấp báo cao nhầm; FN = cao bỏ sót; TP = cao tìm ra. Cùng đoạn xuất hiện lại ở seed khác, không cộng các seed thành số người/đoạn độc lập.',
    '',
    '| Cách | Seed | TN | FP | FN | TP |','|---|---:|---:|---:|---:|---:|']
    for r in pooled:
        cm=r['confusion_matrix'];lines.append(f'| {r["model"]} | {r["seed"]} | {cm[0][0]} | {cm[0][1]} | {cm[1][0]} | {cm[1][1]} |')
    lines += ['',
    '**Từng lượt ngoài:** độ đúng cân bằng %, trung bình cả ba seed của mạng. Đây là ba nhóm người, không phải ba bản sao dữ liệu độc lập hoàn toàn vì nhóm học giữa các lượt chồng nhau.',
    '',
    '| Lượt | I5 | G5 | I30 | G30 | Logistic | Lớp phổ biến |','|---|---:|---:|---:|---:|---:|---:|']
    for fid in range(3):
        vals=[np.mean([r['metrics']['balanced_accuracy'] for r in runs if r['fold']==fid and r['model']==m])*100 for m in names]
        lines.append('| '+str(fid)+' | '+' | '.join(f'{x:.1f}' for x in vals)+' |')
    lines += ['',
    '**Từng người:** tỷ lệ nhận đúng trung bình trên các lớp thực có của người đó, %, trung bình seed của mạng. “Chỉ thấp/cao” không phải độ đúng cân bằng hai lớp; các tỷ lệ riêng, số nhầm và từng seed nằm trong '+artifact('per_subject.csv','bảng từng người đầy đủ')+'.',
    '',
    '| Người | Số đoạn thấp/cao | I5 | G5 | I30 | G30 | Logistic |','|---|---|---:|---:|---:|---:|---:|']
    per=read(out/'per_subject.json');common=[r for r in master if r['common_valid']]
    for person in range(1,15):
        local=[r for r in common if r['subject']==person];lo=sum(r['label']==0 for r in local);hi=len(local)-lo
        vals=[]
        for m in names[:-1]:
            rr=[r for r in per if r['model']==m and r['subject']==person]
            vals.append(100*np.mean([r['balanced_accuracy'] if r['balanced_accuracy'] is not None else r['mean_recall_present_classes'] for r in rr]))
        tag=' (chỉ thấp)' if not hi else ' (chỉ cao)' if not lo else ''
        lines.append(f'| {person} | {lo}/{hi}{tag} | '+' | '.join(f'{v:.1f}' for v in vals)+' |')
    lines += ['',
    '**Điểm vận hành ít báo nhầm:** thử thêm quy tắc chọn ngưỡng sao cho trên validation, báo cao nhầm không quá 10%; trong các ngưỡng đạt, lấy tỷ lệ tìm ra cao tốt nhất. Đây là mức thử nghiên cứu, không phải chuẩn an toàn. Trên test giữ nguyên ngưỡng, không ép lại về 10%.',
    '',
    '| Cách | Lượt/seed có ngưỡng hợp lệ | Tìm ra cao ngoài (%) | Báo nhầm ngoài (%) |','|---|---:|---:|---:|']
    lowfar=read(out/'low_far_results.json')
    for m in names[:-1]:
        rr=[r for r in lowfar if r['model']==m];good=[r for r in rr if r['status']=='available']
        recall=f'{100*np.mean([r["high_recall"] for r in good]):.1f}' if good else 'không có'
        far=f'{100*np.mean([r["false_alarm_rate"] for r in good]):.1f}' if good else 'không có'
        lines.append(f'| {m} | {len(good)}/{len(rr)} | {recall} | {far} |')
    lines += ['',
    'Chi tiết từng ngưỡng và bảng nhầm lẫn ở '+artifact('low_far_results.csv','kết quả vận hành ít báo nhầm')+'. Có thể thỏa điều kiện ít báo nhầm bằng cách gần như không báo cao; phải đọc cùng tỷ lệ tìm ra cao.',
    '',
    '**Chi phí trên máy tính:** Intel Core Ultra 7 155H, bộ nhớ tạm (RAM) vật lý khoảng 31,6 GiB, thư viện học PyTorch chạy trên bộ xử lý trung tâm (CPU), 4 luồng. GiB = 2³⁰ byte; MiB = 2²⁰ byte; ms là mili giây, 1 ms = 0,001 giây. Đây không phải tốc độ hoặc RAM trên ESP32-P4.',
    '',
    '| Cách | Tham số | Học chọn mạng (giây) | Tổng học lại (giây) | Trung vị xử lý một đoạn (ms) | Bộ nhớ tiến trình lấy mẫu cao nhất (MiB) |',
    '|---|---:|---:|---:|---:|---:|']
    for r in res['models']:
        runtime=f'{r["median_single_window_ms"]:.3f}' if r['median_single_window_ms'] is not None else 'không đo'
        select_s=f'{r["inner_training_seconds"]:.2f}' if r['model']!='logistic' else 'không tách riêng'
        lines.append(f'| {r["model"]} | {r["parameters"]:,} | {select_s} | {r["refit_training_seconds"]:.2f} | {runtime} | {r["process_sampled_peak_working_set_bytes"]/2**20:.1f} |')
    lines += ['',
    f'Thời gian xử lý mạng gồm lấy **ảnh mặt đã cắt sẵn/EAR đã có**, chuẩn hóa và chạy mạng, đo một đoạn/lần, khởi động trước 3 lần, lấy 15 đoạn mỗi lần chạy. Logistic đo từ 16 thống kê đã có; tính các thống kê EAR thêm khoảng **{res["logistic_statistics_ms_per_window"]:.3f} ms/đoạn** khi xử lý theo lô trên máy tính. Đọc/giải mã video và cắt ảnh toàn bộ mất **{q["seconds"]:.1f} giây** trong bước chuẩn bị; không cộng phép đo theo lô này vào độ trễ một khung rồi gọi là tốc độ toàn hệ thống.',
    '',
    f'Chạy thử nhỏ dự báo bảo thủ khoảng **{pilot["estimated_conservative_full_seconds"]/60:.1f} phút**, chưa trừ dừng sớm; tổng thời gian các hàm học mạng ghi nhận thực tế là **{sum((r["inner_training_seconds"] or 0)+r["refit_training_seconds"] for r in res["models"] if r["model"] in ["I5","G5","I30","G30"])/60:.1f} phút**, không gồm chuẩn bị ảnh và các bước khác. Đây không phải tổng thời gian thực hiện cả công việc. Ước lượng thử nhỏ cao hơn do ngoại suy lô rất nhỏ và chưa trừ dừng sớm. Số liệu chi tiết nằm trong '+artifact('resources.json','tệp chi phí')+' và từng lịch sử học. Bộ nhớ trên là bộ nhớ tiến trình đang chạy, bao gồm Python/thư viện/cache và tác động các lượt trước; không phải RAM riêng của một mạng, không phải RAM yêu cầu trên P4.',
    '',
    'Ước lượng phép nhân–cộng (MAC, một phép nhân và cộng dồn) của riêng mạng, chưa tính tìm mặt/điểm, kích hoạt và bộ nhớ: I5 khoảng 1.581.232; I30 9.482.752; G5 14.432; G30 81.952 cho một đoạn. Trọng số số thực 32-bit (float32, mỗi số 4 byte): ảnh 12.776 byte, hình học 5.672 byte. Nếu chỉ đếm một byte/trọng số sau lượng tử hóa thì 3.194/1.418 byte; **đây chỉ là ước lượng, chưa chuyển đổi và chưa gồm hệ số chuẩn hóa, bộ đệm hoặc mã chạy**.',
    '',
    'Đầu vào float32 nếu giữ nguyên toàn cửa sổ: I5 409.600 byte; I30 2.457.600 byte; G5 400 byte; G30 2.400 byte. Có thể thiết kế xử lý lần lượt từng ảnh để giảm bộ đệm, nhưng chưa triển khai trên bo. Hướng hình học còn cần tìm 68 điểm mặt; chi phí đó chưa được đo và có thể chi phối toàn hệ thống. Không chọn hệ thống P4 chỉ theo số tham số cuối.',
    '',
    '## 7. So sánh từng cặp và độ dao động',
    '',
    'Ghép cặp nghĩa là hai cách đều dự đoán **cùng một đoạn của cùng người**. Chênh lệch dưới đây = cách thứ nhất trừ cách thứ hai, đơn vị **điểm phần trăm**. Ví dụ +3 nghĩa 60% lên 63%, không phải tăng tương đối 3%. Điểm chênh dùng toàn bộ 558 đoạn cho từng seed rồi trung bình ba seed; logistic dùng cùng dự đoán cố định cho cả ba phép ghép, không coi là ba mô hình độc lập.',
    '',
    '**Bootstrap theo người** là lấy lại mẫu có hoàn lại từ 14 người, 2.000 lần; khi lấy một người thì giữ toàn bộ phiên/đoạn và cặp dự đoán của họ đi cùng nhau, giữ ba seed đi cùng. Khoảng 95% lấy các phân vị 2,5% và 97,5% của chênh lệch. Đây là khoảng bất định mô tả trên dữ liệu đã dùng; không khắc phục ít người, phụ thuộc giữa các lượt học hay việc đã xem DROZY nhiều lần. Năm khoảng này chưa điều chỉnh cho việc xem nhiều cặp, không phải bằng chứng xác nhận độc lập.',
    '',
    '| Cách thứ nhất − cách thứ hai | Chênh độ đúng cân bằng (điểm %) | Khoảng 95% theo người (điểm %) | TB ± dao động giữa lượt/seed (điểm %) | Chênh Macro-F1 [khoảng 95%] |',
    '|---|---:|---|---|---|']
    for r in s['paired']:
        lo,hi=r['bootstrap_CI95_BA']
        flo,fhi=r['bootstrap_CI95_macro_f1']
        lines.append(f'| {r["first"]} − {r["second"]} | {pp(r["delta_pooled_BA"])} | [{pp(lo)}; {pp(hi)}] | {pp(r["fold_seed_delta_mean"])} ± {100*r["fold_seed_delta_std"]:.1f} | {r["delta_pooled_macro_f1"]:+.3f} [{flo:+.3f}; {fhi:+.3f}] |')
    lines.append('')
    for r in s['paired']:
        lo,hi=r['bootstrap_CI95_BA'];verdict='chưa phân biệt được rõ hai cách theo độ đúng cân bằng' if lo<=0<=hi else 'có chênh lệch thăm dò theo hướng của dấu, cần xác nhận trên người mới'
        lines.append(f'- **{r["first"]} so với {r["second"]}:** chênh {pp(r["delta_pooled_BA"])} điểm phần trăm; {verdict}. Ví dụ hai nhóm đều có 100 đoạn thấp và 100 đoạn cao, chênh này tương ứng trung bình {100*abs(r["delta_pooled_BA"]):.1f} đoạn nhận đúng trên mỗi nhóm 100, **chỉ để diễn giải thang điểm**, không phải dự báo sẽ sửa được đúng số đoạn đó trên người mới.')
    lines += ['',
    'Chỉ số phụ Macro-F1 cho I30−G30 và I30−I5 có khoảng chênh lệch nằm dưới 0, nghiêng về việc I30 kém hơn trong đợt này. Cần ghi nhận tín hiệu ấy cùng việc I30 thường chỉ báo thấp; nó không làm khoảng bất định của chỉ số chính biến mất và không chứng minh một nguyên nhân cụ thể.',
    '',
    'Quy tắc thực dụng chốt trước học là cần khoảng 3 điểm phần trăm để cân nhắc tăng độ phức tạp; vẫn phải xét khoảng dao động, tìm ra cao và báo nhầm. '+
    '; '.join(f'{r["first"]}−{r["second"]}: {r["bootstrap_missing_class_skipped"]}/2.000 lần lấy mẫu thiếu lớp bị loại có ghi nhận' for r in s['paired'])+'. '+artifact('paired_comparisons.json','Chi tiết chênh lệch, Macro-F1 và khoảng bất định')+'.',
    '',
    '**E0 riêng — nối lịch sử, không dùng kết luận nguyên nhân:**',
    '',
    '| Cách cũ trên tập giao chính xác | Đúng cân bằng (%) | Macro-F1 | Tìm ra cao (%) | Báo nhầm (%) |','|---|---:|---:|---:|---:|']
    for m,v in e0['models'].items():
        lines.append(f'| {m} | {100*v["balanced_accuracy"]["mean"]:.1f} | {v["macro_f1"]["mean"]:.3f} | {100*v["high_recall"]["mean"]:.1f} | {100*v["false_alarm_rate"]["mean"]:.1f} |')
    lines += ['',
    f'E0 dùng **{e0["unique_test_windows"]} đoạn test**, loại {e0["excluded_test_windows"]} đoạn chuỗi vì thiếu ít nhất một trong sáu khối ảnh chính xác. Ngưỡng điểm ảnh gộp chọn lại trên tập giao validation, không dùng ngưỡng ảnh 5 giây mặc định. A_seq giữ ngưỡng của checkpoint cũ. Điểm là trung bình 3 lượt × 2 seed cũ. Đã chạy lại kiểm tra dự đoán ngoài khớp tệp cũ trong sai khác <0,000001. '+artifact('E0_checkpoint_replay.json','Đối chiếu checkpoint')+', '+artifact('E0_exact_joins.json','phép ghép chính xác')+', '+artifact('E0_excluded.csv','các khối còn thiếu')+'.',
    '',
    f'Hai cách cũ vẫn học trên tập/cửa sổ khác nhau, tiêu chí chọn cũ chủ yếu Macro-F1, số ảnh khác và chuỗi cũ lấy mẫu theo (đầu,cuối]. Mã ảnh cũ chọn ảnh gần nhất: có **{audit["old_image_sampling"]["frames_after_own_target"]}/{audit["old_image_sampling"]["sampled_frames"]}** khung sau mốc lấy mẫu nội bộ, nhưng **{audit["old_image_sampling"]["frames_at_or_after_score_time"]}** khung ở/sau mốc chấm cuối đoạn. Vì vậy không đánh đồng “sau mốc mẫu” với “sau thời điểm ra dự đoán”. Bản mới dùng quá khứ ở cả hai nghĩa. E0 tách riêng khỏi 558 đoạn của E1/E2; không ghép dự đoán cũ gần đúng vào bảng mới.',
    '',
    '## 8. Một số dự đoán sai có thể truy lại',
    '',
    'Sau khi chấm xong, chọn với từng cách một đoạn bị dự đoán sai ở mọi seed của cách đó, ưu tiên điểm xa ngưỡng nhất. Đây là ví dụ có chủ đích để xem lỗi, không đại diện tỷ lệ lỗi chung và không được dùng chỉnh mô hình trong đợt này. “Sai” nghĩa là khác nhãn KSS của phiên, không khẳng định người đang ngủ/tỉnh trong ảnh.',
    '',
    '| Cách | Đoạn / KSS / nhãn | Điểm cao theo seed | Ngưỡng | Dự đoán |','|---|---|---|---|---|']
    for e in read(out/'error_examples.json'):
        lines.append(f'| {e["model"]} | {e["window_id"]}; KSS {e["kss"]}; {"cao" if e["label"] else "thấp"} | '+', '.join(f'{v:.3f}' for v in e['probabilities'])+' | '+', '.join(f'{v:.2f}' for v in e['thresholds'])+' | '+', '.join('cao' if v else 'thấp' for v in e['predictions'])+' |')
    lines += ['',
    '![Ba ảnh mẫu trong mỗi đoạn dự đoán sai]('+os.path.relpath(out/'error_examples.png',path.parent).replace(os.sep,'/')+')',
    '',
    'Bằng chứng là mã đoạn, KSS, điểm, ngưỡng, chỉ số khung, thời điểm thực và nguồn video trong '+artifact('error_examples.csv','bảng truy vết lỗi')+'. Ảnh chỉ minh họa ba thời điểm trong 150 mẫu, không phải nhãn mắt do con người xác nhận. **Giả thuyết** có thể gồm thông tin mắt mất chi tiết, tín hiệu KSS không thể hiện rõ ở ảnh, thang điểm đổi khi học lại hoặc mô hình học khác biệt người/điều kiện. Chưa có phép đối chứng ở đây phân xử các giả thuyết ấy.',
    '',
    '## 9. Giới hạn phải giữ khi đọc kết quả',
    '',
    '- Nhãn KSS có theo phiên; một đoạn nhãn cao vẫn có thể có mắt mở. Không suy khả năng nhận từng giây ngủ gật, thời gian phát hiện sự kiện, hoặc rủi ro tai nạn.',
    '- Chỉ có 14 người đã được dùng nhiều lần. Thêm seed/đoạn không tạo thêm người độc lập. Khoảng lấy mẫu lại không gồm toàn bộ bất định do thay tập người học và thay thiết kế.',
    '- Dùng điểm mặt tự động có sẵn, thuận lợi hơn hệ thống phải tự tìm mặt/điểm. Kiểm tra số học hoặc ảnh trong khung không xác nhận điểm đúng. '+link(ROOT/'reports/12_kiem_dinh_landmark_manual_auto_20261027.md','Kiểm định trước')+' ghi vùng mắt chỉ khoảng 9–10 điểm ảnh theo bề ngang ở trung vị; chênh điểm nhỏ có thể đổi EAR, nhưng chưa chứng minh nó gây toàn bộ lỗi KSS.',
    '- Nhịp 5 mẫu/giây có thể bỏ lỡ biến đổi ngắn; không gọi thống kê hiện tại là chớp mắt/PERCLOS chuẩn. Mạng hiện học mẫu cục bộ rồi trung bình, không kiểm tra mọi kiểu phụ thuộc dài.',
    '- Tập giao bỏ 33 mốc có nhãn/video; độ phủ chỉ tính trên mốc định kỳ, không phải phần trăm thời gian lái xe liên tục. Không đổi báo nhầm theo đoạn thành số lần báo nhầm mỗi giờ.',
    '- Học lại trên toàn phần phát triển có thể đổi thang điểm so với các mô hình tạo điểm validation. Dùng cùng ngưỡng cho ba seed theo quy trình khóa trước; chưa hiệu chuẩn rủi ro ngoài đời.',
    '- Chưa đo detector, tìm điểm và mô hình mới trên P4. Thời gian CPU và bộ nhớ tiến trình không chứng minh tốc độ/RAM trên P4; kích thước trọng số nhỏ cũng chưa bảo đảm toàn hệ thống triển khai được.',
    '',
    '## 10. Đúng một bước tiếp theo được đề xuất',
    '',next_step,
    '',
    '## 11. Tệp bàn giao, lệnh tái tạo và kiểm tra',
    '',
    'Tất cả mã và đầu ra của đợt mới nằm trong '+link(HERE/'README.md','thư mục thí nghiệm có ngày')+'. Không sửa dữ liệu gốc, mã/cấu hình mô hình cũ, trọng số, kết quả hoặc báo cáo cũ. Tệp báo cáo này là tệp mới.',
    '',
    '- '+link(HERE/'protocol.json','Cấu hình nguồn')+'; '+artifact('frozen_protocol.json','bản khóa trước học')+f'; SHA-256 cấu hình `{sha(HERE/"protocol.json")}`. SHA-256 là dấu vân tay nội dung để nhận ra cấu hình có bị đổi hay không.',
    '- '+artifact('selected_configurations.json','Số vòng/ngưỡng/C đã chọn')+'; '+artifact('selection_complete.json','dấu khóa lựa chọn trước chấm ngoài')+'; '+artifact('evaluation_started.json','dấu bắt đầu chấm ngoài')+'.',
    '- '+artifact('master_windows.csv','Chỉ mục chung, thời điểm và chỉ số khung')+'; '+artifact('session_inventory.csv','kiểm kê phiên')+'; '+artifact('split_counts.csv','số lượng từng nhóm')+'.',
    '- '+artifact('predictions.csv','Dự đoán từng đoạn')+'; '+artifact('results.csv','kết quả từng lượt/seed')+'; '+artifact('per_subject.csv','kết quả từng người')+'; '+artifact('paired_comparisons.csv','so sánh ghép cặp')+'.',
    '- '+artifact('summary.json','Số liệu tổng hợp gốc')+'; '+artifact('resources.json','chi phí')+'; '+artifact('environment.json','phiên bản môi trường')+'.',
    '- '+logfile('prepare_console.log','Nhật ký chuẩn bị')+', '+logfile('preflight_console.log','kiểm tra đầu vào')+', '+logfile('pilot_console.log','chạy thử nhỏ')+', '+logfile('selection_console.log','chọn bên trong')+', '+logfile('evaluation_console.log','chấm ngoài')+', '+logfile('e0_console.log','E0')+'.',
    '- '+artifact('verification.json','Kiểm tra cuối: số liệu, liên kết và bảo toàn tệp cũ')+'; '+artifact('created_files.json','danh sách tệp tạo mới')+'.',
    '',
    'Để tái tạo, dùng thư mục đầu ra **mới** (ví dụ `artifacts_rerun_01`) theo hướng dẫn trong README thí nghiệm. Các lệnh cũ `run.py all` và `sequence_run.py all` không được dùng vì có thể ghi đè đầu ra lịch sử. Không dùng điểm lần tái chạy để chọn riêng seed tốt nhất.',
    '',
    '```powershell',
    "Set-Location 'D:\\test_cam\\ir_eeg_poc'",
    "$py = '.\\.venv\\Scripts\\python.exe'",
    "$exp = '.\\experiments\\20261028_camera_screening_v1'",
    "$out = \"$exp\\artifacts_rerun_01\"",
    '& $py "$exp\\run.py" prepare --out $out',
    '& $py "$exp\\checks.py" --out $out',
    '& $py "$exp\\audit_old.py" --out $out',
    '& $py "$exp\\run.py" pilot --out $out',
    '& $py "$exp\\run.py" select --out $out',
    '& $py "$exp\\run.py" evaluate --out $out',
    '& $py "$exp\\run.py" e0 --out $out',
    '& $py "$exp\\run.py" analyze --out $out',
    '& $py "$exp\\run.py" verify --out $out',
    '```','',
    'Chuỗi lệnh dừng nếu một bước lỗi khi chạy theo runner PowerShell trong README. Mã tạo báo cáo của lần tái chạy sẽ tạo báo cáo riêng trong thư mục đầu ra mới để không thay báo cáo đã bàn giao.',
    ]
    text='\n'.join(lines)+'\n'
    if out.name!='artifacts':
        path=out/REPORT_NAME
        # Rebuild links relative to the report location without changing existing reports.
        import re
        base=ROOT/'reports'
        def relocate(m):
            target=m.group(2)
            if target.startswith(('http:','https:','#')):
                return m.group(0)
            new=os.path.relpath((base/target).resolve(),path.parent).replace(os.sep,'/')
            return f'[{m.group(1)}]({new})'
        text=re.sub(r'\[([^\]]*)\]\(([^)]+)\)',relocate,text)
    path.write_text(text,encoding='utf-8')
    save(out/'report_facts.json',dict(report_path=str(path),common_windows=q['common_windows'],common_low=q['low_windows'],common_high=q['high_windows'],
        coverage=q['coverage'],models={m:{k:v['mean'] for k,v in model[m]['fold_seed'].items()} for m in names},
        pairs=[dict(first=r['first'],second=r['second'],delta=r['delta_pooled_BA'],CI=r['bootstrap_CI95_BA']) for r in s['paired']],
        protocol_sha256=sha(HERE/'protocol.json')))
