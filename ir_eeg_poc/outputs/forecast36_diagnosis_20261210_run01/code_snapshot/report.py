from engine import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def csvread(path):
    with Path(path).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def results(group='main'): return read(OUT/group/'results.json')['methods']

def metric_table(methods,group='main'):
    r=results(group);rows=[]
    for name,label in methods:
        a=r[name]['all'];new=r[name]['new_slow']
        rows.append([label,f"{a['tp']}/{a['tp']+a['fn']}",f"{a['fp']}/{a['fp']+a['tn']}",
                     f"{new['tp']}/{new['n']}",f"{100*a['ba']:.2f}%",f"{a['auc']:.3f}"])
    return table(['Cấu hình','Phát hiện chậm','Báo nhầm','Phát hiện mới chuyển chậm','BA','AUC'],rows)

def main_report():
    doc=[]
    doc.append('# Căn cứ giải thích kết quả học từ thầy của nhánh camera 36 số\n')
    doc.append('**Kết luận dùng ngay:** Có bằng chứng cho giới hạn của từng thành phần, nhưng chưa đủ căn cứ quy thất bại về một nguyên nhân duy nhất. Giữ hướng **dự báo phản ứng chậm bằng camera**, trình bày học từ thầy như một nghiên cứu có đối chứng với kết quả chưa ổn định. Không viết rằng dữ liệu bị sai, điện não không có ích, hoặc hệ thống đã dự báo được ngủ sinh lý trên người mới.')
    doc.append('Bộ kiểm chứng đã hoàn thành **231 tổ hợp cấu hình–tập đánh giá**, cộng 7 cấu hình số lượng người học × 7 phương pháp trong đường học. Đây không phải 280 bộ dữ liệu độc lập: chúng đều sử dụng lại 13 người đã dùng để phát triển phương pháp. Tất cả cấu hình được lưu, không chỉ các cấu hình tốt. [Kiểm tra cuối](final_verification.json).')
    doc.append('## 1. Có thể khẳng định điều gì?\n')
    doc.append(table(['Nhận định','Căn cứ đo được','Giới hạn khi viết'],[
        ['Thầy điện não gốc yếu với đúng đích dự báo này','AUC 0,489; phát hiện 6/47 khoảng chậm, báo nhầm 29/170','Chỉ nói về đặc trưng, cách học và tập người đã thử; không suy ra EEG nói chung vô ích.'],
        ['Thầy tốt chưa chắc giúp camera học tốt hơn','PVT tự đạt 35/47; camera học từ PVT vẫn 24/47; camera được dùng trực tiếp PVT đạt 31/47','Có khoảng cách giữa thông tin ở cảm biến và lợi ích sau truyền hướng dẫn; chưa chứng minh riêng đặc trưng camera hay riêng công thức học là nguyên nhân duy nhất.'],
        ['Nhãn và lựa chọn mẫu ảnh hưởng đáng kể','28/217 nhãn nhạy với một lần phản ứng; lọc đồng bộ nghiêm hơn làm kết quả giảm','Nhạy với phép đo không có nghĩa là gán nhãn sai. Lọc đồng thời làm mất nhiều mẫu chậm.'],
        ['Khả năng báo trước mới chuyển chậm còn hạn chế','Camera gốc phát hiện 5/18; camera học từ EEG/PVT/KSS vẫn 5/18','18 khoảng thuộc 9 người; chưa đủ bằng chứng hiệu quả ổn định ở người mới.'],
        ['Điểm tổng có thể hưởng lợi từ bối cảnh phiên','Chỉ thời gian trong phiên + số thứ tự phiên đạt AUC 0,782; KSS cố định trong từng phiên','Không dùng điểm tổng để suy ra đã học được thời điểm khởi phát.'],
    ]))
    doc.append('## 2. Bài toán, dữ liệu và cách học thực sự được dùng\n')
    doc.append('Tại thời điểm **t**, mô hình đọc 36 số tóm tắt camera đã quan sát: 3 cửa sổ 60 giây có thứ tự và chồng nhau trong 120 giây gần nhất × 10 số về miệng/đầu/lông mày, cộng 6 số về mắt trong 60 giây gần nhất. Có mốc chuẩn cá nhân lấy từ dữ liệu đã có trước cảnh báo. Vì vậy đây là chế độ có hiệu chỉnh cá nhân ban đầu, không phải chế độ không cần mốc chuẩn. Bộ đọc mắt ResNet18 dùng trọng số MRL cố định; lô này không huấn luyện lại bộ đọc mắt.')
    doc.append('Đầu ra là **điểm nguy cơ phản ứng chậm trong [t+30, t+60)**. Nhãn chậm nghĩa là thời gian phản ứng trung bình ≥450 mili giây; có ít nhất 3 phản ứng hợp lệ, kích thích xuất hiện từ t+30, phản ứng hoàn tất trước t+60, mỗi thời gian phản ứng ≥100 mili giây. Mỗi khoảng ở đây có 3–8 phản ứng. Nhãn này đo hành vi phản ứng, không đo trực tiếp giai đoạn ngủ sinh lý.')
    doc.append('“Mới chuyển chậm” là tập con: trung bình phản ứng ở [t−60,t) <450 mili giây nhưng nhãn tương lai bằng 1. Cùng mô hình được kiểm tra trên tập con này; không phải một mô hình phát hiện chính xác giây khởi phát. Tập chính gồm **217 thời điểm, 29 phiên, 13 người; 47 khoảng chậm, 170 khoảng không chậm; 18 khoảng mới chuyển chậm**. Có 29 khoảng đã chậm và vẫn chậm, 11 khoảng hồi phục, 159 khoảng vẫn không chậm.')
    doc.append('Thầy điện não **EEG**, điện mắt **EOG**, phản ứng **PVT** (bài kiểm tra phản ứng chú ý), và điểm tự đánh giá buồn ngủ **KSS** được học riêng. Khi huấn luyện học trò camera, đích mềm là **0,75 × nhãn thật + 0,25 × điểm thầy**. Mức 25% là tỷ trọng trong đích học, không phải lúc chạy camera sẽ gọi thêm thầy. KSS là một điểm của phiên; chưa có mốc trong phiên để suy ra thời điểm chuyển trạng thái hay khẳng định KSS luôn sẵn có trước mỗi thời điểm chạy.')
    doc.append('Mỗi lượt giữ toàn bộ một người để đánh giá, dùng 12 người còn lại để học. Trong 12 người ấy tiếp tục chia nhóm người để chọn ngưỡng cảnh báo; người nhận hướng dẫn thầy không xuất hiện trong dữ liệu học của thầy đó. Mức báo nhầm mục tiêu là ≤20% ở vòng chọn ngưỡng, không phải cam kết ≤20% trên người được giữ lại. Ngưỡng không được chọn từ nhãn của người đánh giá. Tất cả 13 người đã được dùng nhiều lần cho phát triển: đây là kiểm chứng thăm dò, chưa phải xác nhận độc lập.')
    doc.append('**Cách đọc số:** “24/47” là phát hiện được 24 trong 47 khoảng thật sự chậm; “30/170” là cảnh báo sai ở 30 trong 170 khoảng không chậm. **BA** (balanced accuracy, độ đúng cân bằng) = trung bình tỷ lệ phát hiện chậm và tỷ lệ nhận đúng không chậm. **AUC** đo khả năng xếp hạng điểm: 0,5 là mức ngẫu nhiên theo chỉ số này, 1 là hoàn hảo; AUC 0,67 không có nghĩa phát hiện đúng 67% sự kiện. Điểm nguy cơ chưa được xác nhận là xác suất đã hiệu chỉnh để dùng thực tế.')
    doc.append('## 3. Lợi ích thực tế của bốn thầy trong cấu hình chính\n')
    methods=[('CAM36_LR','Camera 36 số, không thầy')]+[(f'TRUE_{t}_LR_0.25','Camera học từ '+t) for t in ('EEG','EOG','PVT','KSS')]
    doc.append(metric_table(methods))
    doc.append('LR là hồi quy logistic: mô hình tính điểm từ tổ hợp tuyến tính của các số đầu vào. Bảng này đã tái hiện **đúng từng điểm dự báo, ngưỡng và điểm vòng trong** của kết quả cũ, sai khác lớn nhất bằng 0 ở 14 phương pháp ×13 lượt. [Đối chiếu kết quả cũ](replay_against_historical.csv).')
    differences=csvread(OUT/'main/paired_differences.csv');rows=[]
    for t in ('EEG','EOG','PVT','KSS'):
        r=next(v for v in differences if v['method']==f'TRUE_{t}_LR_0.25' and v['reference']=='CAM36_LR' and v['metric']=='ba')
        rows.append([t,f"{100*float(r['estimate']):+.2f}",f"[{100*float(r['ci95_low']):+.2f}; {100*float(r['ci95_high']):+.2f}]",
            f"[{100*float(r['primary4_family_low']):+.2f}; {100*float(r['primary4_family_high']):+.2f}]"])
    doc.append(table(['Thầy','Chênh BA, điểm %','Khoảng 95% theo người','Khoảng có điều chỉnh cho 4 so sánh'],rows))
    doc.append('Tất cả khoảng của bốn thầy đều chứa 0: chưa chứng minh lợi ích ổn định so với camera không thầy. Khoảng được tính bằng 20.000 lần lấy lại nguyên người để giữ tương quan giữa các khoảng của cùng người; không coi 217 thời điểm là 217 người độc lập. Phép tính dùng các dự báo đã học, không học lại ở mỗi lần lấy mẫu, nên chưa bao hết bất định do huấn luyện và chọn phương pháp. [Số liệu và giới hạn thống kê](uncertainty_protocol.json).')
    return doc

def teachers_and_transfer(doc):
    doc.append('## 4. Tách thầy yếu với thông tin chưa truyền được\n')
    doc.append(metric_table([('TEACHER_EEG','Thầy EEG tự dự báo'),('TEACHER_EOG','Thầy EOG tự dự báo'),
        ('TEACHER_PVT','Thầy PVT tự dự báo'),('TEACHER_KSS','Thầy KSS tự dự báo'),
        ('DIRECT_CAM36_PVT_LR','Camera + PVT thật lúc dự báo'),('DIRECT_CAM36_EOG_LR','Camera + EOG thật lúc dự báo')]))
    doc.append('**EEG gốc:** AUC 0,489, khoảng 95% theo người [0,290; 0,691]. Chính mô hình thầy đang có ít khả năng xếp hạng cho nhãn này. Đó là căn cứ trực tiếp giải thích vì sao không nên kỳ vọng hướng dẫn của thầy này tự động giúp camera. Tuy nhiên, sai số rộng nên không được viết “EEG không chứa thông tin”.')
    doc.append('**PVT:** thầy đạt AUC 0,822; camera dùng trực tiếp PVT đạt 0,783, so với 0,673 của camera riêng. Chênh BA của thêm PVT trực tiếp là **+7,74 điểm phần trăm**, khoảng 95% [3,02; 12,88]; chênh AUC +0,110, khoảng [0,020; 0,216]. Trong khi đó chỉ truyền điểm thầy PVT cho camera đạt 0,675 và không tăng số khoảng chậm phát hiện được. Như vậy có thông tin hữu ích ở PVT nhưng công thức học từ thầy hiện tại chưa biến thành lợi ích bổ sung cho camera. Đây là đối chứng chẩn đoán; cấu hình dùng PVT khi chạy không phải sản phẩm chỉ dùng camera. Khoảng thống kê này là so sánh thăm dò, chưa điều chỉnh cho toàn bộ số phép thử.')
    doc.append('Để kiểm tra camera có mô tả được PVT quá khứ hay không, đã dùng camera 36 số để ước lượng lại bốn số PVT, giữ người đánh giá riêng. Với thời gian phản ứng trung bình, hồi quy Ridge có sai số căn trung bình bình phương **118,5 mili giây**, so với **135,9 mili giây** nếu chỉ đoán giá trị trung bình từ người học; mô hình cây đạt 128,5 mili giây. Nghĩa là camera có một phần thông tin, không phải hoàn toàn không có. Nhưng tương quan thứ hạng chỉ khoảng **0,126 và 0,100**, độ chính xác khác nhau nhiều giữa người. Hai mô hình này chưa tái tạo PVT đủ chính xác; thất bại của chúng không chứng minh mọi mô hình camera đều không làm được. [Toàn bộ đối chứng tái tạo PVT](past_pvt_reconstruction.csv).')
    doc.append('**Giới hạn của kết luận nguyên nhân:** thêm PVT thật thay đổi đầu vào; học từ điểm thầy chỉ thay đổi đích huấn luyện. Các thử nghiệm hỗ trợ nhận định “thông tin ở thầy chưa được chuyển thành lợi ích với biểu diễn và cách học hiện tại”, nhưng chưa tách tuyệt đối thiếu thông tin trong 36 số với sự chưa phù hợp của mọi công thức truyền hướng dẫn có thể có.')
    doc.append('### Đã thử sửa thầy EEG, không chỉ giữ nguyên thầy yếu\n')
    doc.append(metric_table([('TEACHER_EEG','EEG 24 số, 30 giây, LR'),('TEACHER_EEG_TREE','Cùng 24 số, mô hình cây'),
        ('TEACHER_EEG_SHAPE','Loại mức công suất chung mỗi kênh'),('TEACHER_EEG_DELTA','Độ thay đổi so với EEG đầu phiên'),
        ('TEACHER_EEG_RICH','216 số EEG, LR'),('TEACHER_EEG_RICH_TREE','216 số EEG, mô hình cây')]))
    doc.append('Mô hình cây (ExtraTrees) học các quan hệ phi tuyến, tức không chỉ cộng tuyến tính các số đầu vào. EEG nhiều đặc trưng + cây tăng số phát hiện nhưng cũng tăng báo nhầm lên **60/170**. Phép đổi đặc trưng này không tạo được thầy tốt ở mức báo nhầm đang yêu cầu; không được chỉ báo cáo 33/47 phát hiện mà bỏ 60 báo nhầm. Các bộ EEG này loại các đầu vào phụ thuộc trực tiếp điện cực Fz; điều đó không chứng minh đã loại mọi tín hiệu từ mắt khỏi các kênh khác.')
    doc.append('Thử thêm EEG **120 giây** để kiểm tra chênh lệch lịch sử với camera. Tín hiệu được lọc theo chiều quá khứ → hiện tại, tái tạo chính xác 217 bộ EEG 30 giây cũ trước khi mở rộng. Gồm trung bình bốn khối 30 giây thành 24 số, giữ thứ tự bốn khối thành 96 số, và dùng cây trên 96 số. Ở biên đầu phiên t=120, lặp tối đa hai mẫu đầu ở tần số 128 Hz nếu lệch đồng bộ làm thiếu dưới 16 mili giây; không dùng mẫu tương lai.')
    doc.append(metric_table([('TEACHER_EEG120_MEAN','Thầy EEG 120 giây, trung bình 24 số'),
        ('TEACHER_EEG120_ORDER','Thầy EEG 120 giây, có thứ tự 96 số'),('TEACHER_EEG120_TREE','Thầy EEG 120 giây, cây'),
        ('TRUE_EEG120_MEAN_LR_0.25','Camera học thầy 120 giây, trung bình'),
        ('TRUE_EEG120_ORDER_LR_0.25','Camera học thầy 120 giây, có thứ tự'),
        ('TRUE_EEG120_TREE_LR_0.25','Camera học thầy 120 giây, cây')],'eeg_history'))
    doc.append('Các chênh BA của ba học trò 120 giây so với camera không thầy đều có khoảng 95% chứa 0. **Kéo dài EEG đơn thuần chưa giải quyết được vấn đề trong ba công thức đã thử.** Chưa kiểm tra mọi bộ lọc, mọi đặc trưng hoặc học sâu trực tiếp từ sóng. [Quy trình và kiểm tra tín hiệu](eeg_history_preparation.json), [kết quả đầy đủ](eeg_history/results.csv).')
    doc.append('## 5. Tác động của cách học, xáo hướng dẫn và chọn ngưỡng\n')
    doc.append('Đã thử tỷ trọng nghe thầy 10%, 25%, 50%; một cách chọn tỷ trọng bằng dữ liệu của người học, cho phép chọn 0% để bỏ thầy; mô hình LR, cây, và ánh xạ phi tuyến RBF. RBF biến đổi các số đầu vào trước khi học LR. Các cấu hình được quy định trước lượt chạy tương ứng; không chọn cấu hình cuối từ kết quả của người đánh giá.')
    doc.append(metric_table([('CAM36_TREE','Camera cây, không thầy'),('TRUE_EEG_TREE_0.25','Camera cây + EEG 25%'),
        ('CAM36_RBF','Camera RBF, không thầy'),('TRUE_EEG_RBF_0.25','Camera RBF + EEG 25%'),
        ('SHUFFLE_EEG_RBF_0.25','Camera RBF + hướng dẫn EEG xáo'),
        ('TRUE_PVT_RBF_0.25','Camera RBF + PVT 25%'),('SHUFFLE_PVT_RBF_0.25','Camera RBF + hướng dẫn PVT xáo')]))
    doc.append('Có những điểm tăng cục bộ: RBF + EEG phát hiện 32/47 thay cho 28/47, nhưng báo nhầm tăng 39→41; AUC gần như không đổi, 0,706→0,706. Hướng dẫn EEG xáo cũng đạt 30/47 và AUC 0,716. Vì vậy không thể dùng riêng cấu hình 32/47 để khẳng định thông tin EEG đã cải thiện khả năng dự báo. Mô hình linh hoạt hơn cũng không tự động tốt hơn: cây camera 36 số chỉ đạt 18/47 với 39 báo nhầm.')
    doc.append('Ở LR, tự chọn tỷ trọng EEG trong vòng người học đã chọn **không dùng EEG ở 10/13 lượt**, kết quả cuối 24/47 và 30 báo nhầm, đúng số lượng của camera gốc. Tỷ trọng 0% được ưu tiên khi hòa; con số 10/13 vì vậy là kết quả quy tắc lựa chọn này, không phải kiểm định EEG không có ích. [Toàn bộ lựa chọn](main/alpha_selection.csv).')
    doc.append('**Hướng dẫn xáo:** giữ bộ giá trị thầy nhưng ghép sang các thời điểm khác trong dữ liệu học. Với EEG–LR, 5 cách xáo bổ sung cho BA từ **63,11% đến 68,72%**, trong khi hướng dẫn đúng đạt **67,66%**. Có cách xáo phát hiện 27/47 với 34 báo nhầm, bằng số báo nhầm và hơn một phát hiện so với thầy thật. Với PVT, hướng dẫn đúng vượt cả 5 cách xáo bổ sung về BA, nhưng vẫn thấp hơn camera không thầy. Điều này khác với kết luận “thầy không truyền bất kỳ thông tin nào”. [Năm cách xáo](shuffle_seeds/results.csv).')
    doc.append('**Xáo trong cùng phiên:** học từ PVT đúng thời điểm đạt 24/47, báo nhầm 33/170; dịch vòng hướng dẫn trong từng phiên đạt 25/47, báo nhầm 32/170. Trong phép thử này, phá sự khớp thời điểm trong phiên chưa làm mất lợi ích rõ ràng. KSS cho kết quả y hệt khi dịch vòng vì mỗi phiên chỉ có một điểm. Đây là bằng chứng giới hạn về thông tin thời gian của hướng dẫn hiện tại; chỉ một phép dịch vòng được thử, chưa đủ kết luận mọi thông tin thầy chỉ là bối cảnh phiên.')
    policy=csvread(OUT/'main/threshold_policy.csv');rows=[]
    for a in ('CAM36_LR','TRUE_EEG_LR_0.25','TRUE_PVT_LR_0.25'):
        for r in policy:
            if r['method']==a:
                rows.append([a,f"{100*float(r['budget']):.0f}%",r['tp']+'/47',r['fp']+'/170',r['new_slow_tp']+'/18'])
    doc.append(table(['Cấu hình','Mức báo nhầm mục tiêu ở vòng trong','Phát hiện chậm','Báo nhầm thực tế','Mới chuyển chậm'],rows))
    doc.append('Đổi ngưỡng làm thay đổi số phát hiện và số báo nhầm. EEG tăng một vài phát hiện nhưng thường tăng báo nhầm; AUC không tăng ở cấu hình chính. Không được lựa chọn ngưỡng trên tập người đánh giá để làm đẹp bảng. [Toàn bộ chính sách ngưỡng](main/threshold_policy.csv).')

def data_and_limits(doc):
    doc.append('## 6. Dữ liệu có vấn đề gì, đã kiểm tra đến đâu?\n')
    doc.append('### Nhãn phản ứng nhạy với từng lần bấm\n')
    doc.append('**28/217 khoảng** có kết quả phân loại trung bình thay đổi khi bỏ ít nhất một phản ứng; **23/47 khoảng chậm** có tính nhạy này. Có 25 khoảng cách ngưỡng 450 mili giây không quá 25 mili giây. Phép bỏ từng phản ứng chỉ đo độ nhạy của thống kê trung bình, không sửa nhãn gốc hay chứng minh phản ứng đó sai. Nếu bỏ làm còn dưới 3 phản ứng, nhãn mới cũng không đủ điều kiện của quy tắc chính; không coi đó là một nhãn thay thế hợp lệ.')
    doc.append('Ví dụ thật **F30_3-3_t480** có bốn phản ứng **384, 437, 513, 553 mili giây**: trung bình **471,75**, nên nhãn chậm. Bỏ phản ứng 553 thì trung bình ba phản ứng còn lại là **444,67**, nên không chậm. Không có căn cứ tự ý xóa phản ứng 553; ví dụ chứng minh độ nhạy của khoảng ngắn có ít lần đo. [Kiểm tra từng khoảng](common217_reaction_audit_v2.csv).')
    rows=[]
    for group,label in [('main','Trung bình ≥450 ms, đích chính'),('label400','Trung bình ≥400 ms'),
                        ('label500','Trung bình ≥500 ms'),('median450','Trung vị ≥450 ms')]:
        r=results(group)
        for name,short in [('CAM36_LR','Không thầy'),('TRUE_EEG_LR_0.25','Học EEG'),('TRUE_PVT_LR_0.25','Học PVT')]:
            a=r[name]['all'];n=r[name]['new_slow']
            rows.append([label,short,f"{a['tp']}/{a['tp']+a['fn']}",f"{a['fp']}/{a['fp']+a['tn']}",
                f"{n['tp']}/{n['n']}",f"{a['auc']:.3f}"])
    doc.append(table(['Định nghĩa nhãn','Mô hình','Phát hiện chậm','Báo nhầm','Mới chuyển chậm','AUC'],rows))
    doc.append('Trung vị là giá trị ở giữa sau khi sắp xếp phản ứng, ít bị một phản ứng rất dài kéo lên hơn trung bình. Đổi sang trung vị làm **17 nhãn** thay đổi; đổi ngưỡng trung bình xuống 400 hoặc lên 500 mili giây làm **36 hoặc 22 nhãn** thay đổi. Các bảng có mẫu dương khác nhau nên không so điểm tuyệt đối để chọn nhãn đẹp nhất. Nhãn past dùng cho “mới chuyển chậm” cũng được đổi cùng định nghĩa.')
    doc.append('Có cải thiện cục bộ khi đổi đích sang trung vị: EEG học trò tăng 16→20 phát hiện trên 32 khoảng chậm, giảm báo nhầm 40→39; nhưng khoảng chênh BA 95% so với camera vẫn chạm 0, và so với thầy xáo chứa 0. Điều này cho thấy kết luận phụ thuộc đích đo, chưa đủ để đổi đích chính rồi tuyên bố đã chứng minh thầy EEG hữu ích.')
    doc.append('Khi **chỉ bỏ các khoảng nhạy trong dữ liệu huấn luyện**, vẫn đánh giá đủ 217 khoảng: camera giảm từ 24/47, 30 báo nhầm xuống **19/47, 41 báo nhầm**. Lọc như vậy cũng bỏ 23/47 mẫu dương trong toàn tập, chỉ còn 24 mẫu dương cho các lượt chia học. Vì thế chưa có căn cứ nói “làm sạch các nhãn này sẽ giải quyết vấn đề”. [So sánh cùng thời điểm đánh giá](matched_cohort_metrics.csv), [khoảng chênh](matched_cohort_comparisons.csv).')
    doc.append('### Đồng bộ và lựa chọn mẫu: một giới hạn thực tế đáng chú ý\n')
    doc.append('Tiêu chí đồng bộ nghiêm hơn loại **28 khoảng thuộc bốn phiên 5-2, 7-3, 8-3, 9-3**, trong đó có **21 khoảng chậm** và 4 khoảng mới chuyển chậm. Còn **189 khoảng, 26 chậm, 14 mới chuyển chậm**. Bốn phiên này vẫn đạt kiểm tra camera và ghép mốc phản ứng; phần không đạt là ghép mốc kích thích với bản ghi điện sinh lý. Sai lệch kích thích ở phân vị 95% lần lượt 677,49; 150,65; 32,72; 861,68 mili giây, trong khi mốc phản ứng là 2,18; 3,05; 5,29; 3,83 mili giây. Không được mô tả thành “toàn bộ camera lệch gần một giây”.')
    doc.append('Trên **cùng 189 khoảng đạt tiêu chí nghiêm**, mô hình học từ tập chính phát hiện **11/26**, báo nhầm **29/163**, AUC **0,669**. Học lại chỉ từ các phiên đạt tiêu chí nghiêm thì còn **2/26**, vẫn **29/163** báo nhầm, AUC **0,499**. Như vậy kết quả nhạy với việc giữ/bỏ nhóm phiên này, kể cả khi cố định tập đánh giá. Mất 21 mẫu chậm cũng thay đổi mạnh thành phần học; phép thử chưa tách riêng lỗi đồng bộ với mất dữ liệu chậm. Đây là lý do phải trình bày kết quả chính là thăm dò và cần xác nhận trên bộ dữ liệu độc lập.')
    doc.append('### Tăng số khoảng và tăng số người có giống nhau không?\n')
    doc.append('Tập mở rộng có **419 khoảng, 95 chậm, 36 mới chuyển chậm**, vẫn chỉ **13 người**; ba khoảng không đủ chất lượng mắt bị loại. Trên đúng 217 thời điểm cũ, camera học từ tập mở rộng đạt **20/47**, **39/170** báo nhầm, so với 24/47 và 30/170 của học từ tập cũ. Học trò PVT đạt 20/47, 36/170. Việc tăng các khoảng của cùng người chưa giải quyết được giới hạn; không được nói 419 khoảng tương đương thêm người độc lập.')
    doc.append('Đường học giữ nguyên người được đánh giá, thay số người học là 4, 8, 12. Với 4 và 8 người học, dùng ba cách chọn người cố định; trong từng cách, nhóm 4 là tập con của nhóm 8. BA camera: **4 người: 50,41–57,47%**; **8 người: 57,50–70,38%**; **12 người: 66,71%**. Kết quả phụ thuộc cả số lượng lẫn người nào được học; không tăng đơn điệu ở mọi lần chọn. Đây là căn cứ cho sự thiếu ổn định của mẫu hiện có, không phải chứng minh thêm dữ liệu bất kỳ chắc chắn sẽ tốt hơn. [Thiết kế lấy mẫu](learning/design.json), [toàn bộ đường học](learning/learning_results.csv).')
    doc.append('## 7. Camera học chuyển trạng thái hay bối cảnh phiên?\n')
    doc.append(metric_table([('CONTROL_X10_LR','10 số camera ban đầu'),('CONTROL_X30_LR','30 số giữ thứ tự, chưa thêm mắt'),
        ('CONTROL_EYE6_LR','Chỉ 6 số mắt'),('CAM36_LR','36 số camera đề xuất'),
        ('CONTROL_NUISANCE_LR','Chỉ thời gian và thứ tự phiên'),('CONTROL_FROZEN36_TREE','Cây dùng cố định camera đầu phiên')]))
    doc.append('Chỉ 6 số mắt cho kết quả gần 36 số ở ngưỡng hiện tại; khoảng chênh BA và AUC giữa chúng còn chứa 0. Vì vậy **chưa chứng minh 36 là số đầu vào tối ưu hoặc mọi nhóm đặc trưng đều có ích**. Có thể giữ 36 là cấu hình đã chọn để phân tích, nhưng cần đưa đối chứng 10 số và 6 số mắt vào đồ án.')
    doc.append('Chỉ thời gian trong phiên và thứ tự phiên đạt AUC 0,782, cao hơn camera 36 số 0,673 trên điểm ước lượng. Cây dùng nguyên vector camera đầu phiên cho tất cả thời điểm cũng đạt 27/47, 19 báo nhầm, dù điểm của nó không thay đổi trong phiên. Đây là bằng chứng rằng thông tin nền của phiên và quy trình thí nghiệm có sức dự báo trong tập này; điểm tổng khá không tự chứng minh đã dự báo được thời điểm khởi phát.')
    context=csvread(OUT/'within_session_diagnostics.csv');rows=[]
    for name in ('CAM36_LR','TEACHER_EEG','TEACHER_EOG','TEACHER_PVT','TEACHER_KSS','CONTROL_NUISANCE_LR','CONTROL_FROZEN36_TREE'):
        r=next(x for x in context if x['method']==name)
        rows.append([name,f"{float(r['within_session_auc_mean']):.3f}",f"{float(r['past_nonslow_auc']):.3f}",
                     r['new_slow_tp']+'/18',r['past_nonslow_fp']+'/159'])
    doc.append(table(['Cấu hình','AUC trung bình bên trong phiên','AUC khi quá khứ chưa chậm','Phát hiện mới chuyển chậm','Báo nhầm khi quá khứ chưa chậm'],rows))
    doc.append('AUC bên trong phiên chỉ tính ở **13 phiên có cả nhãn chậm và không chậm**, rồi lấy trung bình mỗi phiên một trọng số. Điểm được làm tròn 12 chữ số thập phân để không coi sai khác tính toán rất nhỏ là khả năng phân biệt của một điểm cố định. Phép tính này kiểm tra xếp hạng trong phiên, không định vị chính xác thời điểm chuyển. KSS có AUC trong phiên đúng 0,5 vì điểm cố định. Camera trên nhóm quá khứ chưa chậm chỉ đạt AUC **0,523**; 19/24 phát hiện chậm của camera nằm ở nhóm đã chậm trước đó. [Đối chứng trong phiên](within_session_diagnostics.csv).')

def finish_report(doc):
    doc.append('## 8. Đã kiểm tra quy trình dùng đúng dữ liệu quá khứ\n')
    doc.append('Các phép kiểm tra đã chạy và đạt:')
    doc.append('\n'.join([
        '- Tái hiện chính xác 14 phương pháp cũ ở cả 13 người, gồm điểm dự báo, điểm vòng trong và ngưỡng.',
        '- Đảo toàn bộ nhãn của người được giữ lại không làm đổi điểm, ngưỡng hoặc điểm vòng trong của các phương pháp đối chiếu.',
        '- Làm hỏng một đầu vào đánh giá không làm đổi chuẩn hóa hoặc dự báo các đầu vào đánh giá khác.',
        '- 6.474 phép kiểm tra tập người học/nhận hướng dẫn/đánh giá không giao nhau trong 9 nhóm thí nghiệm chính và bổ sung.',
        '- Tái tạo đủ 217 bộ 30 số camera có thứ tự từ dữ liệu bị cắt trước t: khớp chính xác; tái tạo 13 mốc chuẩn cá nhân.',
        '- 87 điểm kiểm tra camera/mắt bằng cách bỏ dữ liệu tương lai; 217 bộ camera 36 số cũ khớp chính xác khi tái dựng tập mở rộng.',
        '- 29 phiên EEG mở rộng vượt qua kiểm tra thay dữ liệu tương lai; tái tạo chính xác 217 bộ EEG 30 giây cũ.',
        '- Tính lại số phát hiện, báo nhầm và chỉ số từ các dự báo đã lưu; đối chiếu công thức lấy mẫu theo người với tính trực tiếp.',
        '- Đường học 12 người tái hiện chính xác nhánh chính. Dấu kiểm SHA-256 của các tệp nguồn được giữ nguyên.',
    ]))
    doc.append('Những kiểm tra này chứng minh các thuộc tính đã kiểm tra của quy trình; không thay thế kiểm tra phần cứng trực tiếp hoặc một tập người mới. Tính khả dụng theo thời gian của KSS ở từng thời điểm không được chứng minh vì chỉ có điểm mức phiên. [Biên bản kiểm tra](final_verification.json), [kiểm tra trước chạy](preflight.json), [toàn bộ 217 kiểm tra camera](all217_camera_prefix_checks.csv).')
    doc.append('## 9. Đoạn kết luận có thể đưa vào đồ án\n')
    conclusion='''Đề tài xây dựng quy trình dự báo phản ứng chậm trong khoảng 30–60 giây tiếp theo từ các đặc trưng camera quá khứ, đồng thời đánh giá việc học từ mô hình thầy. Trên tập phát triển DROZY gồm 13 người, 29 phiên và 217 thời điểm, mô hình camera 36 đặc trưng phát hiện 24/47 khoảng phản ứng chậm, báo nhầm 30/170 khoảng không chậm và phát hiện 5/18 khoảng mới chuyển chậm. Người đánh giá được giữ riêng khỏi quá trình huấn luyện và lựa chọn ngưỡng.

Các đối chứng chưa chứng minh lợi ích ổn định của bốn thầy EEG, EOG, PVT và KSS đối với cấu hình camera chính. Thầy EEG gốc có khả năng phân biệt thấp đối với nhãn dự báo đang xét. Thầy PVT có khả năng dự báo tốt hơn, và việc bổ sung trực tiếp PVT quá khứ cải thiện kết quả, nhưng truyền điểm hướng dẫn từ PVT chưa tạo lợi ích tương ứng cho camera. Kết quả hỗ trợ nhận định rằng chất lượng thầy và khả năng chuyển thông tin sang biểu diễn camera hiện tại đều cần được xem xét; chưa thể quy về một nguyên nhân duy nhất.

Phân tích dữ liệu cho thấy nhãn phản ứng trung bình nhạy với từng lần đo và kết quả phụ thuộc vào tiêu chí lựa chọn phiên. Cụ thể, 28/217 khoảng nhạy với phép bỏ từng phản ứng; lọc đồng bộ nghiêm hơn đồng thời loại nhiều mẫu chậm và làm kết quả suy giảm. Vì vậy không quy toàn bộ hạn chế cho chất lượng dữ liệu, không coi phản ứng chậm là ngủ sinh lý, và chưa khẳng định khả năng tổng quát trên người mới độc lập. Đóng góp hiện có là quy trình dự báo dùng dữ liệu quá khứ đã được kiểm tra và hệ thống đối chứng làm rõ giới hạn của học từ thầy trong bài toán này.'''
    doc.append(conclusion)
    (OUT/'KET_LUAN_DUA_VAO_DO_AN.md').write_text('# Đoạn kết luận dựa trên thí nghiệm đã hoàn thành\n\n'+conclusion+
        '\n\nXem [báo cáo căn cứ](BAO_CAO_CAN_CU.md) để lấy định nghĩa nhãn, điều kiện và bảng số đối chứng.\n',encoding='utf-8')
    doc.append('**Nên đưa vào thân đồ án:** bảng camera không thầy so với bốn thầy; bảng thầy tự dự báo và camera dùng PVT trực tiếp; bảng giới hạn nhãn/đồng bộ; đối chứng camera 10 số, 6 số mắt, 36 số; kết quả mới chuyển chậm riêng. Các tỷ trọng, cây, RBF, năm cách xáo, EEG 120 giây và đường học có thể để phụ lục. Nhánh sự kiện mắt cần báo cáo riêng theo nhãn mắt; lô này không biến nhãn mắt thành nhãn ngủ sinh lý.')
    doc.append('**Chưa được chứng minh:** lý do sinh lý duy nhất gây lỗi; lợi ích của mọi mô hình thầy có thể có; 36 số là biểu diễn tối ưu; tác dụng của thêm người ngoài 13 người hiện có; chất lượng nhãn do người thật đánh giá hoặc ngủ được đo bằng chuẩn sinh lý; độ an toàn của cảnh báo khi lái xe thực tế. Muốn giải quyết các điểm này cần dữ liệu/nhãn độc lập hoặc một thí nghiệm mới được thiết kế riêng, không thể kết luận chỉ bằng chạy thêm trên cùng 13 người.')
    doc.append('## 10. Tệp minh chứng và cách tái chạy\n')
    doc.append(table(['Nội dung','Tệp'],[
        ['Bảng 129 phương pháp trên tập chính','[main/results.csv](main/results.csv)'],
        ['Chênh lệch theo người, tất cả nhóm gốc','[all_paired_differences.csv](all_paired_differences.csv)'],
        ['EEG 120 giây, bổ sung sau phân tích chính','[eeg_history/results.csv](eeg_history/results.csv), [khoảng chênh](eeg_history/paired_differences.csv)'],
        ['Cùng thời điểm đánh giá, thay dữ liệu học','[matched_cohort_metrics.csv](matched_cohort_metrics.csv)'],
        ['Kiểm tra từng nhãn','[common217_reaction_audit_v2.csv](common217_reaction_audit_v2.csv)'],
        ['Từng người và số mẫu','[people_and_labels.csv](people_and_labels.csv)'],
        ['Đối chứng năm cách xáo','[shuffle_seeds/results.csv](shuffle_seeds/results.csv)'],
        ['Đường học theo số người','[learning/learning_results.csv](learning/learning_results.csv)'],
        ['Dự báo từng mẫu, các lượt và kiểm tra chia người','Các thư mục tương ứng có predictions.npz, fold_* và *_audit.json'],
        ['Bảng nhận định để viết','[BANG_CAN_CU.csv](BANG_CAN_CU.csv)'],
        ['Mã đã lưu và kiểm tra cuối','[code_snapshot](code_snapshot), [final_verification.json](final_verification.json)'],
    ]))
    doc.append('Chạy tại D:\\test_cam, bằng môi trường Python có sẵn. Dữ liệu của lượt này đã được chuẩn bị; không chạy lại prepare.py đè lên thư mục kết quả. Các lệnh học kiểm tra thư mục hoàn thành để bỏ qua lượt đã xong:')
    doc.append('```powershell\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/run.py main --workers 4\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/run.py variants --workers 4\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/learning.py --workers 4\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/supplement.py --workers 4\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/eeg_history.py --workers 4\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/analyze.py\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/report.py\n& .\\ir_eeg_poc\\.venv\\Scripts\\python.exe ir_eeg_poc/tools/forecast36_diagnosis/verify.py\n```')
    doc.append('Python 3.12; bốn tiến trình học trên CPU. Thư viện thực tế: NumPy 2.5.4, scikit-learn 1.9.0, SciPy 1.17.1. Bản mã lưu có phép đối chiếu với dự báo cũ để phát hiện sai khác do môi trường. Nhóm chính, đổi nhãn, đồng bộ, mở rộng và đường học được quy định trước các lượt chạy tương ứng; năm cách xáo bổ sung và EEG 120 giây là bổ sung trong quá trình chẩn đoán, được ghi rõ ở supplement_protocol.json và eeg_history_protocol.json. Các số thống kê bổ sung đều mang tính thăm dò.')

def evidence_table():
    entries=[
        ('EEG gốc yếu','Thầy tự dự báo trên đúng 217 khoảng','AUC 0,489; 6/47 phát hiện; 29/170 báo nhầm','Giới hạn của thầy đang dùng','Không kết luận EEG nói chung vô ích','main/results.csv'),
        ('PVT chưa truyền lợi ích','Thầy PVT; học trò; camera + PVT trực tiếp','35/47; 24/47; 31/47. Camera riêng 24/47','Có khoảng cách giữa thông tin thầy và lợi ích học trò','Chưa tách tuyệt đối biểu diễn camera với mọi cách truyền hướng dẫn','main/paired_differences.csv'),
        ('Nhãn nhạy','Bỏ từng phản ứng; đổi ngưỡng; đổi trung vị','28/217 nhạy, 23/47 mẫu chậm nhạy','Thống kê của khoảng ngắn có ít lần đo chưa ổn định','Không gọi các phản ứng hoặc nhãn này là sai','common217_reaction_audit_v2.csv'),
        ('Đồng bộ/lựa chọn mẫu','Học lại tập nghiêm, đánh giá cùng 189 thời điểm','11/26 xuống 2/26; báo nhầm cùng 29/163','Kết quả nhạy với nhóm phiên được giữ trong học','Lọc cũng mất 21 mẫu chậm; không quy riêng do lỗi đồng bộ','matched_cohort_metrics.csv'),
        ('Mẫu ít và phụ thuộc người','4/8/12 người học, ba cách chọn nhóm nhỏ','BA camera 4 người 50,41–57,47%; 8 người 57,50–70,38%; 12 người 66,71%','Có biến động theo người được chọn','Không đảm bảo thêm cửa sổ hoặc thêm người bất kỳ sẽ cải thiện','learning/learning_results.csv'),
        ('Giới hạn dự báo mới chuyển chậm','Tách quá khứ chưa chậm','Camera 5/18; AUC trên nhóm chưa chậm 0,523','Khả năng cảnh báo trước chuyển chậm chưa được xác nhận','Không gọi thành dự báo ngủ sinh lý','within_session_diagnostics.csv'),
        ('Độ dài EEG','120 giây với ba công thức, cùng người và nhãn','AUC thầy 0,539/0,518/0,573; lợi ích học trò có khoảng chứa 0','Kéo dài lịch sử đơn thuần chưa giải quyết trong công thức thử','Không loại trừ mọi biểu diễn EEG dài','eeg_history/paired_differences.csv'),
        ('Quy trình thời gian và người','Xóa tương lai; đảo nhãn đánh giá; kiểm tra nhóm người','217 camera chính xác; 14 phương pháp cũ chính xác; 6.474 kiểm tra nhóm','Đã kiểm tra các thuộc tính nhân quả thời gian và tách người của quy trình','Không thay thế xác nhận ở người mới; KSS chỉ mức phiên','final_verification.json'),
    ]
    write_csv(OUT/'BANG_CAN_CU.csv',[dict(zip(['Nhan_dinh','Phep_thu','Ket_qua','Co_the_viet','Khong_duoc_suy_ra','Nguon'],e)) for e in entries])

def charts():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    rows=csvread(OUT/'main/paired_differences.csv')
    methods=[(f'TRUE_{t}_LR_0.25','Camera học từ '+t) for t in ('EEG','EOG','PVT','KSS')]
    methods.append(('DIRECT_CAM36_PVT_LR','Camera dùng PVT khi dự báo'))
    fig,ax=plt.subplots(figsize=(10.6,4.8),layout='constrained')
    for i,(name,label) in enumerate(methods):
        r=next(x for x in rows if x['method']==name and x['reference']=='CAM36_LR' and x['metric']=='ba')
        mid,lo,hi=[100*float(r[k]) for k in ('estimate','ci95_low','ci95_high')]
        ax.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt='o',color='#187c71' if i==4 else '#3462a0',capsize=5,lw=2)
        ax.text(hi+.45,i,f'{mid:+.2f}',va='center',fontsize=10)
    ax.axvline(0,color='#6e7784',ls='--',lw=1)
    ax.set_yticks(range(len(methods)),[m[1] for m in methods]);ax.invert_yaxis()
    ax.set_xlim(-11,16);ax.set_xlabel('Chênh BA so với camera không thầy (điểm phần trăm)')
    ax.set_title('Thông tin PVT hữu ích khi được dùng trực tiếp; học từ thầy chưa có lợi ích ổn định',fontsize=12,pad=14)
    ax.grid(axis='x',alpha=.16)
    fig.text(.01,-.06,'Cùng 217 thời điểm / 13 người. Thanh ngang: khoảng 95% lấy lại theo người.\nSo sánh thăm dò, chưa điều chỉnh cho toàn bộ phép thử; không phải xác nhận ở người mới.',fontsize=9)
    fig.savefig(OUT/'teacher_effect.png',dpi=160,bbox_inches='tight');fig.savefig(OUT/'teacher_effect.svg',bbox_inches='tight');plt.close(fig)
    learning=csvread(OUT/'learning/learning_results.csv')
    fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
    for name,label,color in [('CAM36_LR','Camera không thầy','#303d50'),('TRUE_EEG_LR_0.25','Camera học EEG','#3462a0'),('TRUE_PVT_LR_0.25','Camera học PVT','#b46c24')]:
        values=[np.array([100*float(r['ba']) for r in learning if r['method']==name and int(r['train_people'])==size]) for size in (4,8,12)]
        mean=np.array([x.mean() for x in values]);low=np.array([x.min() for x in values]);high=np.array([x.max() for x in values])
        ax.plot([4,8,12],mean,'o-',color=color,label=label)
        ax.fill_between([4,8,12],low,high,color=color,alpha=.12)
    ax.set_xticks([4,8,12]);ax.set_xlabel('Số người được dùng để học trong mỗi lượt')
    ax.set_ylabel('BA (%)');ax.set_ylim(45,75);ax.grid(alpha=.15)
    ax.set_title('Kết quả phụ thuộc người được chọn để học',pad=12)
    ax.legend(loc='lower right',frameon=False)
    fig.text(.01,-.07,'Giữ cùng 217 thời điểm đánh giá, người đánh giá luôn ở ngoài tập học.\nVùng màu: thấp nhất–cao nhất của 3 cách chọn nhóm 4/8 người; không phải khoảng tin cậy. Nhóm 12 có một cách chọn.',fontsize=9)
    fig.savefig(OUT/'learning_curve.png',dpi=160,bbox_inches='tight');fig.savefig(OUT/'learning_curve.svg',bbox_inches='tight');plt.close(fig)

def main():
    assert read(OUT/'final_verification.json')['passed']
    charts();evidence_table();doc=main_report()
    doc.append('![Chênh lệch khi thêm thầy và khi dùng PVT trực tiếp](teacher_effect.png)')
    teachers_and_transfer(doc);data_and_limits(doc)
    doc.append('![Ảnh hưởng của số người học và thành phần người](learning_curve.png)')
    finish_report(doc)
    (OUT/'BAO_CAO_CAN_CU.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print('report generated',OUT/'BAO_CAO_CAN_CU.md',flush=True)

if __name__=='__main__': main()
