"""Write the finite run03 conclusion and the next-data requirements."""
from audit_common import *
import shutil
import sklearn
import scipy


def table_line(name, m):
    return f"{name} | {m['tp']}/20 | {m['fp']}/16 | {100*m['fp']/16:.2f}% | {100*m['pooled_ba']:.3f}%"


def main():
    r = read(OUT/'results.json'); remedy = read(OUT/'remedy_results.json')
    v = read(OUT/'verification.json'); rv = read(OUT/'remedy_verification.json')
    assert v['status'] == rv['status'] == 'passed'
    assert v['results_sha'] == sha(OUT/'results.json')
    assert rv['results_sha'] == sha(OUT/'remedy_results.json')
    assert not r['primary_budget_comparison']['candidate_passes_development_gate']
    assert not remedy['primary_comparison']['passes_all_gates']
    m = r['matrices']; rc = remedy['primary_comparison']
    rows = [
        table_line('10 số đo đã trừ nền; ngưỡng cũ', m['enrolled10']['120']['120']['original']),
        table_line('10 số đo đã trừ nền; quy tắc giới hạn báo nhầm', m['enrolled10']['120']['120']['budget20']),
        table_line('Giữ thêm số đo gốc: 20 đầu vào; cùng quy tắc', m['absolute_plus_enrolled20']['120']['120']['budget20']),
        table_line('Bỏ hai cột há miệng: 18 đầu vào; cùng quy tắc', remedy['matrices']['120']['120']['budget20'])]
    full_rows = []
    labels = dict(enrolled9_without_yawn='9 số đo đã trừ nền, bỏ há miệng',
                  enrolled10='10 số đo đã trừ nền', absolute_plus_enrolled20='20 số đo gốc + đã trừ nền')
    for arm, arm_matrix in m.items():
        for train_t in TIMES:
            for test_t in TIMES:
                for policy in ['original','budget20']:
                    value = arm_matrix[str(train_t)][str(test_t)][policy]
                    full_rows.append(table_line(f"{labels[arm]}; học {train_t}s / đọc {test_t}s / {policy}",value))
    for train_t in TIMES:
        for test_t in TIMES:
            for policy in ['original','budget20']:
                full_rows.append(table_line(f"18 đầu vào; học {train_t}s / đọc {test_t}s / {policy}",
                    remedy['matrices'][str(train_t)][str(test_t)][policy]))
    report = f"""KẾT QUẢ KIỂM ĐỘ ỔN ĐỊNH KSS — 08/12/2026 — RUN03

VIỆC CẦN LÀM TIẾP
Giữ mô hình tham chiếu, chưa thay bằng nhánh20 hoặc18 đầu vào. Dừng loạt thử này sau đúng một phương án sửa đã đăng ký. Việc cần ưu tiên là có người mới với video và điểm KSS được hỏi đúng mốc; chốt cách chấm trước khi xem kết quả của họ. Không cần người dùng duyệt thêm nhãn khép mắt để thực hiện nhánh KSS này.

Đã hoàn thành phần1–2 của kế hoạch: tách tác động thay đầu vào, học lại mô hình và đổi ngưỡng; so sánh trừ nền với giữ số đo gốc dưới cùng quy tắc chọn ngưỡng. Đã thử thêm đúng một phương án bỏ dấu hiệu há miệng sau khi tìm thấy cơ chế số học cụ thể. Phần kiểm chứng người mới chưa thực hiện; phần ghép KSS với dự báo phản ứng chậm tương lai chưa mở lại.

1. ĐANG ĐO ĐIỀU GÌ?
KSS là điểm buồn ngủ do người tham gia tự báo. Bài này dùng hai lớp: KSS≤5 và KSS≥6. Không cần phân biệt riêng6 với8–9 để làm bài phân loại này.
Có36 phiên của14 người:20 phiên KSS cao và16 phiên KSS thấp. Mỗi phiên có một quyết định ở từng mốc quan sát; không phải36 người và không phải36 sự kiện ngủ.
KSS trong DROZY được hỏi trước phiên. Điểm camera ở120 hoặc180giây đang được so với cùng điểm tự báo trước phiên. Vì vậy không được nói KSS thật đã thay đổi trong phút2–3, cũng không gọi120giây là thời gian báo trước ngủ.
Nhãn của bài này không phải nhãn khép mắt do máy gợi ý, không phải ngáp xác nhận, và không phải đáp án phản ứng chậm tương lai trong bài PVT — bài bấm nút khi thấy kích thích.

2. KẾT QUẢ Ở PHÚT2
Cấu hình | Nhận ra KSS cao | Báo nhầm KSS thấp | Tỷ lệ báo nhầm | BA
{chr(10).join(rows)}

BA là độ chính xác cân bằng: trung bình của tỷ lệ nhận ra phiên cao và tỷ lệ nhận ra phiên thấp. Ví dụ18 đầu vào: (15/20 + 13/16)/2 = 78,125%.
Tỷ lệ báo nhầm ở đây tính trên16 phiên thấp, không phải số báo mỗi giờ. Trong16 phiên,3 báo nhầm là18,75%;4 là25%.
Quy tắc mới chọn ngưỡng bằng dữ liệu học để tối đa tỷ lệ bắt phiên cao, với tỷ lệ báo nhầm trên phần chọn ngưỡng≤20%. Con số20% là mức so sánh kỹ thuật tạm thời, không phải ngưỡng an toàn. Nó không bảo đảm tỷ lệ trên người bị giữ ngoài cũng≤20%.
Ngưỡng cũ chọn BA cao nhất. Không đổi nghĩa nhãn KSS≥6: ngưỡng KSS tạo đáp án, còn ngưỡng điểm mô hình quyết định có phát cảnh báo hay không.
Mô hình học là hồi quy logistic với mức điều chuẩnC=0,3 cố định. Mỗi lượt giữ toàn bộ một người ngoài việc học, chuẩn hóa số đo và chọn ngưỡng. Các lượt chia bên trong cũng tách theo người.

3. ĐỘ GIẢM GIỮA PHÚT2 VÀ PHÚT3 ĐẾN TỪ ĐÂU?
Đã tái tạo84 mô hình ngoài của ba nhánh ở hai mốc. Quyết định ở các ô tái tạo khớp hoàn toàn lượtrun02; sai khác điểm lớn nhất dưới3×10^-16.
Với10 đầu vào, lần lượt thay đúng một thành phần theo thứ tự:
A. Mô hìnhphút2 + ảnhđếnphút2 + ngưỡngphút2: bắt12/20, báo nhầm1/16.
B. Giữ mô hình/ngưỡng, chỉ dùng ảnhđếnphút3: bắt12/20, báo nhầm3/16.
C. Đổi sang mô hình học ởphút3, vẫn dùng ngưỡngphút2: bắt11/20, báo nhầm2/16.
D. Đổi tiếp sang ngưỡngphút3: bắt10/20, báo nhầm2/16.
Với20 đầu vào, chuỗi tương ứng là15/20 và3/16 →12/20 và4/16 →13/20 và4/16 →12/20 và6/16.
Như vậy thay đầu vào đã làm kết quả giảm trước khi đổi ngưỡng; học lại và chọn ngưỡng cũng góp phần. Chỉ sửa ngưỡng không giải quyết toàn bộ vấn đề.
Đây là phân rã điểm theo một thứ tự cố định. Đổi thứ tự có thể đổi phần được quy cho mỗi bước. Không dùng nó để suy nguyên nhân sinh lý hoặc khẳng định người đó thực sự tỉnh hơn.

4. DẤU HIỆU HÁ MIỆNG CÓ PHẢI THỦ PHẠM?
yawn_frac trong mã là tỷ lệ mẫu có độ mở miệng lớn hơn mức nềnmiệng+0,15. Mức nềnmiệng lấy từ720 mẫu hợp lệ đầu phiên. Đây là dấu hiệu camera, chưa phải nhãn ngáp được xác nhận.
Ở phiên4-3, khi giữ mô hình20 đầu vào, hai cột há miệng đóng góp khoảng-4,77 vào thay đổi tổng-4,80 của khoảng cách điểm so với ngưỡng trên thang toán học của mô hình. Ở1-3, chúng cũng đóng góp mạnh. Có lý do để thử bỏ cả hai cột, nhưng chưa đủ để kết luận mọi sai lệch đều do miệng.
Đã ghi riêngremedy_protocol.json trước khi học nhánh18 đầu vào. Học lại đúng112 mô hình cần thiết, cùng người, cùng chia nhóm, cùng quy tắc ngưỡng; không tìm thêm nhiều cấu hình.
Ở120giây, nhánh18 đạt15/20 và3/16, hơn nhánh10 theo quy tắc giới hạn báo nhầm một phiên cao, không tăng số báo nhầm.
Tuy nhiên phần tăng vẫn đến từ người9: nhánh18 bắt thêm hai phiên của người9 nhưng mất một phiên của người2. Bỏ người9, nhánh18 chỉ bắt13/18 phiên cao, còn nhánh10 bắt14/18; cả hai báo nhầm3/16 phiên thấp.
Giữ nguyên mô hình18/ngưỡng từphút2 rồi dùng ảnhđếnphút3: chỉ còn13/20 và5/16, tức31,25% phiên thấp bị báo nhầm. Nhánh20 theo cùng cách cũng13/20 và5/16.
Nhánh18 không qua hai điều kiện đã ghi trước: lợi thế phải còn khi bỏ người đóng góp nhiều nhất và báo nhầm ởphút3 phải≤20%. Chênh BA ởphút2 là+2,5 điểm phần trăm; khoảng bất định95% lấy mẫu lại theo người khoảng-12,65 đến+20,98 điểm, gồm cả0. Đây chỉ là khoảng có điều kiện trên dự đoán cố định, không học lại từng lần và không sửa cho việc đã thử nhiều hướng.
Kết luận: bỏ dấu hiệu há miệng có ích nhỏ ở một mốc, nhưng chưa sửa được độ bất ổn theo thời gian và giữa người. Không chọn nhánh18 làm bản thay thế.

5. NHỮNG GIỚI HẠN CÒN LẠI
Các số đo gốc là số đo camera trước khi trừ nền cá nhân, không phải thước đo sinh lý tuyệt đối.10 đầu vào đã trừ nền được tạo từ các cửa sổ60giây cách nhau30giây; nền cá nhân là trung vị ba cửa sổ hợp lệ đầu của phiên sớm nhất có dữ liệu.
Nền cá nhân không được đảm bảo tỉnh:9-2 và13-1 bắt đầu ởKSS6. Giữ số đo gốc có thể phục hồi thông tin bị trừ, đồng thời cũng giữ đặc điểm riêng của người/camera. Chỉ hai trường hợp nền cao không đủ chứng minh nguyên nhân duy nhất.
14 người này đã xuất hiện trong quá trình phát triển trước đây. Giữ người ngoài trong mỗi lượt học vẫn có ích, nhưng không biến nhóm đã thử nhiều lần thành nhóm xác nhận độc lập.
Chưa biết độ chính xác ở người mới, độ trễ cảnh báo khi chạy liên tục, hay số giây trước một chuyển trạng thái thật. Không đổi KSS phiên thành nhãn liên tục từnggiây.

6. KIỂM CHỨNG VÀ BẢO TOÀN
Tổng196 lượt học trongrun03:84 lượt tái tạo và112 lượt của phương án duy nhất bổ sung. Đã phát lại308 lần dự đoán từ tham số lưu, kiểm196 bộ chuẩn hóa chỉ dùng người học,336 lần chia nhóm bên trong,224 phép chọn ngưỡng và32 ô kết quả.
Đã kiểm108 trường hợp phân rã điểm và8 tình huống chọn ngưỡng, gồm điểm bằng nhau, mức không cho báo nhầm và dữ liệu đầu vào không hợp lệ.
214 tệp nguồn/kết quả được bảo vệ vẫn khớp mãbăm khi kiểm. Việc bảo toàn được kiểm lại khi chốt thư mục.
Không có agent độc lập tham gia. Không đổi dữ liệu gốc, nhãn, dự báo lịch sử hoặc bật mô hình cảnh báo mới.

7. TỆP ĐỂ KIỂM LẠI
protocol.json: kế hoạch ban đầu đã ghi trước tính kết quả.
results.json, scores.npz, models_and_folds.json: kết quả, điểm và mô hình84 lượt.
margin_decomposition.json, diagnostics.json: chi tiết theo phiên và đóng góp đầu vào.
remedy_protocol.json, remedy_results.json, remedy_scores.npz, remedy_models_and_folds.json: phương án18 đầu vào.
verification.json, remedy_verification.json: các phép kiểm đã đạt.
BUOC_TIEP_THEO.txt, next_data_contract.json: dữ liệu và điều kiện đi tiếp.
code/: bản chụp mã nguồn của lượt này. Các đầu vào lớn được dẫn bằng đường dẫn và mãbăm, không sao chép lần nữa.

PHỤ LỤC: TẤT CẢ CÁC Ô SO SÁNH
Mô hình / mốc học / mốc đọc / quy tắc | Bắt phiên cao | Báo nhầm | Tỷ lệ báo nhầm | BA
original: quy tắc ngưỡng BA cũ. budget20: quy tắc giới hạn báo nhầm20% trong dữ liệu chọn ngưỡng.
{chr(10).join(full_rows)}
"""
    next_text = """BƯỚC TIẾP THEO SAU RUN03 — 08/12/2026

1. Quyết định đã chốt
Giữ nhánh10 đầu vào ở120giây làm tham chiếu nghiên cứu. Giữ hai cách chọn ngưỡng trong báo cáo để thấy sự đánh đổi: ngưỡng cũ bắt12/20, báo nhầm1/16; quy tắc giới hạn báo nhầm bắt14/20, báo nhầm3/16. Chưa dùng kết quả của nhóm kiểm để chọn lại ngưỡng cho họ. Không coi đây là mô hình đã đủ an toàn.
Nhánh20 và phương án18 chưa vượt điều kiện đi tiếp. Không mở thêm lưới mô hình/thầy trên cùng14 người trong lượt này.

2. Chuẩn bị kiểm trên người mới
Cần video mặt gốc, mãngười/mãphiên, thứ tự thời gian thật và thời điểm khung hình. Cần KSS sốgốc1–9, thời điểm bắt đầu hỏi, thời điểm trả lời, hỏi về trạng thái lúc nào, cùng thông tin đồng bộ với video.
Cần biết người nào đã dùng để thử/sửa mô hình, gồm người dùng thử kỹ thuật. Chỉ người không có lịch sử phát triển mới được tính vào nhóm xác nhận.
Cần cả trường hợp KSS≤5 và≥6. Nhiều đoạn của một người không thay thế nhiều người độc lập. Chưa ấn định cỡmẫu bằng một con số tùy ý; phải chọn theo độ chính xác mong muốn và biến thiên giữa người.
Không cần chấm lại các sự kiện khép mắt để có đáp án KSS. Video hành vi chỉ có prompt mà không có KSS đúngmốc không đủ thay cho bộ xác nhận này.

3. Hai câu hỏi phải tách
A. Lặp bài đã làm: dùng120giây đầu so với KSS hỏi trước phiên. Đây là kiểm khả năng phân loại theo nhãn trước phiên ở nguồn mới.
B. Kiểm mục tiêu ứng dụng: dùng hình ảnh có trước lúc hỏi KSS để ước lượng trạng thái gần lúc đó. Phải có điểm hỏi thật tại mốc đó; đây là điều kiện nhãn khácA và phải có giao thức riêng.
Không trộnA/B vào một điểm chung. Không gán nguyên KSS hỏi mỗi vài phút cho mọi giây ở giữa rồi tuyên bố đã theo dõi trạng thái thật. Không mặc định người có KSS6 sẽ chuyển lên8–9.
Nếu nguồn mới chỉ có nhãn cả video hoặc không biết thứtự phiên, đánh dấu chưa phù hợp thay vì tự tạo mốc hỏi hay tự chọn một video tỉnh làm nền.

4. Quy trình khi có nguồn phù hợp
Bước1: kiểm một nhóm kỹ thuật riêng về video, mấtkhung, thời gian, điểm mặt và cách trích đúng đặc trưng. Ghi nhận mọi thay đổi; nhóm này không được đưa vào bảng xác nhận cuối.
Bước2: chốt mốcquan sát, cách lấy nền, quy tắc thiếu ảnh, đầu vào môhình, cách chọn ngưỡng chỉ từ nhóm phát triển và ýnghĩa nhãn. Cấu hình ởmốc120 không tự động là môhình chạy liên tục ở mọi mốc.
Bước3: học/xuất bản cố định từ dữliệu phát triển, kiểm phát lại dự đoán, ghi mãbăm môhình và bộtrích. Đây chưa được thực hiện như một bản xuất triển khai trongrun03.
Bước4: chạy môhình đã cố định trên nhóm độc lập. Báo tỷlệ bắtphiên cao, tỷlệ báonhầm trênphiên thấp, kếtquả từngngười và khoảng bấtđịnh theo người. Ghi riêng trườnghợp khôngđủảnh, nền đầu đã KSS cao và trườnghợp KSS giảm.
Bước5: nếu chưađạt, phân biệt lỗi đầu vào/thời gian với lỗi môhình. Nếu dùng kếtquả nhóm này để sửa môhình/ngưỡng, nhóm đó trởthành dữliệu pháttriển; cần nhóm khác để xácnhận tiếp.

5. Nhánh dự báo tương lai
Giữ riêng F_MEAN: camera[t−60,t) dự đoán phản ứng trung bình≥450ms trong[t+30,t+60), cóít nhất3 phảnứng hợp lệ.30giây là khoảng cách từdữliệu camera đến đầu vùngđích, chưaphải sốgiây đã chứngminh báo trước ngủ.
KSS có thể làm nhắc phòngngừa dựa trên trạngthái; F_MEAN trảlời câu hỏi tươnglai. Chỉ ghép hai nhánh sau khi biết từngnhánh giúp được gì ởngười mới. Lượt kết hợp trước chưa chứng minh lợiích rõ.

TRẠNG THÁI
Đã hoàn tất chẩn đoán và một phươngán sửa cụthể. Đã chuẩn bị yêu cầu dữliệu ởnext_data_contract.json. Chưa xácminh có bộ người mới đủ video/KSS/thời gian/quyền dùng; chưa gửi thư xinquyền, chưa thu người mới, chưa chấm nhóm ngoài. Giao thức xácnhận cuối cònphụthuộc nguồn thực nhận, đặcbiệt mốc hỏiKSS. Các kếhoạch nguồn cũ là lịch sử, không phải xácnhận quyềntruycập hiện tại.
"""
    # Keep the user-facing Vietnamese prose readable, including units and labels.
    replacements = {
        'mô hìnhphút': 'mô hình phút', 'Mô hìnhphút': 'Mô hình phút',
        'ảnhđếnphút': 'ảnh đến phút', 'ngưỡngphút': 'ngưỡng phút',
        'ởphút': 'ở phút', 'từphút': 'từ phút', 'lượtrun': 'lượt run',
        'nềnmiệng': 'nền miệng', 'mãbăm': 'mã băm', 'mãngười': 'mã người',
        'mãphiên': 'mã phiên', 'sốgốc': 'số gốc', 'thờiđiểm': 'thời điểm',
        'đúngmốc': 'đúng mốc', 'thứtự': 'thứ tự', 'cỡmẫu': 'cỡ mẫu',
        'sựđánh': 'sự đánh', 'mấtkhung': 'mất khung', 'mốcquan': 'mốc quan',
        'môhình': 'mô hình', 'dữliệu': 'dữ liệu', 'quy tắcđã': 'quy tắc đã',
        'nhómkiểm': 'nhóm kiểm', 'điểmkhác': 'điểm khác', 'ýnghĩa': 'ý nghĩa',
        'tỷlệ': 'tỷ lệ', 'báonhầm': 'báo nhầm', 'bắtphiên': 'bắt phiên',
        'trênphiên': 'trên phiên', 'từngngười': 'từng người', 'bấtđịnh': 'bất định',
        'kếtquả': 'kết quả', 'trườnghợp': 'trường hợp', 'khôngđủảnh': 'không đủ ảnh',
        'ởmốc': 'ở mốc', 'đặcbiệt': 'đặc biệt', 'mốc hỏiKSS': 'mốc hỏi KSS',
        'chưađạt': 'chưa đạt', 'pháttriển': 'phát triển', 'xácnhận': 'xác nhận',
        'trởthành': 'trở thành', 'đượcngười': 'được người', 'bộtrích': 'bộ trích',
        'đãđặt': 'đã đặt', 'cóít': 'có ít', 'phảnứng': 'phản ứng',
        'từdữ': 'từ dữ', 'vùngđích': 'vùng đích', 'chưaphải': 'chưa phải',
        'sốgiây': 'số giây', 'chứngminh': 'chứng minh', 'phòngngừa': 'phòng ngừa',
        'trạngthái': 'trạng thái', 'trảlời': 'trả lời', 'tươnglai': 'tương lai',
        'từngnhánh': 'từng nhánh', 'ởngười': 'ở người', 'lợiích': 'lợi ích',
        'phươngán': 'phương án', 'cụthể': 'cụ thể', 'xácminh': 'xác minh',
        'xinquyền': 'xin quyền', 'cònphụthuộc': 'còn phụ thuộc',
        'kếhoạch': 'kế hoạch', 'quyềntruycập': 'quyền truy cập',
        'mứcđã': 'mức đã', 'người9': 'người 9', 'người2': 'người 2',
        'nhánh10': 'nhánh 10', 'nhánh20': 'nhánh 20', 'nhánh18': 'nhánh 18',
        'run03': 'run03', 'riêngremedy_protocol': 'riêng remedy_protocol',
        'ởnext_data_contract': 'ở next_data_contract',
        'trongrun': 'trong run', 'từnggiây': 'từng giây',
        'khácA': 'khác A', 'trộnA/B': 'trộn A/B', 'chuẩnC': 'chuẩn C',
        'khoảng-': 'khoảng -', 'tổng-': 'tổng -', 'là+': 'là +', 'đến+': 'đến +',
        'prompt': 'lời nhắc hành vi',
    }
    for a,b in replacements.items():
        report = report.replace(a,b); next_text = next_text.replace(a,b)
    import re
    for name, text_value in [('KET_QUA_VA_HUONG_TIEP.txt',report), ('BUOC_TIEP_THEO.txt',next_text)]:
        text_value = re.sub(r'(\d)(giây|phút|phiên|người|mẫu|ms|lượt)', r'\1 \2', text_value)
        text_value = re.sub(r'(Có|có|với|Với|nhất|chọn|lấy|học|Học|còn|được|đúng|thêm|chỉ|Tổng)(\d)', r'\1 \2', text_value)
        text_value = re.sub(r'(KSS)(\d)', r'\1 \2', text_value)
        text_value = re.sub(r'(phút)(\d)', r'\1 \2', text_value)
        for token, placeholder in [('run02','RUNHAI'),('run03','RUNBA')]:
            text_value = text_value.replace(token,placeholder)
        text_value = re.sub(r'(?<=[^\W\d_])(?=\d)', ' ', text_value)
        text_value = re.sub(r'(?<=\d)(?=[^\W\d_])', ' ', text_value)
        text_value = re.sub(r'(?<=[^\W\d_])([.,:;])(?=\d)', r'\1 ', text_value)
        text_value = text_value.replace('RUNHAI','run02').replace('RUNBA','run03')
        (OUT/name).write_text(text_value,encoding='utf-8')
    contract = dict(version=1,date='2026-12-08',status='requirements_prepared_no_external_dataset_validated',
        purpose='Independent binaryKSS evaluation; downstream protocol must resolve label timing before freezing final tests',
        required_person_fields=['person_id','prior_development_exposure','technical_pilot_membership'],
        required_session_fields=['session_id','person_id','chronological_order_or_absolute_start','video_path',
            'frame_time_mapping','camera_conditions','data_usage_permission','known_missing_video_intervals'],
        required_kss_fields=['original_integer_score1to9','prompt_onset_time','response_time',
            'asked_state_reference_time','clock_mapping_to_video','missingness_reason'],
        required_reference_fields=['reference_session_id','reference_source_interval',
            'readiness_time','selection_rule_independent_of_test_KSS','quality_and_valid_samples'],
        separate_endpoints=dict(A='Pre-session KSS versus first120s camera: transport of the current development endpoint',
            B='Timestamped current self-report versus strictly preceding camera: intended state assessment; a separate protocol'),
        forbidden_substitutions=['Machine eye closure or yawning as KSS','Session KSS copied into per-second truth',
            'Whole-video class as futurePVT','First120s observation called120s warning lead',
            'Test labels used to select an alert reference or tune alarm thresholds'],
        progression=['Audit rights and identity history','Separate technical-development people',
            'Lock timing, enrollment and missing-data rules','Export and hash development-fitted model and threshold',
            'Evaluate independent people once','Report uncertainty clustered by person and unavailable-input coverage'],
        final_protocol_locked=False,final_model_exported_in_this_run=False,
        external_validation_done=False,communication_sent=False)
    dump(OUT/'next_data_contract.json',contract)
    summary = dict(status='complete',scope='Run03local stages1and2 plus one preregistered remedy; external stages not completed',
        date='2026-12-08',decision='Retain prior research baseline; do not promote20or18inputs',
        cohort=dict(sessions=36,people=14,high=20,low=16,label='Pre-session self-report KSS<=5 versus>=6'),
        primary_checkpoint_seconds=120,warning_lead_seconds_proven=None,
        primary_results=dict(baseline10_original=m['enrolled10']['120']['120']['original'],
            baseline10_budget20=m['enrolled10']['120']['120']['budget20'],
            candidate20_budget20=m['absolute_plus_enrolled20']['120']['120']['budget20'],
            candidate18_budget20=remedy['matrices']['120']['120']['budget20']),
        frozen120_at180=dict(baseline10=m['enrolled10']['120']['180']['budget20'],
            candidate20=m['absolute_plus_enrolled20']['120']['180']['budget20'],
            candidate18=remedy['matrices']['120']['180']['budget20']),
        gates=dict(candidate20=False,candidate18=rc['passes_all_gates'],remedy_details=rc['gates']),
        fits=dict(reconstructed_outer=84,remedy_inner_and_outer=112,total=196),
        verification=dict(saved_model_replays=v['saved_model_replays']+rv['saved_model_replays'],
            train_only_scalers=196,inner_splits=336,thresholds=224,metric_cells=32,
            decomposition_cases=108,budget_helper_cases=8,protected_files_unchanged=214),
        plan_status=dict(stage1='complete',stage2='complete',
            stage3='requirements_prepared; compatible independent data and final protocol still missing',
            stage4='not reopened; separate validation required'),
        independent_agents=False,external_validation=False,production_model_promoted=False,
        source_data='kss_causal_prefix_20261208_run02/state_dataset.npz',
        limitations=['Development people historically reused','Single pre-session KSS per session',
            'Post-diagnostic remedy is exploratory','No futurePVT model changes or sleep-onset evidence'])
    dump(OUT/'summary.json',summary)
    code_dir = OUT/'code'; code_dir.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path,code_dir/path.name)
    dependency_paths = [POC/'tools/kss_future_combination/common.py',
        POC/'outputs/recall_ba_20261206_run02/code/threshold_rules.py',
        POC/'outputs/recall_ba_20261206_run02/code/run_new_candidates.py']
    deps = code_dir/'dependencies'; deps.mkdir(exist_ok=True)
    for path in dependency_paths:
        shutil.copy2(path,deps/path.name)
    dump(OUT/'runtime_and_dependencies.json',dict(python=sys.version,numpy=np.__version__,
        scipy=scipy.__version__,sklearn=sklearn.__version__,
        dependencies={str(p):sha(p) for p in dependency_paths},
        note='Snapshot is provenance, not a standalone dataset bundle; original directories are required for reproduction.'))
    dump(OUT/'status.json',dict(status='complete',stage='local_audit_remedy_and_reporting_complete',
        next_dependency='Independent people with compatible video and timestamped KSS; final evaluation protocol pending source',
        main_gate=False,remedy_gate=False,independent_agents=False))
    print('Wrote conclusions, next-data requirements, summary and source snapshot',flush=True)


if __name__ == '__main__':
    main()
