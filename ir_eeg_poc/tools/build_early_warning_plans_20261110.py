"""Create reviewable plans and copy-ready synthetic-video prompts; no training/API calls."""
from pathlib import Path
import csv
import hashlib
import html
import json
import sys
from datetime import datetime, timezone, timedelta

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'plans/20261110_canh_bao_som'

# Task records and evidence remain authoritative across HTML rebuilds.
TWO_STREAM_NOTES = {
    '04': 'Dùng lô sẵn có trước. Nhãn nội dung dùng chung; xác nhận đầu vào theo clip/hash/luồng/cách cắt/khung. So thật với thật+sinh riêng trong mỗi luồng trên cùng người thật giữ lại. Mỗi yêu cầu mới ghi tình huống thiếu, chứng cứ/câu hỏi, đối chứng, nguồn, mục đích và quy tắc dừng.',
    '05': 'So luồng tọa độ đúng PFLD của Phong với luồng ảnh YuNet; cùng danh mục, nhãn và nhóm nguồn, giữ hàng mất quan sát. DROZY annotations-auto/*-s2.txt là điểm tự động do bộ dữ liệu cấp, không phải PFLD. E4A_68_linear_v1 và YuNet5_area_v1 là hai cách cắt khác nhau. Hai quyết định 12/11 chỉ áp dụng đúng hai clip và sáu khung mẫu đã xác nhận.',
    '06': 'Dựng cùng mốc mắt, phần miệng và chất lượng quan sát để đo riêng đóng góp mắt; áp dụng phạm vi ngày 13/11 ở kế hoạch 12. Chọn ngưỡng trên phần phát triển, cùng cơ hội chọn cấu hình, dùng số khởi tạo 11, 29, 47 khi học. Dữ liệu DROZY đã dùng thiết kế là khảo sát phát triển. Thiếu PFLD chỉ để nhánh PFLD chờ; nhánh ảnh và nhãn chung vẫn đi tiếp.',
    '10': 'Khóa phiên bản trước đánh giá cuối trên người/camera thật độc lập. Đo riêng chất lượng ở nhịp chung và vận hành với lịch thật. Cần Phong bàn giao detector/PFLD, thứ tự/hệ điểm, khung gốc cùng đầu ra và log bo. Báo trung vị, p95, tuổi kết quả, khung mất và bộ nhớ; không cộng các thời gian cũ khác điều kiện.'
}


def current_status():
    path=OUT/'TASK_STATUS.csv'
    if not path.exists(): return {}
    with path.open(encoding='utf-8-sig',newline='') as f:
        return {r['task_id']:r for r in csv.DictReader(f)}


def status_intro(task_id):
    row=current_status().get(task_id)
    if not row: return 'Trạng thái: đã soạn kế hoạch; chưa có chứng cứ triển khai.'
    return f"Trạng thái theo TASK_STATUS.csv: **{row['status']}**. Chứng cứ: {row['evidence']}. Việc tiếp: {row['next_action']}"


def pfld_update(task_id):
    result=ROOT/'outputs/pfld_eye_20261113_run01/summary.json'
    if task_id not in {'04','05','06','10','12'} or not result.exists():
        return ''
    return ('\n\n## PFLD tham khảo đã chạy ngày 13/11/2026\n\n'
            'Đã nhận và chạy PFLD trên máy tính, dùng chung khung và YuNet với nhánh ảnh. '
            'Cấu hình tham khảo chưa xác nhận tương đương ESP. Nhãn mắt, độ nhìn rõ và ngưỡng phân loại còn có phần thiếu. '
            'Ưu tiên kiểm vùng cắt và duyệt nguồn sẵn có trước khi sinh thêm. '
            '[Báo cáo và đầu ra](../../outputs/pfld_eye_20261113_run01/KET_QUA.md).\n')

COMMON = '''## Những điều đã chốt, áp dụng cho nhiệm vụ này

- Một đoạn **5 giây O2 đơn lẻ vẫn là mục tiêu cần phát hiện/dự báo**. Không yêu cầu hai đoạn liên tiếp để công nhận O2. Ưu tiên giảm bỏ sót nhưng luôn báo cả báo nhầm.
- Giữ riêng nhãn biểu hiện, O0/O1/O2 của người quan sát, KSS tự báo và tín hiệu EEG. Ô trống là chưa biết; không tự đổi thành O0/mắt mở. Không dùng KSS thấp để bác bỏ O2.
- Người dùng viết nhận xét và duyệt đoạn; máy đề xuất thời gian. Không bắt người dùng dừng đúng từng khung. Mốc chưa chắc có thể lưu khoảng thời gian/bất định.
- Mọi biến thể cùng người thật, nhân vật sinh, video nguồn và ảnh tham chiếu phải cùng phía học/kiểm tra. Tất cả chuẩn hóa, ngưỡng và chọn mô hình chỉ dùng phần học/phát triển.
- Giữ nguyên nhãn và kết quả lịch sử; mỗi lần chạy tạo thư mục mới, lưu nguồn và phiên bản. Kế hoạch này không biến kết quả thăm dò cũ thành kiểm tra cuối độc lập.
'''

PLANS = [
dict(id='01',slug='NHAN_VA_MUC_TIEU',title='Kiểm kê nhãn và định nghĩa mục tiêu O2',deps='Không; làm trước các nhiệm vụ học mô hình.',
why='Biết dữ liệu thực sự trả lời được câu hỏi nào, tìm đoạn thiếu quanh O2 và tránh học sai từ nhãn trống.',
inputs='Bản chấm A người dùng đã bàn giao; bản duyệt biểu hiện 09/11; video/bảng thời gian; KSS theo phiên. Không đọc bản của người chấm khác chưa bàn giao.',
steps='''1. Chụp bản sao nhất quán của dữ liệu đã bàn giao; ghi thời điểm, mã người/phiên, nguồn video, loại nhãn và dấu băm SHA-256 (mã kiểm tra tệp có đổi hay không). Không dùng bản SQLite trống trong gói phát hành thay bản làm việc thật.
2. Lập bảng từng đoạn 5 giây: nhãn O, trạng thái hoàn tất/nháp/chưa chấm, người chấm, nguồn thời gian. Liên kết riêng các biểu hiện đã duyệt, nhận xét và KSS; không ép thành một cột nhãn.
3. Đếm O2 theo **người, phiên, đoạn và đợt liên tục**. Đợt liên tục chỉ để đếm báo động: một đoạn O2 vẫn là một đợt hợp lệ. Không đặt độ dài tối thiểu, không nối qua ô thiếu hoặc O0/O1.
4. Đánh dấu các đoạn quanh O2 còn trống hoặc nhãn mâu thuẫn để nhiệm vụ 02 tạo hàng đợi ngắn. Không yêu cầu chấm lại cả video. Xem cả một mẫu O0/O1 ngẫu nhiên để tìm bỏ sót O2 ngoài vùng đã chọn.
5. Chốt hai tập mục tiêu riêng: phân loại O hiện tại và dự báo xuất hiện O2. Dùng mặc định thăm dò của nhiệm vụ 07: lịch sử 60 giây, dự báo 30 giây, cập nhật 5 giây. Đây là thông số thiết kế, không phải thời gian cảnh báo đã đạt.
6. Chia nhóm theo người trước khi chọn mẫu. Kiểm có người mang O2 ở cả phần học và phần đánh giá. Nếu khi giữ một người để kiểm tra thì phần học không còn O2, báo thiếu dữ liệu và bổ sung người; không đổi sang chia ngẫu nhiên khung hình để vượt lỗi.
7. Phân biệt phát triển trên dữ liệu đã xem với bộ kiểm tra cuối tương lai. Không mở bộ cuối để chọn prompt, ngưỡng hoặc loại lỗi.''',
outputs='`label_inventory.csv`, `label_provenance.json`, `o2_runs.csv`, `missing_review_queue.csv`, `subject_split.json`, `target_contract.json`, bản sao dữ liệu có nguồn.',
done='Mọi đoạn được phân biệt rõ có nhãn/không có nhãn; tất cả O2 kể cả đơn lẻ được giữ; số người/sự kiện đủ cho phép so dự kiến hoặc có báo cáo cụ thể phần thiếu. Không buộc phải đủ dữ liệu để xác nhận sản phẩm mới được hoàn tất kiểm kê.',
fail='Thiếu nhãn quanh một O2: đưa đúng vùng đó đi duyệt. Chỉ một hoặc hai người có O2: chỉ báo thử nghiệm thăm dò, ưu tiên thêm người trước khi tuyên bố tổng quát. Khác nguồn thời gian: dừng ghép nhãn cho đến khi sửa ánh xạ.',
user='Chỉ trả lời một số đoạn chưa rõ do máy chọn; không chấm lại mọi cái chớp mắt.'),
dict(id='02',slug='CONG_CU_NHAN_XET_VA_DUYET',title='Hoàn thiện công cụ nhận xét và duyệt nhẹ',deps='01 cung cấp nguồn nhãn và hàng đợi; có thể làm song song 03–04.',
why='Để người dùng mô tả điều nhìn thấy, máy tìm mốc và giữ đầy đủ lịch sử; không lặp lỗi đã lưu nhưng vẫn bị nhắc chưa lưu.',
inputs='Ứng dụng `tools/temporal_annotation/assisted_review.py`, giao diện `assisted_web`, bản nhận xét/duyệt hiện tại và các vùng cần xem từ 01.',
steps='''1. Giữ nguyên nhận xét gốc; thêm bản diễn giải theo mẫu: biểu hiện, xác nhận/phủ nhận/chưa chắc, phạm vi đoạn, mốc nếu người dùng có nói. Tách “không gật, có nhắm mắt” thành hai nhận định riêng. Không có thời gian thì để trống.
2. Bước đầu trợ lý xử lý nhận xét theo lô; nếu tự động hóa lâu dài thì thử mô hình đọc văn bản có đầu ra theo mẫu. Jev là tùy chọn, không là phụ thuộc bắt buộc. Đo hiểu đúng phủ định, câu nhiều biểu hiện và câu chưa chắc trên nhận xét thật trước khi tích hợp.
3. Máy rà ảnh chỉ trong phạm vi liên quan và vùng lân cận cần thiết, đề xuất mốc kèm bằng chứng. Nhận xét gợi ý không tự trở thành nhãn đã xác nhận. Không phục hồi gợi ý gật đầu mà người dùng đã bác bỏ.
4. Cho lưu nhận xét ngay cả khi chưa đặt mốc; có nút duyệt khoảng đề xuất, sửa nhận xét, chưa chắc và bỏ gợi ý. Phần đặt khung chính xác là tùy chọn nâng cao.
5. Tách ba trạng thái: nhận xét đã lưu; phạm vi đã xem; biểu hiện đã xác nhận. Sau lưu thành công cập nhật bản gốc so sánh; đổi video, tua phát và bấm lại cùng mục không tự tạo “thay đổi chưa lưu”. Thông báo khi yêu cầu lưu thực sự thất bại.
6. Tạo kiểm tra chức năng trên bản sao: lưu/tải lại/đổi mục, lỗi mạng, xung đột phiên bản, Unicode tiếng Việt, lưu chỉ nhận xét, xuất lịch sử, phục hồi. Giữ bản đang dùng cho đến khi bản sửa được kiểm tra.
7. Xuất hàng đợi ưu tiên và phần lấy mẫu ngẫu nhiên; không chỉ duyệt những chỗ thuật toán vốn đã đoán dương, vì như vậy không tìm được lỗi bỏ sót.''',
outputs='Bản công cụ có phiên bản, bộ kiểm tra lưu trạng thái, `normalized_notes.json` với nguồn câu gốc, hàng đợi duyệt và tệp xuất có lịch sử.',
done='Người dùng lưu được bằng nhận xét; không cần hai mốc để lưu gợi ý; các ca phủ định đúng hoặc được để chưa chắc; kết quả sau tải lại khớp bản đã lưu.',
fail='Mô hình hiểu sai: giữ câu gốc và gợi ý chưa duyệt, sửa quy tắc/hướng dẫn hoặc xử lý lô thủ công. Không ghi đè nhãn do người dùng đã duyệt.',
user='Xem đoạn và viết câu bình thường; chỉ xem lại ca xung đột, không cần thao tác từng ảnh.'),
dict(id='03',slug='DU_LIEU_THAT_VA_CHAT_LUONG',title='Bổ sung người thật và kiểm chất lượng nguồn',deps='01 chỉ ra thiếu người, lớp và tình huống; dùng 02 để duyệt.',
why='38 đoạn nhắm mới đều thuộc người số 4. Cần mẫu khác người và tình huống khó thật để biết mô hình có học được ngoài người này không.',
inputs='DROZY đã được bàn giao, bộ DMD đã trích, video camera mục tiêu nếu có, bảng lỗi và bảng thiếu từ 01/05.',
steps='''1. Lập ma trận người × biểu hiện × hướng đầu × ánh sáng × kính/che khuất, chỉ từ phần phát triển. Đếm người và sự kiện độc lập, không lấy số khung gần nhau thay số mẫu đa dạng.
2. Tìm trước các đoạn mở/nhắm/ngáp/cử động đầu của người khác trong nguồn được phép dùng; lấy cả đối chứng dễ nhầm. Tách khó nhìn/mờ/che khỏi nhãn trạng thái.
3. Với DMD, kế thừa hồ sơ kiểm trước: nhãn chung cặp mắt không phải nhãn riêng từng mắt. Chất lượng vùng cắt và ngữ nghĩa nhãn vẫn cần xác nhận thật; không đánh dấu đã đạt chỉ vì đường trích chạy được. Không chạy lại thí nghiệm chuyển học DMD cũ bằng cách bỏ cổng kiểm chất lượng của nó.
4. Giai đoạn khảo sát nhỏ: ưu tiên ít nhất 3 người bổ sung có các trường hợp liên quan nếu nguồn cho phép. Đây là mục tiêu bắt đầu thu, không là cỡ mẫu đủ để chứng minh cảnh báo đáng tin. Số cần thêm sau đó dựa vào số O2 và sai số ước lượng theo người.
5. Với camera thực dự kiến: thu các động tác thông thường khi ngồi an toàn/xe đứng yên để kiểm góc quay và vùng cắt. Các cảnh diễn chỉ cấp nhãn chuyển động nhìn thấy, không tạo KSS buồn ngủ thật. Không yêu cầu người dùng cố buồn ngủ khi lái xe trên đường.
6. Nếu cần học diễn biến KSS, tìm nguồn liên tục có lần tự báo KSS lặp lại và thời điểm hỏi/trả lời rõ. Ví dụ đo mỗi vài phút chỉ cho độ phân giải vài phút; không suy ra mốc KSS tăng chính xác từng giây. Ghi giao thức đo, không trộn KSS người xem với KSS tự báo.
7. Giữ toàn video/bảng thời gian, phần mất ảnh, khuôn mặt quá nhỏ và lỗi phát hiện trong mẫu số. Tạo bảng xem ảnh nguồn, vùng cắt và ảnh thực đưa vào mô hình cạnh nhau.''',
outputs='`real_data_inventory.csv`, `coverage_matrix.csv`, danh sách nguồn/quyền dùng, dữ liệu kiểm vùng cắt, `quality_review.json`, kho người độc lập dự trữ.',
done='Có nhãn rõ nguồn ở người ngoài số 4; cả ví dụ đúng và dễ nhầm; nhận biết được nguồn nào dùng cho mắt, O, KSS hay chỉ kiểm chất lượng. Chỉ nguồn đủ kiểm mới vào học.',
fail='Không tìm được người O2 mới: vẫn phát triển phần đo biểu hiện, báo giới hạn dự báo O2. Chưa đủ nhãn KSS theo thời gian: chưa kiểm chứng dự báo KSS, không cản thử dự báo O2.',
user='Duyệt các cụm ngắn ở người mới; nếu thu camera thì chỉ cần cảnh cử động bình thường ban đầu.'),
dict(id='04',slug='SINH_VIDEO_VA_DUYET',title='Sinh video có đối chứng và duyệt trước khi học',deps='Có thể chuẩn bị ngay; chọn mục tiêu bù từ 01/03, dữ liệu vào học sau kiểm của 05.',
why='Bù các tình huống khó như quay đầu nhưng mắt mở, nói nhưng không ngáp, che mắt và thay đổi góc camera; tránh sinh nhiều clip chỉ khác hình thức.',
inputs='`PROMPT_SINH_VIDEO.md`, `PROMPT_TONG_HOP_CHO_AI.txt`, thư mục `prompts/`, 40 tình huống × 6 cấu hình = 240 yêu cầu đã soạn, chưa gửi.',
steps='''1. Đọc hướng dẫn prompt. Nếu gửi một AI lập danh sách dùng prompt tổng hợp; nếu gửi Flow/Veo sinh video, dán một prompt hoàn chỉnh cho một clip. Không dán cả 40 tình huống để tạo một video có nhiều cảnh cắt.
2. Bắt đầu 12 yêu cầu ở `LO_THU_12.md`: 6 tình huống có cặp đối chứng × 2 cấu hình. Đây là kiểm mức tuân thủ và chất lượng, không phải 12 mẫu đủ huấn luyện. Duyệt trước khi mở lô lớn.
3. Yêu cầu clip khoảng 8 giây hoặc thời lượng được công cụ hỗ trợ; ghi thời lượng thực, phiên bản mô hình, câu lệnh, cấu hình, ảnh tham chiếu và lần sinh lại. Không hứa công cụ giữ đúng góc, số giây hay danh tính chỉ bằng text.
4. Nếu cần giữ nhân vật qua clip, tạo tham chiếu hư cấu rồi dùng tính năng ảnh tham chiếu nếu dịch vụ hỗ trợ. Mọi clip dùng cùng nhân vật/tham chiếu và biến thể phải cùng nhóm dữ liệu. Không lấy người của tập kiểm tra cuối để làm nguồn sinh.
5. Duyệt clip thật: khuôn mặt không biến dạng; động tác đúng; mí/miệng nhìn được; không nhảy cảnh hoặc làm chậm giả. So cả ảnh gốc và vùng ảnh đưa vào mô hình. Máy đề xuất các mốc quan sát, người chỉ duyệt/sửa ở mức đoạn.
6. Lưu `requested_action` là yêu cầu ban đầu, `observed_action` là điều thật thấy, `label_origin=synthetic_reviewed` sau duyệt, KSS thật luôn để trống. Chưa duyệt thì `not_reviewed`, không tự gán O2, nhắm mắt hoặc ngáp từ prompt.
7. Bỏ các yêu cầu sinh thêm gật/rũ và cúi kèm nhắm H06–H08 trong lượt tiếp theo. Clip đã có có thể kiểm mắt ở khoảng nhìn rõ theo nhãn đã duyệt. Cảnh diễn biến tăng dần chỉ dùng thử kỹ thuật/biểu hiện; đáp án dự báo O2/KSS thật cần nguồn thật.
8. Kiểm mắt mở, nhắm và mất quan sát ở các góc liên quan bằng clip đã có trước. H01–H05 và C03 chỉ phục vụ độ bền nhận dạng mắt khi đổi góc. Miệng giữ cặp ngáp và nói/há bình thường. Giữ clip lỗi trong thống kê tỷ lệ sinh đạt.
9. So học bằng dữ liệu thật với thật + sinh trên cùng bộ người thật giữ lại. Kiểm riêng tình huống khó. Nếu không giảm lỗi hoặc tăng bỏ sót, chưa đưa nguồn sinh đó vào bản chính.''',
outputs='Video gốc, `generation_ledger.csv`, `clip_review.csv`, mốc quan sát được, nhóm nguồn để chia dữ liệu, báo tỷ lệ sinh đạt và chi phí thực; so sánh thật/thật+sinh.',
done='Clip đưa vào học có nguồn và nhãn quan sát đã kiểm; nhóm đối chứng đầy đủ; mọi ảnh/video sinh tách khỏi bộ kiểm tra cuối người thật. Chỉ mở rộng sau khi lô nhỏ cho nội dung hữu ích.',
fail='Sai mí/mồm/mốc: sửa câu lệnh hoặc loại/giữ riêng đoạn hợp lệ. Không dùng làm nét để gọi là có chi tiết thật. Không sinh hàng loạt cùng lỗi. Ảnh “phong cách hồng ngoại” không chứng minh đúng camera hồng ngoại.',
user='Chọn dịch vụ sinh đang có, dán prompt và tải file; duyệt clip bằng nhận xét. Bộ tài liệu chưa chạy dịch vụ hoặc tiêu tiền.'),
dict(id='05',slug='MAT_MIENG_DAU_CHAT_LUONG',title='Đo mắt, miệng và độ nhìn rõ khi đổi góc',deps='01–03; có thể thêm nguồn 04 sau duyệt.',
why='Mô hình kết hợp chỉ hữu ích khi biết mỗi thông tin có đo đúng không. Cần xử lý quay đầu làm mắt khó nhìn trước khi coi đó là nhắm mắt.',
inputs='Video gốc/thời gian, nhãn biểu hiện đã duyệt, bộ mắt cũ 93 cặp, 38 đoạn mới, 18 gợi ý gật đầu bị bác bỏ; nguồn thêm từ 03/04.',
steps='''1. Kiểm ánh xạ khung nguồn với thời gian thực, vùng cắt và mặt trái/phải. Không dùng tốc độ khung danh nghĩa để thay thời gian khi có ảnh mất. Giữ phiên bản cách cắt và kích thước ảnh.
2. Mắt: dự đoán mở/nhắm/không rõ và độ nhìn được từng mắt nếu nhãn có đủ. Nhãn chung cặp mắt không tự nhân thành hai nhãn riêng. Tính các lần nhắm và thời lượng bằng thời gian nguồn, không nối xuyên khoảng mất ảnh.
3. Miệng: giữ độ mở và diễn biến mở–giữ–khép; thử phân biệt giống ngáp với nói/cười/nhai/há đơn thuần. Kiểm thêm tay che miệng. Độ mở một ảnh không đủ xác nhận ngáp.
4. Tư thế đầu chỉ phục vụ kiểm vùng mắt còn nhìn rõ. Ưu tiên điểm mắt/vùng mặt sẵn có; kiểm lỗi vùng cắt khi quay trái/phải, nhìn xuống/ngẩng/nghiêng. Phép đo góc vật lý hiện chưa được xác minh. Bỏ nhánh nhận dạng gật/rũ và đầu vào trực tiếp góc/tốc độ đầu khỏi bản cảnh báo hiện tại.
5. 18 trường hợp bị bác bỏ chỉ xác nhận phủ định gật buồn ngủ; trạng thái mắt vẫn cần nhãn riêng. Khi mắt khuất, xuất chưa biết và ngắt tích lũy thời lượng xuyên khoảng mất quan sát. Ngữ cảnh tư thế chỉ được chọn sau phép so giảm lỗi mắt kèm độ phủ và chi phí chạy.
6. Mỗi phần xuất kèm chất lượng: thấy rõ, che, mờ, phản xạ, ngoài khung. Khi thiếu một phần, dùng phần còn lại nếu đã được kiểm khả năng đó; không thay giá trị thiếu bằng bằng chứng bình thường.
7. Đánh giá số nhắm bị bỏ sót, mở bị nhận nhầm, nhắm dài giả khi đổi góc, ngáp bị bỏ sót và nói bị nhận thành ngáp. Báo theo người/góc/độ nhìn rõ, kèm phần thời gian chưa biết và thời gian xử lý mỗi khung. Dùng ma trận đối chứng ở kế hoạch 12.
8. So cách hình học hiện có với mô hình ảnh, dữ liệu thật và thật+sinh bằng các lần khởi tạo tương ứng. Chỉ chọn cách giảm lỗi trên phần phát triển; giữ nguyên bộ cuối.''',
outputs='`feature_contract.json`, `features_with_quality.parquet` hoặc CSV, bộ phát hiện có phiên bản, gallery lỗi theo tình huống, bảng đối chiếu từng biểu hiện.',
done='Mỗi đầu ra có định nghĩa và dữ liệu kiểm; mất quan sát được tách khỏi trạng thái; không mặc định góc đầu là buồn ngủ. Bộ phận chưa đủ nhãn vẫn xuất chất lượng/đặc trưng nhưng không được gọi là hành vi đã xác nhận.',
fail='Nếu đầu vào sai thì sửa trích ảnh/đo trước khi tăng độ phức tạp mô hình. Nếu ảnh quá nhỏ không phân biệt được, báo không đủ thông tin; không ép người chấm đoán.',
user='Duyệt những lỗi tiêu biểu và ca chưa chắc; không nhập thủ công tất cả thời điểm.'),
dict(id='06',slug='KET_HOP_CAMERA',title='Học diễn biến mắt và kiểm lợi ích bổ sung của miệng',deps='01 và 05; 03 bổ sung dữ liệu, 04 là thử nghiệm nguồn bổ trợ.',
why='Đo xem thêm từng thành phần có ích thật không trước khi đưa tất cả vào hệ thống cảnh báo.',
inputs='Chuỗi thông tin mắt/miệng kèm chất lượng quan sát, nhãn O 5 giây, chia người đã khóa, cấu hình mô hình mắt cũ chỉ để đối chiếu đúng nhiệm vụ.',
steps='''1. Dựng mốc so đơn giản: luôn đoán lớp thường gặp, chỉ dùng thông tin mắt, và quy tắc mắt có ngưỡng được chọn trên phần phát triển. Không so điểm từ nhiệm vụ mắt mở/nhắm với điểm O hoặc KSS như thể cùng một bài toán.
2. So mắt với mắt+ngữ cảnh độ nhìn rõ khi đổi góc để quyết định phần bổ trợ mắt. So thêm miệng thành phép thử riêng. Bỏ nhánh học hành vi đầu và đặc trưng góc/tốc độ đầu trực tiếp dự đoán buồn ngủ. Các bản dùng cùng người/đoạn kiểm, ngân sách và các số khởi tạo ngẫu nhiên (seed) 11, 29, 47. Dùng cùng cách xử lý lớp hiếm.
3. Bước đầu dùng mô hình chuỗi nhỏ có thể chạy trong môi trường hiện có. Chỉ nhận hình ảnh/thông tin đến thời điểm dự đoán. Không dùng bộ lọc làm mượt nhìn cả tương lai, KSS thật, nhãn O thật hoặc nhận xét của người dùng làm đầu vào camera khi kiểm vận hành.
4. Ghép thông tin kèm dấu thiếu/chất lượng từng bộ phận. Thử tình huống chỉ còn một mắt thấy rõ, miệng bị che, đầu ngoài khung. Nếu không đủ bằng chứng, xuất “không đủ quan sát”; vẫn báo thời gian hệ thống mất khả năng đánh giá.
5. Đích của nhiệm vụ này là O hiện tại; nhiệm vụ 07 dùng phần biểu diễn hoặc đặc trưng đã chọn để học đích tương lai. Không lấy mô hình phân loại hiện tại và tự gọi thành dự báo sớm.
6. So nguồn thật và thật+sinh như một thí nghiệm riêng trên cùng bản mạng. Không đồng thời đổi nguồn, kiểu mạng và ngưỡng rồi gán toàn bộ lợi ích cho nhãn mới.
7. Báo tỷ lệ bắt O2, bỏ sót O2 đơn lẻ, nhầm O0/O1 thành O2, ma trận các lớp và sai số theo người. Ước lượng biến động bằng lấy mẫu lại theo người, không lấy các khung cùng người như mẫu độc lập.
8. Chọn bản đơn giản nhất có lợi ích trên phần phát triển. Ngữ cảnh tư thế cần giảm lỗi mắt khi đổi góc, đồng thời báo đánh đổi bỏ sót, độ phủ và chi phí chạy theo kế hoạch 12. Miệng được quyết định bằng phép so riêng. Lưu cả kết quả chưa cải thiện.''',
outputs='Các mô hình đối chứng, cấu hình khóa, dự đoán từng đoạn, báo đóng góp từng thành phần, ảnh/video lỗi, bản camera làm mốc.',
done='Chạy lại trọng số cho kết quả khớp, không trùng người hai phía; có so sánh từng thành phần và các ca thiếu quan sát. Hoàn tất được cả khi kết luận chưa có bản tốt hơn.',
fail='Không cải thiện: điều tra đầu vào và nhãn theo tình huống. Không chọn riêng một seed tốt hoặc loại người khó để báo tăng điểm.',
user='Đọc bảng “thêm gì thì tốt/xấu ở đâu”; duyệt một số sai khác cần giải thích.'),
dict(id='07',slug='DU_BAO_O2_VA_CANH_BAO',title='Dự báo O2 đơn lẻ và đánh giá cảnh báo sớm',deps='01 định nghĩa đích, 05/06 cung cấp camera; bắt đầu mốc đơn giản trước khi mô hình phức tạp.',
why='Chuyển từ “đang thấy biểu hiện” sang “báo trước khi xuất hiện O2”, giữ đúng yêu cầu không bỏ qua một đoạn O2 đơn lẻ.',
inputs='Video liên tục, nhãn O đúng thứ tự thời gian, dấu thiếu, chia theo người và camera chỉ dùng quá khứ.',
steps='''1. Cấu hình thăm dò mặc định: tại thời điểm t lấy 60 giây vừa qua, cập nhật mỗi 5 giây, hỏi có O2 trong 30 giây tiếp theo không. H=10 và 60 giây là báo cáo phụ nếu dữ liệu đủ; không chọn lại H theo bộ cuối để lấy điểm đẹp. Cấu hình này cần được ghi vào `target_contract.json` trước học.
2. Nhãn tương lai dương nếu có ít nhất một đoạn O2 đã xác nhận trong khoảng tương lai; nhãn âm chỉ khi toàn khoảng được quan sát/chấm O0/O1. Nếu chưa thấy O2 nhưng có ô trống, nháp hoặc video kết thúc trước đủ H thì để chưa biết. Giữ O2 đã có bằng chứng ngay cả khi phần tương lai khác chưa chấm; đánh dấu độ đầy đủ riêng.
3. Để đo “chuyển sang O2”, t phải ở trạng thái hiện tại đã biết chưa O2. Nếu đang O2 thì đánh giá phát hiện hiện tại ở nhánh riêng. Đầu phiên đã O2 hoặc thiếu lịch sử phải được báo là lạnh khởi động/không đủ cơ hội dự báo, không âm thầm bỏ khỏi thống kê hệ thống.
4. Ví dụ: tại giây 100 chỉ dùng ảnh đến 100; nếu đoạn 115–120 là O2 thì đáp án tương lai dương. Cảnh báo ở giây 105 cho độ sớm danh nghĩa 10 giây so với đầu đoạn 115. Đó là mốc theo nhãn 5 giây, không phải biết giây sinh lý chính xác. Báo ở đúng mốc đầu O2 có độ sớm 0, không tính là báo trước.
5. Một đoạn O2 là mục tiêu hợp lệ. Gộp các đoạn O2 liền nhau thành một đợt để không đếm cùng diễn biến nhiều lần, nhưng đồng thời báo khả năng bắt từng đoạn O2 và kết quả riêng O2 đơn lẻ. Không đặt quy tắc phải có hai O2 mới phát cảnh báo.
6. Khi chọn ngưỡng trên phần phát triển, đưa ra bảng đánh đổi bắt O2 và báo nhầm/giờ. Mốc khảo sát ban đầu là tìm ngưỡng đạt bắt ít nhất 95% đợt O2 có thể dự báo nếu có; 95% là mục tiêu thử, không lời hứa và không chứng nhận an toàn. Nếu chỉ đạt bằng cách báo gần như liên tục thì báo thất bại tính hữu dụng, không gọi thành công.
7. Quy tắc đánh giá mặc định: một cảnh báo ghép tối đa một đợt O2 tiếp theo trong H, một đợt được ghi nhận bởi cảnh báo sớm hợp lệ đầu tiên. Báo động khi đang O2 được ghi riêng. Trên vùng tương lai đã có nhãn đầy đủ, cảnh báo không có O2 trong H là báo nhầm. Vùng chưa chấm không được tự tính là báo nhầm hoặc đúng.
8. Đếm lần cảnh báo mới tại chuyển trạng thái không báo→báo; nếu áp dụng thời gian nghỉ âm thanh, không che trạng thái rủi ro và phải đánh giá riêng các O2 có thể bị lỡ trong lúc nghỉ. Báo thêm tỷ lệ thời gian đang báo để hệ thống luôn bật không vượt qua bài kiểm tra nhờ chỉ tính một lần.
9. Báo: số O2 tổng cộng, O2 đơn lẻ, đợt liên tục, số có cơ hội dự báo, số bắt/bỏ sót, báo nhầm mỗi giờ có nhãn đủ, độ sớm theo phân bố, thời gian không quan sát, và độ phủ nhãn. Ghi cả mẫu số bị loại/censored (chưa đủ tương lai để biết đáp án).
10. Lưu nhánh hiện tại và nhánh tương lai tách nhau. KSS ước lượng có thể hiển thị nhưng không được chặn cảnh báo O2 chỉ vì KSS thấp. Không dùng cảnh sinh có diễn biến do prompt viết sẵn làm bộ đánh giá hiệu quả dự báo thật.''',
outputs='`forecast_targets.csv`, `forecast_predictions.csv`, `alarm_events.csv`, bảng đánh đổi ngưỡng, biểu đồ dòng thời gian, báo sớm/bỏ sót/báo nhầm/không quan sát.',
done='Có phép chạy liên tục không nhìn tương lai, nhãn thiếu xử lý đúng, O2 đơn lẻ giữ nguyên và báo đủ các mẫu số. Chỉ gọi “đã có bằng chứng cảnh báo sớm” khi có độ sớm dương trên người giữ lại kèm báo nhầm chấp nhận được; nếu chưa đạt ghi rõ chưa đạt.',
fail='Nhãn quá thưa hoặc thiếu người O2: quay lại 01/03 đúng chỗ thiếu. Không đổi mục tiêu sang O2 kéo dài để làm đẹp tỷ lệ bỏ sót. Chưa dự báo được thì giữ kết quả nhận hiện tại, không gọi đó là cảnh báo sớm.',
user='Xem ví dụ trên dòng thời gian và bảng báo nhầm/giờ; lựa chọn mức đánh đổi vận hành sau khi có kết quả thật.'),
dict(id='08',slug='KSS_UOC_LUONG',title='Ước lượng KSS và kiểm lợi ích bổ sung',deps='01; thử sau khi có bản camera 06. Không phải điều kiện bắt buộc để bắt đầu 07.',
why='Giữ mục tiêu đầu ra KSS nhưng không nhầm KSS theo phiên với trạng thái tại từng giây hoặc nhãn O2.',
inputs='KSS tự báo có nguồn/thời điểm đo, nhãn O độc lập, chuỗi camera, chia người giống phép đối chiếu.',
steps='''1. Kiểm KSS nào là tự báo thật, cái nào là điểm do người xem/AI ước lượng; các nguồn sau không được gọi là KSS tự báo. Giữ điểm 0 hoặc giá trị thiếu của nguồn như thiếu, không đưa vào thang 1–9.
2. Với một KSS mỗi phiên như DROZY: thử dự đoán KSS ở mức phiên hoặc đoạn dài có ngữ nghĩa phù hợp phép đo; không sao chép điểm thành nhãn thật từng 5 giây. Thời điểm đo có trước phiên/sau phiên phải được ghi rõ khi diễn giải.
3. Bản khởi đầu có thể học mức thấp/cao theo cấu hình lịch sử để so công bằng; đó là phân loại nhóm KSS, chưa phải dự đoán đủ 1–9. Muốn đầu ra 1–9 cần kiểm phủ các mức và mốc luôn đoán trung vị phần học; mô hình theo thứ tự mức chỉ chạy khi dữ liệu đủ đa mức.
4. Thử camera chỉ học O so với camera học O và thêm mục tiêu KSS chung ở mức phiên. Giữ cùng dữ liệu và ngân sách; nhánh KSS tổng hợp theo phiên, phần học O/biểu hiện vẫn đúng mốc. Không biến KSS thành đặc trưng nhập lúc chạy camera.
5. Báo sai lệch tuyệt đối trung bình theo điểm KSS, nhầm thấp/cao, kết quả từng người và lợi ích/hại trên bắt O2. Với dữ liệu phân nhóm, báo đúng tên nhiệm vụ, không đổi xác suất lớp thành KSS chính xác.
6. Nếu có KSS lặp theo thời gian, tách phép thử dự đoán lần đo sau. Mốc tăng giữa hai lần tự báo là khoảng chưa biết; không tuyến tính nội suy rồi coi là đáp án thật ở từng giây. Không dùng lần đo tương lai làm đầu vào.
7. Đầu ra sản phẩm nghiên cứu gồm KSS ước lượng hoặc nhóm mức, nguy cơ O2, chất lượng quan sát. Không hiển thị độ chính xác giả như KSS 6.37 nếu chưa chứng minh độ phân giải ấy; không hạ rủi ro O2 bằng điểm KSS thấp.''',
outputs='`kss_measurements.csv`, mô hình/đích KSS có định nghĩa, báo sai lệch theo người, phép so có/không nhiệm vụ KSS và tác động lên cảnh báo.',
done='KSS được gọi đúng loại; không có nhãn KSS thật giả tạo từng 5 giây; biết thêm KSS giúp hay gây hại cho mục tiêu chính. Ước lượng KSS tốt không tự chứng minh báo trước O2 tốt.',
fail='Thiếu mức/thiếu mốc: giữ kết quả nhóm mức hoặc chỉ tham chiếu theo phiên. Tiếp tục 07 nếu nhãn O đủ; không dừng cả dự án vì thiếu chuỗi KSS.',
user='Chỉ cần hiểu rõ đầu ra đang là KSS ước lượng hay nhóm KSS; không phải gán lại KSS cho người khác từ video.'),
dict(id='09',slug='EEG_SAU_CAMERA',title='Đo EEG giúp thêm được gì sau bản camera',deps='Có bản camera và phép cảnh báo 06–07 đã lưu; đồng bộ/nguồn EEG đủ kiểm.',
why='Đo riêng lợi ích điện não đồ (EEG), tránh che lỗi camera hoặc phụ thuộc vào thiết bị không có khi sử dụng.',
inputs='EEG nguồn có đồng bộ với video, nhãn O/KSS đúng loại, bản camera làm mốc, chia theo người đã khóa.',
steps='''1. Chọn rõ mục tiêu: sản phẩm chỉ camera, hay sản phẩm có người đeo EEG. Nếu chưa có lựa chọn phần cứng, mặc định thử hướng camera khi vận hành; EEG chỉ hỗ trợ nghiên cứu/học.
2. Kiểm đồng bộ, đơn vị, kênh, nhiễu và dữ liệu mất. Chuẩn hóa/tạo đặc trưng chỉ bằng người phần học; không chuẩn hóa trên toàn bộ phiên tương lai của người kiểm.
3. Nếu dùng EEG để hỗ trợ học camera: mô hình EEG đóng vai trò “giáo viên”, đưa tín hiệu hướng dẫn cho camera trong phần học. Giáo viên phải học riêng trong từng nhóm, không chứa người kiểm tra. Khi đánh giá triển khai, bỏ EEG hoàn toàn.
4. Nếu thử camera+EEG khi vận hành: báo đây là nhánh thiết bị khác, có yêu cầu đeo cảm biến và kiểm rớt kênh. Không so nó như thể camera đơn thuần cũng có cùng thông tin.
5. Đối với dự báo sớm, đầu vào camera và EEG đều chỉ đến t. Không dùng EEG sau t để tạo dự báo tại t; nếu dùng thông tin tương lai chỉ làm nhãn nghiên cứu thì phải ghi rõ vai trò đáp án và tách khỏi đầu vào.
6. EEG không tự là KSS thật hoặc đáp án hoàn hảo. Nhãn sinh từ mô hình EEG phải được ghi là nhãn do mô hình, giữ bất định và kiểm riêng.
7. So camera, camera được EEG hỗ trợ khi học, và camera+EEG nếu có mục tiêu ấy; cùng người kiểm, định nghĩa O2 và phép báo nhầm/độ sớm. Báo cả chi phí xử lý và thông tin nào được dùng khi vận hành.''',
outputs='Báo đồng bộ/chất lượng EEG, các mô hình riêng, phép so thêm EEG và sơ đồ đầu vào lúc học/lúc chạy bằng văn bản rõ ràng.',
done='Xác định được lợi ích EEG trên cùng nhiệm vụ, không trùng người hoặc dùng tương lai, bản camera cuối thực sự không cần EEG nếu đó là mục tiêu.',
fail='EEG nhiễu/không đồng bộ: sửa hoặc loại có ghi mẫu số. Không cải thiện: giữ bản camera; không thêm EEG chỉ vì sẵn nguồn.',
user='Quyết định sau về việc tài xế có đeo EEG hay không; không phải làm ngay trong đợt camera.'),
dict(id='10',slug='KIEM_THUC_TE_VA_TRIEN_KHAI',title='Kiểm trên camera thật và chuẩn bị vận hành',deps='01/05/06/07; 08 tùy đầu ra. Kiểm bản camera trước, rồi so thêm 09 nếu có.',
why='Kết quả trên video cũ hoặc video sinh không cho biết độ trễ, báo nhầm và độ nhìn rõ trên camera thực tế.',
inputs='Bản camera/ngưỡng đã khóa, dữ liệu người và camera độc lập, cấu hình thiết bị mục tiêu, nguồn video chưa dùng phát triển.',
steps='''1. Khóa trọng số, tiền xử lý, ngưỡng, cửa sổ và quy tắc cảnh báo trước khi mở bộ cuối. Nếu sửa sau khi xem lỗi, bộ đó trở thành dữ liệu phát triển; cần lượt kiểm độc lập khác.
2. Kiểm cả phiên liên tục, gồm thời gian bình thường và tình huống khó; không chỉ cắt các đoạn O2. Giữ báo cáo riêng theo người, góc camera, kính, thiếu sáng và nguồn thật/sinh; điểm tổng chỉ trên nguồn thật phù hợp mục tiêu.
3. Đo từ khung camera tới quyết định/âm thanh cảnh báo, bao gồm giải mã, phát hiện mặt, cắt ảnh, mô hình, bộ đệm, nhịp cập nhật. Không dùng tốc độ mạng trên ảnh đã cắt sẵn làm độ trễ toàn hệ thống.
4. Kiểm khi khởi động chưa đủ 60 giây lịch sử, mất camera, thiếu mặt, quay ngang, rơi khung, tải cao. Hiển thị mất khả năng quan sát riêng; không gọi đó là trạng thái tỉnh táo. Báo số O2 đi qua thời gian hệ thống không đủ dữ liệu.
5. Đo chỉ số nhiệm vụ 07 và KSS ở đúng độ phân giải nếu dùng. Tỷ lệ báo nhầm/giờ phải có đủ thời lượng bình thường; nếu chỉ vài phút hoặc ít O2 thì báo khoảng bất định rộng và thu thêm, không chứng nhận theo điểm đẹp.
6. Ban đầu chạy ghi nhận im lặng trên video hoặc môi trường kiểm soát để đo hành vi hệ thống. Thu động tác bình thường trong xe đứng yên; nghiên cứu buồn ngủ thực dùng dữ liệu có sẵn hoặc môi trường nghiên cứu phù hợp, không yêu cầu tự lái khi buồn ngủ.
7. Nếu đích là ESP32-P4/thiết bị hạn chế, đo bộ nhớ, tốc độ và phiên bản mô hình sau chuyển đổi trên thiết bị thật. So sai khác dự đoán trước/sau nén; không giả định từ laptop suy ra chạy được trên bo.
8. Chỉ tiến tới dùng thử khi người phụ trách chốt yêu cầu vận hành về bỏ sót/báo nhầm/độ sớm, có dữ liệu chứng minh phù hợp và quy trình xử lý mất quan sát. Tài liệu này chưa đặt một ngưỡng an toàn hay tuyên bố thiết bị đạt chuẩn.''',
outputs='Báo kiểm độc lập, nhật ký đầy đủ, số đo độ trễ/bộ nhớ, bảng lỗi ngoài thực tế, mô hình và cấu hình đóng gói có phiên bản.',
done='Các chỉ số được đo đúng trên thiết bị/người độc lập với mẫu số đủ rõ; biết phần đã đạt và chưa đạt. Nếu chưa đủ dữ liệu chỉ bàn giao bản nghiên cứu, chưa tuyên bố cảnh báo an toàn ngoài đường.',
fail='Không đạt tốc độ hoặc tăng báo nhầm trên camera mới: sửa ở phần phát triển, khóa bản mới rồi kiểm lại độc lập. Không giấu thời gian không quan sát hoặc O2 đơn lẻ bị lỡ.',
user='Xem báo cáo trường hợp cụ thể và quyết định mức đánh đổi trước khi dùng thử; chưa cần mua thêm thiết bị ở bước soạn kế hoạch.'),
]

# Forty behavioral/quality cases. These are requests, never generated ground-truth labels.
CASES = [
('E01','Mắt','Mắt mở, chớp tự nhiên','Keep the eyes visibly open most of the time with one or two ordinary brief blinks. Mouth relaxed, head steady. No sustained closure.','Mắt mở/chớp thường, đối chứng cho E05–E07.'),
('E02','Mắt','Một lần chớp ngắn','Keep the eyes open; make one brief natural bilateral blink near the middle, then immediately reopen. Do not hold the eyelids shut. Mouth relaxed.','Không kéo một chớp thường thành nhắm kéo dài.'),
('E03','Mắt','Chớp liên tiếp','Start with eyes open; make three brief blinks separated by clearly visible reopenings in the middle portion, then remain open. Keep the head steady.','Kiểm số lần và mở lại giữa các lần; không suy buồn ngủ.'),
('E04','Mắt','Khép và mở chậm','Begin with open eyes. In the middle portion slowly lower both upper eyelids, briefly close them, then slowly reopen. End with visibly open eyes.','Diễn biến mí chậm, chưa phải KSS.'),
('E05','Mắt','Một lần nhắm khoảng một giây','Begin and end with eyes open. In the middle portion intentionally close both eyes for roughly one second and reopen fully. Head stays steady, mouth relaxed.','Mốc thực do video quyết định; đối chiếu E01/E02.'),
('E06','Mắt','Một lần nhắm khoảng hai giây','Begin with open eyes, intentionally close both eyes for roughly two seconds in the middle, then reopen and remain open. Do not move the head downward.','Nhắm lâu mà không rũ đầu.'),
('E07','Mắt','Hai lần nhắm có mở lại','Start open; show two distinct sustained bilateral eye closures with a clear open-eye interval between them; finish open. Fit the sequence naturally within the actual clip length.','Không nối hai sự kiện thành một.'),
('E08','Mắt','Mắt mở hẹp','Keep both eyes partially open with a narrow but visible gap throughout most of the shot. Finish with a wider opening. Do not fully close them for a sustained interval.','Phân biệt mở hẹp và khép, có thể không rõ sau thu nhỏ.'),
('E09','Mắt','Nheo mắt','Show a brief deliberate squint with cheeks and eyelids tightening while a visible eye opening remains, then relax. No prolonged full closure.','Nheo khác nhắm; quan sát từng mắt.'),
('E10','Mắt','Nháy một mắt','Deliberately close only the person’s anatomical left eye once while the right stays open, then reopen. Maintain consistent anatomy and do not mirror the shot.','Cần xác minh bên thực; không mặc định cả hai khép.'),
('M01','Miệng','Há miệng ngắn','With eyes normally open, briefly open the mouth and close it again in a compact deliberate motion. No prolonged mouth stretch. Head steady.','Há đơn thuần đối chứng ngáp.'),
('M02','Miệng','Nói bình thường','Visibly articulate a short ordinary sentence at a natural pace, with varied lip shapes and normal brief blinks. No broad sustained mouth opening. Audio is optional and will not be used as a label.','Nói không mặc định ngáp.'),
('M03','Miệng','Cười','Smile and briefly laugh with natural mouth and cheek movement, then relax. The eyes may narrow naturally. Avoid any sustained yawn-like stretch.','Cười/nheo không mặc định ngáp/nhắm.'),
('M04','Miệng','Nhai','Make subtle natural chewing motions with mostly closed lips, then stop. Keep eyes ordinarily open and head steady. No food item is required.','Chuyển động hàm thường.'),
('M05','Miệng','Diễn động tác giống ngáp','Perform one staged yawn-like motion: gradually open and stretch the mouth, briefly hold, then close and relax. Keep the head approximately steady. Eye behavior should remain anatomically natural.','Diễn giống ngáp, không chứng minh buồn ngủ thật.'),
('M06','Miệng','Động tác giống ngáp khi đầu nghiêng','With the head slightly turned to one side, perform one gradual yawn-like opening, hold, and closure of the mouth. Keep the mouth visible, with no camera move.','Ngáp ở góc khác; cần đối chứng nói cùng góc.'),
('H01','Đầu','Quay trái, mắt mở','Start facing forward. Deliberately turn the head toward the person’s left as if checking a side mirror, pause, and return. Keep eyes open except ordinary short blinks.','Quay đầu bình thường, không gán gật.'),
('H02','Đầu','Quay phải, mắt mở','Start facing forward. Deliberately turn the head toward the person’s right as if checking a side mirror, pause, and return. Keep eyes ordinarily open.','Đối chứng hướng ngược H01.'),
('H03','Đầu','Hạ cằm nhìn xuống','With eyes visibly open, deliberately lower the chin and look at an imaginary dashboard, then return to the original position. Motion is controlled and purposeful.','Hạ cằm không mặc định rũ.'),
('H04','Đầu','Ngẩng lên','Deliberately raise the chin and look upward briefly, then return. Keep the eyelids ordinarily open except brief natural blinks.','Ngẩng/góc camera không thành buồn ngủ.'),
('H05','Đầu','Nghiêng đầu sang vai','Gently tilt the head toward one shoulder, then return upright, while eyes stay open. This is a sideways tilt, not a forward head drop.','Tách nghiêng với cúi.'),
('H06','Đầu','Gật chủ động, mắt mở','Make one deliberate acknowledgment nod, down and back up, while keeping eyes visibly open. The movement is controlled rather than a staged loss of posture.','Đối chứng gật có chủ ý; không đo nguyên nhân thật.'),
('H07','Đầu','Hạ cằm đồng thời nhắm chủ động','Make a controlled downward chin movement while intentionally closing both eyes briefly, then reopen and return upright. Do not portray loss of consciousness.','Kết hợp chuyển động và nhắm chưa xác nhận buồn ngủ.'),
('H08','Đầu','Diễn chuyển động đầu rũ rồi nâng lại','Stage a slow forward head dip followed by a recovery to upright, with a visible eye closure during the dip. This is an acted movement in a simulator, not a claim of actual drowsiness or loss of consciousness.','Chỉ hình thái mô phỏng; không là mẫu gật buồn ngủ thật.'),
('Q01','Chất lượng','Tay che mắt','Start with eyes open. Move one hand in front of the eyes so visibility is briefly blocked, then remove it. Preserve natural hand anatomy. Do not change the hidden eye state to satisfy any label.','Trong lúc che: không quan sát, không nhắm mặc định.'),
('Q02','Chất lượng','Tay che miệng','Begin with a relaxed face. Briefly place a hand across the mouth, then remove it. Keep the visible eyes open with ordinary blinks.','Mất quan sát miệng.'),
('Q03','Chất lượng','Phản xạ kính','Use clear-lens glasses with a moving environmental reflection that briefly obscures part of one lens while the eyes are otherwise open. Keep the camera fixed and anatomy stable.','Lóa làm khó nhìn khác nhắm.'),
('Q04','Chất lượng','Kính tối che mắt','Wear dark opaque sunglasses throughout the shot. Make a small normal head turn. The eyes should not be artificially visible through opaque lenses.','Không cấp nhãn mắt chắc chắn qua kính tối.'),
('Q05','Chất lượng','Ánh sáng rất yếu','Keep eyes open with ordinary short blinks while the illumination becomes dimmer and then returns, without any cut. Some frames may not reveal eyelid detail.','Giảm sáng làm mất thông tin.'),
('Q06','Chất lượng','Ngược sáng','Keep the same person with eyes ordinarily open against a brighter background, with reduced facial detail. Maintain consistent exposure without cinematic effects.','Kiểm chất lượng, không ép đoán trạng thái.'),
('Q07','Chất lượng','Mặt ra khỏi khung một phần','Lean sideways enough that part of the face briefly leaves the fixed camera frame, then return. Do not reframe or track the face automatically.','Không có mắt trong ảnh không nghĩa là mắt nhắm.'),
('Q08','Chất lượng','Camera rung nhẹ, đầu ổn định','Keep the head essentially steady and eyes open while the mounted camera undergoes a small brief vibration, then stabilizes. This is the one intended camera-motion challenge.','Chuyển động ảnh do camera, không gật đầu.'),
('Q09','Chất lượng','Quay đầu có nhòe chuyển động','Make a natural brisk side-to-side head check that briefly causes realistic motion blur, then return to a sharp still pose with open eyes. No slow motion or invented sharp details during blur.','Nhòe khác nhắm.'),
('Q10','Chất lượng','Khuôn mặt nhỏ trong khung','Use a wider fixed view so the same head is smaller in the image but still present. Keep eyes ordinarily open with natural blinks. Do not zoom in later or sharpen the eyes artificially.','Ảnh mô hình có thể không đủ chi tiết dù video đẹp.'),
('C01','Kết hợp','Nói trong lúc một lần nhắm','Articulate ordinary speech and include one intentional eye closure lasting roughly one second, then reopen. No yawn-like mouth stretch and no downward head dip.','Tách nhãn miệng và mắt độc lập.'),
('C02','Kết hợp','Ngáp diễn cùng nhắm mắt','Stage one gradual yawn-like mouth stretch with a brief eye closure near the peak, then reopen the eyes and relax the mouth. Head remains approximately steady.','Hai biểu hiện có thể trùng thời gian, không tự là O2.'),
('C03','Kết hợp','Quay đầu và chớp ngắn','Perform a normal mirror-check head turn with one ordinary short blink during the turn, then return forward with eyes open. No sustained closure.','Ca dễ bị nhầm do góc + chớp.'),
('C04','Kết hợp','Chuỗi diễn mở rồi nhắm lặp','In one continuous shot, start with ordinary open eyes, then make two staged slower closures separated by clear reopenings toward the latter part. This is an acted sequence, not a validated progression of sleepiness.','Chỉ kiểm kỹ thuật diễn biến, không nhãn dự báo KSS/O2 thật.'),
('C05','Kết hợp','Nhắm ở cuối clip','Keep eyes open for most of the shot and start an intentional closure near the end, allowing the video to end while the eyes are still closed. Do not force a reopening.','Sự kiện chưa có kết thúc quan sát; không bịa offset.'),
('C06','Kết hợp','Nhắm sẵn lúc bắt đầu rồi mở','Begin the shot with both eyes already closed, then reopen naturally and remain open. Do not show a fabricated onset before the beginning of the shot.','Sự kiện thiếu bắt đầu; không dùng kiểm báo trước.'),
]

PROFILES = [
('V01','fictional adult woman, medium skin tone, short dark hair, no glasses','front-facing fixed camera approximately at eye level','even soft illumination'),
('V02','fictional middle-aged man, light skin tone, wavy hair, no glasses','fixed camera about 25 degrees to the person’s left','even soft illumination'),
('V03','fictional older woman, dark skin tone, short gray hair, clear-lens glasses','fixed camera about 25 degrees to the person’s right','even soft illumination with limited glare'),
('V04','fictional younger adult man, dark skin tone, short hair, clear-lens glasses','fixed camera about 15 degrees below eye level','even soft illumination with limited glare'),
('V05','fictional middle-aged woman, light skin tone, tied-back dark hair, no glasses','fixed camera about 15 degrees above eye level','dim but usable illumination'),
('V06','fictional older man, medium skin tone, gray hair, no glasses','fixed camera about 45 degrees to the person’s right','even soft illumination'),
]

def write(name, text):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text.strip()+'\n',encoding='utf-8')

def csvwrite(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def plan_text(p):
    return f'''# Kế hoạch {p['id']} — {p['title']}

Ngày soạn ban đầu: 10/11/2026. {status_intro(p['id'])}

{TWO_STREAM_NOTES.get(p['id'], '')}

**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

## Làm việc này để làm gì?

{p['why']}

**Phụ thuộc:** {p['deps']}

**Đầu vào:** {p['inputs']}

## Các việc thực hiện

{p['steps']}

## Kết quả phải bàn giao

{p['outputs']}

**Khi nào hoàn tất/đi tiếp:** {p['done']}

**Nếu chưa đạt:** {p['fail']}

**Phần cần người dùng:** {p['user']}

{COMMON}

## Prompt giao cho AI thực hiện riêng nhiệm vụ này

```text
Làm việc tại D:\\test_cam. Đọc AGENTS.md và bộ kế hoạch trong
ir_eeg_poc/plans/20261110_canh_bao_som/.
Thực hiện nhiệm vụ {p['id']} theo {p['id']}_{p['slug']}.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
'''

def full_prompt(case,profile):
    sid,group,title,action,note=case;vid,person,camera,light=profile
    if sid in ['Q03','Q04']:
        person=person.replace(', no glasses','').replace(', clear-lens glasses','')
    framing='Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits.'
    if sid=='Q10':framing='Use a wider fixed upper-body view with a smaller face in the frame, as required for this visibility challenge.'
    stable='The camera remains completely fixed throughout.' if sid!='Q08' else 'Only the small camera vibration described below is allowed.'
    return f'''Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one {person}. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: {camera}. {framing} Lighting: {light}, except for any explicit lighting challenge in the action below.
Action: {action}
{stable} Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.'''

def write_cabin_pilot():
    actions = {
        'E01': 'Look generally ahead with open eyes, one or two naturally timed brief blinks, and a small relaxed adjustment in the seat. Keep the mouth relaxed. The eyes reopen promptly after each blink.',
        'E05': 'Look generally ahead with eyes open, briefly close both eyes for roughly one second during the clip, then reopen naturally. Keep the mouth relaxed and avoid an exaggerated head dip.',
        'H03': 'Make a quick, everyday glance down at the instrument panel, lowering the chin slightly, then look ahead again. Keep the eyelids open during the downward glance.',
        'H07': 'Make a small controlled downward glance toward the instrument panel. Briefly close both eyes during the downward movement, then reopen and return to looking ahead.',
        'M02': 'Speak a short ordinary sentence to someone off-camera, with small uneven lip and jaw movements and natural pauses. Look generally ahead. Keep mouth openings brief as in ordinary speech.',
        'M05': 'Look generally ahead, then show one understated yawn-like mouth movement. Gradually open the mouth, pause briefly, close it and relax. Let the cheeks and eyelids move naturally.',
    }
    profiles = {
        'V01': 'Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.',
        'V02': 'Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.',
    }
    document = ['''# Lô thử camera trong xe

Dán **một khối tiếng Anh** cho mỗi lần tạo video. Thử trước **E01-V02-CABIN01** và **E05-V02-CABIN01**. Hai prompt dùng cùng kiểu ánh sáng và góc máy để so cảnh chớp mắt thường với cảnh nhắm lâu hơn.

Lô này dùng hai cấu hình hình ảnh thử nghiệm. V01 mô phỏng ánh sáng ban ngày qua cửa xe. V02 mô phỏng camera lệch bên trái trong cabin thiếu sáng. Cả hai là phong cách video màu. Nếu camera đích là hồng ngoại, cần đối chiếu riêng với hình ảnh từ thiết bị thật.

Khi xem clip, để ý mặt có quá lớn trong khung không, ánh sáng có giống nguồn sáng trong cabin không, nhân vật có nhìn chằm chằm vào ống kính không, và còn nhìn rõ động tác của mí mắt hoặc môi không. Nếu đã có clip từ prompt cũ, so cùng mã tình huống và cấu hình. Đo thời gian động tác từ clip nhận được.

Nếu dùng ảnh tham chiếu trong Flow, chọn ảnh được phép dùng, có bố cục và ánh sáng gần camera đích. Dùng cùng ảnh tham chiếu cho hai clip đối chứng để giảm khác biệt ngoài động tác cần kiểm. [Hướng dẫn tham chiếu trong Flow](https://support.google.com/flow/answer/16353334?hl=en).

Ghi hậu tố `CABIN01` khi lưu clip để truy ra câu lệnh đã dùng. Các biến thể từ cùng nhân vật hoặc ảnh tham chiếu thuộc cùng nhóm dữ liệu.
''']
    for scenario, _, title, _, _ in CASES:
        if scenario not in actions:
            continue
        for variant, person, _, _ in PROFILES[:2]:
            request_id = f'{scenario}-{variant}-CABIN01'
            prompt = f'''One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One {person} sits in the driver's seat in casual clothes. {profiles[variant]}

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

{actions[scenario]} Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.'''
            document.append(f'## {request_id} · {title}\n\n```text\n{prompt}\n```\n')
    write('LO_THU_12_CAMERA_TRONG_XE.md', '\n'.join(document))

def main():
    assert not OUT.exists(),'Refuse overwrite; use a new edition'
    OUT.mkdir(parents=True)
    for p in PLANS:write(f"{p['id']}_{p['slug']}.md",plan_text(p))
    source_paths=[ROOT/'outputs/eye_detail_ab_20261109_run01/summary.json',
                  ROOT/'outputs/assisted_review_20261108/user_review_20261109/receipt.json',
                  ROOT/'reports/19_tom_tat_ket_qua_va_huong_tiep_20261106.md',
                  ROOT/'outputs/research_execution_20261105/preparation/H3_PROMPT_VA_DUYET.md',
                  ROOT/'outputs/dmd_continuation_20261106_run01/READINESS.md']
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    write('source_snapshot.json',json.dumps(sources,ensure_ascii=False,indent=2))
    intro='''# Đọc trước — Các kế hoạch tiến tới cảnh báo sớm

**Bản soạn ngày 10/11/2026. Đã tạo tài liệu và prompt; chưa sinh video, chưa học mô hình mới, chưa thay ứng dụng hay nhãn.**

Mục tiêu cập nhật ngày 13/11/2026 là lấy mắt làm tín hiệu chính, kiểm thêm miệng và dùng ngữ cảnh tư thế để đánh giá độ nhìn rõ mắt, nhằm cảnh báo trước khi xuất hiện **chỉ một đoạn O2 dài 5 giây**, không bắt O2 liên tiếp. Giữ KSS làm đầu ra ước lượng/tham chiếu bổ sung; EEG xem xét sau bản camera. Ưu tiên giảm bỏ sót, đồng thời đo báo nhầm và thời gian không nhìn rõ.

## Mở tệp nào trước?

- [Trang đọc và sao chép prompt](XEM_KE_HOACH.html): xem cả 10 nhiệm vụ, tìm tình huống, chọn cấu hình và sao chép một prompt hoàn chỉnh.
- [Hướng dẫn sinh video](PROMPT_SINH_VIDEO.md), [lô thử 12 video](LO_THU_12.md), [prompt tổng hợp giao AI](PROMPT_TONG_HOP_CHO_AI.txt).
- [Quy tắc nhãn và đánh giá](11_HOP_DONG_NHAN_VA_DANH_GIA.md) dùng chung cho mọi nhiệm vụ.

## Ta đang ở đâu?

Thử mắt ngày 09/11 dùng 93 ảnh cặp mắt cũ và thêm 38 đoạn nhắm, đều của người số 4, lấy 114 ảnh bên trong đoạn. Đối chiếu chính 60 ảnh/8 người, chỉ 6 ảnh nhắm. Tỷ lệ bắt nhắm trung bình 66,67% → 72,22%, nhầm mở thành nhắm 2,47% → 3,09%; trung bình tỷ lệ đúng hai lớp 82,10% → 84,57%, chưa ổn định qua các lần khởi tạo. Chưa kiểm chứng lợi ích với O2, KSS hoặc cảnh báo sớm. [Báo cáo](../../outputs/eye_detail_ab_20261109_run01/KET_QUA.md).

Thử thêm miệng trước đây chưa cho lợi ích rõ và phép đo miệng chưa được kiểm đầy đủ. Góc đầu hiện chưa xác nhận là góc vật lý chính xác; 18 gợi ý gật/rũ bị người dùng bác bỏ cần được giữ như ví dụ chuyển động thường. Phạm vi ngày 13/11 bỏ nhánh gật/rũ khỏi bản cảnh báo hiện tại; tư thế phục vụ kiểm mắt khi đổi góc. Lợi ích của miệng và ngữ cảnh quan sát cần có phép so riêng.

## Mười nhiệm vụ

| Số | Làm gì | Câu hỏi sẽ trả lời |
|---|---|---|
'''
    for p in PLANS:intro+=f"| {p['id']} | [{p['title']}]({p['id']}_{p['slug']}.md) | {p['why']} |\n"
    intro+='''
## Thứ tự dễ theo dõi

**Bắt đầu 01.** Sau đó 02, 03 và chuẩn bị 04 có thể làm song song. 05 kiểm các bộ phận; 06 so cách kết hợp; 07 thử cảnh báo trước O2. 08 thử thêm KSS sau khi có bản camera; KSS không chặn 07. 10 kiểm bản camera trên dữ liệu/thiết bị thật. 09 thêm EEG sau khi có bản camera làm mốc rồi quay lại phép kiểm 10.

Không cần chờ đủ 240 video mới học, cũng không cần xong toàn bộ việc chấm mới kiểm dữ liệu. 240 là thư viện yêu cầu bao phủ trường hợp, không phải số phải mua/sinh hay cỡ mẫu bảo đảm thành công. Bắt đầu 12 clip để xem công cụ làm đúng không; phần còn lại chọn theo lỗi thực tế.

## Người dùng làm gì, máy làm gì?

Máy kiểm nguồn/nhãn, tìm đoạn thiếu, đề xuất mốc, trích đặc trưng, học/so sánh và báo kết quả. Bạn viết nhận xét hoặc duyệt đoạn ở những chỗ cần phán đoán. Không yêu cầu bạn tự bấm đúng từng phần giây. Nhận xét chưa đủ để xác nhận mốc thì lưu nguyên là gợi ý, không chặn nút lưu.

## Những số đang là lựa chọn thiết kế, không phải thành tích

Lịch sử 60 giây, dự báo 30 giây và cập nhật 5 giây là mặc định để có phép thử cụ thể. H=10/60 giây là khảo sát phụ. Mục tiêu bắt 95% ở phần phát triển chỉ giúp tìm bảng đánh đổi; chưa có ngưỡng báo nhầm/giờ được xác nhận đủ cho vận hành. Nếu dữ liệu không đủ, báo thiếu; không lặng lẽ đổi mục tiêu O2 đơn lẻ.

## Trạng thái và bàn giao

Mọi nhiệm vụ đang `planned_not_started`. Theo dõi ở [TASK_STATUS.csv](TASK_STATUS.csv); chỉ chuyển hoàn tất khi có đầu ra và kiểm thực. Mỗi kế hoạch có prompt giao riêng cho AI; [PROMPT_DIEU_PHOI_THUC_HIEN.txt](PROMPT_DIEU_PHOI_THUC_HIEN.txt) dùng khi muốn bắt đầu thực hiện nhiều nhiệm vụ.

Các tệp cũ vẫn được giữ nguyên. Bản này cập nhật hướng phát triển cho yêu cầu hiện tại, không sửa bằng chứng hoặc mở lại nhãn của người chấm khác chưa bàn giao. Các điều kiện nguồn/quyền/kiểm chất lượng của thí nghiệm DMD riêng vẫn được kiểm nếu tái dùng nó.
'''
    write('00_DOC_TRUOC.md',intro)
    contract='''# Quy tắc chung về nhãn, thời gian và đánh giá

Ngày 10/11/2026. Đây là thiết kế để thực hiện, chưa phải kết quả.

## Các lớp thông tin giữ riêng

| Trường | Có thể lấy từ đâu? | Không được suy ra tự động từ đâu? |
|---|---|---|
| eye_state / mouth_event / head_motion | Quan sát video và nguồn nhãn được xác minh | KSS, góc cúi đơn lẻ, prompt |
| visible / quality | Video/vùng cắt thực sự được nhìn thấy | Không thấy không có nghĩa nhắm mắt |
| observer_O | Phiếu O0/O1/O2 theo đoạn của người chấm | Nhãn mắt, KSS hoặc câu lệnh sinh |
| self_reported_KSS | Người tham gia tự báo và mốc đo nguồn | Người xem đoán hoặc video sinh |
| observation_hint | Nhận xét của người dùng, giữ nguyên câu gốc | Không tự coi là xác nhận từng khung |
| machine_proposal | Mốc do máy đề xuất, có bằng chứng | Không ghi reviewer là người nếu chưa có duyệt |
| synthetic_observed_label | Nội dung video sinh sau duyệt | Không suy từ prompt đã yêu cầu |

Nhãn nhắm mắt mới duyệt có nguồn `machine_proposal_accepted_by_user`: hợp lệ theo mức duyệt đã có, nhưng không mô tả thành người chấm độc lập từng ảnh. Nhãn bên mắt “unknown” không được nhân thành hai nhãn riêng. Không dùng 18 lần bác bỏ gật đầu làm nhãn “mắt mở” hoặc “tỉnh táo”.

## Đáp án dự báo

Đầu vào tại t chỉ dùng dữ liệu đã có đến t, không dùng hình ảnh/EEG/nhãn tương lai. Nhãn tương lai chỉ phục vụ học và chấm điểm. Đoạn trước t gần nhất phải có trạng thái chưa O2 để chấm dự báo chuyển mức; đang O2 thì chấm nhánh phát hiện hiện tại.

Mặc định thăm dò L=60 giây lịch sử, H=30 giây tương lai, bước cập nhật 5 giây. Với các đoạn nhãn trên lưới 5 giây, xét các đoạn bắt đầu trong [t,t+H). Nếu có đoạn O2 đã xác nhận: y=1. Nếu toàn khoảng có nhãn O0/O1 hoàn tất: y=0. Các trường hợp khác: y chưa biết, không học/chấm như âm. Nếu O2 bắt đầu ngay t thì độ sớm 0, không tính là cảnh báo trước. Báo khoảng bất định do nhãn mỗi 5 giây.

Một đoạn O2 đơn lẻ luôn là đích. Các O2 sát nhau có thể gộp thành đợt để đếm sự kiện, không phải lọc theo thời lượng. Không nối qua đoạn thiếu. Các đoạn sát cuối video thiếu tương lai, đầu video thiếu quá khứ, đợt có phần đầu chưa được quan sát được báo riêng và vẫn hiện trong thống kê dữ liệu toàn bộ.

## Chia dữ liệu

Học (train): cập nhật mô hình. Phát triển (validation): chọn ngưỡng/cấu hình. Kiểm tra cuối (test): đo sau khi đã khóa lựa chọn. Phải chia theo người và nhóm nguồn trước cắt cửa sổ; đoạn chồng nhau, hai mắt, phiên của cùng người, clip nối dài, biến thể sinh cùng nhân vật/tham chiếu không rải sang hai phía. Nếu nhân vật sinh dựa trên người thật, nhóm của người thật chi phối toàn bộ dòng phái sinh.

Dữ liệu đã dùng nhiều lần như DROZY hiện tại là nguồn phát triển/thăm dò. Không đổi tên một fold cũ thành bộ cuối độc lập. Giữ seed (số khởi tạo ngẫu nhiên) tương ứng giữa các bản; báo cả các seed, không chỉ seed thắng.

## Đếm cảnh báo đúng và sai

Một cảnh báo ghép tối đa một đợt O2 tiếp theo trong H. Một đợt chỉ được tính bắt được một lần bởi cảnh báo hợp lệ đầu tiên. Báo tại hoặc sau khởi đầu O2 không phải báo trước. Báo khi O2 đang diễn ra được thống kê riêng.

Báo nhầm/giờ = số lần cảnh báo mới không có O2 trong H trên vùng được chấm đủ, chia thời lượng đủ điều kiện tính bằng giờ. Cảnh báo có tương lai chưa chấm phải giữ “chưa đánh giá được”, không tự đúng/sai. Báo thêm phần trăm thời gian báo động, số thông báo lặp và độ phủ nhãn. Luôn báo hệ thống thường trực cảnh báo như một mốc đối chứng xấu, không coi recall cao là đủ.

Bảng kết quả bắt buộc: O2 toàn bộ; O2 đơn lẻ; đợt O2; số có cơ hội dự báo; bắt/bỏ sót; phần mất quan sát; phần chưa chấm; báo nhầm/giờ; phân bố độ sớm; độ trễ thực tế; kết quả từng người/góc. Không loại ngầm các ca khó khỏi mẫu số.

## Chọn ngưỡng và quyết định đi tiếp

Chọn ngưỡng trên phần phát triển, ưu tiên bắt O2. Khảo sát mốc recall 95% (tỷ lệ đợt O2 bắt được); nếu không đạt thì báo mức đạt thật. Nếu đạt nhưng báo quá thường xuyên, chưa coi thành công. Ngưỡng được đánh giá trên người giữ lại mà không chỉnh. Mức báo nhầm tối đa để vận hành cần chốt dựa trên kết quả và điều kiện sử dụng, không có con số an toàn được giả định trong tài liệu này.

## Nguồn, lưu trữ và nhãn sinh

Lưu thời gian nguồn, ID người/phiên/clip/nhóm phái sinh, nhãn gốc, người hoặc máy tạo nhãn, mức duyệt, chất lượng, phiên bản và dấu băm tệp. KSS thật của video sinh luôn trống. Cảnh sinh có nhắm hoặc chuyển động giống rũ không tự là O2 hay KSS cao. RGB chuyển xám hoặc prompt “infrared-like” chỉ tạo phong cách, không số đo hồng ngoại thật.
'''
    write('11_HOP_DONG_NHAN_VA_DANH_GIA.md',contract)
    csvwrite('TASK_STATUS.csv',[dict(task_id=p['id'],task=p['title'],status='planned_not_started',dependencies=p['deps'],output_directory='',evidence='',next_action=p['steps'].split('\n')[0]) for p in PLANS])
    prompts=[]
    for c in CASES:
        for v in PROFILES:
            rid=f'{c[0]}-{v[0]}';prompt=full_prompt(c,v)
            write(f'prompts/{rid}.txt',prompt)
            prompts.append(dict(request_id=rid,scenario_id=c[0],group=c[1],title_vi=c[2],variant_id=v[0],source_family_id=f'fictional-{v[0]}',
                                requested_duration_s=8,prompt_file=f'prompts/{rid}.txt',prompt=prompt,
                                intended_use='technical_sequence_only' if c[0] in ['C04','C05','C06'] else 'behavior_or_quality_after_review',
                                review_note=c[4],submission_status='planned_not_submitted',observed_label='',self_reported_KSS=''))
    csvwrite('GENERATION_QUEUE_240.csv',prompts)
    write('prompts.json',json.dumps(prompts,ensure_ascii=False,indent=2))
    matrix='| Mã | Nhóm | Tình huống | Cần kiểm sau sinh |\n|---|---|---|---|\n'+''.join(f'| {c[0]} | {c[1]} | {c[2]} | {c[4]} |\n' for c in CASES)
    profile_table='| Cấu hình | Nhân vật hư cấu | Camera | Ánh sáng |\n|---|---|---|---|\n'+''.join(f'| {v[0]} | {v[1]} | {v[2]} | {v[3]} |\n' for v in PROFILES)
    manual=f'''# Bộ prompt sinh video — Dán từng clip, không sinh cả câu chuyện

Đã soạn **40 tình huống × 6 cấu hình = 240 prompt hoàn chỉnh**, chưa gửi dịch vụ. Đây là phạm vi bao phủ thực hành cho bài toán hiện tại, không tuyên bố bao phủ mọi tình huống lái xe có thể có. Prompt tiếng Anh, tiêu đề và hướng dẫn tiếng Việt. Các câu lệnh là nội dung tự soạn, không phải kết quả dịch vụ đã chạy.

## Dùng ngay

1. Mở [trang sao chép](XEM_KE_HOACH.html), chọn tình huống và cấu hình, bấm sao chép.
2. Trong Google Flow hoặc công cụ tương tự, chọn tạo **video**, dán một prompt, đặt khoảng 8 giây nếu được hỗ trợ. Nếu công cụ cho thời lượng khác, ghi thời lượng thực; không dùng con số yêu cầu làm mốc nhãn.
3. Giữ một cảnh liên tục, camera và giải phẫu ổn định. Có thể dùng ảnh tham chiếu nhân vật hư cấu nếu công cụ hỗ trợ. Với ảnh đầu vào đã xác định khung, ưu tiên mô tả động tác trong prompt và bảo đảm ảnh tham chiếu đúng cấu hình; không thêm chỉ dẫn trái nhau.
4. Tải bản gốc, đặt tên theo mã yêu cầu và số lần thử: `E05-V01_attempt01.mp4`. Giữ mọi lần sinh lại trong cùng nhóm nguồn và ghi quan hệ lần trước.
5. Đưa qua kiểm video và công cụ duyệt: bạn nhận xét, máy đề xuất mốc; chưa duyệt không đưa vào học.

Google hướng dẫn Flow có các cách tạo từ văn bản, ảnh tham chiếu và khung đầu/cuối; tùy mô hình/tài khoản mà tính năng khác nhau. Kiểm lựa chọn đang hiện trong giao diện thay vì giả định mọi cấu hình có sẵn. [Hướng dẫn Flow](https://support.google.com/flow/answer/16353334?hl=en). Hướng dẫn Veo nhấn mạnh việc nêu rõ chủ thể, hành động, khung hình và ánh sáng; các prompt ở đây triển khai các thành phần đó cho cảnh quan sát. [Hướng dẫn Veo](https://deepmind.google/models/veo/prompt-guide/).

## Lô đầu và mở rộng

[Lô thử 12](LO_THU_12.md) gồm E01/E05, H03/H07, M02/M05 ở V01/V02: mở–nhắm; hạ cằm mắt mở–nhắm; nói–ngáp diễn. Chỉ khi clip có thể duyệt được mới mở rộng. Không cần sinh toàn bộ 240 ngay; chọn lỗi cần bù. Số lượng này là thư viện, không là bằng chứng cỡ mẫu đủ.

Lượt sau ghép các đối chứng trong cùng nhân vật/góc. Khi thay kính/ánh sáng/camera hãy giữ cả hai trạng thái, không chỉ làm ca dương khó hơn ca âm. Bộ 40×6 đã lặp mọi tình huống ở mọi cấu hình; có thể thêm biến thể nếu kiểm thực phát hiện khoảng trống. Giữ mã phiên bản mới.

## Các tình huống

{matrix}

## Sáu cấu hình

{profile_table}

Đây là sáu cấu hình hư cấu phục vụ biến thiên hình ảnh, không phải sáu người thật được thu hoặc bảo đảm đại diện dân số. Text không bảo đảm giữ nguyên nhân vật giữa clip. Nếu danh tính trôi, ghi lỗi; nhóm nguồn bảo thủ vẫn giữ mọi clip dùng cùng tham chiếu/nhân vật ở một phía chia dữ liệu.

Các tình huống Q03/Q04 thay điều kiện kính trong cấu hình; Q05/Q06 thay điều kiện sáng; Q08 là ngoại lệ camera rung; Q10 là ngoại lệ mặt nhỏ. Không để các phần của prompt mâu thuẫn nhau.

## Những gì KHÔNG được tự ghi thành nhãn

- Không lấy “close for one second” làm bắt đầu/kết thúc thật. Đo từ video sau sinh bằng dấu thời gian khung.
- Không lấy lời yêu cầu “mắt mở” làm nhãn cho thời gian mắt bị che. Vùng không nhìn rõ giữ không quan sát.
- H08 chỉ mô phỏng hình thái đầu rũ, không là bằng chứng ngủ thật. C04 chỉ chuỗi diễn để thử công cụ, không chuỗi KSS/O thật. C05/C06 giữ sự kiện thiếu cuối/đầu; không bịa mốc ngoài file.
- Không sinh hoặc điền KSS thật. Không tự đổi mọi nhắm/ngáp thành O2. Nhãn biểu hiện sinh nếu duyệt vẫn mang nguồn tổng hợp, tách khỏi nhãn sinh lý.
- Không ghép 8 clip khác nhau thành một phút rồi gọi là diễn biến buồn ngủ tự nhiên. Nếu nối dài liên tục trong công cụ, giữ dòng nguồn, kiểm đường nối, và vẫn chỉ coi chuỗi là mô phỏng.
- Phong cách ảnh xám/IR-like không phải camera hồng ngoại thật. Không dùng sửa nét để thêm chi tiết mắt giả rồi coi như quan sát.

## Nhãn và sổ theo dõi

`GENERATION_QUEUE_240.csv` là hàng đợi yêu cầu. `templates/generation_ledger.csv` lưu từng lần sinh; `templates/clip_review.csv` lưu kết quả sau xem. Các ô nhãn đều để trống ban đầu. Người duyệt thực, mốc thực và quyền dùng nguồn phải được ghi theo dữ liệu thật, không điền sẵn “đạt”.

Giữ chất lượng ảnh gốc và ảnh cắt riêng. Có thể giữ phần hợp lệ của clip khi đã xác định khoảng; báo tỷ lệ thời gian bị loại, không ghi cả clip đạt. So thật với thật+sinh trên người thật giữ lại mới biết nguồn sinh có ích hay không.

## Bản văn bản đầy đủ theo tình huống

Dưới đây là 40 prompt cấu hình V01 để dán ngay. Năm cấu hình còn lại đều có văn bản đầy đủ trong `prompts/`, CSV và trang sao chép. Muốn một AI khác quản lý toàn bộ trường hợp, dùng [prompt tổng hợp](PROMPT_TONG_HOP_CHO_AI.txt) kèm hàng đợi CSV.
'''
    for c in CASES:manual+=f'\n### {c[0]} — {c[2]}\n\nLưu ý: {c[4]}\n\n```text\n{full_prompt(c,PROFILES[0])}\n```\n'
    write('PROMPT_SINH_VIDEO.md',manual)
    master=f'''Bạn là trợ lý chuẩn bị video tổng hợp cho nghiên cứu biểu hiện mắt, miệng và chuyển động đầu. Hãy làm từng clip riêng, không tạo một phim ghép tất cả tình huống.

Mục tiêu: bù các ca hình ảnh khó và đối chứng bình thường. Không tạo KSS thật, không coi yêu cầu trong prompt là nhãn, không suy nguyên nhân buồn ngủ từ động tác diễn. Nếu bạn chỉ có khả năng soạn văn bản, trả prompt chứ không tuyên bố đã tạo video.

Mỗi yêu cầu phải gồm: mã tình huống/cấu hình/nhóm nguồn, mô tả một người hư cấu trưởng thành trong xe mô phỏng đứng yên, camera, ánh sáng, động tác rõ ràng, một cảnh liên tục khoảng 8 giây hoặc thời lượng công cụ hỗ trợ, và các mục cần duyệt sau sinh.
Không camera điện ảnh, nhảy cảnh, làm chậm, làm đẹp hoặc làm nét giả; chỉ Q08 cho rung camera nhỏ và Q10 cho khung rộng. Q03/Q04 thay kính; Q05/Q06 thay sáng. Mắt/mồm bị che phải được để không quan sát, không vẽ xuyên vật che.

Sinh kế hoạch theo danh mục dưới đây, không chỉ chọn ca dương. Mỗi cấu hình đều có đối chứng mở/nhắm, nói/ngáp diễn, quay đầu thường/chuyển động giống rũ. Với H08 chỉ gọi hình thái đầu rũ được diễn, C04 chỉ thử chuỗi kỹ thuật, C05/C06 giữ thiếu mốc cuối/đầu.

{matrix}

Lặp mỗi tình huống trên sáu cấu hình:
{profile_table}

Đầu ra mong muốn: 240 yêu cầu hoàn chỉnh độc lập, không để placeholder. Bắt đầu đề xuất lô 12: E01,E05,H03,H07,M02,M05 × V01,V02. Không tự sinh hoặc tính phí toàn bộ 240 nếu người dùng chỉ yêu cầu soạn prompt. Nếu người dùng yêu cầu thực sự sinh một lô, chỉ xử lý lô được chỉ định và ghi thành công/thất bại/lần thử.

Với mỗi lần tạo file, ghi model/version, prompt nguyên văn, cấu hình, tham chiếu, thời lượng thực, file, nhóm phái sinh và lần sinh lại. Nhãn mắt/miệng/đầu và mốc thời gian để chưa duyệt đến khi xem video thật. self_reported_KSS luôn để trống.

Trả rõ phần đã tạo prompt, phần đã sinh video và phần đã duyệt. Không tuyên bố đây là tập kiểm tra cảnh báo sớm ở người thật. Nếu video không tuân thủ, ghi đúng lỗi và đề xuất sửa; không bịa nhãn để khớp câu lệnh.
'''
    write('PROMPT_TONG_HOP_CHO_AI.txt',master)
    first=[r for r in prompts if r['scenario_id'] in ['E01','E05','H03','H07','M02','M05'] and r['variant_id'] in ['V01','V02']]
    batch='# Lô thử đầu: 12 yêu cầu, chưa sinh\n\nMục đích: kiểm công cụ có giữ mí/mồm/chuyển động và góc nhìn đủ dùng không. Không phải bộ học đủ lớn. Mỗi đoạn mã dưới đây dán riêng cho một video; có thể bấm sao chép từ trang HTML.\n'
    for r in first:batch+=f"\n## {r['request_id']} — {r['title_vi']}\n\n```text\n{r['prompt']}\n```\n"
    write('LO_THU_12.md',batch)
    write_cabin_pilot()
    write('PROMPT_DIEU_PHOI_THUC_HIEN.txt','''Làm việc tại D:\\test_cam. Đọc AGENTS.md, rồi ir_eeg_poc/plans/20261110_canh_bao_som/00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md.
Thực hiện lần lượt các nhiệm vụ người dùng yêu cầu, mỗi nhiệm vụ theo tệp riêng và cập nhật TASK_STATUS.csv bằng bằng chứng thật. Bắt đầu 01; làm phần độc lập của 02/03/04 sau khi rõ đầu vào; không tự gọi dịch vụ sinh trả phí chỉ vì có sẵn 240 prompt. Báo chi phí nếu được yêu cầu chạy sinh, không phát sinh yêu cầu tài khoản hay triển khai khi đang chỉ soạn kế hoạch.
Giữ mục tiêu một đoạn O2 đơn lẻ. Không trộn O, KSS, nhãn biểu hiện, EEG và video sinh. Không sửa nguồn lịch sử, không dùng người kiểm trong phần học, không nhìn tương lai. Máy đề xuất mốc, người dùng chỉ nhận xét/duyệt ca cần thiết.
Mỗi đợt có nguồn, cấu hình, kiểm tra và đầu ra mới. Khi thiếu dữ liệu, giải thích bằng số người/sự kiện/mốc còn thiếu; không chạy thử vô nghĩa rồi gọi thành công. Chỉ mở rộng học khi phép so cùng điều kiện trả lời được câu hỏi. Cuối mỗi nhiệm vụ báo bằng tiếng Việt dễ hiểu việc đã xong, kết quả, hạn chế và điều kiện đi tiếp.
''')
    (OUT/'templates').mkdir()
    csvwrite('templates/generation_ledger.csv',[dict(attempt_id='',request_id='',source_family_id='',derived_from_real_subject_id='',parent_clip_id='',reference_id='',provider='',model_version='',prompt_file='',prompt_sha256='',requested_duration_s='',actual_duration_s='',actual_width='',actual_height='',actual_fps='',frame_time_source='',file_path='',file_sha256='',retry_of='',cost_actual='',currency='',usage_rights_source='',generation_status='',notes='')])
    csvwrite('templates/clip_review.csv',[dict(clip_id='',reviewer_id='',review_time='',source_kind='',requested_action='',observed_action='',eye_state_left='',eye_state_right='',pair_eye_state='',mouth_action='',head_motion='',visibility='',native_quality='',model_crop_quality='',start_s_proposed='',end_s_proposed='',start_s_accepted='',end_s_accepted='',boundary_uncertainty='',onset_unobserved='',offset_unobserved='',label_origin='',self_reported_KSS='',review_status='not_reviewed',decision='',notes='')])
    write('SOURCES.md','''# Nguồn đối chiếu và giới hạn

Tra cứu ngày 10/11/2026. Phần mô tả dịch vụ có thể thay đổi, kiểm lại trước khi thực sự sinh. Kế hoạch và prompt là đề xuất của trợ lý, không là tuyên bố nhà cung cấp đã kiểm cho bài toán buồn ngủ.

- [Kết quả mắt 09/11](../../outputs/eye_detail_ab_20261109_run01/KET_QUA.md): nguồn số liệu A/B và giới hạn một người của nhãn mới.
- [Quyết định người dùng](../../outputs/assisted_review_20261108/user_review_20261109/KET_QUA_VA_GOC_QUAY.md): nguồn duyệt mắt và bác bỏ gật đầu.
- [Tóm tắt nghiên cứu trước](../../reports/19_tom_tat_ket_qua_va_huong_tiep_20261106.md): thử mắt/miệng và DMD.
- [Điều kiện DMD](../../outputs/dmd_continuation_20261106_run01/READINESS.md): chưa thay hồ sơ kiểm chất lượng bằng phán đoán AI.
- [Prompt H3 cũ](../../outputs/research_execution_20261105/preparation/H3_PROMPT_VA_DUYET.md): kế thừa tách prompt khỏi nhãn và kiểm vùng cắt; bộ mới mở rộng đầu/chất lượng cho mục tiêu hiện tại.
- [Flow — tạo video](https://support.google.com/flow/answer/16353334?hl=en): đầu vào văn bản/tham chiếu/khung và lựa chọn tính năng.
- [Veo — hướng dẫn prompt](https://deepmind.google/models/veo/prompt-guide/): chủ thể, hành động, khung, ánh sáng.
- [DROZY](https://www.drozy.ulg.ac.be/): KSS theo người/phiên và dấu thời gian nguồn; không có KSS thật mỗi 5 giây từ tệp này.
- [Nghiên cứu dữ liệu sinh](https://research.nvidia.com/publication/2018-04_training-deep-networks-synthetic-data-bridging-reality-gap-domain-randomization): bằng chứng ở phát hiện vật thể, không bảo đảm hiệu quả ở buồn ngủ.

`source_snapshot.json` giữ dấu băm tài liệu cục bộ đã tham chiếu, giúp nhận biết khi nguồn đổi.
''')
    render_html(prompts)
    manifest={p.relative_to(OUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file()}
    write('manifest.json',json.dumps(dict(date='2026-11-10',task_plans=10,scenario_count=40,variant_count=6,ready_prompts=len(prompts),first_batch=12,
        status='planning_only_no_training_no_generation',files=manifest),ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(OUT),plans=len(PLANS),scenarios=len(CASES),prompts=len(prompts),files=len(manifest)+1),ensure_ascii=False))

def render_html(prompts):
    from markdown_it import MarkdownIt
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    sections=[];nav=[]
    files=['00_DOC_TRUOC.md']+[f"{p['id']}_{p['slug']}.md" for p in PLANS]+['11_HOP_DONG_NHAN_VA_DANH_GIA.md','SOURCES.md','LO_THU_12_CAMERA_TRONG_XE.md','12_PHAM_VI_MAT_VA_GOC_NHIN.md']
    for i,name in enumerate(files):
        text=(OUT/name).read_text(encoding='utf-8')
        task_id=name[:2]
        if task_id in current_status():
            text=text.replace('Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.**', 'Ngày soạn ban đầu: 10/11/2026. '+status_intro(task_id))
        if task_id in TWO_STREAM_NOTES and TWO_STREAM_NOTES[task_id] not in text:
            text+='\n\n## Phép so hai luồng — cập nhật 12/11/2026\n\n'+TWO_STREAM_NOTES[task_id]+'\n'
        if '## PFLD tham khảo đã chạy ngày 13/11/2026' not in text:
            text+=pfld_update(task_id)
        if task_id=='00':
            text=text.replace('Mọi nhiệm vụ đang `planned_not_started`.', 'Trạng thái từng nhiệm vụ được cập nhật trong bảng tiến độ hiện tại bên dưới.')
            text=text.replace('**Bản soạn ngày 10/11/2026. Đã tạo tài liệu và prompt; chưa sinh video, chưa học mô hình mới, chưa thay ứng dụng hay nhãn.**','Bản soạn ban đầu 10/11/2026. Tiến độ hiện tại đọc từ TASK_STATUS.csv và chứng cứ bên dưới; các ghi chú chưa triển khai trong phần gốc chỉ mô tả thời điểm soạn.')
            text+='\n\n## Tiến độ hiện tại\n\n'+ '\n'.join(f"- {r['task_id']}: {r['status']}. {r['next_action']}" for r in current_status().values())
        body=md.render(text);title=html.escape(text.splitlines()[0].lstrip('# '))
        sections.append(f'<section id="doc{i}" class="doc" {"" if i==0 else "hidden"}>{body}</section>')
        nav.append(f'<button class="navitem" data-doc="doc{i}">{title}</button>')
    prompts=[r for r in prompts if r['scenario_id'] not in {'H06','H07','H08'}]
    options=''.join(f'<option value="{c[0]}">{c[0]} · {html.escape(c[2])}</option>' for c in CASES if c[0] not in {'H06','H07','H08'})
    variant_labels=['Nữ trưởng thành · Camera chính diện','Nam trung niên · Camera bên trái 25°','Nữ lớn tuổi, kính trong · Camera bên phải 25°','Nam trẻ, kính trong · Camera thấp hơn mắt 15°','Nữ trung niên · Camera cao hơn mắt 15°, sáng yếu','Nam lớn tuổi · Camera bên phải 45°']
    variants=''.join(f'<option value="{v[0]}">{v[0]} · {html.escape(label)}</option>' for v,label in zip(PROFILES,variant_labels))
    data=json.dumps(prompts,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kế hoạch cảnh báo sớm và prompt sinh video</title>
<style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;font:16px/1.65 system-ui,sans-serif;background:#eef3f5;color:#18323e}header{padding:24px 32px;background:#123f48;color:white}header h1{font-size:27px;margin:0}header p{margin:7px 0 0;color:#d7e8eb}.layout{display:grid;grid-template-columns:290px minmax(0,1fr);max-width:1500px;margin:auto;align-items:start}aside{position:sticky;top:0;max-height:100vh;overflow:auto;padding:18px}main{padding:22px;min-width:0}.navitem,button{cursor:pointer;font:inherit}.navitem{display:block;width:100%;text-align:left;padding:10px 12px;margin:5px 0;border:1px solid #c7d9df;border-radius:8px;background:white;color:#1f4652;font-size:14px}.navitem.active{background:#d2eae4;border-color:#237d70}.doc{background:white;padding:28px;border-radius:12px;overflow-wrap:anywhere}.doc h1{font-size:25px;line-height:1.3}.doc h2{font-size:21px;margin-top:28px}.doc table{display:block;max-width:100%;overflow:auto;border-collapse:collapse}th,td{padding:10px;border:1px solid #dbe5e8;text-align:left;vertical-align:top}th{background:#e8f2f3}th:first-child,td:first-child{min-width:60px}a{color:#066b67}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f6;padding:16px;border-radius:7px;font-size:14px}code{font-size:.9em}.notice{background:#fff2cf;border-left:4px solid #b78a20;padding:12px 16px;margin:15px 0}select,textarea{width:100%;font:inherit;padding:10px;border:1px solid #a9c1c8;border-radius:6px;background:white;color:#18323e}textarea{min-height:340px;font-size:14px;line-height:1.55}label{display:block;margin:12px 0 5px;font-weight:600}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.primary{background:#096f65;color:white;border:0;border-radius:7px;padding:10px 18px;margin:12px 8px 8px 0}.subtle{color:#55707b;font-size:14px}#copied{font-weight:bold;color:#096f65}[hidden]{display:none!important}@media(max-width:800px){.layout{display:block}aside{position:static;max-height:260px;padding:12px}main{padding:12px}.doc{padding:18px}.grid{grid-template-columns:1fr}header{padding:18px}.doc h1{font-size:23px}}</style>
<header><h1>Kế hoạch cảnh báo sớm từ camera</h1><p>10 nhiệm vụ riêng · 40 tình huống · 240 prompt sẵn để dán · Soạn ngày 10/11/2026</p></header>
<div class="layout"><aside><button class="navitem" data-doc="prompt">★ Chọn và sao chép prompt</button>NAV</aside><main>SECTIONS
<section id="prompt" class="doc" hidden><h1>Chọn một tình huống để sinh một clip</h1><p>Nếu clip trông như quay studio, dùng <a href="LO_THU_12_CAMERA_TRONG_XE.md">lô thử kiểu camera trong xe</a>. Bạn cũng có thể lấy <a href="LO_THU_12.md">12 prompt thử ban đầu</a> để đối chiếu. Kiểm nhãn và mốc từ clip nhận được.</p>
<div class="notice">Phạm vi 13/11 lấy mắt làm tín hiệu chính. Đổi góc dùng để kiểm mắt còn nhìn rõ; H06–H08 đã bỏ khỏi phần chọn sinh tiếp theo. Các cảnh sinh cần được duyệt theo nội dung thực thấy.</div>
<div class="grid"><div><label for="scenario">Tình huống</label><select id="scenario">OPTIONS</select></div><div><label for="variant">Cấu hình nhân vật và camera</label><select id="variant">VARIANTS</select></div></div>
<p id="requestInfo" class="subtle"></p><p id="reviewNote"></p><label for="promptText">Dán toàn bộ đoạn này vào Flow/Veo hoặc công cụ sinh video</label><textarea id="promptText" readonly></textarea><button id="copy" class="primary">Sao chép prompt</button><span id="copied" role="status"></span>
<p><a id="download" download>Tải prompt .txt</a> · <a href="PROMPT_SINH_VIDEO.md">Hướng dẫn và 40 prompt V01</a> · <a href="PROMPT_TONG_HOP_CHO_AI.txt">Prompt tổng hợp giao AI</a> · <a href="GENERATION_QUEUE_240.csv">Hàng đợi 240 yêu cầu</a></p>
<p>Ảnh tham chiếu cùng nhân vật và mọi lần sinh lại cần giữ chung nhóm dữ liệu. Trước khi dùng cho học, kiểm cả video gốc và vùng mắt/miệng đưa vào mô hình. Tình huống che/mờ có thể chỉ phù hợp học nhận biết mất quan sát.</p></section></main></div>
<script id="prompt-data" type="application/json">DATA</script><script>
const rows=JSON.parse(document.getElementById('prompt-data').textContent);function show(id){for(const s of document.querySelectorAll('.doc'))s.hidden=s.id!==id;for(const b of document.querySelectorAll('.navitem'))b.classList.toggle('active',b.dataset.doc===id)}
document.querySelectorAll('.navitem').forEach(b=>b.addEventListener('click',()=>{show(b.dataset.doc);if(innerWidth<800)document.querySelector('main').scrollIntoView();else window.scrollTo(0,0)}));
function selectPrompt(){const r=rows.find(x=>x.scenario_id===document.getElementById('scenario').value&&x.variant_id===document.getElementById('variant').value);document.getElementById('promptText').value=r.prompt;document.getElementById('requestInfo').textContent=r.request_id+' · Nhóm nguồn: '+r.source_family_id+' · Chưa sinh / chưa duyệt';document.getElementById('reviewNote').textContent='Cần kiểm: '+r.review_note;document.getElementById('download').href=r.prompt_file;document.getElementById('copied').textContent=''}
document.getElementById('scenario').addEventListener('change',selectPrompt);document.getElementById('variant').addEventListener('change',selectPrompt);
document.getElementById('copy').addEventListener('click',async()=>{const t=document.getElementById('promptText');try{await navigator.clipboard.writeText(t.value);document.getElementById('copied').textContent='Đã sao chép'}catch(e){t.focus();t.select();const ok=document.execCommand('copy');document.getElementById('copied').textContent=ok?'Đã sao chép':'Đã chọn văn bản — nhấn Ctrl+C'}});
const docLinks=MAP;document.querySelectorAll('.doc a').forEach(a=>{const dest=docLinks[a.getAttribute('href')];if(dest)a.addEventListener('click',e=>{e.preventDefault();show(dest);window.scrollTo(0,0)})});selectPrompt();show('doc0');
</script></html>'''
    page=page.replace('NAV',''.join(nav)).replace('SECTIONS',''.join(sections)).replace('OPTIONS',options).replace('VARIANTS',variants).replace('DATA',data).replace('MAP',json.dumps({name:f'doc{i}' for i,name in enumerate(files)}))
    page=page.replace('10 nhiệm vụ riêng · 40 tình huống · 240 prompt sẵn để dán · Soạn ngày 10/11/2026',
        f"10 nhiệm vụ riêng · {len({r['scenario_id'] for r in prompts})} tình huống đang giữ · {len(prompts)} prompt · Phạm vi 13/11/2026")
    updated=datetime.now(timezone(timedelta(hours=7))).strftime('%d/%m/%Y %H:%M UTC+7')
    page=page.replace('<header>', '<header><p>Cập nhật '+updated+' · Trạng thái từ TASK_STATUS.csv; giữ nguyên prompt và liên kết.</p>',1)
    write('XEM_KE_HOACH.html',page)

if __name__=='__main__':
    if '--render-only' in sys.argv:
        with (OUT/'GENERATION_QUEUE_240.csv').open(encoding='utf-8-sig',newline='') as f:
            render_html(list(csv.DictReader(f)))
    else:
        main()
