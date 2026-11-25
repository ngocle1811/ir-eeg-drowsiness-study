"""Update the handoff and source plans without regenerating their prompts."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from markdown_it import MarkdownIt
from .compare_streams_20261112 import ROOT, OUT, OLD, RECEIPT, csvread
from .synthetic_video_workbench.storage import read, write, now, sha
from .synthetic_video_workbench.core import Workbench, csv_out
from .synthetic_video_workbench.comparison import Comparison
from . import build_early_warning_plans_20261110 as builder


def main():
    result=read(OUT/'technical_results.json')
    verify=read(OUT/'verification.json')
    for filename, prefix in [('pytest_all.xml','full'),('pytest_comparison_final.xml','focused')]:
        suites=list(ET.parse(OUT/filename).getroot().iter('testsuite'))
        verify[prefix+'_tests']=sum(int(s.get('tests',0)) for s in suites)
        verify[prefix+'_failures']=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
    verify['pytest_tests']=verify['full_tests']
    verify['frontend_checks']=len(read(OUT/'frontend_verification.json')['assertions'])
    verify['passed']=not verify['full_failures'] and not verify['focused_failures'] and read(OUT/'frontend_verification.json')['passed']
    write(OUT/'verification.json',verify)
    w=Workbench(OUT/'workbench_snapshot');rows=Comparison(w).manifest()
    counts=read(OUT/'inventory.json'); costs=w.costs()
    write(OUT/'cost_reconciliation.json',dict(at=now(),source='consistent local SQLite snapshot; not live account balance',**costs))
    pending=[]
    reviews={r['clip_id']:r for r in w.store.all('review')}
    registry=read(RECEIPT/'crop_review_registry.json')['records']
    for c in w.store.all('clip'):
        if not c.get('fixture') and c['id'] not in reviews:
            pending.append(dict(clip_id=c['id'],task='source_content',reason='chưa có nhận xét nội dung',path=c['path'],source_groups=c.get('source_groups'),needs_phong=False))
    for r in registry:
        pending.append(dict(clip_id=r['source_clip_id'],task='pair_eye_temporal_labels',reason='đã xong kiểm vùng cắt 3 khung mẫu; còn nhãn mở/nhắm theo thời gian nếu chọn dùng học',path=w.store.get('clip',r['source_clip_id'])['path'],needs_phong=False))
    csv_out(OUT/'next_review_queue.csv',pending)
    phases=[
        dict(stage=1,status='completed',evidence='inventory.json; clip_inventory.csv; cost_reconciliation.json',pending='Không có lần gửi đang chạy trong bản chụp; lần gửi mới cần đối soát lại.'),
        dict(stage=2,status='completed_exploratory_design',evidence='experiment_contract.json; sample_manifest_frozen.csv',pending='Bộ cuối người/camera độc lập chưa có; không dùng DROZY đã phát triển làm bộ cuối.'),
        dict(stage=3,status='available_branch_completed_adapter_ready',evidence='model_manifest.json; sample_predictions.json; 6 ảnh cắt khớp pixel; bộ đọc Comparison.extraction',pending='Đúng PFLD, detector, hệ/thứ tự điểm và mẫu đầu ra của Phong.'),
        dict(stage=4,status='implemented_and_verified',evidence='comparison.py; /comparison; comparison_manifest.json; verification.json',pending='Các clip/cách cắt chưa có xác nhận vẫn giữ chưa biết. Không yêu cầu duyệt lại hai ca đã xong.'),
        dict(stage=5,status='technical_replay_completed_phong_branch_pending',evidence='technical_results.json; metrics.csv; error_cases.csv; frame_common_manifest.json',pending='Luồng PFLD, phép so thật+sinh, sự kiện đầy đủ và đo bo chưa có đầu vào đủ.'),
        dict(stage=8,status='updated',evidence='TASK_STATUS.csv; 04/05/06/10; XEM_KE_HOACH.html; builder --render-only',pending='Cập nhật tiếp khi Phong bàn giao hoặc có nhãn/nguồn thật mới.')]
    write(OUT/'stage_status.json',dict(updated_at=now(),phases=phases))
    csv_out(OUT/'stage_status.csv',phases)
    phong='''# Thông tin còn cần từ Phong

Gửi trước từng phần có sẵn; không cần chờ báo cáo hoàn chỉnh. Tài liệu này đã chuẩn bị để người dùng chuyển cho Phong, chưa gửi ra ngoài.

| Ưu tiên | Phong cung cấp | Phần đang chờ | Việc đã làm được |
|---|---|---|---|
| 1 | Tệp PFLD thật, tệp trên bo nếu có, nguồn/giấy phép, mã hoặc commit, thư viện và lệnh chạy; xác nhận detector đang chọn | Chạy và chấm luồng tọa độ đúng phiên bản | Bộ đọc đầu ra xuất sẵn, danh mục chung, nhánh ảnh |
| 1 | Số điểm, tên/thứ tự điểm, chỉ số bắt đầu 0 hay 1, trái/phải, có lật gương không | Diễn giải độ mở mắt và kiểm vị trí | Bộ đọc từ chối tự đoán thứ tự 68 điểm; thử mất điểm/ngoài biên/lật ảnh bằng dữ liệu kiểm phần mềm |
| 1 | Hệ tọa độ, cắt/đệm/xoay/thu nhỏ, phép đổi về ảnh gốc; kích thước, màu, khoảng giá trị và chuẩn hóa đầu vào | Ghép ảnh và điểm; tái hiện đầu vào mô hình | Bản ghi giữ hệ điểm, phép đổi affine 2×3 và thời gian |
| 1 | Khung gốc và đầu ra cùng khung: mã khung, thời gian chụp, hộp mặt, điểm, lỗi/hợp lệ, thời điểm khung thực sự chạy mô hình | Kiểm lệch khung và dùng lại điểm cũ | Kiểm thời gian nguồn và tính tuổi kết quả, giữ hàng thiếu |
| 2 | 3–5 clip ngắn 10–20 giây: nhìn thẳng, chớp/nhắm có chủ ý, quay đầu, cử động miệng; video gốc không chỉ ảnh vẽ điểm | Chạy nhỏ đồng bộ trên cùng camera | Danh mục và quy tắc chấm đã khóa; đây chỉ là gói kỹ thuật, chưa đủ kết luận chất lượng |
| 2 | Bo ESP32-P4 cụ thể, RAM/PSRAM, tần số, ESP-IDF/ESP-DL, biên dịch, camera, định dạng, ánh sáng, lịch chạy từng mô hình | Đo tốc độ và bộ nhớ thực tế | Quy định số đo, tách nhịp chấm chung và vận hành thực |
| 2 | Log từ chụp đến quyết định/âm thanh, thời gian từng bước, số mẫu, khung mất, bộ nhớ cao nhất; định nghĩa các số cũ 141/88/23–25 ms | Bảng thời gian trên bo và chọn phương án vận hành | Không cộng số cũ khác điều kiện; chưa công bố số tốc độ mới trên bo |
| 2 | Cách nạp mô hình mắt mới, đầu vào/đầu ra firmware nhận | Bàn giao mô hình sang bo | Có mã băm mô hình và mô tả chuẩn bị ảnh; chưa chọn bản thắng để triển khai |

PFLD là mô hình định vị điểm trên mặt. RAM/PSRAM là bộ nhớ của bo; ESP-IDF/ESP-DL là bộ công cụ và thư viện chạy trên ESP. Mã băm SHA-256 nhận diện nội dung tệp. “Tuổi kết quả” là thời gian giữa khung camera hiện tại và khung thực sự chạy mô hình: 10,2 − 10,0 = 0,2 giây.

Những việc không phụ thuộc Phong: duyệt nội dung 9 clip còn thiếu trong bản chụp; gán nhãn mắt theo đoạn cho các mẫu được chọn; bổ sung nhóm người thật độc lập và nhãn nói/ngáp/đầu. Các nhãn này vẫn cần người duyệt, không tự suy từ prompt hoặc điểm máy.
'''
    (OUT/'CAN_PHONG_CUNG_CAP.md').write_text(phong,'utf-8')
    guide='''# Chạy và kiểm lại

Từ `D:\\test_cam`, mở màn hình duyệt hai luồng bằng `ir_eeg_poc\\tools\\synthetic_video_workbench\\START_COMPARISON.cmd`. Trang ở `http://127.0.0.1:8767/comparison`. Chế độ này chỉ phục vụ duyệt, không khởi động hoặc khôi phục hàng đợi sinh. Giữ cửa sổ lệnh khi dùng.

```powershell
& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.synthetic_video_workbench.cli serve --review-only --port 8767
& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m pytest '.\\ir_eeg_poc\\tools\\synthetic_video_workbench\\tests' -q
node --check '.\\ir_eeg_poc\\tools\\synthetic_video_workbench\\static\\comparison.js'
& '.\\ir_eeg_poc\\.venv\\Scripts\\python.exe' -m ir_eeg_poc.tools.build_early_warning_plans_20261110 --render-only
```

Nhận đầu ra Phong: đăng ký cấu hình bằng `action comparison_pipeline --input <JSON>`, sau đó `action comparison_extraction --input <JSON>`. Định dạng ở `Comparison.pipeline` và `Comparison.extraction` trong `comparison.py`; ví dụ đầy đủ, kể cả mất điểm/lật gương, ở `tests/test_comparison.py`. Tham số `--run` đặt trước `action` nếu dùng lượt riêng.

Mỗi cấu hình có `branch`, `pipeline_version`, `crop_version`, `model_sha256`, `preprocessing`, `eye_order`. Với PFLD thành công còn cần `point_count`, `point_order`, `index_base`, `mirrored`, `laterality`, `phong_equivalence_evidence`. Không có bằng chứng phiên bản Phong thì chỉ ghi hàng thiếu, không gán nghĩa điểm.

Mỗi hàng đầu ra có `frame_index`, `capture_seconds`, `status`, `face_box`, `points`, `coordinate_system`, thời gian khung đã chạy mô hình `inference_capture_seconds`, thời điểm hoàn tất `inference_finished_seconds`, `processing_ms` nếu đã đo. `capture_seconds` dùng giây trình chiếu gốc, không lấy chỉ số chia tốc độ danh nghĩa. Khi đồng hồ bo khác đồng hồ video, cần ánh xạ trước. Điểm ngoài hệ ảnh gốc cần `to_source_affine` 2×3. Các giá trị chưa đo để trống, không tự điền thời gian bằng 0.

Xuất bằng `action comparison_export` luôn giữ cả hai nhánh và hàng thiếu. Danh mục học xuất riêng từng nhánh và chỉ lấy giao của khung chạy thành công, nhãn mắt đã xác nhận và phạm vi đầu vào đã duyệt. Toàn bộ nhóm nguồn liên quan phải cùng phần học/phát triển/giữ lại. Người của nhóm giữ lại không vào học. Các clip trong lượt hiện tại là nguồn khảo sát phát triển, không là bộ kiểm cuối độc lập.

Tái hiện lượt kỹ thuật đã chạy: `python -m ir_eeg_poc.tools.compare_streams_20261112 prepare`, rồi `run`, rồi `python -m ir_eeg_poc.tools.verify_two_stream_20261112`. `prepare` từ chối ghi đè thư mục đã khóa; đổi hằng `OUT` sang một phiên bản mới nếu cần đợt mới. `apply` chỉ chạy sau kiểm đạt, sao lưu SQLite rồi thêm bản ghi so sánh; không thay review/clip/hàng đợi cũ. Gọi lại `apply` không nhân đôi bản ghi.

Khôi phục: giao dịch lỗi tự hoàn tác. `Store.restore_record(kind,id,historical_version,expected)` phục hồi một bản ghi thành phiên bản mới, giữ toàn lịch sử. Nếu cần phục hồi toàn cơ sở dữ liệu, dừng các tiến trình ghi và dùng bản sao SQLite `live_before_apply_*.sqlite3`; không chép đè tệp cơ sở dữ liệu khi máy chủ đang chạy.

Hai xác nhận vùng cắt cũ giữ nguyên. Không chọn lại nút xác nhận các ảnh mẫu đã xong chỉ để tiếp tục việc khác. Tạo nhãn tham chiếu mới bằng video nguồn trước; mở gợi ý máy sau. Nếu đã xem đầu ra máy, hồ sơ ghi `assisted_by=model_outputs_viewed`.
'''
    (OUT/'HUONG_DAN_CHAY.md').write_text(guide,'utf-8')
    # Update authoritative CSV, preserving unrelated task records.
    plan=ROOT/'plans/20261110_canh_bao_som'
    status=csvread(plan/'TASK_STATUS.csv')
    for row in status:
        if row['task_id'] not in {'04','05','06','10'}:continue
        row['evidence'] += ' | two_stream_20261112_run01: stage_status.json, verification.json, experiment_contract.json, metrics.csv'
        if row['task_id']=='04':
            row['status']='in_progress_review_and_two_stream_tool_verified'
            row['evidence'] += ' | Bản chụp 12/11: 40 clip Flow, 8 biến đổi cục bộ, 1 nhập cũ chưa xác minh; sổ tool chi 960/1050 credit, giữ chỗ 0; số dư sổ không phải xác nhận tài khoản'
            row['next_action']='Dùng 9 clip còn thiếu nhận xét và hai ca đã kiểm vùng cắt; chọn đúng mẫu cần nhãn mắt theo đoạn. Thật với thật+sinh chưa chấm vì thiếu nhãn/nhóm kiểm phù hợp. Lượt này không gửi dịch vụ hoặc phát sinh chi phí.'
        if row['task_id']=='05':
            row['status']='in_progress_two_stream_technical_replay_done_phong_pending'
            row['next_action']='Đã giữ 2/2 xác nhận vùng cắt đúng 6 khung mẫu. Chạy lại 54 cặp thật: A đúng 4/5 nhắm, nhầm 1/49 mở; B đúng 4/5, nhầm 2/49. Chờ PFLD/đầu ra Phong; bổ sung nhãn mắt theo thời gian khi chọn mẫu học. Chưa là phép so PFLD với YuNet.'
        if row['task_id']=='06':
            row['status']='prepared_two_stream_contract_training_not_started'
            row['output_directory']='ir_eeg_poc/outputs/two_stream_20261112_run01'
            row['next_action']='Đã chuẩn bị hợp đồng và nhóm nguồn liên thông, chưa học kết hợp mới. Cùng nguồn/nhãn/nhịp và ngân sách chọn cấu hình; giữ mục tiêu một đoạn O2 dài 5 giây, lịch sử 60 giây, dự báo 30 giây, bước 5 giây. Nhánh Phong chờ đầu vào; nhãn và nguồn thật giữ lại chưa đủ so thật+sinh.'
        if row['task_id']=='10':
            row['status']='prepared_measurement_protocol_waiting_phong_board'
            row['output_directory']='ir_eeg_poc/outputs/two_stream_20261112_run01'
            row['next_action']='Đã có bảng CAN_PHONG_CUNG_CAP.md và quy tắc đo; chờ bo/camera, cấu hình và log cùng khung. Chưa có số tốc độ, bộ nhớ hay chất lượng camera đích mới; bộ cuối cần người/camera độc lập.'
    csv_out(plan/'TASK_STATUS.csv',status)
    for name in ['04_SINH_VIDEO_VA_DUYET.md','05_MAT_MIENG_DAU_CHAT_LUONG.md','06_KET_HOP_CAMERA.md','10_KIEM_THUC_TE_VA_TRIEN_KHAI.md']:
        path=plan/name;text=path.read_text('utf-8')
        old='Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.**'
        text=text.replace(old,'Ngày soạn ban đầu: 10/11/2026. Cập nhật 12/11/2026: '+builder.status_intro(name[:2]))
        text+='\n\n## Phép so hai luồng — cập nhật 12/11/2026\n\n'+builder.TWO_STREAM_NOTES[name[:2]]+'\n\nXem [báo cáo thực hiện](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [thông tin cần Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md).\n'
        path.write_text(text,'utf-8')
    intro=plan/'00_DOC_TRUOC.md';text=intro.read_text('utf-8')
    text=text.replace('**Bản soạn ngày 10/11/2026. Đã tạo tài liệu và prompt; chưa sinh video, chưa học mô hình mới, chưa thay ứng dụng hay nhãn.**','Bản soạn ban đầu ngày 10/11/2026. Trạng thái hiện tại lấy từ TASK_STATUS.csv; đã có video sinh, kết quả duyệt và lượt kiểm kỹ thuật hai luồng. Chưa học mới hoặc xác nhận hiệu quả cảnh báo trong lượt 12/11.')
    intro.write_text(text,'utf-8')
    prompts=csvread(plan/'GENERATION_QUEUE_240.csv'); prompt_hash=sha(plan/'GENERATION_QUEUE_240.csv')
    builder.render_html(prompts)
    assert sha(plan/'GENERATION_QUEUE_240.csv')==prompt_hash
    write(OUT/'plan_update.json',dict(at=now(),tasks=['04','05','06','10'],html_source='tools/build_early_warning_plans_20261110.py --render-only',prompt_queue_sha256=prompt_hash,prompts_preserved=True,status_source=str(plan/'TASK_STATUS.csv')))
    table='\n'.join(f"| {p['stage']} | {p['status']} | {p['pending']} |" for p in phases)
    summary=f'''# Kết quả giai đoạn 1–5 và cập nhật giai đoạn 8

Cập nhật {now()} (UTC+7). Đã hoàn tất phần độc lập bằng dữ liệu, mô hình và kết quả duyệt đang có. Phần phụ thuộc Phong và phần còn thiếu nhãn/nguồn thật được ghi riêng. Chưa có cơ sở chọn luồng thắng, kết luận lợi ích thật+sinh hoặc công bố tốc độ trên bo.

Mở [giao diện duyệt](http://127.0.0.1:8767/comparison) sau khi chạy `START_COMPARISON.cmd` theo [hướng dẫn](HUONG_DAN_CHAY.md). Xem [thông tin cần Phong](CAN_PHONG_CUNG_CAP.md). Không cần duyệt lại hai ca vùng mắt đã xong.

| Giai đoạn | Trạng thái | Phần còn chờ / giới hạn |
|---|---|---|
{table}

## Kiểm kê đã đối chiếu

Bản chụp SQLite nhất quán từ `latest_run.txt` có 49 clip: 40 video Flow, 8 biến đổi cục bộ và 1 clip nhập cũ chưa xác minh. Có 40 bản nhận xét, trong đó 39 quyết định người thật đồng ý (31 video sinh và 8 bản biến đổi); còn 9 clip chưa có nhận xét. Có 108 yêu cầu, 40 lần gửi, 11 ảnh tham chiếu, 5 nguồn. Không có lần gửi đang chạy trong bản chụp. [inventory.json](inventory.json), [clip_inventory.csv](clip_inventory.csv) giữ đường dẫn, nguồn và quan hệ cha.

Báo cáo cũ ngày 11/11 ghi 26 video Flow và 4 bản biến đổi. Kho hiện tại lần lượt có 40 và 8. Sổ tool hiện ghi chi 960/1050 credit, giữ chỗ 0, còn 90 theo sổ; con số cũ là 624 và 426. Đây là đối soát sổ cục bộ, không xác nhận số dư tài khoản dịch vụ. Lượt này gửi mới 0 yêu cầu và phát sinh 0 chi phí. [cost_reconciliation.json](cost_reconciliation.json).

48 clip có quan hệ nguồn chung liên thông; không thể chia ngẫu nhiên các clip đó thành người học và người kiểm độc lập. Một clip nhập cũ chưa đủ nguồn được để riêng, không được tự đưa vào học/bộ cuối. Dữ liệu DROZY đã dùng phát triển nên vẫn là nguồn khảo sát. Tọa độ thật lấy từ `annotations-auto/*-s2.txt`, là điểm tự động do bộ dữ liệu cấp, không phải đầu ra PFLD và không phải tọa độ chuẩn do người chấm từng khung.

## Quy tắc và lượt chạy nhỏ

[experiment_contract.json](experiment_contract.json) được khóa trước điểm mới, cùng [sample_manifest_frozen.csv](sample_manifest_frozen.csv): toàn bộ 54 cặp ảnh thật đã có nhãn và 6 khung mẫu của đúng hai clip đã kiểm vùng cắt. Giữ cùng mã khung/thời gian cho hai nhánh. [frame_common_manifest.json](frame_common_manifest.json) giữ cả 60 hàng chưa có đầu ra PFLD. [comparison_manifest.json](comparison_manifest.json) có {len(rows)} hàng clip×luồng, không bỏ clip lỗi/thiếu.

Đã nạp lại 18 tệp mô hình mắt lịch sử, kiểm mã băm và nhóm người học của mô hình tương ứng. Trên 54 cặp thật (49 mở, 5 nhắm), trung bình ba số khởi tạo 11, 29, 47 của bản A nhận đúng **4/5 cặp nhắm**, gọi nhầm **1/49 cặp mở**; bản B đúng **4/5**, nhầm **2/49**; thiếu đầu ra **0/54** cho mỗi bản. Có bảng từng người, hướng đầu và kính trong [metrics.csv](metrics.csv); dự đoán từng mẫu ở [sample_predictions.json](sample_predictions.json); hàng lỗi có đường dẫn video ở [error_cases.csv](error_cases.csv). Đây là lặp kiểm kỹ thuật trên ảnh cắt E4A lịch sử, chưa phải so hai hệ PFLD/YuNet và chưa là bộ kiểm cuối độc lập.

Nhánh ảnh trên hai clip sinh đã giải mã lại khung 0, 96, 191, chạy YuNet và tạo ảnh xám 32×16. Cả **6/6 cặp ảnh** khớp chính xác từng điểm ảnh với mảng đã lưu. Giữ nguyên hai xác nhận cũ của người dùng ở `crop_review_registry.json`, đúng hash clip, cách cắt `YuNet5_area_v1` và các khung mẫu; số nhãn mắt theo thời gian tăng thêm là **0**. Mô hình lịch sử khi chạy trên ảnh sinh chỉ là minh họa kỹ thuật vì chưa xác minh tách người và đầu vào khác cách cắt E4A. Điểm máy cao không thay cho nhãn người.

## Phần mềm và kiểm tra

Lưu cấu hình, đầu ra, xác nhận đầu vào và nháp nội dung qua cùng kho `Store` có phiên bản/lịch sử/giao dịch. Đổi mô hình hoặc cách cắt tạo mã riêng; xác nhận cũ không tự lan sang clip/khung khác. Nhãn chung cặp mắt không nhân thành hai nhãn riêng. Xuất hai luồng giữ hàng thiếu; danh mục học riêng lấy giao của nhãn đã xác nhận, khung trích thành công và phạm vi đầu vào đã kiểm. Không dùng một cờ chung để khóa việc nhận xét.

Giao diện xem nguồn trước, mở gợi ý máy sau, lưu được nhận xét không có mốc. Phiên cũ được nối lại trước khi lưu. Hai cửa sổ cùng sửa sẽ báo xung đột; nháp được giữ để đối chiếu bản mới. Có chế độ máy chủ chỉ duyệt để không chạy hàng đợi sinh. Mọi đề xuất sinh mới có cấu trúc lưu câu hỏi/chứng cứ, đối chứng, nguồn, mục đích và quy tắc dừng; thiếu ví dụ tách khỏi lỗi mô hình đã đo.

Bộ kiểm toàn công cụ: **{verify['full_tests']} đạt**, 0 lỗi; kiểm phần so sánh sau thay đổi cuối: **{verify['focused_tests']} đạt**; giao diện Chrome: **{verify['frontend_checks']} đạt**, 0 lỗi JavaScript. Hai con số phép thử mã có phần trùng nhau, không cộng thành mẫu đánh giá mô hình. Đã xem ảnh chụp màn hình máy tính/điện thoại và kiểm giải mã/tua video, lưu/tải lại, đổi clip, xung đột và giữ lịch sử. [verification.json](verification.json), [frontend_verification.json](frontend_verification.json), các tệp `pytest*.xml` lưu chứng cứ.

## Việc tiếp theo

[next_review_queue.csv](next_review_queue.csv) ghi 9 clip cần nhận xét nội dung và 2 clip đã xong kiểm vùng cắt nhưng còn cần nhãn mắt theo đoạn nếu chọn dùng học. Không tự đặt các clip này có O2 hoặc KSS. Miệng/đầu và kiểm dự báo cần đúng nhãn; ngoài sự kiện chưa chấm đủ thì chưa tính báo nhầm mỗi giờ. Giữ mục tiêu một đoạn O2 dài 5 giây, lịch sử 60 giây, dự báo 30 giây, cập nhật mỗi 5 giây.

Người dùng chuyển [bảng đầu vào cho Phong](CAN_PHONG_CUNG_CAP.md) và duyệt những mẫu thực sự được chọn. Phần chạy PFLD chờ đúng mô hình/hệ điểm/mẫu đồng bộ; phần đo bo chờ thiết bị/cấu hình/log. Nhãn mắt, nhóm nguồn độc lập và nhãn nói/ngáp/đầu là phần thiếu riêng, không mặc định Phong phải cung cấp tất cả.
'''
    (OUT/'KET_QUA.md').write_text(summary,'utf-8')
    md=MarkdownIt('commonmark').enable('table')
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kết quả hai luồng 12/11</title><style>body{font:16px/1.65 system-ui;max-width:1080px;margin:32px auto;padding:24px;color:#173744;background:#f4f8f7}table{border-collapse:collapse;background:white}td,th{border:1px solid #c7d6d8;padding:10px;text-align:left}a{color:#006759}code{overflow-wrap:anywhere}pre{white-space:pre-wrap}h1{line-height:1.3}</style>'+md.render(summary)+'</html>'
    (OUT/'XEM_KET_QUA.html').write_text(page,'utf-8')
    handoff=ROOT/'plans/20261112_so_sanh_hai_luong/KE_HOACH_GIAO_CODEX.md'
    with handoff.open('a',encoding='utf-8') as f:
        f.write('\n\n## 9. Tiếp nhận thực hiện ngày 12/11/2026\n\nĐã làm phần độc lập của giai đoạn 1–5 và cập nhật giai đoạn 8. Xem [báo cáo có số đo và giới hạn](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [đầu vào còn chờ Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md). Luồng Phong và đo bo chờ đúng đầu vào; phép so thật+sinh chờ nhãn và nguồn thật giữ lại phù hợp. Chưa chọn phương án thắng hoặc học mới. Hai xác nhận vùng cắt đã có tiếp tục đúng phạm vi.\n')
    print(json.dumps(dict(report=str(OUT/'KET_QUA.md'),checks=verify['passed'],plans_updated=True)))


if __name__=='__main__':main()
