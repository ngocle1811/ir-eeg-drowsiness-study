"""Assemble executed pre-label preparation; never collect labels or fit models."""
from pathlib import Path
import hashlib
import html
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text('utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', 'utf-8')


def main():
    ui = read(HERE/'review_ui_checks.json')
    timeline = read(HERE/'sol_camera/TIMELINE_CHECKS.json')
    label_checks = read(HERE/'sol_event/validation_checks.json')
    package = read(HERE/'sol_event/validation_package_audit.json')
    models = read(HERE/'sol_models/models/model_registry.json')
    equations = read(HERE/'model_equivalence_review.json')
    for name, report in [('UI', ui), ('timeline', timeline), ('labels', label_checks)]:
        if report.get('status', report.get('trang_thai')) not in ('pass', 'passed'):
            raise ValueError(name+' verification has not passed')
    for path, expected in ui['source_sha256'].items():
        if sha(Path(path)) != expected:
            raise ValueError('UI dependency changed after verification: '+path)
    if package.get('trang_thai') != 'passed':
        raise ValueError('Real annotation package verification has not passed')
    for report in (label_checks, package):
        for name, expected in report['SHA256_ma'].items():
            if sha(ROOT/'ir_eeg_poc/tools/event_label_audit'/name) != expected:
                raise ValueError('Annotation audit changed after verification: '+name)
    if sha(ROOT/'ir_eeg_poc/tools/webcam_timeline/adapter.py') != timeline['adapter_sha256']:
        raise ValueError('Timeline changed after its verification')
    if sha(HERE/'sol_models/models/model_registry.json') != equations['model_registry_sha256']:
        raise ValueError('Models changed after equation comparison')
    for entry in models['models']:
        if sha(HERE/'sol_models/models'/entry['file']) != entry['sha256']:
            raise ValueError('Changed frozen model '+entry['file'])
    for name in ['execution_status.json', 'delivery_manifest.json', 'KE_HOACH_VA_HUONG_DAN.html', 'ASTRA_PLAN.txt']:
        original = HERE/name
        backup = original.with_name(original.stem+'_before_prelabel'+original.suffix)
        if not backup.exists():
            shutil.copyfile(original, backup)

    progress = dict(
        date='2026-12-07', timezone='Asia/Bangkok', status='prelabel_preparation_executed',
        human_labels_created=0, human_sessions_collected=0, independent_people_evaluated=0,
        camera_opened=False, new_accuracy_results=False,
        checks=dict(review_ui=ui, timeline=timeline, annotation_audit=label_checks),
        new_synthetic_check_count=ui['check_count']+timeline['check_count']+label_checks['so_test'],
        models=dict(exported=len(models['models']), distinct_equations=equations['distinct_prediction_equations'],
                    student_fits=models['fit_checks']['student_fits'],
                    teacher_objects=models['fit_checks']['teacher_objects'],
                    single_fixed_recipe=True, parameter_search=False, independent_people_evaluated=0),
        package_audit=package,
        pending=['Human annotation A, independent annotation B, then adjudication',
                 'Webcam technical/practice/PVT sessions on 2026-12-08',
                 'Physical timing and image quality check before feature or performance claims'])
    save(HERE/'prelabel_delivery.json', progress)
    state = read(HERE/'execution_status_before_prelabel.json')
    state.update(status='prelabel_tools_and_fixed_recipe_exports_ready_waiting_human_data',
                 training_runs_this_stage=1,
                 deployment_fit_counts=dict(student_fits=models['fit_checks']['student_fits'],
                                            teacher_objects=models['fit_checks']['teacher_objects']),
                 parameter_search_this_stage=False, prelabel_delivery='prelabel_delivery.json')
    state['branches'].update(
        KSS='Cached audit and eight fixed-recipe deployment exports completed; five unique equations; no new accuracy',
        event='Blind review UI, immutable imports, source-time conversion and rater comparison prepared; human labels pending',
        camera='Capture and source-time adapter verified with synthetic inputs; physical pilot pending')
    state['conclusions']['event'] = 'No confirmed independent onset labels or negative hours; no new event EEG training.'
    state['next_action'] = 'On 2026-12-08: review via MO_CHAM_SU_KIEN.cmd and record separate technical/practice/PVT sessions.'
    save(HERE/'execution_status.json', state)

    report = f"""ĐÃ LÀM TRƯỚC KHI CÓ NHÃN — ASTRA TỔNG HỢP 3 SOL
07/12/2026 · Ngày bạn dự kiến duyệt và quay: 08/12/2026

NGÀY MAI BẠN CHỈ CẦN LÀM
1. Nhấp đúp D:/test_cam/MO_CHAM_SU_KIEN.cmd, chọn A nếu bạn là người chấm thứ nhất.
   Điền mã, ví dụ NGOC_A. Xem video, lấy mốc bắt đầu/kết thúc, thêm hành vi và bấm Lưu.
   Có 33 đoạn, tổng thời lượng phát khoảng 28 phút 29 giây mỗi người; chấm sẽ lâu hơn vì cần xem lại.
   Không rõ thì đánh dấu không rõ. Không cần chấm hết một lần; có thể đóng rồi mở lại tiếp.
   “Xuất phiếu đã lưu” tạo tệp để bàn giao; lịch sử được giữ ở outputs/blind_event_review_20261207.
   Người chấm thứ hai dùng B và tự chấm riêng. Bạn làm cả A và B vẫn chỉ là một người chấm.
2. Nếu quay webcam, dùng D:/test_cam/MO_QUAY_WEBCAM_PVT.cmd.
   Kiểm camera 2 phút → tập bấm 1 phút → bài chính 10 phút. Giữ cả thư mục phiên.
   Chi tiết vẫn ở QUAY_NGAY_MAI.txt. Buổi tự quay của bạn dùng kiểm cách thu và cách đọc ảnh.

NHỮNG GÌ ĐÃ THỰC HIỆN
• Sol A: bộ kiểm phiếu, lưu bản nhập không ghi đè, ghép giây trình phát về giây video nguồn,
  đối chiếu hai người và liệt kê chỗ cần thống nhất. Không tự chọn ai đúng.
• Astra: giao diện xem/chấm/lưu/xuất riêng từng người, không hiện nhãn cũ hoặc dự đoán.
  {ui['check_count']} kiểm tra phần mềm đạt bằng video giả lập trên Chrome, không dùng nhãn người thật.
• Sol C: bộ ghép thời gian webcam đạt {timeline['check_count']} kiểm tra giả lập.
  Dùng giờ ghi thật của từng khung; chỗ thiếu video hoặc chưa quan sát tương lai giữ là chưa biết.
• Sol B: xuất 8 bản mô hình từ 36 phiên DROZY cũ của 14 người, cùng một công thức đã khóa.
  Mỗi bản trò khớp một lần; không quét lại nhiều tham số để chọn kết quả đẹp.
  Tệp xuất cho đúng đầu ra như mô hình gốc trên 86 đầu vào mỗi bản.
• Chưa bật camera, chưa tạo nhãn người thật, chưa có kết quả độ đúng mới hoặc người mới được chấm.

PHÁT HIỆN ĐÁNG DÙNG CHO HƯỚNG TIẾP
EEG là điện não đồ; PVT là bài đo phản ứng khi thấy tín hiệu; EOG là điện nhãn đồ, đo điện liên quan đến mắt.
KSS là điểm buồn ngủ 1–9 do người tham gia tự báo.
Tám bản xuất chỉ có năm công thức dự đoán khác nhau:
  — Nhãn gốc, làm mềm nhãn và thầy camera: ba bản khác nhau.
  — Thầy camera+EEG, camera+EEG+PVT và camera+EEG bị xáo thời gian: trùng đầu ra.
  — Thầy camera+PVT và camera+EOG: trùng đầu ra.
Đây là so toàn bộ hệ số và cách đổi thang, không chỉ trùng vài quyết định trên dữ liệu.

Ở đối chứng xáo EEG, 645 cửa sổ đã đổi dữ liệu nhưng cả 144 nhóm học vẫn giữ nhãn.
Mã cũ lấy gợi ý KSS của thầy, chỉnh về mức KSS của phiên, làm tròn rồi chia thành hai lớp.
Ví dụ minh họa: gợi ý 5,2 và 5,4 đều thành 5, nên trò nhận cùng hướng dẫn.
Bước này có thể làm mất khác biệt nhỏ của thầy. Chưa lưu điểm thầy trước làm tròn nên chưa xác định
bao nhiêu do mất thông tin ở bước chia lớp, bao nhiêu do thầy vốn cho gợi ý yếu.
Xáo trong phiên vẫn giữ phân bố EEG của phiên; phép này chưa xóa hết quan hệ EEG–KSS.
Vì vậy chưa thể kết luận EEG vô ích, hoặc EEG nhiễu là nguyên nhân duy nhất.

GIỮ RIÊNG HAI CÂU HỎI
Bộ tám bản vừa xuất phục vụ so KSS cho cả phiên theo cách cũ, có đặc trưng chuyển động đầu.
K4 nghĩa là gom bốn cửa sổ vào một nhóm học, không phải luôn chia video thành bốn đoạn.
Bộ này không thay mốc F_MEAN bỏ tín hiệu đầu đang dùng cho câu hỏi PVT tương lai.
Các điểm 86,875% trước đây thuộc quy trình lịch sử; không gán chúng cho bản xuất chung tham số hôm nay.
Đạt kiểm phần mềm chưa chứng minh webcam và OV5647 NoIR cho ảnh tương đương.

SAU KHI BẠN DUYỆT
Phiếu A + phiếu B → kiểm mốc/đổi đồng hồ → giải quyết bất đồng → khóa nhãn → mới đo các phương án.
Nếu mốc rõ và có sự kiện ở nhiều người: kiểm EEG/EOG quanh cùng sự kiện trên dữ liệu sẵn có,
rồi khóa phép so thầy với không thầy và đối chứng. Mốc nhắm hai mắt ≥1 giây và báo trước 10 giây
là câu hỏi hành vi đã định; không gọi đó là đã xác nhận ngủ hay thời điểm bắt đầu ngủ.
Nếu ít sự kiện, mốc chưa rõ hoặc tập trung ở một người: bổ sung đúng phần thiếu, giữ unknown;
chưa mở thêm lưới học hoặc tuyên bố hiệu quả cảnh báo sớm.

Ở nhánh KSS, ưu tiên phép thử tiếp giữ điểm hướng dẫn liên tục của thầy thay vì làm tròn quá sớm.
Đó mới là hướng đề xuất, chưa huấn luyện hoặc có kết quả. Cần giữ cùng trò, dữ liệu và cách tách người;
đối chiếu cả không thầy, làm mềm nhãn, thầy camera và EEG/EOG. Nhánh EEG+PVT phải được so với PVT.
Các bản trùng hệ số chỉ cần tính một lần khi dự đoán và gán lại đúng tên; không coi là các bằng chứng độc lập.
Ưu tiên trước mắt vẫn là dữ liệu và nhãn dùng được, không thêm nhiều tên mô hình.
"""
    (HERE/'DA_LAM_TRUOC_KHI_CO_NHAN.txt').write_text(report, 'utf-8')
    plan = (HERE/'ASTRA_PLAN_before_prelabel.txt').read_text('utf-8')
    plan = plan.replace('Cặp thầy EEG và các đối chứng cùng cấu hình chưa đủ tệp xuất cuối trong gói này. Chưa gọi tên mô hình khác để thay thế.',
                        'Cập nhật 07/12: đã có tám bản xuất KSS cùng cấu hình, năm công thức đầu ra khác nhau. Xem DA_LAM_TRUOC_KHI_CO_NHAN.txt; chưa có độ đúng mới.')
    plan = plan.replace('Không học lại hay chọn cấu hình mới.', 'Lượt kiểm ban đầu không học lại. Cập nhật sau đó xuất một lô mô hình với công thức cố định, không tìm tham số mới.')
    (HERE/'ASTRA_PLAN.txt').write_text('CẬP NHẬT: xem DA_LAM_TRUOC_KHI_CO_NHAN.txt trước; các đoạn dưới mô tả kế hoạch và bằng chứng trước lượt chuẩn bị mới.\n\n'+plan, 'utf-8')
    page = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Đã chuẩn bị trước khi có nhãn · 07/12/2026</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f7;color:#172e3d;font:17px/1.65 system-ui,Segoe UI,sans-serif}
main{max-width:1040px;margin:auto;padding:40px 24px 80px}h1{font-size:36px;line-height:1.2}h2{font-size:24px}
.tag{color:#166b68;font-weight:750;font-size:13px;letter-spacing:.06em}.card{padding:24px;border:1px solid #d3e1e5;background:white;border-radius:14px;margin:20px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid .card{margin:0}a{color:#086f8a}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:16px/1.65 system-ui}
.note{background:#e8f4ee;border-left:4px solid #237762;padding:15px}.small{font-size:14px;color:#516774}table{width:100%;border-collapse:collapse}th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #e1eaed}summary{font-weight:700;cursor:pointer}
@media(max-width:720px){.grid{grid-template-columns:1fr}h1{font-size:29px}main{padding:20px 14px}}
</style><main><div class="tag">ASTRA TỔNG HỢP · 3 SOL THỰC HIỆN</div>
<h1>Phần chưa cần nhãn đã làm xong.</h1>
<p>Đã chuẩn bị công cụ chấm video, bộ ghép thời gian webcam và tám bản mô hình đối chứng.
Ngày 08/12 bạn duyệt nhãn và tự quay để kiểm cách thu. Chưa có điểm độ chính xác mới.</p>
<div class="grid"><section class="card"><h2>Chấm 33 đoạn video</h2>
<p>Nhấp đúp <b>D:/test_cam/MO_CHAM_SU_KIEN.cmd</b>. Chọn A, điền mã và làm theo giao diện.
Có thể lưu rồi tiếp tục vào lần sau.</p><p class="small">Tổng video khoảng 28 phút 29 giây mỗi người. Chấm cần thêm thời gian xem lại.
Người thứ hai chấm B riêng; bạn chấm hai lượt vẫn chỉ là một người.</p></section>
<section class="card"><h2>Thử quay webcam</h2><p>Nhấp đúp <b>D:/test_cam/MO_QUAY_WEBCAM_PVT.cmd</b>.</p>
<p>Kiểm camera 2 phút → tập bấm 1 phút → bài chính 10 phút.</p><p><a href="QUAY_NGAY_MAI.txt">Xem kịch bản quay</a>.</p></section></div>
<section class="card"><h2>Một phát hiện giúp chọn hướng tiếp</h2>
<p><b>8 tệp mô hình chỉ có 5 công thức dự đoán khác nhau.</b> Trong bản xuất này, thầy camera+EEG,
camera+EEG+PVT và camera+EEG bị xáo thời gian tạo cùng mô hình trò.</p>
<p>EEG là điện não đồ; PVT là bài đo phản ứng. Cách học cũ làm tròn gợi ý của thầy trước khi giao cho trò,
nên khác biệt nhỏ có thể bị mất. Chẳng hạn 5,2 và 5,4 đều được làm tròn thành 5.</p>
<div class="note">Hướng cần kiểm: giữ thông tin liên tục từ thầy và dùng mốc hành vi đáng tin.
Chưa đủ bằng chứng quy toàn bộ hạn chế cho EEG bị nhiễu.</div>
<p class="small">Bộ tám bản là bài KSS (mức buồn ngủ tự báo) cả phiên theo cách cũ, có đặc trưng đầu.
Mốc F_MEAN bỏ tín hiệu đầu cho bài phản ứng tương lai được giữ riêng.</p></section>
<section class="card"><h2>Đã kiểm được gì?</h2><table><tr><th>Phần</th><th>Bằng chứng</th></tr>
<tr><td>Giao diện chấm</td><td>UI_COUNT kiểm tra giả lập đạt; xem, ghi mốc, lưu lại và xuất phiếu trên Chrome.</td></tr>
<tr><td>Ghép thời gian webcam</td><td>TIME_COUNT kiểm tra giả lập đạt; thiếu tương lai thì chưa có đáp án.</td></tr>
<tr><td>Nhập và so hai phiếu</td><td><a href="sol_event/validation_checks.json">Kiểm tra định dạng, mốc và vùng không rõ</a>. Không tự tạo đồng thuận.</td></tr>
<tr><td>Bản mô hình</td><td>8 bản, mỗi bản khớp mô hình trước khi lưu trên 86 đầu vào. Không phải đo độ đúng.</td></tr></table>
<p class="small">Chưa bật camera, thu người thật, tạo nhãn thật hoặc đánh giá người mới trong lượt này.</p></section>
<section class="card"><details><summary>Báo cáo dễ hiểu và bước tiếp theo</summary><pre>REPORT</pre></details></section>
<section class="card"><h2>Hồ sơ và kế hoạch chi tiết</h2><p>
<a href="ASTRA_PLAN.txt">Kế hoạch tổng</a> · <a href="sol_models/DOC_TRUOC.txt">Tám mô hình</a> ·
<a href="sol_event/validation_HUONG_DAN.txt">Nhận và đối chiếu phiếu</a> ·
<a href="sol_camera/TIMELINE_HUONG_DAN.txt">Bộ ghép thời gian</a> ·
<a href="sol_camera/CAMERA_TRANSFER.txt">Webcam và OV5647 NoIR</a></p></section></main></html>"""
    page = page.replace('UI_COUNT', str(ui['check_count'])).replace('TIME_COUNT', str(timeline['check_count']))
    page = page.replace('REPORT', html.escape(report))
    (HERE/'KE_HOACH_VA_HUONG_DAN.html').write_text(page, 'utf-8')
    files = [ROOT/'MO_CHAM_SU_KIEN.cmd', ROOT/'MO_QUAY_WEBCAM_PVT.cmd']
    for name in ('blind_event_review','event_label_audit','webcam_timeline','webcam_pvt_capture'):
        files += [p for p in (ROOT/'ir_eeg_poc/tools'/name).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.html','.css','.js')]
    files += [p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py','.json','.txt','.html')
              and p.name not in ('delivery_manifest.json', 'delivery_manifest_before_prelabel.json')
              and '_before_prelabel' not in p.name and '.staging-' not in str(p)]
    files = sorted(set(files))
    save(HERE/'delivery_manifest.json', dict(status='prelabel_preparation_executed_human_data_pending',
        files=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in files]))
    print(json.dumps(dict(files=len(files), ui_checks=ui['check_count'], timeline_checks=timeline['check_count'],
                         models=len(models['models']), unique_equations=len(equations['groups_with_identical_prediction_equations']),
                         human_labels=0), ensure_ascii=False))


if __name__=='__main__':
    main()
