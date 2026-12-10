"""Assemble the human handoff from executed artifacts; no model fitting."""
from pathlib import Path
import hashlib
import html
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if (HERE/'prelabel_delivery.json').exists():
        from build_prelabel_handoff import main as build_updated_handoff
        build_updated_handoff()
        return
    checks = json.loads((HERE/'capture_checks_delivery.json').read_text('utf-8'))
    event = json.loads((HERE/'sol_event/bang_chung_kha_thi.json').read_text('utf-8'))
    state = dict(
        date='2026-12-07', planned_capture_date='2026-12-08', timezone='Asia/Bangkok',
        status='preparation_executed_awaiting_real_capture_and_independent_behavior_labels',
        participant_plan=dict(code='P001', role='technical_development', count=1,
                              target_camera='OV5647 NoIR', first_device='visible_light_webcam'),
        training_runs_this_stage=0, camera_opened_this_stage=False, human_sessions_this_stage=0,
        new_independent_predictions_this_stage=0, capture_checks=checks,
        branches=dict(
            camera='protocol + capture tool + synthetic verification completed; physical pilot pending',
            KSS='cached paired sensitivity analysis + model source audit completed; no new fit',
            event='source inventory + blind 33-clip package completed; human labels pending'),
        models_note='M1 existing export uses camera+PVT teacher, not EEG; do not claim EEG benefit from M1/M0',
        blinded_package=event['goi_cham'],
        next_action='User records camera_check120s, practice60s, pvt600s separately; keep full session folders.',
        gates=['Decode/count/coverage checks and human image review',
               'Actual software-to-physical timing and visible/NoIR transfer verification',
               'Frozen feature definition, model/controls, task label and analysis criteria',
               'Separate unseen people before any independent performance claim'],
        conclusions=dict(
            KSS='EEG advantage depends on one person in legacy comparison; fair no-teacher/EEG tie.',
            event='No independent onset labels or verified negative hours yet; do not start new EEG training.',
            hardware='RGB grayscale is not NIR; pair cameras when available before transfer claims.'))
    (HERE/'execution_status.json').write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    today = html.escape((HERE/'QUAY_NGAY_MAI.txt').read_text('utf-8'))
    plan = html.escape((HERE/'ASTRA_PLAN.txt').read_text('utf-8'))
    page = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quay webcam và kế hoạch EEG · 08/12/2026</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#17263b;font:17px/1.6 system-ui,Segoe UI,sans-serif}
main{max-width:1050px;margin:48px auto;padding:0 24px 64px}h1{font-size:38px;line-height:1.2;margin:12px 0}
.eyebrow{font-size:13px;letter-spacing:.1em;color:#467170;font-weight:700}.lead{font-size:21px;max-width:850px}
.card{background:white;border:1px solid #dbe4eb;border-radius:16px;padding:24px;margin:20px 0}
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.flow div{padding:18px;background:#eaf3f3;border-radius:12px}
.n{font-size:28px;color:#26716c;font-weight:750}.small{font-size:15px;color:#4f6074}
a{color:#126b88;text-underline-offset:3px}summary{font-weight:700;cursor:pointer;font-size:20px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:16px/1.65 system-ui,Segoe UI,sans-serif}
.flag{display:inline-block;background:#e2efdf;color:#2e6334;padding:5px 12px;border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:16px}td,th{padding:12px;text-align:left;border-bottom:1px solid #e3e9ef}
@media(max-width:700px){.flow{grid-template-columns:1fr}h1{font-size:29px}main{margin-top:20px}table{font-size:14px}td,th{padding:8px}}
</style><main>
<div class="eyebrow">ASTRA TỔNG HỢP · 3 SOL THỰC HIỆN SONG SONG</div>
<h1>Ngày mai: quay để kiểm cách ghi.<br>Sau đó: kiểm đúng người, đúng loại camera.</h1>
<p class="lead">Bộ thu và kịch bản đã chuẩn bị cho ngày <b>08/12/2026</b>. Bạn tự quay bằng webcam;
OV5647 NoIR là camera đích. Phiên này dùng để phát hiện lỗi kỹ thuật và chưa đo hiệu quả trên người mới.</p>
<span class="flag">Bộ thu: CHECK_COUNT kiểm tra giả lập đạt</span>
<div class="card"><h2>Bắt đầu từ đây</h2>
<p>Nhấp đúp <b>D:/test_cam/MO_QUAY_WEBCAM_PVT.cmd</b>, điền mã P001, đọc phần đồng ý và bấm Mở camera.</p>
<div class="flow">
<div><div class="n">02 phút</div><b>Kiểm camera</b><br>Nhìn rõ mắt, lông mày, miệng. Động tác nhắm/ngáp có chủ ý nằm riêng ở đây.</div>
<div><div class="n">01 phút</div><b>Tập bấm</b><br>Bấm SPACE khi thấy vòng tròn đỏ. Thả phím sau mỗi lần.</div>
<div><div class="n">10 phút</div><b>Bài chính</b><br>Ngồi tự nhiên; tự báo mức buồn ngủ trước và sau. Phút đầu vẫn làm bài bình thường.</div>
</div><p class="small">PVT là bài đo phản ứng khi thấy tín hiệu. KSS là mức buồn ngủ tự báo 1–9.
Không cần cố thức khuya. Esc dừng và lưu. Giữ nguyên cả thư mục video và nhật ký.</p></div>
<div class="card"><h2>Những gì đã làm song song</h2><table>
<tr><th>Hướng</th><th>Đã thực hiện</th><th>Điều kiện tiếp</th></tr>
<tr><td>Webcam → NoIR</td><td>Bộ thu, nhật ký từng khung/phím, kịch bản và kiểm giả lập.</td><td>Quay thật, kiểm ảnh/độ trễ; khi có NoIR thu cặp cùng lúc.</td></tr>
<tr><td>EEG và KSS</td><td>Kiểm lại 36 phiên; lợi ích Phong mất khi bỏ người 9 khỏi bảng chấm.</td><td>Chưa học lại; cần đúng cặp mô hình EEG và đối chứng.</td></tr>
<tr><td>EEG quanh sự kiện</td><td>33 đoạn video cho hai người chấm riêng; khóa nhãn cũ tách riêng.</td><td>Nhận mốc hành vi độc lập, kiểm đủ người và thời gian không sự kiện.</td></tr>
</table><p><b>Điểm vừa xác minh:</b> M1 đã xuất dùng thầy camera + PVT, không có EEG.
Không dùng kết quả M1/M0 làm bằng chứng EEG.</p></div>
<div class="card"><h2>Khác biệt camera cần kiểm</h2><p>Webcam ghi ánh sáng nhìn thấy;
OV5647 NoIR có thể ghi thêm hồng ngoại gần tùy nguồn chiếu. Chuyển ảnh webcam thành xám không tạo tín hiệu hồng ngoại.
Bộ đọc mắt IR96 cần được đối chiếu với mắt mở/đóng chấm tay trên ảnh webcam trước khi tin điểm đầu ra.</p>
<p>Quay thử → kiểm ảnh và thời gian → thu cặp webcam/NoIR khi có thiết bị → khóa cách xử lý → chấm người khác chưa dùng phát triển.</p>
<p class="small">Cùng đồng hồ máy chưa đo được độ trễ vật lý của camera, màn hình hoặc bàn phím. Bộ thu hiện là bản thử kỹ thuật.</p></div>
<div class="card"><details open><summary>Hướng dẫn quay từng bước</summary><pre>GUIDE</pre></details></div>
<div class="card"><details><summary>Kế hoạch đầy đủ và nhánh tốt / chưa tốt</summary><pre>PLAN</pre></details></div>
<div class="card"><h2>Hồ sơ để kiểm lại</h2>
<p><a href="sol_kss/KSS_REVIEW.txt">Kết quả KSS và kiểm nguồn mô hình</a> ·
<a href="sol_event/KE_HOACH_CHAM_VA_GIO_AM.txt">Kế hoạch chấm sự kiện</a> ·
<a href="sol_camera/CAMERA_TRANSFER.txt">So webcam với OV5647 NoIR</a> ·
<a href="capture_checks_delivery.json">Kiểm bộ thu</a></p>
<p class="small">Nguồn hãng và bài phương pháp: <a href="sol_camera/source_evidence.json">danh mục có giới hạn từng nguồn</a>.
Chưa thu người thật, chưa chấm người mới và chưa có kết quả độ chính xác mới trong lượt này.</p></div></main></html>'''
    page = page.replace('CHECK_COUNT', str(checks['check_count'])).replace('GUIDE', today).replace('PLAN', plan)
    (HERE/'KE_HOACH_VA_HUONG_DAN.html').write_text(page, encoding='utf-8')
    paths = [ROOT/'MO_QUAY_WEBCAM_PVT.cmd', *sorted((ROOT/'ir_eeg_poc/tools/webcam_pvt_capture').glob('*.py')),
             HERE/'ASTRA_PLAN.txt', HERE/'QUAY_NGAY_MAI.txt', HERE/'KE_HOACH_VA_HUONG_DAN.html',
             HERE/'execution_status.json', HERE/'capture_checks_delivery.json']
    manifest = dict(status='prepared_not_human_validated', files=[dict(path=str(p),sha256=digest(p),bytes=p.stat().st_size) for p in paths])
    (HERE/'delivery_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=len(paths), capture_checks=checks['check_count'], human_sessions=0),ensure_ascii=False))

if __name__=='__main__':
    main()
