"""Publish the dated project status, preserving previous plan versions."""
import csv
import html
import json
import shutil
from pathlib import Path

from markdown_it import MarkdownIt

from . import project_closeout_20261115 as check
from . import build_early_warning_plans_20261110 as plans

ROOT, OUT = check.ROOT, check.OUT
PLAN = ROOT / 'plans/20261110_canh_bao_som'
MARKER = '<!-- project-status-20261115 -->'


def main():
    summary = json.loads((OUT / 'camera_smoke.json').read_text('utf-8'))
    status = PLAN / 'TASK_STATUS.csv'
    note_files = [PLAN / name for name in ['00_DOC_TRUOC.md', '04_SINH_VIDEO_VA_DUYET.md',
        '05_MAT_MIENG_DAU_CHAT_LUONG.md', '06_KET_HOP_CAMERA.md',
        '10_KIEM_THUC_TE_VA_TRIEN_KHAI.md', '12_PHAM_VI_MAT_VA_GOC_NHIN.md']]
    changed = [status, *note_files, PLAN / 'XEM_KE_HOACH.html']
    backup = OUT / 'before_plans'
    backup.mkdir(exist_ok=True)
    for path in changed:
        if not (backup / path.name).exists():
            shutil.copy2(path, backup / path.name)
    prompt_path = PLAN / 'GENERATION_QUEUE_240.csv'
    prompt_hash = check.pipeline.sha(prompt_path)
    with status.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    changes = {
        '04': ('synthetic_frame_ab_completed_human_frame_labels_pending',
               'Đã thử thêm 321 cặp ảnh sinh từ 8 video với nhãn do trợ lý quan sát. Lợi ích khác nhau theo người. Giữ nguồn nhãn rõ, ưu tiên kiểm ảnh thật mới và chuỗi video.'),
        '05': ('eye_crop_improved_frame_trials_completed_generalization_pending',
               'YuNet 0,85 + EyeCropNet cho 159/159 ảnh tọa độ, sai số bốn khóe 0,823 px; 86/87 ảnh trạng thái có đầu vào. Bộ đọc còn đánh đổi nhắm đúng/báo nhầm. Cần kiểm bộ thật mới và độ nhìn rõ theo thời gian.'),
        '06': ('updated_eye_chain_temporal_validation_pending',
               'Đã có bộ cắt mới và các bộ đọc đã thử trên từng khung. Cần xuất lại chuỗi, kiểm thời lượng và ngắt khi mất quan sát. Hiệu quả cảnh báo với chuỗi mới chưa đo.'),
        '10': ('camera_preview_smoke_completed_raw_video_esp_pending',
               f'Đã chạy {summary["valid"]}/4 ảnh quay màn hình qua chuỗi mới, lưu vùng cắt và điểm bộ đọc. Chưa có nhãn camera để chấm. Cần clip gốc, đối chiếu bản ESP và đo thiết bị.')
    }
    evidence = 'Cập nhật 15/11/2026 project_status_20261115_run01/TONG_QUAN_VA_CHOT_GIAI_DOAN.md | face_eye_recovery_20261115_run01/decision.json | project_status_20261115_run01/camera_smoke.json'
    for row in rows:
        if row['task_id'] in changes:
            row['status'], row['next_action'] = changes[row['task_id']]
            if evidence not in row['evidence']:
                row['evidence'] += ' | ' + evidence
            row['output_directory'] = 'ir_eeg_poc/outputs/project_status_20261115_run01'
    with status.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    link = '[Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html)'
    for path in note_files:
        text = path.read_text('utf-8')
        if MARKER in text:
            continue
        lines = text.splitlines()
        intro = ('**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. '
                 'Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. '
                 'Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem ' + link + '. '
                 'Các mục có ngày cũ bên dưới là bằng chứng lịch sử.')
        specific = changes.get(path.name[:2])
        if specific:
            intro += '\n\n' + specific[1]
        lines[1:1] = ['', MARKER, intro, '']
        path.write_text('\n'.join(lines) + '\n', 'utf-8')
    with prompt_path.open(encoding='utf-8-sig', newline='') as stream:
        plans.render_html(list(csv.DictReader(stream)))
    assert check.pipeline.sha(prompt_path) == prompt_hash
    markdown = (OUT / 'TONG_QUAN_VA_CHOT_GIAI_DOAN.md').read_text('utf-8')
    body = MarkdownIt('commonmark', {'html': False}).enable('table').render(markdown)
    cards = []
    for row, timestamp in zip(summary['rows'], [4.063, 10.080, 18.013, 26.115]):
        scores = row['scores']
        text = ' · '.join(f'{name}: {value["mean"]:.3f}' for name, value in scores.items())
        cards.append(f'<article><h3>Khoảng {timestamp:.3f} giây</h3>'
                     f'<img src="{row["overlay"]}" alt="Vùng cắt mắt ở {timestamp:.3f} giây">'
                     f'<p>{html.escape(text)}</p><img class="pair" src="{row["pair_image"]}" alt="Hai ảnh đầu vào bộ đọc">'
                     '<p>Hộp vàng là vùng cắt, chấm xanh là khóe dự đoán. Nhãn đúng/sai chưa có. '
                     'Ảnh đầu vào nhỏ được phóng để xem, không thêm chi tiết.</p></article>')
    camera = '<section><h2>Bốn ảnh camera vừa chạy</h2><p>Điểm cơ bản / ảnh khó 50% từ cùng nhóm mô hình đã lưu. '
    camera += 'Từ 0,5 trở lên được gọi là nhắm trong phép thử. Đây là điểm mô hình, chưa phải độ chính xác.</p>'
    camera += '<div class="cards">' + ''.join(cards) + '</div></section>'
    page = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tổng quan dự án · 15/11/2026</title><style>
*{box-sizing:border-box}body{margin:0;background:#eff3f7;color:#182637;font:17px/1.65 system-ui,sans-serif}
main{max-width:1160px;margin:28px auto;background:white;padding:36px;border-radius:16px}
h1{font-size:32px;line-height:1.25}h2{margin-top:40px;font-size:24px;border-top:1px solid #dbe3eb;padding-top:22px}
a{color:#075da8;overflow-wrap:anywhere}p,li{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:15px}
td,th{border:1px solid #d5dfe9;padding:12px;text-align:left;vertical-align:top}th{background:#e8f0f8}
.table-scroll{overflow-x:auto}.table-scroll table{min-width:700px}strong{color:#093c63}.cards{display:grid;grid-template-columns:1fr 1fr;gap:20px}
article{padding:16px;background:#f2f5f9;border-radius:12px}img{display:block;max-width:100%;height:auto}img.pair{width:320px;image-rendering:pixelated}
code{overflow-wrap:anywhere;font-size:14px}@media(max-width:700px){main{margin:0;padding:18px;border-radius:0}h1{font-size:26px}.cards{grid-template-columns:1fr}}
</style><main>BODY CAMERA</main></html>'''
    body = body.replace('<table>', '<div class="table-scroll"><table>').replace('</table>', '</table></div>')
    (OUT / 'XEM_TONG_QUAN.html').write_text(page.replace('BODY', body).replace('CAMERA', camera), 'utf-8')
    (OUT / 'plan_update.json').write_text(json.dumps(dict(updated_tasks=list(changes),
        files=[str(p) for p in changed], backups=str(backup),
        generation_prompts_unchanged=check.pipeline.sha(prompt_path) == prompt_hash,
        camera_inputs=4, camera_valid=summary['valid']), ensure_ascii=False, indent=2), 'utf-8')
    print('Updated overview and plans', OUT)


if __name__ == '__main__':
    main()
