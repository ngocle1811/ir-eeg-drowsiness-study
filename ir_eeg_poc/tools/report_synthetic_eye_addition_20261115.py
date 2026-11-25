"""Report and verify the existing-synthetic-data addition experiment."""
import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from . import synthetic_eye_addition_20261115 as experiment

OUT = experiment.OUT
ARM_NAMES = {
    'real_only': 'Ảnh thật',
    'real_plus_synthetic_native': 'Ảnh thật + ảnh sinh',
    'real_plus_synthetic_matched': 'Ảnh thật + ảnh sinh giảm chi tiết'
}


def markdown_table(metrics):
    lines = ['| Tập học | Nhận đúng nhắm | Báo nhắm nhầm | Thiếu kết quả |', '|---|---:|---:|---:|']
    for arm, item in metrics.items():
        missing = item['closed_missing'] + item['open_missing']
        lines.append(f"| {ARM_NAMES[arm]} | {item['closed_correct']}/{item['closed_total']} | {item['open_false_alarm']}/{item['open_total']} | {missing}/{item['frames']} |")
    return '\n'.join(lines)


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def report():
    inventory = experiment.read(OUT / 'inventory_summary.json')
    metrics = experiment.read(OUT / 'metrics.json')
    labels = experiment.read(OUT / 'weak_synthetic_samples.json')
    runs = experiment.read(OUT / 'training_runs.json')
    predictions = experiment.read(OUT / 'predictions.json')
    write_csv('NHAN_KHUNG_ANH_SINH.csv', labels)
    write_csv('SO_SANH_DU_DOAN.csv', predictions)
    weak = experiment.read(OUT / 'weak_labels_locked.json')['counts']
    person11 = [row for row in predictions if row['split'] == 'person11' and row['label'] == 'closed']
    experiment.save('decision.json', dict(experiment_complete=True, existing_synthetic_data_used=True,
        synthetic_originals_used=8, synthetic_frame_pairs_used=weak['open'] + weak['closed'], synthetic_open=weak['open'],
        synthetic_closed=weak['closed'], frame_labels_origin='synthetic_machine_observed', human_frame_confirmation=False,
        primary_group_improvement=False, person11_closure_recovered=True,
        production_change=False, new_provider_generation_calls=0, new_provider_spend=0))
    text = f"""# Bổ sung dữ liệu sinh vào phép thử đọc ảnh mắt

Đã kiểm lại kho dữ liệu và chạy phép học có bổ sung ảnh từ 8 video sinh hiện có. Lượt kiểm trước đã tập trung vào ảnh DROZY và định vị vùng mắt. Phần đề xuất bổ sung nhãn mở/nhắm khi đó cần đối chiếu thêm kho video sinh đã có.

## Dữ liệu hiện có

| Hạng mục | Số lượng |
|---|---:|
| Video sinh gốc đã tải về | {inventory['provider_originals']} |
| Tổng thời lượng video sinh gốc | {inventory['provider_seconds']:.0f} giây, tức 5 phút 20 giây |
| Khung hình trong video sinh gốc | {inventory['provider_frames']} |
| Video gốc đã được người dùng chấp nhận nội dung | {inventory['provider_originals_human_accepted']} |
| Bản biến đổi cục bộ | {inventory['local_derivatives']} |
| Khung hình trong các bản biến đổi | {inventory['local_derivative_frames']} |
| Bản biến đổi đã được người dùng chấp nhận nội dung | {inventory['local_derivatives_human_accepted']} |

40 video gốc có độ phân giải1280×720, mỗi video8 giây ở24 khung/giây. Tám bản biến đổi có liên kết về video cha. Tổng số khung giúp mô tả dung lượng dữ liệu, còn mức đa dạng cần xét cả video cha, nguồn tham chiếu và nội dung.

## Vì sao các lượt trước chưa đưa phần này vào học?

Các bản xuất dùng cho huấn luyện ở đợt trước có0 dòng. Khi kiểm lại bản xuất hiện tại, bảng nhãn mắt theo thời gian cũng có0 bản ghi. Các nhận xét người dùng hiện ghi hành động và chất lượng ở mức video. Bốn bản ghi duyệt đầu vào ảnh thuộc hai video và một số khung mẫu. Phần nối những nhận xét này với nhãn khung mở/nhắm và phiên bản cắt mắt đang thiếu.

Các lượt học vừa qua đã dùng các bản xuất0 dòng ấy khi xác định tập học. Lượt này đã kiểm trực tiếp video, tạo ảnh mắt theo mô hình định vị mới và chạy phép bổ sung riêng với nhãn khung do trợ lý quan sát.

## Phần đã bổ sung trong lượt thử

Chọn8 video gốc có nhận xét nội dung đã chấp nhận và khoảng mắt dùng được. Lấy mỗi4 khung một ảnh, được384 khung mẫu. Quan sát ảnh mắt tại từng khung cho kết quả **{weak['open']} cặp mở, {weak['closed']} cặp nhắm**, cùng **{weak['excluded']} mẫu thiếu mặt hoặc trạng thái chưa rõ**. Có23 khung thiếu mặt và40 khung chuyển tiếp/khó xác định. Mỗi cặp gồm hai ảnh mắt32×16.

Các nhãn khung bổ sung có nguồn **quan sát của trợ lý**. Hồ sơ ghi `synthetic_machine_observed` và `human_frame_confirmation=false`. Nhận xét chấp nhận nội dung của người dùng được lưu cùng nguồn gốc ban đầu. Nhãn khung có ảnh chứng cứ, số khung và mốc phát video để người dùng kiểm lại.

Chỉ gán trạng thái cho các khung mẫu đã quan sát. Độ phân giải thời gian của video là1/24 giây. Các khung được lấy mẫu cách nhau1/6 giây và dùng cho phân loại ảnh.

## Cách so sánh

Giữ bộ định vị vùng mắt mới và dùng cùng kiến trúc bộ đọc ảnh mắt954 tham số. Mỗi nhánh học300 bước, cùng ba lần khởi tạo11,29,47. Cách chuẩn hóa lấy từ ảnh thật thuộc nhóm học. Kết quả cuối là trung bình điểm của cả ba lần.

- Nhánh ảnh thật dùng16 cặp mở và16 cặp nhắm mỗi bước.
- Nhánh thêm ảnh sinh dùng8 cặp mở thật,8 cặp mở sinh,8 cặp nhắm thật và8 cặp nhắm sinh mỗi bước.
- Nhánh thêm ảnh sinh giảm chi tiết dùng cùng mẫu sinh, giảm vùng ảnh nguồn về20×10 rồi đưa về32×16. Kích thước này dựa trên mức rộng mắt khoảng10 điểm ảnh đã đo từ nhãn tay.

Tổng cộng đã học18 mô hình theo hai cách chia nhóm người. Mỗi nhánh dùng cùng trạng thái khởi tạo và cùng lượt lấy ảnh thật. Ảnh sinh được lấy cân bằng theo video để một video dài trạng thái nhắm có trọng số ngang video khác trong cùng lớp.

## Kết quả trên người3,8,10,14

Nhóm này có30 ảnh thật, gồm3 nhắm và27 mở. Nguồn sinh liên kết người2,4,6, nằm ngoài nhóm người được dự đoán. Mỗi nhánh dùng48 ảnh thật hợp lệ để học, gồm5 ảnh nhắm.

{markdown_table(metrics['original_fold0'])}

Có6 ảnh mất mặt ở cả ba nhánh, gồm1 nhắm và5 mở. Các ảnh này vẫn ở mẫu số. Điểm tổng hợp của nhóm này giữ nguyên sau bổ sung ảnh sinh.

Bộ định vị vùng mắt trước đây đã dùng nhãn tọa độ của một số người trong nhóm này. Việc giữ riêng người ở phép thử trên áp dụng cho bộ đọc mở/nhắm.

## Kết quả trên người11

Nhóm này có9 ảnh thật, gồm1 nhắm và8 mở. Người11 nằm ngoài cả nguồn sinh lẫn nhóm học/chọn phiên bản bộ định vị. Bộ đọc dùng63 ảnh thật hợp lệ từ những người khác để học, gồm6 ảnh nhắm.

{markdown_table(metrics['person11'])}

Ảnh nhắm được phục hồi là **11-1/8502**. Nhánh thêm ảnh sinh giảm chi tiết nhận đúng ảnh này ở cả ba lần khởi tạo. Số báo nhầm riêng từng lần là2/8,0/8,1/8. Khi lấy trung bình điểm ba mô hình, số báo nhầm là0/8. Nhóm này có một ảnh nhắm để đo, nên kết quả cần kiểm thêm trên người và chuỗi ảnh khác.

## Quan hệ nguồn và giới hạn của lượt thử

Hồ sơ của8 video sinh đã dùng liên kết tới người2,4,6. Vì vậy, phép thử đo kết quả trên nhóm3,8,10,14 và trên người11. Kết quả cũ3/5 trên48 khung thuộc một cách chia nhóm khác. Hai bảng của lượt này cần được đọc theo mẫu số riêng của từng nhóm.

Các ảnh sinh bổ sung dùng nhãn khung quan sát bằng trợ lý. Số trường hợp nhắm trong nhóm kiểm còn ít. Lượt thử cho thấy một ca nhắm của người11 được nhận thêm, còn nhóm30 ảnh giữ kết quả tổng hợp như trước.

Các nguồn dữ liệu và ảnh chứng cứ đã được nối thành tập thử có thể chạy lại. Bước xác nhận nhãn khung của người dùng có thể thực hiện trên các ảnh đã xuất.

## Tệp xem lại

- `XEM_KET_QUA.html` hiển thị hai bảng so sánh và ảnh lấy mẫu của8 video.
- `NHAN_KHUNG_ANH_SINH.csv` chứa384 khung, trạng thái, lý do loại và đường dẫn ảnh chứng cứ.
- `SO_SANH_DU_DOAN.csv` chứa điểm dự đoán từng ảnh thật của từng nhánh.
- `machine_observations.json` lưu danh sách khung mở/nhắm do trợ lý quan sát.
- `inventory.json` lưu48 video/bản biến đổi cùng nguồn, mã băm và nhận xét hiện có.
- `verification.json` lưu kết quả kiểm tra nguồn dữ liệu, nhóm người, mô hình và bảng số liệu.

Lượt thử dùng các video đã tải về và chạy tính toán cục bộ. Có0 lần gửi yêu cầu sinh mới và0 chi phí nhà cung cấp phát sinh.
"""
    (OUT / 'KET_QUA_BO_SUNG_DU_LIEU_SINH.md').write_text(text, encoding='utf-8')
    def html_table(items):
        rows = []
        for arm, item in items.items():
            missing = item['closed_missing'] + item['open_missing']
            rows.append(f"<tr><td>{ARM_NAMES[arm]}</td><td>{item['closed_correct']}/{item['closed_total']}</td><td>{item['open_false_alarm']}/{item['open_total']}</td><td>{missing}/{item['frames']}</td></tr>")
        return '<div class="table"><table><thead><tr><th>Tập học</th><th>Đúng nhắm</th><th>Báo nhầm</th><th>Thiếu</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
    sections = []
    for clip_id in experiment.SELECTED:
        selected = [row for row in labels if row['clip_id'] == clip_id]
        counts = Counter('mở' if row['label'] == 0 else 'nhắm' if row['label'] == 1 else 'loại' for row in selected)
        closed = ', '.join(str(row['frame_index']) for row in selected if row['label'] == 1)
        sections.append(f"<article><h3>{clip_id}</h3><p>{counts['mở']} mở, {counts['nhắm']} nhắm, {counts['loại']} mẫu thiếu/chưa rõ. Các khung nhắm gồm {closed}.</p><a href='review_sheets/{clip_id}.png'>Mở ảnh lớn</a><img src='review_sheets/{clip_id}.png' loading='lazy' alt='Khung mắt được lấy mẫu từ {clip_id}'></article>")
    body = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bổ sung dữ liệu sinh cho bộ đọc mắt</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#0b1524;color:#e2edf9;font:17px/1.6 'Segoe UI',sans-serif}}main{{max-width:1150px;margin:auto;padding:24px}}h1{{line-height:1.2;font-size:32px}}a{{color:#6bdde0}}.note{{padding:16px;background:#152a42;border-left:4px solid #65ded8}}.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;min-width:610px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #30445d}}article{{margin-top:24px;padding:16px;background:#112138;border-radius:10px}}article img{{display:block;width:100%;height:auto;margin-top:12px}}@media(max-width:600px){{main{{padding:14px}}h1{{font-size:27px}}}}</style><main>
<h1>Đã bổ sung ảnh từ8 video sinh vào phép thử bộ đọc mắt</h1><p class="note">Kho hiện có40 video sinh gốc,320 giây và7.680 khung hình, cùng8 bản biến đổi. Lượt này dùng255 cặp mở và66 cặp nhắm do trợ lý quan sát để đo ảnh hưởng của việc bổ sung dữ liệu.</p>
<p><a href="KET_QUA_BO_SUNG_DU_LIEU_SINH.md">Báo cáo đầy đủ</a> · <a href="NHAN_KHUNG_ANH_SINH.csv">Nhãn khung ảnh sinh</a> · <a href="SO_SANH_DU_DOAN.csv">Điểm dự đoán</a> · <a href="verification.json">Kiểm tra</a></p>
<h2>Nhóm người3,8,10,14</h2><p>30 ảnh thật,3 nhắm và27 mở. Nguồn sinh liên kết người2,4,6. Bộ định vị có dùng nhãn tọa độ của một số người trong nhóm kiểm ở lượt trước.</p>{html_table(metrics['original_fold0'])}
<h2>Người11 được giữ riêng</h2><p>9 ảnh thật,1 nhắm và8 mở. Người11 nằm ngoài nguồn sinh và ngoài nhóm học/chọn phiên bản định vị. Ảnh11-1/8502 được nhánh thêm ảnh sinh nhận là nhắm.</p>{html_table(metrics['person11'])}
<h2>Cách hiểu nhãn bổ sung</h2><p>Nhận xét chấp nhận nội dung video của người dùng được lưu theo hồ sơ gốc. Nhãn khung bổ sung có nguồn quan sát của trợ lý và ảnh chứng cứ. Bảng mẫu dưới đây dùng mỗi4 khung một ảnh. Mỗi ô gồm hàng ảnh cắt gốc và hàng ảnh giảm chi tiết.</p>{''.join(sections)}</main></html>"""
    (OUT / 'XEM_KET_QUA.html').write_text(body, encoding='utf-8')
    snapshot = OUT / 'delivered_code'
    snapshot.mkdir(exist_ok=True)
    names = ['synthetic_eye_addition_20261115.py', 'report_synthetic_eye_addition_20261115.py']
    for name in names:
        shutil.copyfile(experiment.ROOT / 'tools' / name, snapshot / name)
    experiment.save('delivered_code/manifest.json', {name: experiment.sha(snapshot / name) for name in names})


def verify():
    checks = []
    experiment.save('verification.json', dict(status='running', passed=False))
    def check(name, value):
        checks.append(dict(name=name, passed=bool(value)))
        if not value:
            raise AssertionError(name)
    for name, digest in experiment.read(OUT / 'frozen_inventory.json').items():
        check('frozen ' + name, experiment.sha(OUT / name) == digest)
    for name, digest in experiment.read(OUT / 'training_data_hashes.json').items():
        check('data ' + name, experiment.sha(OUT / name) == digest)
    protected = experiment.read(OUT / 'protected_before.json')
    check('historical artifacts and localizer weights', all(experiment.sha(path) == digest for path, digest in protected.items()))
    inventory = experiment.read(OUT / 'inventory.json')
    check('40 originals and8 derivatives', sum(row['provider_original'] for row in inventory) == 40 and sum(not row['provider_original'] for row in inventory) == 8)
    check('320seconds and7680frames', sum(row['frames'] for row in inventory if row['provider_original']) == 7680 and sum(row['duration_seconds'] for row in inventory if row['provider_original']) == 320)
    labels = experiment.read(OUT / 'weak_synthetic_samples.json')
    check('384 sampled frames,321 included', len(labels) == 384 and sum(row['label'] is not None for row in labels) == 321)
    check('255open66closed', sum(row['label'] == 0 for row in labels) == 255 and sum(row['label'] == 1 for row in labels) == 66)
    check('machine label provenance explicit', all(row['label_origin'] == 'synthetic_machine_observed' and row['human_frame_confirmation'] is False for row in labels))
    clips = {row['clip_id']: row for row in inventory}
    for clip_id in experiment.SELECTED:
        clip = clips[clip_id]
        check('accepted content and source hash ' + clip_id, clip['human_content_accepted'] and experiment.sha(clip['path']) == clip['sha256'])
        proposal = experiment.read(OUT / f'review_packs/{clip_id}/imported_machine_proposal.json')
        check('proposal keeps machine origin ' + clip_id, proposal['reviewer_type'] == 'codex_assisted' and proposal['human_confirmed'] is False)
    for row in labels:
        check('frame time ' + str((row['clip_id'], row['frame_index'])), row['frame_index'] % 4 == 0 and abs(row['capture_seconds'] - row['frame_index'] / 24) < 1e-8)
        if row.get('crop_image'):
            check('crop evidence hash ' + str((row['clip_id'], row['frame_index'])), experiment.sha(OUT / row['crop_image']) == row['crop_image_sha256'])
    runs = experiment.read(OUT / 'training_runs.json')
    check('18 models fixed300updates', len(runs) == 18 and all(len(row['history']) == 6 and row['history'][-1]['update'] == 300 for row in runs))
    for row in runs:
        check('source and person disjoint ' + str((row['split'], row['arm'], row['seed'])), not set(row['training_people']) & set(row['evaluation_people']) and not set(map(str, row['evaluation_people'])) & set(row['synthetic_source_subjects']) and 1 not in row['training_people'])
    for split in ['original_fold0', 'person11']:
        for seed in [11, 29, 47]:
            selected = [row for row in runs if row['split'] == split and row['seed'] == seed]
            check('paired setup ' + str((split, seed)), len({(row['initial_hash'], row['real_draw_hash'], row['normalizer']['mean'], row['normalizer']['std']) for row in selected}) == 1)
    real = experiment.read(OUT / 'real_samples.json')
    raw = np.load(OUT / 'real_pairs_uint8.npy').astype(np.float32) / 255
    lookup = {row['id']: index for index, row in enumerate(real)}
    predictions = experiment.read(OUT / 'predictions.json')
    architecture = experiment.classifier_experiment.architecture()
    torch.set_num_threads(2)
    replay_error = 0.
    for split in ['original_fold0', 'person11']:
        for arm in ARM_NAMES:
            selected = [row for row in predictions if row['split'] == split and row['arm'] == arm]
            indices = [lookup[row['id']] for row in selected]
            scores = []
            for seed in [11, 29, 47]:
                checkpoint = torch.load(OUT / f'models/{split}_{arm}_seed{seed}.pt', map_location='cpu', weights_only=False)
                model = architecture()
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                norm = checkpoint['info']['normalizer']
                image = torch.from_numpy((raw[indices] - norm['mean']) / norm['std'])
                with torch.inference_mode():
                    scores.append(model(image).softmax(-1)[:, 1].numpy())
            for row, score in zip(selected, np.mean(scores, axis=0)):
                if row['status'] == 'ok':
                    replay_error = max(replay_error, abs(float(score) - row['score']))
                else:
                    check('missing face retained ' + row['id'] + arm, row['score'] is None)
            actual = experiment.localizer.state_metrics(selected, 'score')
            expected = experiment.read(OUT / 'metrics.json')[split][arm]
            check('metrics recomputed ' + split + arm, all(expected[key] == value for key, value in actual.items()))
    check('saved models replay predictions', replay_error < 1e-6)
    # Observe current canonical review records through the workbench API.
    from .synthetic_video_workbench.core import Workbench
    workbench = Workbench(experiment.WORKBENCH)
    current = {row['clip_id']: row for row in workbench.store.all('review')}
    original = {row['clip_id']: row for row in experiment.exported('review_records') if row.get('record_kind', 'review') == 'review'}
    check('original human content reviews preserved', all(all(current[clip_id].get(key) == value for key, value in row.items() if key not in ['kind', 'record_kind']) for clip_id, row in original.items()))
    check('canonical timed eye labels count retained', len(workbench.store.all('content_annotation')) == 0)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        page.goto((OUT / 'XEM_KET_QUA.html').as_uri())
        page.locator('img').evaluate_all("images=>images.forEach(image=>image.loading='eager')")
        page.wait_for_function('Array.from(document.images).every(image=>image.complete&&image.naturalWidth>0)')
        check('8 sheets load', page.locator('article img').count() == 8)
        links = page.locator('a').evaluate_all('links=>links.map(link=>link.getAttribute("href"))')
        check('local report links', all((OUT / path).exists() for path in links))
        page.screenshot(path=str(OUT / 'report_desktop.png'), full_page=True)
        page.set_viewport_size(dict(width=390, height=844))
        check('mobile page fits', page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(OUT / 'report_mobile.png'), full_page=True)
        browser.close()
    experiment.save('verification.json', dict(passed=True, checks=len(checks), details=checks, maximum_model_replay_error=replay_error,
        protected_historical_files=len(protected), synthetic_label_origin='synthetic_machine_observed'))
    artifacts = ['KET_QUA_BO_SUNG_DU_LIEU_SINH.md', 'XEM_KET_QUA.html', 'NHAN_KHUNG_ANH_SINH.csv', 'SO_SANH_DU_DOAN.csv',
        'metrics.json', 'inventory_summary.json', 'verification.json', 'decision.json']
    experiment.save('delivery_manifest.json', dict(complete=True, files={name: experiment.sha(OUT / name) for name in artifacts},
        models={path.name: experiment.sha(path) for path in (OUT / 'models').glob('*.pt')}))
    print('VERIFIED', len(checks), 'checks', flush=True)


if __name__ == '__main__':
    from collections import Counter
    report()
    verify()
