"""Build plan-05 comparisons, focused review queue, and Vietnamese handoff."""
import argparse
import csv
import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from measure_features_05 import read, save, csvsave, binary_metrics, event_bounds, sha


PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kiểm phép đo mắt, miệng và đầu · Kế hoạch 05</title>
<style>
:root{font-family:"Segoe UI",Arial,sans-serif;color:#172e36;background:#f0f4f5;font-size:17px}*{box-sizing:border-box}body{margin:0}main{max-width:1180px;margin:auto;padding:28px 20px 60px}h1{font-size:30px;margin:0 0 12px}h2{font-size:23px}p{line-height:1.6}section{background:white;border:1px solid #cddbdd;border-radius:14px;padding:23px;margin:20px 0}.stats{display:flex;flex-wrap:wrap;gap:12px}.stats div{flex:1;min-width:170px;background:#e3eeeb;padding:18px;border-radius:10px}.stats strong{font-size:28px;display:block}table{border-collapse:collapse;width:100%;font-size:16px}th,td{text-align:left;padding:12px;border-bottom:1px solid #d7e0e2}th{background:#edf3f4}.scroll{overflow-x:auto}img{width:100%;height:auto;display:block;border:1px solid #ccd8dc;margin:12px 0}video{max-width:100%;width:760px;background:#111;display:block;margin:12px 0}button,select,textarea{font:inherit}button{cursor:pointer;padding:12px 18px;border:0;border-radius:7px;background:#126557;color:white}button:disabled{opacity:.55}select,textarea{display:block;width:100%;padding:12px;border:1px solid #9aafb5;border-radius:7px;margin:9px 0 16px}textarea{min-height:94px}label{display:block;font-weight:600}.muted{color:#4c626b}.status{min-height:26px;color:#0a5c45}details{margin:16px 0}summary{cursor:pointer;font-weight:600}a{color:#086258}.error{color:#a82222}nav{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}@media(max-width:600px){main{padding:18px 12px}section{padding:16px}h1{font-size:25px}th,td{padding:8px}}
</style><main><h1>Kiểm phép đo mắt, miệng và đầu</h1>
<p>Kế hoạch 05 đã đo dữ liệu hiện có. Xem kết quả, các lỗi cụ thể và kết quả kiểm vùng mắt ở bên dưới.</p>
__SUMMARY__
<section><h2>Kiểm vùng cắt mắt</h2><p id="reviewProgress" role="status">Đang đọc kết quả đã lưu…</p><p>Hai clip dưới đây đã được duyệt nội dung ở công cụ sinh video. Lượt kiểm này xác nhận <strong>vùng cắt có giữ được mí mắt và ảnh 32 × 16 còn cho thấy biểu hiện không</strong>. Tổng video gốc là 16 giây. Có thể xem lại khi cần.</p>
<p>Ba ảnh mỗi clip cho thấy cách cắt ở các thời điểm. Để “Chưa chắc” nếu các ảnh này chưa đủ kết luận về vùng cắt. Kết quả chỉ áp dụng cho clip và cách cắt được ghi. Các trạng thái mắt theo thời gian vẫn cần bằng chứng riêng.</p><div id="cases"><p>Đang tải hai đoạn cần kiểm…</p></div><p id="loadError" class="error"></p></section>
<section><h2>Các lỗi đã đối chiếu với nhãn cũ</h2><p>Các nhãn gốc được giữ nguyên. Những ảnh này giúp tìm nguyên nhân máy đo sai.</p>__ERRORS__</section>
<section><h2>Vùng cắt lỗi trong video sinh</h2><p>Có 497/6.466 khung chưa lấy đủ hai vùng mắt ở lượt chính. Thử lại trên ảnh nguyên kích thước tìm thêm 65 khung có cặp vùng mắt. Còn 432 khung chưa lấy được. Các khung vẫn nằm trong mẫu số.</p>__FAILURES__</section>
<section><h2>Thứ tự làm việc tiếp theo</h2><ol><li>Tiếp nhận xác nhận vùng cắt ở hai clip mẫu.</li><li>Kiểm hoặc sửa cách lấy vùng mắt trên nguồn gặp lỗi, giữ riêng phần chưa quan sát được.</li><li>Chọn nhãn biểu hiện và phần ảnh đủ kiểm để thử học ở kế hoạch 06. Phép so thật với thật cộng video sinh sẽ dùng cùng nhóm người giữ lại.</li><li>Sau khi có phép đo đủ kiểm, thực hiện thử cảnh báo sớm ở kế hoạch 07.</li></ol><p>Kết quả cảnh báo O2 và KSS hiện vẫn chưa được kiểm chứng trong lượt này.</p></section>
</main><script>
let payload = null;
let records = new Map();

function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
}

function updateReviewProgress() {
    const total = payload.data.cases.length;
    const saved = payload.data.cases.filter(item => records.has(item.id)).length;
    const message = saved === total
        ? `Đã lưu đủ ${saved}/${total} ca kiểm vùng cắt. Các kết quả đã lưu hiện ở bên dưới.`
        : `Đã lưu ${saved}/${total} ca kiểm vùng cắt.`;
    document.getElementById('reviewProgress').textContent = message;
}

async function load() {
    try {
        const response = await fetch('/api/data');
        if (!response.ok) throw new Error('Mở bằng MO_KE_HOACH_05.vbs để lưu kết quả.');
        payload = await response.json();
        records = new Map(payload.records.map(record => [record.id, record]));
        updateReviewProgress();
        const root = document.getElementById('cases');
        root.replaceChildren();

        for (const item of payload.data.cases) {
            const saved = records.get(item.id);
            const box = element('section');
            box.append(element('h2', item.title), element('p', item.reason));
            const video = element('video');
            video.controls = true;
            video.preload = 'metadata';
            video.src = '/video/' + encodeURIComponent(item.id);
            box.append(video, element('p', 'Nhận xét nội dung đã lưu — ' + item.original_note));

            const details = element('details');
            details.open = true;
            details.append(element('summary', 'Ảnh nguồn, vùng mắt gốc và ảnh đầu vào thực tế'));
            for (const name of item.images) {
                const image = element('img');
                image.src = '/asset/' + name;
                image.alt = 'Ảnh nguồn và hai vùng cắt mắt tại thời điểm đã ghi';
                image.loading = 'lazy';
                details.append(image);
            }
            box.append(details);

            const label = element('label', 'Kết quả kiểm vùng cắt');
            const select = element('select');
            const choices = [
                ['', 'Chưa chọn'],
                ['usable', 'Các vùng mắt đã xem giữ được biểu hiện cần quan sát'],
                ['not_usable', 'Có vùng cắt làm mất thông tin mắt'],
                ['uncertain', 'Chưa chắc, cần kiểm thêm']
            ];
            for (const [value, text] of choices) {
                const option = element('option', text);
                option.value = value;
                select.append(option);
            }
            select.value = saved?.value || '';
            label.append(select);
            box.append(label);

            const noteLabel = element('label', 'Nhận xét về vùng cắt hoặc độ rõ');
            const note = element('textarea');
            note.value = saved?.note || '';
            noteLabel.append(note);
            box.append(noteLabel);

            let baseline = JSON.stringify([select.value, note.value]);
            let busy = false;
            const button = element('button', 'Lưu kết quả kiểm');
            const status = element('p', saved ? 'Đã có bản lưu.' : 'Chưa lưu kết quả kiểm vùng cắt.');
            status.className = 'status';
            function changed() {
                box.dataset.dirty = String(JSON.stringify([select.value, note.value]) !== baseline);
            }
            select.addEventListener('change', changed);
            note.addEventListener('input', changed);
            box.dataset.dirty = 'false';

            button.onclick = async () => {
                if (busy) return;
                busy = true;
                button.disabled = true;
                const submitted = [select.value, note.value];
                try {
                    const response = await fetch('/api/save', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json', 'X-Review-Token': payload.token},
                        body: JSON.stringify({
                            case_id: item.id,
                            value: submitted[0],
                            note: submitted[1],
                            revision: records.get(item.id)?.revision || 0
                        })
                    });
                    const result = await response.json();
                    if (!response.ok) throw new Error(result.error || 'Chưa lưu được.');
                    records.set(item.id, result.record);
                    updateReviewProgress();
                    baseline = JSON.stringify(submitted);
                    changed();
                    status.textContent = result.message;
                    status.className = 'status';
                } catch (error) {
                    status.textContent = error.message;
                    status.className = 'status error';
                } finally {
                    busy = false;
                    button.disabled = false;
                }
            };
            box.append(button, status);
            root.append(box);
        }
    } catch (error) {
        document.getElementById('cases').replaceChildren();
        document.getElementById('loadError').textContent = error.message;
    }
}

window.addEventListener('beforeunload', event => {
    if (document.querySelector('[data-dirty="true"]')) {
        event.preventDefault();
        event.returnValue = '';
    }
});
load();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    with (out/'features_with_quality.csv').open(encoding='utf-8-sig',newline='') as file:
        rows = list(csv.DictReader(file))
    summary = read(out/'summary.json')
    labels = read(out/'review_labels.json')
    old = [row for row in rows if row['old_pair_label']!='']
    comparisons = []
    for dimension in ['all','subject_id','human_pose','human_glasses','human_blur']:
        categories = ['all'] if dimension=='all' else sorted({row[dimension] for row in old})
        for category in categories:
            subset = old if dimension=='all' else [row for row in old if row[dimension]==category]
            for method in ['geometry','image_A_mean','image_B_mean',*[f'image_{arm}_seed{seed}' for arm in ['A','B'] for seed in [11,29,47]]]:
                column = 'geometry_pair_closed' if method=='geometry' else method
                predictions = [None if row[column]=='' else int(float(row[column])>=.5) for row in subset]
                if method=='geometry':
                    predictions = [int(row[column]) if row[column]!='' else None for row in subset]
                result = binary_metrics([int(row['old_pair_label']) for row in subset],predictions)
                comparisons.append(dict(dimension=dimension,category=category,method=method,unit='old_human_frame_pair',**result))
    csvsave(out/'expression_comparison_detailed.csv',comparisons)
    errors = [row for row in old if any(row[column]!='' and int(row[column])!=int(row['old_pair_label'])
              for column in ['geometry_pair_closed','image_A_raw_closed','image_B_raw_closed'])]
    csvsave(out/'error_cases.csv',[{key:row[key] for key in ['old_sample_id','source_id','subject_id','frame_index','source_seconds',
        'old_pair_label','geometry_pair_closed','image_A_raw_closed','image_B_raw_closed','image_A_mean','image_B_mean',
        'human_blur','human_pose','human_glasses','eye_pair_visibility']} for row in errors])
    gallery = read(out/'gallery_index.json')
    clip_data = read(out/'source_snapshot/workbench_records.json')
    clips = {row['id']:row for row in clip_data['clip']}
    reviews = {row['clip_id']:row for row in clip_data['review']}
    cases = []
    for index,ident in enumerate(['clip_bc6d4e3a8bde','clip_1d279c4884eb'],1):
        clip,review = clips[ident],reviews[ident]
        images = [row['file'] for row in gallery if row['source_id']==ident]
        cases.append(dict(id=f'C{index:02}',title=f'Ca {index} · Kiểm vùng cắt của clip đã duyệt',source_id=ident,
            reason='Đối chiếu mắt trong ảnh nguồn với vùng cắt gốc và ảnh 32 × 16 điểm ảnh. Chọn kết quả dựa trên ảnh thực tế.',
            original_note=review['note'],video_path=clip['path'],source_sha256=clip['sha256'],images=images,
            crop_version='YuNet5_area_v1',review_scope='sampled source/eye/input frames at start, middle, end plus original 8-second video',
            verified_by_human=False,source_groups=clip['source_groups']))
    save(out/'review_case_queue.json',dict(version='quality_review_05_v1',cases=cases,case_count=2,
        target_video_seconds=16,only_specific_crop_observability=True,all_other_reviewed_content_preserved=True))
    head_rows = []
    for event in labels['rejected_events']:
        if event['type']!='head_nod':
            continue
        start,end = event_bounds(event)
        selected = [row for row in rows if row['session_id']==event['session_id'] and start<=float(row['source_seconds'])<end]
        speeds = [float(row['head_speed_ratio_per_second']) for row in selected if row['head_speed_ratio_per_second']!='']
        head_rows.append(dict(event_id=event['id'],session_id=event['session_id'],start=start,end=end,
            original_human_decision='rejected_drowsy_head_nod',rows=len(selected),
            maximum_relative_head_speed=max(speeds) if speeds else None,output_head_behavior='unknown',
            eyes_label_inferred=False,observer_O_inferred=False))
    csvsave(out/'head_motion_comparison.csv',head_rows)
    mean_rows = [row for row in comparisons if row['dimension']=='all' and row['method'] in ['geometry','image_A_mean','image_B_mean']]
    quality = Counter()
    for row in rows:
        quality[row['dataset']+'_unknown_human_eye_visibility'] += row['eye_pair_visibility']=='unknown'
        quality[row['dataset']+'_no_pair'] += row['eye0_box']=='' or row['eye1_box']==''
    save(out/'quality_summary.json',dict(counts=dict(quality),frame_count=len(rows),
        real_crop_width_range=[min(int(row['eye0_native_width']) for row in rows if row['dataset']=='DROZY' and row['eye0_native_width']),
                               max(int(row['eye0_native_width']) for row in rows if row['dataset']=='DROZY' and row['eye0_native_width'])],
        synthetic_crop_observability_pending=2,observation_quality_thresholds_calibrated=False,
        anatomical_side_verified=False,training_ready=False))
    comparison_html = '<div class="scroll"><table><tr><th>Cách đo</th><th>Bắt ảnh nhắm</th><th>Mở bị nhận nhầm</th><th>Ảnh chưa đo được</th></tr>'
    names = dict(geometry='Hình học mí mắt',image_A_mean='Mô hình A · nhãn ảnh cũ',image_B_mean='Mô hình B · thêm sự kiện thật đã duyệt')
    for row in mean_rows:
        comparison_html += f"<tr><td>{names[row['method']]}</td><td>{row['tp']}/{row['tp']+row['fn']}</td><td>{row['fp']}/{row['tn']+row['fp']}</td><td>{row['unknown']}</td></tr>"
    comparison_html += '</table></div>'
    summary_html = f'''<div class="stats"><div><strong>{summary['real_rows']:,}</strong>khung/ảnh nguồn thật đã đo</div><div><strong>{summary['synthetic_rows']:,}</strong>khung video sinh đã đo</div><div><strong>54</strong>cặp ảnh thật có nhãn dùng đối chiếu</div></div>
<section><h2>Kết quả đo trạng thái mắt</h2><p>Đối chiếu 54 cặp ảnh cũ của 9 người trong phần phát triển, gồm 5 ảnh nhắm và 49 ảnh mở. Mỗi người được đo bằng mô hình lịch sử thuộc lượt chia đã giữ người đó ngoài phần học.</p>{comparison_html}<p>Kết quả mô hình là trung bình điểm của ba lần khởi tạo 11, 29 và 47, với ngưỡng 0,5. Bảng chi tiết giữ kết quả từng lần và từng người. Dữ liệu lịch sử đã được dùng nghiên cứu trước đây, nên phạm vi này là thăm dò.</p></section>
<section><h2>Miệng, đầu và các giới hạn hiện có</h2><p>Đã đo độ mở miệng trên nguồn 68 điểm. Hai sự kiện ngáp đã duyệt có gợi ý mở miệng chồng lên. Chưa có đủ nhãn nói, cười và nhai để tính mức nhận nhầm ngáp. Video sinh mới có hai khóe miệng từ bộ tìm mặt, độ mở môi trong còn thiếu.</p><p>Đã đo vị trí mũi tương đối và chuyển động theo thời gian, giữ 18 lần bác bỏ gật đầu. Đầu ra gật buồn ngủ vẫn là chưa biết. Chuyển động nền được ghi như dấu hiệu kỹ thuật để kiểm ảnh hưởng của camera.</p><p>Trạng thái thấy rõ, che, mờ và phản xạ còn thiếu nhãn ở nhiều thời điểm. Các số đo điểm ảnh được xuất kèm mức chưa biết, kèm định nghĩa trong hợp đồng đặc trưng.</p></section>'''
    errors_html = ''
    for row in errors:
        item = next(tile for tile in gallery if tile['source_id']==row['source_id'] and tile['frame_index']==int(row['frame_index']))
        label = 'nhắm' if row['old_pair_label']=='1' else 'mở'
        errors_html += f"<details><summary>Người {row['subject_id']} · {row['source_seconds']} giây · nhãn cũ {label}</summary><img src='/asset/{item['file']}' alt='Ảnh đối chiếu lỗi đo'></details>"
    failure_tiles = [item for item in gallery if item['source_id']=='clip_0b63708dc431' and item['frame_index']==96]
    failure_html = ''.join(f"<img src='/asset/{item['file']}' alt='Khung video sinh chưa lấy đủ vùng mắt'>" for item in failure_tiles)
    page = PAGE.replace('__SUMMARY__',summary_html).replace('__ERRORS__',errors_html).replace('__FAILURES__',failure_html)
    (out/'XEM_KE_HOACH_05.html').write_text(page,'utf-8')
    # Asset whitelist includes read-only diagnostic images and the two review cases.
    queue = read(out/'review_case_queue.json')
    queue['diagnostic_images'] = [item['file'] for item in gallery if any(item['source_id']==row['source_id'] and item['frame_index']==int(row['frame_index']) for row in errors)] + [item['file'] for item in failure_tiles]
    save(out/'review_case_queue.json',queue)
    (out/'app').mkdir(exist_ok=True)
    shutil.copy2(root/'tools/feature_review_05.py',out/'app/feature_review_05.py')
    pythonw = root/'.venv/Scripts/pythonw.exe'
    command = f'"{pythonw}" "{out / "app/feature_review_05.py"}" --project "{out}" --open'
    (out/'MO_KE_HOACH_05.vbs').write_text('Set shell = CreateObject("WScript.Shell")\nshell.Run "'+command.replace('"','""')+'", 0, False\n','utf-8')
    shutil.copy2(__file__,out/'detector_v1/report_features_05.py')
    print(json.dumps(dict(comparison_rows=len(comparisons),errors=len(errors),review_cases=2,head_rejections=len(head_rows)),ensure_ascii=False))


if __name__=='__main__':
    main()
