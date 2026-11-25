"""Render the guided review page without changing inference or research labels."""
import json
import re
import hashlib
from pathlib import Path


def render_review(payload, output):
    rows = payload['rows']
    tasks = []
    for row in rows:
        if row.get('label') == 'closed' and row.get('label_scope') == 'exact_historical_pair_frame':
            tasks.append(dict(id=f"frame:{row['source_id']}:{row['frame_index']}",
                source_id=row['source_id'], frame=row['frame_index'], kind='frame',
                title=f"Kiểm vùng mắt {len(tasks)+1} · người {row['source_id'].split('-')[0]} · {row['source_seconds']:.3f} giây",
                question='Nhìn ảnh gốc để nhận xét mắt. Sau đó kiểm điểm vàng có bám mí và so ba cách cắt ảnh mắt. Đây là một khung cần kiểm; không dùng nó để kết luận cả đoạn.',
                example='Ví dụ cách viết, không phải đáp án: “Hai mắt có vẻ khép. Điểm vàng ở mắt bên phải màn hình nằm cao hơn mí. Ảnh cắt mới có nhiều vùng da hơn ảnh cắt cũ.”'))
    guidance = {
        'R04': ('Người thật · xem quanh lần khép mắt', 'Xem vùng trước, trong và sau lần khép mắt. Đánh dấu lúc cả hai mắt nhìn rõ và lúc không chắc. Sự kiện cũ đã được duyệt; nhận xét mới không tự ghi đè kết quả cũ.'),
        'S03': ('Quay đầu · đoạn thứ nhất', 'Khi đầu quay, còn nhìn rõ cả hai khe mắt không? Nếu mắt bên xa bị che, ghi “chỉ rõ một mắt” và “không xác định được cả hai”, không đoán là nhắm.'),
        'S04': ('Quay đầu · đoạn thứ hai', 'Kiểm mắt ở phía xa khi đầu quay. Xem điểm vàng có còn bám đúng mí hay nằm trên da. Không lấy việc máy vẫn vẽ điểm làm bằng chứng mắt nhìn rõ.'),
        'S05': ('Nhìn xuống · có còn thấy khe mắt?', 'Phân biệt mắt nhắm với mắt bị che bởi góc nhìn xuống. Nếu không thấy rõ khe mắt, chọn “không xác định được”, không buộc chọn mở hoặc nhắm.'),
        'S06': ('Đoạn bị bỏ khung · trước và sau chỗ gián đoạn', 'Video này bị bỏ một số khung, không phải bằng chứng mắt bị che thật. Xem trước và sau dòng báo thiếu khung; lưu hai khoảng riêng, không nối thành một lần nhắm liên tục.'),
        'R11': ('Người thật · đoạn 11-1', 'Xem cả chuỗi, dừng ở lúc mắt đổi trạng thái. Ghi từng khoảng mở, nhắm hoặc không rõ riêng. Không kéo nhãn của một ảnh sang cả đoạn.'),
        'R02': ('Người thật · đoạn 2-1', 'Xem cả chuỗi, dừng ở lúc mắt đổi trạng thái. Kiểm thêm ảnh cắt và vị trí điểm mí tại những khung bạn thấy không khớp.'),
        'S01': ('Video sinh · kiểm trạng thái mắt', 'Tự xem mắt thực sự đang mở hay nhắm trong video. Hai lần xác nhận ảnh cắt cũ không có nghĩa toàn bộ đoạn đã có nhãn mắt.'),
        'S02': ('Video sinh · kiểm chuyển động mí', 'Xem lúc mí bắt đầu khép và mở lại. Nếu không rõ hoặc chuyển động bất thường, ghi đúng điều bạn thấy, không dựa vào yêu cầu tạo video.'),
    }
    by_id = {s['id']: s for s in payload['segments']}
    for sid in ('R04', 'S03', 'S04', 'S05', 'S06', 'R11', 'R02', 'S01', 'S02'):
        if sid not in by_id:
            continue
        segment = by_id[sid]
        title, question = guidance[sid]
        tasks.append(dict(id=sid, kind='segment', source_id=segment['source_id'],
            start=segment['start'], end=segment['end'], title=title, question=question,
            example='Ví dụ cách viết, không phải đáp án: “Ở khoảng vừa chọn, mắt bên trái màn hình thấy rõ; mắt bên phải bị che khi quay đầu nên tôi không xác định được cả hai mắt mở hay nhắm.”'))
    proposals_path = Path(output).parent/'assisted_review/proposals.json'
    assisted = json.loads(proposals_path.read_text('utf-8')) if proposals_path.exists() else None
    if assisted:
        assisted['source_sha256'] = hashlib.sha256(proposals_path.read_bytes()).hexdigest()
        full_rows_path = Path(output).parent/'frame_results.json'
        full_rows = json.loads(full_rows_path.read_text('utf-8')) if full_rows_path.exists() else rows
        index = {(r['source_id'], r['frame_index']): r for r in full_rows}
        for proposal in assisted['items']:
            proposal['evidence'] = [{k: index[(proposal['source_id'], frame)].get(k)
                                    for k in ('source_id', 'frame_index', 'source_seconds', 'capture_seconds',
                                              'pts_ticks', 'time_base', 'source_sha256', 'source_image')}
                                   for frame in proposal['frames']]
            proposal['evidence_sheet'] = ('assisted_review/five_frame_comparisons.jpg' if proposal['scope']=='exact_frame'
                                          else f"assisted_review/{proposal['task_id']}_all_source_frames.jpg")
        lines = ['# Nhận xét Codex để người dùng xem lại', '',
                 'Đây là đề xuất máy, chưa có xác nhận của bạn. Mở XEM_KET_QUA.html để đồng ý, sửa hoặc ghi chưa chắc.', '',
                 assisted['observation_method'], '', assisted['timing_policy'], '']
        for proposal in assisted['items']:
            task = next(t for t in tasks if t['id']==proposal['task_id'])
            lines.extend([f"## {task['title']}", '', proposal['note'], '', 'Cần bạn đối chiếu: '+proposal['check'], '',
                          f"[Mở ảnh dẫn chứng](XEM_KET_QUA.html?source={proposal['source_id']}&frame={proposal['frames'][0]})", ''])
        Path(output).with_name('NHAN_XET_CODEX.md').write_text('\n'.join(lines), 'utf-8')
    payload = dict(payload, tasks=tasks, review_version=1, assisted_review=assisted)
    template = Path(__file__).with_name('templates').joinpath('pfld_eye_review.html').read_text('utf-8')
    encoded = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
    Path(output).write_text(template.replace('__DATA__', encoded), 'utf-8')


def upgrade_existing(output):
    """Use the already delivered payload; never rerun scoring or annotation."""
    output = Path(output)
    original = output.read_text('utf-8')
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', original, re.S)
    if not match:
        raise ValueError('Missing existing report payload')
    backup = output.with_name('XEM_KET_QUA_truoc_huong_dan.html')
    if not backup.exists():
        backup.write_text(original, 'utf-8')
    render_review(json.loads(match.group(1)), output)


if __name__ == '__main__':
    import sys
    upgrade_existing(sys.argv[1])
