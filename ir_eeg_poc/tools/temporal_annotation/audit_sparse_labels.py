"""Read-only audit and review queue; never creates or completes annotations."""
import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def merged(ranges):
    out = []
    for a, b in sorted(ranges, key=lambda ab: (ab[0], ab[1])):
        if out and a <= out[-1][1]:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    bundle = args.bundle.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    dbpath = bundle / 'work/annotations.sqlite3'
    with sqlite3.connect(dbpath.as_uri() + '?mode=ro', uri=True) as source:
        # SQLite backup gives a consistent snapshot even if the app is running.
        with sqlite3.connect(args.out / 'source_snapshot.sqlite3') as snapshot:
            source.backup(snapshot)
    with sqlite3.connect(args.out / 'source_snapshot.sqlite3') as db:
        integrity = db.execute('pragma integrity_check').fetchone()[0]
        rows = [(k, json.loads(b)) for k, b in db.execute('select kind,body from records')]
        meta = {k: json.loads(b) for k, b in db.execute('select key,body from meta')}
        submissions = [json.loads(b) for b, in db.execute('select body from submissions')]
    manifest = json.loads((bundle / 'dataset/manifest.json').read_text('utf-8'))
    ratings = [r for k, r in rows if k == 'rating' and r.get('scale_type') == 'observation']
    issues = []
    key_counts = Counter(r['task_id'] for r in ratings)
    if any(n > 1 for n in key_counts.values()):
        issues.append('Duplicate observation task IDs')
    if meta['identity']['dataset_hash'] != manifest['dataset_hash']:
        issues.append('Database/manifest identity mismatch')
    summary, queue, missing = [], [], []
    for s in manifest['sessions']:
        sid, duration = s['id'], s['duration']
        rs = [r for r in ratings if r['session_id'] == sid]
        expected = {f'{sid}:w{i:03}': (i * 5, (i + 1) * 5) for i in range(math.floor(duration / 5))}
        by_task = {r['task_id']: r for r in rs}
        for r in rs:
            expected_range = expected.get(r['task_id'])
            if expected_range != (r['target_start'], r['target_end']):
                issues.append(f"Invalid task/range: {r['task_id']}")
            if r['value'] not in ('O0', 'O1', 'O2', 'unknown', None):
                issues.append(f"Invalid value: {r['task_id']}")
        absent = [ab for task, ab in expected.items() if task not in by_task]
        draft = [r for r in rs if r['status'] == 'draft']
        completed = [r for r in rs if r['status'] == 'completed']
        counts = Counter(r['value'] for r in completed)
        strong = merged([(max(0, r['target_start'] - 10), min(duration, r['target_end'] + 10))
                         for r in rs if r['value'] == 'O2' or r.get('needs_review')])
        all_priority = merged(strong + [(max(0, r['target_start'] - 5), min(duration, r['target_end'] + 5))
                                       for r in rs if r['value'] == 'O1'])
        tm = json.loads((bundle / f'dataset/{sid}.json').read_text('utf-8'))
        for a, b in all_priority:
            related = [r for r in rs if r['target_start'] < b and r['target_end'] > a]
            gaps = [g for g in tm['missing_ranges'] if g['start'] < b and g['end'] > a]
            queue.append(dict(session_id=sid, role=s['role'], start=a, end=b,
                              priority=1 if any(x < b and y > a for x, y in strong) else 2,
                              trigger_tasks=[r['task_id'] for r in related if r['value'] in ('O1', 'O2') or r.get('needs_review')],
                              missing_tasks=[t for t, (x, y) in expected.items() if x < b and y > a and t not in by_task],
                              source_gap_count=len(gaps), max_source_gap_seconds=max([g['duration'] for g in gaps], default=0),
                              status='pending_visual_review', annotation_created=False))
        # Deterministic O0 controls spread across early/middle/late session.
        # These are a spot check, not evidence of complete coverage.
        controls = []
        for part in range(3):
            eligible = [r for r in completed if r['value'] == 'O0'
                        and duration * part / 3 <= r['target_start'] < duration * (part + 1) / 3
                        and not any(a < r['target_end'] and b > r['target_start'] for a, b in all_priority)]
            if eligible:
                r = min(eligible, key=lambda x: hashlib.sha256(x['task_id'].encode()).hexdigest())
                controls.append(r['task_id'])
                queue.append(dict(session_id=sid, role=s['role'], start=r['target_start'], end=r['target_end'],
                                  priority=3, reason='O0_spot_check_outside_priority_regions', status='pending_visual_review', annotation_created=False))
        missing.append(dict(session_id=sid, role=s['role'], absent_ranges=merged(absent),
                            draft_tasks=[r['task_id'] for r in draft]))
        summary.append(dict(session_id=sid, role=s['role'], total=len(expected), completed=len(completed),
                            absent=len(absent), draft=len(draft), O0=counts['O0'], O1=counts['O1'], O2=counts['O2'],
                            unknown=counts['unknown'], priority_seconds=sum(b-a for a,b in all_priority),
                            priority_regions=len(all_priority), control_tasks=controls,
                            flagged=[r for r in rs if r.get('needs_review')]))
    pilot = [s for s in summary if s['role'] == 'pilot']
    totals = {k: sum(s[k] for s in pilot) for k in ['total', 'completed', 'absent', 'draft', 'O0', 'O1', 'O2', 'priority_seconds', 'priority_regions']}
    result = dict(audited_at_utc=datetime.now(timezone.utc).isoformat(), source=str(dbpath),
                  snapshot_sha256=hashlib.sha256((args.out/'source_snapshot.sqlite3').read_bytes()).hexdigest(),
                  dataset_hash=manifest['dataset_hash'], sqlite_integrity=integrity, structural_issues=issues,
                  observation_locked=meta.get('observation_locked', False),
                  record_kinds=dict(Counter(k for k, r in rows)), sessions=summary, pilot_totals=totals,
                  submissions=[dict(id=s['id'], phase=s['phase'], exported_at=s['exported_at'], progress=s['progress']) for s in submissions],
                  semantic_label_accuracy='not_evaluated', source_database_opened_read_only=True)
    def write(name, obj):
        (args.out/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    write('audit.json', result)
    write('missing_ranges.json', missing)
    write('review_queue.json', dict(note='Review selection only, not event annotations or reviewed coverage. Seconds use source timeline.',
                                   policy='O2/flag +/-10s; O1 +/-5s; union overlaps; O0 controls in thirds when available. KSS not used.',
                                   regions=sorted(queue, key=lambda x:(x['role'] != 'pilot', x['priority'], x['session_id'], x['start']))))
    lines = ['# Kiểm tra nhãn đang lưu — 08/11/2026', '',
             f'Nguồn: `{dbpath}`. Đọc bằng kết nối chỉ đọc và lưu bản chụp SQLite nhất quán; không thay nhãn gốc.', '',
             '**Kết luận:** cách ưu tiên sự kiện nổi bật là phù hợp với protocol_v0, nhưng kho chưa đủ mức cho mọi đoạn 5 giây. Chưa thể kết luận các mức đúng về nội dung chỉ từ file.', '',
             '| Phiên | Đã hoàn thành / tổng | O0 | O1 | O2 | Chưa có bản ghi | Nháp |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for s in pilot:
        lines.append(f"| {s['session_id']} | {s['completed']}/{s['total']} | {s['O0']} | {s['O1']} | {s['O2']} | {s['absent']} | {s['draft']} |")
    lines += ['', f"Tổng: {totals['completed']}/{totals['total']} đoạn hoàn thành; {totals['absent']} chưa có bản ghi và {totals['draft']} nháp. S07 là luyện tập, không cộng vào bảng.",
              '', f"Có {totals['O2']} đoạn O2 và {totals['O1']} đoạn O1. Danh sách rà gộp {totals['priority_regions']} khoảng, tổng {totals['priority_seconds']/60:.2f} phút trên gần 60 phút của sáu phiên, chưa tính mẫu kiểm O0. Đây là thời lượng video, không phải ước lượng công chấm.",
              '', 'Chưa có bản ghi sự kiện hoặc phạm vi đã rà trong bản chụp này. Bản mức chưa khóa. Các vùng trống là chưa biết; không điền mặc định O0 hoặc không sự kiện.',
              '', '## Tệp dùng ngay', '',
              '- `audit.json`: số đếm, nguồn, trạng thái lưu và kiểm cấu trúc.',
              '- `missing_ranges.json`: khoảng chưa có nhãn mức và đoạn còn nháp; đơn vị giây nguồn.',
              '- `review_queue.json`: khoảng cần xem, chưa phải sự kiện được phát hiện.',
              '- `source_snapshot.sqlite3`: bản chụp để đối chiếu; không thay kho người chấm.', '',
              '## Quy trình đề xuất', '',
              '1. Giữ nhãn đã có. Nếu dùng bộ nhãn thưa để thăm dò, ghi rõ phạm vi thiếu và chỉ học/đo trên đoạn có nhãn phù hợp. Nếu cần hoàn thành lượt mức theo quy trình cũ, bổ sung các đoạn thiếu rồi khóa bản mức. Có thể thêm thao tác gán cùng mức cho một dải đã xem, nhưng phải xác nhận dải và lưu lịch sử; không suy nhãn cho những đoạn chưa quan sát.',
              '2. Tạo lượt trợ lý hỗ trợ riêng: rà O2 và đoạn cần xem lại cùng 10 giây mỗi phía; sau đó O1 cùng 5 giây mỗi phía. Gộp khoảng chồng nhau. Nếu dấu hiệu còn tiếp diễn ở biên, mở rộng đến khi thấy bắt đầu/kết thúc hoặc đến biên video. Những khoảng này chỉ phục vụ thứ tự xem, không tự gán mức cho hàng xóm.',
              '3. Tận dụng điểm mắt/môi và góc đầu sẵn có để gợi ý mắt khép dài, mở miệng giống ngáp, chuyển động đầu. EAR là tỷ lệ mở mắt, MAR là tỷ lệ mở miệng; cả hai chỉ là số đo hình học. Ngưỡng phải thử trên ảnh thực tế, không dùng chúng làm đáp án. Không nối sự kiện xuyên khoảng mất khung và không dùng dữ liệu thưa theo giây để xác định biên chớp mắt.',
              '4. Trợ lý xem chuỗi ảnh gốc ở đoạn ứng viên và quanh biên, ghi nháp riêng có nguồn AI. Chỉ lưu sự kiện xác nhận khi có đủ bằng chứng; mắt nhỏ/mờ/che khuất hoặc động tác khó phân biệt phải giữ chưa chắc. Gật đầu và ngáp cần diễn biến, không kết luận từ một ảnh. Nhãn AI không được mang tên người A/B hoặc dùng làm người chấm độc lập.',
              '5. Giữ kiểm tra O0 rải ở đầu/giữa/cuối mỗi phiên và quét gợi ý toàn phiên để tìm bỏ sót. Nếu mẫu O0 phát hiện sự kiện đáng kể, mở rộng rà vùng lân cận và lấy thêm mẫu ngoài vùng ưu tiên. Rà chọn lọc không đo được tỷ lệ bỏ sót toàn bộ, không tạo một bộ nhãn âm tính đầy đủ.',
              '6. Lưu riêng: sự kiện, phạm vi thực sự đã rà, nguồn gợi ý, người/trợ lý duyệt, độ chắc chắn, ranh giới và phiên bản. Xuất “rà chọn lọc” có tiến độ riêng; không đánh dấu đã rà toàn phiên chỉ để vượt điều kiện nộp cuối của công cụ cũ.', '',
              '## KSS và giới hạn sử dụng', '',
              'KSS (Karolinska Sleepiness Scale) là điểm buồn ngủ người tham gia tự báo; mức O0/O1/O2 là mô tả quan sát từng đoạn. KSS thấp không chứng minh mọi đoạn đều không có biểu hiện; O0 không chứng minh chắc chắn tỉnh. Để ưu tiên có thể dùng bối cảnh phiên, nhưng không suy nhãn sự kiện hoặc thay mức quan sát từ KSS. Danh sách rà hiện tại không dùng KSS.',
              '', 'Nếu dùng bộ này đánh giá hệ thống phát hiện sự kiện trên toàn video, cần tập được rà đầy đủ. Nếu dùng nhãn hỗ trợ để học thử, có thể dùng phần đã duyệt và giữ phần khác là chưa biết. Nếu cần đo mọi chớp mắt hoặc tỷ lệ thời gian mắt khép (PERCLOS), riêng nhãn mắt khép dài không đủ: phải có trạng thái mắt theo thời gian và thời gian nhìn được.',
              '', 'Lượt rà có xem điểm tự báo, kết quả mô hình hoặc gợi ý của AI là lượt có hỗ trợ, không nên gọi là lượt chấm độc lập ban đầu.']
    (args.out/'BAO_CAO.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(totals=totals, structural_issues=issues, output=str(args.out.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
