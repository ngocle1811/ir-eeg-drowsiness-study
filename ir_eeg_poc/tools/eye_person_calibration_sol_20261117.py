"""Four locked, offline person-6 calibration diagnostic fits on existing data.

Run from the project root with .venv/Scripts/python.exe -B -m
tools.eye_person_calibration_sol_20261117. No fitting occurs in --verify-only.
"""
import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .alarm_decision_sol_20261117 import DATA, ROOT, errors, load_data, read, sha, table, weights, write
from .eye_current_O_train_20261116 import metric

DEFAULT = ROOT / 'outputs/eye_person_calibration_20261117_run01/experiment'
ARMS = ('other_people', 'other_plus_early6')
TASKS = ('original_threeclass', 'auxiliary_binary')
CUTOFF = 300.0


def now():
    return datetime.now(timezone.utc).isoformat()


def count(indices, y, g, meta):
    return dict(n=len(indices), support_O0_O1_O2=np.bincount(y[indices], minlength=3).tolist(),
                people=sorted(set(g[indices].tolist())), indices=indices.tolist(),
                window_ids=[meta[i]['window_id'] for i in indices])


def split_data(y, g, meta):
    other = np.flatnonzero(g != 6)
    early = np.array([i for i, m in enumerate(meta) if g[i] == 6 and m['end'] <= CUTOFF], int)
    test = np.array([i for i, m in enumerate(meta) if g[i] == 6 and m['history_start'] >= CUTOFF], int)
    purged = np.array([i for i, m in enumerate(meta)
                       if g[i] == 6 and m['end'] > CUTOFF and m['history_start'] < CUTOFF], int)
    assert len(other) == 176
    assert set(other) | set(early) | set(test) | set(purged) == set(range(247))
    assert len(other) + len(early) + len(test) + len(purged) == 247
    assert len(early) > 0 and len(test) > 0 and set(y[g == 6]) == {0, 1}
    trains = dict(other_people=other, other_plus_early6=np.sort(np.r_[other, early]))
    for tr in trains.values():
        assert not set(tr) & set(test) and set(y[tr]) == {0, 1, 2}
    summary = dict(cutoff_s=CUTOFF, other_people=count(other, y, g, meta),
                   early_person6=count(early, y, g, meta), evaluation_person6=count(test, y, g, meta),
                   purged_person6=count(purged, y, g, meta),
                   train_by_arm={arm: count(tr, y, g, meta) for arm, tr in trains.items()})
    return trains, test, purged, summary


def leakage_audit(trains, test, meta):
    """Check full 30-second histories and exact source frame identity across splits."""
    with np.load(DATA / 'data.npz') as a:
        frames, times, actual = [a[k] for k in ('frame_indices', 'sample_times', 'actual_times')]
    assert frames.shape == times.shape == actual.shape == (247, 150)
    for i, m in enumerate(meta):
        assert m['history_start'] == m['end'] - 30 and m['history_end'] == m['end']
        assert np.all(times[i] >= m['history_start']) and np.all(times[i] < m['end'])
        valid_actual = actual[i][np.isfinite(actual[i])]
        assert np.all(valid_actual >= m['history_start']) and np.all(valid_actual < m['end'])
    def identities(ix, array, valid):
        return {(meta[i]['key'], value.item()) for i in ix for value in array[i] if valid(value)}
    checks = []
    for arm, tr in trains.items():
        overlaps = [(meta[i]['window_id'], meta[j]['window_id']) for i in tr for j in test
                    if meta[i]['key'] == meta[j]['key'] and
                    max(meta[i]['history_start'], meta[j]['history_start']) <
                    min(meta[i]['history_end'], meta[j]['history_end'])]
        shared_frames = identities(tr, frames, lambda v: v >= 0) & identities(test, frames, lambda v: v >= 0)
        shared_samples = identities(tr, times, np.isfinite) & identities(test, times, np.isfinite)
        shared_actual = identities(tr, actual, np.isfinite) & identities(test, actual, np.isfinite)
        assert not overlaps and not shared_frames and not shared_samples and not shared_actual
        checks.append(dict(arm=arm, train_test_interval_overlap_pairs=overlaps,
                           shared_source_frames=len(shared_frames), shared_sample_times=len(shared_samples),
                           shared_actual_times=len(shared_actual), train_test_indices_disjoint=True))
    return dict(status='passed', interval_convention='[history_start, history_end)',
                source_identity='source key plus frame index; also sample and actual times', checks=checks,
                scope='no train/evaluation overlap; overlap within either side is retained, so rows are dependent',
                first_evaluation_history_start_s=min(meta[i]['history_start'] for i in test),
                first_evaluation_end_s=min(meta[i]['end'] for i in test))


def targets(y, task):
    return y if task == 'original_threeclass' else (y > 0).astype(int)


def prediction_rows(arm, task, test, y, meta, pb):
    pred = pb.argmax(1) if task == 'original_threeclass' else (pb[:, 1] >= .5).astype(int)
    rows = []
    for i, p, prob in zip(test, pred, pb):
        rows.append(dict(arm=arm, task=task, index=int(i), window_id=meta[i]['window_id'], subject=6,
                         source_key=meta[i]['key'], history_start_s=meta[i]['history_start'],
                         end_s=meta[i]['end'], original_O_label=int(y[i]),
                         task_target=int(y[i] if task == 'original_threeclass' else y[i] > 0),
                         task_prediction=int(p),
                         threeclass_prediction=int(p) if task == 'original_threeclass' else '',
                         alert=int(p > 0),
                         p_O0=float(prob[0]) if task == 'original_threeclass' else '',
                         p_O1=float(prob[1]) if task == 'original_threeclass' else '',
                         p_O2=float(prob[2]) if task == 'original_threeclass' else '',
                         binary_p_O0=float(prob[0]) if task == 'auxiliary_binary' else '',
                         binary_p_alert=float(prob[1]) if task == 'auxiliary_binary' else ''))
    return rows


def summarize(arm, task, tr, test, y, g, pb):
    pred = pb.argmax(1) if task == 'original_threeclass' else (pb[:, 1] >= .5).astype(int)
    err = errors(y[test], pred > 0)
    assert err['support_O0_O1_O2'][2] == 0
    err['O2_missed'] = None
    if task == 'original_threeclass':
        detail = metric(y[test], pred)
        detail['balanced_accuracy_scope'] = 'mean recall of observed O0/O1 only; O2 unassessable'
        detail['macro_f1_scope'] = 'fixed three-label convention, includes zero-support O2; not a primary comparison'
    else:
        cm = np.zeros((2, 2), int)
        np.add.at(cm, ((y[test] > 0).astype(int), pred), 1)
        detail = dict(n=len(test), confusion_matrix=cm.tolist(),
                      class_names=['O0', 'O1_or_O2_auxiliary_alert'],
                      accuracy=float(np.trace(cm) / len(test)),
                      cannot_distinguish_O1_from_O2=True)
    return dict(arm=arm, task=task, train_n=len(tr), train_people=sorted(set(g[tr].tolist())),
                train_support_O0_O1_O2=np.bincount(y[tr], minlength=3).tolist(),
                test_n=len(test), **{k: v for k, v in err.items() if k != 'n'},
                O2_assessable=False, metrics=detail)


def paired_rows(rows):
    pairs = []
    for task in TASKS:
        base = [r for r in rows if r['arm'] == ARMS[0] and r['task'] == task]
        added = [r for r in rows if r['arm'] == ARMS[1] and r['task'] == task]
        for b, a in zip(base, added, strict=True):
            assert (b['index'], b['original_O_label']) == (a['index'], a['original_O_label'])
            truth = int(b['original_O_label'] > 0)
            change = b['alert'] != a['alert']
            pairs.append(dict(task=task, index=b['index'], window_id=b['window_id'],
                              original_O_label=b['original_O_label'],
                              baseline_prediction=b['task_prediction'], calibrated_prediction=a['task_prediction'],
                              baseline_alert=b['alert'], calibrated_alert=a['alert'], alert_changed=int(change),
                              effect='unchanged' if not change else ('fixed' if a['alert'] == truth else 'regressed')))
    return pairs


def comparisons(results, pairs):
    answer = []
    for task in TASKS:
        base, added = [next(r for r in results if r['arm'] == arm and r['task'] == task) for arm in ARMS]
        pp = [p for p in pairs if p['task'] == task]
        answer.append(dict(task=task, calibrated_minus_baseline_O1_missed=added['O1_missed'] - base['O1_missed'],
                           calibrated_minus_baseline_O0_falsealarm=added['O0_falsealarm'] - base['O0_falsealarm'],
                           O1_rescued=sum(p['original_O_label'] == 1 and p['effect'] == 'fixed' for p in pp),
                           O1_lost=sum(p['original_O_label'] == 1 and p['effect'] == 'regressed' for p in pp),
                           O0_fixed=sum(p['original_O_label'] == 0 and p['effect'] == 'fixed' for p in pp),
                           O0_new_falsealarm=sum(p['original_O_label'] == 0 and p['effect'] == 'regressed' for p in pp)))
    return answer


def locked_files(out):
    lock = read(out / 'pre_fit_lock.json')
    for filename, digest in lock['artifact_sha256'].items():
        assert sha(out / filename) == digest, filename
    protocol = read(out / 'protocol.json')
    for filename, digest in protocol['input_sha256'].items():
        assert sha(ROOT / filename) == digest, filename
    assert sha(Path(__file__)) == protocol['script_sha256']
    return lock


def verify(out):
    lock = locked_files(out)
    x, y, g, meta, names = load_data()
    trains, test, purged, splits = split_data(y, g, meta)
    assert read(out / 'splits.json') == splits
    assert read(out / 'leakage_audit.json') == leakage_audit(trains, test, meta)
    assert read(out / 'feature_names.json') == names
    protocol = read(out / 'protocol.json')
    manifest = read(out / 'model_manifest.json')
    events = read(out / 'fit_events.json')
    assert len(manifest) == len(events) == protocol['total_fits'] == 4
    assert [(e['arm'], e['task']) for e in manifest] == [(a, t) for a in ARMS for t in TASKS]
    rows, results, checks = [], [], []
    for e, event in zip(manifest, events, strict=True):
        arm, task = e['arm'], e['task']
        tr = trains[arm]
        assert e['train_indices'] == tr.tolist() and e['test_indices'] == test.tolist()
        assert event['arm'] == arm and event['task'] == task and event['completed_utc']
        assert protocol['locked_utc'] <= lock['locked_utc'] <= event['started_utc'] <= event['completed_utc']
        assert event['pre_fit_lock_sha256'] == sha(out / 'pre_fit_lock.json')
        path = out / e['path']
        assert sha(path) == e['sha256']
        im, sc, model = joblib.load(path)
        target = targets(y[tr], task)
        w = weights(target, g[tr])
        assert e['weights'] == w.tolist()
        assert np.array_equal(im.statistics_, np.nanmedian(x[tr], axis=0), equal_nan=True)
        assert im.strategy == 'median' and model.class_weight is None
        tx = im.transform(x[tr])
        mean = np.average(tx, axis=0, weights=w)
        assert np.allclose(sc.mean_, mean, rtol=1e-12, atol=1e-12)
        assert np.allclose(sc.var_, np.average((tx - mean) ** 2, axis=0, weights=w), rtol=1e-12, atol=1e-12)
        assert np.allclose(sc.n_samples_seen_, w.sum(), rtol=1e-12, atol=1e-12)
        assert model.C == 1. and model.solver == 'lbfgs' and model.max_iter == 2000
        assert model.random_state == 0 and model.tol == 1e-4 and max(model.n_iter_) < 2000
        assert model.classes_.tolist() == ([0, 1, 2] if task == TASKS[0] else [0, 1])
        assert e['classes'] == model.classes_.tolist() and e['n_iter'] == model.n_iter_.tolist()
        pb = model.predict_proba(sc.transform(im.transform(x[test])))
        generated = prediction_rows(arm, task, test, y, meta, pb)
        rows.extend(generated)
        results.append(summarize(arm, task, tr, test, y, g, pb))
        checks.append(dict(arm=arm, task=task, train_only_imputer_weights_scaler=True,
                           reload_exact=e['run_reload_exact'], model_sha256_matches=True,
                           converged=True, n_iter=e['n_iter']))
    with (out / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        saved_rows = list(csv.DictReader(f))
    # Exact round-trip of every float through CSV, not only a tolerance comparison.
    assert len(rows) == len(saved_rows) == 4 * len(test)
    for expected, saved in zip(rows, saved_rows, strict=True):
        assert set(expected) == set(saved)
        for key, value in expected.items():
            if isinstance(value, float):
                assert float(saved[key]) == value, (key, saved[key], value)
            else:
                assert saved[key] == str(value), (key, saved[key], value)
    pairs = paired_rows(rows)
    assert read(out / 'results.json') == results
    assert read(out / 'comparisons.json') == comparisons(results, pairs)
    with (out / 'paired_rows.csv').open(encoding='utf-8-sig', newline='') as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in p.items()} for p in pairs]
    return dict(status='passed', models_checked=4, actual_fit_events=4, prediction_rows=len(rows),
                same_evaluation_indices_all_four=True, original_labels_unchanged=True,
                no_train_evaluation_source_overlap=True, purged_windows=len(purged),
                all_saved_probabilities_reload_exact=True, source_hashes_unchanged=True,
                pre_fit_protocol_and_split_unchanged=True, pre_fit_lock_sha256=sha(out / 'pre_fit_lock.json'),
                person1_excluded=True, no_fits_during_verification=True, checks=checks)


def report(out, splits, results, diffs):
    lines = ['# Chẩn đoán hiệu chỉnh riêng người 6', '',
             'Đã chạy đúng 4 lần huấn luyện trên dữ liệu có sẵn. Hai nhiệm vụ dùng cùng phép chia đã khóa trước khi huấn luyện; không dò tham số hoặc ngưỡng theo kết quả.', '',
             '## Kết quả cần đọc trước', '',
             'O0/O1/O2 là ba nhãn quan sát gốc. Bỏ sót O1 ở đây nghĩa là cửa sổ có nhãn O1 nhưng mô hình chọn O0 (không cảnh báo); báo nhầm O0 nghĩa là nhãn O0 nhưng mô hình bật cảnh báo. Nhị phân chỉ là nhiệm vụ phụ O0 so với O1 hoặc O2, không tạo nhãn quan sát mới.', '',
             '| Nhiệm vụ | Dữ liệu huấn luyện | Số cửa sổ huấn luyện | Bỏ sót O1 / 12 | Báo nhầm O0 / 18 |',
             '|---|---|---:|---:|---:|']
    labels = dict(other_people='Chỉ người khác', other_plus_early6='Người khác + đầu người 6')
    tasks = dict(original_threeclass='Ba lớp gốc', auxiliary_binary='Nhị phân phụ')
    for r in results:
        lines.append(f"| {tasks[r['task']]} | {labels[r['arm']]} | {r['train_n']} | {r['O1_missed']} | {r['O0_falsealarm']} |")
    for d in diffs:
        delta, false = d['calibrated_minus_baseline_O1_missed'], d['calibrated_minus_baseline_O0_falsealarm']
        if delta < 0:
            finding = (f"bổ sung nhãn đầu người 6 làm số bỏ sót O1 giảm {-delta} cửa sổ. "
                       'Kết quả phù hợp với khả năng khác biệt riêng người có góp phần vào lỗi, '
                       'nhưng chưa chứng minh nguyên nhân: lượng dữ liệu, trọng số và diễn biến theo thời gian cũng thay đổi.')
        elif delta == 0:
            finding = ('bổ sung nhãn đầu người 6 không giảm số bỏ sót O1. '
                       'Chẩn đoán cố định này chưa cung cấp bằng chứng giảm lỗi do hiệu chỉnh theo người; '
                       'không đủ để bác bỏ mọi dạng khác biệt giữa người.')
        else:
            finding = (f"bổ sung nhãn đầu người 6 làm bỏ sót O1 tăng {delta} cửa sổ. "
                       'Không có bằng chứng cải thiện theo cách hiệu chỉnh đã khóa; không đủ để bác bỏ mọi dạng khác biệt giữa người.')
        lines += ['', f"**{tasks[d['task']]}:** {finding} Chênh lệch báo nhầm O0 (sau trừ trước) là {false:+d} cửa sổ."]
    lines += ['', '**Không có O2 ở người 6**, cả phần đầu lẫn phần đánh giá. Không thể đánh giá khả năng nhận ra hoặc bỏ sót O2; giá trị O2_missed được ghi `null`, không diễn giải thành 0 lỗi trên O2.', '',
              '## Phép chia và cửa sổ bị loại', '',
              'Một cửa sổ dùng 30 giây lịch sử để dự đoán nhãn ở đoạn cuối. Mốc 300 giây được chốt trước kết quả. Chỉ đưa đầu người 6 có `end <= 300` vào huấn luyện; chỉ đánh giá người 6 có `history_start >= 300`, tương ứng `end >= 330`.', '',
              '| Phần dữ liệu | Số cửa sổ | Số nhãn O0 / O1 / O2 |', '|---|---:|---|']
    for key, title in [('other_people', 'Người khác: 2, 4, 7, 9, 11'), ('early_person6', 'Đầu người 6'),
                       ('evaluation_person6', 'Đánh giá cuối người 6, chung cả 4 mô hình'), ('purged_person6', 'Loại ở ranh giới')]:
        part = splits[key]
        lines.append(f"| {title} | {part['n']} | {' / '.join(map(str, part['support_O0_O1_O2']))} |")
    lines += ['', 'Huấn luyện có bổ sung gồm 213 cửa sổ, với O0/O1/O2 lần lượt 79/52/82. `purged_windows.csv` ghi đủ 4 cửa sổ bị loại: S06:w060, S06:w062, S06:w063, S06:w064. Những cửa sổ này kết thúc sau 300 giây nhưng vẫn dùng lịch sử trước 300 giây.', '',
              'Đã kiểm tra không trùng khoảng lịch sử 30 giây, không trùng mã khung hình, thời điểm lấy mẫu hoặc thời điểm nguồn thực tế giữa huấn luyện và đánh giá, tính theo cùng mã video nguồn. Các cửa sổ trong cùng một phía vẫn có thể trùng lịch sử; vì vậy 30 cửa sổ đánh giá không phải 30 quan sát độc lập.', '',
              '## Ma trận nhầm lẫn ba lớp gốc', '',
              'Hàng là nhãn thật, cột là nhãn dự đoán, thứ tự O0/O1/O2. O1 dự đoán thành O2 là sai lớp nhưng vẫn bật cảnh báo, nên không tính là bỏ sót O1 theo định nghĩa trên.']
    for r in results:
        if r['task'] != TASKS[0]:
            continue
        lines += ['', f"**{labels[r['arm']]}**", '', '| Thật \\ Dự đoán | O0 | O1 | O2 |', '|---|---:|---:|---:|']
        for c, row in enumerate(r['metrics']['confusion_matrix']):
            lines.append(f"| O{c} | {' | '.join(map(str, row))} |")
    lines += ['', 'Ma trận nhị phân riêng nằm trong `results.json`; nó không phân biệt O1 với O2. Các số đo ba lớp vẫn dùng hàm `metric` có sẵn. Độ chính xác cân bằng chỉ lấy trung bình mức nhận đúng của O0 và O1 vì không có nhãn thật O2; trung bình F1 ba lớp có quy ước lớp O2 không có mẫu, không dùng để chọn mô hình.', '',
              '## Ý nghĩa và giới hạn', '',
              'Nhánh chỉ người khác huấn luyện trên 5 người và đánh giá người 6 chưa có trong huấn luyện, tương ứng một lượt giữ nguyên một người ngoài tập học (leave-one-person-out, LOPO), nhưng chỉ báo cáo đoạn cuối đã chốt. Nhánh bổ sung là chẩn đoán có giám sát: cần nhãn thật của 37 cửa sổ đầu người 6. Đây không phải khả năng tự thích nghi khi triển khai mà không có nhãn.', '',
              'Đây là dữ liệu phát triển đã dùng lại và câu hỏi được đặt sau khi biết người 6 từng bị bỏ sót O1. Kết quả chỉ mô tả đoạn cuối của một người trong một bản ghi; không thay thế điểm tổng trên 247 cửa sổ hoặc chứng minh hiệu quả trên người mới. Việc thêm dữ liệu còn đổi trọng số huấn luyện, không cô lập riêng cơ chế khác biệt giữa người. Không suy ra số đợt báo nhầm mỗi giờ, độ sớm cảnh báo hay hiệu quả triển khai.', '',
              'Không sinh video, thêm nhãn, tải dữ liệu lên hoặc dùng người 1. Không lặp lại thử nghiệm học trước bằng dữ liệu tổng hợp đã thất bại. Chưa thay đổi mô hình triển khai hay kết quả đánh giá trước đó.', '',
              '## Cách huấn luyện và kiểm tra', '',
              'Dùng nguyên 16 đặc trưng thống kê từ chuỗi mắt gốc (`raw16`), mỗi cửa sổ 150 mẫu trong 30 giây. Giá trị thiếu được điền bằng trung vị chỉ từ phần huấn luyện. Trọng số tính từ phần huấn luyện: ban đầu mỗi cửa sổ có trọng số nghịch đảo số cửa sổ của người đó; sau đó cân tổng trọng số giữa các lớp của từng nhiệm vụ và chuẩn hóa tổng bằng số mẫu. Bước cân lớp có thể thay đổi lại tổng trọng số của từng người.', '',
              'Cùng trọng số đó dùng cho chuẩn hóa đặc trưng (StandardScaler: trừ trung bình, chia độ lệch chuẩn) và hồi quy logistic. Mỗi mô hình cố định `C=1`, `solver=lbfgs`, `max_iter=2000`, `tol=0.0001`, `random_state=0`, không cân lớp lần nữa trong mô hình. Ba lớp chọn lớp có xác suất lớn nhất; nhị phân bật cảnh báo ở xác suất từ 0,5. Xác suất này chưa được kiểm chứng là xác suất rủi ro thực tế.', '',
              '`protocol.json`, phép chia, danh sách loại và kiểm tra trùng nguồn được ghi và khóa bằng mã băm SHA-256 (dấu kiểm tra nội dung tệp) trước lần huấn luyện đầu. `fit_events.json` có đúng 4 sự kiện huấn luyện; `model_manifest.json` chứa chỉ số dữ liệu, trọng số và mã băm mô hình. Đã nạp lại cả 4 mô hình và khớp chính xác mọi xác suất lưu trong `predictions.csv`; `verification.json` ghi kết quả. `paired_rows.csv` đối chiếu từng cửa sổ giữa hai nhánh, `comparisons.json` ghi chênh lệch lỗi.', '',
              '## Chạy lại', '', 'Từ `D:\\test_cam\\ir_eeg_poc`, kiểm tra lại mà không huấn luyện:', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe -B -m tools.eye_person_calibration_sol_20261117 --verify-only', '```', '',
              'Để chạy lại đúng 4 lần huấn luyện, dùng thư mục con mới; lệnh từ chối ghi đè thư mục đã tồn tại:', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe -B -m tools.eye_person_calibration_sol_20261117 --out outputs/eye_person_calibration_20261117_run01/experiment/rerun01', '```', '',
              'Đọc bảng lỗi và giới hạn trước khi tích hợp kết luận. Nếu muốn kiểm chứng trên người mới, cần một đánh giá độc lập được chốt trước; báo cáo hiện tại không thực hiện bước đó.']
    (out / 'KET_QUA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(out):
    out = out.resolve()
    assert out == DEFAULT.resolve() or DEFAULT.resolve() in out.parents, 'Output outside assigned experiment scope'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'models').mkdir()
    x, y, g, meta, names = load_data()
    trains, test, purged, splits = split_data(y, g, meta)
    audit = leakage_audit(trains, test, meta)
    inputs = [DATA / 'data.npz', DATA / 'windows.json',
              ROOT / 'tools/alarm_decision_sol_20261117.py', ROOT / 'tools/eye_current_O_train_20261116.py',
              ROOT / 'tools/prepare_eye_learning_20261116.py', ROOT.parent / 'AGENTS.md']
    protocol = dict(locked_utc=now(), written_before_all_four_fits=True, total_fits=4,
                    question='Does supervised early person-6 calibration change later O1 misses?',
                    input_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else '../AGENTS.md': sha(p) for p in inputs},
                    script_sha256=sha(Path(__file__)), person6_cutoff_s=CUTOFF,
                    train_arms=dict(other_people='all subject != 6, expected 176 windows',
                                    other_plus_early6='same other people plus person6 end <= 300 seconds'),
                    common_evaluation='person6 history_start >= 300 seconds, hence end >= 330 seconds',
                    purge='person6 end > 300 and history_start < 300; excluded from both arms and evaluation',
                    leakage_policy='no common source interval, frame identity or sampling/actual time across train/test',
                    within_split_overlap='retained; correlated windows, not independent observations',
                    original_labels='immutable O0/O1/O2; person1 excluded', tasks=list(TASKS),
                    feature='unchanged 16 raw statistics over preceding 30 seconds',
                    imputer='training-only unweighted median',
                    weights='training-only inverse person count then equal total per task class then sum=n_train',
                    scaler='training-only StandardScaler.fit(sample_weight=weights)',
                    logistic=dict(C=1., solver='lbfgs', max_iter=2000, tol=1e-4, random_state=0, class_weight=None),
                    decision=dict(original_threeclass='argmax O0/O1/O2; alert if predicted class > 0',
                                  auxiliary_binary='train O0 versus O1/O2; alert iff p_alert >= 0.5'),
                    selection='none; exactly 4 fits; no tuning, no thresholds selected from evaluation',
                    O1_miss_definition='true O1 predicted no alert; O1->O2 is class error but not missed alert',
                    O2_policy='no true O2 in person6: cannot assess O2; O2_missed=null',
                    interpretation='descriptive supervised diagnostic; not new-person LOPO after adding person6 labels; not deployable unlabeled adaptation',
                    cannot_replace='existing all247 results, independent evaluation or prospective deployment evidence',
                    restrictions=['no new video', 'no new labels', 'no upload', 'no person1',
                                  'no HTML', 'no synthetic pretraining', 'no subagents'],
                    versions=dict(python=sys.version, executable=sys.executable, numpy=np.__version__,
                                  sklearn=sklearn.__version__, joblib=joblib.__version__, platform=platform.platform()))
    write(out / 'protocol.json', protocol)
    write(out / 'splits.json', splits)
    write(out / 'feature_names.json', names)
    write(out / 'leakage_audit.json', audit)
    purged_rows = [dict(index=int(i), window_id=meta[i]['window_id'], subject=6, source_key=meta[i]['key'],
                        history_start_s=meta[i]['history_start'], end_s=meta[i]['end'], original_O_label=int(y[i]),
                        reason='end>300 and history_start<300; crosses locked calibration boundary') for i in purged]
    table(out / 'purged_windows.csv', purged_rows,
          ['index', 'window_id', 'subject', 'source_key', 'history_start_s', 'end_s', 'original_O_label', 'reason'])
    membership = []
    for i, m in enumerate(meta):
        role = ('other_people_train' if g[i] != 6 else 'common_evaluation' if i in test
                else 'purged_boundary' if i in purged else 'early6_calibration_train')
        membership.append(dict(index=i, window_id=m['window_id'], subject=int(g[i]), source_key=m['key'],
                               history_start_s=m['history_start'], end_s=m['end'], original_O_label=int(y[i]), role=role))
    table(out / 'split_membership.csv', membership)
    artifacts = ['protocol.json', 'splits.json', 'feature_names.json', 'leakage_audit.json',
                 'purged_windows.csv', 'split_membership.csv']
    write(out / 'pre_fit_lock.json', dict(locked_utc=now(), no_models_fitted_yet=True,
                                         artifact_sha256={p: sha(out / p) for p in artifacts}))
    rows, results, manifest, events = [], [], [], []
    print('Protocol and split locked before fits; train sizes', [len(trains[a]) for a in ARMS],
          'common test', len(test), 'purged', len(purged), flush=True)
    for arm in ARMS:
        tr = trains[arm]
        for task in TASKS:
            locked_files(out)
            target = targets(y[tr], task)
            w = weights(target, g[tr])
            event = dict(arm=arm, task=task, started_utc=now(), completed_utc=None,
                         pre_fit_lock_sha256=sha(out / 'pre_fit_lock.json'))
            events.append(event)
            write(out / 'fit_events.json', events)
            im = SimpleImputer(strategy='median').fit(x[tr])
            tx = im.transform(x[tr])
            sc = StandardScaler().fit(tx, sample_weight=w)
            model = LogisticRegression(**protocol['logistic']).fit(sc.transform(tx), target, sample_weight=w)
            assert max(model.n_iter_) < 2000, 'No parameter change or retry allowed on nonconvergence'
            event['completed_utc'] = now()
            write(out / 'fit_events.json', events)
            pb = model.predict_proba(sc.transform(im.transform(x[test])))
            path = out / 'models' / f'{arm}_{task}.joblib'
            joblib.dump((im, sc, model), path)
            ri, rs, rm = joblib.load(path)
            assert np.array_equal(pb, rm.predict_proba(rs.transform(ri.transform(x[test]))))
            manifest.append(dict(arm=arm, task=task, path=str(path.relative_to(out)), sha256=sha(path),
                                 train_indices=tr.tolist(), test_indices=test.tolist(),
                                 weights=w.tolist(), classes=model.classes_.tolist(), n_iter=model.n_iter_.tolist(),
                                 run_reload_exact=True))
            rows.extend(prediction_rows(arm, task, test, y, meta, pb))
            results.append(summarize(arm, task, tr, test, y, g, pb))
            print('Completed', arm, task, 'iterations', model.n_iter_.tolist(), flush=True)
    table(out / 'predictions.csv', rows)
    pairs = paired_rows(rows)
    table(out / 'paired_rows.csv', pairs)
    diffs = comparisons(results, pairs)
    write(out / 'comparisons.json', diffs)
    write(out / 'results.json', results)
    write(out / 'model_manifest.json', manifest)
    checked = verify(out)
    write(out / 'verification.json', checked)
    report(out, splits, results, diffs)
    print(json.dumps(dict(output=str(out), status=checked['status'], fits=len(events), comparisons=diffs), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify(args.out.resolve()), ensure_ascii=False))
    else:
        run(args.out)
