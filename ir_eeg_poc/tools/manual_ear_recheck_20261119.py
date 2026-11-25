"""Exact-frame replacement with supplied manual eyelid coordinates, not corner-only EyeCropNet.

Run from ir_eeg_poc: .venv/Scripts/python.exe -m tools.manual_ear_recheck_20261119
Never overwrite the existing champion, its sources, or the ONNX delivery.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from .alarm_decision_sol_20261117 import weights
from .eye_current_O_train_20261116 import statistics
from .prepare_eye_learning_20261116 import acceptable, bounds, measure

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/eye_learning_20261117_run02/current_O_final'
BASE = ROOT / 'outputs/eye_alarm_20261117_run01/decision'
LOC = ROOT / 'outputs/eye_crop_localizer_20261115_run01'
REVIEW = ROOT / 'outputs/landmark_audit/20261027_full/visual_review.json'
DEFAULT = ROOT / 'outputs/manual_ear_recheck_20261119_run01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')


def table(path, rows):
    if rows:
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows([clean(row) for row in rows])


def metric(labels, prob):
    y = labels > 0; pred = prob >= .5
    return dict(n=len(y), confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average='macro', labels=[0, 1], zero_division=0),
        alert_f1=f1_score(y, pred, zero_division=0),
        alert_precision=precision_score(y, pred, zero_division=0),
        alert_recall=recall_score(y, pred, zero_division=0), brier=brier_score_loss(y, prob),
        O1_missed=int(((labels == 1) & ~pred).sum()),
        O2_missed=int(((labels == 2) & ~pred).sum()),
        O0_falsealarm=int(((labels == 0) & pred).sum()))


def probability(fitted, x):
    im, sc, model = fitted
    return model.predict_proba(sc.transform(im.transform(x)))[:, 1]


def run(out):
    assert out.parent.resolve() == (ROOT / 'outputs').resolve()
    out.mkdir(exist_ok=False)
    (out / 'models').mkdir()
    samples = read(LOC / 'samples.json')
    windows = read(DATA / 'windows.json')
    manifest = [e for e in read(BASE / 'model_manifest.json') if e['kind'] == 'binary_logistic']
    source_paths = [DATA / 'data.npz', DATA / 'windows.json', LOC / 'samples.json', REVIEW,
                    BASE / 'model_manifest.json', BASE / 'predictions.csv', Path(__file__)]
    source_paths += [BASE / e['path'] for e in manifest]
    for person in range(2, 15):
        source_paths += [ROOT / f'data/DROZY/annotations-manual/{person}/{filename}'
                         for filename in ['annot-s2.txt', 'annot-timestamps.txt']]
    for key in sorted({r['key'] for r in windows}):
        source_paths.append(ROOT / f'data/DROZY/timestamps/{key}.txt')
    before = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    protocol = dict(task='Diagnostic replacement at exact sampled frames, then rerun binary raw16 LOPO',
        candidates=['original_auto68', 'manual_at_exact_frames_keep_auto_elsewhere'],
        extra_check='Manual-only history with original >=90% coverage and max5missing-run gate',
        matching='Exact session+frame index, revalidated against original seven-component timestamp; no nearest-frame substitution, interpolation, holding or future manual points.',
        manual_provenance='DROZY supplied annotations-manual, not new user-corrected dense eyelid annotations.',
        manual_quality='Manual source is a diagnostic alternative, not guaranteed truth. Old AI visual reviews are provisional, not human confirmation.',
        eyecropnet='Excluded as EAR source: predicts only2corners/eye, not4intermediate eyelid points needed for EAR.',
        controls='Original247windows/labels/people/order; no new labels; same16statistics, imputer, weighted scaler, binary logistic C1/lbfgs/max_iter2000/random_state0, threshold0.5.',
        split='Six whole-person LOPO; preprocessing fitted on training people only. No parameter/threshold search.',
        frozen_check='Original saved models applied to changed features, separately from refitting.',
        selection='Diagnostic only; no automatic champion or ZIP replacement.',
        independence='Reused development people and overlapping histories, not independent validation or a deployed camera result.',
        person1_raw_access=False, input_sha256=before)
    write(out / 'protocol.json', protocol)
    with np.load(DATA / 'data.npz', allow_pickle=False) as source:
        a = {k: source[k] for k in ['raw', 'source_missing', 'frame_indices', 'actual_times',
                                    'sample_times', 'labels', 'subjects', 'window_ids']}
    raw = a['raw']; labels = a['labels']; people = a['subjects']
    assert len(raw) == len(windows) == 247 and set(people) == {2, 4, 6, 7, 9, 11}
    for i, row in enumerate(windows):
        assert (row['subject'], row['label'], row['window_id']) == (people[i], labels[i], a['window_ids'][i])
    manual_files = {}
    for person in range(2, 15):
        folder = ROOT / f'data/DROZY/annotations-manual/{person}'
        manual_files[person] = (np.loadtxt(folder / 'annot-s2.txt').reshape(-1, 68, 2),
                                np.loadtxt(folder / 'annot-timestamps.txt').astype(int))
    assert len(samples) == sum(len(v[0]) for v in manual_files.values()) == 659
    all_keys = {r['key'] for r in windows}
    times = {key: np.loadtxt(ROOT / f'data/DROZY/timestamps/{key}.txt') for key in all_keys}
    reviews = read(REVIEW)
    flags = {r['sample_id']: r for r in reviews['samples'] if not r['sample_id'].startswith('01_')}
    lookup = {}; inventory = []
    for sample in samples:
        person = sample['subject_id']; assert person != 1
        index = sample['manual_index']; points, stamps = manual_files[person]
        assert np.array_equal(points[index], np.asarray(sample['manual_points']))
        assert np.array_equal(stamps[index, 1:], sample['manual_timestamp'])
        assert sample['source_id'] == f'{person}-{stamps[index, 0]}'
        meta = dict(id=sample['id'], person=person, session=sample['source_id'],
                    manual_index=index, frame=sample.get('frame_index'),
                    coordinate_source='DROZY annotations-manual', human_rechecked=False,
                    old_ai_review=flags.get(f'{person:02d}_{index:03d}', {}))
        inventory.append(meta)
        if sample['source_id'] not in all_keys or 'frame_index' not in sample:
            continue
        frame = sample['frame_index']; timestamp = times[sample['source_id']][frame]
        assert np.array_equal(timestamp[:7].astype(int), stamps[index, 1:])
        assert abs(timestamp[-1] / 1000 - sample['source_seconds']) < 1e-12
        key = sample['source_id'], frame
        assert key not in lookup
        ear = np.asarray(measure(points[index]), np.float32) if bounds(points[index]) else np.full(2, np.nan, np.float32)
        lookup[key] = dict(ear=ear, sample=sample, metadata=meta)
    mixed = raw.copy(); manual_only = np.full_like(raw, np.nan)
    changed_mask = np.zeros(raw.shape, bool); matched = []
    for i, row in enumerate(windows):
        for j, frame in enumerate(a['frame_indices'][i]):
            value = lookup.get((row['key'], int(frame)))
            if value is None:
                continue
            assert abs(a['actual_times'][i, j] - value['sample']['source_seconds']) < 1e-12
            assert a['actual_times'][i, j] <= a['sample_times'][i, j]
            valid = np.isfinite(value['ear'])
            mixed[i, j, valid] = value['ear'][valid]
            manual_only[i, j, valid] = value['ear'][valid]
            changed_mask[i, j] = valid
            review = value['metadata']['old_ai_review']
            matched.append(dict(window_index=i, window_id=row['window_id'], subject=int(people[i]),
                label_O=int(labels[i]), key=row['key'], sample_index=j, source_frame=int(frame),
                source_seconds=float(a['actual_times'][i, j]), sample_id=value['sample']['id'],
                auto_left=float(raw[i, j, 0]), auto_right=float(raw[i, j, 1]),
                manual_left=float(value['ear'][0]), manual_right=float(value['ear'][1]),
                delta_left=float(value['ear'][0] - raw[i, j, 0]),
                delta_right=float(value['ear'][1] - raw[i, j, 1]),
                old_ai_left_status=review.get('left_status', 'not_reviewed'),
                old_ai_right_status=review.get('right_status', 'not_reviewed')))
    assert np.array_equal(mixed[~changed_mask], raw[~changed_mask], equal_nan=True)
    valid_manual = np.isfinite(manual_only)
    valid_histories = np.array([acceptable(v) for v in valid_manual])
    assert all(acceptable(np.isfinite(h)) for h in mixed)
    source_missing_mixed = a['source_missing'].copy()
    source_missing_mixed[changed_mask] = False
    x0, feature_names = statistics(raw, a['source_missing'])
    x1, names1 = statistics(mixed, source_missing_mixed)
    assert names1 == feature_names
    affected = changed_mask.any(axis=(1, 2))
    coverage = dict(manual_source_frames=659, manual_source_people=list(range(2, 15)),
        manual_frames_in_relevant_sessions=len(lookup), window_count=247,
        window_sample_slots=int(raw.shape[0] * raw.shape[1]),
        exact_manual_sample_slots=int(changed_mask.any(2).sum()),
        unique_manual_frames_used=len({(r['key'], r['source_frame']) for r in matched}),
        fraction_sample_slots_replaced=float(changed_mask.any(2).mean()),
        eye_sample_values_replaced=int(changed_mask.sum()), affected_windows=int(affected.sum()),
        max_manual_samples_in_one_window=int(valid_manual.all(2).sum(1).max()),
        max_manual_coverage=float(valid_manual.mean(1).min(1).max()),
        manual_only_eligible_windows=int(valid_histories.sum()),
        manual_only_eligible_people=sorted(set(people[valid_histories].tolist())),
        manual_only_training_status='not_run_insufficient_original_quality_histories' if not valid_histories.any() else 'requires_separate_support_audit',
        manual_is_new_human_correction=False, reviewer_human_confirmed=reviews['human_confirmed'],
        per_person=[dict(subject=int(p), windows=int((people == p).sum()),
                         affected=int(affected[people == p].sum()),
                         replaced_sample_slots=int(changed_mask[people == p].any(2).sum()),
                         manual_only_eligible=int(valid_histories[people == p].sum())) for p in sorted(set(people))])
    write(out / 'coverage.json', coverage)
    table(out / 'matched_replacements.csv', matched)
    write(out / 'manual_inventory.json', inventory)
    np.savez_compressed(out / 'replacement_data.npz', raw_auto=raw, raw_mixed=mixed,
        raw_manual_only=manual_only, manual_mask=changed_mask, raw16_auto=x0, raw16_mixed=x1,
        labels=labels, subjects=people, window_ids=a['window_ids'])
    saved = list(csv.DictReader((BASE / 'predictions.csv').open(encoding='utf-8-sig')))
    expected = np.array([float(r['B_p_alert']) for r in saved])
    probs = {arm: np.full(247, np.nan) for arm in ['baseline_reproduced', 'mixed_frozen', 'mixed_refit']}
    models = []; fold_checks = []
    for person in sorted(set(people)):
        tr = np.flatnonzero(people != person); te = np.flatnonzero(people == person)
        entry = next(e for e in manifest if e['heldout'] == person)
        assert sha(BASE / entry['path']) == entry['sha256']
        original = joblib.load(BASE / entry['path'])
        assert np.allclose(probability(original, x0[te]), expected[te], rtol=0, atol=1e-14)
        probs['mixed_frozen'][te] = probability(original, x1[te])
        target = (labels[tr] > 0).astype(int); w = weights(target, people[tr])
        for arm, x in [('baseline_reproduced', x0), ('mixed_refit', x1)]:
            im = SimpleImputer(strategy='median').fit(x[tr])
            sc = StandardScaler().fit(im.transform(x[tr]), sample_weight=w)
            model = LogisticRegression(C=1., solver='lbfgs', max_iter=2000, random_state=0).fit(
                sc.transform(im.transform(x[tr])), target, sample_weight=w)
            assert model.n_iter_.max() < 2000
            fitted = im, sc, model
            pb = probability(fitted, x[te]); probs[arm][te] = pb
            path = out / 'models' / f'{arm}_hold{person}.joblib'
            joblib.dump(fitted, path)
            loaded = joblib.load(path)
            assert np.array_equal(pb, probability(loaded, x[te]))
            assert np.array_equal(im.statistics_, np.nanmedian(x[tr], axis=0))
            assert np.allclose(sc.mean_, np.average(im.transform(x[tr]), axis=0, weights=w), rtol=1e-12, atol=1e-12)
            models.append(dict(arm=arm, heldout=int(person), path=str(path.relative_to(out)),
                sha256=sha(path), train_people=sorted(set(people[tr].tolist())),
                train_indices=tr.tolist(), heldout_indices=te.tolist(), train_only_preprocessing=True))
        delta = float(np.max(abs(probs['baseline_reproduced'][te] - expected[te])))
        assert delta < 1e-12, (person, delta)
        fold_checks.append(dict(heldout=int(person), original_refit_max_difference=delta))
        print('completed_holdout', int(person), flush=True)
    assert all(np.isfinite(pb).all() for pb in probs.values())
    assert np.array_equal(probs['baseline_reproduced'] >= .5, expected >= .5)
    result = dict(scope='Reused247windows; partial exact-frame substitution, not fully corrected EAR',
        coverage=coverage, metrics={arm: metric(labels, pb) for arm, pb in probs.items()},
        threeclass_labels_retained=True, binary_target='O0=0;O1/O2=1',
        changed_decisions={arm: int(((pb >= .5) != (expected >= .5)).sum()) for arm, pb in probs.items()},
        maximum_probability_change={arm: float(np.max(abs(pb - expected))) for arm, pb in probs.items()},
        affected_feature_rows=int(np.any(x0 != x1, axis=1).sum()))
    rows = [dict(index=i, window_id=windows[i]['window_id'], subject=int(people[i]), label_O=int(labels[i]),
                 manual_samples=int(changed_mask[i].any(1).sum()),
                 **{arm + '_p': float(pb[i]) for arm, pb in probs.items()},
                 **{arm + '_alarm': bool(pb[i] >= .5) for arm, pb in probs.items()}) for i in range(247)]
    table(out / 'predictions.csv', rows)
    table(out / 'changed_decisions.csv', [r for r in rows if any(r[arm + '_alarm'] != r['baseline_reproduced_alarm'] for arm in ['mixed_frozen', 'mixed_refit'])])
    write(out / 'results.json', result)
    write(out / 'model_manifest.json', models)
    after = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    assert before == after
    write(out / 'verification.json', dict(status='passed', original_sources_unchanged=True,
        exact_timestamp_mapping_verified=True, raw_values_outside_manual_mask_unchanged=True,
        no_interpolation_or_future_substitution=True, no_person1_raw_access=True,
        original_labels_and_window_order_unchanged=True, source_file_count=len(before),
        all12models_reloaded_exactly=True, train_only_imputer_scaler=True, fold_checks=fold_checks))
    (out / 'BAO_CAO.md').write_text(report(result), 'utf-8')
    print(json.dumps(clean(dict(coverage=coverage, metrics=result['metrics'],
        changed_decisions=result['changed_decisions'])), ensure_ascii=False, indent=2))


def report(result):
    c = result['coverage']; m = result['metrics']
    lines = ['# Kiểm thay tọa độ manual và chạy lại EAR raw16 — 19/11/2026', '',
        '**Đã chạy phép thay từng khung có đủ tọa độ manual và học lại đúng sáu lượt giữ riêng người. Chưa đủ tọa độ để tạo bản EAR hoàn toàn được sửa tay.**', '',
        '## Kết quả thực tế', '',
        '| Cách chạy | ACC: tỷ lệ đúng | Macro-F1 | F1 cảnh báo | Bỏ sót O1 /65 | Bỏ sót O2 /82 | Báo nhầm O0 /100 | Brier |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, key in [('Tọa độ auto gốc, học lại để đối chiếu', 'baseline_reproduced'),
                      ('Thay khung có manual, giữ model cũ', 'mixed_frozen'),
                      ('Thay khung có manual, học lại model', 'mixed_refit')]:
        v = m[key]
        lines.append(f"| {name} | {100*v['accuracy']:.2f}% | {v['macro_f1']:.4f} | {v['alert_f1']:.4f} | {v['O1_missed']} | {v['O2_missed']} | {v['O0_falsealarm']} | {v['brier']:.6f} |")
    lines += ['', 'ACC là số quyết định đúng chia tổng247đoạn. Macro-F1 lấy trung bình đều F1 của hai nhóm; F1 kết hợp mức tìm đủ với mức tránh gán nhầm, thang0–1. Brier là sai số bình phương trung bình của điểm cảnh báo so với đáp án0/1; thấp hơn tốt hơn.', '',
        'Các hàng dùng cùng247cửa sổ của6người, cùng nhãn O0/O1/O2; khi học cảnh báo gộp O1/O2 thành1. Mỗi lượt giữ riêng toàn bộ một người, học từ năm người còn lại; cách chia này gọi là LOPO. Các đoạn có thể chồng lịch sử. Đây là dữ liệu phát triển đã xem, không phải phép kiểm cuối độc lập.', '',
        f"Số quyết định đổi so với bản gốc: giữ model cũ **{result['changed_decisions']['mixed_frozen']}**, học lại **{result['changed_decisions']['mixed_refit']}** trên247đoạn. Không tự chọn bản mới hoặc ghi đè gói ONNX đã gửi.", '',
        '## Đã thay bao nhiêu dữ liệu?', '',
        f"- Có **{c['manual_source_frames']} khung có68điểm manual** do DROZY cung cấp, thuộc người2–14; không mở dữ liệu gốc người1.",
        f"- Trong247lịch sử, có **{c['window_sample_slots']:,} vị trí lấy mẫu** (247×150), tính cả khung dùng lại giữa các lịch sử.",
        f"- Chỉ **{c['exact_manual_sample_slots']} vị trí** khớp đúng khung manual, tương đương **{100*c['fraction_sample_slots_replaced']:.4f}%**; đến từ **{c['unique_manual_frames_used']} khung nguồn khác nhau** và ảnh hưởng **{c['affected_windows']} lịch sử**.",
        f"- Cửa sổ nhiều manual nhất chỉ có **{c['max_manual_samples_in_one_window']}/150 mốc**, tức **{100*c['max_manual_coverage']:.2f}%**, trong khi quy tắc gốc yêu cầu ít nhất90% cho mỗi mắt, không quá5mốc thiếu liên tiếp.",
        f"- Có **{c['manual_only_eligible_windows']}/247 lịch sử** đủ điều kiện nếu chỉ dùng manual. Vì vậy không có mô hình hoàn toàn dùng manual để công bố ACC/F1.", '',
        '| Người | Số cửa sổ | Cửa sổ có thay | Vị trí lấy mẫu được thay |', '|---|---:|---:|---:|']
    for v in c['per_person']:
        lines.append(f"| {v['subject']} | {v['windows']} | {v['affected']} | {v['replaced_sample_slots']} |")
    lines += ['', '## Tọa độ manual có phải mọi điểm đã được người dùng sửa?', '',
        '**Không.** Tọa độ dùng trong lượt này là tệp `data/DROZY/annotations-manual/{người}/annot-s2.txt` của bộ dữ liệu, được kiểm lại số dòng và dấu thời gian với bản đã chuẩn bị. Chúng không phải bộ tọa độ mí dày đã được người dùng sửa cho toàn bộ các video.', '',
        'Lượt nhận xét hình học trước đây chỉ là đánh giá hình ảnh hỗ trợ của trợ lý; tệp ghi `human_confirmed:false`. Chỗ trợ lý thấy khó nhìn vẫn giữ trạng thái chưa rõ. Không nâng nhận xét máy thành xác nhận người thật và không coi mọi điểm manual là đáp án hoàn hảo.', '',
        'Mỗi khung thay dùng đầy đủ68điểm từ tệp manual gốc; EAR cần6điểm quanh mỗi mắt. Việc thay ở đúng khung không làm thay nhãn mắt hoặc nhãn O. Phần còn lại vẫn là auto nên phải gọi bản mới là **trộn manual tại khung khớp với auto ở những khung khác**.', '',
        '## Vì sao chưa dùng EyeCropNet để thay EAR?', '',
        'EyeCropNet hiện trả2khóe mỗi mắt, tổng4khóe. Công thức EAR còn cần4điểm trung gian của mí trên/dưới cho mỗi mắt. Từ hai khóe không xác định được khoảng mở mí. Vì vậy không thể lấy nguyên đầu ra EyeCropNet thay cho12điểm mắt của nguồn68điểm.', '',
        'Không giữ hoặc nội suy một điểm manual thưa qua nhiều giây để giả thành chuỗi đầy đủ: cách đó có thể xóa mất lần chớp và dùng thông tin tương lai. Phép chạy này chỉ thay khung trùng phiên, chỉ số khung và dấu thời gian.', '',
        '## Có chắc chắn, khách quan hơn không?', '',
        'Tọa độ manual có thể làm phép đối chiếu rõ hơn, nhưng không tự bảo đảm độ đúng cảnh báo tăng. Manual cũng có sai số, đặc biệt khi mắt nhỏ, mờ hoặc khó thấy bờ mí. Việc sửa dữ liệu đã xem không biến nó thành bộ kiểm độc lập. Kết quả ít thay đổi trong lượt này cũng chưa chứng minh EAR gốc đã đúng toàn chuỗi, vì lượng thay quá nhỏ.', '',
        'Để kiểm mô hình hoàn toàn dùng đầu vào tốt hơn, cần một trong hai cách: (1) có đủ tọa độ mí được xác nhận theo thời gian cho các lịch sử dùng chấm; hoặc(2) học bộ tìm đủ điểm mí từ nhãn manual, rồi chạy trên người giữ riêng chưa góp nhãn học bộ tìm mí. Cách2 khác EyeCropNet hiện tại và cần huấn luyện/kiểm riêng; không gọi dự đoán của nó là điểm người sửa.', '',
        'Khi có chuỗi đầu vào mới, cần tính lại16đặc trưng và học lại bằng đúng phép chia người; giữ nhóm chưa dùng phát triển để kiểm cuối. Nếu hướng camera dùng CNN đọc mở/nhắm trực tiếp, cần đánh giá cảnh báo riêng, không đưa điểm nhắm vào chỗ EAR của mô hình cũ.', '',
        '## Tệp kiểm tra và cách chạy lại', '',
        '- `protocol.json`: quy tắc và mã băm nguồn ghi trước kết quả.',
        '- `coverage.json`: độ phủ tọa độ theo người và cửa sổ.',
        '- `matched_replacements.csv`: từng mốc auto/manual được thay, nguồn khung và trạng thái nhận xét cũ.',
        '- `replacement_data.npz`: chuỗi gốc, chuỗi thay, chuỗi chỉ manual còn thiếu và mặt nạ chỉ nguồn manual.',
        '- `predictions.csv`, `results.json`: điểm và quyết định của cả ba cách chạy.',
        '- `model_manifest.json`, `models`:12mô hình đã nạp lại đối chiếu; phân biệt rõ gốc học lại và bản trộn học lại.',
        '- `verification.json`: ghép đúng thời gian, không đổi nguồn/nhãn, chuẩn hóa chỉ từ nhóm học và nạp lại đúng mô hình.', '',
        'Từ thư mục `ir_eeg_poc`, dùng môi trường Python đã có; chọn thư mục đầu ra mới để giữ kết quả cũ:', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe -m tools.manual_ear_recheck_20261119 --out outputs/manual_ear_recheck_20261119_run02', '```', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT)
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    run(out.resolve())


if __name__ == '__main__':
    main()
