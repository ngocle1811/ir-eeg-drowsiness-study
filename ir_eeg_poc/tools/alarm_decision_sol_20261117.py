"""Two fixed alarm decisions on the reused 247-window development set.

Run from project root with .venv/Scripts/python.exe -m tools.alarm_decision_sol_20261117.
Binary decisions are auxiliary; original observer O annotations remain untouched.
"""
import argparse
import csv
import hashlib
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

from .eye_current_O_train_20261116 import statistics, metric

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/eye_learning_20261117_run02/current_O_final'
CHAMP = ROOT / 'outputs/eye_improvement_20261117_run01/person_balance'
DEFAULT = ROOT / 'outputs/eye_alarm_20261117_run01/decision'
ARMS = ['champion_argmax', 'A_probability_sum', 'B_binary_logistic']


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def table(p, rows, fields=None):
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def weights(y, g):
    w = np.ones(len(y), float)
    for person in np.unique(g):
        mask = g == person
        w[mask] = 1 / mask.sum()
    for c in np.unique(y):
        mask = y == c
        w[mask] /= w[mask].sum()
    return w * (len(w) / w.sum())


def errors(y, alert):
    y, alert = np.asarray(y), np.asarray(alert, bool)
    return dict(n=len(y), support_O0_O1_O2=np.bincount(y, minlength=3).tolist(),
                O2_missed=int(((y == 2) & ~alert).sum()),
                O1_missed=int(((y == 1) & ~alert).sum()),
                O0_falsealarm=int(((y == 0) & alert).sum()),
                alerts=int(alert.sum()))


def load_data():
    with np.load(DATA / 'data.npz') as f:
        a = {k: f[k] for k in ['raw', 'source_missing', 'labels', 'subjects', 'window_ids']}
    meta = read(DATA / 'windows.json')
    y, g = a['labels'], a['subjects']
    assert len(y) == len(meta) == 247
    assert np.bincount(y, minlength=3).tolist() == [100, 65, 82]
    assert set(g.tolist()) == {2, 4, 6, 7, 9, 11}
    for i, m in enumerate(meta):
        assert (int(y[i]), int(g[i]), str(a['window_ids'][i])) == (m['label'], m['subject'], m['window_id'])
    x, names = statistics(a['raw'], a['source_missing'])
    assert x.shape == (247, 16)
    return x, y, g, meta, names


def verify(out):
    protocol = read(out / 'protocol.json')
    for p, digest in protocol['input_sha256'].items():
        assert sha(ROOT / p) == digest, p
    x, y, g, meta, _ = load_data()
    rr = list(csv.DictReader((out / 'predictions.csv').open(encoding='utf-8-sig')))
    assert [int(r['index']) for r in rr] == list(range(247))
    checks = []
    for e in read(out / 'model_manifest.json'):
        p = out / e['path']
        assert sha(p) == e['sha256']
        tr, te = np.asarray(e['train_indices']), np.asarray(e['test_indices'])
        assert np.array_equal(tr, np.flatnonzero(g != e['heldout']))
        assert np.array_equal(te, np.flatnonzero(g == e['heldout']))
        im, sc, model = joblib.load(p)
        assert np.array_equal(im.statistics_, np.nanmedian(x[tr], axis=0), equal_nan=True)
        target = y[tr] if e['kind'] == 'champion_threeclass' else (y[tr] > 0).astype(int)
        w = weights(target, g[tr])
        assert np.array_equal(w, np.asarray(e['weights']))
        train_x = im.transform(x[tr])
        mean = np.average(train_x, axis=0, weights=w)
        assert np.allclose(sc.mean_, mean, rtol=1e-12, atol=1e-12)
        assert np.allclose(sc.var_, np.average((train_x - mean) ** 2, axis=0, weights=w), rtol=1e-12, atol=1e-12)
        assert model.C == 1.0 and model.class_weight is None
        pb = model.predict_proba(sc.transform(im.transform(x[te])))
        if e['kind'] == 'champion_threeclass':
            expected = np.array([[float(rr[i][f'p_O{c}']) for c in range(3)] for i in te])
            assert model.classes_.tolist() == [0, 1, 2]
        else:
            expected = np.array([[1 - float(rr[i]['B_p_alert']), float(rr[i]['B_p_alert'])] for i in te])
            assert model.classes_.tolist() == [0, 1]
        delta = float(np.max(abs(pb - expected)))
        assert delta <= 1e-14, delta
        checks.append(dict(kind=e['kind'], heldout=e['heldout'], max_probability_difference=delta,
                           train_only_imputer_scaler_weights=True, sha256_matches=True))
    pb = np.array([[float(r[f'p_O{c}']) for c in range(3)] for r in rr])
    alerts = [pb.argmax(1) > 0, pb[:, 1:].sum(1) >= .5,
              np.array([float(r['B_p_alert']) for r in rr]) >= .5]
    assert np.all(alerts[1][alerts[0]])
    for i, r in enumerate(rr):
        assert (int(r['label']), int(r['subject']), r['window_id']) == (int(y[i]), int(g[i]), meta[i]['window_id'])
        assert int(r['original_threeclass_prediction']) == int(pb[i].argmax())
        for arm, alert in zip(ARMS, alerts):
            assert int(r[arm]) == int(alert[i])
    expected_results = [dict(arm=arm, **errors(y, alert)) for arm, alert in zip(ARMS, alerts)]
    assert read(out / 'results.json') == expected_results
    assert read(out / 'original_threeclass_results.json') == metric(y, pb.argmax(1))
    expected_people = [dict(arm=arm, subject=int(person), **errors(y[g == person], alert[g == person]))
                       for arm, alert in zip(ARMS, alerts) for person in sorted(set(g))]
    assert read(out / 'per_person.json') == expected_people
    paired = list(csv.DictReader((out / 'paired_rows.csv').open(encoding='utf-8-sig')))
    changed = list(csv.DictReader((out / 'paired_changed_rows.csv').open(encoding='utf-8-sig')))
    assert len(paired) == 494
    assert changed == [r for r in paired if r['changed'] == '1']
    for j, arm in enumerate(ARMS[1:], 1):
        subset = [r for r in paired if r['candidate'] == arm]
        assert [int(r['index']) for r in subset] == list(range(247))
        for i, r in enumerate(subset):
            assert int(r['baseline_alert']) == int(alerts[0][i])
            assert int(r['candidate_alert']) == int(alerts[j][i])
            assert int(r['changed']) == int(alerts[0][i] != alerts[j][i])
    return dict(status='passed', models_checked=len(checks), model_checks=checks,
                same247_original_labels_verified=True, source_hashes_unchanged=True,
                A_alerts_superset_baseline=True, paired_rows=494, paired_changed_rows=len(changed),
                all_results_and_per_person_recomputed=True,
                binary_is_auxiliary_not_annotation=True, person1_excluded=True)


def run(out):
    out = out.resolve()
    assert out == DEFAULT.resolve() or DEFAULT.resolve() in out.parents, 'Output must stay within assigned decision directory'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'models').mkdir()
    source_manifest = [e for e in read(CHAMP / 'model_manifest.json') if e['model'] == 'equal_person_then_class']
    assert len(source_manifest) == 6
    inputs = [DATA / 'data.npz', DATA / 'windows.json', CHAMP / 'predictions.csv', CHAMP / 'model_manifest.json']
    inputs += [Path(e['path']) for e in source_manifest]
    protocol = dict(locked_utc=datetime.now(timezone.utc).isoformat(), written_before_candidate_outcomes=True,
                    input_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs},
                    script_sha256=sha(Path(__file__)), feature='unchanged raw16 statistics over preceding30s',
                    split='six whole-person LOPO; person1 excluded', labels='original O0/O1/O2, never overwritten',
                    A='reuse champion probabilities; alert iff pO1+pO2>=0.5; preserve original threeclass argmax',
                    B=dict(target='auxiliary O0 versus O1/O2', imputer='training-only unweighted median',
                           scaler='training-only StandardScaler with sample weights',
                           weights='inverse train person count, then normalize each binary class total, sum n_train',
                           logistic_C=1., solver='lbfgs', max_iter=2000, random_state=0, threshold=.5),
                    selection='exactly two fixed candidates; no search; no heldout-driven parameter or threshold selection',
                    improvement_rule='no increase in any of O2miss/O1miss/O0false and decrease in at least one',
                    limitations=['reused development data, not independent evaluation',
                                 '0.5 is a fixed decision threshold, not calibrated risk probability',
                                 'counts per window, not falsealarm episodes/hour or prospective warning delay'],
                    versions=dict(python=sys.version, executable=sys.executable, numpy=np.__version__,
                                  sklearn=sklearn.__version__, joblib=joblib.__version__, platform=platform.platform()))
    write(out / 'protocol.json', protocol)
    protocol_digest = sha(out / 'protocol.json')
    x, y, g, meta, names = load_data()
    write(out / 'feature_names.json', names)
    source_rows = [r for r in csv.DictReader((CHAMP / 'predictions.csv').open(encoding='utf-8-sig'))
                   if r['model'] == 'equal_person_then_class']
    assert sorted(int(r['index']) for r in source_rows) == list(range(247))
    source_rows.sort(key=lambda r: int(r['index']))
    pb = np.array([[float(r[f'p_O{c}']) for c in range(3)] for r in source_rows])
    for i, r in enumerate(source_rows):
        assert (int(r['label']), int(r['subject']), r['window_id']) == (int(y[i]), int(g[i]), meta[i]['window_id'])
        assert int(r['prediction']) == int(pb[i].argmax())
    assert metric(y, pb.argmax(1))['confusion_matrix'] == [[71, 25, 4], [26, 27, 12], [0, 20, 62]]
    binary_pb = np.full(len(y), np.nan)
    manifest, reloads = [], []
    for person in sorted(set(g)):
        tr, te = np.flatnonzero(g != person), np.flatnonzero(g == person)
        src = next(e for e in source_manifest if e['person'] == person)
        source_path = Path(src['path'])
        assert sha(source_path) == src['sha256']
        champion = joblib.load(source_path)
        w = weights((y[tr] > 0).astype(int), g[tr])
        im = SimpleImputer(strategy='median').fit(x[tr])
        sc = StandardScaler().fit(im.transform(x[tr]), sample_weight=w)
        model = LogisticRegression(C=1., solver='lbfgs', max_iter=2000, random_state=0).fit(
            sc.transform(im.transform(x[tr])), (y[tr] > 0).astype(int), sample_weight=w)
        assert max(model.n_iter_) < 2000
        binary = (im, sc, model)
        for kind, fitted in [('champion_threeclass', champion), ('binary_logistic', binary)]:
            im2, sc2, mo2 = fitted
            pred = mo2.predict_proba(sc2.transform(im2.transform(x[te])))
            path = out / 'models' / f'{kind}_hold{person}.joblib'
            joblib.dump(fitted, path)
            ri, rs, rm = joblib.load(path)
            assert np.array_equal(pred, rm.predict_proba(rs.transform(ri.transform(x[te]))))
            if kind == 'champion_threeclass':
                assert np.allclose(pred, pb[te], rtol=0, atol=1e-14)
                used_w = weights(y[tr], g[tr])
            else:
                binary_pb[te] = pred[:, 1]
                used_w = w
            manifest.append(dict(kind=kind, heldout=int(person), path=str(path.relative_to(out)),
                                 sha256=sha(path), train_indices=tr.tolist(), test_indices=te.tolist(),
                                 train_people=sorted(set(g[tr].tolist())), weights=used_w.tolist(),
                                 classes=mo2.classes_.tolist(), n_iter=mo2.n_iter_.tolist(),
                                 source_model=str(source_path) if kind == 'champion_threeclass' else None,
                                 source_sha256=sha(source_path) if kind == 'champion_threeclass' else None))
            reloads.append(dict(kind=kind, heldout=int(person), reload_exact=True))
    assert np.isfinite(binary_pb).all()
    alerts = [pb.argmax(1) > 0, pb[:, 1:].sum(1) >= .5, binary_pb >= .5]
    rows = [dict(index=i, window_id=meta[i]['window_id'], subject=int(g[i]), label=int(y[i]),
                 original_threeclass_prediction=int(pb[i].argmax()),
                 p_O0=float(pb[i, 0]), p_O1=float(pb[i, 1]), p_O2=float(pb[i, 2]),
                 A_p_alert=float(pb[i, 1:].sum()), B_p_alert=float(binary_pb[i]),
                 **{arm: int(a[i]) for arm, a in zip(ARMS, alerts)}) for i in range(len(y))]
    table(out / 'predictions.csv', rows)
    paired = []
    for arm, alert in zip(ARMS[1:], alerts[1:]):
        for i, row in enumerate(rows):
            changed = bool(alert[i] != alerts[0][i])
            effect = 'unchanged' if not changed else ('fixed' if bool(alert[i]) == bool(y[i] > 0) else 'regressed')
            paired.append(dict(candidate=arm, **row, baseline_alert=int(alerts[0][i]),
                               candidate_alert=int(alert[i]), changed=int(changed), effect=effect))
    table(out / 'paired_rows.csv', paired)
    table(out / 'paired_changed_rows.csv', [r for r in paired if r['changed']], list(paired[0]))
    results = [dict(arm=arm, **errors(y, alert)) for arm, alert in zip(ARMS, alerts)]
    people = [dict(arm=arm, subject=int(p), **errors(y[g == p], alert[g == p]))
              for arm, alert in zip(ARMS, alerts) for p in sorted(set(g))]
    write(out / 'results.json', results)
    table(out / 'results.csv', results)
    write(out / 'per_person.json', people)
    table(out / 'per_person.csv', people)
    write(out / 'original_threeclass_results.json', metric(y, pb.argmax(1)))
    write(out / 'model_manifest.json', manifest)
    checked = verify(out)
    assert sha(out / 'protocol.json') == protocol_digest
    checked.update(protocol_unchanged_sha256=protocol_digest, run_reload_checks=reloads,
                   all12_run_reloads_exact=True, binary_fits=6, no_search=True)
    write(out / 'verification.json', checked)
    error_keys = ['O2_missed', 'O1_missed', 'O0_falsealarm']
    lines = ['# Kết quả hai quyết định cảnh báo', '',
             'Đã chạy đúng hai ứng viên cố định trên cùng 247 cửa sổ. Mỗi lượt giữ trọn một người ngoài dữ liệu huấn luyện (LOPO). Nhãn O gốc được giữ nguyên; nhị phân chỉ là quyết định cảnh báo phụ.', '',
             '| Cách | Bỏ sót O2 / 82 | Bỏ sót O1 / 65 | Báo nhầm O0 / 100 |', '|---|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['arm']} | {r['O2_missed']} | {r['O1_missed']} | {r['O0_falsealarm']} |")
    for r in results[1:]:
        better = all(r[k] <= results[0][k] for k in error_keys) and any(r[k] < results[0][k] for k in error_keys)
        lines += ['', f"{r['arm']}: " + ('cải thiện không tăng loại lỗi nào theo quy ước đã chốt.' if better else 'chưa đạt điều kiện cải thiện không tăng loại lỗi nào; xem đầy đủ đánh đổi trong bảng.')]
    lines += ['', 'Số lỗi theo từng người, theo thứ tự (bỏ sót O2, bỏ sót O1, báo nhầm O0):', '',
              '| Người | Số nhãn O0/O1/O2 | Champion | A | B |', '|---|---|---|---|---|']
    for p in sorted(set(g)):
        sub = [next(r for r in people if r['subject'] == p and r['arm'] == arm) for arm in ARMS]
        triples = ['/'.join(str(r[k]) for k in error_keys) for r in sub]
        lines.append(f"| {p} | {'/'.join(map(str, sub[0]['support_O0_O1_O2']))} | {' | '.join(triples)} |")
    lines += ['', f"Đã lưu {len([r for r in paired if r['changed']])} dòng đổi quyết định trong paired_changed_rows.csv; paired_rows.csv chứa đủ 494 đối chiếu từng cửa sổ của A/B với champion.",
              '', 'Điểm ba lớp gốc được lưu riêng ở original_threeclass_results.json; B không dự đoán phân biệt O1 và O2. Protocol được ghi trước kết quả, không dò ngưỡng hay tham số. Ngưỡng 0,5 chưa phải xác suất rủi ro đã hiệu chỉnh.',
              '', 'Đây là dữ liệu phát triển đã dùng lại, chưa phải đánh giá độc lập. Đếm theo cửa sổ, không suy ra số đợt báo nhầm mỗi giờ hay độ sớm cảnh báo. Không dùng person1, không thay nhãn, không tải lên hay sinh dữ liệu.',
              '', 'Chạy lại từ D:\\test_cam\\ir_eeg_poc; dùng thư mục con mới để giữ kết quả cũ:', '',
              '```powershell', '.\\.venv\\Scripts\\python.exe -m tools.alarm_decision_sol_20261117 --out outputs/eye_alarm_20261117_run01/decision/rerun01',
              '.\\.venv\\Scripts\\python.exe -m tools.alarm_decision_sol_20261117 --verify-only', '```', '',
              'verification.json ghi kiểm tra 12 mô hình đã lưu, việc chuẩn hóa chỉ học từ người huấn luyện, nhãn và mã băm SHA-256 của đầu vào không đổi.']
    (out / 'KET_QUA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(out), results=results, verification=checked['status']), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify(args.out.resolve()), ensure_ascii=False))
    else:
        run(args.out)
