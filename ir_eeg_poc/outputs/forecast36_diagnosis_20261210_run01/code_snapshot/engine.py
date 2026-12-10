"""Finite, person-separated diagnosis of the frozen 36-input forecast recipe."""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
import csv
import hashlib
import json
import warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

POC = Path(__file__).resolve().parents[2]
OLD = POC / 'outputs/forecast120_research_20261209_run01'
OUT = POC / 'outputs/forecast36_diagnosis_20261210_run01'
SEED = 20261209
ALPHAS = (.10, .25, .50)
TEACHERS = {
    'EEG': ('EEG', 'LR'), 'EOG': ('EOG', 'LR'),
    'PVT': ('PVT', 'LR'), 'KSS': ('KSS', 'LR'),
    'EEG_TREE': ('EEG', 'TREE'), 'PVT_TREE': ('PVT', 'TREE'),
    'EEG_SHAPE': ('EEG_SHAPE', 'LR'), 'EEG_DELTA': ('EEG_DELTA', 'LR'),
    'EEG_RICH': ('EEG_RICH', 'LR'), 'EEG_RICH_TREE': ('EEG_RICH', 'TREE'),
    'EEG120_MEAN': ('EEG120_MEAN', 'LR'), 'EEG120_ORDER': ('EEG120_ORDER', 'LR'),
    'EEG120_TREE': ('EEG120_ORDER', 'TREE'),
}

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def dump(path, data):
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=convert,
                              allow_nan=False), encoding='utf-8')

def write_csv(path, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

def weights(y, people):
    w = np.zeros(len(y))
    for c in np.unique(y):
        persons = np.unique(people[y == c])
        for p in persons:
            m = (y == c) & (people == p)
            w[m] = len(y) / (len(np.unique(y)) * len(persons) * m.sum())
    return w

def prepare_x(x, xe, w):
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                    for c in x.T])
    a = np.where(np.isfinite(x), x, med)
    b = np.where(np.isfinite(xe), xe, med)
    scale = StandardScaler().fit(a, sample_weight=w)
    return scale.transform(a), scale.transform(b)

def fit(x, y, people, xe, model='LR', soft=None):
    if len(np.unique(y)) < 2:
        return np.full(len(xe), float(y.mean()) if len(y) else .5)
    assert len(x) == len(y) == len(people)
    w = weights(y, people)
    z, ze = prepare_x(x, xe, w)
    target = y if soft is None else np.asarray(soft)
    assert np.isfinite(target).all() and ((target >= 0) & (target <= 1)).all()
    if model == 'TREE':
        estimator = ExtraTreesRegressor(n_estimators=256, max_depth=4,
            min_samples_leaf=6, max_features=1., random_state=2026, n_jobs=1)
        # Original tree recipe has no scaling. Median handling is training-only.
        med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                        for c in x.T])
        z = np.where(np.isfinite(x), x, med)
        ze = np.where(np.isfinite(xe), xe, med)
        estimator.fit(z, target, sample_weight=w)
        return np.clip(estimator.predict(ze), 0, 1)
    if model == 'RBF':
        mapper = RBFSampler(gamma=1 / x.shape[1], n_components=128,
                            random_state=SEED).fit(z)
        z, ze = mapper.transform(z), mapper.transform(ze)
    if soft is not None:
        z = np.r_[z, z]
        w = np.r_[w * (1 - target), w * target]
        y = np.r_[np.zeros(len(y), int), np.ones(len(y), int)]
    estimator = LogisticRegression(C=.3, max_iter=2500, tol=1e-9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator.fit(z, y, sample_weight=w)
    if any(issubclass(q.category, ConvergenceWarning) for q in caught):
        raise RuntimeError('Logistic convergence failed')
    return estimator.predict_proba(ze)[:, 1]

def groups(people):
    people = np.sort(np.unique(people))
    return [people[i::3] for i in range(3) if len(people[i::3])]

def threshold(y, score, budget=.20):
    best = None
    for cut in np.r_[np.unique(score), np.nextafter(score.max(), np.inf)]:
        pred = score >= cut
        fp = int(pred[y == 0].sum()); tp = int(pred[y == 1].sum())
        fpr = fp / max(1, int((y == 0).sum()))
        recall = tp / max(1, int((y == 1).sum()))
        if fpr <= budget + 1e-12:
            rank = (recall, -fpr, float(cut))
            if best is None or rank > best[0]: best = (rank, float(cut))
    assert best is not None
    return best[1]

def metrics(y, score, pred, people):
    y = np.asarray(y); pred = np.asarray(pred, bool)
    if not len(y): return {'n': 0}
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    sens = [pred[(people == p) & (y == 1)].mean() for p in np.unique(people)
            if ((people == p) & (y == 1)).any()]
    spec = [1 - pred[(people == p) & (y == 0)].mean() for p in np.unique(people)
            if ((people == p) & (y == 0)).any()]
    within = [roc_auc_score(y[people == p], score[people == p]) for p in np.unique(people)
              if len(np.unique(y[people == p])) == 2]
    return dict(n=len(y), people=len(np.unique(people)), tp=tp, fn=fn, fp=fp, tn=tn,
        recall=recall, fpr=fpr, precision=tp/(tp+fp) if tp+fp else None,
        ba=(recall + 1-fpr)/2 if recall is not None and fpr is not None else None,
        person_ba=float((np.mean(sens)+np.mean(spec))/2) if sens and spec else None,
        auc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        within_person_auc=float(np.mean(within)) if within else None,
        ap=float(average_precision_score(y, score)) if y.sum() else None,
        brier=float(brier_score_loss(y, score)))

def subsets(d):
    y, current = d['y'], d['current_y']
    return {'all': np.ones(len(y), bool), 'new_slow': (current == 0) & (y == 1),
        'persistent_slow': (current == 1) & (y == 1), 'recovery': (current == 1) & (y == 0),
        'past_nonslow': current == 0, 't120': d['t'] == 120,
        'stable_label': d['label_loo_stable'], 'unstable_label': ~d['label_loo_stable']}

def evaluated(d, score, cut):
    pred = score >= cut
    result = {name: metrics(d['y'][m], score[m], pred[m], d['subjects'][m])
              for name, m in subsets(d).items()}
    result['by_person'] = {str(p): metrics(d['y'][d['subjects'] == p],
        score[d['subjects'] == p], pred[d['subjects'] == p], d['subjects'][d['subjects'] == p])
        for p in np.unique(d['subjects'])}
    return result

def registry():
    arms = []
    def add(name, model='LR', feature='X36', teacher=None, alpha=0., mode='true'):
        arms.append(dict(name=name, model=model, feature=feature, teacher=teacher,
                         alpha=alpha, mode=mode))
    for model in ('LR', 'TREE'):
        add('CAM36_' + model, model)
        for alpha in ALPHAS:
            add(f'SMOOTH_{model}_{alpha:g}', model, alpha=alpha, mode='smooth')
        for teacher in ('EEG', 'EOG', 'PVT', 'KSS'):
            for alpha in ALPHAS:
                for mode in ('true', 'shuffle'):
                    add(f'{mode.upper()}_{teacher}_{model}_{alpha:g}', model,
                        teacher=teacher, alpha=alpha, mode=mode)
            add(f'SESSION_SHUFFLE_{teacher}_{model}', model,
                teacher=teacher, alpha=.25, mode='session_shuffle')
            add(f'DIRECT_CAM36_{teacher}_{model}', model, feature='X36+' + teacher)
        for teacher in ('EEG_TREE', 'PVT_TREE', 'EEG_SHAPE', 'EEG_DELTA',
                        'EEG_RICH', 'EEG_RICH_TREE'):
            for mode in ('true', 'shuffle'):
                add(f'{mode.upper()}_{teacher}_{model}_0.25', model,
                    teacher=teacher, alpha=.25, mode=mode)
        for feature in ('X10', 'X30', 'EYE6', 'FROZEN36', 'NUISANCE'):
            add(f'CONTROL_{feature}_{model}', model, feature=feature)
    add('CAM36_RBF', 'RBF')
    for teacher in ('EEG', 'PVT'):
        for mode in ('true', 'shuffle'):
            add(f'{mode.upper()}_{teacher}_RBF_0.25', 'RBF', teacher=teacher,
                alpha=.25, mode=mode)
    return arms

def features(d, name):
    return np.concatenate([d[k] for k in name.split('+')], axis=1)

class TeacherBank:
    def __init__(self, d):
        self.d = d; self.cache = {}; self.audit = []
    def predict(self, name, train, ev):
        assert not set(self.d['subjects'][train]) & set(self.d['subjects'][ev])
        key = (name, tuple(map(int, train)))
        if key not in self.cache:
            field, model = TEACHERS[name]
            eligible = np.flatnonzero(~np.isin(self.d['subjects'], self.d['subjects'][train]))
            values = fit(self.d[field][train], self.d['y'][train], self.d['subjects'][train],
                         self.d[field][eligible], model)
            pred = np.full(len(self.d['y']), np.nan); pred[eligible] = values
            self.cache[key] = pred
            self.audit.append(dict(teacher=name, train_people=np.unique(self.d['subjects'][train]),
                recipients=np.unique(self.d['subjects'][eligible]), train_rows=len(train),
                train_positive=int(self.d['y'][train].sum())))
        values = self.cache[key][ev]
        assert np.isfinite(values).all()
        return values

def make_scope(d, train, ev, bank, teacher_names, train_filter=False):
    assert not set(d['subjects'][train]) & set(d['subjects'][ev])
    fit_train = train[d['label_loo_stable'][train]] if train_filter else train
    target = {name: np.full(len(fit_train), np.nan) for name in teacher_names}
    lookup = {int(i): j for j, i in enumerate(fit_train)}
    split_audit = []
    for people in groups(d['subjects'][fit_train]):
        learn = fit_train[~np.isin(d['subjects'][fit_train], people)]
        rec = fit_train[np.isin(d['subjects'][fit_train], people)]
        for name in teacher_names:
            target[name][[lookup[int(i)] for i in rec]] = bank.predict(name, learn, rec)
        split_audit.append(dict(train_people=np.unique(d['subjects'][learn]),
                                recipient_people=np.unique(d['subjects'][rec])))
    for values in target.values(): assert np.isfinite(values).all()
    direct = {name: bank.predict(name, fit_train, ev) for name in teacher_names}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *np.unique(d['subjects'][train]).tolist()]))
    permutation = rng.permutation(len(fit_train))
    session_permutation = np.arange(len(fit_train))
    for key in np.unique(d['keys'][fit_train]):
        positions = np.flatnonzero(d['keys'][fit_train] == key)
        if len(positions) > 1:
            shift = int(rng.integers(1, len(positions)))
            session_permutation[positions] = np.roll(positions, shift)
    return dict(train=fit_train, ev=ev, targets=target, direct=direct,
        permutation=permutation, session_permutation=session_permutation,
        audit=dict(train_people=np.unique(d['subjects'][fit_train]), eval_people=np.unique(d['subjects'][ev]),
                   crossfit=split_audit, training_rows=len(fit_train)))

def scope_predictions(d, scope, arms):
    tr, ev = scope['train'], scope['ev']; y = d['y'][tr]
    result = {}
    for arm in arms:
        soft = None
        if arm['mode'] == 'smooth': soft = (1-arm['alpha'])*y + arm['alpha']*.5
        elif arm['teacher']:
            q = scope['targets'][arm['teacher']]
            if arm['mode'] == 'shuffle':
                permutation=scope['permutation']
                if 'shuffle_seed' in arm:
                    rng=np.random.default_rng(np.random.SeedSequence([SEED,arm['shuffle_seed'],*np.unique(d['subjects'][tr]).tolist()]))
                    permutation=rng.permutation(len(tr))
                q = q[permutation]
            if arm['mode'] == 'session_shuffle': q = q[scope['session_permutation']]
            soft = (1-arm['alpha'])*y + arm['alpha']*q
        x = features(d, arm['feature'])
        result[arm['name']] = fit(x[tr], y, d['subjects'][tr], x[ev], arm['model'], soft)
    result.update({'TEACHER_' + k: v for k, v in scope['direct'].items()})
    return result

def run_fold(d, arms, person, training_people=None, train_filter=False):
    all_ids = np.arange(len(d['y'])); people = d['subjects']
    tr = all_ids[people != person] if training_people is None else all_ids[np.isin(people, training_people)]
    ev = all_ids[people == person]
    teacher_names = sorted({a['teacher'] for a in arms if a['teacher']})
    bank = TeacherBank(d)
    names = [a['name'] for a in arms] + ['TEACHER_' + n for n in teacher_names]
    inner = {name: np.full(len(d['y']), np.nan) for name in names}; scopes = []
    for group in groups(people[tr]):
        learn = tr[~np.isin(people[tr], group)]; val = tr[np.isin(people[tr], group)]
        scope = make_scope(d, learn, val, bank, teacher_names, train_filter)
        scores = scope_predictions(d, scope, arms); scopes.append(scope['audit'])
        for name in names: inner[name][val] = scores[name]
    scope = make_scope(d, tr, ev, bank, teacher_names, train_filter)
    scores = scope_predictions(d, scope, arms); scopes.append(scope['audit'])
    result = {'person': int(person), 'train': tr, 'ev': ev, 'score': scores, 'inner': inner,
              'threshold': {}, 'scopes': scopes, 'teacher_audit': bank.audit}
    for name in names:
        assert np.isfinite(inner[name][tr]).all()
        result['threshold'][name] = threshold(d['y'][tr], inner[name][tr])
    # Alpha is selected only using inner held-person predictions; zero is a candidate.
    for model in ('LR', 'TREE'):
        base = 'CAM36_' + model
        if base not in names: continue
        for teacher in ('EEG', 'EOG', 'PVT', 'KSS'):
            candidates = [base] + [f'TRUE_{teacher}_{model}_{a:g}' for a in ALPHAS]
            if not all(c in names for c in candidates): continue
            ranked = []
            for j, name in enumerate(candidates):
                m = metrics(d['y'][tr], inner[name][tr], inner[name][tr] >= result['threshold'][name], people[tr])
                ranked.append(((m['recall'] or 0, -(m['fpr'] or 0), -j), name))
            chosen = max(ranked)[1]; name = f'SELECT_ALPHA_{teacher}_{model}'
            result['score'][name] = scores[chosen]
            result['inner'][name] = inner[chosen]
            result['threshold'][name] = result['threshold'][chosen]
            result.setdefault('selected', {})[name] = chosen
    return result
