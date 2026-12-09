"""Standalone NumPy inference and person-balanced metrics; no training imports."""
import numpy as np


def predict_part(part, x):
    dtype = np.dtype(part['dtype'])
    z = np.asarray(np.where(np.isfinite(x), x, np.array(part['median'])), dtype=dtype).copy()
    z -= np.array(part['mean'])
    z /= np.array(part['scale'])
    if part['kind'] == 'logistic':
        return 1 / (1 + np.exp(-np.clip(z @ np.array(part['coef'], dtype=dtype) + dtype.type(part['intercept']), -80, 80)))
    answer = np.zeros(len(z))
    for tree in part['trees']:
        left, right = np.array(tree['left']), np.array(tree['right'])
        feature, threshold = np.array(tree['feature']), np.array(tree['threshold'])
        value = np.array(tree['probability'])
        node = np.zeros(len(z), int)
        active = left[node] >= 0
        while np.any(active):
            idx = np.flatnonzero(active)
            nodes = node[idx]
            node[idx] = np.where(z[idx, feature[nodes]] <= threshold[nodes], left[nodes], right[nodes])
            active = left[node] >= 0
        answer += value[node]
    return answer / len(part['trees'])


def metrics(y, prediction, subjects):
    y, prediction, subjects = map(np.asarray, (y, prediction, subjects))
    if y.ndim != 1 or y.shape != prediction.shape or y.shape != subjects.shape or not len(y):
        raise ValueError('Nonempty aligned vectors required')
    if not set(np.unique(y)) <= {0, 1} or not set(np.unique(prediction)) <= {0, 1}:
        raise ValueError('Binary labels and predictions required')

    def row(mask):
        a, b = y[mask], prediction[mask]
        c = {name: int(np.sum((a == actual) & (b == decision))) for name, actual, decision
             in [('tp', 1, 1), ('fn', 1, 0), ('tn', 0, 0), ('fp', 0, 1)]}
        c.update(n=len(a), n_pos=c['tp'] + c['fn'], n_neg=c['tn'] + c['fp'])
        c['recall'] = c['tp'] / c['n_pos'] if c['n_pos'] else None
        c['fpr'] = c['fp'] / c['n_neg'] if c['n_neg'] else None
        c['ba'] = (c['recall'] + 1 - c['fpr']) / 2 if c['n_pos'] and c['n_neg'] else None
        return c

    persons = [dict(subject=str(p), **row(subjects == p)) for p in np.unique(subjects)]
    recalls = [p['recall'] for p in persons if p['recall'] is not None]
    fprs = [p['fpr'] for p in persons if p['fpr'] is not None]
    recall = float(np.mean(recalls)) if recalls else None
    fpr = float(np.mean(fprs)) if fprs else None
    return dict(pooled=row(np.ones(len(y), bool)), per_person=persons,
                person_recall=recall, person_fpr=fpr,
                person_ba=(recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None,
                recall_people=len(recalls), fpr_people=len(fprs),
                reason=None if recalls and fprs else 'Only one answer class; balanced accuracy cannot be estimated.')
