"""Causal trailing-window features, shared by offline replay and webcam research."""
from common_runtime import *

QUALITY = dict(edge_tolerance_s=.25, maximum_sample_gap_s=1.,
               minimum_observed_per_60s=360, minimum_valid_fraction=.5)


def coverage(S, a, b):
    m = (S['t'] >= a) & (S['t'] < b)
    ts = S['t'][m]
    if not len(ts):
        return dict(ok=False, reason='no_samples', samples=0, valid_fraction=0.)
    fraction = float(S['valid'][m].mean())
    gap = float(np.diff(ts).max()) if len(ts) > 1 else b-a
    ok = (len(ts) >= QUALITY['minimum_observed_per_60s'] and
          fraction >= QUALITY['minimum_valid_fraction'] and
          ts[0] <= a+QUALITY['edge_tolerance_s'] and
          ts[-1] >= b-QUALITY['edge_tolerance_s'] and
          gap <= QUALITY['maximum_sample_gap_s'])
    return dict(ok=bool(ok), samples=len(ts), valid_fraction=fraction,
                first_s=float(ts[0]), last_s=float(ts[-1]), max_gap_s=gap,
                reason='' if ok else 'insufficient_time_coverage_or_landmarks')


def reference_from(raw, end):
    p = K.prefix(raw, end)
    if not p['available'] or len(p['X']) < 3:
        return None
    return dict(baseline=np.median(p['X'][:3], axis=0),
                ready_s=max(float(p['edges'][2, 1]), p['mouth_ready_s']))


def rolling_vector(raw, end, reference, retained=False):
    if end < 120:
        return dict(available=False, reason='initial120s_not_complete')
    S = K.series(raw, end)
    valid = np.flatnonzero(S['valid'])
    if len(valid) < 720:
        return dict(available=False, reason='mouth_reference_not_ready')
    base = float(np.nanmedian(S['mar'][valid[:720]]))
    ready = float(S['t'][valid[719]])
    if reference is None or (not retained and reference['ready_s'] > end):
        return dict(available=False, reason='personal_reference_not_ready')
    rows, checks = [], []
    for stop in (end-60, end-30, end):
        checks.append(coverage(S, stop-60, stop))
        if not checks[-1]['ok']:
            return dict(available=False, reason=checks[-1]['reason'], quality=checks)
        f = K.window(S, stop-60, stop, base)
        if f is None:
            return dict(available=False, reason='invalid_subwindow', quality=checks)
        rows.append([f[n] for n in K.NAMES])
    absolute = np.mean(rows, axis=0)
    x = absolute-np.asarray(reference['baseline'])
    if not np.isfinite(x).all():
        return dict(available=False, reason='nonfinite_features', quality=checks)
    return dict(available=True, reason='', x=x, absolute10=absolute,
                mouth_ready_s=ready, reference_ready_s=reference['ready_s'],
                last_source_s=float(S['t'][-1]), quality=checks)
