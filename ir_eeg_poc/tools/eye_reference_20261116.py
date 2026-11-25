"""Past/current-only per-eye reference, independent of all target labels."""
from collections import deque
import numpy as np

CONFIG = dict(version='ear-reference-20261116-v1', quantile=.90, history_seconds=600.,
              minimum_samples=50, minimum_span_seconds=9.8, update_seconds=1.,
              reference_floor=1e-4, gap_reset_seconds=30.,
              reference_update='max(previous_reference, current_past_q90)',
              session_reset=True, distinct_source_samples_required=True,
              pending='relative NaN; preserve raw and source missing separately',
              scope='unsupervised opening proxy, not confirmed physiological open level',
              rationale='50 samples at 5 Hz span 9.8 seconds; nondecreasing reference prevents prolonged low EAR dragging reference down; may retain an excessive early reference')


def causal_reference(times, raw, sample_ids=None):
    """One session, strict chronological input; never ffill missing values.

    Caller must reset at identity/session changes. sample_ids guards repeated source
    frames; default uses each timestamp as a distinct measurement. Invalid samples
    never update the buffer, nor yield a relative measurement. Reference remains
    available across short gaps; gaps >30 s reset calibration for that eye.
    """
    times = np.asarray(times, float)
    raw = np.asarray(raw, float)
    assert raw.shape == (len(times), 2)
    assert np.isfinite(times).all() and np.all(np.diff(times) > 0)
    ids = times if sample_ids is None else np.asarray(sample_ids)
    assert len(ids) == len(times)
    relative = np.full_like(raw, np.nan)
    reference = np.full_like(raw, np.nan)
    calibrated = np.zeros_like(raw, dtype=bool)
    reason = np.full(raw.shape, 'calibration_pending', dtype='<U32')
    candidate = np.full_like(raw, np.nan)
    for eye in range(2):
        buf = deque()
        ref = np.nan
        last_valid = -np.inf
        last_update = -np.inf
        seen = set()
        for i, (t, x) in enumerate(zip(times, raw[:, eye])):
            if t - last_valid > CONFIG['gap_reset_seconds'] and (buf or np.isfinite(ref)):
                buf.clear(); seen.clear(); ref = np.nan; last_update = -np.inf
            while buf and buf[0][0] < t - CONFIG['history_seconds']:
                _, _, old_id = buf.popleft(); seen.discard(old_id)
            valid = np.isfinite(x) and 0 <= x <= 1.5
            if valid:
                sid = ids[i].item() if isinstance(ids[i], np.generic) else ids[i]
                if sid not in seen:
                    buf.append((float(t), float(x), sid)); seen.add(sid)
                last_valid = t
                if (len(buf) >= CONFIG['minimum_samples'] and
                    t - buf[0][0] >= CONFIG['minimum_span_seconds'] - 1e-8 and
                    t - last_update >= CONFIG['update_seconds'] - 1e-8):
                    q = float(np.quantile([v[1] for v in buf], CONFIG['quantile']))
                    candidate[i, eye] = q
                    if q > CONFIG['reference_floor']:
                        ref = q if not np.isfinite(ref) else max(ref, q)
                    last_update = t
            reference[i, eye] = ref
            calibrated[i, eye] = np.isfinite(ref)
            if not valid:
                reason[i, eye] = 'source_missing_or_invalid'
            elif np.isfinite(ref):
                relative[i, eye] = x / ref
                reason[i, eye] = 'ok_proxy_not_confirmed_open'
    return dict(relative=relative, reference=reference, calibrated=calibrated,
                reason=reason, candidate=candidate)


def verify_reference():
    """Checks causal prefixes, per-eye missingness, drift and gap reset."""
    t = np.arange(4000) / 5
    x = np.full((len(t), 2), .3)
    x[500:, 0] = .1
    x[100:200, 1] = np.nan
    a = causal_reference(t, x)
    b = causal_reference(t[:777], x[:777])
    for k in ('relative', 'reference', 'calibrated', 'reason'):
        assert np.array_equal(a[k][:777], b[k], equal_nan=True) if a[k].dtype.kind == 'f' else np.array_equal(a[k][:777], b[k])
    assert np.isnan(a['relative'][:49]).all()
    assert np.isnan(a['relative'][100:200, 1]).all()
    assert a['reference'][-1, 0] == .3
    assert np.isclose(a['relative'][-1, 0], 1/3)
    sparse = x[:300].copy(); sparse[60:240] = np.nan
    c = causal_reference(t[:300], sparse)
    assert np.isnan(c['reference'][220]).all()
    assert np.isnan(c['relative'][240:289]).all()
    rep = causal_reference(t[:70], x[:70], np.repeat(np.arange(35), 2))
    assert not rep['calibrated'].any()
    return dict(prefix_invariance=True, no_future=True, missing_never_closed=True,
                prolonged_low_reference_drift_prevented=True, long_gap_reset=True,
                repeated_source_frames_not_counted_as_new=True,
                limitation='nondecreasing proxy can overestimate reference; never certified as normal-open without labels')
