"""Threshold selection by person-mean balanced accuracy or near-optimal recall."""

from __future__ import annotations

import numpy as np


def choose_threshold(y, p, subjects, policy="ba"):
    """Return a threshold and its inner-set person rates as a dictionary.

    Predictions are positive at score >= threshold. Every distinct observed
    score plus its all-negative endpoint represents every achievable decision.
    Recall gives equal weight to people with positives, and false-positive rate
    gives equal weight to people with negatives. Both classes are required.

    "ba" maximizes balanced accuracy, then recall, then prefers a lower
    threshold. "recall_near_ba" maximizes recall within 0.02 of best balanced
    accuracy, then balanced accuracy, then prefers a lower threshold.
    """
    if policy not in ("ba", "recall_near_ba"):
        raise ValueError(f"Unknown threshold policy: {policy!r}")

    labels = np.asarray(y)
    scores = np.asarray(p, dtype=np.float64)
    people = np.asarray(subjects)
    if labels.ndim != 1 or labels.shape != scores.shape or labels.shape != people.shape:
        raise ValueError("y, p and subjects must be aligned one-dimensional arrays")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("threshold selection requires binary labels and both classes")
    if not np.isfinite(scores).all():
        raise ValueError("threshold scores must be finite")
    if people.dtype.kind in "fc" and not np.isfinite(people).all():
        raise ValueError("subject IDs must be finite")

    score_levels, level_index = np.unique(scores, return_inverse=True)
    thresholds = np.append(score_levels, np.nextafter(score_levels[-1], np.inf))
    rates = {}
    for label in (0, 1):
        mask = labels == label
        _, person_index, counts = np.unique(people[mask], return_inverse=True, return_counts=True)
        window_weight = 1.0 / (len(counts) * counts[person_index])
        weight_by_score = np.bincount(
            level_index[mask], weights=window_weight, minlength=len(score_levels)
        )
        rate = np.cumsum(weight_by_score[::-1])[::-1]
        rates[label] = np.append(np.clip(rate, 0.0, 1.0), 0.0)

    recall, fpr = rates[1], rates[0]
    ba = (recall + 1.0 - fpr) / 2.0
    best_ba = float(ba.max())
    # Ignore floating-point roundoff when breaking ties between equal rates.
    recall_rank, ba_rank = np.round(recall, 12), np.round(ba, 12)
    if policy == "ba":
        candidates = np.arange(len(thresholds))
        order = np.lexsort((thresholds[candidates], -recall_rank[candidates], -ba_rank[candidates]))
    else:
        candidates = np.flatnonzero(ba >= best_ba - 0.02 - 1e-12)
        order = np.lexsort((thresholds[candidates], -ba_rank[candidates], -recall_rank[candidates]))
    winner = candidates[order[0]]
    return {
        "threshold": float(thresholds[winner]),
        "person_recall": float(recall[winner]),
        "person_fpr": float(fpr[winner]),
        "person_ba": float(ba[winner]),
        "best_ba": best_ba,
    }
