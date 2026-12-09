"""Reuse saved X1+PVT teacher probabilities for asymmetric training targets.

CachedPVTTargets accepts a completed run01 teachers_results.json path or its
decoded mapping, plus the three aligned dataset vectors. It never fits a model.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


BETA = 0.5
MODES = ("protected_pvt", "matched_smoothing")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _people(values, context):
    _require(all(isinstance(v, int) and not isinstance(v, bool) for v in values),
             f"{context}: expected integer person IDs")
    result = frozenset(values)
    _require(len(result) == len(values), f"{context}: duplicate person ID")
    return result


@dataclass(frozen=True)
class _Fit:
    indices: np.ndarray
    q: np.ndarray
    fit_people: tuple
    heldout_person: int
    validation_people: tuple


class CachedPVTTargets:
    """Return validated training targets in exact dataset row order."""

    def __init__(self, old_report, sample_ids, y, subjects):
        self.source_path = None
        self.source_sha256 = None
        if isinstance(old_report, Mapping):
            report = old_report
        else:
            path = Path(old_report)
            raw = path.read_bytes()
            report = json.loads(raw)
            self.source_path = str(path.resolve())
            self.source_sha256 = hashlib.sha256(raw).hexdigest()
        _require(report["status"] == "complete" and report["teacher_beta"] == BETA,
                 "expected a completed R3 report with beta=0.5")
        ids = np.asarray(sample_ids)
        labels = np.asarray(y)
        people = np.asarray(subjects)
        _require(ids.ndim == 1 and len(ids) > 0 and ids.dtype.kind == "U"
                 and len(np.unique(ids)) == len(ids) and np.all(ids != ""),
                 "sample_ids must be a unique, nonempty Unicode vector")
        _require(labels.shape == ids.shape and np.array_equal(np.unique(labels), [0, 1]),
                 "y must be aligned to sample_ids and contain both binary classes")
        _require(people.shape == ids.shape and people.dtype.kind in "iu",
                 "subjects must be aligned integer IDs")
        self._ids = ids.copy()
        self._y = labels.astype(np.int8)
        self._subjects = people.copy()
        self._cohort = frozenset(people.tolist())
        self._fits = {}

        baseline = report["outer_predictions"]["R_selected"]
        self._check_rows(baseline, np.arange(len(ids)), "baseline")
        outer_id_by_person = {}
        for fold in report["folds"]:
            outer_id = fold["outer_fold"]
            heldout = fold["heldout_subject"]
            context = f"outer {outer_id}"
            _require(heldout in self._cohort and heldout not in outer_id_by_person,
                     f"{context}: invalid or duplicate held-out person")
            outer_id_by_person[heldout] = outer_id
            outer_people = _people(fold["fit_subjects"], context)
            _require(outer_people == self._cohort - {heldout}, f"{context}: invalid fit people")
            r3 = fold["arms"]["R3"]
            _require(r3["teacher_source"] == "PVT" and r3["teacher_camera_summaries"] == "R1",
                     f"{context}: R3 teacher must use X1 summaries plus PVT")
            self._store(outer_id, None, outer_people, heldout, (), r3["outer_teacher_audit"])

            inner_folds = r3["inner_folds"]
            _require(len(inner_folds) == 3, f"{context}: expected three inner folds")
            seen_val = set()
            for inner in inner_folds:
                inner_id = inner["inner_fold"]
                context_inner = f"{context}, inner {inner_id}"
                _require(inner_id is not None, f"{context_inner}: missing inner fold ID")
                fit = _people(inner["fit_subjects"], context_inner)
                val = _people(inner["val_subjects"], context_inner)
                _require(bool(val) and val < outer_people and not seen_val & val
                         and fit == outer_people - val, f"{context_inner}: invalid inner partition")
                seen_val.update(val)
                val_rows = np.flatnonzero(np.isin(self._subjects, sorted(val)))
                self._check_rows(inner["predictions"], val_rows, f"{context_inner} validation")
                self._store(outer_id, inner_id, fit, heldout, val, inner)
            _require(seen_val == outer_people, f"{context}: incomplete inner validation partition")

        _require(set(outer_id_by_person) == self._cohort, "outer folds do not cover the cohort")
        _require(all(row["outer_fold"] == outer_id_by_person[row["subject"]] for row in baseline),
                 "baseline outer fold IDs disagree with held-out people")

    def _check_rows(self, rows, indices, context):
        _require(len(rows) == len(indices), f"{context}: row count mismatch")
        for row, index in zip(rows, indices, strict=True):
            _require(row["sample_id"] == self._ids[index] and row["y"] == self._y[index]
                     and row["subject"] == self._subjects[index],
                     f"{context}: sample ID/order, label, or person mismatch at dataset row {index}")

    def _store(self, outer_id, inner_id, fit, heldout, val, record):
        key = (outer_id, inner_id)
        context = f"outer {outer_id}, inner {inner_id}"
        excluded = {heldout, *val}
        _require(key not in self._fits and bool(fit) and not fit & excluded,
                 f"{context}: duplicate fit or evaluation person included")
        teacher_fits = record["teacher_fits"]
        recipients = _people([row["target_subject"] for row in teacher_fits], context)
        _require(recipients == fit, f"{context}: teacher recipients differ from student fit people")
        for row in teacher_fits:
            recipient = row["target_subject"]
            teacher_people = _people(row["fit_subjects"], f"{context}, recipient {recipient}")
            _require(teacher_people == fit - {recipient} and bool(teacher_people)
                     and not teacher_people & excluded,
                     f"{context}, recipient {recipient}: teacher fit crosses a person boundary")

        indices = np.flatnonzero(np.isin(self._subjects, sorted(fit)))
        rows = record["teacher_oof"]
        self._check_rows(rows, indices, context)
        q = np.fromiter((row["probability"] for row in rows), dtype=np.float64, count=len(rows))
        _require(np.all((0 <= q) & (q <= 1)), f"{context}: invalid q probability")
        self._fits[key] = _Fit(indices, q, tuple(sorted(fit)), heldout, tuple(sorted(val)))

    def get(self, fold_id, inner_fold_id_or_None, fit_indices, mode, sample_weight=None):
        """Return (soft_targets, audit) after checking the exact requested fit rows.

        Pass canonical increasing dataset indices or a full-length boolean mask.
        Use None for the outer refit. No row is sorted or realigned on request.
        Optional sample_weight must contain one positive finite weight per fit
        row in that order. It determines the matched negative smoothing level.
        """
        _require(mode in MODES, f"unknown target mode: {mode!r}")
        key = (fold_id, inner_fold_id_or_None)
        if key not in self._fits:
            raise ValueError(f"no cached PVT targets for outer/inner fold {key}")
        fit = self._fits[key]
        indices = np.asarray(fit_indices)
        if indices.dtype.kind == "b":
            _require(indices.shape == self._y.shape, "boolean fit mask must cover all dataset rows")
            indices = np.flatnonzero(indices)
        _require(indices.dtype.kind in "iu" and np.array_equal(indices, fit.indices),
                 f"outer/inner fold {key}: fit indices must match verified cached rows in order")

        weights = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight)
            _require(weights.shape == indices.shape and weights.dtype.kind in "fiu"
                     and np.all(np.isfinite(weights) & (weights > 0)),
                     "sample_weight must contain one positive finite number per ordered fit row")

        targets = self._y[indices].astype(np.float64)
        neg = targets == 0
        n_negative = int(neg.sum())
        mean_negative_q = weighted_mean_negative_q = None
        unweighted_negative_target_mean = weighted_negative_target_mean = None
        if n_negative:
            q_negative = fit.q[neg]
            mean_negative_q = float(q_negative.mean())
            weighted_mean_negative_q = mean_negative_q
            if weights is not None:
                negative_weights = weights[neg]
                # Scaling keeps the weight sum finite without changing its ratios.
                negative_weights = negative_weights / np.max(negative_weights)
                weighted_mean_negative_q = float(np.average(q_negative, weights=negative_weights))

            if mode == "protected_pvt":
                targets[neg] = BETA * q_negative
            else:
                targets[neg] = BETA * weighted_mean_negative_q
            unweighted_negative_target_mean = float(targets[neg].mean())
            weighted_negative_target_mean = unweighted_negative_target_mean
            if weights is not None:
                weighted_negative_target_mean = float(np.average(targets[neg], weights=negative_weights))

        audit = {
            "mode": mode, "outer_fold": fold_id, "inner_fold": inner_fold_id_or_None,
            "teacher_source": "X1+PVT", "beta_for_negatives": BETA,
            "fit_subjects": list(fit.fit_people), "outer_heldout_subject": fit.heldout_person,
            "inner_validation_subjects": list(fit.validation_people),
            "teacher_target_exclusion_verified": True, "sample_order_and_labels_verified": True,
            "n_positive": int(len(targets) - n_negative), "n_negative": n_negative,
            "sample_weight_supplied": weights is not None,
            "mean_negative_q": mean_negative_q,
            "weighted_mean_negative_q": weighted_mean_negative_q,
            "unweighted_negative_target_mean": unweighted_negative_target_mean,
            "weighted_negative_target_mean": weighted_negative_target_mean,
            "negative_target_sum": float(targets[neg].sum()),
            "target_sum": float(targets.sum()), "source_report": self.source_path,
            "source_report_sha256": self.source_sha256,
        }
        return targets, audit
