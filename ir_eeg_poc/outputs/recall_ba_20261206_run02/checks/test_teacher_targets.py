"""Synthetic tests for cached teacher targets. No training or fixture files."""

import sys
from pathlib import Path
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np

from teacher_targets import CachedPVTTargets


IDS = np.array(["a0", "a1", "b0", "b1", "c0", "c1", "d0", "d1"])
SUBJECTS = np.repeat([2, 3, 4, 5], 2)
Y = np.tile([0, 1], 4)
Q = np.array([0.10, 0.20, 0.70, 0.00, 0.90, 0.30, 0.50, 0.40])


def rows_for(people):
    rows = []
    for i in np.flatnonzero(np.isin(SUBJECTS, people)):
        rows.append({"sample_id": str(IDS[i]), "subject": int(SUBJECTS[i]), "y": int(Y[i]),
                     "probability": float(Q[i]), "student_soft_target": float((Y[i] + Q[i]) / 2)})
    return rows


def train_record(people):
    return {
        "teacher_fits": [
            {"target_subject": target, "fit_subjects": [p for p in people if p != target]}
            for target in people
        ],
        "teacher_oof": rows_for(people),
    }


def fake_report():
    people = [2, 3, 4, 5]
    folds = []
    baseline = []
    for outer_id, heldout in enumerate(people):
        baseline.extend(dict(row, outer_fold=outer_id) for row in rows_for([heldout]))
        train = [p for p in people if p != heldout]
        inner = []
        for inner_id, val in enumerate(train):
            fit = [p for p in train if p != val]
            inner.append(dict(train_record(fit), inner_fold=inner_id, fit_subjects=fit,
                              val_subjects=[val], predictions=rows_for([val])))
        folds.append({
            "outer_fold": outer_id, "heldout_subject": heldout, "fit_subjects": train,
            "arms": {"R3": {
                "teacher_source": "PVT", "teacher_camera_summaries": "R1",
                "outer_teacher_audit": train_record(train), "inner_folds": inner,
            }},
        })
    return {"status": "complete", "teacher_beta": .5, "folds": folds,
            "outer_predictions": {"R_selected": baseline}}


class CachedPVTTargetsTests(unittest.TestCase):
    def build(self, changed=None):
        report = fake_report()
        if changed:
            changed(report)
        return CachedPVTTargets(report, IDS, Y, SUBJECTS)

    def test_outer_and_inner_formulas_and_unweighted_target_sums(self):
        cache = self.build()
        for inner_id, mask in [(None, SUBJECTS != 2), (0, (SUBJECTS != 2) & (SUBJECTS != 3))]:
            idx = np.flatnonzero(mask)
            q, y = Q[idx], Y[idx]
            protected, audit = cache.get(0, inner_id, idx, "protected_pvt")
            smoothing, control = cache.get(0, inner_id, mask, "matched_smoothing")
            np.testing.assert_array_equal(protected[y == 1], 1)
            np.testing.assert_array_equal(protected[y == 0], .5 * q[y == 0])
            np.testing.assert_array_equal(smoothing[y == 1], 1)
            np.testing.assert_array_equal(smoothing[y == 0], .5 * q[y == 0].mean())
            self.assertAlmostEqual(audit["negative_target_sum"], control["negative_target_sum"])
            self.assertAlmostEqual(audit["target_sum"], control["target_sum"])
            self.assertEqual(audit["outer_heldout_subject"], 2)
            self.assertEqual(audit["inner_validation_subjects"], [] if inner_id is None else [3])

    def test_request_rejects_wrong_order_and_wrong_rows(self):
        cache = self.build()
        valid = np.flatnonzero(SUBJECTS != 2)
        for bad in (valid[::-1], valid[[0, 0, 2, 3, 4, 5]], np.arange(8), valid.astype(float)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "fit indices"):
                cache.get(0, None, bad, "protected_pvt")
        with self.assertRaisesRegex(ValueError, "no cached"):
            cache.get(0, 5, valid, "protected_pvt")
        with self.assertRaisesRegex(ValueError, "unknown target mode"):
            cache.get(0, None, valid, "unsupported")

    def test_weighted_smoothing_matches_the_weighted_target_mass(self):
        cache = self.build()
        for inner_id, mask in [(None, SUBJECTS != 2), (0, (SUBJECTS != 2) & (SUBJECTS != 3))]:
            with self.subTest(inner_id=inner_id):
                indices = np.flatnonzero(mask)
                weights = np.arange(1.0, len(indices) + 1.0)
                neg = Y[indices] == 0
                protected, audit = cache.get(0, inner_id, indices, "protected_pvt", weights)
                smoothing, control = cache.get(0, inner_id, indices, "matched_smoothing", weights)
                original, _ = cache.get(0, inner_id, indices, "protected_pvt")
                expected = np.average(.5 * Q[indices][neg], weights=weights[neg])
                np.testing.assert_array_equal(protected, original)
                np.testing.assert_array_equal(smoothing[~neg], 1)
                np.testing.assert_allclose(smoothing[neg], expected)
                self.assertAlmostEqual(weights[neg] @ protected[neg], weights[neg] @ smoothing[neg])
                self.assertAlmostEqual(weights @ protected, weights @ smoothing)
                self.assertAlmostEqual(audit["weighted_negative_target_mean"], expected)
                self.assertAlmostEqual(control["weighted_negative_target_mean"], expected)
                self.assertNotAlmostEqual(audit["unweighted_negative_target_mean"],
                                          control["unweighted_negative_target_mean"])

    def test_sample_weight_must_be_positive_finite_and_aligned(self):
        cache = self.build()
        indices = np.flatnonzero(SUBJECTS != 2)
        n = len(indices)
        invalid = [np.ones(n - 1), np.ones((n, 1))]
        invalid.extend(np.r_[value, np.ones(n - 1)] for value in (0, -1, np.nan, np.inf))
        for weights in invalid:
            for mode in ("protected_pvt", "matched_smoothing"):
                with self.subTest(weights=weights, mode=mode), self.assertRaisesRegex(ValueError, "sample_weight"):
                    cache.get(0, None, indices, mode, sample_weight=weights)

    def test_dataset_order_and_label_mismatches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "baseline: sample ID/order"):
            CachedPVTTargets(fake_report(), IDS[::-1], Y[::-1], SUBJECTS[::-1])
        with self.assertRaisesRegex(ValueError, "baseline: sample ID/order"):
            CachedPVTTargets(fake_report(), IDS, 1 - Y, SUBJECTS)

    def test_cached_q_row_order_is_checked(self):
        def change(report):
            report["folds"][0]["arms"]["R3"]["outer_teacher_audit"]["teacher_oof"].reverse()
        with self.assertRaisesRegex(ValueError, "sample ID/order"):
            self.build(change)

    def test_recipient_test_and_inner_validation_cannot_enter_teacher_fit(self):
        # Outer 0 holds person 2 out; inner 0 validates person 3 and fits people 4–5.
        for invalid_person in (2, 3, 4):
            def change(report):
                record = report["folds"][0]["arms"]["R3"]["inner_folds"][0]["teacher_fits"][0]
                record["fit_subjects"] = [invalid_person]
            with self.subTest(person=invalid_person), self.assertRaisesRegex(ValueError, "person boundary"):
                self.build(change)

    def test_inner_validation_rows_are_checked(self):
        def change(report):
            report["folds"][0]["arms"]["R3"]["inner_folds"][0]["predictions"] = rows_for([2])
        with self.assertRaisesRegex(ValueError, "validation: sample ID/order"):
            self.build(change)

    def test_cached_teacher_source_and_q_values_are_checked(self):
        def change_teacher(report):
            report["folds"][0]["arms"]["R3"]["teacher_camera_summaries"] = "R0"

        def change_q(report):
            report["folds"][0]["arms"]["R3"]["outer_teacher_audit"]["teacher_oof"][0]["probability"] = np.nan

        with self.assertRaisesRegex(ValueError, "X1 summaries"):
            self.build(change_teacher)
        with self.assertRaisesRegex(ValueError, "invalid q"):
            self.build(change_q)


if __name__ == "__main__":
    unittest.main()
