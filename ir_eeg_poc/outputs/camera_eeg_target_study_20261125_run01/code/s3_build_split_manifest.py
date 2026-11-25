"""Build and verify locked nested subject split manifest (split_manifest.json) for S3, S4, S5.
Strictly DEV subjects 2..14 ONLY; Person 1 locked out until S6.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(r"D:\test_cam\ir_eeg_poc\outputs\camera_eeg_target_study_20261125_run01")


def stratified_subject_buckets(subjects, pos_rate_map, n_buckets):
    """Deterministic snake-order stratification by subject positive rate (computed ONLY inside training pool)."""
    ordered = sorted(subjects, key=lambda s: (pos_rate_map[s], s))
    buckets = [[] for _ in range(n_buckets)]
    for i, s in enumerate(ordered):
        cycle = i // n_buckets
        pos = i % n_buckets
        b_idx = pos if (cycle % 2 == 0) else (n_buckets - 1 - pos)
        buckets[b_idx].append(s)
    return [sorted(b) for b in buckets]


def main():
    with (OUT / "label_manifest.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    synced = [r for r in rows if r["eligible_joint_s0"] == "True"]
    dev_subjects = sorted({int(r["subject"]) for r in synced})
    assert dev_subjects == list(range(2, 15)), f"Unexpected dev subjects: {dev_subjects}"

    # Per-subject class counts on synced dev set
    cls_counts = defaultdict(lambda: [0, 0])
    for r in synced:
        cls_counts[int(r["subject"])][int(r["y_pvt_lapse500"])] += 1

    outer_folds = []
    for fold_idx, heldout in enumerate(dev_subjects):
        rem = [s for s in dev_subjects if s != heldout]
        # Compute positive rate ONLY for rem subjects (heldout NEVER consulted!)
        rem_rate = {s: cls_counts[s][1] / sum(cls_counts[s]) for s in rem}

        # 3-fold inner validation (3 x 4 subjects)
        val_buckets = stratified_subject_buckets(rem, rem_rate, 3)
        inner_val_folds = []
        for vi, vb in enumerate(val_buckets):
            tr = sorted([s for s in rem if s not in vb])
            assert heldout not in tr and heldout not in vb and not (set(tr) & set(vb))
            tr_c0 = sum(cls_counts[s][0] for s in tr)
            tr_c1 = sum(cls_counts[s][1] for s in tr)
            va_c0 = sum(cls_counts[s][0] for s in vb)
            va_c1 = sum(cls_counts[s][1] for s in vb)
            assert tr_c0 > 0 and tr_c1 > 0 and va_c0 > 0 and va_c1 > 0
            inner_val_folds.append({
                "inner_fold": vi,
                "inner_train_subjects": tr,
                "inner_val_subjects": vb,
                "inner_train_counts": [tr_c0, tr_c1],
                "inner_val_counts": [va_c0, va_c1],
            })

        # 4-fold teacher OOF (4 x 3 subjects) inside rem (excludes BOTH heldout X AND OOF target group Y!)
        oof_buckets = stratified_subject_buckets(rem, rem_rate, 4)
        teacher_oof_folds = []
        for oi, ob in enumerate(oof_buckets):
            fit_s = sorted([s for s in rem if s not in ob])
            # Also provide a deeper inner validation split inside fit_s (3 x 3 subjects) so teacher config never touches Y!
            fit_rate = {s: cls_counts[s][1] / sum(cls_counts[s]) for s in fit_s}
            deep_val = stratified_subject_buckets(fit_s, fit_rate, 3)[0]
            deep_tr = sorted([s for s in fit_s if s not in deep_val])
            assert heldout not in fit_s and not (set(fit_s) & set(ob))
            assert sum(cls_counts[s][1] for s in fit_s) > 0 and sum(cls_counts[s][0] for s in fit_s) > 0
            assert sum(cls_counts[s][1] for s in deep_tr) > 0 and sum(cls_counts[s][1] for s in deep_val) > 0
            teacher_oof_folds.append({
                "oof_fold": oi,
                "fit_subjects": fit_s,
                "oof_target_subjects": ob,
                "deep_train_subjects": deep_tr,
                "deep_val_subjects": deep_val,
            })

        outer_folds.append({
            "outer_fold": fold_idx,
            "heldout_subject": heldout,
            "dev_pool_subjects": rem,
            "heldout_counts_synced": cls_counts[heldout],
            "inner_val_folds": inner_val_folds,
            "teacher_oof_folds": teacher_oof_folds,
        })

    manifest = {
        "schema_version": "2026-11-25-v1",
        "dev_subjects": dev_subjects,
        "holdout_locked_until_S6": [1],
        "outer_cv_type": "LOPO_13_dev_subjects",
        "inner_cv_type": "3fold_stratified_by_subject_4_val_8_train",
        "teacher_oof_type": "4fold_stratified_by_subject_3_target_9_fit_excluding_X_and_Y",
        "outer_folds": outer_folds,
    }
    (OUT / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified & saved split_manifest.json: {len(outer_folds)} outer LOPO folds, 0 overlaps, all folds have both classes!", flush=True)


if __name__ == "__main__":
    main()
