"""Read-only diagnosis of legacy caches. Writes reports beside this script."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
BROW = OUTPUTS / "brow_mouth_eye_forecast_20261206_run01"
RECALL = OUTPUTS / "recall_ba_20261206_run02"
STUDY = OUTPUTS / "camera_eeg_target_study_20261125_run01"
V32 = OUTPUTS / "v3_2_pc_first_20261128"
V2 = OUTPUTS / "fullface_eeg_distill_v2_20261126_run01"
V2_REF = V32 / "v2_ref_snapshot"
EEG_CACHE = V2 / "p3_eeg_teacher/drozy_m1a_eeg_psg_v2.npz"
EXTRACTOR = V2_REF / "code/p3_extract_eeg_psg.py"
SPLIT = BROW / "split.json"
CHANNELS = ("Fz", "Cz", "C3", "C4", "Pz")
DERIVATIONS = CHANNELS + ("Cz-Pz", "C3-C4", "C3-Pz", "C4-Pz", "Fz-Pz")
BANDS_HZ = ((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30))
EOG_CHANNELS = ("EOG-V", "EOG-H")
MINI_CHANNELS = CHANNELS[1:]
IDENTITY = ("sample_ids", "subjects", "keys", "y", "t")
RECALL_NAMES = ("T_selected", "T_protected", "T_smooth")
BROW_NAMES = ("R_selected", "R3", "R4")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (archive.files if keys is None else keys)}


def cached_shape(path, key):
    with ZipFile(path) as archive, archive.open(f"{key}.npy") as member:
        version = np.lib.format.read_magic(member)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, _, dtype = readers[version](member)
        assert dtype == np.dtype(np.float32)
        return list(shape)


def relative(path):
    return path.relative_to(OUTPUTS).as_posix()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(name, rows, fields=None):
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if fields is None else fields)
        writer.writeheader()
        writer.writerows(rows)


def unique_index(values):
    keyed = {value: i for i, value in enumerate(values)}
    assert len(keyed) == len(values), "Duplicate cache row identity"
    return keyed


def source_index(rows):
    rows = [row for row in rows if row["task"] in {"M1a_forecast", "M1a_assess"}]
    locators = [(row["task"], row["key"], int(row["input_end_s"])) for row in rows]
    return {key: rows[i] for key, i in unique_index(locators).items()}


def verify_source(row, cache_index, subject, start, end, eligibility):
    assert int(row["subject"]) == subject
    assert (int(row["input_start_s"]), int(row["input_end_s"])) == (start, end)
    assert row["sync_verified"] == row[eligibility] == "True"
    return cache_index[row["sample_id"]]


def eeg_feature_names():
    stats = ("mean_ln_power", "sd_ln_power", "q90_minus_q50_ln_power", "max_minus_median_ln_power")
    spectral = [f"{stat}__{ch}__{lo}_{hi}Hz" for stat in stats
                for ch in DERIVATIONS for lo, hi in BANDS_HZ]
    ratios = [f"{ratio}__{ch}" for ratio in ("ln_theta_over_beta", "ln_lowalpha_over_highalpha",
                                            "ln_theta_alpha_over_beta") for ch in DERIVATIONS]
    covariance = [f"logcov_vec__{a}__{b}" for i, a in enumerate(CHANNELS) for b in CHANNELS[i:]]
    return spectral + ratios + ["trend_ln_theta_alpha_over_beta", "ln_mean_block_sd_uV"] + covariance


def eog_feature_names():
    stats = ("ln_slow_eye_power", "ln_fast_eye_power", "ln_slow_over_total_power",
             "ln_slow_over_fast_power", "sd_block_ln_slow_power", "q90_minus_q50_block_ln_slow_power",
             "ln_p90_abs_uV", "ln_sd_uV")
    return [f"{stat}__{ch}" for stat in stats for ch in EOG_CHANNELS] + ["ln_slow_power_sum"]


def reconstruct_pvt(study_events, key, start, end):
    events = study_events[key]
    selected = events[(events[:, 0] >= start) & (events[:, 1] < end) & (events[:, 2] >= 0.1)]
    assert len(selected) >= 3
    return selected


def align(data, manifest, historic, cache, assess_shape):
    forecast_index = unique_index(cache["fc_sample_ids"])
    assess_index = unique_index(cache["sample_ids"])
    study_events = defaultdict(list)
    for row in read_csv(STUDY / "s0_dev_rt_events.csv"):
        study_events[row["key"]].append([float(row[k]) for k in ("stim_s", "resp_s", "local_rt")])
    study_events = {key: np.array(value) for key, value in study_events.items()}
    sync = {row["key"]: row for row in read_csv(STUDY / "sync_audit.csv")}
    rows = []
    assert len(data["sample_ids"]) == len(manifest) == 248
    assert set(data["subjects"]) == set(range(2, 15)) and sum(data["y"]) == 51
    unique_index(data["sample_ids"])
    assert assess_shape == {
        "eeg": [len(assess_index), 2, 10, 5, 384],
        "eog": [len(assess_index), 2, 10, 2, 384],
    }
    for i, row in enumerate(manifest):
        key, t, subject = row["key"], row["t"], row["subject"]
        label_start, label_end = t + 30, t + 60
        assert (row["sample_id"], subject, key, row["y"], t) == tuple(data[k][i] for k in IDENTITY)
        assert (row["input_start"], row["input_end"]) == (t - 60, t)
        assert (row["label_start"], row["label_end"]) == (label_start, label_end)
        pvt = reconstruct_pvt(study_events, key, t - 60, t)
        rt = pvt[:, 2]
        np.testing.assert_allclose(data["PVT"][i],
                                   [rt.mean(), (rt >= 0.5).mean(), rt.std(), np.log1p(len(rt))],
                                   rtol=0, atol=1e-7)
        assert pvt[:, 1].max() == row["past_pvt_max_response_s"] < t
        # Outcome verification only. Export no future PVT predictors or continuous outcome.
        outcome = reconstruct_pvt(study_events, key, label_start, label_end)
        assert len(outcome) == row["n_label_responses"]
        assert np.isclose(outcome[:, 2].mean(), row["mean_future_rt_s"], atol=1e-12, rtol=0)
        assert int(outcome[:, 2].mean() >= 0.450) == row["y"]

        past = historic["M1a_forecast", key, t]
        past_i = verify_source(past, forecast_index, subject, t - 30, t, "eligible_joint_eeg_mode0")
        assert past["eligible_joint_psg_mode0"] == "True"
        assert cache["fc_subjects"][past_i] == subject
        np.testing.assert_array_equal(cache["fc_eeg_m0"][past_i], data["EEG"][i])
        offset = float(past["cam_offset_ms"])
        trace_sync = sync[key]
        assert trace_sync["cam_ok"] == "True" and float(trace_sync["cam_med_ms"]) == offset
        assert float(trace_sync["resp_p95_ms"]) <= 30 and float(trace_sync["resp_uniq"]) >= 0.95
        past_end_idx = int(np.floor((t + offset / 1000) * 128))
        assert past_end_idx <= t * 128 and past_end_idx >= 3840

        f_row = historic.get(("M1a_forecast", key, label_end))
        a_row = historic.get(("M1a_assess", key, label_end))
        f_i = a_i = -1
        if f_row and f_row["sample_id"] in forecast_index:
            f_i = verify_source(f_row, forecast_index, subject, label_start, label_end,
                                "eligible_joint_eeg_mode0")
            assert cache["fc_subjects"][f_i] == subject and f_row["eligible_joint_psg_mode0"] == "True"
            assert float(f_row["cam_offset_ms"]) == offset
        if a_row and a_row["sample_id"] in assess_index:
            a_i = verify_source(a_row, assess_index, subject, t, label_end, "eligible_joint_eeg_mode0")
            assert cache["subjects"][a_i] == subject
            assert float(a_row["cam_offset_ms"]) == offset
        a_eog_eligible = a_i >= 0 and a_row["eligible_joint_psg_mode0"] == "True"
        future_end_idx = int(np.floor((label_end + offset / 1000) * 128))
        rows.append(dict(source_row=i, sample_id=row["sample_id"], subject=subject, key=key, t_s=t,
                         y=row["y"], camera_start_s=t - 60, camera_end_s=t,
                         past_pvt_max_response_s=float(pvt[:, 1].max()),
                         past_eeg_start_s=t - 30, past_eeg_end_s=t,
                         past_fc_id=past["sample_id"], past_fc_index=past_i, cam_offset_ms=offset,
                         resp_p95_ms=float(trace_sync["resp_p95_ms"]), resp_match_fraction=float(trace_sync["resp_uniq"]),
                         nov25_joint_sync_ok=trace_sync["joint_sync_ok"] == "True",
                         past_edf_start_index=past_end_idx - 3840, past_edf_end_index=past_end_idx,
                         target_start_s=label_start, target_end_s=label_end,
                         future_edf_start_index=future_end_idx - 3840, future_edf_end_index=future_end_idx,
                         future_fc_candidate_id=f_row["sample_id"] if f_row else "",
                         future_fc_status=f_row["status"] if f_row else "absent_from_forecast_grid",
                         future_fc_index=f_i, future_assess_candidate_id=a_row["sample_id"] if a_row else "",
                         future_assess_status=a_row["status"] if a_row else "absent_from_assessment_grid",
                         future_assess_index=a_i, future_assess_half=1 if a_i >= 0 else -1,
                         future_assess_eog_eligible=a_eog_eligible,
                         preferred_future_source="forecast" if f_i >= 0 else
                         "assessment_second_half" if a_i >= 0 else "missing"))
    return rows


def verify_splits(split, subjects):
    folds = split["outer_folds"]
    people = set(subjects)
    assert len(folds) == len(people)
    assert {f["heldout_subject"] for f in folds} == people
    assert len({f["outer_fold"] for f in folds}) == len(people)
    outer_fold = np.full(len(subjects), -1, dtype=np.int64)
    for fold in folds:
        heldout = fold["heldout_subject"]
        dev = set(fold["dev_pool_subjects"])
        assert dev == people - {heldout}
        outer_fold[subjects == heldout] = fold["outer_fold"]
        seen = set()
        for subfold in fold["inner_val_folds"]:
            fit = set(subfold["inner_train_subjects"])
            val = set(subfold["inner_val_subjects"])
            assert fit == dev - val and val <= dev and not seen & val
            seen |= val
        assert seen == dev
    return folds, outer_fold


def count_coverage(selected):
    return dict(n_rows=len(selected), n_people=len({x["subject"] for x in selected}),
                n_sessions=len({x["key"] for x in selected}),
                rows_by_subject=dict(sorted(Counter(x["subject"] for x in selected).items())))


def fit_coverage(rows, people):
    subset = [x for x in rows if x["subject"] in people]
    return dict(n_rows=len(subset), n_people=len({x["subject"] for x in subset}))


def future_summary(rows, folds):
    forecast = [x for x in rows if x["future_fc_index"] >= 0]
    assessment = [x for x in rows if x["future_assess_index"] >= 0]
    union = [x for x in rows if x["preferred_future_source"] != "missing"]
    missing = [x for x in rows if x["preferred_future_source"] == "missing"]
    fs, ats = ({x["sample_id"] for x in subset} for subset in (forecast, assessment))
    support = {}
    for name, subset in (("forecast", forecast), ("union", union)):
        support[name] = [
            dict(outer_fold=fold["outer_fold"], heldout_subject=fold["heldout_subject"],
                 outer_train=fit_coverage(subset, fold["dev_pool_subjects"]),
                 inner_train=[
                     dict(inner_fold=f["inner_fold"], **fit_coverage(subset, f["inner_train_subjects"]))
                     for f in fold["inner_val_folds"]])
            for fold in folds
        ]
    return dict(
        forecast_table=count_coverage(forecast), assessment_second_half=count_coverage(assessment),
        union=count_coverage(union), overlap_rows=len(fs & ats), assessment_only_rows=len(ats - fs),
        forecast_only_rows=len(fs - ats), missing_both_ids=[x["sample_id"] for x in missing],
        eog_preferred_source=count_coverage([x for x in rows if x["future_fc_index"] >= 0
                                             or x["future_assess_eog_eligible"]]),
        missing_forecast_count_by_t=dict(sorted(Counter(x["t_s"] for x in rows
                                                       if x["future_fc_index"] < 0).items())),
        training_support_by_fold=support,
        forecast_indexer="fc_eeg_m0[future_fc_index] / fc_eog_m0[future_fc_index]",
        assessment_indexer="X_eeg_raw[future_assess_index, 1] / X_eog_raw[future_assess_index, 1]",
        assessment_preprocessing="Already causally filtered/downsampled; apply p3 extractor only to second half, never use tab_eeg_m0 or aux_targets from the assessment row as substitute.",
        availability_bias="The historical joint cache inherited camera coverage and synchronization eligibility for its source intervals. The new camera model must not read future camera values or use this supervision mask as input or an evaluation filter.",
        bounded_future_option="If authorized, predict a fixed continuous future EEG summary from past camera with a small training-only auxiliary head. Predeclare the target (for example Pz log theta/beta), mask five missing targets, retain the existing binary outcome and strip the auxiliary head for all evaluation.",
        prediction_contract="All 248 outer rows are scored with camera before t. Future EEG/EOG values and coverage flags may supervise only the corresponding training rows. Mask unavailable auxiliary targets. Never concatenate future information to camera inputs or use future PVT as a predictor.",
        controls="Lock no-teacher camera, dedicated EOG auxiliary, and train-only shuffled future EEG auxiliary with the same mask, capacity and loss weight. Subject-separate outer and inner folds; any learned target transforms or teachers fit only on the actual training people for that fit.",
        scope="Coverage by IDs, intervals, eligibility and raw-array headers only. No signal values were inspected in the future-target role.",
    )


def auc(y, probability):
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(probability, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def within_auc(y, probability, people):
    scores = [auc(y[people == person], probability[people == person]) for person in np.unique(people)]
    return float(np.mean([x for x in scores if x is not None]))


def score_arrays(data, archive, arm, policy, archived_metrics):
    prefix = arm if policy is None else f"{arm}_{policy}"
    probability = archive[f"{arm}_probability"]
    pred = archive[f"{prefix}_prediction"]
    threshold = archive[f"{prefix}_threshold"]
    y, people = data["y"], data["subjects"]
    assert len(y) == len(probability) == len(pred) == len(threshold)
    assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
    assert np.isfinite(threshold).all()
    np.testing.assert_array_equal(pred, probability >= threshold)
    tn, fp, fn, tp = (int(((y == a) & (pred == b)).sum()) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)))
    assert [tn, fp, fn, tp] == [archived_metrics["pooled"][k] for k in ("tn", "fp", "fn", "tp")]
    groups_pos = [(people == p) & (y == 1) for p in np.unique(people)]
    groups_neg = [(people == p) & (y == 0) for p in np.unique(people)]
    person_rec = float(np.mean([pred[m].mean() for m in groups_pos if m.any()]))
    person_fpr = float(np.mean([pred[m].mean() for m in groups_neg if m.any()]))
    metrics = dict(tn=tn, fp=fp, fn=fn, tp=tp, person_recall=person_rec, person_fpr=person_fpr,
                   person_ba=(person_rec + 1 - person_fpr) / 2, pooled_auc=auc(y, probability),
                   within_person_auc_mean=within_auc(y, probability, people),
                   brier=float(np.mean((probability - y) ** 2)))
    for name in ("person_recall", "person_fpr", "person_ba", "within_person_auc_mean"):
        np.testing.assert_allclose(metrics[name], archived_metrics[name], rtol=0, atol=1e-12)
    return metrics, (probability, pred, threshold)


def verify_archive(archive, data, outer_fold):
    for key in IDENTITY:
        if key in archive or key != "t":
            np.testing.assert_array_equal(archive[key], data[key])
    np.testing.assert_array_equal(archive["outer_fold"], outer_fold)


def check_context_teacher(data, targets, fit_audit, trainer_people):
    ids = data["sample_ids"]
    index = unique_index(ids)
    metadata = {r["target_subject"]: set(r["fit_subjects"]) for r in fit_audit}
    assert len(metadata) == len(fit_audit) and set(metadata) == set(trainer_people)
    for target, fit in metadata.items():
        assert fit == set(trainer_people) - {target}
    unique_index([r["sample_id"] for r in targets])
    rows = np.array([index[r["sample_id"]] for r in targets])
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(np.isin(data["subjects"], trainer_people)))
    for row, target in zip(rows, targets, strict=True):
        assert (target["key"], target["subject"], target["y"]) == (
            data["keys"][row], data["subjects"][row], data["y"][row])
    p = np.array([r["probability"] for r in targets])
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return rows, p


def frozen_diagnostics(data, folds, outer_fold):
    brow_archive = read_npz(BROW / "teachers/teachers_predictions.npz")
    brow_report = read_json(BROW / "teachers/teachers_results.json")
    recall_archive = read_npz(RECALL / "protected_teacher_scores.npz")
    recall_report = read_json(RECALL / "protected_teacher_results.json")
    follow_archive = read_npz(RECALL / "followup_scores.npz")
    follow_report = read_json(RECALL / "followup_results.json")
    for archive in (brow_archive, recall_archive, follow_archive):
        verify_archive(archive, data, outer_fold)
    metrics, scores, comparisons, transitions = {}, {}, {}, []
    direct_oof = defaultdict(list)
    for arm in BROW_NAMES:
        name = f"brow01/{arm}"
        metrics[name], scores[name] = score_arrays(data, brow_archive, arm, None, brow_report["metrics"][arm])
        for i, row in enumerate(brow_report["outer_predictions"][arm]):
            assert row["sample_id"] == data["sample_ids"][i] and row["outer_fold"] == outer_fold[i]
            assert (row["probability"], row["decision"], row["threshold"]) == tuple(x[i] for x in scores[name])
    for fold, report in zip(folds, brow_report["folds"], strict=True):
        fid = fold["outer_fold"]
        test = outer_fold == fid
        assert fid == report["outer_fold"] and fold["heldout_subject"] == report["heldout_subject"]
        assert set(report["fit_subjects"]) == set(fold["dev_pool_subjects"])
        selected_camera = report["selected_camera"]
        np.testing.assert_array_equal(brow_archive["selected_camera"][test], selected_camera)
        np.testing.assert_array_equal(scores["brow01/R_selected"][2][test],
                                      report["camera_inner"][selected_camera]["threshold"])
        for arm in ("R3", "R4"):
            detail = report["arms"][arm]
            assert detail["teacher_source"] == {"R3": "PVT", "R4": "EEG"}[arm]
            np.testing.assert_array_equal(scores[f"brow01/{arm}"][2][test],
                                          detail["inner_operating_point"]["threshold"])
            for subfold, entry in zip(fold["inner_val_folds"], detail["inner_folds"], strict=True):
                assert entry["inner_fold"] == subfold["inner_fold"]
                assert entry["fit_subjects"] == subfold["inner_train_subjects"]
                assert entry["val_subjects"] == subfold["inner_val_subjects"]
                check_context_teacher(data, entry["teacher_oof"], entry["teacher_fits"], entry["fit_subjects"])
            outer = detail["outer_teacher_audit"]
            idx, p = check_context_teacher(data, outer["teacher_oof"], outer["teacher_fits"], report["fit_subjects"])
            y, people = data["y"][idx], data["subjects"][idx]
            direct_oof[arm].append(dict(outer_context=fid, n_rows=len(idx), pooled_auc=auc(y, p),
                                        within_person_auc=within_auc(y, p, people),
                                        brier=float(np.mean((p - y) ** 2))))

    runs = [(arm, ("ba", "recall_near_ba"), recall_archive, recall_report) for arm in RECALL_NAMES]
    runs.append(("F_MEAN", ("ba",), follow_archive, follow_report))
    for arm, policies, archive, report in runs:
        for policy in policies:
            name = f"recall02/{arm}/{policy}"
            saved = report["evaluations"][arm][policy]
            metrics[name], scores[name] = score_arrays(data, archive, arm, policy, saved["metrics"])
            for entry in saved["folds"]:
                test = outer_fold == entry["outer_fold"]
                assert np.all(data["subjects"][test] == entry["heldout_subject"])
                np.testing.assert_array_equal(scores[name][2][test], entry["inner_point"]["threshold"])
    pairs = [
        ("brow01/R_selected", "brow01/R4"),
        ("brow01/R_selected", "brow01/R3"),
        ("recall02/F_MEAN/ba", "brow01/R4"),
    ]
    for policy in ("ba", "recall_near_ba"):
        pairs.extend((f"recall02/{baseline}/{policy}", f"recall02/T_protected/{policy}")
                     for baseline in ("T_selected", "T_smooth"))
    for baseline, candidate in pairs:
        before_p, before_d, before_t = scores[baseline]
        after_p, after_d, after_t = scores[candidate]
        by_change = defaultdict(list)
        for i in np.flatnonzero(before_d != after_d):
            y, old, new = int(data["y"][i]), int(before_d[i]), int(after_d[i])
            change = {(1, 1): "fn_recovered", (1, 0): "tp_lost",
                      (0, 1): "fp_added", (0, 0): "fp_removed"}[y, new]
            by_change[change].append(int(data["subjects"][i]))
            transitions.append(dict(baseline=baseline, candidate=candidate, change=change,
                                    sample_id=data["sample_ids"][i], subject=data["subjects"][i],
                                    key=data["keys"][i], t_s=int(data["t"][i]), y=y,
                                    outer_fold=int(outer_fold[i]), baseline_p=float(before_p[i]),
                                    baseline_threshold=float(before_t[i]), baseline_decision=old,
                                    candidate_p=float(after_p[i]), candidate_threshold=float(after_t[i]),
                                    candidate_decision=new))
        pair = f"{baseline} -> {candidate}"
        comparisons[pair] = {
            change: dict(n_rows=len(by_change[change]), n_people=len(set(by_change[change])),
                         rows_by_subject=dict(sorted(Counter(by_change[change]).items())))
            for change in ("fn_recovered", "tp_lost", "fp_added", "fp_removed")
        }
    history = dict(
        recorded_metrics=metrics, decision_changes=comparisons,
        direct_brow_teacher_train_pool_oof={
            "comparability": "Each context excludes its outer person; each row also excludes its own person from teacher fit. These are repeated training-pool scores, with no locked teacher decisions. No direct teacher outer-heldout scores were located for original248.",
            "R3_PVT": direct_oof["R3"], "R4_EEG": direct_oof["R4"],
            "mean_over_contexts": {
                arm: {key: float(np.mean([row[key] for row in contexts]))
                      for key in ("pooled_auc", "within_person_auc", "brier")}
                for arm, contexts in direct_oof.items()
            },
        },
        interpretation={
            "brow01": "R_selected is matched camera-only. R3 and R4 are camera-only students of camera+past PVT and camera+past EEG teachers respectively; probabilities in teachers_predictions.npz are student scores.",
            "recall02": "T_protected is past PVT, T_smooth is matched label smoothing, T_selected and F_MEAN are unassisted camera. F_MEAN vs R4 is a descriptive cross-run comparison of each arm at its own frozen operating point.",
            "metric": "Person BA equals (average recall over people with a positive row + 1 - average false-positive rate over people with a negative row) / 2; AUC uses score ranks. No point was reselected.",
        },
    )
    return history, transitions


def channel_audit(data, eeg, eog):
    session_qc = {r["key"]: r for r in read_csv(STUDY / "eeg_qc_summary.csv")}
    fz = [float(session_qc[k]["mean_abs_corr_Fz_EOGV"]) for k in np.unique(data["keys"])]
    # Independence cannot be inferred from either of these descriptive correlations.
    delta = eeg[:, np.arange(len(CHANNELS)) * len(BANDS_HZ)]
    eog_sd = eog[:, 14:16]
    matrix = np.column_stack((delta, eog_sd))
    centered = matrix.copy()
    for key in np.unique(data["keys"]):
        group = data["keys"] == key
        centered[group] -= centered[group].mean(axis=0)
    return dict(
        EEG_channels=list(CHANNELS), EEG_reference="A1; original samples in microvolts", EOG_channels=list(EOG_CHANNELS),
        EEG_bipolar_derivations=list(DERIVATIONS[len(CHANNELS):]), EEG_spectral_bands_Hz=list(BANDS_HZ),
        absent_occipital_channels=["O1", "O2"], sampling_hz=dict(raw=512, cached=128),
        EEG_filter="causal Butterworth highpass 1 Hz order 4 and lowpass 45 Hz order 8, then take every fourth sample",
        EOG_filter="causal Butterworth bandpass 0.25–15 Hz order 4, then take every fourth sample",
        exact248_delta_logpower_vs_eog_log_sd={
            "rows": list(CHANNELS), "columns": list(EOG_CHANNELS),
            "pearson_r_pooled": np.corrcoef(matrix, rowvar=False)[:5, 5:].tolist(),
            "pearson_r_after_within_session_centering": np.corrcoef(centered, rowvar=False)[:5, 5:].tolist(),
        },
        nov25_Fz_EOGV_session_mean_abs_r=dict(n_sessions=len(fz), mean=float(np.mean(fz)),
                                             min=min(fz), max=max(fz)),
        risks=[
            "Dedicated EOG measures eye movements. An EEG-only input can still pick up blinks and changes in eye state through electrodes or the shared reference.",
            "Fz exclusion removes explicit Fz dependencies; it neither removes ocular activity from other channels nor distinguishes shared physiology from contamination.",
            "The stored 5x5 matrix logarithm mixes electrodes; selecting its non-Fz entries cannot reproduce no-Fz covariance. The global trend and amplitude also include Fz.",
            "Future scalp EEG may capture sensory or motor response correlates during the task. PVT stimuli, response triggers and future reaction times are excluded as inputs or auxiliary regression targets. Use ocular controls and interpret this as task-period supervision, with no proof of neural specificity.",
        ],
    )


def legacy_context():
    study = read_json(STUDY / "results.json")
    study_predictions = read_csv(STUDY / "predictions.csv")
    assert len(study_predictions) == study["n_paired_dev_samples"]
    assert all(r["label_source"] == "DROZY_pvt_rt_lapse500ms" for r in study_predictions)
    direct_cases = Counter((r["y_true"], r["pred_A"], r["pred_T"]) for r in study_predictions)
    v32 = read_json(V32 / "g1_v32_pilot/g1_strict_nested_teacher_oof_audit.json")
    v2 = read_json(V2_REF / "p3_eeg_teacher/p3_results_v2.json")["B1_secondary_KSS_and_forecast"]
    return dict(
        nov25_lapse_per_stimulus=dict(
            n=study["n_paired_dev_samples"], target="lapse >=500 ms for one stimulus",
            person_ba={k: v["person_ba"] for k, v in study["paired_outer_summary"].items()},
            teacher_vs_camera_gate=study["gate_S5_teacher_vs_A"]["passed"],
            frozen_teacher_vs_camera=dict(fn_recovered=direct_cases["1", "0", "1"],
                                          tp_lost=direct_cases["1", "1", "0"],
                                          fp_added=direct_cases["0", "0", "1"],
                                          fp_removed=direct_cases["0", "1", "0"]),
            frozen_predictions=relative(STUDY / "predictions.csv"),
        ),
        v2_forecast_secondary=dict(
            target="Legacy next 60 seconds from t, separate from [t+30,t+60)",
            cached_features=relative(EEG_CACHE),
            metrics={k: v2[k] for k in ("M1a_forecast_m0_eeg", "M1a_forecast_m0_psg")},
            frozen_per_row_probabilities="Not located for the legacy forecast.",
        ),
        v32_same_minute_assessment=dict(
            n=244, target="Concurrent M1a_assess assessment; outer and nested teacher scores, not 248 forecast.",
            performance=v32["outer_performance_full_244"], eog_reference=v32["eog_only_sensitivity_reference"],
            frozen_predictions=relative(V32 / "g1_v32_pilot/v32_pilot_244_predictions.csv"),
            prior_tests="KD, ocular-dependent KD weighting, time-shift/cross-session target controls, and raw EEG auxiliary targets were assessed.",
        ),
    )


def next_method():
    return dict(
        name="EEG-residual logistic offset correction",
        question="Does aligned past non-frontal EEG contain incremental signal after a fixed camera and dedicated EOG baseline?",
        feature_schema="Use EEG_no_fz_unipolar_log_power_24 in aligned_past.npz. Fixed camera X1 and dedicated past EOG 17; never use future camera or PVT.",
        fit="Within each fit, learn ridge residualization of the 24 EEG features against camera+EOG on training people only. Train a fixed regularized logistic correction using residual EEG and a frozen camera+EOG logit offset, using hard labels. Cross-fit the base logits by person inside each fit and make the same transformation for validation or outer test. Clip offset probabilities by a fixed epsilon. EEG is required at inference for this diagnostic.",
        controls="Lock camera-only, camera+EOG with zero correction, and same-capacity correction with whole EEG residual vectors shifted within each training session before fitting the correction (fixed nonzero shift, no shifting during evaluation). Balance rows, folds, preprocessing scope, and operating-point rule across arms.",
        distinction="A hard-label correction estimates the incremental contribution at inference. KD and label smoothing change training targets; neither is used here.",
        decision="Precommit person BA and a false-positive rate limit, with subject-level paired uncertainty and changes in misses/false alarms. Treat the 13 exposed people as development. No fit or candidate outcome was generated here.",
    )


def main():
    data_path = BROW / "dataset.npz"
    manifest_path = BROW / "sample_manifest.json"
    history_path = V2_REF / "sample_manifest_v2.csv"
    data = read_npz(data_path, IDENTITY + ("EEG", "PVT"))
    cache = read_npz(EEG_CACHE, ("sample_ids", "subjects", "fc_sample_ids", "fc_subjects",
                                 "fc_eeg_m0", "fc_eog_m0", "fc_y"))
    assess_shape = {k: cached_shape(EEG_CACHE, f"X_{k}_raw") for k in ("eeg", "eog")}
    rows = align(data, read_json(manifest_path), source_index(read_csv(history_path)), cache, assess_shape)
    folds, outer_fold = verify_splits(read_json(SPLIT), data["subjects"])
    past_indices = np.array([r["past_fc_index"] for r in rows])
    eeg, eog = (cache[key][past_indices] for key in ("fc_eeg_m0", "fc_eog_m0"))
    assert eeg.shape == (248, 287) and eog.shape == (248, 17) and data["PVT"].shape == (248, 4)
    assert all(np.isfinite(x).all() for x in (eeg, eog, data["PVT"]))
    names, ocular_names = eeg_feature_names(), eog_feature_names()
    assert len(names) == eeg.shape[1] and len(ocular_names) == eog.shape[1]
    compact = np.arange(6, 30)
    assert all(names[i].split("__")[1] in MINI_CHANNELS for i in compact)
    pvt_names = ["mean_rt_s", "fraction_rt_ge_500ms", "sd_rt_s_ddof0", "log1p_completed_responses"]
    assert sorted(set(past_indices)) == sorted(past_indices)
    frozen, changes = frozen_diagnostics(data, folds, outer_fold)
    checks = read_json(BROW / "dataset_checks.json")
    past_omitted = sorted(set(cache["fc_sample_ids"]) - {x["past_fc_id"] for x in rows})
    pdf = [int(x["past_edf_end_index"]) / 128 - x["t_s"] for x in rows]
    sources = (
        data_path, manifest_path, history_path, EEG_CACHE, EXTRACTOR, SPLIT,
        STUDY / "s0_dev_rt_events.csv", STUDY / "sync_audit.csv", STUDY / "eeg_qc_summary.csv",
        BROW / "dataset_checks.json", BROW / "teachers/teachers_predictions.npz",
        BROW / "teachers/teachers_results.json", RECALL / "protected_teacher_scores.npz",
        RECALL / "protected_teacher_results.json", RECALL / "followup_scores.npz",
        RECALL / "followup_results.json", STUDY / "results.json", STUDY / "predictions.csv",
        V32 / "g1_v32_pilot/g1_strict_nested_teacher_oof_audit.json",
        V2_REF / "p3_eeg_teacher/p3_results_v2.json",
    )
    payload = {k: data[k] for k in IDENTITY}
    payload.update(source_row=np.arange(len(rows)), outer_fold=outer_fold, past_fc_index=past_indices,
                   EEG=eeg, EOG=eog, PVT=data["PVT"], EEG_no_fz_unipolar_log_power_24=eeg[:, compact],
                   EEG_names=np.array(names), EOG_names=np.array(ocular_names), PVT_names=np.array(pvt_names),
                   EEG_no_fz_unipolar_log_power_24_names=np.array(names)[compact])
    report = dict(
        schema_version=1, cohort=dict(**count_coverage(rows), n_positive=int(data["y"].sum()), people_exposed=True,
                                     sample_master=relative(data_path), label="Mean RT >= 0.450 s in [t+30,t+60), with >=3 completed RT >= 0.100 s."),
        past=dict(n_EEG_rows=len(eeg), n_EOG_rows=len(eog), n_PVT_rows=len(data["PVT"]),
                  past_fc_match_equals_run01_EEG=True, old_60s_labels_differ_on_n_rows=int(np.sum(cache["fc_y"][past_indices] != data["y"])),
                  candidate_grid_rows=len(rows) + len(checks["excluded"]), past_cache_candidates=len(cache["fc_sample_ids"]),
                  candidate_missing_cached_EEG=sum("missing_cached_past_EEG" in x["reasons"] for x in checks["excluded"]),
                  cached_forecast_ids_outside_original248=past_omitted,
                  legacy_original_exclusions=[dict(key=x["key"], t_s=x["t"], reasons=x["reasons"]) for x in checks["excluded"]],
                  intervals_camera_clock_s=dict(EEG_and_EOG="[t-30,t)", camera_and_PVT="[t-60,t)"),
                  EDF_bound="exclusive_end=floor((camera_end+cam_offset_ms/1000)*128); first index=end-3840",
                  offsets_ms_min_max=[min(x["cam_offset_ms"] for x in rows), max(x["cam_offset_ms"] for x in rows)],
                  past_end_quantization_vs_nominal_ms_min_max=[1000 * min(pdf), 1000 * max(pdf)],
                  sync_screen="Original248 requires cam_ok, PVT response p95 <=30 ms and unique response match >=0.95. November 25 joint_sync_ok also imposed a stimulus-edge criterion.",
                  rows_failing_stricter_nov25_joint_sync=count_coverage([x for x in rows if not x["nov25_joint_sync_ok"]]),
                  sessions_failing_stricter_nov25_joint_sync=sorted({x["key"] for x in rows if not x["nov25_joint_sync_ok"]}),
                  pvt_rt_rule="stimulus >= start, response < end, RT >= 100 ms; means and population standard deviations in seconds."),
        channels=channel_audit(data, eeg, eog),
        future_training_feasibility=future_summary(rows, folds),
        frozen_predictions=frozen, legacy_noncomparable=legacy_context(), proposed_low_cost_method=next_method(),
        output_schemas={
            "alignment.csv": list(rows[0]),
            "frozen_changes.csv": list(changes[0]),
            "aligned_past.npz": {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in payload.items()},
            "index_conventions": "All row and tensor indices are zero-based. -1 means cache entry unavailable. Empty candidate ID means no legacy manifest row. EDF ends are exclusive. Future cache values are not exported.",
            "split_contract": relative(SPLIT) + " fixes subject membership. Its historical per-fold label counts do not describe original248.",
        },
        source_hashes_sha256={relative(path): sha(path) for path in sources},
    )
    write_csv("alignment.csv", rows)
    write_csv("frozen_changes.csv", changes)
    np.savez_compressed(HERE / "aligned_past.npz", **payload)
    (HERE / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                     encoding="utf-8")
    f = report["future_training_feasibility"]
    print(f"Past EEG/EOG/PVT {len(rows)}/248. Future forecast {f['forecast_table']['n_rows']}/248; "
          f"combined caches {f['union']['n_rows']}/248. No fit.")


if __name__ == "__main__":
    main()
