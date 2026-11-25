"""Audit handed-over labels only; never open raw data or train a model.

Run from the repository: python -B tools/eye_label_inventory_20261116.py
Person 1 is allowed in metadata counts, excluded from current-O experiments
and all exported eye images/eye-state rows. No images are opened at all.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs/eye_learning_20261116_run01/inventory"
EARLY = "outputs/early_warning_01_20261111_run01/"
REAL = "outputs/real_data_03_20261111_run02/"
FEATURE = "outputs/feature_quality_05_20261111_run01/"
QUALITY = "outputs/feature_quality_05_20261112_run01/"
CLOSE = "outputs/eye_closeout_20261115_run01/"
RECOVERY = "outputs/face_eye_recovery_20261115_run01/"
SYNTH = "outputs/synthetic_eye_addition_20261115_run01/"
KSS_PILOT = "outputs/kss_observer_pilot_20261107/"
CLASSES = ("O0", "O1", "O2")
SOURCES: dict[str, dict] = {}
CHECKS: dict[str, bool] = {}


def check(name: str, condition: bool) -> None:
    CHECKS[name] = bool(condition)
    if not condition:
        raise ValueError(f"Audit failed: {name}")


def input_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    check("metadata_only_" + relative, path.is_relative_to(ROOT / "outputs")
          and path.suffix.lower() in {".json", ".csv", ".md", ".sqlite3"})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    SOURCES[relative] = {"path": str(path), "sha256": digest,
                         "bytes": path.stat().st_size, "kind": "metadata_only"}
    return path


def read_json(relative: str):
    return json.loads(input_path(relative).read_text(encoding="utf-8-sig"))


def read_csv(relative: str) -> list[dict]:
    with input_path(relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dump_json(out: Path, name: str, value) -> None:
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)
                            + "\n", encoding="utf-8")


def dump_csv(out: Path, name: str, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def class_counts(rows: list[dict]) -> dict[str, int]:
    values = Counter(row["observer_O"] for row in rows)
    return {label: values[label] for label in CLASSES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    check("output_within_authorized_inventory", out.is_relative_to((ROOT/'outputs').resolve())
          and out.name == 'inventory' and out.parent.name.startswith('eye_learning_'))

    base = read_json(EARLY + "effective_records.json")
    base_mapping = read_csv(EARLY + "counts_by_session.csv")
    old_provenance = read_json(EARLY + "label_provenance.json")
    received = read_json(REAL + "review_export.json")
    real_quality = read_json(REAL + "quality_review.json")
    merged = read_json(FEATURE + "review_labels.json")
    mapping = {row["session_id"]: {"subject_id": int(row["subject_id"]),
               "source_key": row["source_key"], "role": row["role"]}
               for row in base_mapping}
    for subject, key in zip(real_quality["selected_subjects"],
                            real_quality["selected_source_sessions"], strict=True):
        mapping[f"N{subject:02d}"] = {"subject_id": subject, "source_key": key,
                                      "role": "new_direct_observer_O"}
    check("new_session_mapping", set(mapping) - {v["session_id"] for v in base_mapping}
          == {v["id"] for v in received["input"]["sessions"]})

    def canonical(row: dict) -> tuple:
        return (row["session_id"], row.get("target_start", row.get("start")),
                row.get("target_end", row.get("end")))

    expected = base + received["observer_O_records"]
    expected_index = {canonical(row): row for row in expected}
    actual_index = {canonical(row): row for row in merged["O_records"]}
    check("no_duplicate_O_intervals", len(expected_index) == len(expected)
          and len(actual_index) == len(merged["O_records"]))
    check("merged_O_preserves_both_sources", expected_index.keys() == actual_index.keys()
          and all((row["value"], row["status"]) ==
                  (actual_index[key]["value"], actual_index[key]["status"])
                  for key, row in expected_index.items()))

    o_rows = []
    for row in expected:
        sid, start, end = canonical(row)
        origin = REAL + "review_export.json#observer_O_records" if sid.startswith("N") \
            else EARLY + "effective_records.json"
        info = mapping[sid]
        completed = row["status"] == "completed" and row["value"] in CLASSES
        flagged = bool(row.get("needs_review", False))
        o_rows.append(dict(subject_id=info["subject_id"], session_id=sid,
            source_key=info["source_key"], source_start_seconds=start,
            source_end_seconds=end, observer_O=row["value"], status=row["status"],
            needs_review=flagged, role=info["role"], label_source=origin,
            source_record_id=row.get("id"), task_id=row.get("task_id"),
            origin=row.get("origin", "original_A_plus_latest_completed_supplemental_review"),
            forecast_training_eligible=row.get("forecast_training_eligible"),
            future_exposure=row.get("future_exposure"),
            current_O_label_usable=completed and not flagged,
            nonreserve_current_O_candidate=completed and not flagged
                and info["subject_id"] not in {1, 5},
            eligibility_scope="label evidence only; feature coverage and split review still required"))
    o_rows.sort(key=lambda row: (row["subject_id"], row["source_key"], row["source_start_seconds"]))
    completed = [row for row in o_rows if row["status"] == "completed"]
    nonreserve = [row for row in o_rows if row["nonreserve_current_O_candidate"]]
    check("all_O_completed_intervals_are_5s", all(row["source_end_seconds"]
          - row["source_start_seconds"] == 5 for row in completed))
    check("all_completed_current_O_unflagged", all(not row["needs_review"] for row in completed))
    check("current_nonreserve_counts", class_counts(nonreserve) == {"O0": 116, "O1": 73, "O2": 93})
    check("nonreserve_excludes_person1_and_practice5", all(row["subject_id"] not in {1, 5}
          for row in nonreserve))
    subject_counts = []
    for subject in sorted({row["subject_id"] for row in o_rows}):
        group = [row for row in o_rows if row["subject_id"] == subject]
        done = [row for row in group if row["status"] == "completed"]
        subject_counts.append(dict(subject_id=subject,
            sessions=sorted({row["session_id"] for row in group}),
            source_keys=sorted({row["source_key"] for row in group}),
            **class_counts(done), completed=len(done),
            draft=sum(row["status"] == "draft" for row in group),
            excluded_from_nonreserve=subject in {1, 5}))
    session_counts = []
    for sid, info in mapping.items():
        group = [row for row in completed if row["session_id"] == sid]
        session_counts.append(dict(session_id=sid, **info, **class_counts(group), completed=len(group)))
    lopo = []
    for subject in sorted({row["subject_id"] for row in nonreserve}):
        train = [row for row in nonreserve if row["subject_id"] != subject]
        test = [row for row in nonreserve if row["subject_id"] == subject]
        tr, te = class_counts(train), class_counts(test)
        lopo.append(dict(held_out_subject=subject,
            **{f"train_{key}": value for key, value in tr.items()},
            **{f"test_{key}": value for key, value in te.items()},
            training_people=sorted({row["subject_id"] for row in train}),
            training_O2_people=sorted({row["subject_id"] for row in train if row["observer_O"] == "O2"}),
            train_has_all_3_classes=all(tr.values()), test_has_all_3_classes=all(te.values()),
            training_performed=False))
    check("all_nonreserve_LOPO_training_folds_have_3_classes", all(row["train_has_all_3_classes"] for row in lopo))

    frame_samples = read_json(RECOVERY + "real_samples.json")
    historical_file = FEATURE + "source_snapshot/old_eye_labels.json"
    historical = read_json(historical_file)["records"]
    frame_rows, per_eye, eye_counts = [], [], []
    for row in frame_samples:
        check("historical_frame_excludes_person1_" + row["id"], row["subject_id"] != 1)
        truth = historical[row["id"]]
        state = "closed" if row["label"] == 1 else "open"
        check("both_eyes_match_label_" + row["id"], truth["human_review_completed"]
              and truth["left_state"] == truth["right_state"] == state)
        frame_rows.append(dict(sample_id=row["id"], subject_id=row["subject_id"],
            source_key=row["source_id"], frame_index=row["frame_index"], state=state,
            crop_status=row["status"], label_scope="human_reviewed_exact_frame_pair",
            label_source=historical_file, latest_crop_source=RECOVERY + "real_samples.json"))
        for side in ("left", "right"):
            per_eye.append(dict(sample_id=row["id"], subject_id=row["subject_id"],
                source_key=row["source_id"], frame_index=row["frame_index"],
                annotation_side=side, anatomical_laterality_verified=False,
                state=truth[f"{side}_state"],
                **{flag: bool(truth.get(f"{side}_{flag}", False))
                   for flag in ("blur", "occluded", "wrong_crop", "missing_image")},
                label_source=historical_file, quality_scope="original reviewed crop only"))
    for subject in sorted({row["subject_id"] for row in frame_rows}):
        group = [row for row in frame_rows if row["subject_id"] == subject]
        eyes = [row for row in per_eye if row["subject_id"] == subject]
        eye_counts.append(dict(subject_id=subject, pairs=len(group),
            open_pairs=sum(row["state"] == "open" for row in group),
            closed_pairs=sum(row["state"] == "closed" for row in group),
            latest_crop_ok=sum(row["crop_status"] == "ok" for row in group),
            reviewed_eye_entries=len(eyes), blurred_eye_entries=sum(row["blur"] for row in eyes)))
    check("historical_eye_counts", len(frame_rows) == 87 and len(per_eye) == 174
          and sum(row["state"] == "closed" for row in frame_rows) == 8)
    events = []
    for field in ("eye_events", "yawn_events", "rejected_events"):
        for row in merged[field]:
            events.append(dict(event_id=row["id"], **mapping[row["session_id"]],
                session_id=row["session_id"], type=row["type"], status=row["status"],
                start=row.get("start", row.get("proposed_start")),
                end=row.get("end", row.get("proposed_end")),
                side=row.get("side", "unknown"), boundary_source=row.get("boundary_source"),
                label_source=FEATURE + "review_labels.json#" + field,
                independent_per_eye_frame_truth=False))
    check("events_unique", len({row["event_id"] for row in events}) == len(events))
    event_counts = []
    for subject in sorted({row["subject_id"] for row in events}):
        group = [row for row in events if row["subject_id"] == subject]
        counts = Counter((row["type"], row["status"]) for row in group)
        event_counts.append(dict(subject_id=subject,
            eye_closed_confirmed=counts["eye_closed", "confirmed"],
            yawn_confirmed=counts["yawn", "confirmed"],
            head_nod_rejected=counts["head_nod", "rejected"],
            yawn_rejected=counts["yawn", "rejected"]))

    supplement = read_json(CLOSE + "supplement_samples.json")
    accepted_subset = read_json(CLOSE + "accepted_events.json")
    early_events = [row for row in read_json(EARLY + "expression_labels.json")
                    if row.get("type") == "eye_closed" and row.get("status") == "confirmed"]
    early_event_ids = {row["id"] for row in early_events}
    final_event_ids = {row["id"] for row in merged["eye_events"]}
    added_existing_people = [row for row in merged["eye_events"]
                            if row["id"] not in early_event_ids
                            and not row["session_id"].startswith("N")]
    added_new_people = received["confirmed_events"]
    check("eye_event_lineage_38_plus2_plus4_equals44",
          len(early_events) == 38 and len(added_existing_people) == 2
          and len(added_new_people) == 4 and len(final_event_ids) == 44
          and early_event_ids <= final_event_ids)
    check("closeout_27_events_are_subset_of44",
          {row["id"] for row in accepted_subset} <= final_event_ids
          and len(accepted_subset) == 27)
    exposure = read_json(CLOSE + "label_exposure_audit.json")
    intersection = read_json(CLOSE + "eyelid_label_intersection.json")
    synthetic = read_json(SYNTH + "weak_labels_locked.json")
    crop_quality = read_json(QUALITY + "crop_review_registry.json")
    technical_quality = read_json(FEATURE + "quality_summary.json")
    readiness = read_json(CLOSE + "temporal_readiness.json")
    measure_sources = read_csv(FEATURE + "source_inventory.csv")
    real_inventory = read_csv("outputs/real_data_03_20261111_run01/real_data_inventory.csv")
    kss = [dict(subject_id=int(row["subject_id"].split(":")[-1]),
                source_key=row["source_key"], value=int(row["self_reported_KSS"]),
                missing=int(row["self_reported_KSS"]) == 0,
                video_present_in_handoff=row["source_exists"] == "True",
                scope="session", measurement_time_seconds=None,
                label_type="self_reported_KSS", label_source=
                "outputs/real_data_03_20261111_run01/real_data_inventory.csv")
           for row in real_inventory if row["dataset"] == "DROZY"]
    kss_counts = [dict(subject_id=subject,
        sessions=[row["source_key"] for row in kss if row["subject_id"] == subject],
        session_values=[row["value"] for row in kss if row["subject_id"] == subject],
        nonmissing=sum(not row["missing"] for row in kss if row["subject_id"] == subject),
        available_video_sessions=sum(row["video_present_in_handoff"] for row in kss if row["subject_id"] == subject))
        for subject in sorted({row["subject_id"] for row in kss})]
    pilot = read_json(KSS_PILOT + "manifest.json")
    db_relative = KSS_PILOT + "GIAO_DIEN_KSS_6_DOAN/work_kss_ui/labels.sqlite3"
    db = input_path(db_relative)
    connection = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        observer = [json.loads(row[0]) for row in connection.execute("SELECT data FROM ratings ORDER BY target")]
    finally:
        connection.close()
    targets = {row["target_id"]: row for row in pilot["targets"]}
    observer_rows = [dict(subject_id=pilot["source_subject"], source_key=pilot["source_key"],
        target_id=row["target_id"], start=targets[row["target_id"]]["source_start"],
        end=targets[row["target_id"]]["source_end"], value=row["value"],
        label_type=row["label_type"], watched=row["watched"], revision=row["revision"],
        label_source=db_relative, self_reported=False) for row in observer]

    exact_labels = intersection["exact_frame_state_and_manual_coordinates"]
    intersection_counts = Counter(row["label"] for row in exact_labels)
    visibility = [dict(case_id=row["case_id"], source_clip_id=row["source_clip_id"],
        value=row["value"], crop_version=row["crop_version"],
        sampled_frame_indices=row["sampled_frame_indices"],
        review_scope=row["review_scope"], source_groups=row["source_groups"],
        creates_frame_state_labels=False, creates_O_labels=False,
        label_source=QUALITY + "crop_review_registry.json") for row in crop_quality["records"]]
    current_feature_links = [dict(subject_id=info["subject_id"], session_id=sid,
        source_key=info["source_key"], metadata=[row for row in measure_sources
            if row["source_id"] == info["source_key"] and row["dataset"] == "DROZY"])
        for sid, info in mapping.items() if info["subject_id"] not in {1, 5}]
    check("each_nonreserve_O_session_has_full_session_feature_metadata", all(
        len(row["metadata"]) == 1 and row["metadata"][0]["scope"] == "full_session"
        for row in current_feature_links))
    check("supplement_is_not_new_independent_frames", len(supplement) == 114
          and len({row["event_id"] for row in supplement}) == 38
          and {row["subject"] for row in supplement} == {4})

    warnings = [
        "Current-O label feasibility and forecast readiness are different decisions. All LOPO training folds have three classes.",
        "Holding out person4 leaves only 6 O2 bins in training; person7/person9 each have only four labelled bins in evaluation.",
        "There are 3 nonreserve O2 people (4,7,9); 87 of 93 nonreserve O2 bins belong to person4.",
        "Person7/9 selection is event-focused, not representative continuous sampling; do not infer deployment prevalence.",
        "Current 5s O may use its own 5s video, but later video/context is unavailable to an online prediction. Exposure was not fully logged.",
        "Keep every derivative and synthetic reference connected to its real person in the same group. Synthetic references link people2/4/6.",
        "Label-level LOPO support does not certify an independent full pipeline: a frozen eye reader/localizer may already have seen the held-out person. Use a person-excluding feature extractor or describe the comparison as downstream development with that exposure.",
        "Do not split overlapping frames/windows randomly; do not select configurations on a fold and call that fold an untouched final evaluation.",
        "The 27 accepted_events in closeout are a source subset, not a replacement for the full 44 confirmed eye events.",
        "114 supplemental frames inherit 38 side-unknown eye events and are not independent human frame/per-eye confirmations.",
        "KET_LUAN.md says the coordinate/state intersection is 1 closed + 4 open; JSON and source real_samples say 2 closed + 3 open (4-2/0 and10-3/2 closed). No files corrected.",
        "Original per-eye quality flags describe original reviewed crops, not automatic approval of every new crop/video frame.",
        "KSS observer estimates (six bins, person11) are separate from self-reported session KSS; neither is inferred from O or eye closure.",
        "All counts are label inventory evidence. No training, image reading, raw-data reading, or performance evaluation was performed.",
    ]
    documents = []
    for directory in (ROOT / "outputs", ROOT / "plans"):
        for file in directory.rglob("*.md"):
            if any(part in {"source_snapshot", "before_plans", "sources", "reference", "pylids", "node_modules"}
                   for part in file.parts):
                continue
            stamp = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
            if stamp >= datetime(2026, 11, 15, tzinfo=timezone.utc):
                documents.append(dict(path=str(file.relative_to(ROOT)), modified_at=stamp.isoformat()))
    documents.sort(key=lambda row: row["modified_at"], reverse=True)
    audit = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
        purpose="label audit only; current-O LOPO class support separated from forecast",
        raw_files_opened=0, images_opened=0, models_trained=0,
        person1_policy="metadata counts permitted; excluded from nonreserve O/eye rows; no raw person1 access",
        current_O=dict(all_completed=class_counts(completed), all_completed_bins=len(completed),
            nonreserve_excluding_person1_and_practice5=class_counts(nonreserve),
            nonreserve_bins=len(nonreserve), nonreserve_people=[2, 4, 6, 7, 9, 11],
            nonreserve_O2_people=[4, 7, 9], structurally_feasible_for_LOPO_3class=True,
            current_feature_links=current_feature_links, performance_verified=False,
            five_config_comparison="feasible as exploratory current-O comparison with identical grouped folds; exact five configurations not specified"),
        forecast=dict(ready=False, source=CLOSE + "temporal_readiness.json", evidence=readiness["task07"]),
        eye_frames=dict(human_pairs=len(frame_rows), open_pairs=79, closed_pairs=8,
            per_eye_entries=len(per_eye), anatomical_laterality_verified=False,
            latest_crop_ok=sum(row["crop_status"] == "ok" for row in frame_rows)),
        events=dict(confirmed_eye_events=len(merged["eye_events"]),
            confirmed_yawn_events=len(merged["yawn_events"]),
            closeout_accepted_subset=len(accepted_subset), independent_timing_validation=False,
            negative_hours_fully_labelled=False,
            side_counts=dict(Counter(row.get("side", "unknown") for row in merged["eye_events"])),
            lineage=dict(initial_source=EARLY + "expression_labels.json", initial_confirmed=38,
                added_existing_person4_event_ids=[row["id"] for row in added_existing_people],
                after_existing_person_addition=40,
                added_new_people_source=REAL + "review_export.json#confirmed_events",
                added_new_people_event_ids=[row["id"] for row in added_new_people],
                final_merged_source=FEATURE + "review_labels.json#eye_events", final_confirmed=44)),
        inherited_frames=dict(frames=len(supplement), events=38, people=[4],
            scope="event_inherited_pair_label_side_unknown", exposure_audit_rows=len(exposure)),
        synthetic_frame_labels=synthetic,
        quality=dict(original_nonreserve_per_eye_blur_flags=sum(row["blur"] for row in per_eye),
            original_nonreserve_per_eye_occluded_flags=sum(row["occluded"] for row in per_eye),
            original_nonreserve_per_eye_wrong_crop_flags=sum(row["wrong_crop"] for row in per_eye),
            original_nonreserve_per_eye_missing_image_flags=sum(row["missing_image"] for row in per_eye),
            crop_review_cases=len(visibility), reviewed_sample_pairs=sum(len(row["sampled_frame_indices"]) for row in visibility),
            source_technical_quality_summary=technical_quality,
            coordinate_state_intersection=dict(frames=len(exact_labels), open=intersection_counts[0], closed=intersection_counts[1],
                source=CLOSE + "eyelid_label_intersection.json")),
        KSS=dict(session_metadata_entries=len(kss), nonmissing_entries=sum(not row["missing"] for row in kss),
            existing_video_sessions=sum(row["video_present_in_handoff"] for row in kss),
            values_for_existing_video_sessions=dict(Counter(row["value"] for row in kss if row["video_present_in_handoff"])),
            observer_estimate_bins=len(observer_rows), observer_estimate_people=[11]),
        O_provenance=dict(base=EARLY + "effective_records.json", new=REAL + "review_export.json#observer_O_records",
            merged_snapshot=FEATURE + "review_labels.json#O_records",
            supplemental_review=old_provenance["supplemental_review"],
            source_database_provenance=old_provenance["source_database"]),
        warnings=warnings, recent_handoff_document_metadata=documents)

    # Recheck only metadata inputs. In particular, never hash a raw data path
    # merely because a previous handoff contains a checksum for that path.
    for relative, record in list(SOURCES.items()):
        check("input_unchanged_" + relative,
              hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == record["sha256"])
    audit["checks"] = CHECKS
    audit["all_checks_passed"] = all(CHECKS.values())
    audit["source_files"] = SOURCES
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in {
        "current_O_records_all_metadata.csv": o_rows,
        "current_O_nonreserve.csv": nonreserve,
        "counts_by_subject.csv": subject_counts,
        "counts_by_session.csv": session_counts,
        "lopo_class_support.csv": lopo,
        "eye_frame_pairs.csv": frame_rows,
        "eye_per_eye_records.csv": per_eye,
        "eye_counts_by_subject.csv": eye_counts,
        "event_records.csv": events,
        "event_counts_by_subject.csv": event_counts,
        "KSS_session_records.csv": kss,
        "KSS_counts_by_subject.csv": kss_counts,
        "KSS_observer_estimates.csv": observer_rows,
        "quality_crop_reviews.csv": visibility,
    }.items():
        dump_csv(out, name, rows)
    dump_json(out, "label_audit.json", audit)
    dump_json(out, "source_manifest.json", SOURCES)
    dump_json(out, "lopo_class_support.json", lopo)
    print(json.dumps(dict(output=str(out), current_O_nonreserve=class_counts(nonreserve),
        lopo_train_all_3_classes=all(row["train_has_all_3_classes"] for row in lopo),
        checks_passed=len(CHECKS), all_checks_passed=all(CHECKS.values()),
        training_performed=False, raw_files_opened=0), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
