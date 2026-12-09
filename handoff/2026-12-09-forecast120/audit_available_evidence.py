"""Read local evidence; export aggregate counts only. Never train or edit labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


def audit(root: Path) -> dict:
    root = root.resolve()
    poc = root / "ir_eeg_poc"
    sources = {}

    def source(relative):
        p = poc / relative
        sources[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p

    def read(relative):
        return json.loads(source(relative).read_text(encoding="utf-8-sig"))

    def arrays(relative):
        z = np.load(source(relative), allow_pickle=False)
        result = dict(z)
        z.close()
        return result

    roll = arrays("outputs/kss_rolling_runtime_20261209_run01/rolling_dataset.npz")
    paired = arrays("outputs/kss_future_combination_20261208_run01/paired_dataset.npz")
    summary = read("outputs/kss_rolling_runtime_20261209_run01/summary.json")
    assert roll["x"].shape[1] == 10
    assert len(set(zip(roll["key"], roll["t"]))) == len(roll["t"])
    lookup = {(str(k), int(t)): i for i, (k, t) in enumerate(zip(roll["key"], roll["t"]))}

    def counts(data, mask):
        y = data["y"][mask]
        subject_name = "subjects" if "subjects" in data else "subject"
        result = dict(rows=int(mask.sum()), positive=int(y.sum()), negative=int((y == 0).sum()),
                      people=int(len(np.unique(data[subject_name][mask]))),
                      positive_people=int(len(np.unique(data[subject_name][mask & (data["y"] == 1)]))))
        if "current_y" in data:
            result["new_slow_rows"] = int((mask & (data["current_y"] == 0) & (data["y"] == 1)).sum())
            result["recovered_rows"] = int((mask & (data["current_y"] == 1) & (data["y"] == 0)).sum())
        return result

    available_pair = np.array([lookup.get((str(k), int(t)), -1) for k, t in zip(paired["keys"], paired["t"])])
    available_mask = np.array([i >= 0 and bool(roll["available"][i]) for i in available_pair])
    pvt = dict(existing_paired_all=counts(paired, np.ones(len(paired["t"]), dtype=bool)),
               existing_paired_at120=counts(paired, paired["t"] == 120),
               joined_available_rolling10_all=counts(paired, available_mask),
               joined_available_rolling10_at120=counts(paired, available_mask & (paired["t"] == 120)),
               checkpoints=sorted(int(t) for t in np.unique(paired["t"])),
               note="Join/count only; this is not a trained or evaluated 10-feature future predictor. Availability is inherited from the saved quality gate.")

    historical = read("plans/20261207_webcam_eeg_next_stage/sol_event/bang_chung_kha_thi.json")
    checked, missing, changed = 0, 0, 0
    for name, expected in historical["SHA256_nguon_du_lieu_va_ma"].items():
        p = Path(name)
        if not p.is_absolute():
            p = poc / name.replace("\\", "/")
        if not p.is_file():
            missing += 1
        else:
            checked += 1
            changed += int(hashlib.sha256(p.read_bytes()).hexdigest() != expected)
    legacy = {k: historical[k] for k in ("nguon_nhan_5_giay_cu", "moc_bieu_hien_cu", "moc_tu_dong_v30")}
    legacy["historical_manifest_check"] = dict(checked=checked, missing=missing, changed=changed,
        meaning="Historical aggregate audit is quoted, with its source hashes checked where available; no visual re-annotation performed.")

    histories = {}
    for name in ("assisted_event_review_20261207", "blind_event_review_20261207"):
        records, revision_count, sqlite_files = [], 0, 0
        for p in sorted((poc / "outputs" / name).glob("round_*/history.sqlite3")):
            source(p.relative_to(poc))
            with sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True) as conn:
                revision_count += conn.execute("SELECT count(*) FROM history").fetchone()[0]
                rows = conn.execute("SELECT h.body FROM history h JOIN (SELECT clip,max(revision) AS revision FROM history GROUP BY clip) z ON h.clip=z.clip AND h.revision=z.revision").fetchall()
            records.extend(json.loads(raw) for raw, in rows)
            sqlite_files += 1
        items = [d.get("item", {}) for d in records]
        decisions = [v for d in items for v in d.get("decisions", {}).values()]
        histories[name] = dict(databases=sqlite_files, stored_revisions=revision_count, latest_items=len(items),
            coverage=dict(Counter(d.get("coverage", "unknown") for d in items)),
            decision_choices=dict(Counter(d.get("choice", "unknown") for d in decisions)),
            boundary_status=dict(Counter(d.get("boundary", "unknown") for d in decisions)),
            confirmed_yes_long_ge1s=sum(d.get("choice") == "yes" and d.get("boundary") == "confirmed" and
                d.get("end_s", 0) - d.get("start_s", 0) >= 1. for d in decisions),
            added_events=sum(len(d.get("added_events", [])) for d in items),
            warning="Counts of stored work, not independent adjudicated labels or verified negative hours; pending is never negative.")

    events = read("outputs/machine_event_forecast_20261207_run01/eligible_events.json")
    decision_grid = list(range(120, 601, 30))
    events_after120 = [e for e in events if e["start_s"] > 120]
    possible = [e for e in events if any(5 <= e["start_s"] - t <= 10 for t in decision_grid)]
    machine = dict(eligible_old_protocol=len(events), people=len({e["subject"] for e in events}),
        starts_after120=len(events_after120), per_person_after120=dict(Counter(str(e["subject"]) for e in events_after120)),
        cadence30_potential_onsets_in_5_to10s=len(possible), cadence30_potential_people=len({e["subject"] for e in possible}),
        human_confirmed=sum(e["human_boundaries_confirmed"] for e in events),
        warning="Timing illustration on the OLD 70-event cohort only. Does not establish eligibility with 120s camera history, teacher signals, new target or continuous negative coverage. Rebuild eligibility before training.")

    return dict(audit_date="2026-12-09", scope="Read-only preparation; no new training, no labels changed, no raw media exported",
        frozen120=summary["first120"]["frozen"], rolling_candidate120=summary["first120"]["rolling"],
        throughout_session=summary["any_high"], feature_names=roll["feature_names"].tolist(),
        pvt_feasibility=pvt, legacy_labels=legacy, latest_label_history=histories,
        machine_event_timing=machine, source_sha256=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("pvt_feasibility", "latest_label_history", "machine_event_timing")}, ensure_ascii=False, indent=2))
