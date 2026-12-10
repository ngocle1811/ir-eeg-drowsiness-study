"""Verify the reviewer with temporary label files. Real review data stays read-only."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

import v30_fast_reviewer as srv
from v30_review_storage import require_unreviewed


def check():
    original = srv.V30_DIR
    csv_files = list(original.glob("pack_*.csv"))
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in csv_files}
    with TemporaryDirectory(prefix="ir_review_") as temp:
        srv.V30_DIR = Path(temp)
        try:
            for path in csv_files:
                shutil.copy2(path, srv.V30_DIR / path.name)
            timeline_dir = Path("pack_b_head_nod/timelines")
            shutil.copytree(original / timeline_dir, srv.V30_DIR / timeline_dir)

            with TestClient(srv.app) as client:
                state = client.get("/api/state").json()
                clip_ids = [clip["id"] for clip in state["pack_c"]]
                clip_id = clip_ids[0]
                assert state["progress"]["pack_b_head"][1] == 14
                assert client.get("/").status_code == 200
                for name in ("load_pack_a", "load_pack_b_head", "load_pack_b_eye", "load_pack_c"):
                    for clip in getattr(srv, name)():
                        for field, path in clip.items():
                            if not field.endswith("_url"):
                                continue
                            response = client.get(path, headers={"Range": "bytes=0-1023"})
                            assert response.status_code == 206 and len(response.content) == 1024, path

                # Reset only the copies, so this test also works after real review begins.
                for rater in ("A", "B"):
                    path = srv.V30_DIR / f"pack_c_rater_{rater}_blind.csv"
                    frame = srv.pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
                    frame.loc[:, "human_review_status"] = "PENDING_HUMAN_REVIEW"
                    srv.atomic_write_csv(frame, path)
                state = client.get("/api/state").json()
                assert not state["pack_a"] and not state["pack_b_head"] and not state["pack_b_eye"]
                for value in ("130-140", "5-5", "ABC", "2-3.199"):
                    response = client.post("/api/save/pack_c", json={"id": clip_id, "eye_events": value})
                    assert response.status_code == 422, response.text
                assert client.post("/api/save/pack_c", json={"id": clip_id}).status_code == 422
                assert client.get("/api/state").json()["progress"]["pack_c"][0] == 0
                response = client.post("/api/save/pack_c", json={
                    "id": clip_id, "eye_events": "2-3.2", "unknown_intervals": "10-11",
                })
                assert response.status_code == 200, response.text
                assert client.get("/api/state").json()["pack_c"][0]["unknown_intervals"] == "10-11"
                assert client.get("/api/state?rater=B").json()["progress"]["pack_c"][0] == 0
                for other in clip_ids[1:]:
                    assert client.post("/api/save/pack_c", json={"id": other, "no_observations": True}).is_success
                state = client.get("/api/state").json()
                assert state["pack_a"] and state["pack_b_head"] and state["pack_b_eye"]
                assert not client.get("/api/state?rater=B").json()["pack_b_head"]

                eye = state["pack_b_eye"][0]
                assert client.post("/api/save/pack_b_eye", json={
                    "id": eye["id"], "verdict": "unclear_or_occluded",
                }).is_success
                assert client.get("/api/state").json()["pack_b_eye"][0]["true_long"] == "unknown"
                raw_head = srv.V30_DIR / "pack_b_head_nod_audit.csv"
                original_alarms = raw_head.read_bytes()
                assert client.post("/api/save/pack_b_head", json={
                    "id": state["pack_b_head"][0]["id"], "label": "nod_motion",
                }).is_success
                assert raw_head.read_bytes() == original_alarms
                assert "machine_comparison_unlocked" not in client.get("/api/summary").json()["pack_c"]

            try:
                require_unreviewed(srv.V30_DIR)
            except RuntimeError as error:
                assert "Đã có nhãn" in str(error)
            else:
                raise AssertionError("Regeneration must stop while review data exists.")
        finally:
            srv.V30_DIR = original
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == h for path, h in before.items())
    print("PASS: clip streaming, blind order, interval validation, unknown labels, regeneration guard, original files unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    check()
