"""Ca thử tự tạo cho lỗi nguy hiểm; không dùng hoặc tạo nhãn người thật."""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import audit


HERE = pathlib.Path(__file__).resolve().parent
REAL_PACKAGE = HERE.parents[1]/"plans/20261207_webcam_eeg_next_stage/sol_event/cham_mu"


def event(a=10.0, b=11.2, kind="nham_mat_hai_ben", start="thay_ro", end="thay_ro"):
    return {"loai": kind, "dau_s": a, "het_s": b, "bien_dau": start, "bien_het": end}


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ca_gia_lap_", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.package = self.root/"cham_mu"
        self.package.mkdir()
        (self.package/"schema_nhan.json").write_bytes((REAL_PACKAGE/"schema_nhan.json").read_bytes())
        inventory = {"phien_ban": 1, "doan": {
            key: {"video": "KHONG_MO_VIDEO_GIA_LAP.mp4", "dau_xem_s": 0.0, "het_xem_s": 40.0,
                  "dong_ho_ghi_moc": "giây trình phát", "thoi_luong_danh_nghia_s": 40.0}
            for key in ("EV001", "EV002")}}
        (self.package/"danh_sach.json").write_bytes(audit.json_bytes(inventory))
        self.sheet = {"phien_ban": 1, "nguoi_cham": "", "luot": "A", "doan": [
            {"ma_doan": key, "trang_thai": "pending", "su_kien": [], "khoang_loai": []}
            for key in inventory["doan"]]}
        self.maps = {}
        for key in inventory["doan"]:
            play = np.arange(400)/10
            self.maps[key] = audit.ClipMap(key, "1-1", "player_pts", play, 100+play,
                                            np.arange(400), np.arange(400), (0.0, 40.0), [])
        self.bundle = audit.MappingBundle(
            self.maps, {"bang_thoi_gian_gia_lap": "khong_phai_nguon_that"},
            {name: audit.digest((self.package/name).read_bytes()) for name in audit.PUBLIC_FILES})

    def done(self, *, name="GIA_LAP_A", round_id="A", events=None):
        sheet = copy.deepcopy(self.sheet)
        sheet["nguoi_cham"], sheet["luot"] = name, round_id
        for row in sheet["doan"]:
            row["trang_thai"] = "done"
        if events:
            sheet["doan"][0]["su_kien"] = events
        return sheet

    def normalize(self, sheet):
        return audit.normalize_sheet(sheet, self.package, mapping=self.bundle)

    def compare(self, a=None, b=None):
        return audit.compare_sheets(a or self.done(), b or self.done(name="GIA_LAP_B", round_id="B"),
                                    self.package, mapping=self.bundle)

    def test_01_catalog_size_not_hardcoded_and_partial(self):
        self.assertEqual(audit.validate_sheet(self.sheet, self.package), [])
        partial = self.done()
        partial["doan"][1]["trang_thai"] = "pending"
        self.assertEqual(audit.validate_sheet(partial, self.package), [])
        partial["nguoi_cham"] = "  "
        self.assertTrue(audit.validate_sheet(partial, self.package))

    def test_02_exact_membership_missing_extra_duplicate(self):
        for mode in ("missing", "extra", "duplicate"):
            with self.subTest(mode=mode):
                sheet = copy.deepcopy(self.sheet)
                if mode == "missing":
                    sheet["doan"].pop()
                elif mode == "extra":
                    sheet["doan"][0]["ma_doan"] = "EV003"
                else:
                    sheet["doan"][0]["ma_doan"] = "EV002"
                self.assertTrue(audit.validate_sheet(sheet, self.package))

    def test_03_bool_nan_inf_huge_number_string(self):
        for bad in (True, False, float("nan"), float("inf"), -float("inf"), 10**400, "10"):
            with self.subTest(value=str(bad)[:20]):
                sheet = self.done(events=[event(bad, 12)])
                self.assertTrue(audit.validate_sheet(sheet, self.package))

    def test_04_malformed_objects_return_errors(self):
        for bad in ({}, [], "EV_BAD", None):
            sheet = copy.deepcopy(self.sheet)
            sheet["doan"][0]["ma_doan"] = bad
            self.assertTrue(audit.validate_sheet(sheet, self.package))
        sheet = self.done(events=[event()])
        sheet["doan"][0]["su_kien"][0]["loai"] = {}
        self.assertTrue(audit.validate_sheet(sheet, self.package))

    def test_05_range_order_and_clear_at_clip_edge(self):
        for a, b in ((11, 10), (10, 10), (-1, 2), (1, 41), (0, 1), (39, 40)):
            with self.subTest(a=a, b=b):
                self.assertTrue(audit.validate_sheet(self.done(events=[event(a, b)]), self.package))

    def test_06_unknown_boundary_requires_null(self):
        sheet = self.done(events=[event(None, 11, start="unknown")])
        self.assertEqual(audit.validate_sheet(sheet, self.package), [])
        sheet["doan"][0]["su_kien"][0]["dau_s"] = 10
        self.assertTrue(audit.validate_sheet(sheet, self.package))

    def test_07_duplicate_events_and_whitespace_reason(self):
        self.assertTrue(audit.validate_sheet(self.done(events=[event(), event()]), self.package))
        sheet = self.done()
        sheet["doan"][0].update(trang_thai="unknown", ghi_chu="  ")
        self.assertTrue(audit.validate_sheet(sheet, self.package))

    def test_08_validator_never_loads_private_mapping(self):
        with mock.patch.object(audit, "load_mapping", side_effect=AssertionError("không được mở khóa")):
            self.assertEqual(audit.validate_sheet(self.sheet, self.package), [])

    def test_09_thresholds_in_source_seconds(self):
        for duration, main, sensitivity in ((.9, "duoi_nguong", "duoi_nguong"),
                                            (1.0, "co_su_kien", "duoi_nguong"),
                                            (1.2, "co_su_kien", "co_su_kien")):
            row = self.normalize(self.done(events=[event(10, 10+duration)]))["doan"][0]["su_kien"][0]
            self.assertAlmostEqual(row["thoi_luong_nguon_s"], duration)
            self.assertEqual(row["ket_luan"], {"chinh_1_0": main, "do_nhay_1_2": sensitivity})

    def test_10_cfr_speedup_uses_frame_table_not_player_duration(self):
        m = self.maps["EV001"]
        m.kind = "khung_phat_CFR_15Hz"
        m.player = np.arange(600)/15
        m.source = 100+2*m.player
        m.player_ids, m.source_ids = np.arange(600), np.arange(600)*2
        row = self.normalize(self.done(events=[event(10, 10+8/15)]))["doan"][0]["su_kien"][0]
        self.assertAlmostEqual(row["thoi_luong_nguon_s"], 16/15)
        self.assertEqual(row["ket_luan"], {"chinh_1_0": "co_su_kien", "do_nhay_1_2": "duoi_nguong"})
        self.assertEqual(m.point(10)["khung_nguon_0base"], 300)

    def test_11_gap_limit_and_gap_at_boundary(self):
        m = self.maps["EV001"]
        for jump, unresolved in ((.1, False), (.1001, True), (.3, True)):
            m.source = 100+m.player
            m.source[151:] += jump
            row = self.normalize(self.done(events=[event(14.5, 15.5)]))["doan"][0]["su_kien"][0]
            self.assertEqual(not row["du_dieu_kien_cham_moc"], unresolved)
            if unresolved:
                self.assertEqual(set(row["ket_luan"].values()), {"unknown"})
        edge = self.normalize(self.done(events=[event(14, 15)]))["doan"][0]["su_kien"][0]
        self.assertFalse(edge["du_dieu_kien_cham_moc"])

    def test_12_unknown_intervals_body_specific_and_no_negative(self):
        sheet = self.done(events=[event()])
        interval = {"dau_s": 10.4, "het_s": 10.6, "muc": "unknown", "bo_phan": "mat", "ly_do": "mo"}
        sheet["doan"][0]["khoang_loai"] = [interval]
        row = self.normalize(sheet)["doan"][0]
        self.assertEqual(set(row["su_kien"][0]["ket_luan"].values()), {"unknown"})
        self.assertFalse(audit.touches(110.4, 110.6, row["vung_am_ung_vien_s"]["chinh_1_0"]))
        interval["bo_phan"] = "mieng"
        self.assertTrue(self.normalize(sheet)["doan"][0]["su_kien"][0]["du_dieu_kien_cham_moc"])

    def test_13_censored_and_collapsed_frames_unresolved(self):
        for e in (event(None, 11, start="vuot_mep_doan"), event(10, None, end="unknown"),
                  event(None, None, start="unknown", end="unknown"), event(10.01, 10.02)):
            row = self.normalize(self.done(events=[e]))["doan"][0]["su_kien"][0]
            self.assertEqual(set(row["ket_luan"].values()), {"unknown"})

    def test_14_pending_unknown_exclude_never_negative(self):
        for status in ("pending", "unknown", "exclude"):
            sheet = self.done()
            for row in sheet["doan"]:
                row.update(trang_thai=status, ghi_chu="Dữ liệu giả lập")
            for row in self.normalize(sheet)["doan"]:
                self.assertTrue(all(not value for value in row["vung_am_ung_vien_s"].values()))
                self.assertFalse(row["vung_ro_theo_bo_phan_s"]["mat"])

    def test_15_near_observed_edge_and_bad_point(self):
        row = self.normalize(self.done(events=[event(.01, 1.5)]))["doan"][0]["su_kien"][0]
        self.assertFalse(row["du_dieu_kien_cham_moc"])
        for point in (True, float("nan"), -1, 41):
            with self.assertRaises(audit.AuditError):
                self.maps["EV001"].point(point)

    def test_16_max_cardinality_matching_not_greedy(self):
        def e(name, start, kind="nham_mat_hai_ben"):
            return {"ma_su_kien": name, "loai": kind, "nguon_s": [start, start+1],
                    "ket_luan": {"chinh_1_0": "co_su_kien", "do_nhay_1_2": "duoi_nguong"}}
        result = audit.match_events([e("a1", 5.4), e("a2", 5)], [e("b1", 5.4), e("b2", 5.8)])
        self.assertEqual(result["so_cap"], 2)
        self.assertEqual({(p["A"], p["B"]) for p in result["cap"]}, {("a1", "b2"), ("a2", "b1")})
        self.assertEqual(audit.match_events([e("a", 5)], [e("b", 5.5)])["so_cap"], 1)
        self.assertEqual(audit.match_events([e("a", 5)], [e("b", 5.5001)])["so_cap"], 0)
        self.assertEqual(audit.match_events([e("a", 5)], [e("b", 5, "ngap")])["so_cap"], 0)

    def test_17_same_reviewer_or_round_refused_before_private_read(self):
        a, b = self.done(), self.done(name=" gia_lap_a ", round_id="B")
        with mock.patch.object(audit, "load_mapping", side_effect=AssertionError("không được mở khóa")):
            with self.assertRaises(audit.AuditError):
                audit.compare_sheets(a, b, self.package)
        b = self.done(name="GIA_LAP_B", round_id="A")
        with self.assertRaises(audit.AuditError):
            self.compare(a, b)

    def test_18_empty_agreement_null_overlap_hours_dedup_person_cluster(self):
        result = self.compare()
        self.assertIsNone(result["dich_nham_mat"]["chinh_1_0"]["F1_dong_thuan"])
        self.assertAlmostEqual(result["vung_am_ung_vien"]["chinh_1_0"]["giay_ung_vien_khong_trung"], 19.9)
        self.assertEqual(len(result["doan_trung_thoi_gian"]), 1)
        self.assertEqual(result["nhom_theo_nguoi_nguon"]["so_nguoi"], 1)
        self.assertEqual(result["nhom_theo_nguoi_nguon"]["so_phien"], 1)
        self.maps["EV002"].session = "2-1"
        result = self.compare()
        self.assertEqual(result["nhom_theo_nguoi_nguon"]["so_nguoi"], 2)
        self.assertAlmostEqual(result["vung_am_ung_vien"]["chinh_1_0"]["giay_ung_vien_khong_trung"], 39.8)

    def test_19_overlapping_unknown_or_pending_cannot_be_filled_by_other_clip(self):
        for status in ("unknown", "pending", "exclude"):
            a = self.done()
            a["doan"][1].update(trang_thai=status, ghi_chu="Dữ liệu giả lập")
            result = self.compare(a)
            self.assertEqual(result["vung_am_ung_vien"]["chinh_1_0"]["giay_ung_vien_khong_trung"], 0)

    def test_20_unmatched_moved_or_duration_disagreement_stays_manual(self):
        a = self.done(events=[event(10, 11)])
        result = self.compare(a)
        self.assertEqual(result["dich_nham_mat"]["chinh_1_0"]["F1_dong_thuan"], 0)
        self.assertTrue(result["can_hoa_giai_thu_cong"])
        b = self.done(name="GIA_LAP_B", round_id="B", events=[event(10.3, 11.6)])
        result = self.compare(a, b)
        self.assertEqual(result["dich_nham_mat"]["chinh_1_0"]["F1_dong_thuan"], 1)
        self.assertEqual(result["dich_nham_mat"]["do_nhay_1_2"]["F1_dong_thuan"], 0)
        self.assertTrue(any(x["ly_do"] == "cap_ghep_con_khac_moc_hoac_do_dai" for x in result["can_hoa_giai_thu_cong"]))
        self.assertNotIn("nhan_dong_thuan", result)

    def test_21_joint_unknown_not_counted_as_miss_or_perfect_agreement(self):
        a = self.done(events=[event()])
        b = self.done(name="GIA_LAP_B", round_id="B")
        b["doan"][0]["khoang_loai"] = [{"dau_s": 9, "het_s": 12, "muc": "exclude",
                                      "bo_phan": "mat", "ly_do": "che_mat"}]
        result = self.compare(a, b)
        self.assertIsNone(result["dich_nham_mat"]["chinh_1_0"]["F1_dong_thuan"])
        self.assertTrue(result["theo_doan"]["EV001"]["khong_du_dieu_kien"]["A"])

    def test_22_strict_json_duplicate_and_nonfinite(self):
        for data in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}'):
            with self.assertRaises(audit.AuditError):
                audit.strict_json(data)

    def snapshot(self, sheet, name):
        path = self.root/f"{name}.json"
        path.write_bytes(audit.json_bytes(sheet))
        return audit.import_sheet(path, self.package, self.root/"ban_luu")

    def test_23_import_exact_bytes_idempotent_no_private(self):
        raw = json.dumps(self.done(), ensure_ascii=False, indent=4).encode("utf-8")
        path = self.root/"phieu_gia_lap.json"
        path.write_bytes(raw)
        with mock.patch.object(audit, "load_mapping", side_effect=AssertionError("không được mở khóa")):
            first = audit.import_sheet(path, self.package, self.root/"ban_luu")
            second = audit.import_sheet(path, self.package, self.root/"ban_luu")
        self.assertTrue(first["tao_moi"])
        self.assertFalse(second["tao_moi"])
        self.assertEqual(first["snapshot"], second["snapshot"])
        self.assertEqual((pathlib.Path(first["snapshot"])/"phieu_goc.json").read_bytes(), raw)
        self.assertFalse(audit.verify_snapshot(pathlib.Path(first["snapshot"]), self.package)[1]["da_doc_khoa_kin"])

    def test_24_snapshot_tamper_package_and_code_drift_rejected(self):
        result = self.snapshot(self.done(), "gia_lap")
        snapshot = pathlib.Path(result["snapshot"])
        with mock.patch.object(audit, "_code_hashes", return_value={"audit.py": "da_doi"}):
            with self.assertRaises(audit.AuditError):
                audit.verify_snapshot(snapshot, self.package)
        original = (self.package/"danh_sach.json").read_bytes()
        (self.package/"danh_sach.json").write_bytes(original+b" ")
        with self.assertRaises(audit.AuditError):
            audit.verify_snapshot(snapshot, self.package)
        (self.package/"danh_sach.json").write_bytes(original)
        (snapshot/"phieu_goc.json").write_bytes(b"{}")
        with self.assertRaises(audit.AuditError):
            audit.verify_snapshot(snapshot, self.package)

    def test_25_compare_snapshots_preserves_inputs_no_overwrite(self):
        a = self.snapshot(self.done(), "gia_lap_A")
        b = self.snapshot(self.done(name="GIA_LAP_B", round_id="B"), "gia_lap_B")
        output = self.root/"doi_chieu_gia_lap"
        with mock.patch.object(audit, "load_mapping", return_value=self.bundle):
            result = audit.compare_snapshots(pathlib.Path(a["snapshot"]), pathlib.Path(b["snapshot"]), self.package, output)
            self.assertEqual(result["so_doan"], 2)
            with self.assertRaises(FileExistsError):
                audit.compare_snapshots(pathlib.Path(a["snapshot"]), pathlib.Path(b["snapshot"]), self.package, output)
        provenance = audit.strict_json((output/"provenance.json").read_bytes())
        for name, expected in provenance["SHA256_tep_ket_qua"].items():
            self.assertEqual(audit.digest((output/name).read_bytes()), expected)
        self.assertEqual(audit.verify_snapshot(pathlib.Path(a["snapshot"]), self.package)[0]["nguoi_cham"], "GIA_LAP_A")

    def test_26_cli_validate_and_import_synthetic_only(self):
        path = self.root/"cli_gia_lap.json"
        path.write_bytes(audit.json_bytes(self.done()))
        for command, extra in (("validate", []), ("import", ["--store-dir", str(self.root/"cli_ban_luu")])):
            run = subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE/"audit.py"), command,
                                  "--sheet", str(path), "--package-dir", str(self.package), *extra],
                                 capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIsInstance(json.loads(run.stdout), dict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=pathlib.Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AuditTests)
    names = [test.id().split(".")[-1] for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "trang_thai": "passed" if result.wasSuccessful() else "failed",
        "so_test": result.testsRun, "so_that_bai": len(result.failures), "so_loi": len(result.errors),
        "ca_kiem": names, "phieu_nguoi_that_da_nhap": 0, "nhan_nguoi_that_da_xac_nhan": 0,
        "du_lieu": "Chỉ phiếu và bảng thời gian tự tạo trong thư mục tạm, tự xóa sau kiểm. Đọc schema thật, không tạo nhãn trên mẫu thật.",
        "SHA256_ma": audit._code_hashes(), "SHA256_test": audit.digest(pathlib.Path(__file__).read_bytes()),
        "loi": [{"test": t.id(), "chi_tiet": msg} for t, msg in result.failures+result.errors],
    }
    if args.report:
        audit._write_new(args.report, audit.json_bytes(report))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
