"""Kiểm/nhập phiếu, đổi đồng hồ và đối chiếu hai người; không tạo nhãn thật.

validate_sheet chỉ đọc gói công khai. normalize_sheet/compare đọc bảng ghép kín
ở máy điều phối, tuyệt đối không gửi kết quả này về giao diện người chấm.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator


VERSION = 1
EPS = 1e-9  # Chỉ dung sai số thực, không nới ngưỡng nghiên cứu.
BOUND_EPS = 1e-6  # Danh sách gốc lưu giây đến sáu chữ số thập phân.
PRIMARY = 1.0
SENSITIVITY = 1.2
MAX_GAP = 0.2
MATCH_ONSET = 0.5
GUARD = 10.0
BODY = {
    "nham_mat_hai_ben": "mat", "chop_mat": "mat", "nheo_hoac_nhin_xuong": "mat",
    "gat_dau_co_hoi": "dau", "cui_chinh_tu_the": "dau", "ngap": "mieng",
    "noi": "mieng", "khong_phan_biet": "tat_ca",
}
PUBLIC_FILES = ("schema_nhan.json", "danh_sach.json")
MEDIA_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".edf"}


class AuditError(ValueError):
    """Lỗi có thể trình bày cho người điều phối."""


class SheetValidationError(AuditError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def strict_json(raw: bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise AuditError(f"JSON có khóa lặp: {key}")
            result[key] = value
        return result

    def constant(value):
        raise AuditError(f"JSON có số không hữu hạn: {value}")

    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs,
                          parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"Không đọc được JSON UTF-8: {exc}") from exc


def finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _nonfinite(value: Any, prefix="$") -> list[str]:
    errors = []
    if isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_nonfinite(child, f"{prefix}/{key}"))
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            errors.extend(_nonfinite(child, f"{prefix}/{idx}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and not finite_number(value):
        errors.append(f"{prefix}: số phải hữu hạn, không nhận NaN hoặc vô cực.")
    return errors


def _public(package_dir: Path) -> tuple[dict, dict, dict[str, bytes]]:
    package_dir = Path(package_dir).resolve()
    raw = {name: (package_dir / name).read_bytes() for name in PUBLIC_FILES}
    schema, inventory = (strict_json(raw[name]) for name in PUBLIC_FILES)
    Draft202012Validator.check_schema(schema)
    clips = inventory.get("doan")
    if not isinstance(clips, dict) or not clips:
        raise AuditError("Danh sách gói không có các mã đoạn.")
    for clip_id, clip in clips.items():
        a, b = clip.get("dau_xem_s"), clip.get("het_xem_s")
        if not finite_number(a) or not finite_number(b) or not 0 <= a < b:
            raise AuditError(f"Danh sách gói: giới hạn {clip_id} không hợp lệ.")
    return schema, inventory, raw


def validate_sheet(sheet: dict, package_dir: Path) -> list[str]:
    """API cho giao diện: [] nếu hợp lệ; không đọc khóa riêng, video hoặc EDF.

    Cho phép chấm dở. Phải có đúng mọi mã đoạn trong danh sách (hiện 33), mỗi
    mã một lần. Tên người chấm chỉ được rỗng khi tất cả đoạn còn pending.
    Lỗi khoảng trống trên đồng hồ nguồn được giữ unknown ở normalize_sheet,
    không xóa quan sát hợp lệ của người chấm ngay tại bước nhập phiếu.
    """
    try:
        schema, inventory, _ = _public(Path(package_dir))
    except Exception as exc:
        return [f"Không đọc được schema/danh sách gói: {exc}"]
    errors = _nonfinite(sheet)
    errors.extend(
        f"$/{'/'.join(map(str, error.absolute_path))}: không đúng schema ({error.validator})."
        for error in sorted(Draft202012Validator(schema).iter_errors(sheet),
                            key=lambda e: str(list(e.absolute_path)))
    )
    if not isinstance(sheet, dict):
        return errors or ["Phiếu phải là một đối tượng JSON."]
    if type(sheet.get("phien_ban")) is not int:
        errors.append("phien_ban phải là số nguyên, không nhận true/false.")
    rows = sheet.get("doan")
    if not isinstance(rows, list):
        return errors
    ids = [row.get("ma_doan") for row in rows if isinstance(row, dict)]
    string_ids = [x for x in ids if isinstance(x, str)]
    duplicates = sorted(k for k, v in Counter(string_ids).items() if v > 1)
    if duplicates:
        errors.append(f"Mã đoạn lặp: {', '.join(duplicates)}.")
    expected, actual = set(inventory["doan"]), set(string_ids)
    if len(rows) != len(expected) or actual != expected:
        errors.append(f"Phải đủ đúng {len(expected)} mã đoạn: thiếu {sorted(expected-actual)}, "
                      f"thừa {sorted(actual-expected)}; hiện {len(rows)} hàng.")
    all_pending = bool(rows) and all(isinstance(r, dict) and r.get("trang_thai") == "pending" for r in rows)
    reviewer = sheet.get("nguoi_cham")
    if isinstance(reviewer, str) and not reviewer.strip() and not all_pending:
        errors.append("nguoi_cham chỉ được để trống khi mọi đoạn đều pending (chưa chấm).")
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("ma_doan"), str)
                or row["ma_doan"] not in expected):
            continue
        clip_id = row["ma_doan"]
        clip = inventory["doan"][clip_id]
        lower, upper = clip["dau_xem_s"], clip["het_xem_s"]
        if row.get("trang_thai") in ("unknown", "exclude") and not str(row.get("ghi_chu", "")).strip():
            errors.append(f"{clip_id}: unknown/exclude cần lý do không chỉ có dấu cách.")
        seen_events = set()
        for field in ("su_kien", "khoang_loai"):
            intervals = row.get(field, [])
            if not isinstance(intervals, list):
                continue
            for i, interval in enumerate(intervals):
                if not isinstance(interval, dict):
                    continue
                prefix = f"{clip_id}/{field}/{i}"
                a, b = interval.get("dau_s"), interval.get("het_s")
                for name, value in (("dau_s", a), ("het_s", b)):
                    if value is None and field == "su_kien":
                        continue
                    if not finite_number(value):
                        errors.append(f"{prefix}/{name}: cần số hữu hạn, không nhận true/false.")
                    elif not lower - BOUND_EPS <= value <= upper + BOUND_EPS:
                        errors.append(f"{prefix}/{name}: ngoài khoảng xem [{lower}, {upper}] giây trình phát.")
                if finite_number(a) and finite_number(b) and a >= b:
                    errors.append(f"{prefix}: mốc đầu phải nhỏ hơn mốc hết.")
                if field == "su_kien":
                    for edge, value in (("dau", a), ("het", b)):
                        visible = interval.get(f"bien_{edge}") == "thay_ro"
                        if visible and not finite_number(value):
                            errors.append(f"{prefix}: biên {edge} thấy rõ phải có số hữu hạn.")
                        if not visible and value is not None:
                            errors.append(f"{prefix}: biên {edge} không rõ/bị cắt phải là null.")
                        if visible and finite_number(value) and (
                            value <= lower + BOUND_EPS or value >= upper - BOUND_EPS
                        ):
                            errors.append(f"{prefix}: biên {edge} chạm mép đoạn; dùng vuot_mep_doan và null.")
                    if all(v is None or finite_number(v) for v in (a, b)):
                        token = (str(interval.get("loai")), a, b, str(interval.get("bien_dau")), str(interval.get("bien_het")))
                        if token in seen_events:
                            errors.append(f"{prefix}: sự kiện lặp cùng loại và hai biên.")
                        seen_events.add(token)
    return list(dict.fromkeys(errors))


def merge_intervals(intervals):
    result = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals if b > a):
        if result and a <= result[-1][1] + EPS:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def intersect_intervals(left, right):
    return merge_intervals((max(a, c), min(b, d)) for a, b in left for c, d in right
                           if max(a, c) < min(b, d))


def subtract_intervals(base, removed):
    result = merge_intervals(base)
    for c, d in merge_intervals(removed):
        next_result = []
        for a, b in result:
            if d <= a or c >= b:
                next_result.append([a, b])
            else:
                if a < c:
                    next_result.append([a, c])
                if d < b:
                    next_result.append([d, b])
        result = next_result
    return result


def interval_seconds(intervals):
    return sum(b - a for a, b in merge_intervals(intervals))


def touches(a, b, intervals):
    return any(max(a, c) <= min(b, d) + EPS for c, d in intervals)


@dataclass
class ClipMap:
    clip_id: str
    session: str
    kind: str
    player: np.ndarray
    source: np.ndarray
    source_ids: np.ndarray
    player_ids: np.ndarray
    player_bounds: tuple[float, float]
    extra_gaps: list

    def __post_init__(self):
        arrays = (self.player, self.source, self.source_ids, self.player_ids)
        if any(len(x) != len(self.player) for x in arrays) or len(self.player) < 2:
            raise AuditError(f"{self.clip_id}: bảng khung không đủ hoặc lệch số hàng.")
        if any(not np.all(np.isfinite(x)) or not np.all(np.diff(x) > 0) for x in arrays):
            raise AuditError(f"{self.clip_id}: bảng khung phải hữu hạn và tăng nghiêm ngặt.")
        if np.any(self.source_ids != np.rint(self.source_ids)) or np.any(self.player_ids != np.rint(self.player_ids)):
            raise AuditError(f"{self.clip_id}: chỉ số khung phải nguyên.")

    @property
    def extent(self):
        return [float(self.source[0]), float(self.source[-1])]

    @property
    def gaps(self):
        indices = np.flatnonzero(np.diff(self.source) > MAX_GAP + EPS)
        return merge_intervals([[self.source[i], self.source[i+1]] for i in indices] + self.extra_gaps)

    def point(self, seconds: float) -> dict:
        if not finite_number(seconds):
            raise AuditError("Mốc trình phát phải là số hữu hạn, không nhận true/false.")
        lo, hi = self.player_bounds
        if not lo - BOUND_EPS <= seconds <= hi + BOUND_EPS:
            raise AuditError(f"{self.clip_id}: mốc ngoài khoảng xem.")
        if self.kind == "khung_phat_CFR_15Hz":
            absolute_index = round(seconds * 15)  # Cùng np.rint của kiểm kê đã khóa.
            pos = int(np.searchsorted(self.player_ids, absolute_index))
            pos = min(max(pos, 0), len(self.player)-1)
        else:
            right = int(np.searchsorted(self.player, seconds))
            candidates = [i for i in (right-1, right) if 0 <= i < len(self.player)]
            pos = min(candidates, key=lambda i: (abs(float(self.player[i])-seconds), i))
        return {
            "player_nhap_s": float(seconds), "player_khung_s": float(self.player[pos]),
            "nguon_s": float(self.source[pos]), "khung_phat_0base": int(self.player_ids[pos]),
            "khung_nguon_0base": int(self.source_ids[pos]), "vi_tri_trong_bang": pos,
            "lech_lam_tron_player_s": float(self.player[pos]-seconds),
            "o_mep_quan_sat": pos in (0, len(self.player)-1),
            "ngoai_moc_khung_da_quan_sat": seconds < self.player[0]-EPS or seconds > self.player[-1]+EPS,
        }

    def outward(self, a, b):
        """Nới khoảng loại ra hai khung kề, không làm hẹp unknown khi làm tròn."""
        i = max(0, int(np.searchsorted(self.player, a, side="right"))-1)
        j = min(len(self.player)-1, int(np.searchsorted(self.player, b, side="left")))
        return [float(self.source[i]), float(self.source[j])]

    def evidence(self):
        back = np.searchsorted(self.source, self.source)
        roundtrip = bool(np.array_equal(back, np.arange(len(self.source))))
        if self.kind == "khung_phat_CFR_15Hz":
            roundtrip &= bool(np.array_equal(np.rint(self.player*15).astype(int), self.player_ids))
        else:
            roundtrip &= bool(np.array_equal(np.searchsorted(self.player, self.player), back))
        return {"so_khung": len(self.player), "hai_chieu_khop": roundtrip,
                "nguon_dau_cuoi_s": self.extent, "gap_lon_hon_0_2_s": self.gaps,
                "thoi_gian_gap_s": interval_seconds(self.gaps), "kieu": self.kind}


@dataclass
class MappingBundle:
    clips: dict[str, ClipMap]
    dependencies: dict[str, str]
    public_hashes: dict[str, str]

    def export(self):
        return {"phien_ban": VERSION, "SHA256_nguon": self.dependencies,
                "SHA256_goi_cong_khai": self.public_hashes,
                "doan": {key: {"phien": m.session, "kieu": m.kind,
                                "player_s": m.player.tolist(), "nguon_s": m.source.tolist(),
                                "khung_nguon_0base": m.source_ids.tolist(),
                                "khung_phat_0base": m.player_ids.tolist(),
                                "gioi_han_player_s": list(m.player_bounds), "gap_bo_sung_s": m.extra_gaps}
                         for key, m in self.clips.items()}}


def load_mapping(package_dir: Path, *, coordinator_dir: Path | None = None,
                 source_root: Path | None = None) -> MappingBundle:
    """Chỉ điều phối. Đọc bảng thời gian đã lưu; không mở media/EDF/tín hiệu."""
    package_dir = Path(package_dir).resolve()
    _, inventory, public_raw = _public(package_dir)
    coordinator_dir = Path(coordinator_dir or package_dir.parent / "chi_dieu_phoi")
    source_root = Path(source_root or Path(__file__).resolve().parents[2]).resolve()
    dependencies = {}
    raw_cache = {}

    def read(path):
        path = Path(path).resolve()
        if path.suffix.lower() in MEDIA_SUFFIXES:
            raise AuditError("Bộ kiểm chỉ được đọc bảng thời gian, không mở video/EDF.")
        if path not in raw_cache:
            raw_cache[path] = path.read_bytes()
            dependencies[path.as_posix()] = digest(raw_cache[path])
        return raw_cache[path]

    private = strict_json(read(coordinator_dir / "khoa_ghep_nhan_cu.json"))["doan"]
    media_index = strict_json(read(coordinator_dir / "chi_muc_media_da_kiem.json"))["tep"]
    if set(private) != set(inventory["doan"]):
        raise AuditError("Khóa riêng và gói công khai lệch mã đoạn.")
    parsed_cache = {}
    clips = {}
    for clip_id, view in inventory["doan"].items():
        entry = private[clip_id]
        clock = entry["doi_dong_ho"]
        kind = clock["kieu"]
        table_path = (source_root / clock["bang_khung"].replace("\\", "/")).resolve()
        if not table_path.is_relative_to(source_root):
            raise AuditError("Bảng thời gian phải ở trong nguồn dự án đã chỉ định.")
        if table_path not in parsed_cache:
            raw = read(table_path)
            parsed_cache[table_path] = strict_json(raw) if kind == "player_pts" else np.loadtxt(io.BytesIO(raw))
        table = parsed_cache[table_path]
        bounds = (float(view["dau_xem_s"]), float(view["het_xem_s"]))
        extra = []
        if kind == "player_pts":
            frames = table["frames"]
            player = np.array([f["player_pts"] for f in frames], dtype=float)
            source = np.array([f["source_seconds"] for f in frames], dtype=float)
            ids = np.array([f["decoded_id"] for f in frames], dtype=int)
            if not np.array_equal(ids, np.arange(len(ids))):
                raise AuditError(f"{clip_id}: chỉ số khung phát bị thiếu/lặp.")
            offset = clock["cong_vao_player_s_thanh_nguon_s"]
            if not np.allclose(player + offset, source, rtol=0, atol=0.00051):
                raise AuditError(f"{clip_id}: công thức đồng hồ không khớp bảng nguồn.")
            begin, end = np.searchsorted(player, bounds)
            player, source, source_ids = player[begin:end], source[begin:end], ids[begin:end]
            player_ids = source_ids.copy()
            for gap in table.get("missing_ranges", []):
                a, b = float(gap["start"]), float(gap["end"])
                if gap.get("reason") != "timestamp_gap" or b-a > MAX_GAP+EPS:
                    if max(a, source[0]) < min(b, source[-1]):
                        extra.append([max(a, float(source[0])), min(b, float(source[-1]))])
        elif kind == "khung_phat_CFR_15Hz":
            source_all = table[:, -1]/1000.0
            source_ids = np.asarray(entry["ma_khung_nguon_theo_thu_tu_phat"], dtype=int)
            if np.any(source_ids < 0) or np.any(source_ids >= len(source_all)):
                raise AuditError(f"{clip_id}: khung nguồn ngoài bảng.")
            # Tái lập chính xác lựa chọn của mã xuất cũ, không dùng đồng hồ in làm nguồn.
            wall = table[:, 3]*3600 + table[:, 4]*60 + table[:, 5]
            wall -= wall[0]
            old_start = entry["goc_dong_ho_in_s"]
            selected = np.flatnonzero((wall >= old_start) &
                                     (wall <= old_start+entry["thoi_luong_danh_nghia_s"]) &
                                     (np.arange(len(wall)) % entry["stride"] == 0))
            if not np.array_equal(selected, source_ids):
                raise AuditError(f"{clip_id}: danh sách khung không khớp mã xuất cũ.")
            record = media_index[Path(view["video"]).name]
            if record["fps"] != 15 or record["so_khung"] != len(source_ids) or record["bat_dau_pts_s"] != 0:
                raise AuditError(f"{clip_id}: chỉ mục container đã lưu không khớp.")
            if abs(bounds[1]-len(source_ids)/15) > BOUND_EPS:
                raise AuditError(f"{clip_id}: thời lượng phát không khớp số khung.")
            player_ids = np.arange(len(source_ids))
            player = player_ids/15.0
            source = source_all[source_ids]
            if not np.allclose(source[[0, -1]], [entry["dau_s"], entry["het_s"]], rtol=0, atol=EPS):
                raise AuditError(f"{clip_id}: biên nguồn không khớp khóa.")
        else:
            raise AuditError(f"{clip_id}: loại đồng hồ chưa hỗ trợ: {kind}.")
        clips[clip_id] = ClipMap(clip_id, entry["phien"], kind, player, source, source_ids,
                                player_ids, bounds, extra)
    return MappingBundle(clips, dependencies, {n: digest(b) for n, b in public_raw.items()})


def _rules(schema):
    rule = schema.get("x-quy_tac_su_kien", {})
    expected = {"nguong_lien_tuc_chinh_s": PRIMARY, "nguong_lien_tuc_do_nhay_s": SENSITIVITY,
                "gap_nguon_toi_da_s": MAX_GAP, "khoang_bao_truoc_s": GUARD,
                "loai_dich": "nham_mat_hai_ben"}
    if any(rule.get(key) != value for key, value in expected.items()):
        raise AuditError("Quy tắc gói khác 1,0/1,2/0,20/10 giây đã khóa; cần phiên bản mã riêng.")
    return rule


def normalize_sheet(sheet: dict, package_dir: Path, *, mapping: MappingBundle | None = None) -> dict:
    """Quy mốc về khung nguồn. Trả bản mới, không sửa phiếu, không sinh đồng thuận.

    Đầu ra có mã phiên nguồn: chỉ lưu trong vùng điều phối. mapping là tùy chọn
    dùng lại bảng đã kiểm; mặc định đọc chi_dieu_phoi cạnh thư mục cham_mu.
    """
    errors = validate_sheet(sheet, package_dir)
    if errors:
        raise SheetValidationError(errors)
    schema, inventory, raw = _public(Path(package_dir))
    rule = _rules(schema)
    mapping = mapping or load_mapping(package_dir)
    if mapping.public_hashes != {n: digest(b) for n, b in raw.items()} or set(mapping.clips) != set(inventory["doan"]):
        raise AuditError("Bảng ghép không thuộc đúng phiên bản gói công khai.")
    normalized = []
    for row in sheet["doan"]:
        clip_id = row["ma_doan"]
        m = mapping.clips[clip_id]
        first, last = m.extent
        exclusions = []
        for excluded in row["khoang_loai"]:
            exclusions.append({**excluded, "nguon_s": m.outward(excluded["dau_s"], excluded["het_s"])})
        events = []
        for i, event in enumerate(row["su_kien"]):
            start = m.point(event["dau_s"]) if event["dau_s"] is not None else None
            end = m.point(event["het_s"]) if event["het_s"] is not None else None
            a, b = (start["nguon_s"] if start else None), (end["nguon_s"] if end else None)
            possible = m.outward(event["dau_s"] if start else m.player_bounds[0],
                                 event["het_s"] if end else m.player_bounds[1])
            reasons = []
            if row["trang_thai"] != "done":
                reasons.append("doan_chua_done")
            if not start or not end:
                reasons.append("bien_khong_ro_hoac_bi_cat")
            if any(p and (p["o_mep_quan_sat"] or p["ngoai_moc_khung_da_quan_sat"]) for p in (start, end)):
                reasons.append("bien_cham_mep_khung_da_quan_sat")
            if a is not None and b is not None and b <= a+EPS:
                reasons.append("khong_du_hai_moc_khung_phan_biet")
            # Kiểm cả khoảng ngay kề hai biên; biên sát gap vẫn chưa xác định.
            if start and end:
                lo = max(0, start["vi_tri_trong_bang"]-1)
                hi = min(len(m.source)-1, end["vi_tri_trong_bang"]+1)
                surrounding = [float(m.source[lo]), float(m.source[hi])]
            else:
                surrounding = possible
            if touches(*surrounding, m.gaps):
                reasons.append("gap_nguon_hoac_mat_quan_sat_quanh_su_kien")
            body = BODY[event["loai"]]
            relevant = [x["nguon_s"] for x in exclusions if x["bo_phan"] in (body, "tat_ca") or body == "tat_ca"]
            if touches(*surrounding, relevant):
                reasons.append("khoang_unknown_exclude_anh_huong")
            if event["loai"] == "khong_phan_biet":
                reasons.append("chua_phan_biet_bieu_hien")
            duration = b-a if a is not None and b is not None else None
            conclusions = {}
            for name, threshold in (("chinh_1_0", PRIMARY), ("do_nhay_1_2", SENSITIVITY)):
                conclusions[name] = ("unknown" if reasons else
                                     "khong_ap_dung" if event["loai"] != "nham_mat_hai_ben" else
                                     "co_su_kien" if duration + EPS >= threshold else "duoi_nguong")
            events.append({"ma_su_kien": f"{clip_id}:E{i+1:03d}", "loai": event["loai"],
                           "bien_dau": event["bien_dau"], "bien_het": event["bien_het"],
                           "moc_dau": start, "moc_het": end, "nguon_s": [a, b],
                           "khoang_co_the_s": possible, "thoi_luong_nguon_s": duration,
                           "du_dieu_kien_cham_moc": not reasons, "ly_do_chua_giai_quyet": reasons,
                           "ket_luan": conclusions})
        clear = {}
        for body in ("mat", "dau", "mieng"):
            blocked = m.gaps + [x["nguon_s"] for x in exclusions if x["bo_phan"] in (body, "tat_ca")]
            blocked += [x["khoang_co_the_s"] for x in events if not x["du_dieu_kien_cham_moc"]
                        and BODY[x["loai"]] in (body, "tat_ca")]
            clear[body] = subtract_intervals([[first, last]], blocked) if row["trang_thai"] == "done" else []
        negatives = {}
        for threshold in ("chinh_1_0", "do_nhay_1_2"):
            unknown_eye = subtract_intervals([[first, last]], clear["mat"])
            hazards = unknown_eye + [e["khoang_co_the_s"] for e in events
                                    if e["loai"] in ("nham_mat_hai_ben", "khong_phan_biet")
                                    and e["ket_luan"][threshold] != "duoi_nguong"]
            blocked = [[a-GUARD, b+GUARD] for a, b in hazards]
            # Bỏ hai mép 10 giây vì chưa biết sự kiện ngoài phần được xem.
            interior = [[first+GUARD, last-GUARD]] if last-first > 2*GUARD else []
            negatives[threshold] = subtract_intervals(interior, blocked) if row["trang_thai"] == "done" else []
        normalized.append({"ma_doan": clip_id, "trang_thai": row["trang_thai"],
                           "phien_nguon": m.session, "nguoi_nguon": m.session.split("-")[0],
                           "khoang_nguon_da_kiem_s": m.extent, "gap_nguon_s": m.gaps,
                           "su_kien": events, "khoang_loai": exclusions,
                           "vung_ro_theo_bo_phan_s": clear,
                           "vung_am_ung_vien_s": negatives})
    return {"phien_ban": VERSION, "nguoi_cham": sheet["nguoi_cham"], "luot": sheet["luot"],
            "quy_tac": rule, "SHA256_phieu_chuan_hoa_JSON": digest(json_bytes(sheet)),
            "SHA256_goi_cong_khai": mapping.public_hashes, "SHA256_nguon_anh_xa": mapping.dependencies,
            "doan": normalized,
            "gioi_han": "Chỉ mốc hành vi; không phải khởi phát ngủ. Chưa có nhãn đồng thuận hoặc giờ âm xác nhận."}


def match_events(events_a: list[dict], events_b: list[dict]) -> dict:
    """Ghép một-một: nhiều cặp nhất trước, rồi tổng lệch đầu nhỏ nhất (<=0,50s).

    Đầu vào chỉ các sự kiện đủ hai biên trên vùng cùng quan sát được. Ghép để
    đo sự khác nhau giữa phiếu, hoàn toàn không tạo một mốc đồng thuận.
    """
    from scipy.optimize import linear_sum_assignment

    na, nb = len(events_a), len(events_b)
    pairs = []
    if na and nb:
        penalty = (na + nb + 1) * (MATCH_ONSET + 1)
        cost = np.full((na, nb + na), penalty, dtype=float)
        cost[:, :nb] = penalty * (na + nb + 2)
        for i, a in enumerate(events_a):
            for j, b in enumerate(events_b):
                delta = abs(a["nguon_s"][0] - b["nguon_s"][0])
                if a["loai"] == b["loai"] and delta <= MATCH_ONSET + EPS:
                    cost[i, j] = delta
        ai, bj = linear_sum_assignment(cost)
        for i, j in zip(ai.tolist(), bj.tolist()):
            if j < nb and cost[i, j] < penalty:
                a, b = events_a[i], events_b[j]
                pairs.append({"A": a["ma_su_kien"], "B": b["ma_su_kien"],
                              "moc_A_s": a["nguon_s"], "moc_B_s": b["nguon_s"],
                              "lech_dau_s": b["nguon_s"][0]-a["nguon_s"][0],
                              "lech_het_s": b["nguon_s"][1]-a["nguon_s"][1],
                              "ket_luan_A": a["ket_luan"], "ket_luan_B": b["ket_luan"]})
    matched_a, matched_b = {p["A"] for p in pairs}, {p["B"] for p in pairs}
    return {"so_A": na, "so_B": nb, "so_cap": len(pairs), "cap": pairs,
            "chi_A": [e["ma_su_kien"] for e in events_a if e["ma_su_kien"] not in matched_a],
            "chi_B": [e["ma_su_kien"] for e in events_b if e["ma_su_kien"] not in matched_b]}


def _match_summary(records):
    na, nb, count = (sum(row[key] for row in records) for key in ("so_A", "so_B", "so_cap"))
    pairs = [p for record in records for p in record["cap"]]
    timing = {}
    for edge in ("dau", "het"):
        values = [abs(p[f"lech_{edge}_s"]) for p in pairs]
        timing[edge] = {"trung_vi_lech_tuyet_doi_s": float(np.median(values)) if values else None,
                        "phan_vi_90_lech_tuyet_doi_s": float(np.percentile(values, 90)) if values else None}
    return {"so_A": na, "so_B": nb, "so_cap": count,
            "F1_dong_thuan": 2*count/(na+nb) if na+nb else None,
            "mau_so_F1": na+nb, "sai_lech_moc": timing,
            "chu_thich": "F1=2*số cặp/(số A+số B). Không có sự kiện: null, không phải 1."}


def _covered(interval, clear):
    a, b = interval
    return a is not None and b is not None and any(c-EPS <= a and b <= d+EPS for c, d in clear)


def compare_sheets(sheet_a: dict, sheet_b: dict, package_dir: Path, *,
                   mapping: MappingBundle | None = None) -> dict:
    """Báo đồng thuận trên phần cùng thấy rõ; bất đồng luôn để người hòa giải."""
    for sheet in (sheet_a, sheet_b):
        errors = validate_sheet(sheet, package_dir)
        if errors:
            raise SheetValidationError(errors)
    if {sheet_a["luot"], sheet_b["luot"]} != {"A", "B"}:
        raise AuditError("Cần đúng một lượt A và một lượt B.")
    if sheet_a["luot"] == "B":
        sheet_a, sheet_b = sheet_b, sheet_a
    reviewers = [sheet["nguoi_cham"].strip().casefold() for sheet in (sheet_a, sheet_b)]
    if not all(reviewers) or reviewers[0] == reviewers[1]:
        raise AuditError("So sánh cần hai mã người chấm khác nhau, không để trống.")
    mapping = mapping or load_mapping(package_dir)
    normalized_a, normalized_b = [normalize_sheet(s, package_dir, mapping=mapping) for s in (sheet_a, sheet_b)]
    rows_a, rows_b = [{r["ma_doan"]: r for r in n["doan"]} for n in (normalized_a, normalized_b)]
    by_kind = defaultdict(list)
    by_target = defaultdict(list)
    reports, manual = {}, []
    coverage_all, coverage_joint = defaultdict(list), defaultdict(list)
    neg = {name: defaultdict(list) for name in ("chinh_1_0", "do_nhay_1_2")}
    statuses = Counter()
    observed_windows = defaultdict(list)
    for clip_id in sorted(mapping.clips):
        a, b = rows_a[clip_id], rows_b[clip_id]
        session = a["phien_nguon"]
        coverage_all[session].append(a["khoang_nguon_da_kiem_s"])
        observed_windows[session].append((clip_id, a["khoang_nguon_da_kiem_s"]))
        joint = {part: intersect_intervals(a["vung_ro_theo_bo_phan_s"][part],
                                          b["vung_ro_theo_bo_phan_s"][part])
                 for part in ("mat", "dau", "mieng")}
        coverage_joint[session].extend(joint["mat"])
        statuses[f'{a["trang_thai"]}/{b["trang_thai"]}'] += 1
        if a["trang_thai"] != "done" or b["trang_thai"] != "done":
            manual.append({"ma_doan": clip_id, "ly_do": "chua_cung_done",
                           "A": a["trang_thai"], "B": b["trang_thai"]})
        details = {}
        ineligible = {"A": [], "B": []}
        for kind in BODY:
            if kind == "khong_phan_biet":
                continue
            selected = []
            for who, row in (("A", a), ("B", b)):
                events = []
                for event in row["su_kien"]:
                    if event["loai"] != kind:
                        continue
                    if event["du_dieu_kien_cham_moc"] and _covered(event["nguon_s"], joint[BODY[kind]]):
                        events.append(event)
                    else:
                        ineligible[who].append(event["ma_su_kien"])
                selected.append(events)
            matched = match_events(*selected)
            by_kind[kind].append(matched)
            details[kind] = matched
            for p in matched["cap"]:
                if abs(p["lech_dau_s"]) > EPS or abs(p["lech_het_s"]) > EPS or p["ket_luan_A"] != p["ket_luan_B"]:
                    manual.append({"ma_doan": clip_id, "ly_do": "cap_ghep_con_khac_moc_hoac_do_dai",
                                   "loai": kind, "cap": p})
            if matched["chi_A"] or matched["chi_B"]:
                manual.append({"ma_doan": clip_id, "ly_do": "su_kien_chi_mot_nguoi_ghi_tren_vung_ro",
                               "loai": kind, "chi_A": matched["chi_A"], "chi_B": matched["chi_B"]})
            if kind == "nham_mat_hai_ben":
                for threshold in ("chinh_1_0", "do_nhay_1_2"):
                    by_target[threshold].append(match_events(
                        *[[e for e in events if e["ket_luan"][threshold] == "co_su_kien"] for events in selected]))
        unresolved = {who: [e["ma_su_kien"] for e in row["su_kien"] if not e["du_dieu_kien_cham_moc"]]
                      for who, row in (("A", a), ("B", b))}
        if any(ineligible.values()) or any(unresolved.values()):
            manual.append({"ma_doan": clip_id, "ly_do": "su_kien_chua_du_moc_hoac_ngoai_vung_cung_ro",
                           "khong_du_dieu_kien": ineligible, "chua_giai_quyet": unresolved})
        if a["khoang_loai"] != b["khoang_loai"]:
            manual.append({"ma_doan": clip_id, "ly_do": "khac_khoang_unknown_exclude"})
        for threshold in neg:
            neg[threshold][session].extend(intersect_intervals(a["vung_am_ung_vien_s"][threshold],
                                                              b["vung_am_ung_vien_s"][threshold]))
        reports[clip_id] = {"trang_thai_A": a["trang_thai"], "trang_thai_B": b["trang_thai"],
                            "vung_cung_ro_s": joint, "theo_loai": details,
                            "khong_du_dieu_kien": ineligible, "chua_giai_quyet": unresolved}
    overlap = []
    for session, windows in observed_windows.items():
        for i, (ca, ia) in enumerate(windows):
            for cb, ib in windows[i+1:]:
                common = intersect_intervals([ia], [ib])
                if common:
                    overlap.append({"phien": session, "ma_doan": [ca, cb], "giao_nguon_s": common})
    # Không cho một đoạn đã chấm bù đoạn trùng thời gian nhưng còn pending/unknown.
    # Chỉ giữ vùng không vướng bất kỳ vùng chưa rõ nào của các đoạn đã đưa vào gói.
    for session in coverage_all:
        hidden = []
        for clip_id, _ in observed_windows[session]:
            for row in (rows_a[clip_id], rows_b[clip_id]):
                hidden += subtract_intervals([row["khoang_nguon_da_kiem_s"]], row["vung_ro_theo_bo_phan_s"]["mat"])
        coverage_joint[session] = subtract_intervals(coverage_joint[session], hidden)
        for threshold in neg:
            guards = [[a-GUARD, b+GUARD] for a, b in hidden]
            # Trừ sự kiện/biên không chắc từ MỌI đoạn trùng, kể cả đoạn kia cho âm.
            for clip_id, _ in observed_windows[session]:
                for row in (rows_a[clip_id], rows_b[clip_id]):
                    guards += [[e["khoang_co_the_s"][0]-GUARD, e["khoang_co_the_s"][1]+GUARD]
                               for e in row["su_kien"]
                               if e["loai"] in ("nham_mat_hai_ben", "khong_phan_biet")
                               and e["ket_luan"][threshold] != "duoi_nguong"]
            neg[threshold][session] = subtract_intervals(neg[threshold][session], guards)
    total = sum(interval_seconds(x) for x in coverage_all.values())
    joint_total = sum(interval_seconds(x) for x in coverage_joint.values())
    negative_report = {}
    for threshold, sessions in neg.items():
        seconds = sum(interval_seconds(x) for x in sessions.values())
        negative_report[threshold] = {
            "giay_ung_vien_khong_trung": seconds, "gio_ung_vien_khong_trung": seconds/3600,
            "khoang_theo_phien": {s: merge_intervals(v) for s, v in sessions.items()},
            "gio_am_da_xac_nhan": None,
            "chu_thich": "Ứng viên sau giao hai phiếu, trừ unknown/gap/biên và vùng bảo vệ 10s; chưa hòa giải, chưa kiểm đồng bộ EEG."}
    people = {}
    for person in sorted({s.split("-")[0] for s in coverage_all}):
        sessions = sorted(s for s in coverage_all if s.split("-")[0] == person)
        person_clips = [key for key, m in mapping.clips.items() if m.session in sessions]
        people[person] = {
            "phien": sessions, "so_phien": len(sessions), "so_doan": len(person_clips),
            "so_doan_cung_done": sum(rows_a[k]["trang_thai"] == rows_b[k]["trang_thai"] == "done" for k in person_clips),
            "giay_nguon_khong_trung": sum(interval_seconds(coverage_all[s]) for s in sessions),
            "giay_cung_ro_khong_trung": sum(interval_seconds(coverage_joint[s]) for s in sessions),
            "giay_am_ung_vien": {th: sum(interval_seconds(neg[th][s]) for s in sessions) for th in neg},
            "theo_loai_luot_doan": {kind: _match_summary([reports[k]["theo_loai"][kind] for k in person_clips])
                                   for kind in BODY if kind != "khong_phan_biet"},
        }
    return {"phien_ban": VERSION, "nguoi_cham": [sheet_a["nguoi_cham"], sheet_b["nguoi_cham"]],
            "tam_thoi_vi_con_pending": any(r["trang_thai"] == "pending" for r in normalized_a["doan"]+normalized_b["doan"]),
            "so_doan": len(reports), "cap_trang_thai": dict(statuses),
            "quy_tac_ghep": {"lech_dau_toi_da_s": MATCH_ONSET,
                             "uu_tien": "nhiều cặp nhất, rồi tổng lệch đầu nhỏ nhất",
                             "khong_tao_nhan_dong_thuan": True},
            "phu_quan_sat_mat": {"giay_nguon_khong_trung": total, "giay_cung_ro_khong_trung": joint_total,
                                 "ty_le": joint_total/total if total else None,
                                 "theo_phien_s": {s: merge_intervals(v) for s, v in coverage_joint.items()}},
            "theo_loai": {k: _match_summary(v) for k, v in by_kind.items()},
            "dich_nham_mat": {k: _match_summary(v) for k, v in by_target.items()},
            "vung_am_ung_vien": negative_report,
            "nhom_theo_nguoi_nguon": {
                "so_nguoi": len(people), "so_phien": len(coverage_all),
                "so_nguoi_co_vung_cung_ro": sum(v["giay_cung_ro_khong_trung"] > 0 for v in people.values()),
                "theo_nguoi": people,
                "gioi_han": "Đếm mỗi mã người một nhóm, không coi các đoạn là người độc lập. Người trong gói cũ không phải người mới."},
            "doan_trung_thoi_gian": overlap,
            "don_vi_F1": "lượt sự kiện trong từng đoạn chấm, chưa phải số đợt sinh lý duy nhất; xem danh sách đoạn trùng",
            "can_hoa_giai_thu_cong": manual, "so_muc_can_hoa_giai": len(manual),
            "theo_doan": reports,
            "SHA256_phieu": {"A": digest(json_bytes(sheet_a)), "B": digest(json_bytes(sheet_b))},
            "SHA256_goi_cong_khai": mapping.public_hashes, "SHA256_nguon_anh_xa": mapping.dependencies,
            "gioi_han": "Ghép sự kiện là phép đo hai phiếu, không quyết định ai đúng. Hai mã người khác nhau chưa chứng minh họ chấm độc lập; điều phối phải kiểm quy trình. Không có nhãn ngủ, mô hình, hiệu năng mới hoặc kết luận lợi ích EEG."}


def _write_new(path: Path, data: bytes):
    """Không ghi đè, kể cả khi tệp đã tồn tại nhưng hỏng."""
    with Path(path).open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes():
    here = Path(__file__).resolve().parent
    return {name: digest((here/name).read_bytes()) for name in ("audit.py", "__init__.py")}


def import_sheet(sheet_path: Path, package_dir: Path, store_dir: Path) -> dict:
    """Lưu nguyên byte phiếu + schema/danh sách và biên nhận; chưa đọc khóa kín.

    Bất biến ở mức công cụ: chỉ tạo mới, gọi lại kiểm hash và trả cùng bản.
    Người có quyền sửa hệ thống vẫn có thể sửa tệp: verify_snapshot phát hiện.
    """
    raw_sheet = Path(sheet_path).read_bytes()
    sheet = strict_json(raw_sheet)
    errors = validate_sheet(sheet, package_dir)
    if errors:
        raise SheetValidationError(errors)
    _, _, public_raw = _public(Path(package_dir))
    files = {"phieu_goc.json": raw_sheet, **public_raw}
    hashes = {name: digest(raw) for name, raw in files.items()}
    code = _code_hashes()
    identity = {"SHA256_tep": hashes, "SHA256_ma": code}
    identifier = digest(json_bytes(identity))
    store = Path(store_dir).resolve()
    package = Path(package_dir).resolve()
    private = package.parent/"chi_dieu_phoi"
    if store.is_relative_to(package) or store.is_relative_to(private):
        raise AuditError("Không lưu bản nhập vào gói chấm hoặc khóa điều phối gốc.")
    target = store/identifier
    if target.exists():
        verify_snapshot(target, package_dir)
        return {"snapshot": target.as_posix(), "tao_moi": False, "SHA256_phieu_goc": hashes["phieu_goc.json"]}
    store.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    for name, raw in files.items():
        _write_new(target/name, raw)
    receipt = {**identity, "phien_ban": VERSION, "id_snapshot": identifier,
               "thoi_diem_UTC": datetime.now(timezone.utc).isoformat(),
               "nguoi_cham": sheet["nguoi_cham"], "luot": sheet["luot"],
               "phieu_dau_vao": str(Path(sheet_path).resolve()),
               "duong_goi_dau_vao": package.as_posix(),
               "trang_thai": dict(Counter(r["trang_thai"] for r in sheet["doan"])),
               "da_doc_khoa_kin": False,
               "gioi_han": "Không ghi đè qua API; mã SHA-256 phát hiện thay đổi. Không phải khóa quyền hệ điều hành."}
    _write_new(target/"bien_nhan.json", json_bytes(receipt))
    return {"snapshot": target.as_posix(), "tao_moi": True, "SHA256_phieu_goc": hashes["phieu_goc.json"]}


def verify_snapshot(snapshot_dir: Path, package_dir: Path) -> tuple[dict, dict]:
    snapshot = Path(snapshot_dir)
    receipt = strict_json((snapshot/"bien_nhan.json").read_bytes())
    expected_files = {"phieu_goc.json", "schema_nhan.json", "danh_sach.json"}
    if set(receipt["SHA256_tep"]) != expected_files:
        raise AuditError("Biên nhận snapshot không đúng danh sách tệp.")
    identity = {key: receipt[key] for key in ("SHA256_tep", "SHA256_ma")}
    if digest(json_bytes(identity)) != receipt["id_snapshot"] or snapshot.name != receipt["id_snapshot"]:
        raise AuditError("Mã snapshot/biên nhận không khớp.")
    content = {}
    for name, expected in receipt["SHA256_tep"].items():
        raw = (snapshot/name).read_bytes()
        if digest(raw) != expected:
            raise AuditError(f"Snapshot bị thay đổi: {name}.")
        content[name] = raw
    if receipt["SHA256_ma"] != _code_hashes():
        raise AuditError("Mã kiểm đã thay đổi từ lần nhập; dùng bản mã đã khóa, không tự nâng phiên bản.")
    _, _, current = _public(Path(package_dir))
    if any(digest(current[name]) != receipt["SHA256_tep"][name] for name in PUBLIC_FILES):
        raise AuditError("Gói công khai đã thay đổi từ lần nhập phiếu.")
    sheet = strict_json(content["phieu_goc.json"])
    if receipt["nguoi_cham"] != sheet["nguoi_cham"] or receipt["luot"] != sheet["luot"]:
        raise AuditError("Danh tính/lượt trong biên nhận không khớp phiếu.")
    errors = validate_sheet(sheet, package_dir)
    if errors:
        raise SheetValidationError(errors)
    return sheet, receipt


def compare_snapshots(snapshot_a: Path, snapshot_b: Path, package_dir: Path, output_dir: Path) -> dict:
    """Chỉ mở bảng ghép sau khi kiểm hai bản gốc đã lưu và người chấm khác nhau."""
    a, ra = verify_snapshot(snapshot_a, package_dir)
    b, rb = verify_snapshot(snapshot_b, package_dir)
    if {a["luot"], b["luot"]} != {"A", "B"} or not a["nguoi_cham"].strip() or not b["nguoi_cham"].strip() or a["nguoi_cham"].strip().casefold() == b["nguoi_cham"].strip().casefold():
        raise AuditError("Cần hai phiếu A/B của hai mã người khác nhau trước khi mở khóa.")
    mapping = load_mapping(package_dir)
    report = compare_sheets(a, b, package_dir, mapping=mapping)
    output = Path(output_dir).resolve()
    package = Path(package_dir).resolve()
    protected = [package, package.parent/"chi_dieu_phoi", Path(snapshot_a).resolve(), Path(snapshot_b).resolve()]
    if any(output.is_relative_to(p) for p in protected):
        raise AuditError("Báo cáo phải ở thư mục mới riêng, không nằm trong phiếu/gói/khóa gốc.")
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {
        "doi_chieu.json": report, "bang_doi_dong_ho.json": mapping.export(),
        f'phieu_{a["luot"]}_nguon.json': normalize_sheet(a, package_dir, mapping=mapping),
        f'phieu_{b["luot"]}_nguon.json': normalize_sheet(b, package_dir, mapping=mapping),
    }
    file_hashes = {}
    for name, content in artifacts.items():
        raw = json_bytes(content)
        _write_new(output/name, raw)
        file_hashes[name] = digest(raw)
    _write_new(output/"provenance.json", json_bytes({
        "phien_ban": VERSION, "snapshot_A_B": [ra["id_snapshot"], rb["id_snapshot"]],
        "SHA256_ma": _code_hashes(), "SHA256_tep_ket_qua": file_hashes,
        "SHA256_nguon_anh_xa": mapping.dependencies,
        "thoi_diem_UTC": datetime.now(timezone.utc).isoformat(),
        "pham_vi": "Chỉ điều phối. Không đưa bảng đồng hồ, mã phiên hoặc kết quả này vào gói người chấm.",
    }))
    return {"thu_muc": output.as_posix(), "so_doan": report["so_doan"],
            "so_muc_can_hoa_giai": report["so_muc_can_hoa_giai"]}


def verify_package(package_dir: Path) -> dict:
    """Kiểm mẫu trống, ánh xạ mọi khung và đường dẫn bằng stat; không mở video."""
    package = Path(package_dir)
    _, inventory, public_raw = _public(package)
    templates = {}
    template_hashes = {}
    for name in ("phieu_A.json", "phieu_B.json"):
        raw = (package/name).read_bytes()
        sheet = strict_json(raw)
        errors = validate_sheet(sheet, package)
        if errors:
            raise SheetValidationError(errors)
        if any(r["trang_thai"] != "pending" or r["su_kien"] or r["khoang_loai"] for r in sheet["doan"]):
            raise AuditError("Kiểm gói chỉ dùng phiếu mẫu trống, không phải nhãn thật.")
        templates[name] = sheet
        template_hashes[name] = digest(raw)
    mapping = load_mapping(package)
    evidence = {}
    for key, m in mapping.clips.items():
        result = m.evidence()
        # Đi qua chính API point, không chỉ kiểm tính tăng của dãy.
        result["API_doi_tung_khung_khop"] = all(
            m.point(float(p))["khung_nguon_0base"] == int(sid)
            and m.point(float(p))["nguon_s"] == float(s)
            for p, s, sid in zip(m.player, m.source, m.source_ids))
        result["video_co_tep"] = Path(inventory["doan"][key]["video"]).is_file()
        evidence[key] = result
    normalized = [normalize_sheet(s, package, mapping=mapping) for s in templates.values()]
    zero_neg = all(not v for n in normalized for r in n["doan"] for v in r["vung_am_ung_vien_s"].values())
    return {"phien_ban": VERSION, "trang_thai": "passed" if zero_neg and all(
        v["hai_chieu_khop"] and v["API_doi_tung_khung_khop"] and v["video_co_tep"] for v in evidence.values()) else "failed",
        "so_phieu_trong_hop_le": len(templates), "so_ma_doan": len(evidence),
        "so_khung": sum(v["so_khung"] for v in evidence.values()),
        "so_nguoi_nguon": len({m.session.split("-")[0] for m in mapping.clips.values()}),
        "so_phien_nguon": len({m.session for m in mapping.clips.values()}),
        "so_video_khac_nhau": len({v["video"] for v in inventory["doan"].values()}),
        "phieu_nguoi_that_da_nhap": 0, "nhan_nguoi_that_da_xac_nhan": 0,
        "gio_am_da_xac_nhan": 0, "so_luot_huan_luyen": 0,
        "pending_khong_tao_gio_am": zero_neg, "theo_ma_doan": evidence,
        "SHA256_phieu_mau": template_hashes,
        "SHA256_goi_cong_khai": {n: digest(b) for n, b in public_raw.items()},
        "SHA256_nguon_anh_xa": mapping.dependencies, "SHA256_ma": _code_hashes(),
        "gioi_han": "Chỉ cấu trúc, khung và đường dẫn; chưa xác nhận nội dung hình hoặc nhãn người."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "import", "normalize", "compare", "map", "verify-package"):
        p = sub.add_parser(name)
        p.add_argument("--package-dir", type=Path, required=True)
        if name in ("validate", "import", "normalize"):
            p.add_argument("--sheet", type=Path, required=True)
        if name == "import":
            p.add_argument("--store-dir", type=Path, required=True)
        if name in ("normalize", "verify-package"):
            p.add_argument("--output", type=Path, required=True)
        if name == "compare":
            p.add_argument("--a", type=Path, required=True, help="Thư mục snapshot đã import")
            p.add_argument("--b", type=Path, required=True, help="Thư mục snapshot đã import")
            p.add_argument("--output-dir", type=Path, required=True)
        if name == "map":
            p.add_argument("--clip", required=True)
            p.add_argument("--player-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            errors = validate_sheet(strict_json(args.sheet.read_bytes()), args.package_dir)
            print(json_bytes({"hop_le": not errors, "loi": errors}).decode("utf-8"))
            return 1 if errors else 0
        if args.command == "import":
            result = import_sheet(args.sheet, args.package_dir, args.store_dir)
        elif args.command == "compare":
            result = compare_snapshots(args.a, args.b, args.package_dir, args.output_dir)
        elif args.command == "map":
            result = load_mapping(args.package_dir).clips[args.clip].point(args.player_seconds)
        elif args.command == "normalize":
            sheet = strict_json(args.sheet.read_bytes())
            result = normalize_sheet(sheet, args.package_dir)
            if args.output.resolve().is_relative_to(args.package_dir.resolve()):
                raise AuditError("Không lưu bảng nguồn vào gói người chấm.")
            _write_new(args.output, json_bytes(result))
            result = {"da_luu": args.output.as_posix(), "so_doan": len(result["doan"])}
        elif args.command == "verify-package":
            # Bộ chặn thật: mọi lần mở video/EDF trong quy trình này làm kiểm thất bại.
            def forbid_media(event, event_args):
                if event == "open" and event_args and isinstance(event_args[0], (str, bytes, os.PathLike)):
                    path = Path(os.fsdecode(event_args[0]))
                    if path.suffix.lower() in MEDIA_SUFFIXES:
                        raise AuditError("Bị chặn: kiểm gói không được mở video/EDF.")
            sys.addaudithook(forbid_media)
            result = verify_package(args.package_dir)
            result["chan_mo_video_EDF_bang_audit_hook"] = True
            _write_new(args.output, json_bytes(result))
            result = {k: result[k] for k in ("trang_thai", "so_ma_doan", "so_khung", "pending_khong_tao_gio_am")}
        print(json_bytes(result).decode("utf-8"))
        return 0
    except (AuditError, OSError, KeyError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
