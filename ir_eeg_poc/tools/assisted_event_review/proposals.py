"""Generate tentative eye review intervals from the existing camera traces."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.event_label_audit.audit import EPS, load_mapping

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "plans/20261207_webcam_eeg_next_stage"
RUN = ROOT / "outputs/fullface_eeg_distill_v2_20261126_run01"
FORMAT = "camera_event_proposals_v1"
RECIPE = {
    "field": "p_closed_pair",
    "clean_status": 0,
    "support_score_min": 0.20,
    "peak_score_min": 0.35,
    "min_source_span_s": 0.12,
    "max_gap_s": 0.20,
    "context_each_side_player_s": 0.75,
    "endpoint_rule": "first and last supporting cache samples, projected through ClipMap",
    "resolution_rule": "largest source interval among supporting samples and their mapped frame brackets",
}
REASON = "Điểm camera tăng. Cần xem lại khả năng mí mắt hạ hoặc khép."


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merged(intervals):
    result = []
    for a, b in sorted(tuple(pair) for pair in intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1] + EPS:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def clip_proposals(mapping, trace):
    source, player = mapping.source, mapping.player
    bound_lo, bound_hi = mapping.player_bounds
    limit = RECIPE["max_gap_s"]
    frame_breaks = np.flatnonzero(
        (np.diff(source) > limit + EPS) | (np.diff(player) > limit + EPS)
    )
    source_gaps = merged([*mapping.gaps, *((source[i], source[i+1]) for i in frame_breaks)])

    def project(values):
        return np.interp(values, source, player)

    source_gap_intervals = [[float(a), float(b)] for a, b in
                            (project(pair) for pair in source_gaps) if b > a]

    times = trace["source_s"]
    lo, hi = np.searchsorted(times, [source[0], source[-1]])
    hi += int(hi < len(times) and times[hi] == source[-1])
    times = times[lo:hi]
    scores = trace["p_closed_pair"][lo:hi]
    status = trace["status_code"][lo:hi]
    indices = trace["frame_index"][lo:hi]
    valid = (status == RECIPE["clean_status"]) & np.isfinite(scores) & (scores >= 0) & (scores <= 1)
    bad_count = int(np.count_nonzero(~valid))
    broken = (np.diff(times) > limit + EPS) | (np.diff(indices) != trace["stride"])
    for a, b in source_gaps:
        valid &= ~((times > a + EPS) & (times < b - EPS))
        broken |= (times[:-1] < b - EPS) & (times[1:] > a + EPS)

    usable = np.flatnonzero(valid)
    breaks = np.flatnonzero((np.diff(usable) != 1) | broken[usable[:-1]]) + 1
    blocks = np.split(usable, breaks) if len(usable) else []
    coverage = [(float(span[0]), float(span[-1])) for block in blocks if len(block) >= 2
                for span in [project(times[block[[0, -1]]])]]
    # The complement includes cache exclusions, mapped source gaps and clip edges.
    points = [bound_lo, *(x for pair in coverage for x in pair), bound_hi]
    gaps = merged(zip(points[::2], points[1::2]))

    proposals = []
    for block in blocks:
        if len(block) < 2:
            continue
        block_start, block_end = project(times[block[[0, -1]]])
        support = block[scores[block] >= RECIPE["support_score_min"]]
        for run in np.split(support, np.flatnonzero(np.diff(support) != 1) + 1):
            if len(run) < 2:
                continue
            first, last = times[run[[0, -1]]]
            duration = float(last - first)
            if duration + EPS < RECIPE["min_source_span_s"] or scores[run].max() < RECIPE["peak_score_min"]:
                continue
            start, end = project([first, last])
            left = np.searchsorted(source, first, side="right") - 1
            right = np.searchsorted(source, last)
            resolution = max(float(np.diff(times[run]).max()),
                             float(np.diff(source[left:right+1]).max()))
            padding = RECIPE["context_each_side_player_s"]
            proposals.append({
                "id": f"{mapping.clip_id}-P{len(proposals)+1:03d}",
                "start_s": float(start), "end_s": float(end),
                "context_start_s": float(max(block_start, start-padding)),
                "context_end_s": float(min(block_end, end+padding)),
                "boundary_uncertain": True,
                "reason": REASON,
                "source_resolution_s": resolution,
                "source_duration_s": duration,
            })

    warnings = ["Cần xem cả đoạn để phát hiện sự kiện điểm camera có thể bỏ sót."]
    if source_gaps:
        warnings.append(f"Video nguồn có {len(source_gap_intervals)} khoảng đứt theo bảng khung.")
    if bad_count:
        warnings.append(f"Cache camera có {bad_count} mẫu có trạng thái hoặc điểm không dùng được.")
    if gaps:
        warnings.append("Khoảng loại khi sinh gợi ý có thể gồm phần thiếu mẫu cache và mép chưa có mẫu. Nếu video liên tục và rõ, người duyệt vẫn có thể xác nhận.")
    if not proposals:
        warnings.append("Không có gợi ý theo công thức này. Hành vi mắt trong đoạn vẫn cần được xem.")
    return {"proposals": proposals, "frame_times_s": player.tolist(),
            "gap_intervals_s": gaps, "source_gap_intervals_s": source_gap_intervals,
            "warnings": warnings}


def read_trace(path):
    fields = ("source_s", "frame_index", "status_code", "p_closed_pair",
              "p_closed_36", "p_closed_42", "stride")
    with np.load(path, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in fields}
    times = trace["source_s"]
    indices = trace["frame_index"]
    if (times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times))
            or not np.all(np.diff(times) > 0) or not np.all(np.diff(indices) > 0)
            or trace["stride"].ndim != 0 or trace["stride"].item() <= 0
            or any(trace[key].shape != times.shape for key in fields[1:-1])):
        raise ValueError(f"Cache camera sai dạng: {path.name}")
    dt = np.diff(times)
    codes, counts = np.unique(trace["status_code"], return_counts=True)
    clean = trace["status_code"] == 0
    mean = (trace["p_closed_36"][clean] + trace["p_closed_42"][clean]) * 0.5
    if not np.allclose(mean, trace["p_closed_pair"][clean], atol=1e-7, rtol=0, equal_nan=True):
        raise ValueError(f"Điểm cặp mắt khác trung bình hai vùng: {path.name}")
    return trace, {
        "sha256": sha256(path), "samples": len(times), "stride_frames": int(trace["stride"]),
        "source_step_s": dict(zip(("min", "median", "p95", "max"),
                                  np.quantile(dt, [0, .5, .95, 1]).tolist())),
        "source_steps_over_0_20_s": int(np.count_nonzero(dt > RECIPE["max_gap_s"] + EPS)),
        "status_counts": {str(code): int(count) for code, count in zip(codes, counts)},
    }


def check_clip(mapping, result):
    lo, hi = mapping.player_bounds
    frames = result["frame_times_s"]
    gaps = result["gap_intervals_s"]
    source_gaps = result["source_gap_intervals_s"]
    if not (frames == mapping.player.tolist() and lo <= frames[0] < frames[-1] <= hi
            and all(a < b for a, b in zip(frames, frames[1:]))
            and all(lo <= a < b <= hi for a, b in gaps)
            and all(b < c for (_, b), (c, _) in zip(gaps, gaps[1:]))
            and all(lo <= a < b <= hi for a, b in source_gaps)
            and all(b < c for (_, b), (c, _) in zip(source_gaps, source_gaps[1:]))
            and all(any(c <= a + EPS and b <= d + EPS for c, d in gaps)
                    for a, b in source_gaps)):
        raise ValueError(f"{mapping.clip_id}: khung hoặc khoảng đứt sai hợp đồng.")
    for i, proposal in enumerate(result["proposals"], 1):
        a, b = proposal["context_start_s"], proposal["context_end_s"]
        if not (proposal["id"] == f"{mapping.clip_id}-P{i:03d}"
                and lo <= a <= proposal["start_s"] < proposal["end_s"] <= b <= hi
                and proposal["source_duration_s"] >= RECIPE["min_source_span_s"] - EPS
                and 0 < proposal["source_resolution_s"] <= RECIPE["max_gap_s"] + EPS
                and all(min(b, d) <= max(a, c) + EPS for c, d in gaps)):
            raise ValueError(f"{proposal['id']}: gợi ý sai hợp đồng.")


def main():
    bundle = load_mapping(PLAN / "sol_event/cham_mu")
    if set(bundle.clips) != {f"EV{i:03d}" for i in range(1, 34)}:
        raise ValueError("Danh mục phải có đủ EV001–EV033.")
    extractor = next((RUN / "code").rglob("p1_extract_fullface_ir.cpython-312.pyc"))
    metadata = {"camera_traces": {}, "clip_mapping": {},
                "mapping_dependencies_sha256": {
                    Path(path).relative_to(ROOT).as_posix(): digest
                    for path, digest in sorted(bundle.dependencies.items())
                },
                "public_mapping_inputs_sha256": bundle.public_hashes,
                "code_sha256": {
                    path.relative_to(ROOT).as_posix(): sha256(path)
                    for path in (Path(__file__).resolve(), Path(__file__).resolve().parents[1] /
                                 "event_label_audit/audit.py", extractor)
                },
                "status_codes": {"0": "both_scored_clean", "1": "edge_flag", "2": "no_face",
                                 "3": "multiple_faces", "4": "other_fail"},
                "projection": "Source timestamp to player via ClipMap frame pairs. Frame IDs "
                              "belong to their own extractors and are not cross-joined.",
                "limitations_vi": [
                    "Điểm cặp mắt là trung bình hai vùng 36 và 42. Giá trị cao có thể do một vùng.",
                    "Điểm vùng mắt có thể lệch khi người nhìn xuống, quay đầu hoặc ảnh hồng ngoại khó thấy mí.",
                    "Sự kiện ngắn, điểm thấp hoặc nằm trong phần mất tín hiệu có thể bị bỏ sót.",
                    "Các mốc theo mẫu camera có độ bất định. Kết quả cần người xem xác nhận.",
                ]}
    clips, traces, counts = {}, {}, {}
    for clip_id, mapping in sorted(bundle.clips.items()):
        session = mapping.session
        if session not in traces:
            path = RUN / "p1_fullface/traces" / f"{session}.npz"
            traces[session], metadata["camera_traces"][session] = read_trace(path)
        result = clip_proposals(mapping, traces[session])
        check_clip(mapping, result)
        clips[clip_id] = result
        metadata["clip_mapping"][clip_id] = {
            "trace": session, "kind": mapping.kind, "player_bounds_s": list(mapping.player_bounds),
            "source_gaps_s": [[float(a), float(b)] for a, b in mapping.gaps],
            "source_frame_range": mapping.source_ids[[0, -1]].astype(int).tolist(),
        }
        durations = [proposal["source_duration_s"] for proposal in result["proposals"]]
        counts[clip_id] = {
            "proposals": len(durations),
            "source_duration_ge_0_5_s": sum(value >= 0.5 - EPS for value in durations),
            "source_duration_ge_1_s": sum(value >= 1.0 - EPS for value in durations),
            "frames": len(result["frame_times_s"]),
            "gaps": len(result["gap_intervals_s"]),
            "source_gaps": len(result["source_gap_intervals_s"]),
        }
    output = {"format": FORMAT, "recipe": RECIPE, "provenance": metadata, "clips": clips}
    checks = {"format": FORMAT, "contract_ok": True, "clips": counts,
              "clip_count": len(clips), "session_count": len(traces),
              "proposal_count": sum(row["proposals"] for row in counts.values()),
              "frame_count": sum(row["frames"] for row in counts.values()),
              "gap_count": sum(row["gaps"] for row in counts.values()),
              "source_gap_count": sum(row["source_gaps"] for row in counts.values()),
              "source_duration_ge_0_5_s": sum(row["source_duration_ge_0_5_s"] for row in counts.values()),
              "source_duration_ge_1_s": sum(row["source_duration_ge_1_s"] for row in counts.values()),
              "zero_proposal_clips": [key for key, row in counts.items() if row["proposals"] == 0]}
    notes = """Gợi ý duyệt video mắt từ cache camera

Xem đoạn gợi ý cùng vùng ngữ cảnh rồi rà toàn bộ clip, kể cả clip không có gợi ý.
Mỗi dải liên tiếp có điểm từ 0,20 cần đạt đỉnh từ 0,35 và dài ít nhất 0,12 giây nguồn.
Biên là mẫu đầu và cuối của dải. Ngữ cảnh thêm tối đa 0,75 giây phát mỗi bên trong vùng có dữ liệu.
Tách tại trạng thái khác 0, điểm không dùng được, thiếu mẫu theo bước khung hoặc khoảng đứt hơn 0,20 giây.
Cả hai trường khoảng đứt dùng giây phát. Khoảng nguồn có thể hiện ngắn hơn 0,20 giây khi clip nén thời gian.
source_gap_intervals_s chỉ ghi đoạn đứt theo bảng khung video nguồn và là trường dùng để chặn xác nhận qua khoảng đứt.
gap_intervals_s ghi vùng loại khi sinh gợi ý, gồm cả thiếu mẫu cache, mẫu lỗi và mép chưa có mẫu.
Nếu video liên tục và rõ, lỗi cache vẫn cho phép người duyệt xác nhận.
Độ phân giải nguồn lấy bước lớn nhất giữa mẫu camera và giữa các khung phủ biên gợi ý.
Điểm cặp là trung bình hai vùng mắt. Đây là chỉ dấu để xem lại khả năng mí hạ hoặc khép.
Các ngưỡng cố định là quy tắc chọn đoạn để xem, chưa đo được tỷ lệ bỏ sót.
Tệp mã nguồn của bộ trích không có trong bản chạy này. Ý nghĩa trạng thái được đối chiếu với mã Python đã biên dịch.
"""
    out_dir = PLAN / "assisted_review"
    encoded = json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    checks["proposals_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    out_dir.mkdir(exist_ok=True)
    (out_dir / "proposals.json").write_text(encoded, encoding="utf-8", newline="\n")
    (out_dir / "proposal_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    (out_dir / "proposal_notes.txt").write_text(notes, encoding="utf-8", newline="\n")
    print({key: value for key, value in checks.items() if key != "clips"})


if __name__ == "__main__":
    main()
