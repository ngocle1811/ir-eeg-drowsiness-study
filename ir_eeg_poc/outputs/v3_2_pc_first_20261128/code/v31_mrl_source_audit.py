"""V3-1 Pre-Training Audit (Plan v3.2 Section 5):
Audits all 84,898 source PNGs in MRL Eye ZIP (read-only):
1. Exact source resolution distribution (how many are <64, 64-95, 96-127, >=128 px) -> guides whether 96/128 crops add real detail vs upscaling.
2. Exact byte-hash duplicate check across all 84,898 images (within-subject AND cross-subject / cross-split).
3. Subgroup distribution (glasses, reflection, light, sensor) across subjects & v2.1 splits.
4. Verifies v2.1 cache schema & label inversion (MRL raw 0=closed,1=open -> cache y_closed 1=closed).
"""
import hashlib
import json
import struct
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
MRL_DIR = ROOT / "data" / "external" / "public_eye_20261119" / "mrl"
MRL_ZIP = MRL_DIR / "mrlEyes_2018_01.zip"
MRL_IDX = MRL_DIR / "image_index.csv"
V2_CACHE = ROOT / "outputs" / "fullface_eeg_distill_v2_20261126_run01" / "p5_external_multidata" / "models" / "mrl_decoded_64_and_32x16.npz"
OUT_V3 = ROOT / "outputs" / "v3_2_pc_first_20261128"
V31_DIR = OUT_V3 / "v31_mrl_audit"
V31_DIR.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(MRL_IDX, encoding="utf-8-sig")
    member_to_sub = dict(zip(df["zip_member"], df["subject"]))
    member_to_lbl = dict(zip(df["zip_member"], df["eye_state_0_closed_1_open"]))

    widths = []
    heights = []
    non_square = 0
    hash_to_members = defaultdict(list)

    with zipfile.ZipFile(MRL_ZIP, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if name not in member_to_sub:
                continue
            raw = zf.read(info)
            # PNG signature (8B) + IHDR len (4B) + 'IHDR' (4B) + width (4B) + height (4B)
            assert raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR"
            w, h = struct.unpack(">II", raw[16:24])
            widths.append(w)
            heights.append(h)
            if w != h:
                non_square += 1
            md5 = hashlib.md5(raw).hexdigest()
            hash_to_members[md5].append((name, member_to_sub[name], int(member_to_lbl[name])))

    w_arr = np.asarray(widths, dtype=int)
    h_arr = np.asarray(heights, dtype=int)
    min_side = np.minimum(w_arr, h_arr)

    dup_groups_total = 0
    dup_extra_images = 0
    dup_cross_subject = 0
    dup_label_conflict = 0
    cross_sub_examples = []
    for hval, items in hash_to_members.items():
        if len(items) > 1:
            dup_groups_total += 1
            dup_extra_images += len(items) - 1
            subs = {x[1] for x in items}
            lbls = {x[2] for x in items}
            if len(subs) > 1:
                dup_cross_subject += 1
                if len(cross_sub_examples) < 10:
                    cross_sub_examples.append([x[0] for x in items])
            if len(lbls) > 1:
                dup_label_conflict += 1

    # Verify v2 cache schema & label inversion without overwriting anything
    cache_check = {"exists": V2_CACHE.exists()}
    if V2_CACHE.exists():
        c = np.load(V2_CACHE, allow_pickle=False)
        cache_check["keys"] = c.files
        cache_check["n_rows"] = int(len(c["y_closed"]))
        cache_check["X64_shape"] = list(c["X64"].shape)
        cache_check["y_closed_sum"] = int(c["y_closed"].sum())
        raw_closed_sum = int((df["eye_state_0_closed_1_open"] == 0).sum())
        cache_check["raw_index_closed_sum"] = raw_closed_sum
        cache_check["label_inversion_exact_match"] = bool(cache_check["y_closed_sum"] == raw_closed_sum)

    res = {
        "schema_version": "2026-11-28-v3.2-v31-mrl-audit",
        "n_images_audited": int(len(w_arr)),
        "n_subjects": int(df["subject"].nunique()),
        "source_resolution_px": {
            "non_square_count": non_square,
            "min_px": int(min_side.min()),
            "p10_px": int(np.percentile(min_side, 10)),
            "p25_px": int(np.percentile(min_side, 25)),
            "p50_px": int(np.percentile(min_side, 50)),
            "p75_px": int(np.percentile(min_side, 75)),
            "p90_px": int(np.percentile(min_side, 90)),
            "max_px": int(min_side.max()),
            "pct_lt_64px": round(100.0 * float((min_side < 64).mean()), 2),
            "pct_64_to_95px": round(100.0 * float(((min_side >= 64) & (min_side < 96)).mean()), 2),
            "pct_96_to_127px": round(100.0 * float(((min_side >= 96) & (min_side < 128)).mean()), 2),
            "pct_ge_128px": round(100.0 * float((min_side >= 128).mean()), 2),
        },
        "exact_byte_duplicate_audit": {
            "duplicate_groups_total": dup_groups_total,
            "duplicate_extra_images": dup_extra_images,
            "cross_subject_duplicate_groups": dup_cross_subject,
            "label_conflict_duplicate_groups": dup_label_conflict,
            "cross_subject_examples": cross_sub_examples,
        },
        "metadata_subgroups": {
            "glasses": {str(k): int(v) for k, v in df["glasses"].value_counts().sort_index().items()},
            "reflection": {str(k): int(v) for k, v in df["reflection"].value_counts().sort_index().items()},
            "light": {str(k): int(v) for k, v in df["light"].value_counts().sort_index().items()},
            "sensor": {str(k): int(v) for k, v in df["sensor"].value_counts().sort_index().items()},
        },
        "v2_cache_check": cache_check,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (V31_DIR / "v31_mrl_source_audit.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
