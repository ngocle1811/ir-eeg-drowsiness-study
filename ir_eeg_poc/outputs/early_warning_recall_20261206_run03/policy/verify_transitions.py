"""Independent replay of frozen decisions and interval-mean transitions; no fits."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
R1 = OUT / "brow_mouth_eye_forecast_20261206_run01"
R2 = OUT / "recall_ba_20261206_run02"
REG = HERE.parent / "regression"

def readj(p):
    return json.loads(p.read_text(encoding="utf-8"))

def loadz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def counts(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    rec = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    return dict(n=len(y), n_pos=tp+fn, n_neg=tn+fp, tp=tp, fn=fn, fp=fp, tn=tn,
                confusion=[[tn, fp], [fn, tp]], recall=rec, fpr=fpr,
                ba=(rec+1-fpr)/2 if rec is not None and fpr is not None else None)

def metrics(y, pred, people):
    rows = [dict(subject=int(s), **counts(y[people == s], pred[people == s]))
            for s in np.unique(people)]
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    fprs = [r["fpr"] for r in rows if r["fpr"] is not None]
    recall = float(np.mean(recalls)) if recalls else None
    fpr = float(np.mean(fprs)) if fprs else None
    return dict(pooled=counts(y, pred), per_person=rows, person_recall=recall,
                person_fpr=fpr, person_ba=(recall+1-fpr)/2 if recall is not None and fpr is not None else None,
                recall_person_count=len(recalls), fpr_person_count=len(fprs))

def replay(y, scores, people, policy):
    # Direct comparisons at every achievable threshold, independently of the
    # production implementation's accumulated score-bin weights.
    cuts = np.r_[np.unique(scores), np.nextafter(np.max(scores), np.inf)]
    decisions = scores[None, :] >= cuts[:, None]
    person_rates = {}
    for label in (0, 1):
        rates = []
        for person in np.unique(people[y == label]):
            rates.append(decisions[:, (people == person) & (y == label)].mean(axis=1))
        person_rates[label] = np.mean(rates, axis=0)
    recalls, fprs = person_rates[1], person_rates[0]
    bas = (recalls + 1 - fprs) / 2
    best = float(bas.max())
    eligible = range(len(cuts)) if policy == "ba" else np.flatnonzero(bas >= best - .02 - 1e-12)
    if policy == "ba":
        winner = max(eligible, key=lambda i: (round(float(bas[i]), 12), round(float(recalls[i]), 12), -float(cuts[i])))
    else:
        winner = max(eligible, key=lambda i: (round(float(recalls[i]), 12), round(float(bas[i]), 12), -float(cuts[i])))
    return dict(threshold=float(cuts[winner]), person_recall=float(recalls[winner]),
                person_fpr=float(fprs[winner]), person_ba=float(bas[winner]), best_ba=best,
                candidate_count=len(cuts))

def equal_metrics(actual, reported):
    for k in ("tp", "tn", "fp", "fn", "n", "n_pos"):
        assert actual["pooled"][k] == reported["pooled"][k], k
    for k in ("person_recall", "person_fpr", "person_ba"):
        np.testing.assert_allclose(actual[k], reported[k], rtol=0, atol=1e-12, err_msg=k)
    other = {int(r["subject"]): r for r in reported["per_person"]}
    for row in actual["per_person"]:
        for k in ("tp", "tn", "fp", "fn", "recall", "fpr", "ba"):
            if k in other[row["subject"]]:
                a, b = row[k], other[row["subject"]][k]
                if a is None or b is None:
                    assert a is None and b is None
                else:
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

def write_json(p, obj):
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temp, p)

def main():
    assert HERE.name == "policy" and HERE.parent.name == "early_warning_recall_20261206_run03"
    protocol = readj(REG / "protocol.json")
    result = readj(REG / "results.json")
    followup_result = readj(R2 / "followup_results.json")
    manifest = readj(R1 / "sample_manifest.json")
    split = readj(R1 / "split.json")
    source_paths = {str(OUT / rel) for rel in protocol["source_sha256"]}
    source_paths.update(str(p) for p in [REG/"protocol.json", REG/"results.json", REG/"scores.npz",
                       R2/"followup_results.json", R1/"code/build_dataset.py"])
    before = {p: sha(Path(p)) for p in sorted(source_paths)}
    for rel, expected in protocol["source_sha256"].items():
        assert before[str(OUT/rel)] == expected, rel
    assert sha(REG/"protocol.json") == result["protocol_sha256"]
    assert sha(REG/"scores.npz") == result["scores_sha256"]
    data = loadz(R1/"dataset.npz")
    reg = loadz(REG/"scores.npz")
    fm = loadz(R2/"followup_scores.npz")
    for field in ("sample_ids", "subjects", "keys", "t", "y"):
        np.testing.assert_array_equal(data[field], reg[field], err_msg=field)
        np.testing.assert_array_equal(data[field], fm[field], err_msg=field)
    np.testing.assert_array_equal(reg["outer_fold"], fm["outer_fold"])
    for field, col in zip(("sample_ids","subjects","keys","t","y"),("sample_id","subject","key","t","y")):
        np.testing.assert_array_equal(data[field], [m[col] for m in manifest])
    y, people, t = data["y"], data["subjects"], data["t"]
    assert len(y) == 248 and int(y.sum()) == 51 and len(np.unique(people)) == 13
    future_ms = np.array([m["mean_future_rt_s"] for m in manifest]) * 1000
    np.testing.assert_array_equal(reg["mean_future_rt_ms"], future_ms)
    np.testing.assert_array_equal(reg["target_speed"], 1000/future_ms)
    np.testing.assert_array_equal(y, future_ms >= 450)
    assert all(m["label_start"] == tt+30 and m["label_end"] == tt+60 and
               m["past_pvt_max_response_s"] < tt and m["n_label_responses"] >= 3
               for m,tt in zip(manifest,t))
    current_rt = data["PVT"][:,0]
    assert np.isfinite(current_rt).all()
    current = current_rt >= .450
    masks = {
        "newly_slow": (~current)&(y==1),
        "persistent_slow": current&(y==1),
        "recoveries": current&(y==0),
        "stable_negatives": (~current)&(y==0),
    }
    group_counts = {k:int(m.sum()) for k,m in masks.items()}
    assert group_counts == dict(newly_slow=20,persistent_slow=31,recoveries=12,stable_negatives=185)
    np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), np.ones(len(y)))

    # Frozen comparator identity: verify the regression archive copied F_MEAN exactly.
    for dest, src in [("F_MEAN_ba_score","F_MEAN_probability"),
                      ("F_MEAN_ba_prediction","F_MEAN_ba_prediction"),
                      ("F_MEAN_ba_threshold","F_MEAN_ba_threshold")]:
        np.testing.assert_array_equal(reg[dest],fm[src])

    preds = {}
    for policy in ("ba","recall_near_ba"):
        fp = fm[f"F_MEAN_{policy}_prediction"]
        rp = reg[f"{policy}_prediction"]
        np.testing.assert_array_equal(fp, fm["F_MEAN_probability"] >= fm[f"F_MEAN_{policy}_threshold"])
        np.testing.assert_array_equal(rp, reg["outer_score"] >= reg[f"{policy}_threshold"])
        preds[f"F_MEAN_{policy}"] = fp
        preds[f"regression_{policy}"] = rp
    preds["privileged_PVT_persistence"] = current.astype(np.int8)
    evaluations = {}
    for arm,pred in preds.items():
        evaluations[arm] = dict(overall=metrics(y,pred,people),
            groups={name:metrics(y[m],pred[m],people[m]) for name,m in masks.items()})
    for policy in ("ba","recall_near_ba"):
        equal_metrics(evaluations[f"regression_{policy}"]["overall"], result["evaluations"][policy]["metrics"])
        equal_metrics(evaluations[f"F_MEAN_{policy}"]["overall"], followup_result["evaluations"]["F_MEAN"][policy]["metrics"])
    equal_metrics(evaluations["F_MEAN_ba"]["overall"],result["comparators_without_refit"]["F_MEAN_ba"])

    folds = protocol["folds"]
    assert len(folds) == 13
    np.testing.assert_array_equal(reg["fold_ids"], [f["outer_fold"] for f in folds])
    np.testing.assert_array_equal(reg["heldout_subjects"], [f["heldout_subject"] for f in folds])
    original_folds = {f["outer_fold"]:f for f in split["outer_folds"]}
    fits = {f["outer_fold"]:f for f in result["fit_metadata"]}
    replays = []
    fit_checks = 0
    for i,fold in enumerate(folds):
        held, fid = fold["heldout_subject"], fold["outer_fold"]
        test, dev = people==held, people!=held
        assert set(fold["dev_pool_subjects"]) == set(people[dev])
        assert original_folds[fid]["heldout_subject"] == held
        assert original_folds[fid]["inner_val_folds"] == fold["inner_val_folds"]
        assert (reg["outer_fold"][test] == fid).all()
        np.testing.assert_array_equal(np.isfinite(reg["inner_score"][i]),dev)
        assert np.isnan(reg["inner_score"][i,test]).all()
        assert (reg["inner_fold"][i,test] == -1).all()
        fit = fits[fid]
        assert set(fit["outer_fit"]["train_subjects"]) == set(people[dev])
        assert fit["outer_fit"]["evaluation_subjects"] == [held]
        assert fit["outer_fit"]["train_n"] == int(dev.sum())
        assert fit["outer_fit"]["evaluation_n"] == int(test.sum())
        fit_checks += 1
        inner_fits = {f["inner_fold"]: f for f in fit["inner_fits"]}
        coverage = np.zeros(len(y),dtype=int)
        for inner in fold["inner_val_folds"]:
            train = np.isin(people,inner["inner_train_subjects"])
            val = np.isin(people,inner["inner_val_subjects"])
            assert not np.any(train & val) and not np.any(test & (train|val))
            np.testing.assert_array_equal(train|val,dev)
            coverage += val
            assert (reg["inner_fold"][i,val] == inner["inner_fold"]).all()
            savedfit = inner_fits[inner["inner_fold"]]
            assert set(savedfit["train_subjects"]) == set(people[train])
            assert set(savedfit["evaluation_subjects"]) == set(people[val])
            assert savedfit["train_n"] == int(train.sum()) and savedfit["evaluation_n"] == int(val.sum())
            fit_checks += 1
        np.testing.assert_array_equal(coverage,dev.astype(int))
        for policy in ("ba","recall_near_ba"):
            point = replay(y[dev],reg["inner_score"][i,dev],people[dev],policy)
            saved = result["evaluations"][policy]["folds"][i]
            assert saved["outer_fold"] == fid and saved["heldout_subject"] == held
            for k in ("threshold","person_recall","person_fpr","person_ba","best_ba"):
                np.testing.assert_allclose(point[k],saved["inner_point"][k],rtol=0,atol=1e-12)
            assert point["threshold"] == reg[f"{policy}_inner_threshold"][i]
            assert np.all(reg[f"{policy}_threshold"][test] == point["threshold"])
            np.testing.assert_array_equal(reg[f"{policy}_inner_prediction"][i,dev],
                                          reg["inner_score"][i,dev] >= point["threshold"])
            assert np.all(reg[f"{policy}_inner_prediction"][i,test] == -1)
            np.testing.assert_array_equal(reg[f"{policy}_prediction"][test],
                                          reg["outer_score"][test] >= point["threshold"])
            flipped = y.copy()
            flipped[test] = 1 - flipped[test]
            poison_point = replay(flipped[dev],reg["inner_score"][i,dev],people[dev],policy)
            assert point == poison_point
            replays.append(dict(outer_fold=int(fid),heldout_subject=int(held),policy=policy,
                                inner_n=int(dev.sum()),**point,threshold_exact_match=True,
                                outer_decisions_exact_match=True,heldout_label_flip_invariant=True))
    assert fit_checks == 52 and len(replays) == 26
    bas = evaluations["regression_ba"]["overall"]
    assert abs(bas["person_ba"]-0.4756825300303561) < 1e-12
    assert bas["recall_person_count"] == 11 and bas["fpr_person_count"] == 13

    distribution = []
    for s in np.unique(people):
        rows = people==s
        distribution.append(dict(subject=int(s),n=int(rows.sum()),
            **{name:int((rows&m).sum()) for name,m in masks.items()},
            predicted_positive={arm:int(pred[rows].sum()) for arm,pred in preds.items()}))
    paired = {}
    for arm in ("regression_ba","regression_recall_near_ba"):
        p,ref = preds[arm],preds["F_MEAN_ba"]
        changes = {"recovered_misses":(y==1)&(ref==0)&(p==1),
                   "new_misses":(y==1)&(ref==1)&(p==0),
                   "removed_false_alarms":(y==0)&(ref==1)&(p==0),
                   "new_false_alarms":(y==0)&(ref==0)&(p==1)}
        paired[arm] = {k:dict(n=int(m.sum()),
            by_group={g:int((m&gm).sum()) for g,gm in masks.items()},
            sample_ids=data["sample_ids"][m].tolist()) for k,m in changes.items()}
    sample_rows = []
    for i in range(len(y)):
        sample_rows.append(dict(sample_id=str(data["sample_ids"][i]),subject=int(people[i]),
            key=str(data["keys"][i]),t=int(t[i]),current_mean_rt_s=float(current_rt[i]),
            future_mean_rt_ms=float(future_ms[i]),future_y=int(y[i]),
            group=next(g for g,m in masks.items() if m[i]),
            decisions={arm:int(p[i]) for arm,p in preds.items()}))
    assert before == {p:sha(Path(p)) for p in sorted(source_paths)}
    report = dict(status="PASS",checked_at_utc=datetime.now(timezone.utc).isoformat(),
        scope="Frozen-score replay and transition stratification; zero model fits.",
        cohort=dict(n=248,positive=51,negative=197,subjects=np.unique(people).tolist()),
        current_definition=dict(source=str(R1/"dataset.npz")+"::PVT[:,0]",unit="seconds",
            threshold=.450,construction="mean RT for stim>=t-60, response<t, RT>=.1; source code read, raw events not recomputed here."),
        future_definition="Original y: mean RT>=.450 seconds in [t+30,t+60); original manifest verified.",
        group_definitions={"newly_slow":"current<.450 and future_y=1",
                           "persistent_slow":"current>=.450 and future_y=1",
                           "recoveries":"current>=.450 and future_y=0",
                           "stable_negatives":"current<.450 and future_y=0"},
        group_counts=group_counts,person_distribution=distribution,evaluations=evaluations,
        paired_vs_F_MEAN_ba=paired,
        regression_replay=dict(status="PASS",threshold_policy_replays=26,fit_metadata_checks=52,
            method="Direct threshold comparisons and unweighted means of within-person rates; no project scoring or threshold imports.",
            rank_rounding_decimals=12,near_ba_tolerance=.02,
            person_ba=bas["person_ba"],pooled_ba=bas["pooled"]["ba"],
            person_recall=bas["person_recall"],person_fpr=bas["person_fpr"],
            recall_people=bas["recall_person_count"],fpr_people=bas["fpr_person_count"],
            folds=replays),
        checks=dict(identity_and_order_exact=True,original_future_labels_and_times_exact=True,
            frozen_F_MEAN_copy_exact=True,all_decisions_equal_saved_score_threshold=True,
            heldout_subjects_absent_from_inner_and_outer_fit_metadata=True,
            heldout_labels_not_used_in_threshold_replay=True,recorded_source_hashes_match=True,
            source_hashes_unchanged=True,model_fits_performed=0),
        limitations=[
            "Interval-mean transitions are not drowsiness/microsleep onset annotations.",
            "PVT persistence needs observed button responses and is privileged, not a deployable camera-only baseline.",
            "The people are reused development participants; independent arithmetic verification is not independent external validation.",
            "Fit separation is checked in saved metadata and score layout, not by retraining.",
            "The saved regression target is reciprocal of mean RT, not mean of per-response reciprocals.",
            "Single-class transition strata have recall or FPR, but BA is undefined.",
            "Counts come from the current 248 labels, not inherited historical M1a count fields."
        ],source_sha256=before,verifier_sha256=sha(Path(__file__)),samples=sample_rows)
    write_json(HERE/"transition_review.json",report)

    pct = lambda v: "-" if v is None else f"{v*100:.3f}%".replace(".",",")
    lines = [
        "KIỂM TRA CHUYỂN TRẠNG THÁI PVT — CHẶNG 2",
        "Kết quả: PASS. Không học lại mô hình; dùng nguyên điểm, ngưỡng và quyết định đã lưu.",
        "",
        "Xác nhận 248 đoạn: 20 mới chậm (10 người), 31 chậm kéo dài (6 người),",
        "12 hồi phục (7 người), 185 âm ổn định (13 người). Có 51 đoạn tương lai dương.",
        "Hiện tại = PVT[:,0], RT trung bình của các phản ứng hoàn tất trước t, từ cửa sổ",
        "kích thích bắt đầu ở t-60. Tương lai = nhãn gốc trong [t+30,t+60).",
        "RT là thời gian phản ứng; 450 ms = 0,450 giây.",
        "",
        "Nhánh | Mới chậm bắt đúng /20 | Kéo dài bắt đúng /31 | Hồi phục báo nhầm /12 | Âm ổn định báo nhầm /185 | FN | FP | BA theo người",
    ]
    for arm in preds:
        ev=evaluations[arm]; gs=ev["groups"]; m=ev["overall"]
        lines.append(f"{arm} | {gs['newly_slow']['pooled']['tp']} | {gs['persistent_slow']['pooled']['tp']} | "
            f"{gs['recoveries']['pooled']['fp']} | {gs['stable_negatives']['pooled']['fp']} | "
            f"{m['pooled']['fn']} | {m['pooled']['fp']} | {pct(m['person_ba'])}")
    lines += [
        "",
        "BA là độ đúng cân bằng. FN là số đoạn dương bị bỏ sót; FP là số đoạn âm bị báo nhầm.",
        "ba: chọn ngưỡng có BA nhóm trong cao nhất. recall_near_ba: ưu tiên bắt đúng",
        "trong các ngưỡng có BA cách mức tốt nhất không quá 0,02. Không đổi hai chính sách.",
        "",
        "VÌ SAO 47,57% LÀ ĐÚNG VỚI CÁCH TÍNH ĐÃ KHÓA",
        f"Hồi quy/ba: bắt đúng trung bình đều theo 11 người có dương = {pct(bas['person_recall'])};",
        f"báo nhầm trung bình đều theo 13 người có âm = {pct(bas['person_fpr'])}.",
        f"BA = (bắt đúng + 1 - báo nhầm)/2 = {pct(bas['person_ba'])}.",
        f"Nếu gộp mọi đoạn trước khi tính thì BA = {pct(bas['pooled']['ba'])}; đó là thước đo khác.",
        "Đã dựng lại đủ 26 lựa chọn ngưỡng từ các điểm nhóm trong, xét mọi mức điểm",
        "đạt được và mốc luôn âm. Tất cả khớp ngưỡng, quyết định trong/ngoài và JSON.",
        "Lật nhãn người giữ ngoài không thay đổi lựa chọn. Kiểm 52 hồ sơ lượt học đã lưu:",
        "người giữ ngoài và người kiểm bên trong không xuất hiện trong nhóm học tương ứng.",
        "",
        "F_MEAN/ba và hồi quy/ba đều bỏ sót 15 đoạn, nhưng hồi quy bắt thêm 6 đoạn",
        "chậm kéo dài và bắt ít hơn 6 đoạn mới chậm xét theo tổng từng nhóm.",
        "Hồi quy chỉ bắt 6/20 mới chậm, so với 12/20 của F_MEAN; đồng thời báo nhầm",
        "tăng từ 57 lên 75. Số bắt đúng của hồi quy tập trung vào một số người có nhiều",
        "đoạn chậm kéo dài. Vì vậy số bỏ sót gộp không phản ánh đầy đủ kết quả theo người.",
        "Ở người 4,5,14, hồi quy/ba báo dương mọi đoạn; ở 3,6,10,11 báo âm mọi đoạn.",
        "Người 12 không có dương nhưng bị báo nhầm cả 9 đoạn. Những phân bố này giải",
        "thích BA thấp mà không cần giả định có lỗi số học hay lỗi đổi dấu điểm.",
        "",
        "PHÂN BỐ ĐOẠN THEO NGƯỜI",
        "Người | Mới chậm | Kéo dài | Hồi phục | Âm ổn định",
    ]
    for row in distribution:
        lines.append(" | ".join(str(row[k]) for k in ["subject","newly_slow","persistent_slow","recoveries","stable_negatives"]))
    lines += [
        "",
        "ĐỐI CHỨNG GIỮ TRẠNG THÁI PVT",
        "privileged_PVT_persistence dự đoán dương khi PVT hiện tại >=0,450 giây.",
        "Đây là đối chứng có thông tin đặc quyền: cần người làm bài và bấm phản ứng,",
        "không phải đối chứng camera có thể triển khai thụ động. Nó không có bước học",
        "hay chọn ngưỡng. Nó bắt cả 31 kéo dài nhưng bỏ cả 20 mới chậm, báo nhầm cả",
        "12 hồi phục và không báo nhầm 185 âm ổn định. Không chọn nó làm mô hình camera.",
        "",
        "GIỚI HẠN VÀ CÁCH ĐỌC",
        "Mới chậm chỉ nói trung bình hai khoảng chuyển qua ngưỡng 450 ms. Giữa chúng",
        "còn khoảng trống; không biết thời điểm bắt đầu buồn ngủ, nhắm dài hay ngủ thoáng qua.",
        "Các nhóm riêng chỉ có một lớp tương lai nên BA nhóm không xác định; JSON để null.",
        "Nhiều người chỉ có 1–3 đoạn mới chậm: đây là phân tích mô tả, chưa chứng minh",
        "khác biệt ổn định ở người mới. Phân chia này không đổi nhãn và không chọn lại ngưỡng.",
        "Đích hồi quy đã lưu là 1/(RT trung bình), không phải trung bình của 1/RT từng phản ứng.",
        "Chỉ kiểm nghĩa đích đã dùng; không sửa hay học lại hồi quy trong lượt xác minh này.",
        "Dữ liệu là nhóm phát triển đã dùng trước; độc lập ở đây là phép tính kiểm tra.",
        "",
        "Nguồn và chi tiết từng mẫu, từng người, từng ngưỡng: transition_review.json.",
        "Mã kiểm độc lập: verify_transitions.py. Chỉ ghi trong policy/.",
    ]
    (HERE/"DIEN_GIAI_CHUYEN_TRANG_THAI.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("PASS", group_counts, "threshold_replays",len(replays),"fit_metadata_checks",fit_checks)
    for arm, ev in evaluations.items():
        m=ev["overall"]
        print(arm, "FN",m["pooled"]["fn"],"FP",m["pooled"]["fp"],"person_BA",m["person_ba"])
    print("JSON",HERE/"transition_review.json")

if __name__ == "__main__":
    main()
