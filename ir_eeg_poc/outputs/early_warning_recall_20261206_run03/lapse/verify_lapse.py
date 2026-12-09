"""Verify saved C_lapse_fraction outputs without fitting models."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import csv
import hashlib
import json
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT.parent
R1=OUT/"brow_mouth_eye_forecast_20261206_run01"
R2=OUT/"recall_ba_20261206_run02"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def readj(p):
    return json.loads(p.read_text(encoding="utf-8"))

def main():
    # Independent direct-comparison arithmetic from the completed verification,
    # not the production scoring or threshold implementation.
    helpers=runpy.run_path(str(ROOT/"policy/verify_transitions.py"),run_name="transition_helpers_only")
    replay,metrics,equal=helpers["replay"],helpers["metrics"],helpers["equal_metrics"]
    result,protocol,audit=readj(HERE/"results.json"),readj(HERE/"protocol.json"),readj(HERE/"fit_audit.json")
    status=readj(HERE/"status.json")
    assert result["status"]==status["status"]=="complete"
    assert result["fit_counts"]==dict(inner=39,outer=13,total_started=52,total_completed=52)
    assert status["fits_started"]==status["fits_completed"]==52
    assert len(audit)==52 and [r["fit_number"] for r in audit]==list(range(1,53))
    assert sum(r["fit_kind"]=="inner" for r in audit)==39
    assert sum(r["fit_kind"]=="outer" for r in audit)==13
    assert sha(HERE/"protocol.json")==result["protocol_sha256"]
    assert sha(HERE/"scores.npz")==result["scores_sha256"]
    for rel,h in result["source_sha256"].items():
        assert sha(OUT/rel)==h,rel
    with np.load(HERE/"scores.npz",allow_pickle=False) as z:
        saved={k:z[k] for k in z.files}
    with np.load(R1/"dataset.npz",allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    for key in ("sample_ids","y","subjects","keys","t"):
        np.testing.assert_array_equal(saved[key],data[key])
    y,people=saved["y"],saved["subjects"]
    assert len(y)==248 and y.sum()==51
    manifest=readj(R1/"sample_manifest.json")
    targets=readj(HERE/"target_checks.json")["rows"]
    event_path=OUT/"camera_eeg_target_study_20261125_run01/s0_dev_rt_events.csv"
    with event_path.open(encoding="utf-8-sig",newline="") as f:
        events=list(csv.DictReader(f))
    independent=[]
    for i,row in enumerate(manifest):
        records=[(line,e) for line,e in enumerate(events,2) if e["key"]==row["key"]
                 and float(e["stim_s"])>=row["t"]+30 and float(e["resp_s"])<row["t"]+60
                 and float(e["local_rt"])>=.1]
        rt=[float(e["local_rt"]) for _,e in records]
        mean=sum(rt)/len(rt)
        nlap=sum(v>=.5 for v in rt)
        frac=nlap/len(rt)
        assert len(rt)==row["n_label_responses"]==int(saved["n_future_responses"][i])
        assert abs(mean-row["mean_future_rt_s"])<1e-12
        assert int(mean>=.450)==int(y[i])
        assert frac==saved["target_lapse_fraction"][i]
        assert nlap==saved["n_future_lapses"][i]
        assert [line for line,_ in records]==targets[i]["selected_csv_lines"]
        assert targets[i]["sample_id"]==saved["sample_ids"][i]
        independent.append(frac)
    np.testing.assert_array_equal(saved["target_lapse_fraction"],independent)
    any_lapse=np.array(independent)>0
    np.testing.assert_array_equal(saved["any_lapse_label"],any_lapse)
    overlap=[[int(((y==a)&(any_lapse==b)).sum()) for b in (0,1)] for a in (0,1)]
    assert overlap==[[157,40],[1,50]]
    assert result["original_y_vs_any_lapse"]["matrix"]==overlap
    assert np.isfinite(saved["outer_score"]).all()
    folds=protocol["folds"]
    np.testing.assert_array_equal(saved["fold_ids"],[f["outer_fold"] for f in folds])
    np.testing.assert_array_equal(saved["heldout_subjects"],[f["heldout_subject"] for f in folds])
    comparisons=[]
    for i,f in enumerate(folds):
        held=f["heldout_subject"]
        test,dev=people==held,people!=held
        np.testing.assert_array_equal(np.isfinite(saved["inner_score"][i]),dev)
        assert (saved["outer_fold"][test]==f["outer_fold"]).all()
        assert (saved["inner_fold"][i,test]==-1).all()
        coverage=np.zeros(len(y),int)
        for inner in f["inner_val_folds"]:
            val=np.isin(people,inner["inner_val_subjects"])
            train=np.isin(people,inner["inner_train_subjects"])
            assert not np.any(val&train) and not np.any(test&(val|train))
            np.testing.assert_array_equal(val|train,dev)
            assert (saved["inner_fold"][i,val]==inner["inner_fold"]).all()
            coverage+=val
        np.testing.assert_array_equal(coverage,dev.astype(int))
        for policy in ("ba","recall_near_ba"):
            p=replay(y[dev],saved["inner_score"][i,dev],people[dev],policy)
            assert p["threshold"]==saved[f"{policy}_inner_threshold"][i]
            np.testing.assert_array_equal(saved[f"{policy}_threshold"][test],np.full(test.sum(),p["threshold"]))
            recorded=result["evaluations"][policy]["folds"][i]["inner_point"]
            for key in ("threshold","person_recall","person_fpr","person_ba","best_ba"):
                np.testing.assert_allclose(p[key],recorded[key],rtol=0,atol=1e-12)
            assert (saved[f"{policy}_inner_prediction"][i,test]==-1).all()
            np.testing.assert_array_equal(saved[f"{policy}_inner_prediction"][i,dev],saved["inner_score"][i,dev]>=p["threshold"])
            np.testing.assert_array_equal(saved[f"{policy}_prediction"][test],saved["outer_score"][test]>=p["threshold"])
            changed=y.copy();changed[test]=1-changed[test]
            assert replay(changed[dev],saved["inner_score"][i,dev],people[dev],policy)==p
            comparisons.append(dict(fold=int(f["outer_fold"]),heldout=int(held),policy=policy,**p))
    reg_audit=readj(ROOT/"regression/results.json")["fit_metadata"]
    reg_map={}
    for f in reg_audit:
        reg_map[(f["outer_fold"],"outer",None)]=f["outer_fit"]
        for row in f["inner_fits"]:
            reg_map[(f["outer_fold"],"inner",row["inner_fold"])]=row
    for row in audit:
        ref=reg_map[(row["outer_fold"],row["fit_kind"],row["inner_fold"])]
        assert set(row["train_subjects"]).isdisjoint(row["evaluation_subjects"])
        assert row["heldout_subject"] not in row["train_subjects"]
        for k in ("train_subjects","evaluation_subjects","train_n","evaluation_n","person_class_weight_sums"):
            assert row[k]==ref[k],k
        for k in ("train_medians","scaler_mean","scaler_scale","train_weight_sum"):
            np.testing.assert_allclose(row[k],ref[k],rtol=0,atol=1e-12)
    independent_metrics={}
    for policy in ("ba","recall_near_ba"):
        m=metrics(y,saved[f"{policy}_prediction"],people)
        equal(m,result["evaluations"][policy]["metrics"])
        independent_metrics[policy]=m
    for arm,sourcefile,prefix,scorekey in [
        ("F_MEAN",R2/"followup_scores.npz","F_MEAN_","F_MEAN_probability"),
        ("stage1_regression",ROOT/"regression/scores.npz","","outer_score")]:
        with np.load(sourcefile,allow_pickle=False) as z:
            for policy in ("ba","recall_near_ba"):
                key=arm+"_"+policy
                np.testing.assert_array_equal(saved[key+"_score"],z[scorekey])
                np.testing.assert_array_equal(saved[key+"_prediction"],z[prefix+policy+"_prediction"])
                np.testing.assert_array_equal(saved[key+"_threshold"],z[prefix+policy+"_threshold"])
    verification=dict(status="PASS",fits_performed_by_verifier=0,
        completed_model_fits_confirmed=52,independent_event_windows_checked=248,
        threshold_replays=26,preprocessing_and_weight_fit_comparisons=52,
        same_cohort_order_and_original_y=True,overlap_original_y_vs_any_lapse=overlap,
        independent_metrics=independent_metrics,threshold_details=comparisons,
        original_y_used_for_threshold_replay=True,
        only_reported_binary_endpoint="original mean future RT >=450ms",
        source_sha256=result["source_sha256"],scores_sha256=sha(HERE/"scores.npz"),
        verification_code_sha256=sha(Path(__file__)))
    (HERE/"verification.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pct=lambda x:f"{100*x:.3f}%".replace(".",",")
    lines=[
        "C_LAPSE_FRACTION — KẾT QUẢ CHẶNG 3",
        "Đã hoàn tất đúng 52 lượt học: 39 nhóm trong, 13 nhóm ngoài. Không quét tham số.",
        "Đích học là tỷ lệ phản ứng tương lai >=500 ms trong đúng các phản ứng đã dùng",
        "tạo nhãn cũ. Nhãn chọn ngưỡng và chấm giữ nguyên: RT trung bình >=450 ms.",
        "Điểm tỷ lệ không được trộn với xác suất phân loại. Không có phép ghép điểm mới.",
        "",
        "Đối chiếu sự kiện: cả 248 đoạn khớp số phản ứng và RT trung bình với manifest;",
        "mỗi đoạn 3–8 phản ứng. Đích tỷ lệ trải từ 0 đến 1; có 158 đoạn tỷ lệ bằng 0.",
        "",
        "Nhánh / chính sách | FN/51 | FP/197 | BA theo người | BA gộp đoạn",
    ]
    for policy in ("ba","recall_near_ba"):
        m=result["evaluations"][policy]["metrics"]
        lines.append(f"C_lapse_fraction / {policy} | {m['pooled']['fn']} | {m['pooled']['fp']} | {pct(m['person_ba'])} | {pct(m['pooled_ba'])}")
    for name in ("F_MEAN_ba","F_MEAN_recall_near_ba","stage1_regression_ba","stage1_regression_recall_near_ba"):
        m=result["comparators_without_refit"][name]
        lines.append(f"{name} | {m['pooled']['fn']} | {m['pooled']['fp']} | {pct(m['person_ba'])} | {pct(m['pooled_ba'])}")
    lines += [
        "",
        "FN là số đoạn dương bỏ sót; FP là số đoạn âm báo nhầm. BA là độ đúng cân bằng.",
        "BA theo người tính đều recall trên 11 người có dương và mức nhận đúng âm trên",
        "13 người có âm; BA gộp tính từ tổng đoạn. Hai cách có thể cho kết luận khác nhau.",
        "C_lapse_fraction/ba giảm một bỏ sót và năm báo nhầm so với F_MEAN/ba, nhưng BA",
        "theo người giảm từ 70,053% xuống 59,966%. Chưa đạt cả hai ưu tiên giảm bỏ sót",
        "và tăng BA theo người. So với hồi quy RT chặng 1/ba thì ba số đều tốt hơn.",
        "Chính sách recall_near_ba của nhánh mới vẫn bỏ sót 14 đoạn nhưng tăng báo nhầm",
        "lên 82; không có lợi hơn chính sách ba xét ba số tổng này.",
        "",
        "NHÃN GỐC VÀ CÓ ÍT NHẤT MỘT LAPSE KHÁC NHAU",
        "                         Không có RT>=500ms | Có ít nhất một RT>=500ms",
        "Nhãn gốc âm (197 đoạn)                  157 | 40",
        "Nhãn gốc dương (51 đoạn)                  1 | 50",
        "Có 90 đoạn chứa ít nhất một lapse, so với 51 đoạn dương của đích gốc.",
        "Đây chỉ là bảng giao nhau giữa nhãn; không chấm mô hình theo một nhãn thay thế.",
        "",
        "Đã kiểm độc lập lại 248 cửa sổ sự kiện, 26 ngưỡng từ điểm nhóm trong, thứ tự mẫu,",
        "và các chỉ số từng người. Cả 52 lượt có nhóm học, phép chuẩn hóa và trọng số",
        "khớp chặng hồi quy trước. Tất cả mã băm nguồn và dự đoán đối chứng khớp.",
        "",
        "Kết quả trên người phát triển đã dùng trước, không phải kiểm chứng ngoài.",
        "Tỷ lệ lapse trong đoạn 30 giây không được coi là bài PVT lâm sàng đã xác nhận.",
        "Các nhãn hiệu suất theo khoảng không cho biết mốc khởi phát buồn ngủ hoặc ngủ.",
        "Tệp policy/ của chặng 2 đã giữ nguyên. Không sửa regression/ hoặc timing/.",
        "",
        "Tra cứu: protocol.json, target_checks.json, histograms.json/png, scores.npz,",
        "results.json, fit_audit.json, verification.json; mã chạy run_lapse_fraction.py.",
    ]
    (HERE/"KET_QUA_LAPSE_FRACTION.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("VERIFY_PASS: 248 event windows, 26 thresholds, 52 matching preprocessing/weight records, zero fits")
    for policy,m in independent_metrics.items():
        print(policy,m["pooled"]["fn"],m["pooled"]["fp"],m["person_recall"],m["person_fpr"],m["person_ba"])

if __name__=="__main__":
    main()
