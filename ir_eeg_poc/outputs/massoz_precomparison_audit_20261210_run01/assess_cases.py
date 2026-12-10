from audit_ab import *
import csv
observations=read(OUT/'B_image_observations.json')
raw=read(OUT/'B_raw_case_results.json')
frames=list(csv.DictReader((OUT/'B_frames.csv').open(encoding='utf-8-sig')))
notes={x['sample_id']:x['observation'] for x in observations['cases']}
results=[]
for c in raw:
 sid=c['sample_id']
 questionable=sid in ('F30_5-1_t480','F30_6-2_t480','F30_9-3_t540','F30_10-1_t360')
 delta=c['future_stim_max_abs_error_ms']
 tags=[]
 if delta>30:tags.append('bat_nhat_moc_kich_thich_co_bang_chung')
 if c['sensitive']:tags.append('nhan_nhay_nhung_tinh_dung_theo_quy_tac')
 if c['confusion'] in ('FP','FN'):tags.append('du_bao_sai_chua_xac_dinh_nguyen_nhan')
 if questionable:tags.append('trang_thai_mi_o_anh_diem_cao_chua_du_bang_chung')
 if not tags:tags.append('chua_phat_hien_sai_khop_trong_pham_vi_kiem')
 ps=[float(x['p_pair']) for x in frames if x['sample_id']==sid]
 results.append(dict(sample_id=sid,confusion=c['confusion'],tags=tags,observation=notes[sid],p_pair_selected=ps,reader_assessment='Cần người xem chuỗi ảnh xác nhận trạng thái mí; chưa coi điểm cao là lỗi chắc chắn.' if questionable else 'Không thấy sai lệch rõ giữa vùng mắt và chiều tăng điểm trong ba ảnh đã chọn; không đánh giá toàn cửa sổ.',label_assessment='Khớp tệp phản ứng gốc và quy tắc; không xác nhận mọi mốc kích thích là đúng về vật lý.',reviewer_type='machine',human_confirmed=False))
dump('B_case_assessments.json',results)
dump('B_visual_review.json',dict(status='completed_limited_machine_review',cases=16,frames=48,reviewer_type='machine',human_confirmed=False,not_independent=True,plots_viewed=['media/PVT_trigger_discrepancies.png'],prior_pack_viewed=str(BASE) if False else 'camera_eeg_target_study_20261125_run01/s2_eye_audit/human_review_pack/S2C07_8-3_crops.jpg',source_timestamp_mapping='original per-frame table; never frame/fps',limitation='No continuous video review, no blink duration labels, no model adjustment.'))
c=read(OUT/'C_manifests.json')
for plan in c:
 plan['usable_as_fully_matched_control']=False
 plan['status']='not_executed_training_required_and_full_matching_not_feasible'
 plan['candidate_limit']='Only a weaker count-matched candidate where feasible; no causal claim and no authorization to fit.'
dump('C_manifests.json',c)
a=read(OUT/'B_raw_verification.json');a['visual_review_pending']=False;a['visual_review_scope']='48 sparse frames plus 3 PVT waveforms and one existing diagnostic sheet';dump('B_raw_verification.json',a)
print('Machine-only assessments saved; labels unchanged.')
print('Max camera edge difference',max(abs(float(x['cam_sync_delta_ms'])) for x in frames))
print('Coverage range',min(x['eye_coverage'] for x in raw),max(x['eye_coverage'] for x in raw))
