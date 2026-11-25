"""Collect provenance and a narrow missing-label queue without changing labels."""
import argparse
from pathlib import Path
from .prepare_eye_learning_20261116 import ROOT, read, write, table, sha


def collect(out):
    old=ROOT/'outputs/eye_closeout_20261115_run01'
    segments={x['id']:x for x in read(old/'segments.json')}
    tasks={
      'E02':('pair_state_visibility_occlusion_boundary_uncertainty','Sự kiện nhắm đã được chấp nhận; cần phân biệt tay che và mắt còn nhìn được, giữ bên mắt chưa biết.'),
      'N11':('pair_state_visibility_glasses_pose','Nhận xét không chớp/tỉnh và nhãn O0 không thay nhãn mở từng khung; cần chấm trực tiếp vùng mắt với kính/góc.'),
      'OPEN14':('continuous_negative_visibility_and_calibration_startup','Giữ nhãn mở đúng khung đã có; chỉ bổ sung phần lân cận và mức nhìn rõ. Những giây đầu chưa đủ hiệu chỉnh EAR.'),
      'CLOSE08':('closed_event_bounds_visibility','Giữ ảnh nhắm khó đúng khung đã có; bổ sung diễn biến quanh khung và mốc bất định đầu/cuối.'),
      'E03':('pair_state_visibility_boundary_uncertainty','Giữ sự kiện người 9 đã xác nhận; kiểm phần đầu bộ đọc có thể bắt muộn, không nâng giao thời gian thành độ đúng sự kiện.'),
      'S_TURN':('observed_pair_state_visibility_by_time','Nguồn sinh có quan hệ tham chiếu người 2/4/6; chỉ chấm nội dung thực thấy, không lấy nhãn từ câu lệnh sinh. Không có điểm mí tự động tương ứng.')}
    queue=[]
    for i,(sid,(need,why)) in enumerate(tasks.items(),1):
        s=segments[sid]
        queue.append(dict(priority=i,segment_id=sid,source_id=s['source_id'],start_s=s['start'],end_s=s['end'],
            existing_event_id=s.get('event_id'),needs=need,reason=why,
            label_scope='pair state only unless reviewer explicitly labels each eye',
            boundary_uncertainty='not_supplied_do_not_impute_zero',
            existing_labels_preserved=True,status='needs_only_missing_confirmation',new_human_labels=0))
    write(out/'next_review_queue.json',queue);table(out/'next_review_queue.csv',queue)
    manifest=read(old/'model_manifest.json')
    exposure=dict(current_O_learning=dict(source='DROZY supplied automatic 68 points, fixed historical E30 crop',
       people=[2,4,6,7,9,11],grouping='one entire person held out; all sessions and overlapping histories follow that person',
       learned_image_encoder='new from scratch in each fold, 3-class head; no frozen eye-state reader used as O input',
       synthetic_training=False,head_mouth_EEG_input=False,
       upstream_point_estimator_training_people='unknown; not an independent full-pipeline validation',
       crop_rule_historical_development_people=[1,4,5,6,9,12,13],
       person1_media_points_or_pixels_opened_this_run=False),
       eye_state_reader_comparison=dict(models=manifest,threshold=.5,
           original_fold0_labelled_eval_people=[3,8,10,14],person11_labelled_eval_people=[11],
           separate_models_never_sum_as_one=True,already_inspected_development_only=True),
       synthetic=dict(source_people=[2,4,6],source_groups=['drozy-person-2','drozy-person-4','drozy-person-6'],
           used_only_for_existing_reader_provenance_and_S_TURN_diagnostics=True,
           no_observer_O_or_self_reported_KSS_labels=True),
       label_layers=['frame pair state','per-eye original review with source crop scope',
          'accepted side-unknown event','visibility/quality scoped to reviewed crop',
          'observer O per5s','self-report KSS per session','machine observations','event inherited frames'],
       corrected_old_narrative=dict(file=str(old/'KET_LUAN.md'),
          field='intersection of manual coordinates and exact frame state',correct=dict(total=5,open=3,closed=2),
          old_narrative=dict(open=4,closed=1),authoritative_source=str(old/'eyelid_label_intersection.json'),
          original_unchanged=True))
    write(out/'source_exposure_audit.json',exposure)
    write(out/'handoff_constraints.json',dict(no_new_HTML=True,new_video_generated=False,
       paid_service_used=False,data_uploaded=False,original_labels_modified=False,
       reserved_person1_opened=False,independent_final_test=False,early_warning_trained=False,
       KSS_comparison_run=False,KSS_reason='current-O comparison structurally feasible and performed; no need to replace O with KSS',
       completion_scope='five locked exploratory current-O configurations plus causal EAR and existing eye-reader checks'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'outputs/eye_learning_20261116_run01')
    collect(p.parse_args().out)
