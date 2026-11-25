"""Build planning tables and a local frame-extraction demonstration; no network/generation."""
from pathlib import Path
import csv
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'plans/20261110_canh_bao_som'
RUN01 = ROOT / 'outputs/early_warning_01_20261110_run03'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Snapshot inputs actually used; never mutate the original plan or annotation output.
    sources = [OLD / name for name in (
        'prompts.json', 'GENERATION_QUEUE_240.csv', 'TASK_STATUS.csv',
        '01_NHAN_VA_MUC_TIEU.md', '02_CONG_CU_NHAN_XET_VA_DUYET.md',
        '03_DU_LIEU_THAT_VA_CHAT_LUONG.md', '04_SINH_VIDEO_VA_DUYET.md',
        '05_MAT_MIENG_DAU_CHAT_LUONG.md', '11_HOP_DONG_NHAN_VA_DANH_GIA.md')]
    sources += [RUN01 / name for name in ('KET_QUA.md', 'subject_split.json', 'summary.json')]
    before = {str(p): digest(p) for p in sources}
    old = json.loads((OLD / 'prompts.json').read_text(encoding='utf-8-sig'))
    first = {r['scenario_id']: r for r in old if r['variant_id'] == 'V01'}
    assert len(old) == 240 and len(first) == 40

    pilot = ['E01', 'E05', 'H03', 'H07', 'M02', 'M05']
    next_ids = {'E02', 'E03', 'E04', 'E06', 'E08', 'E09', 'H01', 'H02', 'Q01', 'Q03', 'Q09', 'Q10'}
    pairs = {
        'E01':'E05|E06', 'E02':'E05', 'E03':'E01|E07', 'E04':'E01|E02',
        'E05':'E01|E02', 'E06':'E01|E05', 'E07':'E03', 'E08':'E05', 'E09':'E01|E05', 'E10':'E01|E05',
        'M01':'M05', 'M02':'M05', 'M03':'M05', 'M04':'M05', 'M05':'M01|M02', 'M06':'M02_same_pose',
        'H01':'E01_same_pose', 'H02':'E01_same_pose', 'H03':'H07', 'H04':'E01', 'H05':'E01',
        'H06':'H07', 'H07':'H03', 'H08':'H06',
        'Q01':'E01|E05_visible_only', 'Q02':'M02|M05_visible_only', 'Q03':'E01|E05_same_glasses',
        'Q04':'E01|E05_same_glasses', 'Q05':'E01|E05_same_signal', 'Q06':'E01|E05_same_exposure',
        'Q07':'E01', 'Q08':'E01_static_source', 'Q09':'H01|H02', 'Q10':'E01|E05_same_scale',
        'C01':'M02|E05', 'C02':'M05|E05', 'C03':'H01|E02', 'C04':'E01|E07', 'C05':'E05', 'C06':'E05'}
    updates = {
        'Q03': ('Phản xạ kính dưới điều kiện IR đã quan sát', 'real_capture_first',
                'Kính và phản xạ phải có mẫu IR thật; không mặc định đốm lóa luôn xuất hiện hay che hết mắt.',
                'Use the verified glasses reference and reproduce only the observed reflection pattern. Keep ordinary open-eye behavior with brief natural blinks. Do not invent visibility behind reflected regions.'),
        'Q04': ('Kính làm giảm nhìn rõ mắt trên đúng camera NoIR', 'real_capture_first',
                'Kính tối ngoài ánh sáng thường không bảo đảm đục với NIR. Chỉ gán mất quan sát khi video thật cho thấy.',
                'Match the actual eye visibility through the referenced eyewear in this camera profile. Do not assume dark visible-light lenses are opaque in near-infrared. Keep natural small head motion.'),
        'Q05': ('Tín hiệu IR thấp hoặc thiếu chiếu sáng hữu ích', 'real_capture_first',
                'Thay phòng tối bằng tín hiệu ảnh đã đo. Phòng tối với đèn IR vẫn có thể cho mắt rõ.',
                'Match the low-signal appearance in the supplied camera reference without inventing hidden eyelid detail. Keep small natural movements. Do not simulate this by cinematic darkness.'),
        'Q06': ('Nguồn sáng gây lệch phơi sáng/giảm nhìn rõ', 'real_capture_first',
                'Chỉ dùng nếu nguồn camera đích có lỗi này; không suy từ ngược sáng RGB sang mọi NIR.',
                'Reproduce only the exposure imbalance shown in the supplied real reference. Keep framing fixed and ordinary natural blinking; preserve genuinely obscured regions instead of painting detail into them.'),
        'Q08': ('Rung ảnh giả lập có tham số', 'local_transform',
                'Dùng dịch/chuyển khung có tọa độ, không gọi AI mặc định. Ghi biên crop và sai khác với rung vật lý.',
                'LOCAL TRANSFORM ONLY: apply a documented spatial displacement to an approved source video, keep the original, and re-evaluate visibility. No generative prompt is submitted.'),
        'Q10': ('Mặt nhỏ/thiếu chi tiết ở ảnh đầu vào', 'local_transform',
                'Giảm kích thước có ghi phép biến đổi; không gọi đó là mô phỏng đầy đủ camera xa. Đo lại mắt sau crop.',
                'LOCAL TRANSFORM ONLY: create controlled scale/downsampling variants with the same transform for open and closed controls. Preserve provenance and recheck visibility at the actual model input.'),
        'H08': ('Diễn chuyển động đầu rũ rồi nâng lại', 'defer',
                'Giữ thử hình thái sau; không nhận là gật do buồn ngủ hoặc nhãn O2.', None),
        'C04': ('Chuỗi động tác diễn để kiểm công cụ', 'defer',
                'Không dùng làm đáp án cảnh báo sớm/O2/KSS; không nối các clip rời thành diễn biến thật.', None),
    }
    scenarios = []
    for sid, row in first.items():
        match = re.search(r'Action: (.*?)\n', row['prompt'])
        assert match, sid
        title, route, review, action = updates.get(sid, (row['title_vi'], 'generate_after_reference', row['review_note'], None))
        scenarios.append(dict(
            scenario_id=sid, original_scenario_id=sid, group=row['group'], title_vi=title,
            priority='P0_pilot' if sid in pilot else ('P3_defer' if route=='defer' else ('P1_next' if sid in next_ids else 'P2_as_needed')),
            route=route, counterpart= pairs[sid],
            change='revise' if sid in updates else 'keep_action_replace_camera_profile',
            action_prompt_en=action or match.group(1), review_rule_vi=review,
            camera_rule='drozy_nir_proxy_now; ov5647_noir_measured_after_real_capture',
            observed_label='', observer_O='', self_reported_KSS='', status='planned_not_generated'))
    extras = [
        ('I01', 'Vùng mặt/mi bị cháy sáng do điều kiện IR', 'real_capture_first', 'E01|E05_same_exposure',
         'Dựa vùng cháy thật; vùng không còn chi tiết giữ unknown. Không coi mọi mặt sáng là cháy.',
         'Match only the saturated regions actually visible in the approved camera reference. Preserve ordinary blinking and fixed framing; do not restore detail inside clipped highlights.'),
        ('I02', 'Bóng hoặc mặt tối một bên dưới nguồn IR', 'real_capture_first', 'H01|H02_same_light',
         'Chấm khả năng nhìn từng mắt độc lập. Tách mắt bị khuất do góc và thiếu sáng.',
         'Make a small ordinary head turn within the reference framing, retaining the measured asymmetric illumination and shadow pattern. Do not brighten the hidden side for visual appeal.'),
        ('I03', 'Chuyển mức phơi sáng/sắc ảnh khi điều kiện đổi', 'real_capture_first', 'E01_same_lighting_transition',
         'Chỉ khi có mẫu camera đích; tách sáng thay đổi và chuyển động mí, không gọi đổi sáng là chớp mắt.',
         'Match the approved camera exposure or color-balance transition reference while the person keeps the eyes naturally open except for ordinary brief blinks. Keep the camera mount fixed.'),
        ('I04', 'Mất/lặp khung và giật luồng video giả lập', 'local_transform', 'E01|E05_uncorrupted',
         'Tạo theo thời gian bằng mã, giữ gap mask; không biến nội suy thành ảnh đã quan sát hoặc suy thời gian nhắm qua đoạn mất.',
         'LOCAL TRANSFORM ONLY: simulate documented dropped or repeated frames with a missing-observation mask and original time mapping. Preserve the unmodified source and do not interpolate evidence.')]
    for sid, title, route, pair, review, action in extras:
        scenarios.append(dict(scenario_id=sid, original_scenario_id='', group='IR/chất lượng', title_vi=title,
            priority='P2_as_needed', route=route, counterpart=pair, change='add', action_prompt_en=action,
            review_rule_vi=review, camera_rule='drozy_nir_proxy_now; ov5647_noir_measured_after_real_capture',
            observed_label='', observer_O='', self_reported_KSS='', status='planned_not_generated'))
    write_csv('SCENARIOS_IR_V2.csv', scenarios)
    write_json('SCENARIOS_IR_V2.json', scenarios)
    md = ['# Danh sách tình huống đã rà lại', '',
          'P0: lô đầu; P1: lượt sau nếu thiếu; P2: theo lỗi thực; P3: hoãn. Không sinh toàn bộ bảng.', '',
          '`generate_after_reference`: sinh sau có tham chiếu hợp lệ; `real_capture_first`: cần mẫu thật để xác định hiện tượng; `local_transform`: biến đổi có kiểm soát bằng mã; `defer`: để sau.', '',
          '| Mã | Tình huống | Ưu tiên | Cách tạo | Quy tắc xem |', '|---|---|---|---|---|']
    for r in scenarios:
        md.append(f"| {r['scenario_id']} | {r['title_vi']} | {r['priority']} | {r['route']} | {r['review_rule_vi']} |")
    (HERE/'DANH_SACH_VIDEO.md').write_text('\n'.join(md)+'\n', encoding='utf-8')

    template = '''Create one continuous eight-second observation clip at natural speed. This is a controlled staged scene, not evidence of real sleepiness.
REFERENCE USE: {{reference_role_instructions}}
CAMERA APPEARANCE: {{camera_appearance_description}}
CHANNEL POLICY: {{measured_color_or_gray_policy}}
Keep the measured framing, face scale, background, viewpoint and illumination pattern. Do not add a car cabin if the reference is a laboratory. Do not change the face scale to make eye recognition easier.
ACTION: {{action}}
One steady mounted-camera view unless this scenario explicitly tests camera motion. No cuts, cinematic lighting, zoom, portrait blur, face beautification, slow motion, thermal heatmap or invented green night-vision tint. Preserve the source's actual color cast or grayscale as specified above. Do not invent sensor wavelength or create extra hidden eyelid detail. Maintain plausible consistent eyelids, eyes, mouth and hands.
Timing is a requested movement, not a ground-truth annotation; it will be measured from the actual output. No O0/O1/O2 score, KSS score or claim of physiological drowsiness. Audio is irrelevant to this visual task.
'''
    (HERE/'PROMPT_VIDEO_IR_TEMPLATE.txt').write_text(template, encoding='utf-8')
    prompts_dir = HERE/'prompts_pilot'
    prompts_dir.mkdir(exist_ok=True)
    byid = {r['scenario_id']:r for r in scenarios}
    queue=[]
    for rep in (1,2):
        for sid in ('E01','E05'):
            for method in ('text_only','image_reference'):
                queue.append(dict(request_id=f'A-{sid}-{method}-r{rep}', stage='A_compare_methods',
                    scenario_id=sid, method=method, reference_slot='REF_A', replicate=rep,
                    duration_s=8, resolution='720p', outputs_per_request=1,
                    estimated_flow_credits=24, estimated_api_output_usd=0.56,
                    prompt_file='PROMPT_VIDEO_IR_TEMPLATE.txt', status='blocked_profile_and_reference',
                    actual_reference_ids='', actual_model='', observed_label='', approved_for_training=False))
    for slot in ('REF_A','REF_B'):
        for sid in pilot:
            name=f'{sid}-{slot}.txt'
            (prompts_dir/name).write_text(template.replace('{{action}}',byid[sid]['action_prompt_en']), encoding='utf-8')
            queue.append(dict(request_id=f'B-{sid}-{slot}', stage='B_control_pairs', scenario_id=sid,
                method='winner_of_A', reference_slot=slot, replicate=1, duration_s=8,
                resolution='720p', outputs_per_request=1, estimated_flow_credits=24,
                estimated_api_output_usd=0.56, prompt_file=f'prompts_pilot/{name}',
                status='blocked_A_decision_and_reference', actual_reference_ids='', actual_model='',
                observed_label='', approved_for_training=False))
    write_csv('QUEUE_PILOT_20.csv',queue)
    write_json('CAMERA_PROFILE_TEMPLATE.json', dict(
        target_sensor='OV5647', target_noir_user_reported=True, target_recording_available=False,
        module_vendor=None, lens=None, board=None, ir_led_wavelength_nm=None,
        illumination_mode=None, ir_pass_filter=None, exposure_us=None, gain=None, awb=None,
        source_resolution=None, source_fps=None, source_time_map=None, crop_contract_version=None,
        appearance_mode='drozy_nir_proxy', channel_policy='preserve_source',
        target_camera_matched=False, reference_ids=[], source_groups=[], upload_permission='unknown',
        note='Template only. Capture from OV5647 NoIR before marking target_camera_matched.'))

    # Two subjects used as training-side candidates in both documented exploratory splits.
    # Demo is NOT a source approval or a choice of final references.
    import av
    import numpy as np
    from PIL import Image, ImageDraw
    demo=HERE/'reference_demo'
    demo.mkdir(exist_ok=True)
    records=[]
    for sid,key in [('S03','2-1'),('S06','6-1')]:
        map_path=RUN01/f'source_snapshot/A/dataset/{sid}.json'
        tm=json.loads(map_path.read_text(encoding='utf-8'))
        chosen=[min(tm['frames'], key=lambda x:abs(x['source_seconds']-sec)) for sec in (105.5,106.5)]
        targets={r['decoded_id']:r for r in chosen}
        source=ROOT/f'data/DROZY/videos_i8/{key}.mp4'
        source_hash=digest(source)
        before[str(source)]=source_hash
        before[str(map_path)]=digest(map_path)
        with av.open(str(source)) as container:
            stream=container.streams.video[0]
            for i, frame in enumerate(container.decode(stream)):
                if i in targets:
                    m=targets[i]
                    assert frame.pts is not None and not frame.is_corrupt
                    assert abs(float(frame.pts*frame.time_base)-m['original_pts'])<1e-6
                    im=frame.to_image()
                    name=f'{sid}_frame{i:05d}.png'
                    im.save(demo/name)
                    a=np.asarray(im.convert('L'))
                    records.append(dict(source_path=str(source),source_sha256=source_hash,
                        subject_id=int(key.split('-')[0]),session_id=sid, source_key=key,
                        source_family_id=f'drozy-person-{key.split("-")[0]}',
                        time_map_path=str(map_path),time_map_sha256=digest(map_path),
                        decoded_frame_index=i,pts_ticks=frame.pts,time_base=str(frame.time_base),
                        presentation_seconds=float(frame.pts*frame.time_base),source_seconds=m['source_seconds'],
                        time_map_version=tm['time_map_version'],width=im.width,height=im.height,
                        file=f'reference_demo/{name}',png_sha256=digest(demo/name),
                        pixel_hash=hashlib.sha256(np.asarray(im).tobytes()).hexdigest(),
                        full_frame_luminance_p05=float(np.percentile(a,5)),
                        full_frame_luminance_p50=float(np.percentile(a,50)),
                        full_frame_luminance_p95=float(np.percentile(a,95)),
                        purpose='local_extraction_demo_not_generation_reference',upload_permission='unknown',
                        observed_eye_state=None,human_approved_reference=False,target_camera_matched=False))
                if i>=max(targets):
                    break
        assert digest(source)==source_hash
    write_json('reference_demo/manifest.json',records)
    # Display sheet is separate from untouched extracted frames.
    sheet=Image.new('RGB',(1024,900),'#151922')
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(records):
        x=(i%2)*512;y=(i//2)*450
        raw=Image.open(HERE/r['file'])
        assert raw.size==(512,424)
        assert hashlib.sha256(np.asarray(raw).tobytes()).hexdigest()==r['pixel_hash']
        sheet.paste(raw,(x,y+24))
        draw.text((x+8,y+5), f"{r['session_id']} frame {r['decoded_frame_index']} | source {r['source_seconds']:.3f}s", fill='white')
    sheet.save(demo/'CONTACT_LOCAL_ONLY.png')
    (demo/'README.md').write_text(
        '# Ảnh trích minh họa cục bộ\n\nBốn khung nguyên kích thước 512×424 từ hai phiên DROZY. '
        'Không chỉnh sáng, không tăng nét, không gán nhãn mắt. CONTACT_LOCAL_ONLY.png là bảng xem riêng, không dùng làm ảnh đầu vào sinh. '
        'manifest.json giữ thời gian nguồn và thời gian MP4; đã đối chiếu bản đồ thời gian. '
        'Các frame này chưa được duyệt làm tham chiếu, chưa xác minh quyền upload và chưa gửi ra ngoài. '
        'Đây không phải video/ảnh từ OV5647 NoIR. Khi chọn lượt chia khác, phải kiểm lại nhóm người.\n',encoding='utf-8')

    assert len(scenarios)==44 and len({r['scenario_id'] for r in scenarios})==44
    assert set(first)<=set(byid)
    assert len(queue)==20 and sum(r['stage']=='A_compare_methods' for r in queue)==8
    assert sum(r['stage']=='B_control_pairs' for r in queue)==12
    assert len(records)==4
    assert all(not r['observed_label'] and not r['observer_O'] and not r['self_reported_KSS'] for r in scenarios)
    for r in queue:
        assert (HERE/r['prompt_file']).is_file()
        assert not r['approved_for_training']
    unchanged=all(digest(p)==h for p,h in before.items())
    assert unchanged
    write_json('source_snapshot.json',before)
    write_json('verification.json',dict(
        status='planning_artifacts_and_local_extraction_verified',scenario_count=44,old_scenarios_preserved=40,
        added_scenarios=4,stage_A_requests=8,stage_B_requests=12,reference_demo_frames=4,
        source_hashes_unchanged=unchanged,frame_pts_match_verified_maps=True,
        extracted_png_pixels_match_decode=True,empty_observation_labels=True,
        flow_estimate_credits_20=20*24,api_output_estimate_usd_20=round(20*.56,2),
        generated_new_videos=0,uploaded_real_assets=0,paid_api_calls=0,
        target_camera='OV5647 NoIR',target_camera_footage_available=False,
        generation_tool_implemented=False,provider_adapters_live_tested=False,
        limitation='Structural validation and four-frame local extraction only; no generated video quality or training effectiveness claim.'))
    print(json.dumps({'scenarios':44,'requests':20,'demo_frames':4,'sources_unchanged':unchanged},ensure_ascii=False))


if __name__=='__main__':
    main()
