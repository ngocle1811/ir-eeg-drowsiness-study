"""Quy tắc dùng chung cho UI, CLI và worker. Không đọc kho chấm đang làm việc."""
import csv
import difflib
import io
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from . import media
from .storage import Store, Invalid, Conflict, require, now, ident, digest, sha, read, write, canonical, TZ

PROJECT = Path(__file__).resolve().parents[2]
PLAN = PROJECT / 'plans/20261110_tool_sinh_video_ir_v2'
VERIFIED = PROJECT / 'outputs/early_warning_01_20261110_run03'
MODEL = 'gemini-omni-1.2-flash'
ACTIVE = {'submitting', 'submitted_or_unknown', 'running'}
ACCEPTED = {'accepted_by_human', 'partial_accept'}
TASKS = {'eyes', 'mouth', 'head', 'quality'}


def csv_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_out(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ['id']
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: canonical(v) if isinstance(v, (dict,list)) else v for k,v in r.items()})


class Workbench:
    def __init__(self, run):
        self.store = Store(run)
        self.root = self.store.root
        self.config_path = self.root / 'config.json'
        require(self.config_path.is_file(), 'Chưa khởi tạo lượt. Chạy lệnh init trước.')
        self.config = read(self.config_path)
        self.scenarios = {s['scenario_id']: s for s in self.store.all('scenario')}

    @classmethod
    def initialize(cls, run=None):
        if run is None:
            run = PROJECT / 'outputs' / ('synthetic_workbench_' + datetime.now(TZ).strftime('%Y%m%d_%H%M%S') + '_' + ident('run'))
        root = Path(run).resolve()
        require(not root.exists(), 'Lượt này đã tồn tại. Mở lại bằng serve; init cần thư mục mới.')
        s = Store(root)
        cfg = read(Path(__file__).with_name('sample_config.json'))
        cfg.update(run_id=root.name, created_at=now(), allowed_roots=[str(PROJECT / 'data/DROZY/videos_i8'), str(PLAN / 'reference_demo')])
        write(root / 'config.json', cfg)
        write(root / 'source_snapshot.json', {str(p.relative_to(PROJECT)): sha(p) for p in [PLAN/'SCENARIOS_IR_V2.json', PLAN/'QUEUE_PILOT_20.csv', PLAN/'PROMPT_VIDEO_IR_TEMPLATE.txt', VERIFIED/'verification.json', PROJECT/'plans/20261110_canh_bao_som/TASK_STATUS.csv']})
        seeds=[]
        def seed(kind,body,expected): seeds.append((kind,body,expected))
        current = {x['scenario_id']:x for x in read(PLAN/'SCENARIOS_IR_V2.json')}
        for scenario in current.values():
            seed('scenario', dict(scenario, id=scenario['scenario_id']), 0)
        for old in csv_rows(PROJECT/'plans/20261110_canh_bao_som/GENERATION_QUEUE_240.csv'):
            x = current.get(old['scenario_id'])
            route = x['route'] if x else 'defer'
            decision = 'local_transform' if 'transform' in route else ('defer' if 'defer' in route else ('keep' if x and x['change'].startswith('keep') else 'revise'))
            seed('legacy_decision', dict(id=old['request_id'], scenario_id=old['scenario_id'], decision=decision,
                                         original_prompt_hash=digest(old['prompt']), reason=x['change'] if x else 'not_in_v2'), 0)
        for row in csv_rows(PLAN/'QUEUE_PILOT_20.csv'):
            row.update(id=row['request_id'], duration_s=int(row['duration_s']), outputs_per_request=int(row['outputs_per_request']),
                       replicate=int(row['replicate']), status='draft', provider='manual_import', model=MODEL,
                       reference_ids=[], profile_id=None, prompt='', prompt_version=0, prompt_history=[],
                       source_groups=[], subject_ids=[], batch_id='pilot20', blockers=['Chưa chọn hồ sơ và nhóm tham chiếu.'])
            row['original_method']=row['method']
            seed('task', row, 0)
        seed('batch', dict(id='pilot20', credits_limit=0, usd_limit=0, authorized=False, state='paused',
                            max_attempts=2, browser_concurrency=1, winner_of_A=None, decision_reason=None), 0)
        seed('hardware', dict(id='OV5647', sensor_model='OV5647', ir_cut_filter='absent_user_reported',
                              target_recording_available=False, module_vendor='unknown', lens='unknown', distance='unknown',
                              illumination='unknown', ir_pass_filter='unknown', exposure='unknown', gain='unknown', awb='unknown',
                              codec='unknown', fps='unknown', crop='unknown', board='unknown'), 0)
        with s.connect(True) as db:
            for kind,body,expected in seeds: s.put(kind,body,expected,db)
        return cls(root)

    def allowed(self, path):
        p = Path(path).resolve()
        roots = [self.root] + [Path(x).resolve() for x in self.config['allowed_roots']]
        require(any(p.is_relative_to(r) for r in roots), 'Đường dẫn chưa được cấu hình cho phép. Thêm đúng thư mục nguồn trước.')
        require(p.is_file(), 'Tệp không tồn tại.')
        return p

    def add_root(self, path):
        p = Path(path).resolve()
        require(p.is_dir() and p != Path(p.anchor), 'Chọn thư mục cụ thể, không chọn cả ổ đĩa.')
        if str(p) not in self.config['allowed_roots']:
            self.config['allowed_roots'].append(str(p))
            write(self.config_path, self.config)
        return str(p)

    def add_source(self, x):
        p = self.allowed(x['path'])
        for field in ['subject_id','session_id','source_family_id','source_type','purpose','split']:
            require(str(x.get(field, '')).strip(), f'Thiếu {field}.')
        require(x['source_type'] in {'drozy_reference','target_camera','local_fixture','other_real'}, 'Loại nguồn không hợp lệ.')
        require(x['split'] in {'train','development','held_out','final_test','unknown'}, 'Nhóm chia không hợp lệ.')
        require(x.get('upload_permission','unknown') in {'unknown','denied','approved'}, 'Quyền upload không hợp lệ.')
        if x.get('upload_permission') == 'approved':
            require(x.get('permission_evidence'), 'Quyền tải lên cần bằng chứng nguồn.')
        mapping_path = x.get('time_map_path')
        mapping = None
        if x['source_type'] == 'drozy_reference':
            check = next((r for r in csv_rows(VERIFIED/'source_time_checks.csv') if Path(r['source_file']).resolve() == p), None)
            require(check is not None and sha(p) == check['source_sha256'], 'DROZY phải khớp nguồn đã xác minh ở nhiệm vụ 01.')
            mapping_path = str(VERIFIED / ('source_snapshot/A/dataset/' + check['session_id'] + '.json'))
            require(sha(mapping_path) == check['map_sha256'], 'Bản đồ DROZY đã thay đổi.')
            mapping = read(mapping_path)
            require(str(x['subject_id']) == check['subject_id'] and x['session_id'] == check['session_id'], 'Sai người/phiên so với nguồn đã xác minh.')
        elif mapping_path:
            mapping_path = str(self.allowed(mapping_path))
            mapping = read(mapping_path)
        source_hash = sha(p)
        existing = next((r for r in self.store.all('source') if r['sha256'] == source_hash), None)
        require(existing is None, 'Nguồn này đã được nhập; dùng bản ghi cũ để giữ quan hệ nguồn.')
        x = {k:x[k] for k in ['subject_id','session_id','source_family_id','source_type','purpose','split','upload_permission','permission_evidence'] if k in x}
        x.update(id=ident('src'), path=str(p), sha256=source_hash, time_map_path=mapping_path,
                 time_map_sha256=sha(mapping_path) if mapping else None,
                 appearance_mode='ov5647_noir_measured' if x['source_type']=='target_camera' else 'drozy_nir_proxy',
                 channel_policy='preserve_source', source_groups=[x['source_family_id']],
                 sensor_model='OV5647' if x['source_type']=='target_camera' else ('Kinect_DROZY' if x['source_type']=='drozy_reference' else 'unknown'))
        result=self.store.put('source', x, 0)
        if x['source_type']=='target_camera':
            h=self.store.get('hardware','OV5647');h['target_recording_available']=True
            self.store.put('hardware',h,h['version'])
        return result

    def import_catalog(self,path):
        rows=csv_rows(self.allowed(path))
        require(len(rows)<=500,'Mỗi danh mục tối đa 500 nguồn; không quét ổ đĩa.')
        results=[]
        for i,row in enumerate(rows,2):
            try: results.append(dict(row=i,source=self.add_source(row),status='imported'))
            except Invalid as e:results.append(dict(row=i,status='blocked',reason=str(e)))
        return results

    def import_demo_sources(self):
        results = []
        for item in read(PLAN/'reference_demo/manifest.json'):
            if any(r['path']==item['source_path'] for r in self.store.all('source')):
                continue
            results.append(self.add_source(dict(path=item['source_path'], subject_id=str(item['subject_id']), session_id=item['session_id'],
                                                source_family_id=item['source_family_id'], source_type='drozy_reference', purpose='local_demo_only',
                                                split='development', upload_permission='unknown', permission_evidence='not_supplied')))
        return results

    def source_mapping(self, source):
        self.allowed(source['path'])
        require(sha(source['path']) == source['sha256'], 'Tệp nguồn đã đổi; không dùng thông tin truy nguồn cũ.')
        if source.get('time_map_path'):
            require(sha(source['time_map_path']) == source['time_map_sha256'], 'Bản đồ thời gian đã đổi.')
            return read(source['time_map_path'])
        return None

    def save_reference(self, source, image, entry, role='scene_style'):
        rid = ident('ref')
        path = self.root / 'references' / (rid+'.png')
        path.parent.mkdir(exist_ok=True)
        image.save(path)
        record = dict(id=rid, source_id=source['id'], source_path=source['path'], source_sha256=source['sha256'],
                      path=str(path), png_sha256=sha(path), pixel_hash=__import__('hashlib').sha256(image.tobytes()).hexdigest(),
                      subject_ids=[str(source['subject_id'])], source_groups=source['source_groups'], split=source['split'],
                      reference_role=role, human_approved=False, approved_by=None, first_frame_confirmed=False,
                      upload_permission=source.get('upload_permission','unknown'), permission_evidence=source.get('permission_evidence'),
                      channel_policy=source['channel_policy'], appearance_mode=source['appearance_mode'],
                      measurement=media.image_metrics(image), **entry)
        return self.store.put('reference', record, 0)

    def extract(self, source_id, index, role='scene_style'):
        require(role in {'scene_style','identity','motion','first_frame'}, 'Sai vai trò tham chiếu.')
        s = self.store.get('source', source_id)
        image, entry = media.frame_at(s['path'], int(index), self.source_mapping(s))
        return self.save_reference(s, image, entry, role)

    def image_reference(self,source_id,role='scene_style'):
        from PIL import Image
        require(role in {'scene_style','identity','motion','first_frame'},'Sai vai trò ảnh.')
        s=self.store.get('source',source_id)
        require(sha(self.allowed(s['path']))==s['sha256'],'Nguồn đã đổi.')
        with Image.open(s['path']) as image:
            return self.save_reference(s,image.convert('RGB'),dict(decoded_frame_index=None,pts_ticks=None,time_base=None,
                  presentation_seconds=None,source_seconds=None,time_map_version=None,image_source=True),role)

    def candidates(self, source_id, start=0, end=10, step=1, limit=12):
        s = self.store.get('source', source_id)
        return [self.save_reference(s, im, entry) for im,entry in media.sparse_candidates(s['path'], self.source_mapping(s), float(start),float(end),float(step),int(limit))]

    def approve_reference(self, id, version, reviewer_id, role, first_frame_confirmed=False):
        r = self.store.get('reference', id)
        require(role in {'scene_style','identity','motion','first_frame'} and reviewer_id.strip(), 'Cần vai trò và tên người duyệt.')
        require(role!='first_frame' or first_frame_confirmed, 'Khung đầu cần xác nhận ảnh rõ và tư thế bắt đầu phù hợp.')
        require(sha(r['path'])==r['png_sha256'], 'Ảnh đã đổi.')
        r.update(reference_role=role, human_approved=True, approved_by=reviewer_id, first_frame_confirmed=bool(first_frame_confirmed))
        return self.store.put('reference', r, int(version))

    def reference_permission(self,x):
        """Quyền cho đúng PNG đang duyệt; không mở quyền cho video/ảnh khác."""
        r=self.store.get('reference',x['id'])
        require(x.get('reviewer_id','').strip() and x.get('permission_evidence','').strip(),'Cần người xác nhận và nguồn quyền dùng ảnh.')
        require(x.get('upload_permission') in {'approved','denied','unknown'},'Sai quyền tải ảnh.')
        require(sha(r['path'])==r['png_sha256'],'Ảnh đã đổi trước khi xác nhận quyền.')
        r.update(upload_permission=x['upload_permission'],permission_evidence=x['permission_evidence'],
            permission_scope=dict(type='reference_png',sha256=r['png_sha256'],reviewer_id=x['reviewer_id'],at=now()))
        return self.store.put('reference',r,int(x['version']))

    def reference_ready(self,r):
        if r.get('human_approved'):return True
        selection=r.get('generation_selection',{})
        return (r['reference_role']=='scene_style' and selection.get('approved') is True
            and selection.get('reviewer_type')=='codex_assisted'
            and selection.get('sha256')==r['png_sha256'] and bool(selection.get('evidence')))

    def select_scene_reference(self,x):
        """Chọn mẫu cảnh bằng trợ lý sau khi có quyền dùng; không giả người duyệt."""
        r=self.store.get('reference',x['id'])
        require(r['reference_role']=='scene_style','Chỉ chọn tự động mẫu bố cục/ánh sáng. Khung đầu vẫn cần người xác nhận.')
        require(r['upload_permission']=='approved' and r.get('permission_evidence'),'Cần quyền người dùng trước khi chọn mẫu cảnh cho Flow.')
        require(x.get('reviewer_id') and x.get('evidence'),'Cần quan sát cụ thể trên ảnh, không chỉ dựa vào quyền tải.')
        self.check_sources([r['source_id']])
        require(sha(r['path'])==r['png_sha256'],'Ảnh đã đổi trước khi chọn.')
        r['generation_selection']=dict(approved=True,reviewer_type='codex_assisted',reviewer_id=x['reviewer_id'],
            evidence=x['evidence'],sha256=r['png_sha256'],at=now(),scope='scene_style_generation_only',human_reviewed=False)
        return self.store.put('reference',r,int(x['version']))

    def profile(self, x):
        refs = [self.store.get('reference', id) for id in x.get('reference_ids',[])]
        require(refs, 'Hồ sơ cần ít nhất một ảnh đo từ nguồn được phép.')
        self.check_sources([r['source_id'] for r in refs])
        appearance = x.get('appearance_mode','drozy_nir_proxy')
        require(appearance in {'drozy_nir_proxy','ov5647_noir_measured'}, 'Sai kiểu hình ảnh.')
        require(x.get('channel_policy','preserve_source') in {'preserve_source','pipeline_grayscale'}, 'Sai chính sách kênh màu.')
        sources = [self.store.get('source',r['source_id']) for r in refs]
        if appearance=='ov5647_noir_measured' or x.get('target_camera_matched'):
            require(all(s['source_type']=='target_camera' for s in sources), 'Chưa có video OV5647 thật cho hồ sơ này.')
        boxes = x.get('boxes') or None
        measurements = []
        from PIL import Image
        for r in refs:
            require(sha(r['path'])==r['png_sha256'], 'Ảnh hồ sơ đã đổi.')
            with Image.open(r['path']) as im:
                measurements.append(media.image_metrics(im,boxes))
        record = dict(id=ident('profile'), name=x.get('name','Hồ sơ tham khảo'), reference_ids=[r['id'] for r in refs],
                      source_ids=sorted({r['source_id'] for r in refs}), source_groups=sorted({g for r in refs for g in r['source_groups']}),
                      subject_ids=sorted({p for r in refs for p in r['subject_ids']}), appearance_mode=appearance,
                      channel_policy=x.get('channel_policy','preserve_source'), target_camera_matched=appearance=='ov5647_noir_measured',
                      description=x.get('description','Measured source framing; dark background; no invented physical camera properties.'),
                      measurements=measurements, crop_contract=x.get('crop_contract') or {'version':None,'verified':False},
                      hardware=self.store.get('hardware','OV5647'), measurement_method='pixel_regions_v1_manual_boxes_or_unknown')
        return self.store.put('profile', record, 0)

    def check_sources(self, source_ids):
        held = set(map(str,self.config.get('held_out_subject_ids',[])))
        all_sources=self.store.all('source')
        for sid in source_ids:
            s = self.store.get('source', sid)
            related=[v for v in all_sources if str(v['subject_id'])==str(s['subject_id']) or set(v['source_groups']) & set(s['source_groups'])]
            require(s['split'] in {'train','development'} and str(s['subject_id']) not in held,
                    f"Nguồn {sid} thuộc người/nhóm giữ lại hoặc chưa chia; không dùng để chọn prompt, tham chiếu hay học.")
            require(all(v['split'] not in {'held_out','final_test'} for v in related),'Có phiên/nguồn cùng người hoặc nhóm đang giữ lại; chặn toàn bộ dẫn xuất.')

    def source_policy(self,x):
        s=self.store.get('source',x['id'])
        require(x['split'] in {'train','development','held_out','final_test','unknown'},'Sai nhóm chia dữ liệu.')
        require(x['upload_permission'] in {'approved','denied','unknown'},'Sai quyền tải lên.')
        require(x['upload_permission']!='approved' or x.get('permission_evidence'),'Cần bằng chứng quyền tải lên.')
        s.update(split=x['split'],upload_permission=x['upload_permission'],permission_evidence=x.get('permission_evidence'))
        result=self.store.put('source',s,int(x['version']))
        for r in self.store.all('reference'):
            if r['source_id']==s['id']:
                r.update(split=s['split'],upload_permission=s['upload_permission'],permission_evidence=s['permission_evidence'])
                self.store.put('reference',r,r['version'])
        return result

    def hardware(self,x):
        h=self.store.get('hardware','OV5647')
        for k in ['module_vendor','lens','distance','illumination','ir_pass_filter','exposure','gain','awb','codec','fps','crop','board']:
            if k in x: h[k]=x[k] or 'unknown'
        h['target_recording_available']=any(s['source_type']=='target_camera' for s in self.store.all('source'))
        return self.store.put('hardware',h,int(x['version']))

    def held_out(self,subject_ids):
        self.config['held_out_subject_ids']=list(map(str,subject_ids))
        write(self.config_path,self.config)
        self.store.put('split_policy',dict(id='current',subject_ids=self.config['held_out_subject_ids']),None)
        return self.config['held_out_subject_ids']

    def adapt_reference(self,x):
        from PIL import Image
        r=self.store.get('reference',x['reference_id'])
        s=self.store.get('source',r['source_id'])
        require(sha(r['path'])==r['png_sha256'],'Ảnh nguồn đã đổi.')
        with Image.open(r['path']) as image:
            adapted,transform=media.adapt_image(image,x.get('size',[1280,720]),x.get('mode','pad'))
            entry={k:r[k] for k in ['decoded_frame_index','pts_ticks','time_base','presentation_seconds','source_seconds','time_map_version']}
            entry.update(parent_reference_id=r['id'],transform=transform)
            result=self.save_reference(s,adapted,entry,r['reference_role'])
            if r['upload_permission']=='approved' and r.get('permission_evidence'):
                result.update(upload_permission='approved',permission_evidence=r['permission_evidence'],
                    permission_scope=dict(type='derived_from_permitted_png',parent_reference_id=r['id'],parent_sha256=r['png_sha256'],sha256=result['png_sha256'],at=now()))
                if x.get('mode','pad')=='pad' and r['reference_role']=='scene_style' and self.reference_ready(r):
                    result['generation_selection']=dict(approved=True,reviewer_type='codex_assisted',reviewer_id='pad_preserves_selected_scene',
                        sha256=result['png_sha256'],evidence='Thêm viền giữ toàn bộ ảnh đã chọn; không kéo giãn/cắt mặt. '+r['id'],scope='scene_style_generation_only',human_reviewed=False,at=now())
                result=self.store.put('reference',result,result['version'])
            return result

    def set_crop(self,x):
        c=self.store.get('clip',x['clip_id'])
        contract=x['contract']
        require(contract.get('version') and contract.get('method') in {'fixed_boxes','full_frame'},'Cần phiên bản và phương pháp cắt đã cấu hình.')
        image,_=media.frame_at(c['path'],0)
        if contract['method']=='fixed_boxes':
            require(contract.get('boxes'),'Cần tọa độ vùng cắt.')
            media.image_metrics(image,contract['boxes'])
        require(contract.get('channel_policy') in {'preserve_source','pipeline_grayscale'},'Sai cách xử lý màu.')
        c.update(crop_contract=contract,crop_contract_verified=False)
        return self.store.put('clip',c,int(x['version']))

    def build_prompt(self, task_id, profile_id, reference_ids=None, method=None, expected_version=None):
        t = self.store.get('task', task_id)
        require(t['status'] not in ACTIVE and not self.task_clips(task_id), 'Đã gửi hoặc có video: tạo yêu cầu mới, không sửa yêu cầu lịch sử.')
        p = self.store.get('profile', profile_id)
        reference_ids = list(reference_ids or [])
        refs = [self.store.get('reference', r) for r in reference_ids]
        method = method or t['method']
        require(method in {'text_only','image_reference'}, 'Chọn phương pháp rõ ràng; lô B chờ quyết định A.')
        if t['stage'].startswith('A'):
            require(method==t.get('original_method',t['method']),'Lô A cần giữ đúng ô chỉ chữ/có ảnh, không đổi phương pháp của ô.')
        peers=[v for v in self.store.all('task') if v['id']!=t['id'] and v['reference_slot']==t['reference_slot'] and v.get('profile_id')]
        require(all(v['profile_id']==profile_id for v in peers),'Cùng vị trí tham chiếu cần cùng hồ sơ cho các hành động đối chứng.')
        image_peers=[v for v in peers if v['method']=='image_reference' and v['reference_ids']]
        if refs:
            require(all(set(v['reference_ids'])==set(reference_ids) for v in image_peers),'Cùng nhóm đối chứng cần cùng bộ ảnh; không gắn riêng nhân vật/ảnh với một lớp.')
        self.check_sources(p['source_ids'] + [r['source_id'] for r in refs])
        self.check_sources(t.get('motion_source_ids', []))
        if method=='text_only':
            require(not refs, 'Chỉ chữ không gửi ảnh; hồ sơ vẫn kế thừa nguồn dùng để viết prompt.')
        action = self.scenarios[t['scenario_id']]['action_prompt_en']
        values = dict(reference_role_instructions='No image attached. Use only the measured camera description.' if not refs else '; '.join(f'Image {i+1}: {r["reference_role"]}; keep its existing scene.' for i,r in enumerate(refs)),
                      camera_appearance_description=('Near-infrared intensity appearance, DROZY proxy; not measured OV5647.' if p['appearance_mode']=='drozy_nir_proxy' else 'Preserve actual OV5647 NoIR source color cast, intensity and framing.')+' '+p['description'],
                      measured_color_or_gray_policy=p['channel_policy'], action=action)
        prompt = (PLAN/'PROMPT_VIDEO_IR_TEMPLATE.txt').read_text('utf-8')
        if t.get('realism_review_required'):
            prompt = prompt.replace('This is a controlled staged scene, not evidence of real sleepiness.',
                'Show an ordinary unposed moment while the seated person waits quietly, with incidental movements rather than performing gestures for the camera.')
        if t['duration_s']!=8: prompt=prompt.replace('eight-second',str(t['duration_s'])+'-second')
        for key,value in values.items():
            prompt = prompt.replace('{{'+key+'}}', value)
        history = t['prompt_history'] + [dict(at=now(), reason='Người dùng chọn hành động/hồ sơ/tham chiếu',
                      diff=''.join(difflib.unified_diff(t['prompt'].splitlines(True),prompt.splitlines(True))), prompt_version=t['prompt_version']+1)]
        t.update(prompt=prompt, prompt_history=history, prompt_version=t['prompt_version']+1, profile_id=profile_id,
                 method=method, reference_ids=reference_ids,
                 source_groups=sorted(set(p['source_groups'])|{g for r in refs for g in r['source_groups']}|{g for sid in t.get('motion_source_ids',[]) for g in self.store.get('source',sid)['source_groups']}),
                 subject_ids=sorted(set(p['subject_ids'])|{v for r in refs for v in r['subject_ids']}|{str(self.store.get('source',sid)['subject_id']) for sid in t.get('motion_source_ids',[])}))
        blockers = self.blockers(t, check_stage=True)
        t.update(status='blocked_reference' if blockers else 'ready', blockers=blockers)
        return self.store.put('task',t, t['version'] if expected_version is None else int(expected_version))

    def blockers(self, t, check_stage=True, external=False):
        errors = []
        def check(ok,msg):
            if not ok: errors.append(msg)
        check(bool(t.get('prompt')), 'Chưa ghép câu lệnh.')
        check(not re.search(r'\{\{.*?\}\}',t.get('prompt',''),re.S),'Câu lệnh còn biến chưa điền.')
        check(t['model']==MODEL,'Model không khớp Omni 1.2 Flash; không tự đổi model.')
        if t.get('profile_id'):
            p = self.store.get('profile',t['profile_id'])
            try: self.check_sources(p['source_ids'])
            except Invalid as e: errors.append(str(e))
        else: errors.append('Chưa chọn hồ sơ camera.')
        try: self.check_sources(t.get('motion_source_ids', []))
        except Invalid as e: errors.append(str(e))
        scenario=self.scenarios[t['scenario_id']]
        excluded=set(self.config.get('generation_scope',{}).get('excluded_scenario_ids',[]))
        targets={t['scenario_id'], t.get('comparison_target'), scenario.get('original_scenario_id')}
        check(not (targets & excluded), 'Tình huống đã bỏ khỏi phạm vi sinh hiện tại theo kế hoạch mắt và góc nhìn ngày 13/11/2026.')
        if scenario['route']=='local_transform': errors.append('Tình huống này dùng biến đổi cục bộ có tham số, không gửi sinh AI.')
        if scenario['route']=='defer': errors.append('Tình huống để lượt sau; chưa cho mở rộng trong lô này.')
        if scenario['route']=='real_capture_first':
            check(t.get('profile_id') and self.store.get('profile',t['profile_id'])['appearance_mode']=='ov5647_noir_measured',
                  'Tình huống cần cảnh OV5647 thật trước; chưa có hồ sơ đo camera đích.')
        refs = [self.store.get('reference',r) for r in t['reference_ids']]
        check(t['method']!='image_reference' or bool(refs),'Chưa gắn ảnh cho vị trí tham chiếu.')
        check(t['method'] in {'text_only','image_reference'},'Chưa chọn đường sinh.')
        for r in refs:
            check(Path(r['path']).is_file() and sha(r['path'])==r['png_sha256'],'Ảnh tham chiếu thiếu hoặc đã đổi.')
            check(self.reference_ready(r),'Ảnh chưa được chọn làm tham chiếu phù hợp; khung đầu cần người thật xác nhận.')
            try: self.check_sources([r['source_id']])
            except Invalid as e: errors.append(str(e))
            if external:
                check(r['upload_permission']=='approved' and bool(r['permission_evidence']), 'Ảnh chưa được cấp quyền tải lên nhà cung cấp kèm bằng chứng.')
        # A profile derived from held-out sources remains prohibited even for text-only.
        check(not (set(t['subject_ids']) & set(map(str,self.config.get('held_out_subject_ids',[])))), 'Nguồn người giữ lại truyền sang yêu cầu.')
        if check_stage and t['stage'].startswith('B'):
            b = self.store.get('batch',t['batch_id'])
            check(b.get('winner_of_A')==t['method'],'Lô B chưa có quyết định A phù hợp.')
        if check_stage and t['stage']=='custom_after_pilot':
            check(self.expansion_gate()['allowed'],'Chưa mở rộng ngoài lô thử: còn thiếu cặp đối chứng B đã duyệt.')
        return list(dict.fromkeys(errors))

    def new_task(self,x):
        require(x['scenario_id'] in self.scenarios,'Không có tình huống này.')
        require(x.get('method','text_only') in {'text_only','image_reference'},'Sai kiểu đầu vào.')
        task_id=x.get('id') or ident(x['scenario_id'])
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,80}',task_id),'Mã yêu cầu không hợp lệ.')
        row=dict(id=task_id,campaign_id=x.get('campaign_id'),scenario_id=x['scenario_id'],stage='custom_after_pilot',
                 method=x.get('method','text_only'),reference_slot=x.get('reference_slot') or 'CUSTOM_'+ident('slot'),
                 replicate=1,duration_s=8,resolution='720p',outputs_per_request=1,provider='manual_import',model=MODEL,
                 original_method=x.get('method','text_only'),status='draft',reference_ids=[],profile_id=None,prompt='',
                 prompt_version=0,prompt_history=[],source_groups=[],subject_ids=[],batch_id='pilot20',
                 blockers=['Bản nháp ngoài lô thử; cần đủ đối chứng B trước gửi.'])
        row['generation_rationale']=x.get('generation_rationale') or dict(
            basis='missing_examples',question='Bổ sung ô tình huống '+x['scenario_id'],
            evidence='coverage_matrix: ô chưa có clip đạt đầy đủ; chưa phải lỗi mô hình đã đo',
            control_group=x.get('campaign_id') or 'custom_after_pilot',source_groups='pending_source_binding',
            purpose='expression_or_input_review_only',stop_rule='Duyệt lô nhỏ và đối chứng trước khi mở rộng; theo trần chi phí đã lưu')
        if x.get('generation_need_id'):
            need=self.store.get('generation_need',x['generation_need_id'])
            row.update(generation_need_id=need['id'],generation_rationale=need)
        return self.store.put('task',row,0)

    def task_clips(self, task_id):
        return [c for c in self.store.all('clip') if c.get('task_id')==task_id]

    def export_package(self, task_id):
        t = self.store.get('task',task_id)
        errors = self.blockers(t,external=True)
        require(not errors, '\n'.join(errors))
        pid=ident('package')
        target=self.root/'packages'/pid
        target.mkdir(parents=True)
        manifest=dict(run_id=self.config['run_id'], task=t, package_id=pid, created_at=now(),
                      prompt_reference_config_hash=self.request_hash(t), assets=[])
        for i,rid in enumerate(t['reference_ids']):
            r=self.store.get('reference',rid)
            name=f'{i+1}_{rid}.png'
            shutil.copyfile(r['path'],target/name)
            manifest['assets'].append(dict(id=rid,file=name,sha256=sha(target/name),role=r['reference_role'],source_groups=r['source_groups']))
        (target/'PROMPT.txt').write_bytes(t['prompt'].encode('utf-8'))
        write(target/'mapping.json',manifest)
        archive=target.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in target.iterdir(): z.write(f,f.name)
        self.store.put('package',dict(id=pid,task_id=task_id,path=str(archive),sha256=sha(archive),request_hash=manifest['prompt_reference_config_hash']),0)
        return dict(path=str(archive),package_id=pid,task_id=task_id)

    def request_hash(self,t):
        body = dict(prompt=t['prompt'],references=[self.store.get('reference',r)['png_sha256'] for r in t['reference_ids']],
                           roles=[self.store.get('reference',r)['reference_role'] for r in t['reference_ids']],
                           model=t['model'],duration_s=t['duration_s'],resolution=t['resolution'],outputs=t['outputs_per_request'],
                           profile=self.store.get('profile',t['profile_id']) if t.get('profile_id') else None)
        if t.get('motion_source_ids'):
            body['motion_sources'] = [dict(id=sid,sha256=self.store.get('source',sid)['sha256'],
                time_map_sha256=self.store.get('source',sid).get('time_map_sha256')) for sid in t['motion_source_ids']]
            body['feedback_id'] = t.get('feedback_id')
        return digest(body)

    def revise_prompt(self,x):
        t=self.store.get('task',x['task_id'])
        require(not self.task_clips(t['id']) and not any(a['task_id']==t['id'] for a in self.store.all('attempt')),
                'Đã gửi: tạo yêu cầu phiên bản mới; không sửa prompt cũ của lần đã tính phí.')
        require(x.get('reason') and x.get('prompt','').strip(),'Cần prompt mới và lý do sửa.')
        old=t['prompt'];t['prompt']=x['prompt']
        t['prompt_version']+=1
        t['prompt_history'].append(dict(at=now(),reason=x['reason'],author_type=x.get('author_type','human'),
              prompt_version=t['prompt_version'],diff=''.join(difflib.unified_diff(old.splitlines(True),t['prompt'].splitlines(True)))))
        t['blockers']=self.blockers(t);t['status']='blocked_reference' if t['blockers'] else 'ready'
        return self.store.put('task',t,int(x['version']))

    def refund(self,x):
        require(x.get('evidence') and x.get('reviewer_id'),'Cần bằng chứng hoàn tiền đã xác minh.')
        a=self.store.get('attempt',x['attempt_id'])
        for currency in ['credits','usd']:
            amount=float(x.get('refunded_'+currency,a['refunded_'+currency]))
            require(a['refunded_'+currency]<=amount<=a['charged_'+currency],'Hoàn tiền tích lũy phải từ số đã xác minh đến số đã ghi chi.')
            a['refunded_'+currency]=amount
        a['refund_evidence']=dict(evidence=x['evidence'],reviewer_id=x['reviewer_id'],at=now())
        return self.store.put('attempt',a,int(x['version']))

    def update_batch(self, x):
        with self.store.connect(True) as db:
            b=self.store.get('batch',x.get('id','pilot20'),db)
            expected=x.pop('version', b['version'])
            for k in ['credits_limit','usd_limit','authorized','state','max_attempts','browser_concurrency']:
                if k in x: b[k]=x[k]
            require(b['state'] in {'paused','running','stopped'},'Sai trạng thái lô.')
            require(0 <= float(b['credits_limit']) and 0 <= float(b['usd_limit']), 'Ngân sách không được âm.')
            require(type(b['max_attempts']) is int and 1<=b['max_attempts']<=2,'Tối đa 2 lần sinh cho mỗi yêu cầu (lần lặp A là yêu cầu riêng).')
            require(b['browser_concurrency']==1,'Bản hiện tại chỉ chạy một tác vụ trình duyệt cùng lúc.')
            attempts=self.store.all('attempt',db)
            for currency,limit in [('credits','credits_limit'),('usd','usd_limit')]:
                used=sum(a.get('reserved_'+currency,0)+a.get('charged_'+currency,0)-a.get('refunded_'+currency,0) for a in attempts if a['batch_id']==b['id'])
                require(float(b[limit])+1e-9>=used,'Trần mới nhỏ hơn khoản đã chi hoặc đang giữ chỗ.')
            return self.store.put('batch',b,int(expected),db)

    def reserve(self, task_id, provider, quote):
        t=self.store.get('task',task_id)
        errors=self.blockers(t,external=provider!='mock_fixture')
        require(not errors,'\n'.join(errors))
        require(quote.get('model')==MODEL and quote.get('verified') and quote.get('request_hash')==self.request_hash(t), 'Báo giá chưa xác minh hoặc không khớp đúng yêu cầu.')
        require(quote.get('outputs')==t['outputs_per_request'], 'Báo giá phải bao gồm toàn bộ đầu ra.')
        require(quote.get('per_output_credits',0)>=0 and quote.get('per_output_usd',0)>=0,'Giá không được âm.')
        cost={k:float(quote.get('per_output_'+k,0))*t['outputs_per_request'] for k in ['credits','usd']}
        require(quote.get('fixture') or any(cost.values()),'Chưa có giá thật; không coi chưa biết là miễn phí.')
        with self.store.connect(True) as db:
            t=self.store.get('task',task_id,db)
            require(quote.get('request_hash')==self.request_hash(t),'Yêu cầu đã đổi sau khi lấy báo giá; lấy báo giá mới trước gửi.')
            current_errors=self.blockers(t,external=provider!='mock_fixture')
            require(not current_errors,'\n'.join(current_errors))
            require(t['status'] in {'ready','failed'},'Yêu cầu chưa sẵn sàng, đang chạy hoặc phải đối soát trước khi gửi lại.')
            attempts=self.store.all('attempt',db)
            own=[a for a in attempts if a['task_id']==task_id]
            require(not any(a['state'] in ACTIVE for a in own),'Có lần gửi chưa rõ kết quả; phải đối soát trước.')
            b=self.store.get('batch',t['batch_id'],db)
            require(b['authorized'] and b['state']=='running','Lô chưa được cho phép hoặc đang tạm dừng/dừng.')
            require(len(own)<b['max_attempts'],'Đã hết số lần sinh cho yêu cầu này.')
            require(not any(a['state'] in ACTIVE for a in attempts if a['batch_id']==b['id']), 'Bản hiện tại giới hạn đồng thời một yêu cầu.')
            for currency,limit in [('credits','credits_limit'),('usd','usd_limit')]:
                used=sum(a.get('reserved_'+currency,0)+a.get('charged_'+currency,0)-a.get('refunded_'+currency,0) for a in attempts if a['batch_id']==b['id'])
                require(used+cost[currency] <= float(b[limit])+1e-9, 'Vượt trần '+currency+' khi tính cả khoản đang giữ chỗ.')
            a=dict(id=ident('attempt'),task_id=task_id,batch_id=b['id'],provider=provider,model=MODEL,state='submitting',
                   retry=len(own),replicate=t['replicate'],request_hash=self.request_hash(t),provider_job_id=None,provider_asset_ids=[],
                   submitted_at=now(),received_at=None,quote=quote, reserved_credits=cost['credits'],reserved_usd=cost['usd'],
                   charged_credits=0,charged_usd=0,refunded_credits=0,refunded_usd=0,result_ids=[],reason=None)
            t.update(status='submitting',provider=provider)
            self.store.put('task',t,t['version'],db)
            return self.store.put('attempt',a,0,db)

    def recover(self):
        results=[]
        with self.store.connect(True) as db:
            for a in self.store.all('attempt',db):
                if a['state']=='submitting':
                    a.update(state='submitted_or_unknown',reason='Khởi động lại giữa gửi; cần đối soát, không tự gửi lần hai.')
                    results.append(self.store.put('attempt',a,a['version'],db))
                    t=self.store.get('task',a['task_id'],db);t['status']='submitted_or_unknown'
                    self.store.put('task',t,t['version'],db)
        return results

    def attempt_state(self, attempt_id, state, provider_job_id=None, reason=None):
        require(state in {'submitted_or_unknown','running','failed'},'Sai chuyển trạng thái lần gửi.')
        with self.store.connect(True) as db:
            a=self.store.get('attempt',attempt_id,db)
            require(a['state'] in ACTIVE,'Lần gửi đã kết thúc.')
            a.update(state=state,provider_job_id=provider_job_id or a['provider_job_id'],reason=reason)
            # Failed does not release money unless an explicit reconciliation verifies the charge.
            if state=='failed': a['state']='submitted_or_unknown'
            self.store.put('attempt',a,a['version'],db)
            t=self.store.get('task',a['task_id'],db);t['status']=a['state']
            return self.store.put('task',t,t['version'],db)

    def reconcile(self, x):
        require(x.get('evidence') and x.get('reviewer_id'), 'Đối soát cần người xác nhận và bằng chứng, không tự giả định hoàn tiền.')
        require(x['outcome'] in {'not_created','running','downloaded','failed_charged','cancelled'},'Sai kết quả đối soát.')
        with self.store.connect(True) as db:
            a=self.store.get('attempt',x['attempt_id'],db)
            require(a['state'] in ACTIVE,'Lần gửi đã kết thúc.')
            t=self.store.get('task',a['task_id'],db)
            if x['outcome']=='downloaded':
                require(a['result_ids'],'Nhập video gắn đúng lần gửi trước khi xác nhận đã tải.')
                require(len(a['result_ids'])>=t['outputs_per_request'],'Chưa nhập đủ số đầu ra của lần gửi.')
            a.update(reconciliation=dict(x,at=now()),provider_job_id=x.get('provider_job_id') or a['provider_job_id'])
            if x['outcome']=='running':
                a['state']='running'; t['status']='running'
            else:
                for currency in ['credits','usd']:
                    value=float(x.get('charged_'+currency,0))
                    require(0<=value,'Chi phí thực không được âm.')
                    if value>a['reserved_'+currency]+1e-9: a['budget_overrun']=True
                    a['charged_'+currency]=value;a['reserved_'+currency]=0
                a['state']='downloaded' if x['outcome']=='downloaded' else ('cancelled' if x['outcome']=='cancelled' else 'failed')
                a['received_at']=now();t['status']=a['state']
                if a['state']=='downloaded':
                    linked=[self.store.get('clip',cid,db) for cid in a['result_ids']]
                    t['status']='review_pending' if all(c['technical']['passed'] for c in linked) else 'technical_failed'
            self.store.put('attempt',a,a['version'],db)
            return self.store.put('task',t,t['version'],db)

    def import_clip(self, x):
        path=self.allowed(x['path'])
        origin=x.get('origin','local_import_unverified')
        require(origin in {'local_import_unverified','mock_fixture','synthetic_provider','real_source_demo'},'Sai nguồn video.')
        task=self.store.get('task',x['task_id']) if x.get('task_id') else None
        attempt=self.store.get('attempt',x['attempt_id']) if x.get('attempt_id') else None
        if attempt: require(task and attempt['task_id']==task['id'], 'Video không khớp yêu cầu của lần gửi.')
        if origin=='synthetic_provider':
            require(task and attempt and x.get('provider_asset_id') and x.get('mapping_evidence'), 'Video sinh cần mã yêu cầu, lần gửi, mã tài sản và bằng chứng ánh xạ.')
            require(attempt['state'] in ACTIVE,'Lần gửi đã đóng.')
            require(x['provider_asset_id'] not in attempt['provider_asset_ids'],'Tài sản dịch vụ này đã được nhập cho lần gửi; không đếm trùng sau khôi phục.')
        check=media.technical_check(path)
        cid=ident('clip')
        dest=self.root/'videos'/(cid+path.suffix.lower());dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,dest)
        require(sha(dest)==check['sha256'],'Bản sao video không khớp hash.')
        check['duplicate_of']=[c['id'] for c in self.store.all('clip') if c['sha256']==check['sha256']]
        if check['duplicate_of']: check['warnings'].append('Tệp trùng nội dung đã nhập; không đếm như mẫu độc lập.')
        source_ids=[]
        if task and task.get('profile_id'): source_ids+=self.store.get('profile',task['profile_id'])['source_ids']
        if task:
            source_ids += [self.store.get('reference',r)['source_id'] for r in task['reference_ids']]
            source_ids += task.get('motion_source_ids', [])
        if x.get('source_id'): source_ids.append(x['source_id'])
        sources=[self.store.get('source',s) for s in set(source_ids)]
        record=dict(id=cid,path=str(dest),original_import_path=str(path),sha256=check['sha256'],origin=origin,
                    synthetic=origin=='synthetic_provider',fixture=origin=='mock_fixture',task_id=task['id'] if task else None,
                    attempt_id=attempt['id'] if attempt else None,provider_asset_id=x.get('provider_asset_id'),mapping_evidence=x.get('mapping_evidence'),
                    status='downloaded',decision='needs_review',label_origin='synthetic_machine_proposal' if origin=='synthetic_provider' else 'unreviewed_local_demo',
                    source_ids=sorted(set(source_ids)),source_groups=sorted({g for s in sources for g in s['source_groups']}),
                    subject_ids=sorted({str(s['subject_id']) for s in sources}),source_splits=sorted({s['split'] for s in sources}),
                    observer_O=None,self_reported_KSS=None,technical=check,crop_contract_verified=False)
        if task and task.get('requested_persona_id'):
            record.update(requested_persona_id=task['requested_persona_id'],identity_consistency='unverified',
                new_independent_real_subject=False)
        with self.store.connect(True) as db:
            if attempt and x.get('provider_asset_id'):
                latest_attempt=self.store.get('attempt',attempt['id'],db)
                require(x['provider_asset_id'] not in latest_attempt['provider_asset_ids'],'Tài sản đã được một phiên khác nhập; tải lại, không đếm trùng.')
            record=self.store.put('clip',record,0,db)
            record['status']='technical_checked';record=self.store.put('clip',record,record['version'],db)
            record['status']='review_pending' if check['passed'] else 'technical_failed'
            record=self.store.put('clip',record,record['version'],db)
            if task:
                task=self.store.get('task',task['id'],db);task['status']=record['status']
                self.store.put('task',task,task['version'],db)
            if attempt:
                attempt=self.store.get('attempt',attempt['id'],db)
                attempt['result_ids'].append(cid)
                if x.get('provider_asset_id'): attempt['provider_asset_ids'].append(x['provider_asset_id'])
                self.store.put('attempt',attempt,attempt['version'],db)
        return record

    def refresh_motion_lineage(self, clip_id):
        """Repair omitted text-motion ancestry, preserving media and every review."""
        c=self.store.get('clip',clip_id)
        require(c.get('task_id'),'Video chưa có yêu cầu liên kết.')
        t=self.store.get('task',c['task_id'])
        motion=t.get('motion_source_ids',[])
        require(motion,'Yêu cầu không có nguồn mô tả động tác.')
        missing=set(motion)-set(c['source_ids'])
        if not missing:return c
        sources=[self.store.get('source',sid) for sid in set(c['source_ids'])|set(motion)]
        c.update(source_ids=sorted(s['id'] for s in sources),
            source_groups=sorted({g for s in sources for g in s['source_groups']}),
            subject_ids=sorted({str(s['subject_id']) for s in sources}),source_splits=sorted({s['split'] for s in sources}))
        c.setdefault('lineage_updates',[]).append(dict(at=now(),reason='Include real sequences used for text motion description.',
            added_source_ids=sorted(missing),feedback_id=t.get('feedback_id'),media_unchanged=True,reviews_unchanged=True))
        return self.store.put('clip',c,c['version'])

    def save_review(self, x):
        require(x.get('reviewer_type') in {'human','machine','codex_assisted'},'Sai loại người/máy duyệt.')
        require(x.get('reviewer_id','').strip(),'Cần tên hoặc mã người/máy nhận xét.')
        decision=x.get('decision','needs_review')
        require(decision in {'proposed_useful','needs_review','rejected','accepted_by_human','partial_accept'},'Sai quyết định duyệt.')
        require(x['reviewer_type']=='human' or decision not in ACCEPTED, 'Máy chỉ đề xuất; không được tự ghi là người đã duyệt.')
        require(x.get('observed_action','unknown') in set(self.scenarios)|{'unknown'},'Hành động quan sát phải là mã tình huống hoặc unknown; không dùng O/KSS.')
        require(x.get('prompt_match','unknown') in {'unknown','yes','no','partial'},'Sai kết quả so với prompt.')
        require(x.get('appearance_realism','unknown') in {'unknown','natural','acted','not_applicable'}, 'Sai nhận xét độ tự nhiên; không dùng O/KSS.')
        with self.store.connect(True) as db:
            c=self.store.get('clip',x['clip_id'],db)
            require(c['technical']['passed'] or decision not in ACCEPTED,'Video chưa đạt kiểm kỹ thuật.')
            previous=next((r for r in self.store.all('review',db) if r['id']==c['id']),None)
            eligibility=x.get('task_eligibility',{})
            intervals=x.get('valid_intervals',{})
            for key,value in eligibility.items(): require(key in TASKS and value in {'eligible','ineligible','unknown'},'Sai điều kiện dùng từng bộ phận.')
            for key,values in intervals.items():
                require(key in TASKS,'Sai bộ phận cho khoảng hợp lệ.')
                for item in values:
                    require(0<=float(item['start'])<float(item['end'])<=c['technical']['duration_s']+1e-6,'Khoảng hợp lệ nằm ngoài video.')
                    require(not any(g['start']-c['technical']['first_pts']<item['end'] and g['end']-c['technical']['first_pts']>item['start'] for g in c['technical']['gaps']), 'Khoảng duyệt đi qua mất ảnh; chia nhỏ thay vì nội suy.')
            evidence=x.get('evidence',[])
            for e in evidence:
                _,entry=media.frame_at(c['path'],int(e['frame_index']))
                if 'pts_ticks' in e: require(entry['pts_ticks']==e['pts_ticks'],'Bằng chứng frame/PTS không khớp.')
                e.update(entry)
            if decision in ACCEPTED:
                require(x.get('viewed') and x.get('confirmed'), 'Đã lưu/đã xem/đã xác nhận là ba việc riêng; cần xác nhận duyệt.')
                require(any(v=='eligible' and intervals.get(k) for k,v in eligibility.items()),'Cần ít nhất một bộ phận và khoảng dùng được.')
                require(evidence,'Nhãn đã duyệt cần bằng chứng khung/PTS; có thể dùng nút lấy khung hiện tại.')
                require(x.get('observed_action') not in {None,'','unknown'}, 'Ghi điều thật nhìn thấy; không lấy từ prompt.')
            if x.get('crop_contract_verified'):
                require(c.get('crop_contract') and c['crop_contract'].get('version'),'Chưa cấu hình hợp đồng cắt ảnh; không đánh dấu đã kiểm.')
            observation=x.get('observations',{})
            for field in ['eye_left','eye_right','mouth','head','eye_left_visibility','eye_right_visibility','mouth_visibility','head_visibility']:
                observation.setdefault(field,'unknown')
            record=dict(id=c['id'],clip_id=c['id'],note=x.get('note',''),reviewer_type=x['reviewer_type'],reviewer_id=x['reviewer_id'],
                        saved=True,viewed=bool(x.get('viewed')),confirmed=bool(x.get('confirmed')),decision=decision,
                        proposed_observed_action=x.get('proposed_observed_action','unknown'),observed_action=x.get('observed_action','unknown'),
                        prompt_match=x.get('prompt_match','unknown'),observations=observation,
                        appearance_realism=x.get('appearance_realism', previous.get('appearance_realism','unknown') if previous else 'unknown'),
                        artifacts=x.get('artifacts',[]),severe_artifacts=bool(x.get('severe_artifacts',False)),uncertainty=x.get('uncertainty','unknown'),
                        evidence=evidence,task_eligibility=eligibility,valid_intervals=intervals,
                        crop_contract_verified=bool(x.get('crop_contract_verified')),crop_contract_hash=digest(c.get('crop_contract')),
                        observer_O=None,self_reported_KSS=None,
                        label_origin=('synthetic_reviewed' if c['synthetic'] and x['reviewer_type']=='human' and decision in ACCEPTED else ('synthetic_machine_proposal' if c['synthetic'] else 'local_demo_review')))
            # A machine proposal cannot overwrite a human's current decision.
            require(not(previous and previous['reviewer_type']=='human' and x['reviewer_type']!='human'), 'Người đã duyệt; lưu đề xuất máy thành gói riêng, không ghi đè.')
            record=self.store.put('review',record,int(x.get('version',0)),db)
            c.update(status='reviewed',decision=decision,label_origin=record['label_origin'],crop_contract_verified=record['crop_contract_verified'])
            self.store.put('clip',c,c['version'],db)
            if c['task_id']:
                t=self.store.get('task',c['task_id'],db)
                linked=[v for v in self.store.all('clip',db) if v['task_id']==t['id']]
                t['status']='reviewed' if len(linked)>=t['outputs_per_request'] and all(v['status'] in {'reviewed','exported'} for v in linked) else 'review_pending'
                self.store.put('task',t,t['version'],db)
            return record

    def coverage(self):
        reviews={r['clip_id']:r for r in self.store.all('review')}
        clips=self.store.all('clip')
        result=[]
        for t in self.store.all('task'):
            useful=[]
            for c in clips:
                r=reviews.get(c['id'])
                if c['task_id']==t['id'] and c['synthetic'] and r and r['reviewer_type']=='human' and r['decision'] in ACCEPTED and r['observed_action']==t['scenario_id'] and r['prompt_match']=='yes' and not r['severe_artifacts'] and r['crop_contract_verified'] and r.get('crop_contract_hash')==digest(c.get('crop_contract')):
                    useful.append(c['id'])
            result.append(dict(task_id=t['id'],stage=t['stage'],scenario_id=t['scenario_id'],method=t['method'],reference_slot=t['reference_slot'],replicate=t['replicate'],accepted_clip_ids=useful,request_satisfied=bool(useful),status=t['status']))
        return result

    def decide_A(self, method, reviewer_id, reason):
        require(method in {'text_only','image_reference'} and reviewer_id and reason,'Cần đường sinh, người quyết định và lý do.')
        rows=[r for r in self.coverage() if r['stage'].startswith('A')]
        require(all(any(r['method']==method and r['scenario_id']==scenario and r['request_satisfied'] for r in rows) for scenario in ['E01','E05']), 'Đường chọn phải có đủ E01/E05 đã duyệt và ảnh cắt đã kiểm.')
        reviews={r['clip_id']:r for r in self.store.all('review')}
        tasks=[t for t in self.store.all('task') if t['stage'].startswith('A')]
        require(all(len(self.task_clips(t['id']))>=t['outputs_per_request'] and all(c['id'] in reviews and reviews[c['id']]['reviewer_type']=='human' and reviews[c['id']]['viewed'] and reviews[c['id']]['decision']!='needs_review' for c in self.task_clips(t['id'])) for t in tasks),'Người phải duyệt toàn bộ 8 yêu cầu A trước quyết định.')
        b=self.store.get('batch','pilot20'); b.update(winner_of_A=method,decision_reason=reason,decision_reviewer=reviewer_id)
        return self.store.put('batch',b,b['version'])

    def expansion_gate(self):
        rows=[r for r in self.coverage() if r['stage'].startswith('B')]
        missing=[r['task_id'] for r in rows if not r['request_satisfied']]
        return dict(allowed=not missing,missing_control_cells=missing,reason='Mỗi nhóm cần đủ ba cặp mắt/đầu/miệng đã duyệt; số clip không là số người độc lập.')

    def costs(self):
        attempts=self.store.all('attempt');reviews={r['clip_id']:r for r in self.store.all('review')}
        accepted=[c for c in self.store.all('clip') if c['synthetic'] and c['origin']!='synthetic_corruption' and c['id'] in reviews and reviews[c['id']]['decision'] in ACCEPTED and reviews[c['id']]['reviewer_type']=='human']
        accepted_derived=[c for c in self.store.all('clip') if c['origin']=='synthetic_corruption' and c['id'] in reviews and reviews[c['id']]['decision'] in ACCEPTED and reviews[c['id']]['reviewer_type']=='human']
        seconds=0
        for c in accepted:
            spans=sorted((v['start'],v['end']) for k,vs in reviews[c['id']]['valid_intervals'].items() if reviews[c['id']]['task_eligibility'].get(k)=='eligible' for v in vs)
            merged=[]
            for a,b in spans:
                if merged and a<=merged[-1][1]: merged[-1][1]=max(b,merged[-1][1])
                else: merged.append([a,b])
            seconds+=sum(b-a for a,b in merged)
        totals={}
        for currency in ['credits','usd']:
            charged=sum(a['charged_'+currency]-a['refunded_'+currency] for a in attempts)
            reserved=sum(a['reserved_'+currency] for a in attempts)
            limit=sum(float(b[currency+'_limit']) for b in self.store.all('batch'))
            totals[currency]=dict(charged=charged,reserved=reserved,remaining=limit-charged-reserved,
                                  cost_per_accepted_clip=charged/len(accepted) if accepted else None,
                                  cost_per_accepted_second=charged/seconds if seconds else None)
        return dict(currencies=totals,attempt_count=len(attempts),accepted_clips=len(accepted),accepted_seconds=seconds,
                    accepted_derived_clips=len(accepted_derived),derived_clips_excluded_from_generation_unit_cost=True,
                    rejected_and_failed_attempts_in_total_cost=True, note='Chi phí toàn bộ lần sinh chia số clip/giây đạt; không loại chi phí clip hỏng. Credit Flow và USD API tách riêng.')

    def export(self):
        out=self.root/'exports'/ident('export');out.mkdir(parents=True)
        reviews={r['clip_id']:r for r in self.store.all('review')}
        manifest=[]
        for c in self.store.all('clip'):
            r=reviews.get(c['id'])
            if not(r and c['synthetic'] and r['reviewer_type']=='human' and r['decision'] in ACCEPTED and r['crop_contract_verified'] and r.get('crop_contract_hash')==digest(c.get('crop_contract')) and not r['severe_artifacts']): continue
            try: self.check_sources(c['source_ids'])
            except Invalid: continue
            for sid in c['source_ids']: self.source_mapping(self.store.get('source',sid))
            require(sha(c['path'])==c['sha256'],'Video đã đổi sau duyệt.')
            manifest.append(dict(clip_id=c['id'],path=c['path'],sha256=c['sha256'],synthetic=True,label_origin='synthetic_reviewed',
                                 observer_O=None,self_reported_KSS=None,source_groups=c['source_groups'],subject_ids=c['subject_ids'],
                                 allowed_split='train_or_development_only',final_real_test_eligible=False,
                                 observed_action=r['observed_action'],requested_action=self.store.get('task',c['task_id'])['scenario_id'] if c['task_id'] else None,
                                 task_eligibility=r['task_eligibility'],valid_intervals=r['valid_intervals'],review_version=r['version'],reviewer_id=r['reviewer_id']))
        outputs={'reference_manifest':self.store.all('reference'),'generation_ledger':self.store.all('attempt'),
                 'realism_feedback':self.store.all('realism_feedback'),
                 'realism_followup':self.store.all('realism_followup'),
                 'local_review_batches':self.store.all('local_review_batch'),
                 'review_records':self.store.history('review'),'dataset_manifest':manifest,'coverage_matrix':self.coverage(),'cost_report':self.costs(),
                 'pipeline_versions':self.store.all('pipeline'),'input_reviews':self.store.history('input_review'),
                 'content_annotations':self.store.history('content_annotation'),'generation_needs':self.store.all('generation_need')}
        from .comparison import Comparison
        outputs['comparison_manifest']=Comparison(self).manifest()
        for name,body in outputs.items():
            write(out/(name+'.json'),dict(run_id=self.config['run_id'],exported_at=now(),data=body))
            if isinstance(body,list): csv_out(out/(name+'.csv'),body)
        write(out/'state_history.json',self.store.history())
        write(out/'expansion_gate.json',self.expansion_gate())
        csv_out(out/'legacy_240_decisions.csv',self.store.all('legacy_decision'))
        with self.store.connect(True) as db:
            for row in manifest:
                c=self.store.get('clip',row['clip_id'],db);c['status']='exported'
                self.store.put('clip',c,c['version'],db)
        return dict(path=str(out),dataset_rows=len(manifest),files=[p.name for p in out.iterdir()])

    def state(self):
        kinds=['source','reference','profile','task','attempt','clip','review','batch','hardware','package','realism_feedback','realism_followup','local_review_batch']
        return dict(run_id=self.config['run_id'],created_at=self.config['created_at'],
                    **{k:self.store.all(k) for k in kinds},costs=self.costs(),expansion=self.expansion_gate(),
                    allowed_roots=self.config['allowed_roots'],held_out_subject_ids=self.config.get('held_out_subject_ids',[]))
