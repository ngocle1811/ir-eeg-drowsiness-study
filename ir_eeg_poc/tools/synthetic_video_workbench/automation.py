"""Tiến trình tự động trong máy chủ: chuẩn bị -> gửi -> theo dõi -> kiểm -> chờ duyệt.

Hộp thư chỉ chứa quyết định cần người thật. Mọi lần gửi vẫn qua sổ ngân sách core.
"""
import math
import threading
from pathlib import Path

from .core import Workbench, ACTIVE, ACCEPTED, MODEL
from .storage import Invalid, Conflict, require, read, write, now, digest
from .flow_driver import ManagedFlow
from .providers import GeminiAPI, MockFixture, run_one
from .review import create_pack


class Automation:
    def __init__(self,w,driver=None,background=True):
        from .extension_bridge import ExtensionBridge,ExtensionFlow
        self.w=w;self.driver=driver or ExtensionFlow(w,ExtensionBridge(w));self.background=background
        self.lock=threading.RLock();self.stop_event=threading.Event();self.thread=None
        self.pause_requested=False
        if not w.store.all('automation'):
            w.store.put('automation',dict(id='main',mode='idle',provider='flow_managed',goal='pilot_A',
                reviewer_id='',step='idle',message='Chọn mục tiêu và ngân sách. Tool sẽ tự chuẩn bị; chỉ dừng ở việc cần bạn duyệt.',
                last_error=None,last_export=None,reference_bindings={},profile_bindings={},processed_clips=[],
                stage='A',started_at=None),0)
        if self.background and (self.record()['mode']=='running' or any(a['state'] in ACTIVE for a in w.store.all('attempt'))):self._thread()

    def record(self):return self.w.store.get('automation','main')

    def update(self,**values):
        with self.lock:
            a=self.record()
            if all(a.get(k)==v for k,v in values.items()):return a
            a.update(values)
            return self.w.store.put('automation',a,a['version'])

    def start(self,x):
        provider=x.get('provider','flow_managed')
        require(provider in {'flow_managed','gemini_api','mock_fixture'},'Chọn Flow hoặc API được hỗ trợ.')
        require(provider!='mock_fixture' or self.w.config.get('allow_fixture_automation'), 'Chế độ thử phần mềm không được dùng thay sinh thật.')
        reviewer=str(x.get('reviewer_id','')).strip()
        require(reviewer,'Nhập tên người duyệt một lần để lưu các quyết định của bạn.')
        currency='usd' if provider=='gemini_api' else 'credits'
        budget=float(x.get('budget',0))
        require(math.isfinite(budget) and budget>0,'Nhập trần chi phí cho cả lô; tool không tự quyết số tiền thay bạn.')
        with self.lock:
            self.pause_requested=False
            b=self.w.store.get('batch','pilot20')
            self.w.update_batch(dict(id=b['id'],version=b['version'],**{currency+'_limit':budget},authorized=True,state='running'))
            self.w.config=read(self.w.config_path)
            self.w.config['external_execution_enabled']=provider!='mock_fixture'
            write(self.w.config_path,self.w.config)
            goal=x.get('goal','pilot_A');require(goal in {'pilot_A','all_available'},'Mục tiêu chưa được hỗ trợ.')
            self.update(mode='running',provider=provider,reviewer_id=reviewer,goal=goal,started_at=now(),step='preparing',
                        message='Đang chọn nguồn được phép, chuẩn bị ảnh và ghép câu lệnh cho lô 8 video.',last_error=None)
            self._thread()
        return self.snapshot()

    def prepare(self):
        with self.lock:
            if self.record()['stage']=='L':
                self._queue_reviews()
                return self.snapshot()
            self._prepare()
        return self.snapshot()

    def _thread(self):
        if self.background and (not self.thread or not self.thread.is_alive()):
            self.stop_event.clear();self.thread=threading.Thread(target=self._loop,daemon=True,name='ir-video-automation');self.thread.start()

    def _loop(self):
        while not self.stop_event.is_set():
            try:self.tick()
            except Exception as e:
                # No raw network/credential payload is logged.
                self.update(step='attention',last_error=type(e).__name__,message='Tiến trình giữ nguyên dữ liệu. Có bước cần kiểm lại; mở mục Cần bạn xử lý.')
                self._need('runtime_error','support','Cần kiểm lại tiến trình','Dữ liệu và lần gửi đã được giữ nguyên. Không bấm tạo lại trong Flow khi chưa đối soát.')
            self.stop_event.wait(3)

    def pause(self,stopped=False):
        self.pause_requested=True
        with self.lock:
            b=self.w.store.get('batch','pilot20')
            self.w.update_batch(dict(id=b['id'],version=b['version'],state='stopped' if stopped else 'paused'))
            self.update(mode='stopped' if stopped else 'paused',message='Đã dừng gửi mới. Các video đã gửi vẫn được theo dõi và tải về nếu dịch vụ hoàn tất.')
        return self.snapshot()

    def resume(self):
        with self.lock:
            self.pause_requested=False
            a=self.record();b=self.w.store.get('batch','pilot20')
            require(b['authorized'],'Chưa có ngân sách được bạn cho phép.')
            self.w.update_batch(dict(id=b['id'],version=b['version'],state='running'))
            self.update(mode='running',last_error=None,message='Đang tiếp tục từ bước đã lưu; không gửi trùng video.')
            self._thread()
        return self.snapshot()

    def _need(self,id,kind,title,why,**extra):
        existing=next((d for d in self.w.store.all('decision') if d['id']==id),None)
        body=dict(id=id,kind=kind,title=title,why=why,state='pending',**extra)
        if existing and all(existing.get(k)==v for k,v in body.items()):return existing
        return self.w.store.put('decision',body,existing['version'] if existing else 0)

    def _resolve(self,id,answer):
        d=self.w.store.get('decision',id);d.update(state='resolved',answer=answer,resolved_at=now())
        return self.w.store.put('decision',d,d['version'])

    def _clear(self,id):
        d=next((v for v in self.w.store.all('decision') if v['id']==id),None)
        if d and d['state']=='pending':self._resolve(id,'Điều kiện đã được công cụ kiểm lại và đáp ứng.')

    def _prepare(self):
        w=self.w;a=self.record()
        if a['goal']=='all_available':self.plan_library()
        # Reuse an existing lawful profile, preserving earlier unsubmitted task bindings.
        profiles=w.store.all('profile')
        valid=[]
        for p in profiles:
            try:w.check_sources(p['source_ids']);valid.append(p)
            except Invalid:pass
        if not valid:
            sources=[]
            for s in w.store.all('source'):
                try:w.check_sources([s['id']]);sources.append(s)
                except Invalid:pass
            if not sources:
                self._need('source','source','Chọn một nguồn ảnh/video được phép dùng','Tool cần biết bố cục camera; nguồn của người giữ lại không được dùng để chuẩn bị sinh.')
                return False
            s=sources[0]
            refs=[r for r in w.store.all('reference') if r['source_id']==s['id']]
            if not refs:
                refs=w.candidates(s['id'],0,3,1,3) if Path(s['path']).suffix.lower() not in {'.png','.jpg','.jpeg'} else [w.image_reference(s['id'])]
            valid=[w.profile(dict(name='Hồ sơ do tool đo từ nguồn được phép',reference_ids=[refs[0]['id']],appearance_mode=s['appearance_mode'],channel_policy=s['channel_policy']))]
        self._clear('source')
        profile_bindings=dict(a['profile_bindings']);reference_bindings=dict(a['reference_bindings'])
        slots=['REF_A'] if a['stage']=='A' else ['REF_A','REF_B']
        if a['stage']=='R':
            slots=list(dict.fromkeys(t['reference_slot'] for t in w.store.all('task') if t.get('feedback_id') in self.active_feedback_ids(a)))
        for slot in slots:
            peers=[t for t in w.store.all('task') if t['reference_slot']==slot and t.get('profile_id')]
            selected_id=profile_bindings.get(slot) or (peers[0]['profile_id'] if peers else None)
            p=next((p for p in valid if p['id']==selected_id),None)
            if p is None:
                used={v for k,v in profile_bindings.items() if k!=slot}
                p=next((p for p in valid if p['id'] not in used),None)
                if p is None:
                    used_sources={sid for profile in valid if profile['id'] in used for sid in profile['source_ids']}
                    for source in w.store.all('source'):
                        if source['id'] in used_sources:continue
                        try:w.check_sources([source['id']])
                        except Invalid:continue
                        candidates=[r for r in w.store.all('reference') if r['source_id']==source['id'] and r['reference_role']=='scene_style']
                        candidates.sort(key=lambda r:not w.reference_ready(r))
                        if not candidates:continue
                        p=w.profile(dict(name='Nhóm cảnh thứ hai do tool chuẩn bị',reference_ids=[candidates[0]['id']],appearance_mode=source['appearance_mode'],channel_policy=source['channel_policy']))
                        valid.append(p);break
                if p is None:
                    self._need('second_group','source','Cần nhóm tham chiếu thứ hai cho 12 video tiếp theo','Lô sau cần nhóm ảnh khác để so các hành động trong cùng điều kiện. Lô 8 video đầu vẫn chạy độc lập.')
                    continue
            profile_bindings[slot]=p['id']
            slot_tasks=[t for t in w.store.all('task') if self.in_stage(t,a['stage']) and t['reference_slot']==slot
                and (a['stage']!='R' or t.get('feedback_id') in self.active_feedback_ids(a))]
            if a['stage']=='R' and slot_tasks and all(t['method']=='text_only' for t in slot_tasks):
                reference_bindings.pop(slot,None)
                self._clear('reference_'+slot)
                continue
            rid=reference_bindings.get(slot)
            r=next((r for r in w.store.all('reference') if r['id']==rid),None)
            if r is None:
                candidates=[w.store.get('reference',rid) for rid in p['reference_ids']]
                candidates.sort(key=lambda r:(not w.reference_ready(r),r.get('measurement',{}).get('full_frame',{}).get('laplacian_variance',0)*-1))
                r=candidates[0]
                size=r.get('measurement',{}).get('resolution')
                if size and abs(size[0]/size[1]-16/9)>.003:r=w.adapt_reference(dict(reference_id=r['id'],size=[1280,720],mode='pad'))
                reference_bindings[slot]=r['id']
            if not w.reference_ready(r) or r['upload_permission']!='approved':
                self._need('reference_'+slot,'reference','Duyệt một ảnh mẫu cho cả nhóm video',
                    ('Đã có quyền gửi ảnh. Còn xác nhận ảnh phù hợp làm mẫu; ảnh máy chọn được lưu riêng, không giả là người đã duyệt.' if r['upload_permission']=='approved' else 'Tool đã trích và thêm viền giữ tỷ lệ. Cần ảnh phù hợp và quyền gửi tới Google Flow.'),
                    reference_id=r['id'],slot=slot,needs_upload_permission=r['upload_permission']!='approved')
            else:self._clear('reference_'+slot)
        self.update(profile_bindings=profile_bindings,reference_bindings=reference_bindings)
        for t in w.store.all('task'):
            if not self.in_stage(t,a['stage']):continue
            if a['stage']=='R' and t.get('feedback_id') not in self.active_feedback_ids(a):continue
            if w.task_clips(t['id']) or any(at['task_id']==t['id'] for at in w.store.all('attempt')):continue
            slot=t['reference_slot'];pid=profile_bindings.get(slot);rid=reference_bindings.get(slot)
            if not pid:continue
            method=t.get('original_method',t['method']) if a['stage'] in {'A','R'} else w.store.get('batch','pilot20').get('winner_of_A')
            if method not in {'text_only','image_reference'}:continue
            refs=[rid] if method=='image_reference' and rid else []
            if t.get('profile_id')!=pid or t['reference_ids']!=refs or t['method']!=method or not t['prompt']:
                w.build_prompt(t['id'],pid,refs,method)
            elif t['status']=='blocked_reference':
                blockers=w.blockers(t);t.update(blockers=blockers,status='blocked_reference' if blockers else 'ready')
                w.store.put('task',t,t['version'])
        return True

    @staticmethod
    def in_stage(task,stage):
        return task['stage']=='custom_after_pilot' and task.get('campaign_id')=='all_scenarios_v2' if stage=='C' else task['stage'].startswith(stage)

    @staticmethod
    def active_feedback_ids(a):
        return set(a.get('feedback_ids') or [a.get('feedback_id')])

    def feedback_pair(self,x):
        from .feedback import create_pair
        with self.lock:
            require(self.record()['mode'] in {'paused','stopped','idle'}, 'Tạm dừng gửi mới trước khi chuẩn bị cặp sửa.')
            result=create_pair(self.w,x)
            self._clear('choose_A')
            a=self.record()
            slot=x.get('reference_slot','REF_A')
            self.update(stage='R',feedback_id=result['id'],feedback_ids=[result['id']],step='preparing',
                profile_bindings=dict(a['profile_bindings'],**{slot:x['profile_id']}),
                reference_bindings=dict(a['reference_bindings'],**({slot:x['reference_id']} if x.get('reference_id') else {})),
                message='Đã chuẩn bị hai video so độ tự nhiên từ góp ý của bạn; giữ nguyên các video và nhận xét cũ.')
            return result

    def activate_feedback(self,x):
        """Activate prepared comparison pairs under the existing generation budget."""
        with self.lock:
            a=self.record()
            require(a['mode'] in {'paused','stopped','idle'},'Tạm dừng gửi mới trước khi đổi lô thử.')
            require(not any(at['state'] in ACTIVE for at in self.w.store.all('attempt')),'Còn lần gửi cần theo dõi/đối soát.')
            ids=x.get('feedback_ids',[])
            require(bool(ids) and len(set(ids))==len(ids),'Chọn các cặp đã chuẩn bị, mỗi cặp chỉ một lần.')
            self.w.scenarios.update({s['scenario_id']:s for s in self.w.store.all('scenario')})
            records=[self.w.store.get('realism_feedback',fid) for fid in ids]
            tasks=[self.w.store.get('task',tid) for r in records for tid in r['task_ids']]
            require(len(tasks)==2*len(ids) and all(t['stage']=='R_feedback' for t in tasks),'Lô thử phải có đúng hai video mỗi cặp.')
            profiles=dict(a['profile_bindings']);refs=dict(a['reference_bindings'])
            for t in tasks:
                require(not self.w.blockers(t,external=True),'Yêu cầu chưa đủ nguồn/câu lệnh/quyền hợp lệ.')
                slot=t['reference_slot'];profiles[slot]=t['profile_id']
                if t['method']=='image_reference':refs[slot]=t['reference_ids'][0]
                else:refs.pop(slot,None)
            self._clear('choose_A')
            self.update(stage='R',feedback_id=ids[0],feedback_ids=ids,step='preparing',
                followup_id=None,
                profile_bindings=profiles,reference_bindings=refs,
                message='Đã chuẩn bị lô thử theo nhận xét mới; mỗi nhân vật đều có đối chứng và ứng viên, giữ trần credit cũ.')
            return self.snapshot()

    def continue_feedback(self,x):
        from .feedback import create_followup
        with self.lock:
            require(self.record()['mode'] in {'paused','stopped','idle'},'Tạm dừng gửi mới trước khi dựng lô tiếp.')
            result=create_followup(self.w,x);a=self.record()
            profiles=dict(a['profile_bindings']);refs=dict(a['reference_bindings'])
            for g in result['groups']:
                profiles[g['reference_slot']]=g['profile_id'];refs[g['reference_slot']]=g['reference_id']
            self._clear('choose_A')
            self.update(stage='R',feedback_id=result['feedback_ids'][0],feedback_ids=result['feedback_ids'],
                followup_id=result['id'],step='preparing',profile_bindings=profiles,reference_bindings=refs,
                message='Đang chuẩn bị bốn video: lặp lại cặp đã được bạn đánh giá tự nhiên trên hai cảnh.')
            return result

    def local_comparison(self,x):
        from .local_comparison import prepare
        with self.lock:
            require(self.record()['mode'] in {'paused','stopped','idle'},'Tạm dừng gửi mới trước khi chuẩn bị so sánh cục bộ.')
            batch=prepare(self.w,x)
            self.update(stage='L',local_review_batch_id=batch['id'],mode='running',step='review',
                message='Đã tạo bốn bản biến đổi trên máy, không dùng thêm credit. So với video gốc để kiểm phần còn quan sát được.')
            self._queue_reviews();self._thread()
            return self.snapshot()

    def plan_library(self):
        """Dựng toàn bộ phần có thể sinh; từng ô vẫn chịu cổng A/B và ngân sách."""
        w=self.w;covered={t['scenario_id'] for t in w.store.all('task') if t['stage'].startswith('B')}
        existing={t['id'] for t in w.store.all('task')};created=[]
        for s in w.scenarios.values():
            if s.get('feedback_id'):continue
            if s['scenario_id'] in w.config.get('generation_scope',{}).get('excluded_scenario_ids',[]):continue
            if s['route']!='generate_after_reference' or s['scenario_id'] in covered:continue
            for slot in ['REF_A','REF_B']:
                id='C-'+s['scenario_id']+'-'+slot
                if id in existing:continue
                w.new_task(dict(id=id,campaign_id='all_scenarios_v2',scenario_id=s['scenario_id'],reference_slot=slot,method='text_only'))
                created.append(id)
        return dict(created=created,total_library_tasks=sum(t.get('campaign_id')=='all_scenarios_v2' for t in w.store.all('task')),
            pending_real_capture=[s['scenario_id'] for s in w.scenarios.values() if s['route']=='real_capture_first'],
            pending_local_transform=[s['scenario_id'] for s in w.scenarios.values() if s['route']=='local_transform'],
            deferred=[s['scenario_id'] for s in w.scenarios.values() if s['route']=='defer'])

    def answer_reference(self,x):
        with self.lock:
            d=self.w.store.get('decision',x['id']);r=self.w.store.get('reference',d['reference_id'])
            require(d['state']=='pending','Việc này đã được xử lý. Tải lại để xem bước tiếp theo.')
            require(x.get('approved') and str(x.get('reviewer_id','')).strip(),'Cần người thật xác nhận ảnh mẫu.')
            if d.get('needs_upload_permission'):
                require(x.get('upload_allowed') and str(x.get('permission_evidence','')).strip(),'Cần xác nhận quyền gửi ảnh và ghi nguồn quyền dùng; tool không tự cấp quyền.')
                r=self.w.reference_permission(dict(id=r['id'],version=r['version'],reviewer_id=x['reviewer_id'],upload_permission='approved',permission_evidence=x['permission_evidence']))
            self.w.approve_reference(r['id'],r['version'],x['reviewer_id'],'scene_style')
            self._resolve(d['id'],dict(approved_by=x['reviewer_id']))
            self._prepare()
        return self.snapshot()

    def tick(self):
        with self.lock:
            self.w.config=read(self.w.config_path);a=self.record()
            # Poll previously sent jobs even when paused; never create a replacement for an ambiguous submission.
            active=[at for at in self.w.store.all('attempt') if at['state'] in ACTIVE]
            if active:
                for at in active:
                    if at['state']=='submitted_or_unknown' and not at['provider_job_id']:
                        self._need('reconcile_'+at['id'],'reconcile','Cần xác nhận một lần gửi bị gián đoạn','Tool chưa biết Flow đã tạo video hay chưa, nên giữ ngân sách và không tự gửi trùng.',attempt_id=at['id'])
                        continue
                    try:
                        if at['provider']=='flow_managed':
                            result=self.driver.poll(at)
                            self._clear('connection')
                            if result['status']=='completed':self._finish(at,result)
                            elif result['status']!='running':self._need('reconcile_'+at['id'],'reconcile','Flow báo lỗi: cần kiểm chi phí',result.get('message','Giữ nguyên lần gửi để kiểm lại.'),attempt_id=at['id'])
                        elif at['provider']=='gemini_api':
                            from .worker import poll
                            poll(self.w,at['id'])
                    except Invalid as e:self._need('connection','connection','Khôi phục kết nối Flow',str(e))
                self._queue_reviews();return
            self._queue_reviews()
            if a['mode']!='running':return
            if a['stage']=='L':
                batch=self.w.store.get('local_review_batch',a['local_review_batch_id']);ids=batch['clip_ids']
                pending=any(d['state']=='pending' and d.get('clip_id') in ids for d in self.w.store.all('decision'))
                if not pending and batch['status']!='reviewed':
                    batch.update(status='reviewed',reviewed_at=now());self.w.store.put('local_review_batch',batch,batch['version'])
                self.update(step='review',mode='running' if pending else 'paused',message=(
                    'Chờ bạn xem bản biến đổi và so với video gốc. Không gửi Flow trong bước này.' if pending else
                    'Đã lưu nhận xét các bản biến đổi. Không coi biến thể là người mới hoặc tự kế thừa nhãn gốc.'))
                return
            if not self._prepare():return
            tasks=[t for t in self.w.store.all('task') if self.in_stage(t,a['stage']) and (a['stage']!='R' or t.get('feedback_id') in self.active_feedback_ids(a))]
            submitted={at['task_id'] for at in self.w.store.all('attempt')}
            pending=[t for t in tasks if t['id'] not in submitted and not self.w.task_clips(t['id'])]
            # Reference approval blocks only image jobs; lawful text-only preparation may proceed.
            ready=[t for t in pending if not self.w.blockers(t,external=a['provider']!='mock_fixture')]
            if not pending:
                if any(d['kind']=='video' and d['state']=='pending' for d in self.w.store.all('decision')):
                    self.update(step='review',message='Đã tạo và kiểm video. Bạn chỉ cần duyệt các video trong hộp chờ bên dưới.')
                elif a['stage']=='R':
                    self.update(mode='paused',step='review',message='Đã duyệt xong lô hiện tại. Có thể tiếp tục các tình huống còn thiếu.')
                elif a['stage']=='A':
                    self._need('choose_A','choose_A','Chọn cách tạo tốt hơn để chạy lô tiếp','Tool đã tổng hợp kết quả 8 video. Bạn quyết định một lần; tool sẽ tự chuẩn bị 12 video còn lại.')
                    self.update(step='review',message='Lô 8 video đã xong. Chờ quyết định cách tạo để đi tiếp.')
                elif a['stage']=='B' and a['goal']=='all_available':
                    if self.w.expansion_gate()['allowed']:
                        self._clear('review_B')
                        self.update(stage='C',step='preparing',message='Đã đủ đối chứng B được duyệt. Tiếp tục các tình huống còn lại trong trần credit cũ.')
                    else:self._need('review_B','support','Cần hoàn tất duyệt các cặp đối chứng','Chưa đủ video B hợp lệ và ảnh đầu vào đã kiểm; giữ tiến độ trước khi mở rộng.')
                else:
                    self.update(mode='complete',step='complete',message='Đã hoàn tất các video và quyết định duyệt trong lô.')
                return
            if not ready:
                self.update(step='attention',message='Đã chuẩn bị phần tự động. Chỉ còn việc cần bạn xác nhận trong hộp bên dưới.')
                return
            t=ready[0]
            try:
                if a['provider']=='flow_managed':
                    info=self.driver.inspect()
                    if info['state']!='editor_ready':
                        self._need('connection','connection','Nối tab Flow trong Chrome có tài khoản của bạn',info.get('message','Mở Flow trong hồ sơ đang dùng rồi nối tiện ích.'))
                        self.update(step='attention',message='Chờ nối tab Flow đang dùng. Không yêu cầu đăng nhập lại trong Chrome tự động.');return
                    self._clear('connection')
                    self.update(step='generating',message='Đang ghép câu lệnh, kiểm model và đọc báo giá ngay trong Flow.')
                    quote=self.driver.prepare(t)
                    if self.pause_requested:return
                    at=self.w.reserve(t['id'],'flow_managed',quote)
                    try:response=self.driver.submit(t,quote)
                    except Exception:
                        self.w.attempt_state(at['id'],'submitted_or_unknown',reason='Gián đoạn sau khi giữ chỗ; không tự gửi lại.')
                        self._need('reconcile_'+at['id'],'reconcile','Cần kiểm một lần gửi chưa rõ kết quả','Ngân sách giữ nguyên. Tool dừng gửi mới để tránh tính phí hai lần.',attempt_id=at['id']);return
                    self.w.attempt_state(at['id'],'running',response['id'])
                elif a['provider']=='mock_fixture':
                    q=dict(model=MODEL,outputs=t['outputs_per_request'],request_hash=self.w.request_hash(t),verified=True,fixture=True,per_output_credits=0,per_output_usd=0,evidence='LOCAL FIXTURE ONLY')
                    run_one(self.w,t['id'],'mock_fixture',q)
                else:
                    # API has no live quote endpoint. A documented user-confirmed price envelope is required once.
                    rate=self.w.config.get('verified_api_output_usd_per_second')
                    require(rate is not None and self.w.config.get('api_price_evidence'),'Cần xác nhận giá API hiện hành một lần; không dùng giá đoán để tự chi tiền.')
                    q=dict(model=MODEL,outputs=1,request_hash=self.w.request_hash(t),verified=True,per_output_credits=0,
                           per_output_usd=float(rate)*t['duration_s'],evidence=self.w.config['api_price_evidence'])
                    run_one(self.w,t['id'],'gemini_api',q)
                self.update(step='generating',message='Đã gửi video. Tool đang theo dõi để tự tải, kiểm và đưa bạn duyệt.')
                self._queue_reviews()
            except Invalid as e:
                why=str(e);budget='trần' in why or 'ngân sách' in why
                self._need('budget' if budget else 'connection','budget' if budget else 'connection',
                           'Ngân sách còn lại chưa đủ cho video tiếp' if budget else 'Cần hoàn tất kết nối dịch vụ',why)
                self.update(step='attention',message=why)

    def _finish(self,at,result):
        for i,path in enumerate(result['paths']):
            asset_id=f'{result["asset_id"]}:{i}'
            if asset_id in self.w.store.get('attempt',at['id'])['provider_asset_ids']:continue
            self.w.import_clip(dict(path=path,origin='synthetic_provider',task_id=at['task_id'],attempt_id=at['id'],provider_asset_id=asset_id,
                                   mapping_evidence='Flow DOM result card ID uniquely matched to submitted attempt'))
        current=self.w.store.get('attempt',at['id'])
        t=self.w.store.get('task',at['task_id'])
        require(len(current['result_ids'])==t['outputs_per_request'],'Flow trả số video khác dự kiến. Giữ toàn bộ kết quả để đối soát chi phí.')
        self.w.reconcile(dict(attempt_id=at['id'],outcome='downloaded',reviewer_id='automation',
            evidence='Tải đúng result card; ghi chi bảo thủ theo quote, chờ xác minh usage',charged_credits=at['reserved_credits'],charged_usd=at['reserved_usd']))
        self._clear('runtime_error')

    def _queue_reviews(self):
        a=self.record();processed=set(a['processed_clips'])
        reviews={r['clip_id']:r for r in self.w.store.all('review')}
        local_ids={cid for b in self.w.store.all('local_review_batch') for cid in b['clip_ids']}
        for c in self.w.store.all('clip'):
            # Historical local demo is not a new generation, and does not obstruct the production inbox.
            local=c['id'] in local_ids and c['origin']=='synthetic_corruption'
            if not c.get('attempt_id') and not local:continue
            r=reviews.get(c['id'])
            if r and r['reviewer_type']=='human' and r['decision']!='needs_review':
                self._clear('video_'+c['id']);continue
            if c['id'] not in processed:
                pack=create_pack(self.w,c['id'])
                proposal=dict(id='auto_'+c['id'],clip_id=c['id'],reviewer_type='machine',reviewer_id='local_technical_checks',
                    proposed_observed_action='unknown',prompt_match='unknown',evidence=[],task_eligibility={},valid_intervals={},
                    note='Đã kiểm giải mã và chuẩn bị bằng chứng. Chưa có mô hình đọc nội dung được kết nối; cần bạn xác nhận điều nhìn thấy.',
                    uncertainty='Không suy hành động từ câu lệnh đã gửi.',label_origin='synthetic_machine_proposal',observer_O=None,self_reported_KSS=None,
                    review_pack=pack['path'])
                self.w.store.put('proposal',proposal,0)
                processed.add(c['id'])
            t=self.w.store.get('task',c['task_id']) if c.get('task_id') else None
            title=self.w.scenarios[t['scenario_id']]['title_vi'] if t else 'Kiểm mắt khi giảm chi tiết ảnh'
            quality_warnings=[f['message'] for f in c.get('generation_warnings',[])
                if f.get('reviewer_type')=='codex_assisted' and f.get('message')]
            why='Tool đã tải và kiểm tệp. Bạn xác nhận nội dung thực thấy; chưa kiểm đúng ảnh đầu vào mô hình thì video vẫn chưa vào danh mục học.'
            if local:
                params=c['parameters'];scenario=c['scenario_id']
                if scenario=='Q10':
                    scale=params['scale'];size=c['technical']['dimensions'][0]
                    why=f'Bản cục bộ: giảm ảnh từ {size[0]}×{size[1]} xuống {round(size[0]*scale)}×{round(size[1]*scale)} rồi phóng lại để dễ so. '
                elif scenario=='Q08':
                    why=f'Bản cục bộ: dịch ảnh ngẫu nhiên tối đa {params["max_translation_px"]} điểm ảnh mỗi chiều, cùng chuỗi dịch cho cả cặp nguồn. Đây là rung ảnh có tham số, không phải mô phỏng rung camera vật lý. '
                else:
                    why=f'Bản cục bộ: bỏ một khung hình trong mỗi {params["drop_every"]} khung (đã bỏ {len(c["dropped_source_frames"])} khung). Giữ thời gian gốc, không bù khung. Các khoảng mất ảnh được đánh dấu; không nối nhãn qua đó hoặc kết luận thời gian chớp từ phần đã mất. '
                why+='Không tạo chi tiết mới, không mô phỏng chính xác camera NoIR. Mở video gốc bên dưới; nếu chưa nhìn rõ thì giữ chưa chắc hoặc không chọn vùng đó. Không kế thừa nhãn đã duyệt của bản gốc.'
            if quality_warnings:why+=' Lưu ý do trợ lý quan sát: '+' '.join(quality_warnings)
            self._need('video_'+c['id'],'video','Xem và duyệt video vừa tạo',
                       why,clip_id=c['id'],requested_title=title,technical_passed=c['technical']['passed'],
                       warnings=c['technical']['warnings']+quality_warnings,review_version=r['version'] if r else 0,
                       **(dict(parent_clip_id=c['parent_clip_id'],local_transform=True) if local else {}))
        self.update(processed_clips=sorted(processed))

    def review(self,x):
        a=self.record();c=self.w.store.get('clip',x['clip_id'])
        decision=x.get('decision','needs_review')
        existing=next((r for r in self.w.store.all('review') if r['clip_id']==c['id']),None)
        note=x.get('note','')
        body=dict(clip_id=c['id'],version=int(x.get('version',existing['version'] if existing else 0)),reviewer_type='human',
                  reviewer_id=a['reviewer_id'] or x.get('reviewer_id',''),note=note,decision=decision,
                  viewed=bool(x.get('viewed')),confirmed=decision!='needs_review',observed_action=x.get('observed_action','unknown'),
                  prompt_match=x.get('prompt_match','unknown'),evidence=x.get('evidence',[]),
                  appearance_realism=x.get('appearance_realism',existing.get('appearance_realism','unknown') if existing else 'unknown'),
                  task_eligibility=x.get('task_eligibility',{}),valid_intervals=x.get('valid_intervals',{}),
                  crop_contract_verified=bool(x.get('crop_contract_verified')),uncertainty=x.get('uncertainty','unknown'),
                  severe_artifacts=bool(x.get('severe_artifacts')))
        if decision in ACCEPTED:
            require(body['viewed'],'Xem video ở tốc độ gốc rồi xác nhận đã xem.')
        result=self.w.save_review(body)
        if decision!='needs_review':self._clear('video_'+c['id'])
        if decision in ACCEPTED and body['crop_contract_verified']:
            exported=self.w.export();self.update(last_export=exported)
        self._queue_reviews()
        return result

    def choose_A(self,x):
        result=self.w.decide_A(x['method'],self.record()['reviewer_id'],x['reason'])
        self._resolve('choose_A',dict(method=x['method'],reviewer_id=self.record()['reviewer_id']))
        self.update(stage='B',step='preparing',message='Đang chuẩn bị 12 video có các cặp đối chứng.')
        self._prepare()
        return result

    def snapshot(self):
        a=self.record();tasks=self.w.store.all('task');attempts=self.w.store.all('attempt')
        stage_ids={t['id'] for t in tasks if self.in_stage(t,a['stage']) and (a['stage']!='R' or t.get('feedback_id') in self.active_feedback_ids(a))}
        stage_attempts=[at for at in attempts if at['task_id'] in stage_ids]
        videos=[c for c in self.w.store.all('clip') if c.get('attempt_id')]
        stage_videos=[c for c in videos if c['task_id'] in stage_ids]
        local_videos=[c for c in self.w.store.all('clip') if c.get('local_review_batch_id')]
        if a['stage']=='L':
            stage_videos=[c for c in local_videos if c.get('local_review_batch_id')==a.get('local_review_batch_id')]
            stage_ids={c['id'] for c in stage_videos}
        decisions=[d for d in self.w.store.all('decision') if d['state']=='pending']
        reviews={r['clip_id']:r for r in self.w.store.all('review')}
        # Reference decisions appear when preparation reaches them; technical diagnostics remain collapsed.
        return dict(automation=a,decisions=decisions,costs=self.w.costs(),
            progress=dict(planned=len(stage_ids),submitted=len(stage_videos) if a['stage']=='L' else len({at['task_id'] for at in stage_attempts}),
                downloaded=len(stage_videos),reviewed=sum(c['id'] in reviews and reviews[c['id']]['reviewer_type']=='human' and reviews[c['id']]['decision']!='needs_review' for c in stage_videos)),
            results=[dict(id=c['id'],decision=c['decision'],duration_s=c['technical']['duration_s'],fixture=c['fixture']) for c in videos+local_videos],
            has_sources=bool(self.w.store.all('source')),has_references=bool(self.w.store.all('reference')),
            campaign=dict(enabled=a['goal']=='all_available',planned=sum(t['stage'].startswith(('A','B','R')) or t.get('campaign_id')=='all_scenarios_v2' for t in tasks),submitted=len(attempts),downloaded=len(videos),local_transforms=len(local_videos)))

    def close(self):self.stop_event.set()
