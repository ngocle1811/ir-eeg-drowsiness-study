import io
import json
import secrets
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, request, jsonify, render_template, send_file, abort, url_for, redirect
from PIL import Image, ImageDraw

from . import media
from .storage import Invalid, Conflict, require, ident, read, sha
from .providers import provider_status, run_one, FlowBrowser


def create_app(w, review_only=False):
    app=Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=256*1024*1024,JSON_AS_ASCII=False,TEMPLATES_AUTO_RELOAD=True)
    app.json.ensure_ascii=False
    token=secrets.token_urlsafe(32)
    app.jinja_env.globals['static_asset']=lambda filename:url_for(
        'static',filename=filename,v=sha(Path(app.static_folder)/filename)[:12])
    from .automation import Automation
    from .extension_bridge import ExtensionBridge,ExtensionFlow
    bridge=ExtensionBridge(w)
    automation=Automation(w,driver=ExtensionFlow(w,bridge),background=not review_only)
    app.extensions['ir_automation']=automation
    app.extensions['ir_flow_bridge']=bridge
    if not review_only and any(d['id']=='connection' and d['state']=='pending' for d in w.store.all('decision')):
        automation._need('connection','connection','Nối tab Flow trong Chrome có tài khoản Pro',bridge.status()['message'])
    translations={'draft':'Bản nháp','blocked_reference':'Thiếu điều kiện tham chiếu','ready':'Sẵn sàng',
       'submitting':'Đang gửi','submitted_or_unknown':'Đã gửi / chưa rõ kết quả','running':'Đang chạy',
       'downloaded':'Đã tải','technical_checked':'Đã kiểm kỹ thuật','technical_failed':'Chưa đạt kiểm kỹ thuật',
       'review_pending':'Chờ nhận xét','reviewed':'Đã có nhận xét','exported':'Đã xuất','failed':'Lỗi','cancelled':'Đã hủy',
       'needs_review':'Cần xem tiếp','proposed_useful':'Máy đề xuất có ích','accepted_by_human':'Người duyệt đồng ý',
       'partial_accept':'Chỉ dùng một phần','rejected':'Loại','unknown':'Chưa rõ','approved':'Đã có quyền',
       'denied':'Không cho tải lên','train':'Phần học','development':'Phần phát triển','held_out':'Người giữ lại',
       'final_test':'Kiểm tra cuối','drozy_reference':'DROZY tham khảo','target_camera':'Camera đích thật',
       'local_fixture':'Dữ liệu thử','other_real':'Nguồn thật khác','mock_fixture':'Video thử phần mềm',
       'local_import_unverified':'Nguồn sinh chưa xác minh','real_source_demo':'Video thật để thử công cụ',
       'synthetic_provider':'Video sinh có ánh xạ','synthetic_corruption':'Biến đổi lỗi có tham số'}
    app.jinja_env.filters['status_vi']=lambda value:translations.get(value,value)

    @app.before_request
    def local_only():
        w.config=read(w.config_path)
        host=urlsplit('http://'+request.host).hostname
        if host not in {'127.0.0.1','localhost'}: abort(403)
        if review_only and request.method=='POST' and not request.path.startswith('/api/action/comparison_'):
            return jsonify(error='Máy chủ này chỉ dùng duyệt hai luồng; hàng đợi sinh được giữ nguyên.'),403
        if request.path.startswith('/bridge/'):
            import re
            eid=request.headers.get('X-IR-Extension-Id','')
            origin=request.headers.get('Origin')
            if request.method=='OPTIONS':return '',204
            if not re.fullmatch(r'[a-p]{32}',eid):abort(403)
            if origin and origin!='chrome-extension://'+eid:abort(403)
            if request.path!='/bridge/pair':
                bridge.auth(request.headers.get('Authorization','').removeprefix('Bearer '),eid)
            return None
        if request.method=='POST' or request.path=='/api/session':
            origin=request.headers.get('Origin')
            if origin and origin!='http://'+request.host: abort(403)
            if request.headers.get('Sec-Fetch-Site')=='cross-site': abort(403)
        if request.method=='POST' and request.headers.get('X-Workbench-Token')!=token:
            return jsonify(code='stale_session',error='Phiên trang cần được nối lại trước khi lưu.'),403

    @app.after_request
    def bridge_cors(response):
        if request.path=='/' or request.path.startswith(('/api/','/static/')):
            response.headers['Cache-Control']='no-store'
            response.headers['Pragma']='no-cache'
            response.headers['Expires']='0'
        response.headers['X-Content-Type-Options']='nosniff'
        origin=request.headers.get('Origin','')
        if request.path.startswith('/bridge/') and origin.startswith('chrome-extension://'):
            response.headers['Access-Control-Allow-Origin']=origin
            response.headers['Access-Control-Allow-Headers']='Content-Type, Authorization, X-IR-Extension-Id'
            response.headers['Access-Control-Allow-Methods']='POST, OPTIONS'
            response.headers['Vary']='Origin'
        return response

    @app.get('/api/session')
    def session():
        return jsonify(token=token)

    @app.errorhandler(Invalid)
    def invalid(e): return jsonify(error=str(e)),409 if isinstance(e,Conflict) else 400

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    @app.errorhandler(TypeError)
    def malformed(e): return jsonify(error='Dữ liệu nhập không hợp lệ: '+str(e)),400

    import av
    @app.errorhandler(av.error.FFmpegError)
    def decode_error(e): return jsonify(error='Không giải mã được tệp. Kiểm đúng định dạng/video; bản gốc và nhận xét đã lưu được giữ nguyên.'),400

    @app.get('/')
    def index():
        if review_only: return redirect('/comparison')
        if not request.args.get('tab'):
            return render_template('home.html',token=token,auto=automation.snapshot(),s=w.state(),scenarios=w.scenarios)
        section=request.args.get('tab','sources')
        require(section in {'sources','references','queue','review','datasets','costs'},'Không có màn hình này.')
        state=w.state()
        clip=next((c for c in state['clip'] if c['id']==request.args.get('clip')),state['clip'][0] if state['clip'] else None)
        review=next((r for r in state['review'] if clip and r['clip_id']==clip['id']),{})
        return render_template('index.html',s=state,tab=section,token=token,providers=provider_status(w),
                               scenarios=w.scenarios,clip=clip,review=review,history=w.store.history('review'))

    @app.get('/api/state')
    def state(): return jsonify(w.state())

    @app.get('/comparison')
    def comparison_page():
        return render_template('comparison.html', token=token, run_id=w.config['run_id'])

    @app.get('/api/comparison')
    def comparison_state():
        from .comparison import Comparison
        return jsonify(rows=Comparison(w).manifest())

    @app.get('/api/comparison/detail/<clip_id>')
    def comparison_detail(clip_id):
        from .comparison import Comparison,frame_digest
        rows=[r for r in Comparison(w).manifest() if r['clip_id']==clip_id]
        require(rows, 'Không có clip.')
        return jsonify(rows=rows, extractions=[dict(e,frames_sha256=frame_digest(e['frames'])) for e in w.store.all('extraction') if e['clip_id']==clip_id])

    @app.get('/comparison-input/<extraction_id>/<int:frame_index>/<int:eye>')
    def comparison_input(extraction_id,frame_index,eye):
        extraction=w.store.get('extraction',extraction_id)
        row=next((r for r in extraction['frames'] if r['frame_index']==frame_index),None)
        require(row and 0<=eye<len(row.get('input_images',[])), 'Chưa có ảnh đầu vào.')
        item=row['input_images'][eye]
        path=w.allowed(item['path'])
        require(sha(path)==item['sha256'], 'Ảnh đầu vào đã đổi.')
        return send_file(path,mimetype='image/png')

    @app.get('/comparison-overlay/<extraction_id>/<int:frame_index>')
    def comparison_overlay(extraction_id,frame_index):
        extraction=w.store.get('extraction',extraction_id)
        row=next((r for r in extraction['frames'] if r['frame_index']==frame_index),None)
        require(row and row.get('coordinate_system')=='source_pixels', 'Chưa có điểm trong hệ ảnh gốc.')
        clip=w.store.get('clip',extraction['clip_id'])
        require(sha(clip['path'])==extraction['clip_sha256'],'Nguồn đã đổi.')
        img,_=media.frame_at(clip['path'],frame_index)
        draw=ImageDraw.Draw(img)
        for i,(x,y) in enumerate(row.get('points') or []):
            draw.ellipse((x-3,y-3,x+3,y+3),outline='red',width=2)
            draw.text((x+4,y),str(i),fill='red')
        out=io.BytesIO();img.save(out,format='PNG');out.seek(0)
        return send_file(out,mimetype='image/png')

    @app.get('/api/providers')
    def providers(): return jsonify(provider_status(w))

    @app.get('/api/automation')
    def auto_state():
        connection=bridge.status()
        if connection['state']=='editor_ready':automation._clear('connection')
        return jsonify(dict(automation.snapshot(),connection={k:connection[k] for k in ['state','message','seconds_since_heartbeat'] if k in connection},flow_verification=w.config.get('flow',{}).get('live_verification')))

    @app.post('/api/auto/<action>')
    def auto_action(action):
        x=request.get_json(force=True)
        if action=='start':return jsonify(automation.start(x))
        if action=='prepare':return jsonify(automation.prepare())
        if action=='feedback_pair':return jsonify(automation.feedback_pair(x))
        if action=='continue_feedback':return jsonify(automation.continue_feedback(x))
        if action=='activate_feedback':return jsonify(automation.activate_feedback(x))
        if action=='local_comparison':return jsonify(automation.local_comparison(x))
        if action=='plan_all':
            automation.update(goal='all_available')
            plan=automation.plan_library()
            return jsonify(dict(automation.prepare(),campaign_plan=plan))
        if action=='pause':return jsonify(automation.pause())
        if action=='stop':return jsonify(automation.pause(stopped=True))
        if action=='resume':return jsonify(automation.resume())
        if action=='reference':return jsonify(automation.answer_reference(x))
        if action=='review':return jsonify(automation.review(x))
        if action=='choose_A':return jsonify(automation.choose_A(x))
        if action=='connect':
            pairing=bridge.pairing()
            return jsonify(dict(pairing,state='pairing_required'))
        if action=='connection_status':
            info=bridge.status()
            if info['state']=='editor_ready':automation._clear('connection')
            return jsonify(info)
        if action=='inspect_flow':return jsonify(bridge.request('inspect',timeout=90))
        if action=='configure_flow':
            require(not any(a['state'] in {'submitting','submitted_or_unknown','running'} for a in w.store.all('attempt')),'Đang có lần gửi; chưa thay thiết lập.')
            return jsonify(bridge.request('configure',x,timeout=90))
        if action=='prepare_flow':
            t=w.store.get('task',x['task_id'])
            errors=w.blockers(t,external=True)
            require(not errors,'\n'.join(errors))
            return jsonify(automation.driver.prepare(t))
        if action=='verify_download':
            require(not any(a['state'] in {'submitting','submitted_or_unknown','running'} for a in w.store.all('attempt')),'Đang có lần gửi; chưa dùng video cũ để kiểm.')
            import re,base64
            asset_id=x.get('asset_id','')
            require(re.fullmatch(r'[0-9a-f-]{36}',asset_id),'Mã video cũ không hợp lệ.')
            from .flow_downloads import download
            return jsonify(dict(download(w,bridge,asset_id,{'result_mode':'flow_edit_route'},verification=True),new_generation=False))
        if action=='recover_flow_download':
            from .flow_downloads import download
            from .core import ACTIVE
            from .storage import now
            a=w.store.get('attempt',x['attempt_id']);t=w.store.get('task',a['task_id'])
            require(a['provider']=='flow_managed' and a['state']=='submitted_or_unknown','Chỉ nối lại lần gửi Flow chưa rõ kết quả.')
            require(not any(v['id']!=a['id'] and v['state'] in ACTIVE for v in w.store.all('attempt')),'Có lần gửi khác chưa kết thúc.')
            require(x.get('request_hash')==a['request_hash']==w.request_hash(t),'Yêu cầu đã đổi; chưa nối video.')
            require(x.get('mapping_evidence') and x.get('reviewer_id'),'Cần bằng chứng đã xác minh đúng video, không đoán theo thứ tự.')
            asset=x.get('asset_id','');snapshot=bridge.request('inspect')
            require((snapshot.get('viewer') or {}).get('id')==asset,'Mở đúng trang video đã xác minh trước khi nối.')
            recovery=dict(id=a['id'],asset_id=asset,attempt_id=a['id'],request_hash=a['request_hash'],mapping_evidence=x['mapping_evidence'],reviewer_id=x['reviewer_id'],at=now())
            previous=next((v for v in w.store.all('flow_recovery') if v['id']==a['id']),None)
            if previous:require(previous['asset_id']==asset,'Lần đối soát đã nối mã khác; giữ nguyên để kiểm.')
            else:w.store.put('flow_recovery',recovery,0)
            result=download(w,bridge,asset,{'result_mode':'flow_edit_route'},verification=True)
            if result['status']!='completed':return jsonify(result)
            info=result.get('media') or media.technical_check(result['paths'][0])
            require(info['dimensions']==[[1280,720]] and 7<=info['duration_s']<=9,'Video nối lại không khớp 720p / khoảng 8 giây.')
            key=asset+':0'
            if key not in w.store.get('attempt',a['id'])['provider_asset_ids']:
                w.import_clip(dict(path=result['paths'][0],origin='synthetic_provider',task_id=t['id'],attempt_id=a['id'],provider_asset_id=key,mapping_evidence=x['mapping_evidence']))
            w.reconcile(dict(attempt_id=a['id'],outcome='downloaded',provider_job_id=asset,reviewer_id=x['reviewer_id'],evidence=x['mapping_evidence'],charged_credits=a['reserved_credits'],charged_usd=a['reserved_usd']))
            automation._clear('reconcile_'+a['id']);automation._queue_reviews()
            return jsonify(dict(status='downloaded',asset_id=asset,clip_ids=w.store.get('attempt',a['id'])['result_ids']))
        if action=='recover_flow_view':
            a=w.store.get('attempt',x['attempt_id'])
            require(a['provider']=='flow_managed' and a['state']=='submitted_or_unknown','Chỉ xem kết quả của lần gửi cần đối soát.')
            snapshot=bridge.request('inspect')
            panels=[p for p in snapshot.get('panels',[]) if p['tag']=='flow-video-tile' and p['selector']==x.get('selector')]
            require(len(panels)==1,'Ô video đã đổi; đọc lại giao diện trước khi mở.')
            return jsonify(bridge.request('configure',dict(actions=[dict(kind='option',selector=panels[0]['selector'],expected_label=panels[0]['text'])])))
        if action=='export':return jsonify(w.export())
        raise Invalid('Không có thao tác tự động này.')

    @app.route('/bridge/<action>',methods=['POST','OPTIONS'])
    def extension_action(action):
        x=request.get_json(force=True)
        if action=='pair':
            require(x.get('extension_id')==request.headers.get('X-IR-Extension-Id'),'Không khớp tiện ích cần ghép nối.')
            return jsonify(bridge.pair(x))
        if action=='heartbeat':return jsonify(bridge.heartbeat(x))
        if action=='result':return jsonify(bridge.result(x))
        if action=='disconnect':bridge.disconnect();return jsonify(disconnected=True)
        raise Invalid('Không có lệnh cầu nối này.')

    @app.get('/download/flow-extension.zip')
    def extension_download():
        import zipfile
        memory=io.BytesIO()
        folder=Path(__file__).with_name('chrome_extension')
        with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
            for p in folder.iterdir():
                if p.is_file():z.write(p,p.name)
        memory.seek(0)
        return send_file(memory,mimetype='application/zip',as_attachment=True,download_name='XuongIR-KetNoiFlow.zip')

    @app.post('/api/action/<action>')
    def action(action):
        x=request.get_json(force=True)
        return jsonify(dispatch(w,action,x))

    @app.post('/api/upload')
    def upload():
        f=request.files.get('file')
        require(f is not None,'Chọn tệp video/ảnh.')
        suffix=Path(f.filename or '').suffix.lower()
        require(suffix in {'.mp4','.mkv','.mov','.avi','.webm','.png','.jpg','.jpeg'},'Định dạng tệp chưa hỗ trợ.')
        path=w.root/'uploads'/(ident('upload')+suffix);path.parent.mkdir(exist_ok=True)
        f.save(path)
        return jsonify(path=str(path))

    @app.get('/media/<kind>/<id>')
    def asset(kind,id):
        require(kind in {'source','clip','reference','package'},'Sai loại tài sản.')
        r=w.store.get(kind,id)
        return send_file(w.allowed(r['path']),conditional=True,as_attachment=kind=='package')

    @lru_cache(maxsize=32)
    def decoded(kind,id,index):
        r=w.store.get(kind,id)
        if kind=='source': mapping=w.source_mapping(r)
        else: mapping=None
        return media.frame_at(r['path'],index,mapping)

    @app.get('/api/frame-info/<kind>/<id>')
    def frame_info(kind,id):
        require(kind in {'source','clip'},'Sai loại nguồn.')
        _,entry=decoded(kind,id,int(request.args.get('index',0)))
        return jsonify(entry)

    @app.get('/frame/<kind>/<id>')
    def frame(kind,id):
        require(kind in {'source','clip'},'Sai loại nguồn.')
        index=int(request.args.get('index',0))
        image,entry=decoded(kind,id,index)
        image=image.copy()
        crop=request.args.get('crop')
        if kind=='clip' and crop:
            c=w.store.get('clip',id)
            contract=c.get('crop_contract')
            require(contract,'Chưa cấu hình vùng ảnh đầu vào mô hình.')
            if contract['method']=='fixed_boxes':
                box=contract['boxes'].get(crop)
                require(box,'Chưa có vùng này trong hợp đồng cắt.')
                x,y,bw,bh=box;image=image.crop((x,y,x+bw,y+bh))
            if contract['channel_policy']=='pipeline_grayscale': image=image.convert('L')
            if contract.get('output_size'): image=image.resize(tuple(contract['output_size']),Image.Resampling.BILINEAR)
        out=io.BytesIO();image.save(out,format='PNG');out.seek(0)
        return send_file(out,mimetype='image/png')

    return app


def dispatch(w,action,x):
    if action.startswith('comparison_'):
        from .comparison import Comparison
        comparison=Comparison(w)
        methods={'comparison_pipeline':comparison.pipeline,'comparison_annotation':comparison.annotate,
                 'comparison_input_review':comparison.input_review,'comparison_extraction':comparison.extraction,
                 'comparison_generation_need':comparison.generation_need}
        if action=='comparison_export': return comparison.export()
        if action=='comparison_manifest': return dict(rows=comparison.manifest())
        require(action in methods,'Không có thao tác so sánh.')
        return methods[action](x)
    if action=='continue_feedback':
        from .automation import Automation
        return Automation(w,background=False).continue_feedback(x)
    if action=='feedback_pair':
        from .automation import Automation
        return Automation(w,background=False).feedback_pair(x)
    if action=='demo_sources': return w.import_demo_sources()
    if action=='add_root': return dict(path=w.add_root(x['path']))
    if action=='source': return w.add_source(x)
    if action=='catalog': return w.import_catalog(x['path'])
    if action=='source_policy': return w.source_policy(x)
    if action=='hardware': return w.hardware(x)
    if action=='held_out': return w.held_out(x['subject_ids'])
    if action=='extract': return w.extract(x['source_id'],int(x['index']),x.get('role','scene_style'))
    if action=='image_reference': return w.image_reference(x['source_id'],x.get('role','scene_style'))
    if action=='candidates': return w.candidates(x['source_id'],x.get('start',0),x.get('end',10),x.get('step',1),x.get('limit',12))
    if action=='approve_reference': return w.approve_reference(x['id'],x['version'],x['reviewer_id'],x['role'],x.get('first_frame_confirmed',False))
    if action=='reference_permission': return w.reference_permission(x)
    if action=='select_scene_reference': return w.select_scene_reference(x)
    if action=='adapt_reference': return w.adapt_reference(x)
    if action=='profile': return w.profile(x)
    if action=='new_task': return w.new_task(x)
    if action=='prompt': return w.build_prompt(x['task_id'],x['profile_id'],x.get('reference_ids',[]),x.get('method'),x.get('version'))
    if action=='revise_prompt': return w.revise_prompt(x)
    if action=='package': return w.export_package(x['task_id'])
    if action=='batch': return w.update_batch(x)
    if action=='reserve': return w.reserve(x['task_id'],x['provider'],x['quote'])
    if action=='reconcile': return w.reconcile(x)
    if action=='refund': return w.refund(x)
    if action=='import_clip': return w.import_clip(x)
    if action=='review': return w.save_review(x)
    if action=='crop': return w.set_crop(x)
    if action=='decide_A': return w.decide_A(x['method'],x['reviewer_id'],x['reason'])
    if action=='export': return w.export()
    if action=='recover': return w.recover()
    if action=='run_one': return run_one(w,x['task_id'],x['provider'],x['quote'])
    if action=='flow_probe': return FlowBrowser(w).probe()
    if action=='quote':
        t=w.store.get('task',x['task_id'])
        return dict(model=t['model'],request_hash=w.request_hash(t),outputs=t['outputs_per_request'],verified=bool(x.get('verified')),
                    per_output_credits=float(x.get('per_output_credits',0)),per_output_usd=float(x.get('per_output_usd',0)),
                    live_quote_text=x.get('live_quote_text'),evidence=x.get('evidence'),fixture=bool(x.get('fixture')))
    if action=='create_review_pack':
        from .review import create_pack
        return create_pack(w,x['clip_id'])
    if action=='import_proposal':
        from .review import import_proposal
        return import_proposal(w,x)
    if action=='transform':
        from .transforms import transform_clip
        return transform_clip(w,x)
    if action=='poll':
        from .worker import poll
        return poll(w,x['attempt_id'])
    raise Invalid('Không có thao tác: '+action)
