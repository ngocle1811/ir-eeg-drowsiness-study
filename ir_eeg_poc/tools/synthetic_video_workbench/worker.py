"""Worker không gửi lại tự động các lần gửi chưa rõ; polling không tạo job mới."""
from .providers import adapter
from .storage import require, Invalid


def poll(w,attempt_id):
    if attempt_id=='@flow/diagnostics':
        from flask import current_app
        bridge=current_app.extensions['ir_flow_bridge']
        with bridge.lock:
            return dict(status=bridge.status(),commands=[dict(id=c['id'],op=c['op'],state=c['state'],error=c.get('error'),
                result_id=(c.get('result') or {}).get('id') if isinstance(c.get('result'),dict) else None) for c in list(bridge.commands.values())[-12:]])
    if attempt_id=='@flow/connection':
        return refresh_flow_connection(w)
    if attempt_id=='@flow/inspect':
        from flask import current_app
        return current_app.extensions['ir_flow_bridge'].request('inspect',timeout=90)
    a=w.store.get('attempt',attempt_id)
    require(a['state'] in {'running','submitted_or_unknown'},'Chỉ kiểm lần gửi chưa kết thúc.')
    require(a['provider_job_id'],'Chưa có mã dịch vụ; cần người dùng đối soát ánh xạ.')
    require(w.config['external_execution_enabled'],'Kết nối ngoài đang tắt.')
    t=w.store.get('task',a['task_id'])
    p=adapter(w,a['provider'])
    if a['provider']=='gemini_api':
        response=p.status(a['provider_job_id'])
        if response.get('status') not in {'completed','succeeded'}:
            if response.get('status') in {'failed','cancelled'}:
                w.attempt_state(a['id'],'submitted_or_unknown',reason='Provider báo lỗi/hủy; chi phí cần đối soát, không giả định hoàn tiền.')
            return dict(attempt_id=a['id'],status=response.get('status','unknown'))
        paths=p.download(response,a['id'])
    elif a['provider']=='flow_browser':
        paths=p.download(a['provider_job_id'],a['id'])
    else:
        raise Invalid('Bộ nối này cần nhập/đối soát thủ công, không có polling.')
    for i,path in enumerate(paths):
        asset_id=f'{a["provider_job_id"]}:{i}'
        if asset_id in a['provider_asset_ids']: continue
        w.import_clip(dict(path=str(path),origin='synthetic_provider',task_id=t['id'],attempt_id=a['id'],
                           provider_asset_id=asset_id,mapping_evidence='GET completed result for stored provider job ID'))
    a=w.store.get('attempt',a['id'])
    require(len(a['result_ids'])==t['outputs_per_request'],'Số đầu ra khác báo giá. Đã giữ mọi tệp; cần đối soát chi phí, không tự gửi lại.')
    w.reconcile(dict(attempt_id=a['id'],outcome='downloaded',reviewer_id='worker_poll',
                     evidence='Stored job result; conservatively book quote pending verified usage',
                     charged_credits=a['reserved_credits'],charged_usd=a['reserved_usd']))
    return dict(attempt_id=a['id'],status='downloaded',clip_ids=a['result_ids'])


def refresh_flow_connection(w):
    """Nạp lại đúng bộ nối đang phát triển, giữ phiên ghép nối, không xuất mã bí mật.

    Chỉ dùng qua API nội bộ có CSRF khi chưa có lần gửi đang chạy. Không nhận tên
    module/tệp từ đầu vào. Tránh buộc người dùng ghép nối lại sau sửa mã server.
    """
    from flask import current_app
    import importlib
    from . import extension_bridge
    require(not any(a['state'] in {'submitting','submitted_or_unknown','running'} for a in w.store.all('attempt')),
            'Đang có lần gửi; chưa nạp lại bộ nối.')
    bridge=current_app.extensions['ir_flow_bridge']
    auto=current_app.extensions['ir_automation']
    with auto.lock,bridge.condition:
        module=importlib.reload(extension_bridge)
        bridge.__class__=module.ExtensionBridge
        auto.driver.__class__=module.ExtensionFlow
        return dict(bridge.status(),paired=bool(bridge.token or getattr(bridge,'token_hash',None)),
                    seconds_since_heartbeat=round(__import__('time').monotonic()-bridge.last_seen,1) if bridge.last_seen else None)
