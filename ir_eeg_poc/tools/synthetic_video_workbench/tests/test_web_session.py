"""Regression checks for stale page sessions, cached assets and review drafts."""
import json
import re
import threading
from contextlib import contextmanager

from flask import jsonify, request
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from ir_eeg_poc.tools.synthetic_video_workbench.tests.test_workbench import w, import_local
from ir_eeg_poc.tools.synthetic_video_workbench.web import create_app


@contextmanager
def serve_fixture(app):
    server = make_server('127.0.0.1', 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        app.extensions['ir_automation'].close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_session_refresh_rejects_before_action_and_caches_no_page_tokens(w):
    app = create_app(w)
    client = app.test_client()
    page = client.get('/')
    token = json.loads(re.search(r'window.WB_TOKEN=(.*?);', page.text)[1])
    assert page.headers['Cache-Control'] == 'no-store'
    scripts = re.findall(r'<script src="([^"]+)"', page.text)
    assert any('/static/session.js?v=' in url for url in scripts)
    assert all('?v=' in url for url in scripts)
    for url in scripts:
        assert client.get(url).headers['Cache-Control'] == 'no-store'
    old = client.post('/api/auto/pause', json={}, headers={'X-Workbench-Token': 'old-page'})
    assert old.status_code == 403 and old.json['code'] == 'stale_session'
    assert w.store.get('automation', 'main')['mode'] == 'idle'
    session = client.get('/api/session')
    assert session.json['token'] == token and session.headers['Cache-Control'] == 'no-store'
    assert session.headers['X-Content-Type-Options'] == 'nosniff'
    accepted = client.post('/api/auto/pause', json={}, headers={'X-Workbench-Token': session.json['token']})
    assert accepted.status_code == 200
    assert w.store.get('automation', 'main')['mode'] == 'paused'


def test_refresh_never_grants_an_external_origin_a_session_or_write(w):
    app = create_app(w)
    client = app.test_client()
    token = client.get('/api/session').json['token']
    for headers in [{'Origin': 'https://external.invalid'}, {'Sec-Fetch-Site': 'cross-site'}]:
        assert client.get('/api/session', headers=headers).status_code == 403
        response = client.post('/api/auto/pause', json={}, headers={**headers, 'X-Workbench-Token': token})
        assert response.status_code == 403
        assert response.json is None  # A foreign origin is never reported as a refreshable session.
    assert client.get('/api/session', headers={'Host': 'external.invalid'}).status_code == 403
    assert w.store.get('automation', 'main')['mode'] == 'idle'


def test_browser_recovers_review_once_and_keeps_other_drafts_on_reload(w):
    clips = [import_local(w), import_local(w)]
    app = create_app(w)
    auto = app.extensions['ir_automation']
    auto.update(reviewer_id='fixture-reviewer')
    for clip in clips:
        auto._need('video_' + clip['id'], 'video', 'Fixture review', 'Fixture only',
                   clip_id=clip['id'], review_version=0, technical_passed=True, warnings=[])
    with serve_fixture(app) as base, sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page()
        page.on('dialog', lambda dialog: dialog.accept())
        page.goto(base, wait_until='networkidle')
        cards = page.locator('.video-card')
        first, second = cards.nth(0), cards.nth(1)
        first.locator('[name="note"]').fill('Nhận xét tiếng Việt đang nhập')
        first.locator('[name="observed_action"]').select_option('M02')
        first.locator('[name="viewed"]').check()
        first.locator('[name="use_mouth"]').check()
        second.locator('[name="note"]').fill('Bản nháp của video còn lại')
        page.reload(wait_until='networkidle')
        assert first.locator('[name="note"]').input_value() == 'Nhận xét tiếng Việt đang nhập'
        assert first.locator('[name="observed_action"]').input_value() == 'M02'
        assert first.locator('[name="viewed"]').is_checked()
        assert first.locator('[name="use_mouth"]').is_checked()
        assert second.locator('[name="note"]').input_value() == 'Bản nháp của video còn lại'
        requests = []
        page.on('request', lambda req: requests.append((req.method, req.url)))
        page.evaluate("window.WB_TOKEN='page-from-before-restart'")
        first.locator('button[value="needs_review"]').click()
        page.wait_for_function("document.querySelector('.saved-status').textContent.includes('phiên bản 1')")
        saved = w.store.get('review', clips[0]['id'])
        assert saved['version'] == 1 and saved['note'] == 'Nhận xét tiếng Việt đang nhập'
        assert saved['observed_action'] == 'M02' and saved['task_eligibility']['mouth'] == 'eligible'
        assert len(w.store.all('review')) == 1
        assert sum(method == 'POST' and url.endswith('/api/auto/review') for method, url in requests) == 2
        assert sum(url.endswith('/api/session') for _, url in requests) == 1
        assert not page.locator('#notice').evaluate("el => el.classList.contains('error')")
        assert second.locator('[name="note"]').input_value() == 'Bản nháp của video còn lại'
        assert page.evaluate("Object.keys(sessionStorage).filter(k=>k.startsWith('ir-review-draft:')).length") == 1
        browser.close()


def test_parallel_requests_share_refresh_and_ambiguous_failures_never_replay(w):
    app = create_app(w)
    effects = []

    @app.post('/api/auto/session_probe')
    def session_probe():
        effects.append(request.json)
        if request.json.get('failure'):
            return jsonify(error='Fixture response lost after action'), 500
        return jsonify(saved=True)

    with serve_fixture(app) as base, sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page()
        page.goto(base, wait_until='networkidle')
        sessions = []
        page.on('request', lambda req: sessions.append(req.url) if req.url.endswith('/api/session') else None)
        page.evaluate("window.WB_TOKEN='old-page'")
        result = page.evaluate("Promise.all([api('session_probe', {id:1}), api('session_probe', {id:2})])")
        assert result == [{'saved': True}, {'saved': True}]
        assert len(effects) == 2 and len(sessions) == 1
        error = page.evaluate("api('session_probe', {failure:true}).catch(e=>e.message)")
        assert error == 'Fixture response lost after action'
        assert len(effects) == 3 and len(sessions) == 1
        browser.close()
