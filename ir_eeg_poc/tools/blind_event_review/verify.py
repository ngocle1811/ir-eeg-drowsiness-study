"""Exercise review storage + HTTP + browser with synthetic video only."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import sys
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from server import APP_ID, DEFAULT_PACKAGE, Review, Conflict, handler


def run(output=None, screenshot=None):
    checks = []

    def check(name, value):
        assert value, name
        checks.append(name)

    with tempfile.TemporaryDirectory(prefix='synthetic_blind_review_') as temporary:
        root = Path(temporary)
        package = root/'package'
        package.mkdir()
        (package/'schema_nhan.json').write_bytes((DEFAULT_PACKAGE/'schema_nhan.json').read_bytes())
        video = root/'SYNTHETIC.mp4'
        raw_video = root/'SYNTHETIC.avi'
        writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*'MJPG'), 10., (640, 360))
        check('synthetic_video_encoder_opens', writer.isOpened())
        for i in range(80):
            frame = np.full((360, 640, 3), (30, 49, 60), dtype=np.uint8)
            cv2.putText(frame, 'SYNTHETIC CHECK ONLY', (55, 145), cv2.FONT_HERSHEY_SIMPLEX, 1, (220, 235, 230), 2)
            cv2.putText(frame, f'{i/10:.1f}s', (270, 215), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (80, 200, 170), 2)
            writer.write(frame)
        writer.release()
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(raw_video),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)],
                       check=True, capture_output=True)
        catalog = {'phien_ban': 1, 'doan': {
            'EV001': {'video': str(video), 'dau_xem_s': 2., 'het_xem_s': 5.},
            'EV002': {'video': str(video), 'dau_xem_s': 0., 'het_xem_s': 4.}}}
        (package/'danh_sach.json').write_text(json.dumps(catalog), 'utf-8')
        for r in ['A', 'B']:
            sheet = dict(phien_ban=1, nguoi_cham='', luot=r, doan=[
                dict(ma_doan=k, trang_thai='pending', su_kien=[], khoang_loai=[]) for k in catalog['doan']])
            (package/f'phieu_{r}.json').write_text(json.dumps(sheet), 'utf-8')
        source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package.iterdir()}
        a = Review(package, root/'A', 'A')
        b = Review(package, root/'B', 'B')
        data = a.bootstrap()
        check('blank_sheets_remain_pending', all(x['trang_thai']=='pending' for x in data['sheet']['doan']))
        check('browser_receives_no_local_paths_or_private_labels', not any(x in json.dumps(data) for x in [
            str(video), 'original_observer', 'existing_label', 'source_key', 'prediction']))
        payload = dict(item=copy.deepcopy(data['sheet']['doan'][0]), reviewer='TEST_A',
                       expected_revision=0, watched=False)
        payload['item']['trang_thai'] = 'done'
        try:
            a.save(payload)
        except ValueError:
            pass
        else:
            raise AssertionError('unchecked view accepted')
        checks.append('done_requires_explicit_view_attestation')
        payload['watched'] = True
        payload['item']['su_kien'] = [dict(loai='nham_mat_hai_ben', dau_s=2.5, het_s=3.7,
                                           bien_dau='thay_ro', bien_het='thay_ro')]
        a.save(payload)
        try:
            a.save(payload)
        except Conflict:
            pass
        else:
            raise AssertionError('stale save accepted')
        checks.append('stale_revision_does_not_overwrite')
        payload['expected_revision'] = 1
        payload['item']['su_kien'][0]['dau_s'] = 1.
        try:
            a.save(payload)
        except ValueError:
            pass
        else:
            raise AssertionError('out-of-range save accepted')
        checks.append('backend_rejects_outside_clip')
        check('other_round_never_sees_first_round_labels', all(x['trang_thai']=='pending' for x in b.bootstrap()['sheet']['doan']))
        try:
            Review(package, root/'A', 'B')
        except ValueError:
            pass
        else:
            raise AssertionError('wrong round reused storage')
        checks.append('storage_is_bound_to_round_and_package')
        content, _ = a.export()
        exported = json.loads(content)
        check('export_preserves_unreviewed_clip', exported['doan'][1]['trang_thai']=='pending')
        check('separate_export_audit_keeps_revisions', len(list((root/'A/exports').glob('*.audit.json')))==1)
        reopened = Review(package, root/'A', 'A')
        check('saved_labels_survive_server_restart', reopened.snapshot()[0]==exported)

        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(b))
        http.daemon_threads = True
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{http.server_port}'
        try:
            with urllib.request.urlopen(url+'/media/EV001.mp4') as response:
                check('media_byte_length_matches', len(response.read())==video.stat().st_size)
            request = urllib.request.Request(url+'/media/EV001.mp4', headers={'Range':'bytes=4-19'})
            with urllib.request.urlopen(request) as response:
                check('media_range_seek_supported', response.status==206 and response.read()==video.read_bytes()[4:20])
            for name, path, headers, body in [
                ('host_spoof_rejected', '/api/state', {'Host':'evil.example'}, None),
                ('save_without_token_rejected', '/api/save', {'Content-Type':'application/json'}, b'{}'),
                ('private_path_not_served', '/chi_dieu_phoi/khoa_ghep_nhan_cu.json', {}, None),
            ]:
                try:
                    urllib.request.urlopen(urllib.request.Request(url+path, headers=headers, data=body))
                except urllib.error.HTTPError as error:
                    check(name, error.code in (403,404))
                else:
                    raise AssertionError(name)
            from playwright.sync_api import sync_playwright, expect
            with sync_playwright() as p:
                # Installed Chrome supports the H.264 videos used by this package.
                # Playwright uses a new temporary profile, never the user's tabs.
                browser = p.chromium.launch(channel='chrome', headless=True)
                page = browser.new_page(viewport={'width':1360, 'height':1000})
                js_errors = []
                page.on('pageerror', lambda error: js_errors.append(str(error)))
                page.goto(url, wait_until='networkidle')
                for _ in range(100):
                    if page.locator('#video').evaluate('(v)=>v.readyState') >= 2:
                        break
                    page.wait_for_timeout(100)
                else:
                    raise AssertionError(page.locator('#video').evaluate('(v)=>({error:v.error?.message,src:v.src,ready:v.readyState})'))
                check('browser_starts_at_assigned_segment', abs(page.locator('#video').evaluate('(v)=>v.currentTime')-2.)<.05)
                page.locator('#reviewer').fill('TEST_B')
                page.locator('#video').evaluate('(v)=>v.currentTime=2.5')
                page.locator('#getStart').click()
                page.locator('#video').evaluate('(v)=>v.currentTime=3.7')
                page.locator('#getEnd').click()
                page.locator('#addEvent').click()
                page.locator('#watched').check()
                page.locator('#status').select_option('done')
                page.locator('#save').click()
                expect(page.locator('#message')).to_contain_text('Đã lưu')
                check('browser_saves_exact_visible_event', b.snapshot()[0]['doan'][0]['su_kien'][0]['dau_s']==2.5)
                check('reviewer_identity_locks_after_save', page.locator('#reviewer').is_disabled())
                with page.expect_download() as download_info:
                    page.locator('#export').click()
                downloaded = download_info.value
                downloaded.save_as(root/'download.json')
                check('browser_download_is_valid_sheet', json.loads((root/'download.json').read_text('utf-8'))['nguoi_cham']=='TEST_B')
                if screenshot:
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(screenshot), full_page=True)
                page.locator('#next').click()
                check('browser_navigation_uses_next_blind_clip', page.locator('#clip').input_value()=='EV002')
                check('no_javascript_errors', not js_errors)
                browser.close()
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=3)
        check('original_templates_unchanged', source_hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in package.iterdir()})
    result = dict(status='pass', check_count=len(checks), checks=checks, synthetic_only=True,
                  real_human_labels_created=0, real_camera_opened=False)
    source_root = Path(__file__).resolve().parent
    verified_files = [source_root/'server.py', source_root/'verify.py',
                      source_root.parent/'event_label_audit/audit.py',
                      source_root.parent/'event_label_audit/__init__.py',
                      *sorted((source_root/'web').glob('*'))]
    result['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in verified_files if p.is_file()}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    parser.add_argument('--screenshot', type=Path)
    args=parser.parse_args()
    run(args.out, args.screenshot)
