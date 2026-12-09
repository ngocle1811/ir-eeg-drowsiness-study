"""Start one local review service, or reopen it without resetting any work."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from server import APP_ID, DEFAULT_PROPOSALS, ROOT, digest


def health(url):
    try:
        with urllib.request.urlopen(url+'api/health', timeout=1) as response:
            return json.load(response)
    except Exception:
        return None


def launch(round_name='A', open_browser=True):
    port = 8769 if round_name == 'A' else 8770
    url = f'http://127.0.0.1:{port}/'
    expected = dict(app_id=APP_ID, round=round_name, proposal_version=digest(DEFAULT_PROPOSALS))
    running = health(url)
    if running and running != expected:
        raise RuntimeError('Cổng đang có chương trình khác hoặc gói cũ. Không mở nhầm dữ liệu; hãy báo lại lỗi này.')
    if not running:
        log_dir = ROOT/'ir_eeg_poc/outputs/assisted_event_review_20261207'/('round_'+round_name)
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir/'server.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).with_name('server.py')),
                                        '--round', round_name, '--port', str(port), '--no-browser'],
                                       stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                       cwd=str(ROOT))
        for _ in range(100):
            if health(url) == expected:
                break
            if process.poll() is not None:
                raise RuntimeError('Không mở được trang duyệt. Chi tiết: '+str(log_dir/'server.log'))
            time.sleep(.1)
        else:
            raise RuntimeError('Trang chưa sẵn sàng. Chi tiết: '+str(log_dir/'server.log'))
    if open_browser:
        webbrowser.open(url)
    print(url, flush=True)
    return url


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', choices=['A', 'B'], default='A')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    launch(args.round, not args.no_browser)
