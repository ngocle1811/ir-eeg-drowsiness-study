@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -Command "try { $page = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8766/; if ($page.Content -match 'id=.sequence.') { exit 0 }; exit 1 } catch { exit 1 }"
if not errorlevel 1 (
    start "" http://127.0.0.1:8766/
    exit /b 0
)
start "IR reviewer" /min "%~dp0ir_eeg_poc\.venv\Scripts\python.exe" "%~dp0ir_eeg_poc\outputs\v3_2_pc_first_20261128\code\v30_fast_reviewer.py"
powershell -NoProfile -Command "for ($attempt=0; $attempt -lt 15; $attempt++) { try { $page = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://127.0.0.1:8766/; if ($page.Content -match 'id=.sequence.') { exit 0 } } catch {}; Start-Sleep -Milliseconds 300 }; exit 1"
if errorlevel 1 (
    echo Khong mo duoc cong cu. Kiem tra cua so IR reviewer.
    pause
    exit /b 1
)
start "" http://127.0.0.1:8766/
