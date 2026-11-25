@echo off
cd /d "%~dp0\..\..\.."
"ir_eeg_poc\.venv\Scripts\python.exe" "ir_eeg_poc\tools\synthetic_video_workbench\cli.py" serve --review-only --port 8767 --open
