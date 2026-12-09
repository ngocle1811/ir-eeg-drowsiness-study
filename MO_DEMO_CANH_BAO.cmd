@echo off
cd /d "%~dp0"
"ir_eeg_poc\.venv\Scripts\python.exe" -X utf8 -B "ir_eeg_poc\tools\kss_rolling_runtime\app.py"
if errorlevel 1 pause
