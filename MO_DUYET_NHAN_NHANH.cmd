@echo off
setlocal
cd /d "%~dp0"
"%~dp0ir_eeg_poc\.venv\Scripts\python.exe" -X utf8 "%~dp0ir_eeg_poc\tools\assisted_event_review\launch.py" %*
if errorlevel 1 pause
endlocal
