@echo off
setlocal
cd /d "%~dp0"
"%~dp0ir_eeg_poc\.venv\Scripts\python.exe" -X utf8 "%~dp0ir_eeg_poc\tools\webcam_pvt_capture\capture_app.py"
if errorlevel 1 pause
endlocal
