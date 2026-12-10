@echo off
setlocal
cd /d "%~dp0"
echo Chon luot cua nguoi cham. Moi nguoi mot luot rieng.
echo A: nguoi thu nhat. B: nguoi thu hai.
set "review_round=A"
choice /C AB /M "Chon luot"
if errorlevel 2 set "review_round=B"
"%~dp0ir_eeg_poc\.venv\Scripts\python.exe" -X utf8 "%~dp0ir_eeg_poc\tools\blind_event_review\server.py" --round "%review_round%"
if errorlevel 1 pause
endlocal
