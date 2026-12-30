@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements.txt || goto fail
.venv\Scripts\python.exe run_campaign.py --smoke || goto fail
.venv\Scripts\python.exe run_campaign.py --part main --pair --reps 2 %* || goto fail
pause
exit /b 0
:fail
echo.
echo Stopped with a problem. Copy the message above and send it back.
pause
exit /b 1
