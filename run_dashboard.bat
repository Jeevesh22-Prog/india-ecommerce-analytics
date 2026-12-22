@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
if not exist .venv\Scripts\activate.bat (
  echo Creating virtual environment...
  %PY% -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installing dependencies (first run takes a minute)...
pip install -q -r requirements.txt
if errorlevel 1 (
  echo Dependency install failed. See the messages above.
  pause
  exit /b 1
)
echo Starting dashboard at http://localhost:8502 ...
streamlit run app.py --server.port 8502
pause
