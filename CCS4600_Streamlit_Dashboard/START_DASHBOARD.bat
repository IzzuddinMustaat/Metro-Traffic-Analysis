@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (set "PY=python") else (set "PY=py")
%PY% -c "import streamlit, plotly, pandas" >nul 2>&1
if errorlevel 1 (
  echo Installing dashboard requirements...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
%PY% -m streamlit run dashboard_app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start. Install Python 3 and check the error above.
pause
exit /b 1
