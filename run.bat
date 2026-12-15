@echo off
REM One-step start for Windows: creates a virtual environment on the first run,
REM installs the dependencies, then opens the app in your browser.
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating .venv and installing dependencies ^(a few minutes^)...
  python -m venv .venv || goto :error
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
echo Starting the app. Open http://localhost:8501 in your browser.
.venv\Scripts\python -m streamlit run app.py
goto :eof
:error
echo Setup failed. Check that Python 3.10 or newer is installed and on PATH.
pause
