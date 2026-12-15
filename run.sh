#!/usr/bin/env bash
# One-step start for macOS / Linux: creates a virtual environment on the
# first run, installs the dependencies, then opens the app in your browser.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "First run: creating .venv and installing dependencies (a few minutes)..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Starting the app. Open http://localhost:8501 in your browser."
.venv/bin/python -m streamlit run app.py
