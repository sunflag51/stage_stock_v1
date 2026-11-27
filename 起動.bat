@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (py -m venv .venv || goto fail)
.venv\Scripts\python -m pip install -r requirements.txt || goto fail
.venv\Scripts\python -m streamlit run main.py
:fail
pause
