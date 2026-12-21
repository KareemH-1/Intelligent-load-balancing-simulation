@echo off
cd /d "%~dp0"

echo Starting AI Load Balancing Dashboard...
python -m streamlit run dashboard/app.py

if errorlevel 1 pause