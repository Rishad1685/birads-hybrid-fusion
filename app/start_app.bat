@echo off
REM Starts the app; your browser opens http://localhost:8501. Keep this window open while using the app.
cd /d "%~dp0"
call .venv313\Scripts\activate.bat
REM After the first successful run, MedSigLIP is cached; remove REM on the next line to run fully offline:
REM set HF_HUB_OFFLINE=1
echo Starting the BI-RADS app... the browser will open shortly. Keep this window open.
echo (Messages are written to app_log.txt)
python -m streamlit run app.py > app_log.txt 2>&1
pause
