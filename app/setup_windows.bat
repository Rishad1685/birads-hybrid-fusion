@echo off
REM One-time setup: creates a Python environment and installs everything (about 1-2 GB download).
cd /d "%~dp0"
echo Setting up the BI-RADS app. This takes 10-20 minutes. Please keep this window open.
echo Progress is written to setup_log.txt
(
py -3.13 -m venv .venv313
call .venv313\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
REM 'kernels' is optional and blocked by Windows Application Control on some PCs
python -m pip uninstall -y kernels
python -c "import torch, streamlit, transformers, timm, cv2; print('SETUP OK', 'torch', torch.__version__, 'streamlit', streamlit.__version__, 'transformers', transformers.__version__)"
) > setup_log.txt 2>&1
findstr /C:"SETUP OK" setup_log.txt >nul && (echo. & echo Setup finished OK.) || (echo. & echo Setup had a problem - see setup_log.txt)
pause
