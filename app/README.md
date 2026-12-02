# BI-RADS Assessment Assistant (thesis demo, runs locally)

Research prototype - not for clinical use. Runs the hybrid model (seed 42) on your computer's CPU.

## Requirements
- Windows 10/11, **16 GB RAM recommended** (8 GB may work if other programs are closed), about 8 GB free disk.
- Python 3.13 (the setup script uses `py -3.13`) from https://www.python.org/downloads/ (tick "Add python.exe to PATH" during install).
- Internet for the first run (downloads MedSigLIP, about 1.7 GB, once).

## Setup (once)
1. Unzip this folder somewhere simple, e.g. `C:\birads_app`.
2. Copy your 4 weight files into `weights\`: `m1_final.pt`, `m3s2_final.pt`, `b0_final.pt`, `stage1_prompts_vindr5.pt`.
3. Double-click `setup_windows.bat` and wait until it says "Setup finished" (10-20 min).
4. In `.streamlit\`, copy `secrets.toml.example` to `secrets.toml`, open it in Notepad and paste your Hugging Face token.

## Run
Double-click `start_app.bat`. The browser opens at http://localhost:8501.
The first start downloads MedSigLIP and loads the model (a few minutes); later starts take about 30-60 seconds.
Each analysis takes roughly 5-20 seconds depending on your CPU.

## For the defence
- Start the app 5 minutes before you present and run one case to warm it up.
- After one successful run you can work offline: in `start_app.bat`, remove `REM` before `set HF_HUB_OFFLINE=1`.
- Keep the demo images (VinDr-Mammo test cases) on your own computer only; do not share or upload them.
