@echo off
rem osgb2gs dev launcher (needs Python 3.10+, pip install numpy Pillow)
cd /d %~dp0
python app.py
if errorlevel 1 (
  echo.
  echo Launch failed: make sure Python is installed and run: pip install numpy Pillow
  pause
)
