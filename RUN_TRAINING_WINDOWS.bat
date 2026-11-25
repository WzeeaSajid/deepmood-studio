@echo off
setlocal
cd /d "%~dp0"
echo.
echo ================================================
echo DeepMood - 500 REAL COLOR PHOTOS - CNN from scratch
 echo ================================================
echo.
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is not available. Please install Python 3 from https://www.python.org/downloads/ and tick Add to PATH.
  pause
  exit /b 1
)
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency setup failed. See README.md and install PyTorch separately if required.
  pause
  exit /b 1
)
echo.
echo Downloading photos, training the CNN, and evaluating held-out test images...
python run_full_pipeline.py --train
if errorlevel 1 (
  echo Training is not complete. Read the error and README.md; nothing has been claimed as completed.
  pause
  exit /b 1
)
echo.
echo Complete. Opening the app with your new model...
python app.py
pause
