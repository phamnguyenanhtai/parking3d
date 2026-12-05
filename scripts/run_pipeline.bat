@echo off
setlocal
cd /d "%~dp0\.."

if exist ".venv311\Scripts\python.exe" (
    set "PYTHON=.venv311\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found. Install Python 3.11 or create .venv311.
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

"%PYTHON%" -c "import gymnasium, stable_baselines3, ursina, PIL"
if errorlevel 1 (
    echo Installing project dependencies...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
)

echo.
set "EARLY_MODEL=models\run_fixed_slot_50000_steps\ppo_park_10000_steps.zip"
set "TRAINED_MODEL=models\run_fixed_slot_50000_steps\ppo_park_tiles.zip"
set "SUCCESS_EPISODES=models\run_fixed_slot_50000_steps\episodes"
if not exist "%EARLY_MODEL%" (
    echo Missing early-learning checkpoint: %EARLY_MODEL%
    goto :failed
)
if not exist "%TRAINED_MODEL%" (
    echo Missing trained model: %TRAINED_MODEL%
    goto :failed
)
if not exist "%SUCCESS_EPISODES%" (
    echo Missing recorded training episodes: %SUCCESS_EPISODES%
    goto :failed
)

echo Opening two 3D viewers side by side on map VuongGoc:
echo   Left: early checkpoint at 10,000 steps
echo   Right: recorded successful parking episodes from the trained run
start /D "%CD%" "ParkSim 3D - Early" "%PYTHON%" scripts\run_3d.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --model "%EARLY_MODEL%" --collision-mode recovery --seed 17 --stochastic --no-record --window-title "ParkSim3D - Early learning (10k)" --window-size 960x960 --window-position 0,40
if errorlevel 1 goto :failed
start /D "%CD%" "ParkSim 3D - Trained" "%PYTHON%" scripts\run_3d.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --model "%TRAINED_MODEL%" --replay "%SUCCESS_EPISODES%" --replay-filter success --collision-mode recovery --seed 17 --no-record --window-title "ParkSim3D - Successful episodes" --window-size 960x960 --window-position 960,40
if errorlevel 1 goto :failed

echo.
echo Both 3D viewers are running. Close each viewer window to stop it.
exit /b 0

:failed
echo.
echo Could not launch the 3D comparison. Check the message above.
pause
exit /b 1
