@echo off
REM start_cluster.bat - Windows batch file for starting Ollama cluster

set NUM_AGENTS=%1
if "%NUM_AGENTS%"=="" set NUM_AGENTS=10

set BASE_PORT=%2
if "%BASE_PORT%"=="" set BASE_PORT=11434

set MODEL=%3
if "%MODEL%"=="" set MODEL=llama3

echo ==================================================
echo Marine Port Optimization - Multi-Ollama Cluster
echo ==================================================
echo Number of agents: %NUM_AGENTS%
echo Port range: %BASE_PORT% - %BASE_PORT%+%NUM_AGENTS%-1
echo Model: %MODEL%
echo ==================================================

REM Create directories for model storage
for /l %%i in (0,1,%NUM_AGENTS%) do (
    if %%i LSS %NUM_AGENTS% (
        mkdir "ollama_models\agent_%%i" 2>nul
    )
)

echo Starting Ollama instances...

REM Start instances in background
for /l %%i in (0,1,%NUM_AGENTS%) do (
    if %%i LSS %NUM_AGENTS% (
        set /a PORT=%BASE_PORT%+%%i
        set MODEL_DIR=ollama_models\agent_%%i
        
        echo Starting instance %%i on port !PORT!...
        
        start /B cmd /c "set OLLAMA_HOST=0.0.0.0:!PORT! && set OLLAMA_MODELS=!MODEL_DIR! && set OLLAMA_NUM_PARALLEL=2 && ollama serve > ollama_!PORT!.log 2>&1"
        
        timeout /t 2 /nobreak >nul
    )
)

echo Waiting for instances to load...
timeout /t 5 /nobreak >nul

echo Pulling models...
for /l %%i in (0,1,%NUM_AGENTS%) do (
    if %%i LSS %NUM_AGENTS% (
        set /a PORT=%BASE_PORT%+%%i
        echo Pulling %MODEL% into port !PORT!...
        start /B curl -X POST "http://localhost:!PORT!/api/pull" -d "{\"name\": \"%MODEL%\"}" >nul 2>&1
    )
)

echo.
echo ==================================================
echo All Ollama instances are starting!
echo ==================================================
echo.
echo You can now run: python web_gui.py
echo.
echo Press any key to stop all instances...
pause >nul

echo Stopping all instances...
taskkill /F /IM ollama.exe >nul 2>&1
echo Done.