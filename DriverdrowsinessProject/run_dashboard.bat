@echo off
echo ========================================================
echo  Launching GuardianAI Driver Telemetry Dashboard
echo ========================================================
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
streamlit run DriverdrowsinessProject\app.py
pause
