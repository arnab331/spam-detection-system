
@echo off
title Spam Detection System

cd /d "%~dp0"

echo =====================================
echo      SPAM DETECTION SYSTEM
echo =====================================
echo.

call venv\Scripts\activate.bat

if errorlevel 1 (
    echo Virtual environment activation failed!
    pause
    exit /b 1
)

echo Starting Spam Detection System...
echo.

streamlit run app.py

pause
