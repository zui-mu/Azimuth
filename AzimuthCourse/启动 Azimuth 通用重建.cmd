@echo off
setlocal
cd /d "%~dp0"
if not defined AZIMUTH_PYTHON set AZIMUTH_PYTHON=python
"%AZIMUTH_PYTHON%" -B gui.py %*
if errorlevel 1 pause
