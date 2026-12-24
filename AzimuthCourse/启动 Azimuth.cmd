@echo off
cd /d "%~dp0"
setlocal
chcp 65001 >nul
if exist configs\local.json (
  powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $c=Get-Content -Raw -Encoding UTF8 -LiteralPath 'configs/local.json'|ConvertFrom-Json; $p=$c.python; if(!$p){$p=$env:AZIMUTH_PYTHON}; if(!$p){$p='python'}; & $p -B gui.py; exit $LASTEXITCODE"
) else (
  if not defined AZIMUTH_PYTHON (python -B gui.py %*) else ("%AZIMUTH_PYTHON%" -B gui.py %*)
)
if errorlevel 1 (
  echo 请检查 Python 3.12 环境及 configs\local.json 配置。
  pause
)
