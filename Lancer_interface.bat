@echo off
rem Ouvre l'interface graphique de la demo (double-clic)
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" demo\interface.py
if errorlevel 1 (
  echo.
  echo L'interface n'a pas pu demarrer. Installer les bibliotheques avec :
  echo   "%PY%" -m pip install -r requirements.txt
  pause
)
