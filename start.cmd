@echo off
cd /d "%~dp0"
if exist .env\Scripts\python.exe goto install
py -3.12 -m venv .env
if errorlevel 1 py -V:Astral/CPython3.12.9 -m venv .env
if errorlevel 1 exit /b 1
:install
if not exist .env\Scripts\waybecueaudit.exe .env\Scripts\python -m pip install .
if errorlevel 1 exit /b 1
if exist models.py .env\Scripts\python models.py
if errorlevel 1 exit /b 1
.env\Scripts\waybecueaudit.exe
