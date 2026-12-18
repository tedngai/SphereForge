@echo off
setlocal
cd /d "%~dp0.."
call scripts\sphereforge_env.bat python -m sphereforge.cli view-route data/v3/indoor_focus --frame 2074
if errorlevel 1 pause
