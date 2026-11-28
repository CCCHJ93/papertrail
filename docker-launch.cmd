@echo off
cd /d "%~dp0"
set "PATH=%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin;%PATH%"
docker info --format "{{.ServerVersion}}"
if errorlevel 1 (
  echo Start Docker Desktop first, then try again.
  pause
  exit /b 1
)
docker compose up --build -d
if errorlevel 1 (
  echo Startup failed. If port 8000 is occupied, stop the local Python app first.
  pause
  exit /b 1
)
docker compose ps
pause
