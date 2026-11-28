$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskDockerBin = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin'
if (Test-Path -LiteralPath $taskDockerBin) { $env:PATH = $taskDockerBin + ';' + $env:PATH }
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI not found. Start Docker Desktop or open a new terminal.' }
docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker engine is not ready. Start Docker Desktop first.' }
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose configuration is invalid.' }
docker compose up --build -d
if ($LASTEXITCODE -ne 0) { throw 'Container startup failed. Check docker compose logs.' }
docker compose ps
