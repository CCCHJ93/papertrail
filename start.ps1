param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    throw '请先执行 python -m venv .venv 并安装 requirements.txt。'
}
& $taskPython -m uvicorn app.main:app --host 127.0.0.1 --port $Port
