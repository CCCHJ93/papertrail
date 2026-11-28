$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath 'server.pid')) {
    Write-Output '没有后台服务 PID 文件。前台运行时按 Ctrl+C 停止。'
    exit
}
$taskServerId = [int](Get-Content -LiteralPath 'server.pid')
$taskServerProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$taskServerId"
if ($taskServerProcess) {
    $taskExpectedPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $taskParent = Get-CimInstance Win32_Process -Filter "ProcessId=$($taskServerProcess.ParentProcessId)"
    if ($taskServerProcess.CommandLine -notlike '*-m uvicorn app.main:app*' -or
        ($taskServerProcess.ExecutablePath -ne $taskExpectedPython -and $taskParent.ExecutablePath -ne $taskExpectedPython)) {
        throw 'PID 对应的进程不是本项目服务，已停止操作。'
    }
    $taskChildren = Get-CimInstance Win32_Process -Filter "ParentProcessId=$taskServerId"
    foreach ($taskChild in $taskChildren) {
        if ($taskChild.CommandLine -like '*-m uvicorn app.main:app*') {
            Stop-Process -Id $taskChild.ProcessId -ErrorAction SilentlyContinue
        }
    }
    Stop-Process -Id $taskServerId -ErrorAction SilentlyContinue
}
Remove-Item -LiteralPath 'server.pid'
Write-Output '后台服务已停止。'
