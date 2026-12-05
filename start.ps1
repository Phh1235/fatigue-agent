# 驾驶疲劳风险处置 Agent - 一键启动（Windows PowerShell 7）
#
# 用法：
#   .\start.ps1                 # 后台启动 8001 端口，等待 /health 后打印地址
#   .\start.ps1 -Port 8101      # 指定端口
#   .\start.ps1 -Foreground     # 前台运行（Ctrl+C 停止）
#   .\start.ps1 -NoInstall      # 跳过依赖检查（依赖已就绪时更快）

[CmdletBinding()]
param(
    [int]$Port = 8001,
    [switch]$Foreground,
    [switch]$NoInstall,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$python = $null
if (Test-Path $venvPython) {
    $python = $venvPython
} else {
    $candidate = Get-Command "python.exe" -ErrorAction SilentlyContinue
    if (-not $candidate) { throw "未找到 Python，请先运行 .\setup-deps.ps1" }
    $python = $candidate.Source
}

if (-not $NoInstall) {
    $missing = & $python -c "import importlib.util as u; mods=['fastapi','uvicorn','pydantic_settings','langgraph']; print(','.join(m for m in mods if u.find_spec(m) is None))"
    if ($LASTEXITCODE -ne 0 -or $missing) {
        Write-Host "==> 依赖不完整（$missing），先执行 .\setup-deps.ps1" -ForegroundColor Yellow
        & (Join-Path $root "setup-deps.ps1")
        if ($LASTEXITCODE -ne 0) { throw "依赖安装失败" }
    }
}

if (-not (Test-Path (Join-Path $root ".env"))) {
    Copy-Item (Join-Path $root ".env.example") (Join-Path $root ".env")
    Write-Host "==> 已从 .env.example 创建 .env（默认离线模式）" -ForegroundColor Yellow
}

$env:APP_PORT = "$Port"
$args = @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port")
if ($Reload) { $args += @("--reload") }

if ($Foreground) {
    Write-Host "==> 前台启动：http://127.0.0.1:$Port （Ctrl+C 停止）" -ForegroundColor Cyan
    & $python @args
    exit $LASTEXITCODE
}

$logDir = Join-Path $root "data"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdoutLog = Join-Path $logDir "server.log"
$stderrLog = Join-Path $logDir "server.err.log"
$process = Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $root `
    -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -WindowStyle Hidden

Write-Host "==> 启动 uvicorn（PID $($process.Id)），等待 /health ..." -ForegroundColor Cyan
$healthy = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    if ($process.HasExited) { break }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($health.status -eq "ok") { $healthy = $true; break }
    } catch { }
}
if (-not $healthy) {
    Write-Host "==> 启动失败，最后日志：" -ForegroundColor Red
    if (Test-Path $stdoutLog) { Get-Content $stdoutLog -Tail 20 }
    if (Test-Path $stderrLog) { Get-Content $stderrLog -Tail 20 }
    if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
    throw "服务未在 30 秒内就绪"
}

Write-Host ""
Write-Host "驾驶疲劳风险处置 Agent 已启动" -ForegroundColor Green
Write-Host "  健康检查 : http://127.0.0.1:$Port/health"
Write-Host "  交互演示 : http://127.0.0.1:$Port/demo"
Write-Host "  API 文档 : http://127.0.0.1:$Port/docs"
Write-Host "  工具清单 : http://127.0.0.1:$Port/tools"
Write-Host "  进程 PID : $($process.Id)  日志: data\server.log"
Write-Host ""
Write-Host "停止服务： Stop-Process -Id $($process.Id) -Force" -ForegroundColor DarkGray
Write-Host "重跑评测： .\.venv\Scripts\python.exe scripts\run_eval.py --mode offline" -ForegroundColor DarkGray
