@echo off
rem 驾驶疲劳风险处置 Agent - 一键启动（Windows 双击可用，PowerShell 5.1/7 均可）
rem 默认 8001 端口、离线模式；参数透传给 start.ps1（如 -Port 8101）。
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if errorlevel 1 (
    echo.
    echo 启动失败，请检查上面的错误信息。
    pause
)
endlocal
