@echo off
REM 驾驶疲劳风险处置 Agent - Windows 依赖安装（cmd 用户入口，内部调用 setup-deps.ps1）
REM 用法：install-deps.bat          安装主依赖
REM       install-deps.bat /vision  额外安装可选视觉依赖
setlocal
cd /d "%~dp0"

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
    set "PS=pwsh"
) else (
    set "PS=powershell"
)

if /I "%~1"=="/vision" (
    %PS% -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-deps.ps1" -Vision
) else (
    %PS% -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-deps.ps1"
)
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo 依赖安装失败，退出码 %RC%。请查看上方输出。
    exit /b %RC%
)
echo.
echo 依赖已就绪。启动服务请运行: start.ps1
exit /b 0
