# 驾驶疲劳风险处置 Agent - 依赖安装脚本（Windows PowerShell 7）
#
# 用法：
#   .\setup-deps.ps1                    # 自动创建 .venv 并安装主依赖
#   .\setup-deps.ps1 -Vision           # 额外安装可选视觉依赖（MediaPipe，本项目不内置模型文件）
#   .\setup-deps.ps1 -PythonPath "C:\Python312\python.exe"   # 指定解释器
#   .\setup-deps.ps1 -SkipVenv         # 已激活虚拟环境时跳过创建
#
# 脚本是幂等的：依赖已满足时只做探测、不重复安装。

[CmdletBinding()]
param(
    [string]$PythonPath = "",
    [switch]$Vision,
    [switch]$SkipVenv,
    [string]$Mirror = "https://mirrors.aliyun.com/pypi/simple/",
    [switch]$NoMirror
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$requirements = Join-Path $root "requirements.txt"
$visionRequirements = Join-Path $root "requirements-vision.txt"

function Write-Step([string]$message) { Write-Host "==> $message" -ForegroundColor Cyan }
function Write-Ok([string]$message) { Write-Host "    OK  $message" -ForegroundColor Green }

function Find-Python {
    param([string]$Explicit)
    if ($Explicit) {
        if (-not (Test-Path $Explicit)) { throw "指定的 Python 不存在：$Explicit" }
        return (Resolve-Path $Explicit).Path
    }
    if (Test-Path $venvPython) { return $venvPython }
    $candidates = @(
        (Join-Path $root ".uv-python\python.exe"),
        "python.exe",
        "py.exe"
    )
    foreach ($candidate in $candidates) {
        $command = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($command) {
            try {
                $version = & $command.Source -c "import sys; print(sys.version_info[:2])" 2>$null
                if ($version -match "3\.(1[0-9]|[2-9])") {
                    if ($candidate -eq "py.exe") { return "py.exe -3" }
                    return $command.Source
                }
            } catch { continue }
        }
    }
    throw "未找到 Python 3.10+。请安装 Python 3.12 或使用 -PythonPath 指定解释器路径。"
}

function Invoke-Pip {
    param([string]$Python, [string]$RequirementFile)

    $uv = Get-Command "uv.exe" -ErrorAction SilentlyContinue

    # uv 创建的 venv 默认不带 pip，先尝试 ensurepip 引导。
    & $Python -m pip --version 2>$null | Out-Null
    $hasPip = ($LASTEXITCODE -eq 0)
    if (-not $hasPip) {
        Write-Host "    venv 内无 pip，尝试 ensurepip 引导 ..." -ForegroundColor DarkGray
        & $Python -m ensurepip --upgrade 2>$null | Out-Null
        $hasPip = ($LASTEXITCODE -eq 0)
    }

    if ($hasPip) {
        $args = @("-m", "pip", "install", "--progress-bar", "off", "-r", $RequirementFile, "--timeout", "60", "--retries", "3")
        if (-not $NoMirror) { $args += @("-i", $Mirror) }
        Write-Host "    $Python $($args -join ' ')" -ForegroundColor DarkGray
        & $Python @args
        if ($LASTEXITCODE -eq 0) { return }
    }

    # 兜底：使用 uv 安装（uv venv 环境常见）。
    if ($uv) {
        $args = @("pip", "install", "--python", $Python, "--progress-bar", "off", "-r", $RequirementFile)
        if (-not $NoMirror) { $args += @("--index-url", $Mirror) }
        Write-Host "    改用 uv：$($uv.Source) $($args -join ' ')" -ForegroundColor DarkGray
        & $uv.Source @args
        if ($LASTEXITCODE -eq 0) { return }
    }
    throw "依赖安装失败（pip/uv 均不可用）。请安装 uv，或使用自带 pip 的 Python 重新创建 .venv。"
}

function Test-Imports {
    param([string]$Python)
    $check = @"
import importlib, sys
mods = ["fastapi", "uvicorn", "pydantic", "pydantic_settings", "httpx", "numpy",
        "yaml", "sqlalchemy", "apscheduler", "redis", "pytest", "pytest_asyncio",
        "dateutil", "langgraph"]
for name in mods:
    try:
        importlib.import_module(name)
    except Exception as exc:
        print(f"MISSING {name}: {exc}")
        sys.exit(1)
print("all imports ok")
"@
    & $Python -c $check
    return ($LASTEXITCODE -eq 0)
}

Write-Step "项目目录：$root"

# 1) 创建虚拟环境
$basePython = $null
if (-not $SkipVenv -and -not (Test-Path $venvPython)) {
    Write-Step "创建虚拟环境 .venv"
    $basePython = Find-Python -Explicit $PythonPath
    & $basePython -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        $uv = Get-Command "uv.exe" -ErrorAction SilentlyContinue
        if ($uv) {
            Write-Host "    python -m venv 失败，改用 uv venv（无 ensurepip 的发行版常见）"
            & $uv.Source venv --allow-existing .venv --python $basePython
            if ($LASTEXITCODE -ne 0) { throw "创建虚拟环境失败" }
        } else {
            throw "创建虚拟环境失败：请确认 Python 自带 ensurepip（python -m ensurepip），或安装 uv 后重试。"
        }
    }
    Write-Ok ".venv 已创建"
} else {
    $basePython = Find-Python -Explicit $PythonPath
    Write-Ok "使用已有 Python：$basePython"
}

$python = $venvPython
if (-not (Test-Path $python)) { $python = Find-Python -Explicit $PythonPath }
$probe = & $python -c "import sys; print(sys.executable)" 2>$null
Write-Host "    解释器：$python"

# 2) 安装主依赖（幂等：先探测，缺少才装）
$missing = & $python -c @"
import importlib.util
mods = ["fastapi", "uvicorn", "pydantic", "pydantic_settings", "httpx", "numpy",
        "yaml", "sqlalchemy", "apscheduler", "redis", "pytest", "pytest_asyncio",
        "dateutil", "langgraph"]
print(",".join(m for m in mods if importlib.util.find_spec(m) is None))
"@
if ($LASTEXITCODE -ne 0) {
    Write-Step "安装主依赖 requirements.txt"
    Invoke-Pip -Python $python -RequirementFile $requirements
} elseif ($missing) {
    Write-Step "缺少依赖：$missing，安装 requirements.txt"
    Invoke-Pip -Python $python -RequirementFile $requirements
} else {
    Write-Ok "主依赖已就绪，跳过安装"
}

if (-not (Test-Imports -Python $python)) {
    throw "主依赖导入失败，请检查上面的 MISSING 输出后重试。"
}
Write-Ok "主依赖导入检查通过"

# 3) 可选视觉依赖
if ($Vision) {
    Write-Step "安装可选视觉依赖 requirements-vision.txt（需要网络，体积较大）"
    Invoke-Pip -Python $python -RequirementFile $visionRequirements
    & $python -c "import cv2, mediapipe; print('vision ok', cv2.__version__, mediapipe.__version__)"
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "视觉依赖安装后仍无法导入。主链路（fixtures 回放/判级/处置/报告/评测）不依赖它，可继续使用。"
    } else {
        Write-Ok "视觉依赖可导入（注意：MediaPipe 1.x 需要 face_landmarker.task 模型文件才能处理真实视频）"
    }
} else {
    Write-Host "    提示：本机可选视觉依赖未安装（--Vision 安装）。回放/合成链路不依赖它。" -ForegroundColor DarkGray
}

# 4) 数据与配置检查
if (-not (Test-Path (Join-Path $root ".env"))) {
    Copy-Item (Join-Path $root ".env.example") (Join-Path $root ".env")
    Write-Ok "已从 .env.example 创建 .env（默认离线：LLM_ENABLED=false）"
}
if (-not (Test-Path (Join-Path $root "data\fixtures\normal.npz"))) {
    Write-Step "生成确定性测试 fixtures"
    & $python (Join-Path $root "scripts\gen_fixtures.py")
    if ($LASTEXITCODE -ne 0) { throw "fixtures 生成失败" }
    Write-Ok "fixtures 已生成"
} else {
    Write-Ok "fixtures 已存在，跳过生成"
}

Write-Host ""
Write-Host "全部就绪。启动服务：.\start.ps1" -ForegroundColor Green
