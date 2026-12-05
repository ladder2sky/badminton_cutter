<#
===============================================================================
构建脚本 (Windows / PowerShell)
===============================================================================
在仓库根目录下执行:
    powershell -ExecutionPolicy Bypass -File packaging/build.ps1
    powershell -ExecutionPolicy Bypass -File packaging/build.ps1 -Clean   # 先清 build/dist

产物: dist\BadmintonCutter\BadmintonCutter.exe
===============================================================================
#>
param(
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[build] 仓库根目录: $Root"

# 依赖检查
python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] 未安装 PyInstaller，正在安装..." -ForegroundColor Yellow
    python -m pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
}

if ($Clean) {
    Write-Host "[build] 清理 build/ 与 dist/ ..."
    Remove-Item -Recurse -Force "$Root\build", "$Root\dist" -ErrorAction SilentlyContinue
}

Write-Host "[build] 开始 PyInstaller 打包 (onedir / GPU) ..."
python -m PyInstaller --noconfirm --clean "packaging\badminton_cutter.spec"

if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] 打包失败" -ForegroundColor Red
    exit $LASTEXITCODE
}

$exe = Join-Path $Root 'dist\BadmintonCutter\BadmintonCutter.exe'
Write-Host "[build] 完成: $exe" -ForegroundColor Green
