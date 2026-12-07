param(
    [Parameter(Position = 0)]
    [ValidateSet("serve", "eval", "test")]
    [string]$Command = "serve",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "未找到虚拟环境 .venv，请先运行 python -m venv .venv 并安装依赖。"
}

switch ($Command) {
    "serve" {
        Write-Host "启动 AI 商品合规审核工作台: http://127.0.0.1:$Port" -ForegroundColor Cyan
        & $Py -m uvicorn audit_copilot.web.app:app --host 127.0.0.1 --port $Port
    }
    "eval" {
        Write-Host "运行 64 真实多模态样例 + 3 标注目标评测并生成 ROI 报告..." -ForegroundColor Cyan
        & $Py (Join-Path $PSScriptRoot "scripts\run_eval_report.py")
    }
    "test" {
        Write-Host "运行自动化测试集..." -ForegroundColor Cyan
        & $Py -m pytest -v (Join-Path $PSScriptRoot "tests")
    }
}
