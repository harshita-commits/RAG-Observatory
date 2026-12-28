param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$ProjectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $ProjectPython)) {
    throw 'Project environment missing. Run python -m venv .venv and install the requirements first.'
}
Push-Location -LiteralPath $PSScriptRoot
$Worker = Start-Process $ProjectPython -ArgumentList '-X utf8 -m observatory worker' -NoNewWindow -PassThru
try {
    & $ProjectPython -X utf8 -m observatory serve --port $Port
} finally {
    Stop-Process -Id $Worker.Id -ErrorAction SilentlyContinue
    Pop-Location
}
