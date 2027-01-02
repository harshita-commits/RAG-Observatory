# Use Docker Desktop's bundled Compose when `docker compose` is not on PATH.
# No advanced parameter binding: otherwise PowerShell consumes Compose's -d
# as its own -Debug switch instead of forwarding detached mode.
$ComposeArgs = $args
$ErrorActionPreference = 'Stop'
$compose = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin\docker-compose.exe'
$previousComposeFile = $env:COMPOSE_FILE
# Run from the project root so relative paths and a root .env resolve there.
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    # An explicit leading `-f <file>` still overrides this default.
    if (-not $env:COMPOSE_FILE) { $env:COMPOSE_FILE = Join-Path $PSScriptRoot 'compose.yaml' }
    if (Test-Path $compose) { & $compose @ComposeArgs }
    else { & docker compose @ComposeArgs }
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed with exit code $LASTEXITCODE" }
} finally {
    $env:COMPOSE_FILE = $previousComposeFile
    Pop-Location
}
