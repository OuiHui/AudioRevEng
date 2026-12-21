<#
.SYNOPSIS
    One-step local launcher for Song-to-Notes (FastAPI backend + Vite React frontend).

.USAGE
    .\start.ps1
    .\start.ps1 -NoBrowser
    .\start.ps1 -SkipInstall
#>
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 5173,
    [switch]$NoBrowser,
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir 'backend'
$FrontendDir = Join-Path $RootDir 'frontend'

function Test-CommandExists {
    param([string]$Name)
    return $null -ne (Get-Command $Name -ErrorAction SilentlyContinue)
}

Write-Host ''
Write-Host '=== Song-to-Notes Local Launcher ===' -ForegroundColor Yellow

if (-not (Test-CommandExists 'python')) {
    Write-Error 'Python was not found on PATH. Install Python 3.10+ and try again.'
}
if (-not (Test-CommandExists 'node') -or -not (Test-CommandExists 'npm')) {
    Write-Error 'Node.js / npm was not found on PATH. Install Node.js 18+ and try again.'
}

# Install frontend dependencies once if node_modules is missing.
if (-not $SkipInstall -and -not (Test-Path (Join-Path $FrontendDir 'node_modules'))) {
    Write-Host '[1/3] Installing frontend dependencies...' -ForegroundColor Cyan
    & npm --prefix $FrontendDir install
    if ($LASTEXITCODE -ne 0) {
        Write-Error 'Frontend npm install failed.'
    }
}

# Verify backend core import works; install editable package if missing.
if (-not $SkipInstall) {
    $importCheck = & python -c "import fastapi, uvicorn, sqlalchemy, music21, soundfile" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[1/3] Installing backend core dependencies...' -ForegroundColor Cyan
        & python -m pip install -e "$BackendDir[dev]"
        if ($LASTEXITCODE -ne 0) {
            Write-Error 'Backend pip install failed.'
        }
    }
}

$backendProc = $null
$frontendProc = $null

try {
    $env:TASK_BACKEND = 'local'

    Write-Host "[2/3] Starting FastAPI backend on http://127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
    $backendProc = Start-Process -FilePath 'python' `
        -ArgumentList @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', "$ApiPort") `
        -WorkingDirectory $BackendDir `
        -NoNewWindow `
        -PassThru

    # Wait for backend health check
    $healthUrl = "http://127.0.0.1:$ApiPort/api/v1/health"
    $apiReady = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        if ($backendProc.HasExited) {
            Write-Error "Backend exited unexpectedly with code $($backendProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $apiReady = $true
                break
            }
        } catch {
            # Still starting up
        }
    }
    if (-not $apiReady) {
        Write-Warning "Backend health endpoint did not respond yet at $healthUrl. Continuing to start frontend..."
    }

    Write-Host "[3/3] Starting Vite frontend on http://localhost:$WebPort ..." -ForegroundColor Cyan
    $frontendProc = Start-Process -FilePath 'npm.cmd' `
        -ArgumentList @('run', 'dev', '--', '--port', "$WebPort", '--strictPort') `
        -WorkingDirectory $FrontendDir `
        -NoNewWindow `
        -PassThru

    # Wait briefly for Vite before opening browser
    $webUrl = "http://localhost:$WebPort"
    if (-not $NoBrowser) {
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Milliseconds 500
            if ($frontendProc.HasExited) { break }
            try {
                $resp = Invoke-WebRequest -Uri $webUrl -UseBasicParsing -TimeoutSec 2
                if ($resp.StatusCode -eq 200) { break }
            } catch {
                # Still starting up
            }
        }
        Start-Process $webUrl | Out-Null
    }

    Write-Host ''
    Write-Host "Song-to-Notes is running!" -ForegroundColor Green
    Write-Host "  App:      $webUrl" -ForegroundColor White
    Write-Host "  API docs: http://127.0.0.1:$ApiPort/docs" -ForegroundColor White
    Write-Host '  Press Ctrl+C to stop both servers.' -ForegroundColor DarkGray
    Write-Host ''

    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host ''
    Write-Host 'Stopping Song-to-Notes servers...' -ForegroundColor Yellow
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
        # Ensure child vite node process spawned via npm.cmd is cleaned up
        & taskkill /PID $frontendProc.Id /T /F >$null 2>&1
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
        & taskkill /PID $backendProc.Id /T /F >$null 2>&1
    }
    Write-Host 'Stopped.' -ForegroundColor Green
}
