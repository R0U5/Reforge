# bootstrap.ps1 - Reforge first-run environment and launcher.
#
# Reforge needs torch/transformers/peft/TRL, so the installer does not freeze
# them. This script creates an isolated .venv next to the install, installs the
# CUDA or CPU torch build, installs the project plus the optional emoji extra,
# then runs the CLI or web UI. Logs are per-user under %LOCALAPPDATA%\Reforge\logs.
#
# ASCII-only by rule. No elevation is required.

[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$NoLaunch,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ScriptArgs
)

$ErrorActionPreference = 'Stop'

$PackagingDir = $PSScriptRoot
$Root = Split-Path -Parent $PackagingDir
$DataDir = Join-Path $env:LOCALAPPDATA 'Reforge'
$LogDir = Join-Path $DataDir 'logs'
$LogPath = Join-Path $LogDir 'bootstrap.log'
$VenvDir = Join-Path $Root '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date).ToUniversalTime().ToString('o'), $Message
    Write-Host $line
    try { Add-Content -LiteralPath $LogPath -Value $line -Encoding ASCII } catch { }
}

function Fail {
    param([string]$Message)
    Write-Log "ERROR: $Message"
    Write-Host ''
    Write-Host "Reforge failed: $Message" -ForegroundColor Red
    Write-Host "Log: $LogPath" -ForegroundColor Yellow
    exit 1
}

function Find-Python {
    foreach ($name in @('python', 'python3', 'py')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            $version = & $cmd.Source --version 2>&1
            if ($version -match 'Python (\d+)\.(\d+)') {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if ($major -gt 3 -or ($major -eq 3 -and $minor -ge 10)) {
                    return $cmd.Source
                }
            }
        } catch {
            continue
        }
    }
    return $null
}

function Install-Python {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) { return $false }
    Write-Log 'Python 3.10+ not found; attempting winget install of Python 3.12...'
    & $winget.Source install --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements -e --silent
    if ($LASTEXITCODE -ne 0) { return $false }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    return $true
}

function Test-Torch {
    if (-not (Test-Path -LiteralPath $VenvPython)) { return $false }
    # PS 5.1 wraps native stderr in ErrorRecords even with 2>$null, and
    # $ErrorActionPreference = 'Stop' turns them into terminating errors.
    # Probes are expected to fail on a fresh venv, so relax it locally.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'SilentlyContinue'
    try {
        & $VenvPython -c "import torch" 2>$null | Out-Null
        $ok = ($LASTEXITCODE -eq 0)
    } catch {
        $ok = $false
    } finally {
        $ErrorActionPreference = $prev
    }
    return $ok
}

function Test-Base {
    if (-not (Test-Path -LiteralPath $VenvPython)) { return $false }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'SilentlyContinue'
    try {
        & $VenvPython -c "import torch, transformers, peft, trl, datasets" 2>$null | Out-Null
        $ok = ($LASTEXITCODE -eq 0)
    } catch {
        $ok = $false
    } finally {
        $ErrorActionPreference = $prev
    }
    return $ok
}

function Prepare-Environment {
    if (Test-Base) { return }

    $python = Find-Python
    if (-not $python) {
        if (-not (Install-Python)) { Fail 'Python 3.10+ is required and could not be installed automatically.' }
        $python = Find-Python
    }
    if (-not $python) { Fail 'Python 3.10+ was not found on PATH after installation.' }
    Write-Log "Using Python: $python"

    if (-not (Test-Path -LiteralPath $VenvDir)) {
        Write-Log 'Creating per-user virtual environment...'
        & $python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { Fail "venv creation failed with exit code $LASTEXITCODE." }
    }

    Write-Log 'Upgrading pip/wheel...'
    & $VenvPython -m pip install --upgrade pip wheel --quiet
    if ($LASTEXITCODE -ne 0) { Fail 'pip upgrade failed.' }

    if (-not (Test-Torch)) {
        $useCpu = $Cpu
        if (-not $Cpu -and -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            $useCpu = $true
        }
        $index = if ($useCpu) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu126' }
        Write-Log "Installing torch 2.9.1 (CPU=$useCpu) from $index..."
        & $VenvPython -m pip install 'torch==2.9.1' --index-url $index
        if ($LASTEXITCODE -ne 0) { Fail "torch install failed with exit code $LASTEXITCODE." }
    }

    Write-Log 'Installing Reforge and dependencies...'
    Push-Location $Root
    try {
        & $VenvPython -m pip install -e '.[emoji]'
        if ($LASTEXITCODE -ne 0) { Fail "pip install -e failed with exit code $LASTEXITCODE." }
    } finally {
        Pop-Location
    }
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\Reforge-SingleInstance')
$hasMutex = $false
try { $hasMutex = $mutex.WaitOne(0) } catch { $hasMutex = $false }
if (-not $hasMutex) {
    Write-Log 'Another Reforge instance is already running; exiting.'
    exit 0
}

try {
    Write-Log "Root: $Root"
    Prepare-Environment
    Write-Log 'Verifying base dependencies...'
    # torch prints a harmless warning to stderr on Windows; with
    # $ErrorActionPreference = 'Stop' PS 5.1 would turn it into a terminating
    # error. Judge by exit code only.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'SilentlyContinue'
    try {
        & $VenvPython -c "import torch, transformers, peft, trl, datasets" 2>$null | Out-Null
        $importExit = $LASTEXITCODE
    } catch {
        $importExit = 1
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($importExit -ne 0) { Fail 'base dependency import check failed.' }

    if ($ScriptArgs -contains '--version') {
        $version = & $VenvPython -c "import importlib.metadata; print(importlib.metadata.version('reforge'))"
        if ($LASTEXITCODE -ne 0) { Fail 'Could not read installed package version.' }
        Write-Host "Reforge $version"
        exit 0
    }

    if ($NoLaunch) {
        Write-Log 'Environment ready; --NoLaunch requested.'
        exit 0
    }

    if ($ScriptArgs.Count -eq 0) {
        Write-Log 'Starting Reforge web UI...'
        & $VenvPython -m reforge webui
    } else {
        Write-Log "Running: reforge $($ScriptArgs -join ' ')"
        & $VenvPython -m reforge @ScriptArgs
    }
    exit $LASTEXITCODE
}
finally {
    if ($hasMutex) {
        try { $mutex.ReleaseMutex() } catch { }
    }
    $mutex.Dispose()
}