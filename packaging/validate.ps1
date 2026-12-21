# validate.ps1 - acceptance checks for Reforge packaging.
# ASCII-only by rule.
#
# Static checks always run. Full install/upgrade/uninstall checks run on Windows
# unless -SkipVmTest is specified. -RunBootstrap is accepted for build.ps1
# compatibility; the full matrix already runs bootstrap --version.

[CmdletBinding()]
param(
    [string]$RepoRoot = (Get-Location).Path,
    [string]$Installer = "",
    [switch]$SkipVmTest,
    [switch]$RunBootstrap
)

$ErrorActionPreference = 'Stop'
$script:Failures = New-Object System.Collections.ArrayList
$script:Warnings = New-Object System.Collections.ArrayList

function Check([string]$Name, [bool]$Ok, [string]$Detail = "") {
    if ($Ok) {
        Write-Host "PASS  $Name"
    } else {
        $detailText = if ($Detail) { "- $Detail" } else { "" }
        Write-Host "FAIL  $Name $detailText" -ForegroundColor Red
        [void]$script:Failures.Add($Name)
    }
}

function Warn([string]$Name, [string]$Detail = "") {
    $detailText = if ($Detail) { "- $Detail" } else { "" }
    Write-Host "WARN  $Name $detailText" -ForegroundColor Yellow
    [void]$script:Warnings.Add($Name)
}

function Fail([string]$Name, [string]$Detail = "") {
    Check $Name $false $Detail
}

function Check-ImageSize([string]$Path, [int]$Width, [int]$Height) {
    if ($IsWindowsOs) {
        Add-Type -AssemblyName System.Drawing -ErrorAction SilentlyContinue
        try {
            $img = [System.Drawing.Image]::FromFile($Path)
            $ok = ($img.Width -eq $Width -and $img.Height -eq $Height)
            $detail = "$($img.Width)x$($img.Height)"
            $img.Dispose()
            Check "image is ${Width}x${Height}" $ok $detail
        } catch {
            Check "image is ${Width}x${Height}" $false $_.Exception.Message
        }
        return
    }

    $py = (Get-Command python3 -ErrorAction SilentlyContinue).Source
    if (-not $py) {
        Check "image is ${Width}x${Height}" $false "python3 not found for cross-platform asset check"
        return
    }
    $code = 'import sys; from PIL import Image; im=Image.open(sys.argv[1]); print(im.width, im.height)'
    $out = & $py -c $code $Path 2>&1
    if ($LASTEXITCODE -ne 0) {
        Check "image is ${Width}x${Height}" $false ($out -join ' ')
        return
    }
    $parts = ($out -join ' ').Trim() -split '\s+'
    $ok = ($parts.Count -ge 2 -and [int]$parts[0] -eq $Width -and [int]$parts[1] -eq $Height)
    Check "image is ${Width}x${Height}" $ok ($parts -join 'x')
}

function Resolve-Repo([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return (Get-Location).Path }
    return (Resolve-Path -LiteralPath $Path).Path
}

$Repo = Resolve-Repo $RepoRoot
$IsWindowsOs = ($env:OS -eq 'Windows_NT')
$Packaging = Join-Path $Repo 'packaging'
$Dist = Join-Path $Repo 'dist'
$ProjectFile = Join-Path $Packaging 'project.json'
$InstallerScript = Join-Path $Packaging 'installer.iss'

Write-Host "== reforge validation =="
Write-Host "repo: $Repo"

# --- required files --------------------------------------------------------
Check "project.json exists" (Test-Path -LiteralPath $ProjectFile)
Check "installer.iss exists" (Test-Path -LiteralPath $InstallerScript)
Check "build.ps1 exists" (Test-Path -LiteralPath (Join-Path $Packaging 'build.ps1'))
Check "make_assets.py exists" (Test-Path -LiteralPath (Join-Path $Packaging 'make_assets.py'))
Check "release.yml exists" (Test-Path -LiteralPath (Join-Path $Packaging 'release.yml'))
Check "bootstrap.ps1 exists" (Test-Path -LiteralPath (Join-Path $Packaging 'bootstrap.ps1'))
Check "bootstrap.cmd exists" (Test-Path -LiteralPath (Join-Path $Packaging 'bootstrap.cmd'))
Check "static entry exists" (Test-Path -LiteralPath (Join-Path $Repo 'src\reforge\__main__.py')) "src/reforge/__main__.py"

if (-not (Test-Path -LiteralPath $ProjectFile)) {
    Write-Host ""
    Write-Host "Validation aborted: project.json is missing." -ForegroundColor Red
    exit 1
}

$Project = Get-Content -LiteralPath $ProjectFile -Raw | ConvertFrom-Json
$AppName = $Project.appName
$Version = $Project.version

# --- project values --------------------------------------------------------
Check "appName is non-empty" (-not [string]::IsNullOrWhiteSpace($AppName)) $AppName
Check "version is SemVer" ($Version -match '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$') $Version
Check "stack is python-ml-gpu" ($Project.stack -eq 'python-ml-gpu') $Project.stack
Check "icon exists" (Test-Path -LiteralPath (Join-Path $Repo $Project.icon)) $Project.icon
Check "needsGpu declared" ($Project.needsGpu -eq $true) $Project.needsGpu
Check "needsNetwork declared" ($Project.needsNetwork -eq $true) $Project.needsNetwork

$appId = $Project.inno.appId
$guidOk = $false
if (-not [string]::IsNullOrWhiteSpace($appId)) {
    $parsed = [guid]::Empty
    $guidOk = [guid]::TryParse($appId, [ref]$parsed)
}
Check "AppId is a valid GUID" $guidOk $appId

# --- ASCII rule for .ps1 ---------------------------------------------------
$ps1Files = Get-ChildItem -LiteralPath $Packaging -Recurse -File -Filter *.ps1 -ErrorAction SilentlyContinue
$nonAscii = @()
foreach ($f in $ps1Files) {
    $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
    foreach ($b in $bytes) {
        if ($b -gt 127) { $nonAscii += $f.FullName; break }
    }
}
Check "all packaging .ps1 files are ASCII" ($nonAscii.Count -eq 0) ($nonAscii -join '; ')

# --- placeholder token rule ------------------------------------------------
$tokenPattern = '@[A-Z][A-Z0-9_]*@'
$tokens = @()
foreach ($rel in @('installer.iss', 'release.yml', 'README.packaging.md')) {
    $p = Join-Path $Packaging $rel
    if (Test-Path -LiteralPath $p) {
        $text = Get-Content -LiteralPath $p -Raw
        foreach ($m in [regex]::Matches($text, $tokenPattern)) {
            $tokens += "${rel}:$($m.Value)"
        }
    }
}
Check "no unfilled @TOKENS@ in final packaging" ($tokens.Count -eq 0) ($tokens -join '; ')

# --- hardcoded ports / machine paths in packaging scripts --------------------
$suspiciousPorts = @()
$suspiciousPaths = @()
foreach ($f in Get-ChildItem -LiteralPath $Packaging -Recurse -File -ErrorAction SilentlyContinue) {
    if ($f.FullName -eq $PSCommandPath) { continue }
    if ($f.Extension -notin @('.ps1', '.iss', '.yml', '.yaml', '.py', '.c', '.go', '.json', '.md', '.cmd')) { continue }
    $text = Get-Content -LiteralPath $f.FullName -Raw -ErrorAction SilentlyContinue
    if (-not $text) { continue }
    foreach ($m in [regex]::Matches($text, '(?<!:):\d{2,5}\b')) {
        if ($m.Value -match ':(8080|3000|18789|5000|8000|8888)\b') {
            $suspiciousPorts += "$($f.Name):$($m.Value)"
        }
    }
    foreach ($m in [regex]::Matches($text, '(?i)[A-Za-z]:\\Users\\|/home/|/Users/')) {
        $suspiciousPaths += "$($f.Name):$($m.Value)"
    }
}
Check "no hardcoded dev ports in packaging" ($suspiciousPorts.Count -eq 0) ($suspiciousPorts -join '; ')
Check "no machine-specific paths in packaging" ($suspiciousPaths.Count -eq 0) ($suspiciousPaths -join '; ')

# --- bootstrap requirements -------------------------------------------------
$bootstrap = Join-Path $Packaging 'bootstrap.ps1'
if (Test-Path -LiteralPath $bootstrap) {
    $b = Get-Content -LiteralPath $bootstrap -Raw
    Check "bootstrap installs torch" ($b -match "torch==2\.9\.1") ""
    Check "bootstrap installs the project editable" ($b -match "pip install -e") ""
    Check "bootstrap installs the emoji extra" ($b -match "\[emoji\]") ""
    Check "bootstrap checks base dependencies" ($b -match 'import torch, transformers, peft, trl, datasets') ""
    Check "bootstrap logs" ($b -match 'bootstrap\.log') ""
    Check "bootstrap has a single-instance mutex" ($b -match 'Reforge-SingleInstance') ""
    Check "bootstrap handles --version" ($b -match "--version") ""
}
$cmd = Join-Path $Packaging 'bootstrap.cmd'
if (Test-Path -LiteralPath $cmd) {
    $c = Get-Content -LiteralPath $cmd -Raw
    Check "bootstrap.cmd uses ExecutionPolicy Bypass for this file" ($c -match 'ExecutionPolicy\s+Bypass') ""
    Check "bootstrap.cmd invokes bootstrap.ps1" ($c -match 'bootstrap\.ps1') ""
}

$Build = Join-Path $Packaging 'build.ps1'
if (Test-Path -LiteralPath $Build) {
    $b = Get-Content -LiteralPath $Build -Raw
    Check "build.ps1 stages bootstrap.ps1" ($b -match 'bootstrap\.ps1') ""
    Check "build.ps1 stages bootstrap.cmd" ($b -match 'bootstrap\.cmd') ""
    Check "build.ps1 writes version.json" ($b -match 'version\.json') ""
    Check "build.ps1 does not use PyInstaller" ($b -notmatch 'PyInstaller') ""
    Check "build.ps1 invokes iscc" ($b -match 'iscc') ""
    Check "build.ps1 -Clean does not delete the whole dist" ($b -notmatch 'Remove-Item -LiteralPath \$Dist -Recurse') ""
}

# --- installer.iss requirements --------------------------------------------
if (Test-Path -LiteralPath $InstallerScript) {
    $iss = Get-Content -LiteralPath $InstallerScript -Raw
    Check "installer per-user, no elevation" ($iss -match 'PrivilegesRequired=lowest') ""
    Check "installer does not require admin" ($iss -notmatch 'PrivilegesRequired=admin') ""
    Check "installer installs under LOCALAPPDATA" ($iss -match 'DefaultDirName=\{localappdata\}') ""
    Check "installer has no HKLM registry writes" ($iss -notmatch '(?i)\bHKLM\b') ""
    Check "installer supports upgrades in place" ($iss -match 'UsePreviousAppDir=yes') ""
    Check "installer closes applications on upgrade" ($iss -match 'CloseApplications=yes') ""
    Check "installer restart-replaces on upgrade" ($iss -match 'restartreplace') ""
    Check "installer has silent-friendly logging" ($iss -match 'SetupLogging=yes') ""
    Check "installer writes version.json postinstall" ($iss -match 'WriteVersionInfoFile' -and $iss -match 'ssPostInstall') ""
    Check "installer has Start Menu icon" ($iss -match '\{group\}') ""
    Check "installer has Desktop task (unchecked)" ($iss -match 'Flags: unchecked') ""
    Check "installer includes app payload" ($iss -match 'dist\\payload') ""
    Check "installer includes bootstrap launcher" ($iss -match 'bootstrap\.cmd') ""
    Check "installer uninstall targets only app dir" ($iss -match 'Type: filesandordirs; Name: "\{app\}"') ""
    Check "installer does not target APPDATA" ($iss -notmatch '(?i)\bAPPDATA\b') ""
    Check "installer has no placeholder AppId" ($iss -notmatch 'A1B2C3D4|E5F6-7890') ""
}

# --- assets -----------------------------------------------------------------
Check "app.ico exists" (Test-Path -LiteralPath (Join-Path $Packaging 'assets\app.ico'))
Check "wizard 164x314 exists" (Test-Path -LiteralPath (Join-Path $Packaging 'assets\wizard.bmp'))
Check "wizard 55x55 exists" (Test-Path -LiteralPath (Join-Path $Packaging 'assets\wizard_small.bmp'))

if (Test-Path -LiteralPath (Join-Path $Packaging 'assets\wizard.bmp')) {
    Check-ImageSize (Join-Path $Packaging 'assets\wizard.bmp') 164 314
}
if (Test-Path -LiteralPath (Join-Path $Packaging 'assets\wizard_small.bmp')) {
    Check-ImageSize (Join-Path $Packaging 'assets\wizard_small.bmp') 55 55
}

# --- release.yml requirements ----------------------------------------------
$Release = Join-Path $Packaging 'release.yml'
if (Test-Path -LiteralPath $Release) {
    $ry = Get-Content -LiteralPath $Release -Raw
    Check "release triggers on v* tags" ($ry -match 'v\*') ""
    Check "release runs on windows-latest" ($ry -match 'windows-latest') ""
    Check "release publishes SHA256SUMS" ($ry -match 'SHA256SUMS') ""
    $floating = @([regex]::Matches($ry, 'uses:\s*[^\s@]+@(v[0-9]+|main|master)\b') | ForEach-Object { $_.Value })
    Check "all GitHub Actions pinned to commit SHAs" ($floating.Count -eq 0) ($floating -join '; ')
}

# --- installer artifact and checksums ---------------------------------------
if ([string]::IsNullOrWhiteSpace($Installer)) {
    $candidate = Get-ChildItem -LiteralPath $Dist -Filter '*Setup*.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($candidate) { $Installer = $candidate.FullName }
}
if ($Installer -and (Test-Path -LiteralPath $Installer)) {
    Check "installer exists" $true $Installer
    $sums = Join-Path (Split-Path -Parent $Installer) 'SHA256SUMS.txt'
    if (Test-Path -LiteralPath $sums) {
        $expected = (Get-Content -LiteralPath $sums | Where-Object { $_ -match [regex]::Escape((Split-Path -Leaf $Installer)) }) -replace '^.*\s+', ''
        $actual = (Get-FileHash -Algorithm SHA256 -Path $Installer).Hash.ToLowerInvariant()
        Check "installer checksum matches SHA256SUMS" ($expected -and $actual -eq $expected.ToLowerInvariant()) "$actual vs $expected"
    } else {
        Warn "SHA256SUMS.txt not found next to installer"
    }
} else {
    Warn "installer exe not found; build before running full validation"
}

# --- optional full Windows test --------------------------------------------
if ($SkipVmTest) {
    Warn "full install/uninstall test skipped (-SkipVmTest)"
} elseif (-not $IsWindowsOs) {
    Warn "full install/uninstall test skipped (not Windows); Linux build cannot prove Windows behavior"
} elseif (-not $Installer -or -not (Test-Path -LiteralPath $Installer)) {
    Warn "full install/uninstall test skipped (no installer)"
} else {
    Write-Host ""
    Write-Host "-- full Windows install test --"
    $InstallDir = Join-Path $env:LOCALAPPDATA "Programs\$AppName"
    $DataSentinel = Join-Path $env:APPDATA "$AppName-validate-sentinel.txt"
    $BootstrapPs1 = Join-Path $InstallDir 'packaging\bootstrap.ps1'
    $BootstrapCmd = Join-Path $InstallDir 'packaging\bootstrap.cmd'

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $DataSentinel) | Out-Null
    Set-Content -LiteralPath $DataSentinel -Value 'preserve-me' -Encoding ASCII

    $installArgs = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART')
    $p = Start-Process -FilePath $Installer -ArgumentList $installArgs -Wait -PassThru
    Check "silent install exits 0" ($p.ExitCode -eq 0) "exit $($p.ExitCode)"
    Check "installed under LOCALAPPDATA\Programs" (Test-Path -LiteralPath $InstallDir)
    Check "bootstrap.ps1 installed" (Test-Path -LiteralPath $BootstrapPs1)
    Check "bootstrap.cmd installed" (Test-Path -LiteralPath $BootstrapCmd)
    Check "version.json installed" (Test-Path -LiteralPath (Join-Path $InstallDir 'version.json'))
    Check "source payload installed" (Test-Path -LiteralPath (Join-Path $InstallDir 'src\reforge\__main__.py'))

    $sb = Start-Process -FilePath $BootstrapCmd -ArgumentList '--version' -Wait -PassThru
    Check "bootstrap --version exits 0" ($sb.ExitCode -eq 0) "exit $($sb.ExitCode)"

    # Upgrade: pre-seed a stale version, reinstall, and confirm it is rewritten.
    Set-Content -LiteralPath (Join-Path $InstallDir 'version.json') -Value '{"version":"STALE"}' -Encoding ASCII
    $pu = Start-Process -FilePath $Installer -ArgumentList $installArgs -Wait -PassThru
    Check "upgrade exits 0" ($pu.ExitCode -eq 0) "exit $($pu.ExitCode)"
    $versionJson = Get-Content -LiteralPath (Join-Path $InstallDir 'version.json') -Raw
    Check "upgrade rewrites version.json" ($versionJson -match '"version"\s*:\s*"1\.2\.0"') $versionJson
    Check "install dir still present after upgrade" (Test-Path -LiteralPath $InstallDir)

    $uninst = Get-ChildItem -LiteralPath $InstallDir -Filter 'unins*.exe' -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($uninst) {
        $pnu = Start-Process -FilePath $uninst.FullName -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART' -Wait -PassThru
        Check "uninstall exits 0" ($pnu.ExitCode -eq 0) "exit $($pnu.ExitCode)"
        Start-Sleep -Seconds 2
        Check "program files removed after uninstall" (-not (Test-Path -LiteralPath $InstallDir))
        Check "APPDATA sentinel preserved" (Test-Path -LiteralPath $DataSentinel)
        Check "LOCALAPPDATA logs preserved" (Test-Path -LiteralPath (Join-Path $env:LOCALAPPDATA 'Reforge\logs\bootstrap.log'))
    } else {
        Check "uninstaller found" $false
    }

    Remove-Item -LiteralPath $DataSentinel -Force -ErrorAction SilentlyContinue
}

Write-Host ""
if ($script:Failures.Count -gt 0) {
    Write-Host "VALIDATION FAILED: $($script:Failures.Count) check(s)" -ForegroundColor Red
    foreach ($f in $script:Failures) { Write-Host "  - $f" }
    exit 1
}

if ($SkipVmTest -or -not $IsWindowsOs -or -not $Installer) {
    Write-Host "VALIDATION PASSED (static checks; full Windows test not run)" -ForegroundColor Green
} else {
    Write-Host "VALIDATION PASSED (static and full Windows tests)" -ForegroundColor Green
}
exit 0