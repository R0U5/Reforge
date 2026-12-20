# build.ps1 - one-command Windows build for Reforge.
# ASCII-only by rule. Run from the repo root:
#   .\packaging\build.ps1
# Optional: -RepoRoot <path> -Iscc <path> -SkipVmTest -RunBootstrap -Clean

[CmdletBinding()]
param(
    [string]$RepoRoot = (Get-Location).Path,
    [string]$Iscc = "",
    [switch]$SkipVmTest,
    [switch]$RunBootstrap,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Fail([string]$Message) {
    Write-Host ""
    Write-Host "BUILD FAILED: $Message" -ForegroundColor Red
    Write-Host "No silent half-install. See the console output above." -ForegroundColor Yellow
    exit 1
}

function Info([string]$Message) {
    Write-Host "[build] $Message"
}

function HashFile([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLowerInvariant()
}

function Assert-NoTokens([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $text = Get-Content -LiteralPath $Path -Raw
    if ($text -match '@[A-Z][A-Z0-9_]*@') {
        Fail "unfilled template token in $Path. Fill the packaging templates first."
    }
}

# --- paths and project -----------------------------------------------------
if (-not (Test-Path -LiteralPath $RepoRoot)) { Fail "RepoRoot does not exist: $RepoRoot" }
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$Packaging = Join-Path $RepoRoot 'packaging'
$ProjectFile = Join-Path $Packaging 'project.json'
$InstallerScript = Join-Path $Packaging 'installer.iss'
$ValidateScript = Join-Path $Packaging 'validate.ps1'
$AssetsDir = Join-Path $Packaging 'assets'
$Dist = Join-Path $RepoRoot 'dist'
$Payload = Join-Path $Dist 'payload'

if (-not (Test-Path -LiteralPath $ProjectFile)) { Fail "missing $ProjectFile" }
if (-not (Test-Path -LiteralPath $InstallerScript)) { Fail "missing $InstallerScript" }

$Project = Get-Content -LiteralPath $ProjectFile -Raw | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace($Project.appName)) { Fail "project.json: appName is required" }
if ($Project.version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$') {
    Fail "project.json: version must be SemVer, got '$($Project.version)'"
}
if ($Project.stack -ne 'python-ml-gpu') { Fail "project.json: this build.ps1 expects stack 'python-ml-gpu'" }
$Icon = Join-Path $RepoRoot $Project.icon
if (-not (Test-Path -LiteralPath $Icon)) { Fail "icon not found: $Icon" }
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot 'src\reforge\__main__.py'))) { Fail "missing src\reforge\__main__.py" }

if (-not $Iscc) {
    $isccCmd = Get-Command iscc -ErrorAction SilentlyContinue
    if (-not $isccCmd) { Fail "iscc (Inno Setup 6.x) not found on PATH. Add the Inno Setup bin folder to PATH or pass -Iscc <path>." }
    $Iscc = $isccCmd.Source
} elseif (-not (Test-Path -LiteralPath $Iscc)) {
    Fail "iscc not found: $Iscc"
}

Assert-NoTokens $InstallerScript

if ($Clean -and (Test-Path -LiteralPath $Dist)) {
    foreach ($path in @(
        (Join-Path $Dist 'payload'),
        (Join-Path $Dist 'version.json'),
        (Join-Path $Dist 'build')
    )) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
    Get-ChildItem -LiteralPath $Dist -Filter '*Setup*.exe' -File -ErrorAction SilentlyContinue | Remove-Item -Force
    $sums = Join-Path $Dist 'SHA256SUMS.txt'
    if (Test-Path -LiteralPath $sums) { Remove-Item -LiteralPath $sums -Force }
}
New-Item -ItemType Directory -Force -Path $Dist, $Payload, $AssetsDir | Out-Null

Info "app=$($Project.appName) version=$($Project.version) stack=$($Project.stack)"
Info "repo root: $RepoRoot"

# --- assets ----------------------------------------------------------------
$Python = $null
foreach ($candidate in @('python', 'python3')) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    & $cmd.Source -c "import PIL" 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        $Python = $cmd.Source
        break
    }
}
if (-not $Python) { Fail "Python 3 with Pillow was not found (needed for asset generation)" }
& $Python (Join-Path $Packaging 'make_assets.py') `
    --icon $Icon `
    --accent $Project.accent `
    --out $AssetsDir `
    --app-name $Project.appName
if ($LASTEXITCODE -ne 0) { Fail "asset generation failed" }

# --- stage the app payload ------------------------------------------------
Info "staging app payload"
if (Test-Path -LiteralPath $Payload) { Remove-Item -LiteralPath $Payload -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Payload | Out-Null

foreach ($relative in @(
    'src',
    'skills',
    'docs',
    'pyproject.toml',
    'README.md',
    'LICENSE',
    'requirements.txt'
)) {
    $source = Join-Path $RepoRoot $relative
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination (Join-Path $Payload (Split-Path -Leaf $relative)) -Recurse -Force
    }
}
New-Item -ItemType Directory -Force -Path (Join-Path $Payload 'packaging') | Out-Null
Copy-Item -LiteralPath (Join-Path $Packaging 'bootstrap.ps1') -Destination (Join-Path $Payload 'packaging\bootstrap.ps1') -Force
Copy-Item -LiteralPath (Join-Path $Packaging 'bootstrap.cmd') -Destination (Join-Path $Payload 'packaging\bootstrap.cmd') -Force

# --- version.json ----------------------------------------------------------
$VersionJson = [ordered]@{
    appName = $Project.appName
    version = $Project.version
    stack = $Project.stack
    appId = $Project.inno.appId
    builtUtc = (Get-Date).ToUniversalTime().ToString('o')
    launcher = $Project.launcher.target
    needsGpu = $Project.needsGpu
    needsNetwork = $Project.needsNetwork
}
$VersionJson | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $Dist 'version.json') -Encoding ASCII

# --- installer -------------------------------------------------------------
Get-ChildItem -LiteralPath $Dist -Filter '*Setup*.exe' -File -ErrorAction SilentlyContinue | Remove-Item -Force
Info "compiling Inno Setup installer"
& $Iscc $InstallerScript
if ($LASTEXITCODE -ne 0) { Fail "Inno Setup compilation failed" }

$Installer = Get-ChildItem -LiteralPath $Dist -Filter '*Setup*.exe' -File -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $Installer) { Fail "installer exe not found in dist" }

# --- validation and checksums -----------------------------------------------
$InstallerHash = HashFile $Installer.FullName
$Sums = Join-Path $Dist 'SHA256SUMS.txt'
"$($Installer.Name)  $InstallerHash" | Set-Content -LiteralPath $Sums -Encoding ASCII

Info "running validate.ps1"
$valArgs = @{ 'RepoRoot' = $RepoRoot; 'Installer' = $Installer.FullName }
if ($SkipVmTest) { $valArgs['SkipVmTest'] = $true }
if ($RunBootstrap) { $valArgs['RunBootstrap'] = $true }
& $ValidateScript @valArgs
if ($LASTEXITCODE -ne 0) { Fail "validate.ps1 failed" }

Info ""
Info "BUILD OK"
Info "  installer: $($Installer.FullName)"
Info "  sha256:    $InstallerHash"
Info "  sums:      $Sums"
exit 0