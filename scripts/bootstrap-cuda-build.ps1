#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$WorkspaceRoot = "",
    [string]$SidecarRepo = "aurarouter-cuda12",
    [string]$LlamaTag = "b13171",
    [string]$SmokeArch = "sm_86",
    [string]$ExtraArches = "",
    [string]$CudaVersion = "12.4",
    [string]$CudaInstallerUrl = "https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_551.78_windows.exe",
    [string[]]$CudaComponents = @("nvcc_12.4", "cudart_12.4", "cublas_12.4", "cublas_dev_12.4"),
    [string]$CacheDir = "",
    [switch]$SkipCudaInstall,
    [switch]$SkipBuild,
    [switch]$SmokeOnly,
    [switch]$DryRunOnly
)

$ErrorActionPreference = "Stop"

# --- Resolve paths relative to aurarouter repo if not explicitly supplied ---
if (-not $RepoRoot) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $RepoRoot = Split-Path -Parent $scriptDir
}
if (-not $WorkspaceRoot) {
    $WorkspaceRoot = Split-Path -Parent $RepoRoot
}
if (-not $CacheDir) {
    $CacheDir = Join-Path $env:TEMP "aurarouter-cuda-bootstrap"
}
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

# winget exit codes that mean "already present / no newer version"
$WingetNoOpCodes = @(-1978335189) # APPINSTALLER_CLI_ERROR_UPDATE_NOT_APPLICABLE

function Prepend-PathUnique([string[]]$Entries) {
    $existing = ($env:PATH -split ';') | Where-Object { $_ -and $_.Trim() -ne '' }
    $merged = New-Object System.Collections.Generic.List[string]
    foreach ($e in $Entries) {
        if ($e -and (Test-Path $e) -and ($merged -notcontains $e)) {
            $merged.Add($e)
        }
    }
    foreach ($e in $existing) {
        if ($merged -notcontains $e) {
            $merged.Add($e)
        }
    }
    $env:PATH = ($merged -join ';')
}

function Refresh-EnvPath {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath    = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH    = "$machinePath;$userPath"
}

function Find-CommandPath([string]$Name, [string[]]$FallbackPaths = @()) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    foreach ($p in $FallbackPaths) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

function Ensure-WingetPackage {
    param(
        [string]$Label,
        [string]$PackageId,
        [string]$CheckExe,
        [string[]]$FallbackPaths = @(),
        [string[]]$ExtraArgs = @()
    )
    $found = Find-CommandPath -Name $CheckExe -FallbackPaths $FallbackPaths
    if ($found) {
        Write-Host "[OK] $Label already present: $found" -ForegroundColor Green
        Prepend-PathUnique @((Split-Path -Parent $found))
        return $found
    }

    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget not available and '$CheckExe' was not found. Install $Label manually."
    }

    Write-Host "[CHECK->INSTALL] $Label ($PackageId)..." -ForegroundColor Cyan
    $wingetArgs = @(
        "install", "--id", $PackageId, "-e",
        "--accept-package-agreements", "--accept-source-agreements",
        "--disable-interactivity"
    ) + $ExtraArgs

    # Try machine scope first; if winget rejects scope, retry without --scope
    $attemptArgs = @("--scope", "machine") + $wingetArgs
    & winget @attemptArgs
    $code = $LASTEXITCODE

    if ($code -ne 0 -and ($WingetNoOpCodes -notcontains $code)) {
        Write-Warning "winget machine-scope returned $code for $PackageId; retrying default scope..."
        & winget @wingetArgs
        $code = $LASTEXITCODE
    }

    if ($code -ne 0 -and ($WingetNoOpCodes -notcontains $code)) {
        throw "winget failed for $Label ($PackageId) with exit code $code"
    }

    Refresh-EnvPath
    $found = Find-CommandPath -Name $CheckExe -FallbackPaths $FallbackPaths
    if (-not $found) {
        throw "$Label reported success (exit $code), but '$CheckExe' still wasn't found."
    }
    Write-Host "[OK] $Label ready: $found" -ForegroundColor Green
    Prepend-PathUnique @((Split-Path -Parent $found))
    return $found
}

function Ensure-Ninja {
    $found = Find-CommandPath -Name "ninja.exe" -FallbackPaths @(
        (Join-Path $CacheDir "ninja\ninja.exe"),
        "C:\Program Files\CMake\bin\ninja.exe"
    )
    if ($found) {
        Write-Host "[OK] Ninja already present: $found" -ForegroundColor Green
        Prepend-PathUnique @((Split-Path -Parent $found))
        return $found
    }

    $ninjaDir = Join-Path $CacheDir "ninja"
    $ninjaExe = Join-Path $ninjaDir "ninja.exe"
    $zip = Join-Path $CacheDir "ninja-win.zip"

    New-Item -ItemType Directory -Force -Path $ninjaDir | Out-Null
    if (-not (Test-Path $zip)) {
        Write-Host "[DOWNLOAD] Portable Ninja..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri "https://github.com/ninja-build/ninja/releases/latest/download/ninja-win.zip" -OutFile $zip -UseBasicParsing
    }
    Expand-Archive -Path $zip -DestinationPath $ninjaDir -Force
    if (-not (Test-Path $ninjaExe)) { throw "ninja.exe missing after archive extraction." }

    Prepend-PathUnique @($ninjaDir)
    Write-Host "[OK] Ninja staged: $ninjaExe" -ForegroundColor Green
    return $ninjaExe
}

function Ensure-VsDevEnv {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $clFound = Find-CommandPath -Name "cl.exe"
    if ($clFound -and $env:VCINSTALLDIR) {
        Write-Host "[OK] MSVC x64 environment already active: $clFound" -ForegroundColor Green
        return
    }
    if (-not (Test-Path $vswhere)) {
        Ensure-WingetPackage -Label "VS 2022 Build Tools" `
            -PackageId "Microsoft.VisualStudio.2022.BuildTools" `
            -CheckExe "vswhere.exe" `
            -FallbackPaths @($vswhere) `
            -ExtraArgs @("--override", "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended")
    }
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe still missing after VS Build Tools install." }

    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw "No Visual Studio / Build Tools installation with VC.Tools.x86.x64 found." }

    $devCmd = Join-Path $vsPath "Common7\Tools\VsDevCmd.bat"
    if (-not (Test-Path $devCmd)) { throw "VsDevCmd.bat missing at $devCmd" }

    cmd.exe /c "`"$devCmd`" -arch=x64 -host_arch=x64 && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
    Write-Host "[OK] Loaded MSVC x64 environment from $vsPath" -ForegroundColor Green
}

function Resolve-CudaDir([string]$Version) {
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (-not (Test-Path $base)) { return $null }
    $exact = Join-Path $base "v$Version"
    if (Test-Path (Join-Path $exact "bin\nvcc.exe")) { return $exact }
    $prefix = "v$($Version.Split('.')[0])."
    $match = Get-ChildItem $base -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "$prefix*" -and (Test-Path (Join-Path $_.FullName "bin\nvcc.exe")) } |
        Sort-Object Name -Descending | Select-Object -First 1
    return $(if ($match) { $match.FullName } else { $null })
}

function Ensure-CudaToolkit {
    param([switch]$UnattendedOnly)

    $cudaDir = Resolve-CudaDir -Version $CudaVersion
    if ($cudaDir) {
        Write-Host "[OK] CUDA toolkit found: $cudaDir" -ForegroundColor Green
    } elseif ($SkipCudaInstall) {
        throw "CUDA $CudaVersion not found and -SkipCudaInstall was set."
    } else {
        $installer = Join-Path $CacheDir "cuda_${CudaVersion}_installer.exe"
        if (-not (Test-Path $installer) -or (Get-Item $installer).Length -lt 2GB) {
            if (Test-Path $installer) { Remove-Item $installer -Force }
            Write-Host "[DOWNLOAD] CUDA $CudaVersion installer..." -ForegroundColor Cyan
            Start-BitsTransfer -Source $CudaInstallerUrl -Destination $installer
        }

        $silentArgs = @("-s") + $CudaComponents + @("-n")
        Write-Host "[INSTALL] CUDA $CudaVersion silent ($($silentArgs -join ' '))..." -ForegroundColor Cyan
        $proc = Start-Process -FilePath $installer -ArgumentList $silentArgs -Wait -PassThru
        $code = [int]$proc.ExitCode
        $uCode = [uint32]$proc.ExitCode

        if ($code -ne 0 -and -not $UnattendedOnly) {
            Write-Warning "Silent CUDA install returned $code (0x$($uCode.ToString('X8'))); retrying passive (-passive -noreboot)..."
            $proc = Start-Process -FilePath $installer -ArgumentList @("-passive", "-noreboot") -Wait -PassThru
            $code = [int]$proc.ExitCode
            $uCode = [uint32]$proc.ExitCode
        }

        if ($code -ne 0) {
            throw "CUDA installer failed with exit code $code (0x$($uCode.ToString('X8')) / $uCode)."
        }

        Refresh-EnvPath
        $cudaDir = Resolve-CudaDir -Version $CudaVersion
        if (-not $cudaDir) { throw "CUDA installer exited 0, but nvcc.exe was not found under v$CudaVersion*." }
    }

    $env:CUDA_PATH = $cudaDir
    Prepend-PathUnique @(
        (Join-Path $cudaDir "bin\x64"),
        (Join-Path $cudaDir "bin")
    )
}

# --- 1. Check-before-execute toolchain bootstrap ---
Ensure-WingetPackage -Label "CMake" -PackageId "Kitware.CMake" -CheckExe "cmake.exe" -FallbackPaths @(
    "C:\Program Files\CMake\bin\cmake.exe"
)
Ensure-VsDevEnv
$ninjaExe = Ensure-Ninja
Prepend-PathUnique @((Split-Path -Parent $ninjaExe))
Ensure-CudaToolkit

foreach ($req in @("cmake.exe", "ninja.exe", "cl.exe", "nvcc.exe", "git.exe")) {
    if (-not (Find-CommandPath -Name $req)) {
        throw "Preflight failed: '$req' not resolvable on PATH."
    }
}

if ($SkipBuild) {
    Write-Host "[OK] Toolchain preflight complete (-SkipBuild set)." -ForegroundColor Green
    return
}

# --- 2. Pre-flight target sidecar repo ---
$sidecarPath = Join-Path $WorkspaceRoot $SidecarRepo
$buildScript = Join-Path $sidecarPath "scripts\build_all_arches.py"
if (-not (Test-Path $buildScript)) {
    throw "Missing build script at $buildScript"
}

$dirty = git -C $sidecarPath status --porcelain
if ($dirty) {
    Write-Warning "Working tree in $SidecarRepo has uncommitted changes; build_all_arches.py may refuse or reset."
}

# --- 3. Dry-run & build ---
$pythonExe = Find-CommandPath -Name "python.exe"
if (-not $pythonExe) { throw "python.exe not found on PATH." }

& $pythonExe $buildScript --tag $LlamaTag --arches $SmokeArch --dry-run
if ($LASTEXITCODE -ne 0) { throw "Dry-run failed for $SidecarRepo ($SmokeArch)" }

if ($DryRunOnly) {
    Write-Host "[OK] Dry-run only complete." -ForegroundColor Green
    return
}

& $pythonExe $buildScript --tag $LlamaTag --arches $SmokeArch --force
if ($LASTEXITCODE -ne 0) { throw "Smoke build failed for $SidecarRepo ($SmokeArch)" }

if (-not $SmokeOnly -and $ExtraArches) {
    & $pythonExe $buildScript --tag $LlamaTag --arches $ExtraArches --force
    if ($LASTEXITCODE -ne 0) { throw "Extra arches build failed for $SidecarRepo ($ExtraArches)" }
}