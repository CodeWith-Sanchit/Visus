<#
.SYNOPSIS
Install the Visus executable from GitHub Releases and build the engine.

.DESCRIPTION
No admin rights needed: installs to <Prefix>\bin\visus.exe (default
%LOCALAPPDATA%\Visus) and uses the per-user data folder. Never touches
models\, generated\ or logs\. The PATH is not changed; a hint is printed.
Environment: VISUS_RELEASE_BASE overrides the download base URL; VISUS_HOME
overrides the data folder.

.PARAMETER Version
Release to install (default: latest).

.PARAMETER NoBuild
Do not build the engine (sd-server).

.PARAMETER Prefix
Install under this folder (default: %LOCALAPPDATA%\Visus).
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [switch]$NoBuild,
    [string]$Prefix = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Fail([string]$Message) {
    [Console]::Error.WriteLine("error: $Message")
    exit 1
}

$LocalAppData = $env:LOCALAPPDATA
if (-not $LocalAppData) { $LocalAppData = Join-Path $HOME "AppData\Local" }
if (-not $Prefix) { $Prefix = Join-Path $LocalAppData "Visus" }

# --- platform -> visus-windows-<arch> ---
switch ($env:PROCESSOR_ARCHITECTURE) {
    "AMD64" { $Arch = "x86_64" }
    "ARM64" { $Arch = "arm64" }
    default { Fail "unsupported CPU architecture: $($env:PROCESSOR_ARCHITECTURE)" }
}
$Asset = "visus-windows-$Arch.zip"

# --- where to download from ---
$Repo = if ($env:VISUS_REPO) { $env:VISUS_REPO } else { "guptasanchit90/visus" }
if ($env:VISUS_RELEASE_BASE) {
    $Base = $env:VISUS_RELEASE_BASE.TrimEnd("/")
} elseif ($Version) {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $Base = "https://github.com/$Repo/releases/download/$Tag"
} else {
    $Base = "https://github.com/$Repo/releases/latest/download"
}

# --- per-user data folder (same rules as data_dir() in the frozen app) ---
$Data = if ($env:VISUS_HOME) { $env:VISUS_HOME } else { Join-Path $LocalAppData "Visus" }

$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("visus-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Tmp | Out-Null
$BuildFailed = $false
try {
    Write-Host "Downloading $Asset from $Base"
    $ArchivePath = Join-Path $Tmp $Asset
    $SumsPath = Join-Path $Tmp "SHA256SUMS"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$Base/$Asset" -OutFile $ArchivePath
        Invoke-WebRequest -UseBasicParsing -Uri "$Base/SHA256SUMS" -OutFile $SumsPath
    } catch {
        Fail "could not download from ${Base}: $($_.Exception.Message)"
    }

    # --- verify (by file name; a missing entry aborts) ---
    $Expected = $null
    foreach ($Line in Get-Content $SumsPath) {
        $Parts = $Line.Trim(" ", "`t", "`r") -split "\s+", 2
        if ($Parts.Count -eq 2 -and $Parts[1].Trim("`r").TrimStart("*") -ieq $Asset) {
            $Expected = $Parts[0].Trim("`r").ToLowerInvariant()
            break
        }
    }
    if (-not $Expected) {
        Remove-Item -Force $ArchivePath
        Fail "SHA256SUMS has no entry for $Asset; download deleted, nothing installed"
    }
    $Actual = (Get-FileHash -Algorithm SHA256 -Path $ArchivePath).Hash.ToLowerInvariant()
    if ($Actual -ine $Expected) {
        Remove-Item -Force $ArchivePath
        Fail "checksum mismatch for $Asset (expected $Expected, got $Actual); download deleted, nothing installed"
    }
    Write-Host "Checksum OK"

    # --- extract and install ---
    $Extract = Join-Path $Tmp "x"
    Expand-Archive -Path $ArchivePath -DestinationPath $Extract -Force
    $New = Get-ChildItem -Path $Extract -Recurse -File -Filter "visus.exe" | Select-Object -First 1
    if (-not $New) { Fail "archive $Asset does not contain a 'visus.exe' executable" }

    $BinDir = Join-Path $Prefix "bin"
    New-Item -ItemType Directory -Force -Path $BinDir, (Join-Path $Data "bin"), (Join-Path $Data "models") | Out-Null
    $Exe = Join-Path $BinDir "visus.exe"
    $Staged = Join-Path $BinDir ".visus.new.exe"
    Copy-Item -Force $New.FullName $Staged
    Move-Item -Force $Staged $Exe
    Write-Host "Installed $Exe"

    # --- engine ---
    if (-not $NoBuild) {
        Write-Host "Building the engine (sd-server) ..."
        $PreviousHome = $env:VISUS_HOME
        $env:VISUS_HOME = $Data
        try {
            & $Exe build-engine
            if ($LASTEXITCODE -ne 0) { $BuildFailed = $true }
        } catch {
            [Console]::Error.WriteLine($_.Exception.Message)
            $BuildFailed = $true
        } finally {
            if ($null -eq $PreviousHome) { Remove-Item Env:\VISUS_HOME -ErrorAction SilentlyContinue }
            else { $env:VISUS_HOME = $PreviousHome }
        }
    } else {
        Write-Host "Skipping the engine build (-NoBuild); run 'visus build-engine' later."
    }
} finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}

# --- summary ---
Write-Host ""
Write-Host "Visus is installed."
Write-Host "  Executable:  $Exe"
Write-Host "  Data folder: $Data"
$OnPath = ($env:PATH -split ";") -contains $BinDir
if (-not $OnPath) {
    Write-Host "  Add it to your PATH for this session:  `$env:PATH = `"$BinDir;`$env:PATH`""
}
Write-Host ""
Write-Host "Model files expected under $Data\models\ (not downloaded by this script):"
Write-Host "  diffusion_models\flux-2-klein-4b-Q8_0.gguf          leejet/FLUX.2-klein-4B-GGUF"
Write-Host "  diffusion_models\z_image_turbo-Q8_0.gguf            leejet/Z-Image-Turbo-GGUF"
Write-Host "  diffusion_models\flux3-image-klein-Q8_0.gguf        leejet/flux-3-image-klein-GGUF"
Write-Host "  text_encoders\Qwen3-4B-Q4_K_M.gguf                  unsloth/Qwen3-4B-GGUF"
Write-Host "  text_encoders\Qwen3-4B-Instruct-2507-Q4_K_M.gguf    unsloth (Z-Image)"
Write-Host "  text_encoders\Qwen3VL-4B-Instruct-Q4_K_M.gguf       Qwen (FLUX.3)"
Write-Host "  vae\ae.safetensors                                  Comfy-Org/Flux-2-Klein-4B"
Write-Host "  vae\ae_flux.safetensors                             Comfy-Org/Z-Image-Turbo"
Write-Host ""
Write-Host "Then start it with:  visus start"

if ($BuildFailed) {
    [Console]::Error.WriteLine("")
    [Console]::Error.WriteLine("error: the engine build failed (see the output above). Visus stays installed;")
    [Console]::Error.WriteLine("fix what it reported (compiler, CMake) and run 'visus build-engine' again.")
    exit 1
}
