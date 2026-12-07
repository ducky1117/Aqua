<#
.SYNOPSIS
  Aqua — Sea-Thru Studio Windows release packager (Portable ZIP + NSIS .exe + .msi).

.DESCRIPTION
  Windows PowerShell 5.1 compatible (no && / || / ternary / ?? operators).

  Produces in -OutDir (default aqua_desktop\dist):
    Aqua-Studio-Portable-win64\          portable folder (exe, onnxruntime*.dll, models\, README.txt)
    Aqua-Studio-Portable-win64.zip       zipped portable folder
    *_x64-setup.exe                       NSIS installer   (unless -SkipInstallers)
    *_x64_*.msi                           WiX MSI installer (unless -SkipInstallers)
    SHA256SUMS.txt                        sha256 of every release artifact

.PARAMETER SkipInstallers
  Do not build the NSIS / MSI bundles (the release exe is still built with `tauri build --no-bundle`).
.PARAMETER SkipPortable
  Do not assemble the portable folder / ZIP.
.PARAMETER DryRun
  Print the plan (paths, commands, detected inputs) without building or writing anything. Exits 0.
.PARAMETER ModelPath
  Path to depth_anything_v2_small.onnx to bundle into the portable models\ folder.
  Default: <repo>\models\depth_anything_v2_small.onnx (skipped with a note when missing, e.g. in CI).
.PARAMETER OutDir
  Output directory. Default: aqua_desktop\dist
.PARAMETER IncludeFfmpeg
  Copy ffmpeg.exe / ffprobe.exe found on PATH next to aqua-studio.exe in the portable folder.
.PARAMETER NoBuild
  Skip `tauri build` and package the existing outputs in src-tauri\target\release (and bundle\).
.PARAMETER ExeName
  Release binary name produced by src-tauri. Default: aqua-studio.exe

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1 -DryRun
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1 -IncludeFfmpeg
#>
[CmdletBinding()]
param(
  [switch]$SkipInstallers,
  [switch]$SkipPortable,
  [switch]$DryRun,
  [string]$ModelPath = "",
  [string]$OutDir = "",
  [switch]$IncludeFfmpeg,
  [switch]$NoBuild,
  [string]$ExeName = "aqua-studio.exe"
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------- paths
$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$DesktopDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$RepoRoot   = (Resolve-Path (Join-Path $DesktopDir "..")).Path
$TauriDir   = Join-Path $DesktopDir "src-tauri"
$ReleaseDir = Join-Path $TauriDir "target\release"
$BundleDir  = Join-Path $ReleaseDir "bundle"
if ([string]::IsNullOrWhiteSpace($OutDir)) { $OutDir = Join-Path $DesktopDir "dist" }
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path (Get-Location).Path $OutDir }
if ([string]::IsNullOrWhiteSpace($ModelPath)) { $ModelPath = Join-Path $RepoRoot "models\depth_anything_v2_small.onnx" }

$PortableName = "Aqua-Studio-Portable-win64"
$PortableDir  = Join-Path $OutDir $PortableName
$PortableZip  = Join-Path $OutDir ($PortableName + ".zip")
$SumsFile     = Join-Path $OutDir "SHA256SUMS.txt"
$IsCI = -not [string]::IsNullOrEmpty($env:GITHUB_ACTIONS)

function Write-Step([string]$msg) { Write-Host ""; Write-Host ("==> " + $msg) -ForegroundColor Cyan }
function Write-Info([string]$msg) { Write-Host ("    " + $msg) }
function Write-Warn2([string]$msg) { Write-Host ("    [warn] " + $msg) -ForegroundColor Yellow }

function Invoke-Native([string]$exe, [string[]]$arguments, [string]$workDir) {
  if ($NoBuild) { Write-Info ("(skipped by -NoBuild) " + $exe + " " + ($arguments -join " ")); return }
  Write-Info ("> " + $exe + " " + ($arguments -join " ") + "   (in " + $workDir + ")")
  if ($DryRun) { return }
  Push-Location $workDir
  try {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw ("Command failed with exit code " + $LASTEXITCODE + ": " + $exe + " " + ($arguments -join " ")) }
  } finally {
    Pop-Location
  }
}

function Get-Sha256([string]$path) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant() }

function Format-Size([long]$bytes) {
  if ($bytes -ge 1GB) { return ("{0:N2} GB" -f ($bytes / 1GB)) }
  if ($bytes -ge 1MB) { return ("{0:N1} MB" -f ($bytes / 1MB)) }
  if ($bytes -ge 1KB) { return ("{0:N1} KB" -f ($bytes / 1KB)) }
  return ("{0} B" -f $bytes)
}

function Find-ReleaseExe {
  $preferred = Join-Path $ReleaseDir $ExeName
  if (Test-Path -LiteralPath $preferred) { return $preferred }
  if (-not (Test-Path -LiteralPath $ReleaseDir)) { return $null }
  $cands = @(Get-ChildItem -LiteralPath $ReleaseDir -Filter "*.exe" -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notmatch "^(build-script|.*-setup)" } | Sort-Object LastWriteTime -Descending)
  if ($cands.Count -gt 0) { return $cands[0].FullName }
  return $null
}

$PortableReadme = @"
Aqua - Sea-Thru Studio (Portable, Windows x64)
==============================================

[한국어] 빠른 시작
  1. 이 폴더를 원하는 위치(예: D:\Apps\Aqua-Studio)에 압축 해제합니다.
  2. aqua-studio.exe 를 실행합니다. (설치 불필요, WebView2 런타임은 Windows 10/11 기본 포함)
  3. [일괄 처리 & 설정] 탭 > "모델 파일 선택 (.onnx)" 으로 깊이 모델을 지정합니다.
     - 권장 위치: 이 폴더의 models\depth_anything_v2_small.onnx (+ .meta.json)
  4. [사진 보정] 탭에서 "파일 열기" / "폴더 열기" 로 RAW(ORF/DNG/CR3/NEF/ARW) 또는 JPG 를 엽니다.
  5. 영상 복원은 FFmpeg 가 필요합니다: ffmpeg.exe / ffprobe.exe 를 PATH 에 두거나 이 폴더에 복사하세요.
  GPU 가속: DirectX 12 지원 GPU(DirectML)에서 자동 사용, 없으면 CPU 로 동작합니다.

[English] Quick start
  1. Unzip this folder anywhere (e.g. D:\Apps\Aqua-Studio). No installer required.
  2. Run aqua-studio.exe (uses the WebView2 runtime that ships with Windows 10/11).
  3. Batch & Settings tab > "Select model (.onnx)" and point it at the depth model.
     Recommended: models\depth_anything_v2_small.onnx (+ .meta.json) inside this folder.
  4. Photo Studio tab > open RAW (ORF/DNG/CR3/NEF/ARW) or JPG/PNG files or a folder.
  5. Video Studio requires FFmpeg: put ffmpeg.exe / ffprobe.exe on PATH or next to aqua-studio.exe.
  GPU: DirectML is used automatically on DirectX 12 GPUs; otherwise the app falls back to CPU.

"@

# ---------------------------------------------------------------- plan
Write-Host "Aqua — Sea-Thru Studio · Windows packager" -ForegroundColor Cyan
Write-Info ("PowerShell     : " + $PSVersionTable.PSVersion.ToString())
Write-Info ("Repo root      : " + $RepoRoot)
Write-Info ("Desktop dir    : " + $DesktopDir)
Write-Info ("Tauri dir      : " + $TauriDir + $(if (Test-Path -LiteralPath $TauriDir) { "" } else { "  (missing)" }))
Write-Info ("Out dir        : " + $OutDir)
Write-Info ("Model          : " + $ModelPath + $(if (Test-Path -LiteralPath $ModelPath) { "" } else { "  (not found -> skipped)" }))
Write-Info ("Portable       : " + $(if ($SkipPortable) { "skip" } else { $PortableZip }))
Write-Info ("Installers     : " + $(if ($SkipInstallers) { "skip (tauri build --no-bundle)" } else { "nsis + msi" }))
Write-Info ("Include FFmpeg : " + [bool]$IncludeFfmpeg)
Write-Info ("Build          : " + $(if ($NoBuild) { "skip (-NoBuild, reuse existing target\release)" } else { "npx tauri build" }))
Write-Info ("CI             : " + $IsCI)
if ($DryRun) { Write-Host "    ** DRY RUN: nothing will be built or written **" -ForegroundColor Yellow }

# Cargo bin on PATH (rustup default location) so tauri-cli can find cargo.
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path -LiteralPath $CargoBin) -and (($env:PATH -split ";") -notcontains $CargoBin)) {
  $env:PATH = $CargoBin + ";" + $env:PATH
  Write-Info ("Added to PATH  : " + $CargoBin)
}

if (-not $DryRun) {
  if ((-not $NoBuild) -and (-not (Test-Path -LiteralPath $TauriDir))) { throw ("src-tauri not found: " + $TauriDir) }
  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}
$artifacts = New-Object System.Collections.ArrayList

# ---------------------------------------------------------------- 1) tauri build
$npx = "npx.cmd"
if (-not (Get-Command $npx -ErrorAction SilentlyContinue)) { $npx = "npx" }
if ($SkipInstallers) {
  if ($SkipPortable) {
    Write-Step "Nothing to build (-SkipInstallers and -SkipPortable)"
  } else {
    Write-Step "Building release binary (no installers)"
    Invoke-Native $npx @("tauri", "build", "--no-bundle") $DesktopDir
  }
} else {
  Write-Step "Building release binary + NSIS / MSI installers"
  Invoke-Native $npx @("tauri", "build", "--bundles", "nsis,msi") $DesktopDir

  Write-Step "Collecting installers"
  $nsisDir = Join-Path $BundleDir "nsis"
  $msiDir  = Join-Path $BundleDir "msi"
  Write-Info ("NSIS : " + $nsisDir + "\*.exe")
  Write-Info ("MSI  : " + $msiDir + "\*.msi")
  if (-not $DryRun) {
    $installers = @()
    if (Test-Path -LiteralPath $nsisDir) { $installers += @(Get-ChildItem -LiteralPath $nsisDir -Filter "*.exe" -File) }
    if (Test-Path -LiteralPath $msiDir)  { $installers += @(Get-ChildItem -LiteralPath $msiDir -Filter "*.msi" -File) }
    if ($installers.Count -eq 0) { throw ("No installers found under " + $BundleDir) }
    foreach ($f in $installers) {
      # GitHub Releases rewrites spaces in asset names; normalize so SHA256SUMS.txt matches the upload.
      $destName = $f.Name -replace "\s+", "-"
      $dest = Join-Path $OutDir $destName
      Copy-Item -LiteralPath $f.FullName -Destination $dest -Force
      [void]$artifacts.Add($dest)
      Write-Info ("copied " + $f.Name + " -> " + $destName)
    }
  }
}

# ---------------------------------------------------------------- 2) portable
if (-not $SkipPortable) {
  Write-Step ("Assembling portable folder " + $PortableName)
  $exe = Find-ReleaseExe
  if ($DryRun) {
    if ($exe) { Write-Info ("exe  : " + $exe) } else { Write-Info ("exe  : " + (Join-Path $ReleaseDir $ExeName) + "  (built by step 1)") }
  } else {
    if (-not $exe) { throw ("Release exe not found in " + $ReleaseDir) }
    if (Test-Path -LiteralPath $PortableDir) { Remove-Item -LiteralPath $PortableDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $PortableDir | Out-Null
    Copy-Item -LiteralPath $exe -Destination (Join-Path $PortableDir "aqua-studio.exe") -Force
    Write-Info ("exe  : " + $exe)
  }

  # onnxruntime / DirectML runtime DLLs next to the exe (if the build produced any)
  $dlls = @()
  if (Test-Path -LiteralPath $ReleaseDir) {
    $dlls = @(Get-ChildItem -LiteralPath $ReleaseDir -File -ErrorAction SilentlyContinue |
      Where-Object { $_.Name -like "onnxruntime*.dll" -or $_.Name -like "DirectML*.dll" })
  }
  if ($dlls.Count -eq 0) { Write-Info "dlls : none found (ort linked statically or downloaded at build time)" }
  foreach ($d in $dlls) {
    Write-Info ("dll  : " + $d.Name)
    if (-not $DryRun) { Copy-Item -LiteralPath $d.FullName -Destination $PortableDir -Force }
  }

  # depth model (optional; 99 MB, not tracked in git)
  $modelNote = ""
  if (Test-Path -LiteralPath $ModelPath) {
    $metaPath = [System.IO.Path]::ChangeExtension($ModelPath, $null).TrimEnd(".") + ".meta.json"
    if (-not (Test-Path -LiteralPath $metaPath)) { $metaPath = $ModelPath + ".meta.json" }
    Write-Info ("model: " + $ModelPath + " (" + (Format-Size (Get-Item -LiteralPath $ModelPath).Length) + ")")
    if (-not $DryRun) {
      $modelsDir = Join-Path $PortableDir "models"
      New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null
      Copy-Item -LiteralPath $ModelPath -Destination (Join-Path $modelsDir "depth_anything_v2_small.onnx") -Force
      if (Test-Path -LiteralPath $metaPath) {
        Copy-Item -LiteralPath $metaPath -Destination (Join-Path $modelsDir "depth_anything_v2_small.meta.json") -Force
        Write-Info ("meta : " + $metaPath)
      }
    }
    $modelNote = "Bundled model: models\depth_anything_v2_small.onnx"
  } else {
    Write-Warn2 ("depth model not found at " + $ModelPath + " -> portable build ships without a model")
    $modelNote = @"
NOTE / 참고: This build does NOT include the depth model (depth_anything_v2_small.onnx, ~99 MB,
not tracked in git). Download Depth-Anything-V2-Small (ONNX) and place it at:
  models\depth_anything_v2_small.onnx   (next to aqua-studio.exe)
or pick it from the app: Batch & Settings > "모델 파일 선택 (.onnx)".
이 빌드에는 깊이 모델이 포함되어 있지 않습니다. 위 경로에 모델 파일을 넣거나 앱에서 직접 선택하세요.
"@
  }

  # ffmpeg (optional)
  $ffNote = "FFmpeg: not bundled - install FFmpeg and add it to PATH for Video Studio. / FFmpeg 미포함 - PATH 에 설치하세요."
  if ($IncludeFfmpeg) {
    foreach ($tool in @("ffmpeg", "ffprobe")) {
      $cmd = Get-Command ($tool + ".exe") -ErrorAction SilentlyContinue
      if ($cmd) {
        Write-Info ($tool + " : " + $cmd.Source)
        if (-not $DryRun) { Copy-Item -LiteralPath $cmd.Source -Destination $PortableDir -Force }
        $ffNote = "FFmpeg: bundled next to aqua-studio.exe (check its license before redistribution)."
      } else {
        Write-Warn2 ($tool + ".exe not found on PATH -> not bundled")
      }
    }
  }

  if (-not $DryRun) {
    $readme = $PortableReadme + $modelNote + "`r`n`r`n" + $ffNote + "`r`n"
    $readmePath = Join-Path $PortableDir "README.txt"
    [System.IO.File]::WriteAllText($readmePath, $readme, (New-Object System.Text.UTF8Encoding($true)))

    Write-Step ("Compressing " + (Split-Path -Leaf $PortableZip))
    if (Test-Path -LiteralPath $PortableZip) { Remove-Item -LiteralPath $PortableZip -Force }
    Compress-Archive -Path $PortableDir -DestinationPath $PortableZip -CompressionLevel Optimal
    [void]$artifacts.Add($PortableZip)
  } else {
    Write-Info ("README.txt (" + $(if (Test-Path -LiteralPath $ModelPath) { "model bundled" } else { "with model placement note" }) + ")")
    Write-Info ("zip  : " + $PortableZip)
  }
}

# ---------------------------------------------------------------- 3) checksums + manifest
Write-Step "SHA256SUMS.txt + manifest"
if ($DryRun) {
  Write-Info ("would write " + $SumsFile)
  Write-Host ""
  Write-Host "Dry run complete." -ForegroundColor Green
  exit 0
}

# Merge with any existing sums (e.g. a previous run with -SkipPortable), newest wins.
$sums = [ordered]@{}
if (Test-Path -LiteralPath $SumsFile) {
  foreach ($line in (Get-Content -LiteralPath $SumsFile)) {
    if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$") {
      $existing = Join-Path $OutDir $Matches[2]
      if (Test-Path -LiteralPath $existing) { $sums[$Matches[2]] = $Matches[1].ToLowerInvariant() }
    }
  }
}
foreach ($a in $artifacts) { $sums[(Split-Path -Leaf $a)] = Get-Sha256 $a }
$lines = @()
foreach ($k in $sums.Keys) { $lines += ($sums[$k] + "  " + $k) }
[System.IO.File]::WriteAllText($SumsFile, (($lines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))

Write-Host ""
Write-Host "Release artifacts" -ForegroundColor Green
$rows = @()
foreach ($k in $sums.Keys) {
  $p = Join-Path $OutDir $k
  $rows += [pscustomobject]@{ Artifact = $k; Size = (Format-Size (Get-Item -LiteralPath $p).Length); SHA256 = $sums[$k] }
}
$rows += [pscustomobject]@{ Artifact = "SHA256SUMS.txt"; Size = (Format-Size (Get-Item -LiteralPath $SumsFile).Length); SHA256 = "-" }
$rows | Format-Table -AutoSize | Out-String -Width 220 | Write-Host
Write-Host ("Output: " + $OutDir) -ForegroundColor Green
exit 0
