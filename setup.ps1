# Builds mp3-to-midi from this folder, installs it, and removes everything the build needed.
#   powershell -ExecutionPolicy Bypass -File setup.ps1          install or update
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Keep    the same, but keep the build files
#
#   --no-ai (setup.ps1: -NoAI)   leave out the neural models. They take 2 to 6 GB and make the
#                                "balanced" and "max" presets good. Models that are already
#                                installed stay, and are only downloaded again when they change.
#
# The build uses target/, ui/node_modules/ and ui/dist/. They are deleted only after the new
# program has passed its test. If anything fails they stay, so a second try is quick. Rust and
# Node are used if you have them. If not, temporary copies are downloaded into .setup/.
# Your songs and results are kept elsewhere and are not touched.
param([switch]$Keep, [switch]$NoAI)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # the progress bar makes downloads many times slower

function Die($why) { Write-Host "`nNot installed: $why" -ForegroundColor Red; exit 1 }
function Step($what) { Write-Host "`n== $what" }
trap { Die $_ }

if ($env:OS -ne 'Windows_NT') { Die 'this script is for Windows. On Mac and Linux use: sh setup.sh' }
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path 'crates\m2m-app\Cargo.toml')) { Die 'run this from the mp3-to-midi source folder' }
$work = Join-Path $PSScriptRoot '.setup' # everything this script downloads
New-Item -ItemType Directory -Force $work | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$version = [regex]::Match((Get-Content Cargo.toml -Raw), '(?m)^version = "(.+)"').Groups[1].Value
$lib = Join-Path $env:LOCALAPPDATA 'Programs\mp3-to-midi'
$dir = Join-Path $lib 'bin'

# --- C++ compiler -------------------------------------------------------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$part = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'ARM64' } else { 'x86.x64' }
$vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires "Microsoft.VisualStudio.Component.VC.Tools.$part" -property installationPath }
if (-not $vs) {
  Die ("Microsoft's C++ build tools are missing. Install them, then run this again:`n" +
    '  winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')
}

# --- Rust ---------------------------------------------------------------------------------
function NewEnough($cargo) {
  try { $v = & $cargo --version } catch { return $false }
  return ("$v" -match '^cargo (\d+\.\d+)') -and ([version]$Matches[1] -ge [version]'1.85')
}
$found = Get-Command cargo -ErrorAction SilentlyContinue
$cargo = if ($found) { $found.Source } else { Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe' }
$env:CARGO_HOME = Join-Path $work 'cargo' # downloaded libraries; your own .cargo is not touched
if (NewEnough $cargo) {
  Step "Using your Rust ($(& $cargo --version))"
  $env:PATH = (Split-Path $cargo) + ';' + $env:PATH
} else {
  Step 'Downloading a temporary copy of Rust'
  $env:RUSTUP_HOME = Join-Path $work 'rustup'
  $env:RUSTUP_TOOLCHAIN = 'stable'
  $cargo = Join-Path $env:CARGO_HOME 'bin\cargo.exe'
  if (-not (NewEnough $cargo)) {
    $cpu = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
    $init = Join-Path $work 'rustup-init.exe'
    Invoke-WebRequest -UseBasicParsing "https://static.rust-lang.org/rustup/dist/$cpu-pc-windows-msvc/rustup-init.exe" -OutFile $init
    $env:RUSTUP_INIT_SKIP_PATH_CHECK = 'yes'
    & $init -y -q --no-modify-path --profile minimal --default-toolchain stable | Out-Null
    if ($LASTEXITCODE) { Die 'Rust could not be set up' }
  }
  $env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH
}

# --- Node ---------------------------------------------------------------------------------
$env:npm_config_cache = Join-Path $work 'npm'
$env:npm_config_update_notifier = 'false'
$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node -or [version]("$(& $node.Source --version)".TrimStart('v')) -lt [version]'22.12') {
  $folder = Join-Path $work 'node'
  if (-not (Test-Path -LiteralPath (Join-Path $folder 'node.exe'))) {
    Step 'Downloading a temporary copy of Node'
    $cpu = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }
    $from = 'https://nodejs.org/dist/latest-v24.x'
    if ("$((Invoke-WebRequest -UseBasicParsing "$from/SHASUMS256.txt").Content)" -notmatch "(node-v[0-9.]+-win-$cpu)\.zip") { Die 'Node could not be downloaded' }
    $name = $Matches[1]
    $zip = Join-Path $work 'node.zip'
    Invoke-WebRequest -UseBasicParsing "$from/$name.zip" -OutFile $zip
    if (Test-Path -LiteralPath (Join-Path $work $name)) { Remove-Item -LiteralPath (Join-Path $work $name) -Recurse -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $work)
    Move-Item -LiteralPath (Join-Path $work $name) $folder
    Remove-Item -LiteralPath $zip
  }
  $env:PATH = "$folder;$env:PATH"
}

# --- Build and test -----------------------------------------------------------------------
$hadDist = Test-Path -LiteralPath ui\dist
Step "Building version $version"
npm.cmd --prefix ui ci --no-audit --no-fund --loglevel=error
if ($LASTEXITCODE) { Die 'the interface could not be built' }
npm.cmd --prefix ui run build --silent
if ($LASTEXITCODE) { Die 'the interface could not be built' }
(Get-Item crates\m2m-app\build.rs).LastWriteTime = Get-Date # so that the interface is built in, also on a second try
& $cargo build --release --locked --quiet
if ($LASTEXITCODE) { Die 'the build failed. The build files are kept, so trying again is quick' }

Step 'Testing it'
target\release\mp3-to-midi.exe --version
if ($LASTEXITCODE) { Die 'the new program does not start. An older version, if any, is unchanged' }
$env:M2M_DATA_DIR = Join-Path $work 'jobs'
$run = Start-Process -FilePath (Resolve-Path 'target\release\mp3-to-midi-app.exe').ProviderPath -ArgumentList '--port 17878' -PassThru -WindowStyle Hidden
$ok = $false
foreach ($i in 1..15) {
  Start-Sleep 1
  try { $null = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:17878/'; $ok = $true; break } catch { }
}
if (-not $run.HasExited) { Stop-Process -InputObject $run -Force; $run.WaitForExit() }
$env:M2M_DATA_DIR = $null
if (-not $ok) { Die 'the app does not answer. An older version, if any, is unchanged' }

# --- Neural models ------------------------------------------------------------------------
$stamp = '1-' + (Get-FileHash -LiteralPath pyproject.toml).Hash.Substring(0, 12) # raise the 1 when the list of libraries below changes
$py = Join-Path $lib "py-$stamp"
if ($NoAI) {
  $before = @(Get-ChildItem -Path (Join-Path $lib 'py-*\ready') -ErrorAction SilentlyContinue)
  $py = if ($before) { $before[0].DirectoryName }
} elseif (-not (Test-Path -LiteralPath (Join-Path $py 'ready'))) {
  $python = $null
  foreach ($v in '3.13', '3.12', '3.11', '3.10') {
    if (-not $python -and (Get-Command py -ErrorAction SilentlyContinue)) {
      $p = & py "-$v" -c 'import sys; print(sys.executable)'
      if ($LASTEXITCODE -eq 0) { $python = $p }
    }
  }
  if (-not $python) { Die "the neural models need Python 3.10 to 3.13. Install it with: winget install Python.Python.3.12`nOr leave them out: setup.ps1 -NoAI" }
  Step "Downloading the neural models' libraries (2 to 6 GB)"
  if (Test-Path -LiteralPath $py) { Remove-Item -LiteralPath $py -Recurse -Force }
  $source = Join-Path $work 'src'
  New-Item -ItemType Directory -Force $lib, $source | Out-Null
  Copy-Item -Path pyproject.toml, README.md, python -Destination $source -Recurse -Force # pip leaves files where it builds
  & $python -m venv $py
  if ($LASTEXITCODE) { Die 'Python could not set up a folder for the libraries' }
  $pip = @('-m', 'pip', '--disable-pip-version-check', 'install', '-q', '--no-cache-dir')
  $exe = Join-Path $py 'Scripts\python.exe'
  foreach ($what in @("$source[demucs,crepe,beat-this,piano]"), @('--no-deps', 'basic-pitch'), @('onnxruntime', 'pretty_midi', 'resampy')) {
    & $exe @pip @what
    if ($LASTEXITCODE) { Die 'the libraries could not be installed. To go without them: setup.ps1 -NoAI' }
  }
  $env:PYTHONPATH = Join-Path $PSScriptRoot 'python'
  $env:PYTHONDONTWRITEBYTECODE = '1'
  & $exe -m mp3_to_midi.worker probe | Out-Null
  if ($LASTEXITCODE) { Die 'the neural models do not work here. To go without them: setup.ps1 -NoAI' }
  $env:PYTHONPATH = $null
  Set-Content -LiteralPath (Join-Path $py 'ready') -Value 'yes'
}

# --- Install and clean up -----------------------------------------------------------------
Step 'Installing'
$program = Join-Path $lib 'program'
New-Item -ItemType Directory -Force $program, $dir | Out-Null
foreach ($p in 'mp3-to-midi', 'mp3-to-midi-app') {
  $to = Join-Path $program "$p.exe"
  try { Copy-Item -LiteralPath "target\release\$p.exe" $to -Force }
  catch { Die "$to could not be replaced. If mp3-to-midi is open, close it and run this again (it will be quick)" }
  if ((Get-FileHash -LiteralPath $to).Hash -ne (Get-FileHash -LiteralPath "target\release\$p.exe").Hash) { Die "the copy at $to is not complete" }
  $lines = @('@echo off', 'setlocal', "set `"M2M_PYTHONPATH=$program\python`"")
  if ($py) { $lines += "set `"M2M_PYTHON=$py\Scripts\python.exe`"" }
  Set-Content -LiteralPath (Join-Path $dir "$p.cmd") -Encoding Oem -Value ($lines + "`"$to`" %*")
}
Copy-Item -Path python $program -Recurse -Force
& (Join-Path $dir 'mp3-to-midi.cmd') --list-components | Out-Null
if ($LASTEXITCODE) { Die 'the installed copy does not work' }
Get-ChildItem -Path (Join-Path $lib 'py-*') -Directory | Where-Object { $_.FullName -ne $py } | Remove-Item -Recurse -Force

# Adds the folder to your PATH, once, without expanding what is already there
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
$path = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
if (($path -split ';') -notcontains $dir) {
  $key.SetValue('Path', ($path.TrimEnd(';') + ";$dir").TrimStart(';'), 'ExpandString')
  [Environment]::SetEnvironmentVariable('KYAN0S_SETUP', $null, 'User') # tells open programs that PATH changed
}
$key.Close()

if ($Keep) {
  Step 'Keeping the build files'
} else {
  Step 'Removing the build files and downloads'
  $old = @($work, 'target', 'ui\node_modules') + @(if (-not $hadDist) { 'ui\dist' }) | Where-Object { Test-Path -LiteralPath $_ }
  $size = (Get-ChildItem -LiteralPath $old -Recurse -Force -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
  try {
    foreach ($o in $old) { Remove-Item -LiteralPath $o -Recurse -Force }
    Write-Host ('Freed {0:N0} MB' -f ($size / 1MB))
  } catch { Write-Host "Some build files are still in use. You can delete these yourself: $($old -join ', ')" }
}
if (Test-Path -LiteralPath .git -PathType Container) { git rev-parse HEAD | Set-Content -LiteralPath .git\setup-installed -Encoding Ascii }

Write-Host "`nmp3-to-midi $version is installed. In a new terminal:"
Write-Host '  mp3-to-midi-app        opens the app at http://127.0.0.1:7878'
Write-Host '  mp3-to-midi song.mp3   converts one song'
if ($py) { Write-Host 'The first song is slow, because the models themselves are downloaded then.' } else { Write-Host 'The neural models are not installed. To add them, run setup.ps1 without -NoAI.' }
exit 0
