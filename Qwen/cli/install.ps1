$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$InstallRoot = Join-Path $env:LOCALAPPDATA "qwen-cli"
$VenvDir = Join-Path $InstallRoot "venv"
$BinDir = Join-Path $InstallRoot "bin"

Write-Host "Installing qwen-cli into $InstallRoot ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallRoot, $BinDir | Out-Null

python -m venv $VenvDir
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip | Out-Null
& $VenvPython -m pip install -e $ScriptDir

$QwenExe = Join-Path $VenvDir "Scripts\qwen.exe"
$CmdWrapper = "@echo off`r`n`"$QwenExe`" %*`r`n"
Set-Content -Path (Join-Path $BinDir "qwen.cmd") -Value $CmdWrapper -Encoding ASCII

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($UserPath -split ";" | Where-Object { $_ -eq $BinDir })) {
    $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "Added $BinDir to your User PATH. Restart your terminal to use 'qwen' anywhere." -ForegroundColor Yellow
}

Write-Host "Done! Run: qwen --setup" -ForegroundColor Green
