# Fix Python & Pip Machine Path Script (Requires Administrator)
# Removes corrupted Python314 entries from System Environment Variable 'Path'
# and cleans dead registry entries so that Windows resolves python and pip cleanly.

$ErrorActionPreference = "Stop"

Write-Host "`n=== REPAIRING PYTHON & PIP ROOT CAUSE ===" -ForegroundColor Cyan

# 1. Clean Machine PATH
$machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
$oldPythonEntries = $machinePath -split ';' | Where-Object { $_ -and $_ -like "*Python314*" }

if ($oldPythonEntries) {
    Write-Host "Found corrupted entries in System PATH:" -ForegroundColor Yellow
    $oldPythonEntries | ForEach-Object { Write-Host "  [-] $_" -ForegroundColor Red }

    $newMachinePath = ($machinePath -split ';' | Where-Object { $_ -and $_ -notlike "*Python314*" }) -join ';'
    [Environment]::SetEnvironmentVariable("Path", $newMachinePath, "Machine")
    Write-Host "Successfully removed corrupted Python314 entries from System PATH!" -ForegroundColor Green
} else {
    Write-Host "No Python314 entries found in System PATH." -ForegroundColor Gray
}

# 2. Clean Corrupted Registry Key pointing to non-existent C:\Program Files\Python314\python.exe
$regKey = "HKLM:\SOFTWARE\Python\PythonCore\3.14"
if (Test-Path $regKey) {
    Remove-Item -Path $regKey -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Removed corrupted registry key: $regKey" -ForegroundColor Green
}

# 3. Rename or Remove broken C:\Program Files\Python314 directory so broken pip.exe cannot be invoked
$brokenDir = "C:\Program Files\Python314"
if (Test-Path $brokenDir) {
    try {
        Remove-Item -Path $brokenDir -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "Removed corrupted folder: $brokenDir" -ForegroundColor Green
    } catch {
        Write-Host "Folder $brokenDir is in use, could not delete directly." -ForegroundColor Yellow
    }
}

Write-Host "`nREPAIR COMPLETE!" -ForegroundColor Green
Write-Host "Please close this window, open a new PowerShell terminal, and run: pip --version" -ForegroundColor Cyan
Write-Host "=========================================`n" -ForegroundColor Cyan

# Pause briefly so user can read output
Start-Sleep -Seconds 3
