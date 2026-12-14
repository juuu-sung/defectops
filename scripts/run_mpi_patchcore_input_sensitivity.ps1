[CmdletBinding()]
param([string]$Archive = (Join-Path $env:USERPROFILE 'Downloads\extracted.zip'))
$ErrorActionPreference = 'Stop'
$projectPath = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$defectPython = Join-Path $projectPath '.venv\Scripts\python.exe'
foreach ($path in @($defectPython, $Archive)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing input: $path" }
}
Set-Location $projectPath
Write-Host 'Close other GPU jobs normally. Preserve all existing fits and handoff ZIPs.'
Write-Host '32 fixed normal photos x12 regions. Identity, four gains, four tile shifts. Two trace repeats.'
Write-Host 'No training, recalibration, test images, masks, service changes or automatic PASS.'
Write-Host 'Synthetic input stress, NOT confirmed production tolerances. Need3GiB disk and6GiB free GPU.'
Write-Host 'Ctrl+C once: completed photos resume. Errors require review; no deletion or reroll.'
& $defectPython 'scripts\diagnose_mpi_patchcore_input_sensitivity.py' --archive $Archive
if ($LASTEXITCODE -ne 0) { throw 'Input sensitivity audit stopped. Preserve outputs and send the error.' }
$handoff = Join-Path $projectPath 'artifacts\handoff\mpi-patchcore-input-sensitivity-v1.zip'
Write-Host "Send this ZIP: $handoff"
Get-FileHash -LiteralPath $handoff -Algorithm SHA256
