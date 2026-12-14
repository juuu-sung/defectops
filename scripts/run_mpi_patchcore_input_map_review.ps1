[CmdletBinding()]
param([string]$Archive = (Join-Path $env:USERPROFILE 'Downloads\extracted.zip'))
$ErrorActionPreference = 'Stop'
$projectPath = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$defectPython = Join-Path $projectPath '.venv\Scripts\python.exe'
Set-Location $projectPath
Write-Host 'CPU export only: fixed normals 0367 up4, 1186 down4, 1484 down4.'
Write-Host 'No GPU/model loading, inference, training, threshold changes or test images.'
Write-Host 'Preserve all original files and saved maps. Cards use a shared color scale within each photo.'
& $defectPython 'scripts\export_mpi_patchcore_input_review.py' --archive $Archive
if ($LASTEXITCODE -ne 0) { throw 'Saved-map review export stopped. Preserve outputs and send the error.' }
$handoff = Join-Path $projectPath 'artifacts\handoff\mpi-patchcore-input-map-review-v1.zip'
Write-Host "Send this ZIP: $handoff"
Get-FileHash -LiteralPath $handoff -Algorithm SHA256
