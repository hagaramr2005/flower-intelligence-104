$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = if ($env:FLOWER_PYTHON) { $env:FLOWER_PYTHON } elseif (Test-Path '.venv/Scripts/python.exe') { Join-Path $PSScriptRoot '.venv/Scripts/python.exe' } else { 'python' }
& $python flower.py evaluate --profile full @args
exit $LASTEXITCODE
