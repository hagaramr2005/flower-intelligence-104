param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -m venv .venv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$index = if ($Cpu) { 'cpu' } else { 'cu128' }
& $python -m pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 --index-url "https://download.pytorch.org/whl/$index"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python flower.py inspect
exit $LASTEXITCODE
