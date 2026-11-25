param([int]$Port = 8766, [string]$Run = '', [switch]$NoOpen)
$ErrorActionPreference = 'Stop'
$projectPath = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$pythonPath = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Chưa có Python trong ir_eeg_poc\.venv. Xem README.md.' }
$toolArgs = @((Join-Path $PSScriptRoot 'cli.py'))
if ($Run) { $toolArgs += @('--run', $Run) }
$toolArgs += @('serve', '--port', "$Port")
if (-not $NoOpen) { $toolArgs += '--open' }
& $pythonPath @toolArgs
exit $LASTEXITCODE
