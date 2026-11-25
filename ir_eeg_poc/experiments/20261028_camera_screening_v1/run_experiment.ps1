param([string]$OutputName = 'artifacts_rerun_01')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
$taskOutput = Join-Path $PSScriptRoot $OutputName
if (Test-Path -LiteralPath $taskOutput) { throw 'Output directory already exists. Choose a fresh OutputName.' }
New-Item -ItemType Directory -Path $taskOutput | Out-Null
function Invoke-ResearchStep([string]$Script, [string]$Stage, [string]$Log) {
    $taskScriptPath = Join-Path $PSScriptRoot $Script
    $taskLogPath = Join-Path $taskOutput $Log
    if ($Stage) {
        & $taskPython -u $taskScriptPath $Stage --out $taskOutput 2>&1 | Tee-Object -FilePath $taskLogPath
    } else {
        & $taskPython -u $taskScriptPath --out $taskOutput 2>&1 | Tee-Object -FilePath $taskLogPath
    }
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Script $Stage; see $taskLogPath" }
}
Invoke-ResearchStep 'run.py' 'prepare' 'prepare_console.log'
Invoke-ResearchStep 'checks.py' '' 'preflight_console.log'
Invoke-ResearchStep 'audit_old.py' '' 'audit_console.log'
Invoke-ResearchStep 'run.py' 'pilot' 'pilot_console.log'
Invoke-ResearchStep 'run.py' 'select' 'selection_console.log'
Invoke-ResearchStep 'run.py' 'evaluate' 'evaluation_console.log'
Invoke-ResearchStep 'run.py' 'e0' 'e0_console.log'
Invoke-ResearchStep 'run.py' 'analyze' 'analysis_console.log'
Invoke-ResearchStep 'run.py' 'verify' 'verification_console.log'
