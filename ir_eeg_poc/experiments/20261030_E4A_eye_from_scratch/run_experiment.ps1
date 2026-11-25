param(
    [Parameter(Mandatory=$true)][ValidatePattern('^artifacts_[A-Za-z0-9_]+$')][string]$OutputName,
    [switch]$ContinueAfterReview
)
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$projectRoot = (Resolve-Path (Join-Path $taskRoot '..\..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$outputPath = Join-Path $taskRoot $OutputName
if (-not $ContinueAfterReview) {
    if (Test-Path -LiteralPath $outputPath) { throw 'Use a new output directory; refuse overwrite.' }
    New-Item -ItemType Directory -Path $outputPath | Out-Null
    & $pythonPath -B -X utf8 (Join-Path $taskRoot 'run.py') preview --out $outputPath *> (Join-Path $outputPath 'preview.log')
    if ($LASTEXITCODE -ne 0) { throw 'preview failed; inspect preview.log' }
    Write-Host "Preview ready: $outputPath\review. Inspect it and write development_visual_review.json with actual observations, reviewer and sample IDs."
    Write-Host 'Then rerun with the same OutputName and -ContinueAfterReview.'
    exit 0
}
if (-not (Test-Path -LiteralPath (Join-Path $outputPath 'development_visual_review.json'))) { throw 'Actual development image review is required before locking.' }
foreach ($step in @('lock','prepare','check','pilot','select','evaluate','analyze','verify')) {
    & $pythonPath -B -X utf8 (Join-Path $taskRoot 'run.py') $step --out $outputPath *> (Join-Path $outputPath "$step.log")
    if ($LASTEXITCODE -ne 0) { throw "$step failed; inspect its log. Do not continue after failure." }
    if ($step -eq 'check') {
        & $pythonPath -B -X utf8 (Join-Path $taskRoot 'build_review.py') --out $outputPath --unreviewed *> (Join-Path $outputPath 'review_package.log')
        if ($LASTEXITCODE -ne 0) { throw 'Review packaging failed; inspect review_package.log.' }
    }
}
Write-Host "Completed: $outputPath"
