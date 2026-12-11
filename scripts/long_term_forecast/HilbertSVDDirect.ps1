param(
    [ValidateSet('ETTh1','ETTh2','ETTm1','ETTm2','Electricity','Exchange','Traffic','Weather','ILI','NN5','US_Birth','ZafNoo','Wind','Solar')]
    [string]$Dataset = 'ETTh1',
    [int[]]$PredLens,
    [int]$Epochs = 50,
    [switch]$TestOnly,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$RunArgs
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $projectRoot
$pythonBin = if ($env:PYTHON) { $env:PYTHON } elseif (Test-Path '.venv/Scripts/python.exe') {
    (Resolve-Path '.venv/Scripts/python.exe').Path
} else { 'python' }
$launchArgs = @('scripts/run_hilbert.py', '--ignore_env', '--dataset', $Dataset, '--train_epochs', "$Epochs")
if ($PredLens) { $launchArgs += '--pred_lens'; $launchArgs += @($PredLens | ForEach-Object { "$_" }) }
if ($TestOnly) { $launchArgs += '--test' }
if ($DryRun) { $launchArgs += '--dry_run' }
$launchArgs += @('--model', 'HilbertSVDDirect', '--new_output', '--phase_energy', '0.7', '--checkpoints', './checkpoints/hilbert_svd_direct/', '--des', 'direct_phase_prediction')
if ($RunArgs) { $launchArgs += $RunArgs }
& $pythonBin @launchArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
