param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Checkout,
    [Parameter(Mandatory)][string]$Inputs,
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Results
)

$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path -LiteralPath $Python).Path
$Checkout = (Resolve-Path -LiteralPath $Checkout).Path
$Inputs = (Resolve-Path -LiteralPath $Inputs).Path
$Base = (Resolve-Path -LiteralPath $Base).Path
$Results = (Resolve-Path -LiteralPath $Results).Path
$env:PYTHONPATH = Join-Path $Checkout 'src'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONFAULTHANDLER = '1'
$env:OMP_NUM_THREADS = '2'
$env:SOUP_DB_PATH = Join-Path $Results 'experiment.sqlite'

$digest = (Get-FileHash -LiteralPath "$Inputs/manifest.json").Hash.ToLowerInvariant()
$expected = '76faed2250e4ef0d3d6f7a38768e70d6cc6e6003df0694a7ebd74821bb9893da'
if ($digest -ne $expected) {
    throw 'Manifest differs from the frozen SHA-256'
}

foreach ($arm in 'fp', 'quest') {
    if (-not (Test-Path -LiteralPath "$Results/smoke-$arm/reload.json")) {
        throw "Missing successful smoke reload for $arm"
    }
}
foreach ($phase in 'train', 'score') {
    foreach ($arm in 'fp', 'quest') {
        if (Get-Process -Name cs2 -ErrorAction SilentlyContinue) {
            throw 'CS2 is running, so the next GPU process has not started'
        }
        $name = "full-$arm"
        $run = Join-Path $Results $name
        $logName = $name
        if ($phase -eq 'train') {
            $command = @("$PSScriptRoot/train.py", $arm, 'full', '--base', $Base,
                '--inputs', $Inputs, '--out', $run)
        } else {
            $logName = "$name-score"
            $command = @("$PSScriptRoot/score.py", 'run', $arm, '--run', $run,
                '--inputs', $Inputs, '--frozen-sha256', $digest)
        }
        Write-Output "Starting $logName"
        & $Python "$PSScriptRoot/guard.py" --logs "$Results/logs" --name $logName -- $Python @command
        if ($LASTEXITCODE) {
            Get-Content -LiteralPath "$Results/logs/$logName.log" -Tail 30
            throw "Failed: $logName"
        }
    }
    if ($phase -eq 'train') {
        $fp = Get-Content -Raw -LiteralPath "$Results/full-fp/training.json" | ConvertFrom-Json
        $quest = Get-Content -Raw -LiteralPath "$Results/full-quest/training.json" | ConvertFrom-Json
        if ($fp.training_order_sha256 -ne $quest.training_order_sha256 -or
            $fp.target_tokens -ne $quest.target_tokens -or $fp.steps -ne $quest.steps) {
            throw 'The full training traces differ'
        }
    }
}
& $Python "$PSScriptRoot/score.py" compare --fp "$Results/full-fp" `
    --quest "$Results/full-quest" --out "$Results/comparison.json"
if ($LASTEXITCODE) { throw 'Paired analysis failed' }
