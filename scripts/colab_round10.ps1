# Round 10 (D67): does attending to earlier plays matter? Same inputs, schedule and training as
# ladder rung 3A (no market, current team/QB state with carryover, multitask, flip, cosine,
# patience 8), only the sequence encoder changes: window MLP k=0/1/4/16 and a 2-layer GRU.
# The transformer arm is round 9's rung 3A _cos run. 3 seeds, val only. Runs after round 9 + interpret.
param([string]$Session = "gpu", [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "INTERP_RUN_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'sweep.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== causality check"
$chk = colab exec -s $Session -f scripts\check_causal.py 2>&1 | Out-String
Write-Output $chk
if ($chk -notmatch "CAUSAL_OK") { Write-Output "CAUSAL CHECK FAILED - not training"; Write-Output "ROUND10_DONE"; exit 1 }
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all"
Write-Output "=== smoke"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=--seed 0 --smoke --multitask --flip --no_vegas --val_only --state --state_set all --arch window --window 4;--seed 0 --smoke --multitask --flip --no_vegas --val_only --state --state_set all --arch gru" --env "PAR=2" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
$r = @()
foreach ($a in @("--arch window --window 0", "--arch window --window 1", "--arch window --window 4", "--arch window --window 16", "--arch gru")) {
  foreach ($s in 0, 1, 2) { $r += "--seed $s $c $a" }
}
Write-Output "=== HISTORY ablation (15 runs)"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "ROUND10_DONE"
