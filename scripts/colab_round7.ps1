# Round 7 (D59/D62) after round 6: ladder rung 1 baseline (no-market S5 v2, no state) and
# rung-3 carryover variants B (_resetteam) and C (_resetall), 3 seeds each, val only.
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND6_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'sweep.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
foreach ($tag in "_resetteam", "_resetall") {
  foreach ($x in @("xstate$($tag)_meta.json") + (1999..2026 | ForEach-Object { "xstate$($tag)_$_.npz" })) {
    $l = Join-Path $Scratch $x
    colab download -s cpu "/content/work/data/seq/$x" $l | Out-Null
    colab upload -s $Session $l "/content/work/data/seq/$x" | Out-Null
    Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
  }
}
Write-Output "carryover xstate staged"
colab restart-kernel -s $Session 2>&1 | Out-Null
$r = @()
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --val_only" }
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --state --state_set all --val_only --xstate_tag _resetteam" }
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --state --state_set all --val_only --xstate_tag _resetall" }
Write-Output "=== LADDER rung 1 + carryover B/C"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "ROUND7_DONE"
