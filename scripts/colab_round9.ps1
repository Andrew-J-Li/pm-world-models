# Round 9 (D65): re-run every ladder arm with a stabler schedule, applied identically to all
# arms: cosine LR decay over 30 epochs + patience 8 (was constant LR, patience 3, which
# stopped seed 2 at epoch 4 in two arms). Val only; tags get suffix _cos. Runs after round 8.
param([string]$Session = "gpu", [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND8_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in 'train_sup2.py', 'sweep.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos"
$arms = @("", "--state --state_set clock", "--state --state_set all", "--state --state_set all --xstate_tag _resetteam", "--state --state_set all --xstate_tag _resetall")
$r = @()
foreach ($a in $arms) { foreach ($s in 0, 1, 2) { $r += "--seed $s $c $a" } }
foreach ($s in 0, 1, 2) { $r += "--seed $s $c --state --state_set all --init_jepa ema_s$($s)_noplay_noteam_novegas_lam1.0_m0.996" }
Write-Output "=== LADDER all arms, cosine + patience 8"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "ROUND9_DONE"
