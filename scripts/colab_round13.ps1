# Round 13 (D70): smaller models. (a) small MLP on no-market hand features + team/QB state
# (+ injury, + penalty/play-call extras), grid-tuned, 3 seeds; (b) S5 v2 size sweep on rung-3A
# inputs: width {64,128,256} x layers {1,2,4} (256x4 = round 9), 3 seeds. Val only. After round 12.
param([string]$Session = "gpu", [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND12_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'sweep.py', 'mlp_probe.py', 'mlp_state.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== MLP + state (val only)"
colab exec -s $Session -f scripts\mlp_state.py --timeout 0 @E --env "TAGS=,_inj,_px" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|Error|Traceback"
colab restart-kernel -s $Session 2>&1 | Out-Null
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all"
$r = @()
foreach ($w in 64, 128, 256) { foreach ($l in 1, 2, 4) { if (-not ($w -eq 256 -and $l -eq 4)) { foreach ($s in 0, 1, 2) { $r += "--seed $s $c --width $w --layers $l" } } } }
Write-Output "=== SIZE sweep (24 runs)"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "ROUND13_DONE"
