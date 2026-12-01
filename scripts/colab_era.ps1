# D87: data recency (window, weights) and rule-regime indicators, per-play network and GRU, 4 rolling folds.
param([string]$Scratch, [string]$Log)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$SESS = "gpu"
Write-Output "ERA_STARTED"
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[gpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s gpu --gpu T4 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_GPU"; exit 1 }
$mk = Join-Path $Scratch "mkf4.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $SESS -f $mk 2>&1 | Out-Null
colab install -s $SESS nflreadpy polars lightgbm 2>&1 | Select-Object -Last 1
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $SESS $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
$E0 = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch"; colab exec -s $SESS -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
$ck = Join-Path $Scratch "ckf4.py"
"import os; n=len(os.listdir('/content/work/data/nflverse/pbp')) if os.path.exists('/content/work/data/nflverse/pbp') else 0; print('PBP_FILES', n)" | Out-File -Encoding ascii $ck
$pc = colab exec -s $SESS -f $ck 2>&1 | Out-String; Write-Output $pc.Trim()
if ($pc -notmatch "PBP_FILES 28") { Write-Output "FETCH_INCOMPLETE"; exit 1 }
$cs = Join-Path $Scratch "cks4.py"
"import os; print('SCHED', os.path.exists('/content/work/data/nflverse/schedules.parquet'))" | Out-File -Encoding ascii $cs
if ((colab exec -s $SESS -f $cs 2>&1 | Out-String) -match "SCHED False") {
  colab upload -s $SESS (Join-Path $Scratch "nflverse\games.parquet") "/content/work/data/nflverse/schedules.parquet" | Out-Null
  $ok = colab exec -s $SESS -f $cs 2>&1 | Out-String; Write-Output ("schedules from local copy: " + $ok.Trim())
  if ($ok -notmatch "SCHED True") { Write-Output "FETCH_INCOMPLETE"; exit 1 }
}
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== tokens"; colab exec -s $SESS -f scripts\build_seq.py --timeout 0 @E0 2>&1 | Select-String "BUILD_DONE|players|not found|Error"
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== state _qbg"; colab exec -s $SESS -f scripts\build_state_seq.py --timeout 0 @E0 --env "QB_GATE=1" --env "XSTATE_TAG=_qbg" 2>&1 | Select-String "XSTATE|not found|Error"
if (-not (Alive)) { Write-Output "GPU_LOST after data"; exit 1 }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $SESS $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'cf_sup.py', 'counterfactual.py', 'subfeatures.py', 'build_state_seq.py') { colab upload -s $SESS "scripts\$f" "/content/$f" | Out-Null }
$base = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _qbg"
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== smoke (weights + era)"
colab exec -s $SESS -f scripts\train_sup2.py --timeout 0 @E --env ("SUP_ARGS=--seed 0 $base --arch gru --recency_hl 10 --era --smoke") 2>&1 | Select-String "V2|RECENCY|Error|Traceback"
$arms = @(@("--train_window 10", "_tw10"), @("--train_window 15", "_tw15"), @("--recency_hl 5", "_hl5"), @("--recency_hl 10", "_hl10"), @("--era", "_era"))
$archs = @(@("--arch window --window 0", "_win0"), @("--arch gru", "_gru"))
$i = 0
foreach ($y in 2020, 2021, 2022, 2023) {
  $r = @(); foreach ($am in $arms) { foreach ($ar in $archs) { $r += "--seed $i $base $($am[0]) $($ar[0])" } }
  colab restart-kernel -s $SESS 2>&1 | Out-Null
  Write-Output "=== fold $y (10 runs)"
  colab exec -s $SESS -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
  foreach ($am in $arms) { foreach ($ar in $archs) {
    $t = "v2_s$($i)_mt_flip_novegas_state_qbg$($ar[1])_cos$($am[1])_cv$y"
    colab download -s $SESS "/content/work/results/eval/ladder_$t.json" "results\eval\ladder_$t.json" | Out-Null
    colab download -s $SESS "/content/work/results/eval/valpred_$t.parquet" "results\eval\valpred\valpred_$t.parquet" | Out-Null
    if (Test-Path "results\eval\ladder_$t.json") { Write-Output "GOT $t" } else { Write-Output "MISSING $t" }
  } }
  $i += 1
}
Write-Output "ERA_CHAIN_DONE"
