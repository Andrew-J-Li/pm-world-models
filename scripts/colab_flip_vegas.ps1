# D80: flip augmentation ablation and Vegas-line inputs on the best supervised models, 4 rolling folds (one seed per fold).
param([string]$Scratch, [string]$Log)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$SESS = "gpu"
Write-Output "FV_STARTED"
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[gpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s gpu --gpu T4 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_GPU"; exit 1 }
$mk = Join-Path $Scratch "mkf2.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $SESS -f $mk 2>&1 | Out-Null
colab install -s $SESS nflreadpy polars lightgbm 2>&1 | Select-Object -Last 1
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $SESS $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
$E0 = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch"; colab exec -s $SESS -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
$ck = Join-Path $Scratch "ckf2.py"
"import os; n=len(os.listdir('/content/work/data/nflverse/pbp')) if os.path.exists('/content/work/data/nflverse/pbp') else 0; print('PBP_FILES', n)" | Out-File -Encoding ascii $ck
$pc = colab exec -s $SESS -f $ck 2>&1 | Out-String; Write-Output $pc.Trim()
if ($pc -notmatch "PBP_FILES 28") { Write-Output "FETCH_INCOMPLETE"; exit 1 }
$cs = Join-Path $Scratch "cks.py"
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
foreach ($f in 'train_sup2.py', 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'cf_sup.py', 'counterfactual.py') { colab upload -s $SESS "scripts\$f" "/content/$f" | Out-Null }
$base = "--multitask --val_only --cosine --patience 8 --tag_suffix _cos_d80 --state --state_set all --xstate_tag _qbg"
# arms: A flip+noVegas (baseline, rerun for TTA), B noflip+noVegas, C flip+Vegas, D noflip+Vegas, E A+consistency, F C+consistency
$armArgs = @("--flip --no_vegas", "--no_vegas", "--flip", "", "--flip --no_vegas --cons 1", "--flip --cons 1", "--flip --no_vegas --both_views", "--flip --no_vegas --flip_in", "--flip --no_vegas --flip_in --cons 1")
$archs = @("--arch window --window 0", "--arch gru", "")
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== smoke (consistency + TTA)"
colab exec -s $SESS -f scripts\train_sup2.py --timeout 0 @E --env ("SUP_ARGS=--seed 0 $base --flip --cons 1 --arch gru --smoke") 2>&1 | Select-String "V2|FLIPCHK|Error|Traceback|line "
$i = 0
foreach ($y in 2020, 2021, 2022, 2023) {
  $r = @(); foreach ($aa in $armArgs) { foreach ($ar in $archs) { $r += "--seed $i $base $aa $ar" } }
  colab restart-kernel -s $SESS 2>&1 | Out-Null
  Write-Output "=== fold $y (27 runs)"
  colab exec -s $SESS -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
  foreach ($arm in "_flip_novegas", "_novegas", "_flip", "") { foreach ($cs in "", "_cons1", "_both", "_fin", "_cons1_fin") { foreach ($a in "_win0", "_gru", "") {
    if ($cs -eq "_cons1" -and $arm -notmatch "_flip") { continue }
    if ($cs -in "_both", "_fin", "_cons1_fin" -and $arm -ne "_flip_novegas") { continue }
    $t = "v2_s$($i)_mt$($arm)_state_qbg$($a)_cos_d80$($cs)_cv$y"
    colab download -s $SESS "/content/work/results/eval/ladder_$t.json" "results\eval\ladder_$t.json" | Out-Null
    if (Test-Path "results\eval\ladder_$t.json") { Write-Output "GOT $t" } else { Write-Output "MISSING $t" }
  } } }
  $i += 1
}
Write-Output "FV_CHAIN_DONE"
