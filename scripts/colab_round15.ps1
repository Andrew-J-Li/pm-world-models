# Round 15 (D72 + D73): rolling blocked validation of the three candidate pools.
# Folds VAL_SEASON in 2020..2023 (train 1999..Y-1), one seed per fold (seed = fold index).
# State inputs: _qbg only (D72). Injury/extras dropped (R29, R30, R32). Val only.
#   simple   : per-play MLP: features, + team/QB state, + state + submodel features (D73)
#   sequence : S5 v2 transformer 256x4, 128x2, 64x1; window MLP k=0, k=1; GRU
#   JEPA     : EMA no-market; EMA + state; EMA + state with k in {1,2,4}; tuned-MLP readout (val only)
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile, [string]$SubWaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "BOOTSTRAP_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
if ($SubWaitFile) { while (-not (Select-String -Path $SubWaitFile -Pattern "SUB_DONE _cv2022" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'mlp_state.py', 'check_causal.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
# submodel feature files (built on the cpu session)
foreach ($x in "sub_main.parquet", "sub_cv2020.parquet", "sub_cv2021.parquet", "sub_cv2022.parquet") {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/subfeat/$x" $l | Out-Null
  if (Test-Path $l) { colab upload -s $Session $l "/content/work/data/subfeat/$x" | Out-Null; Write-Output "staged $x" }
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
$folds = @(2020, 2021, 2022, 2023)
# pull every result file of a fold back to the repo right away (a reclaimed VM loses only what is unsaved)
function Save-Fold([string]$y, [string]$what) {
  $pk = Join-Path $Scratch "pk.py"
  "import glob,tarfile,os; fs=[f for f in glob.glob('/content/work/results/eval/*cv$y*.json')+glob.glob('/content/work/results/jepa/*cv$y.json')]; t=tarfile.open('/content/r_$($what)_$y.tgz','w:gz'); [t.add(f, arcname=os.path.relpath(f,'/content/work')) for f in fs]; t.close(); print('PACKED', len(fs))" | Out-File -Encoding ascii $pk
  colab exec -s $Session -f $pk 2>&1 | Select-String "PACKED|not found"
  $l = Join-Path $Scratch "r_$($what)_$y.tgz"
  colab download -s $Session "/content/r_$($what)_$y.tgz" $l | Out-Null
  if (Test-Path $l) { tar -xzf $l -C $repo; Remove-Item -LiteralPath $l -Force; Write-Output "saved $what $y" } else { Write-Output "SAVE FAILED $what $y" }
}
# ---------- simple (per-play MLP), per fold
foreach ($y in $folds) {
  colab restart-kernel -s $Session 2>&1 | Out-Null
  Write-Output "=== SIMPLE fold $y"
  colab exec -s $Session -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=$y" --env "TAGS=_qbg" --env "SUB=1" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|not found|Error|Traceback"
  colab download -s $Session "/content/work/results/eval/mlp_state_cv$y.json" "results\eval\mlp_state_sub_cv$y.json" | Out-Null
}
# ---------- sequence models, per fold (one seed per fold)
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _qbg"
$arms = @("--width 256 --layers 4", "--width 128 --layers 2", "--width 64 --layers 1", "--arch window --window 0", "--arch window --window 1", "--arch gru")
foreach ($y in $folds) {
  $i = $folds.IndexOf($y)
  $r = @(); foreach ($a in $arms) { $r += "--seed $i $c $a" }
  colab restart-kernel -s $Session 2>&1 | Out-Null
  Write-Output "=== SEQUENCE fold $y"
  colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 3
  Save-Fold $y "seq"
}
# ---------- JEPA, per fold (retrained per fold so its pretraining never sees the fold's val season)
foreach ($y in $folds) {
  $i = $folds.IndexOf($y)
  $r = @("--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas",
         "--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg",
         "--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg --horizons 1,2,4")
  colab restart-kernel -s $Session 2>&1 | Out-Null
  Write-Output "=== JEPA fold $y"
  colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=2" --env "BLOCK=1" 2>&1 | Select-Object -Last 3
  $tags = @("ema_s$($i)_noplay_noteam_novegas_lam1.0_m0.996_cv$y", "ema_s$($i)_noplay_noteam_novegas_state_qbg_lam1.0_m0.996_cv$y", "ema_s$($i)_noplay_k1-2-4_noteam_novegas_state_qbg_lam1.0_m0.996_cv$y")
  colab restart-kernel -s $Session 2>&1 | Out-Null
  colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" --env "VAL_ONLY=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
  Save-Fold $y "jepa"
}
Write-Output "ROUND15_DONE"
