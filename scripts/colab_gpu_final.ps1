# GPU chain (detached): fresh GPU VM builds its own data (never idle), then
#   D74 carryover fold 2023 -> round 15 sequence folds -> round 15 JEPA folds -> (waits, kept busy, for the
#   CPU chain's SUBS_READY) -> round 15 simple folds with submodel features. Results saved per fold.
param([string]$Scratch, [string]$CpuLog)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$S = "gpu"
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[gpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s gpu --gpu T4 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_GPU"; exit 1 }
$mk = Join-Path $Scratch "mkg.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/data/subfeat','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $S -f $mk 2>&1 | Out-Null
colab install -s $S nflreadpy polars lightgbm 2>&1 | Select-Object -Last 1
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $S $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'mlp_state.py') { colab upload -s $S "scripts\$f" "/content/$f" | Out-Null }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch"; colab exec -s $S -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
$ck = Join-Path $Scratch "ck.py"
"import os; n=len(os.listdir('/content/work/data/nflverse/pbp')) if os.path.exists('/content/work/data/nflverse/pbp') else 0; print('PBP_FILES', n)" | Out-File -Encoding ascii $ck
$pc = colab exec -s $S -f $ck 2>&1 | Out-String
Write-Output $pc.Trim()
if ($pc -notmatch "PBP_FILES 28") { Write-Output "FETCH_INCOMPLETE - stopping"; exit 1 }
colab restart-kernel -s $S 2>&1 | Out-Null
Write-Output "=== tokens"; colab exec -s $S -f scripts\build_seq.py --timeout 0 @E 2>&1 | Select-String "BUILD_DONE|players|not found|Error"
foreach ($v in @(@("0.6666666666666666", "_qbg"), @("0.5", "_qbg_c50"), @("0.75", "_qbg_c75"), @("1.0", "_qbg_c100"), @("roster", "_qbg_roster"))) {
  colab restart-kernel -s $S 2>&1 | Out-Null
  colab exec -s $S -f scripts\build_state_seq.py --timeout 0 @E --env "QB_GATE=1" --env "CARRY=$($v[0])" --env "XSTATE_TAG=$($v[1])" 2>&1 | Select-String "XSTATE|ROSTER|not found|Error"
}
if (-not (Alive)) { Write-Output "GPU_LOST after data"; exit 1 }
Write-Output "DATA_DONE"

function Save-Fold([string]$y, [string]$what) {
  $pk = Join-Path $Scratch "pk.py"
  "import glob,tarfile,os; fs=glob.glob('/content/work/results/eval/*cv$y*.json')+glob.glob('/content/work/results/jepa/*cv$y.json'); t=tarfile.open('/content/r.tgz','w:gz'); [t.add(f, arcname=os.path.relpath(f,'/content/work')) for f in fs]; t.close(); print('PACKED', len(fs))" | Out-File -Encoding ascii $pk
  colab exec -s $S -f $pk 2>&1 | Select-String "PACKED|not found"
  $l = Join-Path $Scratch "r_$($what)_$y.tgz"
  colab download -s $S "/content/r.tgz" $l | Out-Null
  if (Test-Path $l) { tar -xzf $l -C $repo; Remove-Item -LiteralPath $l -Force; Write-Output "saved $what $y" } else { Write-Output "SAVE FAILED $what $y" }
}

# D74 fold 2023 (the one lost)
colab restart-kernel -s $S 2>&1 | Out-Null
Write-Output "=== D74 carryover fold 2023"
colab exec -s $S -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=2023" --env "TAGS=_qbg,_qbg_c50,_qbg_c75,_qbg_c100,_qbg_roster" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|not found|Error|Traceback"
colab download -s $S "/content/work/results/eval/mlp_state_cv2023.json" "results\eval\mlp_state_carry_cv2023.json" | Out-Null

$folds = @(2020, 2021, 2022, 2023)
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _qbg"
$arms = @("--width 256 --layers 4", "--width 128 --layers 2", "--width 64 --layers 1", "--arch window --window 0", "--arch window --window 1", "--arch gru")
foreach ($y in $folds) {
  if (-not (Alive)) { Write-Output "GPU_LOST before sequence $y"; exit 1 }
  $i = $folds.IndexOf($y)
  $r = @(); foreach ($a in $arms) { $r += "--seed $i $c $a" }
  colab restart-kernel -s $S 2>&1 | Out-Null
  Write-Output "=== SEQUENCE fold $y"
  colab exec -s $S -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 3
  Save-Fold $y "seq"
}
foreach ($y in $folds) {
  if (-not (Alive)) { Write-Output "GPU_LOST before JEPA $y"; exit 1 }
  $i = $folds.IndexOf($y)
  $r = @("--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas",
         "--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg",
         "--reg ema --ema 0.996 --seed $i --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg --horizons 1,2,4")
  colab restart-kernel -s $S 2>&1 | Out-Null
  Write-Output "=== JEPA fold $y"
  colab exec -s $S -f scripts\sweep.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("SWEEP=" + ($r -join ";")) --env "PAR=2" --env "BLOCK=1" 2>&1 | Select-Object -Last 3
  $tags = @("ema_s$($i)_noplay_noteam_novegas_lam1.0_m0.996_cv$y", "ema_s$($i)_noplay_noteam_novegas_state_qbg_lam1.0_m0.996_cv$y", "ema_s$($i)_noplay_k1-2-4_noteam_novegas_state_qbg_lam1.0_m0.996_cv$y")
  colab restart-kernel -s $S 2>&1 | Out-Null
  colab exec -s $S -f scripts\mlp_probe.py --timeout 0 @E --env "VAL_SEASON=$y" --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" --env "VAL_ONLY=1" 2>&1 | Select-String "val|not found|Error|Traceback" | Select-Object -Last 6
  Save-Fold $y "jepa"
}
# wait for the CPU chain's submodel files, keeping the GPU kernel busy so the VM is not reclaimed
$z = Join-Path $Scratch "busy.py"
"import time; time.sleep(240); print('tick')" | Out-File -Encoding ascii $z
while (-not (Select-String -Path $CpuLog -Pattern "SUBS_READY" -Quiet)) { colab exec -s $S -f $z 2>&1 | Out-Null }
foreach ($x in "sub_main.parquet", "sub_cv2020.parquet", "sub_cv2021.parquet", "sub_cv2022.parquet") {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/subfeat/$x" $l | Out-Null
  if (Test-Path $l) { colab upload -s $S $l "/content/work/data/subfeat/$x" | Out-Null; Write-Output "staged $x" }
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
foreach ($y in $folds) {
  colab restart-kernel -s $S 2>&1 | Out-Null
  Write-Output "=== SIMPLE fold $y"
  colab exec -s $S -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=$y" --env "TAGS=_qbg" --env "SUB=1" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|not found|Error|Traceback"
  colab download -s $S "/content/work/results/eval/mlp_state_cv$y.json" "results\eval\mlp_state_sub_cv$y.json" | Out-Null
}
Write-Output "FINAL_CHAIN_DONE"
