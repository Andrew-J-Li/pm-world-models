# GPU chain that never sits idle (idle GPU VMs get reclaimed while files trickle in): the VM fetches
# nflverse, builds its own token + state files (kernel busy throughout), receives only the 4 small
# D73 submodel files, then runs the D74 carryover MLP folds and round 15. Stops if the session dies.
param([string]$Scratch)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[gpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s gpu --gpu T4 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_GPU"; exit 1 }
$mk = Join-Path $Scratch "mk.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/data/subfeat','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s gpu -f $mk 2>&1 | Out-Null
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s gpu $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($x in "sub_main.parquet", "sub_cv2020.parquet", "sub_cv2021.parquet", "sub_cv2022.parquet") {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/subfeat/$x" $l | Out-Null
  if (Test-Path $l) { colab upload -s gpu $l "/content/work/data/subfeat/$x" | Out-Null; Write-Output "staged $x" }
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch nflverse"
colab exec -s gpu -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
if (-not (Alive)) { Write-Output "GPU_LOST after fetch"; exit 1 }
colab restart-kernel -s gpu 2>&1 | Out-Null
Write-Output "=== build tokens"
colab exec -s gpu -f scripts\build_seq.py --timeout 0 @E 2>&1 | Select-String "BUILD_DONE|players|not found|Error"
foreach ($v in @(@("0.6666666666666666", "_qbg"), @("0.5", "_qbg_c50"), @("0.75", "_qbg_c75"), @("1.0", "_qbg_c100"), @("roster", "_qbg_roster"))) {
  colab restart-kernel -s gpu 2>&1 | Out-Null
  colab exec -s gpu -f scripts\build_state_seq.py --timeout 0 @E --env "QB_GATE=1" --env "CARRY=$($v[0])" --env "XSTATE_TAG=$($v[1])" 2>&1 | Select-String "XSTATE|ROSTER_CARRY|not found|Error"
}
if (-not (Alive)) { Write-Output "GPU_LOST after state build"; exit 1 }
Write-Output "BOOTSTRAP_DONE"
foreach ($f in 'mlp_probe.py', 'mlp_state.py') { colab upload -s gpu "scripts\$f" "/content/$f" | Out-Null }
$tags = "_qbg,_qbg_c50,_qbg_c75,_qbg_c100,_qbg_roster"
foreach ($y in 2020, 2021, 2022, 2023) {
  colab restart-kernel -s gpu 2>&1 | Out-Null
  Write-Output "=== D74 carryover, fold $y"
  colab exec -s gpu -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=$y" --env "TAGS=$tags" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|not found|Error|Traceback"
  colab download -s gpu "/content/work/results/eval/mlp_state_cv$y.json" "results\eval\mlp_state_carry_cv$y.json" | Out-Null
}
if (-not (Alive)) { Write-Output "GPU_LOST after D74"; exit 1 }
Write-Output "D74_DONE"
powershell -ExecutionPolicy Bypass -File scripts\colab_round15.ps1 -Session gpu -Scratch $Scratch
