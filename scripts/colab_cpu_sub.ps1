# CPU chain (detached): rebuild data on a fresh CPU VM, then the D73 submodel features for the main fold and
# the 2020-2022 rolling folds. Prints SUBS_READY when the 4 parquet files exist on the VM.
param([string]$Scratch)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[cpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s cpu 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_CPU"; exit 1 }
$mk = Join-Path $Scratch "mkc.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/data/subfeat','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s cpu -f $mk 2>&1 | Out-Null
colab install -s cpu nflreadpy polars lightgbm 2>&1 | Select-Object -Last 1
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s cpu $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch"; colab exec -s cpu -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
colab restart-kernel -s cpu 2>&1 | Out-Null
Write-Output "=== tokens"; colab exec -s cpu -f scripts\build_seq.py --timeout 0 @E 2>&1 | Select-String "BUILD_DONE|players|not found|Error"
colab restart-kernel -s cpu 2>&1 | Out-Null
Write-Output "=== state _qbg"; colab exec -s cpu -f scripts\build_state_seq.py --timeout 0 @E --env "QB_GATE=1" --env "XSTATE_TAG=_qbg" 2>&1 | Select-String "XSTATE|not found|Error"
foreach ($y in "", "2020", "2021", "2022") {
  colab restart-kernel -s cpu 2>&1 | Out-Null
  Write-Output "=== submodels fold '$y'"
  if ($y) { colab exec -s cpu -f scripts\subfeatures.py --timeout 0 @E --env "VAL_SEASON=$y" 2>&1 | Select-String "SUB|not found|Error|Traceback" }
  else { colab exec -s cpu -f scripts\subfeatures.py --timeout 0 @E 2>&1 | Select-String "SUB|not found|Error|Traceback" }
}
if (-not (Alive)) { Write-Output "CPU_LOST"; exit 1 }
foreach ($t in "_main", "_cv2020", "_cv2021", "_cv2022") { colab download -s cpu "/content/work/results/eval/subfeatures$t.json" "results\eval\subfeatures$t.json" | Out-Null }
Write-Output "SUBS_READY"
