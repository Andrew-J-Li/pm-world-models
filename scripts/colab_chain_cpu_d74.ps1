# CPU chain (D74, D75): after the D73 submodel folds finish, build the carryover-variant state files
# (one session, QB gate on), then the large-leaf GBM injury/play-call test on the 4 rolling folds.
param([string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "SUB_DONE _cv2022" -Quiet)) { Start-Sleep -Seconds 60 } }
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s cpu $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
$E = @("--env", "NFLVERSE_DIR=/content/work/data/nflverse", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLWM_ROOT=/content/work")
foreach ($v in @(@("0.5", "_qbg_c50"), @("0.75", "_qbg_c75"), @("1.0", "_qbg_c100"), @("roster", "_qbg_roster"))) {
  colab restart-kernel -s cpu 2>&1 | Out-Null
  Write-Output "=== state $($v[1]) carry=$($v[0])"
  colab exec -s cpu -f scripts\build_state_seq.py --timeout 0 @E --env "QB_GATE=1" --env "CARRY=$($v[0])" --env "XSTATE_TAG=$($v[1])" 2>&1 | Select-String "ROSTER_CARRY|XSTATE|QB_GATE|Error|Traceback"
}
Write-Output "STATES_DONE"
foreach ($y in 2020, 2021, 2022, 2023) {
  colab restart-kernel -s cpu 2>&1 | Out-Null
  colab exec -s cpu -f scripts\wp_gbm.py --timeout 0 @E --env "VAL_SEASON=$y" 2>&1 | Select-String "GBM|NONZERO|Error|Traceback"
}
Write-Output "CPU_CHAIN_DONE"
