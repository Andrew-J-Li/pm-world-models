# GPU chain: create + bootstrap the GPU only when its inputs exist (an idle GPU VM gets reclaimed),
# then the D74 carryover comparison with the small MLP on 4 rolling folds, then round 15.
param([string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "STATES_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$tags = "_qbg,_qbg_c50,_qbg_c75,_qbg_c100,_qbg_roster"
powershell -ExecutionPolicy Bypass -File scripts\colab_gpu_bootstrap.ps1 -Session gpu -Scratch $Scratch -XTagList $tags -SubFiles "sub_main.parquet,sub_cv2020.parquet,sub_cv2021.parquet,sub_cv2022.parquet"
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in 'mlp_probe.py', 'mlp_state.py') { colab upload -s gpu "scripts\$f" "/content/$f" | Out-Null }
foreach ($y in 2020, 2021, 2022, 2023) {
  colab restart-kernel -s gpu 2>&1 | Out-Null
  Write-Output "=== D74 carryover, fold $y"
  colab exec -s gpu -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=$y" --env "TAGS=$tags" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|Error|Traceback"
  colab download -s gpu "/content/work/results/eval/mlp_state_cv$y.json" "results\eval\mlp_state_carry_cv$y.json" | Out-Null
}
Write-Output "D74_DONE"
powershell -ExecutionPolicy Bypass -File scripts\colab_round15.ps1 -Session gpu -Scratch $Scratch
