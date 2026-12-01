# Final test (D71/D78): train the 3 candidates x 3 seeds on 1999-2022 (early stop 2023), then score once.
param([string]$Scratch, [string]$Log)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$S = "gpu"
Write-Output "FINAL_STARTED"
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $S $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'eval_final.py') { colab upload -s $S "scripts\$f" "/content/$f" | Out-Null }
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _qbg"
$r = @(); foreach ($s in 0, 1, 2) { $r += "--seed $s $c --arch window --window 0"; $r += "--seed $s $c --arch gru" }
colab restart-kernel -s $S 2>&1 | Out-Null
Write-Output "=== train simple + sequence (6 runs)"
colab exec -s $S -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 3
$j = @(); foreach ($s in 0, 1, 2) { $j += "--reg ema --ema 0.996 --seed $s --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg --horizons 1,2,4" }
colab restart-kernel -s $S 2>&1 | Out-Null
Write-Output "=== train JEPA (3 runs)"
colab exec -s $S -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($j -join ";")) --env "PAR=2" --env "BLOCK=1" 2>&1 | Select-Object -Last 3
colab restart-kernel -s $S 2>&1 | Out-Null
Write-Output "=== FINAL TEST (run once)"
colab exec -s $S -f scripts\eval_final.py --timeout 0 @E --env "GRID=1" 2>&1 | Select-String "FINAL|JEPA readout|baseline|  |not found|Error|Traceback"
foreach ($f in "final_test.json", "final_preds_2024-25.parquet", "final_preds_2026.parquet") { colab download -s $S "/content/work/results/eval/$f" "results\eval\$f" | Out-Null }
foreach ($s in 0, 1, 2) { foreach ($t in "v2_s$($s)_mt_flip_novegas_state_qbg_win0_cos", "v2_s$($s)_mt_flip_novegas_state_qbg_gru_cos") { colab download -s $S "/content/work/results/eval/ladder_$t.json" "results\eval\ladder_$t.json" | Out-Null } }
Write-Output "FINAL_CHAIN_DONE"
