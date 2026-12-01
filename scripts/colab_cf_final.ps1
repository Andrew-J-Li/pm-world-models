# D79: call-conditioned versions of the final candidates (GRU, per-play, JEPA) for the Lynch / goal-line counterfactuals.
param([string]$Scratch, [string]$Log)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$SESS = "gpu"
Write-Output "CF_STARTED"
function Alive { return ((colab sessions 2>&1 | Out-String) -match "\[gpu\]") }
if (-not (Alive)) { foreach ($try in 1..4) { colab new -s gpu --gpu T4 2>&1 | Out-Null; if (Alive) { break } } }
if (-not (Alive)) { Write-Output "NO_GPU"; exit 1 }
$mk = Join-Path $Scratch "mkf.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $SESS -f $mk 2>&1 | Out-Null
colab install -s $SESS nflreadpy polars lightgbm 2>&1 | Select-Object -Last 1
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $SESS $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
$E0 = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
Write-Output "=== fetch"; colab exec -s $SESS -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-String "DONE|not found|Error"
$ck = Join-Path $Scratch "ckf.py"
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
$c = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _qbg --call_head"
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== smoke"; colab exec -s $SESS -f scripts\train_sup2.py --timeout 0 @E --env ("SUP_ARGS=--seed 0 $c --arch gru --smoke") 2>&1 | Select-String "V2|Error|Traceback|line "
$r = @(); foreach ($seed in 0, 1, 2) { $r += "--seed $seed $c --arch window --window 0"; $r += "--seed $seed $c --arch gru" }
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== train simple + sequence with call heads (6 runs)"
colab exec -s $SESS -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 3
$tags = @(); foreach ($seed in 0, 1, 2) { $tags += "v2_s$($seed)_mt_flip_novegas_state_qbg_win0_cos_call"; $tags += "v2_s$($seed)_mt_flip_novegas_state_qbg_gru_cos_call" }
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== supervised counterfactuals"
colab exec -s $SESS -f scripts\cf_sup.py --timeout 0 @E --env ("TAGS=" + ($tags -join ",")) 2>&1 | Select-String "CFS|Error|Traceback|line "
foreach ($t in $tags) { colab download -s $SESS "/content/work/results/analysis/cf_sup_$t.json" "results\analysis\cf_sup_$t.json" | Out-Null; colab download -s $SESS "/content/work/results/eval/ladder_$t.json" "results\eval\ladder_$t.json" | Out-Null }
$j = @(); foreach ($seed in 0, 1, 2) { $j += "--reg ema --ema 0.996 --seed $seed --epochs 30 --no_players --no_teams --no_vegas --state --xstate_tag _qbg --horizons 1,2,4 --action --mdn 8" }
colab restart-kernel -s $SESS 2>&1 | Out-Null
Write-Output "=== train action JEPA (3 runs)"
colab exec -s $SESS -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($j -join ";")) --env "PAR=2" --env "BLOCK=1" 2>&1 | Select-Object -Last 3
foreach ($seed in 0, 1, 2) {
  $k = "ema_s$($seed)_act_noplay_k1-2-4_noteam_mdn8_novegas_state_qbg_lam1.0_m0.996"
  colab restart-kernel -s $SESS 2>&1 | Out-Null
  Write-Output "=== JEPA counterfactuals $k"
  colab exec -s $SESS -f scripts\counterfactual.py --timeout 0 @E --env "CKPT=$k" --env "MODE=all" 2>&1 | Select-String "VALIDATION|GOAL_LINE|CF_DONE|Error|Traceback|line "
  colab download -s $SESS "/content/work/results/analysis/cf_$($k)_all.json" "results\analysis\cf_$($k)_all.json" | Out-Null
  colab download -s $SESS "/content/work/results/jepa/$k.json" "results\jepa\$k.json" | Out-Null
}
Write-Output "CF_CHAIN_DONE"
