# Round 6 = SOTA ladder rungs 2-4 (D59) + round 5 (no-market JEPA base, D58), on the GPU after round 3.
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile, [string]$XstateWait)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND3_DONE|ABORT" -Quiet)) { Start-Sleep -Seconds 60 } }
if ($XstateWait) { while (-not (Select-String -Path $XstateWait -Pattern "XSTATE_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'train_sup2.py', 'sweep.py', 'mlp_probe.py', 'interpret.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
# move per-play state features CPU session -> GPU session (transit through scratch, deleted after)
$xs = @("xstate_meta.json") + (1999..2026 | ForEach-Object { "xstate_$_.npz" })
foreach ($x in $xs) {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/seq/$x" $l | Out-Null
  colab upload -s $Session $l "/content/work/data/seq/$x" | Out-Null
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
Write-Output "xstate staged"
colab restart-kernel -s $Session 2>&1 | Out-Null
# ---- ladder rungs 2-3 (val only), 3 parallel
$r = @()
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --state --state_set clock --val_only" }
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --state --state_set all --val_only" }
Write-Output "=== LADDER rungs 2-3"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
colab restart-kernel -s $Session 2>&1 | Out-Null
# ---- round 5: no-market JEPA base
$base = "--no_players --no_teams --no_vegas"
$sw = @(
  "--reg ema --ema 0.996 --seed 0 --epochs 30 $base", "--reg ema --ema 0.996 --seed 1 --epochs 30 $base", "--reg ema --ema 0.996 --seed 2 --epochs 30 $base",
  "--reg sigreg --lam 1 --seed 0 --epochs 30 $base", "--reg sigreg --lam 1 --seed 1 --epochs 30 $base", "--reg sigreg --lam 1 --seed 2 --epochs 30 $base",
  "--reg sigreg --lam 1 --epochs 0 $base --tag rand_init_nomarket") -join ";"
Write-Output "=== JEPA no-market base"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=$sw" --env "PAR=3" --env "BLOCK=1" 2>&1 | Select-Object -Last 2
colab restart-kernel -s $Session 2>&1 | Out-Null
$tags = @("ema_s0_noplay_noteam_novegas_lam1.0_m0.996", "ema_s1_noplay_noteam_novegas_lam1.0_m0.996", "ema_s2_noplay_noteam_novegas_lam1.0_m0.996",
          "sigreg_s0_noplay_noteam_novegas_lam1.0", "sigreg_s1_noplay_noteam_novegas_lam1.0", "sigreg_s2_noplay_noteam_novegas_lam1.0", "rand_init_nomarket")
Write-Output "=== JEPA readout (no-market comparator)"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
colab restart-kernel -s $Session 2>&1 | Out-Null
# ---- ladder rung 4: init from the seed-matched no-market EMA JEPA (pre-registered: EMA, most stable)
$r4 = @()
foreach ($s in 0, 1, 2) { $r4 += "--seed $s --multitask --flip --no_vegas --state --state_set all --val_only --init_jepa ema_s$($s)_noplay_noteam_novegas_lam1.0_m0.996" }
Write-Output "=== LADDER rung 4"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r4 -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== INTERPRET (no-market encoders)"
colab exec -s $Session -f scripts\interpret.py --timeout 0 @E --env "CKPTS=ema_s0_noplay_noteam_novegas_lam1.0_m0.996,sigreg_s0_noplay_noteam_novegas_lam1.0,rand_init_nomarket" 2>&1 | Select-String "INTERP|Error|Traceback"
Write-Output "ROUND6_DONE"
